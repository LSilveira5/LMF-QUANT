"""Paper trading (application service): accounts advanced bar by bar on the paper broker.

Signal -> Portfolio target -> Order -> Paper broker -> Fill -> Position -> Portfolio state:

* targets come from ``BacktestRunner.prepare`` - the same data loading, strategy, universe and
  allocator code a backtest uses - evaluated at each bar's close;
* ``paper/broker.py`` turns them into orders and fills them on the NEXT bar, applies splits,
  dividends, interest and costs, and marks the book;
* every change is an event in ``paper_events`` (append-only, ordered by ``seq``); orders, fills
  and daily NAV are projections of those events, and the broker state is saved on the account.

Advancing is incremental and idempotent: only complete sessions (up to yesterday) after the
last processed bar are used, and a decision is never revisited once logged (later data
revisions do not rewrite the past; the reconciliation reports them).

P7 - paper model of an account (recorded once in ``account_created``): ``equity_v0`` (every account created before P7 and
every account whose assets are all same-currency equity / ETF / fund listings - the original path, unchanged) or
``multi_asset_v1`` (bonds incl. Tesouro Direto, synthetic rate assets, futures contracts, listings in another currency):
``broker.process_bar_multi`` / ``decide_multi`` on bars built from the ENGINE's own input arrays (``_multi_bars``: the
backtest's prices, quotes and income in the account currency, divided by the engine's share scale to real units), so the
account reconciles with a backtest of the same configuration for every kind.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from lmf_quant.backtest import corporate_events as ce
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.maturity import contractual_redemption
from lmf_quant.backtest.runner import FUTURE_TYPES, BacktestRunner, ContinuousAsset, _is_fixed_income, collapse_warnings
from lmf_quant.core.enums import ExecutionTiming, PriceAdjustment
from lmf_quant.core.errors import DataUnavailableError, NotFoundError, ValidationError
from lmf_quant.core.version import ENGINE_VERSION
from lmf_quant.data.availability import BY_DATE_V0, INSTANT_V1, check_rule
from lmf_quant.data.data_tier import data_tier, membership_set_of
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.sources import cum_splits_after
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import FixedIncomeQuote, PaperAccount, PaperEvent, PaperFill, PaperNav, PaperOrder
from lmf_quant.fixed_income import synthetic as syn
from lmf_quant.paper import broker as pb
from lmf_quant.paper.broker import Settings, State, decide, new_order, process_bar
from lmf_quant.portfolio.bands import band_groups, band_relative
from lmf_quant.strategies.identity import anchor_identity, compare_identities, implementation_identity, strategy_gate
from lmf_quant.strategies.registry import get_strategy_class

CLOSED_STATUS = {"order_expired": "expired", "order_rejected": "rejected", "order_cancelled": "cancelled",
                 "order_replaced": "replaced", "order_done": "done"}


def _json(v):
    if isinstance(v, dict):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _ts(s: str | None) -> datetime | None:
    return pd.Timestamp(s).to_pydatetime() if s else None


def settings_of(cfg: BacktestConfig, rules: str | None = None) -> Settings:
    """Broker settings of an account; ``rules`` (its execution rules): rules_v7 turns on the ledger accounting
    (receivables, stock dividends, cash in lieu - the engine's rules, ``backtest.corporate_events``)."""
    return Settings(commission=cfg.commission, slippage=cfg.slippage, fixed_fee=cfg.fixed_fee,
                    execution=cfg.execution.value, fractional_shares=cfg.fractional_shares,
                    max_leverage=cfg.max_leverage, rebalance_threshold=cfg.rebalance_threshold,
                    interest_on_cash=cfg.interest_on_cash, full_rebalance_on_change=cfg.full_rebalance_on_change,
                    short_rebate=cfg.short_rebate,
                    drift_band=band_relative(cfg.portfolio), drift_groups=band_groups(cfg.portfolio),
                    ledger_accounting=bool(rules) and xr.ledger_accounting(rules) and cfg.frequency.value == "1d",
                    # B4.2c: rules_v11 accounts (created since engine 0.17.0) never fill on the favourable side of slippage
                    slippage_side=xr.slippage_side(rules) if rules else xr.SLIPPAGE_SIDE_V0)


def _ledger_extras(runner: BacktestRunner, p, cfg: BacktestConfig) -> dict[str, dict]:
    """rules_v7: per symbol and ex-date ISO, the broker's extra bar keys - ``dividend_pay`` (payment plan of the bar's
    dividend) and ``stock_factor`` - from the SAME functions and ledger the backtest uses."""
    out: dict[str, dict] = {}
    lo, hi = cfg.start_date, cfg.end_date
    for a in p.assets:
        s_ = a.symbol
        led = runner._ledgers.get(s_)
        sched, _ = ce.payment_schedule(runner.accounting_bars(s_, p.frames), led, runner._backfill.get(s_),
                                       foreign=runner.accounting_added(s_))
        prov = (p.frames[s_].attrs.get("source") or {}).get("provider") or runner._provider_code(a)
        factors, _ = ce.stock_dividend_factors(p.frames[s_], led, prov, runner._backfill.get(s_))
        ce.check_not_in_bars(prov, p.frames[s_], factors)
        ex: dict[str, dict] = {}
        for d, parts in sched.items():
            ex.setdefault(d.isoformat(), {})["dividend_pay"] = [[sh, pay.isoformat()] for sh, pay in parts]
        for d, f in factors.items():
            if lo <= d <= hi:
                ex.setdefault(d.isoformat(), {})["stock_factor"] = f
        out[s_] = ex
    return out


# --- P7: multi_asset_v1 -------------------------------------------------------------------------------------------------

UNITS = {"equity": "shares", "fixed_income": "bonds", "synthetic": "units", "future": "contracts"}


def instrument_kind(rules: str, a) -> str:
    """future | synthetic | fixed_income | equity (anything priced by trades: stock, ETF, fund, crypto)."""
    if isinstance(a, ContinuousAsset) or getattr(a, "instrument_type", None) in FUTURE_TYPES:
        return "future"
    meta = getattr(a, "metadata_", None) or {}
    if syn.descriptor(meta) is not None:
        return "synthetic"
    if _is_fixed_income(rules, a) or meta.get("price_basis") == "model" or getattr(a, "asset_class", None) == "fixed_income":
        return "fixed_income"
    return "equity"


def _needs_multi(rules: str, a, currency: str) -> bool:
    return instrument_kind(rules, a) != "equity" or a.currency != currency


def instrument_of(data, rules: str, a, currency: str | None = None) -> pb.Instrument:
    """Static facts the broker needs (the register's, as the backtest reads them): the multiplier of a futures contract and
    its last trade date (final settlement), the maturity of a bond (``_is_fixed_income``: the engine's redemption rule).
    V12 (rules_v12 accounts): every contract settles at the start of the first bar on / after its last trade date
    (``futures_settlement``), a bond whose maturity has no bar is redeemed on the next bar at the value due at maturity
    (``maturity_redemption``; ``currency`` = the account's)."""
    kind = instrument_kind(rules, a)
    if kind == "future":
        terms = data.future_terms(a)
        if terms is None:
            raise DataUnavailableError(f"{a.symbol}: DATA NOT AVAILABLE: futures contract terms (multiplier) are not "
                                       "registered (POST /futures/contracts).")
        # audit H1: the backtest converts a contract only when the register records it as delisted (runner._redemptions:
        # delisted_at, or not active) - at the START of its last bar; otherwise it still fills orders on the last trade date
        # and never settles it: paper settles it after that close (the margin stops there, so equity and cash agree)
        # V12 (audit M1): under rules_v12 the backtest settles EVERY contract at the close of its last-trade-date bar, after that
        # bar's execution ("close"), or - without a close that day - at the start of the first bar after at its last close (the
        # "close" path does both); rules <= v11 keep the P7 rule (start of bar only for a contract recorded as delisted)
        return pb.Instrument(kind=kind, multiplier=float(terms.multiplier), margined=True,
                             redeem_on=terms.last_trade_date.isoformat(), redeem_reason="last_trade_date",
                             redeem_at="close" if xr.futures_settlement(rules) else ("open" if contract_delisted(a) else "close"))
    if _is_fixed_income(rules, a):
        t = data.fixed_income_terms(a)
        if t is not None and t.maturity_date is not None:
            if xr.maturity_redemption(rules):
                due = contractual_redemption(a, t, currency)[0] if currency is not None else None
                return pb.Instrument(kind=kind, redeem_on=t.maturity_date.isoformat(), redeem_reason="maturity",
                                     maturity_rule=pb.MATURITY_NEXT_BAR_V1, redeem_value=due)
            return pb.Instrument(kind=kind, redeem_on=t.maturity_date.isoformat(), redeem_reason="maturity")
    return pb.Instrument(kind=kind)


def contract_delisted(a) -> bool:
    """The register records the listing as delisted (the condition under which the backtest converts it to cash)."""
    return getattr(a, "delisted_at", None) is not None or not getattr(a, "is_active", True)


def bands_redeemable_conflict(cfg: BacktestConfig, inst: dict, state: State) -> list[str]:
    """audit L1: drift bands with an instrument still to be redeemed (bond maturity / contract last trade date), which the
    creation check refuses but which can appear afterwards (terms registered later). Symbols, sorted."""
    if band_relative(cfg.portfolio) is None and not band_groups(cfg.portfolio):
        return []
    return sorted(k for k, i_ in inst.items() if i_.redeem_on is not None and k not in state.redeemed
                  and k not in state.matured)


def _quote_label(session: Session, a, indexer: str | None, until: date | None) -> str | None:
    """The rate a quoted bond (Tesouro Direto) was last offered at, as the paper is quoted ("IPCA + 5,80% a.a."):
    information for the screen only (never an input of the accounting)."""
    q = select(FixedIncomeQuote).where(FixedIncomeQuote.asset_id == a.id)
    if until is not None:
        q = q.where(FixedIncomeQuote.date <= until)
    row = session.scalar(q.order_by(FixedIncomeQuote.date.desc()).limit(1))
    rate = None if row is None else (row.ask_rate if row.ask_rate is not None else row.bid_rate)
    if rate is None or indexer is None:
        return None
    return syn.rate_label(indexer, spread_pct=rate) if indexer in ("IPCA", "CDI") else (
        syn.rate_label("PRE", rate_pct=rate) if indexer == "PRE" else None)


def instruments_view(session: Session, acct: PaperAccount) -> dict[str, dict]:
    """``GET /paper/accounts/{id}`` ``instruments``: the static facts of each configured asset (contract section 2)."""
    cfg = acct.config or {}
    try:
        period = (date.fromisoformat(cfg["start_date"]), date.fromisoformat(cfg["end_date"]))
    except (KeyError, TypeError, ValueError):
        period = None
    rules = execution_rules(session, acct)
    data = MarketDataService(session)
    until = pd.Timestamp(acct.last_bar).date() if acct.last_bar else None
    st = State.from_dict(acct.state)
    out: dict[str, dict] = {}
    for sym in cfg.get("assets") or []:
        try:
            a = repo.get_asset_by_symbol(session, sym, period=period) if period else repo.get_asset_by_symbol(session, sym)
        except Exception:  # noqa: BLE001 - an unresolvable symbol is shown without facts (nothing is guessed)
            a = None
        if a is None:
            out[sym] = {"symbol": sym, "kind": None, "unit": None, "currency": None, "multiplier": 1.0, "margined": False,
                        "executable_quotes": False, "maturity": None, "last_trade_date": None, "label": None, "name": None,
                        "settlement": None, "redeemed_on": None, "matured_unredeemed": None}
            continue
        kind = instrument_kind(rules, a)
        meta = a.metadata_ or {}
        try:
            i_ = instrument_of(data, rules, a, cfg.get("currency"))
        except DataUnavailableError:
            i_ = pb.Instrument(kind=kind)
        label = None
        if kind == "synthetic":
            label = (syn.descriptor(meta) or {}).get("rate_label")
        elif kind == "fixed_income" and meta.get("executable_quotes"):
            t = data.fixed_income_terms(a)
            label = _quote_label(session, a, t.indexer if t is not None else None, until)
        out[sym] = {"symbol": sym, "name": a.name, "kind": kind, "unit": UNITS[kind], "currency": a.currency,
                    "multiplier": i_.multiplier, "margined": i_.margined,
                    "executable_quotes": bool(meta.get("executable_quotes")),
                    "maturity": i_.redeem_on if i_.redeem_reason == "maturity" else None,
                    "last_trade_date": i_.redeem_on if i_.redeem_reason == "last_trade_date" else None, "label": label,
                    # P7 v2: how the account ends the instrument (contract: settled after its LTD close when the register
                    # does not record it as delisted) and its state in the account
                    "settlement": (None if i_.redeem_on is None else "start_of_bar" if i_.redeem_at == "open"
                                   else "after_close"),
                    "redeemed_on": (st.redeemed.get(sym) or "")[:10] or None,
                    "matured_unredeemed": st.matured.get(sym)}
    return out


def _multi_bars(runner: BacktestRunner, p, cfg: BacktestConfig) -> tuple[dict[str, pd.DataFrame], dict[str, pb.Instrument]]:
    """multi_asset_v1: each asset's bars in the ACCOUNT currency and in real units, built from the arrays the backtest
    hands the engine (``BacktestRunner._run_once``) - open = local open x the fixing before the bar (``open_fx``) or the
    converted open, close / income / bid / ask = the converted (``adjusted``) columns - divided by the engine's share scale
    k = local close / traded close (rules >= v1; 1 for futures: whole contracts), so quantity x price is the engine's value
    and a split multiplies the quantity on its bar (``split``). Futures also carry ``fx_close`` / ``fx_exec`` (account
    currency per contract currency: the engine's ``fx_close`` / ``fx_exec``)."""
    rules = p.execution_rules
    next_open = cfg.execution == ExecutionTiming.NEXT_OPEN
    bars: dict[str, pd.DataFrame] = {}
    inst: dict[str, pb.Instrument] = {}
    for a in p.assets:
        s_ = a.symbol
        adj, loc, prov = p.adjusted[s_], p.local[s_], p.frames[s_]
        i_ = instrument_of(runner.data, rules, a, cfg.currency)
        inst[s_] = i_
        open_e = (loc["open"] * p.open_fx[s_]).reindex(adj.index) if s_ in p.open_fx else adj["open"]
        if i_.margined:
            last = pd.Timestamp(i_.redeem_on, tz="UTC")
            if len(adj.index) and adj.index[-1].normalize() > last:
                raise ValidationError(f"{s_}: bars after the last trade date {i_.redeem_on} - a contract does not trade after "
                                      "it; correct the data or the contract terms.")
            k = pd.Series(1.0, index=adj.index)
            split = pd.Series(1.0, index=adj.index)
        else:
            splits = prov["split_ratio"].replace(0.0, 1.0)
            splits = splits[splits != 1.0]
            raw = (getattr(a, "metadata_", None) or {}).get("price_basis") == "raw_unadjusted"
            traded = prov["close"] * (1.0 if raw else cum_splits_after(prov.index, splits))
            k = (loc["close"] / traded.reindex(loc.index)).reindex(p.full_index).ffill().reindex(adj.index)
            split = (pd.Series(1.0, index=adj.index) if raw
                     else prov["split_ratio"].replace(0.0, 1.0).reindex(adj.index).fillna(1.0))
        df = pd.DataFrame({"open": open_e / k, "high": adj["high"] / k, "low": adj["low"] / k, "close": adj["close"] / k,
                           "dividend": adj["dividends"].fillna(0.0) / k, "split": split}, index=adj.index)
        if (getattr(a, "metadata_", None) or {}).get("executable_quotes") and {"bid", "ask"} <= set(adj.columns):
            df["bid"], df["ask"] = adj["bid"] / k, adj["ask"] / k
        if i_.margined:
            if a.currency != cfg.currency:
                conv = adj["close"] / loc["close"].reindex(adj.index)
                df["fx_close"] = conv
                df["fx_exec"] = (p.open_fx[s_].reindex(adj.index) if s_ in p.open_fx else conv) if next_open else conv
            else:
                df["fx_close"] = df["fx_exec"] = 1.0
        bars[s_] = df
    return bars, inst


def _multi_ledger_extras(runner: BacktestRunner, p, cfg: BacktestConfig) -> dict[str, dict]:
    """``_ledger_extras`` with the engine's filters (``BacktestRunner._ledger_accounting``): no payment plan for bonds,
    model-priced or synthetic instruments and futures (paid on their event date by construction), no stock dividend for
    futures."""
    out: dict[str, dict] = {}
    lo, hi = cfg.start_date, cfg.end_date
    for a in p.assets:
        s_ = a.symbol
        if instrument_kind(p.execution_rules, a) == "future":
            continue
        led = runner._ledgers.get(s_)
        ex: dict[str, dict] = {}
        if not (_is_fixed_income(p.execution_rules, a) or (a.metadata_ or {}).get("price_basis") == "model"):
            sched, _ = ce.payment_schedule(runner.accounting_bars(s_, p.frames), led, runner._backfill.get(s_),
                                           foreign=runner.accounting_added(s_))
            for d, parts in sched.items():
                ex.setdefault(d.isoformat(), {})["dividend_pay"] = [[sh, pay.isoformat()] for sh, pay in parts]
        prov = (p.frames[s_].attrs.get("source") or {}).get("provider") or runner._provider_code(a)
        factors, _ = ce.stock_dividend_factors(p.frames[s_], led, prov, runner._backfill.get(s_))
        ce.check_not_in_bars(prov, p.frames[s_], factors)
        for d, f in factors.items():
            if lo <= d <= hi:
                ex.setdefault(d.isoformat(), {})["stock_factor"] = f
        out[s_] = ex
    return out


def paper_model(session: Session, acct: PaperAccount) -> str:
    """The paper model recorded in the account's ``account_created`` event (absent: equity_v0, forever)."""
    payload = session.scalar(select(PaperEvent.payload).where(PaperEvent.account_id == acct.id,
                                                              PaperEvent.type == "account_created")
                             .order_by(PaperEvent.seq).limit(1))
    return (payload or {}).get("paper_model") or pb.EQUITY_V0


def _get(session: Session, account_id, lock: bool = False) -> PaperAccount:
    q = select(PaperAccount).where(PaperAccount.id == account_id)
    acct = session.scalar(q.with_for_update() if lock else q)
    if acct is None:
        raise NotFoundError(f"Paper account {account_id} not found")
    return acct


def append_events(session: Session, acct: PaperAccount, events: list[dict]) -> None:
    """Log events in order and update the order / fill projections."""
    orders: dict[int, PaperOrder] = {}

    def order(oid: int) -> PaperOrder | None:
        if oid not in orders:
            orders[oid] = session.get(PaperOrder, (acct.id, oid))
        return orders[oid]

    for e in events:
        e = _json(e)
        session.add(PaperEvent(account_id=acct.id, seq=acct.next_seq, bar_ts=_ts(e.get("ts")), type=e["type"],
                               payload=e))
        acct.next_seq += 1
        if e["type"] == "order_created":
            o = e["order"]
            row = PaperOrder(account_id=acct.id, order_id=o["id"], symbol=o["symbol"], source=o["source"],
                             kind=o["kind"], target_value=o["target_value"], quantity=o["quantity"],
                             limit_price=o["limit"], tif=o["tif"], decided_ts=_ts(o["decided_ts"]),
                             status="pending", filled_quantity=0.0, reason=o.get("note"))
            session.add(row)
            orders[o["id"]] = row
        elif e["type"] == "fill":
            session.add(PaperFill(account_id=acct.id, order_id=e["order_id"], ts=_ts(e["ts"]), symbol=e["symbol"],
                                  side=e["side"], quantity=e["quantity"], ref_price=e["ref_price"],
                                  fill_price=e["fill_price"], commission=e["commission"],
                                  slippage_cost=e["slippage_cost"], source=e["source"]))
            row = order(e["order_id"])
            if row is not None:
                row.status = "cut" if e.get("cash_limited") else "filled"
                row.filled_quantity, row.fill_price, row.closed_ts = e["quantity"], e["fill_price"], _ts(e["ts"])
                if e.get("cash_limited"):
                    cut = e["cash_limited"]
                    row.reason = f"cut to available cash: {cut['filled']:g} of {cut['requested']:g}"
        elif e["type"] in CLOSED_STATUS:
            row = order(e["order_id"])
            if row is not None:
                row.status, row.closed_ts = CLOSED_STATUS[e["type"]], _ts(e["ts"])
                row.reason = e.get("reason") or row.reason
    session.flush()


def create_account(session: Session, name: str, cfg: BacktestConfig) -> PaperAccount:
    if cfg.price_adjustment != PriceAdjustment.CASH_INCOME:
        raise ValidationError("A paper account holds real shares: dividends are paid in cash, so the configuration "
                              "must use price_adjustment = 'cash_income'.")
    if cfg.continuous_futures:     # P7 / V12: still refused - the broker has no roll mechanics (paper = backtest not proven)
        raise ValidationError("paper_continuous_futures: Continuous futures are not supported by the paper broker: it does not "
                              "implement rolls (closing the contract held and opening the next one at the close, with the mark "
                              "moving to the next contract), so paper = backtest is not guaranteed. Under rules_v12 the roll "
                              "date comes from the exchange calendar, but the paper side is not implemented. Trade a futures "
                              "contract listing instead.")
    if cfg.execution_delay is not None:   # V12: the delayed queue is a backtest rule; the broker executes at the next bar
        raise ValidationError("paper_execution_delay: execution_delay is not supported by the paper broker: a paper account "
                              "executes its orders at the next bar (T+1), so it would not reproduce the delayed backtest - "
                              "remove it.")
    if cfg.history_splices:       # B4.2b: a declared splice rewrites PAST bars; a paper account trades the live ones
        raise ValidationError("history_splices are a backtest-only declaration (the history before a cut is a proxy's): "
                              "a paper account trades real listings forward - remove them.")
    if cfg.liquidity is not None:  # B4.2c: the paper broker has no ADV / participation cap (no volume panel per bar)
        raise ValidationError("liquidity (participation cap) is not supported by the paper broker: a paper account would "
                              "trade above the cap the backtest applies - remove it.")
    strategy_cls = get_strategy_class(cfg.strategy)
    strategy_identity = strategy_gate(session, strategy_cls)     # a new account is a new run of the strategy
    rules = xr.DEFAULT_RULES_NEW_RUNS
    data = None
    multi = False
    for sym in cfg.assets:
        # historical (B3.2.1): the listing the runner will hold for the account's window, not today's carrier
        a = repo.get_asset_by_symbol(session, sym, period=(cfg.start_date, cfg.end_date))
        if a is None:
            raise ValidationError(f"Asset '{sym}' is not registered.")
        # P7: bonds (Tesouro, model, synthetic), futures contracts and other currencies -> paper model multi_asset_v1
        if not _needs_multi(rules, a, cfg.currency):
            continue
        multi = True
        data = data or MarketDataService(session)
        try:
            i_ = instrument_of(data, rules, a, cfg.currency)
        except DataUnavailableError as exc:
            raise ValidationError(str(exc)) from None
        if (i_.redeem_on is not None and i_.redeem_on >= cfg.start_date.isoformat()
                and (band_relative(cfg.portfolio) is not None or band_groups(cfg.portfolio))):
            raise ValidationError(f"paper_bands_redeemable: Drift bands cannot be combined with {sym} (redeemed on {i_.redeem_on}) in a paper "
                                  "account: the backtest leaves an asset redeemed at the next bar out of the band test, "
                                  "and a paper account does not know its next bar in advance. Remove the drift band or "
                                  "the asset.")
        if i_.margined and cfg.delisting_value == "zero" and not xr.futures_settlement(rules):
            # audit M2: the backtest applies delisting_value to a delisted CONTRACT (settled at price 0): a backtest defect
            # (rules_v12); paper would settle at the close -> refused rather than diverge silently. V12: lifted for rules_v12
            # accounts - the rules_v12 backtest settles every contract at its close (delisting_value is for securities)
            raise ValidationError(f"paper_futures_delisting_zero: {sym} is a futures contract and delisting_value is 'zero': "
                                  "the backtest would settle the contract at price 0 when it expires, paper at its last "
                                  "close. Use delisting_value 'last_price'.")
        if (i_.margined and cfg.maintenance_margin is not None and i_.redeem_at == "close" and not xr.futures_settlement(rules)
                and i_.redeem_on >= cfg.start_date.isoformat()):
            # audit H1: the register does not record the contract as delisted -> the backtest never settles it and keeps
            # its notional in the maintenance-margin test after it expires; paper settles it: they would diverge. V12: not for
            # rules_v12 accounts (the rules_v12 backtest settles every contract at its last-trade-date close too)
            raise ValidationError(f"paper_futures_unsettled_margin: {sym} expires on {i_.redeem_on} and the register does not "
                                  "record it as delisted: the backtest would keep its notional in the maintenance-margin "
                                  "test after it expires (it never settles it), paper settles it. Remove "
                                  "maintenance_margin, or register the contract's delisting first.")
    acct = PaperAccount(name=name, config=cfg.model_dump(mode="json"), initial_cash=cfg.initial_capital,
                        status="active", state=State(cash=cfg.initial_capital).to_dict(), next_seq=1,
                        engine_version=ENGINE_VERSION)
    session.add(acct)
    session.flush()
    anchor_identity(session, strategy_cls, strategy_identity)
    # D5: the availability rule is fixed at creation, in the account's first (append-only) event - never a config
    # field (the configuration stays a plain BacktestConfig) and never changed afterwards
    append_events(session, acct, [{"type": "account_created", "ts": None, "config": acct.config,
                                   "initial_cash": cfg.initial_capital, "availability_rule": INSTANT_V1,
                                   # engine 0.8.0: the execution rules are fixed at creation too (D5)
                                   "execution_rules": xr.DEFAULT_RULES_NEW_RUNS,
                                   # B4 F0.1: the implementation the account was created under (informational)
                                   "strategy_implementation": strategy_identity,
                                   # P7: the paper model, only when it is not the original one (equity_v0 = absent)
                                   **({"paper_model": pb.MULTI_ASSET_V1} if multi else {})}])
    return acct


def strategy_divergence(session: Session, acct: PaperAccount, cfg: BacktestConfig) -> dict | None:
    """The strategy now differs from the implementation the account recorded at creation: the comparison
    (``compare_identities``), which an advance logs and never refuses (an account goes on, like a rerun). None when it does
    not differ, or the account recorded none (created before this identity existed)."""
    created = session.scalar(select(PaperEvent.payload).where(PaperEvent.account_id == acct.id,
                                                              PaperEvent.type == "account_created")
                             .order_by(PaperEvent.seq).limit(1))
    comparison = compare_identities((created or {}).get("strategy_implementation"),
                                    implementation_identity(get_strategy_class(cfg.strategy)))
    return comparison if comparison["identical"] is False else None


def availability_rule(session: Session, acct: PaperAccount) -> str:
    """Point-in-time availability rule of an account (decision D5): the one recorded in its ``account_created``
    event (accounts created since engine 0.7.0: instant_v1); an account created before - whose event has none - stays
    on by_date_v0 FOREVER, so its decisions keep the rule they were taken under."""
    payload = session.scalar(select(PaperEvent.payload).where(PaperEvent.account_id == acct.id,
                                                              PaperEvent.type == "account_created")
                             .order_by(PaperEvent.seq).limit(1))
    rule = (payload or {}).get("availability_rule")
    return check_rule(rule) if rule is not None else BY_DATE_V0


def execution_rules(session: Session, acct: PaperAccount) -> str:
    """Execution rules of an account (``backtest.execution_rules``): the version recorded in its ``account_created``
    event (accounts created since engine 0.8.0: rules_v1); an account created before - whose event has none - stays
    on rules_v0 FOREVER (late entry cash_v0), like its availability rule (D5)."""
    payload = session.scalar(select(PaperEvent.payload).where(PaperEvent.account_id == acct.id,
                                                              PaperEvent.type == "account_created")
                             .order_by(PaperEvent.seq).limit(1))
    return xr.version_of_record({"version": v} if (v := (payload or {}).get("execution_rules")) else None)


def _traded_bars(asset, prov: pd.DataFrame) -> pd.DataFrame:
    """Provider bars on the basis actually traded that day (split adjustment undone). rules_v8: the canonical bars of a
    raw COTAHIST listing (``br_event_values`` in their attrs: the reconciled Brazilian event values applied) are on the
    provider basis like Yahoo's."""
    raw = ((asset.metadata_ or {}).get("price_basis") == "raw_unadjusted"
           and not prov.attrs.get("br_event_values"))
    splits = prov["split_ratio"].replace(0.0, 1.0)
    splits = splits[splits != 1.0]
    k = 1.0 if raw else cum_splits_after(prov.index, splits)
    out = pd.DataFrame({c: prov[c] * k for c in ("open", "high", "low", "close")}, index=prov.index)
    out["dividend"] = prov["dividends"].fillna(0.0) * k
    out["split"] = 1.0 if raw else prov["split_ratio"].replace(0.0, 1.0)
    return out


def advance(session: Session, account_id, until: date | None = None, data: MarketDataService | None = None) -> dict:
    acct = _get(session, account_id, lock=True)
    if acct.status != "active":
        raise ValidationError(f"Account is {acct.status}.")
    data = data or MarketDataService(session)
    cfg = BacktestConfig.model_validate(acct.config)
    yesterday = data.today - timedelta(days=1)         # only complete sessions
    end = min(until or yesterday, yesterday)
    last = pd.Timestamp(acct.last_bar) if acct.last_bar else None
    if end <= cfg.start_date or (last is not None and end <= last.date()):
        return {"account_id": str(acct.id), "bars": 0, "status": "up to date",
                "last_bar": last.isoformat() if last is not None else None}
    run_cfg = cfg.model_copy(update={"end_date": end})
    # rules_v10: an existing account never stops on, nor assumes, attributes without verifiable availability (strict reading)
    runner = BacktestRunner(session, data, availability_rule=availability_rule(session, acct),
                            execution_rules=execution_rules(session, acct), strict_attributes=True)
    warnings: list[dict] = []
    p = runner.prepare(run_cfg, False, warnings)
    idx = p.full_index[p.full_index >= pd.Timestamp(cfg.start_date, tz="UTC")]
    if last is not None:
        idx = idx[idx > last]
    if len(idx) == 0:
        return {"account_id": str(acct.id), "bars": 0, "status": "no new session",
                "last_bar": last.isoformat() if last is not None else None}
    multi = paper_model(session, acct) == pb.MULTI_ASSET_V1
    inst: dict[str, pb.Instrument] = {}
    pre_events: list[dict] = []
    if multi:       # P7: the engine's own arrays, in the account currency and real units
        traded, inst = _multi_bars(runner, p, run_cfg)
        conflict = bands_redeemable_conflict(cfg, inst, State.from_dict(acct.state))
        if conflict and not session.scalar(select(PaperEvent.seq).where(PaperEvent.account_id == acct.id,
                                                                       PaperEvent.type == "not_reconcilable").limit(1)):
            # audit L1: refused at creation, but the instrument became redeemable later (terms registered since): the account
            # goes on (never blocked) and says once that it may differ from the backtest from the redemption on
            pre_events = [{"type": "not_reconcilable", "ts": None, "code": "paper_bands_redeemable", "symbols": conflict,
                           "reason": "drift bands with an instrument redeemed inside the account (terms registered after the "
                                     "account was created): the backtest leaves the asset redeemed at the next bar out of the "
                                     "band test, paper cannot - paper = backtest is not guaranteed from its redemption on"}]
    else:
        # rules_v7: the accounting bars (stored bars + converted foreign-currency cash), the backtest's income input
        traded = {a.symbol: _traded_bars(a, runner.accounting_bars(a.symbol, p.frames)) for a in p.assets}
    rf_index = idx.insert(0, last) if last is not None else idx
    rf = runner._risk_free(run_cfg, rf_index, [])[0].reindex(idx).to_numpy()
    runner.warn_invalid_series(warnings)        # rules_v10: the series read so far, as a backtest says it
    years = np.asarray((rf_index[1:] - rf_index[:-1]) / pd.Timedelta(days=1), dtype=float) / 365.25
    years = years if last is not None else np.r_[0.0, years]
    financing = (1.0 + rf) * (1.0 + cfg.financing_spread) ** years - 1.0
    borrow = (1.0 + cfg.short_borrow_rate) ** years - 1.0
    rules = execution_rules(session, acct)
    s = settings_of(cfg, rules)
    if multi:
        extras = _multi_ledger_extras(runner, p, run_cfg) if s.ledger_accounting else {}
    else:
        extras = _ledger_extras(runner, p, run_cfg) if s.ledger_accounting else {}
    state = State.from_dict(acct.state)
    events: list[dict] = list(pre_events)
    navs = []
    fills = 0
    for i, t in enumerate(idx):
        bars = {sym: {k: float(v) for k, v in df.loc[t].items()} for sym, df in traded.items() if t in df.index}
        if extras:
            day = t.date().isoformat()
            for sym, b in bars.items():
                b.update((extras.get(sym) or {}).get(day) or {})
        if multi:
            try:
                ev = pb.process_bar_multi(state, t.isoformat(), bars, s, inst, rf=float(rf[i]),
                                          financing=float(financing[i]), borrow=float(borrow[i]))
            except pb.RedemptionValueMissing as exc:
                raise ValidationError(str(exc)) from None
        else:
            ev = process_bar(state, t.isoformat(), bars, s, rf=float(rf[i]), financing=float(financing[i]),
                             borrow=float(borrow[i]))
        fills += sum(1 for e in ev if e["type"] == "fill")
        navs.append(PaperNav(account_id=acct.id, ts=t.to_pydatetime(), cash=state.cash, equity=state.equity(),
                             positions=_json({k: v for k, v in state.qty.items() if abs(v) > 1e-12}),
                             closes=_json(dict(state.last_close))))
        row = p.targets.loc[t]
        rebalance = bool(p.schedule.loc[t]) if p.schedule is not None else False
        if multi:
            ev += pb.decide_multi(state, t.isoformat(), {k: float(v) for k, v in row.items()}, rebalance, s,
                                  maintenance_margin=cfg.maintenance_margin)
        else:
            ev += decide(state, t.isoformat(), {k: float(v) for k, v in row.items()}, rebalance, s)
        events += ev
    if warnings:
        events.append({"type": "data_warnings", "ts": idx[-1].isoformat(), "warnings": collapse_warnings(warnings)})
    # additive (policy 2026-10-09): the data tier of the bars this advance traded on, logged when it changes (a new
    # event type; no recorded event is rewritten)
    tier = data_tier(p.snapshot_assets, None, cfg.universe is not None and cfg.universe.type != "static",
                     membership_set=membership_set_of(cfg.universe), fx_conversions=p.fx_info)
    if tier != latest_data_tier(session, acct):
        events.append({"type": "data_tier", "ts": idx[-1].isoformat(), "data_tier": tier})
    divergence = strategy_divergence(session, acct, cfg)
    if divergence is not None:      # logged once per implementation (a new event type; no recorded event is rewritten)
        noted = session.scalar(select(PaperEvent.payload).where(PaperEvent.account_id == acct.id,
                                                                PaperEvent.type == "strategy_diverged")
                               .order_by(PaperEvent.seq.desc()).limit(1))
        if ((noted or {}).get("comparison") or {}).get("current") != divergence["current"]:
            events.append({"type": "strategy_diverged", "ts": idx[-1].isoformat(),
                           "comparison": divergence})
    append_events(session, acct, events)
    session.add_all(navs)
    acct.state = _json(state.to_dict())
    acct.last_bar = idx[-1].to_pydatetime()
    acct.updated_at = datetime.now(UTC)
    session.flush()
    return {"account_id": str(acct.id), "bars": len(idx), "from": idx[0].isoformat(), "to": idx[-1].isoformat(),
            "fills": fills, "equity": state.equity(), "cash": state.cash, "status": "advanced", "data_tier": tier,
            "strategy_diverged": divergence is not None}


def latest_data_tier(session: Session, acct: PaperAccount) -> dict | None:
    """The tier recorded by the account's last ``data_tier`` event (None when no advance logged one)."""
    payload = session.scalar(select(PaperEvent.payload).where(PaperEvent.account_id == acct.id,
                                                              PaperEvent.type == "data_tier")
                             .order_by(PaperEvent.seq.desc()).limit(1))
    return (payload or {}).get("data_tier")


def account_data_tier(session: Session, acct: PaperAccount) -> dict | None:
    """Data tier of an account: the last recorded one (``data_tier`` event); for an account not advanced since the
    event existed, DERIVED (``derived: true``) from the primary provider of the listings its symbols resolve to
    today over the account's window (complements of missing sessions are not known without an advance)."""
    recorded = latest_data_tier(session, acct)
    if recorded is not None:
        return recorded
    cfg = acct.config or {}
    try:
        period = (date.fromisoformat(cfg["start_date"]), date.fromisoformat(cfg["end_date"]))
    except (KeyError, TypeError, ValueError):
        period = None
    records = []
    for sym in cfg.get("assets") or []:
        try:
            a = repo.get_asset_by_symbol(session, sym, period=period) if period else repo.get_asset_by_symbol(
                session, sym)
        except Exception:  # noqa: BLE001 - an unresolvable symbol is simply not counted (no provider is guessed)
            a = None
        if a is not None:
            records.append({"symbol": sym, "provider": a.provider.code if a.provider is not None else None,
                            "complemented": [], "crosscheck": []})
    universe = cfg.get("universe") or None
    return data_tier(records, None, bool(universe) and universe.get("type", "dynamic") != "static", derived=True)


def place_order(session: Session, account_id, symbol: str, quantity: float, limit: float | None,
                tif: str, note: str | None = None) -> dict:
    acct = _get(session, account_id, lock=True)
    cfg = BacktestConfig.model_validate(acct.config)
    symbol = symbol.upper()
    if symbol not in cfg.assets:
        raise ValidationError(f"{symbol} is not an asset of this account.")
    if acct.last_bar is None:
        raise ValidationError("Advance the account at least once: an order is decided after a processed close and "
                              "fills on the next bar.")
    if not quantity:
        raise ValidationError("Quantity must be non-zero (positive buys, negative sells).")
    if tif not in ("DAY", "GTC"):
        raise ValidationError("tif must be DAY or GTC.")
    if limit is not None and limit <= 0:
        raise ValidationError("Limit price must be positive.")
    state = State.from_dict(acct.state)
    if paper_model(session, acct) == pb.MULTI_ASSET_V1:      # P7: redeemed / matured / halted / whole units (audit M4, M5)
        why = pb.manual_order_refusal(state, symbol, float(quantity), settings_of(cfg))
        if why:
            raise ValidationError(why)
    held = state.qty.get(symbol, 0.0)
    if quantity < 0 and held + quantity < -1e-9:
        raise ValidationError(f"Selling {-quantity:g} of {symbol} would open a short position (held {held:g}); "
                              "manual short selling is not allowed.")
    order, ev = new_order(state, state.last_ts, symbol, "manual", quantity=float(quantity), limit=limit, tif=tif,
                          note=note)
    state.pending.append(order)
    acct.state = _json(state.to_dict())
    append_events(session, acct, [ev])
    return order


def cancel_order(session: Session, account_id, order_id: int) -> dict:
    acct = _get(session, account_id, lock=True)
    state = State.from_dict(acct.state)
    o = next((x for x in state.pending if x["id"] == order_id), None)
    if o is None:
        raise ValidationError(f"Order {order_id} is not pending.")
    if o["source"] == pb.FORCED or state.halted is not None:
        # audit M1: the liquidation of a halted account is not optional (the engine's rule): a cancelled forced order would
        # leave positions that are never decided again
        raise ValidationError(f"paper_forced_order: order {order_id} is a forced liquidation of a halted account (trading "
                              "stopped): it cannot be cancelled.")
    state.pending.remove(o)
    acct.state = _json(state.to_dict())
    append_events(session, acct, [{"type": "order_cancelled", "ts": state.last_ts, "order_id": order_id,
                                   "symbol": o["symbol"], "reason": "cancelled by the user"}])
    return {"order_id": order_id, "status": "cancelled"}


def delete_account(session: Session, account_id) -> None:
    _get(session, account_id)
    session.execute(delete(PaperAccount).where(PaperAccount.id == account_id))


# --- reconciliation ------------------------------------------------------------------------

def replay_book(initial_cash: float, events) -> tuple[float, dict[str, float]]:
    """Cash and quantities rebuilt ONLY from the event log (``(type, payload)`` in ``seq`` order): the check "book =
    event log". P7 (multi_asset_v1): ``coupon`` / ``variation_margin`` are cash, a ``redemption`` turns the position into
    its amount, a futures fill (``margined``) moves cash only by its costs."""
    cash, qty = initial_cash, {}
    for kind, p in events:
        if kind in ("interest", "financing", "borrow_fee", "dividend", "dividend_paid"):
            cash += p["amount"]
        elif kind in ("coupon", "variation_margin"):       # P7 (multi_asset_v1)
            cash += p["amount"]
        elif kind == "redemption":                         # P7: a bond's redemption / a contract's final settlement
            cash += p["amount"]
            qty[p["symbol"]] = 0.0
        elif kind == "fill" and p.get("margined"):         # P7: a futures fill moves cash only by its costs
            sign = 1.0 if p["side"] == "buy" else -1.0
            cash -= sign * p["quantity"] * (p["fill_price"] - p["ref_price"]) * p["multiplier"] + p["commission"]
            qty[p["symbol"]] = qty.get(p["symbol"], 0.0) + sign * p["quantity"]
        elif kind == "split":
            qty[p["symbol"]] = qty.get(p["symbol"], 0.0) * p["ratio"]
        elif kind == "stock_dividend":            # rules_v7
            qty[p["symbol"]] = qty.get(p["symbol"], 0.0) * p["factor"]
        elif kind == "cash_in_lieu":              # rules_v7
            cash += p["amount"]
            qty[p["symbol"]] = qty.get(p["symbol"], 0.0) - p["quantity"]
        elif kind == "fill":
            sign = 1.0 if p["side"] == "buy" else -1.0
            cash -= sign * p["quantity"] * p["fill_price"] + p["commission"]
            qty[p["symbol"]] = qty.get(p["symbol"], 0.0) + sign * p["quantity"]
    return cash, qty


def reconcile(session: Session, account_id, data: MarketDataService | None = None, tolerance: float = 1e-6) -> dict:
    """(1) the saved book equals the book rebuilt from the event log; (2) every NAV equals cash +
    positions x the closes it used; (3) the account equals a backtest of the same configuration
    over the same bars (divergence expected after manual orders or data revisions, and said so);
    (4) prices used at fill time vs the data stored now (revisions)."""
    acct = _get(session, account_id)
    cfg = BacktestConfig.model_validate(acct.config)
    events = session.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id)
                             .order_by(PaperEvent.seq)).all()
    out: dict = {"account_id": str(acct.id), "events": len(events), "checks": []}

    def check(name: str, ok: bool, detail: str, **extra):
        out["checks"].append({"check": name, "ok": bool(ok), "detail": detail, **_json(extra)})

    # 1. replay the log
    seqs = [e.seq for e in events]
    check("event sequence", seqs == list(range(1, len(seqs) + 1)), f"{len(seqs)} events, contiguous numbering")
    cash, qty = replay_book(acct.initial_cash, ((e.type, e.payload) for e in events))
    state = State.from_dict(acct.state)
    qty_diff = {k: qty.get(k, 0.0) - state.qty.get(k, 0.0) for k in set(qty) | set(state.qty)}
    ok = (abs(cash - state.cash) <= tolerance * max(1.0, abs(state.cash))
          and all(abs(v) < 1e-6 for v in qty_diff.values()))
    check("book = event log", ok, f"cash rebuilt {cash:,.2f} vs saved {state.cash:,.2f}",
          quantity_differences={k: v for k, v in qty_diff.items() if abs(v) >= 1e-6})

    navs = session.scalars(select(PaperNav).where(PaperNav.account_id == acct.id).order_by(PaperNav.ts)).all()
    # rules_v7: income receivables (accrued, not yet paid) are part of each NAV - rebuilt from the event log
    flows = sorted((pd.Timestamp(e.payload.get("ts") or e.ts), e.payload["amount"] if e.type == "dividend_accrued"
                    else -e.payload["amount"]) for e in events if e.type in ("dividend_accrued", "dividend_paid"))

    def receivable_at(t) -> float:
        return float(sum(a for ts_, a in flows if ts_ <= pd.Timestamp(t)))
    fut = state.futures            # P7: futures add only their settled margin (already in cash) - empty for equity_v0
    bad = [n.ts.isoformat() for n in navs
           if abs(n.cash + sum(q * n.closes.get(k, 0.0) for k, q in n.positions.items() if k not in fut)
                  + (receivable_at(n.ts) if flows else 0.0) - n.equity)
           > tolerance * max(1.0, abs(n.equity))]
    check("NAV identity", not bad, f"{len(navs)} daily NAVs = cash + positions x closes"
          + (" (futures: settled daily in cash)" if fut else "")
          + (" + income receivables" if flows else ""), failures=bad[:10])
    fills = session.scalars(select(PaperFill).where(PaperFill.account_id == acct.id)).all()
    if not navs:
        out["status"] = "nothing processed yet"
        return out

    # 3. versus the backtest
    manual = sorted(f.ts for f in fills if f.source == "manual")
    data = data or MarketDataService(session)
    bt_cfg = cfg.model_copy(update={"end_date": navs[-1].ts.date(), "name": None})
    try:
        # a check of an existing account, never a new run: it is not refused by the strategy version gate
        bt = BacktestRunner(session, data, availability_rule=availability_rule(session, acct),
                            execution_rules=execution_rules(session, acct),
                            enforce_strategy_version=False, strict_attributes=True).run(bt_cfg, persist=False)
        eq = bt.engine.timeseries["equity"]
        nav = pd.Series({pd.Timestamp(n.ts): n.equity for n in navs})
        common = nav.index.intersection(eq.index)
        diff = (nav.reindex(common) - eq.reindex(common)).abs() / eq.reindex(common).abs().clip(lower=1.0)
        first = diff[diff > 1e-6]
        cause = None
        if manual:
            cause = f"manual orders from {manual[0].date()} change the book (expected divergence)"
        elif len(first) and any(e.type == "not_reconcilable" for e in events):
            cause = "the account logged not_reconcilable (drift bands with an instrument redeemed inside the account)"
        elif len(first):
            cause = "data revised after the paper decisions, or a rule difference - see the revisions below"
        check("paper = backtest", first.empty, f"{len(common)} common bars, max relative difference "
              f"{float(diff.max()) if len(diff) else 0:.2e}", first_divergence=first.index[0].isoformat()
              if len(first) else None, cause=cause, backtest_final_equity=float(eq.iloc[-1]),
              paper_final_equity=float(nav.iloc[-1]))
    except Exception as exc:  # noqa: BLE001 - reported, never hidden
        check("paper = backtest", False, f"backtest could not run: {exc}")

    # 4. prices used at fill time vs data stored now
    field_ = "open" if cfg.execution.value == "next_open" else "close"
    revised = []
    if paper_model(session, acct) == pb.MULTI_ASSET_V1:
        # P7: the account-currency bars rebuilt from today's stored data (``_multi_bars``); a fill at a published quote is
        # compared with the quote of its side (ask for a buy, bid for a sell)
        try:
            runner = BacktestRunner(session, data, availability_rule=availability_rule(session, acct),
                                    execution_rules=execution_rules(session, acct), enforce_strategy_version=False,
                                    strict_attributes=True)
            rebuilt, _ = _multi_bars(runner, runner.prepare(bt_cfg, False, []), bt_cfg)
            for f in fills:
                tb, t = rebuilt.get(f.symbol), pd.Timestamp(f.ts)
                if tb is None or t not in tb.index:
                    continue
                q = tb.loc[t].get("ask" if f.side == "buy" else "bid")
                ref = float(q) if q is not None and q == q and q > 0 else float(tb.loc[t, field_])
                if abs(ref - f.ref_price) > 1e-6 * max(1.0, abs(f.ref_price)):
                    revised.append({"symbol": f.symbol, "ts": t.isoformat(), "used": f.ref_price, "stored_now": ref})
            check("fill prices vs stored data", not revised,
                  f"{len(fills)} fills checked against today's stored data in the account currency ({field_}, or the "
                  "published quote of the fill's side)", revisions=revised[:20])
        except Exception as exc:  # noqa: BLE001 - reported, never hidden
            check("fill prices vs stored data", False, f"stored data could not be rebuilt: {exc}")
        out["status"] = "ok" if all(c["ok"] for c in out["checks"]) else "differences found"
        return out
    for sym in sorted({f.symbol for f in fills}):
        a = repo.get_asset_by_symbol(session, sym, period=(bt_cfg.start_date, bt_cfg.end_date))   # = the backtest's
        prov = data.get_bars(a, cfg.frequency, navs[0].ts.date() - timedelta(days=5), navs[-1].ts.date(),
                             **xr.bar_load_rules(execution_rules(session, acct)))
        tb = _traded_bars(a, prov)
        for f in (x for x in fills if x.symbol == sym):
            t = pd.Timestamp(f.ts)
            if t in tb.index and abs(tb.loc[t, field_] - f.ref_price) > 1e-6 * max(1.0, f.ref_price):
                revised.append({"symbol": sym, "ts": t.isoformat(), "used": f.ref_price,
                                "stored_now": float(tb.loc[t, field_])})
    check("fill prices vs stored data", not revised,
          f"{len(fills)} fills checked against today's stored {field_} prices (bid/ask fills are not compared)",
          revisions=revised[:20])
    out["status"] = "ok" if all(c["ok"] for c in out["checks"]) else "differences found"
    return out
