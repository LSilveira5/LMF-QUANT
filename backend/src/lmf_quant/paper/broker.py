"""Paper broker: incremental, event-sourced portfolio accounting (pure, no I/O).

Decoupled from the historical engine (backtest/engine.py) but built to the SAME rules, so a
paper account and a backtest of the same configuration over the same bars must agree (the
reconciliation checks it). Units are real shares at the prices actually traded: splits
multiply the quantity on their effective bar, cash dividends are paid on the ex-date to the
quantity held at the previous close (the backtest equivalent is ``price_adjustment =
cash_income`` with whole shares).

Flow per bar t (``process_bar``), then decision at its close (``decide``):

1. carry of (t-1, t] on the book held at the previous close: positive cash earns the risk-free
   return (short proceeds only ``short_rebate`` x rf), negative cash pays financing, short
   positions pay the borrow fee;
2. corporate actions: split ratio r at t -> quantity x r; dividend d per share with ex-date t ->
   cash += quantity x d;
3. execution of orders decided at an EARLIER bar, sells first: market orders at the open
   (``next_open``) or close (``next_close``) of t, or at the published ask/bid, moved against the
   trader by the slippage; commission = rate x notional + fixed fee; strategy orders are
   TARGET-VALUE orders sized at the fill price in whole (or fractional) shares; buys are cut to
   the cash available when leverage is not allowed; limit orders (manual, quantity) fill when
   the bar's range reaches the limit, at the better of open and limit (plus slippage, capped at
   the limit); DAY orders expire at the end of the bar, GTC orders stay; accounts on rules_v11 (``Settings.slippage_side``,
   B4.2c, the engine's rule) do not send a target order whose quantity sized at the slipped price has the other sign than the
   side the slippage was applied for (``order_done``, reason "side not defined after slippage (rules_v11)");
4. mark to market at the close (last known close for a symbol without a bar);
5. ``decide``: target weights known at the close of t become target values x equity; a symbol
   is ordered when its target changed, when it drifted beyond ``rebalance_threshold``, or - with
   ``full_rebalance_on_change`` / on scheduled rebalance bars - to bring every position back to
   target (gaps below MIN_REBALANCE of equity are ignored), as in the engine; with drift bands (B4.2b, opt-in) a weight or
   group total that left its band triggers that full rebalance (``portfolio.bands``: the engine's rule, one function).

Every state change returns an event (dict) for the append-only log.

Accounts on execution rules rules_v7 (``Settings.ledger_accounting``; B3.6.5, same rules as ``backtest/engine.py``):
a dividend whose bar carries a payment plan (``dividend_pay`` = [[share, payment date ISO]]) is ACCRUED on the ex-date
(``dividend_accrued``: an income receivable inside equity, a payable for a short) and paid on its payment date
(``dividend_paid``, settled right after the carry of the first bar dated on / after it); without a plan it is cash on
the ex-date as before. A stock dividend the prices do not carry (``stock_factor``) multiplies the quantity after the
dividend (``stock_dividend``), and with whole shares the fraction a split / stock dividend CREATES (whole shares before x
ratio) is paid at the bar's open (``cash_in_lieu``) before any fill.

P7 (paper model ``multi_asset_v1``, recorded per account): ``process_bar_multi`` / ``decide_multi`` at the end of this module -
bonds (executable quotes, coupons, redemption at maturity), synthetic rate assets, futures contracts (multiplier, daily variation
margin, final settlement), listings in another currency, maintenance margin / ruin - beside the functions above, which every
``equity_v0`` account keeps unchanged.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from lmf_quant.portfolio import bands

EPS = 1e-12
MIN_REBALANCE = 0.001        # same tolerance as backtest/engine.py


@dataclass(frozen=True)
class Settings:
    commission: float
    slippage: float
    fixed_fee: float = 0.0
    execution: str = "next_open"            # next_open | next_close
    fractional_shares: bool = False
    max_leverage: float = 1.0
    rebalance_threshold: float | None = None
    interest_on_cash: bool = True
    full_rebalance_on_change: bool = True
    short_rebate: float = 0.0
    ledger_accounting: bool = False          # rules_v7: receivables, stock dividends, cash in lieu
    # B4.2b P5 drift bands (portfolio.bands, the engine's rule): None / () = off. drift_groups: ((member symbols, band), ...)
    drift_band: float | None = None
    drift_groups: tuple = ()
    # B4.2c: the slippage side rule of the account's execution rules (``backtest.execution_rules.slippage_side``; the engine's
    # constants). reference_v0 = accounts on rules_v0..v10, unchanged; sized_side_v1 = rules_v11
    slippage_side: str = "reference_v0"


SIZED_SIDE_V1 = "sized_side_v1"
SIDE_UNDEFINED_REASON = "side not defined after slippage (rules_v11)"


@dataclass
class State:
    cash: float
    qty: dict[str, float] = field(default_factory=dict)
    last_close: dict[str, float] = field(default_factory=dict)
    prev_target: dict[str, float] = field(default_factory=dict)
    pending: list[dict] = field(default_factory=list)
    last_ts: str | None = None
    next_order: int = 1
    receivables: list = field(default_factory=list)   # rules_v7: [symbol, amount, payment date ISO, ex ts]
    # P7 (paper model multi_asset_v1 only; empty / None otherwise and then absent from the saved state):
    futures: dict[str, float] = field(default_factory=dict)    # margined symbol -> multiplier (daily variation margin)
    basis: dict[str, float] = field(default_factory=dict)      # futures: last settlement price, CONTRACT currency
    redeemed: dict[str, str] = field(default_factory=dict)     # symbol -> ts of its redemption (maturity / last trade)
    matured: dict[str, str] = field(default_factory=dict)      # bond whose maturity had no session: symbol -> maturity
    halted: dict | None = None                                 # ruin / maintenance margin: trading stopped (engine rule)

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d["receivables"]:
            d.pop("receivables")          # an account without receivables keeps its saved state byte for byte
        for k in ("futures", "basis", "redeemed", "matured", "halted"):      # P7: idem for accounts that never use them
            if not d[k]:
                d.pop(k)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> State:
        return cls(**d)

    def equity(self) -> float:
        # futures add nothing beyond the variation margin already settled into cash (``futures`` is empty for every
        # equity_v0 account: the sum is then the original one, term by term)
        eq = self.cash + sum(q * self.last_close.get(s, 0.0) for s, q in self.qty.items() if s not in self.futures)
        if self.receivables:
            eq += sum(r[1] for r in self.receivables)
        return eq

    def receivable(self) -> float:
        return float(sum(r[1] for r in self.receivables))

    def position_value(self, s: str) -> float:
        return self.qty.get(s, 0.0) * self.last_close.get(s, 0.0)

    def exposure(self, s: str) -> float:
        """Exposure of a position in the account currency: the notional (contracts x price x multiplier) for a future, the
        market value otherwise - what the engine's weights divide by equity."""
        return self.position_value(s) * self.futures.get(s, 1.0)

    def market_value(self, s: str) -> float:
        """What the position adds to equity: 0 for a future (settled daily into cash), the market value otherwise."""
        return 0.0 if s in self.futures else self.position_value(s)


def _ev(kind: str, ts: str, **data) -> dict:
    return {"type": kind, "ts": ts, **data}


def new_order(state: State, ts: str, symbol: str, source: str, *, target_value: float | None = None,
              quantity: float | None = None, limit: float | None = None, tif: str = "DAY",
              note: str | None = None) -> tuple[dict, dict]:
    """A pending order decided at ``ts`` (it can only fill on a later bar)."""
    order = {"id": state.next_order, "symbol": symbol, "source": source, "decided_ts": ts,
             "kind": "target" if target_value is not None else "quantity", "target_value": target_value,
             "quantity": quantity, "limit": limit, "tif": tif, "note": note}
    state.next_order += 1
    return order, _ev("order_created", ts, order=dict(order))


def _order_qty(state: State, target_value: float, price: float, symbol: str, s: Settings) -> float:
    held = state.qty.get(symbol, 0.0)
    if target_value == 0.0:
        return -held
    if s.fractional_shares:
        return target_value / price - held
    traded = target_value / price - held
    return float(math.trunc(traded + (1e-9 if traded > 0 else -1e-9)))


def process_bar(state: State, ts: str, bars: dict[str, dict], s: Settings, rf: float = 0.0,
                financing: float | None = None, borrow: float = 0.0) -> list[dict]:
    """Carry, corporate actions and fills of bar ``ts``; then mark to market. ``bars``:
    symbol -> {open, high, low, close, dividend, split, bid?, ask?} (traded units); a symbol
    without a bar is absent."""
    events: list[dict] = []
    fin = rf if financing is None else financing
    # 1. carry on the previous close's book
    if state.last_ts is not None:
        vals = {k: state.position_value(k) for k in state.qty}
        short_mv = -sum(v for v in vals.values() if v < 0)
        interest = financing_cost = 0.0
        if state.cash > 0 and s.interest_on_cash:
            collateral = min(state.cash, short_mv)
            interest = (state.cash - collateral) * rf + collateral * rf * s.short_rebate
        elif state.cash < 0:
            financing_cost = state.cash * fin
        borrow_fee = -short_mv * borrow
        for kind, amount in (("interest", interest), ("financing", financing_cost), ("borrow_fee", borrow_fee)):
            if amount != 0.0:
                state.cash += amount
                events.append(_ev(kind, ts, amount=amount))
    # 1a. income receivables due (rules_v7)
    if state.receivables:
        day = ts[:10]
        due = [r for r in state.receivables if r[2] <= day]
        if due:
            state.receivables = [r for r in state.receivables if r[2] > day]
            for sym, amount, pay, ex_ts in due:
                state.cash += amount
                events.append(_ev("dividend_paid", ts, symbol=sym, amount=amount, payment_date=pay, ex_ts=ex_ts))
    # 2. corporate actions
    for sym, b in bars.items():
        q0 = state.qty.get(sym, 0.0)                 # before the bar's events (cash in lieu: whole shares x ratio)
        ratio = b.get("split") or 1.0
        if ratio != 1.0 and abs(state.qty.get(sym, 0.0)) > EPS:
            before = state.qty[sym]
            state.qty[sym] = before * ratio
            events.append(_ev("split", ts, symbol=sym, ratio=ratio, quantity_before=before,
                              quantity_after=state.qty[sym]))
        if ratio != 1.0 and sym in state.last_close:
            state.last_close[sym] /= ratio          # previous close on the post-split basis
        d = b.get("dividend") or 0.0
        if d and abs(state.qty.get(sym, 0.0)) > EPS:
            amount = state.qty[sym] * d
            plan = b.get("dividend_pay") if s.ledger_accounting else None
            if not plan:
                state.cash += amount
                events.append(_ev("dividend", ts, symbol=sym, quantity=state.qty[sym], per_share=d, amount=amount))
            else:
                for share, pay in plan:
                    part = amount * float(share)
                    if pay <= ts[:10]:
                        state.cash += part
                        events.append(_ev("dividend", ts, symbol=sym, quantity=state.qty[sym], per_share=d * share,
                                          amount=part))
                    else:
                        state.receivables.append([sym, part, pay, ts])
                        events.append(_ev("dividend_accrued", ts, symbol=sym, quantity=state.qty[sym],
                                          per_share=d * share, amount=part, payment_date=pay))
        f = b.get("stock_factor") or 1.0
        if s.ledger_accounting and f != 1.0 and abs(state.qty.get(sym, 0.0)) > EPS:
            before = state.qty[sym]
            state.qty[sym] = before * f
            events.append(_ev("stock_dividend", ts, symbol=sym, factor=f, quantity_before=before,
                              quantity_after=state.qty[sym]))
        if (s.ledger_accounting and not s.fractional_shares and (ratio != 1.0 or f != 1.0)
                and abs(state.qty.get(sym, 0.0)) > EPS):
            q = state.qty[sym]
            whole = math.trunc(q0 + (1e-9 if q0 > 0 else -1e-9))
            after = whole * ratio * f
            frac = after - math.trunc(after + (1e-9 if after > 0 else -1e-9))     # created by the event only
            px = b.get("open") if b.get("open") is not None and b.get("open") == b.get("open") and b["open"] > 0                 else b.get("close")
            if abs(frac) > 1e-9 and px is not None and px > 0:
                state.cash += frac * px
                state.qty[sym] = q - frac
                events.append(_ev("cash_in_lieu", ts, symbol=sym, quantity=frac, price=px, amount=frac * px))
    # 3. execution (sells first)
    field_ = "open" if s.execution == "next_open" else "close"
    ready, keep = [], []
    for o in state.pending:
        b = bars.get(o["symbol"])
        px = b.get(field_) if b else None
        if o["decided_ts"] < ts and px is not None and px > 0:
            ready.append(o)
        else:
            keep.append(o)

    def delta_value(o):
        px = bars[o["symbol"]][field_]
        if o["kind"] == "target":
            return o["target_value"] - state.qty.get(o["symbol"], 0.0) * px
        return o["quantity"] * px

    ready.sort(key=delta_value)
    for o in ready:
        sym, b = o["symbol"], bars[o["symbol"]]
        ref = float(b[field_])
        side = 1.0 if delta_value(o) > 0 else -1.0
        quote = b.get("ask") if side > 0 else b.get("bid")
        if quote is not None and quote == quote and quote > 0:
            ref = float(quote)
        fill = ref * (1 + s.slippage * side)
        if o["limit"] is not None:          # manual limit order: reachable in the bar's range?
            lim = float(o["limit"])
            reach = b["low"] <= lim if side > 0 else b["high"] >= lim
            if not reach:
                if o["tif"] == "GTC":
                    keep.append(o)
                else:
                    events.append(_ev("order_expired", ts, order_id=o["id"], symbol=sym, reason="limit not reached"))
                continue
            base = min(ref, lim) if side > 0 else max(ref, lim)
            fill = min(base * (1 + s.slippage), lim) if side > 0 else max(base * (1 - s.slippage), lim)
        delta = (_order_qty(state, o["target_value"], fill, sym, s) if o["kind"] == "target"
                 else float(o["quantity"]))
        if abs(delta) <= EPS:
            events.append(_ev("order_done", ts, order_id=o["id"], symbol=sym, reason="already at target"))
            continue
        if s.slippage_side == SIZED_SIDE_V1 and o["kind"] == "target" and delta * side < 0:
            # rules_v11: the quantity sized at the slipped price contradicts the side the slippage was applied for (the engine's
            # rule): not sent - filled, it would trade on the favourable side of the reference
            events.append(_ev("order_done", ts, order_id=o["id"], symbol=sym, reason=SIDE_UNDEFINED_REASON))
            continue
        cut = None
        if delta > 0 and s.max_leverage <= 1.0 + 1e-12:
            per_share = fill * (1 + s.commission)
            affordable = max(state.cash - s.fixed_fee, 0.0) / per_share
            if not s.fractional_shares:
                affordable = math.floor(affordable + 1e-9)
            if delta > affordable + 1e-9:
                cut = {"requested": delta, "filled": affordable}
                delta = affordable
            if delta <= EPS:
                events.append(_ev("order_rejected", ts, order_id=o["id"], symbol=sym, reason="insufficient cash"))
                continue
        notional = abs(delta) * fill
        commission = s.commission * notional + s.fixed_fee
        state.cash -= delta * fill + commission
        state.qty[sym] = state.qty.get(sym, 0.0) + delta
        events.append(_ev("fill", ts, order_id=o["id"], symbol=sym, side="buy" if delta > 0 else "sell",
                          quantity=abs(delta), ref_price=ref, fill_price=fill, commission=commission,
                          slippage_cost=abs(delta * (fill - ref)), source=o["source"],
                          cash_limited=cut))
    state.pending = keep
    # 4. mark to market
    for sym, b in bars.items():
        if b.get("close") is not None and b["close"] > 0:
            state.last_close[sym] = float(b["close"])
    state.last_ts = ts
    mark = {"cash": state.cash, "equity": state.equity(),
            "positions": {k: v for k, v in state.qty.items() if abs(v) > EPS}}
    if state.receivables:
        mark["receivable"] = state.receivable()
    events.append(_ev("mark", ts, **mark))
    return events


def decide(state: State, ts: str, targets: dict[str, float], rebalance: bool, s: Settings) -> list[dict]:
    """Strategy orders from the target weights known at the close of ``ts``."""
    equity = state.equity()
    if equity <= 0:
        return [_ev("decision_skipped", ts, reason=f"equity {equity:,.2f} <= 0")]
    w = {k: float(v) for k, v in targets.items() if v == v}
    gross = sum(abs(v) for v in w.values())
    events: list[dict] = []
    if gross > s.max_leverage + 1e-9:
        w = {k: v * s.max_leverage / gross for k, v in w.items()}
        events.append(_ev("targets_scaled", ts, gross=gross, max_leverage=s.max_leverage))
    symbols = sorted(set(w) | set(state.prev_target) | {k for k, q in state.qty.items() if abs(q) > EPS})
    any_changed = (s.full_rebalance_on_change and any(abs(w.get(k, 0.0) - state.prev_target.get(k, 0.0)) > EPS
                                                      for k in symbols)) or rebalance
    band_breach = False
    if (s.drift_band is not None or s.drift_groups) and not any_changed:
        # B4.2b: the engine's rule (portfolio.bands) on the weights known at this close, tradable symbols only
        tradable = [k for k in symbols if (state.last_close.get(k) or 0.0) > 0]
        pos = {k: i for i, k in enumerate(tradable)}
        groups = tuple((tuple(pos[k] for k in members if k in pos), band) for members, band in s.drift_groups)
        # ...only where the asset's own corrective order would exist under this account's sizing (audit MEDIUM-1)
        can = [bands.corrective(w.get(k, 0.0) * equity - state.position_value(k), equity,
                                _order_qty(state, w.get(k, 0.0) * equity, state.last_close[k], k, s)) for k in tradable]
        band_breach = bands.breach([state.position_value(k) / equity for k in tradable], [w.get(k, 0.0) for k in tradable],
                                   s.drift_band, groups, can)
        any_changed = band_breach
    strategy_pending = {o["symbol"]: o for o in state.pending if o["source"] == "strategy"}
    decision = _ev("decision", ts, equity=equity, targets=w, rebalance=bool(rebalance))
    events.append(decision)
    created = len(events)
    for k in symbols:
        tw = w.get(k, 0.0)
        price = state.last_close.get(k)
        if price is None or not price > 0:
            continue
        changed = abs(tw - state.prev_target.get(k, 0.0)) > EPS
        drifted = (s.rebalance_threshold is not None
                   and abs(state.position_value(k) / equity - tw) > s.rebalance_threshold)
        collateral = any_changed and not (changed or drifted)
        if collateral and abs(tw * equity - state.position_value(k)) < MIN_REBALANCE * equity:
            collateral = False
        if changed or drifted or collateral:
            target_value = tw * equity
            if abs(_order_qty(state, target_value, price, k, s)) > EPS or changed:
                if k in strategy_pending:                       # a newer decision replaces it
                    state.pending.remove(strategy_pending[k])
                    events.append(_ev("order_replaced", ts, order_id=strategy_pending[k]["id"], symbol=k))
                order, ev = new_order(state, ts, k, "strategy", target_value=target_value)
                state.pending.append(order)
                events.append(ev)
            elif k in strategy_pending:
                state.pending.remove(strategy_pending[k])
                events.append(_ev("order_cancelled", ts, order_id=strategy_pending[k]["id"], symbol=k,
                                  reason="no trade needed any more"))
        state.prev_target[k] = tw
    if band_breach and any(e["type"] == "order_created" for e in events[created:]):
        decision["band_breach"] = True          # a band bar is flagged only when it produced an order (as the engine counts)
    return events


# --- P7: paper model multi_asset_v1 (bonds incl. Tesouro Direto, synthetic rate assets, futures contracts, listings in
# another currency). A NEW path beside process_bar / decide (which equity_v0 accounts keep, byte for byte): the same rules,
# ordered as ``backtest/engine.py`` orders them, on bars already in the ACCOUNT currency and on the traded basis (the
# service builds them from the engine's own input arrays, so "paper = backtest" holds for every kind). ------------------

EQUITY_V0 = "equity_v0"
MULTI_ASSET_V1 = "multi_asset_v1"
FORCED = "forced"                      # source of the liquidation orders after a halt (the engine's forced orders)
REDEEMED_REASON = "redeemed"
# stable codes of the multi_asset_v1 refusals (prefix of the message, "<code>: ..."; the UI translates by code)
MANUAL_LEVERAGE_CODE = "paper_manual_leverage"
MANUAL_FRACTION_CODE = "paper_manual_fraction"


def manual_order_refusal(state: State, symbol: str, quantity: float, s: Settings) -> str | None:
    """multi_asset_v1 checks of a manual order before it is logged (audit M1 / M4 / M5): None when acceptable."""
    if symbol in state.redeemed:
        return f"paper_redeemed: {symbol} was redeemed on {state.redeemed[symbol][:10]}: it cannot be traded any more."
    if symbol in state.matured:
        return (f"paper_matured: {symbol} matured on {state.matured[symbol]} (no session that day, so it was not redeemed, as "
                "in the backtest): it cannot be traded any more.")
    if state.halted is not None:
        return f"paper_halted: trading stopped on {state.halted['ts'][:10]} ({state.halted['reason']}): no new order."
    if not s.fractional_shares and abs(quantity - round(quantity)) > 1e-9:
        return (f"{MANUAL_FRACTION_CODE}: {symbol}: {quantity:g} is not a whole number of units (shares / bonds / contracts) "
                "and this account trades whole units.")
    return None


@dataclass(frozen=True)
class Instrument:
    """Static facts of an asset of a multi_asset_v1 account, read from the register as the backtest reads them."""
    kind: str = "equity"                 # equity | fixed_income | synthetic | future
    multiplier: float = 1.0              # units per contract (futures); 1 otherwise
    margined: bool = False               # futures: daily variation margin, cash moves only by the margin and the costs
    redeem_on: str | None = None         # ISO date of the bar on which the position is converted to cash
    redeem_reason: str | None = None     # "maturity" (bond) | "last_trade_date" (futures contract: final settlement)
    # when the redemption happens on its bar (audit H1): "open" = before execution (the engine's step 1c: a bond at its maturity
    # bar; a contract whose delisting the register records - the backtest converts it at the start of its last bar); "close" =
    # after the close settlement (a contract the register does not record as delisted: the backtest still fills orders on its
    # last trade date and never settles it; paper settles it after that close, the margin having stopped there)
    redeem_at: str = "open"
    # V12 (rules_v12 accounts, ``maturity_redemption`` = next_bar_v1): a bond whose maturity date has no bar is redeemed on the
    # first bar on / after it at ``redeem_value`` (the value due at maturity, account currency, ``backtest.maturity``) - None =
    # not in the data (``redemption_missing``, as before). "exact_v0" = accounts on rules_v0..v11 (only the maturity date itself)
    maturity_rule: str = "exact_v0"
    redeem_value: float | None = None


_PLAIN = Instrument()
MATURITY_NEXT_BAR_V1 = "next_bar_v1"


class RedemptionValueMissing(ValueError):
    """The bar of a redemption has no close of the instrument itself (the engine would book NaN cash)."""


def _finite_pos(x) -> bool:
    return x is not None and x == x and x > 0


def _settle(state: State, sym: str, price: float, fx: float, mult: float) -> float:
    """Variation margin of futures position ``sym`` at ``price`` (account currency, converted at ``fx``): contracts x
    (price - basis) x multiplier in the CONTRACT currency, then converted (the engine's ``settle``)."""
    local = price / fx
    q = state.qty.get(sym, 0.0)
    vm = q * (local - state.basis[sym]) * mult * fx if abs(q) > EPS else 0.0
    state.basis[sym] = local
    return vm


def _redeem(state: State, ts: str, sym: str, i_: Instrument, b: dict | None) -> list[dict]:
    """Convert position ``sym`` to cash on bar ``ts``: pending orders cancelled; a bond pays quantity x close, a contract settles
    its final variation margin at the close. ``b`` None (no close of the instrument on that bar): at its last close, flagged
    ``stale_price`` - no further margin for a contract (the backtest's mark stays at that close), quantity x last close for a
    bond (the backtest has no value there: NaN)."""
    events: list[dict] = []
    state.redeemed[sym] = ts
    cancelled = [o["id"] for o in state.pending if o["symbol"] == sym]
    state.pending = [o for o in state.pending if o["symbol"] != sym]
    for oid in cancelled:
        events.append(_ev("order_cancelled", ts, order_id=oid, symbol=sym, reason=REDEEMED_REASON))
    q = state.qty.get(sym, 0.0)
    if abs(q) <= EPS:
        return events
    stale = b is None
    if stale:
        value = state.last_close.get(sym)
        if value is None:
            raise RedemptionValueMissing(f"DATA NOT AVAILABLE: {sym} has no price at all to redeem it on {ts[:10]}.")
        amount = 0.0 if i_.margined else q * float(value)
    else:
        value = b["close"]
        if i_.margined:
            fx = b.get("fx_close")
            amount = _settle(state, sym, float(value), fx if _finite_pos(fx) else 1.0, state.futures[sym])
        else:
            amount = q * float(value)
    state.basis.pop(sym, None)
    state.cash += amount
    state.qty[sym] = 0.0
    events.append(_ev("redemption", ts, symbol=sym, quantity=q, value=float(value), amount=amount, reason=i_.redeem_reason,
                      margined=i_.margined, cancelled_orders=cancelled, stale_price=stale))
    return events


def process_bar_multi(state: State, ts: str, bars: dict[str, dict], s: Settings, inst: dict[str, Instrument],
                      rf: float = 0.0, financing: float | None = None, borrow: float = 0.0) -> list[dict]:
    """``process_bar`` for multi_asset_v1 accounts, step for step the engine's bar (module notes of backtest/engine.py):
    carry on the previous close's book (futures carry no notional), income receivables due, splits / income (``coupon``
    for bonds) / stock dividends, REDEMPTION of instruments whose ``redeem_on`` is this bar (pending orders cancelled; a bond
    pays quantity x close, a contract settles its final variation margin), cash in lieu, execution (sells first; a futures
    fill settles the open contracts at the reference price and moves cash only by its costs; futures and forced orders are
    never cut to cash), daily settlement of futures at the close, mark. ``bars``: symbol -> {open, high, low, close,
    dividend, split, bid?, ask?, fx_close?, fx_exec? (futures: account currency per contract currency)} in the account
    currency, traded units."""
    events: list[dict] = []
    for k, i_ in inst.items():
        if i_.margined:
            state.futures.setdefault(k, float(i_.multiplier))      # static; the multiplier the positions were opened with
    fut = state.futures
    fin = rf if financing is None else financing
    # 1. carry on the previous close's book (the engine: futures excluded from the short market value)
    if state.last_ts is not None:
        short_mv = -sum(v for k in state.qty if k not in fut and (v := state.position_value(k)) < 0)
        interest = financing_cost = 0.0
        if state.cash > 0 and s.interest_on_cash:
            collateral = min(state.cash, short_mv)
            interest = (state.cash - collateral) * rf + collateral * rf * s.short_rebate
        elif state.cash < 0:
            financing_cost = state.cash * fin
        borrow_fee = -short_mv * borrow
        for kind, amount in (("interest", interest), ("financing", financing_cost), ("borrow_fee", borrow_fee)):
            if amount != 0.0:
                state.cash += amount
                events.append(_ev(kind, ts, amount=amount))
    # 1a. income receivables due (rules_v7)
    day = ts[:10]
    if state.receivables:
        due = [r for r in state.receivables if r[2] <= day]
        if due:
            state.receivables = [r for r in state.receivables if r[2] > day]
            for sym, amount, pay, ex_ts in due:
                state.cash += amount
                events.append(_ev("dividend_paid", ts, symbol=sym, amount=amount, payment_date=pay, ex_ts=ex_ts))
    # 1b. splits (real shares), income to the holders at the previous close, stock dividends
    before_events: dict[str, float] = {}
    for sym, b in bars.items():
        before_events[sym] = state.qty.get(sym, 0.0)
        ratio = b.get("split") or 1.0
        if ratio != 1.0 and abs(state.qty.get(sym, 0.0)) > EPS:
            before = state.qty[sym]
            state.qty[sym] = before * ratio
            events.append(_ev("split", ts, symbol=sym, ratio=ratio, quantity_before=before, quantity_after=state.qty[sym]))
        if ratio != 1.0 and sym in state.last_close:
            state.last_close[sym] /= ratio
        d = b.get("dividend") or 0.0
        if d and abs(state.qty.get(sym, 0.0)) > EPS:
            amount = state.qty[sym] * d
            plan = b.get("dividend_pay") if s.ledger_accounting else None
            if (inst.get(sym) or _PLAIN).kind in ("fixed_income", "synthetic") and not plan:
                # a bond's coupon: cash on its ex-date (the engine gives bonds / model / synthetic no payment plan; a plan the
                # service supplies - a listing the engine does not treat as a bond, audit L2 - is followed below)
                state.cash += amount
                events.append(_ev("coupon", ts, symbol=sym, quantity=state.qty[sym], per_unit=d, amount=amount))
            elif not plan:
                state.cash += amount
                events.append(_ev("dividend", ts, symbol=sym, quantity=state.qty[sym], per_share=d, amount=amount))
            else:
                for share, pay in plan:
                    part = amount * float(share)
                    if pay <= day:
                        state.cash += part
                        events.append(_ev("dividend", ts, symbol=sym, quantity=state.qty[sym], per_share=d * share,
                                          amount=part))
                    else:
                        state.receivables.append([sym, part, pay, ts])
                        events.append(_ev("dividend_accrued", ts, symbol=sym, quantity=state.qty[sym],
                                          per_share=d * share, amount=part, payment_date=pay))
        f = b.get("stock_factor") or 1.0
        if s.ledger_accounting and f != 1.0 and abs(state.qty.get(sym, 0.0)) > EPS and sym not in fut:
            before = state.qty[sym]
            state.qty[sym] = before * f
            events.append(_ev("stock_dividend", ts, symbol=sym, factor=f, quantity_before=before,
                              quantity_after=state.qty[sym]))
    # 1c. redemption: a bond at its maturity bar, a futures contract on its last trade date (final settlement)
    for sym in sorted(inst):
        i_ = inst[sym]
        if i_.redeem_on is None or sym in state.redeemed or sym in state.matured:
            continue
        b = bars.get(sym)
        has_close = b is not None and b.get("close") is not None and b["close"] == b["close"]
        if i_.redeem_reason == "maturity" and i_.maturity_rule == MATURITY_NEXT_BAR_V1:
            # V12 (rules_v12, the backtest's ``_redemptions_v12``): the first bar on / after the maturity - its own close when the
            # bar is dated on the maturity and has one, else the value due at maturity; without one: not redeemed (as the backtest)
            if day == i_.redeem_on and has_close:
                events += _redeem(state, ts, sym, i_, b)
            elif day >= i_.redeem_on and i_.redeem_value is not None:
                ev = _redeem(state, ts, sym, i_, {"close": float(i_.redeem_value)})
                for e in ev:
                    if e["type"] == "redemption" and day > i_.redeem_on:
                        e["late"] = True            # paid on a bar after its maturity date (no accrual in between)
                events += ev
            elif day >= i_.redeem_on:
                state.matured[sym] = i_.redeem_on
                events.append(_ev("redemption_missing", ts, symbol=sym, maturity=i_.redeem_on,
                                  quantity=state.qty.get(sym, 0.0),
                                  reason="no close on the maturity date and the value due at maturity is not in the data: not "
                                         "redeemed (as the backtest); the position stays marked at its last price"))
            continue
        if i_.redeem_reason == "maturity":
            if day == i_.redeem_on:
                events += _redeem(state, ts, sym, i_, b if has_close else None)
            elif day > i_.redeem_on:
                # audit M4: no session on the maturity date - the backtest does not redeem either (runner._redemptions,
                # warning redemption_missing): the bond stays marked at its last price; said here, and not orderable
                state.matured[sym] = i_.redeem_on
                events.append(_ev("redemption_missing", ts, symbol=sym, maturity=i_.redeem_on,
                                  quantity=state.qty.get(sym, 0.0),
                                  reason="no session on the maturity date: not redeemed (as the backtest); the position "
                                         "stays marked at its last price"))
            continue
        if day > i_.redeem_on or (day == i_.redeem_on and not has_close):
            # audit M3: the contract has no bar on its last trade date (or that date had no session): settled on the first
            # bar after it at its last close (no further margin - the backtest's mark stays at that close too)
            events += _redeem(state, ts, sym, i_, None)
        elif day == i_.redeem_on and i_.redeem_at == "open":
            events += _redeem(state, ts, sym, i_, b)
    # 1d. cash in lieu of the fraction a split-like event creates (rules_v7, whole shares)
    if s.ledger_accounting and not s.fractional_shares:
        for sym, b in bars.items():
            if sym in fut or sym in state.redeemed:
                continue
            ratio, f = b.get("split") or 1.0, b.get("stock_factor") or 1.0
            if (ratio == 1.0 and f == 1.0) or abs(state.qty.get(sym, 0.0)) <= EPS:
                continue
            q0, q = before_events[sym], state.qty[sym]
            whole = math.trunc(q0 + (1e-9 if q0 > 0 else -1e-9))
            after = whole * ratio * f
            frac = after - math.trunc(after + (1e-9 if after > 0 else -1e-9))
            px = b.get("open") if _finite_pos(b.get("open")) else b.get("close")
            if abs(frac) > 1e-9 and px is not None and px > 0:
                state.cash += frac * px
                state.qty[sym] = q - frac
                events.append(_ev("cash_in_lieu", ts, symbol=sym, quantity=frac, price=px, amount=frac * px))
    # 2. execution of orders decided at an EARLIER bar (sells first)
    field_ = "open" if s.execution == "next_open" else "close"
    ready, keep = [], []
    for o in state.pending:
        b = bars.get(o["symbol"])
        px = b.get(field_) if b else None
        if o["decided_ts"] < ts and px is not None and px > 0:
            ready.append(o)
        else:
            keep.append(o)

    def delta_value(o):
        px = bars[o["symbol"]][field_] * fut.get(o["symbol"], 1.0)
        if o["kind"] == "target":
            return o["target_value"] - state.qty.get(o["symbol"], 0.0) * px
        return o["quantity"] * px

    ready.sort(key=delta_value)
    for o in ready:
        sym, b = o["symbol"], bars[o["symbol"]]
        m, margined, forced = fut.get(sym, 1.0), sym in fut, o["source"] == FORCED
        ref = float(b[field_])
        side = 1.0 if delta_value(o) > 0 else -1.0
        quote = b.get("ask") if side > 0 else b.get("bid")
        if quote is not None and quote == quote and quote > 0:
            ref = float(quote)
        fill = ref * (1 + s.slippage * side)
        if o["limit"] is not None:          # manual limit order: reachable in the bar's range?
            lim = float(o["limit"])
            reach = b["low"] <= lim if side > 0 else b["high"] >= lim
            if not reach:
                if o["tif"] == "GTC":
                    keep.append(o)
                else:
                    events.append(_ev("order_expired", ts, order_id=o["id"], symbol=sym, reason="limit not reached"))
                continue
            base = min(ref, lim) if side > 0 else max(ref, lim)
            fill = min(base * (1 + s.slippage), lim) if side > 0 else max(base * (1 - s.slippage), lim)
        delta = (_order_qty(state, o["target_value"], fill * m, sym, s) if o["kind"] == "target"
                 else float(o["quantity"]))
        if abs(delta) <= EPS:
            events.append(_ev("order_done", ts, order_id=o["id"], symbol=sym, reason="already at target"))
            continue
        if s.slippage_side == SIZED_SIDE_V1 and o["kind"] == "target" and delta * side < 0:
            events.append(_ev("order_done", ts, order_id=o["id"], symbol=sym, reason=SIDE_UNDEFINED_REASON))
            continue
        cut = None
        held0 = state.qty.get(sym, 0.0)
        if o["source"] == "manual" and abs(held0 + delta) > abs(held0) + EPS:
            # audit M5: a manual order that adds exposure is limited to max_leverage x equity (after its own costs) of gross
            # exposure (futures: notional), in whole units unless the account trades fractions; target orders already are
            others = sum(abs(state.exposure(k)) for k in state.qty if k != sym)
            unit = fill * m
            allowed = ((s.max_leverage * (state.equity() - s.fixed_fee) - others - abs(held0) * unit)
                       / (unit * (1.0 + s.max_leverage * s.commission)))
            allowed = max(allowed, 0.0)
            if not s.fractional_shares:
                allowed = float(math.floor(allowed + 1e-9))
            if abs(delta) > allowed + 1e-9:
                if allowed <= EPS:
                    events.append(_ev("order_rejected", ts, order_id=o["id"], symbol=sym,
                                      reason=f"{MANUAL_LEVERAGE_CODE}: exceeds max_leverage {s.max_leverage:g} x equity"))
                    continue
                cut = {"requested": delta, "filled": math.copysign(allowed, delta), "reason": "max_leverage"}
                delta = math.copysign(allowed, delta)
        if delta > 0 and s.max_leverage <= 1.0 + 1e-12 and not forced and not margined:
            per_share = fill * (1 + s.commission)
            affordable = max(state.cash - s.fixed_fee, 0.0) / per_share
            if not s.fractional_shares:
                affordable = math.floor(affordable + 1e-9)
            if delta > affordable + 1e-9:
                cut = {"requested": cut["requested"] if cut else delta, "filled": affordable}
                delta = affordable
            if delta <= EPS:
                events.append(_ev("order_rejected", ts, order_id=o["id"], symbol=sym, reason="insufficient cash"))
                continue
        notional = abs(delta) * fill * m
        commission = s.commission * notional + s.fixed_fee
        if margined:
            fx = b.get("fx_exec")
            fx = fx if _finite_pos(fx) else (b.get("fx_close") if _finite_pos(b.get("fx_close")) else 1.0)
            held = state.qty.get(sym, 0.0)
            vm = _settle(state, sym, ref, fx, m)
            state.cash += vm
            if vm != 0.0:
                events.append(_ev("variation_margin", ts, symbol=sym, quantity=held, price=ref, fx=fx, amount=vm,
                                  at="fill"))
            state.cash -= delta * (fill - ref) * m + commission
        else:
            state.cash -= delta * fill + commission
        state.qty[sym] = state.qty.get(sym, 0.0) + delta
        events.append(_ev("fill", ts, order_id=o["id"], symbol=sym, side="buy" if delta > 0 else "sell",
                          quantity=abs(delta), ref_price=ref, fill_price=fill, commission=commission,
                          slippage_cost=abs(delta * (fill - ref)) * m, source=o["source"], cash_limited=cut,
                          multiplier=m, margined=margined, forced=forced))
    state.pending = keep
    # 3. daily settlement of futures at the close, then mark to market
    for sym, b in bars.items():
        c = b.get("close")
        if sym in fut and c is not None and c == c:
            if abs(state.qty.get(sym, 0.0)) > EPS:
                fx = b.get("fx_close")
                fx = fx if _finite_pos(fx) else 1.0
                held = state.qty[sym]
                vm = _settle(state, sym, float(c), fx, fut[sym])
                state.cash += vm
                if vm != 0.0:
                    events.append(_ev("variation_margin", ts, symbol=sym, quantity=held, price=float(c), fx=fx,
                                      amount=vm, at="close"))
            state.last_close[sym] = float(c)
        elif c is not None and c > 0:
            state.last_close[sym] = float(c)
    for sym in sorted(inst):           # audit H1: a contract not recorded as delisted - final settlement after its LTD close
        i_ = inst[sym]
        if (i_.redeem_at == "close" and i_.redeem_reason == "last_trade_date" and day == i_.redeem_on
                and sym not in state.redeemed and sym in bars):
            events += _redeem(state, ts, sym, i_, bars[sym])
    state.last_ts = ts
    mark = {"cash": state.cash, "equity": state.equity(),
            "positions": {k: v for k, v in state.qty.items() if abs(v) > EPS}}
    if state.receivables:
        mark["receivable"] = state.receivable()
    events.append(_ev("mark", ts, **mark))
    return events


def decide_multi(state: State, ts: str, targets: dict[str, float], rebalance: bool, s: Settings,
                 maintenance_margin: float | None = None) -> list[dict]:
    """``decide`` for multi_asset_v1 accounts (the engine's step 4): ruin / maintenance-margin halt first (every position is
    closed at the next bar by FORCED orders, never cut to cash, and no decision follows); weights on EXPOSURE (futures:
    notional), sizing on price x multiplier; a redeemed instrument is never ordered again (its target still moves the
    "any target changed" test, as in the engine)."""
    if state.halted is not None:
        return []
    events: list[dict] = []
    equity = state.equity()
    held = sorted(k for k, q in state.qty.items() if abs(q) > EPS)
    if held:
        gross_value = float(sum(abs(state.exposure(k)) for k in held))
        reason = None
        if equity <= 0:
            reason = f"equity reached {equity:,.2f} (ruin)"
        elif maintenance_margin is not None and equity < maintenance_margin * gross_value:
            reason = (f"equity {equity:,.2f} below maintenance margin {maintenance_margin:.0%} of gross exposure "
                      f"{gross_value:,.2f}")
        if reason:
            state.halted = {"ts": ts, "reason": reason}
            events.append(_ev("halted", ts, reason=reason, equity=equity, gross_exposure=gross_value))
            for o in state.pending:
                events.append(_ev("order_cancelled", ts, order_id=o["id"], symbol=o["symbol"], reason="trading stopped"))
            state.pending = []
            for k in held:
                order, ev = new_order(state, ts, k, FORCED, target_value=0.0)
                state.pending.append(order)
                events.append(ev)
            return events
    if equity <= 0:
        return [_ev("decision_skipped", ts, reason=f"equity {equity:,.2f} <= 0")]
    w = {k: float(v) for k, v in targets.items() if v == v}
    gross = sum(abs(v) for v in w.values())
    if gross > s.max_leverage + 1e-9:
        w = {k: v * s.max_leverage / gross for k, v in w.items()}
        events.append(_ev("targets_scaled", ts, gross=gross, max_leverage=s.max_leverage))
    symbols = sorted(set(w) | set(state.prev_target) | set(held))
    any_changed = (s.full_rebalance_on_change and any(abs(w.get(k, 0.0) - state.prev_target.get(k, 0.0)) > EPS
                                                      for k in symbols)) or rebalance
    band_breach = False
    if (s.drift_band is not None or s.drift_groups) and not any_changed:
        tradable = [k for k in symbols if k not in state.redeemed and k not in state.matured
                    and (state.last_close.get(k) or 0.0) > 0]
        pos = {k: i for i, k in enumerate(tradable)}
        groups = tuple((tuple(pos[k] for k in members if k in pos), band) for members, band in s.drift_groups)
        can = [bands.corrective(w.get(k, 0.0) * equity - state.exposure(k), equity,
                                _order_qty(state, w.get(k, 0.0) * equity, state.last_close[k] * state.futures.get(k, 1.0),
                                           k, s)) for k in tradable]
        band_breach = bands.breach([state.exposure(k) / equity for k in tradable], [w.get(k, 0.0) for k in tradable],
                                   s.drift_band, groups, can)
        any_changed = band_breach
    strategy_pending = {o["symbol"]: o for o in state.pending if o["source"] == "strategy"}
    decision = _ev("decision", ts, equity=equity, targets=w, rebalance=bool(rebalance))
    events.append(decision)
    created = len(events)
    for k in symbols:
        tw = w.get(k, 0.0)
        if k in state.redeemed or k in state.matured:
            state.prev_target[k] = tw
            continue
        price = state.last_close.get(k)
        if price is None or not price > 0:
            continue
        unit_value = price * state.futures.get(k, 1.0)          # notional per unit of quantity
        changed = abs(tw - state.prev_target.get(k, 0.0)) > EPS
        drifted = (s.rebalance_threshold is not None
                   and abs(state.exposure(k) / equity - tw) > s.rebalance_threshold)
        collateral = any_changed and not (changed or drifted)
        if collateral and abs(tw * equity - state.exposure(k)) < MIN_REBALANCE * equity:
            collateral = False
        if changed or drifted or collateral:
            target_value = tw * equity
            if abs(_order_qty(state, target_value, unit_value, k, s)) > EPS or changed:
                if k in strategy_pending:
                    state.pending.remove(strategy_pending[k])
                    events.append(_ev("order_replaced", ts, order_id=strategy_pending[k]["id"], symbol=k))
                order, ev = new_order(state, ts, k, "strategy", target_value=target_value)
                state.pending.append(order)
                events.append(ev)
            elif k in strategy_pending:
                state.pending.remove(strategy_pending[k])
                events.append(_ev("order_cancelled", ts, order_id=strategy_pending[k]["id"], symbol=k,
                                  reason="no trade needed any more"))
        state.prev_target[k] = tw
    if band_breach and any(e["type"] == "order_created" for e in events[created:]):
        decision["band_breach"] = True
    return events
