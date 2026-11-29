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
   the limit); DAY orders expire at the end of the bar, GTC orders stay;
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

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d["receivables"]:
            d.pop("receivables")          # an account without receivables keeps its saved state byte for byte
        return d

    @classmethod
    def from_dict(cls, d: dict) -> State:
        return cls(**d)

    def equity(self) -> float:
        eq = self.cash + sum(q * self.last_close.get(s, 0.0) for s, q in self.qty.items())
        if self.receivables:
            eq += sum(r[1] for r in self.receivables)
        return eq

    def receivable(self) -> float:
        return float(sum(r[1] for r in self.receivables))

    def position_value(self, s: str) -> float:
        return self.qty.get(s, 0.0) * self.last_close.get(s, 0.0)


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
