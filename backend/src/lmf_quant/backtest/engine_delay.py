"""rules_v12 ``decision_bar_v1``: the execution delay (V12, B4.3 R2), beside ``backtest.engine`` - whose ``run_engine`` is the T+1 path
of every rules version and is NOT edited (tests/unit/test_rules_v11_identity.py pins it).

``run_engine_delayed`` is ``run_engine`` with ONE change: the single pending order per symbol becomes a QUEUE of decisions.

* An order decided at the close of bar t (target value w_t x equity_t, information <= t - the engine's step 4, unchanged) is DUE at
  bar t + ``delay`` and executes there at the open (next_open) or close (next_close); a symbol without a bar then executes at its
  next bar (as an order of the T+1 engine waits for the symbol's next bar).
* Every decision is queued with its decision bar - an order or "no trade needed" (the T+1 engine's ``pending.pop``). At bar i the
  decisions decided at bars <= i - delay are due; the MOST RECENT due decision decides, the older due ones are superseded (counted).
  A later decision never recalls an order in flight before that order is due. With ``delay`` = 1 every queued decision is due at
  the next bar, so the queue holds one decision per symbol and this is ``run_engine`` bit for bit (dict order included).
* Forced liquidations (ruin / maintenance margin) are NOT delayed: due at the next bar, every queued decision cancelled.
* Redemptions / settlements cancel the symbol's queue (step 1c, as the T+1 engine's pending order). rules_v12 futures flagged in
  ``redeem_after_close`` are settled after the execution and close settlement of their bar instead (audit M1).
* The participation cap reads the ADV of the DECISION bar (unchanged: ``adv[decided, j]``).
* Drift bands / rebalance_threshold / scheduled rebalances are tested at each close on the book at that close (orders in flight are
  not netted): a persisting breach decides again; the newer target supersedes when both are due.
* Rolls of continuous futures are mechanical at the close, not orders: not delayed. Decisions still queued at the end are not
  executed (warning; ``DelayedEngineResult.delay["orders_not_executed"]``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lmf_quant.backtest.engine import (
    EPS,
    MATERIAL_EQUITY,
    MATERIAL_REDUCTION,
    MIN_REBALANCE,
    SLIPPAGE_SIDE_V1,
    EngineInputs,
    EngineResult,
    EngineSettings,
    _TradeBook,
)
from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.portfolio import bands

RULE = "decision_bar_v1"


@dataclass
class DelayedEngineResult(EngineResult):
    """``EngineResult`` + the delay counters: {"bars", "orders_superseded", "orders_not_executed"}."""
    delay: dict = field(default_factory=dict)


def run_engine_delayed(inp: EngineInputs, s: EngineSettings, delay: int = 1,
                       redeem_after_close: np.ndarray | None = None) -> EngineResult:
    """``engine.run_engine`` with the rules_v12 execution delay (module notes): an order decided at the close of bar t executes
    at bar t + ``delay``. ``delay`` = 1 and no ``redeem_after_close`` is ``run_engine`` bit for bit
    (tests/unit/test_rules_v12_engine.py). The counters of the delay are in ``DelayedEngineResult.delay``.

    ``redeem_after_close`` (rules_v12 ``last_trade_date_v1``, V12 audit M1): N bools; a flagged symbol's redemption on bar
    ``redemption[j]`` happens AFTER that bar's execution and close settlement (final settlement at that close, before the
    decision) instead of at its start (step 1c): orders pending into that bar execute, the open-time cash never contains the
    variation margin of that bar's close, and the decision of the bar before does not skip the symbol."""
    if isinstance(delay, bool) or not isinstance(delay, int) or delay < 1:
        raise ValueError(f"delay must be a whole number of bars >= 1, got {delay!r}")
    T, N = inp.close.shape
    if T == 0:
        raise ValueError("no bars to backtest")
    warnings: list[str] = []

    # enforce leverage cap on targets
    W = np.nan_to_num(inp.target_weights.astype(float), nan=0.0)
    gross = np.abs(W).sum(axis=1)
    over = gross > s.max_leverage + 1e-9
    if over.any():
        W[over] *= (s.max_leverage / gross[over])[:, None]
        warnings.append(f"Target weights scaled down on {int(over.sum())} bar(s) to respect max_leverage={s.max_leverage}.")

    mark = pd.DataFrame(inp.close).ffill().to_numpy()  # valuation price
    exec_px = inp.open if s.execution == ExecutionTiming.NEXT_OPEN else inp.close
    rf = inp.rf_per_bar if inp.rf_per_bar is not None else np.zeros(T)

    bid = inp.bid if inp.bid is not None else np.full((T, N), np.nan)
    ask = inp.ask if inp.ask is not None else np.full((T, N), np.nan)
    income = np.nan_to_num(inp.income, nan=0.0) if inp.income is not None else np.zeros((T, N))
    redeem_at = inp.redemption if inp.redemption is not None else np.full(N, -1)
    # V12 final audit H1: NOT ``after`` - the cash-in-lieu step below binds that name (the run_engine copy) and overwrote it
    close_redeem = (np.asarray(redeem_after_close, dtype=bool) if redeem_after_close is not None
                    else np.zeros(N, dtype=bool))                  # V12: redemptions after the close (rules_v12 futures)
    redeemed = np.zeros(N, dtype=bool)
    events: list[dict] = []
    income_arr = np.zeros(T)
    ignored_after_redemption = 0
    settle_plan = inp.income_settlement
    qfac = inp.quantity_factor
    lieu = inp.cash_in_lieu
    recv_open: list[list] = []          # [pay_bar, j, amount, ex_bar]: income / redemption receivables (rules_v7)
    recv_total = 0.0
    recv_arr = np.zeros(T)
    red_pay = inp.redemption_pay_bar
    track_recv = settle_plan is not None or red_pay is not None

    fin = inp.financing_per_bar if inp.financing_per_bar is not None else rf
    borrow = inp.borrow_per_bar if inp.borrow_per_bar is not None else np.zeros(T)
    interest_arr = np.zeros(T); financing_arr = np.zeros(T); borrow_arr = np.zeros(T)
    halted_at: int | None = None
    halt_reason = ""

    scale = inp.share_scale if inp.share_scale is not None else np.ones((T, N))
    mult = np.asarray(inp.multiplier, dtype=float) if inp.multiplier is not None else np.ones(N)
    marg = np.asarray(inp.margined, dtype=bool) if inp.margined is not None else np.zeros(N, dtype=bool)
    roll_px = inp.roll_price if inp.roll_price is not None else np.full((T, N), np.nan)
    basis = np.full(N, np.nan)          # futures: price (CONTRACT currency) at which each position was last settled
    cash_mult = np.where(marg, 0.0, 1.0)  # futures carry no notional in cash
    fxc = pd.DataFrame(inp.fx_close).ffill().to_numpy() if inp.fx_close is not None else np.ones((T, N))
    fxe = inp.fx_exec if inp.fx_exec is not None else fxc

    def settle(j: int, price: float, fx: float) -> float:
        """Variation margin of futures position j at ``price`` (portfolio currency, converted at ``fx``):
        contracts x (price - basis) x multiplier in the CONTRACT currency, then converted - a future has no
        exchange-rate exposure on its notional, only on its daily P&L."""
        local = price / fx
        vm = qty[j] * (local - basis[j]) * mult[j] * fx if abs(qty[j]) > EPS else 0.0
        basis[j] = local
        return vm

    def order_qty(target_value: float, price: float, i: int, j: int) -> float:
        """Signed quantity to trade (in backtest price units) to reach ``target_value``."""
        if target_value == 0.0:
            return -qty[j]
        if s.fractional_shares:
            return target_value / price - qty[j]
        k = scale[i, j] if np.isfinite(scale[i, j]) and scale[i, j] > 0 else 1.0
        traded = target_value / (price / k) - qty[j] * k          # in shares as traded
        return float(math.trunc(traded + (1e-9 if traded > 0 else -1e-9))) / k

    cash = float(s.initial_capital)
    qty = np.zeros(N)
    prev_target = np.zeros(N)
    # V12: queue of decisions per symbol, [(due bar, decision bar, target value | None = "no trade needed", forced)], in the
    # insertion order of the T+1 engine's ``pending`` dict (a key enters with its first decision, leaves when its queue empties)
    queue: dict[int, list[tuple]] = {}
    superseded = 0

    eq_arr = np.empty(T); cash_arr = np.empty(T); gross_arr = np.empty(T); net_arr = np.empty(T)
    turn_arr = np.zeros(T); qty_hist = np.empty((T, N)); w_hist = np.empty((T, N))
    pnl_hist = np.zeros((T, N)); cost_arr = np.zeros(T); prev_pos_val = np.zeros(N)
    orders: list[dict] = []
    book = _TradeBook(inp.index, inp.symbols, mult, marg)
    reduced_orders = 0
    band_bars: list[int] = []
    adv = inp.adv                                  # B4.2c (rules_v11); None = the rules_v0..v10 path
    sized_side = s.slippage_side == SLIPPAGE_SIDE_V1
    liq_records: list[dict] = []
    side_undefined: list[tuple[int, int]] = []

    for i in range(T):
        flow = np.zeros(N)       # cash paid into each position this bar, at reference prices
        vm_flow = np.zeros(N)    # futures: variation margin settled this bar (their P&L)
        # 1. carry of (i-1, i] on the book held at the previous close
        if i > 0:
            prev_val = qty * np.nan_to_num(mark[i - 1], nan=0.0) * cash_mult
            short_mv = float(-prev_val[prev_val < 0].sum())
            if cash > 0 and s.interest_on_cash:
                collateral = min(cash, short_mv)
                interest_arr[i] = (cash - collateral) * rf[i] + collateral * rf[i] * s.short_rebate
            elif cash < 0:
                financing_arr[i] = cash * fin[i]              # negative: a cost
            borrow_arr[i] = -short_mv * borrow[i]             # negative: a cost
            cash += interest_arr[i] + financing_arr[i] + borrow_arr[i]

        # 1a. income receivables due at this bar (rules_v7)
        if recv_open:
            due = [r for r in recv_open if r[0] <= i]
            if due:
                recv_open = [r for r in recv_open if r[0] > i]
                for _, j, amount, _ex in due:
                    cash += amount
                    events.append({"ts": inp.index[i], "symbol": inp.symbols[j], "type": "income_settled",
                                   "quantity": float("nan"), "per_unit": float("nan"), "amount": float(amount)})
                recv_total = float(sum(r[2] for r in recv_open))    # recomputed: no residue from running sums

        # 1b. income to holders at the previous close
        paid = qty * income[i]
        if np.any(paid != 0):
            for j in np.nonzero(paid)[0]:
                events.append({"ts": inp.index[i], "symbol": inp.symbols[j], "type": "income",
                               "quantity": float(qty[j]), "per_unit": float(income[i, j]), "amount": float(paid[j])})
            if settle_plan is None:              # every income is cash on its ex bar (rules <= v6, bit for bit)
                cash += float(paid.sum())
            else:
                for j in np.nonzero(paid)[0]:
                    plan = settle_plan.get((i, int(j))) or [(1.0, i)]
                    for share, pay_bar in plan:
                        amount = float(paid[j]) * float(share)
                        if int(pay_bar) <= i:
                            cash += amount
                        else:
                            recv_open.append([int(pay_bar), int(j), amount, i])
                recv_total = float(sum(r[2] for r in recv_open))
            income_arr[i] = float(paid.sum())

        qty_before_events = qty.copy() if lieu is not None else None
        # 1b'. quantity events: stock dividends the prices do not carry (rules_v7)
        if qfac is not None:
            for j in np.nonzero(np.isfinite(qfac[i]) & (qfac[i] != 1.0))[0]:
                if abs(qty[j]) > EPS and not marg[j]:
                    before = float(qty[j])
                    qty[j] = before * float(qfac[i, j])
                    book.scale(j, float(qfac[i, j]))
                    events.append({"ts": inp.index[i], "symbol": inp.symbols[j], "type": "stock_dividend",
                                   "quantity": before, "per_unit": float(qfac[i, j]), "amount": 0.0})

        # 1c. redemption at maturity
        for j in np.nonzero((redeem_at == i) & ~close_redeem)[0]:
            redeemed[j] = True
            queue.pop(j, None)
            if abs(qty[j]) > EPS:
                rv = inp.redemption_value[j] if inp.redemption_value is not None else np.nan
                value = float(rv) if np.isfinite(rv) else float(inp.close[i, j])
                if marg[j]:                      # futures expiry: final settlement of the variation margin
                    vm = settle(j, value, fxc[i, j])
                    cash += vm
                    vm_flow[j] += vm
                    book.settle(j, vm)
                    basis[j] = np.nan
                else:
                    pb = int(red_pay[j]) if red_pay is not None else -1
                    if pb > i:                   # rules_v7: a merger paid on its payable date - a receivable until then
                        recv_open.append([pb, int(j), float(qty[j] * value), i])
                        recv_total = float(sum(r[2] for r in recv_open))
                    else:
                        cash += qty[j] * value
                    flow[j] -= qty[j] * value
                events.append({"ts": inp.index[i], "symbol": inp.symbols[j], "type": "redemption",
                               "quantity": float(qty[j]), "per_unit": value, "amount": float(qty[j] * value)})
                book.fill(j, i, -qty[j], value, 0.0)
                qty[j] = 0.0

        # 1d. cash in lieu of the fraction a split-like event leaves (rules_v7, whole shares)
        if lieu is not None and not s.fractional_shares:
            for j in np.nonzero(np.isfinite(lieu[i]) & (lieu[i] > 0) & (lieu[i] != 1.0))[0]:
                if abs(qty[j]) <= EPS or marg[j] or redeemed[j]:
                    continue
                k = scale[i, j] if np.isfinite(scale[i, j]) and scale[i, j] > 0 else 1.0
                kp = scale[i - 1, j] if i > 0 and np.isfinite(scale[i - 1, j]) and scale[i - 1, j] > 0 else k
                before = qty_before_events[j] * kp                       # shares as traded before the event
                whole = math.trunc(before + (1e-9 if before > 0 else -1e-9))
                after = whole * float(lieu[i, j])
                frac = after - math.trunc(after + (1e-9 if after > 0 else -1e-9))   # created by the event only
                if abs(frac) <= 1e-9:
                    continue
                o_ = inp.open[i, j]
                px_l = o_ if np.isfinite(o_) and o_ > 0 else inp.close[i, j]
                if not (np.isfinite(px_l) and px_l > 0):
                    continue
                dq = frac / k
                cash += dq * px_l
                flow[j] -= dq * px_l
                qty[j] -= dq
                book.fill(j, i, -dq, float(px_l), 0.0)
                events.append({"ts": inp.index[i], "symbol": inp.symbols[j], "type": "cash_in_lieu",
                               "quantity": float(frac), "per_unit": float(px_l / k), "amount": float(dq * px_l)})

        # 2. execute pending orders (sells first)
        traded_notional = 0.0
        # V12: the DUE decisions of each symbol with a price at this bar (decided at a bar <= i - delay; forced: the next bar)
        # are consumed; the most recent decides (an order, or "no trade needed"); decisions not yet due stay queued
        pending: dict[int, tuple] = {}
        for j in list(queue):
            if not (np.isfinite(exec_px[i, j]) and exec_px[i, j] > 0):
                continue
            due_q = [e for e in queue[j] if e[0] <= i]       # (not ``due``: the receivables step binds it)
            if not due_q:
                continue
            later = [e for e in queue[j] if e[0] > i]
            if later:
                queue[j] = later
            else:
                del queue[j]
            last = max(due_q, key=lambda e: e[1])
            n_orders = sum(1 for e in due_q if e[2] is not None)
            if last[2] is not None:
                pending[j] = (last[2], last[1], last[3])
                superseded += n_orders - 1
            else:
                superseded += n_orders
        if pending:
            ready = list(pending)
            # sells first: order by (target value - current value at the execution price)
            ready.sort(key=lambda j: pending[j][0] - qty[j] * exec_px[i, j] * mult[j])
            for j in ready:
                target_value, decided, forced = pending.pop(j)
                ref = float(exec_px[i, j])
                side = 1.0 if target_value - qty[j] * ref * mult[j] > 0 else -1.0
                quote = ask[i, j] if side > 0 else bid[i, j]
                if np.isfinite(quote) and quote > 0:
                    ref = float(quote)
                fill = ref * (1 + s.slippage * side)
                delta = order_qty(target_value, fill * mult[j], i, j)
                if abs(delta) <= EPS:
                    continue
                if sized_side and delta * side < 0:
                    # rules_v11 (sized_side_v1): the quantity sized at the slipped price contradicts the side the slippage was
                    # applied for - filled, it would trade on the favourable side of the reference. Not sent.
                    side_undefined.append((j, i))
                    continue
                liq = None
                if adv is not None:
                    # rules_v11 (adv_participation_v1): participation against the ADV known at the DECISION bar; the cap (if any)
                    # before the cash cut; forced liquidations are measured, never capped; the remainder is dropped
                    a = float(adv[decided, j])
                    liq = {"j": j, "decided": decided, "i": i, "adv": a, "fill": fill, "mult": float(mult[j]),
                           "intended_qty": abs(delta), "capped_qty": abs(delta), "executed_qty": 0.0, "capped": False,
                           "forced": bool(forced)}
                    liq_records.append(liq)
                    if s.max_participation is not None and not forced and np.isfinite(a):
                        limit = max(s.max_participation * a, 0.0) / (fill * mult[j])
                        if not s.fractional_shares:
                            k = scale[i, j] if np.isfinite(scale[i, j]) and scale[i, j] > 0 else 1.0
                            limit = math.floor(limit * k + 1e-9) / k
                        if abs(delta) > limit * (1 + 1e-12) + EPS:
                            delta = math.copysign(limit, delta)
                            liq["capped"], liq["capped_qty"] = True, abs(delta)
                    if abs(delta) <= EPS:
                        continue
                if delta > 0 and s.max_leverage <= 1.0 + 1e-12 and not forced and not marg[j]:
                    per_share = fill * (1 + s.commission)
                    affordable = max(cash - s.fixed_fee, 0.0) / per_share
                    if not s.fractional_shares:
                        k = scale[i, j] if np.isfinite(scale[i, j]) and scale[i, j] > 0 else 1.0
                        affordable = math.floor(affordable * k + 1e-9) / k
                    if delta > affordable + 1e-9:
                        ref_equity = eq_arr[i - 1] if i > 0 else s.initial_capital
                        missed = (delta - affordable) * fill
                        if affordable < delta * (1 - MATERIAL_REDUCTION) and missed > MATERIAL_EQUITY * ref_equity:
                            reduced_orders += 1
                        delta = affordable
                    if delta <= EPS:
                        continue
                notional = abs(delta) * fill * mult[j]
                commission = s.commission * notional + s.fixed_fee
                if marg[j]:
                    # settle the existing contracts at the reference price, then trade: only costs move cash
                    fx_j = fxe[i, j] if np.isfinite(fxe[i, j]) and fxe[i, j] > 0 else fxc[i, j]
                    vm = settle(j, ref, fx_j)
                    cash += vm
                    vm_flow[j] += vm
                    book.settle(j, vm)
                    cash -= delta * (fill - ref) * mult[j] + commission
                else:
                    cash -= delta * fill + commission
                    flow[j] += delta * ref
                cost_arr[i] += commission + delta * (fill - ref) * mult[j]
                qty[j] += delta
                traded_notional += notional
                if liq is not None:
                    liq["executed_qty"] = abs(delta)
                orders.append({
                    "symbol": inp.symbols[j],
                    "signal_ts": inp.index[decided],
                    "exec_ts": inp.index[i],
                    "side": "buy" if delta > 0 else "sell",
                    "quantity": abs(delta),
                    "ref_price": ref,
                    "fill_price": fill,
                    "commission": commission,
                    "slippage_cost": abs(delta) * ref * s.slippage * mult[j],
                })
                rest = delta
                if marg[j]:                  # slippage: the closing part to the trade it closes, the rest to the new one
                    t_open = book.open.get(j)
                    if t_open is not None and (delta > 0) != (t_open.direction > 0):
                        closing = math.copysign(min(abs(delta), t_open.qty), delta)
                        book.settle(j, -closing * (fill - ref) * mult[j])
                        rest = delta - closing
                book.fill(j, i, delta, fill, commission)
                if marg[j] and abs(rest) > EPS:
                    book.settle(j, -rest * (fill - ref) * mult[j])

        # 3. mark to market
        px = np.nan_to_num(mark[i], nan=0.0)
        for j in np.nonzero(marg & (np.abs(qty) > EPS))[0]:
            if np.isfinite(mark[i, j]):                   # daily settlement at the close
                vm = settle(j, mark[i, j], fxc[i, j])
                cash += vm
                vm_flow[j] += vm
                book.settle(j, vm)
        for j in np.nonzero(marg & np.isfinite(roll_px[i]))[0]:
            if abs(qty[j]) > EPS:                          # roll into the next contract after the close
                legs = abs(qty[j]) * mult[j] * (mark[i, j] + roll_px[i, j])
                roll_cost = s.commission * legs + 2 * s.fixed_fee + s.slippage * legs
                cash -= roll_cost
                cost_arr[i] += roll_cost
                traded_notional += legs
                side_out = "sell" if qty[j] > 0 else "buy"
                for tag, side, price in (("roll_out", side_out, mark[i, j]),
                                         ("roll_in", "buy" if side_out == "sell" else "sell", roll_px[i, j])):
                    orders.append({"symbol": inp.symbols[j], "signal_ts": inp.index[i], "exec_ts": inp.index[i],
                                   "side": f"{side} ({tag})", "quantity": abs(qty[j]), "ref_price": float(price),
                                   "fill_price": float(price), "commission": roll_cost / 2,
                                   "slippage_cost": 0.0})
                q = qty[j]
                book.fill(j, i, -q, float(mark[i, j]), roll_cost / 2)
                book.fill(j, i, q, float(roll_px[i, j]), roll_cost / 2)
            basis[j] = roll_px[i, j] / fxc[i, j]
        # V12 (rules_v12, audit M1): a flagged redemption = final settlement at THIS close, after the execution and the close
        # settlement above (the variation margin to this close is already in cash: the final one is 0); before the decision
        for j in np.nonzero((redeem_at == i) & close_redeem)[0]:
            redeemed[j] = True
            queue.pop(j, None)
            if abs(qty[j]) > EPS:
                value = float(inp.close[i, j])
                if marg[j]:
                    vm = settle(j, value, fxc[i, j])
                    cash += vm
                    vm_flow[j] += vm
                    book.settle(j, vm)
                    basis[j] = np.nan
                else:
                    cash += qty[j] * value
                    flow[j] -= qty[j] * value
                events.append({"ts": inp.index[i], "symbol": inp.symbols[j], "type": "redemption",
                               "quantity": float(qty[j]), "per_unit": value, "amount": float(qty[j] * value)})
                book.fill(j, i, -qty[j], value, 0.0)
                qty[j] = 0.0
        # exposure: notional for futures (price at the contract now held), market value otherwise
        expo_px = np.where(marg & np.isfinite(roll_px[i]), np.nan_to_num(roll_px[i], nan=0.0), px)
        expo = qty * expo_px * mult
        pos_val = qty * px * cash_mult                     # futures: settled into cash above
        equity = cash + pos_val.sum()
        if track_recv:
            equity += recv_total                           # rules_v7: income receivables are part of equity
            recv_arr[i] = recv_total
        eq_arr[i], cash_arr[i] = equity, cash
        gross_arr[i] = np.abs(expo).sum() / equity if equity > 0 else np.nan
        net_arr[i] = expo.sum() / equity if equity > 0 else np.nan
        prev_equity = eq_arr[i - 1] if i > 0 else s.initial_capital
        turn_arr[i] = traded_notional / prev_equity if prev_equity > 0 else 0.0
        qty_hist[i] = qty
        pnl_hist[i] = pos_val - prev_pos_val - flow + paid + vm_flow
        prev_pos_val = pos_val
        w_hist[i] = expo / equity if equity > 0 else 0.0

        # 4. decide (orders fill at a later bar)
        if halted_at is None and np.any(np.abs(qty) > EPS):
            gross_val = float(np.abs(expo).sum())
            if equity <= 0:
                halt_reason = f"equity reached {equity:,.2f} (ruin)"
            elif s.maintenance_margin is not None and equity < s.maintenance_margin * gross_val:
                halt_reason = (f"equity {equity:,.2f} below maintenance margin "
                               f"{s.maintenance_margin:.0%} of gross exposure {gross_val:,.2f}")
            if halt_reason:
                halted_at = i
                # forced liquidations are NOT delayed: due at the next bar; every queued decision is cancelled
                queue = {j: [(i + 1, i, 0.0, True)] for j in np.nonzero(np.abs(qty) > EPS)[0]}
        if i == T - 1 or halted_at is not None or equity <= 0:
            continue
        any_changed = s.full_rebalance_on_change and bool((np.abs(W[i] - prev_target) > EPS).any())
        if inp.rebalance_bars is not None and inp.rebalance_bars[i]:
            any_changed = True
        band_fired, band_orders = False, 0
        if (s.drift_band is not None or s.drift_groups) and not any_changed:
            # B4.2b: weights known at this close vs the targets of this close, tradable symbols only, and only where the
            # asset's own corrective order would exist under this run's sizing (portfolio.bands, audit MEDIUM-1)
            tradable = [j for j in range(N) if not (redeemed[j] or (redeem_at[j] == i + 1 and not close_redeem[j]))
                        and np.isfinite(mark[i, j]) and mark[i, j] > 0]
            pos = {j: k for k, j in enumerate(tradable)}
            groups = tuple((tuple(pos[j] for j in members if j in pos), band) for members, band in s.drift_groups)
            can = []
            for j in tradable:
                px_j = (roll_px[i, j] if marg[j] and np.isfinite(roll_px[i, j]) else mark[i, j]) * mult[j]
                tv = W[i, j] * equity
                can.append(bands.corrective(tv - qty[j] * px_j, equity, order_qty(tv, px_j, i, j)))
            if bands.breach([float(w_hist[i, j]) for j in tradable], [float(W[i, j]) for j in tradable],
                            s.drift_band, groups, can):
                any_changed = band_fired = True
        for j in range(N):
            w = W[i, j]
            if redeemed[j] or (redeem_at[j] == i + 1 and not close_redeem[j]):  # matured, or no trading into the redemption bar
                if abs(w) > EPS and redeemed[j]:
                    ignored_after_redemption += 1
                prev_target[j] = w
                continue
            price = mark[i, j]
            if marg[j] and np.isfinite(roll_px[i, j]):
                price = roll_px[i, j]                      # sized on the contract held from now on
            if not np.isfinite(price) or price <= 0:
                continue
            price = price * mult[j]                        # notional per unit of quantity
            changed = abs(w - prev_target[j]) > EPS
            drifted = (
                s.rebalance_threshold is not None
                and abs(w_hist[i, j] - w) > s.rebalance_threshold
            )
            collateral = any_changed and not (changed or drifted)
            if collateral and abs(w * equity - qty[j] * price) < MIN_REBALANCE * equity:
                collateral = False
            if changed or drifted or collateral:
                target_value = w * equity
                if abs(order_qty(target_value, price, i, j)) > EPS or changed:
                    if delay == 1:          # whatever is queued can no longer execute before this order: replaced in place
                        queue[j] = [(i + 1, i, target_value, False)]
                    else:                   # an order in flight still executes when due (a later decision does not recall it)
                        queue.setdefault(j, []).append((i + delay, i, target_value, False))
                    band_orders += 1
                elif delay == 1:
                    queue.pop(j, None)
                elif j in queue:
                    queue[j].append((i + delay, i, None, False))
            prev_target[j] = w
        if band_fired and band_orders:              # B4.2b: a band bar counts only when it produced an order
            band_bars.append(i)

    if reduced_orders:
        warnings.append(f"{reduced_orders} buy order(s) missed more than {MATERIAL_REDUCTION:.0%} of the order and {MATERIAL_EQUITY:.1%} of equity for insufficient cash (e.g. price gap at execution).")
    # every order decision still queued at the end (not yet due, or due on a symbol without a bar since); with delay 1 the queue
    # holds one order per symbol, so this is the T+1 engine's count. delay > 1: reported by the runner (``orders_not_executed_delay``)
    unexecuted = sum(1 for es in queue.values() for e in es if e[2] is not None)
    if unexecuted and delay == 1:
        warnings.append(f"{unexecuted} order(s) decided on the last bar were not executed (no next bar).")
    if ignored_after_redemption:
        warnings.append(f"{ignored_after_redemption} non-zero target weight(s) ignored after the asset was redeemed "
                        "at maturity (the cash stays uninvested unless other targets change).")
    if halted_at is not None:
        warnings.append(f"Trading stopped at {inp.index[halted_at].date()}: {halt_reason}; all positions were "
                        "liquidated at the next available bar.")
    if financing_arr.sum() < 0:
        warnings.append(f"Negative cash (leverage) paid {-financing_arr.sum():,.2f} of financing.")
    if borrow_arr.sum() < 0:
        warnings.append(f"Short positions paid {-borrow_arr.sum():,.2f} of borrow fees.")
    book.finish(T - 1, mark[T - 1])

    idx = inp.index
    ts = pd.DataFrame({
        "equity": eq_arr, "cash": cash_arr, "gross_exposure": gross_arr,
        "net_exposure": net_arr, "leverage": gross_arr, "turnover": turn_arr, "income": income_arr,
        "interest": interest_arr, "financing": financing_arr, "borrow_fee": borrow_arr,
        "trading_costs": cost_arr,
    }, index=idx)
    if track_recv:                           # rules_v7 only: older outputs keep exactly their columns
        ts["income_receivable"] = recv_arr
    pending_recv = [{"symbol": inp.symbols[j], "ex_ts": idx[ex_i], "pay_bar": int(pb), "amount": float(amount)}
                    for pb, j, amount, ex_i in recv_open]
    order_cols = ["symbol", "signal_ts", "exec_ts", "side", "quantity", "ref_price",
                  "fill_price", "commission", "slippage_cost"]
    trade_cols = ["symbol", "direction", "entry_ts", "exit_ts", "quantity", "entry_price",
                  "exit_price", "pnl", "return_pct", "fees", "holding_bars", "is_open"]
    return DelayedEngineResult(
        timeseries=ts,
        quantities=pd.DataFrame(qty_hist, index=idx, columns=inp.symbols),
        weights=pd.DataFrame(w_hist, index=idx, columns=inp.symbols),
        orders=pd.DataFrame(orders, columns=order_cols),
        trades=pd.DataFrame(book.closed, columns=trade_cols),
        warnings=warnings,
        events=pd.DataFrame(events, columns=["ts", "symbol", "type", "quantity", "per_unit", "amount"]),
        asset_pnl=pd.DataFrame(pnl_hist, index=idx, columns=inp.symbols),
        receivables=pending_recv,
        band_rebalances=band_bars,
        liquidity=liq_records,
        side_undefined=side_undefined,
        delay={"bars": delay, "orders_superseded": superseded, "orders_not_executed": unexecuted},
    )
