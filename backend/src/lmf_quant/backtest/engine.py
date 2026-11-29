"""Portfolio accounting engine.

The engine is pure (NumPy in, pandas out; no I/O) so it can be tested on hand-built cases.

Timeline for bar i (all prices already in the backtest's price basis)
--------------------------------------------------------------------
1. Carry of period (i-1, i], on the book held at the close of bar i-1:
   * positive cash earns the risk-free return (``interest_on_cash``), except the part that is
     collateral for shorts: short proceeds earn only ``short_rebate`` x rf;
   * negative cash (borrowing) ALWAYS pays ``financing_per_bar`` (risk-free + spread);
   * short positions ALWAYS pay ``borrow_per_bar`` on their market value (borrow fee).
1b. Income: ``income[i, j]`` per unit (cash dividends / coupons with ex-date i) is credited
   to the quantity held at the close of bar i-1 (shorts pay it). Engine >= 0.14.0 (rules_v7, B3.6.5), only when
   ``income_settlement`` is given: the entitlement is ACCRUED on the ex bar (P&L and equity) and the cash moves on its
   payment bar - ``income_settlement[(i, j)]`` = [(share, pay_bar)], shares summing to 1; a share with
   ``pay_bar <= i`` is cash at once (the pre-0.14 rule), a later one is an income RECEIVABLE (a payable for a short)
   until ``pay_bar`` (``pay_bar >= T``: still pending at the end, reported in ``EngineResult.receivables`` and inside
   the final equity). Receivables earn no interest and cannot fund buys; they are fixed in the portfolio currency at
   the ex-bar conversion. Receivables due at bar i are settled right after the carry of step 1 (step 1a).
1b'. Quantity events (rules_v7): ``quantity_factor[i, j]`` != 1 multiplies the position held at the close of i-1 on
   bar i (a stock dividend the provider's prices do NOT already carry - the caller guarantees it, invariant I1). The
   open trade's quantity scales and its average price divides by the factor (same cost).
1d. Cash in lieu (rules_v7, whole shares): ``cash_in_lieu[i, j]`` = the share ratio of a split-like event on bar i
   (split / reverse split / bonus x stock dividend). Only the fraction THE EVENT creates is paid: the WHOLE shares held
   before it (quantity x ``share_scale`` of bar i-1, truncated toward zero) x the ratio, minus its whole part - a
   fraction the position already had (total-return reinvestment, which the project keeps fractional) is never sold.
   Paid at the bar's open (its close when it has no open), at the traded price, without costs, before any order of the
   bar executes (after a redemption of 1c). A convention (US-style cash in lieu at the ex price): China allocates the
   remainders without cash, Brazil auctions the fractions and pays later.
1c. Redemption: on bar ``redemption[j]`` the position in j is converted to cash at that bar's
   close (the redemption value), without costs; pending orders in j are cancelled and j is not
   traded afterwards. Redemption cash is available to same-bar buys.
2. Execution: orders decided at the close of an earlier bar fill at bar i's open
   (NEXT_OPEN) or close (NEXT_CLOSE). Sells fill before buys. Fill price includes adverse
   slippage; commission = rate * notional + fixed fee. Where executable quotes are given
   (``bid``/``ask``, e.g. Tesouro Direto's published buy/sell prices), buys fill at the ask and
   sells at the bid instead of the open/close (slippage, if configured, applies on top). A symbol with no bar at i keeps its
   order pending until its next bar. The side is chosen from the reference (target value vs the position at the exec price) and
   the quantity is sized at the slipped fill price; rules_v11 (``slippage_side = sized_side_v1``) does NOT send an order whose
   sized quantity has the other sign than that side (filled, it would trade on the favourable side of its reference - what the
   rules_v0..v10 path still does, unchanged). rules_v11 also measures every order against ``adv`` (the ADV known at the decision
   bar) and, with ``max_participation``, caps |quantity| x fill x multiplier at max_participation x ADV (forced liquidations are not
   capped); the remainder is dropped (``EngineResult.liquidity``).
3. Mark to market at bar i's close (last known close for symbols with no bar at i).
4. Decision: target weights w_i (known at close i) become target VALUES w_i * equity_i.
   A symbol is traded if its target weight changed, or if ``rebalance_threshold`` is set and
   its weight drifted beyond it. With ``full_rebalance_on_change`` (default), a change in ANY
   target rebalances EVERY position back to its target, so that an entry is funded by trimming
   positions that drifted above their weight (otherwise the book would not match the
   strategy's targets). Those collateral adjustments are skipped when smaller than
   MIN_REBALANCE of equity, to avoid one-share orders. On bars flagged in ``rebalance_bars``
   (a portfolio's periodic schedule) every position is brought back to its target even if no
   target changed, with the same MIN_REBALANCE tolerance. Drift bands (B4.2b, ``drift_band`` / ``drift_groups``, opt-in,
   ``portfolio.bands``): when no target changed and the bar is not scheduled, a weight (or group total) known at this close that
   left its band around the target triggers that same full rebalance (``EngineResult.band_rebalances``). The share quantity is fixed at execution as
   target value / fill price (a notional market order), so a price gap between decision and
   fill does not leave capital idle nor over-spend. This is still causal: the fill price is
   known when the order fills.

Because step 4 happens after step 3 and fills happen at a later bar, a signal can never be
traded at a price that was used to compute it (no look-ahead).

Whole shares (``fractional_shares=False``): order sizes are rounded in shares AS TRADED on the
day, i.e. at price / ``share_scale`` (the adjusted-to-traded price ratio), then converted back
to the backtest's price basis. Rounding in adjusted units would make past quantities depend on
future dividends and splits. A full exit always closes the whole position.

Cash constraint: with max_leverage <= 1, buys are reduced to what available cash can pay
(after same-bar sells). With max_leverage > 1, negative cash (borrowing) is allowed up to the
leverage implied by the target weights and is financed as above.
Shorts: proceeds are credited to cash (as collateral, see step 1) and pay the borrow fee.

Attribution (engine >= 0.5.0): ``asset_pnl[i, j]`` is the profit of symbol j over bar i at
reference prices: change in market value - cash paid into the position at the reference
(pre-slippage) price + income received (+ redemption proceeds). Slippage and commissions are
``trading_costs``. For every bar the accounting identity holds exactly:

    equity_i - equity_{i-1} = sum_j asset_pnl[i, j] + interest + financing + borrow_fee - trading_costs

(rules_v7: equity = cash + positions + income receivables; an income is P&L on its ex bar and its payment moves cash
and receivable by the same amount; cash in lieu converts position into cash at the bar's reference price - none of
them breaks the identity.)

Futures (engine >= 0.6.0): symbols flagged ``margined`` are futures with a ``multiplier`` (units per
contract). Quantities are contracts; the NOTIONAL (contracts x price x multiplier) drives weights,
sizing, exposure, leverage and the maintenance-margin check. No cash changes hands at a trade except
costs: positions are settled daily (variation margin): at each fill the existing position is settled
at the fill reference price, and at each close the position is settled at the close
(``contracts x price change x multiplier``), so the whole cash balance keeps earning the risk-free
rate and a futures position adds nothing to equity beyond its settled P&L. No cash dividends, borrow
fees or short proceeds apply to futures. ``roll_price[i, j]`` (continuous futures): after the close
of bar i the position is rolled into the next contract - the old contract is settled at its close,
the mark moves to the new contract's close ``roll_price[i, j]`` (no P&L at the switch) and the two
legs pay commission and slippage like any trade (orders ``roll_out`` / ``roll_in``).
Futures in another currency (engine >= 0.6.1): prices arrive in the portfolio currency, with ``fx_close`` /
``fx_exec`` (portfolio currency per unit of the contract's). The settlement basis is kept in the CONTRACT
currency and each settlement is converted at that day's fixing: variation margin = contracts x price
change x multiplier x fx_t. A future has no exchange-rate exposure on its notional, only on its daily
P&L. A futures trade's P&L is the margin it settled (net of costs); its quantity is in contracts.

Ruin and margin: if equity <= 0, or ``maintenance_margin`` is set and equity falls below
maintenance_margin x gross position value at a close, every position is liquidated at the next
bar (forced orders, not limited by cash) and the strategy stops trading for the rest of the run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.portfolio import bands

EPS = 1e-12
# Slippage side rule (``backtest.execution_rules.slippage_side``): rules_v0..v10 run ``reference_v0`` (the side comes from the
# reference price and an order is filled whatever the sign of the quantity sized at the slipped price - the path of engine
# 0.16.2, unchanged); rules_v11 runs ``sized_side_v1``: an order whose sized quantity has the other sign than its side is not sent.
SLIPPAGE_SIDE_V0 = "reference_v0"
SLIPPAGE_SIDE_V1 = "sized_side_v1"
# A trimmed buy is reported only if it misses more than MATERIAL_REDUCTION of the order AND
# more than MATERIAL_EQUITY of equity: small top-ups of a fully invested book are always
# trimmed by the costs of the same rebalance, which is expected and immaterial.
MATERIAL_REDUCTION = 0.05
MATERIAL_EQUITY = 0.005
# Collateral rebalancing (full_rebalance_on_change) ignores gaps below this fraction of equity.
MIN_REBALANCE = 0.001


@dataclass(frozen=True)
class EngineSettings:
    initial_capital: float
    commission: float
    slippage: float
    fixed_fee: float = 0.0
    execution: ExecutionTiming = ExecutionTiming.NEXT_OPEN
    fractional_shares: bool = False
    max_leverage: float = 1.0
    rebalance_threshold: float | None = None
    interest_on_cash: bool = False
    full_rebalance_on_change: bool = True
    short_rebate: float = 0.0              # fraction of rf credited on short proceeds
    maintenance_margin: float | None = None
    # B4.2b P5 drift bands (portfolio.bands; None / () = off, the loop below is then exactly the previous one): a breach at a
    # close rebalances the whole book like a scheduled bar. drift_groups: ((symbol positions, band), ...)
    drift_band: float | None = None
    drift_groups: tuple = ()
    # B4.2c (rules_v11): the slippage side rule, and the participation cap of ``EngineInputs.adv`` (None = no cap). The
    # defaults are the rules_v0..v10 path; with ``adv`` None nothing is measured either.
    slippage_side: str = SLIPPAGE_SIDE_V0
    max_participation: float | None = None


@dataclass
class EngineInputs:
    index: pd.DatetimeIndex
    symbols: list[str]
    open: np.ndarray       # T x N, NaN where no bar
    close: np.ndarray      # T x N, NaN where no bar
    target_weights: np.ndarray  # T x N, decided at close of each bar
    rf_per_bar: np.ndarray | None = None  # T, return of period ending at bar i
    rebalance_bars: np.ndarray | None = None  # T bools: scheduled full rebalance decided at bar i
    bid: np.ndarray | None = None      # T x N executable bid (sells), NaN where not available
    ask: np.ndarray | None = None      # T x N executable ask (buys), NaN where not available
    income: np.ndarray | None = None   # T x N cash income per unit with ex-date at bar i
    redemption: np.ndarray | None = None  # N: bar index of redemption (maturity), -1 = none
    financing_per_bar: np.ndarray | None = None  # T: cost of negative cash over (i-1, i]; default rf
    share_scale: np.ndarray | None = None  # T x N: backtest price / price actually traded that day
    redemption_value: np.ndarray | None = None  # N: value paid at redemption (NaN = that bar's close)
    borrow_per_bar: np.ndarray | None = None     # T: borrow fee on short market value over (i-1, i]
    multiplier: np.ndarray | None = None         # N: units per contract (futures); 1 otherwise
    margined: np.ndarray | None = None           # N bools: futures (daily settlement, notional exposure)
    roll_price: np.ndarray | None = None         # T x N: next contract's close when rolled after bar i's close
    # futures in another currency: portfolio currency per unit of the contract's currency, at the fixing used to
    # convert the close (``fx_close``) and the execution price (``fx_exec``); None = same currency (1)
    fx_close: np.ndarray | None = None           # T x N
    fx_exec: np.ndarray | None = None            # T x N
    # rules_v7 (engine 0.14.0, B3.6.5): payment schedule of income, quantity events, cash in lieu of fractions
    income_settlement: dict | None = None        # (i, j) -> [(share, pay_bar)]; None = every income is cash on its ex bar
    quantity_factor: np.ndarray | None = None    # T x N, 1 = no event
    cash_in_lieu: np.ndarray | None = None       # T x N share ratio of the split-like event of the bar (nan = none)
    redemption_pay_bar: np.ndarray | None = None  # N: bar the redemption cash is paid (a receivable until then); -1 = at once
    # B4.2c (rules_v11, ``backtest.liquidity``): T x N average daily financial volume (portfolio currency) KNOWN at the close of
    # each decision bar (NaN = unknown / exempt). Given: every order's participation is recorded (``EngineResult.liquidity``) and,
    # with ``EngineSettings.max_participation``, capped. None = neither (rules_v0..v10).
    adv: np.ndarray | None = None


@dataclass
class EngineResult:
    timeseries: pd.DataFrame
    quantities: pd.DataFrame
    weights: pd.DataFrame
    orders: pd.DataFrame
    trades: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    events: pd.DataFrame | None = None  # income and redemption cash events
    asset_pnl: pd.DataFrame | None = None  # T x N profit per symbol and bar (see module notes)
    receivables: list[dict] = field(default_factory=list)   # rules_v7: income receivables still pending at the end
    band_rebalances: list[int] = field(default_factory=list)  # B4.2b: bars whose close broke a drift band (decision bars)
    # B4.2c (rules_v11): one record per order evaluated against ``EngineInputs.adv`` (see ``run_engine`` step 2), and the
    # orders not sent because their sized quantity contradicted their side (``sized_side_v1``): (symbol position, exec bar)
    liquidity: list[dict] = field(default_factory=list)
    side_undefined: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class _OpenTrade:
    direction: int
    entry_i: int
    qty: float = 0.0
    avg_price: float = 0.0
    entry_notional: float = 0.0
    realized: float = 0.0
    fees: float = 0.0
    settled: float = 0.0          # futures: variation margin settled while the trade was open (portfolio ccy)


class _TradeBook:
    """Round-trip trades: a trade opens when a position leaves zero and closes when it
    returns to zero (a sign flip closes one trade and opens another)."""

    def __init__(self, index: pd.DatetimeIndex, symbols: list[str], mult: np.ndarray | None = None,
                 margined: np.ndarray | None = None):
        self.index, self.symbols = index, symbols
        self.mult = mult if mult is not None else np.ones(len(symbols))
        self.margined = margined if margined is not None else np.zeros(len(symbols), dtype=bool)
        self.open: dict[int, _OpenTrade] = {}
        self.closed: list[dict] = []

    def fill(self, j: int, i: int, qty: float, price: float, fee: float) -> None:
        remaining, fee_left = qty, fee
        while abs(remaining) > EPS:
            t = self.open.get(j)
            if t is None:
                t = self.open[j] = _OpenTrade(direction=1 if remaining > 0 else -1, entry_i=i)
            same_dir = (remaining > 0) == (t.direction > 0)
            if same_dir:
                new_qty = t.qty + abs(remaining)
                t.avg_price = (t.avg_price * t.qty + price * abs(remaining)) / new_qty
                t.qty = new_qty
                t.entry_notional += abs(remaining) * price * self.mult[j]
                t.fees += fee_left
                return
            closing = min(abs(remaining), t.qty)
            share = closing / abs(remaining)
            t.realized += (price - t.avg_price) * closing * t.direction * self.mult[j]
            t.fees += fee_left * share
            fee_left -= fee_left * share
            t.qty -= closing
            remaining -= math.copysign(closing, remaining)
            if t.qty <= EPS:
                self._close(j, i, price)

    def scale(self, j: int, factor: float) -> None:
        """A quantity event (stock dividend): the open trade holds ``factor`` x the units at the same cost."""
        t = self.open.get(j)
        if t is not None and factor > 0:
            t.qty *= factor
            t.avg_price /= factor

    def settle(self, j: int, amount: float) -> None:
        """Futures: variation margin (and slippage) of the open trade, in the portfolio currency."""
        if j in self.open:
            self.open[j].settled += amount

    def _close(self, j: int, i: int, exit_price: float, is_open: bool = False, mark: float | None = None) -> None:
        t = self.open.pop(j)
        if self.margined[j]:              # the P&L of a future is the margin it settled (converted day by day)
            pnl = t.settled - t.fees
        else:
            pnl = t.realized - t.fees
            if is_open:
                pnl += (mark - t.avg_price) * t.qty * t.direction * self.mult[j]
        self.closed.append({
            "symbol": self.symbols[j],
            "direction": "long" if t.direction > 0 else "short",
            "entry_ts": self.index[t.entry_i],
            "exit_ts": None if is_open else self.index[i],
            # shares / units; contracts for futures (the notional includes the multiplier)
            "quantity": t.entry_notional / (t.avg_price * self.mult[j]) if t.avg_price else 0.0,
            "entry_price": t.avg_price,
            "exit_price": mark if is_open else exit_price,
            "pnl": pnl,
            "return_pct": pnl / t.entry_notional if t.entry_notional else float("nan"),
            "fees": t.fees,
            "holding_bars": i - t.entry_i,
            "is_open": is_open,
        })

    def finish(self, last_i: int, last_close: np.ndarray) -> None:
        for j in list(self.open):
            self._close(j, last_i, float("nan"), is_open=True, mark=float(last_close[j]))


def run_engine(inp: EngineInputs, s: EngineSettings) -> EngineResult:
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
    pending: dict[int, tuple[float, int]] = {}  # symbol -> (target value, decision bar)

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
        for j in np.nonzero(redeem_at == i)[0]:
            redeemed[j] = True
            pending.pop(j, None)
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
        if pending:
            ready = [j for j in pending if np.isfinite(exec_px[i, j]) and exec_px[i, j] > 0]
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
                pending = {j: (0.0, i, True) for j in np.nonzero(np.abs(qty) > EPS)[0]}
        if i == T - 1 or halted_at is not None or equity <= 0:
            continue
        any_changed = s.full_rebalance_on_change and bool((np.abs(W[i] - prev_target) > EPS).any())
        if inp.rebalance_bars is not None and inp.rebalance_bars[i]:
            any_changed = True
        band_fired, band_orders = False, 0
        if (s.drift_band is not None or s.drift_groups) and not any_changed:
            # B4.2b: weights known at this close vs the targets of this close, tradable symbols only, and only where the
            # asset's own corrective order would exist under this run's sizing (portfolio.bands, audit MEDIUM-1)
            tradable = [j for j in range(N) if not (redeemed[j] or redeem_at[j] == i + 1)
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
            if redeemed[j] or redeem_at[j] == i + 1:  # matured, or no trading into the redemption bar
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
                    pending[j] = (target_value, i, False)
                    band_orders += 1
                else:
                    pending.pop(j, None)
            prev_target[j] = w
        if band_fired and band_orders:              # B4.2b: a band bar counts only when it produced an order
            band_bars.append(i)

    if reduced_orders:
        warnings.append(f"{reduced_orders} buy order(s) missed more than {MATERIAL_REDUCTION:.0%} of the order and {MATERIAL_EQUITY:.1%} of equity for insufficient cash (e.g. price gap at execution).")
    if pending:
        warnings.append(f"{len(pending)} order(s) decided on the last bar were not executed (no next bar).")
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
    return EngineResult(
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
    )
