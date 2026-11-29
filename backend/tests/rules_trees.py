"""Test helpers of the rule grammar (B4.1.2): tree builders, a hypothesis generator of VALID trees, an independent loop
reference evaluator of the three-valued semantics, and small panels.

The reference evaluator does not share code with ``lmf_quant.strategies.rules.evaluate``: per column it walks the
listing's own bars in a Python loop with symbols T / F / U and the K3 tables written out; it only reuses the indicator
registry for the indicator values themselves (proven in B4.1.1).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
from hypothesis import strategies as st

from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels
from lmf_quant.strategies.indicators.registry import INDICATORS

T, F, U = "T", "F", "U"


# --- builders ---------------------------------------------------------------------------------------------------------


def price(field="close", lag=0):
    return {"kind": "price", "field": field, "lag": lag}


def ind(code, output="value", lag=0, **params):
    return {"kind": "indicator", "code": code, "params": params, "output": output, "lag": lag}


def const(value, unit="ratio"):
    return {"kind": "constant", "value": value, "unit": unit}


def scaled(operand, factor):
    return {"kind": "scaled", "operand": operand, "factor": factor}


def cmp(left, op, right):
    return {"kind": "compare", "op": op, "left": left, "right": right}


def all_of(*conditions):
    return {"kind": "and", "conditions": list(conditions)}


def any_of(*conditions):
    return {"kind": "or", "conditions": list(conditions)}


def neg(condition):
    return {"kind": "not", "condition": condition}


def persist(condition, bars):
    return {"kind": "persist", "condition": condition, "bars": bars}


def tree(entry, exit=None, *, parameters=None, exits=(), sizing=None, cooldown=0, rebalance="D"):
    return {"grammar_version": 1, "parameters": parameters or {}, "entry": entry, "exit": exit,
            "position": {"side": "long", "on_conflict": "exit", "cooldown_bars": cooldown}, "exits": list(exits),
            "sizing": sizing or equal_weight(), "rebalance": rebalance}


# exits block (one per kind, in EXIT_KINDS order) and sizing, with the single-valued fields of grammar v1


def stop_loss(fraction):
    return {"kind": "stop_loss", "fraction": fraction, "reference": "entry_close", "trigger": "close"}


def atr_stop(period, multiple, trailing):
    return {"kind": "atr_stop", "period": period, "multiple": multiple, "trailing": trailing,
            "reference": "entry_close", "anchor": "highest_close", "atr": "current", "trigger": "close"}


def trailing_stop(fraction):
    return {"kind": "trailing_stop", "fraction": fraction, "anchor": "highest_close", "trigger": "close"}


def take_profit(fraction):
    return {"kind": "take_profit", "fraction": fraction, "reference": "entry_close", "trigger": "close"}


def time_stop(bars):
    return {"kind": "time_stop", "bars": bars}


def reversal():
    return {"kind": "reversal"}


def equal_weight(max_positions=None):
    return {"kind": "equal_weight", "basis": "active", "max_positions": max_positions, "selection": "held_then_symbol"}


def fixed_fraction(fraction, max_positions=None):
    return {"kind": "fixed_fraction", "fraction": fraction, "max_positions": max_positions,
            "selection": "held_then_symbol"}


def volatility_scaled(target, volatility, max_weight, max_positions=None):
    return {"kind": "volatility_scaled", "target": target, "volatility": volatility, "max_weight": max_weight,
            "when_undefined": "zero_weight", "max_positions": max_positions, "selection": "held_then_symbol"}


def int_param(default, lo, hi):
    return {"type": "int", "default": default, "min": lo, "max": hi}


def float_param(default, lo, hi):
    return {"type": "float", "default": default, "min": lo, "max": hi}


def sma_cross_tree():
    """The classic: long when SMA(fast) crosses above SMA(slow), out when it crosses below."""
    fast, slow = ind("SMA", period="$fast"), ind("SMA", period="$slow")
    return tree(cmp(fast, "crosses_above", slow), cmp(fast, "crosses_below", slow),
                parameters={"fast": int_param(10, 2, 50), "slow": int_param(30, 20, 200)})


def full_tree():
    """Every part of the grammar once."""
    return tree(
        all_of(cmp(price("close"), ">", ind("SMA", period=50)),
               persist(cmp(ind("RSI", period=14), "<", const("$oversold")), 2),
               neg(cmp(ind("VOLUME_SMA", period=20), "<", const(1000.0, "volume")))),
        any_of(cmp(ind("RSI", period=14), ">", const(70)), cmp(price("close"), "crosses_below", price("low", 1))),
        parameters={"oversold": float_param(30.0, 10.0, 40.0), "stop": float_param(0.05, 0.01, 0.2)},
        exits=[stop_loss("$stop"), atr_stop(14, 3, True), trailing_stop(0.1), take_profit(0.25), time_stop(60),
               reversal()],
        sizing=volatility_scaled(0.15, ind("VOLATILITY", period=20, returns="simple", ddof=1, periods_per_year=None),
                                 0.5, max_positions=10),
        cooldown=3, rebalance="W")


def scaled_tree():
    """The three motivating uses of the scaled operand (lead decision, B4.1.2)."""
    sma_fast, sma_slow = ind("SMA", period=10), ind("SMA", period=50)
    return tree(
        all_of(cmp(price("close"), ">", scaled(sma_slow, 1.02)),
               cmp(price("volume"), ">", scaled(ind("VOLUME_SMA", period=20), 2)),
               cmp(sma_fast, ">", scaled(sma_slow, "$band"))),
        cmp(price("close"), "crosses_below", scaled(price("low", 1), 0.99)),
        parameters={"band": float_param(1.05, 1.0, 1.2)})


# --- generated trees --------------------------------------------------------------------------------------------------

_P = st.integers


FACTORS = st.sampled_from([0.5, 0.98, 1.02, 2])


def _with_scaled(series, constants):
    """Series operands, the same scaled by a positive factor, and constants (constants are never scaled)."""
    return st.one_of(series, st.builds(scaled, series, FACTORS), constants)


def _price_operands():
    constants = st.builds(lambda v: const(v, "price"), st.sampled_from([0, 45.0, 50.5, 20_000.0]))
    return _with_scaled(_price_series(), constants)


def _price_series():
    return st.one_of(
        st.builds(price, st.sampled_from(["open", "high", "low", "close"]), _P(0, 2)),
        st.builds(lambda c, p, lag: ind(c, period=p, lag=lag), st.sampled_from(["SMA", "EMA", "WMA", "ROLLING_MAX",
                                                                                "ROLLING_MIN"]), _P(1, 6), _P(0, 1)),
        st.builds(lambda o, p: ind("DONCHIAN", o, period=p), st.sampled_from(["upper", "lower", "mid"]), _P(2, 6)),
        st.builds(lambda o, p, k: ind("BOLLINGER", o, period=p, num_std=k, ddof=0),
                  st.sampled_from(["mid", "upper", "lower"]), _P(2, 6), st.sampled_from([1, 2, 2.5])),
        st.builds(lambda p: ind("ATR", period=p), _P(1, 5)),
        st.just(ind("TRUE_RANGE")),
        st.builds(lambda o, f, s, g: ind("MACD", o, fast=f, slow=s, signal=g),
                  st.sampled_from(["line", "signal", "hist"]), _P(2, 3), _P(4, 6), _P(2, 3)),
    )


def _ratio_operands():
    return _with_scaled(_ratio_series(), st.builds(const, st.sampled_from([0, 0.5, 1.0, -0.5, 30, 50, 70])))


def _ratio_series():
    return st.one_of(
        st.builds(lambda p: ind("RSI", period=p), _P(2, 6)),
        st.builds(lambda p: ind("ROC", period=p), _P(1, 5)),
        st.builds(lambda p: ind("ZSCORE", period=p, ddof=1), _P(2, 6)),
        st.builds(lambda o, k, d: ind("STOCHASTIC", o, k_period=k, d_period=d), st.sampled_from(["k", "d"]), _P(2, 5),
                  _P(1, 3)),
        st.builds(lambda o, p: ind("BOLLINGER", o, period=p, num_std=2, ddof=0),
                  st.sampled_from(["percent_b", "bandwidth"]), _P(2, 5)),
        st.builds(lambda p: ind("VOLATILITY", period=p, returns="simple", ddof=1, periods_per_year=None), _P(2, 5)),
        st.builds(lambda p: ind("RELATIVE_VOLUME", period=p), _P(1, 4)),
    )


def _volume_operands():
    series = st.one_of(
        st.builds(lambda lag: price("volume", lag), _P(0, 2)),
        st.builds(lambda p: ind("VOLUME_SMA", period=p), _P(1, 5)),
        st.just(ind("OBV")),
    )
    return _with_scaled(series, st.builds(lambda v: const(v, "volume"), st.sampled_from([0, 1e5, 2.5e5])))


_POOLS = {"price": _price_operands, "ratio": _ratio_operands, "volume": _volume_operands}
OPS = [">", ">=", "<", "<=", "crosses_above", "crosses_below"]


@st.composite
def comparisons(draw):
    unit = draw(st.sampled_from(sorted(_POOLS)))
    left = draw(_POOLS[unit]())
    right = draw(_POOLS[unit]())
    if left["kind"] == "constant" and right["kind"] == "constant":
        right = draw(_POOLS[unit]().filter(lambda o: o["kind"] != "constant"))
    if draw(st.booleans()):
        left, right = right, left
    return cmp(left, draw(st.sampled_from(OPS)), right)


def conditions(depth: int = 3):
    if depth <= 0:
        return comparisons()
    sub = conditions(depth - 1)
    return st.one_of(
        comparisons(),
        st.builds(lambda cs: all_of(*cs), st.lists(sub, min_size=1, max_size=3)),
        st.builds(lambda cs: any_of(*cs), st.lists(sub, min_size=1, max_size=3)),
        st.builds(neg, sub),
        st.builds(persist, sub, _P(1, 4)),
    )


@st.composite
def trees(draw, depth: int = 3):
    entry = draw(conditions(depth))
    exit_ = draw(st.one_of(st.none(), conditions(depth - 1)))
    return tree(entry, exit_, cooldown=draw(_P(0, 3)))


# B4.1.4: exits blocks (a non-empty subset of the kinds, written in EXIT_KINDS order, each with drawn fields)
_EXIT_DRAWS = {
    "stop_loss": lambda d: stop_loss(d(st.sampled_from([0.01, 0.02, 0.05, 0.1]))),
    "atr_stop": lambda d: atr_stop(d(_P(1, 6)), d(st.sampled_from([0.5, 1, 2, 3.5])), d(st.booleans())),
    "trailing_stop": lambda d: trailing_stop(d(st.sampled_from([0.01, 0.03, 0.08]))),
    "take_profit": lambda d: take_profit(d(st.sampled_from([0.01, 0.04, 0.1, 0.5]))),
    "time_stop": lambda d: time_stop(d(_P(1, 15))),
    "reversal": lambda d: reversal(),
}
EXIT_ORDER = ("stop_loss", "atr_stop", "trailing_stop", "take_profit", "time_stop", "reversal")


@st.composite
def exits_blocks(draw):
    kinds = draw(st.lists(st.sampled_from(EXIT_ORDER), min_size=1, max_size=6, unique=True))
    return [_EXIT_DRAWS[k](draw) for k in EXIT_ORDER if k in kinds]


@st.composite
def trees_with_exits(draw, depth: int = 2):
    """A generated tree with a NON-EMPTY exits block (and, half the time, no condition exit)."""
    t = draw(trees(depth))
    if draw(st.booleans()):
        t["exit"] = None
    t["exits"] = draw(exits_blocks())
    return t


def naive_exit_state(tree: dict, panels: RawPanels, entry, exit_, entry_known_false, atr: dict | None = None):
    """Independent loop machine of the exits block (equal weight, no capacity, no volatility sizing): per listing, its
    own rows in order, with the reference / anchor / bars-held written out (docs/STRATEGY_RULES.md "Saídas
    automáticas"). ``entry`` / ``exit_`` / ``entry_known_false``: T x N bools (the K3 reference's). ``atr``: {period:
    T x N} ATR values. Returns (held T x N, reason T x N text)."""
    close = panels.values("close")
    present = panels.present_values()
    n_rows, n_cols = entry.shape
    held = np.zeros((n_rows, n_cols), dtype=bool)
    why = np.full((n_rows, n_cols), "", dtype=object)
    rules = tree["exits"]
    kinds = [r["kind"] for r in rules]
    price = any(k in ("stop_loss", "atr_stop", "trailing_stop", "take_profit") for k in kinds)
    fraction = any(k in ("stop_loss", "trailing_stop", "take_profit") for k in kinds)
    cooldown = tree["position"]["cooldown_bars"]
    for j in range(n_cols):
        state, idle, cool, ref, high, bars = False, 0, 0, math.nan, math.nan, 0
        for t in range(n_rows):
            bar = bool(present[t, j])
            idle = 0 if bar else idle + 1
            blocked = cool > 0
            was = state
            reason = ""
            if was and not bar and idle >= 21:
                reason = "absent"
            elif was and bar:
                c = float(close[t, j])
                bars += 1
                if not math.isnan(c):
                    high = c if math.isnan(high) else max(high, c)
                for r in rules:
                    k = r["kind"]
                    if k == "stop_loss":
                        hit = (not math.isnan(c)) and c <= ref * (1 - r["fraction"])
                    elif k == "trailing_stop":
                        hit = (not math.isnan(c)) and c <= high * (1 - r["fraction"])
                    elif k == "take_profit":
                        hit = (not math.isnan(c)) and c >= ref * (1 + r["fraction"])
                    elif k == "atr_stop":
                        a = float(atr[r["period"]][t, j])
                        base = high if r["trailing"] else ref
                        hit = not (math.isnan(c) or math.isnan(a)) and c <= base - r["multiple"] * a
                    elif k == "time_stop":
                        hit = bars >= r["bars"]
                    else:
                        hit = bool(entry_known_false[t, j])
                    if hit:
                        reason = k
                        break
                if not reason and exit_[t, j]:
                    reason = "condition"
            if reason:
                state = False
                why[t, j] = reason
            elif not was and bar and entry[t, j] and not exit_[t, j] and not blocked:
                c = float(close[t, j])
                usable = (not price or not math.isnan(c)) and (not fraction or (not math.isnan(c) and c > 0))
                if usable:
                    state, ref, high, bars = True, c, c, 0
            if reason:
                cool = cooldown
            elif bar:
                cool = max(cool - 1, 0)
            held[t, j] = state
    return held, why


# --- reference evaluator (independent loops) --------------------------------------------------------------------------


def _k3_and(xs):
    return F if F in xs else (U if U in xs else T)


def _k3_or(xs):
    return T if T in xs else (U if U in xs else F)


def _k3_not(x):
    return {T: F, F: T, U: U}[x]


class Reference:
    """Per-column, per-bar symbols T / F / U of a CONCRETE condition (dict form)."""

    def __init__(self, panels: RawPanels):
        self.panels = panels
        self.present = panels.present_values()
        self.memo = {}

    def series(self, op, j):
        if op["kind"] == "price":
            return list(self.panels.values(op["field"])[:, j])
        if op["kind"] == "indicator":
            key = (op["code"], tuple(sorted(op["params"].items())))
            if key not in self.memo:
                self.memo[key] = INDICATORS[op["code"]].compute(self.panels, op["params"])
            return list(self.memo[key][op["output"]].to_numpy()[:, j])
        return [float(op["value"])] * len(self.panels.index)

    def operand(self, op, j):
        """Value at each row of column j, on the listing's own clock (lag counts own bars; non-bars None)."""
        if op["kind"] == "scaled":
            inner, own = self.operand(op["operand"], j)
            return [None if v is None else v * float(op["factor"]) for v in inner], own
        s = self.series(op, j)
        own = [t for t in range(len(s)) if self.present[t, j]]
        lag = op.get("lag", 0)
        out = [None] * len(s)
        for i, t in enumerate(own):
            out[t] = s[own[i - lag]] if i - lag >= 0 else math.nan
        return out, own

    def node(self, n, j):
        kind = n["kind"]
        rows = len(self.panels.index)
        own = [t for t in range(rows) if self.present[t, j]]
        out = [U] * rows
        if kind == "compare":
            left, _ = self.operand(n["left"], j)
            right, _ = self.operand(n["right"], j)
            rel = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b,
                   "<=": lambda a, b: a <= b}
            for i, t in enumerate(own):
                a, b = left[t], right[t]
                if n["op"] in rel:
                    out[t] = U if (math.isnan(a) or math.isnan(b)) else (T if rel[n["op"]](a, b) else F)
                    continue
                if i == 0:
                    out[t] = U
                    continue
                pa, pb = left[own[i - 1]], right[own[i - 1]]
                if any(math.isnan(x) for x in (a, b, pa, pb)):
                    out[t] = U
                elif n["op"] == "crosses_above":
                    out[t] = T if (a > b and pa <= pb) else F
                else:
                    out[t] = T if (a < b and pa >= pb) else F
            return out
        if kind in ("and", "or"):
            kids = [self.node(c, j) for c in n["conditions"]]
            f = _k3_and if kind == "and" else _k3_or
            for t in own:
                out[t] = f([k[t] for k in kids])
            return out
        if kind == "not":
            kid = self.node(n["condition"], j)
            for t in own:
                out[t] = _k3_not(kid[t])
            return out
        kid = self.node(n["condition"], j)
        bars = n["bars"]
        for i, t in enumerate(own):
            window = [kid[own[x]] if x >= 0 else U for x in range(i - bars + 1, i + 1)]
            out[t] = _k3_and(window)
        return out

    def truth(self, n):
        cols = range(len(self.panels.columns))
        sym = np.array([self.node(n, j) for j in cols], dtype=object).T.reshape(len(self.panels.index),
                                                                                  len(self.panels.columns))
        return sym == T, sym != U


# --- panels -----------------------------------------------------------------------------------------------------------


def panels_from(columns: dict[str, dict[str, list]], present: dict[str, list] | None = None) -> RawPanels:
    """Panels from {symbol: {field: values}} (missing fields: close for prices, 1.0 for volume)."""
    n = len(next(iter(columns.values()))["close"])
    idx = pd.RangeIndex(n)
    frames = {}
    for f in FIELDS:
        cols = {}
        for s, c in columns.items():
            close = np.array(c["close"], dtype="float64")
            default = close if f != "volume" else np.where(np.isnan(close), np.nan, 1.0)
            cols[s] = np.array(c.get(f, default), dtype="float64")
        frames[f] = pd.DataFrame(cols, index=idx)
    pres = (None if present is None
            else pd.DataFrame({s: np.array(v, dtype=bool) for s, v in present.items()}, index=idx))
    return RawPanels(**frames, present=pres)


def one(close, present=None, **fields) -> RawPanels:
    return panels_from({"X": {"close": close, **fields}}, None if present is None else {"X": present})


def without_params(t: dict) -> dict:
    return copy.deepcopy(t)
