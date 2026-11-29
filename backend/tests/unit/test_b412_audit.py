"""B4.1.2 independent audit of the rule grammar, kept as a permanent regression file (always collected).

Written by the independent auditor (red team) and kept after the fixes. Independent of tests/rules_trees.py: own
builders, own random generator (random.Random, fixed seeds) and an own loop evaluator written from
docs/STRATEGY_RULES.md only.

* ``test_generated_*`` / ``test_validated_wild_*``: the engine equals the independent evaluator (value / known / defined
  and position) and is truncation-invariant at every bar, on generated trees and random panels;
* ``test_fixed_*``: each audit finding that was fixed (H1 guard, M1, M2, M3, M4, M6, L1-L7), asserting the FIXED
  behaviour;
* ``test_documented_*``: behaviour kept on purpose and documented in docs/STRATEGY_RULES.md (L8, L9 and the identity
  blind spot that the static guard closes).
"""

from __future__ import annotations

import ast
import importlib
import json
import math
import random
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from lmf_quant.strategies import rules as rules_pkg
from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels
from lmf_quant.strategies.indicators.registry import INDICATORS
from lmf_quant.strategies.rules.canonical import (
    canonical_json,
    canonical_text,
    definition_hash,
    read_definition,
)
from lmf_quant.strategies.rules.evaluate import NotEvaluatedInGrammarV1, evaluate, position_state
from lmf_quant.strategies.rules.grammar import RuleValidationError
from lmf_quant.strategies.rules.validate import validate_definition
from tests.import_guard import package_violations

pytestmark = pytest.mark.strategy_research
NAN = float("nan")


# --- own builders -----------------------------------------------------------------------------------------------------


def P(field="close", lag=0):
    return {"kind": "price", "field": field, "lag": lag}


def I(code, output="value", lag=0, **params):  # noqa: E743
    return {"kind": "indicator", "code": code, "params": params, "output": output, "lag": lag}


def C(value, unit="price"):
    return {"kind": "constant", "value": value, "unit": unit}


def S(operand, factor):
    return {"kind": "scaled", "operand": operand, "factor": factor}


def CMP(left, op, right):
    return {"kind": "compare", "op": op, "left": left, "right": right}


def AND(*c):
    return {"kind": "and", "conditions": list(c)}


def OR(*c):
    return {"kind": "or", "conditions": list(c)}


def NOT(c):
    return {"kind": "not", "condition": c}


def PERSIST(c, n):
    return {"kind": "persist", "condition": c, "bars": n}


EQUAL = {"kind": "equal_weight", "basis": "active", "max_positions": None, "selection": "held_then_symbol"}


def TREE(entry, exit=None, parameters=None, exits=(), sizing=None, cooldown=0, rebalance="D"):
    return {"grammar_version": 1, "parameters": dict(parameters or {}), "entry": entry, "exit": exit,
            "position": {"side": "long", "on_conflict": "exit", "cooldown_bars": cooldown},
            "exits": list(exits), "sizing": sizing or dict(EQUAL), "rebalance": rebalance}


def STOP(fraction):
    return {"kind": "stop_loss", "fraction": fraction, "reference": "entry_close", "trigger": "close"}


def TAKE(fraction):
    return {"kind": "take_profit", "fraction": fraction, "reference": "entry_close", "trigger": "close"}


def IPAR(default, lo, hi):
    return {"type": "int", "default": default, "min": lo, "max": hi}


def FPAR(default, lo, hi):
    return {"type": "float", "default": default, "min": lo, "max": hi}


# --- panels -----------------------------------------------------------------------------------------------------------


def make_panels(vals: dict, present: np.ndarray, index=None) -> RawPanels:
    t, n = present.shape
    idx = index if index is not None else pd.date_range("2021-01-01", periods=t, freq="D")
    cols = [f"S{j}" for j in range(n)]
    frames = {f: pd.DataFrame(np.asarray(vals[f], dtype=float).reshape(t, n), index=idx, columns=cols) for f in FIELDS}
    return RawPanels(**frames, present=pd.DataFrame(present.copy(), index=idx, columns=cols))


def random_panels(rng: random.Random, t: int, n: int) -> RawPanels:
    idx = pd.date_range("2021-01-01", periods=t, freq="D")
    pres = np.zeros((t, n), dtype=bool)
    vals = {f: np.full((t, n), NAN) for f in FIELDS}
    for j in range(n):
        mode = rng.choice(["all", "all", "all", "weekday", "random", "late", "none", "allnan", "single"])
        if t == 0:
            m = np.zeros(0, dtype=bool)
        elif mode in ("all", "allnan"):
            m = np.ones(t, dtype=bool)
        elif mode == "weekday":
            m = np.array([idx[k].weekday() < 5 for k in range(t)], dtype=bool)
        elif mode == "random":
            m = np.array([rng.random() < 0.7 for _ in range(t)], dtype=bool)
        elif mode == "late":
            m = np.arange(t) >= rng.randrange(t)
        elif mode == "none":
            m = np.zeros(t, dtype=bool)
        else:
            m = np.zeros(t, dtype=bool)
            m[rng.randrange(t)] = True
        pres[:, j] = m
        c = rng.choice([2.0, 10.0, 100.0])
        for k in range(t):
            if not m[k] or mode == "allnan":
                continue
            c = max(0.5, round((c + rng.choice([-1, -0.5, 0, 0, 0.5, 1]) * max(0.5, c * 0.02)) * 2) / 2)
            if rng.random() < 0.08:
                continue                                   # missing bar: a session row without data
            o = max(0.5, round((c + rng.choice([-0.5, 0, 0.5])) * 2) / 2)
            vals["open"][k, j] = o
            vals["close"][k, j] = c
            vals["high"][k, j] = max(o, c) + rng.choice([0, 0.5, 1.0])
            vals["low"][k, j] = max(0.25, min(o, c) - rng.choice([0, 0.5]))
            vals["volume"][k, j] = float(rng.choice([0, 100, 200, 300, 1000]))
            if rng.random() < 0.05:
                vals["volume"][k, j] = NAN                 # partial: only the volume is missing
    return make_panels(vals, pres, idx)


def head(p: RawPanels, k: int) -> RawPanels:
    idx = p.index[:k]
    frames = {f: pd.DataFrame(np.array(p.values(f)[:k]), index=idx, columns=p.columns) for f in FIELDS}
    return RawPanels(**frames, present=pd.DataFrame(np.array(p.present_values()[:k]), index=idx, columns=p.columns))


# --- own reference evaluator (loops, from docs/STRATEGY_RULES.md "Avaliação") -----------------------------------------

_REL = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}
_CROSS = {"crosses_above": (">", "<="), "crosses_below": ("<", ">=")}


class Ref:
    def __init__(self, panels: RawPanels):
        self.p = panels
        self.pres = np.array(panels.present_values())
        self.t, self.n = self.pres.shape
        self.bars = [list(np.flatnonzero(self.pres[:, j])) for j in range(self.n)]

    def lagged(self, base, lag):
        out = np.full((self.t, self.n), NAN)
        for j, rows in enumerate(self.bars):
            for i, r in enumerate(rows):
                if i - lag >= 0:
                    out[r, j] = base[rows[i - lag], j]
        return out

    def operand(self, op):
        k = op["kind"]
        if k == "constant":
            out = np.full((self.t, self.n), NAN)
            out[self.pres] = float(op["value"])
            return out
        if k == "scaled":
            with np.errstate(over="ignore"):
                return self.operand(op["operand"]) * float(op["factor"])
        if k == "price":
            base = np.array(self.p.values(op["field"]))
        else:
            base = INDICATORS[op["code"]].compute(self.p, dict(op["params"]))[op["output"]].to_numpy()
        return self.lagged(base, int(op["lag"]))

    def cond(self, node):
        """(tri, defined): tri is an object array of True / False / None (unknown)."""
        tri = np.full((self.t, self.n), None, dtype=object)
        dfn = np.zeros((self.t, self.n), dtype=bool)
        k = node["kind"]
        if k == "compare":
            left, right = self.operand(node["left"]), self.operand(node["right"])
            for j, rows in enumerate(self.bars):
                for i, r in enumerate(rows):
                    a, b = left[r, j], right[r, j]
                    ok = not (math.isnan(a) or math.isnan(b))
                    if node["op"] in _CROSS:
                        if i == 0:
                            ok = False
                        else:
                            q = rows[i - 1]
                            pa, pb = left[q, j], right[q, j]
                            ok = ok and not (math.isnan(pa) or math.isnan(pb))
                    if not ok:
                        continue
                    if node["op"] in _CROSS:
                        now, before = _CROSS[node["op"]]
                        tri[r, j] = bool(_REL[now](a, b) and _REL[before](pa, pb))
                    else:
                        tri[r, j] = bool(_REL[node["op"]](a, b))
                    dfn[r, j] = True
            return tri, dfn
        if k in ("and", "or"):
            kids = [self.cond(c) for c in node["conditions"]]
            for j, rows in enumerate(self.bars):
                for r in rows:
                    xs = [kt[r, j] for kt, _ in kids]
                    if k == "and":
                        tri[r, j] = False if any(x is False for x in xs) else (None if any(x is None for x in xs)
                                                                               else True)
                    else:
                        tri[r, j] = True if any(x is True for x in xs) else (None if any(x is None for x in xs)
                                                                             else False)
                    dfn[r, j] = all(kd[r, j] for _, kd in kids)
            return tri, dfn
        if k == "not":
            ct, cd = self.cond(node["condition"])
            for j, rows in enumerate(self.bars):
                for r in rows:
                    tri[r, j] = None if ct[r, j] is None else (not ct[r, j])
                    dfn[r, j] = cd[r, j]
            return tri, dfn
        assert k == "persist"
        n = int(node["bars"])
        ct, cd = self.cond(node["condition"])
        for j, rows in enumerate(self.bars):
            for i, r in enumerate(rows):
                win = rows[max(0, i - n + 1): i + 1]
                xs = [ct[q, j] for q in win]
                if any(x is False for x in xs):
                    tri[r, j] = False
                elif len(win) == n and all(x is True for x in xs):
                    tri[r, j] = True
                dfn[r, j] = len(win) == n and all(cd[q, j] for q in win)
        return tri, dfn

    def position(self, entry_tri, exit_tri, cooldown):
        out = np.zeros((self.t, self.n), dtype=bool)
        for j in range(self.n):
            state, last_exit, i = False, -10**9, -1
            for r in range(self.t):
                if self.pres[r, j]:
                    i += 1
                    e = entry_tri[r, j] is True
                    x = exit_tri is not None and exit_tri[r, j] is True
                    if state and x:
                        state, last_exit = False, i
                    elif not state and e and not x and i - last_exit > cooldown:
                        state = True
                out[r, j] = state
        return out


def own_substitute(node, values):
    if isinstance(node, dict):
        return {k: (own_substitute(v, values) if k != "parameters" else {}) for k, v in node.items()}
    if isinstance(node, list):
        return [own_substitute(v, values) for v in node]
    if isinstance(node, str) and node.startswith("$") and node[1:] in values:
        return values[node[1:]]
    return node


def _is_true(x):
    return x is True


def _is_known(x):
    return x is not None


def assert_truth_equal(truth, ref_pair, label=""):
    tri, dfn = ref_pair
    v, k, d = (truth.value.to_numpy(dtype=bool), truth.known.to_numpy(dtype=bool), truth.defined.to_numpy(dtype=bool))
    rv = np.array([[_is_true(x) for x in row] for row in tri], dtype=bool).reshape(tri.shape)
    rk = np.array([[_is_known(x) for x in row] for row in tri], dtype=bool).reshape(tri.shape)
    assert not (v & ~k).any(), f"{label}: an unknown is true"
    assert np.array_equal(v, rv), f"{label}: value differs\n{v.astype(int)}\n{rv.astype(int)}"
    assert np.array_equal(k, rk), f"{label}: known differs\n{k.astype(int)}\n{rk.astype(int)}"
    assert np.array_equal(d, dfn), f"{label}: defined differs\n{d.astype(int)}\n{dfn.astype(int)}"


# --- own random tree generator ----------------------------------------------------------------------------------------

IND_GEN = {
    "SMA": lambda r: {"period": r.randint(1, 6)},
    "EMA": lambda r: {"period": r.randint(1, 6)},
    "WMA": lambda r: {"period": r.randint(1, 6)},
    "ROC": lambda r: {"period": r.randint(1, 4)},
    "RSI": lambda r: {"period": r.randint(2, 5)},
    "MACD": lambda r: {"fast": r.randint(1, 3), "slow": r.randint(4, 7), "signal": r.randint(1, 3)},
    "STOCHASTIC": lambda r: {"k_period": r.randint(1, 4), "d_period": r.randint(1, 3)},
    "BOLLINGER": lambda r: {"period": r.randint(2, 5), "num_std": r.choice([1, 1.5, 2]), "ddof": r.choice([0, 1])},
    "TRUE_RANGE": lambda r: {},
    "ATR": lambda r: {"period": r.randint(1, 4)},
    "VOLATILITY": lambda r: {"period": r.randint(2, 4), "returns": r.choice(["simple", "log"]),
                             "ddof": r.choice([0, 1]), "periods_per_year": r.choice([None, 252, 365.25])},
    "ZSCORE": lambda r: {"period": r.randint(2, 4), "ddof": r.choice([0, 1])},
    "DONCHIAN": lambda r: {"period": r.randint(1, 4)},
    "ROLLING_MAX": lambda r: {"period": r.randint(1, 4)},
    "ROLLING_MIN": lambda r: {"period": r.randint(1, 4)},
    "OBV": lambda r: {},
    "VOLUME_SMA": lambda r: {"period": r.randint(1, 4)},
    "RELATIVE_VOLUME": lambda r: {"period": r.randint(1, 4)},
}
OPS = (">", ">=", "<", "<=", "crosses_above", "crosses_below")


class Gen:
    def __init__(self, seed, use_params=True, wild=False):
        self.r = random.Random(seed)
        self.params: dict = {}
        self.use_params = use_params
        self.wild = wild

    def ref(self, name, decl):
        self.params.setdefault(name, decl)
        return "$" + name

    def lag(self):
        if self.use_params and self.r.random() < 0.1:
            return self.ref("lg", IPAR(1, 0, 2))
        if self.wild and self.r.random() < 0.2:
            return self.r.choice([0, 7, 50, 999, 1000])
        return self.r.choice([0, 0, 0, 1, 2, 3])

    def base(self, unit=None):
        choices = [("price", f, "volume" if f == "volume" else "price") for f in FIELDS]
        choices += [("indicator", (code, o), spec.invariance[o]) for code, spec in INDICATORS.items()
                    for o in spec.outputs]
        if unit is not None:
            choices = [c for c in choices if c[2] == unit]
        if not choices:
            return None
        kind, what, u = self.r.choice(choices)
        if kind == "price":
            return P(what, self.lag()), u
        code, out = what
        params = IND_GEN[code](self.r)
        if self.use_params and code in ("SMA", "EMA") and self.r.random() < 0.3:
            params["period"] = self.ref("per", IPAR(3, 1, 6))
        if self.wild and "period" in params and self.r.random() < 0.2:
            params["period"] = self.r.choice([1, 2, 100, 500])
            try:
                INDICATORS[code].parse(params)
            except Exception:
                params = IND_GEN[code](self.r)
        return I(code, out, self.lag(), **params), u

    def constant(self, unit):
        if self.use_params and self.r.random() < 0.15:
            return C(self.ref("cv", FPAR(1.0, -5.0, 50.0)), unit)
        pool = [0, 0.0, -0.0, 1, 1.5, 2.0, 10, 50, 100, -1, 1e-3, 1000, 0.5, 2.5]
        if self.wild:
            pool += [1e300, -1e300, 5e-324, 2 ** 60, 1e16]
        return C(self.r.choice(pool), unit)

    def factor(self):
        if self.use_params and self.r.random() < 0.2:
            return self.ref("k", FPAR(1.0, 0.5, 2.0))
        pool = [0.5, 1.02, 2, 1.0, 0.98]
        if self.wild:
            pool += [1e300, 1e-300, 5e-324]
        return self.r.choice(pool)

    def operand(self, unit=None, allow_const=True):
        x = self.r.random()
        if allow_const and unit is not None and x < 0.2:
            return self.constant(unit), unit
        got = self.base(unit)
        if got is None:
            return self.constant(unit), unit
        op, u = got
        if x > 0.85:
            op = S(op, self.factor())
        return op, u

    def compare(self):
        left, u = self.operand(None, allow_const=False)
        right, _ = self.operand(u)
        if self.r.random() < 0.5:
            left, right = right, left
        return CMP(left, self.r.choice(OPS), right)

    def condition(self, depth):
        if depth <= 1 or self.r.random() < 0.35:
            return self.compare()
        k = self.r.choice(["and", "or", "not", "persist"])
        if k in ("and", "or"):
            kids = [self.condition(depth - 1) for _ in range(self.r.randint(1, 4))]
            return AND(*kids) if k == "and" else OR(*kids)
        if k == "not":
            return NOT(self.condition(depth - 1))
        if self.use_params and self.r.random() < 0.2:
            bars = self.ref("pb", IPAR(2, 1, 4))
        else:
            bars = self.r.choice([1, 2, 3, 5] + ([200, 1000] if self.wild else []))
        return PERSIST(self.condition(depth - 1), bars)

    def tree(self, depth=4):
        entry = self.condition(depth)
        exit_ = self.condition(depth) if self.r.random() < 0.8 else None
        cooldown = self.r.choice([0, 0, 1, 2])
        if self.use_params and self.r.random() < 0.15:
            cooldown = self.ref("cd", IPAR(1, 0, 3))
        return TREE(entry, exit_, parameters=dict(self.params), cooldown=cooldown)


def random_assignment(rng, params):
    out = {}
    for name, p in params.items():
        if rng.random() < 0.5:
            out[name] = rng.randint(p["min"], p["max"]) if p["type"] == "int" else rng.uniform(p["min"], p["max"])
    return out


def full_values(params, assignment):
    vals = {n: p["default"] for n, p in params.items()}
    vals.update(assignment)
    return {n: (int(v) if params[n]["type"] == "int" else float(v)) for n, v in vals.items()}


def test_generator_covers_every_indicator():
    assert set(IND_GEN) == set(INDICATORS)


# --- 1. causality, K3 and the state machine against the independent evaluator ----------------------------------------

N_TREES = 300                       # 500 in the audit run (170 s on the audit machine); 300 here (~25 s)


def _check_tree(seed, raw, stats):
    prng = random.Random(10_000 + seed)
    for rep_i in range(2):
        t = prng.choice([1, 2, 3, 9, 14, 24]) if rep_i == 0 else prng.choice([20, 40])
        n = prng.randint(1, 4)
        panels = random_panels(prng, t, n)
        assignment = random_assignment(prng, raw["parameters"])
        concrete = own_substitute(raw, full_values(raw["parameters"], assignment))
        ev = evaluate(raw, panels, assignment)
        ref = Ref(panels)
        ent = ref.cond(concrete["entry"])
        assert_truth_equal(ev.entry, ent, label=f"seed {seed} entry")
        ext = None
        if concrete["exit"] is not None:
            ext = ref.cond(concrete["exit"])
            assert_truth_equal(ev.exit, ext, label=f"seed {seed} exit")
        pos = position_state(raw, panels, assignment).to_numpy(dtype=bool)
        cd = int(concrete["position"]["cooldown_bars"])
        assert np.array_equal(pos, ref.position(ent[0], None if ext is None else ext[0], cd)), f"seed {seed} pos"
        stats["evaluated"] += 1
        if rep_i:
            continue
        for k in range(1, t + 1):                           # truncation at EVERY bar
            sub = head(panels, k)
            e2 = evaluate(raw, sub, assignment)
            for full, part in ((ev.entry, e2.entry), (ev.exit, e2.exit)):
                if full is None:
                    continue
                for a in ("value", "known", "defined"):
                    assert np.array_equal(getattr(full, a).to_numpy()[:k], getattr(part, a).to_numpy()), (seed, k, a)
            p2 = position_state(raw, sub, assignment).to_numpy(dtype=bool)
            assert np.array_equal(pos[:k], p2), (seed, k, "position")
            stats["truncations"] += 1


def test_generated_trees_equal_the_independent_evaluator_and_are_truncation_invariant_at_every_bar():
    stats = Counter()
    invalid = []
    t0 = time.perf_counter()
    for seed in range(N_TREES):
        raw = Gen(seed).tree(depth=4)
        rep = validate_definition(raw)
        if not rep.ok:
            stats["invalid"] += 1
            invalid.append([(e.path, e.code, e.message[:80]) for e in rep.errors][:2])
            continue
        _check_tree(seed, raw, stats)
    print(f"\n[audit] generated trees: {dict(stats)} in {time.perf_counter() - t0:.1f}s; invalid: {invalid[:6]}")
    assert stats["invalid"] <= N_TREES * 0.25, invalid
    assert stats["evaluated"] >= 2 * N_TREES * 0.75


def test_validated_wild_trees_never_raise_at_evaluation():
    """Fuzz: big lags / persistence, extreme constants and factors, empty / single-row panels."""
    seen = Counter()
    errors = []
    for seed in range(250):
        raw = Gen(50_000 + seed, wild=True).tree(depth=5)
        rep = validate_definition(raw)
        if not rep.ok:
            seen["invalid:" + rep.errors[0].code] += 1
            continue
        prng = random.Random(seed)
        for t in (0, 1, 2, 7):
            try:
                panels = random_panels(prng, t, prng.randint(1, 3))
            except Exception as exc:                        # panel construction itself (t == 0)
                seen["panels:" + type(exc).__name__] += 1
                continue
            try:
                assignment = random_assignment(prng, raw["parameters"])
                ev = evaluate(raw, panels, assignment)
                position_state(raw, panels)
                concrete = own_substitute(raw, full_values(raw["parameters"], assignment))
                assert_truth_equal(ev.entry, Ref(panels).cond(concrete["entry"]), label=f"wild {seed} t={t}")
                seen["ok"] += 1
            except NotEvaluatedInGrammarV1:
                seen["not_evaluated"] += 1
            except Exception as exc:
                errors.append((seed, t, type(exc).__name__, str(exc)[:200]))
    print(f"\n[audit] wild fuzz: {dict(seen)}; errors: {errors[:5]}")
    assert not errors


# --- 2. hand truth tables ---------------------------------------------------------------------------------------------


def _tf(s):
    return {"T": 2.0, "F": 1.0, "U": NAN, "N": NAN}[s]


def _state_panel(entry, exit_):
    t = len(entry)
    pres = np.array([[c != "N"] for c in entry], dtype=bool)
    vals = {f: np.full((t, 1), NAN) for f in FIELDS}
    for k in range(t):
        if entry[k] == "N":
            continue
        vals["close"][k, 0] = _tf(entry[k])
        vals["open"][k, 0] = _tf(exit_[k])
        vals["volume"][k, 0] = 1.0
    return make_panels(vals, pres)


@pytest.mark.parametrize("entry, exit_, cd, expected", [
    ("TTFF", "FFTF", 0, "1100"),
    ("TT", "TF", 0, "01"),              # flat: entry and exit on the same bar -> exit wins, stays flat
    ("TTT", "FTF", 0, "101"),           # long: exit wins; re-entry next bar with cooldown 0
    ("UTU", "FFU", 0, "011"),           # unknown entry does not enter, unknown exit does not leave
    ("TFTTT", "FTFFF", 2, "10001"),     # cooldown 2: two own bars blocked
    ("TFNTTT", "FTNFFF", 2, "100001"),  # non-session row: not a bar, state carries, not counted by the cooldown
    ("TFUTT", "FTUFF", 2, "10001"),     # a missing bar (session without data) IS a bar: counted by the cooldown
    ("FFT", "FTF", 5, "001"),           # an exit while flat starts no cooldown
])
def test_state_machine_by_hand(entry, exit_, cd, expected):
    raw = TREE(CMP(P("close"), ">", C(1.5)), CMP(P("open"), ">", C(1.5)), cooldown=cd)
    got = position_state(raw, _state_panel(entry, exit_)).iloc[:, 0].to_numpy()
    assert "".join("1" if x else "0" for x in got) == expected


def _sym(truth):
    v, k = truth.value.iloc[:, 0].to_numpy(), truth.known.iloc[:, 0].to_numpy()
    return "".join("T" if a else ("F" if b else "U") for a, b in zip(v, k, strict=True))


def _one(close):
    t = len(close)
    vals = {f: np.full((t, 1), NAN) for f in FIELDS}
    vals["close"][:, 0] = close
    vals["open"][:, 0] = [1.0] * t
    return make_panels(vals, np.ones((t, 1), dtype=bool))


def test_cross_and_persist_by_hand():
    close = [1, 2, 3, 2, 2, 3, NAN, 3, 1, 3]
    ev = evaluate(TREE(CMP(P(), "crosses_above", C(2.0)), CMP(P(), "crosses_below", C(2.0))), _one(close))
    assert _sym(ev.entry) == "UFTFFTUUFT"
    assert _sym(ev.exit) == "UFFFFFUUTF"
    seq = "TTTFTTTUTT"
    ev = evaluate(TREE(PERSIST(CMP(P(), ">", C(1.5)), 3), CMP(P(), "<", C(0.0))), _one([_tf(c) for c in seq]))
    assert _sym(ev.entry) == "UUTFFFTUUU"
    ev = evaluate(TREE(CMP(P(), "crosses_above", P("close", 2)), CMP(P(), "<", C(0.0))), _one([1, 2, 3, 1, 5, 5]))
    assert _sym(ev.entry) == "UUUFTF"


# --- 3. fixed findings ------------------------------------------------------------------------------------------------

BIG = json.loads("1" + "0" * 400)          # what json.loads gives for a 401-digit literal: a Python int


@pytest.mark.parametrize("where", ["constant", "factor", "float_parameter", "stop_fraction"])
def test_fixed_m1_a_huge_integer_is_a_rule_error_not_an_overflow_crash(where):
    raw = TREE(CMP(P(), ">", C(100.0)), CMP(P(), "<", C(1.0)))
    if where == "constant":
        raw["entry"] = CMP(P(), ">", C(BIG))
    elif where == "factor":
        raw["entry"] = CMP(P(), ">", S(P("open"), BIG))
    elif where == "float_parameter":
        raw["parameters"] = {"x": FPAR(1.0, 0.0, BIG)}
        raw["entry"] = CMP(P(), ">", C("$x"))
    else:
        raw["exits"] = [STOP(BIG)]
    rep = validate_definition(raw)          # never raises for an invalid tree
    assert not rep.ok and all(e.code == "schema.value_error" for e in rep.errors), rep.errors


def _limit_tree(n_literal: int):
    periods = [2, 100] + list(range(3, 3 + n_literal - 2))                      # n distinct literal SMA calls
    comps = [CMP(P(), ">", I("SMA", period=p)) for p in periods] + [CMP(P(), ">", I("SMA", period="$a"))]
    return TREE(OR(*comps), CMP(P(), "<", C(1.0)), parameters={"a": IPAR(2, 2, 100)})


def test_fixed_m2a_the_indicator_call_limit_holds_for_every_in_range_assignment():
    """Counted with references unresolved: 32 literal calls + SMA($a) is refused at validation (it could reach 33)."""
    rep = validate_definition(_limit_tree(32))
    assert [(e.path, e.code) for e in rep.errors] == [("", "limit_indicators")]
    raw = _limit_tree(31)
    assert validate_definition(raw).ok
    panels = random_panels(random.Random(1), 6, 1)
    for a in (2, 50, 100):
        evaluate(raw, panels, {"a": a})                                          # never refused inside its range


def test_fixed_m2b_a_float_parameter_cannot_feed_an_integer_or_literal_slot():
    raw = TREE(CMP(P(), ">", I("BOLLINGER", "upper", period=3, num_std=2, ddof="$d")), CMP(P(), "<", C(1.0)),
               parameters={"d": FPAR(0.0, 0.0, 1.0)})
    assert [(e.path, e.code) for e in validate_definition(raw).errors] == [("entry.right.params.ddof", "param_type")]
    raw = TREE(CMP(P(), ">", I("SMA", period="$p")), None, parameters={"p": FPAR(20.0, 10.0, 30.0)})
    assert [e.code for e in validate_definition(raw).errors] == ["param_type"]


def test_fixed_l4_a_refused_and_a_valid_tree_never_share_a_canonical_text():
    a = TREE(CMP(P(), ">", I("SMA", period=20)), CMP(P(), "<", C(1.0)))
    b = TREE(CMP(P(), ">", I("SMA", period=20.0)), CMP(P(), "<", C(1.0)))
    assert validate_definition(a).ok
    assert [e.code for e in validate_definition(b).errors] == ["schema.value_error"]
    with pytest.raises(RuleValidationError):
        canonical_text(b)                                     # refused at read: no text to collide with


def test_fixed_l4_real_indicator_parameters_keep_validating_after_canonicalization():
    raw = TREE(AND(CMP(P(), ">", I("BOLLINGER", "upper", period=20, num_std=2.5, ddof=0)),
                   CMP(I("VOLATILITY", period=20, returns="simple", ddof=1, periods_per_year=252), ">",
                       C(0.2, "ratio"))),
               CMP(P(), "<", C(1.0)))
    cj = canonical_json(raw)
    assert validate_definition(cj).ok
    assert canonical_text(cj) == canonical_text(raw)


def test_fixed_l1_an_overflowed_scaled_operand_is_unknown_and_the_factor_is_bounded():
    t = 3
    vals = {f: np.full((t, 1), 1e306) for f in FIELDS}
    raw = TREE(CMP(S(P(), 1000), ">", P("open")), CMP(P(), "<", C(1.0)))
    ev = evaluate(raw, make_panels(vals, np.ones((t, 1), dtype=bool)))
    assert not ev.entry.known.to_numpy().any()               # 1e306 x 1000 = inf: not a value
    assert [e.code for e in validate_definition(TREE(CMP(S(P(), 1000.5), ">", P("open")))).errors] == [
        "schema.value_error"]


def test_fixed_l2_a_copied_instance_is_read_again_and_validate_definition_never_raises():
    t = read_definition(TREE(CMP(P(), ">", P("open")), CMP(P(), "<", P("open"))))
    bad = t.model_copy(update={"position": t.position.model_copy(update={"cooldown_bars": -5})})
    rep = validate_definition(bad)
    assert not rep.ok and rep.errors[0].path == "position.cooldown_bars"
    with pytest.raises(RuleValidationError):
        canonical_text(bad)                                   # never canonicalized unread


def test_fixed_l3_a_reference_with_a_trailing_newline_is_a_schema_error():
    raw = TREE(CMP(P("close", "$fast\n"), ">", P("open")), CMP(P(), "<", P("open")),
               parameters={"fast": IPAR(1, 0, 3)})
    with pytest.raises(RuleValidationError) as info:
        read_definition(raw)
    assert info.value.issues[0].code.startswith("schema.")


def test_fixed_m3_a_changed_indicator_params_schema_is_caught_by_the_freeze_pin():
    """Policy: a new or changed parameter means a NEW indicator code. The additive change the auditor made (SMA gets a
    defaulted price field) no longer slips through: the frozen Params pin of SMA no longer matches."""
    from lmf_quant.strategies.indicators.averages import PeriodParams
    from tests.unit.test_rules_freeze import INDICATOR_PARAMS, schema_hash

    class PeriodParams2(PeriodParams):
        price: Literal["close", "typical"] = "close"          # additive, default = old behaviour

    assert schema_hash(INDICATORS["SMA"].Params) == INDICATOR_PARAMS["SMA"]
    assert schema_hash(PeriodParams2) != INDICATOR_PARAMS["SMA"]


def test_fixed_m4_obv_level_depends_on_the_loaded_history_and_is_flagged():
    t = 30
    rng = random.Random(3)
    vals = {f: np.full((t, 1), NAN) for f in FIELDS}
    c = 10.0
    for k in range(t):
        c = max(1.0, c + rng.choice([-1.0, 1.0]))
        for f in ("open", "high", "low", "close"):
            vals[f][k, 0] = c
        vals["volume"][k, 0] = 100.0 * (1 + k % 3)
    raw = TREE(CMP(I("OBV"), ">", C(0.0, "volume")), CMP(I("OBV"), "<", C(0.0, "volume")))
    full = evaluate(raw, make_panels(vals, np.ones((t, 1), dtype=bool)))
    late = evaluate(raw, make_panels({f: v[10:] for f, v in vals.items()}, np.ones((t - 10, 1), dtype=bool),
                                     index=pd.date_range("2021-01-11", periods=t - 10, freq="D")))
    assert int((full.entry.value.to_numpy()[10:] != late.entry.value.to_numpy()).sum()) > 0   # the fact stands
    rep = validate_definition(raw)
    assert {(w.path, w.code) for w in rep.warnings} >= {("entry.left", "history_dependent"),
                                                         ("exit.left", "history_dependent")}
    assert INDICATORS["OBV"].history_dependent == frozenset({"value"})


def test_fixed_m6_the_exits_block_has_one_order_hence_one_hash():
    a = TREE(CMP(P(), ">", P("open")), None, exits=[STOP(0.05), TAKE(0.2)])
    b = TREE(CMP(P(), ">", P("open")), None, exits=[TAKE(0.2), STOP(0.05)])
    assert validate_definition(a).ok
    assert [(e.path, e.code) for e in validate_definition(b).errors] == [("exits[1]", "exits_order")]


def test_fixed_l5_the_memo_keeps_only_the_outputs_the_tree_reads():
    from lmf_quant.strategies.rules.evaluate import _condition, _Ctx, concrete_tree

    raw = TREE(CMP(P(), ">", I("BOLLINGER", "upper", period=3, num_std=2, ddof=0)), None)
    node = concrete_tree(raw).entry
    ctx = _Ctx(random_panels(random.Random(5), 10, 2), node)
    _condition(ctx, node)
    assert [set(v) for v in ctx.memo.values()] == [{"upper"}]          # not mid / lower / percent_b / bandwidth


def test_fixed_l6_error_messages_are_bounded():
    with pytest.raises(RuleValidationError) as info:
        read_definition({**TREE(CMP(P(), ">", P("open"))), "x" * 1_000_000: 1})
    assert len(str(info.value)) < 2000
    assert info.value.issues[0].code == "limit_text"


def test_fixed_l7_degenerate_trees_warn():
    c = CMP(P(), ">", P("open"))
    assert "entry_equals_exit" in [w.code for w in validate_definition(TREE(c, c)).warnings]
    selfcross = validate_definition(TREE(CMP(P(), "crosses_above", P())))
    assert "degenerate_condition" in [w.code for w in selfcross.warnings]


def test_fixed_m5_free_parameters_need_no_reserved_names():
    raw = TREE(CMP(P("close", "$exit"), ">", P("open")), None, parameters={"exit": IPAR(1, 0, 2)})
    assert validate_definition(raw).ok                        # grids address it as "$exit": no collision possible


# --- documented behaviour (docs/STRATEGY_RULES.md) --------------------------------------------------------------------


def test_documented_l8_the_hash_of_a_parameterised_tree_differs_from_its_literal_and_on_a_range_edit():
    f10 = definition_hash(TREE(CMP(P(), ">", I("SMA", period="$f")), None, parameters={"f": IPAR(10, 2, 50)}))
    lit = definition_hash(TREE(CMP(P(), ">", I("SMA", period=10)), None))
    wider = definition_hash(TREE(CMP(P(), ">", I("SMA", period="$f")), None, parameters={"f": IPAR(10, 2, 60)}))
    assert len({f10, lit, wider}) == 3


def test_documented_l9_numpy_integers_must_be_cast_by_the_grid_code():
    raw = TREE(CMP(P(), ">", I("SMA", period="$f")), None, parameters={"f": IPAR(3, 2, 5)})
    with pytest.raises(RuleValidationError) as info:
        evaluate(raw, random_panels(random.Random(2), 5, 1), {"f": np.int64(4)})
    assert info.value.issues[0].code == "assignment_type"
    evaluate(raw, random_panels(random.Random(2), 5, 1), {"f": int(np.int64(4))})


def test_documented_validation_edges():
    vol = I("VOLATILITY", lag=5, period=20, returns="log", ddof=1, periods_per_year=None)
    sizing = {"kind": "volatility_scaled", "target": 0.1, "max_weight": 1.0, "volatility": vol,
              "when_undefined": "zero_weight", "max_positions": None, "selection": "held_then_symbol"}
    assert validate_definition(TREE(CMP(P(), ">", P("open")), None, sizing=sizing)).ok      # a lagged vol: allowed
    atr = {"kind": "atr_stop", "period": "$p", "multiple": 3, "trailing": False, "reference": "entry_close",
           "anchor": "highest_close", "atr": "current", "trigger": "close"}
    rep = validate_definition(TREE(CMP(P(), ">", P("open")), None, parameters={"p": IPAR(14, 2, 600)}, exits=[atr]))
    assert [(e.path, e.code) for e in rep.errors] == [("exits[0].period", "invalid_params")]
    assert validate_definition(TREE(CMP(P(), ">", S(P("open"), 5e-324)), CMP(P(), "<", P("open")))).ok


# --- identity (H7) ----------------------------------------------------------------------------------------------------

MODS = ("__init__", "grammar", "canonical", "validate", "evaluate")
PROBE = '''
import pandas as pd
from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from .canonical import definition_hash
from .evaluate import position_state
from .validate import require_valid


class Probe(Strategy):
    code = "TEST_B412_AUDIT_PROBE"
    name = "probe"
    version = "0.0.0"
    Params = StrategyParams

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        report = require_valid(None)
        definition_hash(report.tree)
        return position_state(report.tree, None)
'''


def _copy_identity(root: Path, append: dict, extra: dict):
    name = f"b412aud_{uuid.uuid4().hex[:10]}"
    pkg = root / name
    pkg.mkdir(parents=True)
    src = Path(rules_pkg.__file__).parent
    for m in MODS:
        text = ast.unparse(ast.parse((src / f"{m}.py").read_text(encoding="utf-8"))) + "\n"
        (pkg / f"{m}.py").write_text(text + append.get(m, ""), encoding="utf-8")
    for fname, text in extra.items():
        (pkg / fname).write_text(text, encoding="utf-8")
    (pkg / "_probe.py").write_text(PROBE, encoding="utf-8")
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    try:
        probe = importlib.import_module(f"{name}._probe")
        evm = importlib.import_module(f"{name}.evaluate")
        ident = implementation_identity(probe.Probe)
        panels = random_panels(random.Random(7), 12, 2)
        truth = evm.evaluate(TREE(CMP(P(), ">", P("open")), CMP(P(), "<", P("open"))), panels).entry
        behaviour = truth.value.to_numpy().copy()
    finally:
        sys.path.remove(str(root))
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]
    comps = {c["component"].replace(name, "PKG"): c["hash"] for c in ident["components"]}
    return comps, behaviour


SIDE_PATCH = "from .evaluate import _ORDER, _lt\n_ORDER['>'] = _lt\n"


@pytest.mark.parametrize("how", ["package_init", "side_effect_import"])
def test_documented_identity_blind_spot_is_closed_by_the_static_guard(how, tmp_path):
    """strategies/identity.py (frozen with the 9 hashes) still does not see a side-effect import or package __init__
    code: the auditor's attack changes behaviour with NO identity change. The control is the static guard
    (tests/import_guard.py, tests/unit/test_strategies_import_guard.py): the attacked copy violates it."""
    base, b_beh = _copy_identity(tmp_path, {}, {})
    if how == "package_init":
        append, extra = {"__init__": "from . import evaluate as _ev\n_ev._ORDER['>'] = _ev._lt\n"}, {}
    else:
        append, extra = {"evaluate": "from . import _patch\n"}, {"_patch.py": SIDE_PATCH}
    mut, m_beh = _copy_identity(tmp_path, append, extra)
    assert not np.array_equal(b_beh, m_beh), "precondition: the attack changes the behaviour of '>'"
    assert sorted(k for k in base.keys() | mut.keys() if base.get(k) != mut.get(k)) == []      # identity blind
    attacked = tmp_path / "guard_copy"
    attacked.mkdir()
    src = Path(rules_pkg.__file__).parent
    for m in MODS:
        (attacked / f"{m}.py").write_text((src / f"{m}.py").read_text(encoding="utf-8") + "\n" + append.get(m, ""),
                                          encoding="utf-8")
    for fname, text in extra.items():
        (attacked / fname).write_text(text, encoding="utf-8")
    assert package_violations(attacked), "the static guard must refuse the attacked package"
