"""B4.1.1 indicator library: the shared interface (spec, panels, registry) and the helpers the other
test_indicators_*.py modules import (CASES, panels of the OHLCV world, bit comparison)."""

from __future__ import annotations

import ast
import importlib
import json
import pkgutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from lmf_quant.strategies import indicators as indicators_pkg
from lmf_quant.strategies.indicators import registry
from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels
from lmf_quant.strategies.indicators.registry import INDICATORS, compute, get_indicator
from lmf_quant.strategies.indicators.spec import (
    ADDITIVE_RULES,
    INVARIANCE_CLASSES,
    IndicatorParams,
    IndicatorSpec,
)
from tests import ohlcv_world as ow

pytestmark = pytest.mark.strategy_research

# --- shared helpers ---------------------------------------------------------------------------------------------------

# parameter sets exercised for every indicator: the defaults and small windows that leave many bars after the warm-up
CASES: dict[str, list[dict]] = {
    "SMA": [{}, {"period": 1}, {"period": 5}],
    "EMA": [{}, {"period": 1}, {"period": 7}],
    "WMA": [{}, {"period": 1}, {"period": 6}],
    "ROC": [{}, {"period": 1}, {"period": 9}],
    "RSI": [{}, {"period": 2}, {"period": 5}],
    "MACD": [{}, {"fast": 3, "slow": 7, "signal": 4}, {"fast": 1, "slow": 2, "signal": 2}],
    "STOCHASTIC": [{}, {"k_period": 1, "d_period": 1}, {"k_period": 5, "d_period": 3}],
    "BOLLINGER": [{}, {"period": 2}, {"period": 10, "num_std": 1.5, "ddof": 1}],
    "TRUE_RANGE": [{}],
    "ATR": [{}, {"period": 1}, {"period": 5}],
    "VOLATILITY": [{}, {"period": 2, "returns": "log"}, {"period": 10, "ddof": 0, "periods_per_year": 252.0},
                   {"period": 10, "returns": "log", "periods_per_year": 365.0}],
    "ZSCORE": [{}, {"period": 2}, {"period": 10, "ddof": 0}],
    "DONCHIAN": [{}, {"period": 1}, {"period": 10}],
    "ROLLING_MAX": [{}, {"period": 1}, {"period": 10}],
    "ROLLING_MIN": [{}, {"period": 1}, {"period": 10}],
    "OBV": [{}],
    "VOLUME_SMA": [{}, {"period": 1}, {"period": 5}],
    "RELATIVE_VOLUME": [{}, {"period": 1}, {"period": 5}],
}
ALL_CASES = [(code, p) for code, ps in CASES.items() for p in ps]
CASE_IDS = [f"{code}-{json.dumps(p, sort_keys=True)}" for code, p in ALL_CASES]
OUTPUT_CASES = [(code, p, o) for code, p in ALL_CASES for o in INDICATORS[code].outputs]
OUTPUT_IDS = [f"{code}.{o}-{json.dumps(p, sort_keys=True)}" for code, p, o in OUTPUT_CASES]


def world_panels(kind: str = "business", *, sessions: bool = False, adjusted: bool = True) -> RawPanels:
    """Raw panels of the OHLCV world (never filled). ``sessions``: every row of the business world is a session of every
    listing, so EQ_B's NaN bars are MISSING bars (present True); otherwise ``present`` defaults to "has a value" and they
    are skipped like non-session rows."""
    data = ow.market_data(kind, adjusted=adjusted)
    panels = RawPanels.from_bars(data.bars)
    if sessions:
        present = pd.DataFrame(True, index=panels.index, columns=panels.columns)
        panels = RawPanels(**{f: panels.field(f) for f in FIELDS}, present=present)
    return panels


def rows_slice(panels: RawPanels, start: int, stop: int | None = None) -> RawPanels:
    """Positional row slice of the panels (the series as if it started at ``start``)."""
    return RawPanels(**{f: panels.field(f).iloc[start:stop] for f in FIELDS}, present=panels.present.iloc[start:stop])


def bits(frame: pd.DataFrame) -> bytes:
    return np.ascontiguousarray(frame.to_numpy(dtype="float64")).tobytes()


def assert_same_bits(a: pd.DataFrame, b: pd.DataFrame, what: str = "") -> None:
    assert a.index.equals(b.index) and a.columns.equals(b.columns), f"{what}: labels differ"
    if bits(a) != bits(b):
        x, y = a.to_numpy(), b.to_numpy()
        diff = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        r, c = np.argwhere(diff)[0]
        raise AssertionError(f"{what}: first difference at row {r} ({a.index[r]}), column {a.columns[c]}: "
                             f"{x[r, c]!r} vs {y[r, c]!r} ({int(diff.sum())} cells differ)")


def frame_panels(close, high=None, low=None, open_=None, volume=None, present=None) -> RawPanels:
    """One-column panels from lists (high/low default to close, volume to 1)."""
    n = len(close)
    idx = pd.RangeIndex(n)

    def col(v, default):
        return pd.DataFrame({"X": np.array(default if v is None else v, dtype="float64")}, index=idx)

    pres = None if present is None else pd.DataFrame({"X": np.array(present, dtype=bool)}, index=idx)
    return RawPanels(open=col(open_, close), high=col(high, close), low=col(low, close), close=col(close, close),
                     volume=col(volume, [1.0] * n), present=pres)


# --- registry ---------------------------------------------------------------------------------------------------------

INDICATOR_MODULES = ("averages", "momentum", "volatility", "channels", "volume")
EXPECTED_CODES = {"SMA", "EMA", "WMA", "ROC", "RSI", "MACD", "STOCHASTIC", "BOLLINGER", "TRUE_RANGE", "ATR", "VOLATILITY",
                  "ZSCORE", "DONCHIAN", "ROLLING_MAX", "ROLLING_MIN", "OBV", "VOLUME_SMA", "RELATIVE_VOLUME"}


def test_the_registry_holds_exactly_the_phase_indicators_under_their_own_codes():
    assert set(INDICATORS) == EXPECTED_CODES
    assert set(CASES) == EXPECTED_CODES
    for code, spec in INDICATORS.items():
        assert isinstance(spec, IndicatorSpec) and spec.code == code
        assert get_indicator(code) is spec
    for deferred in ("ADX", "ICHIMOKU", "MFI", "VWAP"):
        with pytest.raises(ValueError, match="unknown indicator"):
            get_indicator(deferred)


def test_the_registry_is_a_static_literal_dict():
    """H7: the identity closure follows names only. INDICATORS must be ONE literal dict of string constants to plain
    imported names, with no decorator, no call and no attribute lookup by text anywhere in the registry module."""
    tree = ast.parse(Path(registry.__file__).read_text(encoding="utf-8"))
    assigns = [n for n in tree.body if isinstance(n, ast.AnnAssign | ast.Assign)
               and "INDICATORS" in [t.id for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
                                    if isinstance(t, ast.Name)]]
    assert len(assigns) == 1 and isinstance(assigns[0].value, ast.Dict)
    d = assigns[0].value
    assert all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in d.keys)
    assert all(isinstance(v, ast.Name) for v in d.values)
    assert [k.value for k in d.keys] == [v.id for v in d.values]          # key == the spec's variable name == code
    imported = {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names}
    assert {v.id for v in d.values} <= imported
    for node in ast.walk(tree):
        assert not (isinstance(node, ast.FunctionDef | ast.ClassDef) and node.decorator_list)
        assert not (isinstance(node, ast.Name) and node.id in {"getattr", "globals", "vars", "__import__",
                                                                "import_module", "eval", "exec"})
    # nothing else mutates INDICATORS at module level (no INDICATORS[...] = ..., no .update)
    for node in tree.body:
        if isinstance(node, ast.Expr | ast.AugAssign) or (isinstance(node, ast.Assign) and node is not assigns[0]):
            assert not any(isinstance(n, ast.Name) and n.id == "INDICATORS" for n in ast.walk(node))


def test_every_indicator_spec_defined_in_the_package_is_registered():
    found = {}
    for info in pkgutil.iter_modules(indicators_pkg.__path__):
        module = importlib.import_module(f"{indicators_pkg.__name__}.{info.name}")
        for name, value in vars(module).items():
            if isinstance(value, IndicatorSpec) and module.__name__ != registry.__name__:
                found[value.code] = (module.__name__, name, value)
    assert set(found) == set(INDICATORS)
    for code, (_, name, value) in found.items():
        assert INDICATORS[code] is value and name == code
    assert {m.rpartition(".")[2] for m, _, _ in found.values()} == set(INDICATOR_MODULES)


def test_the_package_init_has_no_side_effect():
    tree = ast.parse(Path(indicators_pkg.__file__).read_text(encoding="utf-8"))
    assert all(isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) for n in tree.body)


# --- the declarations ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("code", sorted(EXPECTED_CODES))
def test_declarations_are_complete(code):
    spec = INDICATORS[code]
    assert spec.name and spec.description and spec.missing_data and spec.reference
    assert set(spec.inputs) <= set(FIELDS) and spec.outputs
    assert set(spec.invariance) == set(spec.outputs) and set(spec.invariance.values()) <= set(INVARIANCE_CLASSES)
    assert set(spec.additive) == set(spec.outputs) and set(spec.additive.values()) <= set(ADDITIVE_RULES)
    assert spec.additive_safe == {o: spec.additive[o] != "unsafe" for o in spec.outputs}
    assert issubclass(spec.Params, IndicatorParams)
    assert spec.Params.model_config["extra"] == "forbid" and spec.Params.model_config["strict"] is True
    for p in CASES[code]:
        w = spec.output_warmups(p)
        assert set(w) == set(spec.outputs) and all(isinstance(v, int) and v >= 0 for v in w.values())
        assert spec.warmup(p) == max(w.values())
    assert not hasattr(spec, "catalog")          # one catalog shape only: api/routers/indicators.describe


def test_spec_validation_refuses_bad_declarations():
    good = INDICATORS["SMA"]
    base = {k: getattr(good, k) for k in ("code", "name", "description", "Params", "inputs", "outputs", "invariance",
                                          "additive", "warmups", "kernel", "missing_data", "reference")}
    IndicatorSpec(**base)
    for change, match in (({"code": "sma"}, "UPPER_SNAKE"), ({"inputs": ("close", "vwap")}, "inputs"),
                          ({"inputs": ()}, "inputs"), ({"outputs": ()}, "output"),
                          ({"invariance": {"value": "money"}}, "invariance"), ({"additive": {}}, "additive"),
                          ({"invariance": {"value": "ratio"}}, "only a price-level")):
        with pytest.raises((ValueError, TypeError), match=match):
            IndicatorSpec(**{**base, **change})


def test_params_are_strict_closed_and_bounded():
    sma = INDICATORS["SMA"]
    assert sma.parse(None).period == 20 and sma.parse({"period": 5}).period == 5
    for bad in ({"period": 0}, {"period": 1001}, {"period": "20"}, {"period": 20.0}, {"period": True},
                {"period": 5, "extra": 1}, {"window": 5}):
        with pytest.raises(ValidationError):
            sma.parse(bad)
    boll = INDICATORS["BOLLINGER"]
    assert boll.parse({"num_std": 2}).num_std == 2.0                      # an int is a valid float
    for bad in ({"num_std": 0}, {"num_std": float("nan")}, {"num_std": float("inf")}, {"ddof": 2}, {"period": 1}):
        with pytest.raises(ValidationError):
            boll.parse(bad)
    with pytest.raises(ValidationError, match="fast must be smaller"):
        INDICATORS["MACD"].parse({"fast": 26, "slow": 26})
    # audit L1: strict means no boolean anywhere (True == 1 would pass a Literal[0, 1])
    for code, bad in (("BOLLINGER", {"ddof": True}), ("ZSCORE", {"ddof": True}), ("VOLATILITY", {"ddof": False}),
                      ("BOLLINGER", {"num_std": True}), ("VOLATILITY", {"periods_per_year": True}),
                      ("ZSCORE", {"ddof": np.bool_(True)}), ("MACD", {"signal": False})):
        with pytest.raises(ValidationError, match="boolean|bool"):
            INDICATORS[code].parse(bad)
    assert INDICATORS["ZSCORE"].parse({"ddof": 0}).ddof == 0
    with pytest.raises(ValidationError):
        sma.parse({"period": np.int64(5)})                                  # numpy ints refused too (strict): use int()
    for bad in ({"returns": "pct"}, {"periods_per_year": 0}, {"periods_per_year": -252.0}):
        with pytest.raises(ValidationError):
            INDICATORS["VOLATILITY"].parse(bad)
    p = sma.parse({"period": 5})
    with pytest.raises(ValidationError):
        p.period = 6                                                        # frozen
    assert sma.parse(p) is p
    with pytest.raises(TypeError):
        sma.parse([("period", 5)])
    with pytest.raises(TypeError):
        sma.parse(INDICATORS["ROC"].parse({"period": 5}))                  # another indicator's Params


# --- panels -----------------------------------------------------------------------------------------------------------


def test_raw_panels_copy_validate_and_turn_inf_into_nan():
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    close = pd.DataFrame({"A": [1.0, np.inf, 3.0, np.nan], "B": [1.0, 2.0, -np.inf, 4.0]}, index=idx)
    fields = {f: close.copy() for f in FIELDS}
    panels = RawPanels(**fields)
    assert panels.close.isna().to_numpy().tolist() == [[False, False], [True, False], [False, True], [True, False]]
    # an infinite field still makes the row a bar (a MISSING bar: its value is invalid), never a non-bar (audit L2)
    assert panels.present.to_numpy().tolist() == [[True, True], [True, True], [True, True], [False, True]]
    fields["close"].iloc[0, 0] = 99.0
    assert panels.close.iloc[0, 0] == 1.0                                  # a private copy
    with pytest.raises(ValueError, match="index and columns"):
        RawPanels(**{**fields, "volume": close.iloc[:3]})
    with pytest.raises(ValueError, match="sorted"):
        RawPanels(**{f: close.iloc[::-1] for f in FIELDS})
    bad_present = pd.DataFrame(True, index=idx, columns=close.columns)
    bad_present.iloc[0, 0] = False
    with pytest.raises(ValueError, match="not present"):
        RawPanels(**{f: close for f in FIELDS}, present=bad_present)
    with pytest.raises(TypeError, match="bool"):
        RawPanels(**{f: close for f in FIELDS}, present=bad_present.astype(float))
    with pytest.raises(TypeError):
        INDICATORS["SMA"].compute(close)


def test_an_infinite_bar_is_a_missing_bar_under_default_and_explicit_present():
    """Audit L2: the same rule whether ``present`` is derived or given - an all-inf bar restarts the indicator."""
    idx = pd.date_range("2020-01-01", periods=12, freq="D")
    c = np.arange(1.0, 13.0)
    c[5] = np.inf
    dflt = RawPanels(**{f: pd.DataFrame({"X": c}, index=idx) for f in FIELDS})
    expl = RawPanels(**{f: pd.DataFrame({"X": c}, index=idx) for f in FIELDS}, present=pd.DataFrame({"X": True}, index=idx))
    assert dflt.present["X"].iloc[5] and expl.present["X"].iloc[5]
    a = compute("SMA", dflt, {"period": 3})["value"]["X"]
    b = compute("SMA", expl, {"period": 3})["value"]["X"]
    assert bits(a.to_frame()) == bits(b.to_frame())
    assert a.iloc[5:8].isna().all() and a.iloc[8] == 8.0                  # restarted: first value 2 bars after the hole
    with pytest.raises(ValueError, match="not present"):                  # an inf on a row declared without a bar
        RawPanels(**{f: pd.DataFrame({"X": c}, index=idx) for f in FIELDS},
                  present=pd.DataFrame({"X": [True] * 5 + [False] + [True] * 6}, index=idx))


def test_raw_panels_are_deeply_immutable():
    """Audit L3: no write reaches the stored values - through .loc / .iloc / to_numpy() it raises; replacing a column of
    a returned frame changes only that frame; attributes cannot be rebound; truncate() sees the original values."""
    panels = world_panels("mixed")
    before = {f: bits(panels.field(f)) for f in FIELDS} | {"present": panels.present.to_numpy().tobytes()}
    t0 = panels.index[panels.present_values()[:, 0]][0]
    for frame in (panels.close, panels.field("volume"), panels.present):
        with pytest.raises(ValueError, match="read-only"):
            frame.loc[t0, frame.columns[0]] = 1e9 if frame.dtypes.iloc[0] != bool else False
        with pytest.raises(ValueError, match="read-only"):
            frame.iloc[0, 0] = 1e9 if frame.dtypes.iloc[0] != bool else False
        with pytest.raises(ValueError):
            frame.to_numpy()[0, 0] = 1
        with pytest.raises(ValueError):
            frame.to_numpy().flags.writeable = True
    tmp = panels.close
    tmp["EQ_A"] = 1e9                                                      # only the temporary frame changes
    assert panels.close["EQ_A"].iloc[0] != 1e9 and panels.truncate(panels.index[5]).close["EQ_A"].iloc[0] != 1e9
    with pytest.raises(ValueError):
        panels.values("close")[0, 0] = 1.0
    with pytest.raises(AttributeError, match="immutable"):
        panels.close = tmp
    with pytest.raises(AttributeError, match="immutable"):
        panels._values = {}
    after = {f: bits(panels.field(f)) for f in FIELDS} | {"present": panels.present.to_numpy().tobytes()}
    assert after == before
    cut = panels.truncate(panels.index[10])
    with pytest.raises(ValueError, match="read-only"):
        cut.close.iloc[0, 0] = 1.0


def test_from_bars_unions_without_filling_and_truncate_cuts_by_label():
    panels = world_panels("mixed")
    data = ow.market_data("mixed")
    assert panels.index.equals(data.index)
    eq = panels.close["EQ_A"]
    assert eq.isna().sum() > 100 and not panels.present["EQ_A"][eq.isna()].any()       # weekends: no bar, not filled
    end = panels.index[57]
    cut = panels.truncate(end)
    assert len(cut.index) == 58 and cut.index[-1] == end
    for f in FIELDS:
        assert_same_bits(cut.field(f), panels.field(f).iloc[:58], f)
    assert cut.present.equals(panels.present.iloc[:58])
    with pytest.raises(ValueError, match="unknown field"):
        panels.field("vwap")


@pytest.mark.parametrize("code, params", ALL_CASES, ids=CASE_IDS)
def test_compute_does_not_mutate_its_input_and_returns_labelled_frames(code, params):
    panels = world_panels("business", sessions=True)
    before = {f: bits(panels.field(f)) for f in FIELDS}
    out = compute(code, panels, params)
    assert list(out) == list(INDICATORS[code].outputs)
    for o, frame in out.items():
        assert frame.index.equals(panels.index) and frame.columns.equals(panels.columns)
        assert frame.dtypes.eq("float64").all()
        assert not np.isinf(frame.to_numpy()).any(), f"{code}.{o} has inf"
        assert frame.notna().any().any(), f"{code}.{o} is all NaN on the world"
    assert {f: bits(panels.field(f)) for f in FIELDS} == before
    assert compute(code, panels, INDICATORS[code].parse(params)).keys() == out.keys()


def test_registry_compute_rejects_unknown_codes_and_bad_params():
    panels = world_panels("crypto")
    with pytest.raises(ValueError, match="unknown indicator"):
        compute("NOPE", panels)
    with pytest.raises(ValidationError):
        compute("SMA", panels, {"period": -1})
