"""B4.1.5 independent adversarial audit (red team) of the strategy comparison (S5a endpoint, S5b study), kept as a PERMANENT
regression file (always collected).

* ``test_fixed_*``: the audit's repros of findings H1, H2, H3, M1, LOW-1, LOW-2 and LOW-3, now asserting the FIXED behaviour
  (each was red-green: it passed on the defect, and the assertion was inverted after the fix).
* ``test_documented_*``: behaviour the lead accepted and docs/API.md documents (asset order blocks; the pre-window value of
  listing bars / FX is not in period_data).
* ``test_verified_*``: independent checks of properties that hold (references written for this audit from the textbook
  definitions: statistics.stdev / fmean, explicit loops - not analytics.performance).

Every ticker and value is SYNTHETIC; providers are the CSV provider or the B4.1.0b FAKE (no network)."""

from __future__ import annotations

import pytest

import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from datetime import date  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sqlalchemy import delete, text  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from lmf_quant.analytics.comparison import (  # noqa: E402
    ComparedRun,
    RunRecord,
    common_window,
    comparability,
    comparison_payload,
)

pytestmark = pytest.mark.integration

# ------------------------------------------------------------------------------------------------ DB-free comparability

CFG = {"assets": ["AAA", "BBB"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 50},
       "start_date": "2020-01-02", "end_date": "2021-12-30", "frequency": "1d", "initial_capital": 100_000.0,
       "currency": "BRL", "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0}
ASSET = {"symbol": "AAA", "provider": "csv", "currency": "BRL", "first_bar": "2020-01-02T00:00:00+00:00",
         "last_bar": "2021-12-30T00:00:00+00:00", "bars": 500, "missing_sessions": 0, "dividend_events": 0,
         "return_decomposition": {"price_return": 0.1, "total_return": 0.12, "income_return": 0.018, "currency": "BRL"},
         "listing": {"listing_id": 7}}
SNAP = {"strategy": {"code": "SMA_CROSSOVER", "version": 1, "implementation_hash": "impl1", "warmup_bars": 50},
        "warmup_bars_loaded": 50, "annualization": {"periods_per_year": 252.0, "basis": "exchange"},
        "execution_rules": {"version": "rules_v10"}, "availability_rule": "instant_v1",
        "assets": [ASSET, {**ASSET, "symbol": "BBB", "listing": {"listing_id": 8}}]}
REC = {"engine_version": "0.16.2", "first_bar": "2020-01-02T00:00:00+00:00", "last_bar": "2021-12-30T00:00:00+00:00",
       "bars": 500}


def _run(id_, cfg=None, snap=None, dataset_hash="d" * 64, **rec):
    return RunRecord(id_, cfg if cfg is not None else copy.deepcopy(CFG), snap if snap is not None else copy.deepcopy(SNAP),
                     dataset_hash=dataset_hash, **{**REC, **rec})


def _dim(out, key):
    return next(d for d in out["dimensions"] if d["key"] == key)


def test_fixed_h1_dataset_difference_is_not_explained_by_the_warmup_without_period_data():
    """Two different strategies (different warm-ups); no period_data (records before B4.1.5): the in-period equality is NOT
    proven, so the dataset difference is unattributed - a caveat, never plain comparable."""
    snap_b = copy.deepcopy(SNAP)
    snap_b["strategy"] = {"code": "BUY_AND_HOLD", "version": 1, "implementation_hash": "impl9", "warmup_bars": 0}
    snap_b["warmup_bars_loaded"] = 0
    b = _run("b", {**copy.deepcopy(CFG), "strategy": "BUY_AND_HOLD", "parameters": {}}, snap_b, dataset_hash="e" * 64)
    out = comparability([_run("a"), b])
    assert out["verdict"] == "comparable_with_caveats" and out["blocking"] == []
    assert "dataset" in out["caveats"] and "period_data" in out["caveats"]
    d = _dim(out, "dataset")
    assert d["explained_by"] == [] and d["unattributed"] == ["period_data"]
    assert _dim(out, "data_evidence")["effect"] == "info"                 # supporting info only


def test_fixed_h2_warmup_bars_loaded_is_a_blocking_data_difference():
    """SAME strategy, parameters and implementation; only the bars that EXISTED before the start differ (a later backfill):
    a data difference (warmup_history), blocking, never a strategy difference."""
    snap_b = copy.deepcopy(SNAP)
    snap_b["warmup_bars_loaded"] = 10
    out = comparability([_run("a"), _run("b", snap=snap_b, dataset_hash="e" * 64)])
    assert out["verdict"] == "not_comparable" and out["blocking"] == ["warmup_history"]
    assert out["differences"] == {"strategy": [], "data": ["warmup_history", "dataset"], "execution": [],
                                  "allocation": []}
    assert _dim(out, "strategy")["status"] == _dim(out, "strategy_implementation")["status"] == "equal"
    assert _dim(out, "warmup_history")["class"] == "data" and _dim(out, "warmup")["status"] == "equal"


def test_fixed_m1_an_unknown_explainer_never_explains():
    """An older backtest without warmup_bars_loaded: warmup_history is UNKNOWN; it never explains the dataset difference,
    which stays unattributed (a caveat)."""
    snap_b = copy.deepcopy(SNAP)
    snap_b.pop("warmup_bars_loaded")
    out = comparability([_run("a"), _run("b", snap=snap_b, dataset_hash="e" * 64)])
    assert _dim(out, "warmup_history")["status"] == "unknown"
    d = _dim(out, "dataset")
    assert d["explained_by"] == [] and "period_data" in d["unattributed"]
    assert out["verdict"] == "comparable_with_caveats" and "dataset" in out["caveats"] and out["blocking"] == []


def test_fixed_low1_absent_execution_rules_record_equals_the_rules_v0_record():
    """Absent record = rules_v0 by convention, compared as the FULL rules_v0 record: an old run and its rules_v0 rerun agree."""
    from lmf_quant.backtest import execution_rules as xr

    old = copy.deepcopy(SNAP)
    old.pop("execution_rules")
    new = copy.deepcopy(SNAP)
    new["execution_rules"] = xr.record("rules_v0")
    out = comparability([_run("a", snap=old), _run("b", snap=new)])
    assert xr.version_of_record(None) == xr.version_of_record(new["execution_rules"]) == "rules_v0"
    assert out["blocking"] == [] and _dim(out, "execution_rules")["status"] == "equal"


def test_fixed_low2_default_equivalent_candidates_are_refused_at_submission():
    """{} and the explicit defaults are the same strategy (same resolved parameters): the submission validation refuses them
    as a repeated candidate (the structural request model alone does not decide it)."""
    from lmf_quant.core.errors import ValidationError as DomainValidationError
    from lmf_quant.research.strategy_comparison import validate_request
    from lmf_quant.strategies.registry import build_strategy

    explicit = build_strategy("SMA_CROSSOVER", {}).params.model_dump()
    with pytest.raises(DomainValidationError) as e:
        validate_request({"config": {k: v for k, v in CFG.items() if k not in ("strategy", "parameters")},
                          "strategies": [{"strategy": "SMA_CROSSOVER", "parameters": {}},
                                         {"strategy": "sma_crossover", "parameters": explicit}]})
    assert "strategies[1] repeats strategies[0] (same strategy and resolved parameters)" in str(e.value)


def test_fixed_low3_a_common_config_error_is_located_under_the_common_config():
    from fastapi.exceptions import RequestValidationError

    from lmf_quant.research.strategy_comparison import validate_request

    cfg = {k: v for k, v in CFG.items() if k not in ("strategy", "parameters")}
    with pytest.raises(RequestValidationError) as e:
        validate_request({"config": {**cfg, "end_date": "2019-01-01"},
                          "strategies": [{"strategy": "MOMENTUM"}, {"strategy": "BUY_AND_HOLD"}]})
    errors = e.value.errors()
    assert errors and all(tuple(x["loc"][:2]) == ("body", "config") for x in errors)
    assert "strategies" not in str([x["loc"] for x in errors])


# ------------------------------------------------------------------------------------------------ independent numerics

def _ref_metrics(f: pd.DataFrame, ppy: float) -> dict:
    """Textbook reference on a slice (explicit loops / statistics module)."""
    v = [float(x) for x in f["equity"]]
    rf = [float(x) for x in f["risk_free"]]
    n = len(v)
    out = {"total_return": None, "cagr": None, "annualized_volatility": None, "sharpe": None, "sortino": None,
           "max_drawdown": None, "calmar": None}
    if n < 2:
        return out
    r = [v[k] / v[k - 1] - 1 for k in range(1, n)]
    ex = [r[k - 1] - (rf[k] if math.isfinite(rf[k]) else 0.0) for k in range(1, n)]
    days = (f.index[-1] - f.index[0]).total_seconds() / 86400
    out["total_return"] = v[-1] / v[0] - 1
    out["cagr"] = (v[-1] / v[0]) ** (365.25 / days) - 1 if days > 0 else None
    if len(r) >= 2:
        out["annualized_volatility"] = statistics.stdev(r) * math.sqrt(ppy)
        sd = statistics.stdev(ex)
        out["sharpe"] = statistics.fmean(ex) / sd * math.sqrt(ppy) if sd > 1e-15 else None
        dd = math.sqrt(statistics.fmean([min(x, 0.0) ** 2 for x in ex]))
        out["sortino"] = statistics.fmean(ex) / dd * math.sqrt(ppy) if dd > 1e-15 else None
    peak, mdd = -math.inf, 0.0
    for x in v:
        peak = max(peak, x)
        mdd = min(mdd, x / peak - 1)
    out["max_drawdown"] = mdd
    out["calmar"] = out["cagr"] / abs(mdd) if mdd < 0 and out["cagr"] is not None else None
    return out


def _close(a, b, what):
    if a is None or b is None:
        assert a is None and b is None, (what, a, b)
        return
    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), (what, a, b)


def check_against_reference(out: dict, frames: list, ppys: list) -> int:
    """Common window, rebased equity, drawdown from the common start, window metrics, turnover/exposure and every subperiod
    of the payload against the reference recomputed from the stored timeseries frames. Returns the number of checks."""
    checks = 0
    w0 = max(f.index[0] for f in frames)
    w1 = min(f.index[-1] for f in frames)
    assert out["common_window"]["start"] == w0.isoformat() and out["common_window"]["end"] == w1.isoformat()
    dates = pd.DatetimeIndex(out["series"]["dates"])
    union = sorted({t for f in frames for t in f.index if w0 <= t <= w1})
    assert list(dates) == union
    for i, (f, ppy) in enumerate(zip(frames, ppys, strict=True)):
        sl = f[(f.index >= w0) & (f.index <= w1)]
        base = float(sl["equity"].iloc[0])
        peak = -math.inf
        ref_eq, ref_dd = {}, {}
        for t, x in sl["equity"].items():
            peak = max(peak, float(x))
            ref_eq[t], ref_dd[t] = float(x) / base, float(x) / peak - 1
        for k, t in enumerate(dates):
            got_e, got_d = out["series"]["equity"][i][k], out["series"]["drawdown"][i][k]
            if t in ref_eq:
                _close(got_e, ref_eq[t], ("equity", i, t))
                _close(got_d, ref_dd[t], ("drawdown", i, t))
            else:
                assert got_e is None and got_d is None, ("filled", i, t)
            checks += 2
        ref = _ref_metrics(sl, ppy)
        got = out["metrics"]["common_window"][i]
        for k, v in ref.items():
            _close(got[k], v, ("window", i, k))
            checks += 1
        years = (sl.index[-1] - sl.index[0]).days / 365.25
        _close(got["annual_turnover"], float(sum(sl["turnover"])) / years, ("turnover", i))
        _close(got["average_exposure"], statistics.fmean(sl["gross_exposure"]), ("exposure", i))
        _close(got["time_in_market"], sum(1 for g in sl["gross_exposure"] if g > 1e-9) / len(sl), ("tim", i))
        assert got["observations"] == len(sl) - 1
        checks += 4
        mid = w0 + (w1 - w0) / 2
        periods = {"yearly": [], "halves": [("H1", w0, mid - pd.Timedelta(1, "ns")), ("H2", mid, w1)]}
        for y in range(w0.year, w1.year + 1):
            periods["yearly"].append((str(y), max(w0, pd.Timestamp(year=y, month=1, day=1, tz="UTC")),
                                      min(w1, pd.Timestamp(year=y + 1, month=1, day=1, tz="UTC") - pd.Timedelta(1, "ns"))))
        for kind, rows in periods.items():
            assert [r["label"] for r in out["stability"][kind]] == [p[0] for p in rows]
            for row, (label, lo, hi) in zip(out["stability"][kind], rows, strict=True):
                inside = sl[(sl.index >= lo) & (sl.index <= hi)]
                before = sl[sl.index < lo]
                part = pd.concat([before.iloc[-1:], inside]) if len(before) else inside
                g = row["values"][i]
                assert g["observations"] == max(len(part) - 1, 0), (kind, label, i)
                r = _ref_metrics(part, ppy) if len(part) >= 2 else {}
                for k in ("total_return", "annualized_volatility", "sharpe", "max_drawdown"):
                    _close(g[k], r.get(k), (kind, label, i, k))
                    checks += 1
    return checks


def _frame(index: pd.DatetimeIndex, seed: int, rf: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eq = 100_000 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(index))))
    eq[0] = 100_000.0
    k = np.arange(len(index))
    gross = np.where(k % 7 == 0, 0.0, 0.95)
    rfs = np.full(len(index), rf)
    rfs[0] = 0.0
    return pd.DataFrame({"equity": eq, "cash": eq * 0.05, "gross_exposure": gross, "net_exposure": gross * 0.9,
                         "leverage": gross, "drawdown": eq / np.maximum.accumulate(eq) - 1, "benchmark_equity": np.nan,
                         "turnover": np.where(k % 11 == 0, 0.4, 0.0), "risk_free": rfs}, index=index)


def _cfg_for(f):
    return {"assets": ["X"], "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": f.index[0].date().isoformat(),
            "end_date": f.index[-1].date().isoformat(), "frequency": "1d", "initial_capital": 100_000.0,
            "commission": 0.0, "slippage": 0.0}


def test_verified_payload_numerics_mixed_calendars_and_windows_against_an_independent_reference():
    a = _frame(pd.bdate_range("2019-06-03", "2022-03-15", tz="UTC"), 1, 0.0002)
    b = _frame(pd.date_range("2020-02-10", "2022-12-30", tz="UTC"), 2, 0.0001)       # 7-day calendar, starts later
    c = _frame(pd.bdate_range("2019-01-02", "2023-06-30", tz="UTC"), 3, 0.0)
    runs = [ComparedRun(RunRecord.of(id_, _cfg_for(f), {}, "h", "0.16.2", f.index), f, ppy, {}, name=id_)
            for id_, f, ppy in (("a", a, 252.0), ("b", b, 365.0), ("c", c, 252.0))]
    out = comparison_payload(runs)
    json.dumps(out, allow_nan=False)
    assert check_against_reference(out, [a, b, c], [252.0, 365.0, 252.0]) > 3000
    assert common_window([a, b, c]) == (b.index[0], a.index[-1])


def test_verified_a_one_bar_first_year_and_a_two_return_last_year():
    idx = pd.DatetimeIndex(["2020-12-31", "2021-01-04", "2021-01-05"], tz="UTC")
    f = _frame(idx, 5, 0.0)
    out = comparison_payload([ComparedRun(RunRecord.of("a", _cfg_for(f), {}, "h", "x", idx), f, 252.0, {}),
                              ComparedRun(RunRecord.of("b", _cfg_for(f), {}, "h", "x", idx), f, 252.0, {})])
    y2020, y2021 = out["stability"]["yearly"]
    assert y2020["values"][0]["observations"] == 0 and y2020["values"][0]["total_return"] is None      # never 0
    assert y2021["values"][0]["observations"] == 2 and y2021["values"][0]["first_bar"].startswith("2020-12-31")
    check_against_reference(out, [f, f], [252.0, 252.0])


# ------------------------------------------------------------------------------------------------ DB: CSV world

def _bars(days: pd.DatetimeIndex, seed: int, drift: float = 0.0002, vol: float = 0.015) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(drift, vol, len(days))))
    return pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(days))), "high": c * 1.01, "low": c * 0.99,
                         "close": c, "adj_close": c, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


@pytest.fixture
def csv_world(db_engine):
    import uuid

    from lmf_quant.database import repositories as repo
    from lmf_quant.database.models import Asset, Backtest, DataProvider, StrategyRecord

    f = sessionmaker(bind=db_engine, expire_on_commit=False)
    w = SimpleNamespace(factory=f, tag=uuid.uuid4().hex[:5].upper(), ids={}, prov=None, syms=[])
    with f() as s:
        prov = repo.get_provider(s, "csv")
        created = prov is None
        if created:
            prov = DataProvider(code="csv", name="CSV import")
            s.add(prov)
            s.flush()
        w.prov = prov.id
        s.commit()

    def add(sym, bars):
        with f() as s:
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=w.prov,
                      provider_symbol=sym)
            s.add(a)
            s.flush()
            repo.upsert_bars(s, a.id, "1d", w.prov, bars)
            s.commit()
            w.ids[sym] = a.id
            w.syms.append(sym)

    def upsert(sym, bars):
        with f() as s:
            repo.upsert_bars(s, w.ids[sym], "1d", w.prov, bars)
            s.commit()

    w.add, w.upsert = add, upsert
    yield w
    with f() as s:
        s.execute(delete(Backtest))
        s.execute(delete(Asset).where(Asset.symbol.in_(w.syms)))
        s.execute(delete(StrategyRecord))
        if created:
            s.execute(delete(DataProvider).where(DataProvider.code == "csv"))
        s.commit()


def _cfg(assets, strategy="SMA_CROSSOVER", parameters=None, **kw):
    from lmf_quant.backtest.config import BacktestConfig

    base = {"assets": assets, "start_date": "2020-01-02", "end_date": "2022-12-29", "initial_capital": 100_000.0,
            "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0, "fractional_shares": True}
    return BacktestConfig(**{**base, "strategy": strategy, "parameters": parameters or {}, **kw})


def _run_bt(w, cfg) -> str:
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.data.service import MarketDataService

    with w.factory() as s:
        out = BacktestRunner(s, MarketDataService(s)).run(cfg)
        s.commit()
        return str(out.backtest.id)


def _comparison(w, ids):
    from uuid import UUID

    from lmf_quant.api.routers.backtests import comparison_of

    with w.factory() as s:
        return comparison_of(s, [UUID(i) for i in ids])


def test_fixed_h1_real_in_period_bar_revision_is_not_comparable_when_the_strategies_differ(csv_world):
    """REAL runs. SMA 10/50 runs; then ONE interior close of asset A is revised by +0.4 percent; then BUY_AND_HOLD runs. The
    two backtests read different in-period data: period_data names the asset and blocks, whatever the warm-ups (data_evidence,
    counts and extremes only, still cannot see it)."""
    w = csv_world
    days = pd.bdate_range("2019-01-01", "2023-06-30", tz="UTC")
    a, b = f"AUA{w.tag}", f"AUB{w.tag}"
    bars_a = _bars(days, 11)
    w.add(a, bars_a)
    w.add(b, _bars(days, 12))
    sma = _cfg([a, b], "SMA_CROSSOVER", {"fast_period": 10, "slow_period": 50})
    first = _run_bt(w, sma)
    revised = bars_a.copy()
    t = pd.Timestamp("2021-06-15", tz="UTC")
    revised.loc[t, ["close", "adj_close"]] *= 1.004
    w.upsert(a, revised.loc[[t]])
    again = _run_bt(w, sma)
    bh = _run_bt(w, _cfg([a, b], "BUY_AND_HOLD", {}))

    control = _comparison(w, [first, again])["comparability"]
    assert control["blocking"] == ["period_data"], control["reasons"]       # the data really differ
    assert _dim(control, "dataset")["explained_by"] == ["period_data"]

    c = _comparison(w, [first, bh])["comparability"]
    assert c["verdict"] == "not_comparable" and c["blocking"] == ["period_data"], c["reasons"]
    assert _dim(c, "period_data")["differing_fields"] == [a]
    assert _dim(c, "dataset")["status"] == "different" and _dim(c, "dataset")["explained_by"] == ["period_data"]
    assert _dim(c, "data_evidence")["status"] == "equal"


def test_fixed_h2_real_history_backfill_same_strategy_is_a_blocking_data_difference(csv_world):
    """REAL runs of the SAME configuration (SMA 10/50). First with only about 22 bars stored before the start, then after the
    older history was stored (backfill). In-period bars identical (period_data equal); results differ. Reported: warmup_history
    (data, blocking); the dataset follows from it; nothing in the strategy class."""
    w = csv_world
    days = pd.bdate_range("2019-01-01", "2023-06-30", tz="UTC")
    sym = f"AUC{w.tag}"
    full = _bars(days, 21, drift=0.002, vol=0.004)          # steady uptrend: a warm SMA 10/50 is long from the first bar
    cut = pd.Timestamp("2019-12-02", tz="UTC")
    w.add(sym, full[full.index >= cut])
    cfg = _cfg([sym], "SMA_CROSSOVER", {"fast_period": 10, "slow_period": 50})
    short = _run_bt(w, cfg)
    w.upsert(sym, full[full.index < cut])
    longer = _run_bt(w, cfg)

    out = _comparison(w, [short, longer])
    c = out["comparability"]
    assert c["verdict"] == "not_comparable" and c["blocking"] == ["warmup_history"], c["reasons"]
    assert c["differences"] == {"strategy": [], "data": ["warmup_history", "dataset"], "execution": [],
                                  "allocation": []}
    assert _dim(c, "strategy")["status"] == "equal" and _dim(c, "period_data")["status"] == "equal"
    assert _dim(c, "dataset")["explained_by"] == ["warmup_history"]
    loaded = _dim(c, "warmup_history")["values"]
    assert loaded[0] < 50 <= loaded[1]
    eq0, eq1 = out["series"]["equity"]
    assert eq0 != eq1                                                         # the results differ
    m0, m1 = out["metrics"]["common_window"]
    assert m0["total_return"] != m1["total_return"]


def test_verified_common_window_metrics_and_stability_from_the_stored_timeseries(csv_world):
    """Different windows and a constant risk-free rate: payload vs the reference recomputed from the stored rows;
    metrics.full equals the stored metrics."""
    from uuid import UUID

    from lmf_quant.api.routers.backtests import _metrics, _timeseries

    w = csv_world
    days = pd.bdate_range("2019-01-01", "2023-12-29", tz="UTC")
    a, b = f"AUD{w.tag}", f"AUE{w.tag}"
    w.add(a, _bars(days, 31))
    w.add(b, _bars(days, 32))
    x = _run_bt(w, _cfg([a, b], "BUY_AND_HOLD", {}, risk_free=0.05))
    y = _run_bt(w, _cfg([a, b], "SMA_CROSSOVER", {"fast_period": 10, "slow_period": 50}, risk_free=0.05,
                        start_date="2020-07-01", end_date="2023-06-30"))
    out = _comparison(w, [x, y])
    with w.factory() as s:
        frames = [_timeseries(s, UUID(i)) for i in (x, y)]
        stored = [_metrics(s, UUID(i))["strategy"]["full"] for i in (x, y)]
    assert out["comparability"]["blocking"] == ["window_requested"]
    assert check_against_reference(out, frames, [bt["periods_per_year"] for bt in out["backtests"]]) > 1000
    for got, st in zip(out["metrics"]["full"], stored, strict=True):
        for k, v in got.items():
            assert v == st.get(k), k
    assert all(v["sharpe"] is not None for v in out["metrics"]["common_window"])


def test_verified_old_compare_endpoint_still_answers_one_id_and_the_old_shape(csv_world):
    from uuid import UUID

    from lmf_quant.api.routers.backtests import compare
    from lmf_quant.api.schemas import CompareRequest

    w = csv_world
    a = f"AUF{w.tag}"
    w.add(a, _bars(pd.bdate_range("2019-01-01", "2023-06-30", tz="UTC"), 41))
    x = _run_bt(w, _cfg([a], "BUY_AND_HOLD", {}, out_of_sample_start="2021-06-01"))
    with w.factory() as s:
        for sample in ("full", "in_sample", "out_of_sample"):
            out = compare(CompareRequest(ids=[UUID(x)], sample=sample), session=s)
            assert set(out) == {"sample", "columns", "comparability"} and len(out["columns"]) == 1
            assert out["comparability"]["verdict"] == "comparable"


# ------------------------------------------------------------------------------------------------ DB: S5b with the B4.1.0b fake

XACT_SQL = ("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
            "AND state LIKE 'idle in transaction%' AND backend_xid IS NOT NULL")


def test_fixed_h3_the_study_downloads_isolated_and_every_cell_reads_one_instant(db_engine, monkeypatch):
    """Candidates [BUY_AND_HOLD (warm-up 0), SMA 20/200 (warm-up 200)], history stored only from 2024-01-02. The study's
    download pass fetches the older bars through the isolated ingestion (no caller_transaction_downloads, no write transaction
    idle with an xid during the fetch), then ONE knowledge instant - the database clock after the downloads, since the
    dividend row was first seen after the submit instant - is read by every persisted cell."""
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.core.enums import Frequency
    from lmf_quant.data import service as service_mod
    from lmf_quant.data.registry import ProviderRegistry
    from lmf_quant.database.models import Asset
    from lmf_quant.research import strategy_comparison as sc
    from tests.integration.test_b410b_ingestion import TODAY, World

    w = World(db_engine)
    calls = []
    try:
        def hook(sym, s0, e0, n):
            with db_engine.connect() as mon:
                calls.append((s0, e0, mon.scalar(text(XACT_SQL))))

        fake = w.provider("cmp", events=True, div={date(2023, 6, 15): 0.3}, hook=hook)
        sym = f"CMP{w.tag}"
        aid = w.asset(fake, sym)
        with w.factory() as s:
            w.svc(s).ensure_bars(s.get(Asset, aid), Frequency.D1, date(2024, 1, 2), date(2024, 11, 29))
            s.commit()
        calls.clear()
        made = []
        real_service = service_mod.MarketDataService

        class Svc(real_service):
            def __init__(self, session, *a, **k):
                super().__init__(session, ProviderRegistry(list(w.fakes)), today=TODAY)
                made.append(self)

        monkeypatch.setattr(service_mod, "MarketDataService", Svc)
        instants, orig = [], BacktestRunner.run

        def run(self, cfg, *a, **k):
            out = orig(self, cfg, *a, **k)
            if k.get("persist", True):              # the persisted cells (the download pass runs persist=False)
                instants.append(self._knowledge_as_of())
            return out

        monkeypatch.setattr(BacktestRunner, "run", run)
        common = {"assets": [sym], "start_date": "2024-02-01", "end_date": "2024-11-29", "initial_capital": 100_000,
                  "commission": 0.0005, "slippage": 0.0, "risk_free": 0.0, "currency": "BRL", "fractional_shares": True,
                  "interest_on_cash": False}
        body = sc.validate_request({"config": common, "strategies": [
            {"strategy": "BUY_AND_HOLD"}, {"strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 20, "slow_period": 200}}]})
        with db_engine.connect() as c:
            pin = pd.Timestamp(c.scalar(text("SELECT clock_timestamp()"))).tz_convert("UTC")    # the submit instant
        time.sleep(0.05)
        ctx = SimpleNamespace(cancelled=lambda fresh=False: False, progress=lambda *a, **k: None)
        with w.factory() as s:
            outs = sc.run_cells(s, body.cell_configs(), pin, ctx)
            downloads = [m.__dict__.get("caller_transaction_downloads") for m in made]
            snaps = [(o.backtest.data_snapshot.get("event_knowledge") or {}).get("as_of") for o in outs]
            study_instant = pd.Timestamp(outs.knowledge_as_of)
            s.rollback()
    finally:
        w.cleanup()
    assert all(d is None for d in downloads), downloads                                   # nothing in a write transaction
    assert calls and all(s0 < date(2024, 1, 2) for s0, _, _ in calls), calls             # the older history was fetched
    assert all(n == 0 for _, _, n in calls), calls      # no write transaction idle over the provider fetch
    assert instants == [study_instant, study_instant] and study_instant > pin, (pin, instants, snaps)


# ------------------------------------------------------------------------------------------------ identity

def test_identity_hashes_print(capsys):
    import hashlib

    from lmf_quant.api.routers import backtests, research  # noqa: F401  (the comparison code paths imported first)
    from lmf_quant.research import strategy_comparison  # noqa: F401
    from lmf_quant.strategies.identity import implementation_identity
    from lmf_quant.strategies.registry import all_strategies

    out = {}
    for cls in sorted(all_strategies(), key=lambda c: c.code):
        if cls.code == "RULE_BUILDER":          # B4.1.3a: the 10th strategy has its own pins (test_rule_builder_pins.py)
            continue
        i = implementation_identity(cls)
        comp = hashlib.sha256(json.dumps(i["components"], sort_keys=True, default=str).encode()).hexdigest()
        out[cls.code] = {"version": i["version"], "implementation_hash": i["implementation_hash"],
                         "source_hash": i["source_hash"], "components": comp}
    with capsys.disabled():
        print("\nB415_HASHES_BEGIN\n" + json.dumps(out, indent=1, sort_keys=True) + "\nB415_HASHES_END")
    assert len(out) == 9


# ------------------------------------------------------------------------------------------------ documented (lead decisions)

def test_documented_asset_order_alone_keeps_the_runs_not_comparable():
    """Lead decision (1): the same assets in another order stay BLOCKING (the engine's sums follow the asset order; its
    order-independence is not proven), named as such (docs/API.md, dimension assets)."""
    out = comparability([_run("a"), _run("b", {**copy.deepcopy(CFG), "assets": ["BBB", "AAA"]})])
    assert out["blocking"] == ["assets"]
    assert _dim(out, "assets")["differing_fields"] == ["assets (same set, different order)"]


def test_documented_period_data_does_not_cover_the_pre_window_row_of_listing_bars():
    """Lead decision (3), known limit (docs/API.md): listing bars / FX legs are loaded from the warm-up start, so their row
    before start_date is NOT in period_data (it would depend on the strategy's warm-up); an as-of series level keeps it."""
    from lmf_quant.data.period_data import period_data

    days = pd.bdate_range("2020-01-01", "2020-12-31", tz="UTC")
    bars = _bars(days, 5)
    start, end = date(2020, 6, 1), date(2020, 12, 31)
    base = period_data({"X": bars}, start, end)["inputs"]["X"]["hash"]
    prior = bars.copy()
    prior.loc[prior.index[prior.index < pd.Timestamp(start, tz="UTC")][-1], "close"] *= 1.01   # the last pre-window close
    assert period_data({"X": prior}, start, end)["inputs"]["X"]["hash"] == base
