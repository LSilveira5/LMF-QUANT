"""B4.2b SY end to end (isolated DB): synthetic rate + spread instruments as asset AND benchmark (SY1) and the declared
history splice (SY2) through the real API and the runner; snapshot replay and rerun; paper refusal. Plus the REAL payload
fixtures of the UI contract (docs/contracts/b42b_synthetic.md) and the guard that keeps them true.

Fixtures: ``backend/tests/fixtures/synthetic/*.json`` = ``frontend/src/lib/__fixtures__/synthetic/*.json`` (byte-identical;
checked whenever the frontend directory is visible - the isolated runners do not mount it). Every fixture is what the API
returns through FastAPI's TestClient over a fixed world (CSV listings, stored CDI / IPCA, a pinned ``today``), then
NORMALIZED: UUIDs -> ``<id-N>`` (order of first appearance), wall-clock keys -> ``"<key>"``, DB sequence values (``id`` of
a listing, ``listing_id``, ``proxy_listing_id``, ``security_id``) -> ``"<key>"``, ``dataset_hash`` -> ``"<dataset_hash>"``;
a backtest detail keeps only what the UI contract reads (no metrics / time series: ``_trim``). Regenerate:
``test_print_synthetic_fixtures`` (runs only when named) prints them between markers; ``backend/tools/fixtures/b42b/write_fixtures.py``
writes both copies."""

from __future__ import annotations

import json
import re
import sys
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.api.routers import fixed_income as fi_router
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import DataQualityError, DataUnavailableError, ValidationError
from lmf_quant.data import service as data_service
from lmf_quant.data.availability import DEFAULT_DAILY
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, DataIngestion, Experiment, PriceBar, SeriesObservation
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income import synthetic as syn
from lmf_quant.fixed_income.calendar import BrazilCalendar
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc

pytestmark = pytest.mark.integration
CAL = BrazilCalendar()
TODAY = date(2023, 6, 30)
CDI_DAYS = [d.date() for d in pd.date_range("2018-10-01", "2023-06-30") if CAL.is_business_day(d.date())]
IPCA_MONTHS = pd.date_range("2018-06-01", "2023-05-01", freq="MS")
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "synthetic"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "synthetic"
MARK_BEGIN, MARK_END = "===SYNTHETIC_FIXTURE ", "===END_SYNTHETIC_FIXTURE==="


@asynccontextmanager
async def _no_lifespan(app):
    yield


def _store(s, code, dates, values):
    row = repo.get_data_series(s, code)
    now = datetime(2023, 7, 1, tzinfo=UTC)
    s.add_all([SeriesObservation(series_id=row.id, date=pd.Timestamp(d).date(), value=float(v), retrieved_at=now)
               for d, v in zip(dates, values, strict=True)])
    s.add(DataIngestion(data_series_id=row.id, provider_code=row.provider_code, source_id=row.source_id,
                        frequency=row.frequency, requested_start=date(1990, 1, 1), requested_end=date(2030, 12, 31),
                        rows=len(dates), status="success", finished_at=now))     # full coverage: no download


def _bars(days, seed, start=40.0, vol=0.012):
    rng = np.random.default_rng(seed)
    c = start * np.exp(np.cumsum(rng.normal(0.0003, vol, len(days))))
    return pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(days))), "high": c * 1.01, "low": c * 0.99, "close": c,
                         "adj_close": c, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


IDX_DAYS = pd.bdate_range("2019-01-01", "2022-12-30", tz="UTC")
FUND_DAYS = pd.bdate_range("2021-03-01", "2022-12-30", tz="UTC")
LISTINGS = {  # symbol: (currency, venue, days, seed, start level)
    "IDX": ("BRL", "BVMF", IDX_DAYS, 11, 100_000.0),
    "FUND": ("BRL", "BVMF", FUND_DAYS, 12, 25.0),
    "USDX": ("USD", "BVMF", IDX_DAYS, 13, 50.0),
    "NYX": ("BRL", "XNYS", IDX_DAYS, 14, 50.0),
}


@pytest.fixture
def world(db_session, monkeypatch, tmp_path):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    monkeypatch.setattr(data_service, "_today", lambda: TODAY)
    monkeypatch.setattr(fi_router, "_today", lambda: TODAY)
    s = db_session
    seed_reference_data(s)
    rng = np.random.default_rng(7)
    _store(s, "CDI", CDI_DAYS, np.round(0.03 + rng.normal(0, 0.001, len(CDI_DAYS)), 6))
    _store(s, "IPCA", IPCA_MONTHS, np.round(0.4 + rng.normal(0, 0.2, len(IPCA_MONTHS)), 2))
    prov = repo.get_provider(s, "csv")
    for sym, (ccy, venue, days, seed, lvl) in LISTINGS.items():
        a = Asset(symbol=sym, asset_class="equity", currency=ccy, exchange=venue, provider_id=prov.id, provider_symbol=sym)
        s.add(a)
        s.flush()
        repo.upsert_bars(s, a.id, "1d", prov.id, _bars(days, seed, lvl))
    s.flush()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c, s


CDI3 = {"symbol": "CDI3", "name": "CDI + 3% a.a.", "instrument_type": "SYNTHETIC_CDI", "category": "synthetic",
        "issue_date": "2019-01-02", "maturity": "2030-01-02", "indexer": "CDI", "cdi_mode": "spread", "spread_pct": 3.0}
IPCA5 = {"symbol": "IPCA5", "name": "IPCA + 5% a.a.", "instrument_type": "SYNTHETIC_IPCA", "category": "synthetic",
         "issue_date": "2019-01-15", "maturity": "2030-01-15", "indexer": "IPCA", "spread_pct": 5.0}
PRE10 = {"symbol": "PRE10", "name": "Prefixado 10% a.a.", "instrument_type": "SYNTHETIC_PRE", "category": "synthetic",
         "issue_date": "2019-01-02", "maturity": "2030-01-02", "indexer": "PRE", "issue_yield_pct": 10.0}
COMMON = {"strategy": "BUY_AND_HOLD", "start_date": "2020-01-02", "end_date": "2022-12-30", "initial_capital": 100_000.0,
          "commission": 0.0, "slippage": 0.0, "risk_free": 0.0, "fractional_shares": True, "interest_on_cash": False}
SPLICE = {"FUND": {"proxy": "IDX", "cut_date": "2021-03-01", "annual_drag": 0.005}}


def _cfg(**kw) -> BacktestConfig:
    return BacktestConfig(**{**COMMON, **kw})


def _run(s, **kw):
    return BacktestRunner(s, MarketDataService(s, today=TODAY)).run(_cfg(**kw), persist=False)


def _close(s, symbol) -> pd.Series:
    a = repo.get_asset_by_symbol(s, symbol)
    rows = s.query(PriceBar.ts, PriceBar.close).filter(PriceBar.asset_id == a.id).order_by(PriceBar.ts).all()
    return pd.Series([r[1] for r in rows], index=pd.DatetimeIndex([r[0] for r in rows]))


# --- SY1 --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("patch, needle", [
    ({**PRE10, "category": "corporate"}, "category 'synthetic'"),
    ({**CDI3, "instrument_type": "CDB_CDI"}, "category 'synthetic'"),
    ({**PRE10, "issue_yield_pct": None}, "rate_pct"),
    ({**PRE10, "issue_yield_pct": 150.0}, "rate_pct"),
    ({**PRE10, "issue_date": None}, "issue_date"),
    ({**PRE10, "spread_pct": 1.0}, "apply to CDI and IPCA"),
    ({**PRE10, "coupon_rate": 0.1, "coupon_frequency": 2}, "bullet"),
    ({**PRE10, "maturity": "2029-12-30"}, "business day"),            # a Sunday
    ({**PRE10, "indexer": "CDI"}, "does not match"),
])
def test_create_validation(world, patch, needle):
    c, _ = world
    r = c.post("/fixed-income", json=patch)
    assert r.status_code == 422 and needle in r.text, r.text


def test_prefixed_synthetic_is_the_hand_accrual_and_is_listed(world):
    c, s = world
    r = c.post("/fixed-income", json=PRE10)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["synthetic"] and body["price_kind"] == "synthetic_accrual" and body["rate_label"] == "10,00% a.a."
    assert body["category"] == "synthetic" and body["instrument_type"] == "SYNTHETIC_PRE"
    m = body["marking"]
    assert m["index"] is None and m["max_projected"] == "0 business day(s)" and m["last"] == "2023-06-30", m
    close = _close(s, "PRE10")
    t = syn.IndexedTerms("PRE", date(2019, 1, 2), date(2030, 1, 2), 1000.0, rate_pct=10.0)
    ref = syn.pre_accrual(t, syn.bar_dates(t.issue, t.maturity, TODAY))
    assert [d.date() for d in close.index] == ref.dates and close.tolist() == ref.values
    # 2019: 261 weekdays - 8 national holidays on weekdays (Jan 1, Carnival x2, Good Friday, May 1, Corpus Christi,
    # Nov 15, Dec 25) = 253 business days in [2019-01-02, 2020-01-02)
    assert CAL.business_days(date(2019, 1, 2), date(2020, 1, 2)) == 253
    assert close.loc["2020-01-02"] == pytest.approx(1000 * 1.1 ** (253 / 252), rel=1e-15)
    d = c.get("/fixed-income/PRE10").json()
    assert d["model"]["index_series"] is None and d["model"]["rate_pct"] == 10.0 and "prefixed" in d["notes"]
    assert [b["symbol"] for b in c.get("/fixed-income", params={"synthetic": True}).json()] == ["PRE10"]
    assert c.get("/fixed-income", params={"synthetic": False}).json() == []


def test_the_pickers_label_synthetic_listings_only(world):
    c, _ = world
    assert c.post("/fixed-income", json=CDI3).status_code == 201
    a = c.get("/assets/CDI3").json()
    assert a["synthetic"] == {"kind": "synthetic_accrual", "indexer": "CDI", "rate_label": "CDI + 3,00% a.a.",
                              "issue_date": "2019-01-02", "maturity": "2030-01-02"}
    assert c.get("/assets/IDX").json()["synthetic"] is None
    rows = {r["symbol"]: r["synthetic"] for r in c.get("/assets").json()}
    assert rows["CDI3"]["rate_label"] == "CDI + 3,00% a.a." and rows["IDX"] is None


def test_synthetic_as_benchmark_and_as_asset(world):
    c, s = world
    for body in (CDI3, IPCA5, PRE10):
        assert c.post("/fixed-income", json=body).status_code == 201
    out = _run(s, assets=["IDX", "IPCA5"], benchmark="CDI3", extra_benchmarks=["PRE10"])
    snap = out.backtest.data_snapshot
    w = [x for x in out.warnings if x["code"] == "synthetic_benchmark"]
    assert len(w) == 2 and "CDI + 3,00% a.a." in w[0]["message"] and "10,00% a.a." in w[1]["message"]
    assert snap["benchmark"]["synthetic"]["rate_label"] == "CDI + 3,00% a.a."
    assert snap["extra_benchmarks"]["PRE10"]["synthetic"]["indexer"] == "PRE"
    by = {a["symbol"]: a for a in snap["assets"]}
    assert by["IPCA5"]["synthetic"]["rate_label"] == "IPCA + 5,00% a.a." and "synthetic" not in by["IDX"]
    assert snap["data_tier"]["synthetic_symbols"] == ["IPCA5", "benchmark:CDI3", "benchmark:PRE10"]
    assert snap["data_tier"]["tier"] == "standard"
    assert [x["code"] for x in out.warnings].count("synthetic_fixed_income") == 1
    # the benchmark curve IS the accrual series (scaled to the capital at the first bar)
    b = out.benchmark_equity.dropna()
    acc = _close(s, "CDI3")
    acc.index = acc.index.tz_convert("UTC") if acc.index.tz is not None else acc.index.tz_localize("UTC")
    ratio = (b / b.iloc[0]).to_numpy()
    ref = acc.reindex(acc.index.union(b.index)).ffill().reindex(b.index)
    assert ratio == pytest.approx((ref / ref.iloc[0]).to_numpy(), rel=1e-12)


def test_a_run_without_synthetics_reads_and_records_nothing_new(world):
    _, s = world
    out = _run(s, assets=["IDX"], benchmark="FUND")
    snap = out.backtest.data_snapshot
    assert "synthetic" not in snap["benchmark"] and "history_splices" not in snap
    assert "synthetic_symbols" not in snap["data_tier"] and "spliced_symbols" not in snap["data_tier"]
    assert not any(x["code"] in ("synthetic_benchmark", "history_splice") for x in out.warnings)
    assert "history_splices" not in out.backtest.config


def test_ipca_synthetic_point_in_time_in_the_stored_bars(world):
    """The stored bar at t is the same whether the index published after t exists or not (re-marked after deleting every
    IPCA published after t: the bars up to t are bit-identical)."""
    c, s = world
    assert c.post("/fixed-income", json=IPCA5).status_code == 201
    full = _close(s, "IPCA5")
    cut = pd.Timestamp("2021-06-30")
    row = repo.get_data_series(s, "IPCA")
    from sqlalchemy import delete
    s.execute(delete(SeriesObservation).where(SeriesObservation.series_id == row.id,
                                              SeriesObservation.date > date(2021, 4, 1)))
    s.flush()
    from lmf_quant.fixed_income.marking import mark_indexed
    mark_indexed(s, "IPCA5", today=TODAY)
    s.flush()
    part = _close(s, "IPCA5")
    keep = part.index[part.index.tz_localize(None) <= cut] if part.index.tz is not None else part.index[part.index <= cut]
    assert len(keep) > 100
    assert part.loc[keep].tolist() == full.loc[keep].tolist()


# --- SY2 --------------------------------------------------------------------------------------------------------------

def test_history_splice_end_to_end(world):
    _, s = world
    out = _run(s, assets=["FUND"], history_splices=SPLICE)
    snap = out.backtest.data_snapshot
    rec = snap["history_splices"]["FUND"]
    assert rec == next(a for a in snap["assets"] if a["symbol"] == "FUND")["history_splice"]
    assert rec["proxy"] == "IDX" and rec["cut_bar"].startswith("2021-03-01") and rec["anchor_bar"].startswith("2021-03-01")
    assert rec["proxy_provider"] == "csv" and rec["calendar"] == {"asset": "BVMF", "proxy": "BVMF"}
    assert rec["annual_drag"] == 0.005 and rec["drag_modelled"] and rec["proxy_bars_used"] > 250
    assert snap["data_tier"]["spliced_symbols"] == ["FUND"]
    w = [x for x in out.warnings if x["code"] == "history_splice"]
    assert len(w) == 1 and w[0]["symbol"] == "FUND" and w[0]["proxy"] == "IDX" and w[0]["annual_drag"] == 0.005
    assert w[0]["message"].startswith("STRONG WARNING") and "0.50%" in w[0]["message"]
    assert out.backtest.config["history_splices"]["FUND"]["proxy"] == "IDX"
    # held from the first bar: equity follows the proxy (minus the drag) before the cut and the asset after it
    eq = out.engine.timeseries["equity"]
    idx = _close(s, "IDX")
    fund = _close(s, "FUND")
    days = eq.index
    pre = days[(days > days[2]) & (days < pd.Timestamp("2021-03-01", tz="UTC"))]
    r_eq = (eq.loc[pre] / eq.shift(1).loc[pre]).to_numpy()
    gap = pd.Series(days, index=days).diff().dt.days.loc[pre].to_numpy()
    r_idx = (idx.reindex(days) / idx.reindex(days).shift(1)).loc[pre].to_numpy() * 0.995 ** (gap / 365)
    assert r_eq == pytest.approx(r_idx, rel=1e-10)
    post = days[days > pd.Timestamp("2021-03-01", tz="UTC")]
    assert (eq.loc[post] / eq.shift(1).loc[post]).to_numpy() == pytest.approx(
        (fund.reindex(days) / fund.reindex(days).shift(1)).loc[post].to_numpy(), rel=1e-10)
    cut = pd.Timestamp("2021-03-01", tz="UTC")
    prev = days[days < cut][-1]
    gap_cut = (cut - prev).days
    assert eq.loc[cut] / eq.loc[prev] == pytest.approx(idx.loc[cut] / idx.loc[prev] * 0.995 ** (gap_cut / 365), rel=1e-10)


def test_history_splice_is_explicit_hashed_and_bit_identical_when_absent(world):
    _, s = world
    a = _run(s, assets=["IDX"])
    b = _run(s, assets=["IDX"], history_splices={})
    assert a.backtest.config_hash == b.backtest.config_hash and a.backtest.dataset_hash == b.backtest.dataset_hash
    assert a.engine.timeseries["equity"].equals(b.engine.timeseries["equity"]) and a.backtest.config == b.backtest.config
    sp = _run(s, assets=["FUND"], history_splices=SPLICE)
    plain = _run(s, assets=["FUND"])
    assert sp.backtest.config_hash != plain.backtest.config_hash
    assert sp.backtest.dataset_hash != plain.backtest.dataset_hash
    assert "splice:FUND:IDX" in sp.backtest.data_snapshot["period_data"]["inputs"]


@pytest.mark.parametrize("splice, needle", [
    ({"FUND": {"proxy": "USDX", "cut_date": "2021-03-01"}}, "trades in USD"),
    ({"FUND": {"proxy": "NYX", "cut_date": "2021-03-01"}}, "calendar XNYS"),
    ({"FUND": {"proxy": "IDX", "cut_date": "2022-12-30"}}, None),             # valid: the cut on the last bar
])
def test_history_splice_run_time_refusals(world, splice, needle):
    _, s = world
    if needle is None:
        out = _run(s, assets=["FUND"], history_splices=splice)
        assert out.backtest.data_snapshot["history_splices"]["FUND"]["cut_bar"].startswith("2022-12-30")
        return
    with pytest.raises(ValidationError, match=needle):
        _run(s, assets=["FUND"], history_splices=splice)


def test_history_splice_with_a_synthetic_proxy(world):
    """A DI fund proxied by a "100% do CDI" synthetic (valued at 00:00 UTC: never after the asset's close)."""
    c, s = world
    assert c.post("/fixed-income", json={**CDI3, "symbol": "CDI100", "cdi_mode": "percent", "cdi_pct": 100,
                                         "spread_pct": None}).status_code == 201
    out = _run(s, assets=["FUND"], history_splices={"FUND": {"proxy": "CDI100", "cut_date": "2021-03-01"}})
    rec = out.backtest.data_snapshot["history_splices"]["FUND"]
    assert rec["calendar"]["proxy"].startswith("synthetic accrual") and rec["proxy_provider"] == "model"
    assert rec["drag_modelled"] is False and "NOT modelled" in next(
        w for w in out.warnings if w["code"] == "history_splice")["message"]


def test_history_splice_snapshot_replay_and_rerun_reproduce(world):
    c, s = world
    spec = ResearchSpec.model_validate({"config": {**COMMON, "assets": ["FUND"], "history_splices": SPLICE,
                                                   "currency": "BRL"}, "study": {"type": "backtest"}})
    orig = svc.create(s, spec, "splice")
    svc.submit(s, orig)
    svc.run(s, orig.id, workers=1)
    s.refresh(orig)
    assert orig.status == "succeeded", orig.error
    for mode in ("snapshot", "live"):
        rep = s.get(Experiment, svc.reproduce(s, orig.id, mode).id)
        svc.run(s, rep.id, workers=1)
        s.refresh(rep)
        v = rep.reproduction
        assert v["exact"] and v["dataset_identical"] and v["results_identical"], (mode, v)
    assert spec.spec_hash() != ResearchSpec.model_validate(
        {"config": {**COMMON, "assets": ["FUND"], "currency": "BRL"}, "study": {"type": "backtest"}}).spec_hash()


# --- audit fixes (B4.2b audit) --------------------------------------------------------------------------------------

def _experiment(s, cfg: dict, study: dict, name: str):
    spec = ResearchSpec.model_validate({"config": {**COMMON, "currency": "BRL", **cfg}, "study": study})
    exp = svc.create(s, spec, name)
    svc.submit(s, exp)
    svc.run(s, exp.id, workers=1)
    s.refresh(exp)
    assert exp.status == "succeeded", exp.error
    return exp


@pytest.mark.parametrize("study", [{"type": "backtest"},
                                   {"type": "sensitivity", "grid": {"fast_period": [5, 10], "slow_period": [30]}}])
def test_high1_a_pre_b42b_snapshot_with_a_synthetic_benchmark_replays_and_reruns_identically(world, monkeypatch, study):
    """Audit HIGH-1: the snapshot is recorded the way HEAD 1671477 did (no label function at record time: no terms read for
    a benchmark that is not an asset, no label); a snapshot replay and a live rerun with the current code succeed with
    identical compared results (sensitivity: the cells' kept warnings and tier included)."""
    c, s = world
    for body in (CDI3, IPCA5):
        assert c.post("/fixed-income", json=body).status_code == 201
    label, entry = BacktestRunner._label_synthetic_references, BacktestRunner._synthetic_entry
    monkeypatch.setattr(BacktestRunner, "_label_synthetic_references", lambda self, cfg, infos, warnings: None)
    monkeypatch.setattr(BacktestRunner, "_synthetic_entry", lambda self, a: {})
    cfg = ({"assets": ["IDX", "IPCA5"], "benchmark": "CDI3"} if study["type"] == "backtest" else
           {"assets": ["IDX"], "benchmark": "CDI3", "strategy": "SMA_CROSSOVER",
            "parameters": {"fast_period": 5, "slow_period": 30}})
    orig = _experiment(s, cfg, study, "pre-b42b")
    monkeypatch.setattr(BacktestRunner, "_label_synthetic_references", label)       # the current code from here on
    monkeypatch.setattr(BacktestRunner, "_synthetic_entry", entry)
    for mode in ("snapshot", "live"):
        rep_ = s.get(Experiment, svc.reproduce(s, orig.id, mode).id)
        svc.run(s, rep_.id, workers=1)
        s.refresh(rep_)
        v = rep_.reproduction
        assert rep_.status == "succeeded", (mode, rep_.error)
        assert v["exact"] and v["results_identical"] and v["dataset_identical"], (mode, v)


def test_high1_labelling_a_benchmark_reads_nothing_new(world):
    """Audit HIGH-1 evidence: with and without the label, the same frames (dataset_hash) - the label reads no terms."""
    c, s = world
    assert c.post("/fixed-income", json=CDI3).status_code == 201
    labelled = _run(s, assets=["IDX"], benchmark="CDI3")
    from unittest import mock
    with mock.patch.object(BacktestRunner, "_label_synthetic_references", lambda self, cfg, infos, warnings: None):
        plain = _run(s, assets=["IDX"], benchmark="CDI3")
    assert labelled.backtest.dataset_hash == plain.backtest.dataset_hash
    assert labelled.backtest.data_snapshot["benchmark"]["synthetic"]["rate_label"] == "CDI + 3,00% a.a."
    assert "maturity" not in labelled.backtest.data_snapshot["benchmark"]["synthetic"]
    assert "synthetic" not in plain.backtest.data_snapshot["benchmark"]


def _raw_world(s, symbol, basis="raw_unadjusted", split=True):
    """The auditor's world: a raw-price listing whose close halves on a 2:1 split (split_ratio 2), before the cut."""
    prov = repo.get_provider(s, "csv")
    bars = _bars(IDX_DAYS, 21, 50.0, vol=0.0)
    k = bars.index.get_loc(pd.Timestamp("2020-06-01", tz="UTC"))
    if split:
        for col in ("open", "high", "low", "close", "adj_close"):
            bars.iloc[k:, bars.columns.get_loc(col)] /= 2.0
        bars.iloc[k, bars.columns.get_loc("split_ratio")] = 2.0
    a = Asset(symbol=symbol, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
              provider_symbol=symbol, metadata_={"price_basis": basis})
    s.add(a)
    s.flush()
    repo.upsert_bars(s, a.id, "1d", prov.id, bars)
    s.flush()


def test_high2_a_raw_price_proxy_or_asset_is_refused(world):
    _, s = world
    _raw_world(s, "RAWX")
    with pytest.raises(ValidationError, match="price basis 'raw_unadjusted'"):
        _run(s, assets=["FUND"], history_splices={"FUND": {"proxy": "RAWX", "cut_date": "2021-03-01"}})
    with pytest.raises(ValidationError, match="the asset RAWX has price basis 'raw_unadjusted'"):
        _run(s, assets=["RAWX"], history_splices={"RAWX": {"proxy": "IDX", "cut_date": "2021-03-01"}})
    # an adjusted proxy (provider basis declared explicitly) still splices
    _raw_world(s, "ADJX", basis="provider", split=False)
    out = _run(s, assets=["FUND"], history_splices={"FUND": {"proxy": "ADJX", "cut_date": "2021-03-01"}})
    assert out.backtest.data_snapshot["history_splices"]["FUND"]["proxy"] == "ADJX"


def _jump_world(s):
    """A proxy whose close jumps x10 with no split recorded (a grave scale break) inside the period, before the cut."""
    prov = repo.get_provider(s, "csv")
    bars = _bars(IDX_DAYS, 31, 50.0)
    k = bars.index.get_loc(pd.Timestamp("2020-06-01", tz="UTC"))
    for col in ("open", "high", "low", "close", "adj_close"):
        bars.iloc[k:, bars.columns.get_loc(col)] *= 10.0
    a = Asset(symbol="JMP", asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id, provider_symbol="JMP")
    s.add(a)
    s.flush()
    repo.upsert_bars(s, a.id, "1d", prov.id, bars)
    s.flush()


def test_l3_the_study_precheck_sees_the_spliced_bars_the_run_sees(world):
    _, s = world
    _jump_world(s)
    cfg = _cfg(assets=["FUND"], history_splices={"FUND": {"proxy": "JMP", "cut_date": "2021-03-01"}})
    with pytest.raises(DataQualityError, match="scale_break"):
        BacktestRunner(s, MarketDataService(s, today=TODAY)).run(cfg, persist=False)
    with pytest.raises(DataQualityError, match="scale_break"):
        BacktestRunner(s, MarketDataService(s, today=TODAY)).data_quality_precheck([cfg], [])
    plain = _cfg(assets=["FUND"])                                     # the asset's own bars have no grave error
    BacktestRunner(s, MarketDataService(s, today=TODAY)).data_quality_precheck([plain], [])


def test_l6_the_splice_warning_always_says_levels_are_rescaled(world):
    _, s = world
    out = _run(s, assets=["FUND"], history_splices=SPLICE)
    w = next(x for x in out.warnings if x["code"] == "history_splice")
    assert "Price LEVELS before the cut are the proxy's rescaled to the asset's price at the cut" in w["message"]


def test_paper_refuses_history_splices(world):
    from lmf_quant.services.paper import create_account

    _, s = world
    with pytest.raises(ValidationError, match="history_splices"):
        create_account(s, "p", _cfg(assets=["FUND"], history_splices=SPLICE, price_adjustment="cash_income"))


def test_asset_without_a_bar_after_the_cut_is_an_error(world):
    """The asset's data end before the declared cut: nothing to splice to - an explicit error, never a silent drop."""
    from sqlalchemy import delete

    _, s = world
    a = repo.get_asset_by_symbol(s, "FUND")
    s.execute(delete(PriceBar).where(PriceBar.asset_id == a.id, PriceBar.ts >= datetime(2022, 12, 1, tzinfo=UTC)))
    s.flush()
    with pytest.raises(DataUnavailableError, match="no bar on/after the cut"):
        _run(s, assets=["FUND"], history_splices={"FUND": {"proxy": "IDX", "cut_date": "2022-12-15"}})


# --- fixtures (real API payloads) -------------------------------------------------------------------------------------

NAMES = ("create_synthetic_cdi_spread", "create_synthetic_ipca", "create_synthetic_pre", "create_422_category",
         "create_422_pre_rate", "asset_synthetic", "asset_plain", "fixed_income_synthetic_list",
         "backtest_synthetic_benchmark", "backtest_history_splice", "backtest_422_splice_config",
         "backtest_422_splice_currency", "comparison_history_splice")
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
VOLATILE_KEYS = ("created_at", "started_at", "finished_at", "retrieved_at", "knowledge_as_of", "as_of", "duration_ms")
SEQUENCE_KEYS = ("listing_id", "proxy_listing_id", "security_id", "asset_id")
SNAPSHOT_KEYS = ("assets", "benchmark", "extra_benchmarks", "history_splices", "data_tier", "price_adjustment")


def normalize(payload):
    ids: dict[str, str] = {}

    def sub(text: str) -> str:
        return UUID_RE.sub(lambda m: ids.setdefault(m.group(0), f"<id-{len(ids) + 1}>"), text)

    def walk(o, parent=None):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                if k in VOLATILE_KEYS and v is not None and not isinstance(v, (dict, list)):
                    out[k] = f"<{k}>"
                elif (k in SEQUENCE_KEYS or (k == "id" and isinstance(v, int))) and v is not None:
                    out[k] = f"<{k}>"
                elif k == "dataset_hash" and v is not None:
                    out[k] = "<dataset_hash>"
                else:
                    out[k] = walk(v, k)
            # comparability dimensions whose values hash the database's listing ids (sequence values)
            if out.get("key") == "dataset" and isinstance(out.get("values"), list):
                out["values"] = [None if v is None else "<dataset_hash>" for v in out["values"]]
            if out.get("key") == "data_evidence" and isinstance(out.get("values"), list):
                out["values"] = [v if not isinstance(v, dict) else {**v, "digest": "<digest>"} for v in out["values"]]
            return out
        if isinstance(o, list):
            return [walk(v, parent) for v in o]
        if isinstance(o, str):
            return sub(o)
        return o

    return walk(payload)


def dumps(payload) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _trim(detail: dict) -> dict:
    """What the UI contract reads of a backtest detail (labels, records, warnings, tier) - no metrics, no series."""
    keep = ("id", "name", "status", "strategy", "assets", "start_date", "end_date", "frequency", "config", "config_hash",
            "dataset_hash", "warnings", "data_tier", "data_tier_level")
    out = {k: detail[k] for k in keep if k in detail}
    snap = detail.get("data_snapshot") or {}
    out["data_snapshot"] = {k: snap[k] for k in SNAPSHOT_KEYS if k in snap}
    for a in out["data_snapshot"].get("assets", []):
        a.pop("return_decomposition", None)
    return out


def _error(r) -> dict:
    return {"status_code": r.status_code, "body": r.json()}


def _ok(r, code=200) -> dict:
    assert r.status_code == code, r.text
    return r.json()


def generate(c) -> dict:
    out = {}
    out["create_synthetic_cdi_spread"] = _ok(c.post("/fixed-income", json=CDI3), 201)
    out["create_synthetic_ipca"] = _ok(c.post("/fixed-income", json=IPCA5), 201)
    out["create_synthetic_pre"] = _ok(c.post("/fixed-income", json=PRE10), 201)
    out["create_422_category"] = _error(c.post("/fixed-income", json={**CDI3, "symbol": "X1", "category": "bank"}))
    out["create_422_pre_rate"] = _error(c.post("/fixed-income", json={**PRE10, "symbol": "X2", "issue_yield_pct": 150.0}))
    out["asset_synthetic"] = _ok(c.get("/assets/CDI3"))
    out["asset_plain"] = _ok(c.get("/assets/FUND"))
    out["fixed_income_synthetic_list"] = _ok(c.get("/fixed-income", params={"synthetic": True}))
    bt = _ok(c.post("/backtests", json={**COMMON, "name": "sintético como benchmark", "assets": ["IDX", "IPCA5"],
                                        "benchmark": "CDI3", "extra_benchmarks": ["PRE10"]}), 201)
    out["backtest_synthetic_benchmark"] = _trim(bt)
    sp = _ok(c.post("/backtests", json={**COMMON, "name": "histórico emendado", "assets": ["FUND"],
                                        "history_splices": SPLICE}), 201)
    out["backtest_history_splice"] = _trim(sp)
    out["backtest_422_splice_config"] = _error(c.post("/backtests", json={
        **COMMON, "assets": ["FUND"], "history_splices": {"FUND": {"proxy": "FUND", "cut_date": "2021-03-01"}}}))
    out["backtest_422_splice_currency"] = _error(c.post("/backtests", json={
        **COMMON, "assets": ["FUND"], "history_splices": {"FUND": {"proxy": "USDX", "cut_date": "2021-03-01"}}}))
    nodrag = _ok(c.post("/backtests", json={**COMMON, "name": "sem arrasto", "assets": ["FUND"],
                                            "history_splices": {"FUND": {"proxy": "IDX", "cut_date": "2021-03-01"}}}), 201)
    # only the ``comparability`` block of the response (the aligned series / metrics are not this contract's)
    out["comparison_history_splice"] = {"comparability": _ok(c.post("/backtests/comparison",
                                                                    json={"ids": [sp["id"], nodrag["id"]]}))["comparability"]}
    return out


def test_committed_fixtures_are_what_the_api_returns(world):
    c, _ = world
    produced = {k: normalize(v) for k, v in generate(c).items()}
    assert set(produced) == set(NAMES)
    missing = [k for k in NAMES if not (BACKEND_DIR / f"{k}.json").is_file()]
    assert not missing, f"fixtures missing in {BACKEND_DIR}: {missing} (regenerate: see the module docstring)"
    for k in NAMES:
        text = (BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8")
        assert json.loads(text) == produced[k], f"{k}.json is stale: the API now returns something else (regenerate)"
        assert text == dumps(produced[k]), f"{k}.json is not canonical"
    extra = sorted(p.name for p in BACKEND_DIR.glob("*.json") if p.stem not in NAMES)
    assert not extra, f"fixtures nobody generates: {extra}"
    if FRONTEND_DIR.is_dir():
        for k in NAMES:
            assert (FRONTEND_DIR / f"{k}.json").read_bytes() == (BACKEND_DIR / f"{k}.json").read_bytes(), k
        assert sorted(p.name for p in FRONTEND_DIR.glob("*.json")) == sorted(f"{k}.json" for k in NAMES)


def test_the_fixtures_show_the_contract(world):
    c, _ = world
    f = {k: normalize(v) for k, v in generate(c).items()}
    assert f["asset_synthetic"]["synthetic"]["rate_label"] == "CDI + 3,00% a.a." and f["asset_plain"]["synthetic"] is None
    assert {r["symbol"] for r in f["fixed_income_synthetic_list"]} == {"CDI3", "IPCA5", "PRE10"}
    snap = f["backtest_synthetic_benchmark"]["data_snapshot"]
    assert snap["benchmark"]["synthetic"]["rate_label"] == "CDI + 3,00% a.a."
    assert snap["data_tier"]["synthetic_symbols"] == ["IPCA5", "benchmark:CDI3", "benchmark:PRE10"]
    assert f["backtest_synthetic_benchmark"]["data_tier"]["synthetic_symbols"] == snap["data_tier"]["synthetic_symbols"]
    sp = f["backtest_history_splice"]
    assert sp["data_snapshot"]["history_splices"]["FUND"]["proxy_listing_id"] == "<proxy_listing_id>"
    assert any(w["code"] == "history_splice" and w["symbol"] == "FUND" for w in sp["warnings"])
    assert f["backtest_422_splice_config"]["status_code"] == 422 and f["backtest_422_splice_currency"]["status_code"] == 422
    cmp_ = f["comparison_history_splice"]["comparability"]
    assert cmp_["dimensions"][-1]["key"] == "history_splice" and "history_splice" in cmp_["caveats"]
    assert f["create_synthetic_pre"]["marking"]["index"] is None


def test_normalization_hides_every_sequence_and_clock():
    n = normalize({"id": 7, "listing_id": 3, "proxy_listing_id": 4, "security_id": None, "created_at": "x",
                   "dataset_hash": "h", "ref": "0a1b2c3d-0000-4000-8000-000000000001", "nested": [{"as_of": "y"}]})
    assert n == {"id": "<id>", "listing_id": "<listing_id>", "proxy_listing_id": "<proxy_listing_id>", "security_id": None,
                 "created_at": "<created_at>", "dataset_hash": "<dataset_hash>", "ref": "<id-1>",
                 "nested": [{"as_of": "<as_of>"}]}
    assert normalize(n) == n


@pytest.mark.skipif(not any("test_print_synthetic_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_synthetic_fixtures(world, capsys):
    c, _ = world
    produced = generate(c)
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"\n{MARK_BEGIN}{k}===\n{dumps(normalize(produced[k]))}{MARK_END}\n")
        sys.stdout.flush()
