"""Synthetic CDI / IPCA+ instruments end to end: API registration + validation -> point-in-time accrual series ->
backtest (redemption, stable warning) -> dataset snapshot with the index series -> exact replay."""

from contextlib import asynccontextmanager
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data.availability import DEFAULT_DAILY, SERIES_PUBLICATION
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataIngestion, DatasetSnapshot, Experiment, SeriesObservation
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income import synthetic as syn
from lmf_quant.fixed_income.calendar import BrazilCalendar
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc

pytestmark = pytest.mark.integration
CAL = BrazilCalendar()
CDI_DAYS = [d.date() for d in pd.date_range("2023-10-01", "2026-03-31") if CAL.is_business_day(d.date())]
IPCA_MONTHS = pd.date_range("2023-06-01", "2026-02-01", freq="MS")


@asynccontextmanager
async def _no_lifespan(app):
    yield


def _store(s, code, dates, values):
    row = repo.get_data_series(s, code)
    now = datetime.now(UTC)
    s.add_all([SeriesObservation(series_id=row.id, date=pd.Timestamp(d).date(), value=float(v), retrieved_at=now)
               for d, v in zip(dates, values, strict=True)])
    s.add(DataIngestion(data_series_id=row.id, provider_code=row.provider_code, source_id=row.source_id,
                        frequency=row.frequency, requested_start=date(1990, 1, 1), requested_end=date(2030, 12, 31),
                        rows=len(dates), status="success", finished_at=now))     # full coverage: no download


@pytest.fixture
def client(db_session, monkeypatch, tmp_path):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    seed_reference_data(s)
    rng = np.random.default_rng(7)
    _store(s, "CDI", CDI_DAYS, 0.045 + rng.normal(0, 0.001, len(CDI_DAYS)))
    _store(s, "IPCA", IPCA_MONTHS, np.round(0.4 + rng.normal(0, 0.2, len(IPCA_MONTHS)), 2))
    s.flush()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c, s


CDB = {"symbol": "CDB-CDI110-2025", "name": "CDB 110% CDI", "instrument_type": "CDB_CDI", "category": "bank",
       "issuer": "Banco X", "issue_date": "2024-01-02", "maturity": "2025-07-01", "indexer": "CDI",
       "cdi_mode": "percent", "cdi_pct": 110}
IPCA = {"symbol": "DEB-IPCA6-2025", "name": "Debênture IPCA+ 6%", "instrument_type": "DEBENTURE_IPCA",
        "issue_date": "2024-02-20", "maturity": "2025-12-16", "indexer": "IPCA", "spread_pct": 6.0}


@pytest.mark.parametrize("patch, needle", [
    ({"cdi_mode": None}, "cdi_mode"),
    ({"cdi_pct": None}, "cdi_pct"),
    ({"instrument_type": "CDB_PRE"}, "does not match"),
    ({"issue_date": None}, "issue_date"),
    ({"maturity": "2025-06-29"}, "business day"),                 # Sunday
    ({"coupon_rate": 0.1, "coupon_frequency": 2}, "bullet"),
    ({"issue_yield_pct": 12.0}, "issue_yield_pct"),
    ({"cdi_mode": "spread"}, "spread_pct"),
    ({"currency": "USD"}, "BRL"),
])
def test_create_validation(client, patch, needle):
    c, _ = client
    r = c.post("/fixed-income", json={**CDB, **patch})
    assert r.status_code == 422 and needle in r.text, r.text


def test_pre_rejects_index_fields(client):
    c, _ = client
    r = c.post("/fixed-income", json={"symbol": "CDB-PRE-X", "name": "x", "instrument_type": "CDB_PRE",
                                      "maturity": "2025-07-01", "spread_pct": 1.0})
    assert r.status_code == 422


def test_cdi_and_ipca_series_api_and_backtest(client):
    c, s = client
    r = c.post("/fixed-income", json=CDB)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["synthetic"] and body["rate_label"] == "110% do CDI" and body["indexer"] == "CDI"
    assert body["price_kind"] == "synthetic_accrual" and not body["pricing_supported"]
    m = body["marking"]
    assert m["synthetic"] and m["matured"] and m["last"] == "2025-07-01" and m["index"] == "CDI", m
    assert not m["calendar_mismatches"] and m["max_projected"] == "1 business day(s)"

    # the stored bars are exactly the pure accrual of the series as published (platform rule)
    px = c.get("/data/prices/CDB-CDI110-2025", params={"start_date": "2024-01-01", "end_date": "2025-12-31"}).json()
    close = pd.Series({row[0][:10]: row[4] for row in px["data"]})
    cdi = MarketDataService(s).load_series("CDI", date(2023, 1, 1), date(2026, 12, 31), ensure=False)["value"]
    t = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2025, 7, 1), 1000.0, "percent", 110.0)
    ref = syn.cdi_accrual(t, syn.bar_dates(t.issue, t.maturity, date(2030, 1, 1)), cdi, DEFAULT_DAILY)
    assert list(close.index) == [d.isoformat() for d in ref.dates] and close.tolist() == ref.values
    assert close.iloc[0] == 1000.0 and close.is_monotonic_increasing

    d = c.get("/fixed-income/CDB-CDI110-2025").json()
    assert d["rate_label"] == "110% do CDI" and d["model"]["synthetic"] and d["model"]["index_series"]["code"] == "CDI"
    assert d["model"]["index_series"]["publication"]["basis"] == "next_observation"
    assert "SYNTHETIC" in d["analytics_status"]
    assert any(b["symbol"] == "CDB-CDI110-2025" for b in c.get("/fixed-income", params={"indexer": "CDI"}).json())

    r = c.post("/fixed-income", json=IPCA)
    assert r.status_code == 201, r.text
    assert r.json()["rate_label"] == "IPCA + 6,00% a.a." and r.json()["marking"]["matured"]
    ipca = MarketDataService(s).load_series("IPCA", date(2023, 1, 1), date(2026, 12, 31), ensure=False)["value"]
    ti = syn.IndexedTerms("IPCA", date(2024, 2, 20), date(2025, 12, 16), 1000.0, spread_pct=6.0)
    refi = syn.ipca_accrual(ti, syn.bar_dates(ti.issue, ti.maturity, date(2030, 1, 1)), ipca,
                            SERIES_PUBLICATION["IPCA"])
    pxi = c.get("/data/prices/DEB-IPCA6-2025", params={"start_date": "2024-01-01", "end_date": "2025-12-31"}).json()
    assert [row[4] for row in pxi["data"]] == refi.values

    # buy and hold to maturity: redemption at the last accrual value, stable warning, no engine change needed
    data = MarketDataService(s, today=date(2026, 1, 1))
    out = BacktestRunner(s, data).run(BacktestConfig(
        assets=["CDB-CDI110-2025"], strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2), end_date=date(2025, 9, 30),
        initial_capital=10_000, commission=0.0, slippage=0.0, risk_free=0.0, fractional_shares=True,
        interest_on_cash=False), persist=False)
    ev = out.engine.events
    assert (ev["type"] == "redemption").any() and out.engine.quantities["CDB-CDI110-2025"].iloc[-1] == 0
    warn = [w for w in out.warnings if w["code"] == "synthetic_fixed_income"]
    assert len(warn) == 1 and "110% do CDI" in warn[0]["message"] and "SYNTHETIC" in warn[0]["message"]
    assert "ARTIFICIAL" in warn[0]["message"] and "Sharpe" in warn[0]["message"]                # rt7 M2
    assert not any(w["code"] in ("synthetic_series_ends", "synthetic_in_risk_allocator") for w in out.warnings)
    assert not any(w["code"] == "model_prices" for w in out.warnings)
    bought = out.engine.orders.iloc[0]
    qty = 10_000 / bought["fill_price"]
    assert out.engine.timeseries["equity"].iloc[-1] == pytest.approx(qty * close.loc["2025-07-01"], rel=1e-9)


def test_snapshot_records_the_index_series_and_replays_exactly(client):
    c, s = client
    assert c.post("/fixed-income", json=CDB).status_code == 201
    spec = ResearchSpec.model_validate({"config": {
        "assets": ["CDB-CDI110-2025"], "strategy": "BUY_AND_HOLD", "start_date": "2024-01-02",
        "end_date": "2025-06-30", "initial_capital": 100000, "commission": 0.0, "slippage": 0.0, "currency": "BRL",
        "risk_free": 0.0, "fractional_shares": True}, "study": {"type": "backtest"}})
    orig = svc.create(s, spec, "synthetic")
    svc.submit(s, orig)
    svc.run(s, orig.id, workers=1)
    s.refresh(orig)
    assert orig.status == "succeeded", orig.error
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    keys = {i["key"] for i in snap.manifest["items"]}
    assert {"obs:CDI", "series:CDI"} <= keys and any(k.startswith("bars:") for k in keys)   # lineage + bars

    # the live data change (BCB revised the CDI, the instrument is re-marked): the replay uses the frozen data
    s.execute(SeriesObservation.__table__.update().where(SeriesObservation.date > date(2024, 6, 1)).values(value=0.05))
    from lmf_quant.fixed_income.marking import mark_to_model
    mark_to_model(s, "CDB-CDI110-2025")
    s.flush()
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    v = rep.reproduction
    assert v["exact"] and v["dataset_identical"] and v["results_identical"], v
    live = s.get(Experiment, svc.reproduce(s, orig.id, "live").id)
    svc.run(s, live.id, workers=1)
    s.refresh(live)
    assert not live.reproduction["exact"] and not live.reproduction["dataset_identical"]


# --- red-team rt7 regressions (inverted: each attack must now fail) ------------------------------------------------

from sqlalchemy import delete  # noqa: E402

from lmf_quant.core.errors import ProviderError  # noqa: E402
from lmf_quant.database.models import PriceBar  # noqa: E402
from lmf_quant.fixed_income import marking  # noqa: E402

RT7 = dict(assets=["CDB-CDI110-2025"], strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2),
           end_date=date(2025, 9, 30), initial_capital=10_000, commission=0.0, slippage=0.0, risk_free=0.0,
           fractional_shares=True, interest_on_cash=False)


def _bt(s, **kw):
    return BacktestRunner(s, MarketDataService(s, today=date(2026, 1, 1))).run(BacktestConfig(**{**RT7, **kw}),
                                                                               persist=False)


def _last_bar(s, symbol):
    a = repo.get_asset_by_symbol(s, symbol)
    return s.query(PriceBar.ts).filter(PriceBar.asset_id == a.id).order_by(PriceBar.ts.desc()).first()[0].date()


def test_rt7_h1_stale_mark_is_extended_when_the_backtest_reads_it(client):
    """H1: an instrument marked long ago (series up to 2024-06-03) is re-marked by the normal ingestion path when a
    new run reads it: no silent flat tail, the redemption happens."""
    c, s = client
    assert c.post("/fixed-income", json=CDB).status_code == 201
    marking.mark_indexed(s, "CDB-CDI110-2025", today=date(2024, 6, 3))
    s.flush()
    assert _last_bar(s, "CDB-CDI110-2025") == date(2024, 6, 3)
    out = _bt(s)
    assert _last_bar(s, "CDB-CDI110-2025") == date(2025, 7, 1)
    assert (out.engine.events["type"] == "redemption").any()
    assert not any(w["code"] == "synthetic_series_ends" for w in out.warnings)


def test_rt7_h1_m3_series_that_cannot_be_extended_warns_strongly(client):
    """H1 + M3: CDIs already published are missing from the database (a hole): the series STOPS (never projected
    across the hole), re-marking cannot extend it and the backtest says so with a strong, stable warning."""
    c, s = client
    row = repo.get_data_series(s, "CDI")
    s.execute(delete(SeriesObservation).where(SeriesObservation.series_id == row.id,
                                              SeriesObservation.date >= date(2024, 6, 3),
                                              SeriesObservation.date <= date(2024, 6, 20)))
    s.flush()
    m = c.post("/fixed-income", json=CDB).json()["marking"]
    assert m["last"] == "2024-06-04" and "2024-06-03" in m["stopped"] and "missing from the database" in m["stopped"]
    out = _bt(s)
    w = [x for x in out.warnings if x["code"] == "synthetic_series_ends"]
    assert len(w) == 1 and w[0]["message"].startswith("STRONG WARNING") and "2024-06-04" in w[0]["message"]
    assert "missing from the database" in w[0]["message"]
    assert not (out.engine.events["type"] == "redemption").any() if out.engine.events is not None else True


def test_rt7_m3_failed_index_update_is_recorded(client, monkeypatch):
    """M3: the tail update of the index failed (ProviderError swallowed by ensure_series): the reason is propagated
    to the marking, and the CDIs that should exist stop the series instead of being projected."""
    c, s = client
    row = repo.get_data_series(s, "CDI")
    s.execute(delete(SeriesObservation).where(SeriesObservation.series_id == row.id,
                                              SeriesObservation.date >= date(2024, 9, 2)))
    s.flush()
    real = MarketDataService.ensure_series

    def failing(self, code, start, end):
        out = real(self, code, start, end)
        return {**out, "update_failed": "2024-09-02..2025-07-01: BCB down"}
    monkeypatch.setattr(MarketDataService, "ensure_series", failing)
    m = c.post("/fixed-income", json=CDB).json()["marking"]
    assert m["last"] == "2024-09-03" and "index update failed: 2024-09-02..2025-07-01: BCB down" in m["stopped"]
    assert m["index_update_failed"]


def test_rt7_m4_remark_all_survives_provider_errors(client, monkeypatch):
    c, s = client
    assert c.post("/fixed-income", json=CDB).status_code == 201
    before = _last_bar(s, "CDB-CDI110-2025")

    def boom(self, *a, **k):
        raise ProviderError("BCB down")
    monkeypatch.setattr(MarketDataService, "ensure_series", boom)
    out = marking.remark_all(s)
    assert out == [{"symbol": "CDB-CDI110-2025", "error": "ProviderError: BCB down"}]
    assert _last_bar(s, "CDB-CDI110-2025") == before                      # the stored series is untouched


def test_rt7_m1_ipca_redemption_projected_warning(client):
    c, s = client
    m = c.post("/fixed-income", json=IPCA).json()["marking"]
    rp = m["redemption_projected"]
    assert rp["projected"] == 2 and rp["unit"] == "month(s)" and rp["ex_post_value"] and rp["difference"] is not None
    out = _bt(s, assets=["DEB-IPCA6-2025"], start_date=date(2024, 3, 1), end_date=date(2025, 12, 31))
    w = [x for x in out.warnings if x["code"] == "redemption_projected"]
    assert len(w) == 1 and "2 month(s) of IPCA" in w[0]["message"] and "differs by" in w[0]["message"]


def test_rt7_m2_risk_allocator_warns(client):
    c, s = client
    assert c.post("/fixed-income", json=CDB).status_code == 201
    assert c.post("/fixed-income", json={**CDB, "symbol": "CDB-CDI100-2025", "cdi_pct": 100}).status_code == 201
    out = _bt(s, assets=["CDB-CDI110-2025", "CDB-CDI100-2025"], strategy="BUY_AND_HOLD",
              end_date=date(2025, 6, 30), portfolio={"method": "inverse_vol"})
    w = [x for x in out.warnings if x["code"] == "synthetic_in_risk_allocator"]
    assert len(w) == 2 and "inverse_vol" in w[0]["message"]
