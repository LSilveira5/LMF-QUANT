"""One asset, several providers: unification, cross-check, complement, alias pinning."""

from contextlib import asynccontextmanager
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.api.routers import assets as assets_router
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.data import service as service_module
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.sources import compare, complement, to_primary_basis
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.database.session import get_session

pytestmark = pytest.mark.integration
DAYS = pd.bdate_range("2024-01-01", "2024-06-28", tz="UTC", name="ts")
SPLIT = pd.Timestamp("2024-03-01", tz="UTC")          # 2:1 split effective on this date
RAW = pd.Series(np.where(DAYS < SPLIT, 100.0, 50.0) + np.arange(len(DAYS)) * 0.1, index=DAYS)
HOLES = DAYS[[10, 11, 60]]                              # sessions the adjusted provider lacks


def _bars(close: pd.Series, split_on=None) -> pd.DataFrame:
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "adj_close": close,
                       "volume": 1000.0, "dividends": 0.0, "split_ratio": 1.0}, index=close.index)[BAR_COLUMNS]
    if split_on is not None:
        df.loc[split_on, "split_ratio"] = 2.0
    return df


class FakeAdjusted(DataProvider):
    """Like Yahoo: split-adjusted history, corporate actions, a few missing sessions."""
    code, name = "fake_adj", "Fake adjusted"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        return AssetInfo(s, "Fake Co", "BRL", "BVMF", "America/Sao_Paulo", AssetClass.EQUITY, None)

    def fetch_bars(self, s, f, start, end):
        adj = RAW.where(RAW.index >= SPLIT, RAW / 2.0).drop(HOLES)
        b = _bars(adj, SPLIT)
        return b[(b.index >= pd.Timestamp(start, tz="UTC")) & (b.index <= pd.Timestamp(end, tz="UTC"))]


class FakeRaw(DataProvider):
    """Like B3 COTAHIST: raw prices, every session, no corporate actions."""
    code, name = "fake_raw", "Fake raw"
    shift = 0.0

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=False)

    def fetch_asset_info(self, s):
        return AssetInfo(s, "FAKE CO ON", "BRL", "BVMF", "America/Sao_Paulo", AssetClass.EQUITY, None)

    def fetch_bars(self, s, f, start, end):
        b = _bars(RAW * (1 + self.shift))
        return b[(b.index >= pd.Timestamp(start, tz="UTC")) & (b.index <= pd.Timestamp(end, tz="UTC"))]


# --- pure functions -------------------------------------------------------------------------

def test_raw_prices_are_put_on_the_split_adjusted_basis():
    splits = pd.Series([2.0], index=pd.DatetimeIndex([SPLIT]))
    conv, how = to_primary_basis(_bars(RAW), "raw_unadjusted", "provider", splits)
    adj = RAW.where(RAW.index >= SPLIT, RAW / 2.0)
    assert np.allclose(conv["close"], adj) and "split" in how
    assert conv.loc[DAYS[0], "volume"] == 2000.0
    assert to_primary_basis(_bars(RAW), "provider", "raw_unadjusted", splits)[0] is None


def test_complement_fills_only_inner_gaps_and_only_when_sources_agree():
    adj = _bars(RAW.where(RAW.index >= SPLIT, RAW / 2.0))
    primary = adj.drop(HOLES).iloc[5:]          # starts later: the first 5 days are NOT filled
    out, info = complement(primary, adj)
    assert info["filled"] == 3 and len(out) == len(adj) - 5
    assert (out.loc[HOLES, "dividends"] == 0).all()
    assert compare(primary, adj)["verdict"] == "consistent"
    _, info = complement(primary, adj * 1.02)    # 2% apart: refuse
    assert info["filled"] == 0 and "disagree" in info["skipped_reason"]
    assert compare(primary, adj * 1.02)["verdict"] == "divergent"


# --- through the API and the backtest ---------------------------------------------------------

@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def env(db_session, monkeypatch):
    raw = FakeRaw()
    reg = ProviderRegistry([FakeAdjusted(), raw])
    monkeypatch.setattr(assets_router, "default_registry", lambda: reg)
    monkeypatch.setattr(service_module, "default_registry", lambda: reg)
    monkeypatch.setattr(service_module, "_today", lambda: date(2024, 7, 1))
    monkeypatch.setattr(assets_router, "_today", lambda: date(2024, 7, 1))
    for code in ("fake_adj", "fake_raw"):
        db_session.add(ProviderRow(code=code, name=code))
    db_session.flush()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c, db_session, reg, raw


def test_duplicate_registration_is_unified_and_primary_promoted(env):
    c, s, reg, _ = env
    r = c.post("/assets", json={"symbol": "FAKE3.B3", "provider": "fake_raw"})
    assert r.status_code == 201 and r.json()["symbol"] == "FAKE3"           # canonical symbol, alias kept
    assert r.json()["sources"] == [{"provider": "fake_raw", "provider_symbol": "FAKE3.B3", "role": "primary",
                                    "price_basis": "raw_unadjusted", "alias": "FAKE3.B3"}]
    svc = MarketDataService(s, reg, today=date(2024, 7, 1))
    asset = s.query(service_module.Asset).filter_by(symbol="FAKE3").one()
    svc.ensure_bars(asset, Frequency.D1, date(2024, 1, 1), date(2024, 6, 28))  # raw bars stored as primary

    r = c.post("/assets", json={"symbol": "FAKE3", "provider": "fake_adj"})
    assert r.status_code == 200 and r.json()["merged"]
    roles = {x["provider"]: x["role"] for x in r.json()["sources"]}
    assert roles == {"fake_adj": "primary", "fake_raw": "secondary"}       # corporate actions win
    assert len(c.get("/assets").json()) == 1
    assert c.post("/assets", json={"symbol": "FAKE3.B3", "provider": "fake_raw"}).status_code == 422

    s.refresh(asset)
    bars = svc.get_bars(asset, Frequency.D1, date(2024, 1, 1), date(2024, 6, 28))
    comp = bars.attrs["complemented"]
    assert comp[0]["provider"] == "fake_raw" and comp[0]["filled"] == 3     # raw bars kept, moved, used
    adj = RAW.where(RAW.index >= SPLIT, RAW / 2.0)
    assert np.allclose(bars["close"], adj)                                 # on the adjusted basis

    cc = c.get("/assets/FAKE3/crosscheck", params={"start_date": "2024-01-01", "end_date": "2024-06-28"}).json()
    sec = cc["secondaries"][0]
    assert sec["verdict"] == "consistent" and sec["only_secondary"] == 3 and sec["max_abs_diff"] < 1e-12


def test_alias_pins_the_source_and_backtest_reports_complement(env):
    c, s, reg, _ = env
    c.post("/assets", json={"symbol": "FAKE3", "provider": "fake_adj"})
    c.post("/assets", json={"symbol": "FAKE3.B3", "provider": "fake_raw"})
    data = MarketDataService(s, reg, today=date(2024, 7, 1))
    runner = BacktestRunner(s, data)
    base = dict(strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2), end_date=date(2024, 6, 28),
                initial_capital=10_000, commission=0.0, slippage=0.0, risk_free=0.0)
    pinned = runner.run(BacktestConfig(assets=["FAKE3.B3"], **base), persist=False)
    snap = pinned.backtest.data_snapshot["assets"][0]
    assert snap["source"] == {"provider": "fake_raw", "role": "secondary"}
    assert any(w["code"] == "raw_prices" for w in pinned.warnings)
    runner.run(BacktestConfig(assets=["FAKE3"], **base), persist=False)       # nothing filled yet: raw not stored
    c.get("/assets/FAKE3/crosscheck", params={"start_date": "2024-01-01", "end_date": "2024-06-28"})
    # rules_v7 and older (recorded runs): the alias-pinned secondary complements the primary's missing sessions
    out = BacktestRunner(s, data, execution_rules="rules_v7").run(BacktestConfig(assets=["FAKE3"], **base),
                                                                  persist=False)
    assert out.backtest.data_snapshot["assets"][0]["complemented"][0]["filled"] == 3
    assert any(w["code"] == "complemented" for w in out.warnings)
    # rules_v8 (secondary_complement no_alias_v1): bars of an alias-pinned source never alter the primary series
    v8 = runner.run(BacktestConfig(assets=["FAKE3"], **base), persist=False)
    assert v8.backtest.data_snapshot["execution_rules"]["secondary_complement"] == "no_alias_v1"
    assert v8.backtest.data_snapshot["assets"][0]["complemented"] == []
    assert not any(w["code"] == "complemented" for w in v8.warnings)


def test_divergent_sources_are_not_mixed(env):
    c, s, reg, raw = env
    raw.shift = 0.03
    c.post("/assets", json={"symbol": "FAKE3", "provider": "fake_adj"})
    c.post("/assets", json={"symbol": "FAKE3.B3", "provider": "fake_raw"})
    cc = c.get("/assets/FAKE3/crosscheck", params={"start_date": "2024-01-01", "end_date": "2024-06-28"}).json()
    assert cc["secondaries"][0]["verdict"] == "divergent" and cc["secondaries"][0]["discrepancies"] > 100
    asset = s.query(service_module.Asset).filter_by(symbol="FAKE3").one()
    bars = MarketDataService(s, reg, today=date(2024, 7, 1)).load_bars(asset, Frequency.D1, date(2024, 1, 1),
                                                                        date(2024, 6, 28))
    assert bars.attrs["complemented"] == [] and len(bars) == len(DAYS) - 3
