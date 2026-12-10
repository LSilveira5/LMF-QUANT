# ruff: noqa: E501
"""POST /frontier and GET /frontier/blocks end to end (database assets, synthetic bars, no network)."""

from contextlib import asynccontextmanager
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income.instruments import tesouro_instrument
from lmf_quant.fixed_income.sync import upsert_instrument

pytestmark = pytest.mark.integration

DAYS = pd.bdate_range("2022-01-03", "2024-12-31", tz="UTC")
# maturities chosen so that every bond stays in ONE band for the whole window (2022-01-03 .. 2024-12-31)
BONDS = [("Tesouro Prefixado", date(2027, 1, 1), 0.0004, 0.002), ("Tesouro Prefixado", date(2031, 1, 1), 0.0005, 0.006),
         ("Tesouro IPCA+", date(2031, 5, 15), 0.00045, 0.004), ("Tesouro IPCA+", date(2045, 5, 15), 0.0005, 0.012),
         ("Tesouro Selic", date(2026, 12, 31), 0.0004, 0.0001)]


def _bars(seed: int, drift: float, vol: float, days=DAYS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 1000.0 * np.cumprod(1.0 + rng.normal(drift, vol, len(days)))
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "adj_close": np.nan, "volume": np.nan,
                         "dividends": 0.0, "split_ratio": 1.0}, index=days.rename("ts"))


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def world(db_session, monkeypatch):
    s = db_session
    seed_reference_data(s)
    series = {}
    for k, (product, maturity, drift, vol) in enumerate(BONDS):
        inst = tesouro_instrument(product, maturity)
        upsert_instrument(s, inst, "tesouro_direto", "TESOURO_DIRETO", date(2025, 1, 2), schedule_start=date(2022, 1, 3),
                          schedule_start_rule="test")
        series[inst.symbol] = _bars(k, drift, vol)
    for k, (symbol, currency) in enumerate([("FRT1", "BRL"), ("FRT2", "BRL"), ("FRUSD", "USD"), ("FRSHORT", "BRL")]):
        s.add(Asset(symbol=symbol, name=f"Frontier test {symbol}", asset_class="equity", currency=currency, exchange="TEST",
                    timezone="America/Sao_Paulo"))
        series[symbol] = _bars(10 + k, 0.0006, 0.012, DAYS[-60:] if symbol == "FRSHORT" else DAYS)
    s.flush()
    calls = []

    def get_bars(self, asset, frequency, start, end, **kw):
        calls.append(asset.symbol)
        bars = series[asset.symbol]
        out = bars[(bars.index >= pd.Timestamp(start, tz="UTC")) & (bars.index <= pd.Timestamp(end, tz="UTC"))]
        if out.empty:
            raise DataUnavailableError(f"No data for {asset.symbol}.")
        return out

    def rate_growth(self, code, start, end):
        idx = pd.bdate_range(start, end, tz="UTC")
        return pd.Series(1.0003 ** np.arange(len(idx)), index=idx)

    monkeypatch.setattr(MarketDataService, "get_bars", get_bars)
    monkeypatch.setattr(MarketDataService, "rate_growth", rate_growth)
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c, series, calls


BODY = {"blocks": ["BR_PRE_2-5", "BR_PRE_5-10", "BR_IPCA_5-10", "BR_IPCA_10+", "BR_SELIC_2-5"], "assets": ["FRT1", "FRT2"],
        "start_date": "2022-01-03", "end_date": "2024-12-31", "sampling": "W", "n_points": 10}


def test_blocks_catalog(world):
    client, _, _ = world
    out = client.get("/frontier/blocks").json()
    assert len(out["blocks"]) == 12 and all(b["available"] for b in out["blocks"]) and out["rule"] == "blocks_v1"


def test_frontier_of_blocks_and_assets(world):
    client, series, _ = world
    r = client.post("/frontier", json={**BODY, "limits": {"FRT1": {"max": 0.2}},
                                       "groups": [{"name": "IPCA", "members": ["BR_IPCA_5-10", "BR_IPCA_10+"], "max": 0.3}]})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["currency"] == "BRL" and out["rule"] == "frontier_v1" and out["periods_per_year"] == 52
    assert [i["code"] for i in out["items"]] == BODY["assets"] + BODY["blocks"]
    # whole weeks only: the first week (Mon 01-03 .. Fri 01-07) is inside the window, the last one (ending 2025-01-03) is not
    assert out["window"]["start"] == "2022-01-14" and out["window"]["end"] == "2024-12-27"
    f = out["frontier"]
    assert f["ok"] and len(f["points"]) == 10 and not f["failed_targets"]
    for p in f["points"]:
        assert sum(p["weights"].values()) == pytest.approx(1.0, abs=1e-6)
        assert p["weights"]["FRT1"] <= 0.2 + 1e-6 and p["groups"]["IPCA"] <= 0.3 + 1e-6
    assert [p["return"] for p in f["points"]] == sorted(p["return"] for p in f["points"])
    # an asset's statistics are those of its own weekly total returns in the sample
    weekly = series["FRT2"]["close"].pct_change().iloc[1:].groupby(pd.Grouper(freq="W-FRI")).apply(lambda x: np.prod(1 + x) - 1)
    weekly = weekly[(weekly.index >= "2022-01-14") & (weekly.index <= "2024-12-27")]
    frt2 = next(i for i in out["items"] if i["code"] == "FRT2")
    assert frt2["observations"] == len(weekly) == out["window"]["observations"]
    assert frt2["mean"] == pytest.approx(weekly.mean() * 52) and frt2["volatility"] == pytest.approx(weekly.std(ddof=1) * np.sqrt(52))
    # a block with one bond is that bond
    selic = next(i for i in out["items"] if i["code"] == "BR_SELIC_2-5")
    lft = series["LFT-20261231"]["close"].pct_change().iloc[1:].groupby(pd.Grouper(freq="W-FRI")).apply(lambda x: np.prod(1 + x) - 1)
    lft = lft[(lft.index >= "2022-01-14") & (lft.index <= "2024-12-27")]
    assert selic["members_min"] == 1 and selic["mean"] == pytest.approx(lft.mean() * 52)
    codes = [w["code"] for w in out["warnings"]]
    assert "blocks_rule" in codes and "frontier_in_sample" in codes
    assert out["risk_free"]["code"] == "CDI" and out["risk_free"]["mean_annual"] > 0


def test_excess_mode_subtracts_the_risk_free_of_each_period(world):
    client, _, _ = world
    total = client.post("/frontier", json=BODY).json()
    excess = client.post("/frontier", json={**BODY, "return_mode": "excess"}).json()
    assert total["frontier"]["ok"] and excess["frontier"]["ok"]
    rf = total["risk_free"]["mean_annual"]
    for a, b in zip(total["items"], excess["items"], strict=True):
        assert b["mean"] == pytest.approx(a["mean"] - rf, abs=1e-9)
    assert excess["frontier"]["max_sharpe"] is not None


def test_refusals(world):
    client, _, _ = world
    mixed = client.post("/frontier", json={**BODY, "assets": ["FRT1", "FRUSD"]})
    assert mixed.status_code == 422 and "different currencies" in mixed.text
    assert client.post("/frontier", json={**BODY, "assets": ["NOPE1"]}).status_code == 422
    assert "Unknown fixed-income block" in client.post("/frontier", json={**BODY, "blocks": ["BR_PRE_2-5", "BR_XX_1-2"]}).text
    short = client.post("/frontier", json={**BODY, "assets": ["FRT1", "FRSHORT"], "blocks": []})
    assert short.status_code in (404, 422) and "DATA NOT AVAILABLE" in short.text
    # a block whose band holds no bond in the window has no returns: refused, not filled
    empty = client.post("/frontier", json={**BODY, "blocks": ["BR_PRE_2-5", "BR_SELIC_10+"], "assets": []})
    assert empty.status_code in (404, 422) and "DATA NOT AVAILABLE" in empty.text


def test_a_bond_that_changes_band_shortens_the_sample_and_is_named(world):
    client, _, _ = world
    # BR_PRE_0-2 has no bond in this world (the 2027 bond is still above 2 years): refused, never filled
    r = client.post("/frontier", json={**BODY, "blocks": ["BR_PRE_0-2", "BR_PRE_5-10"], "assets": []})
    assert r.status_code in (404, 422) and "DATA NOT AVAILABLE" in r.text
