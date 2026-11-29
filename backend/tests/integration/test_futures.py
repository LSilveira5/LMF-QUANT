"""Futures and commodity spot end to end (blocks 8-9): contracts registered with their specs, prices
imported as structured CSV, continuous future built at run time, backtest with the multiplier,
snapshot reproduction. All prices SYNTHETIC."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data.providers.fred import FREDProvider
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import (
    RecordingMarketData,
    SnapshotData,
    SnapshotError,
    SnapshotMarketData,
    write_snapshot,
)
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.database.session import get_session
from lmf_quant.services.futures import register_spot_commodity
from tests.integration.test_api import _no_lifespan

pytestmark = pytest.mark.integration
SESS = [d.date() for d in pd.bdate_range("2024-11-01", "2025-01-21")]
JAN_LTD = date(2024, 12, 19)
SRC = "synthetic contract specs for tests (CL-like: 1000 bbl)"


def jan_px(i):
    return 70.0 + 0.10 * i


def feb_px(i):
    return 72.0 + 0.10 * i      # contango: 2.00 above January on every day


def csv(days, px):
    rows = ["Date,Open,High,Low,Close,Volume,Open Interest"]
    rows += [f"{d},{px(i)},{px(i) + 0.3},{px(i) - 0.3},{px(i)},{1000 + i},{50000 - 10 * i}" for i, d in enumerate(days)]
    return ("\n".join(rows) + "\n").encode()


@pytest.fixture
def client(db_session):
    db_session.add_all([ProviderRow(code="csv", name="CSV import"), ProviderRow(code="fred", name="FRED")])
    db_session.flush()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan
    app.dependency_overrides[get_session] = lambda: (yield db_session)
    with TestClient(app) as c:
        yield c, db_session


def contract(c, code, month, ltd, exp, fnd=None):
    r = c.post("/futures/contracts", json={
        "underlying": "CL", "contract_code": code, "venue": "XNYM", "currency": "USD", "contract_month": month,
        "last_trade_date": ltd, "expiration": exp, "first_notice_date": fnd, "multiplier": 1000,
        "multiplier_unit": "bbl", "quote_unit": "bbl", "settlement_type": "physical", "source": SRC})
    assert r.status_code == 201, r.text
    return r.json()


def import_csv(c, code, content):
    spec = '{"columns": {"open_interest": "Open Interest"}}'
    r = c.post("/data/import/structured", files={"file": (f"{code}.csv", content)},
               data={"ticker": code, "venue": "XNYM", "currency": "USD", "instrument_type": "COMMODITY_FUTURE",
                     "source": "synthetic settlement prices", "spec": spec})
    assert r.status_code == 201, r.text
    return r.json()


@pytest.fixture
def chain(client):
    c, s = client
    jan_days = [d for d in SESS if d <= JAN_LTD]
    contract(c, "CLF2025", "2025-01-01", "2024-12-19", "2024-12-19")
    contract(c, "CLG2025", "2025-02-01", "2025-01-21", "2025-01-21", "2025-01-15")
    import_csv(c, "CLF2025", csv(jan_days, jan_px))
    import_csv(c, "CLG2025", csv(SESS, feb_px))
    return c, s


def svc(s):
    return MarketDataService(s, ProviderRegistry([]), today=date(2025, 3, 1))


def cfg(assets, **kw):
    base = dict(assets=assets, strategy="BUY_AND_HOLD", start_date=date(2024, 11, 4), end_date=date(2025, 1, 17),
                initial_capital=100_000, commission=0.0, slippage=0.0, currency="USD", risk_free=0.0,
                fractional_shares=True, execution="next_close")
    base.update(kw)
    return BacktestConfig(**base)


SPEC = {"underlying": "CL", "venue": "XNYM", "roll_rule": "calendar", "roll_days": 5,
        "price_adjustment": "back_adjusted"}


def test_two_contracts_imported_with_specs_and_open_interest(chain):
    c, s = chain
    rows = c.get("/futures/CL", params={"venue": "XNYM"}).json()
    assert [(r["contract_code"], r["multiplier"], r["active"]) for r in rows] == \
        [("CLF2025", 1000.0, False), ("CLG2025", 1000.0, False)]         # both expired by today
    ident = c.get("/assets/CLG2025:XNYM/identity").json()
    assert (ident["instrument_type"], ident["calendar"], ident["active_to"]) == ("COMMODITY_FUTURE", "CMES",
                                                                                 "2025-01-21")
    listing = s.get(Asset, ident["listing_id"])
    bars = repo.load_bars(s, listing.id, "1d")
    assert bars["open_interest"].iloc[0] == 50000 and len(bars) == len(SESS)


def test_continuous_preview_rolls_back_adjusted(chain):
    c, _ = chain
    r = c.post("/futures/continuous/preview", json={"spec": SPEC, "start_date": "2024-11-01",
                                                    "end_date": "2025-01-21"}).json()
    roll = r["rolls"][0]
    jan_days = [d for d in SESS if d <= JAN_LTD]
    assert roll["date"] == jan_days[-6].isoformat() and roll["gap"] == pytest.approx(2.0)
    adj = pd.Series([p["adjusted_close"] for p in r["series"]])
    assert np.allclose(adj.diff().dropna(), 0.10)                       # no false return on the roll


def test_backtest_on_the_continuous_future_has_no_roll_pnl_jump(chain):
    _, s = chain
    out = BacktestRunner(s, svc(s)).run(cfg(["CL.C"], continuous_futures={"CL.C": SPEC}), persist=False)
    info = out.backtest.data_snapshot["futures"]["CL.C"]
    assert info["multiplier"] == 1000 and len(info["rolls"]) == 1
    roll_day = pd.Timestamp(info["rolls"][0]["date"], tz="UTC")
    eq, q = out.engine.timeseries["equity"], out.engine.quantities["CL.C"]
    i = eq.index.get_loc(roll_day)
    # roll day: the HELD January contract moved +0.10; the day after, February moved +0.10 - never the +2.00 gap
    assert eq.iloc[i] - eq.iloc[i - 1] == pytest.approx(q.iloc[i - 1] * 0.10 * 1000, rel=1e-9)
    assert eq.iloc[i + 1] - eq.iloc[i] == pytest.approx(q.iloc[i] * 0.10 * 1000, rel=1e-9)
    daily = eq.diff().dropna()
    assert (daily.abs() < 1000 * q.max() * 0.2).all()
    assert any("roll_out" in x for x in out.engine.orders["side"])


def test_multiplier_drives_exposure_and_pnl(chain):
    _, s = chain
    out = BacktestRunner(s, svc(s)).run(cfg(["CLG2025:XNYM"]), persist=False)
    ts, q = out.engine.timeseries, out.engine.quantities["CLG2025:XNYM"]
    held = q[q > 0]
    first = held.index[0]
    close = feb_px(SESS.index(first.date()))
    # contracts = decided value / (price x 1000): 100,000 of notional is about 1.36 contracts of ~73,500
    assert held.iloc[0] == pytest.approx(ts["equity"].shift(1).loc[first] / (close * 1000), rel=1e-9)
    assert ts["gross_exposure"].loc[first] == pytest.approx(1.0, rel=1e-9)
    assert ts["cash"].loc[first] == pytest.approx(ts["equity"].loc[first])      # no notional paid in cash
    k = held.index[2]
    assert out.engine.asset_pnl["CLG2025:XNYM"].loc[k] == pytest.approx(q.shift(1).loc[k] * 0.10 * 1000, rel=1e-9)
    assert out.backtest.data_snapshot["futures"]["CLG2025:XNYM"]["multiplier"] == 1000


def test_continuous_backtest_reproduces_from_its_snapshot(chain, tmp_path):
    _, s = chain
    rec = RecordingMarketData(s, ProviderRegistry([]), today=date(2025, 3, 1))
    c = cfg(["CL.C"], continuous_futures={"CL.C": SPEC})
    a = BacktestRunner(s, rec).run(c, persist=False)
    sid, manifest, _ = write_snapshot(rec.recording, tmp_path)
    assert any(i["key"] == "future_chain:CL:XNYM" for i in manifest["items"])
    # B3.2 M1: every contract read through the chain has its listing identity (no resolution: not a symbol)
    chain_ids = [r["asset"]["id"] for r in next(i for i in manifest["items"]
                                                if i["key"] == "future_chain:CL:XNYM")["value"]]
    assert chain_ids and {f"identity:{x}" for x in chain_ids} <= set(manifest["identity"]["listings"])
    b = BacktestRunner(s, SnapshotMarketData(SnapshotData(tmp_path, sid))).run(c, persist=False)
    assert b.engine.timeseries["equity"].equals(a.engine.timeseries["equity"])

class FakeFRED(FREDProvider):
    def fetch_series(self, source_id, start, end):
        idx = pd.DatetimeIndex([d for d in pd.bdate_range(start, end)], name="date")
        return pd.DataFrame({"value": 75.0 + 0.05 * np.arange(len(idx))}, index=idx)


def test_commodity_spot_listing_is_close_only_with_its_unit(client):
    c, s = client
    r = c.post("/commodities/WTI/listing")
    assert r.status_code == 201, r.text
    assert (r.json()["quote_unit"], r.json()["venue"], r.json()["provider_symbol"]) == ("bbl", "OTCSPOT", "DCOILWTICO")
    gold = c.post("/commodities/GOLD/listing")
    assert gold.status_code == 422 and "DATA NOT AVAILABLE" in gold.text
    assert {x["code"] for x in c.get("/commodities").json()["not_available"]} >= {"GOLD", "CORN", "SOYBEANS"}
    run = BacktestRunner(s, MarketDataService(s, ProviderRegistry([FakeFRED()]), today=date(2025, 3, 1)))
    with pytest.raises(ValidationError, match="next_close"):
        run.run(cfg(["WTI:OTCSPOT"], execution="next_open"), persist=False)
    out = run.run(cfg(["WTI:OTCSPOT"]), persist=False)
    assert out.engine.timeseries["equity"].iloc[-1] > 100_000
    with pytest.raises(DataUnavailableError):
        register_spot_commodity(s, "SILVER")


# --- blocks 12-14 -------------------------------------------------------------------------------

def test_continuous_series_stops_at_the_backtest_end(chain):
    _, s = chain
    out = BacktestRunner(s, svc(s)).run(cfg(["CL.C"], end_date=date(2024, 12, 10),
                                            continuous_futures={"CL.C": SPEC}), persist=False)
    assert out.engine.timeseries.index[-1].date() <= date(2024, 12, 10)
    assert out.backtest.data_snapshot["futures"]["CL.C"]["rolls"] == []   # the Dec-12 roll is after the end


def test_bars_after_the_last_trade_date_are_flagged_and_excluded(client):
    c, s = client
    contract(c, "CLF2025", "2025-01-01", "2024-12-19", "2024-12-19")
    contract(c, "CLG2025", "2025-02-01", "2025-01-21", "2025-01-21", "2025-01-15")
    import_csv(c, "CLF2025", csv(SESS, jan_px))           # wrong file: January quoted until Jan 21
    import_csv(c, "CLG2025", csv(SESS, feb_px))
    listing = s.scalar(select(Asset).where(Asset.symbol == "CLF2025"))
    q = svc(s).quality(listing, Frequency.D1, date(2024, 11, 1), date(2025, 1, 21), persist=False)
    after = sum(d > JAN_LTD for d in SESS)
    assert q.profile == "future" and q.bars_after_last_trade == after and q.multiplier == 1000.0
    out = BacktestRunner(s, svc(s)).run(cfg(["CL.C"], continuous_futures={"CL.C": SPEC}), persist=False)
    codes = [w["code"] for w in out.backtest.warnings]
    assert "futures_after_last_trade" in codes
    assert out.backtest.data_snapshot["futures"]["CL.C"]["rolls"][0]["date"] <= JAN_LTD.isoformat()   # held <= LTD


def test_snapshot_records_the_methodology_and_detects_a_changed_builder(chain, tmp_path, monkeypatch):
    _, s = chain
    rec = RecordingMarketData(s, ProviderRegistry([]), today=date(2025, 3, 1))
    BacktestRunner(s, rec).run(cfg(["CL.C"], continuous_futures={"CL.C": SPEC}), persist=False)
    sid, manifest, _ = write_snapshot(rec.recording, tmp_path)
    methods = manifest["methodology"]["continuous_futures"]
    assert methods[0]["methodology"] == {**SPEC, "roll_reference": "last_trade_date"} and len(methods[0]["rolls"]) == 1
    assert {x["calendar"]["code"] for x in manifest["methodology"]["listings"]} == {"CMES"}
    assert {x["provider_timestamps"]["timezone"][0] for x in manifest["methodology"]["listings"]} == {"America/Chicago"}
    # the same run replays; a builder that now rolls on another day is caught, not silently accepted
    replay = SnapshotMarketData(SnapshotData(tmp_path, sid))
    BacktestRunner(s, replay).run(cfg(["CL.C"], continuous_futures={"CL.C": SPEC}), persist=False)
    from lmf_quant.backtest import runner as runner_mod

    real = runner_mod.build_continuous
    monkeypatch.setattr(runner_mod, "build_continuous",
                        lambda chain_, spec_, until=None, **kw: real(chain_, spec_.model_copy(update={"roll_days": 3}), until,
                                                                    **kw))     # V12: + the rules_v12 ``deadline`` keyword
    with pytest.raises(SnapshotError, match="rebuilt differently"):
        BacktestRunner(s, SnapshotMarketData(SnapshotData(tmp_path, sid))).run(
            cfg(["CL.C"], continuous_futures={"CL.C": SPEC}), persist=False)
