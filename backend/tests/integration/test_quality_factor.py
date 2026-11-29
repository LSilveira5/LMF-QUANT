"""Phase C, blocks 17-18: a QUALITY FACTOR backtest - hold only the assets whose point-in-time ROIC > 15% - and the
single-package dataset snapshot (prices, futures rolls, fundamentals and the values the strategy used).

Assets (portfolio in BRL, CDI): three US stocks whose issuers file 10-Ks at the SEC, a B3 stock whose issuer has no
filing in the period, and a continuous future (no issuer). SEC filers (ROIC = EBIT x (1 - tax/pretax) / (equity +
debt - cash)):
* QX: 30% in FY2022 and FY2023                       -> always selected once its FY2022 10-K is available;
* QY: 5%                                             -> never selected;
* QZ: 5% in FY2022; 25% in FY2023, 10-K ACCEPTED 2024-02-20 16:30 ET (after the 15:30 cut-off -> usable from the
  next session, 2024-02-21) -> selected from the first monthly rebalance after that: 2024-03-01, filled 2024-03-04.
After the snapshot, an AMENDED FY2022 10-K/A of QY (ROIC 40%, accepted 2023-06-01) is ingested: a live re-run holds
QY from the June 2023 rebalance; the reproduction from the snapshot ignores it and is identical.
All prices and filings SYNTHETIC.
"""

import pandas as pd
import pytest

from lmf_quant.core.enums import InstrumentType
from lmf_quant.data.csv_structured import CsvSpec
from lmf_quant.database.models import Backtest, DatasetSnapshot, Experiment
from lmf_quant.fundamentals.sec import SECEdgarProvider
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as xsvc
from lmf_quant.services import fundamentals as fsvc
from lmf_quant.services.csv_import import import_structured_csv
from tests.fundamentals_world import sec_filer
from tests.integration.multi_asset_world import SPEC_CF, build_world, csv_bytes, sessions, walk

pytestmark = pytest.mark.integration
SEC = SECEdgarProvider(user_agent="lmf-quant test@example.org")
GOOD = dict(ebit=300.0, tax=50.0, pretax=250.0, equity=700.0, debt=200.0, cash=100.0)     # ROIC 30%
BAD = dict(ebit=50.0, tax=50.0, pretax=250.0, equity=700.0, debt=200.0, cash=100.0)       # ROIC 5%
Z23 = dict(ebit=250.0, tax=50.0, pretax=250.0, equity=700.0, debt=200.0, cash=100.0)      # ROIC 25%


def filers(y_amended: bool = False) -> dict:
    y_years = [dict(fy=2022, accepted="2023-02-21T15:00:00.000Z", **BAD),
               dict(fy=2023, accepted="2024-02-20T15:00:00.000Z", **BAD)]
    if y_amended:
        y_years.append(dict(fy=2022, accepted="2023-06-01T14:00:00.000Z", accn="0000000102-23-000099", form="10-K/A",
                            **{**BAD, "ebit": 400.0}))
    return {
        "QX": sec_filer("101", "000000101", "QX INC", [dict(fy=2022, accepted="2023-02-21T15:00:00.000Z", **GOOD),
                                                       dict(fy=2023, accepted="2024-02-20T15:00:00.000Z", **GOOD)]),
        "QY": sec_filer("102", "000000102", "QY INC", y_years),
        "QZ": sec_filer("103", "000000103", "QZ INC", [dict(fy=2022, accepted="2023-02-21T15:00:00.000Z", **BAD),
                                                       dict(fy=2023, accepted="2024-02-20T21:30:00.000Z", **Z23)])}


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(xsvc, "snapshots_root", lambda: tmp_path / "snapshots")
    s = db_session
    build_world(s, tmp_path)
    ny = sessions("XNYS")
    for k, (sym, raw) in enumerate(filers().items()):
        out = fsvc.ingest_sec_company(s, SEC, raw=raw, data_dir=str(tmp_path))
        imp = import_structured_csv(s, csv_bytes(ny, walk(len(ny), 10 + k, 0.012, 50.0)), f"{sym}.csv", CsvSpec(),
                                    ticker=sym, venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                                    source="synthetic test file", isin=f"US00000000{k}1", data_dir=str(tmp_path))
        from lmf_quant.database.models import Asset

        fsvc.link_security(s, s.get(Asset, imp["listing_id"]).security_id, out["company_id"],
                           "test: issuer of the synthetic listing")
    s.flush()
    return s, tmp_path


def spec() -> ResearchSpec:
    return ResearchSpec.model_validate({"config": {
        "assets": ["QX:XNYS", "QY:XNYS", "QZ:XNYS", "TSTB3:BVMF", "TCL.C"], "strategy": "FUNDAMENTAL_FILTER",
        "parameters": {"metric": "roic", "threshold": 0.15, "rebalance": "monthly"},
        "start_date": "2023-03-01", "end_date": "2024-06-28", "initial_capital": 1_000_000, "commission": 0.0005,
        "slippage": 0.0005, "currency": "BRL", "risk_free": "CDI", "fractional_shares": True, "execution": "next_close",
        "continuous_futures": {"TCL.C": SPEC_CF}}, "study": {"type": "backtest"}})


def run(s, e):
    xsvc.submit(s, e)
    xsvc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "succeeded", e.error
    return e


def held(s, e) -> pd.DataFrame:
    from lmf_quant.database.models import BacktestPosition

    rows = s.query(BacktestPosition).filter(BacktestPosition.backtest_id == e.backtest_id).all()
    df = pd.DataFrame([(r.ts, r.symbol, r.quantity) for r in rows], columns=["ts", "symbol", "qty"])
    return df.pivot_table(index="ts", columns="symbol", values="qty", aggfunc="sum").fillna(0.0)


def on(df, day):
    return df.loc[pd.Timestamp(day, tz="UTC")]


def test_quality_factor_selects_only_roic_above_15_percent_point_in_time(world):
    s, tmp = world
    orig = run(s, xsvc.create(s, spec(), "quality factor"))
    q = held(s, orig)
    assert (q["QX:XNYS"].loc[pd.Timestamp("2023-03-03", tz="UTC"):] > 0).all()       # 30%: always held
    assert "QY:XNYS" not in q or (q["QY:XNYS"] == 0).all()                             # 5%: never
    assert on(q, "2024-02-29")["QZ:XNYS"] == 0 and on(q, "2024-03-01")["QZ:XNYS"] == 0
    assert on(q, "2024-03-04")["QZ:XNYS"] > 0                                           # after the 10-K is usable
    for sym in ("TSTB3:BVMF", "TCL.C"):
        assert sym not in q or (q[sym] == 0).all()

    bt = s.get(Backtest, orig.backtest_id)
    photo = {(v["symbol"], v["as_of"]): v for v in bt.data_snapshot["fundamentals"]["values"]}
    assert photo[("QZ:XNYS", "2024-02-01")]["value"] == pytest.approx(40 / 800)        # FY2022 still the latest
    assert photo[("QZ:XNYS", "2024-03-01")]["value"] == pytest.approx(200 / 800)
    assert photo[("QZ:XNYS", "2024-03-01")]["sources"] == ["SEC:0000000103-24-000010"]
    assert photo[("TSTB3:BVMF", "2024-03-01")]["status"] == "unavailable"
    assert photo[("TCL.C", "2024-03-01")]["status"] == "unavailable"
    assert bt.data_snapshot["futures"]["TCL.C"]["rolls"]                                # the future still rolls

    # block 18: ONE dataset snapshot holds prices, futures rolls, issuers, facts and the values used
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    kinds = {i.get("kind") for i in snap.manifest["items"]}
    assert {"bars", "future_chain", "continuous_future_methodology", "company", "fundamental_facts",
            "fundamentals_used", "series", "listing_context"} <= kinds
    m = snap.methodology
    assert m["continuous_futures"] and m["fundamentals_used"] and m["listings"]

    # after the snapshot: QY's amended FY2022 10-K/A (ROIC 40%, accepted 2023-06-01) is ingested
    rep = fsvc.ingest_sec_company(s, SEC, raw=filers(y_amended=True)["QY"], data_dir=str(tmp))
    assert rep["filings_new"] == 1

    r = s.get(Experiment, xsvc.reproduce(s, orig.id, "snapshot").id)
    xsvc.run(s, r.id, workers=1)
    s.refresh(r)
    assert r.status == "succeeded", r.error
    assert r.reproduction["exact"] and r.results == orig.results                       # amendment ignored
    assert s.get(Backtest, r.backtest_id).data_snapshot["fundamentals"] == bt.data_snapshot["fundamentals"]

    live = s.get(Experiment, xsvc.reproduce(s, orig.id, "live").id)
    xsvc.run(s, live.id, workers=1)
    s.refresh(live)
    assert not live.reproduction["exact"] and not live.reproduction["dataset_identical"]
    ql = held(s, live)
    # accepted 2023-06-01 10:00 ET, a session: usable on the June rebalance bar itself, filled the next bar
    assert on(ql, "2023-06-01")["QY:XNYS"] == 0 and on(ql, "2023-06-02")["QY:XNYS"] > 0


def test_a_strategy_without_fundamentals_gets_none(world):
    """Strategies that do not declare ``uses_fundamentals`` see no fundamentals (and nothing extra is recorded)."""
    s, _ = world
    sp = spec().model_dump(mode="json")
    sp["config"]["strategy"], sp["config"]["parameters"] = "BUY_AND_HOLD", {}
    e = run(s, xsvc.create(s, ResearchSpec.model_validate(sp), "b&h"))
    assert "fundamentals" not in s.get(Backtest, e.backtest_id).data_snapshot
    kinds = {i.get("kind") for i in s.get(DatasetSnapshot, e.dataset_snapshot_id).manifest["items"]}
    assert "fundamental_facts" not in kinds and "fundamentals_used" not in kinds


def test_fundamental_filter_refuses_to_run_without_fundamentals():
    from lmf_quant.strategies.base import MarketData
    from lmf_quant.strategies.registry import build_strategy

    idx = pd.bdate_range("2024-01-01", periods=5, tz="UTC")
    md = MarketData({"A": pd.DataFrame({"close": 1.0}, index=idx)})
    with pytest.raises(Exception, match="needs point-in-time fundamentals"):
        build_strategy("FUNDAMENTAL_FILTER", {}).generate_signals(md)
