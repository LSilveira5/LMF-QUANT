"""Experiment registry and dataset snapshots: the reproducibility protocol.

1. run an experiment            2. its data snapshot is stored
3. change the live data         4. reproduce from the snapshot
5. identical results required   6. re-run against live data
7. the change is detected and reported (never called an exact reproduction)
"""

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select, text

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.snapshots import SnapshotData, SnapshotMarketData, frame_hash
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    DataIngestion,
    DataProvider,
    DataSeries,
    DatasetSnapshot,
    Experiment,
    SeriesObservation,
)
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc

pytestmark = pytest.mark.integration
DAYS = pd.bdate_range("2019-01-01", "2024-12-31", tz="UTC")
P = "@2020-01-02..2024-12-30"   # backtest window of spec(): suffix of its historical symbol resolutions (format 5)


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    """Two CSV-provider assets (BRL and USD), CDI and USD/BRL PTAX with full coverage (no downloads)."""
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()
    for k, (sym, ccy) in enumerate((("BRLX", "BRL"), ("USDX", "USD"))):
        a = Asset(symbol=sym, asset_class="equity", currency=ccy, exchange="BVMF" if ccy == "BRL" else "XNYS",
                  provider_id=prov.id, provider_symbol=sym)
        s.add(a)
        s.flush()
        rng = np.random.default_rng(k)
        c = 40 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(DAYS))))
        div = np.zeros(len(DAYS))
        div[[300, 800]] = c[[300, 800]] * 0.02
        repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame(
            {"open": c * 1.001, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan, "volume": 1e5,
             "dividends": div, "split_ratio": 1.0}, index=DAYS))
    now = datetime.now(UTC)
    for code, sid, unit, values in (("CDI", "12", "percent_per_business_day", np.full(len(DAYS), 0.04)),
                                    ("USDBRL_PTAX", "1", "brl_per_unit", 5 + np.linspace(0, 0.5, len(DAYS)))):
        row = DataSeries(code=code, provider_code="bcb", source_id=sid, name=code, unit=unit, frequency="D",
                         category="rates", metadata_={})
        s.add(row)
        s.flush()
        s.add_all([SeriesObservation(series_id=row.id, date=d.date(), value=float(v), retrieved_at=now)
                   for d, v in zip(DAYS, values, strict=True)])
        s.add(DataIngestion(data_series_id=row.id, provider_code="bcb", source_id=sid, frequency="D",
                            requested_start=date(1990, 1, 1), requested_end=date(2030, 12, 31), rows=len(DAYS),
                            status="success", finished_at=now))
    s.flush()
    return s


def spec(**study) -> ResearchSpec:
    return ResearchSpec.model_validate({"config": {
        "assets": ["BRLX", "USDX"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 60},
        "start_date": "2020-01-02", "end_date": "2024-12-30", "initial_capital": 100000, "commission": 0.0005,
        "slippage": 0.0005, "currency": "BRL", "risk_free": "CDI", "fractional_shares": True},
        "study": study or {"type": "backtest"}})


def run(s, e):
    svc.submit(s, e)
    svc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "succeeded", e.error
    return e


def test_reproducibility_protocol(world):
    s = world
    # 1-2. run; the snapshot holds bars, corporate actions, risk-free, FX and reference data
    orig = run(s, svc.create(s, spec(), "original"))
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    keys = {i["key"] for i in snap.manifest["items"]}
    assert {"obs:CDI", "obs:USDBRL_PTAX", "series:CDI", "series:USDBRL_PTAX",
            "asset:BRLX" + P, "asset:USDX" + P} <= keys
    bars = [i for i in snap.manifest["items"] if i["key"].startswith("bars:")]
    assert len(bars) == 2 and all(b["rows"] == len(DAYS) and "dividends" in b["columns"] for b in bars)
    cdi = next(i for i in snap.manifest["items"] if i["key"] == "obs:CDI")
    assert cdi["unit"] == "percent_per_business_day" and cdi["provider"] == "bcb" and cdi["lineage"]
    assert snap.manifest["versions"]["engine"] and orig.results["backtest"]["dataset_hash"]

    # 3. the live data changes (a provider revised prices and a rate)
    brl = s.scalar(select(Asset.id).where(Asset.symbol == "BRLX"))
    s.execute(text("UPDATE price_bars SET close = close * 1.03, open = open * 1.03 "
                   "WHERE asset_id = :a AND ts > '2023-01-01'"), {"a": brl})
    s.execute(text("UPDATE series_observations SET value = 0.05 WHERE date > '2023-06-01' AND series_id = "
                   "(SELECT id FROM data_series WHERE code = 'CDI')"))
    s.flush()

    # 4-5. reproduce from the snapshot: identical
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    v = rep.reproduction
    assert v["exact"] and v["dataset_identical"] and v["results_identical"], v
    assert rep.results == orig.results and rep.dataset_snapshot_id == orig.dataset_snapshot_id

    # 6-7. re-run on live data: the dataset changed, and it is said so
    live = s.get(Experiment, svc.reproduce(s, orig.id, "live").id)
    svc.run(s, live.id, workers=1)
    s.refresh(live)
    v = live.reproduction
    assert not v["exact"] and not v["dataset_identical"] and not v["results_identical"]
    changed = {d["key"] for d in v["dataset_changes"]}
    assert f"bars:{brl}:1d" in changed and "obs:CDI" in changed and "obs:USDBRL_PTAX" not in changed
    assert "NOT a reproduction" in v["summary"]


def test_identical_data_shares_one_snapshot_and_compare_has_no_ranking(world):
    s = world
    a = run(s, svc.create(s, spec(), "A"))
    b_spec = spec()
    b_spec.config.parameters = {"fast_period": 20, "slow_period": 100}
    b = run(s, svc.create(s, ResearchSpec.model_validate(b_spec.model_dump()), "B"))
    assert a.dataset_snapshot_id == b.dataset_snapshot_id
    assert s.scalar(select(func.count()).select_from(DatasetSnapshot)) == 1
    cmp = svc.compare(s, [a.id, b.id])
    assert cmp["dataset"]["identical"] and not cmp["same_spec"]
    params = {r["key"]: r for r in cmp["configuration"] if r["key"].startswith("config.parameters")}
    fast = params["config.parameters.fast_period"]
    assert fast["values"] == [10, 20] and fast["differs"]
    assert not next(r for r in cmp["configuration"] if r["key"] == "config.commission")["differs"]
    assert any(r["key"] == "strategy.sharpe" for r in cmp["metrics"])
    text_ = str({k: v for k, v in cmp.items() if k != "note"}).lower()
    assert "rank" not in text_.replace("rank_correlation", "") and "score" not in text_ and "best" not in text_


def test_sensitivity_and_monte_carlo_reproduce_exactly(world):
    s = world
    sens = run(s, svc.create(s, spec(type="sensitivity", grid={"fast_period": [5, 10], "slow_period": [40, 80]}), "S"))
    assert sens.research_run_id and sens.resolved["prior_trials"] == 0
    assert "overfitting" in sens.results["sensitivity"]["diagnostics"]
    mc = run(s, svc.create(s, spec(type="monte_carlo", n_sims=200), "MC"))
    assert isinstance(mc.resolved["mc_seed"], int)                     # drawn and recorded
    for e in (sens, mc):
        rep = s.get(Experiment, svc.reproduce(s, e.id, "snapshot").id)
        svc.run(s, rep.id, workers=1)
        s.refresh(rep)
        assert rep.reproduction["exact"], rep.reproduction["result_differences"][:3]
    # a later study raised the cumulative trial count; the reproduction still used the original one
    assert rep.resolved == mc.resolved


def test_tampered_or_incomplete_snapshot_is_an_error_not_a_reproduction(world, tmp_path):
    s = world
    orig = run(s, svc.create(s, spec(), "orig"))
    snap = SnapshotData(tmp_path, orig.dataset_snapshot_id)
    item = next(i for i in snap.manifest["items"] if i["key"].startswith("bars:"))
    df = pd.read_parquet(snap.path / item["file"])
    df.iloc[5, df.columns.get_loc("close")] *= 1.0001
    df.to_parquet(snap.path / item["file"])
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    with pytest.raises(Exception, match="does not match its hash"):
        svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "failed" and rep.reproduction is None
    # a key the original run never read is not served from live data
    clean = SnapshotData(tmp_path, orig.dataset_snapshot_id)
    with pytest.raises(DataUnavailableError, match="not used by the original run"):
        SnapshotMarketData(clean).resolve_asset("PETR4")
    assert frame_hash(df) != item["hash"]


def test_spec_hash_is_deterministic_and_universe_is_the_asset_list():
    a, b = spec(), spec()
    b.config.name = "another label"
    assert a.spec_hash() == b.spec_hash()
    c = ResearchSpec.model_validate({**a.model_dump(mode="json"), "study": {"type": "sensitivity",
                                                                           "grid": {"fast_period": [5]}}})
    assert c.spec_hash() != a.spec_hash()
    assert a.universe.symbols == ["BRLX", "USDX"]
    with pytest.raises(ValueError, match="universe"):
        ResearchSpec.model_validate({**a.model_dump(mode="json"), "universe": {"type": "static", "symbols": ["X"]}})


def test_optimized_portfolio_reproduces_exactly_from_the_snapshot(world):
    s = world
    sp = spec()
    sp.config.strategy, sp.config.parameters = "BUY_AND_HOLD", {}
    sp = ResearchSpec.model_validate({**sp.model_dump(mode="json"), "config": {
        **sp.config.model_dump(mode="json"),
        "portfolio": {"method": "max_sharpe", "rebalance": "M", "lookback": 126,
                      "covariance": {"method": "ledoit_wolf"}, "constraints": {"max_weight": 0.8}}}})
    orig = run(s, svc.create(s, sp, "max sharpe"))
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.reproduction["exact"], rep.reproduction["result_differences"][:3]


def test_universe_data_is_frozen_in_the_snapshot(world):
    from lmf_quant.services.universes import import_attributes, import_membership

    s = world
    import_membership(s, "MYSET", b"symbol,start_date,end_date\nBRLX,2019-01-01,2022-06-30\nUSDX,2022-07-01,\n", "test")
    import_attributes(s, b"symbol,attribute,valid_from,value,available_at,availability_evidence\n"
                         b"BRLX,sector,2019-01-01,A,2019-01-01,test\nUSDX,sector,2019-01-01,A,2019-01-01,test\n", "test")
    sp = spec()
    sp = ResearchSpec.model_validate({**sp.model_dump(mode="json"), "config": {
        **sp.config.model_dump(mode="json"), "strategy": "BUY_AND_HOLD", "parameters": {},
        "portfolio": {"method": "equal_weight", "rebalance": "M"},
        "universe": {"type": "membership", "membership_set": "MYSET", "rebalance": "M",
                     "filters": [{"criterion": "sector", "op": "in", "value": ["A"]}]}}})
    orig = run(s, svc.create(s, sp, "membership universe"))
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    keys = {i["key"] for i in snap.manifest["items"]}
    assert "membership:MYSET" in keys and any(k.startswith("attribute_versions:") for k in keys)   # rules_v10: the ledger
    # the live composition changes; the snapshot reproduction does not see it
    import_membership(s, "MYSET", b"symbol,start_date,end_date\nBRLX,2019-01-01,\n", "revised")
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.reproduction["exact"], rep.reproduction["result_differences"][:3]
    live = s.get(Experiment, svc.reproduce(s, orig.id, "live").id)
    svc.run(s, live.id, workers=1)
    s.refresh(live)
    assert "membership:MYSET" in {d["key"] for d in live.reproduction["dataset_changes"]}


def _as_format_3(s, exp, root):
    """Rewrite an experiment's snapshot as a format-3 one (no identity / resolution items) under a NEW id,
    as written before B3.2; the original snapshot is left untouched."""
    import hashlib
    import json
    import shutil

    from lmf_quant.data.snapshots import _canonical, snapshot_dir

    src = s.get(DatasetSnapshot, exp.dataset_snapshot_id)
    m = json.loads(json.dumps(src.manifest))
    m["items"] = [i for i in m["items"] if not i["key"].startswith(("identity:", "resolution:"))]
    for i in m["items"]:          # before B3.2.1 the symbol resolution was keyed by the symbol only
        if i["key"].startswith("asset:") and "@" in i["key"]:
            i["key"] = i["key"].rsplit("@", 1)[0]
            i.pop("period", None)
    m.pop("identity", None)
    m.pop("corporate_actions", None)
    m["format"] = 3
    m["snapshot_id"] = sid = hashlib.sha256(_canonical([(i["key"], i["hash"]) for i in m["items"]])).hexdigest()
    shutil.copytree(snapshot_dir(root, src.id), snapshot_dir(root, sid))
    (snapshot_dir(root, sid) / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    s.add(DatasetSnapshot(id=sid, storage_path=str(snapshot_dir(root, sid)), items=len(m["items"]), bytes=0,
                          manifest=m, methodology=m.get("methodology")))
    exp.dataset_snapshot_id = sid
    s.flush()
    return sid


def test_live_rerun_of_a_format_3_original_is_not_a_change_only_because_identity_is_now_recorded(world, tmp_path):
    s = world
    orig = run(s, svc.create(s, spec(), "pre-B3.2"))
    old_sid = _as_format_3(s, orig, tmp_path)
    assert SnapshotData(tmp_path, old_sid).identity is None

    # same prices: the only difference is identity:* / resolution:* added -> equivalent dataset, results compared
    live = s.get(Experiment, svc.reproduce(s, orig.id, "live").id)
    svc.run(s, live.id, workers=1)
    s.refresh(live)
    v = live.reproduction
    assert live.dataset_snapshot_id != old_sid and not v["dataset_identical"] and v["dataset_equivalent"]
    assert "identity not recorded in the original (format 3)" in v["dataset_note"]
    assert v["results_identical"] and not v["exact"] and "NOT a reproduction" not in v["summary"]
    # identity:* / resolution:* added, and asset:<SYM> re-keyed to asset:<SYM>@<period> with the same content
    assert v["dataset_changes"] and all((c["change"] == "added" and c["key"].startswith(("identity:", "resolution:")))
                                        or c["key"].startswith("asset:") for c in v["dataset_changes"])
    rekeyed = {c["key"]: c for c in v["dataset_changes"] if c["key"].startswith("asset:")}
    assert set(rekeyed) == {"asset:BRLX", "asset:BRLX" + P, "asset:USDX", "asset:USDX" + P}
    assert rekeyed["asset:BRLX"]["change"] == "removed" and rekeyed["asset:BRLX" + P]["change"] == "added"
    assert rekeyed["asset:BRLX"]["a"]["hash"] == rekeyed["asset:BRLX" + P]["b"]["hash"]
    assert s.get(DatasetSnapshot, old_sid).manifest["format"] == 3          # the old snapshot is not touched

    # a price change on top: a real difference again
    brl = s.scalar(select(Asset.id).where(Asset.symbol == "BRLX"))
    s.execute(text("UPDATE price_bars SET close = close * 1.03 WHERE asset_id = :a AND ts > '2023-01-01'"), {"a": brl})
    s.flush()
    changed = s.get(Experiment, svc.reproduce(s, orig.id, "live").id)
    svc.run(s, changed.id, workers=1)
    s.refresh(changed)
    v = changed.reproduction
    assert not v["dataset_equivalent"] and not v["exact"] and "NOT a reproduction" in v["summary"]
    assert f"bars:{brl}:1d" in {c["key"] for c in v["dataset_changes"]}

    # an original of format 4 never gets the exemption, even for identity-only differences
    assert svc.identity_only_addition(s, live.dataset_snapshot_id, v["dataset_changes"]) is None
    assert svc.identity_only_addition(s, live.dataset_snapshot_id,
                                      [{"key": "identity:1", "change": "added"}]) is None
    assert svc.identity_only_addition(s, old_sid, [{"key": "identity:1", "change": "changed"}]) is None
    assert svc.identity_only_addition(s, old_sid, [{"key": "identity:1", "change": "removed"}]) is None
    assert svc.identity_only_addition(s, old_sid, [{"key": "identity:1", "change": "added"}]) == 3


def test_a_rewritten_manifest_format_or_content_is_refused_in_every_format(world, tmp_path):
    """M3: the snapshot id is the hash of the (key, hash) items since format 1, so it is checked for every format;
    and the file must declare the format registered for the snapshot in ``dataset_snapshots``."""
    import hashlib
    import json

    from lmf_quant.data.snapshots import SnapshotError, _canonical, snapshot_dir

    s = world
    orig = run(s, svc.create(s, spec(), "orig"))
    mf = snapshot_dir(tmp_path, orig.dataset_snapshot_id) / "manifest.json"
    pristine = mf.read_text(encoding="utf-8")

    # 1. downgraded to format 3 (skipping the format-4 checks) AND asset:BRLX edited with a consistent item hash
    m = json.loads(pristine)
    m["format"] = 3
    item = next(i for i in m["items"] if i["key"] == "asset:BRLX" + P)
    item["value"]["asset"]["currency"] = "USD"
    item["hash"] = hashlib.sha256(_canonical(item["value"])).hexdigest()
    mf.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(SnapshotError, match="do not hash to the snapshot id"):
        SnapshotData(tmp_path, orig.dataset_snapshot_id)

    # 2. only the declared format rewritten: loadable, but refused against the registered format
    m = json.loads(pristine)
    m["format"] = 3
    mf.write_text(json.dumps(m), encoding="utf-8")
    assert SnapshotData(tmp_path, orig.dataset_snapshot_id).format == 3
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    with pytest.raises(SnapshotError, match="declares format 3 but format 6 was registered"):
        svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "failed"

    # 3. the pristine manifest replays exactly
    mf.write_text(pristine, encoding="utf-8")
    ok = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, ok.id, workers=1)
    s.refresh(ok)
    assert ok.reproduction["exact"]
