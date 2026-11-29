"""Events-only sources (decision of the user 2026-10-24 B; data/events_only.py): Yahoo .SA EVENTS for a listing priced
only by COTAHIST, never its bars.

* registration needs the equivalence (Yahoo close = raw COTAHIST close after the last split); a different instrument is
  not registered; nothing is stored in ``source_bars``; the events reach the ledger (provider yahoo, embedded_bars);
* the role is invisible: the data service's source list, the identity lineage, the provider-symbol resolution and the
  API asset sources leave it out;
* no number changes (a run of the listing before / after: identical timeseries and ``dataset_hash``); the
  reconciliation reads it and the raw run's warning cites the values. Every ticker, ISIN and amount is SYNTHETIC."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import select, text

from lmf_quant.core.enums import AssetClass, Frequency, InstrumentType
from lmf_quant.data import br_event_reconciliation as br
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data import events_only as eo
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import AssetSource, CorporateAction, CorporateActionReconciliation
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins
from tests.integration.test_br_reconciliation_db import ADJ, DAYS, JCP, RAWB, SPLIT, _archive, _cut

pytestmark = pytest.mark.integration
CRLF = chr(13) + chr(10)
SRC = "test fixture (synthetic)"


class FakeYahoo(DataProvider):
    code, name = "yahoo", "Fake Yahoo .SA"

    def __init__(self, frame=ADJ):
        self.frame, self.calls = frame, 0

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        return AssetInfo(s, "Synthetic Co", "BRL", "BVMF", "America/Sao_Paulo", AssetClass.EQUITY, None)

    def fetch_bars(self, s, f, start, end):
        self.calls += 1
        return _cut(self.frame, start, end)


class FakeCotahistBars(FakeYahoo):
    code, name = "b3_cotahist", "Fake COTAHIST bars"

    def fetch_bars(self, s, f, start, end):
        return _cut(RAWB, start, end)


@pytest.fixture
def cotonly(db_session, tmp_path):
    s = db_session
    prov = {c: ProviderRow(code=c, name=c) for c in ("yahoo", "b3_cotahist")}
    s.add_all(prov.values())
    s.flush()
    a = ins.create_listing(s, ticker="SYNT3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, listed_at=date(2010, 1, 4), provider_id=prov["b3_cotahist"].id,
                           provider_symbol="SYNT3")
    s.add(AssetSource(asset_id=a.id, provider_id=prov["b3_cotahist"].id, provider_symbol="SYNT3", role="primary",
                      price_basis="raw_unadjusted", alias=None, metadata_={}))
    s.flush()
    ca.ingest(s, a, ca.CorporateActionBatch(
        provider="b3_cotahist", provider_symbol="SYNT3", origin="marker", window=(date(2024, 1, 1), date(2024, 12, 31)),
        records=ca.marker_records([{"ex_date": JCP.date(), "code": "EJ", "especi": "ON EJ NM"},
                                   {"ex_date": SPLIT.date(), "code": "EB", "especi": "ON EB NM"}], "SYNT3")))
    s.flush()
    return s, a, prov, _archive(tmp_path / "held")


def test_equivalence_rule():
    raw = pd.DataFrame({"date": [d.tz_convert(None) for d in DAYS], "close": RAWB["close"].to_numpy()})
    assert eo.equivalence(ADJ, raw)["ok"]
    other = ADJ.copy()
    other["close"] = other["close"] * 1.05
    e = eo.equivalence(other, raw)
    assert not e["ok"] and e["median_rel_diff"] == pytest.approx(0.05, rel=1e-6)
    assert not eo.equivalence(ADJ.iloc[:0], raw)["ok"]


def test_events_only_source_is_invisible_and_changes_no_number(cotonly, monkeypatch):
    from lmf_quant.api.routers.assets import to_out
    from lmf_quant.backtest.config import BacktestConfig
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.data.identity import listing_identity

    s, a, prov, cot = cotonly
    data = MarketDataService(s, ProviderRegistry([FakeYahoo(), FakeCotahistBars()]), today=date(2025, 1, 2))
    base = dict(strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2), end_date=date(2024, 12, 30),
                initial_capital=10_000, commission=0.0, slippage=0.0, risk_free=0.0, currency="BRL")
    before = BacktestRunner(s, data).run(BacktestConfig(assets=["SYNT3"], **base), persist=False)
    ident0 = listing_identity(s, a.id)
    # a different instrument under the code is never registered
    bad = FakeYahoo(ADJ.assign(close=ADJ["close"] * 1.3))
    rep0 = eo.register(s, bad, cot, eo.candidates(s), log=lambda m: None)
    assert rep0["registered"] == 0 and rep0["not_equivalent"][0]["symbol"] == "SYNT3"
    y = FakeYahoo()
    rep = eo.register(s, y, cot, eo.candidates(s), log=lambda m: None)
    assert rep["registered"] == 1 and y.calls == 1 and rep["ledger"]["inserted"] == 3
    src = s.scalar(select(AssetSource).where(AssetSource.asset_id == a.id, AssetSource.provider_id == prov["yahoo"].id))
    assert src.role == eo.EVENTS_ROLE and src.alias is None and src.metadata_["events_only"]["equivalence"]["ok"]
    assert s.execute(text("SELECT count(*) FROM source_bars WHERE asset_id = :a"), {"a": a.id}).scalar() == 0
    yrows = list(s.scalars(select(CorporateAction).where(CorporateAction.asset_id == a.id,
                                                         CorporateAction.provider_id == prov["yahoo"].id)))
    assert {r.origin for r in yrows} == {"embedded_bars"} and len(yrows) == 3
    assert eo.candidates(s) == []                                         # registered: no longer a candidate
    # invisible: data service, identity lineage, provider-symbol resolution, API
    assert all(r.role != "events" for r in MarketDataService(s)._asset_sources(a))
    assert listing_identity(s, a.id)["provider_mappings"] == ident0["provider_mappings"]
    assert all(x["role"] != "events" for x in to_out(a, s).sources)
    with pytest.raises(Exception, match="SYNT3.SA"):                    # never resolves through the events row
        repo.resolve_identifier(s, "PROVIDER_SYMBOL", "SYNT3.SA", date(2024, 6, 3), provider="yahoo")
    # numbers identical; the reconciliation reads the events and the raw run cites them
    after = BacktestRunner(s, data).run(BacktestConfig(assets=["SYNT3"], **base), persist=False)
    pd.testing.assert_frame_equal(before.engine.timeseries, after.engine.timeseries)
    assert before.backtest.dataset_hash == after.backtest.dataset_hash
    br.reconcile(s, cot)
    R = CorporateActionReconciliation
    cur = {r.event_key: r for r in s.scalars(select(R).where(R.asset_id == a.id, R.superseded_at.is_(None)))}
    assert cur[f"embedded:cash_dividend:{JCP.date()}"].reconciliation_class == "confirmed"
    warned = BacktestRunner(s, data).run(BacktestConfig(assets=["SYNT3"], **base), persist=False)
    pd.testing.assert_frame_equal(before.engine.timeseries, warned.engine.timeseries)
    (w,) = [x for x in warned.warnings if x["code"] == "br_unadjusted_event_in_window"]
    assert f"{JCP.date()} 0.2 BRL jcp (confirmed)" in w["message"]


# --- audit of A+B (2026-10-24): M1 identity route, M2 / M4 ledger overlay, M3 registration guard + audited change

def _registered(cotonly):
    s, a, prov, cot = cotonly
    eo.register(s, FakeYahoo(), cot, eo.candidates(s), log=lambda m: None)
    return s, a, prov, cot


def test_identity_route_never_shows_the_events_role(cotonly):
    from contextlib import asynccontextmanager

    from fastapi.testclient import TestClient

    from lmf_quant.api import main as api_main
    from lmf_quant.database.session import get_session
    from lmf_quant.services.instruments import identity

    s, a, prov, cot = _registered(cotonly)
    assert all(p["role"] != "events" for p in identity(s, a)["provider_symbols"])

    @asynccontextmanager
    async def _no_lifespan(app):
        yield
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan
    app.dependency_overrides[get_session] = lambda: (yield s)
    with TestClient(app) as c:
        body = c.get("/assets/SYNT3/identity").json()
        assert body["listing_id"] == a.id and all(p["role"] != "events" for p in body["provider_symbols"])
        assert all(x["role"] != "events" for x in c.get("/assets").json()[0].get("sources") or [])


def test_registration_guard_and_audited_remove_or_convert(cotonly):
    from lmf_quant.api.schemas import AssetCreate
    from lmf_quant.core.errors import NotFoundError, ValidationError
    from lmf_quant.services.assets import register_asset

    s, a, prov, cot = _registered(cotonly)
    reg = ProviderRegistry([FakeYahoo(), FakeCotahistBars()])
    meta0 = dict(a.metadata_ or {})
    for body in (AssetCreate(symbol="SYNT3", provider="yahoo", provider_symbol="SYNT3.SA"),
                 AssetCreate(symbol="SYNT3", provider_symbol="SYNT3.SA")):
        with pytest.raises(ValidationError, match="events-only source"):
            register_asset(s, body, reg)
    s.refresh(a)
    assert (a.metadata_ or {}).get("merged") == meta0.get("merged")        # no misleading merge record
    with pytest.raises(ValidationError, match="reason"):
        eo.change(s, "SYNT3", "remove", " ")
    out = eo.change(s, "SYNT3", "convert", "test: becomes a price source", to_role="secondary")
    src = s.scalar(select(AssetSource).where(AssetSource.asset_id == a.id, AssetSource.provider_id == prov["yahoo"].id))
    assert src.role == "secondary" and out["source"]["role"] == "events"
    src.role = "events"                                                   # back, to test the removal
    s.flush()
    eo.change(s, "SYNT3", "remove", "test: removal")
    assert s.scalar(select(AssetSource).where(AssetSource.asset_id == a.id,
                                              AssetSource.provider_id == prov["yahoo"].id)) is None
    s.refresh(a)
    assert [h["action"] for h in a.metadata_["events_only_history"]] == ["convert", "remove"]
    assert s.scalars(select(CorporateAction).where(CorporateAction.asset_id == a.id,
                                                   CorporateAction.provider_id == prov["yahoo"].id)).first()
    with pytest.raises(NotFoundError):
        eo.change(s, "SYNT3", "remove", "again")


def test_predating_events_and_contradicted_splits_travel_with_the_ledger(cotonly):
    """M2 / M4: a Yahoo history that starts before the instrument's first COTAHIST bar (a predecessor under the code)
    and a split the raw price contradicts are flagged in the reconciliation AND in new ledger versions (flags +
    unsupported_reason, append-only); a re-download of the same events writes nothing (no flip-flop)."""
    s, a, prov, cot = cotonly
    import zipfile

    from tests.unit.test_b3_cotahist import record
    lines = ["00COTAHIST.2023BOVESPA 20230110".ljust(245),        # a held 2023 archive WITHOUT this instrument
             record("20230301", "OTHR3", especi="ON NM", isin="BROTHRACNOR3"),
             "99COTAHIST.2023BOVESPA 20230110".ljust(245)]
    with zipfile.ZipFile(cot.cache_dir / "COTAHIST_A2023.ZIP", "w") as z:
        z.writestr("COTAHIST_A2023.TXT", CRLF.join(lines) + CRLF)
    early = pd.DataFrame({c: ADJ[c].iloc[:5] for c in ADJ.columns})
    early.index = pd.bdate_range("2023-03-01", periods=5, tz="UTC", name="ts")
    early["dividends"] = [0.0, 0.3, 0.0, 0.0, 0.0]                         # before the 2024 archive starts
    hist = pd.concat([early, ADJ])
    y = FakeYahoo(hist)
    import lmf_quant.data.events_only as mod
    rep = mod.register(s, y, cot, eo.candidates(s), log=lambda m: None)
    assert rep["registered"] == 1
    br.reconcile(s, cot)
    R = CorporateActionReconciliation
    pre = s.scalar(select(R).where(R.asset_id == a.id, R.event_key == "embedded:cash_dividend:2023-03-02",
                                   R.superseded_at.is_(None)))
    assert (pre.reconciliation_class, pre.evidence) == ("not_covered", "predates_instrument")
    assert "predates_instrument" in pre.flags and pre.detail["instrument_first_bar"] == "2024-01-02"
    out = br.reflag_ledger(s)
    assert out["hash_not_reproduced"] == [] and out["by_flag"] == {"predates_instrument": 1}
    led = s.scalar(select(CorporateAction).where(CorporateAction.asset_id == a.id,
                                                 CorporateAction.event_key == "embedded:cash_dividend:2023-03-02",
                                                 CorporateAction.superseded_at.is_(None)))
    assert "predates_instrument" in {f["code"] for f in led.quality_flags}
    assert "NOT applicable" in led.unsupported_reason
    assert led.lineage["reconciliation_overlay"]["previous_version"] is not None
    # a predecessor's event is never an "unsupported event of the period" of this listing's raw run
    bars = _cut(RAWB, date(2023, 1, 2), date(2024, 12, 30))
    bars.attrs["source"] = {"provider": "b3_cotahist"}
    w = ca.run_warnings("SYNT3", ca.ledger_frame(s, a.id), bars, currency="BRL", backfill=None,
                        start=date(2023, 1, 2), end=date(2024, 12, 30))
    assert "unsupported_corporate_action" not in {x["code"] for x in w}
    # a second reflag and a re-download change nothing
    assert br.reflag_ledger(s)["revised"] == 0
    again = mod.register(s, FakeYahoo(hist), cot, eo.candidates(s) or [a], log=lambda m: None)
    assert again["ledger"]["revised"] == 0
