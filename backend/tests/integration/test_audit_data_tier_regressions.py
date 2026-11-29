"""Regression tests of the 2026-10-11 audit of the exploratory-source policy (H1-H3, M1-M4, LOW items).

Each test inverts an attack that reproduced a defect: the derived tier of an older snapshot with a Yahoo ASSET
benchmark (H1), the tier of sensitivity / factor study / paper trading (H2), the automatic registration that promoted
a new source over an existing listing's primary (H3), risk factors and references outside tier/warnings (M1/M2),
legacy raw Yahoo exchange codes duplicating listings (M3) and the crypto fallback when Binance is unreachable (M4).

All tickers and prices are SYNTHETIC test fixtures (no market data); "yahoo" / "b3_cotahist" / "binance_public" are
only labels on synthetic providers, so the licence policy of each code is exercised."""

from datetime import UTC, date, datetime

import pytest
from sqlalchemy import func, select

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import NotFoundError, ProviderError, ValidationError
from lmf_quant.data.data_tier import data_tier_of_backtest, reference_resolver
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetSource, PaperEvent, PriceBar
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import register_asset
from tests.integration.test_exploratory_data_tier import YAHOO_CODES, cfg, runner  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration


def codes(out) -> set[str]:
    return {w["code"] for w in out.warnings}


# --- H1: derived tier of an older snapshot ---------------------------------------------------------------------------

OLD_SNAPSHOT = {"assets": [{"symbol": "PETR4", "provider": "b3_cotahist", "complemented": [], "crosscheck": []}],
                "benchmark": {"type": "asset", "symbol": "IBOV", "provider_symbol": "^BVSP", "currency": "BRL",
                              "fx": None}}     # no "provider": recorded before 2026-10-09


def test_old_snapshot_with_unresolvable_asset_benchmark_is_exploratory():
    t = data_tier_of_backtest({"universe": None}, OLD_SNAPSHOT)
    assert t["tier"] == "exploratory" and t["derived"] is True
    assert [r["code"] for r in t["reasons"]] == ["provider_unknown"]
    assert t["exploratory_symbols"] == ["benchmark:IBOV"] and t["exploratory_providers"] == []


def test_old_snapshot_with_yahoo_benchmark_resolved_is_exploratory():
    t = data_tier_of_backtest({}, OLD_SNAPSHOT, lambda code: {"type": "asset", "provider": "yahoo"}
                              if code == "IBOV" else None)
    assert t["tier"] == "exploratory" and t["exploratory_providers"] == ["yahoo"]
    assert "benchmark:IBOV" in t["exploratory_symbols"] and t["providers"] == ["b3_cotahist", "yahoo"]


def test_derived_tier_resolves_the_benchmark_from_the_database(runner):  # noqa: F811
    """IBOV-yahoo case: a licensed-asset run (LC1) with a Yahoo-priced asset benchmark (YH1), its snapshot stripped
    of everything recorded since 2026-10-09: the resolver finds the provider in the database."""
    out = runner.run(cfg(["LC1"], benchmark="YH1"), persist=False)
    snap = {k: v for k, v in out.backtest.data_snapshot.items() if k != "data_tier"}
    snap["benchmark"] = {k: v for k, v in snap["benchmark"].items() if k != "provider"}
    period = (date(2021, 1, 4), date(2022, 6, 30))
    t = data_tier_of_backtest(out.backtest.config, snap, reference_resolver(runner.session, None, period))
    assert t["tier"] == "exploratory" and t["exploratory_providers"] == ["yahoo"] and t["derived"] is True
    assert t["exploratory_symbols"] == ["benchmark:YH1"]


def test_recorded_tier_gains_unreviewed_providers_on_read():
    # bcb (not_reviewed) replaces alpaca here: Alpaca's terms were read 2026-10-15 (accepted_risk_internal)
    recorded = {"version": 1, "tier": "standard", "providers": ["bcb", "b3_cotahist"], "reasons": []}
    t = data_tier_of_backtest({}, {"assets": [], "data_tier": recorded})
    assert t["unreviewed_providers"] == [{"provider": "bcb", "status": "not_reviewed"}]


# --- M1 / M2: risk factors and asset references in tier AND warnings -------------------------------------------------

def test_yahoo_risk_factor_counts_in_tier_and_warnings(runner):  # noqa: F811
    out = runner.run(cfg(["LC1"], risk={"factors": ["YH1"]}), persist=False)
    t = out.backtest.data_snapshot["data_tier"]
    assert t["tier"] == "exploratory" and "factor:YH1" in t["exploratory_symbols"]
    assert out.backtest.data_snapshot["risk_factors"]["YH1"]["provider"] == "yahoo"
    lic = [w for w in out.warnings if w["code"] == "license"]
    assert len(lic) == 1 and "factor:YH1" in lic[0]["message"]
    assert {"yahoo_survivorship_unverified", "yahoo_identity_not_pit"} <= codes(out)


def test_yahoo_benchmark_tier_and_license_warning_agree(runner):  # noqa: F811
    out = runner.run(cfg(["LC1"], benchmark="YH1"), persist=False)
    t = out.backtest.data_snapshot["data_tier"]
    assert t["tier"] == "exploratory"
    lic = [w for w in out.warnings if w["code"] == "license"]
    assert len(lic) == 1 and "benchmark:YH1" in lic[0]["message"]


def test_licensed_benchmark_and_factor_stay_standard_without_warnings(runner):  # noqa: F811
    out = runner.run(cfg(["LC1"], benchmark="LC2", risk={"factors": ["LC3"]}), persist=False)
    t = out.backtest.data_snapshot["data_tier"]
    assert t["tier"] == "standard" and t["reasons"] == [] and not (codes(out) & YAHOO_CODES)


# --- H2: sensitivity, factor study, paper trading --------------------------------------------------------------------

def test_sensitivity_carries_the_tier_and_the_cells_data_warnings(runner, db_session):  # noqa: F811
    from lmf_quant.research.sensitivity import run_sensitivity

    base = cfg(["YH1"], strategy="SMA_CROSSOVER", parameters={"fast_period": 5, "slow_period": 20})
    res = run_sensitivity(db_session, base, {"fast_period": [3, 5]}, data=runner.data)
    d = res.to_dict()
    assert d["data_tier"]["tier"] == "exploratory" and d["data_tier"]["exploratory_providers"] == ["yahoo"]
    lic = [w for w in d["warnings"] if w["code"] == "license"]
    assert len(lic) == 1                                   # one per study, not one per cell
    std = run_sensitivity(db_session, cfg(["LC1"], strategy="SMA_CROSSOVER",
                                          parameters={"fast_period": 5, "slow_period": 20}),
                          {"fast_period": [3, 5]}, data=runner.data).to_dict()
    assert std["data_tier"]["tier"] == "standard" and not ({w["code"] for w in std["warnings"]} & YAHOO_CODES)


def test_factor_study_carries_the_tier(runner):  # noqa: F811
    from lmf_quant.research.factor_study import FactorStudy, run_factor_study

    study = FactorStudy(score={"factors": [{"name": "momentum", "window": 63, "skip": 5}]}, quantiles=2,
                        rebalance="M")
    res = run_factor_study(runner, cfg(["YH1", "YH2", "LC1", "LC2"]), study)
    assert res["data_tier"]["tier"] == "exploratory"
    assert set(res["data_tier"]["exploratory_symbols"]) == {"YH1", "YH2"}


def test_paper_account_exposes_the_tier_and_logs_it_additively(runner):  # noqa: F811
    from lmf_quant.services import paper

    s = runner.session
    acct = paper.create_account(s, "tier", cfg(["YH1"], price_adjustment="cash_income"))
    derived = paper.account_data_tier(s, acct)
    assert derived["tier"] == "exploratory" and derived["derived"] is True
    out = paper.advance(s, acct.id, date(2021, 6, 30), runner.data)
    assert out["data_tier"]["tier"] == "exploratory" and out["data_tier"]["derived"] is False
    assert paper.account_data_tier(s, acct)["derived"] is False
    paper.advance(s, acct.id, date(2021, 9, 30), runner.data)          # same tier: no second event
    n = s.scalar(select(func.count()).select_from(PaperEvent).where(PaperEvent.account_id == acct.id,
                                                                    PaperEvent.type == "data_tier"))
    assert n == 1


# --- H3 / M3 / M4: registration --------------------------------------------------------------------------------------

class RegYahoo(DataProvider):
    code, name = "yahoo", "Yahoo (synthetic)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, *a):
        raise AssertionError("not used")

    def fetch_asset_info(self, s):
        return {"ZZZZ3.SA": AssetInfo("ZZZZ3.SA", "Synthetic BR", "BRL", "BVMF", None, AssetClass.EQUITY, None),
                "7203.T": AssetInfo("7203.T", "Synthetic JP", "JPY", "XTKS", "Asia/Tokyo", AssetClass.EQUITY, None),
                "BTC-USD": AssetInfo("BTC-USD", "Synthetic coin", "USD", "CCC", "UTC", AssetClass.CRYPTO, None)}.get(s)


class DownBinance(DataProvider):
    code, name = "binance_public", "Binance (synthetic, unreachable)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None})

    def fetch_bars(self, *a):
        raise AssertionError("not used")

    def fetch_asset_info(self, s):
        raise ProviderError("Binance exchangeInfo returned HTTP 451")


@pytest.fixture
def reg(db_session):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("yahoo", "binance_public", "b3_cotahist")}
    s.add_all(rows.values())
    s.flush()
    return s, rows, ProviderRegistry([RegYahoo(), DownBinance()])


def _cotahist_listing(s, rows):
    a = Asset(symbol="ZZZZ3", asset_class="equity", currency="BRL", exchange="BVMF", timezone="America/Sao_Paulo",
              provider_id=rows["b3_cotahist"].id, provider_symbol="ZZZZ3", metadata_={"price_basis": "raw_unadjusted"})
    s.add(a)
    s.flush()
    s.add(AssetSource(asset_id=a.id, provider_id=rows["b3_cotahist"].id, provider_symbol="ZZZZ3", role="primary",
                      price_basis="raw_unadjusted", alias=None, metadata_={}))
    for d in (4, 5, 6):
        s.add(PriceBar(asset_id=a.id, frequency="1d", ts=datetime(2024, 3, d, tzinfo=UTC), close=10.0 + d,
                       provider_id=rows["b3_cotahist"].id))
    s.flush()
    return a


def _bars(s, a):
    return [(b.ts, b.close) for b in s.scalars(select(PriceBar).where(PriceBar.asset_id == a.id)
                                               .order_by(PriceBar.ts))]


def test_omitted_provider_never_switches_the_primary_of_an_existing_listing(reg):
    s, rows, r = reg
    a = _cotahist_listing(s, rows)
    before = _bars(s, a)
    out, merged = register_asset(s, AssetCreate(symbol="ZZZZ3"), r)
    s.refresh(a)
    assert merged and out.id == a.id
    assert a.provider_id == rows["b3_cotahist"].id and a.metadata_.get("price_basis") == "raw_unadjusted"
    assert _bars(s, a) == before                                           # bars intact
    roles = {src.provider.code: src.role for src in repo.asset_sources(s, a)}
    assert roles == {"b3_cotahist": "primary", "yahoo": "secondary"}
    entry = a.metadata_["merged"][-1]
    assert entry["role"] == "secondary" and entry["provider_choice"]["how"].startswith("auto")
    assert "SECONDARY" in entry["provider_choice"]["note"]
    # again in automatic mode: nothing changes, said in the record (no error)
    again, merged2 = register_asset(s, AssetCreate(symbol="ZZZZ3"), r)
    s.refresh(a)
    assert merged2 and again.id == a.id and a.provider_id == rows["b3_cotahist"].id
    assert a.metadata_["merged"][-1]["role"] == "unchanged"


def test_explicit_provider_still_promotes_over_a_raw_primary(reg):
    s, rows, r = reg
    a = _cotahist_listing(s, rows)
    register_asset(s, AssetCreate(symbol="ZZZZ3", provider="yahoo"), r)
    s.refresh(a)
    assert a.provider_id == rows["yahoo"].id and a.metadata_["merged"][-1]["role"] == "primary"
    assert _bars(s, a) == []                         # moved to source_bars (kept as the secondary's bars)


def test_legacy_raw_yahoo_exchange_code_joins_instead_of_duplicating(reg):
    s, rows, r = reg
    old = Asset(symbol="7203.T", asset_class="equity", currency="JPY", exchange="JPX", timezone="Asia/Tokyo",
                provider_id=rows["yahoo"].id, provider_symbol="7203.T", metadata_={})
    s.add(old)
    s.flush()
    with pytest.raises(ValidationError, match="already registered"):
        register_asset(s, AssetCreate(symbol="7203.T", provider="yahoo"), r)
    same, merged = register_asset(s, AssetCreate(symbol="7203.T"), r)           # automatic: returns the listing
    assert merged and same.id == old.id
    assert s.scalar(select(func.count()).select_from(Asset).where(Asset.symbol == "7203.T")) == 1
    assert repo.resolve_symbol(s, "7203.T", period=(date(2024, 1, 1), date(2024, 6, 1)))[0].id == old.id


def test_crypto_falls_back_to_yahoo_when_binance_is_unreachable_in_automatic_mode(reg):
    s, rows, r = reg
    a, merged = register_asset(s, AssetCreate(symbol="BTC-USD", asset_class=AssetClass.CRYPTO), r)
    choice = a.metadata_["provider_choice"]
    assert not merged and a.provider.code == "yahoo"
    assert "binance_public unavailable" in choice["how"] and "HTTP 451" in choice["note"]
    with pytest.raises(ProviderError):                                         # explicit keeps failing
        register_asset(s, AssetCreate(symbol="BTCUSDT", provider="binance_public"), r)


def test_fallback_error_names_the_right_provider(db_session):
    db_session.add(ProviderRow(code="binance_public", name="b"))     # no yahoo row
    db_session.flush()
    with pytest.raises(NotFoundError, match="fallback provider 'yahoo' is not registered"):
        register_asset(db_session, AssetCreate(symbol="BTC-USD", asset_class=AssetClass.CRYPTO),
                       ProviderRegistry([RegYahoo(), DownBinance()]))


def test_asset_create_provider_defaults_to_automatic():
    assert AssetCreate(symbol="X").provider is None
    assert AssetCreate.model_json_schema()["properties"]["provider"].get("default") is None
