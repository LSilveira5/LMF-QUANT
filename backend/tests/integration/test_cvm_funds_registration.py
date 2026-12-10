"""Registering a fund that is not exchange-listed through ``cvm_funds`` and ingesting its quota (no network: the
provider reads synthetic zips through a mock transport). SYNTHETIC values."""

from datetime import date

import pytest
from sqlalchemy import select

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError, NotFoundError
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import DataIngestion
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import register_asset
from tests.unit.test_cvm_funds import A, B, C, TODAY, World, format_cnpj

pytestmark = pytest.mark.integration


@pytest.fixture
def env(db_session, tmp_path):
    db_session.add(ProviderRow(code="cvm_funds", name="CVM fundos"))
    db_session.flush()
    world = World(tmp_path)
    return db_session, ProviderRegistry([world.provider]), world


def test_fund_is_registered_from_the_cvm_registry_with_a_calendar_less_venue(env):
    s, reg, _ = env
    a, merged = register_asset(s, AssetCreate(symbol="ALFA", provider="cvm_funds", provider_symbol=format_cnpj(A)), reg)
    assert not merged
    assert (a.symbol, a.provider_symbol, a.name) == ("ALFA", A, "CLASSE ALFA AÇÕES")
    assert (a.asset_class, a.currency, a.exchange, a.timezone) == ("fund", "BRL", "CVM_FUNDOS", "America/Sao_Paulo")
    assert a.calendar is None and a.provider.code == "cvm_funds"


def test_the_cnpj_alone_is_a_valid_platform_symbol(env):
    s, reg, _ = env
    a, _ = register_asset(s, AssetCreate(symbol=A, provider="cvm_funds"), reg)
    assert (a.symbol, a.provider_symbol) == (A, A)


def test_unknown_fund_and_a_ticker_are_refused_and_nothing_is_registered(env):
    s, reg, _ = env
    with pytest.raises(NotFoundError, match="not found"):
        register_asset(s, AssetCreate(symbol="NOPE", provider="cvm_funds", provider_symbol="55555555000155"), reg)
    with pytest.raises(DataUnavailableError, match="not a CVM fund symbol"):
        register_asset(s, AssetCreate(symbol="PETR4", provider="cvm_funds"), reg)


def test_quota_becomes_daily_bars_with_a_recorded_ingestion_and_no_second_download(env):
    s, reg, world = env
    a, _ = register_asset(s, AssetCreate(symbol="ALFA", provider="cvm_funds", provider_symbol=A), reg)
    svc = MarketDataService(s, reg, today=TODAY)
    bars = svc.get_bars(a, Frequency.D1, date(2020, 12, 1), date(2021, 1, 31))
    assert [ts.date() for ts in bars.index] == [date(2020, 12, 30), date(2020, 12, 31), date(2021, 1, 4), date(2021, 1, 6)]
    assert bars["close"].tolist() == [10.0, 10.1, 10.2, 10.3]
    ing = s.scalars(select(DataIngestion).where(DataIngestion.asset_id == a.id)).all()
    assert ing and all(i.status == "success" for i in ing)
    n = len(world.calls)
    again = svc.get_bars(a, Frequency.D1, date(2020, 12, 1), date(2021, 1, 31))
    assert again["close"].tolist() == bars["close"].tolist() and len(world.calls) == n      # served from the database


def test_subclass_is_its_own_listing_and_a_subclass_only_class_needs_one(env):
    s, reg, _ = env
    sub, _ = register_asset(s, AssetCreate(symbol="BETA-I", provider="cvm_funds", provider_symbol=f"{B}-SUBB1"), reg)
    assert (sub.provider_symbol, sub.name) == (f"{B}-SUBB1", "SUBCLASSE I BETA")
    cls, _ = register_asset(s, AssetCreate(symbol="GAMA", provider="cvm_funds", provider_symbol=C), reg)
    svc = MarketDataService(s, reg, today=TODAY)
    with pytest.raises(DataUnavailableError, match="only by subclass"):
        svc.get_bars(cls, Frequency.D1, date(2026, 11, 1), date(2026, 11, 30))
