"""Checks against real providers. Deselected by default; run with ``pytest -m network``."""

from datetime import date

import pytest

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.data.adjustments import provider_adjustment_deviation, total_return_factor
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset
from lmf_quant.database.seed import seed_reference_data

pytestmark = [pytest.mark.integration, pytest.mark.network]


@pytest.fixture
def svc(db_session):
    seed_reference_data(db_session)
    return MarketDataService(db_session)


def test_petr4_total_return_matches_yahoo_adjusted_close(svc, db_session):
    yahoo = repo.get_provider(db_session, "yahoo")
    asset = Asset(symbol="PETR4", asset_class=AssetClass.EQUITY.value, currency="BRL",
                  exchange="BVMF", provider_id=yahoo.id, provider_symbol="PETR4.SA")
    db_session.add(asset)
    db_session.flush()
    bars = svc.get_bars(asset, Frequency.D1, date(2020, 1, 1), date(2024, 12, 31))
    assert len(bars) > 1200
    assert (bars["dividends"] > 0).sum() > 10  # PETR4 paid many dividends in the period
    factor, _ = total_return_factor(bars["close"], bars["dividends"])
    dev = provider_adjustment_deviation(bars, factor)
    # exact-reinvestment vs Yahoo's approximation: small second-order differences only
    assert dev is not None and dev < 0.03
    q = svc.quality(asset, Frequency.D1, date(2020, 1, 1), date(2024, 12, 31), bars=bars)
    assert q.completeness is not None and q.completeness > 0.98


def test_cdi_daily_rate(svc):
    cdi = svc.daily_rate("CDI", date(2024, 8, 20), date(2024, 8, 27))
    assert len(cdi) == 6
    assert cdi.iloc[0] == pytest.approx(0.00039270)
