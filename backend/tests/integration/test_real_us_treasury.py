from datetime import date

import pytest

from lmf_quant.data.providers.us_treasury import USTreasuryProvider

pytestmark = pytest.mark.network


def test_us_treasury_tenor_series_smoke():
    data = USTreasuryProvider().fetch_series("10Y", date(2024, 1, 2), date(2024, 1, 5))
    assert data.index.is_unique
    assert data["value"].notna().all()
