from datetime import date

import pytest

from lmf_quant.data.providers.fred import FREDProvider

pytestmark = pytest.mark.network


def test_fred_series_smoke():
    data = FREDProvider().fetch_series("DGS10", date(2024, 1, 2), date(2024, 1, 5))
    assert data.index.is_unique
    assert data["value"].notna().all()
