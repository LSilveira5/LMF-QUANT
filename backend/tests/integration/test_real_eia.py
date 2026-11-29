from datetime import date

import pytest

from lmf_quant.data.providers.eia import EIAProvider

pytestmark = pytest.mark.network


def test_eia_spot_series_smoke():
    provider = EIAProvider()
    if not provider.is_configured():
        pytest.skip("LMF_EIA_API_KEY is not configured")
    data = provider.fetch_series("petroleum/pri/spt:RWTC", date(2024, 1, 2), date(2024, 1, 5))
    assert data.index.is_unique
    assert data["value"].notna().all()
