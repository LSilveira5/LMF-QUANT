from datetime import date

import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider

pytestmark = pytest.mark.network


def test_cotahist_real_identity_and_raw_bars(tmp_path):
    provider = B3CotahistProvider(cache_dir=tmp_path)
    bars = provider.fetch_bars("PETR4", Frequency.D1, date(2024, 1, 2), date(2024, 1, 5))
    assert not bars.empty
    assert bars.index.is_unique and bars["close"].notna().all()
    assert bars["high"].ge(bars[["open", "close"]].max(axis=1)).all()
    assert bars["low"].le(bars[["open", "close"]].min(axis=1)).all()
    assert bars.attrs["provider_lineage"]["archives"][0]["sha256"]
