from datetime import date

import pytest

from lmf_quant.data.providers.cftc import CATALOG, CFTCProvider

pytestmark = pytest.mark.network


@pytest.mark.parametrize("info", CATALOG, ids=lambda s: s.code)
def test_every_cot_series_answers(info):
    data = CFTCProvider().fetch_series(info.source_id, date(2024, 11, 1), date(2024, 12, 31))
    assert len(data) >= 8 and data.index.is_unique and (data["value"] >= 0).all()
