from datetime import date

import pytest

from lmf_quant.data.providers.boj import CATALOG as BOJ_CATALOG
from lmf_quant.data.providers.boj import BOJProvider
from lmf_quant.data.providers.eurostat import CATALOG as ESTAT_CATALOG
from lmf_quant.data.providers.eurostat import EurostatProvider

pytestmark = pytest.mark.network


@pytest.mark.parametrize("info", ESTAT_CATALOG, ids=lambda s: s.code)
def test_every_eurostat_series_answers(info):
    data = EurostatProvider().fetch_series(info.source_id, date(2023, 1, 1), date(2024, 12, 31))
    assert len(data) >= 8 and data.index.is_unique


def test_eurostat_published_value():
    data = EurostatProvider().fetch_series("prc_hicp_minr/M.RCH_A.TOTAL.EA", date(2024, 2, 1), date(2024, 2, 29))
    assert data["value"].tolist() == [2.6]


_BOJ = BOJProvider()   # one instance: requests stay >= 1 s apart


@pytest.mark.parametrize("info", BOJ_CATALOG, ids=lambda s: s.code)
def test_every_boj_series_answers(info):
    data = _BOJ.fetch_series(info.source_id, date(2024, 1, 1), date(2024, 6, 30))
    assert len(data) >= 6 and data.index.is_unique and data["value"].notna().all()
