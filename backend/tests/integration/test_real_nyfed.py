from datetime import date

import pytest

from lmf_quant.data.providers.nyfed import CATALOG, NYFedProvider

pytestmark = pytest.mark.network


@pytest.mark.parametrize("info", CATALOG, ids=lambda s: s.code)
def test_every_reference_rate_answers(info):
    data = NYFedProvider().fetch_series(info.source_id, date(2024, 12, 2), date(2024, 12, 13))
    assert len(data) >= 9 and data.index.is_unique and data["value"].notna().all()


def test_sofr_published_value():
    data = NYFedProvider().fetch_series("SOFR", date(2024, 12, 31), date(2024, 12, 31))
    assert data["value"].tolist() == [4.49]
