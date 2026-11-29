from datetime import date

import pytest

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.providers.ecb import CATALOG, ECBProvider

pytestmark = pytest.mark.network


def test_ecb_reference_rate_smoke():
    data = ECBProvider().fetch_series("EXR/D.USD.EUR.SP00.A", date(2024, 12, 20), date(2024, 12, 31))
    assert data.index.is_unique and data["value"].notna().all()
    assert data.loc["2024-12-20", "value"] == 1.039                 # published value, unaltered
    assert data.attrs["originator"] == "SOURCE_AGENCY=4F0"


@pytest.mark.parametrize("info", CATALOG, ids=lambda s: s.code)
def test_every_catalogue_key_answers(info):
    data = ECBProvider().fetch_series(info.source_id, date(2024, 12, 2), date(2024, 12, 13))
    assert len(data) >= 5 and data.attrs["sdmx_attributes"].get("UNIT_MULT", "0") == "0"


def test_third_party_series_is_refused():
    with pytest.raises(DataUnavailableError, match="third-party"):
        ECBProvider().fetch_series("FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA", date(2024, 1, 1), date(2024, 6, 30))
