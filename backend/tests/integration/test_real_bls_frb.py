from datetime import date

import pytest

from lmf_quant.data.providers.bls import BLSProvider
from lmf_quant.data.providers.frb import CATALOG as FRB_CATALOG
from lmf_quant.data.providers.frb import FederalReserveBoardProvider

pytestmark = pytest.mark.network


def test_bls_cpi_and_unemployment():
    prov = BLSProvider()
    cpi = prov.fetch_series("CUUR0000SA0", date(2024, 1, 1), date(2024, 3, 31))
    assert cpi["value"].tolist() == [308.417, 310.326, 312.332]
    assert len(prov.fetch_series("LNS14000000", date(2024, 1, 1), date(2024, 12, 31))) == 12


@pytest.mark.parametrize("info", FRB_CATALOG, ids=lambda s: s.code)
def test_frb_h6(info):
    data = FederalReserveBoardProvider().fetch_series(info.source_id, date(2024, 1, 1), date(2024, 12, 31))
    assert len(data) == 12 and (data["value"] > 1000).all()
