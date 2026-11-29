import pytest

from lmf_quant.data.providers.openfigi import OpenFIGIProvider

pytestmark = pytest.mark.network


def test_ibm_on_xnys_has_one_exchange_level_figi():
    assert [m.figi for m in OpenFIGIProvider(api_key="").map_isin_on_mic("US4592001014", "XNYS")] == ["BBG000BLNQ16"]


def test_petr4_on_bvmf_is_ambiguous():
    assert len(OpenFIGIProvider(api_key="").map_isin_on_mic("BRPETRACNPR6", "BVMF")) >= 2
