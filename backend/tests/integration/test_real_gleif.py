import pytest

from lmf_quant.data.providers.gleif import GLEIFProvider

pytestmark = pytest.mark.network


def test_petrobras_lei_by_cnpj():
    recs = GLEIFProvider().leis_for_cnpj("33000167000101")
    assert [r.lei for r in recs] == ["5493000J801JZRCMFE49"]


def test_unknown_cnpj_has_no_lei():
    assert GLEIFProvider().leis_for_cnpj("00000000000000") == []
