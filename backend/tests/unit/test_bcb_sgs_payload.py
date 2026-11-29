"""BCB SGS: the response body is validated before parsing (offline)."""

from datetime import date

import httpx
import pytest

from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.bcb_sgs import BCBProvider


def window(monkeypatch, status, body):
    prov = BCBProvider()
    resp = httpx.Response(status, text=body) if isinstance(body, str) else httpx.Response(status, json=body)
    monkeypatch.setattr(prov, "_get", lambda url, params=None: resp)
    return prov._fetch_sgs_window("12", date(2024, 1, 1), date(2024, 1, 31))  # noqa: SLF001


def test_observations_are_parsed(monkeypatch):
    df = window(monkeypatch, 200, [{"data": "02/01/2024", "valor": "0.043739"}])
    assert df["value"].tolist() == [0.043739]


def test_empty_answers_are_no_data(monkeypatch):
    assert window(monkeypatch, 200, []).empty
    assert window(monkeypatch, 404, {"erro": {"statusCode": 404, "detail": "Value(s) not found"}}).empty


@pytest.mark.parametrize("body", [{"erro": {"statusCode": 429, "detail": "blocked"}}, [{"x": 1}], "<html>manutencao</html>"])
def test_unexpected_bodies_are_explicit_errors(monkeypatch, body):
    with pytest.raises(ProviderError, match="unexpected response"):
        window(monkeypatch, 200, body)
