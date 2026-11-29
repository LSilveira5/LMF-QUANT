"""BCB client: an HTML page answered with HTTP 200 is a transient failure and is retried (offline)."""

import httpx
import pytest

from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers import bcb_sgs
from lmf_quant.data.providers.bcb_sgs import BCBProvider

HTML = httpx.Response(200, text="<html>indisponivel</html>", headers={"content-type": "text/html"})
JSON = httpx.Response(200, json=[{"data": "02/01/2024", "valor": "0.04"}])


def run(monkeypatch, answers):
    calls = iter(answers)
    monkeypatch.setattr(bcb_sgs.httpx, "get", lambda *a, **k: next(calls))
    monkeypatch.setattr(bcb_sgs.time, "sleep", lambda s: None)
    return BCBProvider()._get("https://api.bcb.gov.br/x")  # noqa: SLF001


def test_html_then_json_is_retried(monkeypatch):
    assert run(monkeypatch, [HTML, HTML, JSON]).json()[0]["valor"] == "0.04"


def test_html_every_time_is_an_explicit_error(monkeypatch):
    with pytest.raises(ProviderError, match="HTML page"):
        run(monkeypatch, [HTML] * bcb_sgs.MAX_ATTEMPTS)
