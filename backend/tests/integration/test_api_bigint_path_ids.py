"""Final audit L4: an integer path id beyond the database's bigint must never be a 500 (the database overflow). Scanned: every
router handler whose path parameter is annotated ``int`` (org projects / notes - fixed in B4.4 -, securities, paper order_id,
strategy version). Securities queried the database with it (500 before the fix -> 404 now); paper order_id and the strategy
version are compared in Python (422 / 404 already) - each kept so by this test."""
from __future__ import annotations

from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.session import get_session

pytestmark = pytest.mark.integration
HUGE = ["99999999999999999999999", str(2 ** 63), str(-(2 ** 63) - 1)]


@asynccontextmanager
async def _nolife(app):
    yield


@pytest.fixture
def client(db_session):
    app = api_main.create_app()
    app.router.lifespan_context = _nolife

    def _s():
        yield db_session
    app.dependency_overrides[get_session] = _s
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.mark.parametrize("big", HUGE)
def test_integer_path_ids_beyond_bigint_are_not_server_errors(client, big):
    assert client.get(f"/securities/{big}").status_code == 404
    assert client.post(f"/securities/{big}/fund-terms", json={"valid_from": "2024-01-02", "source": "x"}).status_code in (404, 422)
    assert client.get(f"/org/projects/{big}").status_code == 404
    acct = "00000000-0000-4000-8000-000000000001"
    assert client.post(f"/paper/accounts/{acct}/orders/{big}/cancel").status_code in (404, 422)
    assert client.get(f"/strategy-definitions/x/versions/{big}").status_code in (404, 422)
    assert client.get("/securities/1234567").status_code == 404           # an ordinary unknown id: unchanged
