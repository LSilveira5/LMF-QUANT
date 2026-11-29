"""B4.0.2 A5 (API): a stored inf/-inf/NaN attribute (a legacy row) is readable through the ledger endpoints: status 200, the value as text,
``value_invalid`` true. Starlette's JSON refuses inf (it was a 500); NaN must not become 0 or disappear. SYNTHETIC data."""

from __future__ import annotations

import math
from contextlib import asynccontextmanager
from datetime import date

import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.models import AssetAttribute
from lmf_quant.database.session import get_session
from lmf_quant.services import universes as svc
from tests.integration.test_attributes_pit_runs import world  # noqa: F401  (fixture)
from tests.integration.test_b402_nonfinite import stored

pytestmark = pytest.mark.integration
BAD = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}


def _client(world):
    @asynccontextmanager
    async def no_lifespan(app):
        yield

    app = api_main.create_app()
    app.router.lifespan_context = no_lifespan

    def session():
        yield world.s

    app.dependency_overrides[get_session] = session
    return TestClient(app)


def _legacy(world, value: float) -> None:
    stored(world, "AAA3", "rating", num=5.0)
    stored(world, "AAA3", "rating", num=value, valid_from="2016-01-04", known="2016-01-04", version=1)
    world.s.add(AssetAttribute(asset_id=world.assets["AAA3"].id, attribute="rating", valid_from=date(2016, 1, 4),
                               value_num=value, source="old feed (synthetic)"))
    world.s.flush()


@pytest.mark.parametrize("name", BAD)
def test_the_history_and_the_current_value_show_a_stored_non_finite_number_as_invalid(world, name):
    _legacy(world, BAD[name])
    with _client(world) as c:
        h = c.get("/universes/attributes/history", params={"symbol": "AAA3"})
        assert h.status_code == 200, h.text
        rows = {r["valid_from"]: r for r in h.json()}
        assert rows["2016-01-04"]["value"] == name and rows["2016-01-04"]["value_invalid"] is True
        assert rows["2015-01-02"]["value"] == 5.0 and rows["2015-01-02"]["value_invalid"] is False
        cur = c.get("/universes/attributes", params={"symbol": "AAA3"})
        assert cur.status_code == 200, cur.text
        assert cur.json()[0]["value"] == name and cur.json()[0]["value_invalid"] is True
        summary = c.get("/universes/attributes")
        assert summary.status_code == 200 and summary.json()[0]["rows"] >= 1


def test_nan_beside_a_text_is_a_text_row_not_an_invalid_value(world):
    stored(world, "AAA3", "sector", num=math.nan, txt="Energy")
    with _client(world) as c:
        r = c.get("/universes/attributes/history", params={"symbol": "AAA3", "attribute": "sector"})
        assert r.status_code == 200 and r.json()[0]["value"] == "Energy" and r.json()[0]["value_invalid"] is False


def test_the_service_returns_the_text_and_the_flag(world):
    _legacy(world, math.inf)
    out = {r["valid_from"]: r for r in svc.attribute_history(world.s, "AAA3")}
    assert out[date(2016, 1, 4)]["value"] == "inf"


def test_mutation_the_raw_value_makes_the_endpoint_fail(world, monkeypatch):
    """Returning the stored number as it was: Starlette refuses inf (and NaN)."""
    monkeypatch.setattr(svc, "attribute_value", lambda num, text: {"value": num if num is not None else text, "value_invalid": False})
    _legacy(world, math.inf)
    with _client(world) as c:
        with pytest.raises(ValueError, match="Out of range float values"):
            c.get("/universes/attributes/history", params={"symbol": "AAA3"})
