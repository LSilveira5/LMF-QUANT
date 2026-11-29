"""Universe data (B2): imports, B3 bulk registration, point-in-time attributes in a backtest."""

from contextlib import asynccontextmanager
from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import DataQualityError
from lmf_quant.database.models import Asset, AssetAttribute, AssetAttributeVersion
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.database.session import get_session
from lmf_quant.services.universes import import_attributes, import_membership, register_b3_instruments
from tests.integration.test_lookahead_audit import runner_env  # noqa: F401  (module fixture)

pytestmark = pytest.mark.integration


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def client(db_session):
    seed_reference_data(db_session)
    for s in ("AAA3", "BBB4"):
        db_session.add(Asset(symbol=s, asset_class="equity", currency="BRL", exchange="BVMF"))
    db_session.flush()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c, db_session


def test_attribute_and_membership_imports(client):
    c, _ = client
    csv = ("symbol,attribute,valid_from,value\nAAA3,sector,2020-01-01,Energy\n"
           "AAA3,shares_outstanding,2020-05-15,1000000\n")
    r = c.post("/universes/attributes", files={"file": ("a.csv", csv)}, data={"source": "CVM FRE (test)"})
    assert r.status_code == 201, r.text
    assert r.json()["attributes"] == ["sector", "shares_outstanding"]
    rows = c.get("/universes/attributes", params={"symbol": "AAA3"}).json()
    assert {x["attribute"]: x["value"] for x in rows} == {"sector": "Energy", "shares_outstanding": 1e6}
    # all-or-nothing: an unknown symbol rejects the file
    bad = csv + "ZZZ9,sector,2020-01-01,Banks\n"
    r = c.post("/universes/attributes", files={"file": ("a.csv", bad)}, data={"source": "x"})
    assert r.status_code == 422 and "ZZZ9" in r.text
    assert c.post("/universes/attributes", files={"file": ("a.csv", "symbol,attribute,valid_from,value\n"
                                                                    "AAA3,price,2020-01-01,3\n")},
                  data={"source": "x"}).status_code == 422          # reserved (computed from prices)
    mem = "symbol,start_date,end_date\nAAA3,2020-01-01,2020-12-31\nBBB4,2021-01-01,\n"
    r = c.post("/universes/memberships/test", files={"file": ("m.csv", mem)}, data={"source": "B3 (test)"})
    assert r.status_code == 201 and r.json()["open_memberships"] == 1
    assert c.get("/universes/memberships").json()[0]["set_code"] == "TEST"
    overlap = "symbol,start_date,end_date\nAAA3,2020-01-01,2020-12-31\nAAA3,2020-06-01,\n"
    assert c.post("/universes/memberships/test", files={"file": ("m.csv", overlap)},
                  data={"source": "x"}).status_code == 422
    assert len(c.get("/universes/memberships/TEST").json()) == 2       # the failed import changed nothing


class FakeCotahist:
    """list_instruments as the real provider returns it, for two years."""

    def list_instruments(self, year):
        rows = {2020: [("OLDC3", "02", "2020-01-02", "2020-06-30", 120),
                       ("AAA3", "02", "2020-01-02", "2020-12-30", 248),
                       ("FUND11", "12", "2020-01-02", "2020-12-30", 248)],
                2021: [("AAA3", "02", "2021-01-04", "2021-12-30", 247),
                       ("NEWC3", "02", "2021-03-01", "2021-12-30", 200),
                       ("TINY3", "02", "2021-12-20", "2021-12-30", 5)]}[year]
        return pd.DataFrame({"codneg": [r[0] for r in rows], "name": [r[0][:4] for r in rows],
                             "specification": "ON", "bdi": [r[1] for r in rows],
                             "isin": [f"BR{r[0][:4]}ACNOR0" for r in rows],   # one ISIN per instrument
                             "first_date": pd.to_datetime([r[2] for r in rows]),
                             "last_date": pd.to_datetime([r[3] for r in rows]), "sessions": [r[4] for r in rows]})


def test_b3_bulk_registration_includes_delisted(client):
    _, s = client
    out = register_b3_instruments(s, FakeCotahist(), 2020, 2021, ["02"], 20)
    assert out["created"] == 2 and out["added_as_source"] == 1 and out["inferred_delisted"] == 1
    old = s.query(Asset).filter_by(symbol="OLDC3").one()
    assert old.delisted_at == date(2020, 6, 30) and "not verified" in old.metadata_["delisting_inferred"]
    assert old.metadata_["price_basis"] == "raw_unadjusted"
    assert s.query(Asset).filter_by(symbol="NEWC3").one().delisted_at is None
    assert s.query(Asset).filter_by(symbol="TINY3").one_or_none() is None          # below min_sessions
    assert s.query(Asset).filter_by(symbol="FUND11").one_or_none() is None         # BDI 12 not requested


def test_point_in_time_attributes_drive_the_universe(runner_env):  # noqa: F811
    """Policy of rules_v10: an attribute with proved availability drives the universe, the
    same selections as before; the same attribute without proof is refused (end of this test)."""
    s = runner_env.session
    # rules_v10: known at a decision only with availability (B4 F0.3); valid_from 2021-01-01 published that same day
    csv = (b"symbol,attribute,valid_from,value,available_at,availability_evidence\n"
           b"U1,sector,2019-01-01,Energy,2019-01-01,test\nU2,sector,2019-01-01,Banks,2019-01-01,test\n"
           b"U3,sector,2019-01-01,Energy,2019-01-01,test\nU3,sector,2021-01-01,Banks,2021-01-01,test\n")
    import_attributes(s, csv, "test")
    cfg = BacktestConfig(assets=["U1", "U2", "U3"], strategy="BUY_AND_HOLD", start_date=date(2020, 1, 2),
                         end_date=date(2021, 12, 30), initial_capital=100_000, commission=0.0005, slippage=0.0005,
                         risk_free=0.0, fractional_shares=True, portfolio={"method": "equal_weight", "rebalance": "M"},
                         universe={"rebalance": "M", "filters": [{"criterion": "sector", "op": "in",
                                                                  "value": ["energy"]}]})
    out = runner_env.run(cfg, persist=False)
    sel = {x["date"][:7]: x["members"] for x in out.backtest.data_snapshot["universe"]["selections"]}
    assert sel["2020-06"] == ["U1", "U3"] and sel["2021-02"] == ["U1"]      # U3 reclassified from 2021-01-01
    w = out.engine.weights
    assert w.loc["2020-07-01", "U2"] == 0 and w.loc["2021-03-01", "U3"] == 0
    s.query(AssetAttribute).delete()
    s.query(AssetAttributeVersion).delete()
    import_membership(s, "SET1", b"symbol,start_date,end_date\nU2,2019-01-01,2020-06-30\nU3,2020-07-01,\n", "t")
    universe = {"type": "membership", "membership_set": "SET1", "rebalance": "M"}
    cfg2 = BacktestConfig.model_validate({**cfg.model_dump(), "universe": universe})
    out = runner_env.run(cfg2, persist=False)
    sel = {x["date"][:7]: x["members"] for x in out.backtest.data_snapshot["universe"]["selections"]}
    assert sel["2020-06"] == ["U2"] and sel["2020-07"] == ["U3"]
    # without proof of availability the same criterion is refused for a new run, listing what is missing
    import_attributes(s, b"symbol,attribute,valid_from,value\nU1,noproof,2019-01-01,Energy\n", "test")
    uni = {"rebalance": "M", "filters": [{"criterion": "noproof", "op": "in", "value": ["energy"]}]}
    fresh = BacktestRunner(s, runner_env.data)      # a runner reads one knowledge state, fixed at its first read
    with pytest.raises(DataQualityError) as exc:
        fresh.run(BacktestConfig.model_validate({**cfg.model_dump(), "universe": uni}), persist=False)
    assert exc.value.errors["U1"][0]["type"] == "attributes_not_pit"
