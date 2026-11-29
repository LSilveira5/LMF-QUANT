"""B3.7 fixes in ``MarketDataService.ensure_bars``. ID-1: a plain COTAHIST symbol of a listing whose security has ONE known
ISIN is qualified ``TICKER@ISIN`` (a window where the code carried only another instrument -> no foreign bars). M2-db: a
full refresh FETCHES before it deletes (a failing fetch deletes nothing; no locks held during the network call)."""

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset, AssetIdentifier, DataIngestion, PriceBar, Security
from lmf_quant.database.models import DataProvider as ProviderRow
from tests.integration.test_rebase_detection import FakeRetroactive, svc  # noqa: F401  (fixture helpers)
from tests.integration.test_rebase_detection import listing  # noqa: F401

pytestmark = pytest.mark.integration


class FailingRefresh(FakeRetroactive):
    """Serves the overlap (rebase detection) but fails the full-history refresh download."""

    def fetch_bars(self, s, f, start, end):
        if self.fail_from and start <= self.fail_from:
            self.calls.append((start, end))
            raise ProviderError("network down during the refresh")
        return super().fetch_bars(s, f, start, end)


def test_a_failing_refresh_download_deletes_nothing(listing):
    s, a = listing
    p = FailingRefresh()
    p.fail_from = None
    svc(s, p, date(2025, 5, 2)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 5, 1))
    before = s.query(PriceBar).filter(PriceBar.asset_id == a.id).count()
    assert before > 0
    p.asof, p.fail_from = date(2025, 8, 29), date(2025, 1, 2)
    with pytest.raises(ProviderError):
        svc(s, p, date(2025, 8, 30)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 8, 29))
    assert s.query(PriceBar).filter(PriceBar.asset_id == a.id).count() == before     # stored history intact


class _SymbolSpy(B3CotahistProvider):
    def __init__(self, frame):
        super().__init__()
        self.asked = []
        self._f = frame

    def year_frame(self, year):
        return self._f

    def held_year_frame(self, year):
        return self._f


def _frame(isin):
    days = pd.bdate_range("2013-11-04", "2013-12-18")
    return pd.DataFrame({"codneg": "KLBN11", "isin": isin, "date": days, "open": 1.0, "high": 1.0, "low": 1.0,
                         "close": 1.0, "shares": 10.0, "especi": "UNT", "codbdi": "02"})


def _world(s, historic_isins=()):
    row = s.scalar(select(ProviderRow).where(ProviderRow.code == "b3_cotahist"))
    if row is None:
        row = ProviderRow(code="b3_cotahist", name="b3")
        s.add(row)
        s.flush()
    sec = Security(isin="BRKLBNCDAM18", name="KLBN11")
    s.add(sec)
    s.flush()
    for v in historic_isins:
        s.add(AssetIdentifier(security_id=sec.id, id_type="ISIN", value=v, source="test"))
    a = Asset(symbol="KLBN11", asset_class="equity", currency="BRL", exchange="BVMF", timezone="America/Sao_Paulo",
              provider_id=row.id, provider_symbol="KLBN11", security_id=sec.id)
    s.add(a)
    s.flush()
    return a


def test_plain_cotahist_symbol_is_qualified_by_the_known_isin_and_foreign_isin_gives_no_bars(db_session):
    s = db_session
    a = _world(s)
    p = _SymbolSpy(_frame("BRKLBND01M13"))                 # the window only has the subscription receipts' ISIN
    service = MarketDataService(s, ProviderRegistry([p]), today=date(2014, 2, 1))
    service.ensure_bars(a, Frequency.D1, date(2013, 11, 4), date(2013, 12, 18))
    assert s.query(PriceBar).filter(PriceBar.asset_id == a.id).count() == 0           # nothing foreign stored
    ing = s.scalars(select(DataIngestion).where(DataIngestion.asset_id == a.id)).all()
    assert ing and all(i.source_id == "KLBN11@BRKLBNCDAM18" for i in ing)
    assert any("cotahist_isin_filter=BRKLBNCDAM18" in (i.transformation or "") for i in ing)


def test_own_isin_rows_are_stored_unchanged(db_session):
    s = db_session
    a = _world(s)
    p = _SymbolSpy(_frame("BRKLBNCDAM18"))
    MarketDataService(s, ProviderRegistry([p]), today=date(2014, 2, 1)).ensure_bars(
        a, Frequency.D1, date(2013, 11, 4), date(2013, 12, 18))
    assert s.query(PriceBar).filter(PriceBar.asset_id == a.id).count() == len(_frame("x"))


def test_a_security_with_an_isin_history_keeps_the_plain_symbol(db_session):
    s = db_session
    a = _world(s, historic_isins=("BROLDISIN001",))
    sym, note = MarketDataService._qualify_cotahist_symbol(a, B3CotahistProvider(), "KLBN11")
    assert (sym, note) == ("KLBN11", None)
