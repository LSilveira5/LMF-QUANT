"""Bulk registration of B3 fund quotas from COTAHIST (multi-asset B3): provisional ETF kind,
listing per (ticker, ISIN), securities, status, existing listings keep their data. Synthetic
reference rows shaped like ``B3CotahistProvider.list_instruments``."""

from datetime import date

import pandas as pd
import pytest

from lmf_quant.core.enums import AssetClass
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetSource, Security
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.universes import register_b3_instruments

pytestmark = pytest.mark.integration

ROWS = {  # ticker, isin, name, spec, bdi, first, last, sessions
    2024: [("XETF11", "BRXETFCTF001", "ISHARES XETF", "CI", "14", "2024-01-02", "2024-12-30", 250),
           ("AGRO11", "BRAGROCTF009", "FIAGRO AGRO", "CI", "14", "2024-01-02", "2024-12-30", 250),
           ("GONE11", "BRGONECTF002", "IT NOW GONE", "CI", "14", "2024-01-02", "2024-03-28", 60),
           ("RUSE11", "BRRUSECTF001", "TREND RUSE", "CI", "14", "2024-01-02", "2024-06-28", 120),
           ("YETF11", "BRYETFCTF004", "IT NOW YETF", "CI", "14", "2024-01-02", "2024-12-30", 250)],
    2025: [("XETF11", "BRXETFCTF001", "ISHARES XETF", "CI ATZ", "14", "2025-01-02", "2025-12-30", 248),
           ("AGRO11", "BRAGROCTF009", "FIAGRO AGRO", "CI", "14", "2025-01-02", "2025-12-30", 248),
           ("RUSE11", "BRRUSECTF002", "TREND RUSE", "CI", "14", "2025-02-03", "2025-12-30", 230),
           ("YETF11", "BRYETFCTF004", "IT NOW YETF", "CI", "14", "2025-01-02", "2025-12-30", 248)],
}


class FakeCotahist:
    def list_instruments(self, year):
        r = ROWS[year]
        return pd.DataFrame({"codneg": [x[0] for x in r], "isin": [x[1] for x in r], "name": [x[2] for x in r],
                             "specification": [x[3] for x in r], "bdi": [x[4] for x in r],
                             "first_date": pd.to_datetime([x[5] for x in r]),
                             "last_date": pd.to_datetime([x[6] for x in r]), "sessions": [x[7] for x in r]})


@pytest.fixture
def s(db_session):
    for code in ("b3_cotahist", "yahoo"):
        db_session.add(ProviderRow(code=code, name=code))
    db_session.flush()
    yahoo = repo.get_provider(db_session, "yahoo")
    # an ETF that already exists from another provider, without ISIN
    db_session.add(Asset(symbol="YETF11", asset_class=AssetClass.ETF.value, currency="BRL", exchange="BVMF",
                         provider_id=yahoo.id, provider_symbol="YETF11.SA"))
    db_session.flush()
    return db_session


def test_fund_quotas_get_provisional_kinds_and_their_isin(s):
    out = register_b3_instruments(s, FakeCotahist(), 2024, 2025, ["14"], 20)
    assert out["fund_kinds_provisional"] == {"ETF": 5, "FIAGRO": 1}
    etf = repo.get_asset_by_symbol(s, "XETF11")
    assert (etf.instrument_type, etf.asset_class, etf.provider_symbol) == ("ETF", "etf", "XETF11@BRXETFCTF001")
    assert "provisional" in etf.instrument_type_source and "CVM" in etf.instrument_type_source
    sec = s.get(Security, etf.security_id)
    assert sec.isin == "BRXETFCTF001" and sec.classification == "ETF" and "provisional" in sec.classification_source
    agro = repo.get_asset_by_symbol(s, "AGRO11")
    assert (agro.instrument_type, agro.asset_class) == ("FUND", "fund")
    assert s.get(Security, agro.security_id).classification == "FIAGRO"
    assert etf.metadata_["fund_kind"] == {"kind": "ETF", "rule": "cotahist-fund-kind-v1", "status": "provisional"}


def test_status_and_delisting_are_preserved(s):
    register_b3_instruments(s, FakeCotahist(), 2024, 2025, ["14"], 20)
    gone = repo.get_asset_by_symbol(s, "GONE11")
    assert gone.is_active is False and gone.delisted_at == date(2024, 3, 28)
    assert "not verified" in gone.metadata_["delisting_inferred"]
    assert repo.get_asset_by_symbol(s, "XETF11").is_active


def test_a_reused_ticker_becomes_two_listings(s):
    out = register_b3_instruments(s, FakeCotahist(), 2024, 2025, ["14"], 20)
    assert out["tickers_with_several_isins"] == [{"ticker": "RUSE11", "isins": ["BRRUSECTF001", "BRRUSECTF002"]}]
    old = repo.get_asset_by_symbol(s, "RUSE11", date(2024, 5, 2))
    new = repo.get_asset_by_symbol(s, "RUSE11")
    assert old.id != new.id and old.security_id != new.security_id
    assert (old.provider_symbol, old.is_active, old.delisted_at) == ("RUSE11@BRRUSECTF001", False, date(2024, 6, 28))
    assert old.metadata_["replaced_by"]["isin"] == "BRRUSECTF002"
    assert (new.provider_symbol, new.is_active, new.listed_at) == ("RUSE11@BRRUSECTF002", True, date(2025, 2, 3))


def test_existing_listing_gets_the_isin_and_a_secondary_source(s):
    out = register_b3_instruments(s, FakeCotahist(), 2024, 2025, ["14"], 20)
    y = repo.get_asset_by_symbol(s, "YETF11")
    assert y.provider.code == "yahoo" and y.provider_symbol == "YETF11.SA"        # primary unchanged
    assert s.get(Security, y.security_id).isin == "BRYETFCTF004"
    src = s.query(AssetSource).filter_by(asset_id=y.id, role="secondary").one()
    assert src.provider_symbol == "YETF11@BRYETFCTF004" and src.price_basis == "raw_unadjusted"
    assert src.alias == "YETF11.B3"          # 2026-10-18: a run can pin the RAW COTAHIST bars (PETR4.B3 mechanism)
    assert out["added_as_source"] == 1
    again = register_b3_instruments(s, FakeCotahist(), 2024, 2025, ["14"], 20)      # idempotent
    assert again["created"] == 0 and again["added_as_source"] == 0


class FakeSpecialRegime:
    """B3.7 ID-3: a share that moved to BDI 07 (recuperacao judicial) late in 2026 and kept trading."""

    ROWS = {2025: [("RJ3", "BRRJXXACNOR1", "RJ SA", "ON NM", "02", "2025-01-02", "2025-12-30", 248),
                   ("DEAD3", "BRDEADACNOR2", "DEAD SA", "ON", "02", "2025-01-02", "2025-03-28", 60)],
            2026: [("RJ3", "BRRJXXACNOR1", "RJ SA", "ON NM", "07", "2026-01-02", "2026-09-23", 180),
                   ("LIVE3", "BRLIVEACNOR3", "LIVE SA", "ON", "02", "2026-01-02", "2026-09-23", 180)]}

    def list_instruments(self, year):
        r = self.ROWS[year]
        return pd.DataFrame({"codneg": [x[0] for x in r], "isin": [x[1] for x in r], "name": [x[2] for x in r],
                             "specification": [x[3] for x in r], "bdi": [x[4] for x in r],
                             "first_date": pd.to_datetime([x[5] for x in r]),
                             "last_date": pd.to_datetime([x[6] for x in r]), "sessions": [x[7] for x in r]})


def test_a_share_that_moved_to_a_special_regime_bdi_is_not_registered_as_delisted(s):
    register_b3_instruments(s, FakeSpecialRegime(), 2025, 2026, ["02"], 20)
    rj = repo.get_asset_by_symbol(s, "RJ3")
    assert rj.is_active and rj.delisted_at is None and "delisting_inferred" not in rj.metadata_
    assert rj.metadata_["bdi"] == "02" and rj.metadata_["cotahist_last_seen"] == "2026-09-23"
    dead = repo.get_asset_by_symbol(s, "DEAD3")                 # a real absence is still inferred
    assert not dead.is_active and dead.delisted_at == date(2025, 3, 28)
