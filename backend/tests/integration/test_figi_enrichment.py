"""FIGI enrichment never creates identity, stores only the FIGI, is valid from the retrieval date (no backward
inference) and refuses ambiguous or conflicting answers."""

from datetime import date

import pytest
from sqlalchemy import select

from lmf_quant.core.enums import InstrumentType
from lmf_quant.core.errors import NotFoundError
from lmf_quant.data.providers.openfigi import FigiMatch
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetIdentifier
from lmf_quant.services import instruments as ins
from lmf_quant.services.figi import enrich_listing_figi

pytestmark = pytest.mark.integration
TODAY = date(2026, 10, 7)


class FakeFIGI:
    def __init__(self, figis):
        self.figis = figis
        self.calls = []

    def map_isin_on_mic(self, isin, mic):
        self.calls.append((isin, mic))
        return [FigiMatch(f, None, "T", "XX", "Common Stock") for f in self.figis]


def listing(s, ticker, isin, venue="XNYS", delisted_at=None):
    sec = ins.ensure_security(s, isin=isin, name=ticker, source="test")
    return ins.create_listing(s, ticker=ticker, venue=venue, currency="USD", instrument_type=InstrumentType.STOCK,
                              instrument_type_source="test", security=sec, listed_at=date(2000, 1, 3),
                              delisted_at=delisted_at)


def test_figi_is_added_from_retrieval_date_and_never_before(db_session):
    s = db_session
    ibm = listing(s, "IBMX", "US4592001014")
    n_assets = s.scalar(select(Asset.id).order_by(Asset.id.desc()))
    out = enrich_listing_figi(s, ibm, FakeFIGI(["BBG000BLNQ16"]), today=TODAY)
    assert out["outcome"] == "linked" and out["figi"] == "BBG000BLNQ16"
    row = s.scalar(select(AssetIdentifier).where(AssetIdentifier.id_type == "FIGI"))
    assert row.asset_id == ibm.id and row.valid_from == TODAY and row.valid_to is None and "OpenFIGI" in row.source
    assert s.scalar(select(Asset.id).order_by(Asset.id.desc())) == n_assets          # no identity created
    assert repo.resolve_identifier(s, "FIGI", "BBG000BLNQ16", TODAY)["listing_id"] == ibm.id
    with pytest.raises(NotFoundError):                                                # not inferred backwards
        repo.resolve_identifier(s, "FIGI", "BBG000BLNQ16", date(2020, 1, 2))
    assert enrich_listing_figi(s, ibm, FakeFIGI(["BBG000BLNQ16"]), today=TODAY)["outcome"] == "already"


def test_ambiguous_conflicting_and_skipped(db_session):
    s = db_session
    petr = listing(s, "PETRX", "BRPETRACNPR6", venue="BVMF")
    amb = enrich_listing_figi(s, petr, FakeFIGI(["BBG000BF4RP2", "BBG000BF4T78"]), today=TODAY)
    assert amb["outcome"] == "ambiguous" and len(amb["figis"]) == 2
    assert s.scalar(select(AssetIdentifier).where(AssetIdentifier.id_type == "FIGI")) is None
    a = listing(s, "AAAX", "US0378331005")
    b = listing(s, "BBBX", "US5949181045")
    assert enrich_listing_figi(s, a, FakeFIGI(["BBG000B9XRY4"]), today=TODAY)["outcome"] == "linked"
    assert enrich_listing_figi(s, b, FakeFIGI(["BBG000B9XRY4"]), today=TODAY)["outcome"] == "conflict"
    assert enrich_listing_figi(s, a, FakeFIGI(["BBG000BPH459"]), today=TODAY)["outcome"] == "conflict"
    ended = listing(s, "OLDX", "US38259P5089", delisted_at=date(2020, 1, 31))
    fake = FakeFIGI(["BBG000BHTMY2"])
    assert enrich_listing_figi(s, ended, fake, today=TODAY)["outcome"] == "skipped" and fake.calls == []
    no_isin = ins.create_listing(s, ticker="NOIS", venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                                 instrument_type_source="test", listed_at=date(2000, 1, 3))
    assert enrich_listing_figi(s, no_isin, fake, today=TODAY)["outcome"] == "skipped"
    assert enrich_listing_figi(s, listing(s, "NFX", "US64110L1061"), FakeFIGI([]), today=TODAY)["outcome"] == \
        "not_found"
