"""B3.7 C4: a silence in COTAHIST is an OBSERVATION, never a confirmed delisting. ``register_b3_instruments`` records
the last observed session, the status (inactive_observed / ambiguous) and the evidence; an instrument whose silence is
within its own trading rhythm is left OPEN instead of being written off. Synthetic rows shaped like
``B3CotahistProvider.list_instruments`` (one row per ticker, ISIN and year)."""

from datetime import date

import pandas as pd
import pytest

from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.universes import (
    DELISTING_RULE,
    SPORADIC_GAP_FACTOR,
    _typical_gap_days,
    register_b3_instruments,
)

pytestmark = pytest.mark.integration

ROWS = {  # ticker, first, last, sessions, bdi - the scan ends on 2026-09-23 (LIVE3)
    2025: [("DENSE3", "2025-01-02", "2025-12-30", 248, "02"),
           ("SPOR3", "2025-01-09", "2025-12-29", 20, "02"),        # trades about every 19 days (illiquid)
           ("BURST3", "2025-01-09", "2025-12-29", 20, "02"),
           ("LIVE3", "2025-01-02", "2025-12-30", 248, "02")],
    2026: [("DENSE3", "2026-01-02", "2026-05-29", 100, "02"),      # dense, silent for 117 days
           ("SPOR3", "2026-01-15", "2026-08-18", 11, "02"),        # silent for 36 days = 1.8 typical gaps
           ("BURST3", "2026-01-15", "2026-04-01", 11, "02"),       # silent for 175 days = 11 typical gaps
           ("LIVE3", "2026-01-02", "2026-09-23", 180, "02")],
}


class Fake:
    def list_instruments(self, year):
        r = ROWS[year]
        return pd.DataFrame({"codneg": [x[0] for x in r], "isin": [f"BR{x[0][:4]}ACNOR0" for x in r],
                             "name": [x[0][:4] for x in r], "specification": "ON", "bdi": [x[4] for x in r],
                             "first_date": pd.to_datetime([x[1] for x in r]),
                             "last_date": pd.to_datetime([x[2] for x in r]), "sessions": [x[3] for x in r]})


@pytest.fixture
def s(db_session):
    db_session.add(ProviderRow(code="b3_cotahist", name="b3_cotahist"))
    db_session.flush()
    return db_session


def test_a_long_silence_of_a_dense_instrument_is_inactive_observed_not_confirmed(s):
    out = register_b3_instruments(s, Fake(), 2025, 2026, ["02"], 20)
    a = repo.get_asset_by_symbol(s, "DENSE3")
    assert not a.is_active and a.delisted_at == date(2026, 5, 29)           # legacy treatment kept
    m = a.metadata_
    assert m["delisting_status"] == "inactive_observed" and "not verified" in m["delisting_inferred"]
    ev = m["delisting_evidence"]
    assert ev["last_observed_session"] == "2026-05-29" == m["cotahist_last_seen"]
    assert ev["silence_days"] == 117 and ev["scan_end"] == "2026-09-23" and ev["rule"] == DELISTING_RULE
    assert ev["confirmed_by"] is None and "no suspension flag" in ev["suspension"]
    assert ev["markets_read"].startswith("cash lot market")
    assert "delisting_review" not in m
    assert out["inferred_delisted"] == 2 and out["ambiguous_inactivity"] == 1


def test_a_pause_within_the_instruments_own_rhythm_is_ambiguous_and_left_open(s):
    register_b3_instruments(s, Fake(), 2025, 2026, ["02"], 20)
    a = repo.get_asset_by_symbol(s, "SPOR3")
    assert a.is_active and a.delisted_at is None                            # NOT written off
    m = a.metadata_
    assert m["delisting_status"] == "ambiguous" and "delisting_inferred" not in m
    ev = m["delisting_evidence"]
    assert ev["silence_days"] == 36 and ev["silence_days"] <= SPORADIC_GAP_FACTOR * ev["typical_gap_days"]
    rev = m["delisting_review"][0]
    assert rev["classification"] == "ambiguous"
    assert rev["evidence"] == {"last_session": "2026-08-18", "sessions_after": 0, "bdi": "02"}
    assert m["cotahist_last_seen"] == "2026-08-18"                          # the last observed trade is kept apart


def test_the_same_rhythm_with_a_much_longer_silence_is_still_inferred(s):
    register_b3_instruments(s, Fake(), 2025, 2026, ["02"], 20)
    a = repo.get_asset_by_symbol(s, "BURST3")
    assert not a.is_active and a.delisted_at == date(2026, 4, 1)
    assert a.metadata_["delisting_status"] == "inactive_observed"
    assert a.metadata_["delisting_evidence"]["silence_days"] > SPORADIC_GAP_FACTOR * a.metadata_["delisting_evidence"][
        "typical_gap_days"]


def test_an_instrument_trading_at_the_end_of_the_scan_has_no_delisting_fields(s):
    register_b3_instruments(s, Fake(), 2025, 2026, ["02"], 20)
    a = repo.get_asset_by_symbol(s, "LIVE3")
    assert a.is_active and a.delisted_at is None
    assert not {"delisting_status", "delisting_evidence", "delisting_inferred", "delisting_review"} & set(a.metadata_)


def test_typical_gap_is_unknown_with_fewer_than_two_recent_sessions():
    one = pd.DataFrame({"first_date": pd.to_datetime(["2026-01-02"]), "last_date": pd.to_datetime(["2026-01-02"]),
                        "sessions": [1]})
    assert _typical_gap_days(one) is None
    two = pd.DataFrame({"first_date": pd.to_datetime(["2025-01-02", "2026-01-02"]),
                        "last_date": pd.to_datetime(["2025-12-30", "2026-01-12"]), "sessions": [3, 1]})
    assert _typical_gap_days(two) == pytest.approx((date(2026, 1, 12) - date(2025, 1, 2)).days / 3)
