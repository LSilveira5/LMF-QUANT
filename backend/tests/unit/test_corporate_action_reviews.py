"""Reviewed Alpaca dividend copies (decision of the user 2026-10-18; data/corporate_action_reviews.py): a reviewed
duplicate is applied ONCE by the bars (actions basis v2) and flagged in the ledger, a reviewed legitimate pair keeps both
copies and stops warning, an unreviewed pair keeps both copies and warns, and a source answer that is not the reviewed
pair applies nothing. Payloads mirror the live Alpaca rows of 2026-10-18 (ids, CUSIPs, dates, rates); prices are
SYNTHETIC. No network, no database."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from lmf_quant.data import corporate_action_reviews as rvw
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data.providers.alpaca import ACTIONS_BASIS, apply_actions, apply_reviews
from lmf_quant.data.schema import BAR_COLUMNS

LISTING = SimpleNamespace(currency="USD", listed_at=None, delisted_at=None)
TODAY = date(2026, 10, 18)


def raw_bars(start: str, end: str) -> pd.DataFrame:
    days = pd.bdate_range(start, end, tz="UTC", name="ts")
    c = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.01, len(days))))
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": 1e5,
                         "dividends": 0.0, "split_ratio": 1.0}, index=days)[BAR_COLUMNS]


def div(i, sym, ex, rate, pay, cusip, special=False, record=None):
    return {"id": i, "symbol": sym, "rate": rate, "ex_date": ex, "record_date": record or ex, "payable_date": pay,
            "process_date": pay, "cusip": cusip, "special": special, "foreign": False}


TDG = [div("e86d8488-e01b-46c8-9ad7-d1c40997c83a", "TDG", "2025-09-02", 90, "2025-09-12", "893641100"),
       div("f9d7d660-bfba-4668-a5d4-9086fa9aefe9", "TDG", "2025-09-02", 90, "2025-09-12", "893641100", True)]
F = [div("70638c53-d35b-4195-b4f1-1793018526a9", "F", "2025-02-18", 0.15, "2025-03-03", "345370860", True),
     div("fdc9aab7-f66a-4dea-9bb5-a13beacfc271", "F", "2025-02-18", 0.15, "2025-03-03", "345370860")]
QQQ = [div("1966d92d-c3ae-4da1-8daa-483789298533", "QQQ", "2022-09-19", 0.51856, "2022-10-31", "46090E103",
           record="2022-09-20"),
       div("d0409c14-2b32-4cdb-9d5d-57a8a9a0818f", "QQQ", "2022-09-19", 0.51856, "2022-09-23", "46090E103",
           record="2022-09-20")]
FRT = [div("2d8749e1-1418-4eaa-b372-533659619630", "FRT", "2020-12-31", 1.06, "2021-01-15", "313747206",
           record="2021-01-04"),
       div("94795066-229c-4350-ba2e-2240e24427c5", "FRT", "2020-12-31", 1.06, "2021-01-15", "313745101",
           record="2021-01-04")]


def ledger(items: list[dict], sym: str) -> pd.DataFrame:
    recs = ca.alpaca_records({"cash_dividends": items}, sym, TODAY)
    return ca.to_frame([{**{c: getattr(r, c, None) for c in ca.LEDGER_COLUMNS}, "id": i, "asset_id": 1,
                         "record_hash": r.record_hash(), "first_seen_at": "2026-10-18T00:00:00+00:00",
                         "quality_flags": f} for i, (r, f) in enumerate(ca.validate(recs, listing=LISTING)[0])])


def flags(items: list[dict], sym: str) -> dict[str, list[str]]:
    recs = ca.alpaca_records({"cash_dividends": items}, sym, TODAY)
    return {r.event_key: [f["code"] for f in fl] for r, fl in ca.validate(recs, listing=LISTING)[0]}


def bars_with(items: list[dict], sym: str, start: str, end: str, reviewed: bool = True) -> pd.DataFrame:
    actions = {"cash_dividends": items}
    if reviewed:
        actions, _ = apply_reviews(actions, sym)
    b = apply_actions(raw_bars(start, end), actions)[0]
    b.attrs["source"] = {"provider": "alpaca", "role": "primary"}
    return b


def warn(sym, items, b, start, end):
    return ca.run_warnings(sym, ledger(items, sym), b, currency="USD", backfill=None, start=date.fromisoformat(start),
                           end=date.fromisoformat(end))


def test_the_review_table_is_pinned_and_part_of_the_actions_basis():
    # a change of the table changes stored bars: it needs a new table version AND a new ACTIONS_BASIS token
    assert rvw.REVIEW_TABLE == "alpaca_dividend_reviews_v1" and ACTIONS_BASIS == "actions=v2"
    assert rvw.table_sha256() == "e789683bead18b9f32645a44b03d6a3f147ae6278b4807247201add8d519cedc"
    assert len({r.review_id for r in rvw.REVIEWS}) == len(rvw.REVIEWS) == 21
    assert {r.verdict for r in rvw.REVIEWS if r.symbol == "F"} == {rvw.LEGITIMATE}
    assert all(r.not_applied for r in rvw.REVIEWS if r.verdict == rvw.DUPLICATE)
    assert all(len(r.alpaca_ids) == 2 and r.evidence and r.decided_by for r in rvw.REVIEWS)


def test_tdg_reviewed_duplicate_is_applied_once_flagged_and_stops_warning():
    b = bars_with(TDG, "TDG", "2025-08-01", "2025-10-31")
    assert b.loc[pd.Timestamp("2025-09-02", tz="UTC"), "dividends"] == 90.0           # was 180 (actions basis v1)
    _, notes = apply_reviews({"cash_dividends": TDG}, "TDG")
    assert "reviewed duplicate TDG-2025-09-02" in notes[0] and "e86d8488" in notes[0]
    fl = flags(TDG, "TDG")
    assert fl == {"alpaca:e86d8488-e01b-46c8-9ad7-d1c40997c83a": ["reviewed_duplicate"],
                  "alpaca:f9d7d660-bfba-4668-a5d4-9086fa9aefe9": ["reviewed_kept"]}
    assert warn("TDG", TDG, b, "2025-08-01", "2025-10-31") == []
    # bars stored BEFORE the correction (both copies summed) warn with the review, not as an unverified case
    old = bars_with(TDG, "TDG", "2025-08-01", "2025-10-31", reviewed=False)
    (w,) = warn("TDG", TDG, old, "2025-08-01", "2025-10-31")
    assert w["code"] == "duplicate_corporate_action_in_bars" and "TDG-2025-09-02" in w["message"]
    assert "HUMAN REVIEW" not in w["message"]


def test_f_reviewed_legitimate_pair_keeps_both_copies_and_stops_warning():
    b = bars_with(F, "F", "2025-01-02", "2025-03-31")
    assert np.isclose(b.loc[pd.Timestamp("2025-02-18", tz="UTC"), "dividends"], 0.30)  # unchanged: both applied
    assert set(sum(flags(F, "F").values(), [])) == {"reviewed_legitimate"}
    assert warn("F", F, b, "2025-01-02", "2025-03-31") == []                           # was possible_duplicate


def test_qqq_other_payment_date_and_frt_cusip_change_applied_once():
    q = bars_with(QQQ, "QQQ", "2022-08-01", "2022-10-31")
    assert q.loc[pd.Timestamp("2022-09-19", tz="UTC"), "dividends"] == 0.51856
    assert flags(QQQ, "QQQ")["alpaca:d0409c14-2b32-4cdb-9d5d-57a8a9a0818f"] == ["reviewed_duplicate"]
    assert warn("QQQ", QQQ, q, "2022-08-01", "2022-10-31") == []
    f = bars_with(FRT, "FRT", "2020-12-01", "2021-01-29")
    assert f.loc[pd.Timestamp("2020-12-31", tz="UTC"), "dividends"] == 1.06
    assert flags(FRT, "FRT")["alpaca:94795066-229c-4350-ba2e-2240e24427c5"] == ["reviewed_duplicate"]
    assert warn("FRT", FRT, f, "2020-12-01", "2021-01-29") == []


def test_an_answer_that_is_not_the_reviewed_pair_applies_nothing_and_still_warns():
    third = [*TDG, {**TDG[0], "id": "zzz-third-copy"}]            # the source changed: three copies
    kept, notes = apply_reviews({"cash_dividends": third}, "TDG")
    assert len(kept["cash_dividends"]) == 3 and "NOT applicable" in notes[0]
    assert all(code in ("possible_duplicate", "same_terms_other_payment") or code == []
               for codes in flags(third, "TDG").values() for code in codes)
    moved = [TDG[0], {**TDG[1], "special": False}]                # no copy matches `not_applied` uniquely
    assert len(apply_reviews({"cash_dividends": moved}, "TDG")[0]["cash_dividends"]) == 2
    other = [{**x, "symbol": "SYNT"} for x in TDG]                  # same shape, another listing: never reviewed
    b = bars_with(other, "SYNT", "2025-08-01", "2025-10-31")
    assert b.loc[pd.Timestamp("2025-09-02", tz="UTC"), "dividends"] == 180.0
    (w,) = warn("SYNT", other, b, "2025-08-01", "2025-10-31")
    assert w["code"] == "possible_duplicate_corporate_action" and "HUMAN REVIEW" in w["message"]
    kept, notes = apply_reviews({"cash_dividends": TDG[:1]}, "TDG")  # one copy: nothing dropped, the fact noted
    assert kept == {"cash_dividends": TDG[:1]} and "has 1 copy of 90" in notes[0]
    assert "has 3 copies" in apply_reviews({"cash_dividends": third}, "TDG")[1][0]


def test_events_with_another_counterpart_are_not_duplicates():
    # CHTR 2026-08-19 (three acquirees LBRDA / LBRDK / LBRDB), PGR 2021-06-01 (PTVCA / PTVCB), IR 2020-03-02 renames
    mergers = {"stock_mergers": [
        {"id": f"m{k}", "acquirer_symbol": "CHTR", "acquiree_symbol": k, "acquirer_rate": 0.236, "acquiree_rate": 1,
         "effective_date": "2026-08-19", "payable_date": "2026-08-20", "process_date": "2026-08-20"}
        for k in ("LBRDA", "LBRDK")]}
    ok, _ = ca.validate(ca.alpaca_records(mergers, "CHTR", TODAY), listing=LISTING)
    assert [f for _, f in ok] == [[], []]
    names = {"name_changes": [
        {"id": "n1", "old_symbol": "IR", "new_symbol": "TT", "process_date": "2020-03-02"},
        {"id": "n2", "old_symbol": "GDI", "new_symbol": "IR", "process_date": "2020-03-02"}]}
    ok, _ = ca.validate(ca.alpaca_records(names, "IR", TODAY), listing=LISTING)
    assert [f for _, f in ok] == [[], []]
    same = {"stock_mergers": [dict(mergers["stock_mergers"][0], id="a"), dict(mergers["stock_mergers"][0], id="b")]}
    ok, _ = ca.validate(ca.alpaca_records(same, "CHTR", TODAY), listing=LISTING)
    assert ok[1][1][0]["code"] == "possible_duplicate"                # same counterpart: still flagged
