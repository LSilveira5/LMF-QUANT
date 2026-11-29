"""B3.6.1 - corporate-actions contract: converters, validation (Phase H), hashing, reconciliation (I2), cross-source
comparison (I4), I1 guard, run warnings and the uniform provider method. No network, no database; every amount,
ticker and date is SYNTHETIC (Alpaca payloads mirror the field names observed on 2026-10-17)."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data.adjustments import ExRightEvent, apply_ex_right_events, split_adjust
from lmf_quant.data.providers.alpaca import AlpacaProvider, apply_actions
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.schema import BAR_COLUMNS

TODAY = date(2026, 10, 17)
DAYS = pd.bdate_range("2024-01-01", "2024-12-31", tz="UTC", name="ts")
LISTING = SimpleNamespace(currency="USD", listed_at=None, delisted_at=None)


def raw_bars(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(DAYS))))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan,
                         "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=DAYS)[BAR_COLUMNS]


def d(i: int) -> str:
    return DAYS[i].date().isoformat()


ACTIONS = {
    "cash_dividends": [
        {"id": "c1", "symbol": "SYNT", "rate": 0.5, "ex_date": d(20), "record_date": d(21), "payable_date": d(40),
         "process_date": d(40), "special": False, "foreign": False},
        {"id": "c2", "symbol": "SYNT", "rate": 0.25, "ex_date": d(150), "record_date": d(151),
         "payable_date": d(170), "process_date": d(170), "special": True, "foreign": False}],
    "forward_splits": [{"id": "s1", "symbol": "SYNT", "new_rate": 4, "old_rate": 1, "ex_date": d(100),
                        "record_date": d(95), "payable_date": d(99), "process_date": d(100)}],
    "spin_offs": [{"id": "p1", "source_symbol": "SYNT", "new_symbol": "SPIN", "source_rate": 1, "new_rate": 0.2,
                   "ex_date": d(200), "record_date": d(190), "process_date": d(200)}],
    "cash_mergers": [{"id": "m1", "acquirer_symbol": "SYNT", "acquiree_symbol": "TGT", "rate": 18,
                      "effective_date": d(120), "process_date": d(120)}],
}


def alpaca_bars() -> pd.DataFrame:
    """Raw bars + the actions, adjusted by the production path (``alpaca.apply_actions``)."""
    return apply_actions(raw_bars(), ACTIONS)[0]


# --- converters

def test_alpaca_records_normalize_applied_and_reported_kinds():
    recs = {r.event_key: r for r in ca.alpaca_records(ACTIONS, "SYNT", TODAY)}
    c1 = recs["alpaca:c1"]
    assert (c1.action_type, c1.cash_amount, c1.cash_currency, c1.knowledge_basis) == ("cash_dividend", 0.5, "USD",
                                                                                      "ex_date_fallback")
    assert c1.field_status["cash_currency"] == ca.DERIVED and c1.field_status["announcement_date"] == ca.NOT_PUBLISHED
    assert c1.field_status["ratio_new"] == ca.NOT_APPLICABLE and c1.field_status["record_date"] == ca.PROVIDED
    assert recs["alpaca:c2"].subtype == "special"
    s1 = recs["alpaca:s1"]
    assert (s1.action_type, s1.ratio()) == ("split", 4.0) and s1.unsupported_reason is None
    spin = recs["alpaca:p1"]
    assert spin.subtype == "parent" and "NOT applied" in spin.unsupported_reason
    merger = recs["alpaca:m1"]                    # SYNT is the ACQUIRER: its holders are not affected
    assert (merger.action_type, merger.subtype, merger.unsupported_reason) == ("merger", "acquirer", None)
    assert merger.ex_date == DAYS[120].date()     # effective date is the canonical event date
    target = ca.alpaca_records(ACTIONS, "TGT", TODAY)
    assert next(r for r in target if r.action_type == "merger").subtype == "acquiree"


def test_alpaca_status_is_derived_from_the_ex_date():
    fut = {"cash_dividends": [{"id": "f", "symbol": "SYNT", "rate": 1.0, "ex_date": "2026-12-01",
                               "process_date": "2026-12-15"}]}
    (r,) = ca.alpaca_records(fut, "SYNT", TODAY)
    assert r.status == "announced" and r.field_status["status"] == ca.DERIVED
    (r2,) = ca.alpaca_records(fut, "SYNT", date(2026, 12, 2))
    assert r2.status == "implemented" and r.record_hash() != r2.record_hash()


def test_sina_rows_bonus_cash_rights_announcement_and_b_shares():
    rows = [ExRightEvent(ex_date=pd.Timestamp("2024-06-03"), bonus=0.3, cash=0.5,
                         record_date=pd.Timestamp("2024-05-31"), announced=pd.Timestamp("2024-05-25")),
            ExRightEvent(ex_date=pd.Timestamp("2024-09-02"), rights=0.2, rights_price=5.0,
                         record_date=pd.Timestamp("2024-08-30"), announced=pd.Timestamp("2024-08-20"), kind="rights"),
            ExRightEvent(ex_date=pd.Timestamp("2024-09-02"), cash=0.1, announced=pd.Timestamp("2024-08-10"))]
    recs = {r.event_key: r for r in ca.sina_records(rows, "sh600000", "CNY")}
    bonus = recs["sina:dividend:2024-06-03:2024-05-25:1:bonus"]
    cash = recs["sina:dividend:2024-06-03:2024-05-25:1:cash"]
    assert (bonus.action_type, bonus.ratio(), bonus.knowledge_basis) == ("bonus_issue", 1.3, "announcement")
    assert (cash.cash_amount, cash.cash_currency, cash.tax_basis) == (0.5, "CNY", "gross")
    assert cash.announcement_date == date(2024, 5, 25) and cash.group == bonus.group
    rights = recs["sina:rights:2024-09-02:2024-08-20:1:rights"]
    assert "NOT applied" in rights.unsupported_reason          # rights on the same ex-date as a cash row
    b = ca.sina_records(rows[:1], "sh900901", "USD")             # B share: cash currency NOT VERIFIED
    bcash = next(r for r in b if r.action_type == "cash_dividend")
    assert bcash.cash_currency is None and "NOT VERIFIED" in bcash.unsupported_reason
    assert next(r for r in b if r.action_type == "bonus_issue").unsupported_reason is None


def test_embedded_records_normalize_split_adjusted_amounts_and_unknown_basis():
    bars = raw_bars()
    bars.loc[DAYS[20], "dividends"] = 1.0
    bars.loc[DAYS[100], "split_ratio"] = 2.0
    adj = split_adjust(bars)                                  # Yahoo-like: dividend split-adjusted (0.5)
    recs = {r.event_key: r for r in ca.embedded_records(adj, "yahoo", currency="GBP", price_scale=0.01)}
    div = recs[f"embedded:cash_dividend:{d(20)}"]
    assert div.delivered_amount == 0.5 and div.cash_amount == pytest.approx(0.01)   # 1.0 pence per share -> GBP
    assert div.delivered_basis == "split_adjusted_as_of_download"
    assert recs[f"embedded:split:{d(100)}"].ratio() == 2.0
    unknown = ca.embedded_records(adj, "yahoo", currency="GBP", basis_complete=False)
    assert unknown[0].cash_amount is None and unknown[0].field_status["cash_amount"] == ca.MISSING


def test_rescaled_history_is_not_a_revision_but_a_changed_amount_is():
    bars = raw_bars()
    bars.loc[DAYS[20], "dividends"] = 1.0
    before = ca.embedded_records(bars, "yahoo", currency="USD")[0]
    later = bars.copy()
    later.loc[DAYS[200], "split_ratio"] = 2.0
    after = next(r for r in ca.embedded_records(split_adjust(later), "yahoo", currency="USD")
                 if r.action_type == "cash_dividend")
    assert after.delivered_amount == 0.5 and after.record_hash() == before.record_hash()
    changed = bars.copy()
    changed.loc[DAYS[20], "dividends"] = 1.1
    assert ca.embedded_records(changed, "yahoo", currency="USD")[0].record_hash() != before.record_hash()


# --- validation (Phase H)

def _rec(key="k", **kw):
    base = {"provider": "alpaca", "origin": "dataset", "event_key": key, "action_type": "cash_dividend",
            "ex_date": date(2024, 3, 1), "cash_amount": 0.5, "cash_currency": "USD", "symbol": "SYNT"}
    return ca.CorporateActionRecord(**{**base, **kw})


def test_validation_rejects_critical_problems_deterministically():
    recs = [_rec("a", ex_date=None),                                                  # 13 missing critical date
            _rec("b", action_type="split", cash_amount=None, ratio_new=0.0, ratio_old=1.0),  # 14 invalid factor
            _rec("c", action_type="split", cash_amount=None, ratio_new=-2.0, ratio_old=1.0),
            _rec("d", cash_amount=-1.0),
            _rec("e", symbol="OTHER"),                                                # wrong listing
            _rec("f", ex_date=date(1999, 1, 1)),                                      # before the listing
            _rec("g", cash_amount=float("nan")),
            _rec("h", action_type="split", cash_amount=None)]
    listing = SimpleNamespace(currency="USD", listed_at=date(2010, 1, 4), delisted_at=None)
    ok, rej = ca.validate(recs, listing=listing, aliases={"SYNT"})
    assert ok == []
    assert {r["event_key"]: r["reason"] for r in rej} == {
        "a": "missing_ex_date", "b": "non_positive_factor", "c": "non_positive_factor", "d": "negative_cash",
        "e": "wrong_listing", "f": "outside_listing_bounds", "g": "non_finite_value", "h": "missing_factor"}
    assert ca.validate(list(reversed(recs)), listing=listing, aliases={"SYNT"})[1] == rej   # order-independent


def test_validation_duplicates_conflicts_flags_and_markers():
    # 8 / H2: the same event under two keys -> BOTH kept, the second flagged with the key of the first (never dropped);
    # the "special" subtype is ignored (TDG 2025-09-02 / F 2025-02-18 shape), other payment / process dates are not
    pay = {"record_date": date(2024, 3, 1), "payment_date": date(2024, 3, 15)}
    dup = [_rec("x1", payload={"process_date": "2024-03-15"}, **pay),
           _rec("x2", subtype="special", payload={"process_date": "2024-03-15"}, **pay)]
    ok, rej = ca.validate(dup, listing=LISTING)
    assert rej == [] and [r.event_key for r, _ in ok] == ["x1", "x2"]
    assert ok[0][1] == [] and ok[1][1][0]["code"] == "possible_duplicate" and ok[1][1][0]["of"] == "x1"
    other = [_rec("q1", payload={"process_date": "2024-03-15"}, **pay),          # QQQ 2022-09-19 shape
             _rec("q2", payload={"process_date": "2024-04-30"}, record_date=pay["record_date"],
                  payment_date=date(2024, 4, 30))]
    ok, _ = ca.validate(other, listing=LISTING)
    assert [f["code"] for f in ok[1][1]] == ["same_terms_other_payment"]
    same = [_rec("y"), _rec("y")]                        # identical copies of one key count once
    assert len(ca.validate(same, listing=LISTING)[0]) == 1
    conflict = [_rec("z", cash_amount=0.5), _rec("z", cash_amount=0.6)]     # neither chosen
    ok, rej = ca.validate(conflict, listing=LISTING)
    assert ok == [] and {r["reason"] for r in rej} == {"conflict_in_batch"}
    ok, _ = ca.validate([_rec("w", cash_currency="CAD", status="cancelled",
                              announcement_date=date(2024, 3, 5))], listing=LISTING)
    assert {f["code"] for f in ok[0][1]} == {"currency_differs_from_listing", "cancelled", "announcement_after_ex"}
    ok, _ = ca.validate([_rec("v", cash_currency=None)], listing=LISTING)
    assert {f["code"] for f in ok[0][1]} == {"currency_missing"}
    # a marker-only event (type known, no amount): accepted with its reason, flagged (future COTAHIST ESPECI)
    marker = _rec("m", provider="b3_cotahist", cash_amount=None, cash_currency=None, marker_only=True,
                  unsupported_reason="ex-dividend marker only: amount not published")
    ok, rej = ca.validate([marker, _rec("n", cash_amount=None, marker_only=True)], listing=LISTING)
    assert [r.event_key for r, _ in ok] == ["m"] and {f["code"] for f in ok[0][1]} == {"marker_only"}
    assert rej[0]["reason"] == "marker_without_reason"


# --- I1 / I2 / I4

def _rows(records, listing=LISTING):
    """Records as the ledger frame would give them back (current versions)."""
    frame = ca.to_frame([{**{c: getattr(r, c, None) for c in ca.LEDGER_COLUMNS}, "id": i, "asset_id": 1,
                          "record_hash": r.record_hash(), "first_seen_at": "2026-10-17T00:00:00+00:00",
                          "quality_flags": ca._flags(r, listing)} for i, r in enumerate(records)])
    return ca.reference_rows(frame, records[0].provider) if records else []


def test_reconcile_alpaca_bars_with_the_dataset_matches_and_detects_mutations():
    bars = alpaca_bars()
    rows = _rows(ca.alpaca_records(ACTIONS, "SYNT", TODAY))
    rep = ca.reconcile(bars, rows, provider="alpaca")
    assert not rep["divergent"] and rep["compared"] == 3 and rep["matches"] == 3
    # mutation 16: the ledger applied AGAIN over bars already on the provider basis -> every event diverges
    double = bars.copy()
    for r in rows:
        ts = pd.Timestamp(r["ex_date"], tz="UTC")
        if r["action_type"] == "cash_dividend":
            double.loc[ts, "dividends"] += r["cash_amount"]
        elif r["action_type"] == "split":
            double.loc[ts, "split_ratio"] *= r["ratio_new"]
    rep2 = ca.reconcile(double, rows, provider="alpaca")
    assert rep2["divergent"] and len(rep2["mismatches"]) == 3
    # mutation: an event of ANOTHER listing reaches the bars -> in the bars, not in the ledger
    other = bars.copy()
    other.loc[DAYS[60], "dividends"] = 0.4
    rep3 = ca.reconcile(other, rows, provider="alpaca")
    assert rep3["missing_in_ledger"] == [{"date": d(60), "kind": "dividends", "bars": 0.4}]
    # a dividend lost by the ingestion (the pre-B3.6.2 process-date window) -> in the ledger, not in the bars
    lost = bars.copy()
    lost.loc[DAYS[150], "dividends"] = 0.0
    assert ca.reconcile(lost, rows, provider="alpaca")["missing_in_bars"][0]["date"] == d(150)


def test_reconcile_a_run_window_uses_the_splits_after_it():
    bars = alpaca_bars()
    rows = _rows(ca.alpaca_records(ACTIONS, "SYNT", TODAY))
    head = bars.iloc[:90]                       # the run ends before the 4:1 split; stored dividends know it
    later = ca.later_split_product(rows, head.index[-1].date())
    assert later == 4.0
    assert not ca.reconcile(head, rows, provider="alpaca", later_splits=later)["divergent"]
    assert ca.reconcile(head, rows, provider="alpaca")["divergent"]       # without it the basis is wrong


def test_reconcile_sina_sequence_and_rights_against_the_own_adjustment():
    raw = raw_bars(3) * [1, 1, 1, 1, 1, 1, 0, 1]             # dividends / split columns zeroed by the factor
    raw["split_ratio"] = 1.0
    events = [ExRightEvent(ex_date=pd.Timestamp(DAYS[30].date()), bonus=0.5, cash=1.0,
                           announced=pd.Timestamp("2024-01-10")),
              ExRightEvent(ex_date=pd.Timestamp(DAYS[120].date()), rights=0.3, rights_price=40.0,
                           announced=pd.Timestamp("2024-04-01"), kind="rights")]
    adj, report = apply_ex_right_events(raw, events, tick=0.01)
    assert len(report["applied"]) == 2
    rows = _rows(ca.sina_records(events, "sh600000", "CNY"), SimpleNamespace(currency="CNY"))
    rep = ca.reconcile(adj, rows, provider="sina")
    assert not rep["divergent"] and rep["compared"] == 2, rep


def test_compare_sources_reports_and_never_merges():
    a = _rows(ca.alpaca_records(ACTIONS, "SYNT", TODAY))
    bars = alpaca_bars()
    y = _rows(ca.embedded_records(bars, "yahoo", currency="USD"))
    rep = ca.compare_sources(a, y)
    assert rep["agree"] == 3 and rep["differ"] == [] and rep["only_a"] == rep["only_b"] == []
    bars.loc[DAYS[20], "dividends"] *= 1.01
    rep2 = ca.compare_sources(a, _rows(ca.embedded_records(bars, "yahoo", currency="USD")))
    assert rep2["agree"] == 2 and rep2["differ"][0]["date"] == d(20)


def test_i1_guard_refuses_bars_on_the_provider_basis():
    ca.assert_not_reapplied("raw_unadjusted")
    for basis in ("provider", "model", None):
        with pytest.raises(ValueError, match="I1"):
            ca.assert_not_reapplied(basis)


# --- run warnings

def _ledger(records):
    return ca.to_frame([{**{c: getattr(r, c, None) for c in ca.LEDGER_COLUMNS}, "id": i, "asset_id": 1,
                         "record_hash": r.record_hash(), "first_seen_at": "2026-10-17T00:00:00+00:00",
                         "quality_flags": ca._flags(r, LISTING)} for i, r in enumerate(records)])


def test_run_warnings_unsupported_reconciliation_complement_and_none_when_not_read():
    bars = alpaca_bars()
    bars.attrs["source"] = {"provider": "alpaca", "role": "primary"}
    led = _ledger(ca.alpaca_records(ACTIONS, "SYNT", TODAY))
    w = ca.run_warnings("SYNT", led, bars, currency="USD", backfill=None, start=date(2024, 1, 1),
                        end=date(2024, 12, 31))
    assert [x["code"] for x in w] == ["unsupported_corporate_action"]
    assert "spin_off/parent" in w[0]["message"] and "STRONG" in w[0]["message"]
    early = ca.run_warnings("SYNT", led, bars, currency="USD", backfill=None, start=date(2024, 1, 1),
                            end=date(2024, 6, 30))
    assert early == []                                               # the spin-off is after the period
    assert ca.run_warnings("SYNT", None, bars, currency="USD", backfill=None, start=date(2024, 1, 1),
                           end=date(2024, 12, 31)) == []             # ledger not read (old snapshot)
    lost = bars.copy()
    lost.loc[DAYS[20], "dividends"] = 0.0
    w2 = ca.run_warnings("SYNT", led, lost, currency="USD", backfill=None, start=date(2024, 1, 1),
                         end=date(2024, 6, 30))
    assert [x["code"] for x in w2] == ["corporate_action_reconciliation"] and d(20) in w2[0]["message"]
    lost.attrs["complemented"] = [{"provider": "b3_cotahist", "filled": 1, "dates": [d(20)]}]
    w3 = ca.run_warnings("SYNT", led, lost, currency="USD", backfill=None, start=date(2024, 1, 1),
                         end=date(2024, 6, 30))
    assert [x["code"] for x in w3] == ["corporate_action_on_complemented_session"]   # not double-reported


def test_event_currency_converted_only_when_the_bars_carry_the_amount():
    bars = raw_bars()
    bars.loc[DAYS[20], "dividends"] = 0.3
    bars.attrs["source"] = {"provider": "alpaca"}
    led = _ledger([_rec("cad", ex_date=DAYS[20].date(), cash_currency="CAD", cash_amount=0.4,
                        unsupported_reason="cash in CAD, listing in USD: not applied")])
    w = ca.run_warnings("SYNT", led, bars, currency="USD", backfill=None, start=date(2024, 1, 1),
                        end=date(2024, 12, 31))
    assert {x["code"] for x in w} >= {"unsupported_corporate_action", "event_currency_converted"}


# --- the uniform provider method (B3.6.1)

def test_providers_without_events_answer_data_not_available(tmp_path):
    class NoEvents(DataProvider):
        code, name = "no_events", "No events"

        @property
        def capabilities(self):
            return ProviderCapabilities(native_frequencies={Frequency.D1: None})
    for p in (NoEvents(),):         # b3_cotahist answers its ESPECI markers since B3.6.6 phase 0
        with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
            p.fetch_corporate_actions("X", date(2024, 1, 1), date(2024, 12, 31))


def test_embedded_provider_derives_records_from_its_bars():
    class FakeYahoo(DataProvider):
        code, name = "yahoo", "Fake Yahoo"
        embedded_corporate_actions = True

        @property
        def capabilities(self):
            return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

        def fetch_bars(self, s, f, start, end):
            b = raw_bars()
            b.loc[DAYS[20], "dividends"] = 0.5
            b.attrs["provider_currency"] = "USD"
            return b
    batch = FakeYahoo().fetch_corporate_actions("SYNT", date(2024, 1, 1), date(2024, 12, 31))
    assert batch.origin == "embedded_bars" and len(batch.records) == 1
    assert batch.records[0].cash_amount is None            # 2024 is far from today: later splits unknown
    assert batch.records[0].delivered_amount == 0.5


def test_alpaca_queries_the_process_date_window_and_returns_records(monkeypatch):
    p = AlpacaProvider(key_id="k", secret="s", feed="iex", licence_check=False)
    seen = {}

    def pages(url, params):
        seen.update(params)
        yield {"corporate_actions": {"cash_dividends": [
            {"id": "late", "symbol": "SYNT", "rate": 0.7, "ex_date": "2024-03-22", "process_date": "2024-04-30"},
            {"id": "out", "symbol": "SYNT", "rate": 0.7, "ex_date": "2024-07-01", "process_date": "2024-07-20"}]},
            "next_page_token": None}
    monkeypatch.setattr(p, "_pages", pages)
    batch = p.fetch_corporate_actions("synt", date(2024, 1, 1), date(2024, 3, 31))
    assert (seen["start"], seen["end"]) == ("2023-12-02", "2024-07-29")     # -30 d / +120 d (process date)
    assert [r.event_key for r in batch.records] == ["alpaca:late"]          # filtered on the ex-date
    assert batch.window == (date(2024, 1, 1), date(2024, 3, 31)) and batch.origin == "dataset"


# --- audit 2026-10-17 regressions (each failed before its fix)

def _alpaca_api(actions: dict, closes: pd.DataFrame):
    """A fake Alpaca API: bars, and corporate actions FILTERED BY PROCESS DATE like the real endpoint."""
    def pages(url, params):
        if url.endswith("/v2/stocks/bars"):
            rows = [{"t": pd.Timestamp(ts.date()).tz_localize("America/New_York").tz_convert("UTC").isoformat(),
                     "o": c, "h": c, "l": c, "c": c, "v": 1000} for ts, c in closes["close"].items()]
            yield {"bars": {"SYNT": rows}, "next_page_token": None}
            return
        lo, hi = date.fromisoformat(params["start"]), date.fromisoformat(params["end"])
        yield {"corporate_actions": {k: [a for a in v if lo <= date.fromisoformat(a["process_date"]) <= hi]
                                     for k, v in actions.items()}, "next_page_token": None}
    return pages


def test_actions_v2_bars_apply_the_ledger_process_window_hrl_pattern(monkeypatch):
    # H3 (2026-10-17) kept the pre-B3.6 window for the bars (process date <= end + 30 d) and lost this dividend; the
    # user decided on 2026-10-18 to correct it (actions basis v2): the bars apply what the ledger records
    late = {"cash_dividends": [
        {"id": "ok", "symbol": "SYNT", "rate": 0.5, "ex_date": d(20), "process_date": d(30)},
        # processed 60 days after an ex-date at the END of the download (HRL 2026-10-13: processed 2026-11-16)
        {"id": "late", "symbol": "SYNT", "rate": 0.7, "ex_date": d(60), "process_date":
         (DAYS[60] + pd.Timedelta(days=60)).date().isoformat()}]}
    raw = raw_bars()
    start, end = DAYS[0].date(), DAYS[62].date()
    p = AlpacaProvider(key_id="k", secret="s", feed="iex", licence_check=False)
    monkeypatch.setattr(p, "_pages", _alpaca_api(late, raw.iloc[:63]))
    new = p.fetch_bars("SYNT", Frequency.D1, start, end)
    lo, hi = start - pd.Timedelta(days=30).to_pytimedelta(), end + pd.Timedelta(days=120).to_pytimedelta()
    every = {k: [a for a in v if start <= date.fromisoformat(a["ex_date"]) <= end] for k, v in late.items()}
    expected = apply_actions(raw.iloc[:63].assign(open=raw["close"], high=raw["close"], low=raw["close"],
                                                  volume=1000.0), every)[0]
    pd.testing.assert_frame_equal(new[BAR_COLUMNS], expected[BAR_COLUMNS], check_freq=False, check_names=False)
    assert new.loc[DAYS[60], "dividends"] == 0.7 and new.loc[DAYS[20], "dividends"] == 0.5
    batch = new.attrs["corporate_action_batches"][0]
    assert {r.event_key for r in batch.records} == {"alpaca:ok", "alpaca:late"}     # bars = ledger
    assert batch.process_window == (lo, hi)
    assert p.dataset_basis == "alpaca feed=iex actions=v2"
    assert new.attrs["provider_note"].startswith("alpaca feed=iex actions=v2, adjustment=raw")
    led = ca.to_frame([{**{c: getattr(r, c, None) for c in ca.LEDGER_COLUMNS}, "id": i, "asset_id": 1,
                        "record_hash": r.record_hash(), "first_seen_at": "2026-10-18T00:00:00+00:00",
                        "quality_flags": f} for i, (r, f) in enumerate(ca.validate(batch.records,
                                                                                    listing=LISTING)[0])])
    assert not ca.reconcile(new, ca.reference_rows(led, "alpaca"), provider="alpaca")["divergent"]


def test_m1_later_splits_are_the_bars_own_not_an_announced_one():
    bars = alpaca_bars()
    actions = {**ACTIONS, "forward_splits": ACTIONS["forward_splits"] + [
        {"id": "fut", "symbol": "SYNT", "new_rate": 3, "old_rate": 1, "ex_date": "2026-11-05",
         "process_date": "2026-11-05"}]}                                # SOXX 3:1 announced, not in the bars yet
    rows = _rows(ca.alpaca_records(actions, "SYNT", TODAY) + ca.embedded_records(bars, "alpaca", currency="USD"))
    allrows = ca._rows(_ledger(ca.alpaca_records(actions, "SYNT", TODAY)
                               + ca.embedded_records(bars, "alpaca", currency="USD")))
    head = bars.iloc[:90]
    assert ca.later_split_product(allrows, head.index[-1].date(), "alpaca") == 4.0      # not 12
    later = ca.later_split_product(allrows, head.index[-1].date(), "alpaca")
    assert not ca.reconcile(head, rows, provider="alpaca", later_splits=later)["divergent"]
    # without embedded records: only IMPLEMENTED dataset splits count
    ds = ca._rows(_ledger(ca.alpaca_records(actions, "SYNT", TODAY)))
    assert ca.later_split_product(ds, head.index[-1].date(), "alpaca") == 4.0


def test_h2_bars_summing_a_possible_duplicate_warn():
    twice = {"cash_dividends": [
        {"id": "a1", "symbol": "SYNT", "rate": 90.0, "ex_date": d(20), "record_date": d(20), "payable_date": d(28),
         "process_date": d(28), "special": False},
        {"id": "a2", "symbol": "SYNT", "rate": 90.0, "ex_date": d(20), "record_date": d(20), "payable_date": d(28),
         "process_date": d(28), "special": True}]}
    recs = ca.alpaca_records(twice, "SYNT", TODAY)
    led = ca.to_frame([{**{c: getattr(r, c, None) for c in ca.LEDGER_COLUMNS}, "id": i, "asset_id": 1,
                        "record_hash": r.record_hash(), "first_seen_at": "2026-10-17T00:00:00+00:00",
                        "quality_flags": f} for i, (r, f) in enumerate(ca.validate(recs, listing=LISTING)[0])])
    summed = apply_actions(raw_bars(), twice)[0]                     # the bars add both copies (TDG 2025-09-02)
    summed.attrs["source"] = {"provider": "alpaca"}
    rep = ca.reconcile(summed, ca.reference_rows(led, "alpaca"), provider="alpaca")
    assert rep["duplicates_summed"] and rep["mismatches"] == [] and rep["divergent"]
    w = ca.run_warnings("SYNT", led, summed, currency="USD", backfill=None, start=date(2024, 1, 1),
                        end=date(2024, 12, 31))
    assert [x["code"] for x in w] == ["possible_duplicate_corporate_action"]
    once = apply_actions(raw_bars(), {"cash_dividends": twice["cash_dividends"][:1]})[0]
    once.attrs["source"] = {"provider": "alpaca"}
    assert ca.run_warnings("SYNT", led, once, currency="USD", backfill=None, start=date(2024, 1, 1),
                           end=date(2024, 12, 31)) == []             # one copy in the bars: consistent


def test_low_rebased_incomplete_basis_is_not_a_revision_and_legacy_rows_compare_equal():
    bars = raw_bars()
    bars.loc[DAYS[20], "dividends"] = 1.0
    a = ca.embedded_records(bars, "yahoo", currency="USD", basis_complete=False)[0]
    rebased = bars.copy()
    rebased[["open", "high", "low", "close", "dividends"]] /= 4.0      # Yahoo re-scaled the history (split later)
    b = ca.embedded_records(rebased, "yahoo", currency="USD", basis_complete=False)[0]
    assert a.delivered_amount != b.delivered_amount and a.record_hash() == b.record_hash()
    legacy = ca.CorporateActionRecord(**{**a.__dict__, "payload": {}})          # a row of the first B3.6 version
    assert a.legacy_record_hash() == legacy.record_hash()


def test_low_stock_and_cash_merger_reads_cash_rate():
    (r,) = ca.alpaca_records({"stock_and_cash_mergers": [
        {"id": "sc", "acquiree_symbol": "SYNT", "acquirer_symbol": "BUYR", "acquirer_rate": 0.5,
         "acquiree_rate": 1, "cash_rate": 12.5, "effective_date": d(10), "process_date": d(10)}]}, "SYNT", TODAY)
    assert (r.cash_amount, r.subtype, r.ratio()) == (12.5, "acquiree", 0.5)


def _flagged_ledger(items: dict) -> pd.DataFrame:
    recs = ca.alpaca_records(items, "SYNT", TODAY)
    return ca.to_frame([{**{c: getattr(r, c, None) for c in ca.LEDGER_COLUMNS}, "id": i, "asset_id": 1,
                         "record_hash": r.record_hash(), "first_seen_at": "2026-10-17T00:00:00+00:00",
                         "quality_flags": f} for i, (r, f) in enumerate(ca.validate(recs, listing=LISTING)[0])])


def test_qqq_pattern_other_payment_date_summed_in_the_bars_warns():
    qqq = {"cash_dividends": [   # QQQ 2022-09-19: 0.51856 twice, paid 09-23 and 10-31 (two Alpaca ids)
        {"id": "q1", "symbol": "SYNT", "rate": 0.51856, "ex_date": d(20), "record_date": d(21), "payable_date": d(25),
         "process_date": d(25), "special": False},
        {"id": "q2", "symbol": "SYNT", "rate": 0.51856, "ex_date": d(20), "record_date": d(21), "payable_date": d(50),
         "process_date": d(50), "special": False}]}
    led = _flagged_ledger(qqq)
    summed = apply_actions(raw_bars(), qqq)[0]
    summed.attrs["source"] = {"provider": "alpaca"}
    w = ca.run_warnings("SYNT", led, summed, currency="USD", backfill=None, start=date(2024, 1, 1),
                        end=date(2024, 12, 31))
    assert [x["code"] for x in w] == ["possible_duplicate_corporate_action"]
    assert "another payment / process date" in w[0]["message"] and "HUMAN REVIEW" in w[0]["message"]
    once = apply_actions(raw_bars(), {"cash_dividends": qqq["cash_dividends"][:1]})[0]
    once.attrs["source"] = {"provider": "alpaca"}
    assert ca.run_warnings("SYNT", led, once, currency="USD", backfill=None, start=date(2024, 1, 1),
                           end=date(2024, 12, 31)) == []


def test_f_pattern_warning_says_it_may_be_legitimate():
    f = {"cash_dividends": [   # F 2025-02-18: 0.15 regular + 0.15 supplementary, identical fields but `special`
        {"id": "f1", "symbol": "SYNT", "rate": 0.15, "ex_date": d(20), "record_date": d(20), "payable_date": d(28),
         "process_date": d(28), "special": True},
        {"id": "f2", "symbol": "SYNT", "rate": 0.15, "ex_date": d(20), "record_date": d(20), "payable_date": d(28),
         "process_date": d(28), "special": False}]}
    led = _flagged_ledger(f)
    summed = apply_actions(raw_bars(), f)[0]
    summed.attrs["source"] = {"provider": "alpaca"}
    (w,) = ca.run_warnings("SYNT", led, summed, currency="USD", backfill=None, start=date(2024, 1, 1),
                           end=date(2024, 12, 31))
    assert w["code"] == "possible_duplicate_corporate_action"
    assert "regular + supplementary" in w["message"] and "HUMAN REVIEW" in w["message"]
