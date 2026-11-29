"""B3.6.6 phase 1 - Yahoo .SA events reconciled with the COTAHIST ESPECI markers (data/br_event_reconciliation.py).

Deterministic, no network, no database: synthetic bars with the real marker patterns of the gate (sections 4, 5, 11.2):
confirmed (onset / open window), date shift, no coverage (archive not held / no bar / no source), unconfirmed, marker
without a Yahoo event, the ITUB-like later bonus undone, EDJ, the ambiguous EB, the disputed values, a split without
price evidence, the warnings and the equivalence with ``B3CotahistProvider.marker_on_bar``. Tickers, ISINs and prices
are SYNTHETIC except where a real value of the gate is the point of the test (ITUB4 0.017136 x 1.03, BBAS3 0.10527)."""

import json
import math
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.data import br_event_reconciliation as br
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
from tests.unit.test_b3_cotahist import record

HELD = {2024, 2025, 2026}


def bars_from(spec: list[tuple[str, str, float]], start_open: float | None = None) -> list[br.Bar]:
    """[(yyyy-mm-dd, ESPECI, close)] -> marker bars (open = previous close unless the day carries a drop)."""
    rows = pd.DataFrame({"date": pd.to_datetime([d for d, _, _ in spec]), "especi": [e for _, e, _ in spec],
                         "open": [c for _, _, c in spec], "close": [c for _, _, c in spec]})
    return br.marker_bars(rows)


def sess(start: str, n: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, periods=n)]


def series(start: str, spec: list[tuple[int, str]], close: float = 20.0, drops: dict | None = None):
    days = sess(start, sum(n for n, _ in spec))
    out, i, c = [], 0, close
    for n, e in spec:
        for _ in range(n):
            if drops and days[i] in drops:
                c = c / drops[days[i]]
            out.append((days[i], e, c))
            i += 1
    return out


def cash(day: str, amount: float, key: str | None = None) -> br.ProviderEvent:
    d = date.fromisoformat(day)
    return br.ProviderEvent(key or f"embedded:cash_dividend:{d}", "cash_dividend", d, amount=amount, ledger_id=1)


def split(day: str, ratio: float) -> br.ProviderEvent:
    d = date.fromisoformat(day)
    return br.ProviderEvent(f"embedded:split:{d}", "split", d, ratio=ratio, ledger_id=2)


def run(events, bars, *, held=HELD, markers=(), window=None, symbol="SYNT3", ipe=None, **kw):
    out = br.reconcile_listing(asset_id=1, symbol=symbol, provider_id=10, marker_provider_id=20, events=list(events),
                               bars=bars, held=set(held), markers=list(markers), provider_window=window,
                               ipe_topics=ipe, **kw)
    return {r.event_key: r for r in out}


# --- classes

def test_confirmed_by_the_onset_and_inside_an_open_window():
    s = series("2024-03-01", [(5, "ON NM"), (8, "ON EJ NM"), (5, "ON NM")])
    b = bars_from(s)
    onset, inside = s[5][0], s[8][0]                 # a monthly-JCP-like second event inside the open EJ window
    r = run([cash(onset, 0.2), cash(inside, 0.1)], b)
    a, w = r[f"embedded:cash_dividend:{onset}"], r[f"embedded:cash_dividend:{inside}"]
    assert (a.reconciliation_class, a.evidence, a.event_kind) == ("confirmed", "onset", "jcp")
    assert (w.reconciliation_class, w.evidence) == ("confirmed", "open_window")     # never a "missing onset" rejection
    assert w.detail["window_onset"] == onset and w.marker_code == "EJ"


def test_date_shift_both_directions_and_no_bar_on_the_ex_date():
    s = series("2024-05-01", [(5, "ON NM"), (6, "ON ED NM"), (8, "ON NM"), (6, "ON EJ NM"), (6, "ON NM")])
    b = bars_from(s)
    early = s[4][0]                     # Yahoo one session BEFORE the ED onset (s[5])
    late = s[20][0]                     # Yahoo one session AFTER the EJ onset (s[19]); the onset is not claimed
    r = run([cash(early, 0.3), cash(late, 0.4)], b)
    e, l_ = r[f"embedded:cash_dividend:{early}"], r[f"embedded:cash_dividend:{late}"]
    assert (e.reconciliation_class, e.evidence, e.marker_date.isoformat()) == ("date_shift", "provider_before_marker",
                                                                               s[5][0])
    assert (l_.reconciliation_class, l_.evidence, l_.marker_date.isoformat()) == (
        "date_shift", "provider_after_marker_onset", s[19][0])
    assert e.event_kind == "dividend" and l_.event_kind == "jcp" and e.detail["sessions_apart"] == 1
    # an ex-date that is not a bar (a holiday in the bars): the next bar opens the marker -> shift; else no coverage
    gap = [x for i, x in enumerate(s) if i != 2]
    r2 = run([cash(s[2][0], 0.3)], bars_from(gap))
    x = r2[f"embedded:cash_dividend:{s[2][0]}"]
    assert (x.reconciliation_class, x.evidence) == ("not_covered", "no_bar_on_ex")   # the next bar is no onset
    gap2 = [x for i, x in enumerate(s) if i != 5]           # the ED window now opens on the next bar
    r3 = run([cash(s[5][0], 0.3)], bars_from(gap2))
    x = r3[f"embedded:cash_dividend:{s[5][0]}"]
    assert (x.reconciliation_class, x.evidence, x.marker_date.isoformat()) == (
        "date_shift", "no_bar_on_ex_marker_on_next_bar", s[6][0])


def test_a_claimed_onset_is_never_shared():
    s = series("2024-05-01", [(5, "ON NM"), (6, "ON ED NM"), (8, "ON NM")])
    b = bars_from(s)
    r = run([cash(s[5][0], 0.3), cash(s[4][0], 0.1)], b)     # one on the onset, one a session before it
    assert r[f"embedded:cash_dividend:{s[5][0]}"].reconciliation_class == "confirmed"
    assert r[f"embedded:cash_dividend:{s[4][0]}"].reconciliation_class == "unconfirmed"


def test_without_coverage_is_not_a_rejection():
    s = series("2024-01-02", [(5, "ON NM"), (6, "ON ED NM")])            # the instrument existed at coverage start
    b = bars_from(s)
    old = cash("2013-04-30", 0.78)
    r = run([old], b)
    assert (r[old.event_key].reconciliation_class, r[old.event_key].evidence) == ("not_covered", "archive_not_held")
    r = run([cash(s[5][0], 0.3)], b, has_source=False)
    assert next(iter(r.values())).evidence == "no_cotahist_source"
    r = run([cash(s[5][0], 0.3)], b, ambiguous=True)
    assert next(iter(r.values())).evidence == "cotahist_symbol_ambiguous"
    # the derived value exists whatever the class (the class says what backs the DATE)
    assert r[f"embedded:cash_dividend:{s[5][0]}"].derived_cash_amount == pytest.approx(0.3)


def test_unconfirmed_bar_without_marker_or_of_another_kind():
    s = series("2024-05-01", [(10, "ON NM"), (6, "ON EB NM"), (10, "ON NM")], drops={sess("2024-05-01", 11)[10]: 2.0})
    b = bars_from(s)
    r = run([cash(s[3][0], 0.2), cash(s[13][0], 0.2)], b)
    assert (r[f"embedded:cash_dividend:{s[3][0]}"].reconciliation_class,
            r[f"embedded:cash_dividend:{s[3][0]}"].evidence) == ("unconfirmed", "bar_without_marker")
    assert r[f"embedded:cash_dividend:{s[13][0]}"].evidence == "marker_of_other_kind"
    assert r[f"embedded:cash_dividend:{s[13][0]}"].event_kind == "cash_unknown"


def test_date_only_for_a_code_outside_the_table():
    s = series("2024-05-01", [(5, "ON NM"), (6, "ON EX NM"), (5, "ON NM")])
    r = run([cash(s[5][0], 0.4)], bars_from(s))
    x = next(iter(r.values()))
    assert (x.reconciliation_class, x.evidence, x.event_kind, x.marker_code) == ("date_only", "onset_unknown_code",
                                                                                  "cash_unknown", "EX")


def test_marker_without_yahoo_inside_the_provider_window_only():
    s = series("2024-05-01", [(5, "ON NM"), (6, "ON EDJ NM"), (5, "ON NM"), (4, "ON ES NM"), (3, "ON NM")])
    b = bars_from(s)
    d1, d2 = date.fromisoformat(s[5][0]), date.fromisoformat(s[16][0])
    markers = [br.MarkerEvent(f"marker:{d1}:EDJ:dividend", d1, "EDJ", "dividend", 7, "ON EDJ NM"),
               br.MarkerEvent(f"marker:{d1}:EDJ:jcp", d1, "EDJ", "jcp", 8, "ON EDJ NM"),
               br.MarkerEvent(f"marker:{d2}:ES:subscricao", d2, "ES", "subscricao", 9, "ON ES NM")]
    r = run([], b, markers=markers, window=(date(2024, 1, 1), date(2024, 12, 31)))
    assert {k: (v.reconciliation_class, v.evidence) for k, v in r.items()} == {
        f"marker:{d1}:EDJ:dividend": ("marker_without_yahoo", "no_provider_event_of_its_kind"),
        f"marker:{d1}:EDJ:jcp": ("marker_without_yahoo", "no_provider_event_of_its_kind"),
        f"marker:{d2}:ES:subscricao": ("marker_without_yahoo", "kind_not_reported_by_yahoo")}
    assert all(v.provider_id == 20 and v.corporate_action_id in (7, 8, 9) for v in r.values())
    # a Yahoo cash event on the EDJ onset explains BOTH components (Yahoo sums dividend + JCP); outside the window: none
    r = run([cash(s[5][0], 1.0)], b, markers=markers, window=(date(2024, 1, 1), date(2024, 12, 31)))
    assert set(r) == {f"embedded:cash_dividend:{d1}", f"marker:{d2}:ES:subscricao"}
    assert r[f"embedded:cash_dividend:{d1}"].event_kind == "dividend_or_jcp"          # EDJ: never split
    assert run([], b, markers=markers, window=(date(2025, 1, 1), date(2025, 12, 31))) == {}
    assert run([], b, markers=markers, window=None) == {}


# --- values

def test_itub_like_later_bonus_is_undone_and_its_factor_checked():
    """ITUB4 2025-12-01 (gate 5 finding 3): Yahoo 0.017136 = B3 0.01765 / 1.03; the 3% bonus of 2025-12-26 is too
    small to verify by price (inconclusive), the 10% bonus of 2025-03-18 is verified by the raw overnight drop."""
    days = sess("2025-03-10", 240)
    i_b10, i_jcp, i_b3 = days.index("2025-03-18"), days.index("2025-12-01"), days.index("2025-12-26")
    spec, c = [], 30.0
    for i, d in enumerate(days):
        if i == i_b10:
            c = c / 1.10
        if i == i_b3:
            c = c / 1.03
        e = "PN EB N1" if i_b10 <= i < i_b10 + 8 or i_b3 <= i < i_b3 + 8 else (
            "PN EJ N1" if i_jcp <= i < i_jcp + 8 else "PN N1")
        spec.append((d, e, c))
    b = bars_from(spec)
    r = run([cash("2025-12-01", 0.017136), split("2025-03-18", 1.10), split("2025-12-26", 1.03)], b)
    j = r["embedded:cash_dividend:2025-12-01"]
    assert j.reconciliation_class == "confirmed" and j.event_kind == "jcp"
    assert j.derived_cash_amount == pytest.approx(0.017136 * 1.03, rel=1e-12)
    assert abs(j.derived_cash_amount - 0.01765) < 1e-5                       # B3's value, to Yahoo's rounding
    assert j.field_status["derived_cash_amount"] == "derived" and "x 1.03 (2025-12-26 split" in j.detail["formula"]
    assert [s["price_check"] for s in j.detail["later_factors"]] == ["inconclusive_small_factor"]
    assert "later_factor_not_price_verified" in j.flags
    assert r["embedded:split:2025-03-18"].detail["price_check"]["verdict"] == "verified"
    assert r["embedded:split:2025-12-26"].detail["price_check"]["verdict"] == "inconclusive_small_factor"
    # the ledger's stored cash_amount is compared, never replaced
    ev = br.ProviderEvent("embedded:cash_dividend:2025-12-01", "cash_dividend", date(2025, 12, 1), amount=0.017136,
                          ledger_cash=0.017)
    assert "ledger_basis_differs" in run([ev, split("2025-12-26", 1.03)], b)[ev.event_key].flags


def test_split_without_price_evidence_taints_the_values_derived_through_it():
    """Audit M3: ``contradicted`` (-> ``split_without_price_evidence``) only when the price shows no jump AND the ex
    bar carries no B marker; with the marker the verdict is ``marker_confirms_price_inconclusive``."""
    s = series("2024-03-01", [(5, "ON NM"), (5, "ON EJ NM"), (20, "ON NM")])
    b = bars_from(s)                                     # flat prices and NO marker on the split's ex bar
    r = run([cash(s[5][0], 0.4), split(s[20][0], 2.0)], b)
    sp = r[f"embedded:split:{s[20][0]}"]
    assert sp.reconciliation_class == "unconfirmed" and sp.detail["price_check"]["verdict"] == "contradicted"
    assert "split_without_price_evidence" in sp.flags
    c = r[f"embedded:cash_dividend:{s[5][0]}"]
    assert c.derived_cash_amount == pytest.approx(0.8) and "derived_with_disputed_factor" in c.flags
    # the same flat prices with an EB marker on the bar: never concluded from the price alone
    s2 = series("2024-03-01", [(5, "ON NM"), (5, "ON EJ NM"), (10, "ON NM"), (8, "ON EB NM"), (5, "ON NM")])
    r2 = run([cash(s2[5][0], 0.4), split(s2[20][0], 2.0)], bars_from(s2))
    sp2 = r2[f"embedded:split:{s2[20][0]}"]
    assert sp2.reconciliation_class == "confirmed"
    assert sp2.detail["price_check"]["verdict"] == "marker_confirms_price_inconclusive"
    assert sp2.detail["price_check"]["price_verdict"] == "contradicted"
    assert "split_without_price_evidence" not in sp2.flags and "factor_price_unclear" in sp2.flags
    c2 = r2[f"embedded:cash_dividend:{s2[5][0]}"]
    assert "derived_with_disputed_factor" not in c2.flags and "later_factor_not_price_verified" in c2.flags
    # a jump of another size: mismatch without a marker, marker_confirms with one; a match is verified
    drop = {sess("2024-03-01", 4)[3]: 1.5}
    d = date.fromisoformat(sess("2024-03-01", 4)[3])
    assert br.factor_check(bars_from(series("2024-03-01", [(3, "ON NM"), (3, "ON NM")], drops=drop)), d,
                           2.0)["verdict"] == "mismatch"
    assert br.factor_check(bars_from(series("2024-03-01", [(3, "ON NM"), (3, "ON EB NM")], drops=drop)), d,
                           2.0)["verdict"] == "marker_confirms_price_inconclusive"
    assert br.factor_check(b, date(2023, 1, 2), 2.0)["verdict"] == "not_covered"


def test_itub4_2014_like_bonus_is_verified_by_the_proportional_tolerance():
    """ITUB4 2014-06-06 (``PN EDB N1``, +10% bonus): the raw overnight ratio 1.0559 is within 0.04 + 0.1 x ln 1.1 of
    the factor; the close-to-close ratio is checked too."""
    days = sess("2014-06-02", 6)
    spec = [(d, "PN EDB N1" if d >= "2014-06-06" else "PN N1", 30.0) for d in days]
    rows = pd.DataFrame({"date": pd.to_datetime([d for d, _, _ in spec]), "especi": [e for _, e, _ in spec],
                         "open": [30.0, 30.0, 30.0, 30.0, 30.0 / 1.0559, 28.0],
                         "close": [30.0, 30.0, 30.0, 30.0, 27.5, 28.0]})
    b = br.marker_bars(rows)
    chk = br.factor_check(b, date(2014, 6, 6), 1.1)
    assert chk["verdict"] == "verified" and set(chk["observed_ratio"]) == {"overnight", "close_to_close"}
    assert chk["tolerance_ln"] == pytest.approx(0.04 + 0.1 * math.log(1.1), abs=1e-6)


def test_flags_order_is_not_content_and_shifts_count_bvmf_sessions():
    a = br.ReconciliationRecord(1, 10, "k", None, date(2024, 1, 2), "cash_dividend", "confirmed", flags=["b", "a"])
    b = br.ReconciliationRecord(1, 10, "k", None, date(2024, 1, 2), "cash_dividend", "confirmed", flags=["a", "b"])
    assert a.record_hash() == b.record_hash()                                  # L1
    # L2: a session without a bar (illiquid day) still counts: the onset is 3 SESSIONS away, not 2
    s = series("2024-05-01", [(5, "ON NM"), (6, "ON ED NM"), (5, "ON NM")])
    gap = [x for i, x in enumerate(s) if i != 3]                               # no bar on s[3] (a real session)
    ev = cash(s[2][0], 0.3)
    assert run([ev], bars_from(gap))[ev.event_key].reconciliation_class == "date_shift"     # bars: 2 apart
    cal = [date.fromisoformat(d) for d, _, _ in s]
    x = run([ev], bars_from(gap), sessions=cal)[ev.event_key]
    assert x.reconciliation_class == "unconfirmed"                             # sessions: 3 apart


def test_dividend_and_split_on_the_same_ex_date_convention():
    """L5: the cash of a same-day pair is per share held BEFORE the split; total_return adds it to close x factor."""
    s = series("2024-03-01", [(5, "ON NM"), (5, "ON EDB NM"), (5, "ON NM")], close=10.0,
               drops={sess("2024-03-01", 6)[5]: 2.0})
    b = bars_from(s)
    r = run([cash(s[5][0], 0.5), split(s[5][0], 2.0)], b)
    c = r[f"embedded:cash_dividend:{s[5][0]}"]
    assert "same_day_split" in c.flags and c.derived_cash_amount == pytest.approx(0.5)
    assert "BEFORE the same-day split" in c.detail["same_day_split"]["convention"]
    assert r[f"embedded:split:{s[5][0]}"].reconciliation_class == "confirmed"
    d = date.fromisoformat(s[5][0])
    tr = br.total_return(b, [{"ex_date": d, "ratio": 2.0}, {"ex_date": d, "cash": 0.5}], date(2024, 3, 1),
                         date(2024, 3, 31))
    assert tr["total_return"] == pytest.approx((5.0 * 2.0 + 0.5) / 10.0 - 1.0)


def test_irrf_range_from_the_marker_kind():
    s = series("2024-03-01", [(10, "ON NM")], close=10.0)
    b = bars_from(s)
    d1, d2, d3 = (date.fromisoformat(s[i][0]) for i in (2, 4, 6))
    evs = [{"ex_date": d1, "cash": 1.0, "kind": "jcp"}, {"ex_date": d2, "cash": 1.0, "kind": "dividend"},
           {"ex_date": d3, "cash": 1.0, "kind": "dividend_or_jcp"}]
    r = br.irrf_range(b, evs, date(2024, 3, 1), date(2024, 3, 31))
    assert r["net_low"] < r["net_high"] < r["gross_total_return"]           # EDJ indeterminate -> a range
    only = br.irrf_range(b, evs[:2], date(2024, 3, 1), date(2024, 3, 31))
    assert only["net_low"] == pytest.approx(only["net_high"])                 # EJ / ED determinate
    assert only["gross_total_return"] - only["net_low"] == pytest.approx(0.15 * 1.0 / 10.0 * (1.1), rel=0.2)


def test_eb_is_ambiguous_without_ipe_evidence():
    s = series("2024-03-01", [(5, "ON NM"), (8, "ON EB NM"), (5, "ON NM")], drops={sess("2024-03-01", 6)[5]: 2.0})
    b = bars_from(s)
    ev = split(s[5][0], 2.0)
    assert run([ev], b)[ev.event_key].event_kind == "bonus_or_split"
    assert run([ev], b, ipe={ev.event_key: {"split"}})[ev.event_key].event_kind == "desdobramento"
    assert run([ev], b, ipe={ev.event_key: {"bonus"}})[ev.event_key].event_kind == "bonificacao"
    assert run([ev], b, ipe={ev.event_key: {"bonus", "split"}})[ev.event_key].event_kind == "bonus_or_split"
    assert run([ev], b, ipe={ev.event_key: {"cash"}})[ev.event_key].event_kind == "bonus_or_split"
    assert run([ev], b)[ev.event_key].detail["price_check"]["verdict"] == "verified"


def test_edj_and_the_other_combined_codes():
    for code, kind in (("EDJ", "dividend_or_jcp"), ("ERJ", "rendimento_or_jcp"), ("EDR", "dividend_or_rendimento"),
                       ("ED", "dividend"), ("ER", "rendimento"), ("EDB", "dividend")):
        s = series("2024-03-01", [(5, "ON NM"), (5, f"ON {code} NM"), (5, "ON NM")])
        assert run([cash(s[5][0], 0.4)], bars_from(s))[f"embedded:cash_dividend:{s[5][0]}"].event_kind == kind, code


def test_disputed_values_of_the_gate():
    s = series("2026-08-24", [(7, "ON NM"), (2, "ON ERJ NM"), (5, "ON EX NM")])
    assert s[7][0] == "2026-09-02"
    b = bars_from(s)
    r = run([cash("2026-09-02", 0.10527)], b, symbol="BBAS3")
    x = r["embedded:cash_dividend:2026-09-02"]
    assert x.reconciliation_class == "confirmed" and x.event_kind == "rendimento_or_jcp"
    assert "value_disputed" in x.flags and x.detail["dispute"]["reference"]["b3_rate_sum"] == 0.139776
    # Yahoo changed its amount since the review: the review does not apply as is
    y = run([cash("2026-09-02", 0.139776)], b, symbol="BBAS3")["embedded:cash_dividend:2026-09-02"]
    assert "value_disputed" not in y.flags and "dispute_value_changed" in y.flags
    # another listing with the same date is untouched
    assert not run([cash("2026-09-02", 0.10527)], b, symbol="SYNT3")["embedded:cash_dividend:2026-09-02"].flags


def test_the_dispute_table_is_pinned():
    assert br.DISPUTES_TABLE == "br_event_disputes_v1"
    assert br.disputes_sha256() == "adea206231f428e4f01dd5592954978cde9228b1daad635bc47f468fab2387ea"
    ids = {d.dispute_id for d in br.BR_EVENT_DISPUTES}
    assert ids == {"BBAS3-2026-09-02", "BBAS3-2026-02-24", "PETR4-2025-12-23", "PETR4-2005-09-01-split"}


def test_record_hash_is_stable_and_content_sensitive():
    s = series("2024-03-01", [(5, "ON NM"), (5, "ON EJ NM")])
    a = run([cash(s[5][0], 0.4)], bars_from(s))
    b = run([cash(s[5][0], 0.4)], bars_from(s))
    ra, rb = next(iter(a.values())), next(iter(b.values()))
    assert ra.record_hash() == rb.record_hash() and len(ra.record_hash()) == 64
    c = run([cash(s[5][0], 0.41)], bars_from(s))
    assert next(iter(c.values())).record_hash() != ra.record_hash()
    assert json.loads(json.dumps(ra.values(), default=str))["reconciliation_class"] == "confirmed"


# --- the same reading as marker_on_bar (held archives, no download)

def _zip(tmp_path, year, rows):
    lines = [f"00COTAHIST.{year}BOVESPA {year}0110".ljust(245)]
    for d, e, c in rows:
        lines.append(record(d, "SYNT3", especi=e, o=c, h=c, lo=c, avg=c, c=c, isin="BRSYNTACNOR3"))
    lines.append(f"99COTAHIST.{year}BOVESPA {year}0110".ljust(245))
    with zipfile.ZipFile(tmp_path / f"COTAHIST_A{year}.ZIP", "w") as z:
        z.writestr(f"COTAHIST_A{year}.TXT", "\r\n".join(lines) + "\r\n")


def test_held_rows_read_the_same_markers_as_marker_on_bar(tmp_path):
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2024-12-16", periods=20)]
    spec = ["ON NM"] * 5 + ["ON EJ NM"] * 4 + ["ON NM"] * 3 + ["ON EB NM"] * 4 + ["ON NM"] * 4
    for y in (2024, 2025):
        _zip(tmp_path, y, [(d, e, 2000 if i < 12 else 1000) for i, (d, e) in enumerate(zip(days, spec, strict=True))
                           if d[:4] == str(y)])
    p = B3CotahistProvider(cache_dir=tmp_path)
    p.cache_dir = tmp_path
    rows, errors, held = br.held_instrument_rows(p, ["SYNT3"])
    assert errors == {} and held == [2024, 2025]
    bars = br.instrument_bars(rows["SYNT3"], held)
    for b in bars:
        m = p.marker_on_bar("SYNT3", b.day)
        assert m["bar"] and m["code"] == b.code, b.day
    assert p.marker_on_bar("SYNT3", date(2023, 5, 2))["held"] is False
    # an onset in the first days of 2025 is dated (2024 is held), and the factor reads the raw drop
    ev = split(pd.Timestamp(days[12]).date().isoformat(), 2.0)
    r = run([ev], bars, held=set(held))
    assert r[ev.event_key].reconciliation_class == "confirmed"
    assert r[ev.event_key].detail["price_check"]["verdict"] == "verified"


# --- warnings (values cited, never applied) and the impact estimate

def _frame(recs: list[br.ReconciliationRecord], provider="yahoo") -> pd.DataFrame:
    rows = []
    for i, r in enumerate(recs):
        v = r.values()
        rows.append({**{c: v.get(c) for c in br.RECONCILIATION_COLUMNS if c in v}, "id": i + 1, "provider": provider,
                     "ex_date": r.ex_date.isoformat(),
                     "marker_date": r.marker_date.isoformat() if r.marker_date else None,
                     "field_status": json.dumps(v["field_status"]), "flags": json.dumps(v["flags"]),
                     "detail": json.dumps(v["detail"], default=str), "first_seen_at": "2026-10-22T00:00:00+00:00",
                     "superseded_at": None, "superseded_by": None})
    return pd.DataFrame(rows, columns=br.RECONCILIATION_COLUMNS)


def _bars(src: str) -> pd.DataFrame:
    idx = pd.bdate_range("2024-03-01", periods=40, tz="UTC", name="ts")
    df = pd.DataFrame({"open": 20.0, "high": 20.0, "low": 20.0, "close": 20.0, "adj_close": np.nan, "volume": 1e5,
                       "dividends": 0.0, "split_ratio": 1.0}, index=idx)
    df.attrs["source"] = {"provider": src}
    return df


def _ledger(records):
    return ca.to_frame([{**{c: getattr(r, c, None) for c in ca.LEDGER_COLUMNS}, "id": i, "asset_id": 1,
                         "record_hash": r.record_hash(), "first_seen_at": "2026-10-18T00:00:00+00:00",
                         "quality_flags": ca._flags(r, None)} for i, r in enumerate(records)])


def test_warnings_cite_values_and_flag_unconfirmed_events():
    s = series("2024-03-01", [(5, "ON NM"), (5, "ON EJ NM"), (5, "ON NM"), (5, "ON ED NM"), (20, "ON NM")])
    b = bars_from(s)
    d1, d2 = date.fromisoformat(s[5][0]), date.fromisoformat(s[15][0])
    markers = ca.marker_records([{"ex_date": d1, "code": "EJ", "especi": "ON EJ NM"},
                                 {"ex_date": d2, "code": "ED", "especi": "ON ED NM"}], "SYNT3")
    led = _ledger(markers)
    mk = [br.MarkerEvent(m.event_key, m.ex_date, "EJ" if m.ex_date == d1 else "ED", m.subtype, i)
          for i, m in enumerate(markers)]
    recs = list(run([cash(s[5][0], 0.25), cash(s[25][0], 0.1)], b, markers=mk,
                    window=(date(2024, 1, 1), date(2024, 12, 31))).values())
    recon = _frame(recs)
    start, end = date(2024, 3, 1), date(2024, 4, 30)
    raw0 = ca.run_warnings("SYNT3.B3", led, _bars("b3_cotahist"), currency="BRL", backfill=None, start=start, end=end)
    raw1 = ca.run_warnings("SYNT3.B3", led, _bars("b3_cotahist"), currency="BRL", backfill=None, start=start, end=end,
                           reconciliation=recon)
    (w0,), (w1,) = raw0, raw1
    assert w0["code"] == w1["code"] == "br_unadjusted_event_in_window"
    assert w1["message"].startswith(w0["message"])                     # the phase-0 text is kept as is
    assert f"{d1} 0.25 BRL jcp (confirmed)" in w1["message"] and "cited, NOT applied" in w1["message"]
    assert f"{d2} ED (dividend)" in w1["message"]                       # the marker without a Yahoo event
    # Yahoo bars: unconfirmed and marker-without-Yahoo warnings; without reconciliation rows nothing new
    y0 = ca.run_warnings("SYNT3", led, _bars("yahoo"), currency="BRL", backfill=None, start=start, end=end)
    y1 = ca.run_warnings("SYNT3", led, _bars("yahoo"), currency="BRL", backfill=None, start=start, end=end,
                         reconciliation=recon)
    assert y0 == []
    assert {w["code"] for w in y1} == {"br_event_unconfirmed", "br_marker_without_yahoo_event"}
    (u,) = [w for w in y1 if w["code"] == "br_event_unconfirmed"]
    assert f"{s[25][0]}" in u["message"] and "1 unconfirmed" in u["message"]
    assert {"br_event_unconfirmed", "br_marker_without_yahoo_event"} <= ca.RUN_WARNING_CODES
    assert "NOT CONFIRMED" in u["message"] and "DISPUTED" not in u["message"]
    # L4: a raw run whose period has no marker ONSET but known events still gets the clause
    d25 = date.fromisoformat(s[25][0])
    late = (d25, d25 + pd.Timedelta(days=5).to_pytimedelta())         # only the unconfirmed s[25] event is inside
    w = ca.run_warnings("SYNT3.B3", led, _bars("b3_cotahist"), currency="BRL", backfill=None, start=late[0],
                        end=late[1], reconciliation=recon)
    assert [x["code"] for x in w] == ["br_unadjusted_event_in_window"] and "marks no ex-event onset" in w[0]["message"]
    assert ca.run_warnings("SYNT3.B3", led, _bars("b3_cotahist"), currency="BRL", backfill=None, start=late[0],
                           end=late[1]) == []


def test_total_return_applies_events_on_their_raw_bar_only():
    s = series("2024-03-01", [(10, "ON NM")], close=10.0, drops={sess("2024-03-01", 10)[5]: 2.0})
    b = bars_from(s)
    d = date.fromisoformat(s[5][0])
    raw = br.total_return(b, [], date(2024, 3, 1), date(2024, 3, 31))
    adj = br.total_return(b, [{"ex_date": d, "ratio": 2.0}], date(2024, 3, 1), date(2024, 3, 31))
    assert raw["price_return"] == pytest.approx(-0.5) and adj["total_return"] == pytest.approx(0.0)
    cashed = br.total_return(b, [{"ex_date": d, "ratio": 2.0}, {"ex_date": date.fromisoformat(s[7][0]), "cash": 0.5}],
                             date(2024, 3, 1), date(2024, 3, 31))
    assert cashed["total_return"] == pytest.approx((5.0 + 0.5) / 5.0 - 1.0)
    miss = br.total_return(b, [{"ex_date": date(2024, 3, 9), "cash": 1.0}], date(2024, 3, 1), date(2024, 3, 31))
    assert miss["not_applied"] == ["2024-03-09"] and not math.isnan(miss["total_return"])


def test_old_archive_with_inconsistent_records_is_read_for_markers_never_for_bars(tmp_path):
    """User decision 2026-10-24 (A): the 2005 / 2006 / 2011 archives carry records whose close lies outside high-low;
    the bars path still refuses the file, the held-archive reader keeps the records flagged and never uses their
    prices as evidence."""
    from lmf_quant.core.enums import Frequency
    from lmf_quant.core.errors import ProviderError

    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2005-03-01", periods=6)]
    lines = ["00COTAHIST.2005BOVESPA 20050110".ljust(245)]
    for i, d in enumerate(days):
        c = 1000 if i != 3 else 1200                        # day 3: close above the high (as published)
        lines.append(record(d, "SYNT3", especi="ON EJ NM" if i >= 3 else "ON NM", o=1000, h=1000, lo=1000, avg=1000,
                            c=c, isin="BRSYNTACNOR3"))
    lines.append("99COTAHIST.2005BOVESPA 20050110".ljust(245))
    with zipfile.ZipFile(tmp_path / "COTAHIST_A2005.ZIP", "w") as z:
        z.writestr("COTAHIST_A2005.TXT", "\r\n".join(lines) + "\r\n")
    p = B3CotahistProvider(cache_dir=tmp_path)
    p.cache_dir = tmp_path
    p._stale = lambda path, year: not path.exists()  # noqa: SLF001 - no download in tests
    with pytest.raises(ProviderError, match="invalid OHLCV"):
        p.fetch_bars("SYNT3", Frequency.D1, date(2005, 3, 1), date(2005, 3, 31))
    f = p.held_year_frame(2005)
    assert f.attrs["parse"] == "lenient" and f.attrs["inconsistent_records"] == 1 and len(f) == 6
    rows, errors, held = br.held_instrument_rows(p, ["SYNT3"])
    bars = br.instrument_bars(rows["SYNT3"], held)
    bad = [b for b in bars if b.day == date.fromisoformat(f"{days[3][:4]}-{days[3][4:6]}-{days[3][6:]}")][0]
    assert bad.code == "EJ" and bad.close is None and bad.open is None        # the marker is read, the price is not
    assert p.marker_on_bar("SYNT3", bad.day)["code"] == "EJ"
    with pytest.raises(ProviderError, match="invalid OHLCV"):         # L5: the lenient read never reaches the bars
        p.fetch_bars("SYNT3", Frequency.D1, date(2005, 3, 1), date(2005, 3, 31))


def test_mixed_strict_and_lenient_years_keep_the_strict_prices():
    """v3 regression: concatenating a lenient year (column ``ohlc_inconsistent``) with strict years (no column -> NaN)
    must not drop the strict years' prices."""
    a = pd.DataFrame({"date": pd.to_datetime(["2005-03-01", "2005-03-02"]), "especi": ["ON NM", "ON NM"],
                      "open": [10.0, 10.0], "close": [10.0, 12.0], "ohlc_inconsistent": [False, True]})
    b = pd.DataFrame({"date": pd.to_datetime(["2006-03-01", "2006-03-02"]), "especi": ["ON NM", "ON EB NM"],
                      "open": [10.0, 5.0], "close": [10.0, 5.0]})
    bars = br.marker_bars(pd.concat([a, b], ignore_index=True))
    assert [x.close for x in bars] == [10.0, None, 10.0, 5.0]
    assert br.factor_check(bars, date(2006, 3, 2), 2.0)["verdict"] == "verified"


def test_a_reviewed_split_dispute_is_resolved_by_price_and_marker():
    """PETR4 2005-09-01 x4 (review: no price evidence); the held 2005 archive shows 130.00 -> 32.51 with ``PN EB``."""
    s = series("2005-08-25", [(5, "PN N1"), (5, "PN EB N1"), (5, "PN N1")], close=130.0,
               drops={sess("2005-08-25", 6)[5]: 4.0})
    assert s[5][0] == "2005-09-01"
    r = run([split("2005-09-01", 4.0), cash("2005-08-26", 1.0)], bars_from(s), held={2005}, symbol="PETR4")
    sp = r["embedded:split:2005-09-01"]
    assert "dispute_resolved_by_price" in sp.flags and "split_without_price_evidence" not in sp.flags
    assert "derived_with_disputed_factor" not in r["embedded:cash_dividend:2005-08-26"].flags


def test_predates_instrument_is_not_an_illiquid_day_and_mismatch_is_a_dispute():
    """Audit of A+B M2 / L1: an instrument whose first held bar is after the coverage start; a provider event before
    it is ``predates_instrument`` (a predecessor's history), never ``no_bar_on_ex``."""
    s = series("2010-03-01", [(5, "ON NM"), (5, "ON EJ NM"), (5, "ON NM")])
    b = bars_from(s)
    old, gap = cash("2008-05-02", 0.3), cash(s[2][0], 0.1)
    r = run([old, cash(s[5][0], 0.2)], b, held={2005, 2006, 2007, 2008, 2009, 2010})
    x = r[old.event_key]
    assert (x.reconciliation_class, x.evidence) == ("not_covered", "predates_instrument")
    assert "predates_instrument" in x.flags and x.detail["instrument_first_bar"] == "2010-03-01"
    # the instrument existed at the coverage start: an earlier event is just not covered
    b2 = bars_from(series("2010-01-04", [(5, "ON NM"), (5, "ON EJ NM")]))
    r2 = run([cash("2009-05-04", 0.3)], b2, held={2010})
    assert r2["embedded:cash_dividend:2009-05-04"].evidence == "archive_not_held"
    assert gap.ex_date == date.fromisoformat(s[2][0])
    assert {"factor_price_mismatch", "predates_instrument"} <= set(br.DISPUTE_FLAGS)
