"""rules_v8 (engine 0.15.0): the reconciled Brazilian event values on raw COTAHIST bars - the pure policy of
``backtest.br_events`` (which rows are applied and how), the canonical bars (no double application, same-day split
convention, JCP net of 15% IRRF, EDJ assumed JCP), the PIT of decisions (``usable_from``), the pinned tables and the rules
record. Every ticker, amount and date is SYNTHETIC."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest import br_events as be
from lmf_quant.backtest import corporate_events as ce
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.core.enums import PriceAdjustment
from lmf_quant.data import br_event_reconciliation as br
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data.adjustments import apply_price_adjustment
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.sources import cum_splits_after

DAYS = pd.bdate_range("2024-01-02", "2024-06-28", tz="UTC", name="ts")
T = datetime(2026, 10, 24, tzinfo=UTC)
SPLIT, JCP, DIV, EDJ = (pd.Timestamp(d, tz="UTC") for d in ("2024-04-16", "2024-03-08", "2024-05-14", "2024-02-20"))


def raw_bars() -> pd.DataFrame:
    c = 50 + np.arange(len(DAYS)) * 0.05
    c = np.where(DAYS < SPLIT, c, c / 2.0)
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": 1e5,
                       "dividends": 0.0, "split_ratio": 1.0}, index=DAYS)[BAR_COLUMNS]
    df.attrs["source"] = {"provider": "b3_cotahist"}
    return df


def row(ex, action="cash_dividend", cls="confirmed", kind="jcp", cash=0.2, ratio=None, flags=(), verdict=None,
        lid=None, marker=None, provider="yahoo", code=None, evidence="onset"):
    ex = pd.Timestamp(ex).date()
    if code is None:
        code = "EJ" if action == "cash_dividend" else "EB"
    return {"provider": provider, "reconciliation_class": cls, "ex_date": ex, "action_type": action,
            "event_key": f"embedded:{action}:{ex}", "event_kind": kind, "derived_cash_amount": cash if action ==
            "cash_dividend" else None, "derived_ratio": ratio, "flags": list(flags),
            "detail": {"price_check": {"verdict": verdict}} if verdict else {},
            "marker_date": marker if marker is not None else (ex if cls in ("confirmed", "date_only") else None),
            "marker_code": code, "corporate_action_id": lid, "evidence": evidence,
            "rule_version": be.RECONCILIATION_RULE}


def ledger(*recs, markers=()) -> pd.DataFrame:
    """Yahoo ledger records (ex, extra) and COTAHIST marker onsets (ex, code, subtype)."""
    base = {c: None for c in ca.LEDGER_COLUMNS}
    rows = []
    for k, (ex, code, sub) in enumerate(markers, start=1000):
        rows.append({**base, "id": k, "asset_id": 1, "provider": "b3_cotahist", "origin": "marker",
                     "event_key": f"marker:{ex}:{code}:{sub}", "action_type": "other", "subtype": sub,
                     "status": "announced", "ex_date": pd.Timestamp(ex).date(), "field_status": {}, "quality_flags": [],
                     "payload": {"code": code}, "lineage": {}, "external_ids": {}, "record_hash": f"m{k}",
                     "first_seen_at": datetime(2026, 1, 1, tzinfo=UTC)})
    for i, (ex, extra) in enumerate(recs, start=1):
        rows.append({**base, "id": i, "asset_id": 1, "provider": "yahoo", "origin": "embedded_bars",
                     "event_key": f"embedded:cash_dividend:{pd.Timestamp(ex).date()}", "action_type": "cash_dividend",
                     "status": "announced",
                     "ex_date": pd.Timestamp(ex).date(), "field_status": {}, "quality_flags": [], "payload": {},
                     "lineage": {}, "external_ids": {}, "record_hash": f"h{i}",
                     "first_seen_at": datetime(2026, 1, 1, tzinfo=UTC), **extra})
    return ca.to_frame(rows)


def test_confirmed_jcp_is_applied_net_and_dividend_gross():
    led = ledger((JCP, {}), (DIV, {}))
    p = be.plan([row(JCP, lid=1), row(DIV, kind="dividend", cash=0.3, lid=2)], led, raw_bars(), as_of=T)
    (j, d) = p.cash
    assert (j["treatment"], d["treatment"]) == ("jcp_net", "gross")
    assert j["net"] == pytest.approx(0.2 * 0.85) and d["net"] == pytest.approx(0.3)
    assert j["bar_date"] == JCP.date().isoformat() and not p.skipped


def test_edj_and_unknown_kinds_are_assumed_jcp_rendimento_gross_funds_always_gross():
    rows = [row(EDJ, kind="dividend_or_jcp", cash=1.0), row(JCP, kind="cash_mixed", cash=1.0),
            row(DIV, kind="rendimento", cash=1.0)]
    rows = [{**r, "flags": ["not_in_ledger"]} for r in rows]
    p = be.plan(rows, None, raw_bars(), as_of=T)
    assert [c["treatment"] for c in p.cash] == ["assumed_jcp_net", "assumed_jcp_net", "gross"]
    assert [c["net"] for c in p.cash] == pytest.approx([0.85, 0.85, 1.0])
    for it in ("FUND", "ETF"):                         # a fund quota (FII, FIAGRO, ETF) never pays JCP: gross
        f = be.plan(rows + [{**row(SPLIT, kind="jcp", cash=1.0), "flags": ["not_in_ledger"]}], None, raw_bars(), as_of=T,
                    instrument_type=it)
        assert {c["treatment"] for c in f.cash} == {"gross"} and [c["net"] for c in f.cash] == [1.0] * 4


@pytest.mark.parametrize("flag", be.SKIP_FLAGS)
def test_disputed_rows_are_never_applied(flag):
    p = be.plan([row(JCP, flags=[flag, "not_in_ledger"])], None, raw_bars(), as_of=T)
    assert not p.cash and p.skipped[0]["reason"] == "disputed"


def test_date_only_applied_only_on_its_own_ex_date_onset_marker_without_yahoo_listed():
    """User decision 2026-10-28: a ``date_only`` dividend (``EX`` OPENING on the Yahoo ex-date bar) is applied, warned;
    a date_only whose marker is not an onset on that bar is not; a marker without a Yahoo value is listed."""
    shifted = DAYS[DAYS.get_loc(DIV) + 1]
    rows = [row(JCP, cls="date_only", kind="cash_unknown", code="EX", evidence="onset_unknown_code"),
            row(EDJ, cls="date_only", kind="cash_unknown", code="EX", evidence="open_window"),
            row(DIV, cls="date_shift", marker=shifted.date()),
            row(SPLIT, cls="marker_without_yahoo", provider="b3_cotahist", code="ES")]
    p = be.plan([{**r, "flags": ["not_in_ledger"]} for r in rows], None, raw_bars(), as_of=T)
    assert [(x["ex_date"], x["reason"]) for x in p.skipped] == [(EDJ.date().isoformat(), "date_only"),
                                                                 (SPLIT.date().isoformat(), "marker_without_value")]
    (j, c) = p.cash
    assert j["class"] == "date_only" and j["bar_date"] == JCP.date().isoformat()
    assert j["treatment"] == "assumed_jcp_net" and p.record()["not_confirmed"] == 1
    assert c["bar_date"] == shifted.date().isoformat() and c["ex_date"] == DIV.date().isoformat()


def test_not_covered_needs_a_cash_marker_on_the_next_bar_unconfirmed_never():
    """Audit M3: a Yahoo ex-date without a bar is applied ONLY when the first bar after it opens a COTAHIST cash marker
    (applied there, kind from the marker); without the marker (auditor's nc.py: most cases) - not applied."""
    holiday = (DIV - pd.Timedelta(days=1)).date()           # a Monday ex-date with no bar (synthetic)
    bars = raw_bars().drop(index=[pd.Timestamp(holiday, tz="UTC")], errors="ignore")
    nxt = bars.index[bars.index > pd.Timestamp(holiday, tz="UTC")][0]
    rows = [row(JCP, cls="unconfirmed", kind="cash_unknown"),
            row(holiday, cls="not_covered", kind="cash_unknown", evidence="no_bar_on_ex"),
            row(EDJ, cls="not_covered", kind="cash_unknown", evidence="archive_not_held")]
    rows = [{**r, "flags": ["not_in_ledger"]} for r in rows]
    none = be.plan(rows, None, bars, as_of=T)
    assert not none.cash and [x["reason"] for x in none.skipped] == ["not_covered", "unconfirmed", "no_marker"]
    led = ledger(markers=[(nxt.date(), "EDJ", "dividend"), (nxt.date(), "EDJ", "jcp")])
    p = be.plan(rows, led, bars, as_of=T)
    (c,) = p.cash
    assert c["bar_date"] == nxt.date().isoformat() and c["kind"] == "dividend_or_jcp" and c["class"] == "not_covered"


def test_ledger_record_with_quality_flags_unsupported_or_not_current_is_not_applied():
    led = ledger((JCP, {"quality_flags": [{"code": "predates_instrument"}]}), (DIV, {"unsupported_reason": "x"}),
                 (EDJ, {"first_seen_at": datetime(2026, 12, 1, tzinfo=UTC)}))       # seen AFTER the run's instant
    p = be.plan([row(JCP, lid=1), row(DIV, lid=2), row(EDJ, lid=3), row(SPLIT, lid=None)], led, raw_bars(), as_of=T)
    assert [x["reason"] for x in p.skipped] == ["ledger_record_not_current", "ledger_record_flagged",   # by ex-date
                                                "ledger_record_missing", "ledger_record_flagged"]
    assert not p.cash


def test_event_before_the_first_bar_is_never_applied():
    p = be.plan([row("2023-11-01", flags=["not_in_ledger"], cls="not_covered")], None, raw_bars(), as_of=T)
    assert not p.cash and p.skipped[0]["reason"] == "before_first_bar"


@pytest.mark.parametrize("cls, code, ratio, applied", [
    ("confirmed", "EB", 2.0, True), ("confirmed", "EDB", 2.0, True),
    ("confirmed", "EX", 2.0, False),                     # a non-standard code never carries a factor (CGRA3 2025-12-23)
    ("unconfirmed", "EX", 2.0, False), ("date_only", "EX", 2.0, False), ("not_covered", None, 2.0, False),
    ("confirmed", "EB", 3.0, False)])                    # the raw price (a 2:1 drop) contradicts a x3 factor
def test_split_needs_a_b_or_g_marker_and_price_evidence(cls, code, ratio, applied):
    r = row(SPLIT, action="split", cls=cls, ratio=ratio, code=code or "", flags=["not_in_ledger"])
    p = be.plan([r], None, raw_bars(), as_of=T)
    assert bool(p.splits) is applied and bool(p.skipped) is not applied


def test_date_shifted_split_is_applied_on_the_marker_bar():
    """VLID3 2011 (audit M1): the Yahoo ex-date one session BEFORE the marker; the raw drop is on the marker's bar."""
    before = DAYS[DAYS.get_loc(SPLIT) - 1]
    r = row(before, action="split", cls="date_shift", ratio=2.0, marker=SPLIT.date(), flags=["not_in_ledger"])
    (sp,) = be.plan([r], None, raw_bars(), as_of=T).splits
    assert sp["bar_date"] == SPLIT.date().isoformat()


def test_dispute_resolved_by_price_applies_the_split():
    r = row(SPLIT, action="split", ratio=2.0, verdict="verified", flags=["dispute_resolved_by_price", "not_in_ledger"],
            cls="not_covered", code="")
    assert be.plan([r], None, raw_bars(), as_of=T).splits
    bad = row(SPLIT, action="split", ratio=2.0, verdict="verified",
              flags=["dispute_resolved_by_price", "split_without_price_evidence", "not_in_ledger"])
    assert be.plan([bad], None, raw_bars(), as_of=T).splits          # resolved: the review flag no longer blocks it


def test_cash_shifted_onto_a_split_bar_after_the_split_is_not_divided_again():
    """FRAS3 2014-04-15 (LOW): split ex 04-15 (EDB), Yahoo dividend ex 04-16 shifted onto the 04-15 bar - Yahoo's amount
    is per POST-split share (the split is before its ex-date): never divided by the factor again. A dividend whose
    Yahoo ex-date is BEFORE the split's, shifted onto it, is per old share: divided."""
    after = DAYS[DAYS.get_loc(SPLIT) + 1]
    before = DAYS[DAYS.get_loc(SPLIT) - 1]
    split = row(SPLIT, action="split", ratio=2.0)
    for ex, per_new in ((after, 0.3), (before, 0.15)):
        cash = row(ex, cls="date_shift", kind="dividend", cash=0.3, marker=SPLIT.date())
        p = be.plan([{**r, "flags": ["not_in_ledger"]} for r in (split, cash)], None, raw_bars(), as_of=T)
        assert be.canonical_bars(raw_bars(), p).loc[SPLIT, "dividends"] == pytest.approx(per_new)


def test_unexplained_markers_and_events_without_reconciliation_are_listed():
    """Audit H1: a marker no applied value explains (EDC spin-off component, a lone EX, a subscription) stays listed;
    a Yahoo ledger event without a reconciliation row is listed as not applied."""
    led = ledger((JCP, {"event_key": f"embedded:cash_dividend:{JCP.date()}"}),
                 (DIV, {"event_key": f"embedded:cash_dividend:{DIV.date()}"}),
                 markers=[(JCP, "EJ", "jcp"), (DIV, "EDC", "dividend"), (DIV, "EDC", "unknown"),
                          (EDJ, "EX", "unknown"), (SPLIT, "ES", "subscricao")])
    p = be.plan([row(JCP, lid=1)], led, raw_bars(), as_of=T)
    assert [x["reason"] for x in p.skipped] == ["no_reconciliation_row"]
    lone = {(m["ex_date"], m["subtype"]) for m in be.unexplained_markers(p)}
    assert lone == {(DIV.date().isoformat(), "dividend"), (DIV.date().isoformat(), "unknown"),
                    (EDJ.date().isoformat(), "unknown"), (SPLIT.date().isoformat(), "subscricao")}
    # an applied date_only value explains its own EX marker; a dividend applied on the EDC bar explains only the D
    led2 = ledger((DIV, {"event_key": f"embedded:cash_dividend:{DIV.date()}"}),
                  markers=[(DIV, "EDC", "dividend"), (DIV, "EDC", "unknown"), (EDJ, "EX", "unknown")])
    rows = [row(DIV, kind="dividend", lid=1), {**row(EDJ, cls="date_only", kind="cash_unknown", code="EX",
                                                     evidence="onset_unknown_code"), "flags": ["not_in_ledger"]}]
    q = be.plan(rows, led2, raw_bars(), as_of=T)
    assert {(m["ex_date"], m["subtype"]) for m in be.unexplained_markers(q)} == {(DIV.date().isoformat(), "unknown")}


def test_splits_known_only_without_a_split_not_applied():
    ok = be.plan([row(SPLIT, action="split", ratio=2.0, flags=["not_in_ledger"])], None, raw_bars(), as_of=T)
    assert be.splits_known(ok, DAYS[0].date(), DAYS[-1].date())
    bad = be.plan([row(SPLIT, action="split", ratio=2.0, code="EX", kind="bonus_or_split", flags=["not_in_ledger"])],
                  None, raw_bars(), as_of=T)
    assert not be.splits_known(bad, DAYS[0].date(), DAYS[-1].date())
    lone = be.plan([], ledger(markers=[(SPLIT, "EB", "bonus_or_split")]), raw_bars(), as_of=T)
    assert not be.splits_known(lone, DAYS[0].date(), DAYS[-1].date())


def test_decisions_use_gross_values_accounting_net():
    p = _plan_all()
    net, gross = be.canonical_bars(raw_bars(), p), be.canonical_bars(raw_bars(), p, gross=True)
    assert net.loc[JCP, "dividends"] == pytest.approx(0.2 * 0.85 / 2) and gross.loc[JCP, "dividends"] == pytest.approx(0.1)
    assert gross.attrs["br_event_values"]["basis"] == "gross"
    pd.testing.assert_series_equal(net["close"], gross["close"])


def _plan_all():
    rows = [row(JCP), row(DIV, kind="dividend", cash=0.15), row(SPLIT, action="split", ratio=2.0)]
    return be.plan([{**r, "flags": ["not_in_ledger"]} for r in rows], None, raw_bars(), as_of=T)


def test_canonical_bars_split_continuity_total_return_and_traded_price():
    raw = raw_bars()
    p = _plan_all()
    canon = be.canonical_bars(raw, p)
    assert raw["split_ratio"].eq(1.0).all() and raw["dividends"].eq(0.0).all()        # the raw frame is untouched
    assert canon.loc[SPLIT, "split_ratio"] == 2.0
    # the price actually traded is the raw close (split adjustment undone), the adjusted series has no -50% day
    sp = canon["split_ratio"][canon["split_ratio"] != 1.0]
    np.testing.assert_allclose(canon["close"] * cum_splits_after(canon.index, sp), raw["close"], rtol=1e-12)
    assert canon["close"].pct_change().min() > -0.05
    # dividends on the canonical (split-adjusted) basis: the JCP before the split per NEW share, net
    assert canon.loc[JCP, "dividends"] == pytest.approx(0.2 * 0.85 / 2.0)
    assert canon.loc[DIV, "dividends"] == pytest.approx(0.15)
    # total return = raw price return x the reinvested (net) cash, split neutral
    tr = apply_price_adjustment(canon, PriceAdjustment.TOTAL_RETURN).bars["close"]
    i, k, m = DAYS.get_loc(JCP), DAYS.get_loc(DIV), DAYS.get_loc(SPLIT)
    exp = (raw["close"].iloc[-1] * 2.0 / raw["close"].iloc[0]
           * (1 + 0.17 / raw["close"].iloc[i]) * (1 + 0.15 / raw["close"].iloc[k]))
    assert tr.iloc[-1] / tr.iloc[0] == pytest.approx(exp, rel=1e-12)
    assert m > 0 and canon.attrs["br_event_values"]["policy"] == be.POLICY_VERSION
    assert canon.attrs["source"] == {"provider": "b3_cotahist"}


def test_same_day_cash_and_split_cash_is_per_share_before_the_split():
    rows = [row(SPLIT, cash=1.0, kind="dividend"), row(SPLIT, action="split", ratio=2.0)]
    p = be.plan([{**r, "flags": ["not_in_ledger"]} for r in rows], None, raw_bars(), as_of=T)
    canon = be.canonical_bars(raw_bars(), p)
    assert canon.loc[SPLIT, "dividends"] == pytest.approx(0.5)      # 1.0 per old share = 0.5 per new share


def test_double_application_is_refused_and_the_guard_is_what_refuses_it(monkeypatch):
    canon = be.canonical_bars(raw_bars(), _plan_all())
    with pytest.raises(ValueError, match="I1"):
        be.canonical_bars(canon, _plan_all())                          # canonical bars already carry the events
    yahoo_like = raw_bars()
    yahoo_like.loc[JCP, "dividends"] = 0.1
    with pytest.raises(ValueError, match="I1"):
        be.canonical_bars(yahoo_like, _plan_all())
    # mutation: without the guard the second application halves the pre-split prices again (a fake 2x)
    monkeypatch.setattr(be, "check_raw", lambda bars: None)
    twice = be.canonical_bars(canon, _plan_all())
    assert twice["close"].iloc[0] == pytest.approx(canon["close"].iloc[0] / 2.0)
    assert not np.allclose(twice["close"], canon["close"])


def test_only_raw_cotahist_bars_are_eligible():
    from types import SimpleNamespace

    raw = raw_bars()
    assert be.is_raw_cotahist(SimpleNamespace(metadata_={"price_basis": "raw_unadjusted"}), raw)
    assert not be.is_raw_cotahist(SimpleNamespace(metadata_={}), raw)                       # a Yahoo .SA listing
    y = raw.copy()
    y.attrs["source"] = {"provider": "yahoo"}
    assert not be.is_raw_cotahist(SimpleNamespace(metadata_={"price_basis": "raw_unadjusted"}), y)


def _frame(rows_versions):
    recs = []
    for i, (cls, rule, seen, closed) in enumerate(rows_versions, start=1):
        recs.append({"id": i, "asset_id": 1, "provider": "yahoo", "event_key": "embedded:cash_dividend:2024-03-08",
                     "corporate_action_id": None, "ex_date": "2024-03-08", "action_type": "cash_dividend",
                     "rule_version": rule, "reconciliation_class": cls, "evidence": "onset", "marker_date": None,
                     "marker_code": None, "marker_especi": None, "event_kind": "jcp", "provider_amount": 0.2,
                     "derived_cash_amount": 0.2, "derived_ratio": None, "field_status": "{}",
                     "flags": '["not_in_ledger"]', "detail": "{}", "record_hash": f"h{i}", "first_seen_at": seen,
                     "superseded_at": closed, "superseded_by": None})
    return pd.DataFrame(recs, columns=br.RECONCILIATION_COLUMNS)


def test_rows_as_of_pin_the_rule_and_the_instant():
    f = _frame([("confirmed", "br_reconcile_v3", "2026-10-22T00:00:00+00:00", None),
                ("confirmed", be.RECONCILIATION_RULE, "2026-10-24T00:00:00+00:00", "2026-11-01T00:00:00+00:00"),
                ("date_only", be.RECONCILIATION_RULE, "2026-11-01T00:00:00+00:00", None)])
    (r,) = be.rows_as_of(f, T, be.RECONCILIATION_RULE)                  # the v4 row current at T
    assert r["reconciliation_class"] == "confirmed"
    (r2,) = be.rows_as_of(f, datetime(2026, 12, 1, tzinfo=UTC), be.RECONCILIATION_RULE)
    assert r2["reconciliation_class"] == "date_only"                   # a later instant sees the later version
    assert be.rows_as_of(f, datetime(2026, 10, 23, tzinfo=UTC), be.RECONCILIATION_RULE) == []   # only v3 then
    assert be.other_rule_rows(f, datetime(2026, 10, 23, tzinfo=UTC), be.RECONCILIATION_RULE) == 1


def test_decisions_see_a_value_from_its_usable_from_never_earlier():
    p = _plan_all()
    canon = be.canonical_bars(raw_bars(), p)
    usable = DAYS[DAYS.get_loc(JCP) + 3]                     # a (synthetic) knowledge row usable AFTER the bar
    kf = pd.DataFrame([{"provider": "yahoo", "event_key": f"embedded:cash_dividend:{JCP.date()}",
                        "ex_date": JCP.date().isoformat(), "rule_version": xr.KNOWLEDGE_RULE_V7,
                        "knowledge_basis": "cvm_ipe_decision_filing", "usable_from": usable.date().isoformat(),
                        "detail": '{"rule_revision": 3}', "superseded_at": None},
                       {"provider": "b3_cotahist", "event_key": "marker:x", "ex_date": DIV.date().isoformat(),
                        "rule_version": xr.KNOWLEDGE_RULE_V7, "knowledge_basis": "cvm_ipe_decision_filing",
                        "usable_from": "2025-01-01", "detail": '{"rule_revision": 3}', "superseded_at": None}])
    mapped = be.knowledge_for_bars(kf, p)
    assert set(mapped["provider"]) == {"b3_cotahist"} and len(mapped) == 1       # only the applied event's own row
    vis, st = ce.visible_dividends(canon, mapped, "b3_cotahist", accept=ce.DEFAULT_KNOWLEDGE_BASES + ("ex_bar_open",),
                                   rule_version=xr.KNOWLEDGE_RULE_V7, rule_revision=3)
    assert vis.loc[JCP] == 0.0 and vis.loc[usable] == pytest.approx(canon.loc[JCP, "dividends"])
    assert vis.loc[DIV] == pytest.approx(canon.loc[DIV, "dividends"])          # no row: from its bar (ex_bar_open)
    assert st["moved"] == [{"ex_date": JCP.date().isoformat(), "usable_from": usable.date().isoformat()}]
    assert vis.sum() == pytest.approx(canon["dividends"].sum())                # each value counted once


def test_schedule_inputs_carry_the_ledger_payment_date():
    led = ledger((JCP, {"payment_date": date(2024, 4, 30)}))
    p = be.plan([row(JCP, lid=1)], led, raw_bars(), as_of=T)
    canon = be.canonical_bars(raw_bars(), p)
    (x,) = be.added_for_schedule(p, canon)
    assert x["payment_date"] == date(2024, 4, 30) and x["ex_date"] == JCP.date()
    sched, missing = ce.payment_schedule(canon, None, None, foreign=[x])
    assert sched == {JCP.date(): [(1.0, date(2024, 4, 30))]} and missing == []


def test_pinned_tables_and_the_rules_record():
    assert br.disputes_sha256() == xr.BR_DISPUTES_SHA256_V8
    assert be.policy_sha256() == xr.BR_POLICY_SHA256_V8
    assert xr.BR_RECONCILIATION_RULE_V8 == be.RECONCILIATION_RULE and xr.BR_JCP_WITHHOLDING_V8 == str(be.JCP_WITHHOLDING)
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12      # V12; B4.2c; F0.3; C9: rules_v9 = rules_v8 + the calendar pin
    rec = xr.record(xr.RULES_V8)
    assert rec["br_disputes_sha256"] == xr.BR_DISPUTES_SHA256_V8 and rec["br_reconciliation_rule"] == "br_reconcile_v4"
    assert xr.version_of_record(rec) == xr.RULES_V8
    assert "br_event_values" not in xr.record(xr.RULES_V7) and not xr.br_event_values(xr.RULES_V7)
    with pytest.raises(ValueError, match="edited"):
        xr.version_of_record({**rec, "br_policy_sha256": "0" * 64})


def _holiday_bars():
    """Raw bars without the session before DIV (a Yahoo ex-date without trading) - synthetic."""
    hol = DAYS[DAYS.get_loc(DIV) - 1]
    return raw_bars().drop(index=[hol]), hol.date()


def test_one_applied_event_per_marker_best_class_wins():
    """Audit F1 (KLBN3 2010-04-27: 0.0594 applied twice): an event shifted onto a bar whose marker already backs a
    confirmed event is NOT applied (``marker_already_used``)."""
    bars, hol = _holiday_bars()
    led = ledger(markers=[(DIV, "ED", "dividend")])
    rows = [row(DIV, kind="dividend", cash=0.0594, code="ED"),
            row(hol, cls="not_covered", kind="cash_unknown", cash=0.0594, evidence="no_bar_on_ex")]
    p = be.plan([{**r, "flags": ["not_in_ledger"]} for r in rows], led, bars, as_of=T)
    (c,) = p.cash
    assert c["class"] == "confirmed" and [x["reason"] for x in p.skipped] == ["marker_already_used"]
    canon = be.canonical_bars(bars, p)
    assert canon.loc[DIV, "dividends"] == pytest.approx(0.0594) and canon["dividends"].sum() == pytest.approx(0.0594)


@pytest.mark.parametrize("second, applied, reasons", [(0.1, 1, ["marker_already_used"]),
                                                      (0.2, 0, ["conflicting_values", "conflicting_values"])])
def test_not_covered_ties_on_one_marker(second, applied, reasons):
    """Two not_covered events confirmed by the SAME next-bar marker: one when their values are equal (a duplicate),
    none when they differ (SOND5 / BRSR5 / SOND6 / BSLI4 patterns)."""
    bars, hol = _holiday_bars()
    hol2 = (DIV - pd.Timedelta(days=2)).date()                      # a Sunday: no bar either
    led = ledger(markers=[(DIV, "EJ", "jcp")])
    rows = [row(hol, cls="not_covered", kind="cash_unknown", cash=0.1, evidence="no_bar_on_ex"),
            row(hol2, cls="not_covered", kind="cash_unknown", cash=second, evidence="no_bar_on_ex")]
    rows[1]["event_key"] = "embedded:cash_dividend:other"
    p = be.plan([{**r, "flags": ["not_in_ledger"]} for r in rows], led, bars, as_of=T)
    assert len(p.cash) == applied and sorted(x["reason"] for x in p.skipped) == reasons
    assert len({c["bar"] for c in p.cash}) == len(p.cash)                       # never two values on one marker


def test_duplicate_split_rows_on_one_bar_apply_once():
    rows = [row(SPLIT, action="split", ratio=2.0), {**row(SPLIT, action="split", ratio=2.0),
                                                    "event_key": "embedded:split:dup"}]
    p = be.plan([{**r, "flags": ["not_in_ledger"]} for r in rows], None, raw_bars(), as_of=T)
    assert len(p.splits) == 1 and p.skipped[0]["reason"] == "marker_already_used"


@pytest.mark.parametrize("code, itype, applied", [("EX", "STOCK", True), ("ERS", "STOCK", False),
                                                  ("EA", None, False), ("EX", "FUND", False), ("ERA", "FUND", False),
                                                  ("EX", "ETF", False)])
def test_date_only_only_ex_code_of_shares(code, itype, applied):
    """Audit F3: the user's decision covers the dividends of shares (code EX, BBAS3); ERS / EA / ERA and any code of a
    fund quota (BDIF11 / BDIV11: amortisation, capital reduction) are not applied."""
    r = row(JCP, cls="date_only", kind="cash_unknown", code=code, evidence="onset_unknown_code", flags=["not_in_ledger"])
    p = be.plan([r], None, raw_bars(), as_of=T, instrument_type=itype)
    assert bool(p.cash) is applied and (applied or p.skipped[0]["reason"] == "date_only")
