"""rules_v8 (engine 0.15.0, decision of the user 2026-10-24): the reconciled Brazilian event VALUES applied to RAW B3
COTAHIST bars - pure functions, no I/O. The runner (``BacktestRunner._br_values``) reads the inputs (the listing's
reconciliation frame, ``data.br_event_reconciliation``, and its ledger) and passes the output on as an ACCOUNTING copy of
the bars (the stored frame, the dataset hash and the data-quality checks keep the raw bars).

Which bars
----------
Only a listing whose run bars ARE the raw COTAHIST ones (``price_basis`` ``raw_unadjusted`` and bars of provider
``b3_cotahist``: a COTAHIST primary, or the ``<SYM>.B3`` alias of a Yahoo-priced listing). A listing priced by Yahoo
``.SA`` (bars already carrying Yahoo's dividends and splits) never receives these events (I1: no double application;
``check_raw`` raises when the bars already carry a dividend or a split step).

Which rows (``POLICY``, version ``br_values_v2``, SHA-256 pinned in ``execution_rules``)
---------------------------------------------------------------------------------------------
The CURRENT rows of the pinned reconciliation rule (``br_reconcile_v4``; rows of another rule are never read) at the
run's event instant (``rows_as_of``: versions first seen by then and not closed by then - the instant is the run's
knowledge instant, recorded and replayed), provider events only (``yahoo``). ``br_values_v1`` (the first version) was
corrected IN PLACE after the independent audit of 2026-10-28 into ``br_values_v2`` and after its re-verification of
2026-10-29 into ``br_values_v3`` - no run under v1 / v2 was ever recorded.

* cash (``derived_cash_amount`` = per share held ON the ex-date, Yahoo's later split factors undone):
  ``confirmed`` (onset or open window) -> the ex-date bar; ``date_shift`` -> the bar of the COTAHIST MARKER
  (``marker_date``: the raw price drops there - the date B3 published for the event); ``date_only`` (a marker code
  outside the official table OPENS on the Yahoo ex-date bar itself: ``marker_date`` = ex-date, evidence
  ``onset_unknown_code``) -> the ex-date bar, with the warning ``br_event_not_confirmed`` - ONLY the code ``EX`` of a
  listing that is not a fund quota (decision of the user 2026-10-28: the dividends of shares, the BBAS3 semi-annual
  ``EX``; ``ERS`` / ``EA`` / ``ERA``... of funds - amortisation, capital reduction - are not applied); ``not_covered`` / ``no_bar_on_ex`` (the Yahoo ex-date has no bar)
  -> ONLY when the first bar after it (at most ``MAX_NEXT_BAR_DAYS`` later) carries a COTAHIST cash marker ONSET in the
  ledger (it is then a date shift: applied on that bar, kind from the marker, warning ``br_event_not_confirmed``);
  without that marker, and for ``unconfirmed`` (the ex-date bar EXISTS without a compatible marker) -> NOT applied;
* split / bonus / reverse split (``derived_ratio``): ONLY (a) when the bar of application - the ex-date bar
  (``confirmed``) or the marker's bar (``date_shift``) - carries a marker code with ``B`` (split / bonus) or ``G``
  (grupamento) (never ``EX`` / unknown) AND the raw price on that bar does not contradict the factor (``price_evidence``:
  overnight or close-to-close move within the reconciliation's tolerance, or a factor too small to see), or (b) a
  reviewed dispute ``dispute_resolved_by_price`` (PETR4 2005-09-01 x4); every other split -> NOT applied;
* ONE applied event per marker (audit F1, 2026-10-29: KLBN3 2010-04-27 had the same 0.0594 twice): the events landing
  on one bar for one family (cash / split) are ranked ``confirmed`` > ``date_shift`` > ``date_only`` > ``not_covered``;
  only the best rank is applied; several of that rank -> one when their values are equal (a duplicate), none when they
  differ; the others are listed (``marker_already_used`` / ``conflicting_values``);
* never applied (warning ``br_event_not_applied``): a row with a dispute flag (``SKIP_FLAGS``), a row whose ledger record
  is not current at the instant, is cancelled, carries ``quality_flags`` or an ``unsupported_reason``, an event dated
  before the first bar of the run's bars (a predecessor's history - defensive) or without a previous bar; and the run
  also LISTS what has no value at all: ``marker_without_yahoo`` rows and Yahoo ledger events without a reconciliation
  row. ``unexplained_markers``: every COTAHIST marker onset that no applied value explains keeps the STRONG warning
  ``br_unadjusted_event_in_window`` (the raw price falls there uncompensated: a spin-off ``EDC``, a lone ``EX``...).

Tax (``JCP_WITHHOLDING`` = 15% IRRF), for the ACCOUNTING (cash a holder actually receives) only: kind ``jcp`` (EJ) -> NET
(x 0.85); ``dividend`` (ED, exempt) -> gross; an indeterminate kind that may be JCP (``dividend_or_jcp`` EDJ,
``rendimento_or_jcp``, ``cash_mixed``, ``cash_unknown``) -> treated as JCP, net (conservative), warning
``br_dividend_or_jcp_assumed_jcp``; ``rendimento`` / ``dividend_or_rendimento`` -> GROSS (no withholding rule in the
project, NOT VERIFIED per holder type); a fund quota (instrument type ``FUND`` / ``ETF``: FII, FIAGRO, ETF) never pays
JCP -> every distribution GROSS. DECISIONS (price signals, ``dividend_yield`` / carry, valuation) use the GROSS values
for every listing, consistent with the Yahoo ``.SA`` bars (``canonical_bars(..., gross=True)``).

How (``canonical_bars``): the raw bars become canonical provider-basis bars exactly as the Tencent + Sina ingestion path
does (``data.adjustments.apply_ex_right_events``): the cash on the bar of the event, re-expressed per NEW share when the
same bar carries a split whose ex-date is not before the cash event's (the derived amount is per share held on the cash
ex-date: a split with an EARLIER ex-date shifted onto the same bar is already in it - FRAS3 2014-04-15), the factor as
``split_ratio`` on its bar, then ``split_adjust``. The engine then treats them like Yahoo bars: ``share_scale`` / the
traded price undo the split adjustment (the price actually traded is the raw close), the quantity follows the factor, a
fraction created by the event is paid in lieu with whole shares.

Decisions (PIT): ``knowledge_for_bars`` maps each applied cash event to its knowledge row (provider ``yahoo``, same
``event_key``) dated on the bar where it was applied, so ``corporate_events.visible_dividends`` counts it from the later
of that bar and its ``usable_from``; an event without a row counts from its bar (``ex_bar_open``). Splits enter decisions
only as a constant rescaling of the past (ratios unchanged), dividends through the total-return factor on and after the
bar.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from lmf_quant.data.adjustments import split_adjust

POLICY_VERSION = "br_values_v3"
POLICY_CODE_VERSION = "2026-10-29.1"         # the code of ``plan`` / ``canonical_bars``: part of the pinned SHA-256
RECONCILIATION_RULE = "br_reconcile_v4"       # the ONE reconciliation rule rules_v8 reads (a new rule = a new rules version)
EVENT_PROVIDER = "yahoo"                      # the provider whose reconciled events carry the values
BARS_PROVIDER = "b3_cotahist"
JCP_WITHHOLDING = 0.15
MAX_NEXT_BAR_DAYS = 31
CASH_BAR = {"confirmed": "ex_date", "date_shift": "marker_date", "date_only": "ex_date_marker_onset",
            "not_covered": "next_bar_with_cash_marker"}
NOT_CONFIRMED = ("not_covered", "date_only")
SPLIT_CLASSES = ("confirmed", "date_shift")
SPLIT_LETTERS = ("B", "G")
PRICE_TOL, PRICE_TOL_REL = 0.04, 0.10          # = data.br_event_reconciliation (factor_check)
SKIP_FLAGS = ("value_disputed", "dispute_value_changed", "split_without_price_evidence", "factor_price_mismatch",
              "derived_with_disputed_factor", "predates_instrument")
RESOLVED_FLAG = "dispute_resolved_by_price"
NET_KINDS = ("jcp",)
ASSUMED_JCP_KINDS = ("dividend_or_jcp", "rendimento_or_jcp", "cash_mixed", "cash_unknown")
GROSS_KINDS = ("dividend", "rendimento", "dividend_or_rendimento")
GROSS_INSTRUMENT_TYPES = ("FUND", "ETF")       # fund quotas (FII, FIAGRO, ETF): distributions are never JCP
DATE_ONLY_CODES = ("EX",)                      # the only non-standard code applied (shares' dividends; never on funds)
CLASS_RANK = {"confirmed": 0, "date_shift": 1, "date_only": 2, "not_covered": 3}   # one applied event per marker
CASH_SUBTYPES = ("dividend", "jcp", "rendimento")
SPLIT_SUBTYPES = ("bonus_or_split", "grupamento")
MARKER_KIND = {frozenset({"dividend"}): "dividend", frozenset({"jcp"}): "jcp", frozenset({"rendimento"}): "rendimento",
               frozenset({"dividend", "jcp"}): "dividend_or_jcp", frozenset({"jcp", "rendimento"}): "rendimento_or_jcp",
               frozenset({"dividend", "rendimento"}): "dividend_or_rendimento"}

POLICY = {"version": POLICY_VERSION, "code_version": POLICY_CODE_VERSION, "reconciliation_rule": RECONCILIATION_RULE,
          "event_provider": EVENT_PROVIDER, "bars_provider": BARS_PROVIDER, "cash_bar": CASH_BAR,
          "not_confirmed": list(NOT_CONFIRMED), "split_classes": list(SPLIT_CLASSES),
          "split_letters": list(SPLIT_LETTERS), "price_tolerance": [PRICE_TOL, PRICE_TOL_REL],
          "skip_flags": list(SKIP_FLAGS), "resolved_flag": RESOLVED_FLAG, "jcp_withholding": JCP_WITHHOLDING,
          "net_kinds": list(NET_KINDS), "assumed_jcp_kinds": list(ASSUMED_JCP_KINDS), "gross_kinds": list(GROSS_KINDS),
          "gross_instrument_types": list(GROSS_INSTRUMENT_TYPES), "max_next_bar_days": MAX_NEXT_BAR_DAYS,
          "date_only_codes": list(DATE_ONLY_CODES), "class_rank": CLASS_RANK, "one_event_per_marker": True,
          "decisions": "gross", "ledger_row": "current at the instant, no quality_flags, no unsupported_reason, not "
          "cancelled"}


def policy_sha256(policy: dict = POLICY) -> str:
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def is_raw_cotahist(asset, bars: pd.DataFrame | None) -> bool:
    """The run's bars of ``asset`` are raw COTAHIST bars (module notes)."""
    if bars is None or (getattr(asset, "metadata_", None) or {}).get("price_basis") != "raw_unadjusted":
        return False
    return (bars.attrs.get("source") or {}).get("provider") == BARS_PROVIDER


def check_raw(bars: pd.DataFrame) -> None:
    """I1: the bars the values are applied to carry no dividend and no split step of their own."""
    div = bars["dividends"].fillna(0.0) if "dividends" in bars else pd.Series(0.0, index=bars.index)
    sr = bars["split_ratio"].fillna(1.0).replace(0.0, 1.0) if "split_ratio" in bars else pd.Series(1.0,
                                                                                                  index=bars.index)
    if bool((div != 0).any()) or bool((sr != 1.0).any()):
        raise ValueError("I1: Brazilian event values would be applied over bars that already carry dividends / split "
                         "steps (double application)")


def _at(as_of) -> pd.Timestamp:
    t = pd.Timestamp(as_of)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def rows_as_of(frame: pd.DataFrame | None, as_of, rule: str) -> list[dict]:
    """The reconciliation rows of rule ``rule`` current at ingestion instant ``as_of`` (versions first seen by then and
    not closed by then), decoded like ``br_event_reconciliation.current_rows``."""
    from lmf_quant.data.br_event_reconciliation import current_rows

    if frame is None or len(frame) == 0:
        return []
    t = _at(as_of)
    seen = pd.to_datetime(frame["first_seen_at"], utc=True, format="ISO8601") <= t
    closed = pd.to_datetime(frame["superseded_at"], utc=True, format="ISO8601")
    sub = frame[seen & (closed.isna() | (closed > t)) & (frame["rule_version"] == rule)].copy()
    sub["superseded_at"] = None                       # current at the instant
    return current_rows(sub)


def other_rule_rows(frame: pd.DataFrame | None, as_of, rule: str) -> int:
    """Rows current at ``as_of`` of ANOTHER reconciliation rule (never read: reported)."""
    if frame is None or len(frame) == 0:
        return 0
    t = _at(as_of)
    seen = pd.to_datetime(frame["first_seen_at"], utc=True, format="ISO8601") <= t
    closed = pd.to_datetime(frame["superseded_at"], utc=True, format="ISO8601")
    return int((seen & (closed.isna() | (closed > t)) & (frame["rule_version"] != rule)).sum())


@dataclass
class Plan:
    cash: list[dict] = field(default_factory=list)       # applied cash events (bar position, amounts, treatment)
    splits: list[dict] = field(default_factory=list)     # applied factors (bar position, factor)
    skipped: list[dict] = field(default_factory=list)    # events NOT applied, with the reason code
    markers: list[dict] = field(default_factory=list)    # COTAHIST marker onsets of the ledger (date, code, subtype)

    def record(self, lo: date | None = None, hi: date | None = None) -> dict:
        def inside(x):
            d = date.fromisoformat(x["ex_date"])
            return (lo is None or d >= lo) and (hi is None or d <= hi)
        cash = [x for x in self.cash if inside(x)]
        return {"cash_applied": len(cash), "jcp_net": sum(1 for x in cash if x["treatment"] != "gross"),
                "assumed_jcp": sum(1 for x in cash if x["treatment"] == "assumed_jcp_net"),
                "not_confirmed": sum(1 for x in cash if x["class"] in NOT_CONFIRMED),
                "splits_applied": sum(1 for x in self.splits if inside(x)),
                "not_applied": sum(1 for x in self.skipped if inside(x)),
                "events": [{k: v for k, v in x.items() if k != "bar"} for x in cash + [s for s in self.splits
                                                                                      if inside(s)]],
                "skipped": [x for x in self.skipped if inside(x)]}


def _ledger_state(ledger: pd.DataFrame | None, as_of) -> list[dict]:
    from lmf_quant.data import corporate_actions as ca

    if ledger is None or len(ledger) == 0:
        return []
    t = _at(as_of)              # = corporate_actions.as_of_ingestion, ISO8601 parsing (instants with / without microseconds)
    seen = pd.to_datetime(ledger["first_seen_at"], utc=True, format="ISO8601") <= t
    closed = pd.to_datetime(ledger["superseded_at"], utc=True, format="ISO8601")
    return ca._rows(ledger[seen & (closed.isna() | (closed > t))])


def _bar_on_or_after(days: list[date], d: date) -> int | None:
    i = int(np.searchsorted(np.array(days, dtype="datetime64[D]"), np.datetime64(d), side="left"))
    return i if i < len(days) else None


def price_evidence(bars: pd.DataFrame, i: int, factor: float) -> str:
    """The raw price evidence of a split factor on bar ``i`` (same test as ``br_event_reconciliation.factor_check``):
    ``verified`` (overnight or close-to-close ratio within ``PRICE_TOL + PRICE_TOL_REL x |ln f|``), ``small_factor``
    (|ln f| <= 2 x PRICE_TOL: not visible in one move), else ``contradicted``; ``no_price`` without the prices."""
    if i <= 0:
        return "no_price"
    prev = float(bars["close"].iloc[i - 1])
    ops = [float(bars[c].iloc[i]) for c in ("open", "close") if c in bars]
    obs = [prev / v for v in ops if math.isfinite(v) and v > 0]
    if not (math.isfinite(prev) and prev > 0) or not obs:
        return "no_price"
    lf = math.log(factor)
    if abs(lf) <= 2 * PRICE_TOL:
        return "small_factor"
    band = PRICE_TOL + PRICE_TOL_REL * abs(lf)
    return "verified" if any(abs(math.log(v) - lf) <= band for v in obs) else "contradicted"


def _letters(code: str | None) -> str:
    return (code or "")[1:] if (code or "").startswith("E") else (code or "")


def plan(rows: list[dict], ledger: pd.DataFrame | None, bars: pd.DataFrame, *, as_of,
         instrument_type: str | None = None) -> Plan:
    """The events of ``rows`` (``rows_as_of``) to apply to ``bars`` (raw COTAHIST) and the ones not applied (module
    notes). Pure."""
    idx = pd.DatetimeIndex(bars.index)
    days = [d.date() for d in (idx.tz_convert(None) if idx.tz is not None else idx)]
    pos = {d: i for i, d in enumerate(days)}
    state = _ledger_state(ledger, as_of)
    led = {int(r["id"]): r for r in state}
    out = Plan()
    out.markers = sorted(({"ex_date": r["ex_date"].isoformat(), "code": (r.get("payload") or {}).get("code") or "?",
                           "subtype": r.get("subtype") or "unknown", "event_key": r["event_key"]}
                          for r in state if r.get("origin") == "marker" and r["provider"] == BARS_PROVIDER
                          and r["status"] != "cancelled"), key=lambda m: (m["ex_date"], m["event_key"]))
    cash_markers: dict[date, set[str]] = {}
    for m in out.markers:
        if m["subtype"] in CASH_SUBTYPES:
            cash_markers.setdefault(date.fromisoformat(m["ex_date"]), set()).add(m["subtype"])
    first = days[0] if days else None
    gross_only = (instrument_type or "").upper() in GROSS_INSTRUMENT_TYPES
    seen_keys = set()
    for r in rows:
        ex = r["ex_date"]
        cash = r["action_type"] == "cash_dividend"
        base = {"ex_date": ex.isoformat(), "event_key": r["event_key"], "class": r["reconciliation_class"],
                "kind": r.get("event_kind")}

        def skip(code: str, why: str):
            out.skipped.append({**base, "reason": code, "detail": why})

        if r["reconciliation_class"] == "marker_without_yahoo":
            skip("marker_without_value", f"B3 marker {r.get('marker_code') or '?'} without a provider value")
            continue
        if r.get("provider") != EVENT_PROVIDER:
            continue
        seen_keys.add(r["event_key"])
        flags = set(r.get("flags") or [])
        resolved = RESOLVED_FLAG in flags and not cash
        bad = sorted(flags & set(SKIP_FLAGS))
        if bad and not resolved:
            skip("disputed", ", ".join(bad))
            continue
        lid = r.get("corporate_action_id")
        rec = led.get(int(lid)) if lid is not None else None
        if lid is None and "not_in_ledger" not in flags:
            skip("ledger_record_missing", "no ledger record")
            continue
        if lid is not None:
            if rec is None:
                skip("ledger_record_not_current", f"ledger record {lid} not current at the run's instant")
                continue
            if rec.get("status") == "cancelled" or rec.get("unsupported_reason") or (rec.get("quality_flags") or []):
                skip("ledger_record_flagged", rec.get("unsupported_reason")
                     or ", ".join(sorted(f.get("code", "?") for f in rec.get("quality_flags") or [])) or "cancelled")
                continue
        if first is None or ex < first:
            skip("before_first_bar", f"ex-date before the first bar of the run's bars ({first})")
            continue
        cls = r["reconciliation_class"]
        if cash:
            amount = r.get("derived_cash_amount")
            kind = r.get("event_kind") or "cash_unknown"
            if cls not in CASH_BAR:
                skip(cls, f"class {cls}")
                continue
            if amount is None or not (math.isfinite(amount) and amount > 0):
                skip("value_missing", "no derived cash amount")
                continue
            i = None
            if CASH_BAR[cls] == "marker_date":
                day = r.get("marker_date")
                i = pos.get(day) if day is not None else None
            elif CASH_BAR[cls] == "ex_date":
                i = pos.get(ex)
            elif CASH_BAR[cls] == "ex_date_marker_onset":
                if r.get("marker_date") != ex or r.get("evidence") != "onset_unknown_code":
                    skip("date_only", "the non-standard marker does not OPEN on the provider's ex-date bar")
                    continue
                if r.get("marker_code") not in DATE_ONLY_CODES or gross_only:
                    skip("date_only", f"non-standard code {r.get('marker_code')} "
                                      f"{'of a fund quota' if gross_only else 'other than EX'} (amortisation / capital "
                                      "reduction / unknown): not a dividend")
                    continue
                i = pos.get(ex)
            else:                                        # not_covered: the next bar must open a cash marker
                if r.get("evidence") != "no_bar_on_ex":
                    skip("not_covered", f"no COTAHIST evidence ({r.get('evidence')})")
                    continue
                j = _bar_on_or_after(days, ex)
                if j is None or (days[j] - ex).days > MAX_NEXT_BAR_DAYS or days[j] not in cash_markers:
                    skip("no_marker", "no B3 COTAHIST cash marker on the first bar after the ex-date")
                    continue
                i = j
                kind = MARKER_KIND.get(frozenset(cash_markers[days[j]]), "cash_mixed")
            if i is None or i == 0:
                skip("no_bar", "no bar of the run's bars for the event (or no previous bar)")
                continue
            treat = ("gross" if gross_only or kind in GROSS_KINDS else "jcp_net" if kind in NET_KINDS
                     else "assumed_jcp_net")
            net = amount * (1.0 - JCP_WITHHOLDING) if treat != "gross" else amount
            pay = (rec or {}).get("payment_date")
            out.cash.append({**base, "kind": kind, "bar": i, "bar_date": days[i].isoformat(), "gross": float(amount),
                             "net": float(net), "treatment": treat,
                             "payment_date": pay.isoformat() if isinstance(pay, date) else None})
        else:
            f = r.get("derived_ratio")
            if f is None or not (math.isfinite(f) and f > 0) or f == 1.0:
                skip("value_missing", f"factor {f}")
                continue
            if resolved:
                i = pos.get(ex)
            else:
                letter = "B" if f > 1.0 else "G"
                code = r.get("marker_code")
                if cls not in SPLIT_CLASSES or letter not in _letters(code):
                    skip("split_not_verified", f"class {cls}, marker {code or 'none'} (needs a {letter} marker)")
                    continue
                day = ex if cls == "confirmed" else r.get("marker_date")
                i = pos.get(day) if day is not None else None
                if i is not None and i > 0:
                    ev = price_evidence(bars, i, f)
                    if ev not in ("verified", "small_factor"):
                        skip("split_not_verified", f"raw price on {days[i]} {ev} for x{f:g}")
                        continue
            if i is None or i == 0:
                skip("no_bar", "no bar for the event (or no previous bar)")
                continue
            out.splits.append({**base, "bar": i, "bar_date": days[i].isoformat(), "factor": float(f)})
    _one_per_marker(out)
    # Yahoo ledger events of the bars' span without any reconciliation row: no value, listed (never silent)
    for r in state:
        if (r["provider"] == EVENT_PROVIDER and r.get("origin") == "embedded_bars" and r["status"] != "cancelled"
                and r["action_type"] in ("cash_dividend", "split", "reverse_split") and r["event_key"] not in seen_keys
                and first is not None and first <= r["ex_date"] <= days[-1]):
            out.skipped.append({"ex_date": r["ex_date"].isoformat(), "event_key": r["event_key"], "class": None,
                                "kind": r["action_type"], "reason": "no_reconciliation_row",
                                "detail": "provider event without a reconciliation row"})
    out.skipped.sort(key=lambda x: (x["ex_date"], x["event_key"]))
    return out


def _one_per_marker(p: Plan) -> None:
    """Audit F1: at most ONE applied event per (bar, family) - the best class rank; equal-rank events with equal values
    are one duplicate (the first kept), with different values none; the others go to ``skipped``."""
    for attr, value in (("cash", "gross"), ("splits", "factor")):
        groups: dict[int, list[dict]] = {}
        for e in getattr(p, attr):
            groups.setdefault(e["bar"], []).append(e)
        keep: list[dict] = []
        for _bar, evs in sorted(groups.items()):
            if len(evs) == 1:
                keep += evs
                continue
            best = min(CLASS_RANK.get(e["class"], 9) for e in evs)
            top = [e for e in evs if CLASS_RANK.get(e["class"], 9) == best]
            rest = [e for e in evs if CLASS_RANK.get(e["class"], 9) != best]
            vals = {round(e[value], 10) for e in top}
            if len(vals) == 1:
                keep.append(top[0])
                rest += top[1:]
            else:
                for e in top:
                    p.skipped.append({k: e[k] for k in ("ex_date", "event_key", "class", "kind")}
                                     | {"reason": "conflicting_values",
                                        "detail": f"{len(top)} events of class {e['class']} on the marker of {e['bar_date']} "
                                                  f"with different values: none applied"})
            for e in rest:
                p.skipped.append({k: e[k] for k in ("ex_date", "event_key", "class", "kind")}
                                 | {"reason": "marker_already_used",
                                    "detail": f"the B3 marker of {e['bar_date']} already backs another event"})
        setattr(p, attr, sorted(keep, key=lambda e: (e["bar"], e["event_key"])))


def unexplained_markers(p: Plan) -> list[dict]:
    """COTAHIST marker onsets that no APPLIED value explains (no applied event of the marker's family on its bar; an
    unknown code - ``EX``, the ``C`` of ``EDC`` - only by the ``date_only`` value applied on its own ex-date bar): the raw
    price falls there uncompensated (a spin-off, a lone ``EX``...)."""
    on_bar: dict[str, set[str]] = {}
    for c in p.cash:
        on_bar.setdefault(c["bar_date"], set()).add("cash")
        if c["class"] == "date_only":
            on_bar[c["bar_date"]].add("date_only")
    for s in p.splits:
        on_bar.setdefault(s["bar_date"], set()).add("split")
    out = []
    for m in p.markers:
        fam = "cash" if m["subtype"] in CASH_SUBTYPES else "split" if m["subtype"] in SPLIT_SUBTYPES else "other"
        got = on_bar.get(m["ex_date"], set())
        if (m["subtype"] == "unknown" and "date_only" in got) or (fam != "other" and fam in got):
            continue
        out.append(m)
    return out


def splits_known(p: Plan, lo: date, hi: date) -> bool:
    """No split-like event NOT applied (skipped row, or a split / grupamento / unknown marker no applied split explains)
    in [lo, hi]: only then may a valuation trust the split adjustment of the canonical bars."""
    def inside(d: str) -> bool:
        return lo.isoformat() <= d <= hi.isoformat()
    if any(inside(x["ex_date"]) and x.get("kind") in ("bonus_or_split", "grupamento", "desdobramento", "bonificacao",
                                                      "split", "reverse_split") for x in p.skipped):
        return False
    return not any(inside(m["ex_date"]) and m["subtype"] in SPLIT_SUBTYPES for m in unexplained_markers(p))


def canonical_bars(raw: pd.DataFrame, p: Plan, *, gross: bool = False) -> pd.DataFrame:
    """Raw COTAHIST bars + the plan -> canonical provider-basis bars (module notes): the net cash (accounting) or, with
    ``gross``, the gross cash (decisions). The raw frame is not modified."""
    check_raw(raw)
    out = raw.copy()
    mult = np.ones(len(out))
    for s in p.splits:
        mult[s["bar"]] *= s["factor"]
    cash = np.zeros(len(out))
    for c in p.cash:
        # per NEW share when a split on the same bar has an ex-date not before the cash event's (FRAS3 2014-04-15)
        later = np.prod([s["factor"] for s in p.splits if s["bar"] == c["bar"] and s["ex_date"] >= c["ex_date"]] or [1.0])
        cash[c["bar"]] += (c["gross"] if gross else c["net"]) / later
    out["split_ratio"] = mult
    out["dividends"] = cash
    if (mult != 1.0).any():
        out = split_adjust(out)
    out.attrs = {**raw.attrs, "br_event_values": {"policy": POLICY_VERSION, "cash": len(p.cash),
                                                  "splits": len(p.splits), "basis": "gross" if gross else "net"}}
    return out


def added_for_schedule(p: Plan, canon: pd.DataFrame) -> list[dict]:
    """The applied cash per bar in the form ``corporate_events.payment_schedule`` schedules ADDED amounts with
    (``foreign=``): {ex_date: bar date, amount, payment_date} - the ledger record's payment date when it has one."""
    idx = pd.DatetimeIndex(canon.index)
    days = [d.date() for d in (idx.tz_convert(None) if idx.tz is not None else idx)]
    by: dict[int, list[dict]] = {}
    for c in p.cash:
        by.setdefault(c["bar"], []).append(c)
    out = []
    for i, cs in sorted(by.items()):
        tot = sum(c["net"] for c in cs)
        for c in cs:
            pay = date.fromisoformat(c["payment_date"]) if c.get("payment_date") else None
            out.append({"ex_date": days[i], "amount": float(canon["dividends"].iloc[i]) * c["net"] / tot,
                        "payment_date": pay})
    return out


def knowledge_for_bars(kf: pd.DataFrame | None, p: Plan) -> pd.DataFrame | None:
    """The knowledge rows of the APPLIED cash events (provider ``yahoo``, same ``event_key``), re-dated on the bar
    where each was applied and labelled with the bars' provider, for ``corporate_events.visible_dividends``. None when
    the layer was not read."""
    if kf is None:
        return None
    bar_of = {c["event_key"]: c["bar_date"] for c in p.cash}
    sub = kf[(kf["provider"] == EVENT_PROVIDER) & kf["event_key"].isin(list(bar_of))].copy()
    if len(sub):
        sub["ex_date"] = sub["event_key"].map(bar_of)
    sub["provider"] = BARS_PROVIDER
    return sub
