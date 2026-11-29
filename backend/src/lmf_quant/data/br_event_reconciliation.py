"""B3.6.6 phase 1 - Brazilian corporate-action VALUES from Yahoo ``.SA``, reconciled with the COTAHIST ESPECI markers.

NOTHING here changes a number of any run: the ledger (``corporate_actions``), the bars and the snapshots stay byte-
identical; the result is an ADDITIVE, append-only table (``corporate_action_reconciliation``) read by run WARNINGS only.

What is reconciled
------------------
For every Brazilian listing (venue BVMF) with a Yahoo ``.SA`` source, every CURRENT Yahoo event of the ledger (origin
``embedded_bars``: cash dividends - Yahoo sums dividend + JCP of one ex-date - and splits / bonus issues as ratios) is
compared with the COTAHIST ESPECI marker ON ITS EX-DATE BAR of the listing's COTAHIST instrument (held archives only,
never a download; the same reading as ``B3CotahistProvider.marker_on_bar``). Rule (gate 11.2, audit 2026-10-19
MEDIUM-2): an event is confirmed by a marker OF ITS KIND PRESENT on its ex-date bar - never by the presence or
absence of a marker ONSET (a second event of a kind already open - a monthly JCP - has no onset). No COTAHIST source,
no held archive or no bar is NO evidence either way (``not_covered``), never a rejection.

Classes (``RECONCILIATION_CLASSES``; one row per event identity, append-only versions)
* ``confirmed``: the ex-date bar carries a compatible marker (cash: a D / J / R component; split: B; reverse split: G).
  ``evidence`` = ``onset`` when that kind is NEW on the bar (window opening or a new component), ``open_window`` when
  the window of that kind was already open (weaker: the marker persists ~8-10 sessions; ``detail.window_onset`` = the
  window's onset). ``marker_date`` / ``marker_code`` are always those of the bar whose marker was used.
* ``date_only``: a marker of a code OUTSIDE the official table (``EX``, ``EA`` ...) opens on the ex-date bar: the date
  is confirmed, the kind is not (``event_kind`` ``cash_unknown``).
* ``date_shift``: no compatible marker on the ex-date bar but a compatible ONSET on a neighbour session (at most
  ``NEIGHBOR_BARS`` bars away, not explained by another provider event of the same kind) - or the ex-date has no bar and
  the next bar (<= ``NEXT_BAR_DAYS`` days) opens a compatible marker; or the window was opened by such a neighbour onset
  (Yahoo LATER than the onset by <= ``NEIGHBOR_BARS`` sessions, onset not claimed by another event). ``marker_date``
  says where the marker is; ``detail.sessions_apart`` how far.
* ``not_covered``: no evidence either way (``evidence``: ``no_cotahist_source`` / ``archive_not_held`` /
  ``no_bar_on_ex`` / ``cotahist_symbol_ambiguous``).
* ``unconfirmed``: a bar exists and carries no compatible marker (``evidence``: ``bar_without_marker`` /
  ``marker_of_other_kind`` / ``marker_kind_unknown``) - recorded and warned, NEVER rejected automatically.
* ``marker_without_yahoo``: a COTAHIST marker onset (a ledger marker record) inside the Yahoo bars' coverage that no
  Yahoo event of its kind explains (a subscription ``S`` is never reported by Yahoo: ``kind_not_reported_by_yahoo``).

Values (gate 5, finding 3)
--------------------------
Yahoo divides every past dividend by the later split / bonus factors (ITUB4 2025-12-01: B3 0.01765 = Yahoo 0.017136 x
1.03). ``derived_cash_amount`` = the cash per share HELD ON THE EX-DATE = Yahoo amount x product of the Yahoo split
factors with an ex-date strictly after the event (the ledger's own Yahoo split rows; the same product the ledger
stored as ``cash_amount``, checked: a difference is flagged ``ledger_basis_differs``), ``field_status`` ``derived``,
formula in ``detail.formula``. Each factor is CHECKED against the raw COTAHIST price move on its ex-date
(``factor_check``, v2: overnight ``close(prev) / open(ex)`` AND close to close, log tolerance ``PRICE_TOL +
PRICE_TOL_REL x |ln f|``): ``verified`` / ``contradicted`` (no jump AND no B / G marker on the bar:
``split_without_price_evidence``) / ``mismatch`` (a jump of another size, no marker) / ``marker_confirms_price_
inconclusive`` (the price disagrees but the bar carries the marker: never concluded from the price alone) /
``inconclusive_small_factor`` (ln f <= 2 x tolerance: a 3% bonus is inside an overnight move) / ``not_covered``. A cash
event and a split on the SAME ex-date (flag ``same_day_split``): the cash is per share held BEFORE the split (the
factors strictly after are undone; Yahoo's unit for the pair is NOT VERIFIED).

What this is NOT (audit 2026-10-23): the values ARE Yahoo's - reproducing Yahoo's total return from the raw bars
validates the DERIVATION, not the values (independent value checks: the reviewed disputes only); amounts are GROSS (JCP
before the 15% IRRF; ``irrf_range`` estimates the net range); and the class is ingestion-time EVIDENCE: a future rule
that applies these values must take them from ``usable_from`` of the event's knowledge row (PIT), never because the
class says ``confirmed``. Every row records the COTAHIST coverage it was derived from (``detail.cotahist``: held years,
SHA-256 of the archive of its year); ``reconcile`` refuses a coverage regression. A value derived through a
contradicted factor is flagged ``derived_with_disputed_factor``; through a factor that is not ``verified``,
``later_factor_not_price_verified`` (information). Rounding: Yahoo publishes 6 decimals of the ADJUSTED amount, so the
derived value carries an error up to 5e-7 x the factor product (0.017136 x 1.03 = 0.01765008 vs B3 0.01765).

Kind
----
Cash: from the components of the marker bar used (``CASH_KIND``): one component -> ``dividend`` / ``jcp`` /
``rendimento``; several -> ``dividend_or_jcp`` (EDJ, never split), ``rendimento_or_jcp``, ``dividend_or_rendimento``;
no compatible marker -> ``cash_unknown``. Yahoo's amount stays the SUM. Split-like: ``EB`` is ex-bonificacao OR a
desdobramento; resolved ONLY with evidence: the topics of the CVM IPE filings matched to the event by the
knowledge layer, CHOSEN cluster only (``corporate_action_knowledge.matches[].chosen``, topics ``bonus`` /
``split``): only ``split`` -> ``desdobramento``, only ``bonus`` -> ``bonificacao``, both or none ->
``bonus_or_split``. A reverse split -> ``grupamento``.

Disputes (``BR_EVENT_DISPUTES``, ``br_event_disputes_v1``, SHA-256 pinned by a test)
-----------------------------------------------------------------------------------------------------------------------
Values that did NOT match an independent B3 value in the gate's manual probe of 2026-10-17 (section 5, finding 5; the B3
endpoints are BLOCKED for automated use, the reference values were read by hand and are evidence only, never data):
flag ``value_disputed`` with the evidence, matched by listing, ex-date, kind AND the reviewed Yahoo amount (a changed
amount gets ``dispute_value_changed`` instead: the review no longer applies as is). The PETR4 2005-09-01 x4 split
(Yahoo only; no price drop in Yahoo's flat closes; B3 supplement silent; raw 2005 COTAHIST not held) is outside the
stored Yahoo bars (2010-11-18 on), so it is recorded from the review itself (``not_in_ledger``, no ledger id).

CLI: ``python -m lmf_quant.data.br_event_reconciliation reconcile | report | impact [--symbols ...]``.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd

from lmf_quant.data.corporate_actions import MARKER_GAP_DAYS, _components, especi_marker, especi_onsets

RULE_VERSION = "br_reconcile_v4"   # v1 (2026-10-22) / v2 (audit 2026-10-23) rows stay as closed versions; v3: below
# v3 (2026-10-24): a reviewed ``split_without_price_evidence`` dispute is RESOLVED when the raw price now verifies the
# factor on a bar carrying its marker (PETR4 2005-09-01 x4: 130.00 -> open 32.51, ``PN EB`` - held since the 2005-2013
# archives, user decision A); v4 (audit of A+B, 2026-10-24): ``predates_instrument`` (a Yahoo ex-date BEFORE the first
# held COTAHIST bar of an instrument that starts after the coverage start - a predecessor's history under the code,
# e.g. ITAU4 -> ITUB4: not "no bar"), and ``factor_price_mismatch`` counts as a dispute; and the v2 rows of
# 2026-10-24 that read every strictly-parsed year as "inconsistent"
# (a NaN of the lenient column taken as True: prices not used, price checks ``not_covered``) are superseded
RECONCILIATION_CLASSES = ("confirmed", "date_only", "date_shift", "not_covered", "unconfirmed",
                          "marker_without_yahoo")
CONFIRMING = ("confirmed", "date_shift", "date_only")       # the date is backed by a marker
NEIGHBOR_BARS = 2          # a compatible onset at most 2 BVMF SESSIONS away is a date shift (calendar, not bars: L2)
PREDATE_GRACE_DAYS = 10    # first held bar within 10 days of the coverage start: the instrument existed before it
NEXT_BAR_DAYS = 7          # an ex-date without a bar: the next bar within 7 days may carry the marker
PRICE_TOL = 0.04           # |ln(observed ratio / factor)| tolerated: 0.04 (an overnight move of ~4%) ...
PRICE_TOL_REL = 0.10       # ... + 10% of |ln factor| (M3: proportional to the factor)
JCP_WITHHOLDING = 0.15     # IRRF on JCP (estimate only: dividends exempt; the Yahoo / B3 amounts are GROSS)
VENUES = frozenset({"BVMF"})
CASH, SPLIT, REVERSE, SUBSCRIPTION, UNKNOWN = "cash", "split", "reverse_split", "subscription", "unknown"
LETTER_FAMILY = {"D": CASH, "J": CASH, "R": CASH, "B": SPLIT, "G": REVERSE, "S": SUBSCRIPTION, "?": UNKNOWN}
SUBTYPE_FAMILY = {"dividend": CASH, "jcp": CASH, "rendimento": CASH, "bonus_or_split": SPLIT, "grupamento": REVERSE,
                  "subscricao": SUBSCRIPTION, "unknown": UNKNOWN}
CASH_KIND = {frozenset("D"): "dividend", frozenset("J"): "jcp", frozenset("R"): "rendimento",
             frozenset("DJ"): "dividend_or_jcp", frozenset("JR"): "rendimento_or_jcp",
             frozenset("DR"): "dividend_or_rendimento", frozenset("DJR"): "cash_mixed"}
DISPUTE_FLAGS = ("value_disputed", "dispute_value_changed", "split_without_price_evidence", "factor_price_mismatch",
                 "predates_instrument",
                 "derived_with_disputed_factor")
WARN_CLASSES = ("unconfirmed", "not_covered", "date_only", "date_shift")


# --- disputes reviewed by hand (gate section 5, finding 5; probe 2026-10-17) ---------------------------------------

@dataclass(frozen=True)
class EventDispute:
    """One provider event whose value / factor an independent reference contradicts (module notes)."""

    dispute_id: str
    symbol: str                   # listing symbol (BVMF)
    ex_date: str
    family: str                   # cash | split
    provider_value: float         # the Yahoo amount (today's shares) or ratio reviewed
    flag: str                     # value_disputed | split_without_price_evidence
    reference: dict               # the independent value(s) and their source
    evidence: str
    in_ledger: bool = True


DISPUTES_TABLE = "br_event_disputes_v1"
BR_EVENT_DISPUTES: tuple[EventDispute, ...] = (
    EventDispute(
        "BBAS3-2026-09-02", "BBAS3", "2026-09-02", CASH, 0.10527, "value_disputed",
        {"b3_rate_sum": 0.139776, "missing_component": {"kind": "jcp", "rate": 0.034506, "approved_on": "2026-08-14"},
         "source": "B3 GetListedSupplementCompany, read by hand 2026-10-17 (gate 5 finding 5); B3 endpoints BLOCKED "
                   "for automated use: evidence only"},
        "Yahoo 0.10527 vs B3 0.139776 (sum of the ISIN rows of the ex-date): a JCP of 0.034506 approved 2026-08-14 is "
        "missing in Yahoo; the COTAHIST bar carries 'ON ERJ NM' (rendimento + JCP)"),
    EventDispute(
        "BBAS3-2026-02-24", "BBAS3", "2026-02-24", CASH, 0.220517, "value_disputed",
        {"b3_rate_sum": 0.221492,
         "source": "B3 GetListedSupplementCompany, read by hand 2026-10-17 (gate 5 finding 5)"},
        "Yahoo 0.220517 vs B3 0.221492 (difference 0.000975, 0.44%): cause NOT explained"),
    EventDispute(
        "PETR4-2025-12-23", "PETR4", "2025-12-23", CASH, 0.952128, "value_disputed",
        {"b3_rate_sum": 0.943208,
         "source": "B3 GetListedSupplementCompany, read by hand 2026-10-17 (gate 5 finding 5)"},
        "Yahoo 0.952128 vs B3 0.943208 (Yahoo 0.95% higher): cause NOT explained"),
    EventDispute(
        "PETR4-2005-09-01-split", "PETR4", "2005-09-01", SPLIT, 4.0, "split_without_price_evidence",
        {"yahoo_closes": "16.25 on nine consecutive sessions around 2005-09-01 (probe 2026-10-17): stale bars, no move",
         "b3_supplement": "no stock-dividend row for 2005 (gate 2.3)", "cotahist": "2005 archive NOT held"},
        "Yahoo reports a x4.0 split on 2005-09-01; its own split-adjusted closes are flat (stale) around the date, the "
        "B3 supplement lacks the event and the raw 2005 COTAHIST archive is not held, so no price evidence exists "
        "either way (UNKNOWN / suspect, gate 5 finding 5); outside the stored Yahoo bars (2010-11-18 on)",
        in_ledger=False),
)


def disputes_sha256(disputes: tuple[EventDispute, ...] = BR_EVENT_DISPUTES) -> str:
    return hashlib.sha256(json.dumps([asdict(d) for d in disputes], sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


# --- marker bars of one instrument ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Bar:
    """One COTAHIST bar of an instrument: its marker code (None = no marker), the code's components (``?`` = a code
    outside the official table), the components NEW on this bar (window opening or code change, the onset rule v2 of
    ``corporate_actions.especi_onsets``) and the raw prices."""

    day: date
    code: str | None
    especi: str
    comps: tuple[str, ...]
    new: tuple[str, ...]
    open: float | None
    close: float | None


def families(letters) -> set[str]:
    return {LETTER_FAMILY.get(c, UNKNOWN) for c in letters}


def marker_bars(rows: pd.DataFrame | None, coverage_start: date | None = None) -> list[Bar]:
    """The bars of ONE instrument (columns ``date``, ``especi``, optional ``open`` / ``close``) with their markers.
    ``coverage_start``: the first date of the files read (a marker on the first bar cannot be dated: no new component,
    as in ``especi_onsets``)."""
    if rows is None or len(rows) == 0:
        return []
    df = rows.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    onsets, _ = especi_onsets(df, coverage_start=coverage_start)
    new = {o["ex_date"]: tuple(o.get("components") or _components(o["code"])) for o in onsets}
    out = []
    for r in df.itertuples(index=False):
        d = pd.Timestamp(r.date).date()
        e = " ".join(str(r.especi).split())
        code = especi_marker(e)
        o, c = getattr(r, "open", None), getattr(r, "close", None)
        if getattr(r, "ohlc_inconsistent", False) is True:   # a lenient old-archive record: never price evidence
            o = c = None                                      # (NaN = a strictly parsed year: not inconsistent)
        out.append(Bar(d, code, e, _components(code) if code else (), new.get(d, ()),
                       None if o is None or (isinstance(o, float) and math.isnan(o)) else float(o),
                       None if c is None or (isinstance(c, float) and math.isnan(c)) else float(c)))
    return out


def held_coverage_starts(held: list[int]) -> list[date]:
    """The first date of each contiguous run of held years (a marker on its first bar cannot be dated)."""
    out, prev = [], None
    for y in sorted(held):
        if prev is None or y != prev + 1:
            out.append(date(y, 1, 1))
        prev = y
    return out


def instrument_bars(rows: pd.DataFrame | None, held: list[int]) -> list[Bar]:
    """``marker_bars`` per contiguous run of held years (the onset context never crosses a year that is not held)."""
    if rows is None or len(rows) == 0:
        return []
    out: list[Bar] = []
    runs: list[list[int]] = []
    for y in sorted(held):
        if runs and y == runs[-1][-1] + 1:
            runs[-1].append(y)
        else:
            runs.append([y])
    d = pd.to_datetime(rows["date"])
    for run in runs:
        part = rows[(d >= pd.Timestamp(run[0], 1, 1)) & (d <= pd.Timestamp(run[-1], 12, 31))]
        out += marker_bars(part, coverage_start=date(run[0], 1, 1))
    return out


# --- provider events -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ProviderEvent:
    """A provider (Yahoo) event to reconcile: ``amount`` = the provider's per-share cash (today's shares), ``ratio`` =
    a split factor (new shares per old); ``ledger_id`` / ``ledger_cash`` = the ledger row and its stored cash_amount."""

    event_key: str
    action_type: str
    ex_date: date
    amount: float | None = None
    ratio: float | None = None
    ledger_id: int | None = None
    ledger_cash: float | None = None
    in_ledger: bool = True

    @property
    def family(self) -> str:
        if self.action_type == "cash_dividend":
            return CASH
        if self.action_type == "reverse_split" or (self.ratio is not None and self.ratio < 1.0):
            return REVERSE
        return SPLIT


@dataclass(frozen=True)
class MarkerEvent:
    """A ledger marker record (origin ``marker``): one component of an onset."""

    event_key: str
    ex_date: date
    code: str
    subtype: str
    ledger_id: int | None = None
    especi: str | None = None

    @property
    def family(self) -> str:
        return SUBTYPE_FAMILY.get(self.subtype, UNKNOWN)


@dataclass
class ReconciliationRecord:
    asset_id: int
    provider_id: int
    event_key: str
    corporate_action_id: int | None
    ex_date: date
    action_type: str
    reconciliation_class: str
    evidence: str | None = None
    marker_date: date | None = None
    marker_code: str | None = None
    marker_especi: str | None = None
    event_kind: str | None = None
    provider_amount: float | None = None
    derived_cash_amount: float | None = None
    derived_ratio: float | None = None
    field_status: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)
    rule_version: str = RULE_VERSION

    HASHED = ("asset_id", "provider_id", "event_key", "corporate_action_id", "ex_date", "action_type",
              "reconciliation_class", "evidence", "marker_date", "marker_code", "marker_especi", "event_kind",
              "provider_amount", "derived_cash_amount", "derived_ratio", "field_status", "flags", "detail",
              "rule_version")

    def record_hash(self) -> str:
        body = {k: getattr(self, k) for k in self.HASHED}
        body["flags"] = sorted(set(self.flags))          # audit L1: the order of the flags is not content
        return hashlib.sha256(_canon(body)).hexdigest()

    def values(self) -> dict:
        out = {k: getattr(self, k) for k in self.HASHED}
        out.update({"flags": sorted(set(self.flags)), "field_status": json.loads(_canon(self.field_status)),
                    "detail": json.loads(_canon(self.detail)), "record_hash": self.record_hash()})
        return out


def _num(v):
    if isinstance(v, float):
        return float(f"{v:.12g}")
    return v


def _canon(obj: Any) -> bytes:
    def conv(v):
        if isinstance(v, (date, datetime)):
            return v.isoformat()
        if isinstance(v, dict):
            return {str(k): conv(x) for k, x in sorted(v.items())}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        return _num(v)
    return json.dumps(conv(obj), sort_keys=True, separators=(",", ":")).encode()


# --- price evidence of a factor ------------------------------------------------------------------------------------

def factor_check(bars: list[Bar], ex: date, factor: float, *, tol: float = PRICE_TOL,
                 rel: float = PRICE_TOL_REL) -> dict:
    """The raw COTAHIST price evidence of a split / bonus factor on its ex-date (module notes; audit 2026-10-23 M3).
    Two observed ratios: overnight ``close(previous bar) / open(ex bar)`` and close to close; tolerance
    ``tol + rel x |ln factor|`` (proportional to the factor). ``verified`` when either ratio is within it;
    ``inconclusive_small_factor`` when ``|ln factor| <= 2 x tol``; otherwise the price verdict is ``contradicted`` (no
    jump in either ratio) or ``mismatch`` (a jump of another size) - BUT never from the price alone: when the ex bar
    carries the marker of the event's kind (B for a split / bonus, G for a grupamento) the verdict is
    ``marker_confirms_price_inconclusive`` (the price verdict kept in ``price_verdict``)."""
    days = [b.day for b in bars]
    i = bisect.bisect_left(days, ex)
    if i >= len(bars) or bars[i].day != ex or i == 0:
        return {"verdict": "not_covered", "reason": "no raw bar on the ex-date or before it", "factor": factor}
    prev, bar = bars[i - 1], bars[i]
    if not prev.close or (ex - prev.day).days > 10 or not (bar.open or bar.close):
        return {"verdict": "not_covered", "reason": "no quoted previous close / ex-date price within 10 days",
                "factor": factor}
    obs = {k: prev.close / v for k, v in (("overnight", bar.open), ("close_to_close", bar.close)) if v}
    lf = math.log(factor)
    band = tol + rel * abs(lf)
    out = {"factor": factor, "prev_day": prev.day.isoformat(), "prev_close": prev.close, "ex_open": bar.open,
           "ex_close": bar.close, "observed_ratio": {k: round(v, 6) for k, v in obs.items()},
           "tolerance_ln": round(band, 6), "marker_code": bar.code}
    if abs(lf) <= 2 * tol:
        out["verdict"] = "inconclusive_small_factor"
        return out
    if any(abs(math.log(v) - lf) <= band for v in obs.values()):
        out["verdict"] = "verified"
        return out
    price = "contradicted" if all(abs(math.log(v)) <= tol for v in obs.values()) else "mismatch"
    letter = "B" if factor > 1.0 else "G"
    if letter in bar.comps:
        out.update(verdict="marker_confirms_price_inconclusive", price_verdict=price)
    else:
        out["verdict"] = price
    return out


# --- the pure reconciliation of one listing ------------------------------------------------------------------------

def _cash_kind(letters) -> str:
    cash = frozenset(c for c in letters if LETTER_FAMILY.get(c) == CASH)
    return CASH_KIND.get(cash, "cash_unknown")


def _split_kind(ipe_topics: set[str] | None) -> str:
    t = (ipe_topics or set()) & {"bonus", "split"}
    return {frozenset({"split"}): "desdobramento", frozenset({"bonus"}): "bonificacao"}.get(frozenset(t),
                                                                                           "bonus_or_split")


class SessionCounter:
    """Sessions apart of two dates on the BVMF calendar (audit L2: a date shift is counted in exchange SESSIONS, not in
    the instrument's bars - an illiquid day without a bar is still a session). Without a calendar (pure tests) the
    instrument's bars are the sessions."""

    def __init__(self, sessions: list[date] | None, bars: list[Bar]):
        self.days = sorted(set(sessions)) if sessions else [b.day for b in bars]

    def apart(self, a: date, b: date) -> int:
        lo, hi = (a, b) if a <= b else (b, a)
        return bisect.bisect_right(self.days, hi) - bisect.bisect_right(self.days, lo)


def _window_onset(bars: list[Bar], i: int, fam: str) -> int | None:
    """Index of the bar where the open window of family ``fam`` containing bar ``i`` got that family as NEW."""
    k = i
    while k >= 0:
        b = bars[k]
        if fam not in families(b.comps) and k != i:
            return None
        if fam in families(b.new):
            return k
        if k > 0 and (b.day - bars[k - 1].day).days > MARKER_GAP_DAYS:
            return None
        k -= 1
    return None


def classify(ev: ProviderEvent, bars: list[Bar], held: set[int], claimed: set, *, has_source: bool = True,
             ambiguous: bool = False, sessions: SessionCounter | None = None,
             instrument_start: date | None = None) -> dict:
    """Class of one provider event against the bars of its COTAHIST instrument (module notes); ``claimed``: the
    (day, family) onsets already explained by another provider event (updated in place for a date shift);
    ``sessions``: the BVMF sessions (``SessionCounter``) that measure a shift."""
    fam = ev.family
    if not has_source:
        return {"cls": "not_covered", "evidence": "no_cotahist_source"}
    if ambiguous:
        return {"cls": "not_covered", "evidence": "cotahist_symbol_ambiguous"}
    if instrument_start is not None and ev.ex_date < instrument_start:
        # v4: the instrument's first held bar is after the coverage start and the event is earlier: the provider's
        # history reaches before this instrument (a predecessor / an earlier code) - never "no bar" of an illiquid day
        return {"cls": "not_covered", "evidence": "predates_instrument",
                "instrument_first_bar": instrument_start.isoformat()}
    if ev.ex_date.year not in held:
        return {"cls": "not_covered", "evidence": "archive_not_held"}
    sc = sessions or SessionCounter(None, bars)
    days = [b.day for b in bars]
    i = bisect.bisect_left(days, ev.ex_date)
    if i >= len(bars) or bars[i].day != ev.ex_date:
        if i < len(bars) and (bars[i].day - ev.ex_date).days <= NEXT_BAR_DAYS and fam in families(bars[i].new) \
                and (bars[i].day, fam) not in claimed and sc.apart(ev.ex_date, bars[i].day) <= NEIGHBOR_BARS:
            claimed.add((bars[i].day, fam))
            return {"cls": "date_shift", "evidence": "no_bar_on_ex_marker_on_next_bar", "bar": bars[i],
                    "sessions_apart": max(1, sc.apart(ev.ex_date, bars[i].day))}
        return {"cls": "not_covered", "evidence": "no_bar_on_ex",
                "next_bar": bars[i].day.isoformat() if i < len(bars) else None}
    bar = bars[i]
    if fam in families(bar.comps):
        if fam in families(bar.new):
            return {"cls": "confirmed", "evidence": "onset", "bar": bar}
        k = _window_onset(bars, i, fam)
        if k is not None and 1 <= sc.apart(bars[k].day, bar.day) <= NEIGHBOR_BARS and (bars[k].day, fam) not in claimed:
            claimed.add((bars[k].day, fam))
            return {"cls": "date_shift", "evidence": "provider_after_marker_onset", "bar": bars[k],
                    "sessions_apart": sc.apart(bars[k].day, bar.day)}
        return {"cls": "confirmed", "evidence": "open_window", "bar": bar,
                "window_onset": bars[k].day.isoformat() if k is not None else None}
    if "?" in bar.new:
        return {"cls": "date_only", "evidence": "onset_unknown_code", "bar": bar}
    cands = []
    for j in range(max(0, i - NEIGHBOR_BARS), min(len(bars), i + NEIGHBOR_BARS + 1)):
        if j == i or fam not in families(bars[j].new) or (bars[j].day, fam) in claimed:
            continue
        dist = sc.apart(ev.ex_date, bars[j].day)
        if 1 <= dist <= NEIGHBOR_BARS:
            cands.append((dist, 0 if j > i else 1, j))
    if cands:
        dist, _, j = min(cands)
        claimed.add((bars[j].day, fam))
        return {"cls": "date_shift", "evidence": "provider_before_marker" if j > i else "provider_after_marker",
                "bar": bars[j], "sessions_apart": dist}
    why = ("bar_without_marker" if bar.code is None else
           "marker_kind_unknown" if "?" in bar.comps else "marker_of_other_kind")
    return {"cls": "unconfirmed", "evidence": why, "bar": bar}


def _dispute_for(symbol: str, ev: ProviderEvent, disputes) -> tuple[EventDispute | None, bool]:
    for d in disputes:
        if d.symbol == symbol and d.ex_date == ev.ex_date.isoformat() and d.family == ev.family:
            value = ev.amount if ev.family == CASH else ev.ratio
            same = value is not None and math.isclose(value, d.provider_value, rel_tol=1e-6, abs_tol=1e-9)
            return d, same
    return None, False


def reconcile_listing(*, asset_id: int, symbol: str, provider_id: int, marker_provider_id: int,
                      events: list[ProviderEvent], bars: list[Bar], held: set[int], markers: list[MarkerEvent],
                      provider_window: tuple[date, date] | None, has_source: bool = True, ambiguous: bool = False,
                      ipe_topics: dict[str, set[str]] | None = None, disputes=BR_EVENT_DISPUTES,
                      currency: str = "BRL", sessions: list[date] | None = None,
                      coverage: dict | None = None) -> list[ReconciliationRecord]:
    """Every provider event of one listing + the marker onsets no provider event explains -> records (module notes).
    Pure: the inputs are the ledger rows, the instrument's bars (``instrument_bars``), the held years, the BVMF
    sessions (``sessions``; None = the bars) and the COTAHIST coverage read (``coverage``: held years and the SHA-256
    of each archive, recorded in every row's ``detail.cotahist`` - audit L6)."""
    sc = SessionCounter(sessions, bars)
    start = None                        # v4: the instrument's first bar when it starts AFTER the coverage start
    if bars and held and has_source and not ambiguous:
        first_cov = date(min(held), 1, 1)
        if bars[0].day > first_cov + timedelta(days=PREDATE_GRACE_DAYS):
            start = bars[0].day
    events = sorted(events, key=lambda e: (e.ex_date, e.event_key))
    claimed: set = set()
    res: dict[str, dict] = {}
    # pass 1: the exact onsets (an event on its own onset is never displaced by a neighbour's shift)
    days = [b.day for b in bars]
    if has_source and not ambiguous:
        for ev in events:
            i = bisect.bisect_left(days, ev.ex_date)
            if ev.ex_date.year in held and i < len(bars) and bars[i].day == ev.ex_date:
                b = bars[i]
                if ev.family in families(b.comps) and ev.family in families(b.new):
                    claimed.add((b.day, ev.family))
                elif "?" in b.new and ev.family not in families(b.comps):
                    claimed.add((b.day, UNKNOWN))
    for ev in events:
        res[ev.event_key] = classify(ev, bars, held, claimed, has_source=has_source, ambiguous=ambiguous,
                                     sessions=sc, instrument_start=start)
    # factor evidence of every split-like event (the later factors of each cash event)
    splits = [e for e in events if e.family in (SPLIT, REVERSE) and e.ratio]
    checks = {e.event_key: (factor_check(bars, e.ex_date, e.ratio) if has_source and not ambiguous
                            and e.ex_date.year in held and not (start is not None and e.ex_date < start)
                            else {"verdict": "not_covered", "factor": e.ratio,
                                  "reason": "no held raw COTAHIST bars of this instrument"})
              for e in splits}
    for e in splits:                    # a factor disputed by review taints every value derived through it
        d, same = _dispute_for(symbol, e, disputes)
        if d is not None and same and d.flag == "split_without_price_evidence":
            checks[e.event_key] = {**checks[e.event_key], "dispute": d.dispute_id}
    out: list[ReconciliationRecord] = []
    for ev in events:
        r = res[ev.event_key]
        bar: Bar | None = r.get("bar")
        flags: list[str] = []
        detail: dict[str, Any] = {k: v for k, v in r.items() if k not in ("cls", "evidence", "bar")}
        if not ev.in_ledger:
            flags.append("not_in_ledger")
        if r["evidence"] == "predates_instrument":
            flags.append("predates_instrument")
        if coverage is not None:
            detail["cotahist"] = _coverage_of(coverage, ev.ex_date)
        fs: dict[str, str] = {}
        derived_cash = derived_ratio = None
        if ev.family == CASH:
            kind = _cash_kind(bar.comps) if bar is not None and r["cls"] in ("confirmed", "date_shift") else \
                "cash_unknown"
            fs["event_kind"] = "derived" if kind != "cash_unknown" else "not_published"
            later = [s for s in splits if s.ex_date > ev.ex_date]
            same_day = [s for s in splits if s.ex_date == ev.ex_date]
            if same_day:     # audit L5: a dividend and a split on one ex-date (convention in the module notes)
                flags.append("same_day_split")
                detail["same_day_split"] = {
                    "factors": [x.ratio for x in same_day],
                    "convention": "the cash is per share held BEFORE the same-day split (Yahoo amount x the factors "
                                  "strictly after the ex-date; Yahoo's unit for a same-day pair is NOT VERIFIED); "
                                  "total_return adds it to close x factor"}
            prod = 1.0
            steps = []
            for s in later:
                prod *= s.ratio
                v = checks[s.event_key]["verdict"]
                steps.append({"ex_date": s.ex_date.isoformat(), "factor": s.ratio, "price_check": v})
                if v == "contradicted" or (checks[s.event_key].get("dispute") and v != "verified"):
                    flags.append("derived_with_disputed_factor")
                elif v != "verified":
                    flags.append("later_factor_not_price_verified")
            if ev.amount is not None:
                derived_cash = ev.amount * prod
                fs["derived_cash_amount"] = "derived"
                detail["formula"] = (f"{ev.amount:.6g} (Yahoo, split-adjusted as of the download)"
                                     + "".join(f" x {s['factor']:g} ({s['ex_date']} split, price check "
                                               f"{s['price_check']})" for s in steps)
                                     + f" = {derived_cash:.8g} {currency} per share held on the ex-date")
                detail["later_factors"] = steps
                detail["rounding"] = f"+/- {5e-7 * prod:.2g} (Yahoo publishes 6 decimals of the adjusted amount)"
                if ev.ledger_cash is not None and not math.isclose(ev.ledger_cash, derived_cash, rel_tol=1e-9,
                                                                   abs_tol=1e-12):
                    flags.append("ledger_basis_differs")
                    detail["ledger_cash_amount"] = ev.ledger_cash
            else:
                fs["derived_cash_amount"] = "missing"
        else:
            kind = "grupamento" if ev.family == REVERSE else _split_kind((ipe_topics or {}).get(ev.event_key))
            fs["event_kind"] = "derived" if kind != "bonus_or_split" else "not_published"
            if ev.family == SPLIT and (ipe_topics or {}).get(ev.event_key):
                detail["ipe_topics"] = sorted((ipe_topics or {})[ev.event_key])
            derived_ratio = ev.ratio
            fs["derived_ratio"] = "provided" if ev.ratio is not None else "missing"
            fs["derived_cash_amount"] = "not_applicable"
            chk = checks.get(ev.event_key) or {"verdict": "not_covered"}
            detail["price_check"] = chk
            if chk["verdict"] == "contradicted":         # price says no jump AND the bar has no B / G marker (M3)
                flags.append("split_without_price_evidence")
            elif chk["verdict"] == "mismatch":
                flags.append("factor_price_mismatch")
            elif chk["verdict"] == "marker_confirms_price_inconclusive":
                flags.append("factor_price_unclear")
        d, same = _dispute_for(symbol, ev, disputes)
        resolved = (d is not None and same and d.flag == "split_without_price_evidence"
                    and (checks.get(ev.event_key) or {}).get("verdict") == "verified" and bar is not None
                    and ("B" if (ev.ratio or 1.0) > 1.0 else "G") in bar.comps)
        if resolved:        # v3: the review said "no price evidence"; the raw price and the marker now give it
            flags.append("dispute_resolved_by_price")
            detail["dispute"] = {"id": d.dispute_id, "table": DISPUTES_TABLE, "reference": d.reference,
                                 "evidence": d.evidence,
                                 "resolution": "raw COTAHIST price verifies the factor on a bar carrying the marker: "
                                               "the review no longer applies"}
        elif d is not None:
            if same:
                flags.append(d.flag)
                detail["dispute"] = {"id": d.dispute_id, "table": DISPUTES_TABLE, "reference": d.reference,
                                     "evidence": d.evidence}
            else:
                flags.append("dispute_value_changed")
                detail["dispute"] = {"id": d.dispute_id, "table": DISPUTES_TABLE, "reviewed_value": d.provider_value,
                                     "note": "the provider value changed since the review: the review does not apply "
                                             "as is (human review)"}
        out.append(ReconciliationRecord(
            asset_id=asset_id, provider_id=provider_id, event_key=ev.event_key, corporate_action_id=ev.ledger_id,
            ex_date=ev.ex_date, action_type=ev.action_type, reconciliation_class=r["cls"], evidence=r["evidence"],
            marker_date=bar.day if bar is not None and bar.code else None,
            marker_code=bar.code if bar is not None else None,
            marker_especi=bar.especi if bar is not None and bar.code else None,
            event_kind=kind, provider_amount=ev.amount, derived_cash_amount=derived_cash, derived_ratio=derived_ratio,
            field_status=fs, flags=sorted(set(flags)), detail=detail))
    # marker onsets no provider event explains (inside the provider bars' coverage only)
    if provider_window is not None and has_source and not ambiguous:
        lo, hi = provider_window
        for m in sorted(markers, key=lambda x: (x.ex_date, x.event_key)):
            if not (lo <= m.ex_date <= hi) or (m.ex_date, m.family) in claimed:
                continue
            why = ("kind_not_reported_by_yahoo" if m.family == SUBSCRIPTION else
                   "marker_kind_unknown" if m.family == UNKNOWN else "no_provider_event_of_its_kind")
            kind = m.subtype if m.subtype in SUBTYPE_FAMILY else "unknown"
            out.append(ReconciliationRecord(
                asset_id=asset_id, provider_id=marker_provider_id, event_key=m.event_key,
                corporate_action_id=m.ledger_id, ex_date=m.ex_date, action_type="marker",
                reconciliation_class="marker_without_yahoo", evidence=why, marker_date=m.ex_date, marker_code=m.code,
                marker_especi=m.especi, event_kind=kind,
                field_status={"derived_cash_amount": "not_published", "event_kind": "derived"},
                detail={"provider_window": [lo.isoformat(), hi.isoformat()],
                        **({"cotahist": _coverage_of(coverage, m.ex_date)} if coverage is not None else {})}))
    return out


def _coverage_of(coverage: dict, day: date) -> dict:
    """The COTAHIST coverage a row was derived from: the held years and the SHA-256 of the archive of its year."""
    return {"held_years": list(coverage.get("held_years") or []),
            "archive_sha256": (coverage.get("archives") or {}).get(str(day.year))}


# --- live: reading the held COTAHIST archives once for several instruments -----------------------------------------

def held_instrument_rows(provider, symbols: list[str], *, archives: dict | None = None
                         ) -> tuple[dict[str, pd.DataFrame], dict[str, str], list[int]]:
    """The rows of each COTAHIST instrument (``TICKER`` or ``TICKER@ISIN``) in every HELD year (never a download):
    each year's frame is read once. Returns (rows by symbol, errors by symbol - an ambiguous ticker raises in
    ``instrument_rows`` and is reported, never resolved -, held years)."""
    from lmf_quant.core.errors import ProviderError
    from lmf_quant.data.providers.b3_cotahist import split_provider_symbol

    held = provider.held_years()
    parts: dict[str, dict[int, pd.DataFrame]] = {s: {} for s in symbols}
    for y in held:
        f = provider.held_year_frame(y)
        if f is None:
            continue
        if archives is not None:
            archives[str(y)] = f.attrs.get("source_sha256")
        for s in symbols:
            code, isin = split_provider_symbol(s)
            parts[s][y] = f[(f["codneg"] == code) & ((f["isin"] == isin) if isin else True)]
        del f
    rows, errors = {}, {}
    for s in symbols:
        try:
            rows[s] = provider.instrument_rows(s, held, frame=lambda y, s=s: parts[s].get(y))
        except ProviderError as exc:
            errors[s] = str(exc)
    return rows, errors, held


def _provider_window(session, asset_id: int, provider_id: int) -> tuple[date, date] | None:
    from sqlalchemy import func, select

    from lmf_quant.database.models import PriceBar, SourceBar

    lo, hi = session.execute(select(func.min(PriceBar.ts), func.max(PriceBar.ts)).where(
        PriceBar.asset_id == asset_id, PriceBar.provider_id == provider_id)).one()
    if lo is None:
        lo, hi = session.execute(select(func.min(SourceBar.ts), func.max(SourceBar.ts)).where(
            SourceBar.asset_id == asset_id, SourceBar.provider_id == provider_id)).one()
    if lo is None:      # an events-only source stores no bars: the window of its last download (data.events_only)
        from lmf_quant.database.models import AssetSource

        src = session.scalar(select(AssetSource).where(AssetSource.asset_id == asset_id,
                                                       AssetSource.provider_id == provider_id))
        w = ((src.metadata_ or {}).get("events_only") or {}).get("events_window") if src is not None else None
        return (date.fromisoformat(w[0]), date.fromisoformat(w[1])) if w else None
    return None if lo is None else (lo.date(), hi.date())


def _ipe_topics(session, asset_id: int, provider_id: int) -> dict[str, set[str]]:
    """Topics (bonus / split) of the CVM IPE filings of the CHOSEN announcement cluster of each split event
    (``corporate_action_knowledge.matches`` with ``chosen``; audit M4: never the union of every candidate - a proposal
    or another event of the window must not decide the kind)."""
    from sqlalchemy import select

    from lmf_quant.database.models import CorporateActionKnowledge

    out: dict[str, set[str]] = {}
    for k in session.scalars(select(CorporateActionKnowledge).where(
            CorporateActionKnowledge.asset_id == asset_id, CorporateActionKnowledge.provider_id == provider_id,
            CorporateActionKnowledge.superseded_at.is_(None))):
        topics = {t for m in (k.matches or []) if m.get("chosen") and not m.get("ignored")
                  for t in (m.get("topics") or [])}
        if topics:
            out[k.event_key] = topics
    return out


def listings(session) -> list[dict]:
    """Brazilian listings (BVMF) with a Yahoo source, with their COTAHIST instrument (None when they have none)."""
    from sqlalchemy import select

    from lmf_quant.database.models import Asset, AssetSource, DataProvider

    rows = session.execute(select(Asset, AssetSource, DataProvider.code).join(
        AssetSource, AssetSource.asset_id == Asset.id).join(DataProvider, DataProvider.id == AssetSource.provider_id)
        .where(Asset.exchange.in_(sorted(VENUES)))).all()
    by: dict[int, dict] = {}
    for a, src, code in rows:
        e = by.setdefault(a.id, {"asset": a, "yahoo": None, "cotahist": None})
        if code == "yahoo":
            e["yahoo"] = src
        elif code == "b3_cotahist":
            e["cotahist"] = src
    return [e for e in sorted(by.values(), key=lambda e: e["asset"].symbol) if e["yahoo"] is not None]


def _bvmf_sessions(held: list[int]) -> list[date] | None:
    """The BVMF sessions of the held years (``calendars.expected_sessions``); None without a held year."""
    if not held:
        return None
    from lmf_quant.data.calendars import expected_sessions

    idx, _ = expected_sessions("BVMF", date(min(held), 1, 1), date(max(held), 12, 31))
    return [d.date() for d in idx]


def compute(session, provider=None, *, asset_ids: list[int] | None = None) -> tuple[list[ReconciliationRecord], dict]:
    """The reconciliation records of every Brazilian listing with a Yahoo source (``asset_ids`` restricts), from the
    CURRENT ledger and the HELD COTAHIST archives. Returns (records, report of what was read)."""
    from sqlalchemy import select

    from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
    from lmf_quant.database.models import CorporateAction, DataProvider

    provider = provider or B3CotahistProvider()
    ids = dict((c, i) for i, c in session.execute(select(DataProvider.id, DataProvider.code)).all())
    targets = [e for e in listings(session) if asset_ids is None or e["asset"].id in asset_ids]
    syms = sorted({e["cotahist"].provider_symbol for e in targets if e["cotahist"] is not None})
    archives: dict[str, str | None] = {}
    rows, errors, held = held_instrument_rows(provider, syms, archives=archives) if syms else (
        {}, {}, provider.held_years())
    coverage = {"held_years": held, "archives": archives}
    sessions = _bvmf_sessions(held)
    report: dict[str, Any] = {"rule_version": RULE_VERSION, "held_years": held, "disputes_table": DISPUTES_TABLE,
                              "disputes_sha256": disputes_sha256(), "listings": {}, "errors": errors}
    out: list[ReconciliationRecord] = []
    for e in targets:
        a = e["asset"]
        yid, mid = e["yahoo"].provider_id, ids.get("b3_cotahist")
        led = session.scalars(select(CorporateAction).where(
            CorporateAction.asset_id == a.id, CorporateAction.superseded_at.is_(None),
            CorporateAction.status != "cancelled")).all()
        events = [ProviderEvent(r.event_key, r.action_type, r.ex_date, amount=r.delivered_amount,
                                ratio=(r.ratio_new / (r.ratio_old or 1.0)) if r.ratio_new else None, ledger_id=r.id,
                                ledger_cash=r.cash_amount)
                  for r in led if r.provider_id == yid and r.origin == "embedded_bars"
                  and r.action_type in ("cash_dividend", "split", "reverse_split")]
        for d in BR_EVENT_DISPUTES:          # reviewed events outside the stored provider bars
            if d.symbol == a.symbol and not d.in_ledger and not any(ev.ex_date.isoformat() == d.ex_date
                                                                    for ev in events):
                ex = date.fromisoformat(d.ex_date)
                events.append(ProviderEvent(f"embedded:{'cash_dividend' if d.family == CASH else 'split'}:{ex}",
                                            "cash_dividend" if d.family == CASH else "split", ex,
                                            amount=d.provider_value if d.family == CASH else None,
                                            ratio=d.provider_value if d.family != CASH else None, in_ledger=False))
        markers = [MarkerEvent(r.event_key, r.ex_date, (r.payload or {}).get("code") or "?", r.subtype or "unknown",
                               ledger_id=r.id, especi=(r.payload or {}).get("especi"))
                   for r in led if r.origin == "marker" and r.provider_id == mid]
        sym = e["cotahist"].provider_symbol if e["cotahist"] is not None else None
        inst = instrument_bars(rows.get(sym), held) if sym in rows else []
        recs = reconcile_listing(
            asset_id=a.id, symbol=a.symbol, provider_id=yid, marker_provider_id=mid, events=events, bars=inst,
            held=set(held), markers=markers, provider_window=_provider_window(session, a.id, yid),
            has_source=sym is not None, ambiguous=sym in errors, ipe_topics=_ipe_topics(session, a.id, yid),
            currency=a.currency, sessions=sessions, coverage=coverage)
        out += recs
        report["listings"][a.symbol] = {"asset_id": a.id, "yahoo_events": len(events), "markers": len(markers),
                                        "cotahist_symbol": sym, "bars": len(inst), "records": len(recs)}
    return out, report


def ingest(session, records: list[ReconciliationRecord], *, asset_ids: list[int] | None = None,
           now: datetime | None = None) -> dict:
    """Store the records append-only (same pattern as ``event_knowledge.ingest_knowledge``): same ``record_hash`` as
    the current row -> unchanged; else a new row closes the current one (``superseded_at`` / ``superseded_by``); a
    current row of the listings reconciled whose identity is no longer produced is closed without successor.
    Idempotent."""
    from sqlalchemy import func, insert, select, update

    from lmf_quant.database.models import CorporateActionReconciliation as R

    stamp = now or session.scalar(select(func.clock_timestamp()))   # wall clock (not the transaction start): rules_v8 reads rows by instant
    q = select(R.id, R.asset_id, R.provider_id, R.event_key, R.record_hash).where(R.superseded_at.is_(None))
    if asset_ids is not None:
        q = q.where(R.asset_id.in_(asset_ids))
    current = {(r.asset_id, r.provider_id, r.event_key): r for r in session.execute(q)}
    rep = {"rule_version": RULE_VERSION, "records": len(records), "inserted": 0, "revised": 0, "unchanged": 0,
           "closed": 0}
    live, pending = set(), []
    for rec in records:
        ident = (rec.asset_id, rec.provider_id, rec.event_key)
        live.add(ident)
        old = current.get(ident)
        if old is not None and old.record_hash == rec.record_hash():
            rep["unchanged"] += 1
            continue
        pending.append((rec, old))
    olds = [o.id for _, o in pending if o is not None]
    if olds:
        session.execute(update(R).where(R.id.in_(olds)).values(superseded_at=stamp)
                        .execution_options(synchronize_session=False))
    if pending:
        new_ids = session.execute(insert(R).returning(R.id, sort_by_parameter_order=True),
                                  [{**r.values(), "first_seen_at": stamp} for r, _ in pending]).scalars().all()
        for nid, (_, o) in zip(new_ids, pending, strict=True):
            if o is not None:
                session.execute(update(R).where(R.id == o.id).values(superseded_by=nid)
                                .execution_options(synchronize_session=False))
                rep["revised"] += 1
            else:
                rep["inserted"] += 1
    reconciled = {r.asset_id for r in records} | set(asset_ids or [])
    gone = [r.id for ident, r in current.items() if ident not in live and ident[0] in reconciled]
    if gone:
        session.execute(update(R).where(R.id.in_(gone)).values(superseded_at=stamp)
                        .execution_options(synchronize_session=False))
        rep["closed"] = len(gone)
    session.flush()
    return rep


LEDGER_OVERLAY_FLAGS = {
    "predates_instrument": "the Yahoo ex-date is BEFORE the first COTAHIST bar of this instrument (a predecessor's "
                           "history under the code, e.g. ITAU4 -> ITUB4): NOT applicable to this listing",
    "split_without_price_evidence": "the raw COTAHIST price shows no jump for this Yahoo split factor on a bar "
                                    "without the B / G marker: NOT applied",
    "factor_price_mismatch": "the raw COTAHIST price jump does not match this Yahoo split factor (no B / G marker): "
                             "NOT applied",
}


def ledger_overlay(session, asset_id: int, provider_id: int) -> dict[str, dict]:
    """The reconciliation verdicts that must also travel WITH the provider's ledger rows (audit of A+B, M2 / M4), so
    no rule ever applies them by reading the ledger alone: {event_key: {"flags": [...], "unsupported_reason": str}}
    from the CURRENT reconciliation rows (``LEDGER_OVERLAY_FLAGS``). A disputed split resolved by price is not one."""
    from sqlalchemy import select

    from lmf_quant.database.models import CorporateActionReconciliation as R

    out: dict[str, dict] = {}
    for key, flags in session.execute(select(R.event_key, R.flags).where(
            R.asset_id == asset_id, R.provider_id == provider_id, R.superseded_at.is_(None))):
        hit = [f for f in sorted(flags or []) if f in LEDGER_OVERLAY_FLAGS]
        if hit:
            out[key] = {"flags": [{"code": f, "detail": LEDGER_OVERLAY_FLAGS[f], "source": RULE_VERSION} for f in hit],
                        "unsupported_reason": "B3.6.6 reconciliation: "
                                              + "; ".join(LEDGER_OVERLAY_FLAGS[f] for f in hit)}
    return out


def reflag_ledger(session, *, now: datetime | None = None) -> dict:
    """Write the ``ledger_overlay`` into the CURRENT Yahoo ledger rows of the reconciled listings as NEW versions
    (append-only: same content + ``unsupported_reason`` + the flags; the record hash recomputed from the row, refused
    when it does not reproduce the stored one). The ingestion applies the same overlay (``corporate_actions.ingest``),
    so a later download of the same events writes nothing. Idempotent."""
    from sqlalchemy import func, select

    from lmf_quant.data import corporate_actions as ca
    from lmf_quant.database.models import CorporateAction, DataProvider

    yid = session.scalar(select(DataProvider.id).where(DataProvider.code == "yahoo"))
    stamp = now or session.scalar(select(func.now()))
    rep = {"revised": 0, "unchanged": 0, "hash_not_reproduced": [], "by_flag": {}}
    for e in listings(session):
        ov = ledger_overlay(session, e["asset"].id, yid)
        if not ov:
            continue
        for row in session.scalars(select(CorporateAction).where(
                CorporateAction.asset_id == e["asset"].id, CorporateAction.provider_id == yid,
                CorporateAction.superseded_at.is_(None), CorporateAction.event_key.in_(sorted(ov)))):
            o = ov[row.event_key]
            res = ca.overlay_version(session, row, "yahoo", o["flags"], o["unsupported_reason"], stamp, now)
            if res == "unchanged":
                rep["unchanged"] += 1
            elif res == "hash_not_reproduced":
                rep["hash_not_reproduced"].append([e["asset"].symbol, row.event_key])
            else:
                rep["revised"] += 1
                for f in o["flags"]:
                    rep["by_flag"][f["code"]] = rep["by_flag"].get(f["code"], 0) + 1
    session.flush()
    return rep


class CoverageRegression(ValueError):
    """A reconciliation over FEWER held COTAHIST years than the current rows were derived from (audit L6)."""


def held_years_of_current(session, asset_ids: list[int] | None = None) -> set[int]:
    """The held COTAHIST years recorded in the current rows (``detail.cotahist.held_years``; v1 rows have none)."""
    from sqlalchemy import select

    from lmf_quant.database.models import CorporateActionReconciliation as R

    q = select(R.detail).where(R.superseded_at.is_(None))
    if asset_ids is not None:
        q = q.where(R.asset_id.in_(asset_ids))
    out: set[int] = set()
    for d in session.scalars(q):
        out |= set((d or {}).get("cotahist", {}).get("held_years") or [])
    return out


def reconcile(session, provider=None, *, asset_ids: list[int] | None = None, now: datetime | None = None) -> dict:
    """``compute`` + ``ingest``. REFUSES (``CoverageRegression``, nothing written) when the held COTAHIST years are
    fewer than those the current rows were derived from: a lost archive would turn confirmed events into
    ``not_covered`` versions - a coverage regression is never recorded as a new state."""
    recs, report = compute(session, provider, asset_ids=asset_ids)
    before = held_years_of_current(session, asset_ids)
    lost = sorted(before - set(report["held_years"]))
    if lost:
        raise CoverageRegression(f"reconciliation REFUSED: the held COTAHIST years {lost} of the current rows are not "
                                 "held now (archives lost or another cache directory); nothing was written")
    report["ingest"] = ingest(session, recs, asset_ids=asset_ids if asset_ids is not None
                              else [e["asset"].id for e in listings(session)], now=now)
    return report


# --- reading (run warnings, snapshots) -----------------------------------------------------------------------------

RECONCILIATION_COLUMNS = ["id", "asset_id", "provider", "event_key", "corporate_action_id", "ex_date", "action_type",
                          "rule_version", "reconciliation_class", "evidence", "marker_date", "marker_code",
                          "marker_especi", "event_kind", "provider_amount", "derived_cash_amount", "derived_ratio",
                          "field_status", "flags", "detail", "record_hash", "first_seen_at", "superseded_at",
                          "superseded_by"]
_JSON_COLS = ("field_status", "flags", "detail")


def reconciliation_frame(session, asset_id: int) -> pd.DataFrame:
    """Every version of the reconciliation rows of a listing, in the stable form a dataset snapshot stores (dates /
    instants ISO text, JSON as canonical text, ordered by id)."""
    from sqlalchemy import select

    from lmf_quant.database.models import CorporateActionReconciliation as R
    from lmf_quant.database.models import DataProvider

    rows = session.execute(select(R, DataProvider.code).join(DataProvider, DataProvider.id == R.provider_id)
                           .where(R.asset_id == asset_id).order_by(R.id)).all()
    data = []
    for r, code in rows:
        rec = {}
        for c in RECONCILIATION_COLUMNS:
            v = code if c == "provider" else getattr(r, c)
            if c in _JSON_COLS:
                v = json.dumps(v if v is not None else ([] if c == "flags" else {}), sort_keys=True,
                               separators=(",", ":"))
            elif isinstance(v, (date, datetime)):
                v = v.isoformat()
            rec[c] = v
        data.append(rec)
    return pd.DataFrame(data, columns=RECONCILIATION_COLUMNS)


def current_rows(frame: pd.DataFrame | None, start: date | None = None, end: date | None = None) -> list[dict]:
    """The current rows of a reconciliation frame (JSON decoded, dates parsed), ex-date in [start, end]."""
    if frame is None or len(frame) == 0:
        return []
    out = []
    for r in frame[frame["superseded_at"].isna()].to_dict("records"):
        r = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}   # parquet NaN
        r["ex_date"] = date.fromisoformat(str(r["ex_date"])[:10])
        r["marker_date"] = date.fromisoformat(str(r["marker_date"])[:10]) if r.get("marker_date") else None
        for c in _JSON_COLS:
            v = r.get(c)
            r[c] = json.loads(v) if isinstance(v, str) else (v if v is not None else ({} if c != "flags" else []))
        for c in ("provider_amount", "derived_cash_amount", "derived_ratio"):
            v = r.get(c)
            r[c] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
        if (start is None or r["ex_date"] >= start) and (end is None or r["ex_date"] <= end):
            out.append(r)
    return sorted(out, key=lambda x: (x["ex_date"], x["event_key"]))


def describe(r: dict, currency: str | None = None) -> str:
    """``2025-12-01 0.01765008 BRL jcp (confirmed)`` / ``2024-04-16 x2 desdobramento (confirmed)``."""
    if r.get("derived_ratio") is not None and r["action_type"] != "cash_dividend":
        val = f"x{r['derived_ratio']:g}"
    elif r.get("derived_cash_amount") is not None:
        val = f"{r['derived_cash_amount']:.8g}{' ' + currency if currency else ''}"
    else:
        val = "value unknown"
    bad = [f for f in r.get("flags") or [] if f in DISPUTE_FLAGS]
    cls = r["reconciliation_class"] + (f" {r['evidence']}" if r["reconciliation_class"] != "confirmed"
                                       or r.get("evidence") == "open_window" else "")
    return f"{r['ex_date'].isoformat()} {val} {r.get('event_kind') or ''} ({cls}{'; ' + ', '.join(bad) if bad else ''})"


# --- report and impact estimate ------------------------------------------------------------------------------------

def report(session) -> dict:
    """Counts of the CURRENT rows by class / kind / year / listing and the confirmation rate (BR listings)."""
    from sqlalchemy import select

    from lmf_quant.database.models import Asset
    from lmf_quant.database.models import CorporateActionReconciliation as R

    rows = session.execute(select(R, Asset.symbol).join(Asset, Asset.id == R.asset_id)
                           .where(R.superseded_at.is_(None))).all()
    out: dict[str, Any] = {"rule_version": RULE_VERSION, "rows": len(rows), "by_class": {}, "by_kind": {},
                           "by_listing": {}, "by_year": {}, "flags": {}, "evidence": {}}

    def inc(d, k):
        d[k] = d.get(k, 0) + 1
    prov = [(r, s) for r, s in rows if r.reconciliation_class != "marker_without_yahoo"]
    for r, s in rows:
        inc(out["by_class"], r.reconciliation_class)
        inc(out["by_kind"], f"{r.action_type}/{r.event_kind}")
        inc(out["evidence"], f"{r.reconciliation_class}/{r.evidence}")
        out["by_listing"].setdefault(s, {})
        inc(out["by_listing"][s], r.reconciliation_class)
        out["by_year"].setdefault(str(r.ex_date.year), {})
        inc(out["by_year"][str(r.ex_date.year)], r.reconciliation_class)
        for f in r.flags or []:
            inc(out["flags"], f)
    covered = [r for r, _ in prov if r.reconciliation_class != "not_covered"]
    out["provider_events"] = len(prov)
    out["covered_events"] = len(covered)
    out["confirmation_rate_covered"] = (round(sum(r.reconciliation_class == "confirmed" for r in covered)
                                              / len(covered), 4) if covered else None)
    # audit L3: the ONSET rate is the strong one; ``open_window`` (the marker persists ~8-10 sessions) and
    # ``date_only`` (code outside the table) are weaker and reported apart
    out["onset_rate_covered"] = (round(sum(r.reconciliation_class == "confirmed" and r.evidence == "onset"
                                           for r in covered) / len(covered), 4) if covered else None)
    out["open_window_covered"] = sum(r.evidence == "open_window" for r in covered)
    out["date_only_covered"] = sum(r.reconciliation_class == "date_only" for r in covered)
    out["date_backed_rate_covered"] = (round(sum(r.reconciliation_class in CONFIRMING for r in covered)
                                             / len(covered), 4) if covered else None)
    out["by_listing"] = dict(sorted(out["by_listing"].items()))
    out["by_year"] = dict(sorted(out["by_year"].items()))
    return out


def total_return(bars: list[Bar], events: list[dict], start: date, end: date) -> dict:
    """Return of holding one share across [start, end] on RAW COTAHIST closes: price only, and with ``events``
    ({ex_date, cash (per share held on the ex-date) | ratio}) applied on their ex-date bar (dividend reinvested at
    that close, the split multiplying the shares). An event whose ex-date has no bar in the window is listed in
    ``not_applied`` (never moved to another day)."""
    sel = [b for b in bars if start <= b.day <= end and b.close]
    if len(sel) < 2:
        return {"bars": len(sel), "price_return": None, "total_return": None}
    on = {b.day: b for b in sel}
    by_day: dict[date, dict] = {}
    not_applied = []
    for e in events:
        if e["ex_date"] in on and e["ex_date"] != sel[0].day:
            d = by_day.setdefault(e["ex_date"], {"cash": 0.0, "ratio": 1.0})
            d["cash"] += e.get("cash") or 0.0
            d["ratio"] *= e.get("ratio") or 1.0
        elif start < e["ex_date"] <= end:
            not_applied.append(e["ex_date"].isoformat())
    growth = 1.0
    for prev, cur in zip(sel, sel[1:], strict=False):
        ev = by_day.get(cur.day)
        num = cur.close * (ev["ratio"] if ev else 1.0) + (ev["cash"] if ev else 0.0)
        growth *= num / prev.close
    return {"bars": len(sel), "from": sel[0].day.isoformat(), "to": sel[-1].day.isoformat(),
            "price_return": sel[-1].close / sel[0].close - 1.0, "total_return": growth - 1.0,
            "events_applied": len(by_day), "not_applied": not_applied}


JCP_SHARE = {"jcp": (1.0, 1.0), "dividend": (0.0, 0.0), "rendimento": (0.0, 0.0), "dividend_or_rendimento": (0.0, 0.0)}


def irrf_range(bars: list[Bar], events: list[dict], start: date, end: date,
               rate: float = JCP_WITHHOLDING) -> dict:
    """Total return NET of the JCP withholding (estimate; module notes M2): each cash event loses ``rate`` x its JCP
    share; the share comes from the marker kind (``JCP_SHARE``), INDETERMINATE kinds (EDJ, ERJ, unknown) give a range
    (low: all JCP, high: none). Dividends are exempt; rendimento of a share is treated as not JCP (NOT VERIFIED)."""
    def net(which: int):
        out = []
        for e in events:
            if e.get("cash") is None:
                out.append(e)
                continue
            share = JCP_SHARE.get(e.get("kind"), (1.0, 0.0))[which]
            out.append({**e, "cash": e["cash"] * (1.0 - rate * share)})
        return out
    gross = total_return(bars, events, start, end)
    low, high = total_return(bars, net(0), start, end), total_return(bars, net(1), start, end)
    kinds: dict[str, int] = {}
    for e in events:
        if e.get("cash") is not None and start < e["ex_date"] <= end:
            kinds[e.get("kind") or "?"] = kinds.get(e.get("kind") or "?", 0) + 1
    return {"rate": rate, "gross_total_return": gross["total_return"], "net_low": low["total_return"],
            "net_high": high["total_return"], "cash_events_by_kind": dict(sorted(kinds.items()))}


def impact(session, symbols: list[str], start: date, end: date, provider=None, *,
           in_memory_events: dict[str, list[ReconciliationRecord]] | None = None) -> dict:
    """Estimated effect (NOTHING applied to any run) of the reconciled values on the RAW COTAHIST bars of each listing
    (``symbols`` = listing symbols; the COTAHIST instrument is the listing's primary or secondary COTAHIST source):
    raw price return vs total return with (a) the CONFIRMED values (classes confirmed / date_shift / date_only, at the
    marker date for a shift; disputed values excluded), (b) every Yahoo value, and (c) the Yahoo-bars total return of
    the listing (provider basis) when stored. ``in_memory_events``: records computed outside the table (a listing
    without a Yahoo source, e.g. ITUB4, from an in-memory Yahoo read) - labelled as such.

    Audit 2026-10-23: (M1) the Yahoo bars are cut at ``end`` and the comparison ``aligned`` runs on the SAME window for
    both series ([max(start, first raw, first Yahoo), min(end, last raw, last Yahoo)]); this only validates the
    DERIVATION (the values ARE Yahoo's - an independent check of a value exists only for the reviewed disputes).
    (M2) every total return reinvests the GROSS amount; ``irrf_estimate`` gives the net-of-withholding range: JCP pays
    ``JCP_WITHHOLDING`` (15%) at source, dividends none - EJ = JCP, ED / ER / EDR = not JCP, EDJ / ERJ / unknown =
    INDETERMINATE (low: all JCP, high: none)."""
    from sqlalchemy import select

    from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
    from lmf_quant.database.models import Asset, AssetSource, DataProvider, PriceBar

    provider = provider or B3CotahistProvider()
    out: dict[str, Any] = {"window": [start.isoformat(), end.isoformat()], "listings": {}}
    for sym in symbols:
        a = session.scalar(select(Asset).where(Asset.symbol == sym, Asset.exchange.in_(sorted(VENUES)),
                                               Asset.is_active.is_(True)))
        if a is None:
            out["listings"][sym] = {"error": "listing not found"}
            continue
        srcs = {c: s for s, c in session.execute(select(AssetSource, DataProvider.code).join(
            DataProvider, DataProvider.id == AssetSource.provider_id).where(AssetSource.asset_id == a.id)).all()}
        cot = srcs.get("b3_cotahist")
        if cot is None:
            out["listings"][sym] = {"error": "no COTAHIST source"}
            continue
        rows, errors, held = held_instrument_rows(provider, [cot.provider_symbol])
        if errors:
            out["listings"][sym] = {"error": errors[cot.provider_symbol]}
            continue
        bars = instrument_bars(rows[cot.provider_symbol], held)
        if in_memory_events and sym in in_memory_events:
            recs = [{**r.values(), "ex_date": r.ex_date, "marker_date": r.marker_date} for r in in_memory_events[sym]]
            basis = "in-memory Yahoo read (not stored)"
        else:
            recs = current_rows(reconciliation_frame(session, a.id))
            basis = "corporate_action_reconciliation (current rows)"
        prov_recs = [r for r in recs if r["reconciliation_class"] != "marker_without_yahoo"]

        def ev(r):
            day = r["marker_date"] if r["reconciliation_class"] == "date_shift" and r.get("marker_date") else \
                r["ex_date"]
            if r["action_type"] == "cash_dividend":
                return {"ex_date": day, "cash": r.get("derived_cash_amount"), "kind": r.get("event_kind")}
            return {"ex_date": day, "ratio": r.get("derived_ratio")}
        conf = [ev(r) for r in prov_recs if r["reconciliation_class"] in CONFIRMING
                and not set(r.get("flags") or []) & set(DISPUTE_FLAGS)]
        every = [ev(r) for r in prov_recs]
        res = {"cotahist_symbol": cot.provider_symbol, "basis": basis,
               "raw_vs_confirmed": total_return(bars, conf, start, end),
               "raw_vs_all_yahoo": total_return(bars, every, start, end),
               "classes_in_window": {}}
        for r in recs:
            if start <= r["ex_date"] <= end:
                res["classes_in_window"][r["reconciliation_class"]] = res["classes_in_window"].get(
                    r["reconciliation_class"], 0) + 1
        res["irrf_estimate"] = {"confirmed": irrf_range(bars, conf, start, end),
                                "all_yahoo": irrf_range(bars, every, start, end)}
        y = srcs.get("yahoo")
        if y is not None and y.role == "primary":
            pb = session.execute(select(PriceBar.ts, PriceBar.close, PriceBar.dividends).where(
                PriceBar.asset_id == a.id, PriceBar.provider_id == y.provider_id,
                PriceBar.ts >= datetime(start.year, start.month, start.day, tzinfo=UTC),
                PriceBar.ts < datetime(end.year, end.month, end.day, tzinfo=UTC) + timedelta(days=1))
                .order_by(PriceBar.ts)).all()
            raw_in = [b.day for b in bars if start <= b.day <= end and b.close]
            if len(pb) >= 2 and raw_in:
                lo = max(start, pb[0].ts.date(), raw_in[0])
                hi = min(end, pb[-1].ts.date(), raw_in[-1])
                ys = [p for p in pb if lo <= p.ts.date() <= hi]
                g = 1.0
                for p0, p1 in zip(ys, ys[1:], strict=False):
                    g *= (p1.close + (p1.dividends or 0.0)) / p0.close
                res["aligned"] = {"from": lo.isoformat(), "to": hi.isoformat(),
                                  "raw_vs_confirmed": total_return(bars, conf, lo, hi),
                                  "raw_vs_all_yahoo": total_return(bars, every, lo, hi),
                                  "yahoo_bars": {"from": ys[0].ts.date().isoformat(),
                                                 "to": ys[-1].ts.date().isoformat(),
                                                 "total_return": g - 1.0,
                                                 "price_return": ys[-1].close / ys[0].close - 1.0}}
        out["listings"][sym] = res
    return out


def in_memory_records(asset, yahoo_bars: pd.DataFrame, provider=None, *, session=None) -> list[ReconciliationRecord]:
    """Reconciliation of a Yahoo history read IN MEMORY (never stored: a listing without a Yahoo source - ITUB4 -
    must not get one, the source would complement its primary bars) against the listing's held COTAHIST bars; for
    the impact report only."""
    from sqlalchemy import select

    from lmf_quant.data.corporate_actions import embedded_records
    from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
    from lmf_quant.database.models import AssetSource, DataProvider

    provider = provider or B3CotahistProvider()
    cot = session.execute(select(AssetSource).join(DataProvider, DataProvider.id == AssetSource.provider_id).where(
        AssetSource.asset_id == asset.id, DataProvider.code == "b3_cotahist")).scalar_one()
    rows, errors, held = held_instrument_rows(provider, [cot.provider_symbol])
    recs = embedded_records(yahoo_bars, "yahoo", currency=asset.currency)
    events = [ProviderEvent(r.event_key, r.action_type, r.ex_date, amount=r.delivered_amount,
                            ratio=r.ratio(), ledger_cash=r.cash_amount, in_ledger=False) for r in recs]
    bars = instrument_bars(rows.get(cot.provider_symbol), held)
    return reconcile_listing(asset_id=asset.id, symbol=asset.symbol, provider_id=0, marker_provider_id=0,
                             events=events, bars=bars, held=set(held), markers=[], provider_window=None,
                             ambiguous=cot.provider_symbol in errors, currency=asset.currency,
                             sessions=_bvmf_sessions(held))


def main(argv: list[str] | None = None) -> int:
    """``reconcile`` (store, append-only) | ``report`` | ``impact --symbols BBAS3,PETR4 --start --end
    [--yahoo-in-memory ITUB4 --network]``."""
    import argparse

    from lmf_quant.database.session import _session_factory

    ap = argparse.ArgumentParser(prog="lmf_quant.data.br_event_reconciliation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reconcile")
    sub.add_parser("report")
    im = sub.add_parser("impact")
    im.add_argument("--symbols", default="BBAS3,PETR4,VALE3,WEGE3")
    im.add_argument("--start", default="2024-01-01")
    im.add_argument("--end", default="2026-09-30")
    im.add_argument("--yahoo-in-memory", default="", help="listings without a Yahoo source to read IN MEMORY")
    im.add_argument("--network", action="store_true", help="required for --yahoo-in-memory (one Yahoo call each)")
    args = ap.parse_args(argv)
    with _session_factory()() as session:
        if args.cmd == "reconcile":
            out = reconcile(session)
            session.commit()
        elif args.cmd == "report":
            out = report(session)
        else:
            start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
            extra: dict[str, list[ReconciliationRecord]] = {}
            mem = [s for s in args.yahoo_in_memory.split(",") if s]
            if mem and not args.network:
                raise SystemExit("--yahoo-in-memory reads Yahoo: pass --network explicitly")
            if mem:
                from sqlalchemy import select

                from lmf_quant.core.enums import Frequency
                from lmf_quant.data.providers.yahoo import YahooFinanceProvider
                from lmf_quant.database.models import Asset

                yp = YahooFinanceProvider()
                for s in mem:
                    a = session.scalar(select(Asset).where(Asset.symbol == s, Asset.exchange.in_(sorted(VENUES)),
                                                           Asset.is_active.is_(True)))
                    bars = yp.fetch_bars(f"{s}.SA", Frequency.D1, date(2000, 1, 1), date.today())
                    extra[s] = in_memory_records(a, bars, session=session)
            out = impact(session, [s for s in args.symbols.split(",") if s] + [s for s in mem if s not in
                                                                              args.symbols.split(",")],
                         start, end, in_memory_events=extra)
            if extra:
                out["in_memory_classes"] = {s: {c: sum(r.reconciliation_class == c for r in recs)
                                                for c in RECONCILIATION_CLASSES} for s, recs in extra.items()}
                out["in_memory_rows"] = {s: [describe({**r.values(), "ex_date": r.ex_date}, "BRL") for r in recs
                                             if r.ex_date >= start] for s, recs in extra.items()}
    print(json.dumps(out, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
