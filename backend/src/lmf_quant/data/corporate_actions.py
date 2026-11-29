"""Corporate-actions LEDGER (B3.6.1-B3.6.3).

What this module is
-------------------
Events are first-class, append-only, point-in-time data in ``corporate_actions`` (``models.CorporateAction``), one row
per VERSION of an event as one provider reported it for one LISTING. The ledger is NOT an input of the engine: the bars
(``price_bars`` / ``source_bars``) keep their embedded ``dividends`` / ``split_ratio`` columns as the only numeric input
until an explicit ``rules_v7`` (B3.6.4/5). Here:

* the normalized contract ``CorporateActionRecord`` (+ ``CorporateActionBatch``) and the converters of every source:
  Alpaca's dataset (``alpaca_records``), Sina's 分红配股 rows (``sina_records``), the steps Tencent applies from Sina's
  factor (``derived_factor_records``) and the events embedded in any provider's bars (``embedded_records``);
* validation (Phase H, ``validate``) with a deterministic, auditable conflict policy;
* append-only ingestion with revisions (``ingest``) and the download hook of the data service (``ingest_download``);
* reconciliation ledger x bars (I2, ``reconcile``), cross-source comparison (I4, ``compare_sources``), the event
  source of each interval of a run's bars (I3, ``event_source_intervals``);
* the run warnings (``run_warnings``: ``unsupported_corporate_action``, ``corporate_action_reconciliation``,
  ``corporate_action_on_complemented_session``, ``event_currency_converted``) - warnings only, no number changes;
* the backfill of the live ledger and its report (``python -m lmf_quant.data.corporate_actions backfill|report``).

Invariants (tested)
-------------------
* I1 - the ledger is never applied over bars already on the provider's basis (``price_basis = provider``): nothing in
  the platform applies it to bars in this phase, so I1 holds by construction; ``assert_not_reapplied`` is the guard a
  future path (B3.6.5) must call - it is NOT wired into any code path today (honest status, audit 2026-10-17), only
  tested. Mutation tests show what I2 reports if the events were applied twice.
* V1 (listing bounds) cannot reject anything for a listing without ``listed_at`` (most Alpaca listings): an event of
  a ticker's previous occupant before the listing existed is then accepted - documented limitation.
* I2 - per listing and bar: ``bars.dividends[t] ~= sum of the events' cash on the bar's basis`` and
  ``bars.split_ratio[t] ~= product of the ratios``, for the events of the SAME provider as the bars (relative tolerance
  ``RECONCILE_TOL``). A divergence is an alert, never a correction.
* I3 - per listing and date interval exactly ONE provider's events reach the engine: the bars' (primary, or the backfill
  source before the boundary). A session filled from a secondary carries NO event (``sources.complement``): when the
  ledger has an event that day it is reported (``corporate_action_on_complemented_session``) - never filled in.
* I4 - events of different providers of one listing are COMPARED (``compare_sources``), never merged or averaged.

Conflict / validation policy (deterministic, auditable: every decision is in the ingestion report - appended to the
bars' ``data_ingestions`` lineage, or an audit row ``frequency = "ca"``, ``status = "ledger_audit"`` - and the flags
on the rows themselves)
* REJECTED (not stored, listed in the report): no ex-date (insufficient temporal information), unknown action type, a
  non-finite or non-positive factor / rights price, a negative cash amount, a split-like event without factor, a cash
  event without amount, an event reported for ANOTHER symbol than the listing's (wrong listing), an ex-date outside
  the listing's life [listed_at, delisted_at], the same ``event_key`` twice in one batch with different content
  (conflict: neither copy is chosen).
* POSSIBLE DUPLICATES (H2, audit 2026-10-17) are STORED: the second copy of an event with the same type, ex / record /
  payment / process dates and terms (subtype ignored) under another key gets ``possible_duplicate`` (``of`` = the
  first key); same terms with another payment / process date gets ``same_terms_other_payment`` (informational). I2
  expects one copy and reports bars that carry the sum (``duplicates_summed``, run warning
  ``possible_duplicate_corporate_action``). Events that differ in their counterpart (``COUNTERPART_FIELDS``: two
  acquirees of one merger day, two name changes) are not duplicates. A pair REVIEWED by a human with evidence
  (``data.corporate_action_reviews``, decision of the user 2026-10-18) carries the review's flag instead:
  ``reviewed_duplicate`` (never expected; the Alpaca bars of the actions basis v2 do not apply it; bars that still sum
  it warn ``duplicate_corporate_action_in_bars``) and ``reviewed_kept`` on its twin, or ``reviewed_legitimate`` on both
  copies of two real distributions (both expected: no warning).
* MARKER-ONLY events (``marker_only``: a known type without amount / factor, e.g. the COTAHIST ESPECI ex-markers -
  gate B3.6.6, not ingested yet) are accepted without amount / factor when they carry an ``unsupported_reason``;
  flagged ``marker_only``, never applied nor reconciled as a value.
* STORED WITH A FLAG (``quality_flags``): currency missing or different from the listing's, announcement after the
  ex-date, payment before the record date, record date more than ``RECORD_GAP_DAYS`` from the ex-date, cancelled.
* Revisions: inside a batch's ``window`` an event whose normalized content (``record_hash``) changed gets a NEW row and
  closes the previous one (``superseded_at`` / ``superseded_by``); an event absent from the batch is closed without a
  successor (a source queried by PROCESS date - Alpaca - closes only events whose process date it covered, H1); an
  EMPTY batch and a batch that would close more than ``MASS_CLOSURE_SHARE`` (and more than ``MASS_CLOSURE_MIN``) of the
  window close nothing (alert, M3); OUTSIDE the window nothing is revised (M2). A cancellation is a new version with
  status ``cancelled``. Nothing is ever deleted (a full refresh of the bars deletes their ``data_ingestions`` rows:
  ``ingestion_id`` becomes NULL, the row's ``lineage`` keeps the download's identity; a listing with ledger rows cannot
  be deleted - FK RESTRICT). Versions are stamped with the database clock unless a caller passes ``now``.

Amount conventions
------------------
``cash_amount``: cash per share held at the event, NOT split-adjusted, in ``cash_currency`` units (a sub-unit price
scale is applied: London pence -> GBP). Alpaca ``rate`` and Sina 派息/10 (pre-tax, per OLD share) are on that basis.
Embedded records: ``delivered_amount`` = the bar's value (split-adjusted as of the download), ``cash_amount`` =
delivered x product of the split ratios strictly after the bar (the bars' own history) x price scale - only when that
history is complete up to the download (``basis_complete``), otherwise None (``field_status`` ``missing``) - so a later
split that re-scales Yahoo's history is NOT a revision (the hash uses the normalized value).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from lmf_quant.database.models import CORPORATE_ACTION_ORIGINS, CORPORATE_ACTION_TYPES

log = logging.getLogger(__name__)

ACTION_TYPES = CORPORATE_ACTION_TYPES
ORIGINS = CORPORATE_ACTION_ORIGINS
STATUSES = ("announced", "implemented", "cancelled")
# field_status values (the four states the plan distinguishes + a documented rule)
PROVIDED, MISSING, NOT_PUBLISHED, NOT_APPLICABLE, DERIVED = "provided", "missing", "not_published", "not_applicable", \
    "derived"
FIELD_STATES = (PROVIDED, MISSING, NOT_PUBLISHED, NOT_APPLICABLE, DERIVED)
DATE_FIELDS = ("record_date", "payment_date", "effective_date", "announcement_date", "source_last_cum_date")
NUM_FIELDS = ("cash_amount", "ratio_new", "ratio_old", "rights_ratio", "rights_price", "delivered_amount")
OPTIONAL_FIELDS = DATE_FIELDS + ("announced_at", "cash_amount", "cash_currency", "ratio_new", "ratio_old",
                                 "rights_ratio", "rights_price")
SPLIT_LIKE = ("split", "reverse_split", "bonus_issue")
# event types the platform's bars can carry (applied by some ingestion path); every other type is NOT applied
APPLIED_TYPES = ("cash_dividend", "split", "reverse_split", "bonus_issue", "rights_issue", "reference_factor")
CASH_FIELDS = ("cash_amount", "cash_currency")
RATIO_FIELDS = ("ratio_new", "ratio_old")
RIGHTS_FIELDS = ("rights_ratio", "rights_price")
RECONCILE_TOL = 1e-6          # relative, I2 (float round trips of the stored bars are ~1e-15)
SOURCE_AGREEMENT_TOL = 1e-3   # relative, I4 (providers round amounts differently)
RECORD_GAP_DAYS = 31
HASH_DIGITS = 12              # significant digits of floats in the canonical hash (no false revision from 1-ulp noise)
EMBEDDED_RECENT_DAYS = 10     # a stored history ending this close to its download has a complete split basis
LEDGER_KEY_PREFIX = "corporate_actions:"


# --- contract

@dataclass(frozen=True)
class CorporateActionRecord:
    """One event as one provider reported it, normalized (module notes). ``symbol``: the symbol the SOURCE gave the
    event for (wrong-listing check); ``group``: the source row it belongs to (a Sina row with bonus AND cash gives two
    records of one group)."""

    provider: str
    origin: str
    event_key: str
    action_type: str
    ex_date: date | None
    status: str = "implemented"
    subtype: str | None = None
    record_date: date | None = None
    payment_date: date | None = None
    effective_date: date | None = None
    announcement_date: date | None = None
    source_last_cum_date: date | None = None
    announced_at: datetime | None = None
    knowledge_basis: str = "ex_date_fallback"
    cash_amount: float | None = None
    cash_currency: str | None = None
    tax_basis: str = "unknown"
    ratio_new: float | None = None
    ratio_old: float | None = None
    rights_ratio: float | None = None
    rights_price: float | None = None
    delivered_amount: float | None = None
    delivered_basis: str | None = None
    field_status: dict = field(default_factory=dict)
    unsupported_reason: str | None = None
    external_ids: dict = field(default_factory=dict)
    payload: dict = field(default_factory=dict)
    symbol: str | None = None
    group: str | None = None
    # a MARKER-ONLY event: the source says THAT an event of a known type happens on the ex-date, without its amount or
    # factor (e.g. the COTAHIST ESPECI ex-markers ED / EJ / EB ... - gate B3.6.6, not ingested yet). Accepted without
    # amount / factor, stored with the flag ``marker_only`` and an ``unsupported_reason`` (never applied, never
    # reconciled as a value); amounts stay None with field_status ``not_published``.
    marker_only: bool = False

    def ratio(self) -> float | None:
        """Shares after / shares before of a split-like event (``ratio_new / ratio_old``)."""
        if self.ratio_new is None:
            return None
        return self.ratio_new / (self.ratio_old or 1.0)

    def economic(self) -> dict:
        """The fields whose change is a REVISION of the event (the hash input). ``delivered_amount`` enters only when
        the normalized ``cash_amount`` is unknown (module notes: a provider re-scaling its history is no revision)."""
        out = {k: getattr(self, k) for k in ("action_type", "subtype", "status", "ex_date", *DATE_FIELDS,
                                              "announced_at", "knowledge_basis", "cash_amount", "cash_currency",
                                              "tax_basis", "ratio_new", "ratio_old", "rights_ratio", "rights_price",
                                              "unsupported_reason")}
        out["field_status"] = dict(sorted(self.field_status.items()))
        if self.marker_only:
            out["marker_only"] = True
        if self.cash_amount is None and self.delivered_amount is not None:
            close = (self.payload or {}).get("bar_close")
            if close:
                # an embedded amount on an INCOMPLETE split basis (Yahoo backfill): the dividend / close ratio of its
                # bar is basis-free, so a later re-scaling of the provider's history is no revision (audit LOW)
                out["delivered_yield"] = self.delivered_amount / close
            else:
                out["delivered"] = [self.delivered_amount, self.delivered_basis]
        return out

    def record_hash(self) -> str:
        return hashlib.sha256(_canonical(self.economic())).hexdigest()

    def legacy_record_hash(self) -> str:
        """The hash of the first B3.6 version (delivered amount instead of its yield): rows written by it still
        compare equal, so the new definition never revises the existing ledger by itself."""
        out = self.economic()
        if "delivered_yield" in out:
            out.pop("delivered_yield")
            out["delivered"] = [self.delivered_amount, self.delivered_basis]
        return hashlib.sha256(_canonical(out)).hexdigest()


@dataclass
class CorporateActionBatch:
    """What ``DataProvider.fetch_corporate_actions`` returns: the records of one provider / origin for one provider
    symbol and the ex-date ``window`` over which the batch is AUTHORITATIVE (``None`` = open bound): inside it an event
    of the ledger absent from the batch has disappeared at the source and a changed one is revised; OUTSIDE it the
    ledger is never touched (only new events are added). ``process_window``: a source that filters by PROCESS date
    (Alpaca) - an event is judged disappeared only when its recorded process date is inside it."""

    provider: str
    provider_symbol: str
    origin: str
    window: tuple[date | None, date | None]
    records: list[CorporateActionRecord]
    lineage: dict = field(default_factory=dict)
    process_window: tuple[date, date] | None = None
    # an explicit RE-DERIVATION under a new rule (e.g. the ESPECI onset rule v2, audit 2026-10-19): a current event of
    # the window the batch no longer derives is WITHDRAWN - a new version (status ``cancelled``, flag
    # ``withdrawn_by_rule`` with this text) instead of a silent closure; the mass-closure guard does not apply (the same
    # held files, another rule), the empty-batch guard does
    rule_change: str | None = None


def _num(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return float(f"{v:.{HASH_DIGITS}g}") if math.isfinite(v) else repr(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _jsonable(v: Any) -> Any:
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return _num(v)


def _canonical(obj: Any) -> bytes:
    return json.dumps(_jsonable(obj), sort_keys=True, separators=(",", ":"), default=str).encode()


def _day(v: Any) -> date | None:
    if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    if isinstance(v, pd.Timestamp):
        return v.date()
    return date.fromisoformat(str(v)[:10])


def _status(rec_fields: dict, published: tuple[str, ...], applicable: tuple[str, ...]) -> dict:
    """field_status of the optional fields: provided when filled; else missing when the source publishes the field,
    not_applicable when the action type has no such field, not_published otherwise."""
    out = {}
    for f in OPTIONAL_FIELDS:
        v = rec_fields.get(f)
        if v is not None:
            out[f] = PROVIDED
        elif f not in applicable:
            out[f] = NOT_APPLICABLE
        else:
            out[f] = MISSING if f in published else NOT_PUBLISHED
    return out


def _applicable(action_type: str) -> tuple[str, ...]:
    base = DATE_FIELDS + ("announced_at",)
    if action_type in ("cash_dividend", "capital_return", "merger"):
        return base + CASH_FIELDS + RATIO_FIELDS * (action_type == "merger")
    if action_type in SPLIT_LIKE or action_type in ("stock_dividend", "spin_off", "reference_factor"):
        return base + RATIO_FIELDS
    if action_type == "rights_issue":
        return base + RIGHTS_FIELDS
    return base + CASH_FIELDS + RATIO_FIELDS


def make_record(provider: str, origin: str, event_key: str, action_type: str, ex_date: date | None, *,
                published: tuple[str, ...] = (), derived: tuple[str, ...] = (), **kw) -> CorporateActionRecord:
    """A record with its ``field_status`` filled (``_status``); ``derived`` fields are marked ``derived``."""
    fs = _status(kw, published, _applicable(action_type))
    for f in derived:
        if kw.get(f) is not None:
            fs[f] = DERIVED
    fs.update(kw.pop("field_status", {}) or {})
    return CorporateActionRecord(provider=provider, origin=origin, event_key=event_key, action_type=action_type,
                                 ex_date=ex_date, field_status=fs, **kw)


# --- converters

ALPACA_PUBLISHED = ("record_date", "payment_date", "cash_amount", "ratio_new", "ratio_old")
ALPACA_UNSUPPORTED = "{kind} on {when}: reported by Alpaca, NOT applied to the prices (no adjustment rule)"


def _alpaca_status(item: dict, today: date) -> str:
    """Alpaca publishes no status: ``implemented`` once the ex / effective date is on or before the ingestion day,
    ``announced`` before (a future event the API already lists) - ``field_status["status"] = derived``."""
    when = _day(item.get("ex_date")) or _day(item.get("effective_date")) or _day(item.get("process_date"))
    return "implemented" if when is None or when <= today else "announced"


def alpaca_records(actions: dict, symbol: str, today: date) -> list[CorporateActionRecord]:
    """Alpaca ``/v1/corporate-actions`` items ({kind: [items]}) -> records. Applied kinds (``alpaca.APPLIED_ACTIONS``):
    splits (``new_rate``/``old_rate``) and cash dividends (``rate`` per share, USD - Alpaca publishes no currency: the
    listing currency, ``derived``, the same rule the bars' ``apply_actions`` uses). Every other kind is recorded with
    ``unsupported_reason`` when it affects the holders of THIS listing (merger acquiree, spin-off parent, stock
    dividend, rights, redemptions...); the acquirer side of a merger, a spun-off child and a name change are recorded
    without one. Status: ``_alpaca_status``. Knowledge basis: ``ex_date_fallback`` (Alpaca publishes no declaration
    date)."""
    sym = symbol.upper()
    out: list[CorporateActionRecord] = []
    for kind in sorted(actions):
        items = actions.get(kind) or []
        if not isinstance(items, list):
            continue
        for it in items:
            out.append(_alpaca_record(kind, it, sym, today))
    return out


def _alpaca_record(kind: str, it: dict, sym: str, today: date) -> CorporateActionRecord:
    ex = _day(it.get("ex_date"))
    eff = _day(it.get("effective_date"))
    key = f"alpaca:{it['id']}" if it.get("id") else f"alpaca:{kind}:{it.get('ex_date') or it.get('effective_date')}"
    common = dict(record_date=_day(it.get("record_date")), payment_date=_day(it.get("payable_date")),
                  effective_date=eff, status=_alpaca_status(it, today),
                  external_ids={k: it[k] for k in ("id", "cusip", "new_cusip", "source_cusip", "acquirer_cusip",
                                                   "acquiree_cusip") if it.get(k)},
                  payload={"kind": kind, **it}, field_status={"status": DERIVED})
    symbols = [it.get(k) for k in ("symbol", "acquirer_symbol", "acquiree_symbol", "source_symbol", "new_symbol",
                                   "old_symbol") if it.get(k)]
    reported = (symbols[0] if len(symbols) == 1 else (sym if sym in symbols else (symbols[0] if symbols else None)))
    when = ex or eff
    if kind in ("forward_splits", "reverse_splits"):
        new, old = it.get("new_rate"), it.get("old_rate")
        return make_record("alpaca", "dataset", key, "split" if kind == "forward_splits" else "reverse_split", ex,
                           published=ALPACA_PUBLISHED, ratio_new=_pos(new), ratio_old=_pos(old), symbol=reported,
                           **common)
    if kind == "cash_dividends":
        return make_record("alpaca", "dataset", key, "cash_dividend", ex, published=ALPACA_PUBLISHED,
                           derived=() if it.get("currency") else ("cash_currency",),
                           subtype="special" if it.get("special") else None,
                           cash_amount=_float(it.get("rate")), cash_currency=(it.get("currency") or "USD").upper(),
                           delivered_amount=_float(it.get("rate")), delivered_basis="per_share_at_event",
                           symbol=reported, **common)
    if kind in ("cash_mergers", "stock_mergers", "stock_and_cash_mergers"):
        role = ("acquiree" if it.get("acquiree_symbol") == sym else "acquirer" if it.get("acquirer_symbol") == sym
                else "role_unknown")
        # cash per acquiree share: ``rate`` of a cash merger, ``cash_rate`` of a stock-and-cash merger
        cash = (_float(it.get("rate")) if kind == "cash_mergers" else
                _float(it.get("cash_rate")) if kind == "stock_and_cash_mergers" else None)
        return make_record("alpaca", "dataset", key, "merger", when, published=ALPACA_PUBLISHED, subtype=role,
                           cash_amount=cash, cash_currency="USD" if cash is not None else None,
                           derived=("cash_currency",),
                           ratio_new=_pos(it.get("acquirer_rate")), ratio_old=_pos(it.get("acquiree_rate")),
                           unsupported_reason=None if role == "acquirer" else ALPACA_UNSUPPORTED.format(
                               kind=f"{kind[:-1]} ({role})", when=when),
                           symbol=reported, **common)
    if kind == "spin_offs":
        role = ("parent" if it.get("source_symbol") == sym else "spun_off_entity" if it.get("new_symbol") == sym
                else "role_unknown")
        return make_record("alpaca", "dataset", key, "spin_off", when, published=ALPACA_PUBLISHED, subtype=role,
                           ratio_new=_pos(it.get("new_rate")), ratio_old=_pos(it.get("source_rate")),
                           unsupported_reason=None if role == "spun_off_entity" else ALPACA_UNSUPPORTED.format(
                               kind=f"spin_off ({role})", when=when),
                           symbol=reported, **common)
    if kind in ("name_changes", "symbol_changes"):
        proc = _day(it.get("process_date"))
        return make_record("alpaca", "dataset", key, "other", when or proc, published=ALPACA_PUBLISHED,
                           subtype="name_change", derived=(), symbol=reported,
                           **{**common, "field_status": {"status": DERIVED,
                                                         **({"ex_date": DERIVED} if when is None and proc else {})}})
    atype = {"stock_dividends": "stock_dividend", "rights_distributions": "rights_issue",
             "redemptions": "capital_return"}.get(kind, "other")
    rate = _float(it.get("rate"))
    return make_record("alpaca", "dataset", key, atype, when, published=ALPACA_PUBLISHED,
                       subtype=None if atype != "other" else kind[:-1] if kind.endswith("s") else kind,
                       delivered_amount=rate, delivered_basis="per_share_at_event" if rate is not None else None,
                       unsupported_reason=ALPACA_UNSUPPORTED.format(kind=kind[:-1] if kind.endswith("s") else kind,
                                                                    when=when),
                       symbol=reported, **common)


def _float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    return float(v)


def _pos(v: Any) -> float | None:
    """A rate as published (validation rejects a non-positive one; nothing is replaced)."""
    return _float(v)


SINA_PUBLISHED = ("record_date", "announcement_date", "cash_amount", "ratio_new", "ratio_old", "rights_ratio",
                  "rights_price")


def sina_records(rows: list, psym: str, currency: str, not_applied: dict[str, str] | None = None
                 ) -> list[CorporateActionRecord]:
    """Sina 分红配股 rows (``adjustments.ExRightEvent``, one per table row, ``sina.parse_bonus_rows``) -> records: a
    dividend row gives a ``bonus_issue`` (送股 + 转增: ``ratio_new = 1 + b``) and / or a ``cash_dividend`` (派息 per OLD
    share, PRE-TAX: ``tax_basis = gross``); a rights row a ``rights_issue``. 公告日期 is the ANNOUNCEMENT date (date
    only, knowledge basis ``announcement``). Cash of a B share (USD / HKD listing): currency of Sina's amount NOT
    VERIFIED -> ``cash_currency`` None (``not_published``) and NOT applied. ``not_applied``: {ex-date: reason} of the
    events the own ex-right adjustment could not apply (tencent's report), recorded as ``unsupported_reason``. Rules of
    ``apply_ex_right_events`` visible from the rows alone are applied here too: a rights issue sharing its ex-date with
    a bonus / cash row, or several rights issues on one ex-date, are NOT applied. ``event_key``: type, ex-date,
    announcement date and the occurrence number of that triple in the table (Sina publishes no event id)."""
    not_applied = dict(not_applied or {})
    by_ex: dict[date, list] = {}
    for e in rows:
        by_ex.setdefault(pd.Timestamp(e.ex_date).date(), []).append(e)
    for ex, evs in by_ex.items():
        rights = [e for e in evs if e.rights]
        if rights and (len(rights) > 1 or any(e.bonus or e.cash for e in evs)):
            not_applied.setdefault(ex.isoformat(), "rights issue on the same ex-date as another event (bonus / cash / "
                                                   "another rights issue): combined formula not validated - NOT "
                                                   "applied")
    out: list[CorporateActionRecord] = []
    seen: dict[tuple, int] = {}
    for e in rows:
        ex = pd.Timestamp(e.ex_date).date()
        ann = pd.Timestamp(e.announced).date() if e.announced is not None else None
        rec_d = pd.Timestamp(e.record_date).date() if e.record_date is not None else None
        kind = "rights" if e.rights else "dividend"
        n = seen[(kind, ex, ann)] = seen.get((kind, ex, ann), 0) + 1
        group = f"sina:{kind}:{ex}:{ann}:{n}"
        why = e.unsupported or not_applied.get(ex.isoformat())
        common = dict(record_date=rec_d, announcement_date=ann,
                      knowledge_basis="announcement" if ann is not None else "ex_date_fallback",
                      payload={"row": {"bonus_per_share": e.bonus, "cash_per_share": e.cash, "rights": e.rights,
                                       "rights_price": e.rights_price, "kind": e.kind},
                               "unit": "Sina publishes per 10 shares; divided by 10"},
                      symbol=psym, group=group, published=SINA_PUBLISHED)
        if e.rights:
            out.append(make_record("sina", "dataset", f"{group}:rights", "rights_issue", ex, rights_ratio=e.rights,
                                   rights_price=e.rights_price, unsupported_reason=why, **common))
            continue
        if e.bonus:
            out.append(make_record("sina", "dataset", f"{group}:bonus", "bonus_issue", ex, ratio_new=1.0 + e.bonus,
                                   ratio_old=1.0, unsupported_reason=why, **common))
        if e.cash:
            b_share = currency != "CNY"
            cwhy = why or (f"{currency} listing: currency of Sina's cash amount NOT VERIFIED - not applied (DATA NOT "
                           "AVAILABLE)" if b_share else None)
            out.append(make_record("sina", "dataset", f"{group}:cash", "cash_dividend", ex, cash_amount=e.cash,
                                   cash_currency=None if b_share else "CNY", tax_basis="gross",
                                   delivered_amount=e.cash, delivered_basis="per_share_at_event",
                                   unsupported_reason=cwhy, **common))
    return out


def derived_factor_records(detail: dict) -> list[CorporateActionRecord]:
    """The steps tencent applies FROM Sina's backward factor (``derived_detail`` {bar: {step, dates,
    special_dividend?}}: a factor step without a dividend-table event, e.g. the share-structure reform, or a special
    dividend confirmed by Yahoo) -> ``reference_factor`` records (origin ``derived``), dated on the earliest table date
    as applied."""
    out = []
    for bar, d in sorted((detail or {}).items()):
        dates = sorted(d.get("dates") or [bar])
        ex = date.fromisoformat(dates[0])
        out.append(make_record("sina", "derived", f"derived:reference_factor:{ex}", "reference_factor", ex,
                               ratio_new=float(d["step"]), ratio_old=1.0, subtype="special_dividend"
                               if d.get("special_dividend") else "factor_step_without_event",
                               payload={"bar": bar, "dates": dates, "partial": bool(d.get("partial")),
                                        "special_dividend": bool(d.get("special_dividend")),
                                        "source": "Sina hfq backward factor (quality reference), applied by tencent"},
                               derived=("ratio_new",)))
    return out


# --- COTAHIST ESPECI ex-markers (B3.6.6 phase 0) ---------------------------------------------------------------------
# The ESPECI field (positions 40-49) of a COTAHIST record
# carries an ex-marker from the ex-date bar on, for about 8-10 sessions. The official "TABELA DE ESPECI" (layout PDF
# rev. 2.0, 2020-10-05) defines the codes below; ``ATZ`` (atualizacao) is not an event; any other E-code seen in the
# data (``EX``: BBAS3 2024-02-22, PETR4 2026-06-03 ...) is NOT in the table -> kind ``unknown``. A marker gives the
# ex-date and the KIND, never the amount or the factor; ``EB`` (ex-bonificacao) also flags a desdobramento (BBAS3 2:1
# 2024-04-16), so bonus and split are indistinguishable by the marker alone.
ESPECI_COMPONENTS = {"D": ("cash_dividend", "dividend"), "J": ("cash_dividend", "jcp"),
                     "R": ("cash_dividend", "rendimento"), "B": ("other", "bonus_or_split"),
                     "G": ("reverse_split", "grupamento"), "S": ("rights_issue", "subscricao")}
ESPECI_TABLE = frozenset({"EB", "ED", "EDB", "EDJ", "EDR", "EG", "EJ", "EJB", "EJS", "ER", "ERJ", "ES"})
ESPECI_IGNORED = frozenset({"ATZ"})
MARKER_GAP_DAYS = 30            # a gap without bars longer than this ends a marker window (a later marker is new)
MARKER_REASON = ("COTAHIST ESPECI ex-marker {code}: ex-date and kind only - amount / factor NOT published; the raw "
                 "COTAHIST bars are NOT adjusted for it")


def especi_marker(especi: str | None) -> str | None:
    """The ex-marker code of an ESPECI value (``"PN  EDJ N2"`` -> ``"EDJ"``; ``"ON  NM"`` -> None; ``"ON ATZ NM"`` ->
    None). A token ``E`` + 1-3 letters is a marker; tokens of the table are decoded, the others are ``unknown``."""
    for tok in (especi or "").upper().split():
        if tok in ESPECI_IGNORED:
            continue
        if len(tok) in (2, 3, 4) and tok[0] == "E" and tok[1:].isalpha():
            return tok
    return None


def _components(code: str) -> tuple[str, ...]:
    """The component letters of a marker code of the official table (``EJB`` -> ``("J", "B")``); ``("?",)`` for a code
    outside it (``unknown``)."""
    return tuple(code[1:]) if code in ESPECI_TABLE else ("?",)


ONSET_RULE_CHANGE = ("ESPECI onset rule v2 (audit 2026-10-19 MEDIUM-1): a code change inside an open marker window "
                     "records only the components the previous code did not have, and EX inside a window is a "
                     "continuation; this event was derived by rule v1 (every component of the new code) and is not "
                     "an event under v2")
CONTINUATION_CODES = frozenset({"EX"})   # inside an open window: a residual "ex" state, never an event (A -> EX -> A)


def especi_onsets(rows: pd.DataFrame, coverage_start: date | None = None) -> tuple[list[dict], list[dict]]:
    """Ex-events of ONE instrument from its COTAHIST rows (columns ``date``, ``especi``; any order). A marker WINDOW
    opens on a bar with a marker whose previous bar (of this instrument) had none or lies more than
    ``MARKER_GAP_DAYS`` before it; the sessions the marker persists on are not events. Inside an open window a change
    of code records ONLY the components the previous code did not have (audit 2026-10-19 MEDIUM-1: ITUB4 ``EB`` on
    2025-12-26 then ``EJB`` on 2026-01-02 is ONE bonus and ONE JCP, not two bonuses; ``EJB`` -> ``EJ`` adds nothing),
    and ``EX`` is a continuation (``A`` -> ``EX`` -> ``A`` is one event). Limitation (MEDIUM-2, documented in the
    gate): a second event of a kind ALREADY open (a monthly JCP inside a JCP window) is invisible - the absence of an
    onset is never evidence that no event happened (``B3CotahistProvider.marker_on_bar``).
    A marker on the first bar of ``coverage_start`` (the first date of the files read, when the year before is not held)
    cannot be dated (its onset may be earlier): reported in the second list, never recorded. Returns (onsets
    [{ex_date, code, especi, components}], undated [{date, code}])."""
    if rows is None or rows.empty:
        return [], []
    df = rows[["date", "especi"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    out, undated = [], []
    prev_code, prev_day = None, None          # prev_code: the last NON-continuation code of the open window
    for d, e in zip(df["date"], df["especi"], strict=True):
        day = d.date()
        code = especi_marker(e)
        gap = prev_day is not None and (day - prev_day).days > MARKER_GAP_DAYS
        opening = code is not None and (prev_code is None or gap)
        if code is None:
            prev_code = None
        elif opening:
            if prev_day is None and coverage_start is not None and day <= coverage_start + timedelta(days=7):
                undated.append({"date": day.isoformat(), "code": code})
            else:
                out.append({"ex_date": day, "code": code, "especi": " ".join(str(e).split()),
                            "components": list(_components(code))})
            prev_code = code
        elif code != prev_code and code not in CONTINUATION_CODES:
            new = [c for c in _components(code) if c not in _components(prev_code)]
            if new:
                out.append({"ex_date": day, "code": code, "especi": " ".join(str(e).split()), "components": new})
            prev_code = code
        prev_day = day
    return out, undated


def marker_records(onsets: list[dict], provider_symbol: str, *, provider: str = "b3_cotahist",
                   lineage: dict | None = None) -> list[CorporateActionRecord]:
    """Onsets -> marker-only records (origin ``marker``): one per component of the onset (``EDJ`` -> dividend + JCP,
    ``EDB`` -> dividend + bonus_or_split; a code change inside a window: only its new components), ``unknown`` for a
    code outside the table. Amounts and factors are None with
    ``field_status`` ``not_published``; ``unsupported_reason`` says the raw bars are not adjusted."""
    out = []
    for o in onsets:
        code, ex = o["code"], o["ex_date"]
        letters = o.get("components") or list(_components(code))     # only the NEW components of a code change
        comps = [ESPECI_COMPONENTS[c] if c != "?" else ("other", "unknown") for c in letters]
        for atype, sub in comps:
            out.append(make_record(
                provider, "marker", f"marker:{ex}:{code}:{sub}", atype, ex, subtype=sub, marker_only=True,
                unsupported_reason=MARKER_REASON.format(code=code),
                group=f"marker:{ex}:{code}",
                payload={"especi": o.get("especi"), "code": code, "in_official_table": code in ESPECI_TABLE,
                         "marker_only": True, **(lineage or {})}))
    return out


def embedded_records(bars: pd.DataFrame, provider: str, *, currency: str | None, price_scale: float = 1.0,
                     basis_complete: bool = True, start: date | None = None, end: date | None = None
                     ) -> list[CorporateActionRecord]:
    """The events EMBEDDED in a provider's daily bars (``dividends`` / ``split_ratio``) of [start, end] -> records
    (origin ``embedded_bars``). ``bars``: the WHOLE history the split basis comes from (stored bars, or a download):
    cash per share at the event = delivered x product of the split ratios strictly after the bar x ``price_scale``,
    only when ``basis_complete`` (module notes); a split ratio r gives ``split`` (r > 1) or ``reverse_split``
    (``ratio_new = r``, ``ratio_old = 1``). No dates other than the ex-date exist in bars."""
    if bars is None or bars.empty:
        return []
    from lmf_quant.data.sources import cum_splits_after

    idx = pd.DatetimeIndex(bars.index)
    split = bars["split_ratio"].fillna(1.0).replace(0.0, 1.0)
    after = cum_splits_after(idx, split[split != 1.0])
    div = bars["dividends"].fillna(0.0).to_numpy(dtype="float64")
    close = bars["close"].to_numpy(dtype="float64")
    ratio = split.to_numpy(dtype="float64")
    days = [d.date() for d in (idx.tz_convert(None) if idx.tz is not None else idx)]
    out = []
    for i, d in enumerate(days):
        if (start is not None and d < start) or (end is not None and d > end):
            continue
        if div[i] != 0.0:
            cash = float(div[i] * after[i] * price_scale) if basis_complete else None
            out.append(make_record(
                provider, "embedded_bars", f"embedded:cash_dividend:{d}", "cash_dividend", d,
                cash_amount=cash, cash_currency=currency, delivered_amount=float(div[i]),
                delivered_basis="split_adjusted_as_of_download",
                payload={"bar_dividends": float(div[i]), "splits_after": float(after[i]), "price_scale": price_scale,
                         "basis_complete": basis_complete,
                         **({"bar_close": float(close[i])} if not basis_complete and close[i] > 0 else {})},
                field_status={"cash_amount": DERIVED if basis_complete else MISSING,
                              **({"cash_currency": DERIVED} if currency else {})}))
        if ratio[i] != 1.0:
            atype = "split" if ratio[i] > 1.0 else "reverse_split"
            out.append(make_record(provider, "embedded_bars", f"embedded:{atype}:{d}", atype, d,
                                   ratio_new=float(ratio[i]), ratio_old=1.0,
                                   payload={"bar_split_ratio": float(ratio[i])}))
    return out


# --- validation (Phase H)

def _finite(v: Any) -> bool:
    return v is None or (isinstance(v, (int, float)) and math.isfinite(float(v)))


def validate(records: list[CorporateActionRecord], *, listing=None, aliases: set[str] | None = None
             ) -> tuple[list[tuple[CorporateActionRecord, list[dict]]], list[dict]]:
    """(accepted [(record, quality flags)], rejected [{event_key, ex_date, action_type, reason, detail}]) - the policy
    of the module notes, in a deterministic order (records sorted by event key)."""
    rejected: list[dict] = []
    keyed: dict[str, list[CorporateActionRecord]] = {}
    for r in sorted(records, key=lambda x: (x.event_key, x.record_hash())):
        keyed.setdefault(r.event_key, []).append(r)
    unique: list[CorporateActionRecord] = []
    for key, recs in keyed.items():
        if len({r.record_hash() for r in recs}) > 1:
            rejected += [_rej(r, "conflict_in_batch", f"{len(recs)} different versions of {key} in one batch: none "
                                                      "chosen") for r in recs]
            continue
        unique.append(recs[0])               # identical copies of one key count once
    lo = getattr(listing, "listed_at", None)
    hi = getattr(listing, "delisted_at", None)
    names = {s.upper() for s in (aliases or set())}
    accepted: list[tuple[CorporateActionRecord, list[dict]]] = []
    dup_seen: dict[tuple, str] = {}
    weak_seen: dict[tuple, str] = {}
    reviewed = _review_flags(unique)
    for r in unique:
        why = _critical(r, names, lo, hi)
        if why:
            rejected.append(_rej(r, *why))
            continue
        flags = _flags(r, listing)
        if r.origin == "dataset":
            # H2 (audit 2026-10-17): a POSSIBLE duplicate is stored, never dropped - the second copy carries the flag
            # with the key of the first. Key: type, ex / record / payment / process dates, terms and the counterpart
            # symbols (a merger with two acquirees, two name changes of one day are two events); the "special"
            # subtype is ignored (Alpaca sends TDG 2025-09-02 90.0 twice, once special; but F 2025-02-18 0.15 regular
            # + 0.15 special with identical fields was paid twice) - the data cannot tell them apart: NOT VERIFIED,
            # unless the pair was REVIEWED (``corporate_action_reviews``: the review's flag replaces the generic one)
            terms = (_num(r.cash_amount), r.cash_currency, _num(r.ratio()), _num(r.rights_ratio), _num(r.rights_price))
            parties = tuple(str(r.payload.get(k) or "") for k in COUNTERPART_FIELDS)
            key = (r.action_type, r.ex_date, r.record_date, r.payment_date, r.payload.get("process_date"), terms,
                   parties)
            weak = (r.action_type, r.ex_date, r.record_date, terms, parties)
            if r.event_key in reviewed:
                flags.append(reviewed[r.event_key])
            elif key in dup_seen:
                flags.append({"code": "possible_duplicate", "of": dup_seen[key],
                              "detail": "same type, ex / record / payment / process dates and terms as another event "
                                        "of the batch (subtype ignored): a duplicate of the source or two real "
                                        "distributions - NOT VERIFIED"})
            elif weak in weak_seen:
                flags.append({"code": "same_terms_other_payment", "of": weak_seen[weak],
                              "detail": "same type, ex / record date and terms as another event, other payment / "
                                        "process date (informational: e.g. a re-issued record)"})
            dup_seen.setdefault(key, r.event_key)
            weak_seen.setdefault(weak, r.event_key)
        accepted.append((r, flags))
    return accepted, rejected


# payload fields naming the OTHER party of an event (Alpaca): two events that differ in them are two events
COUNTERPART_FIELDS = ("acquiree_symbol", "acquirer_symbol", "source_symbol", "new_symbol", "old_symbol")


def _review_flags(records: list[CorporateActionRecord]) -> dict[str, dict]:
    """event_key -> the flag of a REVIEWED copy (``corporate_action_reviews``: ``reviewed_duplicate`` /
    ``reviewed_kept`` / ``reviewed_legitimate``) for the Alpaca cash dividends of a batch whose pair matches a review
    exactly; every other record is absent (generic duplicate detection)."""
    from lmf_quant.data import corporate_action_reviews as rvw

    cash = [r for r in records if r.provider == "alpaca" and r.origin == "dataset" and r.action_type == "cash_dividend"]
    out: dict[str, dict] = {}
    by_sym: dict[str, list[CorporateActionRecord]] = {}
    for r in cash:
        by_sym.setdefault((r.symbol or "").upper(), []).append(r)
    for sym, recs in by_sym.items():
        of = {id(r.payload): r for r in recs}
        for rv, pair, not_applied in rvw.match("alpaca", sym, [r.payload for r in recs]):
            a, b = (of[id(x)] for x in pair)
            for rec, twin in ((a, b), (b, a)):
                out[rec.event_key] = rvw.flag_for(rv, not_applied is not None and rec.payload is not_applied,
                                                  twin.event_key)
    return out


def _rej(r: CorporateActionRecord, reason: str, detail: str | None = None) -> dict:
    return {"event_key": r.event_key, "ex_date": r.ex_date.isoformat() if r.ex_date else None,
            "action_type": r.action_type, "provider": r.provider, "reason": reason, "detail": detail}


def _critical(r: CorporateActionRecord, names: set[str], lo: date | None, hi: date | None) -> tuple | None:
    if r.ex_date is None:
        return "missing_ex_date", "no ex-date / effective date: insufficient temporal information"
    if r.action_type not in ACTION_TYPES or r.origin not in ORIGINS or r.status not in STATUSES:
        return "invalid_type", f"{r.action_type} / {r.origin} / {r.status}"
    if not all(_finite(getattr(r, f)) for f in NUM_FIELDS):
        return "non_finite_value", "a non-finite amount or factor"
    for f in ("ratio_new", "ratio_old", "rights_ratio", "rights_price"):
        v = getattr(r, f)
        if v is not None and not v > 0:
            return "non_positive_factor", f"{f} = {v}"
    if r.cash_amount is not None and r.cash_amount < 0:
        return "negative_cash", f"cash_amount = {r.cash_amount}"
    if r.marker_only:
        if not r.unsupported_reason:
            return "marker_without_reason", "a marker-only event must say why it is not applied"
    elif r.action_type in SPLIT_LIKE + ("reference_factor",) and r.ratio_new is None:
        return "missing_factor", "split-like event without a factor"
    elif r.action_type == "rights_issue" and (r.rights_ratio is None or r.rights_price is None):
        return "missing_factor", "rights issue without ratio / price"
    elif r.action_type == "cash_dividend" and r.cash_amount is None and r.delivered_amount is None:
        return "missing_amount", "cash dividend without an amount"
    if names and r.symbol and r.symbol.upper() not in names:
        return "wrong_listing", f"event reported for {r.symbol}, not one of the listing's symbols ({sorted(names)})"
    if (lo is not None and r.ex_date < lo) or (hi is not None and r.ex_date > hi):
        return "outside_listing_bounds", f"ex-date {r.ex_date} outside the listing's life [{lo}, {hi}]"
    return None


def _flags(r: CorporateActionRecord, listing) -> list[dict]:
    out = []
    cur = getattr(listing, "currency", None)
    if r.action_type in ("cash_dividend", "capital_return") and r.cash_amount is not None and r.cash_currency is None:
        out.append({"code": "currency_missing", "detail": "cash amount without a currency"})
    elif r.cash_currency and cur and r.cash_currency.upper() != cur.upper():
        out.append({"code": "currency_differs_from_listing", "detail": f"{r.cash_currency} vs listing {cur}"})
    if r.announcement_date and r.ex_date and r.announcement_date > r.ex_date:
        out.append({"code": "announcement_after_ex", "detail": f"{r.announcement_date} > {r.ex_date}"})
    if r.action_type == "cash_dividend" and r.payment_date and r.record_date and r.payment_date < r.record_date:
        out.append({"code": "payment_before_record", "detail": f"{r.payment_date} < {r.record_date}"})
    if r.record_date and r.ex_date and abs((r.record_date - r.ex_date).days) > RECORD_GAP_DAYS:
        out.append({"code": "record_far_from_ex", "detail": f"record {r.record_date} vs ex {r.ex_date}"})
    if r.status == "cancelled":
        out.append({"code": "cancelled", "detail": "cancelled at the source: never applied"})
    if r.marker_only:
        out.append({"code": "marker_only", "detail": "the source marks the event without its amount / factor"})
    return out


# --- ingestion (append-only, revisions)

def provider_row(session, code: str):
    """The ``data_providers`` row of ``code`` (created with the code as name when missing: a test database)."""
    from lmf_quant.database import repositories as repo
    from lmf_quant.database.models import DataProvider

    row = repo.get_provider(session, code)
    if row is None:
        row = DataProvider(code=code, name=code)
        session.add(row)
        session.flush()
    return row


def listing_aliases(session, asset) -> set[str]:
    """Every symbol the listing carried (current, provider symbol, its TICKER history, its source symbols): the
    events of the listing may be reported under any of them (a ticker change keeps the listing)."""
    from sqlalchemy import select

    from lmf_quant.database.models import AssetIdentifier, AssetSource

    names = {asset.symbol, asset.provider_symbol or asset.symbol}
    names |= set(session.scalars(select(AssetIdentifier.value).where(AssetIdentifier.asset_id == asset.id,
                                                                     AssetIdentifier.id_type == "TICKER")))
    names |= set(session.scalars(select(AssetSource.provider_symbol).where(AssetSource.asset_id == asset.id)))
    return {n.upper() for n in names if n}


# mass-closure guard (M3, audit 2026-10-17): a batch that would close more than this share of the CURRENT events of
# its window, and more than ``MASS_CLOSURE_MIN`` of them, closes NOTHING (alert in the report / audit row): a partial or
# broken answer of a source must not wipe the current ledger. An EMPTY batch never closes anything.
MASS_CLOSURE_SHARE = 0.20
MASS_CLOSURE_MIN = 3
AUDIT_FREQUENCY, AUDIT_STATUS = "ca", "ledger_audit"


def _in_window(d: date | None, window: tuple[date | None, date | None]) -> bool:
    lo, hi = window
    return d is not None and (lo is None or d >= lo) and (hi is None or d <= hi)


def _closable(row, batch: CorporateActionBatch) -> bool:
    """H1: with a ``process_window`` the source was asked for PROCESS dates only: an event is judged disappeared only
    when its recorded process date is inside that window; an event without one is never closed by such a batch."""
    if batch.process_window is None:
        return True
    p = (row.payload or {}).get("process_date")
    return bool(p) and batch.process_window[0] <= date.fromisoformat(str(p)[:10]) <= batch.process_window[1]


def ingest(session, asset, batch: CorporateActionBatch, *, now: datetime | None = None,
           ingestion_id: int | None = None, lineage: dict | None = None, aliases: set[str] | None = None,
           ingestion_of=None, audit: bool = True) -> dict:
    """Append ``batch`` to the ledger of ``asset`` (module notes). Inside ``batch.window``: new events inserted,
    changed ones versioned, events the batch no longer has closed without successor (``_closable``; never an empty
    batch nor a mass closure, ``MASS_CLOSURE_*``). OUTSIDE it the ledger is not touched (only new events are added).
    Idempotent: the same batch twice writes nothing the second time. ``ingestion_of(record) -> id``: per-record
    ingestion (backfill from stored bars), else ``ingestion_id``. ``now`` None: the DATABASE clock (``now()``) stamps
    ``first_seen_at`` / ``superseded_at`` (the CHECK superseded_at >= first_seen_at holds inside one transaction).
    ``audit``: rejections and guard alerts are written to ``data_ingestions`` (``frequency`` "ca", ``status``
    "ledger_audit", no ``asset_id`` - never coverage, never deleted by a bars refresh) - once: a batch that only
    re-sees the rejections / alerts of the listing's last audit row and writes no flagged version writes no new row. Returns the report {inserted,
    revised, unchanged, disappeared, rejected: [...], flagged, flags: {code: [keys]}, alerts: [...]}."""
    from sqlalchemy import func, select

    from lmf_quant.database.models import CorporateAction

    stamp = now if now is not None else func.now()
    wall = now or datetime.now(UTC)
    prov = provider_row(session, batch.provider)
    accepted, rejected = validate(batch.records, listing=asset, aliases=aliases)
    if batch.provider == "yahoo" and (getattr(asset, "exchange", None) or "").upper() == "BVMF":
        accepted = _with_reconciliation_overlay(session, asset, prov.id, accepted)
    current = {r.event_key: r for r in session.scalars(select(CorporateAction).where(
        CorporateAction.asset_id == asset.id, CorporateAction.provider_id == prov.id,
        CorporateAction.origin == batch.origin, CorporateAction.superseded_at.is_(None)))}
    lin = {**(batch.lineage or {}), **(lineage or {}), "ingestion_id": ingestion_id,
           "window": [d.isoformat() if d else None for d in batch.window], "recorded_at": wall.isoformat()}
    report = {"provider": batch.provider, "origin": batch.origin, "inserted": 0, "revised": 0, "unchanged": 0,
              "disappeared": 0, "flagged": 0, "reflagged": 0, "out_of_window": 0, "rejected": rejected, "flags": {},
              "alerts": []}
    new_flags = False                          # a flagged version was WRITTEN by this batch (not only re-seen)
    for rec, flags in accepted:
        if rec.origin != batch.origin or rec.provider != batch.provider:
            raise ValueError(f"record {rec.event_key} ({rec.provider}/{rec.origin}) in a {batch.provider}/"
                             f"{batch.origin} batch")
        for f in flags:
            report["flags"].setdefault(f["code"], []).append(rec.event_key)
        h = rec.record_hash()
        old = current.get(rec.event_key)
        same_content = old is not None and old.record_hash in (h, rec.legacy_record_hash())
        if same_content and _jsonable(old.quality_flags or []) == _jsonable(flags):
            report["unchanged"] += 1
            continue
        if old is not None and not _in_window(rec.ex_date, batch.window):
            report["out_of_window"] += 1          # M2: outside the authoritative window the ledger is not revised
            continue
        if same_content:
            # the validation flags changed (e.g. the second copy of a possible duplicate became known): a NEW version
            # with the same content and the new flags - append-only, the old flags stay in the closed version
            report["reflagged"] += 1
        if old is not None:                       # close first: one CURRENT version per key (partial unique index)
            old.superseded_at = stamp
            session.flush()
        ing = ingestion_of(rec) if ingestion_of is not None else ingestion_id
        row = CorporateAction(
            asset_id=asset.id, security_id=getattr(asset, "security_id", None), provider_id=prov.id,
            origin=rec.origin, event_key=rec.event_key, external_ids=_jsonable(rec.external_ids),
            action_type=rec.action_type, subtype=rec.subtype, status=rec.status, ex_date=rec.ex_date,
            record_date=rec.record_date, payment_date=rec.payment_date, effective_date=rec.effective_date,
            announcement_date=rec.announcement_date, source_last_cum_date=rec.source_last_cum_date,
            announced_at=rec.announced_at, knowledge_basis=rec.knowledge_basis, cash_amount=rec.cash_amount,
            cash_currency=rec.cash_currency, tax_basis=rec.tax_basis, ratio_new=rec.ratio_new,
            ratio_old=rec.ratio_old, rights_ratio=rec.rights_ratio, rights_price=rec.rights_price,
            delivered_amount=rec.delivered_amount, delivered_basis=rec.delivered_basis,
            field_status=dict(rec.field_status), unsupported_reason=rec.unsupported_reason, quality_flags=flags,
            payload=_jsonable({**rec.payload, **({"symbol": rec.symbol} if rec.symbol else {}),
                               **({"group": rec.group} if rec.group else {})}),
            lineage=_jsonable({**lin, "ingestion_id": ing}), record_hash=h, ingestion_id=ing,
            **({"first_seen_at": now} if now is not None else {}))
        session.add(row)
        session.flush()
        if old is not None:
            old.superseded_by = row.id
            report["revised"] += 1
        else:
            report["inserted"] += 1
        report["flagged"] += bool(flags)
        new_flags = new_flags or bool(flags)
    seen = {r.event_key for r, _ in accepted} | {r["event_key"] for r in rejected}
    in_window = [old for old in current.values() if _in_window(old.ex_date, batch.window)]
    gone = [old for old in in_window if old.event_key not in seen and _closable(old, batch)
            and not _withdrawn(old.quality_flags)]
    if gone and not batch.records:
        report["alerts"].append({"code": "empty_batch_not_closing", "current_in_window": len(in_window),
                                 "detail": "the source answered NOTHING for a window with current events: nothing "
                                           "closed (an empty answer is not evidence of disappearance)"})
    elif gone and batch.rule_change:
        for old in gone:                        # re-derived under a new rule: withdrawn by a NEW version
            _withdraw(session, old, batch.rule_change, stamp, now)
            report["withdrawn"] = report.get("withdrawn", 0) + 1
            report["flags"].setdefault(WITHDRAWN_FLAG, []).append(old.event_key)
        new_flags = True
    elif gone and len(gone) > MASS_CLOSURE_MIN and len(gone) > MASS_CLOSURE_SHARE * len(in_window):
        report["alerts"].append({"code": "mass_closure_refused", "would_close": len(gone),
                                 "current_in_window": len(in_window), "keys": sorted(o.event_key for o in gone)[:50],
                                 "detail": f"more than {MASS_CLOSURE_SHARE:.0%} (and more than {MASS_CLOSURE_MIN}) of "
                                           "the current events of the window would be closed: nothing closed"})
    else:
        for old in gone:
            old.superseded_at = stamp           # disappeared from an authoritative window: closed, never deleted
            report["disappeared"] += 1
    session.flush()
    # audit idempotency (2026-10-18): a batch that only RE-SEES what is already audited (the same rejections and
    # guard alerts as the listing's last audit row of this provider / origin, flags of unchanged versions) writes
    # nothing - a re-run of a backfill does not repeat the audit rows
    if audit and (new_flags or report["disappeared"] or (
            (rejected or report["alerts"]) and _standing(report) != _last_standing(session, asset, batch))):
        write_audit(session, asset, batch, report)
    return report


WITHDRAWN_FLAG = "withdrawn_by_rule"


def _with_reconciliation_overlay(session, asset, provider_id: int, accepted: list) -> list:
    """B3.6.6 (audit of A+B, M2 / M4): the reconciliation verdicts that make a Yahoo event of a Brazilian listing NOT
    applicable (``br_event_reconciliation.ledger_overlay``: predates the instrument, split factor contradicted by the
    raw price) travel with the ledger rows - the same ``unsupported_reason`` and flags on every ingestion, so the rows
    written by ``reflag_ledger`` are not revised back by the next download."""
    from lmf_quant.data.br_event_reconciliation import ledger_overlay

    ov = ledger_overlay(session, asset.id, provider_id)
    if not ov:
        return accepted
    out = []
    for rec, flags in accepted:
        o = ov.get(rec.event_key)
        if o is not None:
            rec = replace(rec, unsupported_reason=rec.unsupported_reason or o["unsupported_reason"])
            flags = [*flags, *[f for f in o["flags"] if f not in flags]]
        out.append((rec, flags))
    return out


def record_from_row(row, provider_code: str) -> CorporateActionRecord:
    """The normalized record of a stored ledger row (its ``record_hash`` reproduces the stored one)."""
    fields = {f: getattr(row, f) for f in ("event_key", "action_type", "ex_date", "status", "subtype", *DATE_FIELDS,
                                           "announced_at", "knowledge_basis", "cash_amount", "cash_currency",
                                           "tax_basis", "ratio_new", "ratio_old", "rights_ratio", "rights_price",
                                           "delivered_amount", "delivered_basis", "unsupported_reason")}
    return CorporateActionRecord(provider=provider_code, origin=row.origin, field_status=dict(row.field_status or {}),
                                 external_ids=dict(row.external_ids or {}), payload=dict(row.payload or {}),
                                 marker_only=row.origin == "marker", **fields)


def overlay_version(session, old, provider_code: str, flags: list[dict], unsupported_reason: str, stamp, now) -> str:
    """A NEW version of ``old`` with ``unsupported_reason`` (when it had none) and the extra ``flags`` (append-only;
    the old version stays, closed). "unchanged" when already there; "hash_not_reproduced" (nothing written) when the
    stored row's hash cannot be reproduced from its fields."""
    from lmf_quant.database.models import CorporateAction

    have = {f.get("code") for f in old.quality_flags or []}
    want = [f for f in flags if f["code"] not in have]
    if not want and (old.unsupported_reason or not unsupported_reason):
        return "unchanged"
    rec = record_from_row(old, provider_code)
    if old.record_hash not in (rec.record_hash(), rec.legacy_record_hash()):
        return "hash_not_reproduced"
    new = replace(rec, unsupported_reason=old.unsupported_reason or unsupported_reason)
    cols = [c.key for c in CorporateAction.__table__.columns
            if c.key not in ("id", "first_seen_at", "superseded_at", "superseded_by", "quality_flags", "record_hash",
                             "unsupported_reason", "lineage")]
    old.superseded_at = stamp
    session.flush()
    row = CorporateAction(**{c: getattr(old, c) for c in cols}, unsupported_reason=new.unsupported_reason,
                          quality_flags=[*(old.quality_flags or []), *want], record_hash=new.record_hash(),
                          lineage={**(old.lineage or {}), "reconciliation_overlay": {
                              "previous_version": old.id, "flags": [f["code"] for f in want]}},
                          **({"first_seen_at": now} if now is not None else {}))
    session.add(row)
    session.flush()
    old.superseded_by = row.id
    return "revised"


def _withdrawn(flags) -> bool:
    return any(f.get("code") == WITHDRAWN_FLAG for f in flags or [])


def _predates(r: dict) -> bool:
    """A provider event BEFORE the instrument that carries the code (B3.6.6 ``predates_instrument``): a predecessor's
    history - no bar of this listing carries it, so it is never an "unsupported event of the period"."""
    return any(f.get("code") == "predates_instrument" for f in r.get("quality_flags") or [])


def _withdraw(session, old, reason: str, stamp, now) -> None:
    """Close ``old`` with a successor that says why: same content, status ``cancelled``, flag ``withdrawn_by_rule``
    (append-only; the withdrawn version is never applied, never expected, never warned)."""
    from lmf_quant.database.models import CorporateAction

    cols = [c.key for c in CorporateAction.__table__.columns
            if c.key not in ("id", "first_seen_at", "superseded_at", "superseded_by", "status", "quality_flags",
                             "record_hash", "lineage")]
    old.superseded_at = stamp
    session.flush()
    fields = {c: getattr(old, c) for c in cols}
    flags = [*(old.quality_flags or []), {"code": WITHDRAWN_FLAG, "detail": reason, "previous_version": old.id}]
    h = hashlib.sha256(_canonical({"withdrawn": old.record_hash, "reason": reason})).hexdigest()
    row = CorporateAction(**fields, status="cancelled", quality_flags=flags, record_hash=h,
                          lineage={**(old.lineage or {}), "withdrawn": {"reason": reason, "previous_version": old.id}},
                          **({"first_seen_at": now} if now is not None else {}))
    session.add(row)
    session.flush()
    old.superseded_by = row.id


def _standing(report: dict) -> str:
    """The standing findings of a report (rejections and guard alerts), canonical: what a repeated audit would say."""
    rej = sorted((_jsonable(r) for r in report.get("rejected") or []), key=lambda r: json.dumps(r, sort_keys=True))
    alerts = sorted((_jsonable(a) for a in report.get("alerts") or []), key=lambda a: json.dumps(a, sort_keys=True))
    return json.dumps({"rejected": rej, "alerts": alerts}, sort_keys=True, separators=(",", ":"))


def _last_standing(session, asset, batch: CorporateActionBatch) -> str | None:
    """``_standing`` of the latest audit row of the listing / provider / origin (None: never audited)."""
    from sqlalchemy import select

    from lmf_quant.database.models import DataIngestion

    t = session.scalar(select(DataIngestion.transformation).where(
        DataIngestion.frequency == AUDIT_FREQUENCY, DataIngestion.status == AUDIT_STATUS,
        DataIngestion.provider_code == batch.provider,
        DataIngestion.source_id == _audit_source(asset, batch)).order_by(DataIngestion.id.desc()).limit(1))
    if not t or not t.startswith("corporate_actions_ledger="):
        return None
    return _standing(json.loads(t.split("=", 1)[1]))


def _audit_source(asset, batch: CorporateActionBatch) -> str:
    return f"corporate_actions:listing={asset.id}:{batch.origin}"[:100]


def write_audit(session, asset, batch: CorporateActionBatch, report: dict):
    """The ingestion report of a ledger batch, auditable in the database: one ``data_ingestions`` row (``asset_id``
    NULL so it is never coverage and never deleted with the bars; ``source_id`` names the listing)."""
    from lmf_quant.database.models import DataIngestion

    dates = [r.ex_date for r in batch.records if r.ex_date is not None]
    lo = batch.window[0] or (min(dates) if dates else date.today())
    hi = batch.window[1] or (max(dates) if dates else lo)
    row = DataIngestion(asset_id=None, provider_code=batch.provider, frequency=AUDIT_FREQUENCY,
                        source_id=_audit_source(asset, batch),
                        requested_start=min(lo, hi), requested_end=max(lo, hi),
                        rows=report["inserted"] + report["revised"], status=AUDIT_STATUS,
                        finished_at=datetime.now(UTC),
                        transformation="corporate_actions_ledger=" + json.dumps(_jsonable(report), sort_keys=True,
                                                                                 separators=(",", ":")))
    session.add(row)
    session.flush()
    return row


def ingest_download(service, asset, secondary, provider, attrs: dict, window: tuple[date, date],
                    ingestion_row) -> dict | None:
    """The data service's hook after a download was stored (``MarketDataService.ensure_bars``): the provider's
    batches carried by the bars (``attrs["corporate_action_batches"]``: alpaca dataset, sina rows and derived steps)
    and the events embedded in the STORED bars of that provider over ``window`` (origin ``embedded_bars``) are
    ingested, in a SAVEPOINT: a failure of the ledger never aborts the download of the bars (M4, audit 2026-10-17) -
    it is logged and written in the ingestion's lineage (``corporate_actions_ledger_error=``). The full report
    (counts, rejections, flags, guard alerts) is appended to the ingestion's lineage. Providers without events in their
    bars and without batches: nothing (None)."""
    md = provider.capabilities.market_data
    batches = list(attrs.get("corporate_action_batches") or [])
    embedded = bool(md and md.bars_include_events) and provider.code not in NON_CORPORATE_EVENT_PROVIDERS
    if not batches and not embedded:
        return None
    try:
        with service.session.begin_nested():
            out = _ingest_download(service, asset, secondary, provider, batches, embedded, window, ingestion_row)
    except Exception as exc:  # noqa: BLE001 - recorded and logged; the bars stay, the ledger is retried
        log.warning("corporate-actions ledger ingestion failed", extra={"symbol": asset.symbol,
                                                                       "provider": provider.code, "error": str(exc)})
        note = f"corporate_actions_ledger_error={type(exc).__name__}: {str(exc)[:300]}"
        if ingestion_row is not None:
            ingestion_row.transformation = "; ".join(filter(None, [ingestion_row.transformation, note]))
        return {"batches": [{"provider": provider.code, "error": f"{type(exc).__name__}: {exc}"}]}
    if ingestion_row is not None:
        note = "corporate_actions_ledger=" + json.dumps(_jsonable(out), sort_keys=True, separators=(",", ":"))
        ingestion_row.transformation = "; ".join(filter(None, [ingestion_row.transformation, note]))
    return {"batches": out}


def _ingest_download(service, asset, secondary, provider, batches, embedded, window, ingestion_row) -> list[dict]:
    from lmf_quant.database import repositories as repo

    session = service.session
    aliases = listing_aliases(session, asset)
    ing_id = getattr(ingestion_row, "id", None)
    out = []
    for b in batches:          # now=None: the database clock stamps the versions (CHECK superseded_at >= first_seen)
        out.append(ingest(session, asset, b, ingestion_id=ing_id, aliases=aliases, audit=False))
    if embedded:
        stored = (repo.load_source_bars(session, asset.id, secondary.provider_id, "1d") if secondary
                  else repo.load_bars(session, asset.id, "1d"))
        complete = _basis_complete(stored, service.today) if _retroactive(provider.code, provider) else True
        recs = embedded_records(stored, provider.code, currency=asset.currency,
                                price_scale=getattr(asset, "price_scale", None) or 1.0, basis_complete=complete,
                                start=window[0], end=window[1])
        batch = CorporateActionBatch(provider=provider.code, provider_symbol=secondary.provider_symbol if secondary
                                     else (asset.provider_symbol or asset.symbol), origin="embedded_bars",
                                     window=window, records=recs,
                                     lineage={"provider": provider.code, "derived_from": "source_bars" if secondary
                                              else "price_bars", "split_basis_complete": complete})
        out.append(ingest(session, asset, batch, ingestion_id=ing_id, aliases=aliases, audit=False))
    return out


# providers whose bars carry events that are NOT corporate actions (Tesouro: coupons / redemption)
NON_CORPORATE_EVENT_PROVIDERS = frozenset({"tesouro_direto"})


# providers whose bars are split-adjusted RETROACTIVELY as of the download day (Yahoo): a history that stops before
# that day misses the later splits its amounts already reflect. Others apply only the splits inside their stored
# history (alpaca, csv) or download through today (tencent): their stored basis is self-consistent.
RETROACTIVE_BASIS_PROVIDERS = frozenset({"yahoo"})


def _retroactive(code: str | None, provider=None) -> bool:
    return code in RETROACTIVE_BASIS_PROVIDERS or getattr(provider, "rebase_overlap_bars", 0) > 0


def _basis_complete(stored: pd.DataFrame, today: date) -> bool:
    """A stored history whose last bar is within ``EMBEDDED_RECENT_DAYS`` of ``today`` (the download that wrote it):
    every split up to the download is in the bars."""
    if stored is None or stored.empty:
        return False
    return stored.index[-1].date() >= today - timedelta(days=EMBEDDED_RECENT_DAYS)


# --- reading

LEDGER_COLUMNS = ["id", "asset_id", "security_id", "provider", "origin", "event_key", "external_ids", "action_type",
                  "subtype", "status", "ex_date", "record_date", "payment_date", "effective_date", "announcement_date",
                  "source_last_cum_date", "announced_at", "knowledge_basis", "cash_amount", "cash_currency",
                  "tax_basis", "ratio_new", "ratio_old", "rights_ratio", "rights_price", "delivered_amount",
                  "delivered_basis", "field_status", "unsupported_reason", "quality_flags", "payload", "lineage",
                  "record_hash", "ingestion_id", "first_seen_at", "superseded_at", "superseded_by"]
_INT = ("id", "asset_id")
_NULLABLE_INT = ("security_id", "ingestion_id", "superseded_by")
_FLOAT = ("cash_amount", "ratio_new", "ratio_old", "rights_ratio", "rights_price", "delivered_amount")
_JSON = ("external_ids", "field_status", "quality_flags", "payload", "lineage")


def ledger_frame(session, asset_id: int) -> pd.DataFrame:
    """The WHOLE ledger of a listing (every version), in the stable form a dataset snapshot stores: one row per
    version ordered by id, dates / instants as ISO text, JSON fields as canonical JSON text, nullable ids ``Int64``."""
    from sqlalchemy import select

    from lmf_quant.database.models import CorporateAction, DataProvider

    rows = session.execute(select(CorporateAction, DataProvider.code).join(
        DataProvider, DataProvider.id == CorporateAction.provider_id).where(
        CorporateAction.asset_id == asset_id).order_by(CorporateAction.id)).all()
    return to_frame([{**{c: getattr(r, c) for c in LEDGER_COLUMNS if c != "provider"}, "provider": code}
                     for r, code in rows])


def to_frame(rows: list[dict]) -> pd.DataFrame:
    data: dict[str, Any] = {}
    for c in LEDGER_COLUMNS:
        vals = [r.get(c) for r in rows]
        if c in _INT:
            data[c] = pd.array([int(v) for v in vals], dtype="int64")
        elif c in _NULLABLE_INT:
            data[c] = pd.array([None if v is None else int(v) for v in vals], dtype="Int64")
        elif c in _FLOAT:
            data[c] = np.array([np.nan if v is None else float(v) for v in vals], dtype="float64")
        elif c in _JSON:
            data[c] = [json.dumps(_jsonable(v if v is not None else {}), sort_keys=True, separators=(",", ":"))
                       for v in vals]
        else:
            data[c] = [None if v is None else (v.isoformat() if isinstance(v, (date, datetime)) else str(v))
                       for v in vals]
    return pd.DataFrame(data, columns=LEDGER_COLUMNS)


def current(df: pd.DataFrame | None) -> pd.DataFrame:
    """The current versions (``superseded_at`` empty)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS) if df is None else df
    return df[df["superseded_at"].isna()]


def as_of_ingestion(df: pd.DataFrame, t: datetime) -> pd.DataFrame:
    """What the ledger held at instant ``t``: versions first seen on/before ``t`` and not closed by then."""
    if df is None or df.empty:
        return df
    t = pd.Timestamp(t)
    seen = pd.to_datetime(df["first_seen_at"], utc=True) <= t
    closed = pd.to_datetime(df["superseded_at"], utc=True)
    return df[seen & (closed.isna() | (closed > t))]


def _rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for rec in df.to_dict("records"):
        r = {k: (None if v is pd.NA or (isinstance(v, float) and math.isnan(v)) else v) for k, v in rec.items()}
        for c in _JSON:
            r[c] = json.loads(r[c]) if isinstance(r.get(c), str) else (r.get(c) or {})
        for c in ("ex_date", *DATE_FIELDS):
            r[c] = _day(r.get(c))
        out.append(r)
    return out


# --- I1

def assert_not_reapplied(price_basis: str | None) -> None:
    """I1: the ledger may adjust bars only on a raw -> canonical ingestion path (``raw_unadjusted`` input, like
    tencent + sina); bars on the provider's basis already carry the events. Raises for any other basis."""
    if price_basis != "raw_unadjusted":
        raise ValueError(f"I1: corporate actions are never applied to bars on the '{price_basis}' basis (they already "
                         "carry the provider's events: a second application would double them).")


# --- I2: reconciliation ledger x bars

SEQUENCE_PROVIDERS = frozenset({"sina"})   # cash per OLD share, divided by the same-bar bonus (apply_ex_right_events)
BAR_ON_OR_AFTER = frozenset({"sina"})      # an ex-date without a bar applies on the next bar (suspensions)


def _applicable_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["status"] != "cancelled" and not r.get("unsupported_reason")
            and r["action_type"] in APPLIED_TYPES and not _foreign(r)]


DUPLICATE_FLAGS = ("possible_duplicate", "same_terms_other_payment", "reviewed_duplicate")
REVIEW_FLAGS = ("reviewed_duplicate", "reviewed_kept", "reviewed_legitimate")


def _duplicate_flag(r: dict) -> str | None:
    """The duplicate flag of a record (H2): ``possible_duplicate`` (same dates and terms as another copy),
    ``same_terms_other_payment`` (same type, ex / record date and terms, another payment / process date - the QQQ
    2022-09-19 pattern) or ``reviewed_duplicate`` (a copy REVIEWED as a source duplicate: the bars of the actions basis
    v2 do not apply it); None for a first / single copy, a ``reviewed_kept`` or a ``reviewed_legitimate`` one."""
    return next((f["code"] for f in r.get("quality_flags") or [] if f.get("code") in DUPLICATE_FLAGS), None)


def _possible_duplicate(r: dict) -> bool:
    """The record is a later copy of a possible duplicate (either flag): never expected in the bars by itself."""
    return _duplicate_flag(r) is not None


def _marker(r: dict) -> bool:
    """A marker-only record (ex-date and kind, no amount / factor: COTAHIST ESPECI)."""
    return r.get("origin") == "marker" or any(f.get("code") == "marker_only" for f in r.get("quality_flags") or [])


def _foreign(r: dict) -> bool:
    """The record's cash is stated in another currency than the listing's (validation flag)."""
    return any(f.get("code") == "currency_differs_from_listing" for f in r.get("quality_flags") or [])


def reference_rows(ledger: pd.DataFrame | None, provider: str) -> list[dict]:
    """The current records the bars of ``provider`` are reconciled with: its dataset / derived records when it has
    any (the events behind the bars), else its embedded ones (the bars' own events as recorded). For a ``tencent``
    listing the events are ``sina``'s."""
    if ledger is None or ledger.empty:
        return []
    src = "sina" if provider == "tencent" else provider
    rows = [r for r in _rows(current(ledger)) if r["provider"] == src]
    ds = [r for r in rows if r["origin"] in ("dataset", "derived")]
    return ds if ds else [r for r in rows if r["origin"] == "embedded_bars"]


def reconcile(bars: pd.DataFrame, rows: list[dict], *, provider: str, price_scale: float = 1.0,
              later_splits: float = 1.0, start: date | None = None, end: date | None = None,
              tol: float = RECONCILE_TOL, skip_dates: set[str] | None = None) -> dict:
    """I2 over the bars of ONE provider (module notes). ``bars``: canonical bars (dividends in the bars' units: x
    ``price_scale`` gives currency units); ``rows``: that provider's current records (``reference_rows``);
    ``later_splits``: product of the split ratios AFTER the last bar (a run's bars stop at its end; the stored
    history does not). Embedded records are compared on their delivered value; dataset records on the bars' basis
    (cash / product of the split ratios strictly after the bar / later_splits; Sina: per OLD share, divided by the
    bonus of its own and later ex-dates on the same bar; a rights issue alone on its bar by the ex-right formula).
    ``skip_dates`` (ISO): bars not compared (sessions complemented from another source - reported apart, I3).
    Returns {compared, matches, mismatches: [...], missing_in_bars, missing_in_ledger, outside, not_comparable,
    replaced, divergent}. Never changes anything."""
    out = {"provider": provider, "compared": 0, "matches": 0, "mismatches": [], "missing_in_bars": [],
           "missing_in_ledger": [], "outside": 0, "not_comparable": [], "replaced": [], "duplicates_summed": [],
           "divergent": False}
    if bars is None or bars.empty:
        return out
    idx = pd.DatetimeIndex(bars.index)
    days = np.array([d.date() for d in (idx.tz_convert(None) if idx.tz is not None else idx)])
    split = bars["split_ratio"].fillna(1.0).replace(0.0, 1.0).to_numpy(dtype="float64")
    div = bars["dividends"].fillna(0.0).to_numpy(dtype="float64") * price_scale
    after = np.append(np.cumprod(split[::-1])[::-1][1:], 1.0) * later_splits   # strictly after each bar
    close = bars["close"].to_numpy(dtype="float64")
    seq = provider in SEQUENCE_PROVIDERS
    lo, hi = start or days[0], end or days[-1]
    skip = skip_dates or set()
    by_bar: dict[int, list[dict]] = {}
    dups: dict[int, list[dict]] = {}       # H2: possible duplicates - not expected; reported when the bars sum them
    for r in _applicable_rows(rows):
        ex = r["ex_date"]
        if ex < days[0] or ex > days[-1]:
            out["outside"] += 1
            continue
        pos = int(np.searchsorted(days, ex, side="left"))
        if days[pos] != ex and provider not in BAR_ON_OR_AFTER:
            if lo <= ex <= hi:
                out["missing_in_bars"].append({"date": ex.isoformat(), "type": r["action_type"],
                                               "event_key": r["event_key"], "why": "no bar on the ex-date"})
            continue
        (dups if _possible_duplicate(r) else by_bar).setdefault(pos, []).append(r)
    # special dividends replaced by a reference-factor step (tencent policy C): Sina's cash on that bar is not applied
    for pos, recs in by_bar.items():
        if any(r["action_type"] == "reference_factor" and (r.get("payload") or {}).get("special_dividend")
               for r in recs):
            keep = []
            for r in recs:
                if r["action_type"] == "cash_dividend":
                    out["replaced"].append({"date": days[pos].isoformat(), "event_key": r["event_key"]})
                else:
                    keep.append(r)
            by_bar[pos] = keep
    for pos, recs in sorted(by_bar.items()):
        d = days[pos]
        if not lo <= d <= hi or d.isoformat() in skip:
            continue
        exp = _expected(recs, pos, close, split, after, seq)
        if exp.get("not_comparable"):
            out["not_comparable"].append({"date": d.isoformat(), "why": exp["not_comparable"]})
            continue
        out["compared"] += 1
        ok = True
        if exp["ratio"] is not None and not _close(split[pos], exp["ratio"], tol):
            ok = False
            out["mismatches"].append({"date": d.isoformat(), "kind": "split_ratio", "bars": float(split[pos]),
                                      "ledger": exp["ratio"]})
        elif exp["ratio"] is None and split[pos] != 1.0:
            ok = False
            out["missing_in_ledger"].append({"date": d.isoformat(), "kind": "split_ratio", "bars": float(split[pos])})
        if exp["cash"] is not None:
            if div[pos] == 0.0:
                ok = False
                out["missing_in_bars"].append({"date": d.isoformat(), "type": "cash_dividend",
                                               "ledger": exp["cash"], "why": "the bar carries no dividend"})
            elif not _close(div[pos], exp["cash"], tol):
                ok = False
                both = _expected(recs + dups.get(pos, []), pos, close, split, after, seq) if pos in dups else {}
                if both.get("cash") is not None and _close(div[pos], both["cash"], tol):
                    out["duplicates_summed"].append({"date": d.isoformat(), "bars": float(div[pos]),
                                                     "ledger": exp["cash"],
                                                     "copies": [r["event_key"] for r in dups[pos]],
                                                     "reasons": sorted({_duplicate_flag(r) for r in dups[pos]})})
                else:
                    out["mismatches"].append({"date": d.isoformat(), "kind": "dividends", "bars": float(div[pos]),
                                              "ledger": exp["cash"]})
        elif div[pos] != 0.0:
            ok = False
            out["missing_in_ledger"].append({"date": d.isoformat(), "kind": "dividends", "bars": float(div[pos])})
        out["matches"] += ok
    for i in np.nonzero((split != 1.0) | (div != 0.0))[0]:     # bar events without any ledger record
        d = days[i]
        if i in by_bar or not lo <= d <= hi or d.isoformat() in skip:
            continue
        if split[i] != 1.0:
            out["missing_in_ledger"].append({"date": d.isoformat(), "kind": "split_ratio", "bars": float(split[i])})
        if div[i] != 0.0:
            out["missing_in_ledger"].append({"date": d.isoformat(), "kind": "dividends", "bars": float(div[i])})
    out["divergent"] = bool(out["mismatches"] or out["missing_in_bars"] or out["missing_in_ledger"]
                            or out["duplicates_summed"])
    return out


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b)) + 1e-12


def _expected(recs: list[dict], pos: int, close: np.ndarray, split: np.ndarray, after: np.ndarray,
              seq: bool) -> dict:
    """Expected split ratio (None = no split-like record) and dividend (None = no cash record) of one bar."""
    if all(r["origin"] == "embedded_bars" for r in recs):
        ratio = cash = None
        for r in recs:
            if r["action_type"] == "cash_dividend":
                cash = (cash or 0.0) + (r["delivered_amount"] if r["delivered_amount"] is not None
                                        else r["cash_amount"])
            else:
                ratio = (ratio or 1.0) * (r["ratio_new"] / (r["ratio_old"] or 1.0))
        scale = 1.0
        for r in recs:
            scale = (r.get("payload") or {}).get("price_scale", scale) or 1.0
        return {"ratio": ratio, "cash": None if cash is None else cash * scale}
    rights = [r for r in recs if r["action_type"] == "rights_issue"]
    if rights and len(recs) > 1:
        return {"not_comparable": "a rights issue shares its bar with another event (step chained on the reference "
                                  "price)"}
    if rights:
        r = rights[0]
        if pos == 0:
            return {"not_comparable": "rights issue on the first bar (no previous close)"}
        raw_prev = close[pos - 1] * after[pos - 1]
        ref = (raw_prev + r["rights_ratio"] * r["rights_price"]) / (1.0 + r["rights_ratio"])
        return {"ratio": raw_prev / ref, "cash": None}
    # group by ex-date (rows of one day are merged by the adjustment), sequence across ex-dates on the bar
    by_ex: dict[date, dict] = {}
    for r in recs:
        e = by_ex.setdefault(r["ex_date"], {"mult": 1.0, "cash": 0.0, "has_cash": False, "has_ratio": False})
        if r["action_type"] == "cash_dividend":
            e["cash"] += r["cash_amount"]
            e["has_cash"] = True
        else:
            if r["action_type"] == "bonus_issue" and seq:
                e["mult"] += r["ratio_new"] / (r["ratio_old"] or 1.0) - 1.0     # merge_same_day sums the bonuses
            else:
                e["mult"] *= r["ratio_new"] / (r["ratio_old"] or 1.0)
            e["has_ratio"] = True
    exs = sorted(by_ex)
    ratio = float(np.prod([by_ex[e]["mult"] for e in exs])) if any(by_ex[e]["has_ratio"] for e in exs) else None
    if not any(by_ex[e]["has_cash"] for e in exs):
        return {"ratio": ratio, "cash": None}
    cash = 0.0
    for i, e in enumerate(exs):
        if seq:
            cash += by_ex[e]["cash"] / float(np.prod([by_ex[x]["mult"] for x in exs[i:]]))
        else:
            cash += by_ex[e]["cash"]
    return {"ratio": ratio, "cash": cash / after[pos]}


def later_split_product(rows: list[dict], after_day: date, bars_provider: str | None = None) -> float:
    """Product of the split steps the STORED bars carry after ``after_day`` (a run's bars stop at its end; the stored
    dividends are divided by the later splits too). M1 (audit 2026-10-17): the steps are the bars' OWN split ratios as
    recorded (``embedded_bars`` records of ``bars_provider``) - never an announced split the bars do not have yet
    (SOXX 3:1 ex 2026-11-05 counted before its ex-date). Without embedded records: the IMPLEMENTED split-like dataset
    records (ex-date on or before their ingestion day)."""
    split_like = SPLIT_LIKE + ("reference_factor",)
    emb = [r for r in rows if r["origin"] == "embedded_bars" and r.get("superseded_at") is None
           and (bars_provider is None or r["provider"] == bars_provider) and r["action_type"] in split_like]
    use = emb if emb else [r for r in _applicable_rows(rows) if r["status"] == "implemented"
                           and r["action_type"] in split_like and not _possible_duplicate(r)]
    out = 1.0
    for r in use:
        if r["ex_date"] > after_day:
            out *= r["ratio_new"] / (r["ratio_old"] or 1.0)
    return out


# --- I4: cross-source comparison

def _family(t: str) -> str | None:
    return "cash" if t == "cash_dividend" else "split" if t in SPLIT_LIKE else None


def compare_sources(rows_a: list[dict], rows_b: list[dict], *, start: date | None = None, end: date | None = None,
                    tol: float = SOURCE_AGREEMENT_TOL) -> dict:
    """I4: two providers' current records of one listing over [start, end] (both sides' ex-dates), by (family,
    ex-date): cash per share at the event, split ratio. Records with an unknown normalized value (embedded with an
    incomplete split basis) are ``not_comparable``. Nothing is merged; the report says where they agree."""
    def index(rows) -> dict[tuple, float | None]:
        """(family, ex-date) -> total cash of the day / product of the day's ratios (None: a value is unknown)."""
        vals: dict[tuple, list] = {}
        for r in rows:
            fam = _family(r["action_type"])
            if fam is None or r["status"] == "cancelled" or _possible_duplicate(r):
                continue
            if (start and r["ex_date"] < start) or (end and r["ex_date"] > end):
                continue
            v = r["cash_amount"] if fam == "cash" else r["ratio_new"] / (r["ratio_old"] or 1.0)
            vals.setdefault((fam, r["ex_date"]), []).append(v)
        return {k: (None if any(x is None for x in v) else float(sum(v)) if k[0] == "cash" else float(np.prod(v)))
                for k, v in vals.items()}
    a, b = index(rows_a), index(rows_b)
    rep = {"agree": 0, "differ": [], "only_a": [], "only_b": [], "not_comparable": 0}
    for k in sorted(set(a) | set(b)):
        if k not in b:
            rep["only_a"].append({"family": k[0], "date": k[1].isoformat()})
        elif k not in a:
            rep["only_b"].append({"family": k[0], "date": k[1].isoformat()})
        elif a[k] is None or b[k] is None:
            rep["not_comparable"] += 1
        elif _close(a[k], b[k], tol):
            rep["agree"] += 1
        else:
            rep["differ"].append({"family": k[0], "date": k[1].isoformat(), "a": a[k], "b": b[k]})
    return rep


# --- I3: event source of each interval of a run's bars

def event_source_intervals(bars: pd.DataFrame, backfill: dict | None) -> list[dict]:
    """The provider whose events each interval of a run's bars carries: the backfill source before the boundary
    (when spliced), the bars' source after it; complemented sessions carry NONE (``sources.complement``)."""
    if bars is None or bars.empty:
        return []
    src = (bars.attrs.get("source") or {}).get("provider")
    first, last = bars.index[0].date(), bars.index[-1].date()
    out = []
    if backfill and backfill.get("spliced"):
        b = date.fromisoformat(backfill["boundary"])
        out.append({"provider": backfill["provider"], "from": first.isoformat(),
                    "to": (b - timedelta(days=1)).isoformat(), "role": "backfill"})
        first = max(first, b)
    out.append({"provider": src, "from": first.isoformat(), "to": last.isoformat(), "role": "bars"})
    for c in bars.attrs.get("complemented") or []:
        out.append({"provider": None, "dates": list(c.get("dates") or []), "role": f"complemented from "
                                                                                    f"{c.get('provider')} (no events)"})
    return out


# --- run warnings (B3.6.3)

RUN_WARNING_CODES = frozenset({"unsupported_corporate_action", "corporate_action_reconciliation",
                               "br_unadjusted_event_in_window", "br_event_unconfirmed", "br_marker_without_yahoo_event",
                               "possible_duplicate_corporate_action", "duplicate_corporate_action_in_bars",
                               "corporate_action_on_complemented_session", "event_currency_converted"})
MAX_LISTED = 8


def run_warnings(symbol: str, ledger: pd.DataFrame | None, bars: pd.DataFrame, *, currency: str | None,
                 backfill: dict | None, start: date, end: date,
                 reconciliation: pd.DataFrame | None = None) -> list[dict]:
    """Warnings of one listing of a run (B3.6.3; nothing changes a number): ``ledger`` = the listing's whole ledger as
    read by the run (None: not read - a replay of a snapshot older than format 7 - no warning). Only events with an
    ex-date in [start, end] count.

    * ``unsupported_corporate_action`` (warning, STRONG; decision 2026-10-17 #1): an event that is NOT applied to the
      prices (spin-off parent, merger acquiree, stock dividend, rights outside China, a currency other than the
      listing's...) - the prices fall on that day without compensation;
    * ``corporate_action_reconciliation`` (warning): I2 divergences between the run's bars and the ledger of their
      provider (per interval: backfill source before the boundary);
    * ``corporate_action_on_complemented_session`` (warning): a session filled from a secondary source (no events) is
      an ex-date in the ledger - the event is NOT in the bars (I3);
    * ``event_currency_converted`` (info; decision #2): the bars carry a dividend on the ex-date of an event the source
      states in another currency than the listing's - the amount is the provider's / ingestion's, its conversion is
      NOT VERIFIED (the engine converts the bars' dividend like the close, at the ex-date close fixing).

    B3.6.6 phase 1 (``reconciliation``: the listing's reconciliation frame, ``data.br_event_reconciliation``; None = not
    read - a replay of a snapshot older than format 9 - and every text below is exactly as before):
    * ``br_unadjusted_event_in_window`` additionally CITES the value per share held on the ex-date (Yahoo .SA, later
      splits undone) and the class of every Yahoo event of the period, including the events confirmed inside an open
      marker window (no onset), and the markers no Yahoo event explains - values are cited, NEVER applied;
    * ``br_event_unconfirmed`` (warning; bars = Yahoo .SA): Yahoo events of the period not confirmed by the COTAHIST
      marker of their ex-date bar (unconfirmed, no COTAHIST coverage, date only, date shifted) or disputed
      (``value_disputed``, ``split_without_price_evidence`` ...);
    * ``br_marker_without_yahoo_event`` (warning; bars = Yahoo .SA): COTAHIST marker onsets of the period that no Yahoo
      event explains (the Yahoo bars carry no dividend / split that day)."""
    if ledger is None or ledger.empty or bars is None or bars.empty:
        return []
    rows = _rows(current(ledger))
    in_run = [r for r in rows if start <= r["ex_date"] <= end and r["status"] != "cancelled"]
    out = []
    # B3.6.6 phase 0: COTAHIST ex-markers (date and kind only) matter when the run's bars ARE the raw COTAHIST ones -
    # their own warning, never the generic one (bars of another provider - Yahoo .SA - already carry the event)
    src = (bars.attrs.get("source") or {}).get("provider")
    by_code: dict[tuple, set] = {}
    for r in in_run:
        if _marker(r):
            key = (r["ex_date"].isoformat(), (r.get("payload") or {}).get("code") or r["action_type"])
            by_code.setdefault(key, set()).add(r.get("subtype") or "")
    markers = [(d, c, " + ".join(sorted(k))) for (d, c), k in sorted(by_code.items())]   # one entry per marker
    if markers and src == "b3_cotahist":
        shown = ", ".join(f"{d} {c} ({k})" for d, c, k in markers[:MAX_LISTED]) + (
            f" ... (+{len(markers) - MAX_LISTED})" if len(markers) > MAX_LISTED else "")
        out.append({"level": "warning", "code": "br_unadjusted_event_in_window",
                    "message": f"{symbol}: STRONG WARNING - the run uses RAW B3 COTAHIST prices and the COTAHIST "
                               f"marks {len(markers)} ex-event(s) in the period ({shown}): the raw close falls on each "
                               "ex-date by the dividend / JCP or by the split / bonus ratio, so returns, drawdowns and "
                               "signals include those UNADJUSTED drops and no dividend is received (e.g. BBAS3 "
                               "2024-04-16 2:1 split: -50% in the raw series). The marker gives the date and the kind "
                               "only (EB = bonus OR split) and the list is a LOWER bound (a second event of the same kind inside an "
                               "open marker window, e.g. a monthly JCP, shows no marker onset); nothing was adjusted."
                               + _reconciliation_values(reconciliation, start, end, currency)})
    elif src == "b3_cotahist":
        # audit L4: no marker ONSET in the period, but reconciled Yahoo events (inside a marker window opened before
        # the period, or without a marker): the raw bars still carry their drops - the clause alone, never silence
        clause = _reconciliation_values(reconciliation, start, end, currency)
        if clause:
            out.append({"level": "warning", "code": "br_unadjusted_event_in_window",
                        "message": f"{symbol}: STRONG WARNING - the run uses RAW B3 COTAHIST prices; the COTAHIST "
                                   "marks no ex-event onset in the period, but events of the period are known:"
                                   + clause + " The raw close falls on each such ex-date and no dividend is received; "
                                   "nothing was adjusted."})
    if src == "yahoo":
        out += _yahoo_reconciliation_warnings(symbol, reconciliation, start, end, currency)
    unsup = sorted({(r["ex_date"].isoformat(), r["action_type"] + (f"/{r['subtype']}" if r.get("subtype") else ""),
                     r["provider"]) for r in in_run if r.get("unsupported_reason") and not _marker(r)
                    and not _predates(r)})
    if unsup:
        shown = ", ".join(f"{d} {t} ({p})" for d, t, p in unsup[:MAX_LISTED]) + (" ..." if len(unsup) > MAX_LISTED
                                                                                  else "")
        out.append({"level": "warning", "code": "unsupported_corporate_action",
                    "message": f"{symbol}: STRONG WARNING - {len(unsup)} corporate action(s) in the period NOT "
                               f"applied to the prices ({shown}): the price change on those days is not "
                               "compensated (no rule for "
                               "the event type, or the amount's currency / terms are not verified). Returns, drawdowns "
                               "and signals across them are not the holder's economics."})
    idx = pd.DatetimeIndex(bars.index)
    div_on = {d.date(): v for d, v in zip(idx.tz_convert(None) if idx.tz is not None else idx,
                                          bars["dividends"].fillna(0.0).to_numpy(), strict=True)}
    conv = sorted({r["ex_date"].isoformat() for r in in_run if _foreign(r) and div_on.get(r["ex_date"], 0.0) != 0.0})
    if conv:
        out.append({"level": "info", "code": "event_currency_converted",
                    "message": f"{symbol}: the bars carry a dividend on {', '.join(conv[:MAX_LISTED])} for an event "
                               f"the source states in another currency than the listing's ({currency}); the amount is "
                               "the provider's, its conversion NOT VERIFIED; the engine converts it like the close (ex-"
                               "date close fixing)."})
    # complement (I3)
    comp = {}
    for c in bars.attrs.get("complemented") or []:
        for d in c.get("dates") or []:
            comp[d] = c.get("provider")
    hit = sorted({r["ex_date"].isoformat() for r in in_run if r["ex_date"].isoformat() in comp
                  and r["action_type"] in APPLIED_TYPES and not r.get("unsupported_reason")})
    if hit:
        out.append({"level": "warning", "code": "corporate_action_on_complemented_session",
                    "message": f"{symbol}: session(s) {', '.join(hit[:MAX_LISTED])} were filled from "
                               f"{', '.join(sorted({str(comp[d]) for d in hit}))} (the primary has no bar) WITHOUT "
                               "dividends or splits, but the ledger has an event on them: that event is NOT in the "
                               "run's bars (nothing was filled in)."})
    # I2 per interval
    dup_parts: list[str] = []
    reviewed_parts: list[str] = []
    parts = []
    for iv in event_source_intervals(bars, backfill):
        if iv.get("provider") is None or "from" not in iv:
            continue
        lo, hi = max(start, date.fromisoformat(iv["from"])), min(end, date.fromisoformat(iv["to"]))
        if lo > hi:
            continue
        ref = reference_rows(ledger, iv["provider"])
        if not ref:
            continue
        seg = bars[(bars.index >= pd.Timestamp(iv["from"], tz="UTC"))
                   & (bars.index <= pd.Timestamp(iv["to"], tz="UTC"))]
        later = later_split_product(rows, seg.index[-1].date(), iv["provider"]) if len(seg) else 1.0
        rec = reconcile(seg, ref, provider="sina" if iv["provider"] == "tencent" else iv["provider"],
                        later_splits=later, start=lo, end=hi, skip_dates=set(comp))
        bad = ([f"{m['date']} {m['kind']} bars {m['bars']:.6g} vs ledger {m['ledger']:.6g}" for m in rec["mismatches"]]
               + [f"{m['date']} {m['type']} in the ledger, not in the bars" for m in rec["missing_in_bars"]]
               + [f"{m['date']} {m['kind']} in the bars, not in the ledger" for m in rec["missing_in_ledger"]])
        if bad:
            parts.append(f"{iv['provider']} {iv['from']}..{iv['to']}: {len(bad)} divergence(s) ("
                         + "; ".join(bad[:MAX_LISTED]) + (" ..." if len(bad) > MAX_LISTED else "") + ")")
        for m in rec["duplicates_summed"]:
            if set(m.get("reasons") or []) == {"reviewed_duplicate"}:
                reviews = sorted({(f.get("review") or "?") for r in ref for f in r.get("quality_flags") or []
                                  if f.get("code") == "reviewed_duplicate" and r["event_key"] in m["copies"]})
                reviewed_parts.append(f"{m['date']} bars {m['bars']:.6g} = {len(m['copies']) + 1} x {m['ledger']:.6g} "
                                      f"({iv['provider']}; review {', '.join(reviews)})")
                continue
            why = ("same ex / record / payment dates and amount: a source duplicate OR a legitimate regular + "
                   "supplementary distribution of the same amount (e.g. F 2025-02-18)"
                   if "possible_duplicate" in m.get("reasons", ["possible_duplicate"]) else
                   "same ex / record date and amount, another payment / process date (e.g. QQQ 2022-09-19): "
                   "probably one distribution reported twice")
            dup_parts.append(f"{m['date']} bars {m['bars']:.6g} = {len(m['copies']) + 1} x {m['ledger']:.6g} "
                             f"({iv['provider']}; {why})")
    if dup_parts:
        out.append({"level": "warning", "code": "possible_duplicate_corporate_action",
                    "message": f"{symbol}: the bars carry the SUM of events the source reported more than once "
                               f"({'; '.join(dup_parts[:MAX_LISTED])}{' ...' if len(dup_parts) > MAX_LISTED else ''}). "
                               "It may be legitimate (two real distributions) or the dividend counted twice - NOT "
                               "VERIFIED, needs HUMAN REVIEW; the run uses the bars as stored, nothing was corrected."})
    if reviewed_parts:
        out.append({"level": "warning", "code": "duplicate_corporate_action_in_bars",
                    "message": f"{symbol}: the bars carry a dividend REVIEWED as one distribution the source reported "
                               f"twice ({'; '.join(reviewed_parts[:MAX_LISTED])}"
                               f"{' ...' if len(reviewed_parts) > MAX_LISTED else ''}): it is counted TWICE in these "
                               "bars, stored before the correction (the Alpaca actions basis v2 applies it once; "
                               "data/corporate_action_reviews.py). The run uses the bars as stored."})
    if parts:
        out.append({"level": "warning", "code": "corporate_action_reconciliation",
                    "message": f"{symbol}: the bars and the corporate-actions ledger of their provider disagree "
                               f"({' | '.join(parts)}). The run uses the bars; check the ingestion lineage - nothing "
                               "was corrected."})
    return out


def _reconciliation_values(reconciliation: pd.DataFrame | None, start: date, end: date, currency: str | None) -> str:
    """The B3.6.6 phase-1 clause of ``br_unadjusted_event_in_window`` (empty without reconciliation rows in the
    period, so the message is then exactly the phase-0 one)."""
    from lmf_quant.data.br_event_reconciliation import current_rows, describe

    rows = current_rows(reconciliation, start, end)
    if not rows:
        return ""
    prov = [r for r in rows if r["reconciliation_class"] != "marker_without_yahoo"]
    lone = [r for r in rows if r["reconciliation_class"] == "marker_without_yahoo"]
    parts = []
    if prov:
        inside = sum(1 for r in prov if r.get("evidence") == "open_window")
        shown = "; ".join(describe(r, currency) for r in prov[:MAX_LISTED]) + (
            f"; ... (+{len(prov) - MAX_LISTED})" if len(prov) > MAX_LISTED else "")
        parts.append(f" Values known for {len(prov)} event(s) of the period (Yahoo .SA, exploratory; cash per share "
                     "HELD ON THE EX-DATE, later splits undone; class against the COTAHIST marker of the ex-date bar"
                     + (f"; {inside} of them inside an already open marker window, so not in the marker list above"
                        if inside else "") + f"): {shown}. They are cited, NOT applied: the raw bars stay raw.")
    if lone:
        shown = ", ".join(f"{r['ex_date'].isoformat()} {r.get('marker_code')} ({r.get('event_kind')})"
                          for r in lone[:MAX_LISTED]) + (" ..." if len(lone) > MAX_LISTED else "")
        parts.append(f" {len(lone)} marker(s) have no Yahoo event of their kind (no value known): {shown}.")
    return "".join(parts)


def _yahoo_reconciliation_warnings(symbol: str, reconciliation: pd.DataFrame | None, start: date, end: date,
                                   currency: str | None) -> list[dict]:
    """``br_event_unconfirmed`` / ``br_marker_without_yahoo_event`` for a run whose bars ARE the Yahoo .SA ones."""
    from lmf_quant.data.br_event_reconciliation import DISPUTE_FLAGS, WARN_CLASSES, current_rows, describe

    rows = current_rows(reconciliation, start, end)
    if not rows:
        return []
    out = []
    bad = [r for r in rows if r["reconciliation_class"] != "marker_without_yahoo"
           and (r["reconciliation_class"] in WARN_CLASSES or set(r.get("flags") or []) & set(DISPUTE_FLAGS))]
    if bad:
        # audit L4: "not confirmed" (by date) and "confirmed but the value / factor is disputed" are told apart
        not_conf = [r for r in bad if r["reconciliation_class"] in WARN_CLASSES]
        conf_disp = [r for r in bad if r["reconciliation_class"] not in WARN_CLASSES]
        counts: dict[str, int] = {}
        for r in bad:
            counts[r["reconciliation_class"]] = counts.get(r["reconciliation_class"], 0) + 1
        disputed = sum(1 for r in bad if set(r.get("flags") or []) & set(DISPUTE_FLAGS))
        labels = {"unconfirmed": "unconfirmed (a COTAHIST bar without a compatible marker)",
                  "not_covered": "without COTAHIST coverage (no evidence either way)",
                  "date_only": "date-only (a marker of a code outside the official table)",
                  "date_shift": "date shifted (the marker is on a neighbour session)",
                  "confirmed": "confirmed"}
        what = ", ".join(f"{n} {labels.get(c, c)}" for c, n in sorted(counts.items()) if c in WARN_CLASSES)

        def listed(rs):
            return "; ".join(describe(r, currency) for r in rs[:MAX_LISTED]) + (
                f"; ... (+{len(rs) - MAX_LISTED})" if len(rs) > MAX_LISTED else "")
        parts = []
        if not_conf:
            parts.append(f"{len(not_conf)} NOT CONFIRMED by the COTAHIST ESPECI marker of their ex-date bar ({what}): "
                         f"{listed(not_conf)}")
        if conf_disp:
            parts.append(f"{len(conf_disp)} confirmed by date but with a DISPUTED value / factor: {listed(conf_disp)}")
        out.append({"level": "warning", "code": "br_event_unconfirmed",
                    "message": f"{symbol}: the run uses Yahoo .SA bars (exploratory source) and {len(bad)} Yahoo "
                               f"event(s) of the period need attention ({disputed} with a disputed value / factor) - "
                               + "; ".join(parts) + ". The bars are used as stored (the event, its amount and its "
                               "date are Yahoo's); nothing was corrected."})
    lone = [r for r in rows if r["reconciliation_class"] == "marker_without_yahoo"]
    if lone:
        shown = ", ".join(f"{r['ex_date'].isoformat()} {r.get('marker_code')} ({r.get('event_kind')})"
                          for r in lone[:MAX_LISTED]) + (" ..." if len(lone) > MAX_LISTED else "")
        out.append({"level": "warning", "code": "br_marker_without_yahoo_event",
                    "message": f"{symbol}: the COTAHIST marks {len(lone)} ex-event(s) in the period that no Yahoo "
                               f"event of the same kind explains ({shown}): if the event is real, the Yahoo bars carry "
                               "no dividend / split on that day and its price drop is uncompensated (or the code has "
                               "another meaning: codes outside the official table are NOT VERIFIED). Nothing was "
                               "corrected."})
    return out


# --- live backfill / report (CLI)

def _ingestion_lookup(session, asset_id: int, provider_code: str):
    """record -> id of the LATEST successful ingestion of the listing and provider whose range covers its ex-date."""
    from sqlalchemy import select

    from lmf_quant.database.models import DataIngestion

    rows = session.execute(select(DataIngestion.id, DataIngestion.requested_start, DataIngestion.requested_end).where(
        DataIngestion.asset_id == asset_id, DataIngestion.provider_code == provider_code,
        DataIngestion.status == "success").order_by(DataIngestion.id.desc())).all()

    def of(rec: CorporateActionRecord) -> int | None:
        return next((i for i, a, b in rows if a <= rec.ex_date <= b), None)
    return of


def _stored_basis_complete(session, asset_id: int, source, stored: pd.DataFrame) -> bool:
    """The stored bars reach (within ``EMBEDDED_RECENT_DAYS``) the day their last rows were ingested: every split up to
    that download is in them."""
    from sqlalchemy import func, select

    from lmf_quant.database.models import PriceBar, SourceBar

    if stored.empty:
        return False
    if source is not None:
        q = select(func.max(SourceBar.ingested_at)).where(SourceBar.asset_id == asset_id,
                                                          SourceBar.provider_id == source.provider_id)
    else:
        q = select(func.max(PriceBar.ingested_at)).where(PriceBar.asset_id == asset_id)
    ingested = session.scalar(q)
    return ingested is None or stored.index[-1].date() >= ingested.date() - timedelta(days=EMBEDDED_RECENT_DAYS)


def backfill_embedded(session, asset, provider_code: str, *, source=None, now: datetime | None = None) -> dict:
    """Ledger records (``embedded_bars``) from the bars ALREADY stored for a listing and provider (primary
    ``price_bars``, or a source's ``source_bars``) over their whole history (the batch is authoritative over it);
    bars are only read. Each record points to the latest successful ingestion of that provider covering its date."""
    from lmf_quant.database import repositories as repo

    if source is not None:
        stored = repo.load_source_bars(session, asset.id, source.provider_id, "1d")
    else:
        stored = repo.load_bars(session, asset.id, "1d")
    if stored.empty:
        return {"inserted": 0, "revised": 0, "unchanged": 0, "disappeared": 0, "rejected": [], "flagged": 0}
    complete = _stored_basis_complete(session, asset.id, source, stored) if _retroactive(provider_code) else True
    recs = embedded_records(stored, provider_code, currency=asset.currency,
                            price_scale=getattr(asset, "price_scale", None) or 1.0, basis_complete=complete)
    batch = CorporateActionBatch(provider=provider_code, provider_symbol=(source.provider_symbol if source else
                                 asset.provider_symbol or asset.symbol), origin="embedded_bars",
                                 window=(stored.index[0].date(), stored.index[-1].date()), records=recs,
                                 lineage={"provider": provider_code, "derived_from": "source_bars" if source
                                          else "price_bars", "split_basis_complete": complete,
                                          "method": "B3.6.2 backfill from stored bars (bars unchanged)"})
    return ingest(session, asset, batch, now=now, aliases=listing_aliases(session, asset),
                  ingestion_of=_ingestion_lookup(session, asset.id, provider_code))


def _tencent_lineage(session, asset_id: int) -> dict | None:
    """``provider_lineage`` of the latest successful tencent ingestion of a listing (derived steps, unsupported)."""
    from sqlalchemy import select

    from lmf_quant.database.models import DataIngestion

    t = session.scalar(select(DataIngestion.transformation).where(
        DataIngestion.asset_id == asset_id, DataIngestion.provider_code == "tencent",
        DataIngestion.status == "success").order_by(DataIngestion.id.desc()).limit(1))
    if not t or "provider_lineage=" not in t:
        return None
    return json.loads(t.split("provider_lineage=", 1)[1].split("; corporate_actions_ledger=", 1)[0])


def backfill_ledger(session, registry=None, *, network: bool = True, providers: tuple[str, ...] = ("alpaca", "yahoo",
                    "tencent"), limit: int | None = None, today: date | None = None, log=print) -> dict:
    """Populate the live ledger (B3.6.2 backfill; idempotent - a second run inserts nothing): embedded events of the
    STORED bars of every listing priced by ``providers`` (primary) and of every Yahoo backfill / secondary source; with
    ``network``: Alpaca's corporate-actions dataset for each Alpaca listing (2016-01-01 .. today + 120 d) and Sina's
    table for each tencent listing with bars (+ the derived steps of its latest tencent ingestion). Bars are never
    written. Returns counts per provider / origin, the rejections and errors (a provider failure is reported for that
    listing, nothing is substituted)."""
    from sqlalchemy import select

    from lmf_quant.core.errors import DataUnavailableError, ProviderError
    from lmf_quant.data.registry import default_registry
    from lmf_quant.database.models import Asset, AssetSource, DataProvider, PriceBar

    registry = registry or default_registry()
    today = today or datetime.now(UTC).date()
    now = None                   # the database clock stamps every version (CHECK superseded_at >= first_seen_at)
    totals: dict[str, dict] = {}
    errors: list[dict] = []
    rejected: list[dict] = []

    def add(key: str, rep: dict):
        t = totals.setdefault(key, {"inserted": 0, "revised": 0, "unchanged": 0, "disappeared": 0, "flagged": 0,
                                    "rejected": 0})
        for k in ("inserted", "revised", "unchanged", "disappeared", "flagged"):
            t[k] += rep[k]
        t["rejected"] += len(rep["rejected"])
        rejected.extend(rep["rejected"][:50])

    with_bars = set(session.scalars(select(PriceBar.asset_id).distinct()))
    for code in providers:
        if code == "b3_cotahist":            # ex-markers of the held COTAHIST archives: backfill_markers below
            continue
        prov = session.scalar(select(DataProvider).where(DataProvider.code == code))
        if prov is None:
            continue
        assets = [a for a in session.scalars(select(Asset).where(Asset.provider_id == prov.id).order_by(Asset.id))
                  if a.id in with_bars][:limit]
        log(f"{code}: {len(assets)} listing(s) with stored bars")
        for i, a in enumerate(assets):
            add(f"{code}/embedded_bars", backfill_embedded(session, a, code, now=now))
            if network and code == "alpaca":
                try:
                    p = registry.get("alpaca")
                    b = p.fetch_corporate_actions(a.provider_symbol or a.symbol, date(2016, 1, 1),
                                                  today + timedelta(days=120))
                    add("alpaca/dataset", ingest(session, a, b, now=now, aliases=listing_aliases(session, a)))
                except (ProviderError, DataUnavailableError) as exc:
                    errors.append({"listing": a.id, "symbol": a.symbol, "provider": "alpaca", "error": str(exc)})
            if network and code == "tencent":
                try:
                    p = registry.get("tencent")
                    b = p.fetch_corporate_actions(a.provider_symbol or a.symbol)
                    lin = _tencent_lineage(session, a.id) or {}
                    ca = lin.get("corporate_actions") or {}
                    why = {}
                    for u in ca.get("unsupported") or []:
                        why.setdefault(u["ex_date"], u.get("why") or "not applied by the own ex-right adjustment")
                    if why:
                        b.records = _mark_not_applied(b.records, why)
                    span = lin.get("fetched_from"), lin.get("fetched_through")
                    if span[0] and span[1]:      # M2: authoritative over the span the reasons were computed on
                        b.window = (date.fromisoformat(span[0]), date.fromisoformat(span[1]))
                    add("sina/dataset", ingest(session, a, b, now=now, aliases=listing_aliases(session, a)))
                    if span[0] and span[1]:
                        d = CorporateActionBatch(provider="sina", provider_symbol=b.provider_symbol, origin="derived",
                                                 window=(date.fromisoformat(span[0]), date.fromisoformat(span[1])),
                                                 records=derived_factor_records(lin.get("derived_detail") or {}),
                                                 lineage={"provider": "sina", "source": "derived_detail of the latest "
                                                          "tencent ingestion lineage", "via": "tencent"})
                        add("sina/derived", ingest(session, a, d, now=now))
                except (ProviderError, DataUnavailableError) as exc:
                    errors.append({"listing": a.id, "symbol": a.symbol, "provider": "sina", "error": str(exc)})
            if (i + 1) % 50 == 0:
                session.commit()
                log(f"  {code}: {i + 1}/{len(assets)}")
            session.commit()
    srcs = list(session.scalars(select(AssetSource).where(AssetSource.role.in_(("backfill", "secondary")))))
    for s in srcs:
        if s.provider.code != "yahoo" or "yahoo" not in providers:
            continue
        a = session.get(Asset, s.asset_id)
        add(f"yahoo/embedded_bars ({s.role})", backfill_embedded(session, a, "yahoo", source=s, now=now))
    session.commit()
    out = {"totals": totals, "errors": errors, "rejected_sample": rejected[:200]}
    if "b3_cotahist" in providers:
        out["b3_markers"] = backfill_markers(session, registry.get("b3_cotahist"), now=now, log=log)
    return out


def backfill_markers(session, provider, *, now=None, log=print) -> dict:
    """B3.6.6 phase 0 backfill: the COTAHIST ESPECI ex-markers of every listing with a ``b3_cotahist`` source (primary
    or secondary), from the archives ALREADY held by the provider (``held_years``; no network), as marker-only ledger
    rows (origin ``marker``). Each held year is read once and cut to the needed tickers; bars are never read nor
    written. Idempotent. Returns counts per type / year, the undatable coverage-start markers and errors."""
    from sqlalchemy import select

    from lmf_quant.core.errors import ProviderError
    from lmf_quant.data.providers.b3_cotahist import split_provider_symbol
    from lmf_quant.database.models import Asset, AssetSource

    srcs = [s for s in session.scalars(select(AssetSource).order_by(AssetSource.asset_id))
            if s.provider.code == "b3_cotahist"]
    held = provider.held_years()
    codes = {split_provider_symbol(s.provider_symbol)[0] for s in srcs}
    small: dict[int, pd.DataFrame] = {}
    for y in held:
        f = provider.held_year_frame(y)
        small[y] = f.loc[f["codneg"].isin(codes), ["date", "codneg", "isin", "especi"]].copy() if f is not None \
            else None
        log(f"b3_cotahist {y}: {0 if small[y] is None else len(small[y])} rows of {len(codes)} tickers")
    window = (date(held[0], 1, 1), date(held[-1], 12, 31)) if held else (None, None)
    # The rule-change withdrawal bypasses the mass-closure guard, so it is only allowed when every year of the window
    # was actually read: a gap in the held archives (or an unreadable year) would otherwise withdraw that year en bloc.
    complete = bool(held) and held == list(range(held[0], held[-1] + 1)) and all(small[y] is not None for y in held)
    if not complete:
        log("b3_cotahist: held years are not contiguous/readable - rule-change withdrawal disabled for this run")
    report = {"held_years": held, "rule_change_withdrawal": complete, "listings": 0, "inserted": 0, "revised": 0, "unchanged": 0, "disappeared": 0,
              "rejected": 0, "by_type": {}, "by_year": {}, "by_code": {}, "undated_at_coverage_start": 0, "errors": []}
    for s in srcs:
        a = session.get(Asset, s.asset_id)
        try:
            b = provider.marker_batch(s.provider_symbol, *window, years=held, frame=lambda y: small.get(y))
            if complete:
                b.rule_change = ONSET_RULE_CHANGE   # rows of the v1 onset rule it no longer derives are withdrawn
        except ProviderError as exc:
            report["errors"].append({"listing": a.id, "symbol": a.symbol, "error": str(exc)})
            continue
        rep = ingest(session, a, b, now=now, aliases=listing_aliases(session, a))
        report["listings"] += 1
        for k in ("inserted", "revised", "unchanged", "disappeared"):
            report[k] += rep[k]
        report["withdrawn"] = report.get("withdrawn", 0) + rep.get("withdrawn", 0)
        report["rejected"] += len(rep["rejected"])
        report["undated_at_coverage_start"] += len(b.lineage.get("undated_at_coverage_start") or [])
        for r in b.records:
            k = f"{r.action_type}/{r.subtype}"
            report["by_type"][k] = report["by_type"].get(k, 0) + 1
            report["by_year"][str(r.ex_date.year)] = report["by_year"].get(str(r.ex_date.year), 0) + 1
            code = r.payload.get("code")
            report["by_code"][code] = report["by_code"].get(code, 0) + 1
        session.commit()
    report["by_year"] = dict(sorted(report["by_year"].items()))
    return report


def _mark_not_applied(records: list[CorporateActionRecord], why: dict[str, str]) -> list[CorporateActionRecord]:
    return [replace(r, unsupported_reason=r.unsupported_reason or why.get(r.ex_date.isoformat()))
            if r.ex_date is not None and r.ex_date.isoformat() in why else r for r in records]


def ledger_report(session) -> dict:
    """Counts of the live ledger (current versions per provider / origin / type, revisions, closed, flags, unsupported)
    and the I2 reconciliation of the STORED bars of every listing with records (primary bars against their provider's
    records, Yahoo backfill / secondary bars against Yahoo's), plus I4 Alpaca x Yahoo on the dates both have."""
    from sqlalchemy import func, select

    from lmf_quant.database import repositories as repo
    from lmf_quant.database.models import Asset, AssetSource, CorporateAction, DataProvider

    counts = [dict(zip(("provider", "origin", "action_type", "current", "closed", "unsupported", "flagged"), r,
                       strict=True)) for r in session.execute(
        select(DataProvider.code, CorporateAction.origin, CorporateAction.action_type,
               func.count().filter(CorporateAction.superseded_at.is_(None)),
               func.count().filter(CorporateAction.superseded_at.is_not(None)),
               func.count().filter(CorporateAction.unsupported_reason.is_not(None),
                                   CorporateAction.superseded_at.is_(None)),
               func.count().filter(func.jsonb_array_length(CorporateAction.quality_flags) > 0,
                                   CorporateAction.superseded_at.is_(None)))
        .join(DataProvider, DataProvider.id == CorporateAction.provider_id)
        .group_by(DataProvider.code, CorporateAction.origin, CorporateAction.action_type)
        .order_by(DataProvider.code, CorporateAction.origin, CorporateAction.action_type)).all()]
    recon: dict[str, dict] = {}
    cross = {"listings": 0, "agree": 0, "differ": 0, "only_alpaca": 0, "only_yahoo": 0, "not_comparable": 0,
             "differ_sample": []}
    divergent_sample: list[dict] = []
    ids = list(session.scalars(select(CorporateAction.asset_id).distinct().order_by(CorporateAction.asset_id)))
    for aid in ids:
        a = session.get(Asset, aid)
        ledger = ledger_frame(session, aid)
        code = a.provider.code if a.provider else None
        scale = getattr(a, "price_scale", None) or 1.0
        frames = []
        if code:
            frames.append((code, "primary", repo.load_bars(session, aid, "1d")))
        for s in session.scalars(select(AssetSource).where(AssetSource.asset_id == aid,
                                                           AssetSource.role.in_(("backfill", "secondary")))):
            if s.provider.code == "yahoo":
                frames.append(("yahoo", s.role, repo.load_source_bars(session, aid, s.provider_id, "1d")))
        for prov, role, bars in frames:
            ref = reference_rows(ledger, prov)
            if not ref or bars.empty:
                continue
            origin = "dataset" if any(r["origin"] in ("dataset", "derived") for r in ref) else "embedded_bars"
            rec = reconcile(bars, ref, provider="sina" if prov == "tencent" else prov, price_scale=scale)
            key = f"{prov}/{role}/{origin}"
            t = recon.setdefault(key, {"listings": 0, "divergent_listings": 0, "compared": 0, "matches": 0,
                                       "mismatches": 0, "duplicates_summed": 0, "missing_in_bars": 0,
                                       "missing_in_ledger": 0,
                                       "not_comparable": 0, "replaced": 0, "outside": 0})
            t["listings"] += 1
            t["divergent_listings"] += rec["divergent"]
            for k in ("compared", "matches", "outside"):
                t[k] += rec[k]
            for k in ("mismatches", "missing_in_bars", "missing_in_ledger", "not_comparable", "replaced",
                      "duplicates_summed"):
                t[k] += len(rec[k])
            if rec["divergent"] and len(divergent_sample) < 40:
                divergent_sample.append({"listing": aid, "symbol": a.symbol, "provider": prov, "role": role,
                                         "mismatches": rec["mismatches"][:3], "missing_in_bars":
                                         rec["missing_in_bars"][:3], "missing_in_ledger": rec["missing_in_ledger"][:3],
                                         "duplicates_summed": rec["duplicates_summed"][:3]})
        if code == "alpaca":
            ra = [r for r in _rows(current(ledger)) if r["provider"] == "alpaca" and r["origin"] == "dataset"]
            ry = [r for r in _rows(current(ledger)) if r["provider"] == "yahoo"]
            if ra and ry:
                prim = repo.load_bars(session, aid, "1d")
                ys = [r["ex_date"] for r in ry]
                lo = max(prim.index[0].date() if len(prim) else date.max, min(ys))
                hi = max(ys)
                c = compare_sources(ra, ry, start=lo, end=hi)
                cross["listings"] += 1
                cross["agree"] += c["agree"]
                cross["differ"] += len(c["differ"])
                cross["only_alpaca"] += len(c["only_a"])
                cross["only_yahoo"] += len(c["only_b"])
                cross["not_comparable"] += c["not_comparable"]
                if c["differ"] and len(cross["differ_sample"]) < 20:
                    cross["differ_sample"].append({"symbol": a.symbol, **c["differ"][0]})
    return {"counts": counts, "reconciliation": recon, "divergent_sample": divergent_sample,
            "cross_source_alpaca_vs_yahoo": cross}


def main(argv: list[str] | None = None) -> int:
    """``python -m lmf_quant.data.corporate_actions backfill [--no-network] [--limit N] | report``."""
    import argparse

    from lmf_quant.database.session import _session_factory

    ap = argparse.ArgumentParser(prog="lmf_quant.data.corporate_actions")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--no-network", action="store_true")
    b.add_argument("--limit", type=int, default=None)
    b.add_argument("--providers", default="alpaca,yahoo,tencent")
    sub.add_parser("report")
    args = ap.parse_args(argv)
    with _session_factory()() as session:
        if args.cmd == "backfill":
            out = backfill_ledger(session, network=not args.no_network, limit=args.limit,
                                  providers=tuple(args.providers.split(",")))
        else:
            out = ledger_report(session)
    print(json.dumps(_jsonable(out), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
