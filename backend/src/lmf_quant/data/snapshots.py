"""Dataset snapshots: freeze the external data an experiment used, and replay it exactly.

How it works
------------
``MarketDataService`` reads stored data ONLY through a few methods (``resolve_asset``,
``fixed_income_terms``, ``find_series``, ``_asset_sources``, ``_stored_bars``,
``_stored_source_bars``, ``_split_events``, ``_stored_series``, ``_native_frequency``,
``asset_attributes``, ``membership_rows``, ``corporate_actions`` (the ledger, format 7), and for fundamentals
``company_of`` / ``company_facts``). All
transformations (complement, total return, FX conversion and crosses, accrual of rates,
benchmark growth) are computed from what they return.

* ``RecordingMarketData`` overrides them to RECORD, for every key used, the complete stored
  history of that key (not only the requested window): bars of an asset and frequency, bars of
  each secondary source, split events, observations of a series, plus the reference data read
  (asset, its sources, fixed income terms, series metadata, the provider's native frequency).
  Recording whole histories makes the snapshot valid for any window a later run asks for (e.g.
  grid cells with different warm-ups, or processes of a parallel study).
* The recorded history of a frame key is the one stored when the snapshot is WRITTEN: each frame key keeps its
  loader (a full re-read of the stored rows) and ``write_snapshot`` re-reads every frame key once before hashing
  (``refresh_frames``). A run that ingests data DURING the recording (a walk-forward fetching fold by fold, a later
  read extending the window) therefore records what its later reads used - before this, the first read of a key
  was frozen and the snapshot of such a run was truncated (its replay failed with "no data inside the backtest
  period"). Effect on content ids: a recording whose stored data did not change during the run gets exactly the
  same frames, hashes and id as before; one whose data grew during the run gets the complete (larger) frames and so
  a NEW id - the old, truncated id was not replayable. Snapshots already written are read exactly as before (only
  the writing changed). Rows of the first read whose values changed or vanished by the time of writing (e.g. a
  split detected in a later fold refreshes the stored history) cannot both be in one snapshot: the item records
  ``rows_changed_during_recording`` (informational, outside the id) and the replay of the earlier read is checked
  by the reproduction verdict - never a silent claim of exactness.
* ``write_snapshot`` stores each frame as Parquet named by its content hash, and a manifest.
  The snapshot id is the hash of (key, item hash) pairs: identical data -> identical id, so
  experiments that used the same data share one snapshot.
* Fundamentals (phase B): ``company_of`` records the issuer of each listing and ``company_facts`` the
  company's WHOLE fact history as stored at recording time (``facts:<company_id>``); point-in-time selection
  is done afterwards by ``fundamentals.pit.select_as_of``. A replay therefore ignores every filing ingested
  after the snapshot, restatements included, whatever their filing date.
* ``SnapshotMarketData`` overrides the same methods to serve the frozen rows (filtered exactly
  as the repository filters them) and never downloads. The code that transforms the data is the
  same, so results are identical. A key that is not in the snapshot raises
  DATA NOT AVAILABLE instead of reading live data. Every file is checked against its hash when
  loaded; a mismatch is an error, never a silent substitution.

Identity / master-data lineage (format 4, block B3.2)
-----------------------------------------------------
A snapshot is market-data lineage AND identity lineage: which instrument each symbol meant.

* ``resolve_asset`` also records ``resolution:symbol:<INPUT>``: how the input was resolved (identifier type
  ticker | ticker_mic | historical_ticker | source_alias, listing_id, security_id, the row that matched,
  and ``basis`` valid_at_as_of | ever_carried | alias) through ``repositories.resolve_symbol_explained``
  (same result and exceptions as ``resolve_symbol``). The date the resolution used is in the item's
  ``as_of`` (outside the hashed value).
* Every resolved listing gets ``identity:<listing_id>`` (``data/identity.py``), built once per listing per
  run: listing, security, the WHOLE identifier history (point-in-time reading afterwards with
  ``identity.identity_as_of``), provider mappings, with lineage per record (source, retrieved_at = when the
  row was stored, source_version None, record_hash). ``as_of`` (the day it was read) is in the item, not in
  the hash: identical master data read on different days is the same data.
* ``resolve_identifier`` (TICKER, TICKER+MIC, ISIN, FIGI, PROVIDER_SYMBOL on an explicit date) records
  ``resolution:id:<JSON [TYPE, VALUE, MIC, PROVIDER, AS_OF]>`` (no "ever carried" fallback on an explicit date), incl.
  NotFound / Ambiguous / Validation outcomes, which a replay raises again with the same type and message.
* The manifest gets an ``identity`` section (``identity_hash`` over the identity:* and resolution:* items,
  the keys, the read date) and, ONLY when the run read dividend/split events, a ``corporate_actions``
  section; ``dataset`` is None there because the events the engine reads are columns embedded in the providers'
  bars (format 7 adds the ledger the run read, below). On load, a format-4 manifest whose items do not hash to its
  id, or whose derived sections (identity, methodology; corporate_actions in ``verify()``) do not match what the hashed
  items give, is refused. The read dates (``as_of``) are informational and not verified.
* Every futures contract read through ``future_chain`` also gets ``identity:<id>`` (no resolution item). A key
  recorded twice with different values in one run is an error. The content id is checked for EVERY format.
* Snapshots of formats 1-3 load and replay exactly as before; their ``identity`` is None and
  ``listing_identity`` / ``resolve_identifier`` raise DATA NOT AVAILABLE (never rebuilt from live data).
  A snapshot directory is never rewritten: a change in the live master data gives a NEW snapshot id.

Historical symbol resolution (format 5, block B3.2.1)
-----------------------------------------------------
* A backtest / study resolves its symbols HISTORICALLY (``resolve_asset(symbol, period=(start, end))``,
  ``repositories.resolve_symbol``): the keys carry the period - ``asset:<SYM>@<start>..<end>`` and
  ``resolution:symbol:<SYM>@<start>..<end>`` - because one run may resolve the same symbol over different windows
  (walk-forward folds) and "one key, one value per run" still holds. The resolution item records input, mode,
  identifier type, period, status (TEMPORAL_MATCH | UNBOUNDED), listing_id, security_id, the candidates
  considered (with their validity and whether they intersect the period). A FAILED historical resolution
  (AMBIGUOUS / UNRESOLVED) is recorded too (``error`` + ``message``; no ``asset:`` item) and a replay raises the
  same type and message.
* A current lookup (no period: never a backtest path) keeps the un-suffixed keys, with status CURRENT /
  EVER_CARRIED / UNBOUNDED and mode ``intentionally_current``.
* A universe with an ``asset_class`` criterion reads the listings' point-in-time ``asset_class`` rows
  (``attributes:<id>``).
* Snapshots of formats <= 4 are NOT reinterpreted: ``resolve_asset`` serves their un-suffixed ``asset:<SYM>``
  (resolved on the recording day) whatever the period asked, and ``asset_class_history`` is None (the run used
  the cadastral value frozen in the asset reference).

Availability rule (format 6, block "horarios de publicacao / PIT por instante")
---------------------------------------------------------------------------
* The point-in-time availability rule of a run (``data.availability``: ``by_date_v0`` | ``instant_v1``) is an
  EXECUTION parameter, never a ``BacktestConfig`` field. The runner records the EFFECTIVE table of the run
  (``availability.availability_table``: rule, FX fixing times, series publication lags/times) with
  ``RecordingMarketData.record_availability`` as the HASHED reference ``methodology:availability`` (several runs on
  one recording - a study, including the tables its parallel children return to the parent - record the UNION: one
  rule, identical entries for shared codes); it is summarised
  in the manifest's ``methodology`` section (verified on load) and checked against its hash when the snapshot loads.
* It must be an item, not a manifest field: the manifest ``format`` is outside the content id and
  ``write_snapshot`` reuses an existing directory with the same id, so a run under another rule with the same data
  must get a DIFFERENT id.
* Replay: ``SnapshotMarketData.availability_rule()`` serves the recorded rule; a snapshot without the item (every
  format <= 5, and a format-6 run that did not record it) is ``by_date_v0`` (decision D6: reruns use the rule of the
  original, absent -> the legacy rule). ``availability_table()`` serves the recorded table (None when absent) and
  the replayed run APPLIES the recorded entries (lags, times, basis: ``availability.publication_from_record``), not
  today's code. What the replay VERIFIES (``SnapshotMarketData.record_availability``) is the rule and the membership:
  every FX leg / series the replayed run uses must have an entry in the recorded table (a cell of a study may use a
  subset). The entries it compares are the recorded ones it was handed, so this check does not independently
  re-derive or validate the recorded times - they are trusted as recorded (and covered by the content id). A live
  service answers None: the caller decides (``availability_rule_of``).

Corporate-actions ledger (format 7, block B3.6.3)
-------------------------------------------------
* A run reads each listing's ledger (``MarketDataService.corporate_actions``: every version, ``data.corporate_actions``)
  for its WARNINGS only (``corporate_actions.run_warnings``); the engine's numbers come from the bars as before.
* ``RecordingMarketData.corporate_actions`` records ``corporate_actions:<listing_id>`` (a frame: the whole ledger as
  stored, all versions, refreshed at writing like the other frames) ONLY when the ledger has rows. Such a recording is
  written as format 7; any other recording keeps format 6 - its items, id and manifest are exactly what they were.
* The ``corporate_actions`` manifest section of a format-7 snapshot adds ``dataset`` = "corporate_actions" and per
  listing the ledger counts (rows, current, closed, by provider / origin / type / knowledge basis, unsupported),
  verified against the frames in ``verify()``.
* Replay: format >= 7 serves the recorded ledger (an absent item = an empty ledger); formats <= 6 answer None (the
  run did not read one: no ledger warning) - never the live ledger. A revision ingested after the snapshot does not
  exist in its replay; a NEW recording reads it (another id).
* A live reproduction of an original older than format 7 that adds ``corporate_actions:*`` items is "dataset
  equivalent" (``services.experiments.identity_only_addition``): the ledger did not exist / was not read then.

Corporate-action knowledge (format 8, block B3.6.5)
---------------------------------------------------
* A rules_v7 run whose decisions use events (trailing dividend criteria) reads each listing's knowledge rows
  (``MarketDataService.event_knowledge``); ``RecordingMarketData.event_knowledge`` records the frame consumed as
  ``corporate_action_knowledge:<listing_id>`` ONLY when it has rows (format 8; every other recording keeps format 7 / 6,
  same ids). Replay: format >= 8 serves the recorded frame (absent item = empty); formats <= 7 answer None (not read).
  The manifest's ``corporate_actions`` section lists them under ``knowledge`` (format 8 only, verified in ``verify()``).

Corporate-action reconciliation (format 9, B3.6.6 phase 1)
----------------------------------------------------------
* A run reads each Brazilian listing's reconciliation rows (Yahoo .SA events x COTAHIST ESPECI markers,
  ``MarketDataService.event_reconciliation``) for its WARNINGS only (values cited by ``br_unadjusted_event_in_window``,
  ``br_event_unconfirmed``, ``br_marker_without_yahoo_event``); ``RecordingMarketData.event_reconciliation`` records the
  frame as ``corporate_action_reconciliation:<listing_id>`` ONLY when it has rows (format 9; every other recording
  keeps format 8 / 7 / 6, same ids). Replay: format >= 9 serves the recorded frame (absent item = empty); formats <= 8
  answer None (not read: no reconciliation text in the warnings, exactly as the original). The manifest's
  ``corporate_actions`` section lists them under ``reconciliation`` (format 9 only, verified in ``verify()``).

Attribute ledger (format 10, rules_v10, B4 F0.3)
------------------------------------------------
* A rules_v10 run whose universe reads an imported attribute reads each candidate's versions
  (``MarketDataService.asset_attribute_versions``, ``data.attribute_pit``): ``RecordingMarketData`` records them as
  ``attribute_versions:<listing_id>`` ONLY when non-empty and, always when the ledger was read, the hashed reference
  ``attributes_pit:<content hash>`` (the attributes read, counts by availability status, the rows that are not point in time) -
  the warning ``attributes_not_pit`` is therefore in the snapshot itself. Every other recording keeps its format and id.
  Replay: the recorded frame (absent = empty), never the live ledger; formats <= 9 did not read it (DATA NOT AVAILABLE).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError, LMFError, NotFoundError, ValidationError
from lmf_quant.data.calendars import calendar_used, venue_info
from lmf_quant.data.identity import identity_hash
from lmf_quant.data.provenance import provider_timestamps
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars
from lmf_quant.data.service import MarketDataService, _utc
from lmf_quant.database import repositories as repo

SNAPSHOT_FORMAT = 6   # format written by a recording that read NO corporate-actions ledger rows (see LEDGER_FORMAT)
                      # 2: listing identity fields in asset references (format-1 snapshots replay with defaults)
                      # 3: mandatory listing context (provider timezone, calendar) and continuous-future methodology
                      # 4: identity / master-data lineage (identity:<listing_id>, resolution:*), manifest
                      #    sections ``identity`` and ``corporate_actions``, snapshot id verified on load
                      # 5: historical (point-in-time) symbol resolution keyed by period (asset:<SYM>@<s>..<e>,
                      #    resolution:symbol:<SYM>@<s>..<e>, failures recorded) and point-in-time asset_class
                      # 6: point-in-time availability rule / table of the run (hashed ref methodology:availability)
IDENTITY_FORMAT = 4   # first format that records listing identity and identifier resolutions
PERIOD_FORMAT = 5     # first format whose symbol resolutions are historical and keyed by their period
AVAILABILITY_FORMAT = 6   # first format that can record the availability rule of the run
# 7 (B3.6.3): the corporate-actions LEDGER of each listing whose ledger the run read and found non-empty
# (``corporate_actions:<listing_id>``, every version); written ONLY by such a recording - every other recording still
# writes format 6, so the ids and manifests of runs that read no ledger rows are unchanged
LEDGER_FORMAT = 7
LEDGER_PREFIX = "corporate_actions:"
# 8 (B3.6.5, rules_v7): the corporate-action KNOWLEDGE rows a run's decisions consumed (``corporate_action_knowledge:<listing>``,
# every version, data.event_knowledge.knowledge_frame); written ONLY by a recording that read non-empty knowledge
KNOWLEDGE_FORMAT = 8
KNOWLEDGE_PREFIX = "corporate_action_knowledge:"
# the instant whose knowledge state the run read - recorded whenever a run READ the layer, even when every frame it got
# was empty (a live reproduction then reads the same state, never a later one)
KNOWLEDGE_AS_OF_KEY = "knowledge:as_of"
# 9 (B3.6.6 phase 1): the Brazilian event RECONCILIATION rows a run's warnings read
# (``corporate_action_reconciliation:<listing>``, every version, data.br_event_reconciliation.reconciliation_frame);
# written ONLY by a recording that read non-empty reconciliation rows
RECONCILIATION_FORMAT = 9
RECONCILIATION_PREFIX = "corporate_action_reconciliation:"
# 10 (B4 F0.3, rules_v10): the attribute ledger a universe read (``attribute_versions:<listing>``, every version) and how it
# was classified (``attributes_pit:<content hash>``); written ONLY by a recording that read the ledger
ATTRIBUTE_FORMAT = 10
ATTRIBUTE_PREFIX = "attribute_versions:"
ATTRIBUTES_PIT_PREFIX = "attributes_pit:"
AVAILABILITY_KEY = "methodology:availability"
# versioned execution rules of the run (backtest.execution_rules): recorded only when not the legacy rules_v0, so a
# run of the legacy version records exactly what it recorded before engine 0.8.0
EXECUTION_RULES_KEY = "methodology:execution_rules"
NAME_CHARS = 24   # on-disk names use the first 96 bits of the hashes (Windows 260-char path limit);
                  # the full hashes are in the database / manifest and every file is verified against them


FULL_START, FULL_END = date(1800, 1, 1), date(2200, 12, 31)


def snapshot_dir(root: Path, snapshot_id: str) -> Path:
    return Path(root) / snapshot_id[:NAME_CHARS]


ASSET_FIELDS = ("id", "symbol", "name", "asset_class", "market", "currency", "exchange", "timezone", "provider_id",
                "provider_symbol", "listed_at", "delisted_at", "is_active",
                # listing identity (multi-asset B2); absent in snapshots written before it -> LISTING_DEFAULTS
                "security_id", "instrument_type", "listing_country", "settlement_currency", "price_scale", "calendar",
                "quote_unit")
# values that reproduce the pre-B2 behaviour exactly when an older snapshot is replayed
LISTING_DEFAULTS = {"security_id": None, "instrument_type": None, "listing_country": None,
                    "settlement_currency": None, "price_scale": 1.0, "calendar": None, "quote_unit": None}
SOURCE_FIELDS = ("id", "provider_id", "provider_symbol", "role", "price_basis", "alias")
FUTURE_FIELDS = ("underlying", "venue", "contract_code", "contract_month", "last_trade_date", "expiration",
                 "first_notice_date", "multiplier", "multiplier_unit", "settlement_type", "source")
TERMS_FIELDS = ("instrument_type", "category", "country", "isin", "issuer", "issue_date", "maturity_date",
                "face_value", "coupon_rate", "coupon_frequency", "indexer", "spread", "day_count", "quote_basis",
                "pricing_supported")
SERIES_FIELDS = ("id", "code", "provider_code", "source_id", "name", "unit", "frequency", "currency", "country",
                 "category", "publication_lag_days", "period_based")
DATE_FIELDS = {"listed_at", "delisted_at", "issue_date", "maturity_date", "contract_month", "last_trade_date",
               "expiration", "first_notice_date"}


class SnapshotError(LMFError):
    """A snapshot is missing, incomplete or does not match its recorded hashes."""


# --- hashing / (de)serialization -----------------------------------------------------------

def _jsonable(v: Any) -> Any:
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def _canonical(obj: Any) -> bytes:
    return json.dumps(_jsonable(obj), sort_keys=True, separators=(",", ":"), default=str).encode()


def frame_hash(df: pd.DataFrame | pd.Series) -> str:
    """Content hash of a frame: column names, dtypes, index (ns) and values."""
    if isinstance(df, pd.Series):
        df = df.to_frame("value")
    h = hashlib.sha256()
    h.update(_canonical([list(map(str, df.columns)), [str(t) for t in df.dtypes]]))
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        h.update(idx.as_unit("ns").asi8.tobytes())
    else:
        h.update(_canonical(list(idx)))
    if len(df):
        h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


def _fields(obj: Any, names: tuple[str, ...]) -> dict:
    return {n: getattr(obj, n, None) for n in names}


def _ns(d: dict | None, **extra) -> SimpleNamespace | None:
    if d is None:
        return None
    vals = {k: (date.fromisoformat(v) if k in DATE_FIELDS and isinstance(v, str) else v) for k, v in d.items()}
    return SimpleNamespace(**vals, **extra)


def _asset_ref(a) -> dict:
    return {**_fields(a, ASSET_FIELDS), "metadata": dict(getattr(a, "metadata_", None) or {}),
            "provider_code": a.provider.code if getattr(a, "provider", None) is not None else None}


def _source_ref(s) -> dict:
    return {**_fields(s, SOURCE_FIELDS), "provider_code": s.provider.code if s.provider is not None else None}


SESSION_DATE = "00:00 UTC of the session's local date (platform convention for daily bars)"


def listing_context(a, provider_code: str | None = None) -> dict:
    """How "a day" is defined for a listing's stored bars: listing timezone, the calendar its sessions are
    evaluated on, and the ORIGINAL timezone/convention of the provider's timestamps (block 13)."""
    code = provider_code if provider_code is not None else (a.provider.code if getattr(a, "provider", None) else None)
    venue = venue_info(getattr(a, "exchange", None))
    tz = getattr(a, "timezone", None) or (venue.timezone if venue else None)
    meta = getattr(a, "metadata_", None) or {}
    return {"listing_id": a.id, "symbol": a.symbol, "venue": getattr(a, "exchange", None), "listing_timezone": tz,
            "calendar": calendar_used(getattr(a, "calendar", None), getattr(a, "exchange", None)),
            "provider": code,
            "provider_timestamps": provider_timestamps(code, meta.get("csv_sources") if code in (None, "csv") else None,
                                                       tz),
            "session_date": SESSION_DATE}


def period_suffix(period: tuple[date, date] | None) -> str:
    """``@<start>..<end>`` of a historical resolution ('' for a current one): one symbol resolved over different
    windows in the same run (walk-forward folds, studies) gets one key per window, never one key with two
    values."""
    return f"@{period[0].isoformat()}..{period[1].isoformat()}" if period else ""


def asset_key(symbol: str, period: tuple[date, date] | None = None) -> str:
    """``asset:<SYMBOL>`` (current lookup; every key of formats <= 4) or ``asset:<SYMBOL>@<start>..<end>``."""
    return f"asset:{symbol.strip().upper()}{period_suffix(period)}"


def symbol_resolution_key(symbol: str, period: tuple[date, date] | None = None) -> str:
    """``resolution:symbol:<SYMBOL>[@<start>..<end>]`` - how ``resolve_asset`` resolved a symbol (the symbol may
    contain ':'; the period suffix is present for a historical resolution, format >= 5)."""
    return f"resolution:symbol:{symbol.strip().upper()}{period_suffix(period)}"


def resolution_key(id_type: str, value: str, as_of: date, mic: str | None = None, provider: str | None = None) -> str:
    """``resolution:id:<canonical JSON of [TYPE, VALUE, MIC, PROVIDER, AS_OF]>`` of an explicit identifier
    resolution (normalized like ``repositories.resolve_identifier``). Its own namespace, and JSON for the
    parts, so no value containing ':' can make two different requests share a key."""
    kind = id_type.strip().upper()
    v = value.strip() if kind == "PROVIDER_SYMBOL" else value.strip().upper()
    parts = [kind, v, mic.strip().upper() if mic else None, provider, as_of.isoformat()]
    return "resolution:id:" + json.dumps(parts, separators=(",", ":"), ensure_ascii=False)


RESOLUTION_ERRORS = {"NotFoundError": NotFoundError, "AmbiguousSymbolError": AmbiguousSymbolError,
                     "ValidationError": ValidationError, "DataUnavailableError": DataUnavailableError}


def continuous_key(symbol: str, spec: dict, start: date, end: date) -> str:
    h = hashlib.sha256(_canonical([spec, start, end])).hexdigest()[:12]
    return f"continuous:{symbol.upper()}:{h}"


def continuous_record(spec: dict, result, start: date, end: date) -> dict:
    """Methodology and outcome of a continuous future built in a run (what the snapshot must reproduce)."""
    method = result.method
    return {"methodology": spec, "window": [start, end], "contracts": method.get("contracts"),
            "bars_after_last_trade_excluded": method.get("bars_after_last_trade_excluded") or {},
            "rolls": [{k: r[k] for k in ("date", "from", "to", "from_close", "to_close", "gap", "ratio", "trigger")}
                      for r in result.rolls],
            "note": method.get("note")}


def _asset_from_ref(d: dict) -> SimpleNamespace:
    d = {**LISTING_DEFAULTS, **d}
    meta, code = d.pop("metadata"), d.pop("provider_code")
    return _ns(d, metadata_=meta, provider=SimpleNamespace(code=code) if code else None)


def _source_from_ref(d: dict) -> SimpleNamespace:
    d = dict(d)
    code = d.pop("provider_code")
    return _ns(d, provider=SimpleNamespace(code=code) if code else None)


def _embedded_events(bars_include_events: bool | None, price_basis: str | None) -> dict:
    """Where the dividend / split events of a bars frame come from: columns embedded in the provider's bars. The
    ENGINE reads only these (``dataset`` None); a corporate-actions dataset (``CorporateActionsCapability``: alpaca,
    sina, tencent via sina - B3.6) feeds the ledger, recorded apart (``corporate_actions:<listing>``, format 7) and read
    by runs for warnings only. (Before 2026-10-17 this said that no provider declares the capability: Alpaca, Sina and
    Tencent already did; the meta value written into existing snapshots is unchanged.)"""
    return {"origin": "embedded in the provider's bars (dividends / split_ratio columns)",
            "columns": ["dividends", "split_ratio"], "bars_include_events": bars_include_events,
            "price_basis": price_basis, "dataset": None}


def _checked_table(table: Any) -> dict:
    """An availability table (``availability.availability_table``): a dict with a known ``rule``."""
    from lmf_quant.data.availability import check_rule

    if not isinstance(table, dict) or "rule" not in table:
        raise SnapshotError("Availability table: expected a dict with a 'rule' (availability.availability_table).")
    try:
        check_rule(table["rule"])
    except ValueError as exc:
        raise SnapshotError(f"Availability table: {exc}") from exc
    return table


def manifest_availability_rule(manifest: dict) -> str:
    """Availability rule of a snapshot manifest: the recorded ``methodology:availability`` (checked against its hash,
    rule validated), else ``by_date_v0`` (formats <= 5, or a run that did not record it; decision D6)."""
    from lmf_quant.data.availability import BY_DATE_V0

    item = next((i for i in manifest.get("items") or [] if i.get("key") == AVAILABILITY_KEY), None)
    if item is None:
        return BY_DATE_V0
    if hashlib.sha256(_canonical(item.get("value"))).hexdigest() != item.get("hash"):
        raise SnapshotError(f"Snapshot {str(manifest.get('snapshot_id'))[:12]}: reference '{AVAILABILITY_KEY}' does "
                            "not match its hash.")
    return _checked_table(item["value"])["rule"]


def manifest_execution_rules(manifest: dict) -> str:
    """Execution-rules version of a snapshot manifest: the recorded ``methodology:execution_rules`` (hash checked),
    else ``rules_v0`` (every snapshot before engine 0.8.0, and runs under the legacy rules)."""
    from lmf_quant.backtest.execution_rules import record_version, version_of_record

    item = next((i for i in manifest.get("items") or [] if i.get("key") == EXECUTION_RULES_KEY), None)
    if item is None:
        return version_of_record(None)
    if hashlib.sha256(_canonical(item.get("value"))).hexdigest() != item.get("hash"):
        raise SnapshotError(f"Snapshot {str(manifest.get('snapshot_id'))[:12]}: reference '{EXECUTION_RULES_KEY}' "
                            "does not match its hash.")
    try:
        return record_version(item["value"])      # B4.2c / V12: version_of_record + the rules_v11 and rules_v12 components
    except ValueError as exc:
        raise SnapshotError(f"Execution rules: {exc}") from exc


def backfill_key(asset_id: int) -> str:
    """Reference key of a listing's backfill source + prepared verdict (rules_v2)."""
    return f"backfill:{asset_id}"


def execution_rules_of(data) -> str | None:
    """Execution-rules version a data service imposes: the recorded one (recording / snapshot replay); None for a
    plain live service (and a recording with nothing recorded yet) - the caller decides."""
    fn = getattr(data, "execution_rules", None)
    return fn() if callable(fn) else None


def availability_rule_of(data) -> str | None:
    """Availability rule a data service imposes: the recorded one (recording / snapshot replay); None for a plain live
    ``MarketDataService`` (and a recording with nothing recorded yet) - the caller decides (new run: instant_v1;
    rerun: the original's rule, D6)."""
    fn = getattr(data, "availability_rule", None)
    return fn() if callable(fn) else None


# --- recording -------------------------------------------------------------------------------

@dataclass
class Recording:
    """Everything a run read: frames (full stored history per key) and reference data. ``loaders``: per frame key,
    a full re-read of its stored rows (``refresh_frames``, run by ``write_snapshot``)."""

    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    refs: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, dict] = field(default_factory=dict)
    today: date | None = None
    loaders: dict[str, Callable[[], pd.DataFrame]] = field(default_factory=dict, repr=False, compare=False)


# bookkeeping columns of a stored frame: not a change of the data when rewritten (the same value re-ingested)
_BOOKKEEPING = frozenset({"retrieved_at"})


def _changed_rows(old: pd.DataFrame, new: pd.DataFrame) -> int:
    """Rows of ``old`` (an earlier read of a key) whose data differ in or are missing from ``new`` (the stored
    history at writing). Rows ADDED in ``new`` are not changes. Compared on the shared, non-bookkeeping columns."""
    if len(old) == 0:
        return 0
    cols = [c for c in old.columns if c in new.columns and c not in _BOOKKEEPING]
    if (not isinstance(old.index, pd.DatetimeIndex) or not isinstance(new.index, pd.DatetimeIndex)
            or old.index.has_duplicates or new.index.has_duplicates):
        a, b = old[cols].reset_index(drop=True), new[cols].reset_index(drop=True)
        return 0 if len(a) == len(b) and a.equals(b) else len(old)
    common = old.index.intersection(new.index)
    a, b = old.loc[common, cols], new.loc[common, cols]
    same = ((a == b) | (a.isna() & b.isna())).all(axis=1)
    return int(len(old) - len(common) + (~same).sum())


def refresh_frames(rec: Recording) -> None:
    """Re-read every frame key that has a loader, so the recording holds the COMPLETE stored history at this
    moment (module notes): data ingested after the first read of a key (later folds of a walk-forward) are
    included. A key whose earlier rows changed is flagged in its item (``rows_changed_during_recording``).
    Idempotent; a recording without loaders (built by hand) is left as is."""
    for key in sorted(rec.loaders):
        fresh = rec.loaders[key]()
        old = rec.frames.get(key)
        if old is not None:
            changed = _changed_rows(old, fresh)
            if changed:
                prev = rec.meta.get(key, {}).get("rows_changed_during_recording", 0)
                rec.meta[key] = {**rec.meta.get(key, {}), "rows_changed_during_recording": prev + changed}
        rec.frames[key] = fresh


class RecordingMarketData(MarketDataService):
    """Live data service that records every stored read (see module docs)."""

    def __init__(self, session, registry=None, today: date | None = None):
        super().__init__(session, registry, today)
        self.recording = Recording(today=self.today)

    def _ref(self, key: str, value: Any, **meta) -> None:
        v = _jsonable(value)
        if key in self.recording.refs and self.recording.refs[key] != v:
            # one key, one content per run: a second, different value would silently replace the first
            raise SnapshotError(f"Recording: reference '{key}' recorded twice with different values in one run.")
        self.recording.refs[key] = v
        self.recording.meta.setdefault(key, meta)

    def _frame(self, key: str, loader, first: pd.DataFrame | None = None, **meta) -> None:
        """Record the full stored history of ``key`` at its first read (``first`` when the caller already holds
        it, else ``loader()``) and keep ``loader`` - a full re-read - for ``write_snapshot``, which re-reads every
        key so that data ingested later in the run are recorded too (module notes)."""
        self.recording.loaders[key] = loader
        if key not in self.recording.frames:
            self.recording.frames[key] = loader() if first is None else first
            self.recording.meta[key] = meta

    def resolve_asset_explained(self, symbol: str, as_of: date | None = None, *,
                                period: tuple[date, date] | None = None):
        # resolve_symbol_explained: same result and exceptions as resolve_symbol (MarketDataService.resolve_asset)
        per = repo.resolution_period(as_of, period)
        sym = symbol.strip().upper()
        meta = {"kind": "identifier_resolution", "input": sym, "as_of_rule": "today (current lookup)"}
        if per is not None:
            meta.update(as_of_rule="explicit period (historical)", period=[per[0].isoformat(), per[1].isoformat()])
        try:
            asset, pinned, how = repo.resolve_symbol_explained(self.session, symbol, period=per)
        except (DataUnavailableError, ValidationError) as exc:   # historical failure (Ambiguous incl.): recorded,
            how = getattr(exc, "resolution", None)               # the replay raises the same type and message
            if how is not None:
                how = {**how, "error": type(exc).__name__, "message": str(exc)}
                how.pop("as_of", None)
                self._ref(symbol_resolution_key(symbol, per), how, **meta)
            raise
        self._ref(asset_key(symbol, per), {"asset": _asset_ref(asset) if asset else None,
                                           "pinned": _source_ref(pinned) if pinned else None},
                  kind="asset", symbol=sym, **({"period": meta["period"]} if per else {}))
        as_of_used = how.pop("as_of")     # the date of a current lookup (today): in the item, outside its hash
        self._ref(symbol_resolution_key(symbol, per), how, **meta,
                  as_of=as_of_used.isoformat() if as_of_used else None)
        if asset is not None:
            self._record_identity(asset.id)
        return asset, pinned, dict(self.recording.refs[symbol_resolution_key(symbol, per)])

    def _record_identity(self, listing_id: int) -> dict:
        """identity:<listing_id>, built once per listing per run (never per bar)."""
        key = f"identity:{listing_id}"
        if key not in self.recording.refs:
            ident = MarketDataService.listing_identity(self, SimpleNamespace(id=listing_id))
            as_of = ident.pop("as_of")   # the date the master data was read: kept in the item, outside its hash
            self._ref(key, ident, kind="listing_identity", listing_id=listing_id, symbol=ident["listing"]["symbol"],
                      as_of=as_of)
        return {**self.recording.refs[key], "as_of": self.recording.meta[key]["as_of"]}

    def listing_identity(self, asset) -> dict:
        return self._record_identity(asset.id)

    def resolve_identifier(self, id_type: str, value: str, as_of: date, mic: str | None = None,
                           provider: str | None = None, require_listing: bool = False) -> dict:
        key = resolution_key(id_type, value, as_of, mic, provider)
        meta = {"kind": "identifier_resolution", "input": key[len("resolution:id:"):], "as_of": as_of.isoformat(),
                "as_of_rule": "explicit"}
        try:
            res = repo.resolve_identifier(self.session, id_type, value, as_of, mic=mic, provider=provider)
        except (NotFoundError, ValidationError) as exc:   # incl. Ambiguous: recorded, the replay raises the same
            self._ref(key, {"error": type(exc).__name__, "message": str(exc)}, **meta)
            raise
        self._ref(key, res, **meta)
        if res["listing_id"] is not None:
            self._record_identity(res["listing_id"])
        out = dict(self.recording.refs[key])
        return repo.check_listing_required(out) if require_listing else out

    def fixed_income_terms(self, asset):
        terms = super().fixed_income_terms(asset)
        self._ref(f"terms:{asset.id}", {**_fields(terms, TERMS_FIELDS), "metadata": dict(terms.metadata_ or {})}
                  if terms else None, kind="fixed_income_terms", asset_id=asset.id, symbol=asset.symbol)
        return terms

    def future_terms(self, asset):
        terms = super().future_terms(asset)
        self._ref(f"future_terms:{asset.id}", _fields(terms, FUTURE_FIELDS) if terms else None,
                  kind="future_terms", asset_id=asset.id, symbol=asset.symbol)
        return terms

    def future_chain(self, underlying: str, venue: str) -> list:
        rows = super().future_chain(underlying, venue)
        self._ref(f"future_chain:{underlying.upper()}:{venue.upper()}",
                  [{"asset": _asset_ref(a), "terms": _fields(t, FUTURE_FIELDS)} for a, t in rows],
                  kind="future_chain", underlying=underlying.upper(), venue=venue.upper())
        for a, _ in rows:                  # every contract read gets its identity (cached: once per run)
            self._record_identity(a.id)
        return rows

    def find_series(self, code: str):
        row = super().find_series(code)
        self._ref(f"series:{code.upper()}", {**_fields(row, SERIES_FIELDS), "metadata": dict(row.metadata_ or {})}
                  if row else None, kind="series_metadata", code=code.upper())
        return row

    def _asset_sources(self, asset):
        rows = super()._asset_sources(asset)
        self._ref(f"sources:{asset.id}", [_source_ref(r) for r in rows], kind="asset_sources", asset_id=asset.id,
                  symbol=asset.symbol)
        return rows

    def record_fundamentals(self, config_hash: str, values: list[dict]) -> None:
        self._ref(f"fundamentals_used:{config_hash[:16]}", values, kind="fundamentals_used", queries=len(values))

    def record_continuous(self, symbol: str, spec: dict, result, start: date, end: date) -> None:
        self._ref(continuous_key(symbol, spec, start, end), continuous_record(spec, result, start, end),
                  kind="continuous_future_methodology", symbol=symbol.upper())

    def record_availability(self, table: dict) -> None:
        """The EFFECTIVE availability table of the run (``availability.availability_table``) as the hashed
        reference ``methodology:availability``. One rule per recording: a table under another rule is a
        SnapshotError. Several runs on one recording (the cells of a study, the folds of a walk-forward, the results
        of parallel children forwarded by the parent) record the UNION of their tables: an entry (FX leg or series)
        already recorded must be identical (a different value is a SnapshotError, never a silent replacement); a
        new entry is added."""
        table = _jsonable(_checked_table(table))
        cur = self.recording.refs.get(AVAILABILITY_KEY)
        if cur is None:
            self._ref(AVAILABILITY_KEY, table, kind="availability_rule", rule=table["rule"])
            return
        if set(table) - {"rule", "fx", "series"} or table["rule"] != cur["rule"]:
            raise SnapshotError(f"Recording: reference '{AVAILABILITY_KEY}' recorded twice with different values in "
                                f"one run (rule {cur['rule']} vs {table['rule']}).")
        merged = {"rule": cur["rule"], "fx": dict(cur.get("fx") or {}), "series": dict(cur.get("series") or {})}
        for section in ("fx", "series"):
            for code, entry in (table.get(section) or {}).items():
                if code in merged[section] and merged[section][code] != entry:
                    raise SnapshotError(f"Recording: reference '{AVAILABILITY_KEY}' recorded twice with different "
                                        f"values in one run ({section} {code}).")
                merged[section][code] = entry
            merged[section] = dict(sorted(merged[section].items()))
        self.recording.refs[AVAILABILITY_KEY] = merged

    def availability_rule(self) -> str | None:
        """The rule recorded in this run; None while none was recorded (the caller decides)."""
        v = self.recording.refs.get(AVAILABILITY_KEY)
        return v["rule"] if v is not None else None

    def preset_execution_rules(self, version: str) -> None:
        """A live REPRODUCTION runs under the original's execution rules: fixed before its first run (recorded as
        an item unless legacy, like a run would)."""
        self.record_execution_rules(version)

    def record_execution_rules(self, version: str) -> None:
        """The run's execution-rules version (``backtest.execution_rules``). One version per recording (a second,
        different one is a SnapshotError). ``rules_v0`` is not written as an item (a legacy run records what it
        recorded before engine 0.8.0); any other version is the hashed item ``methodology:execution_rules``."""
        from lmf_quant.backtest.execution_rules import record

        cur = getattr(self, "_execution_rules", None)
        if cur is not None and cur != version:
            raise SnapshotError(f"Recording: execution rules recorded twice with different versions in one run "
                                f"({cur} vs {version}).")
        self._execution_rules = version
        rec = record(version)
        if version != "rules_v0":
            self._ref(EXECUTION_RULES_KEY, rec, kind="execution_rules", version=version)

    def backfill_verdict(self, asset):
        """The listing's backfill source and prepared verdict (rules_v2), recorded whatever it says (SPLICE, REFUSED,
        UNAVAILABLE, none) so that the replay applies - or reports - exactly the same."""
        rec = super().backfill_verdict(asset)
        if rec is not None:
            self._ref(backfill_key(asset.id), rec, kind="history_backfill", asset_id=asset.id, symbol=asset.symbol)
        return rec

    def execution_rules(self) -> str | None:
        """The version recorded in this run; None while none was recorded (the caller decides)."""
        return getattr(self, "_execution_rules", None)

    def availability_table(self) -> dict | None:
        """A copy of the table recorded in this run; None while none was recorded."""
        v = self.recording.refs.get(AVAILABILITY_KEY)
        return json.loads(json.dumps(v)) if v is not None else None

    def _bars_include_events(self, code: str | None) -> bool | None:
        """``MarketDataCapability.bars_include_events`` of a registered provider (declared capability, no
        network); None when the provider is not in the registry (csv, model, test providers)."""
        p = next((p for p in self.registry.all() if p.code == code), None) if code else None
        md = p.capabilities.market_data if p is not None else None
        return md.bars_include_events if md is not None else None

    def _stored_bars(self, asset, frequency: str, start: date, end: date) -> pd.DataFrame:
        self._ref(f"listing_context:{asset.id}", listing_context(asset), kind="listing_context", asset_id=asset.id,
                  symbol=asset.symbol)
        code = asset.provider.code if asset.provider else None
        basis = (asset.metadata_ or {}).get("price_basis")
        self._frame(f"bars:{asset.id}:{frequency}",
                    lambda: MarketDataService._stored_bars(self, asset, frequency, FULL_START, FULL_END),
                    kind="bars", asset_id=asset.id, symbol=asset.symbol, frequency=frequency,
                    provider=code, provider_symbol=asset.provider_symbol, price_basis=basis,
                    currency=asset.currency,
                    corporate_actions=_embedded_events(self._bars_include_events(code), basis),
                    # a CSV-backed listing: the exact files (SHA-256) its stored bars came from
                    source_files=[{k: f.get(k) for k in ("sha256", "filename", "source", "schema_version")}
                                  for f in (asset.metadata_ or {}).get("csv_sources", [])] or None)
        return super()._stored_bars(asset, frequency, start, end)

    def _stored_source_bars(self, asset, provider_id: int, frequency: str, start: date, end: date) -> pd.DataFrame:
        self._ref(f"source_context:{asset.id}:{provider_id}",
                  listing_context(asset, provider_code=self._provider_code(provider_id)),
                  kind="listing_context", asset_id=asset.id, symbol=asset.symbol, provider_id=provider_id)
        self._frame(f"source_bars:{asset.id}:{provider_id}:{frequency}",
                    lambda: MarketDataService._stored_source_bars(self, asset, provider_id, frequency,
                                                                  FULL_START, FULL_END),
                    kind="source_bars", asset_id=asset.id, symbol=asset.symbol, provider_id=provider_id,
                    provider=self._provider_code(provider_id), frequency=frequency, price_basis="as delivered",
                    corporate_actions=_embedded_events(self._bars_include_events(self._provider_code(provider_id)),
                                                       "as delivered"))
        return super()._stored_source_bars(asset, provider_id, frequency, start, end)

    def _provider_code(self, provider_id: int) -> str | None:
        from lmf_quant.database.models import DataProvider

        row = self.session.get(DataProvider, provider_id)
        return row.code if row else None

    def _split_events(self, asset, frequency: str) -> pd.Series:
        s = super()._split_events(asset, frequency)
        self._frame(f"splits:{asset.id}:{frequency}",
                    lambda: MarketDataService._split_events(self, asset, frequency).to_frame("ratio"),
                    first=s.to_frame("ratio"), kind="split_events",
                    asset_id=asset.id, symbol=asset.symbol, frequency=frequency,
                    corporate_actions={"origin": "rows with split_ratio != 1 in the stored primary bars (price_bars)",
                                       "dataset": None})
        return s

    def _stored_series(self, row, start: date, end: date) -> pd.DataFrame:
        self._frame(f"obs:{row.code}", lambda: MarketDataService._stored_series(self, row, FULL_START, FULL_END),
                    kind="series", code=row.code, provider=row.provider_code, source_id=row.source_id,
                    unit=row.unit, frequency=row.frequency, currency=row.currency)
        return super()._stored_series(row, start, end)

    def company_of(self, asset):
        c = super().company_of(asset)
        self._ref(f"company:{asset.id}", c, kind="company", asset_id=asset.id, symbol=asset.symbol)
        return c

    def company_facts(self, company_id: int) -> pd.DataFrame:
        from lmf_quant.fundamentals.pit import to_storage

        df = super().company_facts(company_id)
        self._frame(f"facts:{company_id}", lambda: to_storage(MarketDataService.company_facts(self, company_id)),
                    first=to_storage(df), kind="fundamental_facts", company_id=company_id,
                    point_in_time="availability_date",
                    rows_by_regulator={k: int(v) for k, v in df["regulator"].value_counts().items()})
        return df

    def asset_attributes(self, asset) -> pd.DataFrame:
        df = super().asset_attributes(asset)
        self._frame(f"attributes:{asset.id}", lambda: MarketDataService.asset_attributes(self, asset), first=df,
                    kind="asset_attributes", asset_id=asset.id,
                    symbol=asset.symbol, point_in_time="valid_from")
        return df

    def asset_attribute_versions(self, asset, as_of=None) -> pd.DataFrame:
        """rules_v10: the versions read, recorded as ``attribute_versions:<listing_id>`` ONLY when non-empty (format 10).
        Re-read at writing (``refresh_frames``) with the same ``as_of``."""
        df = super().asset_attribute_versions(asset, as_of)
        if len(df):
            lid = asset.id
            self._frame(f"{ATTRIBUTE_PREFIX}{lid}", lambda: MarketDataService.asset_attribute_versions(
                self, SimpleNamespace(id=lid), as_of), first=df, kind="asset_attribute_versions", asset_id=lid,
                        symbol=asset.symbol, as_of=None if as_of is None else pd.Timestamp(as_of).isoformat(),
                        point_in_time="available_at (knowledge); imported_at (system); valid_from / valid_to (valid)")
        return df

    def record_attributes_pit(self, record: dict) -> None:
        """How the attributes a run read were classified (warning ``attributes_not_pit`` included): a hashed reference keyed
        by its content (the config hash carries the run's name; the cells of a study classify over their own windows, so
        a recording holds one item per distinct classification), derived from the frames."""
        key = hashlib.sha256(_canonical(_jsonable(record))).hexdigest()[:16]
        self._ref(f"{ATTRIBUTES_PIT_PREFIX}{key}", record, kind="attributes_pit",
                  point_in_time=bool(record.get("point_in_time")))

    def record_liquidity_eligibility(self, record: dict) -> None:
        """B4.2c (audit M3, runs with ``liquidity`` only): the registry facts the participation cap's eligibility read ({symbol:
        "asset_class|listing-or-future|reason"}), a hashed reference keyed by its content (the cells of a study may hold other
        assets). The same values are a frame of the run's ``dataset_hash``."""
        key = hashlib.sha256(_canonical(_jsonable(record))).hexdigest()[:16]
        self._ref(f"liquidity_eligibility:{key}", record, kind="liquidity_eligibility", assets=len(record))

    def membership_rows(self, set_code: str) -> pd.DataFrame:
        df = super().membership_rows(set_code)
        self._frame(f"membership:{set_code.upper()}", lambda: MarketDataService.membership_rows(self, set_code),
                    first=df, kind="universe_membership",
                    set_code=set_code.upper())
        return df

    def _native_frequency(self, provider_code: str | None, frequency: Frequency) -> Frequency:
        out = super()._native_frequency(provider_code, frequency)
        self._ref(f"native:{provider_code}:{frequency.value}", out.value, kind="native_frequency",
                  provider=provider_code, requested=frequency.value)
        return out

    def corporate_actions(self, asset):
        """B3.6.3: the listing's whole ledger (every version), recorded as ``corporate_actions:<listing_id>`` ONLY when
        it has rows (format 7): a run reading an empty ledger records nothing, so its snapshot stays format 6 with the
        same id. The loader re-reads it at writing (``refresh_frames``), like the frames."""
        df = super().corporate_actions(asset)
        if df is not None and len(df):
            lid = asset.id
            self._frame(f"{LEDGER_PREFIX}{lid}", lambda: MarketDataService.corporate_actions(self, SimpleNamespace(
                id=lid)), first=df, kind="corporate_actions", asset_id=lid, symbol=asset.symbol,
                        point_in_time="first_seen_at / superseded_at (ingestion); ex_date (economic)")
        return df

    def preset_knowledge_as_of(self, as_of) -> None:
        """A live REPRODUCTION reads the event-knowledge layer as it stood at the instant the ORIGINAL recorded."""
        self.knowledge_as_of = as_of

    def record_knowledge_as_of(self, as_of) -> None:
        """The instant whose knowledge state the run read (ref ``knowledge:as_of``; one per recording)."""
        v = pd.Timestamp(as_of).isoformat()
        cur = self.recording.refs.get(KNOWLEDGE_AS_OF_KEY)
        if cur is not None and cur != v:
            raise SnapshotError(f"one recording read two knowledge states ({cur} and {v}): not one dataset")
        self._ref(KNOWLEDGE_AS_OF_KEY, v, kind="knowledge_as_of")
        # the next runner on this recording (a study's next fold) reads the same state, never a second "now"
        self.knowledge_as_of = v

    def event_knowledge(self, asset, as_of=None):
        """B3.6.5: the knowledge frame the run consumed, recorded as ``corporate_action_knowledge:<listing_id>`` ONLY when
        it has rows (format 8). Re-read at writing (``refresh_frames``) with the same ``as_of``."""
        df = super().event_knowledge(asset, as_of)
        if df is not None and len(df):
            lid = asset.id
            self._frame(f"{KNOWLEDGE_PREFIX}{lid}", lambda: MarketDataService.event_knowledge(
                self, SimpleNamespace(id=lid), as_of), first=df, kind="corporate_action_knowledge", asset_id=lid,
                        symbol=asset.symbol, as_of=None if as_of is None else pd.Timestamp(as_of).isoformat(),
                        point_in_time="usable_from / usable_at (knowledge); first_seen_at / superseded_at (ingestion)")
        return df

    def event_reconciliation(self, asset):
        """B3.6.6 phase 1: the reconciliation frame the run's warnings read, recorded as
        ``corporate_action_reconciliation:<listing_id>`` ONLY when it has rows (format 9). Re-read at writing
        (``refresh_frames``), like the ledger."""
        df = super().event_reconciliation(asset)
        if df is not None and len(df):
            lid = asset.id
            self._frame(f"{RECONCILIATION_PREFIX}{lid}", lambda: MarketDataService.event_reconciliation(
                self, SimpleNamespace(id=lid)), first=df, kind="corporate_action_reconciliation", asset_id=lid,
                        symbol=asset.symbol, point_in_time="first_seen_at / superseded_at (ingestion); ex_date")
        return df


# --- writing -----------------------------------------------------------------------------------

def _period(df: pd.DataFrame) -> tuple[str | None, str | None]:
    if len(df) and isinstance(df.index, pd.DatetimeIndex):
        return df.index[0].date().isoformat(), df.index[-1].date().isoformat()
    return None, None


def library_versions() -> dict:
    import exchange_calendars
    import pyarrow

    from lmf_quant.core.version import APP_VERSION, ENGINE_VERSION

    return {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__,
            "exchange_calendars": exchange_calendars.__version__, "app": APP_VERSION, "engine": ENGINE_VERSION}


def methodology_section(refs: dict) -> dict:
    """Summary of the methodology recorded in a snapshot: per listing its calendar and the provider's original
    timezone; per continuous future its roll rule, adjustment and rolls; (format 6) the availability table of the
    run - ``availability`` is present ONLY when ``methodology:availability`` was recorded, so the sections of older
    snapshots recompute unchanged."""
    out = {"session_date": SESSION_DATE,
           "listings": [refs[k] for k in sorted(refs) if k.startswith(("listing_context:", "source_context:"))],
           "continuous_futures": [{"key": k, **refs[k]} for k in sorted(refs) if k.startswith("continuous:")],
           "fundamentals_used": [{"key": k, "values": refs[k]} for k in sorted(refs)
                                 if k.startswith("fundamentals_used:")]}
    if AVAILABILITY_KEY in refs:
        out["availability"] = refs[AVAILABILITY_KEY]
    if EXECUTION_RULES_KEY in refs:      # engine 0.8.0: present only when recorded (older sections unchanged)
        out["execution_rules"] = refs[EXECUTION_RULES_KEY]
    return out


def _check_complete(rec: Recording) -> None:
    """Format 3: every stored-bars frame has its listing context (timezone, calendar) recorded.
    Format 4: every resolved listing has its resolution and identity recorded; every futures contract read
    through a chain has its identity (contracts are not resolved by symbol: no resolution item).
    Format 5: the same, per period (``asset:<SYM>@<s>..<e>`` needs ``resolution:symbol:<SYM>@<s>..<e>``)."""
    for key, value in rec.refs.items():
        if key.startswith("asset:") and value.get("asset"):
            lid = value["asset"]["id"]
            if symbol_resolution_key(key[6:]) not in rec.refs or f"identity:{lid}" not in rec.refs:
                raise SnapshotError(f"Snapshot incomplete: '{key}' has no identifier resolution / listing identity.")
        if key.startswith("future_chain:"):
            missing = [r["asset"]["id"] for r in value if f"identity:{r['asset']['id']}" not in rec.refs]
            if missing:
                raise SnapshotError(f"Snapshot incomplete: '{key}' has contracts without listing identity: {missing}.")
    for key, meta in rec.meta.items():
        if meta.get("kind") == "bars" and f"listing_context:{meta['asset_id']}" not in rec.refs:
            raise SnapshotError(f"Snapshot incomplete: '{key}' has no listing context (timezone/calendar).")
        if (meta.get("kind") == "source_bars"
                and f"source_context:{meta['asset_id']}:{meta['provider_id']}" not in rec.refs):
            raise SnapshotError(f"Snapshot incomplete: '{key}' has no source context (timezone/calendar).")


def identity_section(rec: Recording) -> dict:
    """Format 4 summary of the identity / master-data lineage. ``identity_hash`` covers the identity:* and
    resolution:* references (also part of the snapshot id); ``as_of`` is the date they were read
    (informational: outside the hash and not verified on load)."""
    return {**_identity_summary(rec.refs), "as_of": rec.today.isoformat() if rec.today else None}


def _identity_summary(refs: dict) -> dict:
    keys = sorted(refs)
    return {"identity_hash": identity_hash(refs),
            "listings": [k for k in keys if k.startswith("identity:")],
            "resolutions": [k for k in keys if k.startswith("resolution:")]}


def _same(a: Any, b: Any) -> bool:
    """Equality after the JSON round trip the manifest goes through."""
    return json.loads(json.dumps(a, default=str)) == json.loads(json.dumps(b, default=str))


def _event_counts(df: pd.DataFrame, kind: str) -> tuple[int, int]:
    if kind == "split_events":
        return 0, len(df)
    div = int((df["dividends"].fillna(0.0) != 0.0).sum()) if "dividends" in df.columns else 0
    spl = int((df["split_ratio"].fillna(1.0) != 1.0).sum()) if "split_ratio" in df.columns else 0
    return div, spl


EVENT_KINDS = ("bars", "source_bars", "split_events")


def corporate_actions_section(rec: Recording) -> dict | None:
    """Only when the run read dividend or split events (None otherwise, never filled artificially). The events the
    ENGINE used are columns embedded in the providers' bars (``dataset`` None). Format 7 adds the corporate-actions
    LEDGER the run read (``dataset`` = "corporate_actions", ``ledger``: per listing, rows / current versions by
    provider, origin, type and knowledge basis) - read for warnings only."""
    return _corporate_actions(rec.frames, rec.meta)


def _ledger_summary(key: str, df: pd.DataFrame) -> dict:
    cur = df[df["superseded_at"].isna()]

    def counts(col: str) -> dict:
        return {str(k): int(v) for k, v in sorted(cur[col].value_counts().items())}
    return {"key": key, "rows": len(df), "current": len(cur), "closed": int(len(df) - len(cur)),
            "by_provider": counts("provider"), "by_origin": counts("origin"), "by_type": counts("action_type"),
            "by_knowledge_basis": counts("knowledge_basis"),
            "unsupported": int(cur["unsupported_reason"].notna().sum())}


def _corporate_actions(frames: dict, metas: dict) -> dict | None:
    used = []
    for key in sorted(frames):
        meta = metas.get(key, {})
        if meta.get("kind") not in EVENT_KINDS:
            continue
        div, spl = _event_counts(frames[key], meta["kind"])
        if div or spl:
            used.append({"key": key, "kind": meta["kind"], "dividend_events": div, "split_events": spl,
                         "origin": (meta.get("corporate_actions") or {}).get("origin")})
    ledger = [_ledger_summary(k, frames[k]) for k in sorted(frames)
              if (metas.get(k) or {}).get("kind") == "corporate_actions"]
    knowledge = [_knowledge_summary(k, frames[k]) for k in sorted(frames)
                 if (metas.get(k) or {}).get("kind") == "corporate_action_knowledge"]
    reconciliation = [_reconciliation_summary(k, frames[k]) for k in sorted(frames)
                      if (metas.get(k) or {}).get("kind") == "corporate_action_reconciliation"]
    if not used and not ledger and not knowledge and not reconciliation:
        return None
    out = {"dataset": None, "items": used,
           "note": "dividends and splits as embedded in the providers' bars (adjusted prices are not a "
                   "corporate-actions dataset)"}
    if ledger:          # format 7 only: older sections recompute unchanged
        out.update(dataset="corporate_actions", ledger=ledger,
                   ledger_note="the corporate-actions ledger the run read (every version); used for run warnings "
                               "only - the engine uses the events embedded in the bars")
    if knowledge:       # format 8 only
        out.update(knowledge=knowledge,
                   knowledge_note="the corporate-action knowledge rows (every version) the run's decisions consumed "
                                  "(rules_v7: an event is never counted before its usable_from)")
    if reconciliation:  # format 9 only
        out.update(reconciliation=reconciliation,
                   reconciliation_note="the Brazilian event reconciliation rows (Yahoo .SA x COTAHIST ESPECI markers, "
                                       "every version) the run's warnings read; never an input of the engine")
    return out


def _reconciliation_summary(key: str, df: pd.DataFrame) -> dict:
    cur = df[df["superseded_at"].isna()]
    return {"key": key, "rows": len(df), "current": len(cur),
            "by_class": {str(k): int(v) for k, v in sorted(cur["reconciliation_class"].value_counts().items())},
            "by_rule_version": {str(k): int(v) for k, v in sorted(cur["rule_version"].value_counts().items())}}


def _knowledge_summary(key: str, df: pd.DataFrame) -> dict:
    cur = df[df["superseded_at"].isna()]
    return {"key": key, "rows": len(df), "current": len(cur),
            "by_basis": {str(k): int(v) for k, v in sorted(cur["knowledge_basis"].value_counts().items())},
            "by_rule_version": {str(k): int(v) for k, v in sorted(cur["rule_version"].value_counts().items())}}


def snapshot_format_of(rec: Recording) -> int:
    """Format a recording is written in: ``KNOWLEDGE_FORMAT`` when it holds a knowledge item, ``LEDGER_FORMAT`` when it
    holds a ledger item, else ``SNAPSHOT_FORMAT``; ``ATTRIBUTE_FORMAT`` when the run read the attribute ledger."""
    if any(k.startswith(ATTRIBUTES_PIT_PREFIX) for k in rec.refs):
        return ATTRIBUTE_FORMAT
    if any(k.startswith(RECONCILIATION_PREFIX) for k in rec.frames):
        return RECONCILIATION_FORMAT
    if any(k.startswith(KNOWLEDGE_PREFIX) for k in rec.frames) or KNOWLEDGE_AS_OF_KEY in rec.refs:
        return KNOWLEDGE_FORMAT
    return LEDGER_FORMAT if any(k.startswith(LEDGER_PREFIX) for k in rec.frames) else SNAPSHOT_FORMAT


def build_manifest(rec: Recording, lineage: dict[str, list] | None = None) -> tuple[str, dict]:
    """Manifest and content id of a recording (nothing written)."""
    _check_complete(rec)
    items = []
    for key in sorted(rec.frames):
        df = rec.frames[key]
        first, last = _period(df)
        items.append({"key": key, "type": "frame", "hash": frame_hash(df), "rows": len(df), "first": first,
                      "last": last, "columns": list(map(str, df.columns)), **rec.meta.get(key, {}),
                      "lineage": (lineage or {}).get(key, [])})
    for key in sorted(rec.refs):
        items.append({"key": key, "type": "ref", "hash": hashlib.sha256(_canonical(rec.refs[key])).hexdigest(),
                      "value": rec.refs[key], **rec.meta.get(key, {})})
    snapshot_id = _content_id(items)
    manifest = {"format": snapshot_format_of(rec), "snapshot_id": snapshot_id,
                "created_at": datetime.now(UTC).isoformat(),
                "recorded_today": rec.today.isoformat() if rec.today else None, "versions": library_versions(),
                "methodology": methodology_section(rec.refs), "identity": identity_section(rec), "items": items}
    ca = corporate_actions_section(rec)
    if ca is not None:
        manifest["corporate_actions"] = ca
    return snapshot_id, manifest


def _content_id(items: list[dict]) -> str:
    return hashlib.sha256(_canonical([(i["key"], i["hash"]) for i in items])).hexdigest()


def write_snapshot(rec: Recording, root: Path, lineage: dict[str, list] | None = None) -> tuple[str, dict, int]:
    """Write (or reuse) the snapshot of a recording. Returns (id, manifest, bytes on disk). Every frame key is
    re-read first (``refresh_frames``): the snapshot holds the complete stored history at this moment."""
    refresh_frames(rec)
    snapshot_id, manifest = build_manifest(rec, lineage)
    final = snapshot_dir(root, snapshot_id)
    if (final / "manifest.json").exists():
        existing = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
        return snapshot_id, existing, _size(final)
    tmp = Path(root) / f".tmp-{uuid.uuid4().hex[:12]}"
    tmp.mkdir(parents=True)
    try:
        for item in manifest["items"]:
            if item["type"] == "frame":
                path = tmp / f"{item['hash'][:NAME_CHARS]}.parquet"
                if not path.exists():
                    rec.frames[item["key"]].to_parquet(path)
                item["file"] = path.name
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
        try:
            os.replace(tmp, final)
        except OSError:                      # written concurrently by another process: keep theirs
            shutil.rmtree(tmp, ignore_errors=True)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return snapshot_id, manifest, _size(final)


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.glob("*") if p.is_file())


# --- replay ------------------------------------------------------------------------------------

class SnapshotData:
    """A snapshot on disk, verified item by item when loaded."""

    def __init__(self, root: Path, snapshot_id: str):
        self.path = snapshot_dir(root, snapshot_id)
        mf = self.path / "manifest.json"
        if not mf.exists():
            raise SnapshotError(f"Snapshot {snapshot_id} not found at {self.path}.")
        self.manifest = json.loads(mf.read_text(encoding="utf-8"))
        if self.manifest.get("snapshot_id") != snapshot_id:
            raise SnapshotError(f"Snapshot {snapshot_id}: manifest id does not match the directory.")
        self.id = snapshot_id
        self.format = int(self.manifest.get("format") or 1)
        # every format: the id is the hash of the (key, hash) items - an edited manifest no longer matches it
        if _content_id(self.manifest["items"]) != snapshot_id:
            raise SnapshotError(f"Snapshot {snapshot_id[:12]}: the manifest items do not hash to the snapshot id "
                                "(manifest altered).")
        if self.format >= IDENTITY_FORMAT:
            # derived sections are recomputed from the hashed items (identity, methodology here; corporate
            # actions, which need the frames, in verify()); the read date ``as_of`` is informational only
            refs = {i["key"]: i["value"] for i in self.manifest["items"] if i["type"] == "ref"}
            ident = {k: v for k, v in (self.manifest.get("identity") or {}).items() if k != "as_of"}
            if not _same(ident, _identity_summary(refs)):
                raise SnapshotError(f"Snapshot {snapshot_id[:12]}: the identity section does not match the recorded "
                                    "identity items (manifest altered).")
            if not _same(self.manifest.get("methodology"), methodology_section(refs)):
                raise SnapshotError(f"Snapshot {snapshot_id[:12]}: the methodology section does not match the "
                                    "recorded items (manifest altered).")
        self.items = {i["key"]: i for i in self.manifest["items"]}
        if AVAILABILITY_KEY in self.items:      # the rule decides how every value is aligned: checked eagerly
            _checked_table(self.ref(AVAILABILITY_KEY))
        self.today =date.fromisoformat(self.manifest["recorded_today"]) if self.manifest.get("recorded_today") else None
        self._frames: dict[str, pd.DataFrame] = {}

    @property
    def identity(self) -> dict | None:
        """Identity section (format >= 4); None for older snapshots, which did not record it."""
        return self.manifest.get("identity")

    def has(self, key: str) -> bool:
        return key in self.items

    def identity_ref(self, key: str) -> Any:
        """A listing identity / identifier resolution. Snapshots older than format 4 did not record them:
        DATA NOT AVAILABLE (never rebuilt retroactively from the live master data)."""
        if self.format < IDENTITY_FORMAT:
            raise DataUnavailableError(f"DATA NOT AVAILABLE in snapshot {self.id[:12]}: '{key}' - listing identity and "
                                       f"identifier resolutions were not recorded in snapshot format {self.format} "
                                       f"(recorded from format {IDENTITY_FORMAT} on).")
        return self.ref(key)

    def _missing(self, key: str):
        raise DataUnavailableError(f"DATA NOT AVAILABLE in snapshot {self.id[:12]}: '{key}' was not used by the "
                                   "original run, so it cannot be reproduced from the snapshot.")

    def ref(self, key: str) -> Any:
        if key not in self.items:
            self._missing(key)
        item = self.items[key]
        if hashlib.sha256(_canonical(item["value"])).hexdigest() != item["hash"]:
            raise SnapshotError(f"Snapshot {self.id[:12]}: reference '{key}' does not match its hash.")
        return item["value"]

    def frame(self, key: str) -> pd.DataFrame:
        if key not in self._frames:
            if key not in self.items:
                self._missing(key)
            item = self.items[key]
            df = pd.read_parquet(self.path / item["file"])
            if frame_hash(df) != item["hash"]:
                raise SnapshotError(f"Snapshot {self.id[:12]}: data of '{key}' does not match its hash "
                                    "(file altered or corrupted).")
            self._frames[key] = df
        return self._frames[key]

    def verify(self) -> None:
        for key, item in self.items.items():
            self.frame(key) if item["type"] == "frame" else self.ref(key)
        if self.format >= IDENTITY_FORMAT:
            frames = {k: self.frame(k) for k, i in self.items.items() if i.get("kind") in EVENT_KINDS
                      or (self.format >= LEDGER_FORMAT and i.get("kind") == "corporate_actions")
                      or (self.format >= KNOWLEDGE_FORMAT and i.get("kind") == "corporate_action_knowledge")
                      or (self.format >= RECONCILIATION_FORMAT and i.get("kind") == "corporate_action_reconciliation")}
            if not _same(self.manifest.get("corporate_actions"), _corporate_actions(frames, self.items)):
                raise SnapshotError(f"Snapshot {self.id[:12]}: the corporate_actions section does not match the "
                                    "recorded bars (manifest altered).")


def _window_bars(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Same result as repositories.load_bars / load_source_bars for [start, end]."""
    out = df[(df.index >= _utc(start)) & (df.index <= _utc(end, True))]
    if out.empty:
        return empty_bars()
    keep = list(BAR_COLUMNS)
    if "bid" in out.columns and out[["bid", "ask"]].notna().any().any():
        keep += ["bid", "ask"]
    if "open_interest" in out.columns and out["open_interest"].notna().any():
        keep += ["open_interest"]
    return out[keep].copy()


class SnapshotMarketData(MarketDataService):
    """Data service that serves a snapshot and never downloads or writes."""

    def __init__(self, snapshot: SnapshotData):
        self.session = None
        self.registry = None
        self.snapshot = snapshot
        self.snapshot_path = str(snapshot.path)
        self.today = snapshot.today or date.today()

    def backfill_verdict(self, asset):
        key = backfill_key(asset.id)
        return self.snapshot.ref(key) if self.snapshot.has(key) else None

    # nothing to download: the snapshot is the whole world
    def ensure_bars(self, asset, frequency, start, end, source=None):
        from lmf_quant.data.service import IngestionSummary

        return IngestionSummary(asset.symbol, frequency.value, (start.isoformat(), end.isoformat()))

    def ensure_series(self, code: str, start: date, end: date) -> dict:
        return {"series": code, "downloaded": [], "rows": 0, "revisions": 0, "future_dropped": 0}

    def quality(self, asset, frequency, start, end, bars=None, persist: bool = True, profile=None,
                closure_calendars=None):
        return super().quality(asset, frequency, start, end, bars=bars, persist=False, profile=profile,
                               closure_calendars=closure_calendars)

    def listing_calendar(self, listing) -> tuple[str | None, str]:
        """The calendar the ORIGINAL run used. A listing without a stored calendar is otherwise looked up through the
        live venue table, so a venue that gained (or changed) a calendar after the snapshot - XTKS in B3.5.3, a 24/7
        venue - would silently change a replay (annualization 252 -> 365, warnings, quality). Format >= 3 snapshots
        record the resolved code (``listing_context:<id>``, or ``source_context:<id>:<provider>`` for a listing read
        only through a pinned secondary source - the calendar is the listing's, the same in every context; hashed):
        when it differs from today's answer, it wins and the basis says why. Older snapshots did not record it and keep
        the live lookup (documented limitation)."""
        live = super().listing_calendar(listing)
        lid = getattr(listing, "id", None)
        sources = sorted(k for k in self.snapshot.items if k.startswith(f"source_context:{lid}:"))
        key = next((k for k in [f"listing_context:{lid}", *sources] if self.snapshot.has(k)), None)
        if lid is None or key is None:
            return live
        recorded = (self.snapshot.ref(key).get("calendar") or {}).get("code")
        if recorded == live[0]:
            return live                      # unchanged: byte-identical to the original run, basis included
        return recorded, (f"calendar recorded in snapshot {self.snapshot.id[:12]}: {recorded or 'none'} "
                          f"(today's venue table would give {live[0] or 'none'})")

    def listing_identity(self, asset) -> dict:
        """The identity recorded when the snapshot was taken; later changes to the live master data do not
        exist here."""
        key = f"identity:{asset.id}"
        return {**self.snapshot.identity_ref(key), "as_of": self.snapshot.items[key].get("as_of")}

    def resolve_identifier(self, id_type: str, value: str, as_of: date, mic: str | None = None,
                           provider: str | None = None, require_listing: bool = False) -> dict:
        v = self.snapshot.identity_ref(resolution_key(id_type, value, as_of, mic, provider))
        if "error" in v:
            raise RESOLUTION_ERRORS[v["error"]](v["message"])
        return repo.check_listing_required(dict(v)) if require_listing else dict(v)

    def resolve_asset_explained(self, symbol: str, as_of: date | None = None, *,
                                period: tuple[date, date] | None = None):
        """Format >= 5: the historical resolution recorded for that symbol AND period (a recorded failure raises
        the same error), with its record. Formats <= 4 recorded one resolution per symbol, made on the recording
        day: it is served exactly as before, whatever the period asked (never re-resolved or reinterpreted), and
        the record is None (the original run had no historical status)."""
        per = repo.resolution_period(as_of, period)
        how = None
        if per is not None and self.snapshot.format >= PERIOD_FORMAT:
            how = dict(self.snapshot.ref(symbol_resolution_key(symbol, per)))
            if "error" in how:
                raise RESOLUTION_ERRORS[how["error"]](how["message"])
        else:
            per = None
        v = self.snapshot.ref(asset_key(symbol, per))
        return (_asset_from_ref(v["asset"]) if v["asset"] else None,
                _source_from_ref(v["pinned"]) if v["pinned"] else None, how)

    def asset_class_history(self, asset) -> pd.DataFrame | None:
        """The recorded point-in-time asset_class rows (format >= 5); None for older snapshots, whose run used the
        cadastral asset_class (frozen in the asset reference) and did not read a history."""
        if self.snapshot.format < PERIOD_FORMAT:
            return None
        return super().asset_class_history(asset)

    def fixed_income_terms(self, asset):
        v = self.snapshot.ref(f"terms:{asset.id}")
        if v is None:
            return None
        v = dict(v)
        return _ns(v, metadata_=v.pop("metadata"))

    def future_terms(self, asset):
        v = self.snapshot.ref(f"future_terms:{asset.id}")
        return None if v is None else _ns(dict(v))

    def record_fundamentals(self, config_hash: str, values: list[dict]) -> None:
        """The fundamental values a strategy uses on replay must be the recorded ones (values, dates, sources);
        a difference means the normalization or valuation code changed - an error, never a silent change."""
        key = f"fundamentals_used:{config_hash[:16]}"
        if self.snapshot.has(key) and _jsonable(values) != self.snapshot.ref(key):
            raise SnapshotError(f"Snapshot {self.snapshot.id[:12]}: the fundamentals used on replay differ from the "
                                "recorded ones (normalization / valuation rules changed?).")

    def availability_rule(self) -> str:
        """The rule of the ORIGINAL run: the recorded ``methodology:availability``; absent (formats <= 5, or a
        format-6 run that did not record it) -> ``by_date_v0`` (D6)."""
        return manifest_availability_rule(self.snapshot.manifest)

    def execution_rules(self) -> str:
        """The execution-rules version of the ORIGINAL run: the recorded ``methodology:execution_rules``; absent
        (every snapshot before engine 0.8.0, or a legacy run) -> ``rules_v0``."""
        return manifest_execution_rules(self.snapshot.manifest)

    def record_execution_rules(self, version: str) -> None:
        """A replay must run under the recorded version; anything else is a SnapshotError, never a silent change."""
        if version != self.execution_rules():
            raise SnapshotError(f"Snapshot {self.snapshot.id[:12]} was recorded under the execution rules "
                                f"{self.execution_rules()}; a replay under {version!r} is not a reproduction.")

    def availability_table(self) -> dict | None:
        """A copy of the recorded availability table (the replay uses these times, not today's code); None when
        absent (the run used ``by_date_v0``)."""
        if not self.snapshot.has(AVAILABILITY_KEY):
            return None
        return json.loads(json.dumps(self.snapshot.ref(AVAILABILITY_KEY)))

    def record_availability(self, table: dict) -> None:
        """A replay must run under the recorded table (without one, under ``by_date_v0``); anything else is a
        SnapshotError, never a silent change of methodology. The recorded table is the UNION of the runs of the
        original recording (a study records every cell's table), so a replayed run must use the recorded rule and
        every FX leg / series it uses must be in the recorded table (a run of the study may use a subset). The
        replayed runner builds its entries FROM the recording (``publication_from_record``), so the entry
        comparison guards rule and code membership; it does not re-derive the recorded times (module notes)."""
        table = _jsonable(_checked_table(table))
        if self.snapshot.has(AVAILABILITY_KEY):
            rec = self.snapshot.ref(AVAILABILITY_KEY)
            same = (not set(table) - {"rule", "fx", "series"} and table["rule"] == rec.get("rule")
                    and all((rec.get(section) or {}).get(code) == entry
                            for section in ("fx", "series") for code, entry in (table.get(section) or {}).items()))
            if not same:
                raise SnapshotError(f"Snapshot {self.snapshot.id[:12]}: the availability table used on replay differs "
                                    "from the recorded one.")
        elif table["rule"] != self.availability_rule():
            raise SnapshotError(f"Snapshot {self.snapshot.id[:12]}: recorded without an availability rule (= "
                                f"{self.availability_rule()}); a replay under {table['rule']!r} is not a reproduction.")

    def record_continuous(self, symbol: str, spec: dict, result, start: date, end: date) -> None:
        """A continuous series rebuilt from the snapshot must reproduce the recorded build of the same methodology
        and window (same rolls); a difference means the builder changed and is an error, never a silent change of
        the series. Windows the original run built outside the recording process (cells of a parallel study,
        which differ only in warm-up) are rebuilt from the recorded contracts and chain, which are complete."""
        key = continuous_key(symbol, spec, start, end)
        if not self.snapshot.has(key):
            return
        rebuilt = _jsonable(continuous_record(spec, result, start, end))
        if rebuilt != self.snapshot.ref(key):
            raise SnapshotError(f"Snapshot {self.snapshot.id[:12]}: continuous future {symbol} rebuilt differently "
                                "from the recorded methodology/rolls.")

    def future_chain(self, underlying: str, venue: str) -> list:
        return [(_asset_from_ref(r["asset"]), _ns(dict(r["terms"])))
                for r in self.snapshot.ref(f"future_chain:{underlying.upper()}:{venue.upper()}")]

    def find_series(self, code: str):
        v = self.snapshot.ref(f"series:{code.upper()}")
        if v is None:
            return None
        v = dict(v)
        return _ns(v, metadata_=v.pop("metadata"))

    def _asset_sources(self, asset):
        return [_source_from_ref(r) for r in self.snapshot.ref(f"sources:{asset.id}")]

    def _stored_bars(self, asset, frequency: str, start: date, end: date) -> pd.DataFrame:
        return _window_bars(self.snapshot.frame(f"bars:{asset.id}:{frequency}"), start, end)

    def _stored_source_bars(self, asset, provider_id: int, frequency: str, start: date, end: date) -> pd.DataFrame:
        return _window_bars(self.snapshot.frame(f"source_bars:{asset.id}:{provider_id}:{frequency}"), start, end)

    def _split_events(self, asset, frequency: str) -> pd.Series:
        s = self.snapshot.frame(f"splits:{asset.id}:{frequency}")["ratio"]
        return s.astype("float64")

    def _stored_series(self, row, start: date, end: date) -> pd.DataFrame:
        df = self.snapshot.frame(f"obs:{row.code}")
        out = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        return out.copy()

    def _native_frequency(self, provider_code: str | None, frequency: Frequency) -> Frequency:
        return Frequency(self.snapshot.ref(f"native:{provider_code}:{frequency.value}"))

    def asset_attributes(self, asset) -> pd.DataFrame:
        return self.snapshot.frame(f"attributes:{asset.id}").copy()

    def asset_attribute_versions(self, asset, as_of=None) -> pd.DataFrame:
        """The versions the ORIGINAL run read (rules_v10), never the live ledger: format >= 10 serves the recorded
        ``attribute_versions:<listing_id>`` (absent = empty); older formats never read a ledger."""
        if self.snapshot.format < ATTRIBUTE_FORMAT:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: snapshot {self.snapshot.id[:12]} (format {self.snapshot.format}) "
                                       "holds no attribute ledger.")
        key = f"{ATTRIBUTE_PREFIX}{getattr(asset, 'id', None)}"
        if not self.snapshot.has(key):
            from lmf_quant.data.attribute_pit import VERSION_COLUMNS

            return pd.DataFrame(columns=VERSION_COLUMNS)
        return self.snapshot.frame(key).copy()

    def record_attributes_pit(self, record: dict) -> None:
        """Nothing to record on a replay: the classification is recomputed from the recorded frames (a child cell of a study
        may classify over its own warm-up, which only the parent's recording would have listed)."""

    def record_liquidity_eligibility(self, record: dict) -> None:
        """Nothing to record on a replay: the eligibility is recomputed from the recorded listings (their asset class is in the
        snapshot), and its frame enters the replay's ``dataset_hash``, which the verdict compares (B4.2c audit M3)."""

    def company_of(self, asset):
        return self.snapshot.ref(f"company:{asset.id}")

    def company_facts(self, company_id: int) -> pd.DataFrame:
        """The facts as stored when the snapshot was taken: filings ingested later (restatements included) do
        not exist here, whatever their filing date."""
        from lmf_quant.fundamentals.pit import from_storage

        return from_storage(self.snapshot.frame(f"facts:{company_id}"))

    def membership_rows(self, set_code: str) -> pd.DataFrame:
        return self.snapshot.frame(f"membership:{set_code.upper()}").copy()

    def corporate_actions(self, asset) -> pd.DataFrame | None:
        """The ledger the ORIGINAL run read (B3.6.3), never the live one: format >= 7 serves the recorded
        ``corporate_actions:<listing_id>`` (an absent item = the run read an empty ledger -> empty); formats <= 6 did
        not read a ledger -> None (no ledger warning, exactly as the original)."""
        if self.snapshot.format < LEDGER_FORMAT:
            return None
        key = f"{LEDGER_PREFIX}{getattr(asset, 'id', None)}"
        if not self.snapshot.has(key):
            from lmf_quant.data.corporate_actions import to_frame

            return to_frame([])
        return self.snapshot.frame(key).copy()

    @property
    def knowledge_as_of(self) -> str | None:
        """The instant whose knowledge state the ORIGINAL run read (ref ``knowledge:as_of``), None when not recorded."""
        return self.snapshot.ref(KNOWLEDGE_AS_OF_KEY) if self.snapshot.has(KNOWLEDGE_AS_OF_KEY) else None

    def event_knowledge(self, asset, as_of=None) -> pd.DataFrame | None:
        """The knowledge frame the ORIGINAL run consumed (B3.6.5), never the live one: format >= 8 serves the recorded
        ``corporate_action_knowledge:<listing_id>`` (absent = empty); formats <= 7 did not read it -> None."""
        if self.snapshot.format < KNOWLEDGE_FORMAT:
            return None
        key = f"{KNOWLEDGE_PREFIX}{getattr(asset, 'id', None)}"
        if not self.snapshot.has(key):
            from lmf_quant.data.event_knowledge import KNOWLEDGE_COLUMNS

            return pd.DataFrame(columns=KNOWLEDGE_COLUMNS)
        return self.snapshot.frame(key).copy()

    def event_reconciliation(self, asset) -> pd.DataFrame | None:
        """The reconciliation frame the ORIGINAL run's warnings read (B3.6.6 phase 1), never the live one: format >= 9
        serves the recorded ``corporate_action_reconciliation:<listing_id>`` (absent = empty); formats <= 8 did not
        read it -> None."""
        if self.snapshot.format < RECONCILIATION_FORMAT:
            return None
        key = f"{RECONCILIATION_PREFIX}{getattr(asset, 'id', None)}"
        if not self.snapshot.has(key):
            from lmf_quant.data.br_event_reconciliation import RECONCILIATION_COLUMNS

            return pd.DataFrame(columns=RECONCILIATION_COLUMNS)
        return self.snapshot.frame(key).copy()
