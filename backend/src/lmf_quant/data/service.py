"""Market data service: incremental cache + loading for backtests.

Cache logic
-----------
1. The requested [start, end] is clipped to end <= yesterday: today's daily bar may still
   be forming and must never be stored as final.
2. Successful ingestions are recorded with the range they covered. Only sub-ranges not yet
   covered are downloaded, so holidays inside a covered range are never re-requested.
3. Rows the provider returns without a close (session not consolidated yet) are dropped, and
   the range is recorded as covered only up to the day before the first such row, so that
   day is downloaded again later instead of becoming a permanent hole.
4. If newly downloaded rows contain a split, previously stored rows were adjusted on a
   different basis (Yahoo rewrites history on splits), so the asset's history for that
   frequency is dropped and downloaded again in full.
5. REBASE DETECTION (audit rt7 H2, 2026-10-16). A provider whose Close is split-adjusted RETROACTIVELY as of the download
   (``rebase_overlap_bars > 0``: Yahoo, in every market) may rescale the whole history WITHOUT emitting a split event
   (0050.TW 1:4 in 2025: no ``Stock Splits``). Every incremental download therefore re-requests the last
   ``rebase_overlap_bars`` stored bars before the gap and compares their closes with the stored ones; a ratio different
   from 1 beyond ``rebase_tolerance`` is treated like a split: full refresh, recorded in the ingestion lineage
   (``rebase_check=...``) and in ``IngestionSummary.rebase``. An overlap the provider does not return is
   INCONCLUSIVE and reported as such (no refresh).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import (
    DataUnavailableError,
    JobCancelled,
    LMFError,
    OperationTimeoutError,
    ProviderError,
    ValidationError,
)
from lmf_quant.data.adjustments import apply_price_scale
from lmf_quant.data.availability import (
    BY_DATE_V0,
    INSTANT_V1,
    WARNING_ASSUMED,
    WARNING_TYPICAL,
    Publication,
    available_at,
    check_rule,
    pit_align,
    publication_from_record,
    publication_of,
)
from lmf_quant.data.calendars import (
    EUROPE_CALENDARS,
    listing_calendar,
    withhold_non_session_bars,
    withhold_suspension_bars,
)
from lmf_quant.data.corporate_actions import ingest_download, ledger_frame
from lmf_quant.data.coverage import merge_ranges, missing_ranges
from lmf_quant.data.cross_venue import detect_copies, root_symbol, withhold_cross_venue_copy
from lmf_quant.data.listing_bounds import cut_before_official_listing
from lmf_quant.data.normalization import normalize_bars
from lmf_quant.data.quality import (
    QualityReport,
    build_quality_report,
    close_only_alert,
    cross_venue_copy_alert,
    listing_cut_alert,
    non_session_alert,
    quality_profile,
    suspension_alert,
)
from lmf_quant.data.registry import ProviderRegistry, default_registry
from lmf_quant.data.resample import resample_bars
from lmf_quant.data.series import ACCRUAL_UNITS, RETURN_UNITS
from lmf_quant.data.sources import compare, complement, to_primary_basis
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetIdentifier, AssetSource, DataIngestion, DataQualityReport

log = logging.getLogger(__name__)

# Days after the requested end during which a missing observation may still be published.
SERIES_GRACE_DAYS = {"D": 7, "W": 14, "M": 62, "Q": 200, "A": 400, "IRR": 30}


@dataclass
class IngestionSummary:
    symbol: str
    frequency: str
    requested: tuple[str, str]
    downloaded_ranges: list[tuple[str, str]] = field(default_factory=list)
    rows_written: int = 0
    full_refresh: bool = False
    incomplete_bars: list[str] = field(default_factory=list)
    normalization: list[dict] = field(default_factory=list)
    rebase: list[dict] = field(default_factory=list)      # rebase checks of incremental downloads (rt7 H2)
    empty_ranges: list[tuple[str, str]] = field(default_factory=list)   # EMPTY answers NOT recorded as coverage (rt9 L4)
    corporate_actions: list[dict] = field(default_factory=list)   # ledger ingestion reports (B3.6.2)


PENCE_ADJ_NOTE = (" For a line quoted in a sub-unit (London pence) Yahoo's adjusted close may apply the dividend, quoted in pence, as "
                  "if it were in pounds (divided by 100) - NOT VERIFIED; the platform's factor uses the close and the dividend in "
                  "the same unit.")


def _today() -> date:
    """Current UTC date (module-level so tests can substitute it)."""
    return datetime.now(UTC).date()


def _utc(d: date, end_of_day: bool = False) -> datetime:
    t = datetime(d.year, d.month, d.day, tzinfo=UTC)
    return t + timedelta(days=1) - timedelta(microseconds=1) if end_of_day else t


def dataset_hash(frames: dict[str, pd.DataFrame]) -> str:
    """SHA-256 over the exact data used (sorted by key), for reproducibility checks."""
    h = hashlib.sha256()
    for key in sorted(frames):
        df = frames[key]
        h.update(key.encode())
        h.update(df.index.as_unit("ns").asi8.tobytes())  # fixed unit: stable across pandas versions
        h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


LOCAL_PROVIDERS = ("csv", "model")
_BASIS_TOKEN = re.compile(r"(?:^|; )dataset_basis=([^;]+)")


DIFF_COLUMNS = ("open", "high", "low", "close", "volume", "dividends", "split_ratio")


def refresh_diff(old: pd.DataFrame | None, new: pd.DataFrame | None, limit: int = 20) -> dict:
    """Summary of a full refresh against the history it replaced (audit 2026-10-19 LOW-2): dates removed, dates added
    inside / after the old span, and per column the bars that changed (relative tolerance 1e-12, NaN = NaN) with the
    largest relative change and its date. Lists are capped at ``limit`` dates."""
    old = old if old is not None else pd.DataFrame()
    new = new if new is not None else pd.DataFrame()
    oi, ni = pd.DatetimeIndex(old.index), pd.DatetimeIndex(new.index)
    out: dict = {"old_bars": len(oi), "new_bars": len(ni)}
    removed = oi.difference(ni)
    added = ni.difference(oi)
    last_old = oi.max() if len(oi) else None
    inside = added[added <= last_old] if last_old is not None else added[:0]
    out["removed"] = {"n": len(removed), "dates": [d.date().isoformat() for d in removed[:limit]]}
    out["added_inside_old_span"] = {"n": len(inside), "dates": [d.date().isoformat() for d in inside[:limit]]}
    out["added_after_old_span"] = int(len(added) - len(inside))
    common = oi.intersection(ni)
    cols = {}
    for c in DIFF_COLUMNS:
        if c not in old.columns or c not in new.columns or not len(common):
            continue
        a = old.loc[common, c].astype("float64").to_numpy()
        b = new.loc[common, c].astype("float64").to_numpy()
        both_nan = np.isnan(a) & np.isnan(b)
        changed = ~(np.isclose(a, b, rtol=1e-12, atol=0.0) | both_nan)
        if not changed.any():
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(changed, np.abs(b - a) / np.maximum(np.abs(a), 1e-300), 0.0)
        rel = np.nan_to_num(rel, nan=np.inf)
        i = int(np.argmax(rel))
        cols[c] = {"changed": int(changed.sum()), "max_rel_change": float(rel[i]) if np.isfinite(rel[i]) else "inf",
                   "worst_date": common[i].date().isoformat(), "old": _num_or_none(a[i]), "new": _num_or_none(b[i]),
                   "dates": [d.date().isoformat() for d in common[changed][:limit]]}
    out["columns"] = cols
    return out


def _num_or_none(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def _lineage_basis(transformation: str, provider_code: str) -> str | None:
    """Dataset basis of a stored ingestion: its ``dataset_basis=`` token, else (lineage written before the token,
    2026-10-16) the head of the provider note when it names the provider ("alpaca feed=iex, ..."); None if neither."""
    m = _BASIS_TOKEN.search(transformation)
    if m:
        return m.group(1).strip()
    for part in transformation.split("; "):
        head = part.split(",")[0].strip()
        if head.startswith(f"{provider_code} "):
            return head
    return None  # data produced inside the platform: nothing to download


_AUTO = object()     # MarketDataService(ingest_factory=...) default: a factory on the caller session's engine (B4.1.0b)


@dataclass
class _Plan:
    """What one ``ensure_bars`` call downloads (``MarketDataService._plan``)."""
    summary: IngestionSummary
    early: bool = False                 # nothing to download by construction (imported data, empty window)
    synthetic: bool = False             # a synthetic fixed-income instrument to re-mark (``_extend_synthetic``)
    end: date | None = None
    secondary: object = None
    provider: object = None
    native: Frequency | None = None
    symbol: str | None = None
    isin_note: str | None = None
    basis: str | None = None
    basis_note: str | None = None
    basis_delete_pending: bool = False
    basis_old: object = None            # the stored history a basis change replaces (its diff goes to the lineage)
    start: date | None = None
    covered: list = field(default_factory=list)
    gaps: list = field(default_factory=list)


@dataclass
class _Fetched:
    """One fetched and validated gap, written later by ``MarketDataService._write_fetched``."""
    g_start: date
    g_end: date
    bars: pd.DataFrame
    delete_first: bool                  # the stored history goes first (full refresh, basis change, replace)
    cn_adjustment: dict | None
    full_refresh: bool                  # summary.full_refresh when this gap was fetched (cn_adjustment history)
    kind: str                           # success | empty (Yahoo, not coverage) | skip (nothing complete)
    provider_note: str | None
    provider_lineage: object
    ca_batches: object
    rebase_note: str | None


def _rebind(asset, session):
    """``asset`` seen through ``session`` (the ingestion session): an ``Asset`` row, or a run's wrapper (``_asset`` plus,
    for a pinned alias, ``pinned_source``) cloned around the re-loaded rows. ``session=None``: only whether it can be
    (False for anything else: such a caller keeps the ingestion in its own transaction)."""
    if isinstance(asset, Asset):
        return True if session is None else session.get(Asset, asset.id)
    d = getattr(asset, "__dict__", {})
    inner, pinned = d.get("_asset"), d.get("pinned_source")
    if not isinstance(inner, Asset) or (pinned is not None and not isinstance(pinned, AssetSource)):
        return False
    if session is None:
        return True
    clone = copy.copy(asset)
    clone.__dict__["_asset"] = session.get(Asset, inner.id)
    if pinned is not None:
        ps = session.get(AssetSource, pinned.id)
        clone.__dict__.update(pinned_source=ps, provider=ps.provider, provider_id=ps.provider_id,
                              provider_symbol=ps.provider_symbol)
    return clone


class MarketDataService:
    # what ``load_series`` serves: as stored, or (rules_v10: ``BacktestRunner._watch_series``) through ``data.invalid_values.ObservationGuard``
    series_filter = None

    def __init__(self, session: Session, registry: ProviderRegistry | None = None,
                 today: date | None = None, ingest_factory=_AUTO):
        self.session = session
        self.registry = registry or default_registry()
        self.today = today or _today()
        # B4.1.0b: the session factory ``ensure_bars`` downloads on (isolated mode, notes at ``ensure_bars``); default: one
        # on the caller session's engine; None: always the caller's transaction (the previous behaviour)
        self.ingest_factory = ingest_factory

    # --- storage reads ---------------------------------------------------------------------
    # The ONLY places where the data logic reads stored data. Everything else (complement,
    # total return, FX, accrual, benchmarks) is computed from what these return, so a dataset
    # snapshot that overrides them (data/snapshots.py) reproduces every result exactly.

    def resolve_asset(self, symbol: str, as_of: date | None = None, *,
                      period: tuple[date, date] | None = None) -> tuple[Asset | None, AssetSource | None]:
        """Listing of a symbol (``repositories.resolve_symbol``). HISTORICAL with ``as_of`` / ``period`` (every
        backtest, research and universe path passes one: the listing that carried the symbol then, or an
        explicit DATA NOT AVAILABLE / ambiguity error); without them a CURRENT lookup (INTENTIONALLY_CURRENT)."""
        asset, pinned, _ = self.resolve_asset_explained(symbol, as_of, period=period)
        return asset, pinned

    def resolve_asset_explained(self, symbol: str, as_of: date | None = None, *,
                                period: tuple[date, date] | None = None) -> tuple[Asset | None, AssetSource | None,
                                                                                  dict | None]:
        """``resolve_asset`` plus the resolution record (``repositories.resolve_symbol_explained``: mode, period,
        status...). None only where no record exists (replay of a snapshot older than format 5)."""
        return repo.resolve_symbol_explained(self.session, symbol, as_of, period=period)

    def listing_identity(self, asset) -> dict:
        """Identity manifest of a listing (``data/identity.py``): listing, security, the WHOLE identifier
        history, provider mappings, with lineage per record. ``as_of`` is the date it was read."""
        from lmf_quant.data.identity import listing_identity

        return {**listing_identity(self.session, asset.id), "as_of": self.today.isoformat()}

    def resolve_identifier(self, id_type: str, value: str, as_of: date, mic: str | None = None,
                           provider: str | None = None, require_listing: bool = False) -> dict:
        """Point-in-time resolution of TICKER / TICKER+MIC / ISIN / FIGI / PROVIDER_SYMBOL on ``as_of``
        (``repositories.resolve_identifier``). Not used by the backtest runner (it uses ``resolve_asset``)."""
        return repo.resolve_identifier(self.session, id_type, value, as_of, mic=mic, provider=provider,
                                       require_listing=require_listing)

    def fixed_income_terms(self, asset: Asset):
        from lmf_quant.database.models import FixedIncomeTerms

        return self.session.get(FixedIncomeTerms, asset.id)

    def future_terms(self, asset: Asset):
        """Terms of a futures contract listing (None for other listings)."""
        from lmf_quant.database.models import FutureContract

        return self.session.get(FutureContract, asset.id) if getattr(asset, "id", None) else None

    def company_of(self, asset) -> dict | None:
        """Issuer (legal entity) of a listing, through its security (phase B); None when not linked."""
        from lmf_quant.database.models import Company, CompanyRegistration, Security

        sid = getattr(asset, "security_id", None)
        sec = self.session.get(Security, sid) if sid else None
        if sec is None or sec.company_id is None:
            return None
        c = self.session.get(Company, sec.company_id)
        regs = self.session.query(CompanyRegistration).filter(CompanyRegistration.company_id == c.id).all()
        return {"company_id": c.id, "tax_id_type": c.tax_id_type, "tax_id": c.tax_id, "legal_name": c.legal_name,
                "registrations": sorted(f"{r.regulator}:{r.code}" for r in regs),
                "link_source": sec.company_link_source}

    def company_facts(self, company_id: int) -> pd.DataFrame:
        """Every stored fact of a company with its filing (FULL history: point-in-time selection is done by
        ``fundamentals.pit.select_as_of``). Returned in the stable form a dataset snapshot stores."""
        from lmf_quant.fundamentals.pit import from_storage, load_company_facts, to_storage

        return from_storage(to_storage(load_company_facts(self.session, company_id)))

    def record_fundamentals(self, config_hash: str, values: list[dict]) -> None:
        """Hook: the fundamental values a strategy used (recorded by dataset snapshots, verified on replay)."""

    def record_continuous(self, symbol: str, spec: dict, result, start: date, end: date) -> None:
        """Hook: a continuous future was built (recorded by dataset snapshots, verified on replay)."""

    def future_chain(self, underlying: str, venue: str) -> list:
        """(listing, terms) of every contract of an underlying on a venue, by contract month."""
        from lmf_quant.services.futures import chain

        return chain(self.session, underlying, venue)

    def find_series(self, code: str):
        return repo.get_data_series(self.session, code)

    def _asset_sources(self, asset: Asset) -> list:
        """The listing's PRICE sources (an ``events``-only source - ``data.events_only`` - is never one: left out, so
        neither the bar paths nor a dataset snapshot ever see it)."""
        return [r for r in self._repo_sources(asset) if r.role != "events"]

    def _repo_sources(self, asset) -> list:
        """``repo.asset_sources`` without a write in the caller's transaction (B4.1.0b corrective round, MEDIUM-1): the
        primary source row it creates ON DEMAND for a listing without one (older listings, CSV imports, bonds, synthetic
        fixed income) would make the caller's transaction hold a write, and every later download of the run would stay in
        it. In isolated mode that row is created and committed on a short session of its own, under the listing's lock
        (one creator: ``uq_asset_sources_asset_provider``), and then read here; otherwise (a caller that already wrote,
        isolation off, a pinned alias) the previous behaviour."""
        from sqlalchemy import select

        if (asset.provider_id is not None and not self.__dict__.get("_isolated")
                and not getattr(asset, "__dict__", {}).get("pinned_source")
                and not any(r.role == "primary" for r in self.session.scalars(
                    select(AssetSource).where(AssetSource.asset_id == asset.id)))):
            iso = self._isolation(asset)
            if iso is not None and self._release_caller_transaction():
                from lmf_quant.config import get_settings
                from lmf_quant.data.ingest_lock import listing_locks

                factory, engine = iso
                st = get_settings()
                with listing_locks(engine, [int(asset.id)], wait_s=st.ingest_lock_wait_seconds,
                                   poll_s=st.ingest_lock_poll_seconds, cancel=self.cancel_check,
                                   label=getattr(asset, "symbol", "")):
                    s = factory()
                    try:
                        repo.asset_sources(s, s.get(Asset, int(asset.id)))     # re-checks under the lock; creates once
                        s.commit()
                    except BaseException:
                        s.rollback()
                        raise
                    finally:
                        s.close()
        return repo.asset_sources(self.session, asset)

    def _stored_bars(self, asset: Asset, frequency: str, start: date, end: date) -> pd.DataFrame:
        return repo.load_bars(self.session, asset.id, frequency, _utc(start), _utc(end, True))

    def _stored_source_bars(self, asset: Asset, provider_id: int, frequency: str, start: date, end: date) -> pd.DataFrame:
        return repo.load_source_bars(self.session, asset.id, provider_id, frequency, _utc(start), _utc(end, True))

    def _split_events(self, asset: Asset, frequency: str) -> pd.Series:
        return repo.split_events(self.session, asset.id, frequency)

    def _stored_series(self, row, start: date, end: date) -> pd.DataFrame:
        return repo.load_series_observations(self.session, row.id, start, end)

    def corporate_actions(self, asset) -> pd.DataFrame | None:
        """The WHOLE corporate-actions ledger of a listing, every version (``corporate_actions.ledger_frame``; B3.6.3).
        Read by a run for its warnings only - never an input of the engine. A recording records it (snapshot format
        7, only when non-empty); a snapshot replay serves the recorded one (None for formats <= 6: not read)."""
        lid = getattr(asset, "id", None)
        if lid is None:
            return None
        return ledger_frame(self.session, lid)

    def event_knowledge(self, asset, as_of=None) -> pd.DataFrame | None:
        """rules_v7 (B3.6.5): the listing's corporate-action KNOWLEDGE rows, every version
        (``event_knowledge.knowledge_frame``), as the index stood at ``as_of`` when the layer supports it (None = now).
        Read only by a run whose decisions use events (trailing dividend criteria); a recording records it
        (``corporate_action_knowledge:<listing>``, snapshot format 8), a replay serves the recorded frame."""
        import inspect

        from lmf_quant.data import event_knowledge as ek

        lid = getattr(asset, "id", None)
        if lid is None:
            return None
        if as_of is not None and "as_of" in inspect.signature(ek.knowledge_frame).parameters:
            return ek.knowledge_frame(self.session, lid, as_of=as_of)
        return ek.knowledge_frame(self.session, lid)

    def event_reconciliation(self, asset) -> pd.DataFrame | None:
        """B3.6.6 phase 1: the listing's reconciliation rows (Brazilian Yahoo events x COTAHIST ESPECI markers), every
        version (``br_event_reconciliation.reconciliation_frame``). Read by a run for its WARNINGS only - never an
        input of the engine. A recording records it (``corporate_action_reconciliation:<listing>``, snapshot format 9,
        only when non-empty); a replay serves the recorded frame (None for formats <= 8: not read)."""
        from lmf_quant.data.br_event_reconciliation import reconciliation_frame

        lid = getattr(asset, "id", None)
        if lid is None:
            return None
        return reconciliation_frame(self.session, lid)

    def asset_attributes(self, asset: Asset) -> pd.DataFrame:
        """Point-in-time attributes of an asset: attribute, valid_from (ISO date), value_num,
        value_text, source - sorted by attribute and valid_from."""
        from sqlalchemy import select

        from lmf_quant.database.models import AssetAttribute

        rows = self.session.scalars(select(AssetAttribute).where(AssetAttribute.asset_id == asset.id)
                                    .order_by(AssetAttribute.attribute, AssetAttribute.valid_from)).all()
        return pd.DataFrame({"attribute": [r.attribute for r in rows],
                             "valid_from": [r.valid_from.isoformat() for r in rows],
                             "value_num": pd.array([r.value_num for r in rows], dtype="Float64"),
                             "value_text": [r.value_text or "" for r in rows],
                             "source": [r.source for r in rows]})

    def asset_attribute_versions(self, asset, as_of=None) -> pd.DataFrame:
        """rules_v10: the listing's attribute ledger, every version (``data.attribute_pit.frame_of``), as the platform held it
        at ``as_of`` (``imported_at <= as_of``; None = now). Which version a decision may use is decided afterwards
        (``attribute_pit.pit_panels``). A recording records it (``attribute_versions:<listing>``, snapshot format 10, only
        when non-empty); a replay serves the recorded frame."""
        from sqlalchemy import select

        from lmf_quant.data.attribute_pit import frame_of
        from lmf_quant.database.models import AssetAttributeVersion as Row

        q = select(Row).where(Row.asset_id == asset.id)
        if as_of is not None:
            q = q.where(Row.imported_at <= pd.Timestamp(as_of).to_pydatetime())
        return frame_of(self.session.scalars(q.order_by(Row.attribute, Row.valid_from, Row.version)).all())

    def asset_class_history(self, asset: Asset) -> pd.DataFrame | None:
        """Point-in-time ``asset_class`` rows of a listing (the ``asset_attributes`` rows of attribute
        ``asset_class``; empty when it has none - the cadastral value is then used, as UNBOUNDED). None only where
        the history cannot be read: the replay of a snapshot older than format 5 (its run did not read it)."""
        df = self.asset_attributes(asset)
        return df[df["attribute"] == "asset_class"].reset_index(drop=True)

    def membership_rows(self, set_code: str) -> pd.DataFrame:
        """Members of a named set: asset_id (the LISTING, which the universe matches - B3.2.1), symbol (its current
        ticker, informative), start_date, end_date ('' = open), source (ISO dates)."""
        from sqlalchemy import select

        from lmf_quant.database.models import Asset as AssetRow
        from lmf_quant.database.models import UniverseMembership

        rows = self.session.execute(
            select(AssetRow.symbol, UniverseMembership).join(AssetRow, AssetRow.id == UniverseMembership.asset_id)
            .where(UniverseMembership.set_code == set_code.upper())
            .order_by(AssetRow.symbol, UniverseMembership.start_date, UniverseMembership.asset_id)).all()   # total (B4.0.3)
        return pd.DataFrame({"asset_id": pd.array([m.asset_id for _, m in rows], dtype="int64"),
                             "symbol": [s for s, _ in rows],
                             "start_date": [m.start_date.isoformat() for _, m in rows],
                             "end_date": [m.end_date.isoformat() if m.end_date else "" for _, m in rows],
                             "source": [m.source for _, m in rows]})

    # --- bars ------------------------------------------------------------------------------

    @staticmethod
    def _secondary(asset: Asset, source: AssetSource | None) -> AssetSource | None:
        """The secondary source to read, if any (explicit, or pinned by an alias like PETR4.B3)."""
        source = source or getattr(asset, "pinned_source", None)
        # a ``backfill`` source (history before the primary's coverage) is read like a secondary when named
        return source if source is not None and source.role in ("secondary", "backfill") else None

    @staticmethod
    def _qualify_cotahist_symbol(asset: Asset, provider, symbol: str) -> tuple[str, str | None]:
        """B3.7 ID-1: a plain COTAHIST ticker only has a per-window multi-ISIN guard, so a window where the code carried
        ONLY another instrument (KLBN11 subscription receipts, 2013-11/12) was served as the listing's bars. When the
        listing's security has ONE known ISIN (current ``securities.isin`` plus its ISIN identifier history) the
        provider symbol is qualified ``TICKER@ISIN``: the rows of any other ISIN are excluded (DATA NOT AVAILABLE for
        the window, never foreign bars), and the filter is named in the ingestion lineage. Several ISINs (an ISIN
        change of the same security) or none known: the symbol stays plain and the provider's own guard applies."""
        if getattr(provider, "code", None) != "b3_cotahist" or "@" in symbol:
            return symbol, None
        sec = getattr(asset, "security", None)
        if sec is None or not sec.isin:
            return symbol, None
        from sqlalchemy import select
        from sqlalchemy.orm import object_session
        sess = object_session(sec)
        isins = {sec.isin.strip().upper()}
        if sess is not None:
            isins |= {v.strip().upper() for v in sess.scalars(select(AssetIdentifier.value).where(
                AssetIdentifier.security_id == sec.id, AssetIdentifier.id_type == "ISIN"))}
        if len(isins) != 1:
            return symbol, None
        isin = next(iter(isins))
        return f"{symbol}@{isin}", f"cotahist_isin_filter={isin} (rows of other ISINs of the code excluded)"

    def _extend_synthetic(self, asset: Asset, end: date) -> None:
        """'Ingestion' of a synthetic CDI / IPCA+ instrument (``fixed_income.synthetic``): when its stored series ends
        before min(end, maturity, today) - last business day - it is re-marked from the index published so far (past
        bars never change: each bar uses only what was published at its date). Once per asset per service; a failure is
        logged and the backtest warns ``synthetic_series_ends``. Snapshot replays never get here (no ensure)."""
        import httpx
        from sqlalchemy import func, select

        from lmf_quant.core.errors import LMFError
        from lmf_quant.database.models import FixedIncomeTerms, PriceBar
        from lmf_quant.fixed_income.calendar import BrazilCalendar
        from lmf_quant.fixed_income.marking import mark_indexed

        done = self.__dict__.setdefault("_synthetic_extended", set())
        terms = self.session.get(FixedIncomeTerms, asset.id)
        if asset.id in done or terms is None:
            return
        done.add(asset.id)
        target, cal = min(end, terms.maturity_date, self.today), BrazilCalendar()
        while not cal.is_business_day(target):
            target -= timedelta(days=1)
        last = self.session.scalar(select(func.max(PriceBar.ts)).where(PriceBar.asset_id == asset.id))
        if last is not None and last.date() >= target:
            return
        # B4.1.0b corrective round (MEDIUM-1): isolated like ``ensure_bars`` - the re-mark (its index-series download, then
        # the model bars) runs on its OWN session under the listing's lock, after the caller's read-only transaction is
        # ended; a caller that holds writes keeps the previous behaviour (a savepoint of its transaction)
        iso = None if self.__dict__.get("_isolated") else self._isolation(asset)
        if iso is not None and self._release_caller_transaction():
            self._remark_isolated(iso, asset, target)
            return
        try:
            with self.session.begin_nested():
                mark_indexed(self.session, asset.symbol, today=self.today)
        except (LMFError, httpx.HTTPError, OSError) as exc:
            log.warning("synthetic re-mark failed", extra={"symbol": asset.symbol, "error": str(exc)})

    def _remark_isolated(self, iso: tuple, asset, target: date) -> None:
        """``_extend_synthetic`` on its own session: listing lock (then, inside ``mark_indexed``, the index series' own lock
        and isolated download), stored end re-checked under the lock, ONE short write (model bars + coverage + listing
        metadata), committed; the caller's copy of the listing is refreshed. The caller's ``cancel_check`` / ``stage_hook``
        reach the index download (audit LOW-A). A provider / data failure stores nothing and is logged, as before (the run
        warns ``synthetic_series_ends``); a cancel (``JobCancelled``) and a lock wait beyond the limit
        (``OperationTimeoutError``: another ingestion of the listing or of its index series is running) store nothing and
        PROPAGATE - like ``ensure_bars``, a run never goes on with marks that depend on a concurrent ingestion."""
        import httpx
        from sqlalchemy import func, select

        from lmf_quant.config import get_settings
        from lmf_quant.data.ingest_lock import listing_locks
        from lmf_quant.database.models import PriceBar
        from lmf_quant.fixed_income.marking import mark_indexed

        factory, engine = iso
        st = get_settings()
        try:
            with listing_locks(engine, [int(asset.id)], wait_s=st.ingest_lock_wait_seconds,
                               poll_s=st.ingest_lock_poll_seconds, cancel=self.cancel_check, label=asset.symbol):
                s = factory()
                try:
                    last = s.scalar(select(func.max(PriceBar.ts)).where(PriceBar.asset_id == asset.id))
                    if last is None or last.date() < target:       # another process may have re-marked it meanwhile
                        mark_indexed(s, asset.symbol, today=self.today, cancel_check=self.cancel_check,
                                     stage_hook=getattr(self, "stage_hook", None))
                        s.commit()
                except BaseException:
                    s.rollback()
                    raise
                finally:
                    s.close()
        except (JobCancelled, OperationTimeoutError):
            raise
        except (LMFError, httpx.HTTPError, OSError) as exc:
            log.warning("synthetic re-mark failed", extra={"symbol": asset.symbol, "error": str(exc)})
            return
        self._refresh_touched({int(asset.id)}, set())

    # --- ingestion (B4.1.0b) -------------------------------------------------------------------------------------------------
    # ``ensure_bars`` PLANS (coverage, dataset basis, rebase tail), FETCHES every gap - and a full refresh - before writing
    # anything, VALIDATES what came back (quotation unit / currency, rebase verdict, empty refresh or basis download,
    # normalization) and only then WRITES bars, coverage rows (``data_ingestions``), ledger and listing metadata together:
    # a failure, a cancel or a timeout before the write stores nothing and leaves the previous data intact; coverage is never
    # written without its bars.
    # ISOLATED mode (``settings.ingest_isolated``; the caller's session bound to a PostgreSQL engine; the caller's
    # transaction holding no write; a download actually needed): the work runs on its OWN session under the listing's
    # advisory lock (``data.ingest_lock``), held from planning to commit, with every listing / source field re-read after the
    # lock is taken. The caller's read-only transaction is ended before the network, the ingestion session ends its read
    # transaction before every provider call, and the write is ONE short transaction; then the caller's copies of every
    # listing / source row the ingestion wrote (twins of a cross-venue verdict included) are refreshed. Otherwise - nothing to
    # download, a caller that already wrote in its transaction, a session bound to a connection (tests), isolation off - the
    # same steps run in the caller's transaction, as before.
    # Corrective round (review MEDIUM-1): ``ensure_series`` follows the same contract under its own lock class
    # (``ingest_lock.series_lock``); a backtest run keeps its data-quality rows out of the session until it is persisted
    # (``defer_quality``), and the synthetic re-mark / on-demand primary source row are written on short sessions of their
    # own, so no write of the run makes a later download fall back into the caller's transaction.

    cancel_check: Callable[[], bool] | None = None   # cooperative cancel / timeout polled between provider calls (jobs)
    # B4.1.0b corrective round (shared interface with the jobs): called with ("planning" | "fetching" | "persisting",
    # {"kind": "bars" | "series", "label": symbol or series code}) at the start of each phase of an ``ensure_bars`` /
    # ``ensure_series`` that actually downloads (never when nothing is missing); an exception it raises (JobCancelled)
    # propagates and nothing is stored
    stage_hook: Callable[[str, dict], None] | None = None

    def _stage(self, stage: str, kind: str, label) -> None:
        hook = getattr(self, "stage_hook", None)
        if hook is not None:
            hook(stage, {"kind": kind, "label": str(label or "")})

    def ensure_bars(self, asset: Asset, frequency: Frequency, start: date, end: date,
                    source: AssetSource | None = None, *, cancel: Callable[[], bool] | None = None,
                    replace: bool = False) -> IngestionSummary:
        """Download what is missing in [start, end] for the primary source (``price_bars``) or,
        with ``source``, for a secondary source (``source_bars``). Coverage is per provider.

        ``cancel`` (default ``self.cancel_check``): polled before every provider call, while waiting for the listing's lock
        and before the write; True -> ``JobCancelled`` and nothing stored. ``replace`` (``data.backfill``): the stored bars
        and coverage of this provider / frequency are declared invalid - [start, end] is downloaded again and replaces
        them in the same write (they are deleted even when the download fails: they must not be read again)."""
        cancel = cancel or self.cancel_check
        key = (getattr(asset, "id", None), getattr(source or getattr(asset, "pinned_source", None), "id", None),
               frequency.value, start, end, replace)
        failed = self.__dict__.get("_prefetch_failed", {}).pop(key, None)
        if failed is not None:
            raise failed           # the run's download phase met this failure: the same error again, no second call
        try:
            return self._ensure_dispatch(asset, frequency, start, end, source, cancel, replace)
        except LMFError as exc:
            if self.__dict__.get("_prefetching"):
                self.__dict__.setdefault("_prefetch_failed", {})[key] = exc
            raise

    @contextmanager
    def download_phase(self):
        """The download phase of a run (``BacktestRunner.prepare``): an ``ensure_bars`` failure inside it is remembered and
        raised again - the same exception, without a second provider call - by the run's identical ``ensure_bars`` call
        (once). ``forget_download_failures`` drops what the load did not consume."""
        prev = self.__dict__.get("_prefetching", False)
        self._prefetching = True
        try:
            yield self
        finally:
            self._prefetching = prev

    def forget_download_failures(self) -> None:
        self.__dict__.pop("_prefetch_failed", None)

    def db_now(self) -> datetime:
        """The DATABASE clock (``clock_timestamp()``): the clock of ``first_seen_at`` / ``ingested_at`` / ``imported_at``.
        A service without a session (a snapshot replay: nothing is read from the database, the instant is not used) answers
        the process clock."""
        from sqlalchemy import text

        if self.session is None:
            return datetime.now(UTC)
        return self.session.scalar(text("SELECT clock_timestamp()"))

    def newest_ledger_row(self, listing_ids) -> datetime | None:
        """The latest change of the corporate-actions ledger of ``listing_ids``: the greatest ``first_seen_at`` or
        ``superseded_at`` (a download can CLOSE a row without a successor - review MEDIUM-2); None: no row. Not a read of a
        run's data (never recorded): it decides whether a preferred knowledge instant still covers what the run downloaded
        (``BacktestRunner.knowledge_floor``)."""
        from sqlalchemy import func, select

        from lmf_quant.database.models import CorporateAction

        ids = [int(i) for i in listing_ids]
        if self.session is None or not ids:
            return None
        return self.session.scalar(select(func.greatest(func.max(CorporateAction.first_seen_at),
                                                        func.max(CorporateAction.superseded_at))).where(
            CorporateAction.asset_id.in_(ids)))

    def _ensure_dispatch(self, asset, frequency: Frequency, start: date, end: date, source, cancel,
                         replace: bool) -> IngestionSummary:
        iso = self._isolation(asset)
        if iso is None:
            return self._ensure_core(asset, frequency, start, end, source, cancel=cancel, replace=replace)
        plan = self._plan(asset, frequency, start, end, source, replace)
        if plan.early or not plan.gaps:        # nothing to download: no network, no write (reads on the caller's session)
            return self._ensure_core(asset, frequency, start, end, source, cancel=cancel, replace=replace, plan=plan)
        if not self._release_caller_transaction():
            self._note_caller_transaction("bars", getattr(asset, "symbol", None))
            return self._ensure_core(asset, frequency, start, end, source, cancel=cancel, replace=replace, plan=plan)
        self._stage("planning", "bars", getattr(asset, "symbol", None))     # the re-plan under the lock follows
        return self._ensure_isolated(iso, asset, frequency, start, end, source, cancel, replace)

    def _note_caller_transaction(self, kind: str, label) -> None:
        """A download that stays in the caller's transaction (it holds writes): logged and kept for diagnostics
        (``caller_transaction_downloads``) - with the run's data-quality rows deferred (``defer_quality``) a backtest run
        should never get here."""
        log.info(f"ensure_{kind} in the caller's transaction (it holds writes)", extra={"label": label})
        self.__dict__.setdefault("caller_transaction_downloads", []).append((kind, label))

    def _isolation(self, asset) -> tuple | None:
        """(ingestion session factory, engine) when ``ensure_bars`` may run on its own session, else None."""
        if _rebind(asset, None) is False:
            return None
        return self._ingest_isolation()

    def _ingest_isolation(self) -> tuple | None:
        """(ingestion session factory, engine) when an ingestion (bars, series, synthetic re-mark) may run on its own
        session, else None. An ingestion session never opens another one (``ingest_factory=None`` there)."""
        f = self.__dict__.get("ingest_factory", _AUTO)
        if f is None:
            return None
        from lmf_quant.config import get_settings

        if not get_settings().ingest_isolated:
            return None
        if f is _AUTO:
            from sqlalchemy import Engine
            from sqlalchemy.orm import sessionmaker

            try:
                bind = self.session.get_bind()
            except Exception:  # noqa: BLE001 - no bind (a fake session): the caller's session, as before
                return None
            if not isinstance(bind, Engine) or bind.dialect.name != "postgresql":
                return None          # a session bound to a CONNECTION (an outer test transaction) cannot be left
            return sessionmaker(bind=bind, expire_on_commit=False), bind
        bind = f.kw.get("bind")
        return (f, bind) if bind is not None else None

    def _release_caller_transaction(self) -> bool:
        """End the caller's transaction when it has written NOTHING (no pending object, no transaction id assigned - a
        write or a row lock assigns one), so that no request stays idle in transaction during the download. False when it
        holds writes (or a savepoint, or would expire its objects on commit): the ingestion then stays in it, as before."""
        from sqlalchemy import text

        s = self.session
        if s.new or s.dirty or s.deleted:
            return False
        if not s.in_transaction():
            return True
        if s.in_nested_transaction() or s.expire_on_commit:
            return False
        # a write or a row lock assigns a transaction id; an advisory lock (a transaction-level one would end with the commit)
        # held by this connection keeps the caller's transaction as it is too
        if s.connection().scalar(text(
                "SELECT pg_current_xact_id_if_assigned() IS NOT NULL OR EXISTS (SELECT 1 FROM pg_locks "
                "WHERE pid = pg_backend_pid() AND locktype = 'advisory')")):
            return False
        s.commit()              # read-only: nothing is written, the snapshot is released
        return True

    def _ensure_isolated(self, iso: tuple, asset, frequency: Frequency, start: date, end: date, source, cancel,
                         replace: bool) -> IngestionSummary:
        from sqlalchemy import event

        from lmf_quant.config import get_settings
        from lmf_quant.data.ingest_lock import listing_locks

        factory, engine = iso
        st = get_settings()
        s = factory()
        touched_assets, touched_sources = {int(asset.id)}, set()

        def note(sess, _ctx, _instances):
            for o in list(sess.new) + list(sess.dirty):
                if isinstance(o, Asset):
                    touched_assets.add(o.id)
                elif isinstance(o, AssetSource):
                    touched_sources.add(o.id)
                    touched_assets.add(o.asset_id)

        event.listen(s, "before_flush", note)
        ing = MarketDataService(s, self.registry, self.today, ingest_factory=None)
        ing._isolated = True
        ing.stage_hook = getattr(self, "stage_hook", None)      # fetching / persisting (planning: the dispatcher)
        try:
            row = _rebind(asset, s)
            src = s.get(AssetSource, source.id) if source is not None else None
            ids = {int(asset.id)}
            if self._secondary(row, src) is None and frequency == Frequency.D1:
                ids |= {int(t.id) for t in ing._twins(row)}     # the cross-venue verdict may rewrite their rows
            s.commit()                                          # no transaction open while waiting for the lock
            with listing_locks(engine, ids, wait_s=st.ingest_lock_wait_seconds, poll_s=st.ingest_lock_poll_seconds,
                               cancel=cancel, label=getattr(asset, "symbol", "")):
                s.expire_all()                                  # every listing / source field re-read under the lock
                try:
                    summary = ing._ensure_core(row, frequency, start, end, src, cancel=cancel, replace=replace)
                except BaseException:
                    if ing.__dict__.get("_commit_on_error"):
                        s.commit()     # replace: the invalidated history is deleted although the download failed
                    raise
                s.commit()
        except BaseException:
            s.rollback()
            raise
        finally:
            s.close()
        self._refresh_touched(touched_assets, touched_sources)
        return summary

    def _refresh_touched(self, assets: set, sources: set) -> None:
        """H2: the caller's copies of the rows an isolated ingestion wrote (the listing, its twins, their source rows) are
        re-read, so what the caller decides from them next (cross-venue withholding, dataset basis, backfill verdict) is
        what was committed."""
        for obj in list(self.session.identity_map.values()):
            if (isinstance(obj, Asset) and obj.id in assets) or (
                    isinstance(obj, AssetSource) and (obj.id in sources or obj.asset_id in assets)):
                self.session.refresh(obj)

    def _before_fetch(self, cancel, asset) -> None:
        """Before every provider call: the cooperative cancel, and (isolated) the end of the ingestion session's READ
        transaction - nothing is written before the fetch phase ends, so no transaction stays open over the network."""
        if cancel is not None and cancel():
            raise JobCancelled(f"Cancelled during the download of {getattr(asset, 'symbol', asset)}; nothing was stored.")
        if self.__dict__.get("_isolated") and self.session.in_transaction():
            if self.session.new or self.session.dirty or self.session.deleted:
                raise RuntimeError("ingestion session holds unwritten changes before a provider call")
            self.session.commit()

    def _delete_stored(self, asset, secondary, provider, native: Frequency) -> None:
        if secondary:
            repo.delete_source_bars(self.session, asset.id, secondary.provider_id, native.value, provider.code)
        else:
            repo.delete_bars(self.session, asset.id, native.value, provider.code)

    def _plan(self, asset, frequency: Frequency, start: date, end: date, source, replace: bool = False) -> _Plan:
        """What ``ensure_bars`` would download (reads only, no network): the clipped window, the provider, the coverage and
        its gaps, a dataset-basis change. ``early``: nothing to download by construction (imported data, empty window)."""
        summary = IngestionSummary(asset.symbol, frequency.value, (start.isoformat(), end.isoformat()))
        secondary = self._secondary(asset, source)
        prov_row = secondary.provider if secondary else asset.provider
        if prov_row is None or prov_row.code in LOCAL_PROVIDERS:
            synthetic = bool(secondary is None and prov_row is not None and prov_row.code == "model" and (
                    (getattr(asset, "metadata_", None) or {}).get("model") or {}).get("synthetic"))
            return _Plan(summary, early=True, synthetic=synthetic, end=end)
        provider = self.registry.get(prov_row.code)
        last_complete = self.today - timedelta(days=1)
        end = min(end, last_complete)
        if end < start:
            return _Plan(summary, early=True)
        native = provider.check_availability(frequency, start, end, today=self.today)
        symbol = secondary.provider_symbol if secondary else (asset.provider_symbol or asset.symbol)
        symbol, isin_note = self._qualify_cotahist_symbol(asset, provider, symbol)
        p = _Plan(summary, secondary=secondary, provider=provider, native=native, symbol=symbol, isin_note=isin_note)

        covered = [] if replace else repo.covered_ranges(self.session, asset_id=asset.id, frequency=native.value,
                                                         provider_code=provider.code)
        # a provider serving several DATASETS under one code (``dataset_basis``: Alpaca feed iex vs sip) never extends
        # stored bars of another basis: the whole stored history is deleted and re-downloaded on the current basis
        basis = getattr(provider, "dataset_basis", None)
        p.basis = basis
        if basis and covered:
            stale = self._other_basis(asset, native.value, provider.code, basis)
            if stale:
                existing = merge_ranges(covered)
                start, end = min(start, existing[0][0]), max(end, existing[-1][1])
                first = getattr(provider, "first_date", None)        # coverage start of the NEW basis
                if isinstance(first, date) and start < first:
                    start = first
                log.warning("dataset basis changed, refreshing full history",
                            extra={"symbol": asset.symbol, "frequency": native.value, "basis": basis})
                p.basis_old = (repo.load_source_bars(self.session, asset.id, secondary.provider_id, native.value)
                               if secondary else repo.load_bars(self.session, asset.id, native.value))
                p.basis_delete_pending = True     # B3.7 M2-db: executed just before the write, after the fetch succeeded
                p.basis_note = (f"dataset basis changed ({', '.join(stale)} -> {basis}): stored history deleted and "
                                f"re-downloaded in full on {basis} (bases never mixed)")
                summary.full_refresh = True
                covered = []
        p.start, p.end, p.covered = start, end, covered
        p.gaps = missing_ranges(start, end, covered)
        return p

    def _ensure_core(self, asset, frequency: Frequency, start: date, end: date, source=None, *, cancel=None,
                     replace: bool = False, plan: _Plan | None = None) -> IngestionSummary:
        """Plan -> fetch + validate every gap -> write (notes above), on ``self.session``."""
        p = plan or self._plan(asset, frequency, start, end, source, replace)
        summary = p.summary
        if p.early:
            if p.synthetic:
                self._extend_synthetic(asset, p.end)
            return summary  # imported data / empty window: nothing to download
        secondary, provider, native, symbol, basis = p.secondary, p.provider, p.native, p.symbol, p.basis
        start, end, covered, gaps = p.start, p.end, p.covered, p.gaps
        fetched: list[_Fetched] = []
        if gaps and not self.__dict__.get("_isolated"):
            self._stage("planning", "bars", asset.symbol)     # isolated: emitted by the dispatcher before the lock
        try:
            rebase_note = None
            if gaps:
                self._stage("fetching", "bars", asset.symbol)
            for g_start, g_end in gaps:
                tail = self._rebase_tail(asset, secondary, provider, native, g_start, covered)
                self._before_fetch(cancel, asset)
                bars = provider.fetch_bars(symbol, native, tail.index[0].date() if len(tail) else g_start, g_end)
                self._check_provider_unit(asset, secondary, provider, bars)
                rebase_hit = False
                if len(tail):
                    verdict = self._rebase_verdict(tail, bars, provider)
                    summary.rebase.append(verdict)
                    if verdict.get("unit_change"):
                        raise ProviderError(
                            f"UNIT CHANGE: {symbol} now comes from {provider.code} at about x{verdict['max_ratio']:.4g} of "
                            f"the level already stored (worst on {verdict['worst_date']}): a pence / pounds (or similar) "
                            f"change of the quotation unit, not a split. The stored bars and the listing's price_scale "
                            f"({getattr(asset, 'price_scale', 1.0)}) no longer agree with the provider; nothing was stored. "
                            "Check the unit and fix the listing (currency, price_scale) before downloading again.")
                    rebase_hit = bool(verdict["rebased"])
                    if rebase_hit:
                        rebase_note = ("rebase_check=" + json.dumps(verdict, sort_keys=True, separators=(",", ":")) +
                                       " -> history re-downloaded in full (the provider re-based its stored closes "
                                       "without a split event)")
                    kept = bars[bars.index >= pd.Timestamp(g_start, tz="UTC")]
                    kept.attrs = dict(bars.attrs)
                    bars = kept
                provider_note = bars.attrs.get("provider_note")
                provider_lineage = bars.attrs.get("provider_lineage")
                cn_adjustment = bars.attrs.get("cn_adjustment")
                ca_batches = bars.attrs.get("corporate_action_batches")      # B3.6.2: the events behind the download
                # C1 (audit 2026-10-11): a provider whose OWN adjustment is computed as of the download
                # (``retroactive_own_adjustment``: tencent) re-bases the stored history whenever the download carries ANY
                # adjustment (split / bonus, cash dividend, rights, reference-factor step) dated on or after the gap's
                # start - stored bars and new bars never mix two bases (backfill and extension included: the refresh
                # covers the whole stored span in ONE download)
                own_adj = getattr(provider, "retroactive_own_adjustment", False)
                own_events = [d for d in (bars.attrs.get("event_dates") or []) if d >= g_start.isoformat()] \
                    if own_adj else []
                bars, norm = normalize_bars(bars)
                summary.normalization.append(norm.to_dict())
                existing = merge_ranges(covered)
                delete_first = replace and not fetched      # replace: the invalidated history goes with the first write
                if ((bars["split_ratio"] != 1.0).any() or own_events or rebase_hit) and existing:
                    log.warning("split or rebase detected, refreshing full history",
                                extra={"symbol": asset.symbol, "frequency": native.value})
                    full_start = min(start, existing[0][0])
                    full_end = max(end, existing[-1][1])
                    # B3.7 M2-db: fetch FIRST (network, no locks held, a failure deletes nothing), then delete + insert in
                    # the write
                    self._before_fetch(cancel, asset)
                    refreshed = provider.fetch_bars(symbol, native, full_start, full_end)
                    if refreshed is None or refreshed.empty:
                        # B3.7 C7: an empty answer never replaces the stored history (nothing is deleted)
                        raise DataUnavailableError(
                            f"{provider.code} returned no bars for the full refresh of {asset.symbol} "
                            f"({full_start}..{full_end}); the stored history is kept")
                    delete_first = True
                    provider_note = refreshed.attrs.get("provider_note")        # lineage of the download actually stored
                    provider_lineage = refreshed.attrs.get("provider_lineage")
                    cn_adjustment = refreshed.attrs.get("cn_adjustment")
                    ca_batches = refreshed.attrs.get("corporate_action_batches")
                    bars, norm = normalize_bars(refreshed)
                    summary.full_refresh = True
                    g_start, g_end = full_start, full_end
                if norm.incomplete_timestamps:
                    first_bad = pd.Timestamp(norm.incomplete_timestamps[0]).date()
                    log.warning("incomplete bars dropped", extra={
                        "symbol": asset.symbol, "timestamps": norm.incomplete_timestamps})
                    summary.incomplete_bars.extend(norm.incomplete_timestamps)
                    g_end = min(g_end, first_bad - timedelta(days=1))
                if p.basis_delete_pending:
                    if bars.empty:
                        # B3.7 C7: a basis change whose download is empty keeps the old basis (nothing deleted, basis
                        # not advanced); the next ingestion retries the change
                        raise DataUnavailableError(
                            f"{provider.code} returned no bars on the new dataset basis {basis} for {asset.symbol}; "
                            "the stored history on the old basis is kept")
                    p.basis_delete_pending = False
                    delete_first = True
                if g_end < g_start:           # nothing complete in this range: not marked as covered
                    kind = "skip"
                elif (provider.code == "yahoo" and bars.empty and not summary.full_refresh
                      and (asset.listed_at is None or g_end >= asset.listed_at)):
                    kind = "empty"
                else:
                    kind = "success"
                fetched.append(_Fetched(g_start, g_end, bars, delete_first, cn_adjustment, summary.full_refresh, kind,
                                        provider_note, provider_lineage, ca_batches, rebase_note))
                if kind == "success" and summary.full_refresh:
                    break
            if cancel is not None and cancel():
                raise JobCancelled(f"Cancelled before storing the download of {asset.symbol}; nothing was stored.")
            if gaps:
                self._stage("persisting", "bars", asset.symbol)
        except BaseException:
            if replace:      # the caller declared the stored history invalid: it never stays readable
                self._delete_stored(asset, secondary, provider, native)
                self.session.flush()
                self._commit_on_error = True
            raise
        self._write_fetched(asset, p, fetched)
        if summary.full_refresh and (not secondary or secondary.role == "backfill"):
            # rt5 M1 / rt6 L3, L6: the primary (or the backfill source) was refreshed in full - a prepared SPLICE
            # verdict is marked STALE if (and only if) the bars it checked changed
            from lmf_quant.data.backfill import mark_stale

            mark_stale(self, asset, f"the {'backfill source' if secondary else 'primary'} was refreshed in full on "
                                    f"{self.today} (split or dataset basis change): prepare the backfill again")
        if not secondary and frequency == Frequency.D1 and summary.rows_written:
            self.refresh_cross_venue_copy(asset)
        log.info("ensure_bars", extra={"symbol": asset.symbol, "frequency": frequency.value,
                                       "gaps": len(gaps), "rows": summary.rows_written})
        return summary

    def _write_fetched(self, asset, p: _Plan, fetched: list[_Fetched]) -> None:
        """The write of ``ensure_bars``: every fetched gap, in order (deletes first where planned), with its coverage row,
        listing metadata and ledger events."""
        summary, secondary, provider, native, symbol, basis = (p.summary, p.secondary, p.provider, p.native, p.symbol,
                                                               p.basis)
        for f in fetched:
            if f.delete_first:
                self._delete_stored(asset, secondary, provider, native)
            if secondary:
                written = repo.upsert_source_bars(self.session, asset.id, secondary.provider_id, native.value, f.bars)
            else:
                written = repo.upsert_bars(self.session, asset.id, native.value, asset.provider_id, f.bars)
            if f.cn_adjustment is not None and not secondary:
                # H2: what the own adjustment could NOT do (unsupported events, reference-factor steps, factor check)
                # is kept with the listing, so every run reads it (also from a dataset snapshot: listing metadata)
                meta = dict(asset.metadata_ or {})
                hist = [h for h in meta.get("cn_adjustment", []) if h.get("downloaded") != f.cn_adjustment["downloaded"]]
                meta["cn_adjustment"] = ([] if f.full_refresh else hist)[-9:] + [f.cn_adjustment]
                asset.metadata_ = meta
            if f.kind == "skip":  # nothing complete in this range: do not mark it as covered
                self.session.flush()
                continue
            if f.kind == "empty":
                # audit rt9 L4: an EMPTY Yahoo answer for a range that is not before the listing's first trade is not
                # coverage - it can be an outage or a retired symbol; it is recorded as an 'empty' attempt (never
                # 'success'), so the range is asked again next time. Before the first trade date an empty answer is the
                # truth and stays coverage.
                self.session.add(DataIngestion(
                    asset_id=asset.id, provider_code=provider.code, frequency=native.value, requested_start=f.g_start,
                    requested_end=f.g_end, rows=0, status="empty", finished_at=datetime.now(UTC), source_id=symbol,
                    transformation="empty provider answer: NOT recorded as coverage (the range is asked again)"))
                self.session.flush()
                summary.empty_ranges.append((f.g_start.isoformat(), f.g_end.isoformat()))
                continue
            ingestion = DataIngestion(
                asset_id=asset.id, provider_code=provider.code, frequency=native.value,
                requested_start=f.g_start, requested_end=f.g_end, rows=written, status="success",
                finished_at=datetime.now(UTC), source_id=symbol,
                transformation="; ".join(filter(None, [
                    ("history BACKFILL source of the asset (stored in source_bars; used only before the primary's "
                     "boundary, on its prepared verdict)" if secondary.role == "backfill"
                     else "secondary source of the asset (stored in source_bars)") if secondary else None,
                    f.provider_note,
                    p.isin_note,
                    f.rebase_note,
                    # the basis is always in the lineage as a token (an empty download has no provider note)
                    f"dataset_basis={basis}" if basis else None,
                    p.basis_note,
                    # audit 2026-10-19 LOW-2: what the basis change changed in the stored history (dates, columns)
                    ("basis_refresh_diff=" + json.dumps(refresh_diff(p.basis_old, f.bars), sort_keys=True,
                                                        separators=(",", ":"))) if p.basis_note else None,
                    (f"provider_lineage={json.dumps(f.provider_lineage, sort_keys=True, separators=(',', ':'))}"
                     if f.provider_lineage else None),
                ])) or None,
            )
            self.session.add(ingestion)
            if basis:
                self._record_basis(asset, secondary, basis)
            self.session.flush()
            # B3.6.2: the download's events go to the append-only ledger (the bars are not touched; a full refresh
            # never deletes ledger rows)
            ca = ingest_download(self, asset, secondary, provider, {"corporate_action_batches": f.ca_batches},
                                 (f.g_start, f.g_end), ingestion)
            if ca is not None:
                summary.corporate_actions.extend(ca["batches"])
            summary.downloaded_ranges.append((f.g_start.isoformat(), f.g_end.isoformat()))
            summary.rows_written += written

    def _twins(self, asset) -> list:
        """Active listings of the same provider, root symbol and currency on ANOTHER venue (``data.cross_venue``)."""
        from sqlalchemy import select

        root = root_symbol(asset.symbol)
        if not root or asset.provider_id is None:
            return []
        return [t for t in self.session.scalars(select(Asset).where(
            Asset.provider_id == asset.provider_id, Asset.id != asset.id, Asset.is_active.is_(True)))
            if root_symbol(t.symbol) == root and (t.exchange or "").upper() != (asset.exchange or "").upper()
            and t.currency == asset.currency]

    def refresh_cross_venue_copy(self, asset: Asset, cascade: bool = True) -> dict | None:
        """Detect (and store in ``asset.metadata_["cross_venue_copy"]``) the days of this listing's STORED daily bars that
        are a verbatim copy of a TWIN listing on another venue (``data.cross_venue``). Idempotent: the verdict is rewritten
        only when it changed (the run time is not part of the comparison); a listing without twins or copies loses a stale
        verdict. cascade: the twins are refreshed too. Returns the stored verdict (or None)."""
        verdict = None
        twins = self._twins(asset)
        if twins:
            mine = self._stored_bars(asset, Frequency.D1.value, date(1900, 1, 1), date(2100, 1, 1))
            for t in twins:
                found = detect_copies(asset, t, mine, self._stored_bars(t, Frequency.D1.value, date(1900, 1, 1),
                                                                         date(2100, 1, 1)))
                if found is not None:
                    verdict = found
                    break
        meta = dict(asset.metadata_ or {})
        old = meta.get("cross_venue_copy")
        strip = lambda v: None if v is None else {k: x for k, x in v.items() if k != "detected_at"}   # noqa: E731
        if strip(old) != strip(verdict):
            if verdict is None:
                meta.pop("cross_venue_copy", None)
            else:
                meta["cross_venue_copy"] = verdict
            asset.metadata_ = meta
            self.session.flush()
        if cascade:          # the twin's own verdict depends on these bars too (its ingestion may have come first)
            for t in twins:
                self.refresh_cross_venue_copy(t, cascade=False)
        return verdict

    def _rebase_tail(self, asset: Asset, secondary: AssetSource | None, provider, native: Frequency, g_start: date,
                     covered: list[tuple[date, date]]) -> pd.DataFrame:
        """The last ``provider.rebase_overlap_bars`` STORED bars before an incremental gap (empty when the provider
        does not re-base retroactively, nothing is stored before the gap, or the gap is the first download)."""
        n = int(getattr(provider, "rebase_overlap_bars", 0) or 0)
        if n <= 0 or not covered:
            return pd.DataFrame()
        first = merge_ranges(covered)[0][0]
        if g_start <= first:
            return pd.DataFrame()
        lookback = max(first, g_start - timedelta(days=60 if not native.is_intraday else 10))
        end = g_start - timedelta(days=1)
        if secondary:
            stored = self._stored_source_bars(asset, secondary.provider_id, native.value, lookback, end)
        else:
            stored = self._stored_bars(asset, native.value, lookback, end)
        return stored.tail(n) if len(stored) else pd.DataFrame()

    @staticmethod
    def _rebase_verdict(tail: pd.DataFrame, fresh: pd.DataFrame, provider) -> dict:
        """Compare the stored closes of the overlap with the provider's fresh ones: ``rebased`` when any ratio differs
        from 1 by more than the provider's ``rebase_tolerance`` (default 0.5%). No common bar = inconclusive."""
        tol = float(getattr(provider, "rebase_tolerance", 0.005))
        common = tail.index.intersection(fresh.index)
        old, new = tail.loc[common, "close"], fresh.loc[common, "close"]
        ok = (old > 0) & (new > 0)
        if not len(common) or not ok.any():
            return {"checked": 0, "rebased": False, "inconclusive": True, "tolerance": tol,
                    "stored": [d.date().isoformat() for d in tail.index]}
        ratio = (new[ok] / old[ok])
        dev = (ratio - 1.0).abs()
        worst = dev.idxmax()
        # a x100 / x0.01 move of the overlap (within 10%) is a change of the QUOTATION UNIT (pence <-> pounds), never a split
        # without an event: it is refused, not re-downloaded under the listing's old scale (audit rt9 L9)
        unit = (((ratio > 90.0) & (ratio < 111.0)) | ((ratio > 0.009) & (ratio < 0.0111))).any()
        return {"checked": int(ok.sum()), "rebased": bool((dev > tol).any()), "inconclusive": False, "tolerance": tol,
                "max_ratio": float(ratio.loc[worst]), "worst_date": worst.date().isoformat(),
                "dates": [d.date().isoformat() for d in ratio.index], **({"unit_change": True} if unit else {})}

    @staticmethod
    def _check_provider_unit(asset: Asset, secondary: AssetSource | None, provider, bars: pd.DataFrame) -> None:
        """Audit rt9 L9: every Yahoo download of a listing that has a price_scale or a European calendar is compared with the
        listing's registered currency / scale. ``bars.attrs["provider_currency"]`` is Yahoo's own label ("GBp", "GBP", "EUR"):
        a label that normalises to another (currency, scale) than the listing's means the quotation unit changed under the
        stored bars - the ingestion STOPS (nothing is stored), the operator decides. No label (an index) = nothing to compare."""
        if secondary is not None or provider.code != "yahoo":
            return
        label = bars.attrs.get("provider_currency")
        if not isinstance(label, str) or not label:
            return
        scale = float(getattr(asset, "price_scale", 1.0) or 1.0)
        if scale == 1.0 and getattr(asset, "calendar", None) not in EUROPE_CALENDARS:
            return
        from lmf_quant.core.currencies import normalize_currency

        try:
            cur, sc = normalize_currency(label)
        except ValidationError:
            return
        if cur != asset.currency or abs(sc - scale) > 1e-12:
            raise ProviderError(
                f"UNIT/CURRENCY CHANGE: {provider.code} now labels {asset.provider_symbol or asset.symbol} '{label}' "
                f"({cur}, scale {sc:g}) but the listing is registered as {asset.currency} with price_scale {scale:g}. Bars "
                "were NOT stored: they would be read at the wrong level. Check the quotation and fix the listing first.")

    def _check_basis(self, asset: Asset, frequency: Frequency, source: AssetSource | None) -> None:
        """Bars of another dataset basis are never served (audit rt5, LOW): after ``ensure_bars`` every stored ingestion
        of a provider with a ``dataset_basis`` is on its current basis; if one is not (an early return of
        ``ensure_bars``), the read is refused instead of mixing bases."""
        secondary = self._secondary(asset, source)
        prov_row = secondary.provider if secondary else asset.provider
        if prov_row is None or prov_row.code in LOCAL_PROVIDERS or self.registry is None:
            return
        try:
            provider = self.registry.get(prov_row.code)
        except ValidationError:
            return
        basis = getattr(provider, "dataset_basis", None)
        if not basis:
            return
        native = self._native_frequency(prov_row.code, frequency)
        other = self._other_basis(asset, native.value, prov_row.code, basis)
        if other:
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: {asset.symbol} has stored {prov_row.code} bars on {', '.join(other)} but the "
                f"provider now serves {basis}: the series would mix two datasets.",
                suggestion="Ingest the listing again (a full refresh on the current basis).")

    def _other_basis(self, asset: Asset, frequency: str, provider_code: str, basis: str) -> list[str]:
        """Bases (as written in the lineage) of the stored successful ingestions of this listing/provider/frequency
        that are NOT ``basis`` - empty when every stored ingestion is on ``basis``. An ingestion without a recognizable
        basis counts as another basis ("unknown basis")."""
        from sqlalchemy import select

        rows = self.session.scalars(select(DataIngestion.transformation).where(
            DataIngestion.asset_id == asset.id, DataIngestion.frequency == frequency,
            DataIngestion.provider_code == provider_code, DataIngestion.status == "success")).all()
        found = {_lineage_basis(t or "", provider_code) or "unknown basis" for t in rows}
        return sorted(found - {basis})

    def _record_basis(self, asset: Asset, secondary: AssetSource | None, basis: str) -> None:
        """The dataset basis of the stored bars, on the listing's source row (``asset_sources.metadata``)."""
        # the repository directly, not the recordable ``_asset_sources`` hook: this is a write, not a read of the run
        row = secondary or next((r for r in self._repo_sources(asset)
                                 if r.role == "primary" and r.provider_id == asset.provider_id), None)
        if row is not None and (row.metadata_ or {}).get("dataset_basis") != basis:
            row.metadata_ = {**(row.metadata_ or {}), "dataset_basis": basis}

    def load_bars(self, asset: Asset, frequency: Frequency, start: date, end: date,
                  source: AssetSource | None = None, complement: bool = True,
                  suspension_calendars: frozenset[str] | None = None,
                  closure_calendars: frozenset[str] | None = None, alias_complement: bool = True) -> pd.DataFrame:
        """Stored bars of the primary source (or of ``source``). Daily primary bars are
        complemented with stored secondary bars for sessions the primary lacks, when the sources
        agree; what was filled is in ``bars.attrs["complemented"]``. ``suspension_calendars``: the calendars whose
        trading-suspension fillers are withheld (the run's execution rules, ``execution_rules.suspension_calendars``);
        None = the baseline ``calendars.SUSPENSION_BARS_WITHHELD`` (XTAI). ``closure_calendars``: the calendars whose
        evidenced closures (``calendars.EVIDENCED_CLOSURES``, rules_v4) are non-sessions, so a provider bar on such a
        day is withheld too; None = the library calendar (the baseline of every version before rules_v4).
        ``alias_complement`` (rules_v8: False): whether a secondary source registered under an ALIAS (``PETR4.B3``: bars
        fetched when a run pins that alias) may complement the primary's missing sessions - from rules_v8 on it never does
        (a run of the alias must not change the primary series of later runs); older rules keep True (reruns unchanged)."""
        secondary = self._secondary(asset, source)
        prov_code = secondary.provider.code if secondary else (asset.provider.code if asset.provider else None)
        native = self._native_frequency(prov_code, frequency)
        if secondary:
            bars = self._stored_source_bars(asset, secondary.provider_id, native.value, start, end)
            info = []
        else:
            bars = self._stored_bars(asset, native.value, start, end)
            info = (self._complement(asset, native, start, end, bars, alias_complement=alias_complement)
                    if complement and native == Frequency.D1 else [])
            for i in info:
                bars = i.pop("_bars")
        # rt7 M6: bars before an OFFICIAL listing date (a predecessor's spliced history) are not tradable
        bars, cut = cut_before_official_listing(bars, asset)
        copied = None
        if secondary is None:        # rt8 H1: days a provider served under this code that belong to a twin on another venue
            bars, copied = withhold_cross_venue_copy(bars, asset)
        withheld = suspended = None
        if native == Frequency.D1:
            # B3.5.5: provider filler bars on non-sessions (XKRX) never become tradable sessions; the stored rows stay
            bars, withheld = withhold_non_session_bars(bars, self.listing_calendar(asset)[0], closure_calendars)
            # rt7 M5: suspension fillers on real sessions (zero volume, flat) are not tradable either
            bars, suspended = withhold_suspension_bars(bars, self.listing_calendar(asset)[0], suspension_calendars)
        if native != frequency:
            bars = resample_bars(bars, frequency)
        bars.attrs["complemented"] = [i for i in info if i["filled"]]
        bars.attrs["crosscheck"] = [{"provider": i["provider"], **i["check"]} for i in info if "check" in i]
        bars.attrs["source"] = {"provider": prov_code, "role": "secondary" if secondary else "primary"}
        if withheld:
            bars.attrs["non_session_withheld"] = withheld
        if suspended and suspended.get("withheld"):
            bars.attrs["suspension_withheld"] = suspended
        if suspended and suspended.get("close_only"):
            bars.attrs["close_only"] = suspended["close_only"]       # rules_v6: open / high / low are NaN there (rt9 M4)
        if cut:
            bars.attrs["before_listing_cut"] = cut
        if copied:
            bars.attrs["cross_venue_copy"] = copied
        return bars

    def _complement(self, asset: Asset, native: Frequency, start: date, end: date, bars: pd.DataFrame,
                    alias_complement: bool = True) -> list[dict]:
        out = []
        sources = self._asset_sources(asset)
        primary = next((r for r in sources if r.role == "primary"), None)
        for src in sources:
            if src.role != "secondary" or bars.empty:
                continue
            if src.alias and not alias_complement:     # rules_v8: alias-pinned bars never complement the primary
                continue
            sec = self._stored_source_bars(asset, src.provider_id, native.value, start, end)
            if sec.empty:
                continue
            conv, how = to_primary_basis(sec, src.price_basis, primary.price_basis if primary else "provider",
                                         self._split_events(asset, native.value))
            if conv is None:
                out.append({"provider": src.provider.code, "filled": 0, "dates": [], "skipped_reason": how, "_bars": bars})
                continue
            check = compare(bars, conv)
            bars, info = complement(bars, conv)
            out.append({"provider": src.provider.code, "transformation": how, **info, "_bars": bars,
                        "check": {k: check[k] for k in ("overlap", "discrepancies", "median_abs_diff", "verdict",
                                                        "tolerance")} | {"worst": check["worst"][:5]}})
        return out

    # --- history backfill (rules_v2, data.backfill) -----------------------------------------------------------------

    def backfill_verdict(self, asset: Asset) -> dict | None:
        """The listing's backfill source and its PREPARED verdict (``data.backfill``) as one JSON record, or None when
        the listing has no backfill source. A recording records it; a snapshot replay reads the recorded one."""
        src = next((r for r in self._repo_sources(asset) if r.role == "backfill"), None)
        if src is None:
            return None
        return {"provider": src.provider.code, "provider_id": src.provider_id, "provider_symbol": src.provider_symbol,
                "alias": src.alias, "price_basis": src.price_basis,
                "verdict": ((src.metadata_ or {}).get("backfill") or {}).get("verdict")}

    def backfill_frame(self, asset: Asset, rec: dict, start: date, end: date) -> pd.DataFrame:
        """STORED bars of the backfill source in [start, end] (never downloaded here), non-sessions withheld."""
        bars = self._stored_source_bars(asset, rec["provider_id"], Frequency.D1.value, start, end)
        return withhold_non_session_bars(bars, self.listing_calendar(asset)[0])[0]

    def backfill_primary(self, asset: Asset, start: date, end: date) -> pd.DataFrame:
        """STORED primary bars in [start, end] alone (no complement), non-sessions withheld."""
        bars = self._stored_bars(asset, Frequency.D1.value, start, end)
        return withhold_non_session_bars(bars, self.listing_calendar(asset)[0])[0]

    def apply_backfill(self, asset: Asset, frequency: Frequency, start: date, end: date, primary: pd.DataFrame,
                       rec: dict) -> tuple[pd.DataFrame, dict]:
        """``primary`` (the run's primary bars from the boundary, possibly empty when the run ends before it) preceded
        by the stored backfill bars in [start, boundary) when the listing's PREPARED verdict is SPLICE and its SHA-256
        still match the stored bars (else STALE: nothing spliced). Reads only - no download, no decision."""
        from lmf_quant.data import backfill as bf

        v = rec.get("verdict") or {}
        info = {"provider": rec["provider"], "provider_symbol": rec["provider_symbol"], "alias": rec.get("alias"),
                "primary_provider": asset.provider.code if asset.provider else None, "rule": bf.RULE,
                "status": v.get("status") or "NOT_PREPARED", "reason": v.get("reason"),
                "prepared_at": v.get("prepared_at"), "boundary": v.get("boundary"), "spliced": False}
        if frequency != Frequency.D1:
            return primary, {**info, "reason": "history backfill applies to daily bars only"}
        if v.get("status") != bf.SPLICE:
            return primary, info
        boundary = date.fromisoformat(v["boundary"])
        w0, w1 = (date.fromisoformat(x) for x in v["window"])
        src_now = self.backfill_frame(asset, rec, date.fromisoformat(v["from"]), w1)
        prim_now = self.backfill_primary(asset, w0, w1)
        if bf.frame_sha(src_now) != v["source_sha256"] or bf.frame_sha(prim_now) != v["primary_sha256"]:
            return primary, {**info, "status": bf.STALE,
                             "reason": "the stored bars no longer match the prepared verdict (re-based or "
                                       "re-downloaded "
                                       "after the preparation): prepare the backfill again"}
        conv, how = to_primary_basis(src_now, rec["price_basis"], next(
            (r.price_basis for r in self._asset_sources(asset) if r.role == "primary"), "provider"),
            self._split_events(asset, frequency.value))
        lo, hi = pd.Timestamp(max(start, date.fromisoformat(v["from"])), tz="UTC"), pd.Timestamp(boundary, tz="UTC")
        pre = conv[(conv.index >= lo) & (conv.index < hi) & (conv.index <= pd.Timestamp(end, tz="UTC"))]
        pre = apply_price_scale(pre, getattr(asset, "price_scale", None))
        out = bf.splice(primary, pre)
        for k in ("complemented", "crosscheck", "source", "non_session_withheld", "suspension_withheld",
                   "before_listing_cut", "cross_venue_copy", "price_scale", "close_only"):
            if k in primary.attrs:
                out.attrs[k] = primary.attrs[k]
        if len(pre) == 0:
            return out, {**info, "reason": "no backfill bar inside the run's window"}
        return out, {**info, "spliced": True, "from": pre.index[0].date().isoformat(),
                     "to": pre.index[-1].date().isoformat(), "bars": len(pre), "transformation": how,
                     "check": v.get("check"), "boundary_return": v.get("boundary_return"),
                     "identity_checks": v.get("identity_checks"), "trimmed_start": v.get("trimmed_start"),
                     "algorithm": v.get("algorithm"),
                     "volume": f"DATA NOT AVAILABLE before {boundary} (the backfill source's volume is another basis; "
                               f"kept in source_bars, readable through the alias {rec.get('alias')})",
                     "survivorship": bf.SURVIVORSHIP_NOTE}

    def crosscheck(self, asset: Asset, frequency: Frequency, start: date, end: date, download: bool = True) -> dict:
        """Compare every secondary source with the primary on the primary's price basis."""
        sources = self._asset_sources(asset)
        primary = next((r for r in sources if r.role == "primary"), None)
        if download:
            self.ensure_bars(asset, frequency, start, end)
        prim = self.load_bars(asset, frequency, start, end, complement=False)
        results = []
        for src in sources:
            if src.role != "secondary":
                continue
            entry = {"provider": src.provider.code, "provider_symbol": src.provider_symbol, "alias": src.alias,
                     "price_basis": src.price_basis}
            try:
                if download:
                    self.ensure_bars(asset, frequency, start, end, source=src)
                sec = self.load_bars(asset, frequency, start, end, source=src)
            except (DataUnavailableError, ProviderError) as exc:
                results.append({**entry, "verdict": "DATA NOT AVAILABLE", "error": str(exc)})
                continue
            if sec.empty:
                results.append({**entry, "verdict": "DATA NOT AVAILABLE", "error": "no bars from this source"})
                continue
            conv, how = to_primary_basis(sec, src.price_basis, primary.price_basis if primary else "provider",
                                         self._split_events(asset, self._native_frequency(
                                             asset.provider.code if asset.provider else None, frequency).value))
            if conv is None:
                results.append({**entry, "verdict": "not comparable", "transformation": how})
                continue
            results.append({**entry, "transformation": how, **compare(prim, conv)})
        return {"symbol": asset.symbol, "primary": {"provider": primary.provider.code if primary else None,
                                                    "price_basis": primary.price_basis if primary else None,
                                                    "bars": len(prim)},
                "start": start.isoformat(), "end": end.isoformat(), "secondaries": results}

    def _native_frequency(self, provider_code: str | None, frequency: Frequency) -> Frequency:
        if provider_code is None or provider_code in LOCAL_PROVIDERS:
            return frequency if frequency == Frequency.D1 or frequency.is_intraday else Frequency.D1
        return self.registry.get(provider_code).capabilities.source_frequency(frequency) or frequency

    def get_bars(self, asset: Asset, frequency: Frequency, start: date, end: date,
                 source: AssetSource | None = None, suspension_calendars: frozenset[str] | None = None,
                 closure_calendars: frozenset[str] | None = None, alias_complement: bool = True) -> pd.DataFrame:
        self.ensure_bars(asset, frequency, start, end, source=source)
        self._check_basis(asset, frequency, source)
        bars = self.load_bars(asset, frequency, start, end, source=source, suspension_calendars=suspension_calendars,
                              closure_calendars=closure_calendars, alias_complement=alias_complement)
        if bars.empty:
            raise DataUnavailableError(
                f"No {frequency.value} data for {asset.symbol} between {start} and {end}.",
                suggestion="Check the ticker/provider symbol or choose another period.",
                no_bars=True,
            )
        return apply_price_scale(bars, getattr(asset, "price_scale", None))

    def listing_calendar(self, listing) -> tuple[str | None, str]:
        """(calendar, basis) of a listing as this data service sees it: the live rule (``calendars.listing_calendar``).
        A snapshot replay overrides it with the calendar recorded when the snapshot was taken."""
        return listing_calendar(listing)

    def quality(self, asset: Asset, frequency: Frequency, start: date, end: date,
                bars: pd.DataFrame | None = None, persist: bool = True,
                profile: str | None = None, closure_calendars: frozenset[str] | None = None) -> QualityReport:
        """Quality report with the check set of the listing's class (``quality_profile``); the
        runner passes ``profile="continuous_future"`` for a series built from contracts."""
        from lmf_quant.data.adjustments import provider_adjustment_deviation, total_return_factor

        if bars is None:
            bars = self.load_bars(asset, frequency, start, end, closure_calendars=closure_calendars)
        profile = profile or quality_profile(getattr(asset, "instrument_type", None), asset.asset_class)
        terms = None
        if profile == "future":
            t = self.future_terms(asset)
            terms = {"last_trade_date": t.last_trade_date, "multiplier": t.multiplier} if t is not None else None
        factor, _ = total_return_factor(bars["close"], bars["dividends"])
        report = build_quality_report(
            bars, frequency, self.listing_calendar(asset)[0],
            start=max(pd.Timestamp(start, tz="UTC"), bars.index[0]) if len(bars) else start,
            end=min(pd.Timestamp(end, tz="UTC"), bars.index[-1]) if len(bars) else end,
            provider_adj_deviation=provider_adjustment_deviation(bars, factor),
            volume_expected=asset.asset_class not in ("index", "fx", "rate"),
            profile=profile, future_terms=terms, closures=closure_calendars,
        )
        withheld = bars.attrs.get("non_session_withheld")
        if withheld:
            report.alerts.append(non_session_alert(withheld))
        if bars.attrs.get("suspension_withheld"):
            report.alerts.append(suspension_alert(bars.attrs["suspension_withheld"]))
        if bars.attrs.get("close_only"):
            report.alerts.append(close_only_alert(bars.attrs["close_only"]))
        if float(getattr(asset, "price_scale", 1.0) or 1.0) != 1.0:      # rt9 L8: the adjusted close of a pence line
            report.warnings = [w + PENCE_ADJ_NOTE if "provider's adjusted close" in w else w for w in report.warnings]
        if bars.attrs.get("before_listing_cut"):
            report.alerts.append(listing_cut_alert(bars.attrs["before_listing_cut"]))
        if bars.attrs.get("cross_venue_copy"):
            report.alerts.append(cross_venue_copy_alert(bars.attrs["cross_venue_copy"]))
        else:
            verdict = ((asset.metadata_ or {}).get("cross_venue_copy")) or {}
            if verdict.get("decision") in ("origin", "unresolved"):
                report.alerts.append(cross_venue_copy_alert(verdict))
        if persist and len(bars):
            row = DataQualityReport(
                asset_id=asset.id, frequency=frequency.value,
                period_start=bars.index[0].date(), period_end=bars.index[-1].date(),
                score=report.score, report=report.to_dict(),
            )
            deferred = self.__dict__.get("_deferred_quality")
            if deferred is not None:
                deferred.append(row)        # added at the run's persistence (``defer_quality``)
            else:
                self.session.add(row)
        return report

    @contextmanager
    def defer_quality(self):
        """B4.1.0b corrective round (MEDIUM-1): inside the block the data-quality rows of ``quality(persist=True)`` are KEPT
        here instead of being added to the session - a backtest run's session then holds no write before its last
        download, so every download after the load (benchmark, FX, series, contracts, late-entry pad) leaves the caller's
        read-only transaction and runs isolated. ``add_deferred_quality`` adds them (the run's persistence); whatever was
        not added when the block ends is DISCARDED (a run that failed or was not persisted - its session was rolled back
        before as well). Nothing reads these rows during a run. Nested blocks restore the outer buffer."""
        prev = self.__dict__.get("_deferred_quality")
        self._deferred_quality = []
        try:
            yield self._deferred_quality
        finally:
            self._deferred_quality = prev

    def add_deferred_quality(self) -> int:
        """Add the data-quality rows kept by ``defer_quality`` to the session, in the order they were produced; returns how
        many (none outside a block)."""
        rows = self.__dict__.get("_deferred_quality")
        if not rows:
            return 0
        self.session.add_all(rows)
        n = len(rows)
        rows.clear()
        return n

    # --- scalar series (macro, rates, FX) ---------------------------------------------------

    def data_series(self, code: str):
        row = self.find_series(code)
        if row is None:
            raise ValidationError(f"Unknown data series '{code}'. Register it first (POST /series).")
        return row

    def ensure_series(self, code: str, start: date, end: date) -> dict:
        """Download the uncovered part of [start, end]. Coverage is recorded only up to the last
        observation actually published, so late publications (monthly/quarterly indicators) are
        fetched again later instead of leaving a permanent hole. Future-dated observations
        (e.g. the Selic target) are dropped and the drop is recorded as a transformation.

        B4.1.0b corrective round (review MEDIUM-1), same contract as ``ensure_bars``: PLAN (reads) -> FETCH every gap (no
        write before the last one came back) -> ONE write of coverage rows, observations, revisions and the series row. A
        failure inside the history, a cancel (``cancel_check``) or a timeout before the write stores nothing (the stored
        data stay as they were); a failure of the tail after the stored history only is reported (``update_failed``) and
        the gaps fetched before it are stored, as before. ISOLATED mode (as ``ensure_bars``: the caller's session bound to
        a PostgreSQL engine and holding no write, a download actually needed): the caller's read-only transaction is ended,
        the work runs on its OWN session under the series' advisory lock (``data.ingest_lock.series_lock``, keyed by
        ``data_series.id``) held from the re-plan to the commit - the series row and its coverage are read again under the
        lock, the ingestion session ends its read transaction before every provider call, the series row is re-read FOR
        UPDATE in the write, which refuses a series whose provider / source / frequency changed meanwhile - then the
        caller's copy of the series row is refreshed. Otherwise the same steps run in the caller's transaction."""
        row = self.data_series(code)
        provider = self.registry.get(row.provider_code)
        end = min(end, self.today - timedelta(days=1))
        summary = {"series": row.code, "downloaded": [], "rows": 0, "revisions": 0, "future_dropped": 0}
        if end < start:
            return summary
        covered = repo.covered_ranges(self.session, data_series_id=row.id, frequency=row.frequency)
        gaps = missing_ranges(start, end, covered)
        if not gaps:                  # nothing to download: no network, no write
            self.session.flush()
            return summary
        cancel = self.cancel_check
        self._stage("planning", "series", row.code)
        iso = self._ingest_isolation()
        if iso is not None and self._release_caller_transaction():
            return self._ensure_series_isolated(iso, row, start, end, cancel)
        if iso is not None:
            self._note_caller_transaction("series", row.code)
        self._ensure_series_core(row, provider, gaps, summary, cancel)
        self.session.flush()
        return summary

    def _ensure_series_isolated(self, iso: tuple, row, start: date, end: date, cancel) -> dict:
        from lmf_quant.config import get_settings
        from lmf_quant.data.ingest_lock import series_lock
        from lmf_quant.database.models import DataSeries

        factory, engine = iso
        st = get_settings()
        row_id, code = int(row.id), row.code
        with series_lock(engine, row_id, wait_s=st.ingest_lock_wait_seconds, poll_s=st.ingest_lock_poll_seconds,
                         cancel=cancel, label=code):
            s = factory()
            ing = MarketDataService(s, self.registry, self.today, ingest_factory=None)
            ing._isolated = True
            ing.stage_hook = getattr(self, "stage_hook", None)
            try:
                fresh = s.get(DataSeries, row_id)              # every field read again under the lock
                if fresh is None or fresh.code != code:
                    raise ValidationError(f"Data series '{code}' was removed or renamed while waiting for its ingestion "
                                          "lock; nothing was stored.")
                provider = ing.registry.get(fresh.provider_code)
                summary = {"series": fresh.code, "downloaded": [], "rows": 0, "revisions": 0, "future_dropped": 0}
                gaps = missing_ranges(start, end, repo.covered_ranges(s, data_series_id=row_id,
                                                                      frequency=fresh.frequency))
                if gaps:              # empty: another ingestion stored it while this one waited for the lock
                    ing._ensure_series_core(fresh, provider, gaps, summary, cancel)
                s.commit()
            except BaseException:
                s.rollback()
                raise
            finally:
                s.close()
        for obj in list(self.session.identity_map.values()):     # the caller's copy of the series row: what was committed
            if isinstance(obj, DataSeries) and obj.id == row_id:
                self.session.refresh(obj)
        return summary

    def _ensure_series_core(self, row, provider, gaps: list, summary: dict, cancel) -> None:
        """Fetch + validate every gap of ``ensure_series``, then write them all (notes there), on ``self.session``."""
        grace = SERIES_GRACE_DAYS.get(row.frequency, 10)
        identity = (row.provider_code, row.source_id, row.frequency)
        last_observation = row.last_observation      # as the history grows gap by gap (the tail-failure rule reads it)
        fetched: list[tuple] = []
        self._stage("fetching", "series", row.code)
        for g_start, g_end in gaps:
            self._before_fetch(cancel, row.code)
            started = datetime.now(UTC)     # the coverage row's started_at: this gap's fetch (audit LOW-E), finished_at
            try:                            # its answer - never the later write transaction's now()
                obs = provider.fetch_series(row.source_id, g_start, g_end)
            except ProviderError as exc:
                if last_observation is None or g_start <= last_observation:
                    raise                  # a hole inside the history: no result without it
                # only the tail after the stored history failed: the stored data stay usable and
                # the caller sees the real last observation (coverage warnings), nothing is filled
                log.warning("series update failed, stored data used", extra={
                    "series": row.code, "gap": f"{g_start}..{g_end}", "error": str(exc)})
                summary["update_failed"] = f"{g_start}..{g_end}: {exc}"
                continue
            retrieved = datetime.now(UTC)
            # provenance exposed by the provider (same attrs convention as the bars path: ``provider_note``,
            # ``provider_lineage``), read before any filtering; persisted whole (``transformation`` is TEXT)
            provider_note = obs.attrs.get("provider_note")
            provider_lineage = obs.attrs.get("provider_lineage")
            notes = []
            future = obs.index.date > self.today if len(obs) else []
            n_future = int(sum(future))
            if n_future:
                obs = obs[~future]
                notes.append(f"future-dated observations dropped: {n_future}")
            settled = g_end < self.today - timedelta(days=grace)  # nothing more can be published
            if len(obs):
                cover_end = g_end if settled else min(g_end, obs.index[-1].date())
                last = obs.index[-1].date()
                last_observation = max(last_observation or last, last)
            else:
                cover_end = g_end if settled else None
            fetched.append((g_start, g_end, obs, started, retrieved, notes, provider_note, provider_lineage, cover_end,
                            n_future))
        if cancel is not None and cancel():
            raise JobCancelled(f"Cancelled before storing the download of {row.code}; nothing was stored.")
        self._stage("persisting", "series", row.code)
        if self.__dict__.get("_isolated"):
            # the write: the series row locked and read again - a re-registration during the fetch is refused
            self.session.refresh(row, with_for_update=True)
            if (row.provider_code, row.source_id, row.frequency) != identity:
                raise ValidationError(f"Data series '{row.code}' changed provider / source / frequency during its "
                                      "download; nothing was stored. Run again.")
        for g_start, g_end, obs, started, retrieved, notes, provider_note, provider_lineage, cover_end, n_future in fetched:
            ingestion = DataIngestion(
                data_series_id=row.id, provider_code=provider.code, source_id=row.source_id,
                frequency=row.frequency, requested_start=g_start,
                requested_end=cover_end if cover_end is not None else g_start,
                rows=len(obs), status="success" if cover_end is not None and cover_end >= g_start else "partial",
                transformation="; ".join(filter(None, [
                    *notes, provider_note,
                    (f"provider_lineage={json.dumps(provider_lineage, sort_keys=True, separators=(',', ':'))}"
                     if provider_lineage else None),
                ])) or None, started_at=started, finished_at=retrieved,
            )
            self.session.add(ingestion)
            self.session.flush()
            written, revisions = repo.upsert_series_observations(self.session, row.id, obs, retrieved, ingestion.id)
            summary["downloaded"].append((g_start.isoformat(), g_end.isoformat()))
            summary["rows"] += written
            summary["revisions"] += revisions
            summary["future_dropped"] += n_future
            if len(obs):
                first, last = obs.index[0].date(), obs.index[-1].date()
                row.first_observation = min(row.first_observation or first, first)
                row.last_observation = max(row.last_observation or last, last)
            row.last_retrieved_at = retrieved
        self.session.flush()

    def load_series(self, code: str, start: date, end: date, ensure: bool = True) -> pd.DataFrame:
        if ensure:
            self.ensure_series(code, start, end)
        row = self.data_series(code)
        frame = self._stored_series(row, start, end)
        return frame if self.series_filter is None else self.series_filter(row, frame)

    def rate_growth(self, code: str, start: date, end: date) -> pd.Series:
        """Cumulative accrual index of a money-market rate series, value 1.0 at the first date.

        The rate published for date d accrues from d to the next observation:
          percent_per_business_day: factor (1 + v/100) per observation
          percent_per_year_act360:  factor (1 + v/100 x days_to_next/360)
        growth(t) = product of the factors of observations strictly before t, so the value at t
        reflects interest earned up to t (the rate dated t is earned after t).
        """
        row = self.data_series(code)
        if row.unit not in ACCRUAL_UNITS:
            raise ValidationError(f"'{code}' ({row.unit}) is not an accrual rate series.")
        obs = self.load_series(code, start, end)["value"]
        if obs.empty:
            raise DataUnavailableError(f"No observations for {code} between {start} and {end}.")
        if row.unit == "percent_per_business_day":
            factor = 1.0 + obs / 100.0
        else:
            days = pd.Series(obs.index, index=obs.index).diff().shift(-1).dt.days.fillna(1)
            factor = 1.0 + obs / 100.0 * days / 360.0
        growth = factor.cumprod().shift(1).fillna(1.0)
        growth.index = growth.index.tz_localize("UTC")
        return growth

    def benchmark_growth(self, code: str, start: date, end: date) -> tuple[pd.Series, str]:
        """Growth index of a series usable as a benchmark and a description of the method."""
        row = self.data_series(code)
        if row.unit in ACCRUAL_UNITS:
            return self.rate_growth(code, start, end), f"{row.code} accrued ({row.unit})"
        obs = self.load_series(code, start - timedelta(days=400), end)["value"]
        if obs.empty:
            raise DataUnavailableError(f"No observations for {code}.")
        if row.unit == "percent_change":
            # value for period [d, next d) becomes known at the end of the period: stamp the
            # compounded index on the NEXT observation date (step function, no interpolation)
            level = (1.0 + obs / 100.0).cumprod()
            level.index = list(obs.index[1:]) + [obs.index[-1] + pd.offsets.MonthBegin(1)]
            method = f"{row.code} compounded period changes, stamped at period end, held flat between"
        elif row.unit == "index":
            level = obs
            method = f"{row.code} index level, held flat between observations"
        elif row.unit in RETURN_UNITS:
            # the return of day d is known at the close of d: the compounded level is stamped on d
            obs = self.load_series(code, start - timedelta(days=10), end)["value"]
            level = (1.0 + obs / RETURN_UNITS[row.unit]).cumprod()
            method = f"{row.code} daily returns ({row.unit}) compounded"
        else:
            raise ValidationError(f"'{code}' ({row.unit}) cannot be used as a benchmark.")
        level.index = pd.DatetimeIndex(level.index).tz_localize("UTC")
        return level, method

    # legacy name used by older call sites
    def daily_rate(self, code: str, start: date, end: date) -> pd.Series:
        """Per-business-day decimal rate (BCB percent_per_business_day series)."""
        obs = self.load_series(code, start, end)["value"] / 100.0
        obs.index = obs.index.tz_localize("UTC")
        return obs

    # --- point-in-time series port (decision path) -------------------------------------------
    # The ONLY door through which a strategy, allocator or universe reads a scalar series. Accrual of interest
    # (rate_growth / daily_rate) and ex-post benchmarks are NOT routed here (explicit decision of the block
    # "horarios de publicacao / PIT por instante": they accrue/compare on the observation date).

    def series_pit(self, code: str, instants, rule: str = INSTANT_V1, strictly_before: bool = False,
                   start: date | None = None, ensure: bool = True,
                   publication: Publication | None = None) -> tuple[pd.Series, dict]:
        """Values of series ``code`` usable at each of ``instants`` (decision instants, UTC; naive = UTC).

        ``instant_v1``: the observation dated D is usable at instant t only if its availability instant
        (``availability.publication_of`` / ``available_at``: lag, time of day, basis) is ``<= t`` (``< t`` with
        ``strictly_before``, a fill at the open - except the equality-causal 00:00 UTC Binance closes).
        ``by_date_v0`` (LEGACY, kept for reruns only): the last observation dated ``<=`` the DATE of the instant -
        it uses a value published later that same day (or 45 days later, for a monthly index): known look-ahead.
        ``strictly_before`` is ignored under by_date_v0 (dates only).

        Nothing is filled: an instant with no available value is NaN. Observations are read through
        ``load_series`` (the stored-read hook ``_stored_series``), so a ``RecordingMarketData`` records them and a
        ``SnapshotMarketData`` replays them bit for bit. Values are the STORED (latest revised) ones: publication
        timing is point-in-time, revisions are not (no vintage selection).

        ``publication`` (instant_v1 only): the publication rule to apply instead of today's table - a snapshot replay
        passes the one RECORDED in the original run's availability table (``availability.publication_from_record``).

        ``start``: first observation date read (default: the first instant's date minus the publication lag and
        ``SERIES_LOOKBACK_DAYS`` of the frequency - an older last observation is not seen: NaN, never guessed).

        Returns ``(values indexed like instants, info)``; info: code, rule, publication record (None under
        by_date_v0), evidence, assumed (+ ``warning = "publication_lag_assumed"``), lag_typical (a catalog metadata
        lag: + ``warning = "publication_lag_typical"``), loaded window, number of
        observations, staleness (Series of Timedelta: instant - availability of the value used; NaT where none)
        and max_staleness. Unknown series or no observation in the window -> DataUnavailableError."""
        from lmf_quant.data.fx import EQUALITY_CAUSAL_FIXINGS

        check_rule(rule)
        index = pd.DatetimeIndex(instants)
        if len(index) == 0:
            raise ValueError("series_pit: no instants.")
        at = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
        if at.isna().any():
            raise ValueError("series_pit: instants must not contain NaT.")
        row = self.find_series(code)
        if row is None:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: unknown data series '{code}' (not registered).")
        pub = None
        if rule != BY_DATE_V0:      # A/IRR without a lag: DataUnavailableError
            pub = publication if publication is not None else publication_of(row)
        first, last = at.min().date(), at.max().date()
        if start is None:
            lookback = SERIES_LOOKBACK_DAYS.get(str(getattr(row.frequency, "value", row.frequency)).upper(), 800)
            start = first - timedelta(days=(pub.lag_days if pub else 0) + lookback)
        obs = self.load_series(row.code, start, last, ensure=ensure)["value"]
        if obs.empty:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: no observation of {row.code} between {start} and "
                                       f"{last}.")
        if pub is not None:
            causal = strictly_before and row.code in EQUALITY_CAUSAL_FIXINGS
            aligned = pit_align(obs, available_at(obs.index, pub), at, strictly_before, causal, index=index)
            evidence = pub.evidence
        else:   # legacy: observation date <= instant date
            aligned = pit_align(obs, obs.index, at.normalize(), index=index)
            evidence = "by_date_v0 (legacy): last observation dated <= the date of the instant"
        assumed = bool(pub is not None and pub.assumed)
        typical = bool(pub is not None and pub.lag_typical)
        stale = aligned.staleness
        info = {"code": row.code, "rule": rule, "publication": pub.record() if pub else None, "evidence": evidence,
                "assumed": assumed, "lag_typical": typical,
                "warning": WARNING_ASSUMED if assumed else (WARNING_TYPICAL if typical else None),
                "loaded": (start.isoformat(), last.isoformat()), "observations": int(len(obs)),
                "available": int(aligned.values.notna().sum()), "staleness": stale,
                "max_staleness": str(stale.max()) if stale.notna().any() else None}
        return aligned.values.rename(row.code), info


# Calendar days of observations read before the first instant (beyond the publication lag) by ``series_pit``:
# a few periods of the frequency, so the last observation published before the first instant is normally present.
SERIES_LOOKBACK_DAYS = {"D": 14, "W": 28, "M": 93, "Q": 276, "A": 800, "IRR": 400}


class PitSeriesPort:
    """Callable ``code -> Series`` aligned point-in-time to a backtest's bar labels: what the runner hands to
    ``strategies.base.MarketData(series_source=...)``.

    ``decision_instants``: the instant at which each bar's signal is decided (normally the bar's close instant,
    ``availability.bar_instants(...).close``; for a union index of several calendars the EARLIEST close of the
    label is the conservative choice), either a DatetimeIndex aligned with ``bar_index`` or a zero-argument
    callable returning it - evaluated on the FIRST series request only, so a run that reads no series never needs
    a calendar. Each series is loaded once (memo). ``used`` keeps the info of every series read (its publication
    record goes to the run's availability table) and ``warnings`` the ``publication_lag_assumed`` /
    ``publication_lag_typical`` warnings."""

    def __init__(self, service: MarketDataService, bar_index: pd.DatetimeIndex, decision_instants, rule: str,
                 strictly_before: bool = False, start: date | None = None,
                 publications: dict | None = None):
        self._svc = service
        # code -> Publication to apply instead of today's table (snapshot replay: the RECORDED ones)
        self.publications = {k.upper(): v for k, v in (publications or {}).items()}
        self.bar_index = pd.DatetimeIndex(bar_index)
        self._instants = decision_instants
        self.rule = check_rule(rule)
        self.strictly_before = strictly_before
        self.start = start
        self._memo: dict[str, pd.Series] = {}
        self.used: dict[str, dict] = {}

    def instants(self) -> pd.DatetimeIndex:
        if callable(self._instants):
            self._instants = self._instants()
        inst = pd.DatetimeIndex(self._instants)
        if len(inst) != len(self.bar_index):
            raise ValueError(f"{len(inst)} decision instants for {len(self.bar_index)} bars.")
        return inst

    def __call__(self, code: str) -> pd.Series:
        key = code.upper()
        if key not in self._memo:
            pub = self.publications.get(key)
            extra = {"publication": pub} if pub is not None else {}
            values, info = self._svc.series_pit(code, self.instants(), self.rule, self.strictly_before, self.start,
                                                **extra)
            values = pd.Series(values.to_numpy(), index=self.bar_index, name=values.name)
            info = {**info, "staleness": pd.Series(info["staleness"].to_numpy(), index=self.bar_index)}
            self._memo[key], self.used[key] = values, info
        return self._memo[key].copy()

    def series_rows(self) -> list:
        """``data_series`` rows of every series read (for ``availability.availability_table(series=...)``)."""
        return [self._svc.find_series(self.used[c]["code"]) for c in sorted(self.used)]

    @property
    def warnings(self) -> list[dict]:
        """One warning per series read whose publication is not documented with evidence: ``publication_lag_assumed``
        (no lag at all: the D2 conservative default) or ``publication_lag_typical`` (the catalog metadata lag - a
        typical/approximate value, not a verified worst case). Sorted by code."""
        out = []
        for _, i in sorted(self.used.items()):
            if not (i.get("assumed") or i.get("lag_typical")):
                continue
            rule = publication_from_record(i["publication"]).describe()
            if i.get("assumed"):
                code, text = WARNING_ASSUMED, f"publication lag of {i['code']} is not documented: conservative default"
            else:
                code, text = WARNING_TYPICAL, (f"publication lag of {i['code']} is the TYPICAL catalog value (not a "
                                               f"verified worst case); a later release would be look-ahead")
            out.append({"code": code, "series": i["code"], "message": f"{text} - {rule}",
                        "publication": i["publication"]})
        return out
