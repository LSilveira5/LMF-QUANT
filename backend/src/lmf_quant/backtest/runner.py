"""Backtest orchestration: config -> data -> strategy -> engine -> analytics -> persistence."""

from __future__ import annotations

import logging
import math
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sqlalchemy import insert, select
from sqlalchemy.orm import Session

from lmf_quant.analytics.performance import build_report, rf_per_bar
from lmf_quant.backtest import br_events as be
from lmf_quant.backtest import corporate_events as ce
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest import late_entry as le
from lmf_quant.backtest import liquidity as lq
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.engine import EngineInputs, EngineResult, EngineSettings, run_engine
from lmf_quant.backtest.engine_delay import run_engine_delayed
from lmf_quant.backtest.maturity import contractual_redemption
from lmf_quant.backtest.tax import build_tax_model
from lmf_quant.core.annualization import CONTINUOUS
from lmf_quant.core.annualization import periods_per_year as annualization_factor
from lmf_quant.core.enums import BacktestStatus, ExecutionTiming, Frequency, InstrumentType, PriceAdjustment
from lmf_quant.core.errors import ATTRIBUTES_OVERRIDE_FIELD, OVERRIDE_FIELD, DataQualityError, DataUnavailableError, LMFError, ValidationError
from lmf_quant.core.version import APP_VERSION, ENGINE_VERSION
from lmf_quant.data import attribute_pit as ap
from lmf_quant.data import availability as av
from lmf_quant.data.adjustments import apply_price_adjustment
from lmf_quant.data.availability import (
    BY_DATE_V0,
    INSTANT_V1,
    WARNING_ASSUMED,
    WARNING_TYPICAL,
    BarInstants,
    availability_table,
    available_at,
    bar_instants,
    check_rule,
    fixing_available_at,
    parse_hhmm,
    pit_align,
    publication_from_record,
    publication_of,
)
from lmf_quant.data.calendars import calendar_span, session_schedule
from lmf_quant.data.continuous import ChainContract, ContinuousBuildError, build_continuous, calendar_deadline
from lmf_quant.data.data_tier import (
    EXPLORATORY_WARNING_CODES,
    calendar_bound_warnings,
    calendar_confidence_warnings,
    cn_run_warnings,
    data_tier,
    exploratory_warnings,
    membership_set_of,
    reference_records,
    series_discontinuity_warnings,
    special_session_execution_warnings,
    tw_run_warnings,
    venue_realism_warnings,
)
from lmf_quant.data.corporate_actions import run_warnings as ledger_run_warnings
from lmf_quant.data.fx import FXService
from lmf_quant.data.identity import VENUE_MIGRATION, listing_end
from lmf_quant.data.invalid_values import MAX_ROWS as MAX_INVALID_ROWS
from lmf_quant.data.invalid_values import ObservationGuard, clean_bars
from lmf_quant.data.quality import build_quality_report, grave_data_errors, quality_profile
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars
from lmf_quant.data.period_data import period_data
from lmf_quant.data.service import SERIES_LOOKBACK_DAYS, MarketDataService, PitSeriesPort, dataset_hash
from lmf_quant.data.snapshots import SnapshotError, SnapshotMarketData, availability_rule_of, execution_rules_of
from lmf_quant.data.sources import DISCREPANCY_TOL, cum_splits_after
from lmf_quant.database.models import (
    Asset,
    Backtest,
    BacktestMetrics,
    BacktestOrder,
    BacktestPosition,
    BacktestTimeseries,
    BacktestTrade,
    StrategyRecord,
)
from lmf_quant.diagnostics.checks import msg, run_diagnostics
from lmf_quant.portfolio.allocators import build_allocator, optimizer_summary
from lmf_quant.portfolio.bands import band_groups, band_relative, drift_band_warnings
from lmf_quant.risk.drawdown import drawdown_series
from lmf_quant.risk.report import RiskConfig, build_risk_report
from lmf_quant.strategies.base import MarketData, Strategy
from lmf_quant.strategies.identity import anchor_identity, strategy_gate
from lmf_quant.strategies.indicators.raw_strategy import RawMarketData, RawPanelStrategy
from lmf_quant.strategies.registry import build_strategy, get_strategy_class
from lmf_quant.strategies.rule_builder import RuleBuilder
from lmf_quant.universe.config import UniverseConfig
from lmf_quant.universe.engine import (
    ATTRIBUTE_CRITERIA,
    PRICE_CRITERIA,
    Panels,
    UniverseInputs,
    attribute_panels,
    attribute_usage,
    effective_selection_bars,
    membership_panel,
    trading_panel,
    universe_criteria,
    universe_panel_keys,
)
from lmf_quant.universe.engine import select as select_universe

log = logging.getLogger(__name__)

_DAYS_PER_BAR = {Frequency.W1: 7, Frequency.MO1: 31}
# calendar days of series history the point-in-time port reads before the first loaded bar (``PitSeriesPort.start``):
# a function of the configuration only (load_start), so the values at a bar never depend on the end of the run
PORT_HISTORY_DAYS = 1200
# fallback bar instants of a label without a known session (``_listing_instants``): open bounded 12 hours before the
# start of the bar's period - earlier than any exchange open (UTC+14 at 07:00 local is 17:00 UTC of the day before)
FALLBACK_OPEN_LEAD = pd.Timedelta(hours=12)
# allocators whose weights depend on estimated volatility / covariance (warning ``synthetic_in_risk_allocator``)
RISK_ALLOCATORS = ("inverse_vol", "risk_parity", "vol_target", "min_variance", "max_sharpe", "max_diversification",
                   "hrp")


@dataclass
class Loaded:
    frames: dict            # provider bars as stored (per symbol) + FX / reference frames
    adjusted: dict          # backtest price basis, base currency
    local: dict             # backtest price basis, asset currency
    open_fx: dict
    fx_info: dict
    snapshot_assets: list
    no_data: list[str]      # universe candidates without bars in the period
    assets: list            # assets with data
    full_index: pd.DatetimeIndex


@dataclass
class Prepared:
    strategy: Strategy
    allocator: object
    warmup: int
    frames: dict
    adjusted: dict
    local: dict
    open_fx: dict
    fx_info: dict
    snapshot_assets: list
    no_data: list[str]
    assets: list
    full_index: pd.DatetimeIndex
    alloc_rf: pd.Series | None
    rf_warnings: list[dict]
    md: MarketData
    signals: pd.DataFrame
    targets: pd.DataFrame          # target weights decided at each bar's close
    side: pd.DataFrame | None      # universe membership (-1 / 0 / 1)
    schedule: pd.Series | None     # scheduled full-rebalance bars (allocator calendar + universe changes)
    universe_info: dict | None
    optimizer_info: dict | None
    ppy: float = 252.0             # annualization factor from the listings' calendars (core/annualization)
    ppy_basis: str = ""
    fundamentals: object = None    # FundamentalsView given to the strategy (phase C), None otherwise
    availability_rule: str = BY_DATE_V0   # point-in-time availability rule of the run (execution parameter)
    series_port: object = None     # data.service.PitSeriesPort handed to MarketData / the universe
    execution_rules: str = xr.RULES_V0    # versioned execution rules of the run (backtest.execution_rules)
    late_entry: dict | None = None        # what the late-entry rule did (data_snapshot.late_entry), rules_v1 only


@dataclass
class RunOutput:
    backtest: Backtest
    engine: EngineResult
    report: dict
    benchmark_equity: pd.Series | None
    warnings: list[dict] = field(default_factory=list)
    risk_free: pd.Series | None = None
    extra_benchmarks: dict[str, pd.Series] = field(default_factory=dict)



def backfill_warning(symbol: str, info: dict) -> dict:
    """Stable warning of the history backfill of one asset (rules_v2, ``data.backfill``): ``source_backfill`` when the
    bars before the boundary come from the listing's backfill source (PREPARED verdict SPLICE), else
    ``source_backfill_refused`` (verdict REFUSED), ``source_backfill_stale`` (the stored bars changed after the
    preparation) or ``source_backfill_unavailable`` (not prepared / source unavailable) - the asset then enters at the
    primary's first bar as under rules_v1."""
    src = f"{info['provider']} ({info.get('provider_symbol')}{', alias ' + info['alias'] if info.get('alias') else ''})"
    if info.get("spliced"):
        chk = info.get("check") or {}
        med = chk.get("median_abs_diff")
        med_txt = f"{med:.3%}" if med is not None else "n/a"
        return msg("warning", "source_backfill",
                   f"{symbol}: bars {info['from']}..{info['to']} ({info['bars']}) come from the BACKFILL source {src}, "
                   f"before the primary {info.get('primary_provider')} boundary {info['boundary']} (verdict prepared "
                   f"{(info.get('prepared_at') or '?')[:10]}: overlap of {chk.get('overlap')} bars, median |close "
                   f"diff| {med_txt}; identity before the boundary NOT verified by an independent source, only "
                   f"heuristics). VOLUME before {info['boundary']} is DATA NOT AVAILABLE (NaN): volume criteria "
                   "(ADV, illiquidity) cannot use that span. Survivorship: only listings alive at the coverage start "
                   "and listed today have this history.")
    status = info.get("status")
    code = {"REFUSED": "source_backfill_refused", "STALE": "source_backfill_stale"}.get(
        status, "source_backfill_unavailable")
    return msg("warning", code,
               f"{symbol}: no history backfill from {src} before the primary boundary {info.get('boundary') or '?'} "
               f"(verdict {status}: {info.get('reason') or 'not prepared'}). The asset enters at the primary's first "
               "bar.")


def _return_decomposition(close: pd.Series, total_return_close: pd.Series, currency: str | None, guarded: bool) -> dict:
    """Price, total and income return of an asset over the period. ``guarded`` (rules_v10): null with the reason when a first or last
    close has no valid return; up to rules_v9 the arithmetic as it was, which stops there (a run with such a bar persisted nothing)."""
    first, last, tr_first, tr_last = close.iloc[0], close.iloc[-1], total_return_close.iloc[0], total_return_close.iloc[-1]
    if guarded and not (min(first, last, tr_first, tr_last) > 0 and np.isfinite([first, last, tr_first, tr_last]).all()):
        return {"price_return": None, "total_return": None, "income_return": None, "currency": currency,
                "reason": f"not computable: the first or last close of the period is not a positive number (first {first}, last {last})"}
    price_ret = float(last / first - 1)
    total_ret = float(tr_last / tr_first - 1)
    return {"price_return": price_ret, "total_return": total_ret, "income_return": (1 + total_ret) / (1 + price_ret) - 1,
            "currency": currency}


def _json_safe(value, path: str, found: list[str]):
    """``value`` with every non-finite float replaced by null, each one's path in ``found`` (rules_v10: result blocks reach JSONB)."""
    if isinstance(value, dict):
        return {k: _json_safe(v, f"{path}.{k}", found) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v, f"{path}[{i}]", found) for i, v in enumerate(value)]
    if isinstance(value, float | np.floating) and not np.isfinite(value):
        found.append(f"{path} = {float(value)}")
        return None
    return value


def _is_fixed_income(version: str, a) -> bool:
    """Instrument mechanics (redemption at maturity, coupons by construction). rules_v10: by the listing's instrument type, which a
    PATCH of the register does not change (``asset_class`` has no history, B4.0.2); up to rules_v9, by ``asset_class``. A listing
    without a type (an older snapshot) falls back on it."""
    kind = getattr(a, "instrument_type", None)
    if kind and xr.attribute_pit(version):
        return kind == InstrumentType.BOND.value
    return a.asset_class == "fixed_income"


class BacktestRunner:
    """``availability_rule`` (``data.availability``: ``by_date_v0`` | ``instant_v1``) is an EXECUTION parameter, never
    a ``BacktestConfig`` field (the config hash does not depend on it). Resolution (``resolve_availability_rule``):
    a snapshot replay -> the rule RECORDED in the snapshot (and the recorded fixing/publication times); else the
    explicit parameter (reruns: the original's rule, decision D6); else the rule a recording already recorded (the
    later cells of a study); else ``instant_v1`` (new runs)."""

    def __init__(self, session: Session, data: MarketDataService | None = None,
                 availability_rule: str | None = None, reproduction: bool = False,
                 execution_rules: str | None = None, knowledge_as_of=None, enforce_strategy_version: bool = True,
                 strict_attributes: bool = False, knowledge_floor=None):
        """``enforce_strategy_version`` (``strategies.identity``): False only for a run that compares against a stored
        record and is not ``reproduction`` (paper reconciliation). ``execution_rules`` (``backtest.execution_rules``): execution parameter resolved like the availability
        rule (``resolve_execution_rules``). ``knowledge_as_of`` (rules_v7): the instant whose state of the event-knowledge
        layer the decisions read (a rerun passes the instant the original recorded; else the data service's preset - a
        live reproduction - else the moment of the first read, recorded in ``data_snapshot.event_knowledge.as_of``)."""
        self.session = session
        # rules_v10: an EXISTING paper account (advance, reconcile) reads attributes strictly, with a warning: it never stops,
        # never assumes (it trades new bars only, where imported_at already proves what was known)
        self.strict_attributes = strict_attributes
        self.gate_universe: UniverseConfig | None = None    # the universe a study's gate classifies (factor study: its score)
        # data-quality policy (2026-10-12): GRAVE data errors stop a NEW run unless cfg.data_quality_override; a
        # reproduction of a stored run (rerun, live reproduction of an experiment) and a snapshot replay only warn
        self.reproduction = reproduction
        self.data = data or MarketDataService(session)
        self.availability_rule = check_rule(availability_rule) if availability_rule is not None else None
        self.execution_rules = xr.check_rules(execution_rules) if execution_rules is not None else None
        self._xr: str = xr.RULES_V0                 # execution rules of the current run (set by load_assets)
        self._coverage: dict[str, dict] = {}        # symbol -> provider coverage clamp of the current run
        self._backfill: dict[str, dict] = {}        # symbol -> history backfill record of the current run (rules_v2)
        self._bf_cache: dict = {}                   # listing id -> backfill verdict, read once per run (rt6 M1)
        self._bf_deferred: dict[str, dict] = {}     # non-SPLICE records warned only if the coverage clamps the run
        self._excluded: dict[str, str] = {}         # symbol -> why it was left out (no bar in the period)
        self._rule: str | None = None               # rule of the current run (set by load_assets / prepare)
        self._fx_codes: set[str] = set()            # FX legs converted on the decision path (availability table)
        self._series_rows: dict[str, object] = {}   # series read on the decision path outside the port (alloc rf)
        self._port: PitSeriesPort | None = None
        self._fallback_warned: set[str] = set()
        self._ppy, self._ppy_basis = 252.0, ""     # set by load_assets from the listings' calendars
        self._unresolved: dict[str, str] = {}       # universe candidates no listing carried in the window
        self._resolutions: dict[str, dict] = {}     # symbol -> how it was resolved (status, period...)
        self._classification: dict | None = None    # asset_class basis of the last universe (point in time / not)
        self._attributes_pit_info: dict | None = None   # rules_v10: classification of the attributes the universe read
        self._nonfinite_bars: dict[str, dict] = {}    # rules_v10: label -> what ``_finite_bars`` found
        self._series_window: tuple[str, str] | None = None   # rules_v10: the dates ``warn_invalid_series`` lists
        self._attribute_clock: tuple | None = None    # rules_v10: (decision instants, rows read under an assumption) of the ledger read
        self._run_warnings: list[dict] = []           # the warnings of the run in progress: a failed cell of a study keeps them
        self._candidate_providers: dict[str, str | None] = {}   # symbol -> provider of every candidate (data tier)
        self._factor_info: dict[str, dict] = {}       # risk factor -> reference record of the current run
        self._ledgers: dict[str, pd.DataFrame | None] = {}   # symbol -> corporate-actions ledger read by the run
        self._kdiv: dict[str, pd.Series] = {}               # rules_v7: symbol -> dividends as visible to decisions
        self._kstats: dict[str, dict] = {}                  # rules_v7: symbol -> knowledge use (data_snapshot)
        self._foreign: dict[str, list[dict]] = {}           # rules_v7: symbol -> foreign-currency cash added
        self.knowledge_as_of = knowledge_as_of
        # B4.1.0b: an instant PREFERRED for the knowledge state (a backtest job's submit instant, ``jobs.backtest_job``): it
        # governs unless the run's download phase finds a ledger row of its listings first seen after it - a run reads
        # the events it downloaded, so the instant then is the database clock after the downloads (``_download_first``)
        self.knowledge_floor = knowledge_floor
        self.enforce_strategy_version = enforce_strategy_version
        self._acct: dict[str, pd.DataFrame] = {}             # rules_v7: provider bars + converted foreign cash (accounting)
        self._foreign_raw: dict[str, list[dict]] = {}        # rules_v7: the foreign records added (dates, payment dates)
        self._red_pay: dict[int, object] = {}                # rules_v7: column -> payment date of a merger redemption
        self._kasof = None                                  # rules_v7: resolved knowledge instant (one per runner)
        self._br: dict[str, dict] = {}                       # rules_v8: symbol -> Brazilian event values applied (record)
        self._br_bars: dict[str, pd.DataFrame] = {}          # rules_v8: symbol -> canonical bars (raw COTAHIST + values)
        self._br_plan: dict[str, object] = {}                # rules_v8: symbol -> br_events.Plan
        self._br_gross: dict[str, pd.DataFrame] = {}         # rules_v8: canonical bars with GROSS values (decisions)
        self._br_signal: dict[str, pd.DataFrame] = {}        # rules_v8: base-currency gross total-return bars (signals)
        self._br_asof: str | None = None                     # rules_v8: event instant recorded (a raw COTAHIST listing)

    # --- helpers ---------------------------------------------------------------------------

    def _asset(self, symbol: str, start: date, end: date) -> Asset:
        """The listing a symbol names in a backtest of [start, end] - HISTORICAL resolution (B3.2.1): the listing
        that carried it at some time in the window (the asset list is static and each listing is held for the
        whole window). Several -> AmbiguousSymbolError (use TICKER:MIC or a source alias); none ->
        DataUnavailableError "DATA NOT AVAILABLE" naming the listings that carried it at other times. Never
        resolved by today's ticker."""
        asset, pinned, how = self.data.resolve_asset_explained(symbol, period=(start, end))
        if asset is None:      # a historical resolution raises instead; kept as a guard
            raise ValidationError(f"Asset '{symbol}' is not registered. Add it first (POST /assets).")
        key = symbol.strip().upper()
        if how is not None:    # None: replay of a snapshot older than format 5 (no historical status recorded)
            self._resolutions[key] = {**{k: how.get(k) for k in ("mode", "status", "identifier_type",
                                                                 "resolution_source")},
                                      "period": [str(d) for d in how.get("period") or []]}
        if pinned is not None:
            return PinnedAsset(asset, pinned, key)
        # requested as TICKER:MIC or by a former ticker: the requested key names the position
        return LabeledAsset(asset, key) if key != asset.symbol else asset

    @staticmethod
    def _warmup_days(bars: int, freq: Frequency) -> int:
        if bars == 0:
            return 0
        per_bar = _DAYS_PER_BAR.get(freq, 1)
        if freq.is_intraday:
            return max(3, math.ceil(bars * freq.timedelta / timedelta(hours=6.5) * 1.6))
        return math.ceil(bars * per_bar * 1.6) + 10  # 1.6 ~ calendar/trading day ratio + holidays

    def _risk_free(self, cfg: BacktestConfig, index: pd.DatetimeIndex, warnings: list[dict]):
        rf_spec = cfg.risk_free
        if rf_spec is None:
            rf_spec = "CDI" if cfg.currency == "BRL" else 0.0
            if rf_spec == 0.0:
                warnings.append(msg("info", "risk_free_zero",
                                    f"Risk-free rate assumed 0% for {cfg.currency}; set risk_free to override."))
        if isinstance(rf_spec, str):
            code = rf_spec.upper()
            row = self.data.data_series(code)
            growth = self.data.rate_growth(code, index[0].date() - timedelta(days=10), index[-1].date())
            if growth.index[-1] < index[-1] - pd.Timedelta(days=7):
                warnings.append(msg("warning", "risk_free_coverage",
                                    f"{code} data does not cover the whole period; no accrual is assumed after "
                                    f"{growth.index[-1].date()}."))
            else:
                # B3.7: inside the 7-day tolerance the bars dated after the last observation accrue ZERO risk-free too
                # (growth is held flat: interest on cash, financing and the rf of the metrics) - said, never silent;
                # the numbers are unchanged
                last_obs = growth.index[-1].date()
                tail = [d for d in index if d.date() > last_obs]
                if tail:
                    warnings.append(msg("warning", "risk_free_tail",
                                        f"{code}: no observation after {last_obs} (not yet published or not loaded): "
                                        f"the last {len(tail)} bar(s) ({tail[0].date()}"
                                        f"{'' if len(tail) == 1 else '..' + str(tail[-1].date())}) accrue NO risk-free "
                                        "interest (interest on cash, financing and the risk-free of the metrics are 0 "
                                        "there)."))
            return rf_per_bar(index, growth=growth), {"type": "series", "code": code, "provider": row.provider_code,
                                                      "source_id": row.source_id, "unit": row.unit}
        return rf_per_bar(index, annual_rate=float(rf_spec)), {"type": "constant_annual", "value": float(rf_spec)}

    def _benchmark(self, cfg: BacktestConfig, index: pd.DatetimeIndex, rf: pd.Series,
                   frames: dict, warnings: list[dict]) -> tuple[pd.Series | None, dict | None]:
        if not cfg.benchmark:
            return None, None
        return self._reference(cfg.benchmark.upper(), cfg, index, frames, warnings, "benchmark")

    def _reference(self, code: str, cfg: BacktestConfig, index: pd.DatetimeIndex, frames: dict,
                   warnings: list[dict], role: str) -> tuple[pd.Series, dict]:
        """Level of an asset (price basis and currency of the backtest) or of a rate/index series
        on ``index``, scaled to initial_capital at its first available bar (benchmark, factors)."""
        series = self.data.find_series(code)
        key = "series" if role == "benchmark" else f"{role}_series"
        if series is not None:
            level, method = self.data.benchmark_growth(code, index[0].date() - timedelta(days=10), index[-1].date())
            if level.index[-1] < index[-1] - pd.Timedelta(days=7 if series.frequency == "D" else 62):
                warnings.append(msg("warning", f"{role}_coverage",
                                    f"{role.capitalize()} {code}: data only until {level.index[-1].date()} (not yet "
                                    "published or the source was unavailable); it is held flat after that date."))
            aligned = level.reindex(level.index.union(index)).ffill().reindex(index)
            if aligned.isna().iloc[0]:
                warnings.append(msg("warning", f"{role}_start",
                                    f"{role.capitalize()} {code} has no data at the backtest start; it starts later."))
            aligned = aligned.dropna()
            if role == "factor":   # only dates with an observation: no flat (zero-return) filler days
                aligned = level.reindex(index).dropna()
            frames[f"{key}:{code}"] = level.to_frame("value")
            if series.frequency != "D":
                warnings.append(msg("info", f"{role}_frequency",
                                    f"{role.capitalize()} {code} is {series.frequency}-frequency: {method}."))
            return cfg.initial_capital * aligned / aligned.iloc[0], {
                "type": "series", "code": code, "provider": series.provider_code, "source_id": series.source_id,
                "unit": series.unit, "method": method}
        asset = self._asset(code, cfg.start_date, cfg.end_date)
        # rt6 M3: under rules_v2 the same listing has ONE past in the run - a benchmark / risk factor reads the history
        # backfill exactly as an asset does (rules_v0 / v1 unchanged)
        bars = self._backfilled_bars(asset, cfg, index[0].date() - timedelta(days=10), index[-1].date(), record=True,
                                     label=f"{role}:{code}")
        if bars is None:
            bars = self.data.get_bars(asset, cfg.frequency, index[0].date() - timedelta(days=10), index[-1].date(),
                                      suspension_calendars=self._suspension(),
                                      closure_calendars=self._closures(), **self._bar_rules())
        stored = len(bars)
        bars = self._finite_bars(f"{role}:{code}", bars)
        self._warn_nonfinite_bars(f"{role}:{code}", warnings)
        if stored and bars.empty:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: every stored bar of {role} {code} in the period holds an infinite value.")
        bf_ref = self._backfill.get(f"{role}:{code}")
        if bf_ref is not None:
            warnings.append(backfill_warning(f"{role}:{code}", bf_ref))
        frames[f"{role}:{code}"] = bars
        adj_bars = apply_price_adjustment(bars, cfg.price_adjustment).bars
        fx_info: dict = {}
        adj = self._to_base(code, asset.currency, adj_bars, cfg, index[0].date() - timedelta(days=10), frames,
                            warnings, fx_info, self._utc_day_bars(asset, cfg))[0]["close"]
        aligned = adj.reindex(adj.index.union(index)).ffill().reindex(index)
        if aligned.isna().iloc[0]:
            warnings.append(msg("warning", f"{role}_start",
                                f"{role.capitalize()} {code} has no data at the backtest start; it starts later."))
        aligned = aligned.dropna()
        if role == "factor":       # only the asset's own sessions: no flat (zero-return) filler days
            aligned = adj.reindex(index).dropna()
        return cfg.initial_capital * aligned / aligned.iloc[0], {
            "type": "asset", "symbol": code, "provider_symbol": asset.provider_symbol,
            "venue": getattr(asset, "exchange", None),                                         # additive (rt9 L7)
            "provider": asset.provider.code if getattr(asset, "provider", None) else None,   # additive (data tier)
            "currency": asset.currency, "fx": fx_info.get(code),
            **({"backfill": [bf_ref]} if bf_ref is not None else {})}

    def _utc_day_bars(self, listing, cfg: BacktestConfig) -> bool:
        """FX is aligned by fixing INSTANT (``FXRate.as_of(utc_day_bars=True)``) only for a 24/7 listing (its trading
        calendar, replay-aware through ``listing_calendar``) with daily bars: each bar is a UTC day [00:00, 24:00).
        Every other listing/frequency keeps the by-date rule of engine 0.3.0."""
        return cfg.frequency == Frequency.D1 and self.data.listing_calendar(listing)[0] == CONTINUOUS

    # --- point-in-time availability (block "horarios de publicacao / PIT por instante", S3) ------------------

    def _data_quality_gate(self, cfg: BacktestConfig, grave_by: dict[str, list[dict]], warnings: list[dict],
                           attributes=None) -> None:
        """GRAVE data errors inside the period of the run's assets / universe candidates (``quality.grave_data_errors``;
        policy 2026-10-12): a NEW run STOPS with ``DataQualityError`` (symbol, dates, type) unless
        ``cfg.data_quality_override``; with it - and on every reproduction or snapshot replay - the run goes on with
        the data as served and a STABLE warning ``data_quality_grave`` listing them. Universe candidates are not
        dropped (dropping them by a data defect is a selection the run would not disclose in its results). ``attributes``: a
        callable giving the attribute rows the same run would refuse (``_attributes_refused``): a stop lists both blocks at once,
        each with its own permission."""
        listing = "; ".join(f"{sym}: " + ", ".join(f"{e['date']} {e['type']}" for e in errs[:10])
                            + (f" ... (+{len(errs) - 10})" if len(errs) > 10 else "")
                            for sym, errs in sorted(grave_by.items()))
        replay = isinstance(self._service(), SnapshotMarketData)
        # rules_v10 (only they raise it): the one type that is not "as served": the value is excluded, never used
        excluded = (" nonfinite_event: a stored dividend of inf or -inf, an event of unknown value; even with the override it is excluded, "
                    "never used." if any(e["type"] == "nonfinite_event" for errs in grave_by.values() for e in errs) else "")
        if not (cfg.data_quality_override or self.reproduction or replay):
            refused = attributes() if attributes is not None else {}
            also = f" Also: {self._not_pit_text(refused)}" if refused else ""
            merged = {sym: list(errs) for sym, errs in sorted(grave_by.items())}
            for sym, errs in refused.items():
                merged.setdefault(sym, []).extend(errs)
            raise DataQualityError(
                f"DATA QUALITY: grave data error(s) inside the backtest period - {listing}. Types: scale_break (price "
                "moves by a power of ten with no split recorded: possible unrecorded split / unit change), "
                "implausible_dividend (above 50% of the previous close), pre_split_unit_dividend, spliced_series (two price "
                "levels interleaved under one code: repeated unexplained jumps that cancel each other), close_only_history "
                "(a next_open run across close-only bars, whose open is not data: use execution next_close or a later period). The data are not "
                "corrected. Fix or re-import the data, change the period / assets, or set "
                f"data_quality_override=true to run on the data as served.{excluded}{also}",
                errors=dict(sorted(merged.items())),
                override_fields=[OVERRIDE_FIELD, ATTRIBUTES_OVERRIDE_FIELD] if refused else [OVERRIDE_FIELD])
        why = ("data_quality_override=true" if cfg.data_quality_override
               else "snapshot replay" if replay else "reproduction of a stored run")
        warnings.append(msg("warning", "data_quality_grave",
                            f"GRAVE data error(s) inside the period, used AS SERVED ({why}): {listing}. Returns, "
                            f"income and signals across these dates may be wrong.{excluded}"))

    @staticmethod
    def warmup_bars(cfg: BacktestConfig, strategy=None) -> int:
        """Warm-up bars ``prepare`` loads before start_date: the strategy's, the allocator's lookback (when it needs
        history) and the universe's longest window."""
        strategy = strategy if strategy is not None else build_strategy(cfg.strategy, cfg.parameters)
        warmup = strategy.warmup_bars()
        if cfg.portfolio and cfg.portfolio.needs_history:
            warmup = max(warmup, cfg.portfolio.lookback + 1)
        if cfg.universe is not None:
            warmup = max(warmup, cfg.universe.max_window() + 1)
        return warmup

    def load_start(self, cfg: BacktestConfig) -> date:
        """First date ``prepare`` loads for ``cfg`` (start_date minus the warm-up, ``warmup_bars``)."""
        return cfg.start_date - timedelta(days=self._warmup_days(self.warmup_bars(cfg), cfg.frequency))

    def data_quality_precheck(self, cfgs: list[BacktestConfig], warnings: list[dict]) -> None:
        """The data-quality gate of a STUDY (sensitivity grid, walk-forward), applied ONCE before its cells
        (policy 2026-10-12): the GRAVE data errors every configuration in ``cfgs`` would meet - the UNION over their
        resolved assets / universe candidates, [start_date, end_date] and load start (warm-up, which feeds the
        break / dividend-median checks) - go through ``_data_quality_gate`` with the FIRST configuration's override
        (a study shares one). A new study stops with the full ``DataQualityError``; override / reproduction /
        replay append the ``data_quality_grave`` warning. Same per-asset computation as ``load_assets`` (continuous
        futures and assets without bars in the period are skipped; an asset that cannot be resolved or read is
        left to the cells, which report it as before).

        ``cfgs`` must be EXACTLY the configurations the study's cells run (their own windows - a walk-forward
        passes one per fold window - never an enclosing period): each window is resolved point in time as its
        cell resolves it, through the same data service, so whatever this precheck records in a recording
        (resolution / asset / identity / bars items) is an item the cells record anyway, with the same value."""
        if not cfgs:
            return
        self._xr = self.resolve_execution_rules()      # same loading rule as the cells (late entry: _asset_bars)
        self._coverage, self._excluded, self._backfill, self._bf_cache, self._bf_deferred = {}, {}, {}, {}, {}
        grave_by: dict[str, dict[tuple[str, str], dict]] = {}
        loaded: dict[tuple[date, date], tuple[BacktestConfig, list, dict]] = {}   # what the attribute gate needs, per window
        seen: set[tuple] = set()
        resolved: dict[tuple[date, date], list | None] = {}   # a study varies parameters / windows, not assets
        for cfg in cfgs:
            window = (cfg.start_date, cfg.end_date)
            if window not in resolved:
                try:
                    # resolved over the cell's OWN window (point in time), exactly as the cell resolves it
                    resolved[window] = self.resolve_assets(cfg, [])
                except (LMFError, ValueError):     # unresolved / ambiguous: the cell reports it, not the gate
                    resolved[window] = None
            assets = resolved[window]
            if assets is None:
                continue
            try:
                ls = self.load_start(cfg)
            except (LMFError, ValueError):
                continue
            for a in assets:
                if isinstance(a, ContinuousAsset):
                    continue
                key = (a.symbol, getattr(a, "id", None), cfg.frequency, ls, cfg.start_date, cfg.end_date)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    bars = self._asset_bars(a, cfg, self._own_start(cfg, a, ls))
                    if bars is not None and (cfg.history_splices or {}).get(a.symbol) is not None:   # audit L3: as the run
                        bars, _, _, label = self._spliced_bars(a, cfg, bars, ls)
                        for e in (self._nonfinite_bars.pop(label, None) or {}).get("grave", []):
                            if cfg.start_date.isoformat() <= e["date"] <= cfg.end_date.isoformat():
                                grave_by.setdefault(a.symbol, {}).setdefault((e["date"], e["type"]), e)
                except LMFError:
                    continue
                if bars is None:                 # no bar in the window: the cell leaves it out (stated there)
                    continue
                if bars[bars.index >= pd.Timestamp(cfg.start_date, tz="UTC")].empty:
                    continue
                entry = loaded.setdefault(window, (cfg, [], {}))
                if a.symbol not in entry[2]:
                    entry[1].append(a)
                    entry[2][a.symbol] = bars
                for e in grave_data_errors(bars, quality_profile(getattr(a, "instrument_type", None),
                                                                 a.asset_class), cfg.start_date, cfg.end_date):
                    grave_by.setdefault(a.symbol, {}).setdefault((e["date"], e["type"]), e)
                for e in (self._nonfinite_bars.pop(a.symbol, None) or {}).get("grave", []):      # rules_v10
                    if cfg.start_date.isoformat() <= e["date"] <= cfg.end_date.isoformat():
                        grave_by.setdefault(a.symbol, {}).setdefault((e["date"], e["type"]), e)

        def attributes() -> dict:       # the union over the study's windows, as the grave errors above
            out: dict[str, dict[tuple, dict]] = {}
            for c, listings, frames in loaded.values():
                for sym, errs in self._attributes_refused(c, listings, frames).items():
                    for e in errs:
                        out.setdefault(sym, {}).setdefault((e["attribute"], e["date"], e["version"]), e)
            return {sym: list(errs.values()) for sym, errs in out.items()}

        if grave_by:
            self._data_quality_gate(cfgs[0], {sym: sorted(errs.values(), key=lambda e: (e["date"], e["type"]))
                                              for sym, errs in grave_by.items()}, warnings, attributes)

    def _service(self):
        """The data service under the research cache (``CachedMarketData`` wraps it as ``_svc``)."""
        svc = self.data
        while "_svc" in getattr(svc, "__dict__", {}):
            svc = svc.__dict__["_svc"]
        return svc

    def resolve_availability_rule(self, rule: str | None = None) -> str:
        """Availability rule of a run (class notes): snapshot replay -> recorded (an explicit different rule is a
        SnapshotError, never a silent change); explicit; a recording's recorded rule; else ``DEFAULT_RULE_NEW_RUNS``."""
        explicit = rule if rule is not None else self.availability_rule
        if explicit is not None:
            check_rule(explicit)
        svc = self._service()
        if isinstance(svc, SnapshotMarketData):
            recorded = svc.availability_rule()
            if explicit is not None and explicit != recorded:
                raise SnapshotError(f"Snapshot {svc.snapshot.id[:12]} was recorded under the availability rule "
                                    f"{recorded}; a replay under {explicit} is not a reproduction.")
            return recorded
        if explicit is not None:
            return explicit
        recorded = availability_rule_of(svc)
        return recorded if recorded is not None else av.DEFAULT_RULE_NEW_RUNS

    def resolve_execution_rules(self, version: str | None = None) -> str:
        """Execution-rules version of a run (``backtest.execution_rules`` notes): snapshot replay -> recorded (an
        explicit different version is a SnapshotError); explicit; a recording's recorded version; else
        ``DEFAULT_RULES_NEW_RUNS``."""
        explicit = version if version is not None else self.execution_rules
        if explicit is not None:
            xr.check_rules(explicit)
        svc = self._service()
        if isinstance(svc, SnapshotMarketData):
            recorded = svc.execution_rules()
            if explicit is not None and explicit != recorded:
                raise SnapshotError(f"Snapshot {svc.snapshot.id[:12]} was recorded under the execution rules "
                                    f"{recorded}; a replay under {explicit} is not a reproduction.")
            return recorded
        if explicit is not None:
            return explicit
        recorded = execution_rules_of(svc)
        return recorded if recorded is not None else xr.DEFAULT_RULES_NEW_RUNS

    def _late_rule(self) -> str:
        return xr.VERSIONS[self._xr]["late_entry"]

    def _suspension(self) -> frozenset[str]:
        """Calendars whose trading-suspension fillers this run withholds (execution rules, rules_v3): passed to every
        bar load as an explicit argument - no global switch."""
        return xr.suspension_calendars(self._xr)

    def _bar_rules(self) -> dict:
        """Further bar-load arguments of the run's execution rules (rules_v8: alias-pinned secondary bars never complement
        the primary); empty before rules_v8, so older runs load exactly as they did."""
        return xr.bar_load_rules(self._xr)

    def _closures(self) -> frozenset[str]:
        """Calendars whose EVIDENCED closures (``calendars.EVIDENCED_CLOSURES``) are not sessions of this run (execution
        rules, rules_v4): an explicit argument of every bar load, quality report and bar-instant lookup."""
        return xr.closure_calendars(self._xr)

    def _finite_bars(self, label: str, bars: pd.DataFrame) -> pd.DataFrame:
        """rules_v10: the bars a run may use (``data.invalid_values.clean_bars``, the stored rows untouched); what was found is kept for
        ``_warn_nonfinite_bars``. Up to rules_v9: the bars as stored."""
        if not xr.nonfinite_excluded(self._xr):
            return bars
        out, found = clean_bars(bars)
        if found is not None:
            self._nonfinite_bars[label] = found
        return out

    def _warn_nonfinite_bars(self, label: str, warnings: list[dict]) -> list[dict]:
        """The warning ``price_bar_nonfinite`` of what ``_finite_bars`` found on ``label``; returns its grave errors."""
        rows = self._nonfinite_bars.pop(label, None)
        if not rows:
            return []
        counts, listed = rows["counts"], rows["rows"]

        def dates(action: str) -> str:
            hit = [r for r in listed if r["action"] == action]
            return ", ".join(f"{r['date']} {'/'.join(r['columns'])}" for r in hit[:5]) + (" ..." if len(hit) > 5 else "")

        parts = []
        if counts["withheld"]:
            parts.append(f"{counts['withheld']} bar(s) with an infinite price or volume are not used ({dates('withheld')}): there is no bar on "
                         "those dates (no trade, the position stays marked at the last valid price, the criteria see no observation)")
            lost = [f"{r['date']} {', '.join(f'{k} = {v}' for k, v in r['events'].items())}" for r in listed if r.get("events")]
            if lost:
                parts.append(f"the event of such a bar is NOT applied ({'; '.join(lost[:5])}): the return across that date misses it")
        if counts["excluded"]:
            parts.append(f"{counts['excluded']} value(s) that are not finite are excluded ({dates('excluded')}): a dividend reads as no dividend, a "
                         "split as no split, a quote or open interest as not published; none is used")
        if counts["recorded"]:
            parts.append(f"{counts['recorded']} missing value(s) amid valid values (a stored NaN or a NULL: the store cannot tell them apart) stay missing ({dates('recorded')}): that value is not read on those bars, "
                         "and a bar without a close is not traded and keeps the last valid price")
        warnings.append({**msg("warning", ap.PRICE_NONFINITE_CODE, f"{label}: {'; '.join(parts)}. Correct the stored data."),
                         "rows": [{"symbol": label, **r} for r in listed[:MAX_INVALID_ROWS]],
                         **({"rows_total": len(listed)} if len(listed) > MAX_INVALID_ROWS else {})})
        return rows["grave"]

    def _watch_series(self, cfg: BacktestConfig, load_start: date) -> None:
        """rules_v10: the series the run reads go through ``ObservationGuard`` (kept with the service, whose memoised values outlive a
        cell of a study); up to rules_v9, as stored. The window is what ``warn_invalid_series`` lists."""
        svc = self._service()
        if xr.nonfinite_excluded(self._xr):
            svc.series_filter = getattr(svc, "series_filter", None) or ObservationGuard()
            self._series_window = ((load_start - timedelta(days=45)).isoformat(), (cfg.end_date + timedelta(days=1)).isoformat())
        else:
            svc.series_filter = None
            self._series_window = None

    def warn_invalid_series(self, warnings: list[dict]) -> None:
        """The warning ``series_observation_invalid`` of every observation isolated in the run's window: called once, after its last read."""
        guard = getattr(self._service(), "series_filter", None)
        rows = guard.rows(*self._series_window) if guard is not None and self._series_window else []
        if rows:
            listing = "; ".join(f"{r['series']} {r['date']} = {r['value']}" for r in rows[:10]) + (f" ... (+{len(rows) - 10})" if len(rows) > 10 else "")
            warnings.append({**msg("warning", ap.SERIES_INVALID_CODE,
                                   "Stored series observation(s) that are not finite or are impossible for their unit, read as not published: "
                                   f"{listing}. A risk-free series accrues nothing for that business day (act/360: the previous rate runs across "
                                   "it), an FX route uses the previous fixing, an index is held flat, a series of returns or period changes "
                                   "loses that period in its compounded level. Correct the stored series."),
                             "rows": rows[:MAX_INVALID_ROWS], **({"rows_total": len(rows)} if len(rows) > MAX_INVALID_ROWS else {})})

    def warn_score_overflow(self, inp: UniverseInputs, warnings: list[dict]) -> None:
        """The warning ``score_value_overflow`` of the values ``universe.engine.score_at`` left out of a score."""
        by: dict[tuple[str, str], dict] = {}
        for r in inp.overflow_rows:
            e = by.setdefault((r["symbol"], r["factor"]), {"symbol": r["symbol"], "factor": r["factor"], "value": r["value"],
                                                           "first_decision": r["date"], "last_decision": r["date"], "decisions": 0})
            e["last_decision"] = max(e["last_decision"], r["date"])
            e["first_decision"] = min(e["first_decision"], r["date"])
            e["decisions"] += 1
        if by:
            rows = [by[k] for k in sorted(by)]
            listing = "; ".join(f"{r['symbol']} {r['factor']} = {r['value']}, {r['first_decision']}..{r['last_decision']}" for r in rows[:10])
            warnings.append({**msg("warning", ap.SCORE_OVERFLOW_CODE,
                                   "Value(s) whose magnitude overflows the arithmetic of the z-score of their date, left out of it: that asset has "
                                   f"no value for the factor on those decisions, the others keep their score: {listing}"
                                   f"{' ...' if len(rows) > 10 else ''}."),
                             "rows": rows})

    def _asset_bars(self, a, cfg: BacktestConfig, load_start: date) -> pd.DataFrame | None:
        """``_stored_bars`` without the bars that hold an infinite value (rules_v10); None as there when nothing remains."""
        stored = self._stored_bars(a, cfg, load_start)
        if stored is None:
            return None
        bars = self._finite_bars(a.symbol, stored)
        if bars.empty and len(stored):
            self._excluded[a.symbol] = f"{a.symbol}: every stored bar from {load_start} to {cfg.end_date} holds an infinite value."
            return None
        return bars

    def _stored_bars(self, a, cfg: BacktestConfig, load_start: date) -> pd.DataFrame | None:
        """Provider bars of a (non-continuous) asset from ``load_start`` to the end. Late entry ``cash_v0``: exactly
        ``get_bars`` (a coverage limit or a window without bars raises). ``renormalize_v1``: a request before the
        provider's coverage (``DataUnavailableError.coverage_start``) is loaded from the coverage start and recorded
        in ``self._coverage``; a window without any bar returns None (the caller leaves the asset out, stated)."""
        if self._late_rule() == le.CASH_V0:
            return self.data.get_bars(a, cfg.frequency, load_start, cfg.end_date,
                                      suspension_calendars=self._suspension(),
                                      closure_calendars=self._closures(), **self._bar_rules())
        backfilled = self._backfilled_bars(a, cfg, load_start, cfg.end_date, record=True)
        if backfilled is not None:
            return backfilled
        try:
            bars = self.data.get_bars(a, cfg.frequency, load_start, cfg.end_date,
                                      suspension_calendars=self._suspension(),
                                      closure_calendars=self._closures(), **self._bar_rules())
            if bars.empty:      # a research cache serves a slice of a wider load: empty instead of no_bars
                self._excluded[a.symbol] = (f"No {cfg.frequency.value} data for {a.symbol} between {load_start} and "
                                            f"{cfg.end_date}.")
                return None
            return bars
        except DataUnavailableError as exc:
            cs = getattr(exc, "coverage_start", None)
            if getattr(exc, "no_bars", False):
                self._excluded[a.symbol] = str(exc)
                return None
            if cs is None or cs <= load_start:
                raise                       # not a coverage limit of the source: a real error, never hidden
            if cs > cfg.end_date:
                self._excluded[a.symbol] = str(exc)
                return None
            provider = a.provider.code if getattr(a, "provider", None) else None
            self._coverage[a.symbol] = {"provider": provider, "requested_start": load_start.isoformat(),
                                        "coverage_start": cs.isoformat(), "reason": str(exc)}
            if a.symbol in self._bf_deferred:     # rt6 L7: the window does reach before the coverage start
                self._backfill[a.symbol] = self._bf_deferred.pop(a.symbol)
            try:
                bars = self.data.get_bars(a, cfg.frequency, cs, cfg.end_date,
                                          suspension_calendars=self._suspension(),
                                      closure_calendars=self._closures(), **self._bar_rules())
            except DataUnavailableError as exc2:
                if getattr(exc2, "no_bars", False):
                    self._excluded[a.symbol] = str(exc2)
                    return None
                raise
            return bars

    def _backfill_rec(self, a) -> dict | None:
        """The listing's backfill source + prepared verdict, read ONCE per listing per run (rt6 M1): a verdict marked
        STALE by an ingestion during the run does not change the run (its SHA-256 check decides), and a recording
        records one value."""
        if a.id not in self._bf_cache:
            self._bf_cache[a.id] = self.data.backfill_verdict(a)
        return self._bf_cache[a.id]

    def _backfilled_bars(self, a, cfg: BacktestConfig, start: date, end: date,
                         record: bool = False, label: str | None = None) -> pd.DataFrame | None:
        """rules_v2: the bars of ``a`` in [start, end] with the history before the primary's boundary taken from the
        listing's backfill source, when its PREPARED verdict is SPLICE (``MarketDataService.apply_backfill``: reads
        only, the same past for every window and every use - asset, benchmark, risk factor). None when the rule, the
        listing or the window do not call for it (the caller loads as under rules_v1). ``record``: keep the record
        (under ``label``, default the symbol) for the run's warnings / snapshot."""
        if xr.history_backfill(self._xr) != xr.SOURCE_BACKFILL_V1 or isinstance(a, ContinuousAsset):
            return None
        rec = self._backfill_rec(a)
        if rec is None:
            return None
        key = label or a.symbol
        v = rec.get("verdict") or {}
        boundary = date.fromisoformat(v["boundary"]) if v.get("boundary") else None
        if boundary is not None and start >= boundary:
            return None                                   # the window starts at / after the boundary: nothing to fill
        if v.get("status") != "SPLICE":
            if record and v.get("reason_code") != "late_listing":
                _, info = self.data.apply_backfill(a, cfg.frequency, start, end, pd.DataFrame(), rec)
                if boundary is not None:
                    self._backfill[key] = info
                else:                                     # rt6 L7: warned only if the run is clamped by the coverage
                    self._bf_deferred[key] = info
            return None
        primary = (self.data.get_bars(a, cfg.frequency, boundary, end, suspension_calendars=self._suspension(),
                                      closure_calendars=self._closures(), **self._bar_rules())
                   if end >= boundary else empty_bars())
        bars, info = self.data.apply_backfill(a, cfg.frequency, start, end, primary, rec)
        if record:
            self._backfill[key] = info
        if not info.get("spliced"):
            return None                                   # STALE / nothing in the window: loaded as under rules_v1
        return bars

    def _recorded_table(self) -> dict | None:
        """The availability table recorded by the original run (snapshot replay of a format-6 run that recorded one):
        its fixing / publication TIMES are applied instead of today's code. None otherwise."""
        svc = self._service()
        return svc.availability_table() if isinstance(svc, SnapshotMarketData) else None

    def _timed(self, fx):
        """Decision-path FX rate: its legs are recorded for the availability table; on a snapshot replay the fixing
        time / equality causality come from the RECORDED table (a leg it does not hold is a SnapshotError)."""
        codes = [leg["series"] for leg in fx.legs]
        self._fx_codes.update(codes)
        rec = self._recorded_table()
        if rec is not None and codes:
            missing = [c for c in codes if c not in (rec.get("fx") or {})]
            if missing:
                raise SnapshotError(f"FX leg(s) {', '.join(missing)} of {fx.pair} are not in the recorded availability "
                                    "table: the replay would use times the original run did not record.")
            fx.fixing_time = max(parse_hhmm(rec["fx"][c]["time_utc"]) for c in codes)
            fx.equality_causal = all(bool(rec["fx"][c]["equality_causal"]) for c in codes)
        return fx

    @staticmethod
    def _fallback_instants(index: pd.DatetimeIndex, freq: Frequency) -> BarInstants:
        """Conservative bar instants of labels without a known session (no trading calendar, a label that is not a
        session, or outside the calendar's span): daily / weekly / monthly -> close = 00:00 UTC of the bar date (no
        exchange session closes before it), open = 12 hours before the start of the bar's period; intraday -> close
        = open = the label. Never a value published after those instants is used; never a guessed session."""
        utc = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
        utc = utc.as_unit("ns")
        if freq.is_intraday:
            return BarInstants(utc, utc)
        days = utc.normalize()
        if freq in (Frequency.W1, Frequency.MO1):
            periods = days.tz_localize(None).to_period("W-FRI" if freq == Frequency.W1 else "M")
            first = pd.DatetimeIndex(periods.start_time).normalize().tz_localize("UTC").as_unit("ns")
        else:
            first = days
        return BarInstants(days, first - FALLBACK_OPEN_LEAD)

    @staticmethod
    def _known_session_labels(index: pd.DatetimeIndex, code: str, freq: Frequency,
                              closures: frozenset[str] | None = None) -> np.ndarray:
        """Labels of daily / weekly / monthly bars that are sessions inside the calendar's span (their instants are
        known); intraday labels are all-or-nothing (``bar_instants`` fails only on the schedule span)."""
        none = np.zeros(len(index), dtype=bool)
        if freq.is_intraday:
            return none
        days = (index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")).normalize()
        lo, hi = days.min().tz_localize(None), days.max().tz_localize(None)
        span = calendar_span(code)
        if span is not None:
            lo, hi = max(lo, span[0].tz_localize(None)), min(hi, span[1].tz_localize(None))
        if lo > hi:
            return none
        try:
            sched = session_schedule(code, lo, hi, closures)
        except DataUnavailableError:
            return none
        ok = np.asarray(days.isin(sched.index))
        if span is not None and freq in (Frequency.W1, Frequency.MO1):
            periods = days.tz_localize(None).to_period("W-FRI" if freq == Frequency.W1 else "M")
            first = pd.DatetimeIndex(periods.start_time).normalize()
            ok &= np.asarray(first >= span[0].tz_localize(None))
        return ok

    def _listing_instants(self, listing, index: pd.DatetimeIndex, cfg: BacktestConfig, warnings: list[dict],
                          symbol: str) -> tuple[BarInstants, str]:
        """(close instants, open instants) of a listing's bars (``availability.bar_instants`` on its trading calendar,
        replay-aware through ``listing_calendar``) and a description. Labels whose instants the calendar cannot give
        get the conservative ``_fallback_instants`` and ONE warning per listing (``bar_instants_fallback``)."""
        freq = cfg.frequency
        idx = pd.DatetimeIndex(index)
        code, why = self.data.listing_calendar(listing) if listing is not None else (None, "no listing")
        if len(idx) == 0:
            return BarInstants(idx, idx), f"calendar {code}"
        ok = np.zeros(len(idx), dtype=bool)
        if code is not None:
            try:
                return bar_instants(idx, code, freq, self._closures()), f"calendar {code}"
            except DataUnavailableError:
                ok = self._known_session_labels(idx, code, freq, self._closures())
        fb = self._fallback_instants(idx, freq)
        close, opn = fb.close.asi8.copy(), fb.open.asi8.copy()
        if ok.any():
            try:
                bi = bar_instants(idx[ok], code, freq, self._closures())
                close[ok], opn[ok] = bi.close.asi8, bi.open.asi8
            except DataUnavailableError:
                ok[:] = False
        n = int((~ok).sum())
        reason = (f"no session of calendar {code} (non-session label, or outside the calendar's span)" if code
                  else f"no trading calendar ({why})")
        if symbol not in self._fallback_warned:
            self._fallback_warned.add(symbol)
            warnings.append(msg("warning", "bar_instants_fallback",
                                f"{symbol}: {n} of {len(idx)} bar(s) have {reason}; their availability instants are "
                                "bounded conservatively (close = 00:00 UTC of the bar date, open = 12 hours before "
                                "the start of its period; intraday: the label) - no value published after them is "
                                "used for those bars."))
        out = BarInstants(pd.DatetimeIndex(close, tz="UTC").as_unit("ns"),
                          pd.DatetimeIndex(opn, tz="UTC").as_unit("ns"))
        return out, (f"calendar {code}, {n} label(s) bounded conservatively" if code
                     else "no trading calendar: every label bounded conservatively")

    def _decision_instants(self, assets: list, adjusted: dict, full_index: pd.DatetimeIndex, cfg: BacktestConfig,
                           warnings: list[dict]) -> pd.DatetimeIndex:
        """Instant at which each bar of the union index is decided (signals, allocators, universes): the close
        instant of the label on each listing that has a bar there; for a union of several calendars the EARLIEST of
        them (conservative: no listing's decision may use a value published after its own close)."""
        parts = []
        for a in assets:
            bars_index = adjusted[a.symbol].index
            bi, _ = self._listing_instants(a, bars_index, cfg, warnings, a.symbol)
            parts.append(pd.Series(bi.close.asi8, index=bars_index))
        earliest = pd.concat(parts).groupby(level=0).min().reindex(full_index)
        if earliest.isna().any():
            raise ValueError("decision instants: a bar label of the union index belongs to no listing.")
        return pd.DatetimeIndex(earliest.to_numpy().astype("int64"), tz="UTC").as_unit("ns")

    def _alloc_rf_pit(self, cfg: BacktestConfig, full_index: pd.DatetimeIndex, instants: pd.DatetimeIndex,
                      warnings: list[dict]) -> tuple[pd.Series, list[dict]]:
        """instant_v1: the per-bar risk-free return an ALLOCATOR may use at each bar's decision instant (max_sharpe's
        excess returns). The accrual index of the rate (``rate_growth``: interest earned up to observation date d,
        built from the observations strictly before d) is known at d only once the previous observation is
        PUBLISHED (``availability.publication_of``: lag, time, basis; a replay: the recorded one) - so the value at a
        bar is the index known at its decision instant, and the per-bar rate is its increment between consecutive
        decisions (NaN while nothing is published: never filled). Constant rates are not observations (unchanged).
        The ENGINE's accrual of interest on cash is NOT this (it accrues on the observation date)."""
        rf_spec = cfg.risk_free
        if rf_spec is None:
            rf_spec = "CDI" if cfg.currency == "BRL" else 0.0
        rf_warnings: list[dict] = []
        if not isinstance(rf_spec, str):
            return self._risk_free(cfg, full_index, rf_warnings)[0], rf_warnings
        code = rf_spec.upper()
        row = self.data.data_series(code)
        rec = self._recorded_table()
        if rec is not None:
            if row.code not in (rec.get("series") or {}):
                raise SnapshotError(f"Risk-free series {row.code} is not in the recorded availability table.")
            pub = publication_from_record(rec["series"][row.code])
        else:
            pub = publication_of(row)
        lookback = SERIES_LOOKBACK_DAYS.get(str(getattr(row.frequency, "value", row.frequency)).upper(), 800)
        start = full_index[0].date() - timedelta(days=10 + pub.lag_days + lookback)
        growth = self.data.rate_growth(code, start, full_index[-1].date())
        dates = pd.DatetimeIndex(growth.index).as_unit("ns")
        obs_avail = available_at(dates, pub).asi8
        if len(dates) > 1 and (obs_avail[:-1] == pd.NaT.value).any():
            raise ValueError(f"{row.code}: an observation before the last has no availability instant.")
        known_at = np.empty(len(dates), dtype="int64")
        known_at[0] = dates.asi8[0]
        known_at[1:] = np.maximum(obs_avail[:-1], dates.asi8[1:])
        level = pit_align(growth.to_numpy(), pd.DatetimeIndex(known_at, tz="UTC"), instants, index=full_index).values
        rf = level / level.shift(1) - 1.0
        rf.iloc[0] = 0.0
        self._series_rows[row.code] = row
        if pub.assumed:
            warnings.append(msg("warning", WARNING_ASSUMED,
                                f"publication lag of {row.code} (allocator risk-free) is not documented: conservative "
                                f"default - available {pub.describe()}."))
        elif pub.lag_typical:
            warnings.append(msg("warning", WARNING_TYPICAL,
                                f"publication lag of {row.code} (allocator risk-free) comes from catalogue metadata "
                                f"(typical, not a worst case): available {pub.describe()}."))
        return rf, rf_warnings

    def availability_record(self, rule: str) -> dict:
        """The EFFECTIVE availability table of the run: rule, every FX leg converted on the decision path and every
        series read on it (port + allocator risk-free). A replay serves the RECORDED entries (the times it applied).
        Under by_date_v0 a series without a known publication is left out (that rule never uses it) - on a replay as
        well, so a replayed by_date_v0 run asks the recorded table only for the entries its recording wrote."""
        rows = dict(self._series_rows)
        if self._port is not None:
            rows.update({r.code: r for r in self._port.series_rows()})
        if rule == BY_DATE_V0:
            # also on a replay (L2): the by_date_v0 recording left these series out of its table
            keep = {}
            for c, r in rows.items():
                try:
                    publication_of(r)
                except DataUnavailableError:
                    continue
                keep[c] = r
            rows = keep
        rec = self._recorded_table()
        if rec is not None:
            fx = {c: (rec.get("fx") or {}).get(c) for c in sorted(self._fx_codes)}
            series = {c: (rec.get("series") or {}).get(c) for c in sorted(rows)}
            missing = [c for c, v in (fx | series).items() if v is None]
            if missing:
                raise SnapshotError(f"{', '.join(missing)}: not in the recorded availability table of the snapshot.")
            return {"rule": rule, "fx": fx, "series": series}
        return availability_table(rule, self._fx_codes, rows.values())

    def record_availability(self, rule: str) -> dict:
        """Build the run's table and hand it to the data service: a recording records it (union over a study), a
        snapshot replay verifies it against the recorded one, a live service ignores it."""
        table = self.availability_record(rule)
        record = getattr(self.data, "record_availability", None)
        if callable(record):
            record(table)
        return table

    def _to_base(self, symbol: str, currency: str, bars: pd.DataFrame, cfg: BacktestConfig, start: date,
                 frames: dict, warnings: list[dict], fx_info: dict,
                 utc_day_bars: bool = False, *, listing=None,
                 rule: str = BY_DATE_V0) -> tuple[pd.DataFrame, pd.Series | None]:
        """Convert price bars to the portfolio currency.

        ``rule=instant_v1`` (new runs, every listing and frequency): see ``_to_base_instant``. ``rule=by_date_v0``
        (reruns, paper accounts created before engine 0.7.0, snapshot replays without a rule, and the ex-post
        benchmarks / factors of every run): the legacy alignment below, unchanged bit for bit - including its known
        intraday look-ahead and that of venues closing before the fixing.

        Bars (open/high/low/close/dividends/bid/ask) use the last fixing dated on or before the
        bar date, so valuation is consistent. Returns also the fixing known strictly BEFORE each
        bar date, used for fills at the open (no fixing of the same day is known at the open).
        ``utc_day_bars`` (24/7 listing, daily bars): by fixing INSTANT instead - the last fixing whose
        instant is <= the bar close (00:00 UTC of the next day), and <= the bar open (00:00 UTC of the
        bar date) for fills at the open (see ``data.fx``). For PTAX/FRED legs this equals the by-date rule."""
        if currency == cfg.currency:
            return bars, None
        if rule == INSTANT_V1:
            return self._to_base_instant(symbol, currency, bars, cfg, start, frames, warnings, fx_info, listing)
        decision = listing is not None      # the decision path (load_assets); benchmarks / factors pass no listing
        fx = FXService(self.data).rate(currency, cfg.currency, start - timedelta(days=15), cfg.end_date)
        if decision:
            fx = self._timed(fx)
        if utc_day_bars and fx.fixing_time == pd.Timedelta(0):
            # a 00:00 UTC fixing dated end+1 (the Binance close of the last UTC day) prints exactly at the close of
            # the last bar: load it. Any later time of day (PTAX/FRED, crosses with them) cannot be known by then,
            # so those routes keep the same loaded range (and the same recorded frames) as the by-date rule.
            fx = FXService(self.data).rate(currency, cfg.currency, start - timedelta(days=15),
                                           cfg.end_date + timedelta(days=1))
            if decision:
                fx = self._timed(fx)
        at_close, stale_c = fx.as_of(bars.index, utc_day_bars=utc_day_bars)
        before_open, stale_o = fx.as_of(bars.index, strictly_before=True, utc_day_bars=utc_day_bars)
        known = at_close.notna() & before_open.notna()
        if not known.any():
            raise DataUnavailableError(f"DATA NOT AVAILABLE: no {fx.pair} fixing before {symbol}'s last bar.")
        if not known.all():
            warnings.append(msg("warning", "fx_coverage",
                                f"{symbol}: {int((~known).sum())} bars before the first {fx.pair} fixing were "
                                "dropped (no conversion possible)."))
            bars, at_close, before_open = bars[known], at_close[known], before_open[known]
        out = bars.copy()
        for c in ("open", "high", "low", "close", "dividends", "bid", "ask"):
            if c in out.columns:
                out[c] = bars[c] * at_close
        stale = max(stale_c, stale_o)
        if stale > 5:
            warnings.append(msg("warning", "fx_staleness",
                                f"{symbol}: up to {stale} days between a bar and the {fx.pair} fixing used."))
        for n in fx.notes:
            warnings.append(msg("info", "fx_cross", f"{symbol} ({fx.pair}): {n}"))
        frames[f"fx:{fx.pair}"] = fx.series.to_frame("rate")
        lineage = fx.lineage()
        rule = ("bars and valuation at the last fixing dated <= bar date; fills at the open at the last fixing "
                "dated < bar date")
        if utc_day_bars:
            rule = (f"24/7 listing, daily UTC-day bars: by fixing instant (fixing date + {lineage['fixing_time_utc']} "
                    "UTC) - bars and valuation at the last fixing with instant <= bar close (00:00 UTC of the next "
                    "day); fills at the open at the last fixing with instant <= bar open (00:00 UTC of the bar date)")
        fx_info[symbol] = {**lineage, "asset_currency": currency, "max_staleness_days": stale, "rule": rule}
        return out, before_open

    def _to_base_instant(self, symbol: str, currency: str, bars: pd.DataFrame, cfg: BacktestConfig, start: date,
                         frames: dict, warnings: list[dict], fx_info: dict, listing) -> tuple[pd.DataFrame, pd.Series]:
        """``instant_v1`` conversion of a listing's bars (every listing and frequency, continuous futures included).

        Bar instants from the listing's trading calendar (``_listing_instants`` / ``availability.bar_instants``):
        daily exchange bars = session close / open; 24/7 daily = label + 1 day / label; intraday = label + length
        (capped at the session close) / label; weekly / monthly = close of the last session / open of the FIRST
        session of the period. Fixing instant = fixing date + its time of day (``data.fx``; a replay: the recorded
        time). Then:
          * close, dividends, bid/ask and valuation: last fixing with instant <= the bar's CLOSE instant (D1: a venue
            closing before the fixing gets the previous fixing);
          * open price and fills at the open: last fixing with instant < the bar's OPEN instant (<= when every leg is
            equality-causal: the 00:00 UTC Binance close);
          * high / low: the envelope - high x max(open fixing, close fixing), low x min(...). Both fixings are known
            by the close (when an extreme is known), and the envelope keeps low <= open, close <= high.
        FX is loaded up to the latest fixing date whose instant can be <= the last bar close (at least end_date): for
        24/7 daily bars and a 00:00 UTC fixing that is end+1, exactly the special case of by_date_v0.
        Staleness (never negative): close side, days between the bar date and the date of the fixing used; open side,
        days between the UTC date of the bar's OPEN instant (weekly / monthly: the open of the FIRST session of the
        period, never the label - that would add the period's length) and the date of the fixing used there.
        FX is loaded from ``start`` - 15 days (weekly / monthly: - 45 days, to reach the first session's open)."""
        inst, basis = self._listing_instants(listing, bars.index, cfg, warnings, symbol)
        # the open of a weekly / monthly bar is the open of the FIRST session of its period (up to ~31 days before
        # its label): FX is loaded early enough for the fixing before it to be known (L5); daily bars keep 15 days
        weeks_or_months = cfg.frequency in (Frequency.W1, Frequency.MO1)
        svc, lo = FXService(self.data), start - timedelta(days=45 if weeks_or_months else 15)
        fx = self._timed(svc.rate(currency, cfg.currency, lo, cfg.end_date))
        if fx.fixing_time is None:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: {fx.pair} has no fixing time of day; its availability "
                                       "instant is unknown.")
        if len(inst.close):
            latest = (inst.close.max().tz_convert(None) - fx.fixing_time).date()
            if latest > cfg.end_date:
                fx = self._timed(svc.rate(currency, cfg.currency, lo, latest))
        at_close, _ = fx.as_of_instants(bars.index, inst.close)
        before_open, _ = fx.as_of_instants(bars.index, inst.open, strictly_before=True)
        known = at_close.notna() & before_open.notna()
        if not known.any():
            raise DataUnavailableError(f"DATA NOT AVAILABLE: no {fx.pair} fixing before {symbol}'s last bar.")
        keep = known.to_numpy()
        if not keep.all():
            warnings.append(msg("warning", "fx_coverage",
                                f"{symbol}: {int((~known).sum())} bars before the first {fx.pair} fixing were "
                                "dropped (no conversion possible)."))
            bars, at_close, before_open = bars[known], at_close[known], before_open[known]
            inst = BarInstants(inst.close[keep], inst.open[keep])
        out = bars.copy()
        for c in ("close", "dividends", "bid", "ask"):
            if c in out.columns:
                out[c] = bars[c] * at_close
        if "open" in out.columns:
            out["open"] = bars["open"] * before_open
        if "high" in out.columns:
            out["high"] = bars["high"] * np.maximum(at_close, before_open)
        if "low" in out.columns:
            out["low"] = bars["low"] * np.minimum(at_close, before_open)
        days = bars.index.tz_convert(None).normalize() if bars.index.tz is not None else bars.index.normalize()
        open_days = inst.open.tz_convert(None).normalize()   # the open's own UTC date - W/M: its 1st session (L1)
        used_c = self._fixing_dates_used(fx, inst.close, False)
        used_o = self._fixing_dates_used(fx, inst.open, True)
        stale = int(max((days - used_c).days.max(), (open_days - used_o).days.max(), 0))
        if stale > 5:
            warnings.append(msg("warning", "fx_staleness",
                                f"{symbol}: up to {stale} days between a bar and the {fx.pair} fixing used."))
        self._stale_tail(symbol, fx, inst.close[-1], used_c[-1], warnings)
        for n in fx.notes:
            warnings.append(msg("info", "fx_cross", f"{symbol} ({fx.pair}): {n}"))
        frames[f"fx:{fx.pair}"] = fx.series.to_frame("rate")
        lineage = fx.lineage()
        rule = (f"{INSTANT_V1}, by fixing instant (fixing date + {lineage['fixing_time_utc']} UTC): close, dividends "
                "and valuation at the last fixing with instant <= the bar's close instant; open price and fills at the "
                "open at the last fixing with instant "
                + ("<= the bar's open instant (equality-causal 00:00 UTC close)" if fx.equality_causal
                   else "< the bar's open instant")
                + f"; high/low at the envelope of the two; bar instants: {basis}")
        fx_info[symbol] = {**lineage, "asset_currency": currency, "max_staleness_days": stale, "rule": rule}
        return out, before_open

    @staticmethod
    def _fixing_dates_used(fx, at: pd.DatetimeIndex, strictly_before: bool) -> pd.DatetimeIndex:
        """Dates (naive) of the fixings ``as_of_instants`` uses at ``at`` (same ``pit_align``)."""
        r = pit_align(fx.series, fixing_available_at(fx.series.index, fx.fixing_time), at,
                      strictly_before=strictly_before, equality_causal=fx.equality_causal)
        dates = pd.DatetimeIndex(fx.series.index).as_unit("ns")
        dates = (dates.tz_convert(None) if dates.tz is not None else dates).normalize()
        return pd.DatetimeIndex(np.where(r.position >= 0, dates.asi8[np.clip(r.position, 0, None)],
                                         pd.NaT.value)).as_unit("ns")

    @staticmethod
    def _stale_tail(symbol: str, fx, last_close: pd.Timestamp, used: pd.Timestamp, warnings: list[dict]) -> None:
        """Audit finding 5 (warning only, no numeric change): the last bar is valued with a fixing OLDER than the
        latest one whose instant is <= its close - not yet published, missing at the source or not loaded (the data
        service never reads past yesterday), or a holiday of the source. Expected date: the latest date d with
        d + fixing time <= the close, a weekday unless every leg is a 24/7 (equality-causal) close."""
        d = (last_close.tz_convert(None) - fx.fixing_time).normalize()
        if not fx.equality_causal:
            while d.dayofweek >= 5:
                d -= pd.Timedelta(days=1)
        if pd.isna(used) or used < d:
            warnings.append(msg("warning", "fx_stale_tail",
                                f"{symbol}: the last bar (close {last_close.isoformat()}) is valued with the {fx.pair} "
                                f"fixing of {used.date() if not pd.isna(used) else 'none'}, but a fixing dated "
                                f"{d.date()} would be known by its close (not yet published or not loaded - nothing "
                                "after yesterday is read - or a holiday of the source); the valuation of the last "
                                "bar may be stale."))

    def _synthetic_fixed_income(self, a: Asset, cfg: BacktestConfig, bars: pd.DataFrame) -> list[dict]:
        """Stable warnings of a synthetic CDI / IPCA+ instrument (``fixed_income.synthetic``): ``synthetic_fixed_income``
        always; ``synthetic_series_ends`` (strong) when its series ends before min(maturity, end, today) - the stored
        series was extended by ``ensure_bars`` (re-mark) when the bars were read, so this is a series that could not
        be extended (index not published / not loaded / update failed); like ``data_ends`` the position stays marked at
        the last value; ``redemption_projected`` when the run reaches a maturity valued with projected index values;
        ``synthetic_in_risk_allocator`` with a risk-based allocator. The index series is READ here so that a dataset
        snapshot records it with the bars (lineage; the bars are what the run uses). Nothing here changes a number."""
        from lmf_quant.fixed_income.calendar import BrazilCalendar

        m = (a.metadata_ or {}).get("model", {})
        idx = m.get("index_series") or {}
        lineage, out = "", []
        if idx.get("code"):
            try:
                self.data.load_series(idx["code"], date.fromisoformat(m["issue_date"]) - timedelta(days=150),
                                      cfg.end_date, ensure=False)
            except (DataUnavailableError, ValidationError) as exc:
                lineage = f" Index series {idx['code']} not readable for the snapshot lineage: {exc}."
        if m.get("indexer") == "PRE":          # B4.2b: a prefixed rate (SYNTHETIC_PRE): no index, nothing projected
            out.append(msg("warning", "synthetic_fixed_income",
                           f"{a.symbol}: SYNTHETIC instrument {m.get('rate_label')} - values are the contractual accrual "
                           "of a prefixed rate (exponential, national business days / 252; no index, nothing projected), "
                           "not a traded security: no bid/ask, no taxes or fees unless modelled (tax_model, commission), "
                           "infinite liquidity at the accrual value, no credit event, no mark-to-market of rate changes. "
                           "Its volatility, Sharpe, Sortino and drawdown are ARTIFICIAL (an accrual series has no "
                           "variance): risk-based allocators and optimizers (inverse vol, risk parity, vol target, min "
                           "variance, max Sharpe, HRP) will tend to concentrate in it."))
        else:
            out.append(msg("warning", "synthetic_fixed_income",
                       f"{a.symbol}: SYNTHETIC instrument {m.get('rate_label')} - values are the contractual accrual of "
                       f"{idx.get('code')} as published at each bar (BCB SGS {idx.get('source_id')}; an index value not "
                       "yet published is projected with the last published one), not a traded security: no taxes or "
                       "fees unless modelled (tax_model, commission), infinite liquidity at the accrual value, no "
                       "credit event, no mark-to-market of rate changes. Its volatility, Sharpe, Sortino and drawdown "
                       "are ARTIFICIAL (an accrual series has almost no variance): risk-based allocators and "
                       "optimizers (inverse vol, risk parity, vol target, min variance, max Sharpe, HRP) will tend to "
                       "concentrate in it." + lineage))
        terms = self.data.fixed_income_terms(a)
        maturity = terms.maturity_date if terms is not None else None
        if maturity is not None and len(bars):
            target, cal = min(maturity, cfg.end_date, self.data.today), BrazilCalendar()
            while not cal.is_business_day(target):
                target -= timedelta(days=1)
            last = bars.index[-1].date()
            if last < target and target >= cfg.start_date:
                why = m.get("stopped") or "the index was not published / loaded after that date"
                out.append(msg("warning", "synthetic_series_ends",
                               f"STRONG WARNING - {a.symbol}: the synthetic series ends on {last}, before "
                               f"{target} (maturity {maturity}) and could not be extended: {why}. As for any asset "
                               "whose data ends, positions stay marked at the last value after that date - the "
                               "accrual of the following days is MISSING from the results."))
            rp = m.get("redemption_projected")
            if rp and cfg.start_date <= maturity <= cfg.end_date and last >= maturity:
                diff = rp.get("difference")
                out.append(msg("warning", "redemption_projected",
                               f"{a.symbol}: the redemption on {maturity} is the point-in-time value at 00:00 UTC of "
                               f"that day and contains {rp.get('projected')} {rp.get('unit')} of {idx.get('code')} "
                               "not yet published then (projected with the last published value); "
                               + (f"with the index published since, the contractual value differs by {diff:+.4%}."
                                  if diff is not None else "the ex-post contractual value is not known yet.")))
        if cfg.portfolio is not None and cfg.portfolio.method in RISK_ALLOCATORS:
            out.append(msg("warning", "synthetic_in_risk_allocator",
                           f"{a.symbol} is a SYNTHETIC accrual series inside a {cfg.portfolio.method} allocation: its "
                           "near-zero volatility makes the allocator overweight it; the weights say little about "
                           "real risk."))
        return out

    # --- B4.2b: synthetic labels and declared history splices (SY1 / SY2) ------------------------------------------------

    def _synthetic_entry(self, a) -> dict:
        """``{"synthetic": descriptor}`` for a synthetic instrument of the run (``data_snapshot.assets[i]``), else ``{}``.
        Reads the terms only for a synthetic (``_synthetic_fixed_income`` read them already: no new snapshot item)."""
        from lmf_quant.fixed_income.synthetic import descriptor

        if isinstance(a, ContinuousAsset) or descriptor(getattr(a, "metadata_", None)) is None:
            return {}
        try:          # audit HIGH-1: a label never makes a replay fail - without the recorded terms, no maturity
            terms = self.data.fixed_income_terms(a)
        except DataUnavailableError:
            terms = None
        return {"synthetic": descriptor(a.metadata_, terms.maturity_date if terms is not None else None)}

    def _label_synthetic_references(self, cfg: BacktestConfig, infos: list, warnings: list[dict]) -> None:
        """A synthetic instrument used as (extra) benchmark: ``info["synthetic"]`` (additive) and the warning
        ``synthetic_benchmark``. Only asset references priced by the ``model`` provider are looked at. Audit HIGH-1: NOTHING
        new is read - the label comes from the listing the reference already resolved (its recorded ``metadata.model``; no
        terms read, so no maturity), and a resolution a snapshot cannot serve leaves the label absent (never a failed
        replay). The data read by a run - and its dataset_hash (frames only) and snapshot items - are those of before."""
        from lmf_quant.fixed_income.synthetic import descriptor

        for info in infos:
            if not isinstance(info, dict) or info.get("type") != "asset" or info.get("provider") != "model":
                continue
            try:
                ref = self._asset(info["symbol"], cfg.start_date, cfg.end_date)
            except (DataUnavailableError, ValidationError):
                continue
            d = descriptor(getattr(ref, "metadata_", None))
            if d is None:
                continue
            info["synthetic"] = d
            what = ("the contractual accrual of a prefixed rate (no index)" if d.get("indexer") == "PRE" else
                    "the contractual accrual of the index as published at each bar (a value not yet published is "
                    "projected with the last published one)")
            warnings.append(msg("warning", "synthetic_benchmark",
                                f"Benchmark {info['symbol']} is a SYNTHETIC instrument ({d['rate_label']}): {what}, not an "
                                "investable series - no bid/ask, no taxes or fees, no credit risk. Beta, alpha, tracking "
                                "error and the other relative metrics are measured against a near-riskless accrual."))

    @staticmethod
    def _own_start(cfg: BacktestConfig, a, load_start: date) -> date:
        """First date of an asset's OWN bars: the load start, or the declared cut date of a spliced asset (its own history
        from the cut bar is read even when the cut is before the load start: the cut bar is a fact of its history)."""
        spec = (cfg.history_splices or {}).get(getattr(a, "symbol", None))
        return load_start if spec is None else spec.cut_date

    def _own_part(self, symbol: str, bars: pd.DataFrame) -> pd.DataFrame:
        """The asset's own bars (from the cut bar of a declared splice): what its data-quality record is computed on."""
        rec = getattr(self, "_splices", {}).get(symbol)
        return bars if rec is None else bars[bars.index >= pd.Timestamp(rec["cut_bar"])]

    def _splice_proxy_bars(self, proxy, cfg: BacktestConfig, load_start: date) -> pd.DataFrame:
        """Bars of a declared proxy from the load start to the end (from the provider's coverage start when the request
        is before it). The same call in the download phase and in the load."""
        kw = dict(suspension_calendars=self._suspension(), closure_calendars=self._closures(), **self._bar_rules())
        try:
            return self.data.get_bars(proxy, cfg.frequency, load_start, cfg.end_date, **kw)
        except DataUnavailableError as exc:
            cs = getattr(exc, "coverage_start", None)
            if getattr(exc, "no_bars", False) or cs is None or cs <= load_start or cs > cfg.end_date:
                raise
            return self.data.get_bars(proxy, cfg.frequency, cs, cfg.end_date, **kw)

    # price bases whose bars already carry their returns (split-adjusted provider prices, platform model values); a raw /
    # unadjusted basis needs event treatment (splits, rules_v8 BR event values) that a splice does not apply: refused
    SPLICE_PRICE_BASES = (None, "provider", "model")

    def _spliced_bars(self, a, cfg: BacktestConfig, bars: pd.DataFrame | None, load_start: date) -> tuple:
        """SY2 without side effects on the run's records: (spliced bars, proxy bars used, record, frame label). Checks
        (422 ValidationError): proxy currency, trading calendar (a synthetic proxy is valued at 00:00 UTC), and - audit
        HIGH-2 - the PRICE BASIS of both sides: a raw / unadjusted listing (e.g. B3 COTAHIST, ``raw_unadjusted``) is
        refused, since its returns need event treatment (splits, rules_v8 event values) that the splice does not apply.
        Non-finite proxy bars are withheld as for any listing (``_finite_bars``; the caller reads them under the label)."""
        from lmf_quant.backtest.history_splice import splice_bars
        from lmf_quant.fixed_income.synthetic import descriptor

        spec = cfg.history_splices[a.symbol]
        proxy = self._asset(spec.proxy, cfg.start_date, cfg.end_date)
        for who, listing in (("asset", a), ("proxy", proxy)):
            basis = (getattr(listing, "metadata_", None) or {}).get("price_basis")
            if basis not in self.SPLICE_PRICE_BASES:
                raise ValidationError(
                    f"history_splices[{a.symbol}]: the {who} {listing.symbol} has price basis '{basis}' (not split-adjusted "
                    "at the source): its returns need corporate-event treatment that a history splice does not apply. Use "
                    "a split-adjusted source of that listing (e.g. its alias on a provider that adjusts splits).")
        if proxy.currency != a.currency:
            raise ValidationError(f"history_splices[{a.symbol}]: the proxy {spec.proxy} trades in {proxy.currency}, the "
                                  f"asset in {a.currency}; a splice joins returns of the same currency only.")
        proxy_synthetic = descriptor(getattr(proxy, "metadata_", None)) is not None
        a_cal, p_cal = self.data.listing_calendar(a)[0], self.data.listing_calendar(proxy)[0]
        if not proxy_synthetic and p_cal != a_cal:
            raise ValidationError(f"history_splices[{a.symbol}]: the proxy {spec.proxy} trades on calendar {p_cal}, the "
                                  f"asset on {a_cal}; a proxy bar could close after the asset's close of the same date "
                                  "(look-ahead). Use a proxy on the same calendar (or a synthetic instrument).")
        label = f"splice:{a.symbol}:{spec.proxy}"
        pb = self._finite_bars(label, self._splice_proxy_bars(proxy, cfg, load_start))
        out, used, rec = splice_bars(a.symbol, spec.proxy, bars, pb, spec.cut_date, load_start, spec.annual_drag)
        rec.update({"proxy_listing_id": getattr(proxy, "id", None),
                    "proxy_provider": proxy.provider.code if getattr(proxy, "provider", None) else None,
                    "proxy_currency": proxy.currency,
                    "calendar": {"asset": a_cal,
                                 "proxy": "synthetic accrual (valued at 00:00 UTC)" if proxy_synthetic else p_cal}})
        return out, used, rec, label

    def _apply_splice(self, a, cfg: BacktestConfig, bars: pd.DataFrame | None, load_start: date, frames: dict,
                      warnings: list[dict], grave_by: dict) -> pd.DataFrame:
        """SY2 in the run: ``_spliced_bars`` + the proxy bars used in ``frames`` (dataset hash, period data) under
        ``splice:<SYMBOL>:<PROXY>``, the proxy's non-finite bars warned and their grave rows (in the period) counted for the
        asset as its own are (audit L3: the study precheck sees the same), record + structured warning ``history_splice``."""
        spec = cfg.history_splices[a.symbol]
        out, used, rec, label = self._spliced_bars(a, cfg, bars, load_start)
        for e in self._warn_nonfinite_bars(label, warnings):
            if cfg.start_date.isoformat() <= e["date"] <= cfg.end_date.isoformat():
                grave_by.setdefault(a.symbol, []).append(e)
        if len(used):
            frames[label] = used
        self._splices[a.symbol] = rec
        drag = (f"an annual drag of {spec.annual_drag:.2%} (ACT/365) is removed from the proxy's returns"
                if spec.annual_drag is not None else
                "the tracking difference and fees of the asset are NOT modelled before the cut (no annual_drag)")
        what = (f"{rec['proxy_bars_used']} bar(s) {rec['first_proxy_bar'][:10]}..{rec['last_proxy_bar'][:10]} are the "
                f"proxy's returns" if rec["proxy_bars_used"] else "no proxy bar falls inside the loaded window")
        warnings.append({**msg("warning", "history_splice",
                               f"STRONG WARNING - {a.symbol}: history SPLICED with the declared proxy {spec.proxy} before "
                               f"the cut bar {rec['cut_bar'][:10]} (cut_date {spec.cut_date}): {what}, scaled to be "
                               f"level-continuous at the cut; {drag}. Price LEVELS before the cut are the proxy's rescaled "
                               "to the asset's price at the cut (returns are the proxy's): a rule on absolute price levels "
                               "or whole-share rounding reads rescaled values there. Results before the cut are NOT the "
                               "asset's own history (its liquidity, costs and events are not modelled there)."),
                         "symbol": a.symbol, "proxy": spec.proxy, "cut_date": spec.cut_date.isoformat(),
                         "cut_bar": rec["cut_bar"], "annual_drag": spec.annual_drag})
        return out

    def _redemptions(self, assets: list[Asset], index: pd.DatetimeIndex, close: np.ndarray, cfg: BacktestConfig,
                     warnings: list[dict], frames: dict | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
        """Bar at which each position is converted to cash, and the value paid (NaN = that bar's close):
        fixed income at its maturity bar; delisted assets at their last bar (last price, or zero
        with ``delisting_value="zero"``; rules_v7 with ``frames``: a cash merger of the ledger ending the listing pays
        its consideration, ``_merger_value``)."""
        out, value, info = np.full(len(assets), -1), np.full(len(assets), np.nan), {}
        days = index.tz_convert(None).normalize()
        for j, a in enumerate(assets):
            valid = np.flatnonzero(np.isfinite(close[:, j]))
            last = int(valid[-1]) if len(valid) else -1
            # B3.7 PIT-4: a listing is delisted IN THIS RUN only when its delisting date falls inside the window. Today's
            # ``is_active = False`` is a FUTURE fact for a run that ends before ``delisted_at`` (it wrote the position off
            # with delisting_value="zero" on the last bar of a run of a still-trading listing); it counts only when the
            # date is unknown, and then only with the evidence of the window itself (the data end before the run's
            # end, the condition below) - the pre-existing rule for undated delistings
            if a.delisted_at is not None:
                delisted = pd.Timestamp(a.delisted_at) <= days[-1]
            else:
                delisted = not a.is_active
            if not _is_fixed_income(self._xr, a) and 0 <= last < len(index) - 1:
                end = listing_end(a) if delisted else None
                if end is not None and end["reason"] == VENUE_MIGRATION:
                    # VM-1: the security continues on another listing - never an economic loss, whatever
                    # delisting_value says; the successor is a separate asset (prices are not stitched)
                    out[j], value[j] = last, np.nan
                    info[a.symbol] = {"delisted": str(a.delisted_at), "bar": index[last].isoformat(),
                                      "value": "last_price", "end_reason": VENUE_MIGRATION,
                                      "successor_listing_id": end["successor_listing_id"]}
                    warnings.append(msg("warning", "listing_moved",
                                        f"{a.symbol} moved to listing {end['successor_listing_id']} (same security "
                                        f"{a.security_id}): any position is converted to cash at its last price on "
                                        f"{index[last].date()}; the new listing is a separate asset, never stitched."))
                elif delisted:
                    out[j] = last
                    value[j] = 0.0 if cfg.delisting_value == "zero" else np.nan
                    info[a.symbol] = {"delisted": str(a.delisted_at) if a.delisted_at else "inactive",
                                      "bar": index[last].isoformat(), "value": cfg.delisting_value}
                    mv, terms = (self._merger_value(a, j, last, index, close, assets, frames, warnings, cfg)
                                 if xr.ledger_accounting(self._xr) and frames is not None else (None, None))
                    if mv is not None:
                        value[j] = mv
                        info[a.symbol].update(value="merger_consideration", merger=terms)
                        if terms.get("payment_date"):
                            self._red_pay[j] = date.fromisoformat(str(terms["payment_date"])[:10])
                        continue
                    warnings.append(msg("warning", "delisted",
                                        f"{a.symbol} is delisted: any position is converted to cash at "
                                        f"{'zero' if cfg.delisting_value == 'zero' else 'its last price'} on "
                                        f"{index[last].date()} and it is not traded afterwards."))
                elif (days[-1] - days[last]).days > 10:
                    warnings.append(msg("warning", "data_ends",
                                        f"{a.symbol}: data ends on {index[last].date()}, before the backtest end, "
                                        "and the asset is not marked as delisted: positions stay marked at the last "
                                        "price. If it was delisted, set delisted_at (PATCH /assets)."))
                continue
            terms = self.data.fixed_income_terms(a) if _is_fixed_income(self._xr, a) else None
            if terms is None or terms.maturity_date is None:
                continue
            m = pd.Timestamp(terms.maturity_date)
            if m > days[-1]:
                continue
            hit = np.nonzero(days == m)[0]
            if len(hit):
                out[j] = int(hit[0])
                info[a.symbol] = {"maturity": terms.maturity_date.isoformat(), "bar": index[hit[0]].isoformat()}
            elif m >= days[0]:
                warnings.append(msg("warning", "redemption_missing",
                                    f"{a.symbol} matures on {terms.maturity_date} but there is no bar on that date "
                                    "(DATA NOT AVAILABLE: redemption value). No redemption is simulated; the "
                                    "position stays marked at its last price."))
        return out, value, info

    def _redemptions_v12(self, assets: list[Asset], index: pd.DatetimeIndex, close: np.ndarray, cfg: BacktestConfig,
                         warnings: list[dict], frames: dict | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
        """rules_v12 (``futures_settlement`` = last_trade_date_v1, ``maturity_redemption`` = next_bar_v1; docs/BACKTEST_METHODOLOGY.md):
        ``_redemptions`` (the rules_v0..v11 code, NOT edited) for every listing except two cases, which follow the instrument's
        REGISTERED terms instead of the data it happens to have:

        * a futures CONTRACT listing (not a continuous future: it rolls) is settled from its registered ``last_trade_date`` (when
          that date is <= the last bar): when the contract has a close on the LAST run bar dated on its last trade date (daily:
          that bar; intraday: the day's last bar), at that close AFTER the bar's execution and close settlement
          (``self._settle_after_close``, engine ``redeem_after_close``; V12 audit M1: settling at the start of the bar at its close
          put that close's margin in the cash of the bar's open), else at the START of the first run bar on / after the last trade
          date that follows its last bar, at its last close on / before the last trade date (``stale_price``: a past price, the
          final variation margin exactly 0). ``delisted_at``, ``is_active`` and ``delisting_value`` play no role
          (``delisting_value`` applies to securities);
        * a bond is redeemed on the first bar dated on / after its maturity: at its own close when that bar is dated on the
          maturity and the bond has a close there (the rules_v11 case, same bar and value), else at the CONTRACTUAL value due at
          maturity (``backtest.maturity.contractual_redemption``, x the price-basis factor of the bond's last bar); without one the
          value is not in the data: ``redemption_missing`` as before."""
        out, value, info = np.full(len(assets), -1), np.full(len(assets), np.nan), {}
        after = np.zeros(len(assets), dtype=bool)
        self._settle_after_close = after
        days = index.tz_convert(None).normalize()
        for j, a in enumerate(assets):
            valid = np.flatnonzero(np.isfinite(close[:, j]))
            last = int(valid[-1]) if len(valid) else -1
            if getattr(a, "instrument_type", None) in FUTURE_TYPES and not isinstance(a, ContinuousAsset):
                terms = self.data.future_terms(a)
                if terms is None:          # refused by the run (DATA NOT AVAILABLE: no contract terms)
                    continue
                ltd = pd.Timestamp(terms.last_trade_date)
                if ltd > days[-1]:
                    if 0 <= last < len(index) - 1 and (days[-1] - days[last]).days > 10:
                        warnings.append(msg("warning", "data_ends",
                                            f"{a.symbol}: data end on {index[last].date()}, before the backtest end and before "
                                            f"its last trade date {terms.last_trade_date}: positions stay marked at the last "
                                            "price until the contract's last trade date."))
                    continue
                own = valid[days[valid] <= ltd]
                on_ltd = np.flatnonzero(days == ltd)
                after_ltd = int((days[valid] > ltd).sum())
                if after_ltd:
                    warnings.append(msg("warning", "futures_after_last_trade",
                                        f"{a.symbol}: {after_ltd} bar(s) after its last trade date {terms.last_trade_date} "
                                        "are not traded (a contract does not trade after it; settled on that date)."))
                exact = len(on_ltd) > 0 and bool(np.isfinite(close[on_ltd[-1], j]))
                if exact:              # the last run bar of the last trade date: settled at its close, after its execution
                    r = int(on_ltd[-1])
                    after[j] = True
                else:                  # no close there: at the start of the first bar on / after the date after its last bar
                    r = int(np.searchsorted(days, ltd, side="left"))
                    if len(own):
                        r = max(r, int(own[-1]) + 1)
                    if r >= len(index):
                        continue
                    if len(own):
                        value[j] = float(close[int(own[-1]), j])      # its last close <= the last trade date: final margin 0
                out[j] = r
                stale = not exact
                if len(own):
                    info[a.symbol] = {"last_trade_date": str(terms.last_trade_date), "bar": index[r].isoformat(),
                                      "value": "last_close" if stale else "final_settlement", "stale_price": bool(stale),
                                      "timing": "start_of_bar" if stale else "after_close", "rule": xr.FUTURES_SETTLEMENT_V12}
                    where = (f"at the start of {index[r]} at its last close of {index[int(own[-1])]}" if stale
                             else f"at its close of {index[r]}, after that bar's orders executed")
                    warnings.append(msg("info", "futures_settled",
                                        f"{a.symbol}: settled {where} (last trade date {terms.last_trade_date}); it is not "
                                        "traded afterwards."))
                continue
            if isinstance(a, ContinuousAsset) and (getattr(getattr(a, "result", None), "method", None) or {}).get("roll_pending"):
                continue           # V12 audit H1: the data edge of the chain - said by continuous_roll_pending (no data_ends)
            if a.delisted_at is not None:
                delisted = pd.Timestamp(a.delisted_at) <= days[-1]
            else:
                delisted = not a.is_active
            if not _is_fixed_income(self._xr, a) and 0 <= last < len(index) - 1:
                end = listing_end(a) if delisted else None
                if end is not None and end["reason"] == VENUE_MIGRATION:
                    out[j], value[j] = last, np.nan
                    info[a.symbol] = {"delisted": str(a.delisted_at), "bar": index[last].isoformat(),
                                      "value": "last_price", "end_reason": VENUE_MIGRATION,
                                      "successor_listing_id": end["successor_listing_id"]}
                    warnings.append(msg("warning", "listing_moved",
                                        f"{a.symbol} moved to listing {end['successor_listing_id']} (same security "
                                        f"{a.security_id}): any position is converted to cash at its last price on "
                                        f"{index[last].date()}; the new listing is a separate asset, never stitched."))
                elif delisted:
                    out[j] = last
                    value[j] = 0.0 if cfg.delisting_value == "zero" else np.nan
                    info[a.symbol] = {"delisted": str(a.delisted_at) if a.delisted_at else "inactive",
                                      "bar": index[last].isoformat(), "value": cfg.delisting_value}
                    mv, terms = (self._merger_value(a, j, last, index, close, assets, frames, warnings, cfg)
                                 if xr.ledger_accounting(self._xr) and frames is not None else (None, None))
                    if mv is not None:
                        value[j] = mv
                        info[a.symbol].update(value="merger_consideration", merger=terms)
                        if terms.get("payment_date"):
                            self._red_pay[j] = date.fromisoformat(str(terms["payment_date"])[:10])
                        continue
                    warnings.append(msg("warning", "delisted",
                                        f"{a.symbol} is delisted: any position is converted to cash at "
                                        f"{'zero' if cfg.delisting_value == 'zero' else 'its last price'} on "
                                        f"{index[last].date()} and it is not traded afterwards."))
                elif (days[-1] - days[last]).days > 10:
                    warnings.append(msg("warning", "data_ends",
                                        f"{a.symbol}: data ends on {index[last].date()}, before the backtest end, "
                                        "and the asset is not marked as delisted: positions stay marked at the last "
                                        "price. If it was delisted, set delisted_at (PATCH /assets)."))
                continue
            terms = self.data.fixed_income_terms(a) if _is_fixed_income(self._xr, a) else None
            if terms is None or terms.maturity_date is None:
                continue
            m = pd.Timestamp(terms.maturity_date)
            if m > days[-1]:
                continue
            r = int(np.searchsorted(days, m, side="left"))
            if days[r] == m and np.isfinite(close[r, j]):            # its own redemption bar (the rules_v11 case)
                out[j] = r
                info[a.symbol] = {"maturity": terms.maturity_date.isoformat(), "bar": index[r].isoformat(),
                                  "value": "own_close", "rule": xr.MATURITY_REDEMPTION_V12}
                continue
            if m < days[0]:                                            # matured before the run (as before: nothing)
                continue
            due, how = contractual_redemption(a, terms, cfg.currency)
            own = valid[days[valid] <= m]
            if due is not None and len(own) and frames is not None and a.symbol in frames:
                k_last = index[int(own[-1])]
                prov = frames[a.symbol]["close"].reindex([k_last]).iloc[0]
                factor = float(close[int(own[-1]), j]) / float(prov) if np.isfinite(prov) and prov > 0 else np.nan
                if np.isfinite(factor) and factor > 0:
                    out[j], value[j] = r, due * factor
                    info[a.symbol] = {"maturity": terms.maturity_date.isoformat(), "bar": index[r].isoformat(),
                                      "value": "contractual", "amount_per_unit": due, "basis": how,
                                      "rule": xr.MATURITY_REDEMPTION_V12}
                    warnings.append(msg("info", "maturity_next_bar",
                                        f"{a.symbol} matured on {terms.maturity_date} (no bar that day): redeemed at the start "
                                        f"of {index[r].date()} at the value due at maturity, {due:,.6g} per unit ({how}); no "
                                        "accrual between the maturity and the payment bar."))
                    continue
                how = "the price basis of its last bar is not known"
            warnings.append(msg("warning", "redemption_missing",
                                f"{a.symbol} matures on {terms.maturity_date} but there is no bar on that date and the value "
                                f"due at maturity is not in the data ({how}) (DATA NOT AVAILABLE: redemption value). No "
                                "redemption is simulated; the position stays marked at its last price."))
        return out, value, info

    # --- rules_v7: corporate events in the accounting and in the decisions (B3.6.5, backtest.corporate_events) -------

    def _with_foreign_cash(self, a, bars: pd.DataFrame, cfg: BacktestConfig, load_start: date,
                           warnings: list[dict]) -> pd.DataFrame:
        """(b) Ledger cash dividends of the bars' provider stated in another currency than the listing's and absent
        from the bars: converted into the listing's currency at the fixing known at the ex bar's close (the run's
        availability rule) and added to the dividend column the price adjustment / cash income read - the stored
        frame (``frames``, dataset hash, decision criteria) is untouched. No fixing = DATA NOT AVAILABLE."""
        add, ambiguous = ce.foreign_cash_events(bars, self._ledgers.get(a.symbol), a.currency,
                                                self._backfill.get(a.symbol))
        lo, hi = cfg.start_date.isoformat(), cfg.end_date.isoformat()
        if ambiguous:
            shown = ", ".join(f"{x['ex_date']} {x['currency']}" for x in ambiguous[:8])
            warnings.append(msg("warning", "event_currency_ambiguous",
                                f"{a.symbol}: cash dividend(s) stated in another currency than {a.currency} on "
                                f"{shown}, but the bar's dividend is not the listing-currency amount: it may carry the "
                                "foreign amount UNCONVERTED - left as stored, NOT VERIFIED."))
        if not add:
            return bars
        out = bars.copy()
        days = pd.DatetimeIndex(out.index)
        done, raw = [], []
        for x in add:
            ts = days[np.flatnonzero(ce._days(days) == x["ex_date"])[0]]
            r, pair = self._fx_at_close(a, x["currency"], ts, cfg, warnings, f"its dividend of {x['ex_date']}")
            out.loc[ts, "dividends"] = float(out.loc[ts, "dividends"]) + x["amount"] * r
            raw.append({**x, "amount": x["amount"] * r})
            done.append({**x, "ex_date": x["ex_date"].isoformat(), "rate": r, "pair": pair,
                         "payment_date": x["payment_date"].isoformat() if x.get("payment_date") else None})
        self._foreign[a.symbol] = done
        self._foreign_raw[a.symbol] = raw
        self._acct[a.symbol] = out
        shown = ", ".join(f"{d['ex_date']} {d['amount']:.6g} {d['currency']} x {d['rate']:.6g}" for d in done[:8]
                          if lo <= d["ex_date"] <= hi)
        if shown:
            warnings.append(msg("warning", "event_currency_converted",
                                f"{a.symbol}: cash dividend(s) the source states in another currency than {a.currency} "
                                f"and the bars do not carry, CONVERTED at the fixing known at the ex bar's close "
                                f"(rules_v7): {shown}. The amount is the source's (gross), the conversion the run's."))
        return out

    def _fx_at_close(self, a, ccy: str, ts: pd.Timestamp, cfg: BacktestConfig, warnings: list[dict],
                     what: str) -> tuple[float, str]:
        """(rate, pair): ``ccy`` -> the listing's currency at the fixing known at the close of ``a``'s bar ``ts`` (the
        run's availability rule). No fixing = DATA NOT AVAILABLE (an error, never a silent amount)."""
        day = ts.date()
        fx = FXService(self.data).rate(ccy, a.currency, day - timedelta(days=15), day)
        if self._rule == INSTANT_V1:
            inst, _ = self._listing_instants(a, pd.DatetimeIndex([ts]), cfg, warnings, a.symbol)
            rate = fx.as_of_instants(pd.DatetimeIndex([ts]), inst.close)[0]
        else:
            rate = fx.as_of(pd.DatetimeIndex([ts]))[0]
        r = float(rate.iloc[0]) if len(rate) else float("nan")
        if not (np.isfinite(r) and r > 0):
            raise DataUnavailableError(f"DATA NOT AVAILABLE: no {ccy}/{a.currency} fixing known at the close of "
                                       f"{a.symbol}'s bar {day} to convert {what}.")
        return r, fx.pair

    def accounting_bars(self, symbol: str, frames: dict) -> pd.DataFrame:
        """rules_v7: the provider bars the ACCOUNTING reads - the stored ones plus the foreign-currency cash converted
        into them (``_with_foreign_cash``); the stored frame itself (dataset hash) is never changed."""
        return self._acct.get(symbol, frames[symbol])

    def accounting_added(self, symbol: str) -> list[dict]:
        """Cash ADDED to the provider bars for the accounting, with its own payment dates (``payment_schedule``'s
        ``foreign=``): converted foreign-currency cash (rules_v7) and the Brazilian event values (rules_v8)."""
        return (self._foreign_raw.get(symbol) or []) + ((self._br.get(symbol) or {}).get("added") or [])

    def _events_as_of(self) -> pd.Timestamp:
        """rules_v8: the ingestion instant whose reconciliation rows the run applies - the run's knowledge instant (one
        state of the event layers per run: recorded as ``knowledge:as_of``); a snapshot replay uses the RECORDED one."""
        svc = self._service()
        if isinstance(svc, SnapshotMarketData):
            v = svc.knowledge_as_of
            if v is None:
                raise SnapshotError(f"Snapshot {svc.snapshot.id[:12]}: a {self._xr} run applied Brazilian event values "
                                    "but the snapshot records no event instant (knowledge:as_of): not a reproduction.")
            t = pd.Timestamp(v)
            return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
        return self._knowledge_as_of()

    def _br_values(self, a, bars: pd.DataFrame, led: pd.DataFrame | None, recon: pd.DataFrame | None,
                   cfg: BacktestConfig, warnings: list[dict]) -> pd.DataFrame | None:
        """rules_v8 (``backtest.br_events``): the canonical bars of a raw COTAHIST listing with the reconciled event
        values applied (kept as the ACCOUNTING copy; the GROSS copy feeds the decisions; ``frames`` and the dataset hash
        keep the raw bars), or None (nothing applicable: the raw bars are used as under rules_v7 and every marker keeps
        the STRONG ``br_unadjusted_event_in_window``)."""
        from lmf_quant.data.br_event_reconciliation import disputes_sha256

        if isinstance(a, ContinuousAsset) or not be.is_raw_cotahist(a, bars):
            return None
        rule = xr.br_reconciliation_rule(self._xr)
        lo, hi = cfg.start_date, cfg.end_date
        if (disputes_sha256() != xr.BR_DISPUTES_SHA256_V8 or be.policy_sha256() != xr.BR_POLICY_SHA256_V8
                or rule != be.RECONCILIATION_RULE):
            raise ValueError(f"{self._xr}: the pinned Brazilian event tables (disputes / policy / reconciliation rule) "
                             "differ from this code's - an edited table needs a new rules version")
        as_of = self._events_as_of()          # M2: recorded for every raw COTAHIST listing (a rerun reads the same state)
        self._br_asof = as_of.isoformat()
        record = getattr(self.data, "record_knowledge_as_of", None)
        if callable(record) and not isinstance(self._service(), SnapshotMarketData):
            record(self._knowledge_as_of())
        if recon is None or not len(recon):
            return None
        if cfg.frequency != Frequency.D1:
            warnings.append(msg("info", "br_event_values_daily_only",
                                f"{a.symbol}: the Brazilian event values (dividends / JCP, splits) are applied to raw "
                                f"COTAHIST bars on daily runs only; this {cfg.frequency.value} run uses the raw prices."))
            return None
        rows = be.rows_as_of(recon, as_of, rule)
        if not rows:
            other = be.other_rule_rows(recon, as_of, rule)
            if other:
                warnings.append(msg("warning", "br_event_not_applied",
                                    f"{a.symbol}: {other} reconciled event row(s) of another reconciliation rule than "
                                    f"{rule} (the one {self._xr} reads): no dividend or split value was applied to the "
                                    "raw COTAHIST prices."))
            return None
        if (self._backfill.get(a.symbol) or {}).get("spliced"):
            warnings.append(msg("warning", "br_event_not_applied",
                                f"{a.symbol}: the bars splice a history backfill of another source: the Brazilian event "
                                "values are not applied (raw prices)."))
            return None
        p = be.plan(rows, led, bars, as_of=as_of, instrument_type=getattr(a, "instrument_type", None))
        if not p.cash and not p.splits:
            self._br_warnings(a, p, lo, hi, warnings, applied=False)
            return None
        canon = be.canonical_bars(bars, p)
        gross = be.canonical_bars(bars, p, gross=True)
        added = be.added_for_schedule(p, canon)
        rec = {"policy": be.POLICY_VERSION, "reconciliation_rule": rule, "as_of": as_of.isoformat(),
               **p.record(lo, hi), "splits_known": be.splits_known(p, bars.index[0].date(), bars.index[-1].date()),
               "added": added,
               "snapshot": {"provider": be.EVENT_PROVIDER, "policy": be.POLICY_VERSION, "reconciliation_rule": rule,
                            "cash": len(p.cash), "splits": len(p.splits)}}
        self._br[a.symbol], self._br_bars[a.symbol], self._br_plan[a.symbol] = rec, canon, p
        self._br_gross[a.symbol] = gross
        self._acct[a.symbol] = canon
        self._kdiv.pop(a.symbol, None)
        self._kstats.pop(a.symbol, None)
        self._br_warnings(a, p, lo, hi, warnings, applied=True)
        return canon

    def _br_warnings(self, a, p, lo: date, hi: date, warnings: list[dict], applied: bool = True) -> None:
        """rules_v8 run warnings of one listing (events with an ex-date in the period). ``applied``: some value was
        applied (else the generic ``br_unadjusted_event_in_window`` of the ledger warnings stays as it is)."""
        def inside(x):
            return lo.isoformat() <= x["ex_date"] <= hi.isoformat()

        def show(xs, f, n=8):
            return ", ".join(f(x) for x in xs[:n]) + (f" ... (+{len(xs) - n})" if len(xs) > n else "")

        cash = [x for x in p.cash if inside(x)]
        splits = [x for x in p.splits if inside(x)]
        if cash or splits:
            n_jcp = sum(1 for x in cash if x["treatment"] != "gross")
            shown = (": " + show(splits, lambda x: f"{x['bar_date']} x{x['factor']:g}")) if splits else ""
            warnings.append(msg("info", "br_event_values_applied",
                                f"{a.symbol}: the raw B3 COTAHIST prices include {len(cash)} dividend / JCP payment(s) "
                                f"({n_jcp} JCP net of the 15% income tax withheld at source) and {len(splits)} split / "
                                f"bonus share event(s) in the period{shown}."))
        weak = [x for x in cash if x["class"] in be.NOT_CONFIRMED]
        if weak:
            warnings.append(msg("warning", "br_event_not_confirmed",
                                f"{a.symbol}: {len(weak)} dividend / JCP payment(s) included whose kind or date the B3 "
                                "COTAHIST marker does not fully confirm (a non-standard marker code on the ex-date, or the "
                                "marker on the first session after an ex-date without trading): "
                                + show(weak, lambda x: f"{x['bar_date']} {x['net']:.6g}") + "."))
        assumed = [x for x in cash if x["treatment"] == "assumed_jcp_net"]
        if assumed:
            warnings.append(msg("warning", "br_dividend_or_jcp_assumed_jcp",
                                f"{a.symbol}: {len(assumed)} payment(s) whose split between dividend and JCP is not "
                                "published were treated as JCP (net of the 15% income tax, the conservative reading): "
                                + show(assumed, lambda x: f"{x['bar_date']} {x['gross']:.6g} -> {x['net']:.6g}") + "."))
        skipped = [x for x in p.skipped if inside(x)]
        if skipped:
            label = {"disputed": "value disputed", "date_only": "kind / value unconfirmed",
                     "unconfirmed": "no B3 COTAHIST marker on its ex-date bar",
                     "no_marker": "no B3 COTAHIST marker after an ex-date without trading",
                     "not_covered": "no B3 COTAHIST evidence",
                     "split_not_verified": "split / bonus without a B3 marker and price evidence", "no_bar": "no bar",
                     "before_first_bar": "before the listing's first bar", "value_missing": "no value",
                     "ledger_record_flagged": "event flagged in the corporate-actions ledger",
                     "ledger_record_not_current": "ledger record revised", "ledger_record_missing": "no ledger record",
                     "marker_without_value": "B3 marker without a known value",
                     "no_reconciliation_row": "known event not reconciled with the B3 markers",
                     "marker_already_used": "its B3 marker already backs another event",
                     "conflicting_values": "two values for one B3 marker"}
            warnings.append(msg("warning", "br_event_not_applied",
                                f"{a.symbol}: {len(skipped)} known event(s) of the period were NOT applied (the raw "
                                "price moves on those dates stay uncompensated): "
                                + show(skipped, lambda x: f"{x['ex_date']} ({label.get(x['reason'], 'not verified')})")
                                + "."))
        if applied:          # audit H1: never silence a raw drop no applied value explains
            lone = [m for m in be.unexplained_markers(p) if lo.isoformat() <= m["ex_date"] <= hi.isoformat()]
            if lone:
                warnings.append(msg("warning", "br_unadjusted_event_in_window",
                                    f"{a.symbol}: STRONG WARNING - the run uses RAW B3 COTAHIST prices and the COTAHIST "
                                    f"marks {len(lone)} ex-event(s) in the period that NO applied value explains: "
                                    + show(lone, lambda m: f"{m['ex_date']} {m['code']} ({m['subtype']})")
                                    + ". The raw price moves on those dates (a spin-off, a distribution of unknown kind "
                                    "or value...) are NOT compensated."))

    def _visible_dividends(self, a, bars: pd.DataFrame, cfg: BacktestConfig, warnings: list[dict]) -> pd.Series:
        """rules_v7 (item 1 of B3.6.5): the dividend column as the DECISIONS may see it - each amount from the later of
        its ex bar and the first bar at / after its knowledge row's ``usable_from`` (``corporate_events.
        visible_dividends``; accepted bases: ``cfg.event_knowledge_bases`` or the default without the CVM IPE text
        tier). The knowledge frame is read once per listing and run (recorded by a recording, served by a replay)."""
        if a.symbol in self._kdiv:
            return self._kdiv[a.symbol]
        bars = self._acct.get(a.symbol, bars)          # converted foreign cash counts like any dividend (LOW 3)
        bars = self._br_gross.get(a.symbol, bars)      # rules_v8: decisions see the GROSS values (audit M4)
        div = bars["dividends"].fillna(0.0)
        if not (div != 0).any() or isinstance(a, ContinuousAsset):
            self._kdiv[a.symbol] = div
            return div
        read = getattr(self.data, "event_knowledge", None)
        kf = read(a, self._knowledge_as_of()) if callable(read) else None
        record = getattr(self.data, "record_knowledge_as_of", None)
        if callable(record) and kf is not None:
            record(self._knowledge_as_of())            # recorded even when the frame is empty (LOW 5)
        accept = (tuple(cfg.event_knowledge_bases) if cfg.event_knowledge_bases is not None
                  else ce.DEFAULT_KNOWLEDGE_BASES) + ("ex_bar_open",)
        provider = (bars.attrs.get("source") or {}).get("provider") or self._provider_code(a)
        if a.symbol in self._br_plan:          # rules_v8: each applied value's own knowledge row, dated on its bar
            kf = be.knowledge_for_bars(kf, self._br_plan[a.symbol])
        series, st = ce.visible_dividends(bars, kf, provider, accept=accept, rule_version=xr.knowledge_rule(self._xr),
                                          rule_revision=xr.knowledge_revision(self._xr))
        st = {**st, "read": kf is not None, "rows": 0 if kf is None else int(len(kf)), "provider": provider}
        self._kdiv[a.symbol], self._kstats[a.symbol] = series, st
        return series

    def _knowledge_as_of(self) -> pd.Timestamp:
        """The knowledge state read by this runner (fixed at the first read, so every listing and cell of a study reads
        the same state): explicit ``knowledge_as_of``, else the service's preset (live reproduction of an experiment),
        else now. A snapshot replay ignores it (it serves the recorded frame). B4.1.0b: "now" is the DATABASE clock (the clock
        of ``first_seen_at``), read after the run's download phase (``_download_first``), so every ledger row the run's own
        ingestions committed is at or before it."""
        if self._kasof is None:
            from datetime import UTC, datetime

            t = self.knowledge_as_of or getattr(self._service(), "knowledge_as_of", None)
            if t is None:
                db_now = getattr(self._service(), "db_now", None)
                t = db_now() if callable(db_now) else datetime.now(UTC)
            t = pd.Timestamp(t)
            self._kasof = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
        return self._kasof

    def _download_first(self, cfg: BacktestConfig, assets: list, load_start: date, xrules: str) -> None:
        """B4.1.0b, the run's DOWNLOAD PHASE (two-phase run, review H1): every ``ensure_bars`` the load of the listings will
        make - the same calls, through the same decisions of ``_stored_bars`` (backfill boundary, provider coverage start,
        late-entry rule) - is made first, before any read of the run's knowledge instant, so the instant (database clock)
        is fixed after the run's own downloads are committed and the run reads the corporate-action rows it downloaded.
        Nothing is read or decided here: a failure is kept by the data service and raised again, unchanged and without a
        second provider call, by the load's identical call (``MarketDataService.download_phase``). Continuous futures are
        built in the load (their contracts carry no ledger read by the instant); a snapshot replay downloads nothing."""
        svc = self._service()
        phase = getattr(svc, "download_phase", None)
        if isinstance(svc, SnapshotMarketData) or not callable(phase):
            return
        real, self._xr, self._bf_cache = self.data, xrules, {}
        self.data = _EnsureOnly(real, svc)
        try:
            with phase():
                for a in assets:
                    if isinstance(a, ContinuousAsset) or getattr(a, "id", None) is None:
                        continue
                    try:
                        self._stored_bars(a, cfg, self._own_start(cfg, a, load_start))
                    except _Ensured:
                        pass
                    except LMFError:
                        pass                 # kept by the service: the load raises it again (its own handling)
                for spec in (cfg.history_splices or {}).values():     # B4.2b: the declared proxies, same call as the load
                    try:
                        self._splice_proxy_bars(self._asset(spec.proxy, cfg.start_date, cfg.end_date), cfg, load_start)
                    except _Ensured:
                        pass
                    except LMFError:
                        pass
        finally:
            self.data = real
            self._bf_first = self._bf_cache      # one read of each verdict per run (rt6 M1): the load keeps these
        newest = getattr(svc, "newest_ledger_row", None)
        if self.knowledge_floor is not None and self.knowledge_as_of is None and self._kasof is None and callable(newest):
            floor = pd.Timestamp(self.knowledge_floor)
            floor = floor.tz_localize("UTC") if floor.tz is None else floor.tz_convert("UTC")
            seen = newest([a.id for a in assets if getattr(a, "id", None) is not None])
            if seen is None or pd.Timestamp(seen) <= floor:
                self._kasof = floor          # nothing first seen after the preferred instant: it governs
            # else: left unset - fixed at the first read, on the database clock, after this download phase

    def knowledge_as_of_iso(self) -> str:
        """The knowledge instant to hand to child processes of a study (``research.parallel``)."""
        return self._knowledge_as_of().isoformat()

    def _knowledge_warnings(self, cfg: BacktestConfig) -> list[dict]:
        out = []
        if not self._kstats:
            return out
        text = {s: st["text_tier_accepted"] for s, st in self._kstats.items() if st["text_tier_accepted"]}
        if text:
            out.append(msg("warning", "event_knowledge_text_tier",
                           f"OPT-IN to the CVM IPE text tier (event_knowledge_bases includes cvm_ipe_text_match): the "
                           f"knowledge of {sum(text.values())} dividend event(s) ({', '.join(sorted(text)[:10])}) rests on "
                           "the subject text of filings before 2022-10-07 (recall measured, precision NOT measured "
                           "against an independent source)."))
        moved = {s: st["moved"] for s, st in self._kstats.items() if st["moved"]}
        if moved:
            out.append(msg("warning", "event_knowledge_after_ex",
                           f"{sum(len(v) for v in moved.values())} dividend event(s) become usable only AFTER their ex "
                           f"bar ({', '.join(sorted(moved)[:10])}): the trailing dividend criteria count them from the "
                           "usable bar."))
        return out

    def _ledger_accounting(self, cfg: BacktestConfig, assets: list, symbols: list[str], index: pd.DatetimeIndex,
                           frames: dict, income: np.ndarray | None, warnings: list[dict]) -> tuple:
        """rules_v7 (B3.6.5): (income_settlement, quantity_factor, cash_in_lieu, record) for the engine; all None and
        record None under older rules. Daily bars only (another frequency: the pre-v7 accounting, stated)."""
        if not xr.ledger_accounting(self._xr):
            return None, None, None, None
        rec: dict = {"rule": xr.VERSIONS[self._xr]["corporate_actions"], "frequency": cfg.frequency.value}
        if cfg.frequency != Frequency.D1:
            lo_ts, hi_ts = pd.Timestamp(cfg.start_date, tz="UTC"), pd.Timestamp(cfg.end_date, tz="UTC")
            splits = (not cfg.fractional_shares) and any(
                bool(((f["split_ratio"].fillna(1.0) != 1.0) & (f.index >= lo_ts) & (f.index <= hi_ts)).any())
                for s_, f in frames.items() if s_ in symbols and "split_ratio" in f)
            stock = any((led is not None and len(led) and bool(ca_current_types(led, cfg) & {"stock_dividend", "merger"}))
                        for led in self._ledgers.values())
            if not ((income is not None and bool(np.any(income != 0))) or splits or stock):
                return None, None, None, {**rec, "applied": False}        # nothing v7 would change: no notice
            warnings.append(msg("info", "corporate_events_daily_only",
                                f"Execution rules {self._xr}: payment-date receivables, stock dividends and cash in "
                                f"lieu use daily bars; a {cfg.frequency.value} run keeps the ex-date cash rule."))
            return None, None, None, {**rec, "applied": False}
        T, N = len(index), len(symbols)
        days = ce._days(index)
        pos = {d: i for i, d in enumerate(days)}
        lo, hi = cfg.start_date, cfg.end_date
        settlement, missing, schedules, rec_anom = None, {}, {}, {}
        if income is not None:
            cols, anomalies = [], {}
            for j, (s_, a) in enumerate(zip(symbols, assets, strict=True)):
                if (isinstance(a, ContinuousAsset) or _is_fixed_income(self._xr, a)
                        or (a.metadata_ or {}).get("price_basis") == "model"):
                    continue                   # coupons / redemptions are paid on their event date by construction
                anom: list = []
                sched, miss = ce.payment_schedule(self.accounting_bars(s_, frames), self._ledgers.get(s_),
                                                  self._backfill.get(s_), foreign=self.accounting_added(s_),
                                                  anomalies=anom)
                anom = [x for x in anom if lo.isoformat() <= x["ex_date"] <= hi.isoformat()]
                if anom:
                    anomalies[s_] = anom
                schedules[s_] = sched
                cols.append((j, sched))
                n = sum(1 for d in miss if lo <= d <= hi and d in pos)
                if n:
                    missing[s_] = n
            settlement = ce.settlement_plan(index, cols)
            if missing:
                shown = ", ".join(f"{k} ({v})" for k, v in sorted(missing.items())[:10])
                warnings.append(msg("warning", "dividend_payment_date_missing",
                                    f"{sum(missing.values())} cash dividend(s) without a payment date in the ledger of "
                                    f"the bars' provider ({shown}{'...' if len(missing) > 10 else ''}): paid in cash on "
                                    "the ex-date (the pre-v7 rule) - the cash between the ex-date and the real payment "
                                    "is overstated (interest, buying power)."))
            if anomalies:
                shown = "; ".join(f"{k} {x['ex_date']} -> {x['payment_date']} ({x['kind']})"
                                  for k, v in sorted(anomalies.items()) for x in v[:3])
                warnings.append(msg("warning", "dividend_payment_date_anomaly",
                                    f"Payment date(s) of the ledger before the ex-date (paid on the ex-date) or more "
                                    f"than {ce.PAYMENT_DELAY_LIMIT_DAYS} days after it (used as published, NOT VERIFIED): "
                                    + shown))
            rec_anom = {k: v for k, v in sorted(anomalies.items())}
        qfac = np.ones((T, N))
        lieu = np.ones((T, N))                         # the share ratio of the split-like event of each bar (1 = none)
        applied, skipped, lieu_bars = [], [], 0
        for j, (s_, a) in enumerate(zip(symbols, assets, strict=True)):
            if isinstance(a, ContinuousAsset) or getattr(a, "instrument_type", None) in FUTURE_TYPES:
                continue
            fr = frames[s_]
            prov = (fr.attrs.get("source") or {}).get("provider") or self._provider_code(a)
            factors, sk = ce.stock_dividend_factors(fr, self._ledgers.get(s_), prov, self._backfill.get(s_))
            ce.check_not_in_bars(prov, fr, factors)          # I1, also here: never a second application
            for d, f in factors.items():
                if d in pos and lo <= d <= hi:
                    qfac[pos[d], j] *= f
                    lieu[pos[d], j] *= f
                    applied.append({"symbol": s_, "ex_date": d.isoformat(), "factor": f})
            skipped += [{"symbol": s_, **{k: (v.isoformat() if isinstance(v, date) else v) for k, v in x.items()}}
                        for x in sk if lo <= x["ex_date"] <= hi]
            if not cfg.fractional_shares and (s_ in self._br_bars
                                              or (a.metadata_ or {}).get("price_basis") != "raw_unadjusted"):
                # rules_v8: the factors applied to a raw COTAHIST listing are split steps of its canonical bars
                sp = self._br_bars.get(s_, fr)["split_ratio"].fillna(1.0).replace(0.0, 1.0)
                for d, r_ in zip(ce._days(sp.index[sp.to_numpy() != 1.0]), sp[sp.to_numpy() != 1.0].to_numpy(),
                                 strict=True):
                    if d in pos and lo <= d <= hi:
                        lieu[pos[d], j] *= float(r_)
        lieu_bars = int((lieu != 1.0).sum())
        if applied:
            warnings.append(msg("warning", "stock_dividend_applied",
                                f"{len(applied)} stock dividend(s) the provider's prices do not carry were applied to the "
                                "QUANTITY on the ex-date (rules_v7): " + ", ".join(
                                    f"{x['symbol']} {x['ex_date']} x{x['factor']:g}" for x in applied[:8])
                                + ". The PRICES are not adjusted: signals see the ex-date drop."))
        if skipped:
            warnings.append(msg("warning", "stock_dividend_not_applied",
                                f"{len(skipped)} stock dividend record(s) NOT applied: " + "; ".join(
                                    f"{x['symbol']} {x['ex_date']} ({x['reason']})" for x in skipped[:6])
                                + ". The price change on those days is not compensated."))
        if income is not None and rec_anom:
            rec["payment_date_anomalies"] = rec_anom
        rec.update(applied=True, payment_dates={k: len(v) for k, v in sorted(schedules.items()) if v},
                   payment_date_missing=dict(sorted(missing.items())), stock_dividends=applied,
                   stock_dividends_not_applied=skipped, cash_in_lieu_bars=lieu_bars,
                   foreign_cash=dict(sorted(self._foreign.items())))
        rec["_schedules"] = schedules
        return (settlement, qfac if applied else None,
                lieu if (lieu_bars and not cfg.fractional_shares) else None, rec)

    def _merger_value(self, a, j: int, last: int, index: pd.DatetimeIndex, close: np.ndarray, assets: list,
                      frames: dict, warnings: list[dict], cfg: BacktestConfig) -> tuple[float | None, dict | None]:
        """rules_v7 (e): the redemption value (engine price basis) of a delisted listing ended by a cash merger of its
        ledger (``corporate_events.merger_terminal``), or (None, None) - the last price stays."""
        if frames is None or a.symbol not in frames:
            return None, None
        day = ce._days(index[last:last + 1])[0]
        terms, why = ce.merger_terminal(self._ledgers.get(a.symbol), day)
        if why:
            warnings.append(msg("warning", "merger_terms_ambiguous", f"{a.symbol}: {why}; redeemed at its last price."))
        if terms is None:
            return None, None
        fr = frames[a.symbol]
        sp = fr["split_ratio"].fillna(1.0).replace(0.0, 1.0)
        traded = (fr["close"] * cum_splits_after(fr.index, sp[sp != 1.0])).reindex([index[last]])
        t_last = float(traded.iloc[0]) if len(traded) else float("nan")
        if not (np.isfinite(t_last) and t_last > 0 and np.isfinite(close[last, j])):
            return None, None
        local = terms["cash"]
        if terms["kind"] == "stock_and_cash_mergers":
            acq = next((x for x in assets if x.symbol == (terms["acquirer_symbol"] or "").upper()
                        and x.symbol in frames and x.currency == a.currency), None)
            px = None
            if acq is not None and terms["ratio"]:
                fa = frames[acq.symbol]
                spa = fa["split_ratio"].fillna(1.0).replace(0.0, 1.0)
                ta = (fa["close"] * cum_splits_after(fa.index, spa[spa != 1.0])).reindex([index[last]])
                px = float(ta.iloc[0]) if len(ta) and np.isfinite(ta.iloc[0]) else None
            if px is None:
                warnings.append(msg("warning", "merger_consideration_not_modelled",
                                    f"{a.symbol}: stock-and-cash merger effective {terms['effective']} ({terms['cash']:g} "
                                    f"{terms['currency'] or a.currency} + {terms['ratio'] or '?'} "
                                    f"{terms['acquirer_symbol'] or '?'} per share): the acquirer's price on "
                                    f"{day} is not in the run - redeemed at the LAST PRICE (the stock part is not modelled)."))
                return None, None
            local = terms["cash"] + terms["ratio"] * px
        if terms.get("currency") and terms["currency"].upper() != (a.currency or "").upper():
            r, pair = self._fx_at_close(a, terms["currency"].upper(), index[last], cfg, warnings,
                                        "the cash consideration of its merger")
            warnings.append(msg("warning", "event_currency_converted",
                                f"{a.symbol}: merger consideration {local:.6g} {terms['currency']} converted to "
                                f"{a.currency} at {r:.6g} ({pair}, fixing known at the close of {day})."))
            local = local * r
        value = local * float(close[last, j]) / t_last          # local per share -> engine basis (adjustment, FX)
        warnings.append(msg("warning", "merger_cash_redemption",
                            f"{a.symbol}: delisted by a {terms['kind'].replace('_', ' ')[:-1]} effective {terms['effective']}: "
                            f"converted at the ledger's consideration {local:.6g} {a.currency} per share (last price "
                            f"{t_last:.6g}) on {day} (rules_v7; overrides delisting_value)"
                            + (f"; paid on {terms['payment_date']} (a receivable until then)."
                               if terms.get("payment_date") else "; no payable date in the ledger: cash on that bar.")))
        return value, {**terms, "consideration_local": local, "last_price_local": t_last}

    def _new_run(self) -> bool:
        """Not a reproduction of a stored run nor a snapshot replay: the strategy version gate applies."""
        return (self.enforce_strategy_version and not self.reproduction
                and not isinstance(self._service(), SnapshotMarketData))

    def strategy_version_gate(self, cfg: BacktestConfig) -> dict:
        """The implementation identity of ``cfg.strategy`` (``strategies.identity``); a new run whose identity differs
        from the registered one stops here (``StrategyVersionError``). A study calls it before its cells: as a cell
        error it would only be N invalid cells."""
        return strategy_gate(self.session, get_strategy_class(cfg.strategy), enforce=self._new_run())

    def _strategy_record(self, strategy: Strategy, warnings: list[dict], identity: dict) -> StrategyRecord:
        """The row of (code, version) (``strategies.identity.anchor_identity``). A reproduction reports a different
        identity and leaves the row as it is."""
        cls = type(strategy)
        rec = anchor_identity(self.session, cls, identity, upgrade=self._new_run())
        h = identity["implementation_hash"]
        if rec.source_hash not in (h, identity["source_hash"]):
            warnings.append(msg("warning", "strategy_changed",
                                f"{cls.code} v{cls.version}: the implementation differs from the registered one "
                                f"({rec.source_hash[:12]}, now {h[:12]}) without a version bump; this reproduction was "
                                "not refused, and may not match runs recorded under the registered implementation."))
        return rec

    # --- main ------------------------------------------------------------------------------

    def _adv_panel(self, assets: list, frames: dict, adjusted: dict, local: dict, index: pd.DatetimeIndex,
                   margined: np.ndarray, lookback: int) -> tuple[np.ndarray, dict[str, str], np.ndarray]:
        """B4.2c (rules_v11, ``backtest.liquidity``): T x N ADV known at each decision bar of ``index`` (portfolio currency, NaN
        = unknown or exempt), {symbol: exemption reason} (static instrument facts, never a bar: audit H1) and T x N "the window
        recorded only zero volume" (``liquidity.adv_window``). The financial volume of a bar is the universe criterion's (provider
        close x provider volume - invariant to the split adjustment - x FX), on the listing's OWN loaded bars; unknown (never
        zero) where the volume is missing, on close-only bars, on a backfilled span and on sessions complemented from a secondary
        source (audit L3: another source's volume basis); the spliced history before its cut has no volume (``history_splice``)."""
        out = np.full((len(index), len(assets)), np.nan)
        zero = np.zeros((len(index), len(assets)), dtype=bool)
        exempt: dict[str, str] = {}
        for j, a in enumerate(assets):
            s = a.symbol
            prov = frames.get(s)
            fv = None
            if not margined[j] and not isinstance(a, ContinuousAsset) and prov is not None and "volume" in prov.columns:
                unknown = pd.Series(False, index=prov.index)
                bfi = self._backfill.get(s) or {}
                if bfi.get("spliced"):
                    unknown |= prov.index < pd.Timestamp(bfi["boundary"], tz="UTC")
                co = prov.attrs.get("close_only")
                if co:
                    unknown |= prov.index.strftime("%Y-%m-%d").isin(co["dates"])
                filled = {d for c in prov.attrs.get("complemented") or [] for d in c.get("dates") or []}
                if filled:
                    unknown |= prov.index.strftime("%Y-%m-%d").isin(sorted(filled))
                fx = None
                if s in adjusted and s in local:
                    fx = (adjusted[s]["close"] / local[s]["close"]).reindex(prov.index)
                fv = lq.financial_volume(prov["close"], prov["volume"], fx, unknown)
            reason = lq.exemption(getattr(a, "asset_class", None), bool(margined[j]))
            if reason is not None:
                exempt[s] = reason
                continue
            if fv is not None:                    # no volume column at all: every ADV unknown (never invented)
                out[:, j], zero[:, j] = lq.adv_window(fv, lookback, index)
        return out, exempt, zero

    @staticmethod
    def _liquidity_eligibility(assets: list, margined: np.ndarray, start) -> pd.DataFrame:
        """B4.2c (audit M3): the registry facts the cap's eligibility reads (asset class, futures) as ONE frame of the run's data
        (``dataset_hash``, ``period_data``) and a snapshot reference: a rerun after a registry edit is not "dataset identical".
        Added ONLY when ``liquidity`` is set (a run without it keeps its dataset hash)."""
        row = {a.symbol: f"{(getattr(a, 'asset_class', None) or '').lower()}|{'future' if margined[j] else 'listing'}|"
                         f"{lq.exemption(getattr(a, 'asset_class', None), bool(margined[j])) or 'eligible'}"
               for j, a in enumerate(assets)}
        return pd.DataFrame([row], index=pd.DatetimeIndex([pd.Timestamp(start, tz="UTC")]))[sorted(row)]

    def universe_inputs(self, ucfg: UniverseConfig, cfg: BacktestConfig, assets: list, frames: dict, local: dict,
                        adjusted: dict, full_index: pd.DatetimeIndex, no_data: list[str],
                        warnings: list[dict]) -> UniverseInputs:
        """Panels the universe / factor engines need, from the data the run already loaded."""
        symbols = [a.symbol for a in assets]
        present, traded, fin_vol, close, divs, prov_close, ca = {}, {}, {}, {}, {}, {}, {}
        unknown_vol: dict[str, pd.Series] = {}
        close_only_assets: list[str] = []
        backfill_unknown: list[str] = []
        for a in assets:
            s = a.symbol
            prov = self._br_gross.get(s, frames[s])     # rules_v8: a raw COTAHIST listing's canonical GROSS bars
            splits = prov["split_ratio"].replace(0.0, 1.0)
            splits = splits[splits != 1.0]
            raw = (a.metadata_ or {}).get("price_basis") == "raw_unadjusted" and s not in self._br_bars
            px = prov["close"] * (1.0 if raw else cum_splits_after(prov.index, splits))   # as traded that day
            fx = (adjusted[s]["close"] / local[s]["close"]).reindex(prov.index)          # 1 for the base currency
            present[s] = pd.Series(True, index=prov.index).reindex(full_index, fill_value=False)
            traded[s] = px.reindex(full_index)
            # price x volume is invariant to the provider's split adjustment (both are rescaled)
            fin_vol[s] = (prov["close"] * prov["volume"].fillna(0.0) * fx).reindex(full_index)
            bfi = self._backfill.get(s) or {}
            if bfi.get("spliced"):          # backfilled span: volume DATA NOT AVAILABLE (never 0, never another basis)
                unknown_vol[s] = pd.Series(prov.index < pd.Timestamp(bfi["boundary"], tz="UTC"),
                                           index=prov.index).reindex(full_index, fill_value=False)
                backfill_unknown.append(s)
            co = prov.attrs.get("close_only")
            if co:      # rt9 M3: the volume of a close-only bar is UNKNOWN (a 0 there is "not recorded", never "no trading")
                mask = pd.Series(prov.index.strftime("%Y-%m-%d").isin(co["dates"]), index=prov.index)
                unknown_vol[s] = (unknown_vol[s] | mask.reindex(full_index, fill_value=False)) if s in unknown_vol \
                    else mask.reindex(full_index, fill_value=False)
                close_only_assets.append(s)
            close[s] = self._br_signal.get(s, adjusted[s])["close"].reindex(full_index)   # rules_v8: gross TR
            divs[s] = prov["dividends"].reindex(full_index)
            if "dividend_yield" in universe_criteria(ucfg) and xr.knowledge_rule(self._xr) is not None:
                divs[s] = self._visible_dividends(a, prov, cfg, warnings).reindex(full_index)
            prov_close[s] = prov["close"].reindex(full_index)
            ca[s] = not raw and (a.metadata_ or {}).get("price_basis") != "model"
        wanted = universe_criteria(ucfg)
        vol_crit = sorted(wanted & {"adv", "illiquidity"})
        if backfill_unknown and vol_crit:
            # rt5 H5 / rt6 L1: backtest universes AND factor studies (their score's criteria are in ``wanted``)
            names = sorted(backfill_unknown)
            warnings.append(msg("warning", "backfill_volume_unavailable",
                                f"Volume criteria ({', '.join(vol_crit)}) are used but the volume of the backfilled "
                                f"span "
                                f"is DATA NOT AVAILABLE for {', '.join(names[:10])}{'...' if len(names) > 10 else ''}: "
                                "windows reaching before the boundary give NaN (the asset fails / is not scored "
                                "there) - volume bases are never mixed in one window."))
        if close_only_assets and vol_crit:
            warnings.append(msg("warning", "close_only_volume_unknown",
                                f"Volume criteria ({', '.join(vol_crit)}) are used but the volume of CLOSE-ONLY bars is UNKNOWN "
                                f"(the provider recorded no volume; a 0 there means not recorded, not 'no trading') for "
                                f"{', '.join(close_only_assets[:10])}{'...' if len(close_only_assets) > 10 else ''}: windows that "
                                "reach them give NaN (the asset fails / is not scored there)."))
        attrs = {}
        ledger = None
        self._attributes_pit_info = None
        if xr.attribute_pit(self._xr) and self._reads_attributes(wanted):
            ledger, attrs = self._attributes_pit(ucfg, assets, adjusted, full_index, symbols, cfg, warnings)   # rules_v10
        elif wanted & ATTRIBUTE_CRITERIA or wanted - PRICE_CRITERIA:
            rows = {a.symbol: self.data.asset_attributes(a) for a in assets}
            attrs = attribute_panels(rows, full_index, symbols)
        membership = None
        if ucfg.type == "membership":
            rows = self.data.membership_rows(ucfg.membership_set)
            if rows.empty:
                raise DataUnavailableError(f"DATA NOT AVAILABLE: membership set '{ucfg.membership_set}' has no "
                                           "stored rows; import its composition (POST /universes/memberships).")
            rows = self._membership_by_listing(rows, assets)
            membership = membership_panel(rows, full_index, symbols)
            outside = sorted(set(rows["symbol"]) - set(symbols) - set(no_data))
            if outside:
                warnings.append(msg("warning", "universe_members_not_candidates",
                                    f"{len(outside)} member(s) of {ucfg.membership_set} are not in the asset list "
                                    f"and cannot be held: {', '.join(outside[:20])}"))
        # exchange / currency are STRUCTURAL to a listing (another venue or trading currency is another listing, B2): one value for its
        # whole life; up to rules_v9 country (assets.market) too. asset_class: point-in-time history when recorded (below).
        # rules_v10: the cadastre classifies nothing (``_asset_class_known``) and its market is no listing country (``_country_known``),
        # so neither is even handed to the universe
        country_pit = xr.country_known_only(self._xr)
        static = {a.symbol: {"asset_class": None if xr.attribute_pit(self._xr) else a.asset_class, "exchange": a.exchange,
                             "currency": a.currency, "country": None if country_pit else a.market} for a in assets}
        delisted = self._delisted_panel(assets, full_index, symbols) if xr.universe_excludes_delisted(self._xr) else None
        self._classification = None
        live = None
        if ledger is not None and ("asset_class" in wanted or "country" in wanted and country_pit):
            live = trading_panel(ucfg, pd.DataFrame(present).reindex(index=full_index, columns=symbols, fill_value=False))
            live = live if delisted is None else live & ~delisted
            live = live if membership is None else live & membership.astype(bool)
        if "asset_class" in wanted:
            if ledger is not None:
                panel, self._classification = self._asset_class_known(ucfg, cfg, assets, full_index, symbols, live, warnings,
                                                                      ledger, attrs.get("asset_class"))
            else:
                panel, self._classification = self._asset_class_panel(assets, full_index, symbols, static, warnings)
            if panel is not None:
                attrs = {**attrs, "asset_class": panel}
        if "country" in wanted and country_pit:
            panel, record = self._country_known(ucfg, cfg, full_index, symbols, live, warnings, ledger or {},
                                                attrs.get(ap.CRITERION_ATTRIBUTE["country"]))
            attrs = {**attrs, "country": panel}
            self._classification = {**(self._classification or {}), **record}
        inp = UniverseInputs(full_index, symbols, pd.DataFrame(present), pd.DataFrame(traded), pd.DataFrame(fin_vol),
                             pd.DataFrame(close), self._ppy, static, attrs, membership,
                             pd.DataFrame(divs), pd.DataFrame(prov_close), ca, series_source=self._port,
                             volume_unknown=(pd.DataFrame(unknown_vol).reindex(columns=symbols, fill_value=False)
                                             .fillna(False).astype(bool) if unknown_vol else None),
                             delisted=delisted,
                             typed_attributes=ledger is not None, finite_only=xr.nonfinite_excluded(self._xr))
        # a criterion with no value for any candidate on any date cannot select anything: say so
        panels = Panels(inp)
        for key in universe_panel_keys(ucfg):
            if panels.get(*key).isna().all().all():
                warnings.append(msg("warning", "universe_attribute_missing",
                                    f"Criterion '{key[0]}' has no data for any candidate (e.g. attribute not "
                                    "imported, or a source without dividends): DATA NOT AVAILABLE, no asset can "
                                    "pass or be ranked by it."))
        return inp

    @staticmethod
    def _membership_by_listing(rows: pd.DataFrame, assets: list) -> pd.DataFrame:
        """Membership rows keyed by the CANDIDATE that names each listing (B3.2.1): a row belongs to a listing
        (``asset_id``), so a candidate asked by a former ticker, TICKER:MIC or a source alias matches its own
        membership; one listing asked under two keys gets the row under both. Rows of listings that are not
        candidates keep their current ticker (reported as members outside the asset list). Rows without
        ``asset_id`` (replay of a snapshot older than format 5) are matched by the stored symbol, as before."""
        if "asset_id" not in rows.columns:
            return rows
        keys: dict[int, list[str]] = {}
        for a in assets:
            if getattr(a, "id", None) is not None:
                keys.setdefault(int(a.id), []).append(a.symbol)
        out = []
        for r in rows.to_dict("records"):
            for k in keys.get(int(r["asset_id"]), [r["symbol"]]):
                out.append({**r, "symbol": k})
        return pd.DataFrame(out, columns=rows.columns)

    @staticmethod
    def _delisted_panel(assets: list, full_index: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
        """bool T x N (rules_v10): the candidate's ``delisted_at`` is before the bar's date. The date itself may still be
        traded; a listing without a date is bounded by its bars only (``stale_bars``)."""
        days = np.array([t.date() for t in full_index], dtype="datetime64[D]")
        ends = {a.symbol: getattr(a, "delisted_at", None) for a in assets}
        return pd.DataFrame({s: days > np.datetime64(ends[s], "D") if ends[s] is not None else np.zeros(len(days), dtype=bool)
                             for s in symbols}, index=full_index, columns=symbols)

    @staticmethod
    def _reads_attributes(wanted: set[str]) -> bool:
        return bool(wanted & ATTRIBUTE_CRITERIA or wanted - PRICE_CRITERIA or "asset_class" in wanted or "country" in wanted)

    @staticmethod
    def _not_pit_text(not_pit: dict[str, list[dict]]) -> str:
        listing = "; ".join(f"{s}: " + ", ".join(sorted({e["attribute"] for e in errs})) for s, errs in not_pit.items())
        return (f"imported attribute(s) without verifiable availability ({ap.NOT_PIT_CODE}) - {listing}. Nothing proves these values "
                "were known on the dates decisions of the run would use them: import them with available_at and "
                "availability_evidence (a correction is a new version, nothing is overwritten), use point-in-time fundamentals, "
                f"change the criteria or the period, or set {ATTRIBUTES_OVERRIDE_FIELD}=true to run under the assumption that each "
                "is known from its available_at or, without one, its valid_from.")

    def _attributes_refused(self, cfg: BacktestConfig, assets: list, frames: dict) -> dict[str, list[dict]]:
        """The attribute rows this run would refuse, for the stop of the grave-data gate (which comes first): every block is
        listed at once. Empty when the attribute gate would let the run go."""
        ucfg = self.gate_universe or cfg.universe
        replay = isinstance(self._service(), SnapshotMarketData)
        if (ucfg is None or not xr.attribute_pit(self._xr) or self.strict_attributes or cfg.attributes_pit_override
                or self.reproduction or replay or not self._reads_attributes(universe_criteria(ucfg))):
            return {}
        listings = [a for a in assets if a.symbol in frames and len(frames[a.symbol])]
        if not listings:
            return {}
        index = frames[listings[0].symbol].index
        for a in listings[1:]:
            index = index.union(frames[a.symbol].index)
        return self._attributes_state(ucfg, cfg, listings, frames, index, [])[3]

    def _attributes_state(self, ucfg: UniverseConfig, cfg: BacktestConfig, assets: list, adjusted: dict,
                          full_index: pd.DatetimeIndex, warnings: list[dict]) -> tuple[dict, set[str], pd.DatetimeIndex, dict]:
        """(ledger, attributes the criteria read, decision instants, rows that are not point in time) of a run. The ledger as the
        platform held it at the run's knowledge instant (one state per run, recorded)."""
        as_of = self._knowledge_as_of()
        ledger = {a.symbol: self.data.asset_attribute_versions(a, as_of) for a in assets if getattr(a, "id", None) is not None}
        write_as_of = getattr(self.data, "record_knowledge_as_of", None)
        if callable(write_as_of):
            write_as_of(as_of)               # recorded even when every frame is empty (a live reproduction reads this state)
        names = ap.attribute_inputs(universe_criteria(ucfg), PRICE_CRITERIA)
        decisions = self._decision_instants(assets, adjusted, full_index, cfg, warnings)
        not_pit = ap.not_pit_rows(ledger, full_index, decisions, names,
                                  effective_selection_bars(ucfg, full_index, cfg.start_date))
        return ledger, names, decisions, not_pit

    def _attributes_pit(self, ucfg: UniverseConfig, assets: list, adjusted: dict, full_index: pd.DatetimeIndex,
                        symbols: list[str], cfg: BacktestConfig, warnings: list[dict]) -> tuple[dict, dict]:
        """rules_v10 (``data.attribute_pit``): (the ledger of the candidates, {attribute: T x N panel known at each decision}).
        A row without verifiable availability whose late arrival costs a decision of the run stops a NEW run (the data-quality
        policy: ``DataQualityError``, type ``attributes_not_pit``) unless ``cfg.attributes_pit_override``; with it, and on every
        reproduction or snapshot replay, exactly the rows listed are read under the stated assumption, with the warning
        ``attributes_not_pit``. An existing paper account (``strict_attributes``) reads them strictly, with the warning."""
        ledger, names, decisions, not_pit = self._attributes_state(ucfg, cfg, assets, adjusted, full_index, warnings)
        as_of = self._knowledge_as_of()
        replay = isinstance(self._service(), SnapshotMarketData)
        assumed = None
        if not_pit:
            listing = "; ".join(f"{s}: " + ", ".join(sorted(f"{e['attribute']} {e['date']} v{e['version']}" for e in errs))
                                for s, errs in not_pit.items())
            if self.strict_attributes:
                warnings.append(msg("warning", ap.NOT_PIT_CODE,
                                    "Imported attribute(s) without verifiable availability, read ONLY from their import on (an "
                                    f"existing paper account never stops, never assumes): {listing}."))
            elif not (cfg.attributes_pit_override or self.reproduction or replay):
                raise DataQualityError(f"DATA QUALITY: {self._not_pit_text(not_pit)}", errors=not_pit,
                                       override_fields=[ATTRIBUTES_OVERRIDE_FIELD])
            else:
                assumed = not_pit
                # the same text with the override, on a reproduction and on a replay (a factor study's warnings are compared)
                warnings.append(msg("warning", ap.NOT_PIT_CODE,
                                    f"Imported attribute(s) NOT point in time, used under an ASSUMPTION ({ATTRIBUTES_OVERRIDE_FIELD}, or "
                                    "a reproduction of such a run): each version listed is read as known from its available_at or, "
                                    "without one, its valid_from, and nothing proves it - decisions may use information from "
                                    f"their future: {listing}."))
        needs_number, needs_text = (ap.criterion_attributes(n) for n in attribute_usage(ucfg))     # country reads listing_country
        incompatible = ap.incompatible_rows(ledger, full_index, decisions, needs_number & names, needs_text & names,
                                            effective_selection_bars(ucfg, full_index, cfg.start_date), assumed)
        if incompatible:
            rows = [{"symbol": s, **e} for s, errs in incompatible.items() for e in errs]
            listing = "; ".join(f"{e['symbol']} {e['attribute']} v{e['version']} = {e['value']!r} ({e['source']}), from "
                                f"{e['first_decision']}" for e in rows[:10]) + (f" ... (+{len(rows) - 10})" if len(rows) > 10 else "")
            warnings.append({**msg("warning", ap.INCOMPATIBLE_CODE,
                                   "Imported attribute value(s) of a type the criterion cannot read: not converted, not zero, the value "
                                   "does not count on those decisions. The asset is not eligible there unless the criterion resolves without "
                                   "it (a derived criterion from another input, a score with missing = available from its other factors); "
                                   f"the other assets are not affected: {listing}."),
                             "rows": rows})
        nonfinite = ap.nonfinite_rows(ledger, full_index, decisions, names, effective_selection_bars(ucfg, full_index, cfg.start_date),
                                      assumed)
        if nonfinite:
            rows = [{"symbol": s, **e} for s, errs in nonfinite.items() for e in errs]
            listing = "; ".join(f"{e['symbol']} {e['attribute']} v{e['version']} = {e['value']} ({e['source']}), from "
                                f"{e['first_decision']}" for e in rows[:10]) + (f" ... (+{len(rows) - 10})" if len(rows) > 10 else "")
            warnings.append({**msg("warning", ap.NONFINITE_CODE,
                                   "Stored attribute value(s) that are not finite numbers (inf, -inf, NaN), excluded: not zero, and no older "
                                   "row takes their place. The attribute has no value for the asset on those decisions, so the asset is not "
                                   "eligible there unless the criterion resolves without it (a derived criterion from another input, a score "
                                   f"with missing = available from its other factors); the other assets are not affected: {listing}."),
                             "rows": rows})
        record = ap.pit_record(ledger, names, not_pit, incompatible, nonfinite)
        write_record = getattr(self.data, "record_attributes_pit", None)
        if callable(write_record):
            write_record(record)
        self._attributes_pit_info = {**record, "as_of": as_of.isoformat(), "assumed_known": assumed is not None}
        self._attribute_clock = (decisions, assumed)
        return ledger, ap.pit_panels(ledger, full_index, decisions, symbols, names, assumed=assumed)

    def _asset_class_known(self, ucfg: UniverseConfig, cfg: BacktestConfig, assets: list, full_index: pd.DatetimeIndex,
                           symbols: list[str], live: pd.DataFrame, warnings: list[dict], ledger: dict[str, pd.DataFrame],
                           pit_panel: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
        """asset_class of every candidate on every bar, rules_v10 (user decision, B4.0.2): ``pit_panel``, the rows of the ledger on the
        bars each is valid and known, and nothing else. The cadastre has no history, so it is no evidence of what was known in the past:
        it fills no bar, before the first known row, after valid_to or for a listing without rows, and a PATCH of it changes no
        selection. There the class is unknown: ``no data: asset_class``, under ``not_in`` too. ``live`` (bool T x N): the candidates a
        selection would otherwise consider; the warning lists only the decisions the unknown class really reaches."""
        panel = (pd.DataFrame(np.nan, index=full_index, columns=symbols, dtype=object) if pit_panel is None
                 else pit_panel.astype(object))
        built = sorted(a.symbol for a in assets if isinstance(a, ContinuousAsset))
        for a in assets:
            if isinstance(a, ContinuousAsset):      # built from futures contracts: a future by construction
                panel[a.symbol] = a.asset_class
        rows, history = self._unknown_decisions(ucfg, cfg, full_index, symbols, live, ledger, panel, "asset_class", "decisions_without_class")
        if rows:
            listing = ", ".join(f"{r['symbol']} ({r['decisions_without_class']}, {r['first_decision']}..{r['last_decision']})" for r in rows[:20])
            warnings.append({**msg("warning", ap.ASSET_CLASS_UNKNOWN_CODE,
                                   f"asset_class is unknown on decisions of {len(rows)} candidate(s): no row of the attribute ledger is valid and "
                                   "known there. The current register is NOT used, it has no history to prove what was known then; the asset "
                                   "is not eligible on those decisions (no data: asset_class, under not_in too) and is not scored when a score "
                                   f"is neutralized by asset_class. Import asset_class rows with their availability to classify it: {listing}"
                                   f"{'...' if len(rows) > 20 else ''}"),
                             "rows": rows})
        return panel, {"asset_class": {
            "rule": "only the asset_attribute_versions rows of 'asset_class' classify a listing, on the bars each is valid and known at the "
                    "decision; before the first known row, after valid_to and without rows the class is unknown (no data: asset_class). The "
                    "register (assets.asset_class) has no history and is not read; a continuous future is a future by construction",
            "listings_with_history": history, "listings_without_history": sorted(set(symbols) - set(history) - set(built)),
            "continuous_futures": built,
            "decisions_without_class": {r["symbol"]: r["decisions_without_class"] for r in rows}},
            "structural": {"exchange": "listing venue", "currency": "listing trading currency",
                           "rule": "exchange and currency are structural to the listing (a new venue / currency is a new listing)"}}

    def _unknown_decisions(self, ucfg: UniverseConfig, cfg: BacktestConfig, full_index: pd.DatetimeIndex, symbols: list[str],
                           live: pd.DataFrame, ledger: dict[str, pd.DataFrame], panel: pd.DataFrame, attribute: str,
                           count_key: str) -> tuple[list[dict], list[str]]:
        """rules_v10, a value read only from known ledger rows (``_asset_class_known``, ``_country_known``): (one row per candidate whose
        value is unknown on a decision of the run that ``live`` - the candidates a selection would otherwise consider - reaches, with
        the count under ``count_key``, the first and last such decision and whether a row of ``attribute`` was known by the last one;
        the listings with a row of ``attribute`` known by the last decision of the run)."""
        decide_on = effective_selection_bars(ucfg, full_index, cfg.start_date)
        # "history" is what the run could know: a row known only after a decision says nothing about that decision, and a row known after
        # the last one changes no field of the run
        decisions, assumed = self._attribute_clock or (None, None)
        at = None if decisions is None else pd.DatetimeIndex(decisions).tz_convert("UTC").as_unit("ns").asi8
        first_known = {s: ap.first_known(df, attribute, (assumed or {}).get(s)) for s, df in ledger.items()}
        deciding = np.flatnonzero(decide_on)

        def known_by(s: str, bar: int) -> bool:
            return at is not None and first_known.get(s) is not None and bool(first_known[s] <= at[bar])

        history = sorted(s for s in ledger if len(deciding) and known_by(s, int(deciding[-1])))
        rows = []
        for s in sorted(symbols):
            hit = np.flatnonzero(panel[s].isna().to_numpy() & decide_on & live[s].to_numpy())
            if len(hit):
                rows.append({"symbol": s, count_key: int(len(hit)),
                             "first_decision": full_index[hit[0]].date().isoformat(),
                             "last_decision": full_index[hit[-1]].date().isoformat(), "has_history": known_by(s, int(hit[-1]))})
        return rows, history

    def _country_known(self, ucfg: UniverseConfig, cfg: BacktestConfig, full_index: pd.DatetimeIndex, symbols: list[str],
                       live: pd.DataFrame, warnings: list[dict], ledger: dict[str, pd.DataFrame],
                       pit_panel: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
        """The criterion ``country`` on every bar, rules_v10 (``country_pit``, decision of the user, B4.0.3: the policy of asset_class): the
        LISTING country, from ``pit_panel`` - the rows of the ledger attribute ``listing_country`` on the bars each is valid and known - and
        nothing else. The register's ``market`` has no history, so it is no evidence of what was known: it fills no bar, before the first
        known row, after valid_to or for a listing without rows, and a PATCH of it changes no selection. Nothing is derived from the venue,
        and no other country fact (domicile, risk, incorporation) stands in for it. Unknown: ``no data: country``, under ``not_in`` too.
        The warning ``country_unknown`` lists only the decisions the unknown country really reaches (``live``)."""
        attribute = ap.CRITERION_ATTRIBUTE["country"]
        panel = (pd.DataFrame(np.nan, index=full_index, columns=symbols, dtype=object) if pit_panel is None
                 else pit_panel.astype(object))
        rows, history = self._unknown_decisions(ucfg, cfg, full_index, symbols, live, ledger, panel, attribute, "decisions_without_country")
        rows = [{**r, "attribute": attribute} for r in rows]
        if rows:
            n = sum(r["decisions_without_country"] for r in rows)
            listing = ", ".join(f"{r['symbol']} ({r['decisions_without_country']}, {r['first_decision']}..{r['last_decision']})"
                                for r in rows[:20])
            warnings.append({**msg("warning", ap.COUNTRY_UNKNOWN_CODE,
                                   f"The listing country (criterion country, attribute {attribute}) is unknown on {n} decision(s) of {len(rows)} "
                                   f"candidate(s): no row of {attribute} is valid and known there. The current register (assets.market) is NOT "
                                   "used, it has no history to prove what was known then, and nothing is derived from the venue or from another "
                                   "country attribute; the asset is not eligible on those decisions (no data: country, under not_in too) and is "
                                   f"not scored when a score is neutralized by country. Import {attribute} rows with their availability: {listing}"
                                   f"{'...' if len(rows) > 20 else ''}"),
                             "rows": rows})
        return panel, {"country": {
            "rule": f"criterion country = the listing country: only the asset_attribute_versions rows of '{attribute}', on the bars each is "
                    "valid and known at the decision; before the first known row, after valid_to and without rows it is unknown (no data: "
                    "country). The register (assets.market) has no history and is not read; nothing is derived from the venue; "
                    "domicile_country, risk_country and incorporation_country are other facts, never read for it",
            "attribute": attribute, "listings_with_history": history, "listings_without_history": sorted(set(symbols) - set(history)),
            "decisions_without_country": {r["symbol"]: r["decisions_without_country"] for r in rows}}}

    def _asset_class_panel(self, assets: list, full_index: pd.DatetimeIndex, symbols: list[str], static: dict,
                           warnings: list[dict]) -> tuple[pd.DataFrame | None, dict | None]:
        """asset_class of every candidate on every bar up to rules_v9 (B3.2.1, user decision D4; rules_v10: ``_asset_class_known``). A
        listing with ``asset_class`` rows in ``asset_attributes`` is classified point in time (the row with valid_from <= date; before the
        first one: no value, DATA NOT AVAILABLE, never the cadastral value). A listing without history uses its
        cadastral ``asset_class`` for its whole life - a PATCH of asset_class is a CORRECTION of the record, not a
        change in time - with status UNBOUNDED, recorded in the universe record and said in an info message.
        (None, None) when the history cannot be read (replay of a snapshot older than format 5: the original run
        used the cadastral value, which the snapshot froze)."""
        rows, pit, unbounded, built = {}, [], [], []
        for a in assets:
            if isinstance(a, ContinuousAsset):     # built from futures contracts: a future by construction
                built.append(a.symbol)
                continue
            h = self.data.asset_class_history(a)
            if h is None:
                return None, None
            if len(h):
                rows[a.symbol] = h
                pit.append(a.symbol)
            else:
                unbounded.append(a.symbol)
        panel = attribute_panels(rows, full_index, symbols).get("asset_class") if rows else None
        panel = (pd.DataFrame(None, index=full_index, columns=symbols, dtype=object) if panel is None
                 else panel.astype(object))
        for s in unbounded + built:
            panel[s] = static[s]["asset_class"] or None
        if unbounded:
            warnings.append(msg("info", "universe_classification_unbounded",
                                f"asset_class of {len(unbounded)} candidate(s) has no point-in-time history: the "
                                f"cadastral value is used for the whole period (UNBOUNDED; a correction of the "
                                f"record applies to the listing's whole life): {', '.join(sorted(unbounded)[:20])}"
                                f"{'...' if len(unbounded) > 20 else ''}"))
        return panel, {"asset_class": {
            "point_in_time": sorted(pit), "unbounded": sorted(unbounded), "continuous_futures": sorted(built),
            "rule": "asset_attributes rows of 'asset_class' (value from valid_from on; none before the first row); "
                    "without history the cadastral asset_class for the listing's whole life (UNBOUNDED)"},
            "structural": {"exchange": "listing venue", "currency": "listing trading currency",
                           "country": "listing market",
                           "rule": "structural to the listing (a new venue / currency is a new listing): SAFE"}}

    def _empty_reasons(self, selections: list[dict]) -> str:
        """rules_v10: why the empty selections are empty, for the warning ``universe_empty``; '' before (its text stays as recorded)."""
        if not xr.attribute_pit(self._xr):
            return ""
        counts: dict[str, int] = {}
        for sel in selections:
            if not sel["members"] and not sel["short_members"]:
                for reason, e in sel["excluded"].items():
                    counts[reason] = counts.get(reason, 0) + e["count"]
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return f". Exclusions on those dates: {'; '.join(f'{r} ({n})' for r, n in top[:5])}" if top else ""

    def _universe(self, cfg: BacktestConfig, assets: list, frames: dict, local: dict, adjusted: dict,
                  full_index: pd.DatetimeIndex, no_data: list[str], warnings: list[dict]):
        """Point-in-time membership (T x N side in {-1, 0, 1}) and its record (see universe/engine.py)."""
        ucfg = cfg.universe
        symbols = [a.symbol for a in assets]
        inp = self.universe_inputs(ucfg, cfg, assets, frames, local, adjusted, full_index, no_data, warnings)
        res = select_universe(ucfg, inp)
        self.warn_score_overflow(inp, warnings)
        start = pd.Timestamp(cfg.start_date, tz="UTC")
        in_period = [s for s in res.selections if pd.Timestamp(s["date"]) >= start]
        empty = [s["date"][:10] for s in in_period if not s["members"] and not s["short_members"]]
        if empty:
            warnings.append(msg("warning", "universe_empty",
                                f"The universe had no member on {len(empty)} of {len(in_period)} selection date(s) in "
                                f"the period (the portfolio stays in cash): {', '.join(empty[:5])}"
                                f"{'...' if len(empty) > 5 else ''}{self._empty_reasons(in_period)}"))
        delisted = sorted(a.symbol for a in assets if a.delisted_at is not None) + sorted(no_data)
        ends = {s: frames[s].index[-1] for s in symbols}
        stopped = sorted(s for s, t in ends.items() if t < full_index[-1] - pd.Timedelta(days=10))
        years = (full_index[-1] - start).days / 365.25
        survivorship = {"candidates": len(symbols) + len(no_data),
                        "delisted_or_stopped": sorted(set(delisted) | set(stopped)),
                        "listed_after_start": sorted(s for s in symbols if frames[s].index[0] > start),
                        # additive (B3.2.1): candidates no listing carried in the window (not in ``candidates``)
                        "unresolved_candidates": sorted(self._unresolved)}
        if ucfg.type != "static" and not survivorship["delisted_or_stopped"] and years >= 3:
            warnings.append(msg("warning", "universe_survivorship",
                                f"All {len(symbols)} candidates trade until the end of the period. If the candidate "
                                "list was built from instruments listed today, results carry survivorship bias: "
                                "include instruments that were delisted during the period (e.g. registered from B3 "
                                "COTAHIST)."))
        members_per_date = [len(s["members"]) + len(s["short_members"]) for s in in_period]
        info = {"config": ucfg.model_dump(), "selections": res.selections,
                "selection_dates_in_period": len(in_period),
                "average_members": float(np.mean(members_per_date)) if members_per_date else 0.0,
                "ever_members": sorted({m for s in res.selections for m in s["members"] + s["short_members"]}),
                "survivorship": survivorship,
                "price_basis_of_criteria": {"price": "traded price (provider split adjustment undone), local currency",
                                            "adv": "traded price x volume, base currency",
                                            "volatility / momentum":
                                                f"backtest price basis ({cfg.price_adjustment.value})"}}
        if self._unresolved:      # left out: no listing carried them in the window (historical resolution)
            info["unresolved_candidates"] = dict(sorted(self._unresolved.items()))
        if self._classification is not None:
            info["classification"] = self._classification
        if self._attributes_pit_info is not None:     # rules_v10: how the attributes the criteria read were classified
            info["attributes_pit"] = self._attributes_pit_info
        return res.side, info

    def _risk_report(self, cfg: BacktestConfig, eng, md: MarketData, index: pd.DatetimeIndex, rf: pd.Series,
                     frames: dict, warnings: list[dict], adjusted: dict, symbols: list[str]) -> dict:
        risk_cfg = cfg.risk or RiskConfig()
        factor_returns, info = pd.DataFrame(index=index), {}
        for code in (c.upper() for c in risk_cfg.factors):
            level, info[code] = self._reference(code, cfg, index, frames, warnings, "factor")
            self._factor_info[code] = info[code]
            # returns between consecutive observations of the factor; days without one are left
            # out of the regression (NaN), never counted as zero
            factor_returns[code] = level.pct_change().reindex(index)
            last = level.index[-1]
            if last < index[-1] - pd.Timedelta(days=7):
                warnings.append(msg("warning", "factor_coverage",
                                    f"Factor {code} ends on {last.date()}; the factor regression uses data up to "
                                    "then only."))
        return build_risk_report(risk_cfg, eng.asset_pnl, eng.timeseries, cfg.initial_capital,
                                 md.close.loc[:index[-1]], eng.weights, self._ppy, rf,
                                 factor_returns, info,
                                 # correlation matrix: the assets' own bars (backtest price basis and currency),
                                 # not md.close, which is forward-filled over days an asset did not trade
                                 {s: adjusted[s]["close"] for s in symbols})

    def _build_continuous(self, a: ContinuousAsset, cfg: BacktestConfig, load_start: date,
                          warnings: list[dict]) -> pd.DataFrame:
        """Contracts of the chain -> ContinuousFutureBuilder; returns the SIGNAL bars (adjusted)."""
        spec = a.spec
        rows = [(c, t) for c, t in self.data.future_chain(spec.underlying, spec.venue)
                if t.last_trade_date >= load_start and t.contract_month <= cfg.end_date + timedelta(days=400)]
        if not rows:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: no {spec.underlying} contract on {spec.venue} covers "
                                       f"{load_start}..{cfg.end_date}; register contracts and import their CSVs.")
        mults = {float(t.multiplier) for _, t in rows}
        ccys = {c.currency for c, _ in rows}
        if len(mults) != 1 or len(ccys) != 1:
            raise ValidationError(f"{a.symbol}: contracts differ in multiplier {sorted(mults)} or currency "
                                  f"{sorted(ccys)}; a continuous series needs one contract specification.")
        chain, missing, excluded = [], [], {}
        for c, t in rows:
            try:
                b = self.data.get_bars(c, cfg.frequency, load_start, cfg.end_date + timedelta(days=400))
            except DataUnavailableError:
                b = empty_bars()
            b = self._finite_bars(c.symbol, b)
            self._warn_nonfinite_bars(c.symbol, warnings)
            if b.empty and t.last_trade_date <= cfg.end_date:
                missing.append(t.contract_code)
            if len(b):              # contract checks (block 12): bars after the last trade date are excluded
                q = build_quality_report(b, cfg.frequency, self.data.listing_calendar(c)[0], profile="future",
                                         future_terms={"last_trade_date": t.last_trade_date,
                                                       "multiplier": t.multiplier})
                for w in q.alerts:
                    warnings.append(msg("warning", "data_quality", f"{a.symbol} [{t.contract_code}]: {w}"))
                if q.bars_after_last_trade:
                    b = b[b.index.date <= t.last_trade_date]
                    excluded[t.contract_code] = q.bars_after_last_trade
                    warnings.append(msg("warning", "futures_after_last_trade",
                                        f"{a.symbol}: {q.bars_after_last_trade} bar(s) of {t.contract_code} after its "
                                        f"last trade date {t.last_trade_date} were EXCLUDED from the continuous "
                                        "series (a contract does not trade after it)."))
            chain.append(ChainContract(t.contract_code, t.last_trade_date, t.first_notice_date, b))
        if missing:
            warnings.append(msg("warning", "futures_chain_gap",
                                f"{a.symbol}: no bars for {', '.join(missing)}; the roll skips them to the next "
                                "contract with data."))
        try:
            res = build_continuous(chain, spec, until=cfg.end_date)
        except ContinuousBuildError as exc:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: continuous {a.symbol}: {exc}") from exc
        first = rows[0][0]
        a.currency, a.timezone = first.currency, first.timezone
        a.calendar, a.quote_unit = first.calendar, first.quote_unit
        a.multiplier, a.multiplier_unit, a.result = mults.pop(), rows[0][1].multiplier_unit, res
        res.method["bars_after_last_trade_excluded"] = excluded
        self.data.record_continuous(a.symbol, spec.model_dump(), res, load_start, cfg.end_date)
        warnings.append(msg("info", "continuous_future",
                            f"{a.symbol}: {spec.roll_rule} roll ({spec.roll_days} sessions, {spec.roll_reference}), "
                            f"{spec.price_adjustment} prices for signals; {len(res.rolls)} roll(s) over "
                            f"{len(chain)} contract(s); execution and P&L on the contract held."))
        bars = res.signal_bars[BAR_COLUMNS].copy()
        bars.attrs["source"] = {"provider": "continuous", "role": "built from contracts",
                                "contracts": [c.code for c in chain if len(c.bars)]}
        return bars

    def _build_continuous_v12(self, a: ContinuousAsset, cfg: BacktestConfig, load_start: date,
                              warnings: list[dict]) -> pd.DataFrame:
        """rules_v12 (``roll_deadline`` = exchange_calendar_v1): ``_build_continuous`` (AST-pinned in test_rules_v10_identity, NOT
        edited: the rules_v0..v11 builder) with the roll deadline taken from the exchange calendar of the contract listings
        (``data.continuous.calendar_deadline``, the run's closures overlay, the pinned library) instead of their stored sessions; a
        roll beyond the stored bars of the held contract waits (warning ``continuous_roll_pending``). Same reads as the v11 builder:
        nothing new enters the dataset."""
        spec = a.spec
        rows = [(c, t) for c, t in self.data.future_chain(spec.underlying, spec.venue)
                if t.last_trade_date >= load_start and t.contract_month <= cfg.end_date + timedelta(days=400)]
        if not rows:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: no {spec.underlying} contract on {spec.venue} covers "
                                       f"{load_start}..{cfg.end_date}; register contracts and import their CSVs.")
        mults = {float(t.multiplier) for _, t in rows}
        ccys = {c.currency for c, _ in rows}
        if len(mults) != 1 or len(ccys) != 1:
            raise ValidationError(f"{a.symbol}: contracts differ in multiplier {sorted(mults)} or currency "
                                  f"{sorted(ccys)}; a continuous series needs one contract specification.")
        chain, missing, excluded = [], [], {}
        for c, t in rows:
            try:
                b = self.data.get_bars(c, cfg.frequency, load_start, cfg.end_date + timedelta(days=400))
            except DataUnavailableError:
                b = empty_bars()
            b = self._finite_bars(c.symbol, b)
            self._warn_nonfinite_bars(c.symbol, warnings)
            if b.empty and t.last_trade_date <= cfg.end_date:
                missing.append(t.contract_code)
            if len(b):              # contract checks (block 12): bars after the last trade date are excluded
                q = build_quality_report(b, cfg.frequency, self.data.listing_calendar(c)[0], profile="future",
                                         future_terms={"last_trade_date": t.last_trade_date,
                                                       "multiplier": t.multiplier})
                for w in q.alerts:
                    warnings.append(msg("warning", "data_quality", f"{a.symbol} [{t.contract_code}]: {w}"))
                if q.bars_after_last_trade:
                    b = b[b.index.date <= t.last_trade_date]
                    excluded[t.contract_code] = q.bars_after_last_trade
                    warnings.append(msg("warning", "futures_after_last_trade",
                                        f"{a.symbol}: {q.bars_after_last_trade} bar(s) of {t.contract_code} after its "
                                        f"last trade date {t.last_trade_date} were EXCLUDED from the continuous "
                                        "series (a contract does not trade after it)."))
            chain.append(ChainContract(t.contract_code, t.last_trade_date, t.first_notice_date, b))
        if missing:
            warnings.append(msg("warning", "futures_chain_gap",
                                f"{a.symbol}: no bars for {', '.join(missing)}; the roll skips them to the next "
                                "contract with data."))
        cal = self.data.listing_calendar(rows[0][0])[0]
        try:
            res = build_continuous(chain, spec, until=cfg.end_date, deadline=calendar_deadline(cal, self._closures()))
        except ContinuousBuildError as exc:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: continuous {a.symbol}: {exc}") from exc
        first = rows[0][0]
        a.currency, a.timezone = first.currency, first.timezone
        a.calendar, a.quote_unit = first.calendar, first.quote_unit
        a.multiplier, a.multiplier_unit, a.result = mults.pop(), rows[0][1].multiplier_unit, res
        res.method["bars_after_last_trade_excluded"] = excluded
        self.data.record_continuous(a.symbol, spec.model_dump(), res, load_start, cfg.end_date)
        warnings.append(msg("info", "continuous_future",
                            f"{a.symbol}: {spec.roll_rule} roll ({spec.roll_days} sessions, {spec.roll_reference}), "
                            f"{spec.price_adjustment} prices for signals; {len(res.rolls)} roll(s) over "
                            f"{len(chain)} contract(s); execution and P&L on the contract held."))
        pend = res.method.get("roll_pending")
        if pend:
            warnings.append(msg("warning", "continuous_roll_pending",
                                f"{a.symbol}: the roll {pend['contract']} -> {pend['next']} is due at the close of "
                                f"{pend['roll_date']} (exchange calendar), after the last stored bar of {pend['contract']} "
                                f"({pend['last_stored_bar']}), the last stored bar of the whole chain (the data edge): no roll "
                                f"yet - the series stays on {pend['contract']} up to its data and, on any later bar of the run, "
                                "the position stays marked at that last price (no margin); a run with more data rolls on that "
                                "date (the bars before it do not change)."))
        bars = res.signal_bars[BAR_COLUMNS].copy()
        bars.attrs["source"] = {"provider": "continuous", "role": "built from contracts",
                                "contracts": [c.code for c in chain if len(c.bars)]}
        return bars

    def resolve_assets(self, cfg: BacktestConfig, warnings: list[dict], cross_section: bool | None = None) -> list:
        """Listings of ``cfg.assets`` for the window [start_date, end_date] (``_asset``: historical resolution).
        In a UNIVERSE, a candidate no listing carried in the window is not an instrument of the period: it is
        left out with an explicit warning (and listed in the universe record) - never replaced by a listing of
        another time. An ambiguous candidate, or any unresolved asset of a fixed asset list, is an error.
        cross_section (default: the config has a universe) - the assets are candidates of a cross-section."""
        cross_section = cfg.universe is not None if cross_section is None else cross_section
        conts = cfg.continuous_futures or {}
        out, self._unresolved, self._resolutions = [], {}, {}
        for s in cfg.assets:
            if s in conts:
                out.append(ContinuousAsset(s.upper(), conts[s]))
                continue
            try:
                out.append(self._asset(s, cfg.start_date, cfg.end_date))
            except DataUnavailableError as exc:
                if not cross_section:
                    raise
                self._unresolved[s.strip().upper()] = str(exc)
        if self._unresolved:
            names = sorted(self._unresolved)
            warnings.append(msg("warning", "universe_candidate_unresolved",
                                f"{len(names)} universe candidate(s) were carried by no listing in "
                                f"[{cfg.start_date}, {cfg.end_date}] (DATA NOT AVAILABLE) and are left out: "
                                f"{', '.join(names[:20])}{'...' if len(names) > 20 else ''}. "
                                f"{self._unresolved[names[0]]}"))
            if not out:
                raise DataUnavailableError(f"DATA NOT AVAILABLE: no universe candidate was carried by a listing in "
                                           f"[{cfg.start_date}, {cfg.end_date}].")
        unbounded = sorted(k for k, v in self._resolutions.items() if v.get("status") == "UNBOUNDED")
        if unbounded:
            # info, not warning: UNBOUNDED alone (no competing carrier) is the normal state of any listing without
            # listed_at; the per-asset status is recorded in data_snapshot.assets[i].resolution
            warnings.append(msg("info", "symbol_resolution_unbounded",
                                f"{len(unbounded)} symbol(s) matched a listing only through a validity of UNKNOWN "
                                "start (no valid_from / listed_at) or a source alias without validity - not "
                                f"point-in-time evidence that the listing carried it in [{cfg.start_date}, "
                                f"{cfg.end_date}]: "
                                f"{', '.join(unbounded[:20])}{'...' if len(unbounded) > 20 else ''}. Record listed_at "
                                "or the ticker history to make the resolution point in time."))
        return out

    def load_assets(self, cfg: BacktestConfig, assets: list, load_start: date, persist: bool,
                    warnings: list[dict], availability_rule: str | None = None,
                    execution_rules: str | None = None) -> Loaded:
        """Bars of every asset from ``load_start``: provider bars, price-basis adjustment, FX
        conversion, quality checks and their warnings; the union index of all sessions.
        ``availability_rule``: the run's rule (``resolve_availability_rule`` when None); ``execution_rules``: the
        run's versioned execution rules (``resolve_execution_rules`` when None) - under late entry
        ``renormalize_v1`` an asset served from a later date is loaded from it and an asset without any bar in the
        period is left out with the warning ``asset_no_data_in_period`` (``_asset_bars``)."""
        self._rule = self.resolve_availability_rule(availability_rule)
        self._xr = self.resolve_execution_rules(execution_rules)
        self._coverage, self._excluded, self._backfill, self._bf_cache, self._bf_deferred = {}, {}, {}, {}, {}
        # B4.1.0b: the backfill verdicts the download phase read (before its downloads, as this load would have): read once
        self._bf_cache = self.__dict__.pop("_bf_first", None) or {}
        self._fx_codes, self._fallback_warned = set(), set()
        self._series_rows, self._port = {}, None      # nothing of a previous run leaks into this one's table
        self._ledgers, self._kdiv, self._kstats, self._foreign = {}, {}, {}, {}
        self._acct, self._foreign_raw, self._red_pay = {}, {}, {}
        self._br, self._br_bars, self._br_plan = {}, {}, {}
        self._br_gross, self._br_signal, self._br_asof = {}, {}, None
        self._nonfinite_bars = {}
        self._splices: dict[str, dict] = {}            # B4.2b: symbol -> history splice record of this run
        self._raw_listings: list[str] = []
        self._watch_series(cfg, load_start)
        frames: dict[str, pd.DataFrame] = {}
        adjusted: dict[str, pd.DataFrame] = {}
        local: dict[str, pd.DataFrame] = {}
        open_fx: dict[str, pd.Series] = {}
        fx_info: dict[str, dict] = {}
        snapshot_assets = []
        no_data: list[str] = []
        grave_by: dict[str, list[dict]] = {}
        for a in assets:
            if isinstance(a, ContinuousAsset):
                # rules_v12: the roll deadline from the exchange calendar (a new builder; the pinned v0..v11 one is untouched)
                bars = (self._build_continuous_v12(a, cfg, load_start, warnings) if xr.roll_deadline(self._xr)
                        else self._build_continuous(a, cfg, load_start, warnings))
            else:
                splice = (cfg.history_splices or {}).get(a.symbol)      # B4.2b: own bars from the declared cut
                bars = self._asset_bars(a, cfg, self._own_start(cfg, a, load_start))
                for e in self._warn_nonfinite_bars(a.symbol, warnings):
                    if cfg.start_date.isoformat() <= e["date"] <= cfg.end_date.isoformat():
                        grave_by.setdefault(a.symbol, []).append(e)
                if splice is not None:
                    bars = self._apply_splice(a, cfg, bars, load_start, frames, warnings, grave_by)
                if bars is None:                  # renormalize_v1: no bar at all in the window
                    if cfg.universe is not None:
                        self._excluded.pop(a.symbol, None)
                        no_data.append(a.symbol)
                    continue
            if cfg.execution == ExecutionTiming.NEXT_OPEN and bars["open"].isna().all():
                raise ValidationError(f"{a.symbol} publishes no open price (a close-only assessment, e.g. a commodity "
                                      "spot price): use execution 'next_close'.")
            co = bars.attrs.get("close_only")
            if co:           # rules_v6, European calendars (audit rt9 M3 / M4)
                lo_d, hi_d = cfg.start_date.isoformat(), cfg.end_date.isoformat()
                in_per = [d for d in co["dates"] if lo_d <= d <= hi_d]
                warnings.append(msg("warning", "close_only_history", close_only_warning(a.symbol, co, len(in_per), cfg)))
                if in_per and cfg.execution == ExecutionTiming.NEXT_OPEN and cfg.universe is None:
                    grave_by.setdefault(a.symbol, []).append({
                        "type": "close_only_history", "date": in_per[0],
                        "detail": f"{len(in_per)} close-only bar(s) {in_per[0]}..{in_per[-1]} in the period: next_open needs a real "
                                  "open (use execution next_close, a later period, or data_quality_override)"})
            if bars.attrs.get("price_scale"):
                warnings.append(msg("info", "price_scale",
                                    f"{a.symbol}: prices are quoted in a sub-unit and were multiplied by "
                                    f"{bars.attrs['price_scale']:g} to {a.currency} (listing price_scale)."))
            complemented = bars.attrs.get("complemented") or []
            for c in complemented:
                warnings.append(msg("warning", "complemented",
                                    f"{a.symbol}: {c['filled']} session(s) missing at the primary source were filled "
                                    f"from {c['provider']} ({c['transformation']}); no dividends on those days. "
                                    f"Dates: {', '.join(c['dates'][:5])}{'...' if len(c['dates']) > 5 else ''}"))
            for chk in bars.attrs.get("crosscheck") or []:
                if chk["discrepancies"]:
                    worst = "; ".join(f"{w['date']}: {w['primary_close']:.4g} vs {w['secondary_close']:.4g}"
                                      for w in chk["worst"][:3])
                    warnings.append(msg("warning", "source_discrepancy",
                                        f"{a.symbol}: {chk['discrepancies']} of {chk['overlap']} session(s) differ by "
                                        f"more than {chk['tolerance']:.1%} between {a.provider.code} (used) and "
                                        f"{chk['provider']} ({worst})."))
            bf = self._backfill.get(a.symbol)
            if bf is not None:
                warnings.append(backfill_warning(a.symbol, bf))
                od = (bf.get("boundary_return") or {}).get("open_diff")
                if (bf.get("spliced") and cfg.execution == ExecutionTiming.NEXT_OPEN and od is not None
                        and abs(od) > DISCREPANCY_TOL):
                    # rt6 L5: the boundary OPEN (an execution price under next_open) differs between the sources
                    warnings.append(msg("warning", "source_backfill_boundary_open",
                                        f"{a.symbol}: the primary's open on the boundary {bf['boundary']} differs by "
                                        f"{od:+.2%} from the backfill source's open; a next_open fill on that day "
                                        "uses the primary's open."))
            in_period = bars[bars.index >= pd.Timestamp(cfg.start_date, tz="UTC")]
            if in_period.empty:
                if cfg.universe is not None:     # a candidate that no longer (or not yet) trades
                    no_data.append(a.symbol)
                    continue
                if self._late_rule() == le.CASH_V0:
                    raise ValidationError(f"{a.symbol} has no data inside the backtest period.")
                self._excluded[a.symbol] = (f"{a.symbol}: no bar inside [{cfg.start_date}, {cfg.end_date}] (bars "
                                            f"{bars.index[0].date()}..{bars.index[-1].date()})")
                continue
            frames[a.symbol] = bars
            q = self.data.quality(a, cfg.frequency, cfg.start_date, cfg.end_date, bars=self._own_part(a.symbol, in_period),
                                  persist=persist and not isinstance(a, ContinuousAsset),
                                  profile="continuous_future" if isinstance(a, ContinuousAsset) else None,
                                  closure_calendars=self._closures())
            for w in q.alerts:
                warnings.append(msg("warning", "data_quality", f"{a.symbol}: {w}"))
            for w in q.warnings:
                warnings.append(msg("info", "data_quality", f"{a.symbol}: {w}"))
            if not isinstance(a, ContinuousAsset):
                grave = grave_data_errors(bars, quality_profile(getattr(a, "instrument_type", None), a.asset_class),
                                          cfg.start_date, cfg.end_date)
                if grave:
                    grave_by.setdefault(a.symbol, []).extend(grave)
                # B3.6.3: the listing's corporate-actions ledger, for WARNINGS only (unsupported events, I2 / I3
                # divergences); the engine's numbers come from the bars as before. A replay of a snapshot older than
                # format 7 answers None (not read by the original run): no ledger warning
                read_ledger = getattr(self.data, "corporate_actions", None)
                if callable(read_ledger):
                    led = read_ledger(a)
                    self._ledgers[a.symbol] = led
                    # B3.6.6 phase 1: a Brazilian listing's reconciliation rows (Yahoo .SA x COTAHIST markers), for
                    # the WARNINGS only (values cited, never applied); a replay of a snapshot older than format 9
                    # answers None (not read by the original run: the warnings are exactly as before)
                    read_recon = getattr(self.data, "event_reconciliation", None)
                    recon = (read_recon(a) if callable(read_recon) and led is not None and len(led)
                             and (getattr(a, "exchange", None) or "").upper() == "BVMF" else None)
                    lw = ledger_run_warnings(a.symbol, led, bars, currency=a.currency,
                                             backfill=self._backfill.get(a.symbol),
                                             start=cfg.start_date, end=cfg.end_date, reconciliation=recon)
                    if (xr.br_event_values(self._xr)
                            and self._br_values(a, bars, led, recon, cfg, warnings) is not None):
                        # rules_v8: the values ARE applied - the "nothing was adjusted" warning would be false;
                        # what was not applied is listed by br_event_not_applied
                        lw = [w for w in lw if w["code"] != "br_unadjusted_event_in_window"]
                    warnings.extend(lw)
            if (a.metadata_ or {}).get("price_basis") == "model" and (a.metadata_ or {}).get("model", {}).get(
                    "synthetic"):
                warnings.extend(self._synthetic_fixed_income(a, cfg, bars))
            elif (a.metadata_ or {}).get("price_basis") == "model":
                m = (a.metadata_ or {}).get("model", {})
                warnings.append(msg("warning", "model_prices",
                                    f"{a.symbol}: prices are MODEL values (cash flows on {m.get('curve')} + fixed "
                                    f"Z-spread {m.get('z_spread_bps', float('nan')):.1f} bp), not market quotes: "
                                    "no liquidity or credit-spread changes are captured."))
            if a.provider is not None and a.provider.code == "cvm_funds":
                # v2.0: a fund quota is not a raw exchange price - it has no splits or dividends to adjust; what it
                # leaves out is said instead (data.providers.cvm_funds, module notes)
                warnings.append(msg("warning", "fund_quota",
                                    f"{a.symbol}: fund quota published by the CVM - net of the fund's own fees and BEFORE "
                                    "the investor's taxes (come-cotas, income tax on redemption). Cash paid out to "
                                    "investors (amortization, distributed income) is not in the series, and the fund's "
                                    "subscription / redemption terms are not modelled: orders trade at the next quota."))
            elif (a.metadata_ or {}).get("price_basis") == "raw_unadjusted" and a.symbol not in self._br_bars:
                self._raw_listings.append(a.symbol)       # B4.1.4 audit M3: a split fires a price exit (rule_tree_warnings)
                warnings.append(msg("warning", "raw_prices",
                                    f"{a.symbol}: source prices are RAW (not adjusted for splits, bonus shares or "
                                    f"dividends; provider {a.provider.code if a.provider else '?'}). Returns across "
                                    "corporate events are wrong, and dividends are not included."))
            adj_input = bars
            if a.symbol in self._br_bars:                  # rules_v8: raw COTAHIST + the reconciled event values
                adj_input = self._br_bars[a.symbol]
            elif (xr.ledger_accounting(self._xr) and cfg.frequency == Frequency.D1
                    and not isinstance(a, ContinuousAsset)):
                adj_input = self._with_foreign_cash(a, bars, cfg, load_start, warnings)
            adj = apply_price_adjustment(adj_input, cfg.price_adjustment)
            local[a.symbol] = adj.bars
            utc_days = self._utc_day_bars(a, cfg) if self._rule == BY_DATE_V0 else False
            adjusted[a.symbol], ofx = self._to_base(a.symbol, a.currency, adj.bars, cfg, load_start, frames,
                                                    warnings, fx_info, utc_days, listing=a, rule=self._rule)
            if a.symbol in self._br_gross and cfg.price_adjustment == PriceAdjustment.TOTAL_RETURN:
                # rules_v8 (audit M4): price signals see the GROSS total return (as Yahoo .SA bars do); the accounting
                # keeps the net one. Same base-currency conversion as the accounting bars (ratio base / local)
                gadj = apply_price_adjustment(self._br_gross[a.symbol], cfg.price_adjustment).bars
                fxr = (adjusted[a.symbol]["close"] / adj.bars["close"].reindex(adjusted[a.symbol].index))
                sig = adjusted[a.symbol].copy()
                for col in ("open", "high", "low", "close", "adj_close"):
                    if col in sig and col in gadj:
                        sig[col] = gadj[col].reindex(sig.index) * fxr
                self._br_signal[a.symbol] = sig
            if ofx is not None:
                open_fx[a.symbol] = ofx
            if isinstance(a, ContinuousAsset):     # execution prices: the contract actually held, base currency
                exec_b, exec_ofx = self._to_base(a.symbol, a.currency, a.result.active_bars, cfg, load_start, frames,
                                                 warnings, fx_info, utc_days, listing=a, rule=self._rule)
                conv = (exec_b["close"] / a.result.active_bars["close"]).reindex(exec_b.index)
                a.exec_close = exec_b["close"]
                a.exec_open = (a.result.active_bars["open"] * exec_ofx if exec_ofx is not None else exec_b["open"])
                a.fx_close = conv                              # portfolio ccy per contract ccy (1 if the same)
                a.fx_open = exec_ofx.reindex(conv.index) if exec_ofx is not None else conv
                a.roll_price = pd.Series({pd.Timestamp(r["date"], tz="UTC"): r["to_close"] for r in a.result.rolls},
                                         dtype="float64") * conv.reindex(
                    [pd.Timestamp(r["date"], tz="UTC") for r in a.result.rolls]).to_numpy()
            for w in adj.warnings:
                warnings.append(msg("warning" if cfg.price_adjustment == PriceAdjustment.SPLIT_ONLY else "info",
                                    "price_basis", f"{a.symbol}: {w}"))
            if a.symbol in self._br_bars:                  # rules_v8: the decomposition / counts of the bars used
                canon = self._br_bars[a.symbol]
                in_period = canon[canon.index >= pd.Timestamp(cfg.start_date, tz="UTC")]
            n_div = int((in_period["dividends"] > 0).sum())
            years = (in_period.index[-1] - in_period.index[0]).days / 365.25
            if (n_div == 0 and years >= 2 and cfg.price_adjustment == PriceAdjustment.TOTAL_RETURN
                    and a.asset_class in ("equity", "etf")):
                if a.asset_class == "equity":
                    warnings.append(msg("warning", "no_dividends",
                                        f"{a.symbol}: the provider reports no dividends in {years:.1f} years. If the "
                                        "stock pays dividends, the total return is understated; consider importing "
                                        "a CSV with a Dividends column."))
                else:
                    warnings.append(msg("info", "no_dividends",
                                        f"{a.symbol}: no distributions recorded in {years:.1f} years. Correct for "
                                        "accumulating ETFs; for a distributing ETF the total return is understated."))
            tr_close = apply_price_adjustment(in_period, PriceAdjustment.TOTAL_RETURN).bars["close"]
            snapshot_assets.append({
                "return_decomposition": _return_decomposition(in_period["close"], tr_close, a.currency,
                                                              xr.nonfinite_excluded(self._xr)),
                "symbol": a.symbol, "provider": a.provider.code if a.provider else None,
                "provider_symbol": a.provider_symbol, "currency": a.currency,
                "listing": {"listing_id": a.id, "venue": a.exchange,
                            "instrument_type": getattr(a, "instrument_type", None),
                            "price_scale": getattr(a, "price_scale", None) or 1.0,
                            "calendar": getattr(a, "calendar", None)},
                **({"resolution": self._resolutions[a.symbol]} if a.symbol in self._resolutions else {}),
                "first_bar": in_period.index[0].isoformat(), "last_bar": in_period.index[-1].isoformat(),
                "bars": len(in_period), "quality_score": q.score,
                "missing_sessions": q.missing_sessions, "dividend_events": n_div,
                "source": bars.attrs.get("source"), "complemented": complemented,
                "crosscheck": bars.attrs.get("crosscheck") or [],
                **({"close_only": {"bars": co["bars"], "runs": co["runs"][:20]}} if co else {}),
                **({"backfill": [bf]} if bf is not None else {}),
                # rules_v8: the provider whose reconciled event values were applied to the raw bars (data tier)
                **({"event_values": self._br[a.symbol]["snapshot"]} if a.symbol in self._br else {}),
                # B4.2b, additive: a synthetic instrument's label; a declared history splice (its proxy counts in the tier)
                **self._synthetic_entry(a),
                **({"history_splice": self._splices[a.symbol]} if a.symbol in self._splices else {}),
            })

        spliced = sorted(sym for sym, i in self._backfill.items() if i.get("spliced") and sym in frames)
        if spliced:
            from lmf_quant.data.backfill import SURVIVORSHIP_NOTE
            warnings.append(msg("warning", "source_backfill_survivorship",
                                f"History backfill ({len(spliced)} asset(s): {', '.join(spliced[:10])}"
                                f"{'...' if len(spliced) > 10 else ''}): {SURVIVORSHIP_NOTE}. A cross-section before "
                                "the boundary is survivorship-biased."))
        if self._excluded:
            # renormalize_v1: an asset never available in the period never enters the portfolio - left out, STATED
            names = sorted(self._excluded)
            assets = [a for a in assets if a.symbol not in self._excluded]
            if not assets and not no_data:
                raise DataUnavailableError(
                    f"DATA NOT AVAILABLE: no asset has data inside [{cfg.start_date}, {cfg.end_date}]: "
                    + "; ".join(self._excluded[n] for n in names),
                    suggestion="Choose another period, or import / ingest the missing data.")
            warnings.append(msg("warning", "asset_no_data_in_period",
                                f"{len(names)} asset(s) have NO data in the backtest period and were LEFT OUT of the "
                                f"portfolio (late-entry rule {le.RENORMALIZE_V1}: the other assets' allocation is "
                                f"renormalized; nothing was filled or estimated): {', '.join(names)}. "
                                + " | ".join(self._excluded[n] for n in names[:5])))
        if grave_by:
            self._data_quality_gate(cfg, grave_by, warnings, lambda: self._attributes_refused(cfg, assets, frames))
        # exploratory-source policy (2026-10-09, data/data_tier.py): licence + Yahoo caveats, and a STRONG warning for a
        # non-static universe with Yahoo-priced candidates (independent of the universe_survivorship rule below)
        # (run() rebuilds this block once its asset benchmarks / risk factors are known: tier and warnings share
        # the same records - data_tier.exploratory_sources)
        dynamic = cfg.universe is not None and cfg.universe.type != "static"
        self._candidate_providers = {a.symbol: (a.provider.code if getattr(a, "provider", None) else None)
                                     for a in assets}
        # the FX legs converted on the way (fx_info: data_snapshot.currency.conversions) count too (RT4 HIGH-1)
        warnings.extend(exploratory_warnings(snapshot_assets, dynamic, self._candidate_providers,
                                             membership_set=membership_set_of(cfg.universe), fx_conversions=fx_info,
                                             execution_rules=self._xr))
        # B3.5.4 (2026-10-09): unmodelled market rules of XSHG/XSHE/XHKG, onshore CNY rate for HK RMB counters
        warnings.extend(venue_realism_warnings(snapshot_assets, cfg.currency))
        # B3.5.4 (audit 2026-10-11): China portal adjustment / sanity warnings (listing metadata + run bars)
        warnings.extend(cn_run_warnings(assets, frames, cfg.start_date, cfg.end_date))
        # B3.5.6 (audit rt7 H2): Taiwanese returns beyond the daily limit (a split re-based without an event)
        warnings.extend(tw_run_warnings(assets, frames, cfg.start_date, cfg.end_date))
        # audit rt8 H1(c): an unexplained one-day jump (another instrument's history under this code), any market
        warnings.extend(series_discontinuity_warnings(assets, {**frames, **self._br_bars}))
        if no_data:
            assets = [a for a in assets if a.symbol not in no_data]
            warnings.append(msg("info", "universe_no_data",
                                f"{len(no_data)} candidate(s) have no bars in the backtest period and can never be "
                                f"selected: {', '.join(no_data[:20])}{'...' if len(no_data) > 20 else ''}"))
            if not assets:
                raise ValidationError("No candidate of the universe has data inside the backtest period.")
        # annualization from the listings' trading calendars (252 exchange sessions, 365 with 24/7 listings)
        # the listing's own calendar (set from the venue table at creation, frozen in snapshots) is authoritative, so a
        # replay never depends on today's venue table; only a listing without one is looked up (resolve_calendar)
        resolved = [self.data.listing_calendar(a) for a in assets]   # a replay: the calendar it recorded
        calendars = [c for c, _ in resolved]
        self._calendars = calendars          # B4.1.3a: the rule tree's mixed-calendar warning (rule_tree_warnings)
        self._ppy, self._ppy_basis = annualization_factor(cfg.frequency, calendars)
        # a period past the last session a calendar knows (library bound_max): stated, never extrapolated
        warnings.extend(calendar_bound_warnings([(a.symbol, c) for a, c in zip(assets, calendars, strict=True)],
                                                cfg.end_date))
        # rules_v9 (C9): a period past the horizon of the version's calendar pin is stated (nothing for rules_v0..v8)
        warnings.extend(xr.calendar_pin_warnings(self._xr, cfg.end_date))
        # B3.5.7 (D-IN3): a period starting before the day a calendar is trusted (XBOM, 2014-10-03): stated, nothing removed
        # audit rt8 L5: judged from the LOAD start (warm-up included) and for the benchmarks that are listings too
        conf = [(a.symbol, c) for a, c in zip(assets, calendars, strict=True)]
        bench_no_cal = []
        for ref in [cfg.benchmark, *(cfg.extra_benchmarks or [])]:
            if ref and self.data.find_series(ref.upper()) is None:
                b_asset = self._asset(ref.upper(), cfg.start_date, cfg.end_date)
                b_cal, b_why = self.data.listing_calendar(b_asset)
                conf.append((f"benchmark:{b_asset.symbol}", b_cal))
                if b_cal is None:
                    bench_no_cal.append(f"benchmark:{b_asset.symbol} ({b_why})")
        warnings.extend(calendar_confidence_warnings(conf, load_start))
        # D3: a listing without a supported trading calendar is never given one (no UTC, no default sessions; the
        # index is the bars' own dates). The only assumption left - the exchange-session annualization factor -
        # is stated, never silent.
        no_cal = [f"{a.symbol} ({why})" for a, (c, why) in zip(assets, resolved, strict=True) if c is None] + bench_no_cal
        if no_cal:
            warnings.append(msg("warning", "calendar_unavailable",
                                f"No supported trading calendar for {len(no_cal)} listing(s): {', '.join(no_cal[:10])}"
                                f"{'...' if len(no_cal) > 10 else ''}. No session schedule is generated for them; "
                                f"annualization assumes exchange sessions ({self._ppy:g} {cfg.frequency.value} "
                                "bars/year) for them."))
        if CONTINUOUS in calendars and any(c != CONTINUOUS for c in calendars):
            warnings.append(msg("info", "mixed_calendars",
                                "The portfolio mixes 24/7 listings with exchange-calendar listings: the index has a "
                                "bar every calendar day, exchange-listed prices are carried over their non-sessions "
                                f"(no trading on those days), and metrics annualize with {self._ppy:g} bars/year."))
        # union index, prices forward-filled only for signal computation / valuation
        full_index = adjusted[assets[0].symbol].index
        for a in assets[1:]:
            full_index = full_index.union(adjusted[a.symbol].index)
        return Loaded(frames, adjusted, local, open_fx, fx_info, snapshot_assets, no_data, assets, full_index)

    def prepare(self, cfg: BacktestConfig, persist: bool, warnings: list[dict],
                availability_rule: str | None = None, execution_rules: str | None = None) -> Prepared:
        """Data -> signals -> portfolio targets on the full index (warm-up included). Shared by the
        backtest and by paper trading, so both trade the same targets.

        ``availability_rule`` (execution parameter, ``resolve_availability_rule``): instant_v1 converts every listing
        by instant, hands strategies / allocators / universes a point-in-time series port aligned to each bar's
        DECISION instant and gives max_sharpe the risk-free known at that instant; by_date_v0 is the legacy behaviour
        (the port aligns by date). ``execution_rules`` (``resolve_execution_rules``): late entry and whole-share
        rounding (``backtest.execution_rules``)."""
        rule = self.resolve_availability_rule(availability_rule)
        xrules = self.resolve_execution_rules(execution_rules)
        strategy = build_strategy(cfg.strategy, cfg.parameters)
        assets = self.resolve_assets(cfg, warnings)
        allocator = build_allocator(cfg.portfolio) if cfg.portfolio else None
        warmup = self.warmup_bars(cfg, strategy)
        load_start = cfg.start_date - timedelta(days=self._warmup_days(warmup, cfg.frequency))

        self._download_first(cfg, assets, load_start, xrules)
        try:
            ld = self.load_assets(cfg, assets, load_start, persist, warnings, rule, xrules)
        finally:
            forget = getattr(self._service(), "forget_download_failures", None)
            if callable(forget):
                forget()
        frames, adjusted, local, open_fx, fx_info = ld.frames, ld.adjusted, ld.local, ld.open_fx, ld.fx_info
        snapshot_assets, no_data, assets, full_index = ld.snapshot_assets, ld.no_data, ld.assets, ld.full_index
        decided: list = []

        def decision_instants() -> pd.DatetimeIndex:      # computed once, only when something needs it
            if not decided:
                decided.append(self._decision_instants(assets, adjusted, full_index, cfg, warnings)
                               if rule == INSTANT_V1 else full_index)
            return decided[0]

        rec = self._recorded_table() if rule == INSTANT_V1 else None
        self._port = PitSeriesPort(
            self.data, full_index, decision_instants, rule, start=load_start - timedelta(days=PORT_HISTORY_DAYS),
            publications={c: publication_from_record(r) for c, r in (rec or {}).get("series", {}).items()})
        alloc_rf, rf_warnings = None, []
        if allocator is not None and cfg.portfolio.needs_risk_free:
            # same source as the engine's rf, on the full index (warm-up included); its coverage
            # warnings are the engine call's, so they are collected separately and de-duplicated
            rf_warnings: list[dict] = []
            if rule == INSTANT_V1:     # the rate published by each bar's decision instant (accrual unchanged)
                alloc_rf, rf_warnings = self._alloc_rf_pit(cfg, full_index, decision_instants(), warnings)
            else:
                alloc_rf = self._risk_free(cfg, full_index, rf_warnings)[0]
        fund_view = (self._fundamentals_view(assets, frames, full_index, cfg)
                     if getattr(strategy, "uses_fundamentals", False) else None)
        md = MarketData({s: self._br_signal.get(s, b).reindex(full_index).ffill() for s, b in adjusted.items()},
                        self._ppy, alloc_rf, fund_view, series_source=self._port)
        if isinstance(strategy, RawPanelStrategy):
            # B4.1.1 (D3, review H8): the same MarketData plus the raw panels of the same frames, NOT forward-filled
            # (strategies.indicators.raw_strategy); every other strategy keeps the MarketData above, untouched
            md = RawMarketData.attach(md, {s: self._br_signal.get(s, b) for s, b in adjusted.items()},
                                      self._volume_not_recorded(frames, list(adjusted)))
        signals = strategy.generate_signals(md)
        optimizer_info = None
        universe_info, side = None, None
        if cfg.universe is not None:
            side, universe_info = self._universe(cfg, assets, frames, local, adjusted, full_index, no_data, warnings)
        investable, late_entry = None, None
        if self._late_rule() == le.RENORMALIZE_V1:
            investable, late_entry = self._investable(cfg, assets, adjusted, full_index, warmup, warnings,
                                                      load_start)
        if allocator is None:
            targets = (strategy.generate_positions(signals) if investable is None
                       else le.renormalized_positions(strategy, signals, investable))
        elif side is not None:   # budgets among the members; the short leg of a long/short universe is negated
            targets = allocator.budgets(md, side != 0, available=investable) * signals.clip(-1.0, 1.0) * side
        else:  # allocator decides how much, the strategy decides whether / which direction
            targets = allocator.budgets(md, available=investable) * signals.clip(-1.0, 1.0)
            if allocator.diagnostics:
                optimizer_info = optimizer_summary(allocator.diagnostics, cfg.start_date)
                warnings.extend(optimizer_info.pop("_warnings"))

        schedule = None
        if allocator is not None and cfg.portfolio.drift_band is None:
            # B4.2b: with a drift band the calendar no longer forces rebalances (engine and paper read this same schedule);
            # the band decides them (portfolio.bands)
            schedule = allocator.schedule(full_index, None if side is None else side != 0)
        warnings.extend(msg("warning", w["code"], w["message"]) for w in self._port.warnings)
        return Prepared(strategy, allocator, warmup, frames, adjusted, local, open_fx, fx_info, snapshot_assets,
                        no_data, assets, full_index, alloc_rf, rf_warnings, md, signals, targets, side, schedule,
                        universe_info, optimizer_info, self._ppy, self._ppy_basis, fund_view, rule, self._port,
                        self._xr, late_entry)

    def _volume_not_recorded(self, frames: dict, symbols: list[str]) -> dict[str, pd.DatetimeIndex]:
        """Bar labels whose volume is NOT RECORDED, per symbol (B4.1.1 raw panels): the rule ``universe_inputs`` applies to
        its ``volume_unknown`` panel, on the same bars - a backfilled span (``_backfill`` spliced: labels before the
        boundary) and the dates of a CLOSE-ONLY stretch (``attrs["close_only"]``: there a 0 is "not recorded", never "no
        trading", audit rt9 M3). Only symbols with such labels; nothing else changes."""
        out: dict[str, pd.DatetimeIndex] = {}
        for s in symbols:
            prov = self._br_gross.get(s, frames[s])
            mask = np.zeros(len(prov.index), dtype=bool)
            bfi = self._backfill.get(s) or {}
            if bfi.get("spliced"):
                mask |= np.asarray(prov.index < pd.Timestamp(bfi["boundary"], tz="UTC"))
            co = prov.attrs.get("close_only")
            if co:
                mask |= np.asarray(prov.index.strftime("%Y-%m-%d").isin(co["dates"]))
            if mask.any():
                out[s] = prov.index[mask]
        return out

    def _investable(self, cfg: BacktestConfig, assets: list, adjusted: dict, full_index: pd.DatetimeIndex,
                    warmup: int, warnings: list[dict], load_start: date) -> tuple[pd.DataFrame, dict]:
        """Late entry ``renormalize_v1`` (``backtest.late_entry``): the STRICTLY CAUSAL investable mask (an asset
        becomes investable once it has ``max(warmup, 1)`` bars of its OWN up to t, counting the own bars of the
        ``prior_pad`` window just before ``load_start`` - older than the run) and the record + stable warning
        ``late_data_start`` of the late assets (first bar, investable from, provider coverage clamp, listing date)."""
        symbols = [a.symbol for a in assets]
        own = {s: adjusted[s]["close"].dropna().index for s in symbols}
        start = pd.Timestamp(cfg.start_date, tz="UTC")
        trading = full_index[full_index >= start]
        first_trading = trading[0] if len(trading) else full_index[-1]
        pad = le.prior_pad(_DAYS_PER_BAR.get(cfg.frequency, 1))
        prior = {}
        by_symbol = {a.symbol: a for a in assets}
        for s_ in symbols:
            # only an asset whose loaded bars start after the load start can lack history; a continuous future is
            # built from its contracts (no pad read)
            if len(own[s_]) and own[s_][0] <= pd.Timestamp(load_start, tz="UTC"):
                continue
            if isinstance(by_symbol[s_], ContinuousAsset):
                continue
            prior[s_] = self._prior_bars(by_symbol[s_], cfg, load_start - timedelta(days=pad),
                                         load_start - timedelta(days=1))
        mask, late = le.investable_mask(own, full_index, warmup, first_trading, prior)
        records = le.late_records(late, own)
        parts = []
        for sym, r in records.items():
            a = by_symbol[sym]
            cov = self._coverage.get(sym)
            if cov is not None:
                r["provider_coverage"] = cov
            listed = getattr(a, "listed_at", None)
            r["listed_at"] = listed.isoformat() if listed is not None else None
            kind, kind_provider = self._listed_at_kind(a)
            r["listed_at_kind"] = kind
            first = pd.Timestamp(r["first_bar"]).date() if r["first_bar"] else None
            source = cov["provider"] if cov else self._provider_code(a)
            if listed is None:
                why = "listing date unknown (listed_at not recorded): a later listing or a source starting later"
            elif kind == "source_first_bar":
                why = (f"listed_at {listed} is only the FIRST DATA available at the source "
                       f"({kind_provider or source}), not a verified listing date: not necessarily an IPO")
            elif kind == "unknown":
                why = (f"listed_at {listed} of unknown provenance (not a verified listing date): not necessarily an "
                       "IPO")
            elif first is not None and listed < first - timedelta(days=7):
                why = (f"listed on {listed} but the SOURCE ({source}) starts on {first}: a coverage limit of the "
                       "data source, NOT an IPO")
            else:
                why = f"listed on {listed} (starts trading in the period)"
            if cov is not None:
                why += (f"; the provider {cov['provider']} serves it only from {cov['coverage_start']} (requested "
                        f"{cov['requested_start']})")
            alt = self._longer_sources(a)
            verified_late = kind == "listing" and listed is not None and first is not None and listed >= first - \
                timedelta(days=7)
            if alt:
                why += f"; other registered source(s): {alt} (the primary source is never switched automatically)"
            elif cov is not None or (listed is not None and not verified_late):
                why += ("; a source with a longer history (e.g. Yahoo) can be registered as a SECONDARY source and "
                        "requested by its alias, or the history imported as CSV (the primary is never switched "
                        "automatically)")
            r["reason"] = why
            when = r["investable_from"][:10] if r["investable_from"] else "never in the period"
            first_txt = r["first_bar"][:10] if r["first_bar"] else "-"
            parts.append(f"{sym}: first bar {first_txt}, investable from {when} ({why})")
        if parts:
            warnings.append(msg("warning", "late_data_start",
                                f"{len(parts)} asset(s) have data only from a date after the start of the backtest "
                                f"(or complete their own {max(warmup, 1)}-bar warm-up after it). Late-entry rule "
                                f"{le.RENORMALIZE_V1}: until an asset is investable its weight is 0 and the allocation "
                                "is renormalized among the investable assets; it enters at the next rebalance of the "
                                "strategy / allocator after it becomes investable. " + "; ".join(parts)))
        info = {"rule": le.RENORMALIZE_V1, "need_bars": max(int(warmup), 1), "prior_pad_days": pad,
                "prior_bars": {s_: n for s_, n in sorted(prior.items()) if n}, "late_assets": records}
        if self._excluded:
            info["excluded_assets"] = dict(sorted(self._excluded.items()))
        return mask, info

    def _prior_bars(self, a, cfg: BacktestConfig, start: date, end: date) -> int:
        """Own bars of ``a`` in [start, end] (the pad before the load start). A window the source cannot serve
        (coverage limit) or without bars has none - that IS the answer, not an error to hide."""
        if end < start:
            return 0
        try:
            bars = self._backfilled_bars(a, cfg, start, end)
            if bars is None:
                bars = self.data.get_bars(a, cfg.frequency, start, end, suspension_calendars=self._suspension(),
                                      closure_calendars=self._closures(), **self._bar_rules())
        except DataUnavailableError:
            return 0
        return int(bars["close"].notna().sum())

    @staticmethod
    def _listed_at_kind(a) -> tuple[str, str | None]:
        """What the listing's ``listed_at`` IS (data contract ``metadata_["listed_at_source"]``, data agent
        2026-10-15): ``listing`` - a real listing date (``{"kind": "user"}``, or an official list: SSE
        ``metadata_["sse_reference"]``; TWSE ``official_list``); ``source_first_bar`` - only the first data available at a source
        (``source_first_bar`` / ``source_first_bar_legacy``: Yahoo firstTradeDate, first Coinbase candle), with its
        provider; ``unknown`` - no provenance recorded."""
        meta = getattr(a, "metadata_", None) or {}
        src = meta.get("listed_at_source") or {}
        k = src.get("kind") if isinstance(src, dict) else None
        if k in ("user", "official_list", "evidenced_listing") or (k is None and "sse_reference" in meta):   # TWSE; evidenced (rt8)
            return "listing", None
        if isinstance(k, str) and k.startswith("source_first_bar"):
            return "source_first_bar", src.get("provider")
        return "unknown", None

    @staticmethod
    def _provider_code(a) -> str | None:
        return a.provider.code if getattr(a, "provider", None) else None

    def _longer_sources(self, a) -> str:
        """Secondary sources registered for the listing (provider [alias]) - candidates for a longer history."""
        fn = getattr(self.data, "_asset_sources", None)
        if fn is None:
            return ""
        try:
            rows = fn(a)
        except SnapshotError:
            # a replay of a snapshot that never read this listing's source rows: only the suggestion text is lost
            return ""
        out = []
        for r in rows:
            if getattr(r, "role", None) == "secondary" and getattr(r, "provider", None) is not None:
                alias = getattr(r, "alias", None)
                out.append(f"{r.provider.code} [{alias}]" if alias else r.provider.code)
        return ", ".join(sorted(out))

    def _fundamentals_view(self, assets: list, frames: dict, full_index: pd.DatetimeIndex, cfg=None):
        """Point-in-time fundamentals of every listing (issuer facts through the data service - recorded in the
        dataset snapshot - and the provider-basis bars for valuation). Continuous futures have no issuer."""
        from lmf_quant.fundamentals.valuation import ListingPrices, corporate_action_coverage
        from lmf_quant.fundamentals.view import FundamentalsView

        companies, facts, listings = {}, {}, {}
        for a in assets:
            if isinstance(a, ContinuousAsset) or a.symbol not in frames:
                companies[a.symbol] = None          # no issuer: every metric is DATA NOT AVAILABLE
                continue
            c = self.data.company_of(a)
            companies[a.symbol] = c
            if c is not None and c["company_id"] not in facts:
                facts[c["company_id"]] = self.data.company_facts(c["company_id"])
            code = a.provider.code if a.provider else None
            splits, dividends, note = corporate_action_coverage(code, a.metadata_)
            fr = frames[a.symbol]
            if a.symbol in self._br_gross:             # rules_v8: raw COTAHIST + the reconciled (GROSS) values
                fr = self._br_gross[a.symbol]
                dividends = True
                splits = bool(self._br[a.symbol]["splits_known"])   # audit M4: a split not applied -> NA as before
                note = ("B3 COTAHIST raw prices with the reconciled dividend / JCP and split values (rules_v8)" if splits
                        else "B3 COTAHIST raw prices: a split-like event of the listing was not applied (rules_v8)")
            if xr.knowledge_rule(self._xr) is not None and cfg is not None:   # rules_v7: never before usable_from
                fr = fr.copy()
                fr["dividends"] = self._visible_dividends(a, frames[a.symbol], cfg, [])
            listings[a.symbol] = ListingPrices(a.symbol, a.currency, code, fr, splits, dividends, note)
        return FundamentalsView(companies, facts, listings, max_as_of=full_index[-1].date())

    def warnings_of_failed_run(self) -> list[dict]:
        """rules_v10: what the run that just failed had gathered (a study keeps it with the failed cell); up to rules_v9, nothing."""
        return list(self._run_warnings) if xr.nonfinite_excluded(getattr(self, "_xr", xr.RULES_V0)) else []

    @staticmethod
    def _check_finite_nav(equity: pd.Series, symbols: list[str], close: np.ndarray) -> None:
        """rules_v10: the last line of defence, before anything is persisted. Infinite inputs are excluded earlier; a NAV that still is
        not finite (a finite price so large that a position overflows, an infinite FX or rate) has no valid reading: the run stops."""
        bad = np.flatnonzero(~np.isfinite(equity.to_numpy(dtype=float)))
        if len(bad):
            i = int(bad[0])
            magnitude = np.nan_to_num(np.abs(close[i].astype(float)), nan=0.0, posinf=np.finfo(float).max)
            j = int(magnitude.argmax())
            raise ValidationError(f"The NAV of the run is not finite on {equity.index[i].date()} ({len(bad)} bar(s)): the run has no valid "
                                  f"result and nothing was recorded. The largest price on that bar is {symbols[j]} = {close[i, j]:.6g}: "
                                  "check the stored bars and the FX and rate series of the run.")

    def run(self, cfg: BacktestConfig, persist: bool = True, availability_rule: str | None = None,
            execution_rules: str | None = None) -> RunOutput:
        """``availability_rule``: execution parameter (``resolve_availability_rule``); recorded in
        ``data_snapshot.availability_rule`` and, as the run's availability table, in the data service (a recording
        records it, a snapshot replay verifies it). ``execution_rules`` (``resolve_execution_rules``): recorded in
        ``data_snapshot.execution_rules`` and in the data service (``methodology:execution_rules`` unless legacy).

        B4.1.0b corrective round (review MEDIUM-1): the data-quality rows of a persisted run are kept by the data service
        until ``_persist`` (``MarketDataService.defer_quality``), so the session holds no write before the run's last
        download and every download after the load runs isolated; a run that fails or is not persisted adds none."""
        with self._quality_deferred(persist):
            return self._run_once(cfg, persist, availability_rule, execution_rules)

    @contextmanager
    def _quality_deferred(self, persist: bool):
        defer = getattr(self._service(), "defer_quality", None)
        if not persist or not callable(defer):
            yield
            return
        with defer():
            yield

    def _run_once(self, cfg: BacktestConfig, persist: bool, availability_rule: str | None,
                  execution_rules: str | None) -> RunOutput:
        t0 = time.perf_counter()
        warnings: list[dict] = []
        self._run_warnings = warnings
        if cfg.liquidity is not None and xr.participation_rule(self.resolve_execution_rules(execution_rules)) is None:
            # B4.2c: the cap exists from rules_v11 on; a run resolved to older rules would silently ignore it
            raise ValidationError(f"liquidity (participation cap) needs execution rules rules_v11 or later; this run resolves to "
                                  f"{self.resolve_execution_rules(execution_rules)} - remove it")
        if cfg.execution_delay is not None and xr.execution_delay_rule(self.resolve_execution_rules(execution_rules)) is None:
            # V12: the delay exists from rules_v12 on; a run resolved to older rules would silently execute at T+1
            raise ValidationError(f"execution_delay needs execution rules rules_v12 or later; this run resolves to "
                                  f"{self.resolve_execution_rules(execution_rules)} - remove it")
        strategy_identity = self.strategy_version_gate(cfg)
        p = self.prepare(cfg, persist, warnings, availability_rule, execution_rules)
        if isinstance(p.strategy, RuleBuilder):         # B4.1.3a: the tree's structured warnings, per the run's data
            warnings.extend(rule_tree_warnings(p.strategy, cfg, getattr(self, "_calendars", []),
                                               getattr(self, "_raw_listings", [])))
        fund_photo = None
        if p.fundamentals is not None:           # every fundamental value the strategy used (phase C)
            from lmf_quant.fundamentals.normalization import MAPPING_VERSION
            from lmf_quant.fundamentals.pit import AVAILABILITY_RULE

            fund_photo = {"mapping_version": MAPPING_VERSION, "availability_rule": AVAILABILITY_RULE,
                          "values": p.fundamentals.photo()}
            self.data.record_fundamentals(cfg.config_hash(), fund_photo["values"])
        strategy, warmup, md, targets = p.strategy, p.warmup, p.md, p.targets
        frames, adjusted, local, open_fx, fx_info = p.frames, p.adjusted, p.local, p.open_fx, p.fx_info
        snapshot_assets, assets, full_index = p.snapshot_assets, p.assets, p.full_index
        alloc_rf, rf_warnings = p.alloc_rf, p.rf_warnings
        universe_info, optimizer_info = p.universe_info, p.optimizer_info
        trade_mask = full_index >= pd.Timestamp(cfg.start_date, tz="UTC")
        index = full_index[trade_mask]
        warm = int((~trade_mask).sum())
        if warm < warmup:
            warnings.append(msg("warning", "warmup",
                                f"Only {warm} bars before start for a {warmup}-bar warm-up; "
                                "the first signals may be delayed."))
        if len(index) < 2:
            raise ValidationError("Fewer than 2 bars in the backtest period.")

        symbols = [a.symbol for a in assets]
        raw_open = np.column_stack([
            (local[s]["open"] * open_fx[s] if s in open_fx else adjusted[s]["open"]).reindex(index).to_numpy()
            for s in symbols])
        raw_close = np.column_stack([adjusted[s]["close"].reindex(index).to_numpy() for s in symbols])
        by_symbol = {a.symbol: a for a in assets}
        bid = ask = None
        quoted = [s for s in symbols if (by_symbol[s].metadata_ or {}).get("executable_quotes")
                  and {"bid", "ask"} <= set(adjusted[s].columns)]
        if quoted:
            bid = np.column_stack([adjusted[s]["bid"].reindex(index).to_numpy() if s in quoted
                                   else np.full(len(index), np.nan) for s in symbols])
            ask = np.column_stack([adjusted[s]["ask"].reindex(index).to_numpy() if s in quoted
                                   else np.full(len(index), np.nan) for s in symbols])
            warnings.append(msg("info", "bid_ask_execution",
                                f"{', '.join(quoted)}: fills at the published executable quotes (buy at ask, "
                                "sell at bid), not at the open/close."))
        income = None
        if cfg.price_adjustment == PriceAdjustment.CASH_INCOME:
            income = np.column_stack([adjusted[s]["dividends"].reindex(index).fillna(0.0).to_numpy()
                                      for s in symbols])
        # rules_v12: futures contracts settle on their registered last trade date, bonds maturing without a bar on the next bar
        # (a new method; ``_redemptions`` is the rules_v0..v11 code, unchanged)
        self._settle_after_close = None
        redemptions = self._redemptions_v12 if xr.futures_settlement(p.execution_rules) else self._redemptions
        redemption, redemption_value, redemption_info = redemptions(assets, index, raw_close, cfg, warnings, frames=frames)
        settle_after = (self._settle_after_close if self._settle_after_close is not None and self._settle_after_close.any()
                        else None)
        red_pay = None
        if self._red_pay:          # rules_v7: a cash merger is paid on its payable date (a receivable until then)
            days_ = ce._days(index)
            red_pay = np.full(len(symbols), -1)
            for j, pay in self._red_pay.items():
                if 0 <= redemption[j] and pay > days_[redemption[j]]:
                    red_pay[j] = int(np.searchsorted(days_, pay, side="left"))
        share_scale = None
        if not cfg.fractional_shares:  # adjusted price / price actually traded that day (see engine docs)
            cols = []
            for s_, a in zip(symbols, assets, strict=True):
                prov = frames[s_]
                splits = prov["split_ratio"].replace(0.0, 1.0)
                splits = splits[splits != 1.0]
                basis = (a.metadata_ or {}).get("price_basis", "provider")
                traded = prov["close"] * (1.0 if basis == "raw_unadjusted" else cum_splits_after(prov.index, splits))
                if xr.VERSIONS[p.execution_rules]["whole_shares"] == xr.BASE_PRICE_V1:
                    # price adjustment factor only (local adjusted / local traded): the engine's price / k is the
                    # traded price in the PORTFOLIO currency, the same currency as the target value and the cash
                    k = (local[s_]["close"] / traded.reindex(local[s_].index)).reindex(index).ffill()
                else:   # local_price_v0 (rules_v0 reruns/replays): base adjusted / LOCAL traded - the old defect
                    k = (adjusted[s_]["close"] / traded.reindex(adjusted[s_].index)).reindex(index).ffill()
                cols.append(k.to_numpy())
            share_scale = np.column_stack(cols)
            foreign = sorted(s_ for s_, a in zip(symbols, assets, strict=True)
                             if a.currency != cfg.currency and not isinstance(a, ContinuousAsset)
                             and getattr(a, "instrument_type", None) not in FUTURE_TYPES)
            if foreign and xr.VERSIONS[p.execution_rules]["whole_shares"] == xr.LOCAL_PRICE_V0:
                warnings.append(msg("warning", "legacy_whole_share_rounding",
                                    f"Execution rules {p.execution_rules} (the original run's, kept for "
                                    f"reproduction): whole shares of {', '.join(foreign)} were rounded with the price "
                                    f"in the LISTING currency against a target in {cfg.currency} - a defect of engine "
                                    "<= 0.7.0 fixed in 0.8.0 (rules_v1). The original run had this defect: its order "
                                    "sizes (and possibly missing orders) are wrong for these assets."))
        # rules_v7 (B3.6.5): payment-date receivables, stock dividends, cash in lieu (None under older rules)
        settlement, qfactor, in_lieu, events_rec = self._ledger_accounting(cfg, assets, symbols, index, frames, income,
                                                                           warnings)
        multiplier = np.ones(len(symbols))
        margined = np.zeros(len(symbols), dtype=bool)
        roll_price = np.full((len(index), len(symbols)), np.nan)
        fx_close = np.ones((len(index), len(symbols)))
        fx_open = np.ones((len(index), len(symbols)))
        futures_info: dict[str, dict] = {}
        for j, a in enumerate(assets):
            if isinstance(a, ContinuousAsset):
                raw_open[:, j] = a.exec_open.reindex(index).to_numpy()
                raw_close[:, j] = a.exec_close.reindex(index).to_numpy()
                roll_price[:, j] = a.roll_price.reindex(index).to_numpy()
                fx_close[:, j] = a.fx_close.reindex(index).to_numpy()
                fx_open[:, j] = a.fx_open.reindex(index).to_numpy()
                multiplier[j], margined[j] = a.multiplier, True
                futures_info[a.symbol] = {"type": "continuous", "multiplier": a.multiplier,
                                          "multiplier_unit": a.multiplier_unit, "method": a.result.method,
                                          "rolls": a.result.rolls}
            elif getattr(a, "instrument_type", None) in FUTURE_TYPES:
                terms = self.data.future_terms(a)
                if terms is None:
                    raise DataUnavailableError(f"DATA NOT AVAILABLE: {a.symbol} is a futures listing without contract "
                                               "terms (multiplier); register them (POST /futures/contracts).")
                multiplier[j], margined[j] = float(terms.multiplier), True
                if a.currency != cfg.currency:
                    conv = adjusted[a.symbol]["close"] / local[a.symbol]["close"].reindex(adjusted[a.symbol].index)
                    fx_close[:, j] = conv.reindex(index).to_numpy()
                    fx_open[:, j] = (open_fx[a.symbol].reindex(index) if a.symbol in open_fx
                                     else conv.reindex(index)).to_numpy()
                futures_info[a.symbol] = {"type": "contract", "multiplier": terms.multiplier,
                                          "multiplier_unit": terms.multiplier_unit,
                                          "last_trade_date": str(terms.last_trade_date), "source": terms.source}
        if share_scale is not None and margined.any():
            share_scale[:, margined] = 1.0             # contracts: no splits, whole contracts as traded
        if margined.any():
            warnings.append(msg("info", "futures",
                                f"{', '.join(np.array(symbols)[margined])}: futures - daily variation margin, "
                                "quantities in contracts, exposure = contracts x price x multiplier; the whole cash "
                                "balance earns the risk-free rate."))
            foreign = [s_ for s_, a in zip(symbols, assets, strict=True)
                       if margined[symbols.index(s_)] and a.currency != cfg.currency]
            if foreign:
                warnings.append(msg("info", "futures_fx",
                                    f"{', '.join(foreign)}: futures in another currency - the daily variation margin is "
                                    f"computed in the contract currency and converted to {cfg.currency} at that day's "
                                    "fixing; the notional carries no exchange-rate exposure."))
        rf, rf_info = self._risk_free(cfg, index, warnings)
        if alloc_rf is not None:
            seen = {w["message"] for w in warnings}
            warnings.extend(w for w in rf_warnings if w["message"] not in seen)
        years = np.r_[0.0, np.asarray((index[1:] - index[:-1]) / pd.Timedelta(days=1), dtype=float) / 365.25]
        financing = (1.0 + rf.to_numpy()) * (1.0 + cfg.financing_spread) ** years - 1.0
        borrow = (1.0 + cfg.short_borrow_rate) ** years - 1.0
        schedule = None if p.schedule is None else p.schedule.reindex(index).fillna(False).to_numpy()
        # B4.2c (rules_v11, backtest.liquidity): the ADV known at each decision bar, measured on every rules_v11 run, the cap only
        # with cfg.liquidity; None under older rules (the engine path of rules_v0..v10)
        adv_panel, liq_exempt, liq_lookback, liq_zero, liq_elig = None, {}, None, None, None
        # audit M2: participation is defined on daily bars only (non-daily rules_v11 runs: nothing measured, "not recorded")
        if xr.participation_rule(p.execution_rules) is not None and cfg.frequency == Frequency.D1:
            liq_lookback = cfg.liquidity.adv_lookback if cfg.liquidity is not None else lq.DEFAULT_ADV_LOOKBACK
            adv_panel, liq_exempt, liq_zero = self._adv_panel(assets, frames, adjusted, local, index, margined, liq_lookback)
            if cfg.liquidity is not None:         # audit M3: the eligibility inputs are data of the run (added to the
                liq_elig = self._liquidity_eligibility(assets, margined, cfg.start_date)   # frames before dataset_hash)
        # V12 (rules_v12 decision_bar_v1): with execution_delay the delayed engine (``backtest.engine_delay``); otherwise
        # ``run_engine`` - the T+1 path of every rules version, unchanged
        # rules_v12 futures settled after the close (audit M1) also go through it (delay 1 + no flag = run_engine bit for bit)
        engine_fn = ((lambda i_, s_: run_engine_delayed(i_, s_, cfg.execution_delay or 1, redeem_after_close=settle_after))
                     if cfg.execution_delay is not None or settle_after is not None else run_engine)
        eng = engine_fn(
            EngineInputs(index, symbols, raw_open, raw_close,
                         targets.reindex(index)[symbols].to_numpy(), rf.to_numpy(), schedule,
                         bid=bid, ask=ask, income=income, redemption=redemption,
                         financing_per_bar=financing, borrow_per_bar=borrow, share_scale=share_scale,
                         redemption_value=redemption_value, multiplier=multiplier, margined=margined,
                         roll_price=roll_price, fx_close=fx_close if margined.any() else None,
                         fx_exec=(fx_open if cfg.execution == ExecutionTiming.NEXT_OPEN else fx_close)
                         if margined.any() else None,
                         income_settlement=settlement, quantity_factor=qfactor, cash_in_lieu=in_lieu,
                         redemption_pay_bar=red_pay, adv=adv_panel),
            EngineSettings(
                initial_capital=cfg.initial_capital, commission=cfg.commission,
                slippage=cfg.slippage, fixed_fee=cfg.fixed_fee, execution=cfg.execution,
                fractional_shares=cfg.fractional_shares, max_leverage=cfg.max_leverage,
                rebalance_threshold=cfg.rebalance_threshold, interest_on_cash=cfg.interest_on_cash,
                full_rebalance_on_change=cfg.full_rebalance_on_change,
                short_rebate=cfg.short_rebate, maintenance_margin=cfg.maintenance_margin,
                drift_band=band_relative(cfg.portfolio),
                drift_groups=tuple((tuple(j for j, s_ in enumerate(symbols) if s_ in members), b)
                                   for members, b in band_groups(cfg.portfolio)),
                slippage_side=xr.slippage_side(p.execution_rules),
                max_participation=cfg.liquidity.max_participation if cfg.liquidity is not None else None,
            ),
        )
        capacity = None
        if adv_panel is not None:
            capacity = lq.capacity_record(eng.liquidity, symbols, index, liq_exempt, liq_lookback,
                                          cfg.liquidity.max_participation if cfg.liquidity is not None else None,
                                          len(eng.side_undefined), zero_window=liq_zero)
            warnings.extend(lq.capacity_warnings(capacity))
        if xr.nonfinite_excluded(p.execution_rules):
            self._check_finite_nav(eng.timeseries["equity"], symbols, raw_close)
        warnings.extend(msg("warning", "engine", w) for w in eng.warnings)
        if cfg.execution_delay is not None and eng.delay["orders_not_executed"]:     # V12 audit L2: its own code
            warnings.append(msg("warning", "orders_not_executed_delay",
                                f"{eng.delay['orders_not_executed']} order decision(s) were still queued at the last bar (decided "
                                f"in the last {cfg.execution_delay} bars, or due on an asset without a bar since): not executed "
                                "(execution_delay: no execution bar before the end of the data)."))
        if cfg.portfolio is not None and cfg.portfolio.drift_band is not None:
            warnings.extend(drift_band_warnings(len(eng.band_rebalances), len(index)))     # B4.2b audit MEDIUM-1
        warnings.extend(self._knowledge_warnings(cfg))
        pending = []
        if events_rec is not None:
            schedules = events_rec.pop("_schedules", {})
            merged = {symbols[j]: p_ for j, p_ in self._red_pay.items()}
            for r in eng.receivables:
                ex = pd.Timestamp(r["ex_ts"]).date()
                pays = [p_.isoformat() for _, p_ in schedules.get(r["symbol"], {}).get(ex, []) if p_ > index[-1].date()]
                if not pays and r["symbol"] in merged:
                    pending.append({"symbol": r["symbol"], "ex_date": ex.isoformat(), "amount": r["amount"],
                                    "payment_date": merged[r["symbol"]].isoformat(), "kind": "merger_consideration"})
                    continue
                pending.append({"symbol": r["symbol"], "ex_date": ex.isoformat(), "amount": r["amount"],
                                "payment_date": pays[0] if len(pays) == 1 else pays})
            if pending:
                n_merger = sum(1 for x in pending if x.get("kind") == "merger_consideration")
                what = ("dividend receivable(s)" if not n_merger else
                        f"receivable(s) ({len(pending) - n_merger} dividend, {n_merger} merger consideration)")
                warnings.append(msg("info", "dividend_receivable_pending",
                                    f"{len(pending)} {what} of {sum(x['amount'] for x in pending):,.2f} "
                                    f"{cfg.currency} are paid after the last bar ({', '.join(sorted({x['symbol'] for x in pending}))}): "
                                    "they are INSIDE the final equity (accrued on the ex-date, not yet cash) and listed in "
                                    "data_snapshot.income.pending_receivables."))
            n_lieu = int((eng.events["type"] == "cash_in_lieu").sum()) if len(eng.events) else 0
            events_rec.update(cash_in_lieu_events=n_lieu,
                              cash_in_lieu_amount=float(eng.events.loc[eng.events["type"] == "cash_in_lieu",
                                                                         "amount"].sum()) if n_lieu else 0.0)
        ts_ = eng.timeseries
        has_short = bool((eng.quantities < 0).to_numpy().any())
        if has_short and cfg.short_borrow_rate == 0:
            warnings.append(msg("warning", "short_borrow_zero",
                                "The strategy held short positions with short_borrow_rate = 0: borrow fees are "
                                "assumed zero (B3 lending typically costs 1-10%+ a year). Set short_borrow_rate."))
        if bool((ts_["cash"] < 0).any()) and cfg.financing_spread == 0:
            warnings.append(msg("info", "financing_at_rf",
                                "Negative cash (leverage) was financed at the risk-free rate with no spread; "
                                "real margin loans cost more (set financing_spread)."))
        if not cfg.interest_on_cash and float(ts_["gross_exposure"].fillna(0).mean()) < 0.9:
            warnings.append(msg("warning", "idle_cash_no_interest",
                                "interest_on_cash is off and the portfolio was on average "
                                f"{1 - float(ts_['gross_exposure'].fillna(0).mean()):.0%} in cash: idle cash earned "
                                "nothing while the Sharpe ratio subtracts the risk-free rate."))

        bench, bench_info = self._benchmark(cfg, index, rf, frames, warnings)
        extras, extras_info = {}, {}
        for code in cfg.extra_benchmarks or []:
            extras[code], extras_info[code] = self._reference(code, cfg, index, frames, warnings, "benchmark")
        self._label_synthetic_references(cfg, [bench_info, *extras_info.values()], warnings)      # B4.2b
        oos = pd.Timestamp(cfg.out_of_sample_start, tz="UTC") if cfg.out_of_sample_start else None
        report = build_report(eng.timeseries, eng.trades, eng.orders, p.ppy,
                              rf, bench, oos, extras or None)
        self._factor_info = {}
        report["risk"] = {"full": self._risk_report(cfg, eng, md, index, rf, frames, warnings,
                                                    adjusted, symbols)}
        factor_info = dict(self._factor_info)
        # tier and exploratory warnings from the SAME records: assets + asset benchmarks + asset risk factors
        refs = reference_records([bench_info, *extras_info.values()], list(factor_info.values()))
        dynamic = cfg.universe is not None and cfg.universe.type != "static"
        replace_exploratory_warnings(warnings, exploratory_warnings(
            p.snapshot_assets, dynamic, self._candidate_providers, refs,
            membership_set=membership_set_of(cfg.universe), fx_conversions=fx_info, execution_rules=self._xr))
        # audit rt8 L3: orders filled on an evidenced special session (Muhurat, budget Sunday, DR-test Saturday)
        warnings.extend(special_session_execution_warnings(
            eng.orders, {a.symbol: self.data.listing_calendar(a)[0] for a in assets}, self._closures()))
        self.warn_invalid_series(warnings)
        uses_signals = strategy.code != "BUY_AND_HOLD"
        warnings = collapse_warnings(run_diagnostics(cfg, report["strategy"]["full"], len(index), uses_signals,
                                                     ppy=p.ppy)
                                     + warnings)

        if isinstance(rf_info, dict) and rf_info.get("type") == "series":
            frames[f"rate:{rf_info['code']}"] = rf.to_frame("rf")
        availability = self.record_availability(p.availability_rule)     # ONE table per run
        record_rules = getattr(self.data, "record_execution_rules", None)
        if callable(record_rules):
            record_rules(p.execution_rules)          # a recording records it, a snapshot replay verifies it
        if liq_elig is not None:                  # B4.2c audit M3 (only with liquidity): dataset_hash, period_data, snapshot ref
            frames[lq.ELIGIBILITY_KEY] = liq_elig
            record_elig = getattr(self.data, "record_liquidity_eligibility", None)
            if callable(record_elig):
                record_elig({k: str(v) for k, v in liq_elig.iloc[0].items()})
        ds_hash = dataset_hash(frames)
        record = self._strategy_record(strategy, warnings, strategy_identity)
        bt = Backtest(
            id=uuid.uuid4(), name=cfg.name, status=BacktestStatus.COMPLETED.value,
            config=cfg.model_dump(mode="json"), config_hash=cfg.config_hash(),
            strategy_id=record.id, app_version=APP_VERSION, engine_version=ENGINE_VERSION,
            dataset_hash=ds_hash, random_seed=cfg.random_seed,
            execution_model=cfg.execution.value, warnings=warnings,
            data_snapshot={
                "assets": snapshot_assets, "benchmark": bench_info, "risk_free": rf_info,
                **({"extra_benchmarks": extras_info} if extras_info else {}),
                # additive: risk-factor references (asset: symbol/provider/currency/fx; series: code/provider)
                **({"risk_factors": factor_info} if factor_info else {}),
                "annualization": {"periods_per_year": p.ppy, "basis": p.ppy_basis},
                "price_adjustment": cfg.price_adjustment.value,
                "execution_description": cfg.execution_description(),
                # informational: implementation identity (strategies.identity), in no hash
                "strategy": {**strategy_identity, "warmup_bars": strategy.warmup_bars(),
                             # B4.1.3a: SHA-256 of the canonical rule tree (RULE_BUILDER), information in no hash - the
                             # tree itself is config.parameters, inside config_hash
                             **({"definition_hash": strategy.definition_hash,
                                 # B4.1.4: why the tree closed positions (decisions at the close, in the period)
                                 "exit_reasons": rule_tree_exit_reasons(strategy, md, index)}
                                if isinstance(strategy, RuleBuilder) else {})},
                "portfolio": cfg.portfolio.model_dump() if cfg.portfolio else {"method": "strategy"},
                "portfolio_optimizer": optimizer_info,
                # B4.2b (additive, only when the config has a drift band): the closes whose band breach produced orders
                **({"drift_band": {"band_rebalances": len(eng.band_rebalances),
                                   "decision_dates": [index[i].isoformat() for i in eng.band_rebalances]}}
                   if cfg.portfolio is not None and cfg.portfolio.drift_band is not None else {}),
                **({"futures": futures_info} if futures_info else {}),
                # B4.2c (rules_v11 only, additive): participation of every order against the ADV known at its decision
                **({"capacity": capacity} if capacity is not None else {}),
                # V12: the execution delay of the run (only when set)
                **({"execution_delay": {"bars": cfg.execution_delay, "rule": xr.EXECUTION_DELAY_V12,
                                        "orders_superseded": int(eng.delay["orders_superseded"]),
                                        "orders_not_executed": int(eng.delay["orders_not_executed"])}}
                   if cfg.execution_delay is not None else {}),
                **({"fundamentals": fund_photo} if fund_photo is not None else {}),
                "universe": universe_info,
                "trading_bars": len(index), "warmup_bars_loaded": warm,
                # B4.1.5 (audit H1), additive and informational (in no hash): content hash per input of the rows acting inside
                # [start_date, end_date] (data.period_data) - what a comparison needs to prove equal in-period data
                "period_data": period_data(frames, cfg.start_date, cfg.end_date),
                # B4.2b, additive: the declared history splices of this run (absent without one)
                **({"history_splices": dict(sorted(self._splices.items()))} if getattr(self, "_splices", None) else {}),
                "execution_quotes": {s: "bid/ask" for s in quoted},
                "carry": {"interest": float(eng.timeseries["interest"].sum()),
                          "financing": float(eng.timeseries["financing"].sum()),
                          "borrow_fee": float(eng.timeseries["borrow_fee"].sum())},
                "income": {"mode": "cash" if income is not None else
                           ("reinvested (total return)" if cfg.price_adjustment == PriceAdjustment.TOTAL_RETURN
                            else "ignored"),
                           "total_cash_income": float(eng.timeseries["income"].sum()),
                           # rules_v7: accrued on the ex-date, cash on the payment date (ledger)
                           **({"settlement": "payment_date (ledger) where known, else ex_date",
                               "receivable_at_end": float(eng.timeseries["income_receivable"].iloc[-1]),
                               "pending_receivables": pending}
                              if "income_receivable" in eng.timeseries else {})},
                **({"corporate_events": events_rec} if events_rec is not None else {}),
                **({"event_knowledge": {"rule_version": xr.knowledge_rule(p.execution_rules),
                                        "rule_revision": xr.knowledge_revision(p.execution_rules),
                                        "as_of": (self._service().knowledge_as_of
                                                  if isinstance(self._service(), SnapshotMarketData)
                                                  else self._knowledge_as_of().isoformat()),
                                        "accepted_bases": sorted(set(cfg.event_knowledge_bases
                                                                     if cfg.event_knowledge_bases is not None
                                                                     else ce.DEFAULT_KNOWLEDGE_BASES)),
                                        "fallback": "ex_bar_open", "listings": dict(sorted(self._kstats.items()))}}
                   if self._kstats or self._br or self._br_asof else {}),
                # rules_v8: the Brazilian event values applied to raw COTAHIST bars (per listing)
                **({"br_event_values": {
                    "policy": xr.VERSIONS[p.execution_rules].get("br_event_values"),
                    "reconciliation_rule": xr.br_reconciliation_rule(p.execution_rules),
                    "jcp_withholding": be.JCP_WITHHOLDING,
                    "listings": {k: {kk: vv for kk, vv in v.items() if kk not in ("added", "snapshot")}
                                 for k, v in sorted(self._br.items())}}} if self._br else {}),
                "redemptions": redemption_info,
                "tax": build_tax_model(cfg.tax_model).estimate(
                    eng.trades, eng.events, {a.symbol: a.asset_class for a in assets}),
                "currency": {"base": cfg.currency, "conversions": fx_info,
                             "decomposition": currency_decomposition(index, symbols, local, adjusted, eng.weights,
                                                                     set(fx_info))},
                "availability_rule": p.availability_rule,
                "availability": availability,
                # engine 0.8.0: versioned execution rules (late entry, whole-share rounding) and what late entry did
                "execution_rules": xr.record(p.execution_rules),
                **({"late_entry": p.late_entry} if p.late_entry is not None else {}),
                # additive (policy 2026-10-09): exploratory vs standard data, from what this run recorded
                "data_tier": data_tier(p.snapshot_assets, [bench_info, *extras_info.values()], dynamic,
                                       factors=list(factor_info.values()),
                                       membership_set=membership_set_of(cfg.universe), fx_conversions=fx_info,
                                       labels=True),          # B4.2b: synthetic_symbols / spliced_symbols (additive)
            },
            duration_ms=None,
        )
        bt.duration_ms = int((time.perf_counter() - t0) * 1000)
        if xr.nonfinite_excluded(p.execution_rules):
            found: list[str] = []
            bt.data_snapshot = _json_safe(bt.data_snapshot, "data_snapshot", found)
            report = _json_safe(report, "report", found)
            if found:
                warnings.append({**msg("warning", ap.RESULT_NONFINITE_CODE,
                                       f"{len(found)} result value(s) are not finite numbers and are recorded as null (no valid value, not a zero): "
                                       f"{'; '.join(found[:5])}{' ...' if len(found) > 5 else ''}."), "rows": [{"path": f} for f in found[:20]]})
                bt.warnings = warnings
        if persist:
            self._persist(bt, eng, report, bench, rf, extras)
        log.info("backtest completed", extra={"backtest_id": str(bt.id), "strategy": strategy.code,
                                              "assets": symbols, "ms": bt.duration_ms})
        return RunOutput(bt, eng, report, bench, warnings, rf, extras)

    def _persist(self, bt: Backtest, eng: EngineResult, report: dict, bench: pd.Series | None,
                 rf: pd.Series, extras: dict[str, pd.Series] | None = None) -> None:
        s = self.session
        add_quality = getattr(self._service(), "add_deferred_quality", None)
        if callable(add_quality):
            add_quality()             # the run's data-quality rows (kept by the data service until now: ``run``)
        s.add(bt)
        s.flush()
        for scope, samples in report.items():
            for sample, metrics in samples.items():
                s.add(BacktestMetrics(backtest_id=bt.id, scope=scope, sample=sample, metrics=metrics))
        ts = eng.timeseries
        dd = drawdown_series(ts["equity"])
        b = bench.reindex(ts.index) if bench is not None else None
        xb = {code: e.reindex(ts.index) for code, e in (extras or {}).items()}
        rows = [{
            "backtest_id": bt.id, "ts": t.to_pydatetime(), "equity": float(r.equity), "cash": float(r.cash),
            "gross_exposure": _f(r.gross_exposure), "net_exposure": _f(r.net_exposure),
            "leverage": _f(r.leverage), "drawdown": float(dd.iloc[k]), "turnover": float(r.turnover),
            "benchmark_equity": None if b is None or pd.isna(b.iloc[k]) else float(b.iloc[k]),
            "risk_free": float(rf.iloc[k]),
            "extra_benchmarks": {c: None if pd.isna(e.iloc[k]) else float(e.iloc[k]) for c, e in xb.items()} or None,
            # rules_v7: the receivable of the bar (None for older rules: the column exists only in their timeseries)
            "income_receivable": float(r.income_receivable) if "income_receivable" in ts.columns else None,
        } for k, (t, r) in enumerate(ts.iterrows())]
        _bulk(s, BacktestTimeseries, rows)
        pos = [{"backtest_id": bt.id, "ts": t.to_pydatetime(), "symbol": sym,
                "quantity": float(eng.quantities.at[t, sym]), "weight": float(eng.weights.at[t, sym]),
                "market_value": float(eng.weights.at[t, sym] * ts.at[t, "equity"])}
               for t in ts.index for sym in eng.quantities.columns]
        _bulk(s, BacktestPosition, pos)
        _bulk(s, BacktestOrder, [{"backtest_id": bt.id, **_py(o)} for o in eng.orders.to_dict("records")])
        _bulk(s, BacktestTrade, [{"backtest_id": bt.id, **_py(t)} for t in eng.trades.to_dict("records")])
        s.flush()


def rule_tree_warnings(strategy: RuleBuilder, cfg: BacktestConfig, calendars: list[str | None] = (),
                       raw_listings: list[str] = ()) -> list[dict]:
    """The structured warnings of a RULE_BUILDER tree (``strategies.rules.validate``) the run states, according to its
    data: the additive-adjustment ones (``additive_unsafe``, ``additive_dependent``) only when the run trades continuous
    futures (the only additively adjusted series); every other one always (``scale_dependent_constant``: the default
    price basis is back-adjusted by dividends and splits). Plus ``rule_tree_volatility_mixed_calendars`` (audit M2): a
    ``volatility_scaled`` tree in a run whose listings follow a 24/7 calendar AND an exchange calendar - every
    volatility (computed on each listing's OWN bars) is annualized with the run's one factor (365), so an exchange
    listing's annualized volatility is sqrt(365/252) ~ 1.20 x its sessions-based figure and its weight smaller by that
    factor wherever the cap does not bind (same convention as the engine: one periods_per_year per run).
    B4.1.4: ``additive_exit_fraction`` is never repeated by a run (audit M1 / L7: a run with an additively back-adjusted
    continuous future refuses a fraction exit at configuration - ``BacktestConfig`` - and for a ratio-adjusted or
    unadjusted one the warning does not apply). ``rule_tree_exit_price_only_basis`` when a price exit reads closes that
    move on a corporate event by themselves: a basis that does not reinvest dividends (``split_only`` /
    ``cash_income``: the ex-dividend drop can fire a stop) and/or listings whose source prices are RAW, not split-
    adjusted (``raw_listings``, the listings the run warns ``raw_prices`` about: a split fires the stop; audit M3)."""
    from lmf_quant.core.annualization import CONTINUOUS
    from lmf_quant.strategies.rules.weights import PRICE_EXITS

    out = []
    for issue in strategy.tree_warnings():
        if issue.code == "additive_exit_fraction":
            continue
        if issue.code.startswith("additive_") and not cfg.continuous_futures:
            continue
        out.append(msg("warning", f"rule_tree_{issue.code}", f"Rule tree, {issue.path or 'root'}: {issue.message}"))
    cals = list(calendars)
    tree = strategy.tree()
    price_exits = [r.kind for r in tree.exits if r.kind in PRICE_EXITS]
    raw = sorted(set(raw_listings))
    if price_exits and (cfg.price_adjustment != PriceAdjustment.TOTAL_RETURN or raw):
        why = []
        if cfg.price_adjustment != PriceAdjustment.TOTAL_RETURN:
            why.append(f"the run's price basis ({cfg.price_adjustment.value}) does not reinvest dividends: on an "
                       "ex-dividend bar the close falls by the dividend, which can fire a stop or a trailing stop (or "
                       "delay a take profit) although the holder's total return did not fall")
        if raw:
            why.append(f"the source prices of {', '.join(raw[:10])}{' ...' if len(raw) > 10 else ''} are RAW (not "
                       "adjusted for splits or bonus shares): a split drops the close and fires a stop (or a trailing "
                       "stop) with no loss to the holder")
        out.append(msg("warning", "rule_tree_exit_price_only_basis",
                       f"Rule tree, exits: {', '.join(price_exits)} read the closes of the run; " + "; ".join(why)
                       + ". With total_return on adjusted prices the exits measure the total return since the entry "
                         "close."))
    if tree.sizing.kind == "volatility_scaled" and CONTINUOUS in cals and any(c != CONTINUOUS for c in cals):
        out.append(msg("warning", "rule_tree_volatility_mixed_calendars",
                       "Rule tree, sizing: volatility_scaled annualizes every listing's volatility (computed on its own "
                       "bars) with the run's single factor, 365 here because a 24/7 listing is in the portfolio: an "
                       "exchange listing's annualized volatility is about sqrt(365/252) = 1.20 x its sessions-based "
                       "figure, so its weight is about 17% smaller than in an exchange-only run wherever max_weight "
                       "does not bind."))
    return out


def rule_tree_exit_reasons(strategy: RuleBuilder, md, index: pd.DatetimeIndex) -> dict:
    """B4.1.4 (information, outside every hash, no migration: ``data_snapshot.strategy.exit_reasons``): how many exits the
    tree's RULES decided at the close of the bars of the period, by reason (``rules.weights.EXIT_REASONS``, every reason
    listed, 0 included) and by symbol (non-zero only). The period's FIRST bar is left out (audit M2a): the engine starts
    flat there and only executes the targets of the period, so an exit decided on it closes a position entered in the
    warm-up that was never held. A decision may still have no trade (``basis``): a listing whose data ended or that was
    delisted (the absence rule closes it 21 rows later), a listing the late-entry rule had not let the engine buy, or a
    decision on the period's last bar (``on_last_bar``, never executed in the run)."""
    from lmf_quant.strategies.rules.weights import EXIT_REASONS

    dec = strategy.exit_decisions(md)
    window = dec.loc[dec.index.isin(index)].iloc[1:]
    vals = window.to_numpy(dtype=object)
    counts = {r: int((vals == r).sum()) for r in EXIT_REASONS}
    by_symbol = {}
    for j, sym in enumerate(window.columns):
        col = {r: int((vals[:, j] == r).sum()) for r in EXIT_REASONS}
        col = {r: n for r, n in col.items() if n}
        if col:
            by_symbol[str(sym)] = col
    last = int((vals[-1] != "").sum()) if len(vals) else 0
    return {"counts": counts, "by_symbol": by_symbol, "on_last_bar": last,
            "basis": ("exits decided by the tree's rules at the close of a bar of the period (its first bar left out: "
                      "the engine starts flat there); a decision may have no trade - data that ended, a delisting, the "
                      "late-entry rule, or a decision on the last bar")}


def ca_current_types(ledger: pd.DataFrame, cfg) -> set[str]:
    """Action types of the current, not cancelled ledger rows with an ex-date inside the run's period."""
    cur = ledger[ledger["superseded_at"].isna() & (ledger["status"] != "cancelled")]
    ex = cur["ex_date"].astype(str)
    inside = (ex >= cfg.start_date.isoformat()) & (ex <= cfg.end_date.isoformat())
    return set(cur.loc[inside, "action_type"])


def close_only_warning(symbol: str, co: dict, in_period: int, cfg) -> str:
    """Text of ``close_only_history`` (warning): CLOSE-ONLY bars (rules_v6, European calendars) of an asset."""
    runs = co.get("runs") or []
    shown = ", ".join(f"{a}..{b} ({n})" for a, b, n in runs[:5]) + (" ..." if len(runs) > 5 else "")
    return (f"{symbol}: {co['bars']} CLOSE-ONLY bar(s) ({shown}), {in_period} of them inside the period: the provider recorded only "
            "the close. Open, high and low are NOT DATA (NaN), the volume is UNKNOWN (not zero), unchanged closes are kept. "
            f"Execution {cfg.execution.value}: " + (
                "an order waits for the first bar with a real open - a buy & hold that starts here stays in cash until then; use "
                "execution next_close, or a period after the close-only history." if cfg.execution == ExecutionTiming.NEXT_OPEN
                else "orders fill at the close, which is real data.")
            + " Strategies that use high / low (BREAKOUT) get NaN indicators on these bars and no signal.")


def replace_exploratory_warnings(warnings: list[dict], new: list[dict]) -> None:
    """Replace (in place) the exploratory-source block (``EXPLORATORY_WARNING_CODES``) by ``new``, at the position
    of the first old one (appended when there was none): the block emitted by ``load_assets`` covers the assets only;
    the run's complete block also covers its asset benchmarks and risk factors."""
    pos = next((i for i, w in enumerate(warnings) if w.get("code") in EXPLORATORY_WARNING_CODES), len(warnings))
    kept = [w for w in warnings if w.get("code") not in EXPLORATORY_WARNING_CODES]
    pos = min(pos, len(kept))
    warnings[:] = kept[:pos] + list(new) + kept[pos:]


def collapse_warnings(warnings: list[dict], min_group: int = 4) -> list[dict]:
    """Merge per-asset warnings that say the same thing ("SYM: text") into one line listing the
    assets, so a universe of hundreds of candidates stays readable. Nothing is dropped: every
    symbol is kept in ``symbols``."""
    groups: dict[tuple, list[str]] = {}
    order: list = []
    for w in warnings:
        head, sep, rest = w["message"].partition(": ")
        if w["code"] in ap.PIT_WARNING_CODES:        # B4.0.2: keeps its own ``rows``; never folded into an asset list
            order.append(w)
        elif sep and head and " " not in head and head.upper() == head:
            key = (w["level"], w["code"], rest)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(head)
        else:
            order.append(w)
    out = []
    for item in order:
        if isinstance(item, dict):
            out.append(item)
            continue
        level, code, rest = item
        syms = groups[item]
        if len(syms) < min_group:
            out.extend({"level": level, "code": code, "message": f"{s}: {rest}"} for s in syms)
        else:
            shown = ", ".join(syms[:10]) + ("..." if len(syms) > 10 else "")
            out.append({"level": level, "code": code, "message": f"{len(syms)} assets ({shown}): {rest}",
                        "symbols": syms})
    return out


def _f(v) -> float:
    return 0.0 if v is None or not np.isfinite(v) else float(v)


def _py(rec: dict) -> dict:
    out = {}
    for k, v in rec.items():
        if v is pd.NaT:
            out[k] = None
        elif isinstance(v, pd.Timestamp):
            out[k] = v.to_pydatetime()
        elif v is None or (isinstance(v, float) and math.isnan(v)):
            out[k] = None
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        elif isinstance(v, np.bool_):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def _bulk(session: Session, model, rows: list[dict], chunk: int = 5000) -> None:
    for i in range(0, len(rows), chunk):
        if rows[i : i + chunk]:
            session.execute(insert(model), rows[i : i + chunk])


def currency_decomposition(index: pd.DatetimeIndex, symbols: list[str], local: dict, base: dict,
                           weights: pd.DataFrame, foreign: set[str]) -> dict:
    """Local-currency vs FX return of each asset over the trading period, and the portfolio FX
    contribution: sum over bars of w(i, t-1) x (base return - local return) of foreign assets
    (includes the local x FX cross term; arithmetic sum, not compounded)."""
    per_asset, contrib = {}, pd.Series(0.0, index=index)
    for s in symbols:
        lc = local[s]["close"].reindex(index).ffill()
        bc = base[s]["close"].reindex(index).ffill()
        valid = lc.notna() & bc.notna()
        if valid.sum() < 2:
            continue
        lv, bv = lc[valid], bc[valid]
        loc, tot = lv.iloc[-1] / lv.iloc[0] - 1, bv.iloc[-1] / bv.iloc[0] - 1
        per_asset[s] = {"local_return": float(loc), "fx_return": float((1 + tot) / (1 + loc) - 1),
                        "total_return": float(tot), "foreign": s in foreign}
        if s in foreign:
            diff = (bc.pct_change() - lc.pct_change()).fillna(0.0)
            contrib += weights[s].shift(1).fillna(0.0) * diff
    return {"assets": per_asset, "portfolio_fx_contribution": float(contrib.sum()),
            "method": "per asset: (1+total)=(1+local)(1+fx); portfolio: sum of w(t-1) x (r_base - r_local)"}


FUTURE_TYPES = (InstrumentType.COMMODITY_FUTURE.value, InstrumentType.CRYPTO_FUTURE.value)


class ContinuousAsset:
    """A continuous future of a backtest: built at run time from the stored contracts (never stored)."""

    asset_class, instrument_type, market, price_scale, security_id = "future", "COMMODITY_FUTURE", None, 1.0, None
    id = listed_at = delisted_at = None
    is_active = True

    def __init__(self, key: str, spec):
        self.symbol, self.spec = key, spec
        self.name = f"{spec.underlying} continuous ({spec.roll_rule}, {spec.price_adjustment})"
        self.exchange = spec.venue.upper()
        self.provider = SimpleNamespace(code="continuous")
        self.provider_id, self.provider_symbol = None, f"{spec.underlying.upper()}@{spec.venue.upper()}"
        self.metadata_: dict = {}
        self.currency = self.timezone = self.calendar = self.quote_unit = None
        self.multiplier = self.multiplier_unit = self.result = None


class _Ensured(Exception):  # noqa: N818 - control flow of ``BacktestRunner._download_first``, never an error
    """The ``ensure_bars`` of a ``get_bars`` call was made (``_EnsureOnly``)."""


class _EnsureOnly:
    """``BacktestRunner._download_first``: the runner's data service where ``get_bars`` only DOWNLOADS (the service's
    ``ensure_bars`` with the same arguments) and stops; every other call goes to the run's data service."""

    def __init__(self, data, svc):
        self.__dict__["_svc"], self.__dict__["_ensure"] = data, svc.ensure_bars

    def __getattr__(self, name):
        return getattr(self.__dict__["_svc"], name)

    def get_bars(self, asset, frequency, start, end, source=None, **_rules):
        self.__dict__["_ensure"](asset, frequency, start, end, source=source)
        raise _Ensured


class LabeledAsset:
    """A listing requested under another key (TICKER:MIC, or a ticker it carried before): results
    are keyed by the requested key, so two listings with the same ticker never collide."""

    def __init__(self, asset: Asset, label: str):
        self._asset, self.symbol = asset, label

    def __getattr__(self, name):
        return getattr(self._asset, name)


class PinnedAsset:
    """An asset read through ONE of its sources, requested by that source's alias (e.g.
    PETR4.B3 = PETR4 as published by B3 COTAHIST). Everything else comes from the asset."""

    def __init__(self, asset: Asset, source, label: str):
        self._asset, self.pinned_source, self.symbol = asset, source, label
        self.provider, self.provider_id = source.provider, source.provider_id
        self.provider_symbol = source.provider_symbol
        meta = dict(asset.metadata_ or {})
        meta.pop("price_basis", None)
        if source.price_basis != "provider":
            meta["price_basis"] = source.price_basis
        self.metadata_ = meta

    def __getattr__(self, name):
        return getattr(self._asset, name)
