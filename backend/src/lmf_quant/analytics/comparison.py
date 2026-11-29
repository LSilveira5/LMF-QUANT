"""Comparison of stored backtests (B4.1.5, S5a): are they comparable, and their series side by side.

Pure functions over what a stored backtest already holds (``Backtest.config``, ``data_snapshot``, ``dataset_hash``,
``engine_version`` and its stored timeseries). No database access, no new metric math: the metrics of a window or a
subperiod are ``analytics.performance.performance_metrics`` on the stored equity / risk-free columns, drawdowns are
``risk.drawdown.drawdown_series``. Read-only and deterministic; nothing here feeds a decision (ex-post description).

Comparability (``comparability``)
---------------------------------
Every dimension of the run is extracted from each backtest and compared by canonical JSON equality. A dimension has

* a CLASS - what kind of difference it is, so a data or execution difference is never shown as a strategy difference:
  ``strategy`` (the decision rules: strategy code, parameters, implementation, allocation, warm-up that follows from them),
  ``data`` (what the run read: actual bars, the warm-up history that existed, the EXACT in-period content per input
  (``period_data``, data.period_data), dataset hash, knowledge state, calendar-derived annualization; ``data_evidence`` is
  supporting info only), ``execution`` (the execution / configuration conditions: window, assets, costs, currency, price basis,
  frequency, timing, rules versions, capital, benchmark, risk-free, engine); ``allocation`` (B4.2a: the allocation method and its
  parameters, dimension ``allocator`` - what the study "N allocation methods" compares; the older ``portfolio`` dimension, class
  strategy, carries the same value and is ``explained_by`` it when it differs);
* an EFFECT of a difference: ``blocking`` (the backtests are not comparable), ``caveat`` (comparable, with a warning) or
  ``info`` (shown only; every ``strategy`` dimension is ``info``: strategy differences are what a comparison is for);
* a STATUS: ``equal``, ``different``, or ``unknown`` (the value is not recorded by an older backtest; a blocking dimension
  that is unknown is a caveat, never silently "equal");
* ``explained_by``: for a dimension whose difference FOLLOWS from another one (the actual first bar follows from the
  requested window; the dataset hash covers the warm-up bars, so two strategies with different warm-ups have different
  hashes over the same data - attributed to the warm-up ONLY when ``period_data`` proves the in-period inputs equal), the
  dimensions that explain it. Only a dimension that DIFFERS explains; an explained difference is reported in its class but
  is neither blocking nor a caveat by itself (its cause is). A difference that could follow from a dimension some backtest
  did not record (``unattributed``) is a caveat, never explained (audit M1).

``comparable`` is True when no blocking dimension differs without explanation. ``verdict``: ``not_comparable`` |
``comparable_with_caveats`` | ``comparable``.

Series (``comparison_payload``)
-------------------------------
On the COMMON window ``[max(first bar), min(last bar)]`` only (each backtest's own window is reported as well):

* ``dates``: the sorted UNION of the backtests' bar instants inside the common window; a backtest with no bar at an instant
  (another calendar) has ``null`` there - nothing is forward-filled;
* ``equity``: equity / equity at the backtest's first bar inside the common window (growth of 1);
* ``drawdown``: ``drawdown_series`` of the equity restricted to the common window (peak reset at the common start, so
  backtests with different starts are measured alike; equal to the stored drawdown when the windows are identical);
* ``net_exposure``, ``gross_exposure``, ``turnover``: the stored columns, unchanged.

Metrics: ``full`` = the stored metrics of each backtest (its own window, as recorded); ``common_window`` =
``performance_metrics`` on the common window (each with its own recorded annualization factor) plus turnover / exposure as
``analytics.performance.build_report`` computes them. Subperiod stability: calendar years (UTC) and two halves of the common
window (split at its calendar midpoint), each subperiod measured from the last bar BEFORE it inside the common window (the
convention of the in-sample / out-of-sample split), so consecutive subperiods chain without a gap.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lmf_quant.analytics.performance import _versus, performance_metrics
from lmf_quant.risk.drawdown import drawdown_series

CLASSES = ("strategy", "data", "execution", "allocation")      # B4.2a: "allocation" appended (additive)
EFFECTS = ("blocking", "caveat", "info")

# config keys a dimension covers; every other key (except the label and the execution permissions, which are outside the
# config hash) falls in ``other_config`` (blocking): nothing new in BacktestConfig can be compared silently
COVERED_KEYS = frozenset({
    "strategy", "parameters", "portfolio", "start_date", "end_date", "assets", "universe", "commission", "slippage",
    "fixed_fee", "interest_on_cash", "financing_spread", "short_borrow_rate", "short_rebate", "maintenance_margin",
    "tax_model", "currency", "price_adjustment", "frequency", "execution", "fractional_shares", "max_leverage",
    "rebalance_threshold", "full_rebalance_on_change", "delisting_value", "initial_capital", "benchmark", "extra_benchmarks",
    "risk_free", "event_knowledge_bases", "out_of_sample_start", "risk"})
NOT_COMPARED_KEYS = frozenset({"name", "data_quality_override", "attributes_pit_override"})
EVIDENCE_FIELDS = ("symbol", "provider", "currency", "first_bar", "last_bar", "bars", "missing_sessions",
                   "dividend_events", "return_decomposition")
MAX_LISTED = 50

FULL_METRICS = ("total_return", "cagr", "annualized_volatility", "sharpe", "sortino", "max_drawdown", "calmar",
                "annual_turnover", "average_exposure", "time_in_market")
TRADE_METRICS = ("number_of_trades", "win_rate", "profit_factor", "expectancy", "average_holding_bars", "open_trades",
                 "number_of_orders", "total_commission", "total_slippage", "annual_turnover")
WINDOW_METRICS = ("total_return", "cagr", "annualized_volatility", "sharpe", "sortino", "max_drawdown", "calmar")
SUBPERIOD_METRICS = ("total_return", "annualized_volatility", "sharpe", "max_drawdown")


class _Unknown:
    """A value an older backtest did not record."""

    def __repr__(self) -> str:
        return "UNKNOWN"


UNKNOWN = _Unknown()


@dataclass(frozen=True)
class RunRecord:
    """What comparability reads from one stored backtest. ``first_bar`` / ``last_bar`` / ``bars``: its stored timeseries."""

    id: str
    config: dict
    data_snapshot: dict = field(default_factory=dict)
    dataset_hash: str | None = None
    engine_version: str | None = None
    first_bar: str | None = None
    last_bar: str | None = None
    bars: int | None = None

    @classmethod
    def of(cls, id, config: dict, data_snapshot: dict | None, dataset_hash: str | None, engine_version: str | None,
           index: pd.DatetimeIndex) -> RunRecord:
        return cls(str(id), config, data_snapshot or {}, dataset_hash, engine_version,
                   index[0].isoformat() if len(index) else None, index[-1].isoformat() if len(index) else None, len(index))


# --- extraction ------------------------------------------------------------------------------------------------------

def normalized_configs(raws: list[dict]) -> list[dict]:
    """The stored configs through ``BacktestConfig`` (defaults of fields added later filled in, symbols upper-cased). When
    ONE of them no longer validates (a legacy configuration), ALL are compared as stored: normalizing some and not the
    others would report the filled-in defaults as differences."""
    from lmf_quant.backtest.config import BacktestConfig
    from lmf_quant.core.errors import LMFError

    try:
        return [BacktestConfig.model_validate(r).model_dump(mode="json") for r in raws]
    except (ValueError, TypeError, LMFError):   # LMFError: e.g. a stored rule tree a later interpreter refuses
        return [dict(r) for r in raws]


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return UNKNOWN
        d = d[p]
    return d


def _pick(c: dict, *keys: str) -> dict:
    return {k: c.get(k) for k in keys}


def _strategy_impl(c: dict, r: RunRecord):
    s = r.data_snapshot.get("strategy")
    if not isinstance(s, dict) or not s.get("implementation_hash"):
        return UNKNOWN
    return {"code": s.get("code"), "version": s.get("version"), "implementation_hash": s.get("implementation_hash")}


def _warmup(c: dict, r: RunRecord):
    """The warm-up the strategy DECLARES it needs (a property of the decision rules)."""
    need = _get(r.data_snapshot, "strategy", "warmup_bars")
    return UNKNOWN if need is UNKNOWN or need is None else need


def _warmup_history(c: dict, r: RunRecord):
    """The bars that EXISTED before the start and were loaded (a data fact: a backfill changes it, audit H2)."""
    return _get(r.data_snapshot, "warmup_bars_loaded")


def _period_inputs(c: dict, r: RunRecord):
    inputs = _get(r.data_snapshot, "period_data", "inputs")
    return UNKNOWN if not isinstance(inputs, dict) else {k: (v or {}).get("hash") for k, v in sorted(inputs.items())}


def _window_actual(c: dict, r: RunRecord):
    if r.first_bar is None:
        return UNKNOWN
    return {"first_bar": r.first_bar, "last_bar": r.last_bar, "bars": r.bars}


def _annualization(c: dict, r: RunRecord):
    from lmf_quant.core.annualization import stored_periods_per_year

    try:
        return stored_periods_per_year(c, r.data_snapshot)      # the recorded factor; older runs: the frequency's
    except (KeyError, ValueError):
        return UNKNOWN


def _execution_rules(c: dict, r: RunRecord):
    """The recorded record; absent -> the full record of rules_v0 (xr.version_of_record convention, audit LOW-1), so a
    run before engine 0.8.0 and its rules_v0 rerun compare equal."""
    from lmf_quant.backtest import execution_rules as xr

    rec = r.data_snapshot.get("execution_rules")
    return rec if rec else xr.record(xr.RULES_V0)


def _availability(c: dict, r: RunRecord):
    return r.data_snapshot.get("availability_rule") or "by_date_v0"   # absent -> by_date_v0 (decision D6)


def _evidence_records(r: RunRecord):
    assets = r.data_snapshot.get("assets")
    if not isinstance(assets, list):
        return UNKNOWN
    out = {}
    for a in assets:
        if isinstance(a, dict) and a.get("symbol"):
            out[a["symbol"]] = {**{f: a.get(f) for f in EVIDENCE_FIELDS},
                                "listing_id": (a.get("listing") or {}).get("listing_id")}
    return dict(sorted(out.items()))


def _knowledge(c: dict, r: RunRecord):
    ek = r.data_snapshot.get("event_knowledge")
    read = None if not ek else {k: ek.get(k) for k in ("rule_version", "rule_revision", "accepted_bases", "listings")}
    return {"event_knowledge_bases": c.get("event_knowledge_bases"), "read": read}


def _knowledge_instant(c: dict, r: RunRecord):
    return (r.data_snapshot.get("event_knowledge") or {}).get("as_of")


def _other(c: dict, r: RunRecord):
    return {k: v for k, v in sorted(c.items()) if k not in COVERED_KEYS | NOT_COMPARED_KEYS}


@dataclass(frozen=True)
class Dimension:
    key: str
    cls: str
    effect: str
    extract: object                       # (normalized config, RunRecord) -> value | UNKNOWN
    explainers: tuple[str, ...] = ()


DIMENSIONS: tuple[Dimension, ...] = (
    Dimension("strategy", "strategy", "info", lambda c, r: _pick(c, "strategy", "parameters")),
    Dimension("strategy_implementation", "strategy", "info", _strategy_impl),
    # B4.2a: a difference of portfolio configuration FOLLOWS from the allocator (dimension ``allocator``, class allocation)
    Dimension("portfolio", "strategy", "info", lambda c, r: c.get("portfolio"), ("allocator",)),
    Dimension("warmup", "strategy", "info", _warmup),
    # B4.2a: "allocator" appended - an allocator's estimation lookback sets the history loaded before the start, like the warm-up;
    # it explains ONLY under ``history_follows_allocator`` (audit M1), otherwise it is dropped from the explainers
    Dimension("warmup_history", "data", "blocking", _warmup_history, ("warmup", "window_requested", "assets", "frequency",
                                                                       "allocator")),
    Dimension("window_requested", "execution", "blocking", lambda c, r: _pick(c, "start_date", "end_date")),
    Dimension("window_actual", "data", "blocking", _window_actual, ("window_requested", "assets", "frequency")),
    Dimension("assets", "execution", "blocking", lambda c, r: _pick(c, "assets", "universe")),
    Dimension("costs", "execution", "blocking", lambda c, r: _pick(c, "commission", "slippage", "fixed_fee")),
    Dimension("financing", "execution", "blocking",
              lambda c, r: _pick(c, "interest_on_cash", "financing_spread", "short_borrow_rate", "short_rebate",
                                 "maintenance_margin")),
    Dimension("tax_model", "execution", "caveat", lambda c, r: c.get("tax_model")),
    Dimension("currency", "execution", "blocking", lambda c, r: c.get("currency")),
    Dimension("price_basis", "execution", "blocking", lambda c, r: c.get("price_adjustment")),
    Dimension("frequency", "execution", "blocking", lambda c, r: c.get("frequency")),
    Dimension("annualization", "data", "blocking", _annualization, ("assets", "frequency")),
    Dimension("execution_timing", "execution", "blocking", lambda c, r: c.get("execution")),
    Dimension("trading_rules", "execution", "blocking",
              lambda c, r: _pick(c, "fractional_shares", "max_leverage", "rebalance_threshold",
                                 "full_rebalance_on_change", "delisting_value")),
    Dimension("execution_rules", "execution", "blocking", _execution_rules),
    Dimension("availability_rule", "execution", "blocking", _availability),
    Dimension("initial_capital", "execution", "blocking", lambda c, r: c.get("initial_capital")),
    Dimension("benchmark", "execution", "caveat", lambda c, r: _pick(c, "benchmark", "extra_benchmarks")),
    Dimension("risk_free", "execution", "blocking", lambda c, r: c.get("risk_free")),
    Dimension("period_data", "data", "blocking", _period_inputs),       # explainers: see _explain
    Dimension("dataset", "data", "blocking", lambda c, r: r.dataset_hash if r.dataset_hash else UNKNOWN,
              ("period_data", "window_requested", "assets", "frequency", "price_basis", "currency", "benchmark", "risk_free",
               "execution_rules", "availability_rule")),     # + warmup / warmup_history only when period_data is equal
    Dimension("data_evidence", "data", "info", lambda c, r: _evidence_records(r),
              ("window_requested", "assets", "frequency", "price_basis", "execution_rules")),
    Dimension("knowledge", "data", "blocking", _knowledge),
    Dimension("knowledge_instant", "data", "info", _knowledge_instant),
    Dimension("engine_version", "execution", "blocking", lambda c, r: r.engine_version or UNKNOWN),
    Dimension("samples", "execution", "caveat", lambda c, r: c.get("out_of_sample_start")),
    Dimension("risk_report", "execution", "info", lambda c, r: c.get("risk")),
    Dimension("other_config", "execution", "blocking", _other),
    # B4.2a (P3, appended last: a pure addition to every comparison payload): the allocation method and its parameters - the
    # thing an allocator comparison compares, in its own class, shown and never blocking (like strategy in the other study)
    Dimension("allocator", "allocation", "info", lambda c, r: c.get("portfolio")),
)
DIMENSION_KEYS = tuple(d.key for d in DIMENSIONS)


def _canon(v) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), default=str)


def _digest(v) -> str:
    return hashlib.sha256(_canon(v).encode()).hexdigest()[:16]


def _differing_fields(values: list) -> list[str]:
    """Keys (of dict values) whose value is not the same in every backtest."""
    if not all(isinstance(v, dict) for v in values):
        return []
    keys = sorted(set().union(*[v.keys() for v in values]))
    return [k for k in keys if len({_canon(v.get(k)) for v in values}) > 1]


def _compare(dim: Dimension, extracted: list) -> dict:
    missing = [i for i, v in enumerate(extracted) if v is UNKNOWN]
    known = [v for v in extracted if v is not UNKNOWN]
    differs = len({_canon(v) for v in known}) > 1
    status = "different" if differs else "unknown" if missing else "equal"
    values = [None if v is UNKNOWN else v for v in extracted]
    fields = _differing_fields(known) if differs else []
    if dim.key in ("data_evidence", "period_data"):   # per input: a digest per backtest, the inputs whose content differs
        values = [None if v is UNKNOWN else {"inputs" if dim.key == "period_data" else "assets": len(v), "digest": _digest(v)}
                  for v in extracted]
        if differs and dim.key == "period_data":
            fields = _period_fields(known)
        if differs:
            fields = fields[:MAX_LISTED]
    elif dim.key == "assets" and differs and fields == ["assets"]:
        sets = {_canon(sorted(v["assets"])) for v in known}
        if len(sets) == 1:
            fields = ["assets (same set, different order)"]
    return {"key": dim.key, "class": dim.cls, "effect": dim.effect, "status": status, "values": values,
            "differing_fields": fields, "missing": missing, "explained_by": []}


# inputs read by every backtest whose content differs: only a change of the whole window / reading explains it
PERIOD_CONTENT_EXPLAINERS = ("window_requested", "frequency", "price_basis", "currency", "execution_rules", "availability_rule")
# inputs read by some backtests only (another listing, benchmark, rate, FX leg): explained by the configuration naming them
PERIOD_SET_EXPLAINERS = ("assets", "benchmark", "risk_free", "currency", "window_requested", "frequency")
DATASET_HISTORY_EXPLAINERS = ("warmup", "warmup_history")


def _period_split(known: list[dict]) -> tuple[list[str], list[str]]:
    """(inputs read by every backtest whose content differs, inputs read by only some of them)."""
    common = set.intersection(*[set(v) for v in known])
    union = set.union(*[set(v) for v in known])
    return sorted(k for k in common if len({v[k] for v in known}) > 1), sorted(union - common)


def _period_fields(known: list[dict]) -> list[str]:
    changed, partial = _period_split(known)
    return changed + [f"{k} (not read by every backtest)" for k in partial]


def _allocator_need(c: dict):
    """History bars the allocator of a config needs (``BacktestRunner.warmup_bars``: lookback + 1 when it needs history, else 0);
    UNKNOWN when the stored portfolio no longer validates."""
    from lmf_quant.portfolio.allocators import PortfolioConfig

    p = c.get("portfolio")
    if not p:
        return 0
    try:
        pc = PortfolioConfig.model_validate(p)
    except (ValueError, TypeError):
        return UNKNOWN
    return pc.lookback + 1 if pc.needs_history else 0


def _history_requirement(c: dict, r: RunRecord):
    """The warm-up the runner loads for a config (``BacktestRunner.warmup_bars``): max(strategy warm-up as recorded, allocator
    need, universe longest window + 1); UNKNOWN when a part is not recorded / no longer validates."""
    from lmf_quant.universe.config import UniverseConfig

    sw = _get(r.data_snapshot, "strategy", "warmup_bars")
    need = _allocator_need(c)
    if sw is UNKNOWN or sw is None or need is UNKNOWN:
        return UNKNOWN
    req = max(int(sw), need)
    if c.get("universe"):
        try:
            req = max(req, UniverseConfig.model_validate(c["universe"]).max_window() + 1)
        except (ValueError, TypeError):
            return UNKNOWN
    return req


def history_follows_allocator(configs: list[dict], runs: list[RunRecord]) -> bool:
    """B4.2a audit M1: the allocator explains a ``warmup_history`` difference ONLY when (a) the allocators' own history needs
    differ, (b) so do the warm-up requirements the runner derives from the configs, and (c) every run loaded at least its own
    requirement (its history was complete back to the requirement: a shorter history is a data fact, e.g. a backfill, never
    excused). Otherwise the difference stays an unexplained data difference."""
    needs = [_allocator_need(c) for c in configs]
    reqs = [_history_requirement(c, r) for c, r in zip(configs, runs, strict=True)]
    loaded = [r.data_snapshot.get("warmup_bars_loaded") for r in runs]
    if any(v is UNKNOWN for v in needs + reqs) or any(not isinstance(v, int) or isinstance(v, bool) for v in loaded):
        return False
    return len(set(needs)) > 1 and len(set(reqs)) > 1 and all(lo >= rq for lo, rq in zip(loaded, reqs, strict=True))


def _explain(dims: dict, d: Dimension, extracted: list, history_by_allocator: bool = False) -> tuple[list[str], list[str]]:
    """(explainers that DIFFER, explainers not recorded). Only a difference explains (audit M1)."""
    if d.key == "warmup_history" and not history_by_allocator:
        keys = tuple(k for k in d.explainers if k != "allocator")
        return ([k for k in keys if dims[k]["status"] == "different"], [k for k in keys if dims[k]["status"] == "unknown"])
    if d.key == "period_data":
        changed, _ = _period_split([v for v in extracted if v is not UNKNOWN])
        keys = PERIOD_CONTENT_EXPLAINERS if changed else PERIOD_SET_EXPLAINERS
    elif d.key == "dataset":
        # the dataset hash covers the warm-up history: a warm-up difference explains it only when period_data PROVES the
        # in-period inputs equal (audit H1); unproven, the difference cannot be attributed (a caveat, never "explained")
        proven = dims["period_data"]["status"] == "equal"
        keys = d.explainers + (DATASET_HISTORY_EXPLAINERS if proven else ())
        if not proven and dims["period_data"]["status"] == "unknown" and any(
                dims[k]["status"] != "equal" for k in DATASET_HISTORY_EXPLAINERS):
            return ([k for k in keys if dims[k]["status"] == "different"],
                    [k for k in keys if dims[k]["status"] == "unknown"])
        if not proven and dims["period_data"]["status"] == "unknown":
            keys = tuple(k for k in keys if k != "period_data")    # same warm-up: an unrecorded period_data excuses nothing
    else:
        keys = d.explainers
    return ([k for k in keys if dims[k]["status"] == "different"], [k for k in keys if dims[k]["status"] == "unknown"])


def comparability(runs: list[RunRecord], unrecorded: dict[str, frozenset[int]] | None = None) -> dict:
    """Whether ``runs`` (>= 1) are comparable and, dimension by dimension, why not. The first run is the reference of the
    ``reasons`` text; ``values`` lists every run in order.

    ``unrecorded`` (B4.4 U1, additive; None = exactly the behaviour above): ``{dimension key: indices of the runs that did NOT
    record it}``. Those runs are ``UNKNOWN`` in that dimension instead of the extractor's fallback (a study cell without a data
    snapshot must not be read as ``rules_v0`` or as the frequency's annualization, which are the conventions for OLD BACKTESTS)."""
    if not runs:
        raise ValueError("comparability needs at least one backtest")
    configs = normalized_configs([r.config for r in runs])
    skip = unrecorded or {}
    extracted = {d.key: [UNKNOWN if i in skip.get(d.key, ()) else d.extract(c, r)
                         for i, (c, r) in enumerate(zip(configs, runs, strict=True))] for d in DIMENSIONS}
    dims = {d.key: _compare(d, extracted[d.key]) for d in DIMENSIONS}
    by_allocator = dims["allocator"]["status"] == "different" and history_follows_allocator(configs, runs)
    for d in DIMENSIONS:
        out = dims[d.key]
        out["unattributed"] = []
        if out["status"] == "different":
            out["explained_by"], unknown = _explain(dims, d, extracted[d.key], by_allocator)
            if not out["explained_by"]:
                out["unattributed"] = unknown

    differences: dict[str, list[str]] = {c: [] for c in CLASSES}
    blocking, caveats, reasons = [], [], []
    for d in DIMENSIONS:
        out = dims[d.key]
        if out["status"] == "equal":
            out["reason"] = None
            continue
        if out["status"] == "different":
            differences[d.cls].append(d.key)
            what = f" ({', '.join(out['differing_fields'])})" if out["differing_fields"] else ""
            out["reason"] = f"{d.key} differs{what}"
            if out["explained_by"]:
                out["reason"] += f"; follows from {', '.join(out['explained_by'])}"
            elif out["unattributed"] and d.effect == "blocking":
                # it may follow from a dimension a backtest did not record: never "explained", never silent (audit M1)
                out["reason"] += f"; cannot be attributed ({', '.join(out['unattributed'])} not recorded)"
                caveats.append(d.key)
            elif d.effect == "blocking":
                blocking.append(d.key)
            elif d.effect == "caveat":
                caveats.append(d.key)
            if out["missing"]:
                out["reason"] += f"; not recorded by backtest(s) {', '.join(runs[i].id for i in out['missing'])}"
        else:      # unknown: not recorded by some backtest(s), the others agree
            out["reason"] = f"{d.key} not recorded by backtest(s) {', '.join(runs[i].id for i in out['missing'])}"
            if d.effect in ("blocking", "caveat"):
                caveats.append(d.key)
        if d.effect != "info" or out["status"] == "different":
            reasons.append(out["reason"])
    extra = _history_splice_dimension(configs, runs)        # B4.2b: only when a run declares a splice
    if extra is not None:
        caveats.append(extra["key"])
        reasons.append(extra["reason"])
        if extra["status"] == "different":
            differences[extra["class"]].append(extra["key"])
    verdict = "not_comparable" if blocking else "comparable_with_caveats" if caveats else "comparable"
    return {"ids": [r.id for r in runs], "reference": runs[0].id, "comparable": not blocking, "verdict": verdict,
            "blocking": blocking, "caveats": caveats, "differences": differences, "reasons": reasons,
            "dimensions": [dims[k] for k in DIMENSION_KEYS] + ([extra] if extra is not None else [])}


def _history_splice_dimension(configs: list[dict], runs: list[RunRecord]) -> dict | None:
    """B4.2b (SY2): a caveat whenever a compared run's history before a cut is a declared proxy's
    (``config.history_splices``), equal or not across the runs; None - and the payload exactly as before - when no run
    declares one. A DIFFERENCE of splices is also a difference of ``other_config`` (blocking), as any configuration
    difference."""
    values = []
    for c in configs:
        sp = c.get("history_splices") or None
        values.append(None if sp is None else {k: {f: (v or {}).get(f) for f in ("proxy", "cut_date", "annual_drag")}
                                               for k, v in sorted(sp.items())})
    if not any(values):
        return None
    differs = len({_canon(v) for v in values}) > 1
    which = ", ".join(r.id for r, v in zip(runs, values, strict=True) if v)
    return {"key": "history_splice", "class": "data", "effect": "caveat", "status": "different" if differs else "equal",
            "values": values, "differing_fields": [], "missing": [], "explained_by": [], "unattributed": [],
            "reason": (f"history_splice: backtest(s) {which} use a declared proxy's returns before a cut date (spliced "
                       "history, not the asset's own)" + ("; the splices differ" if differs else ""))}


# --- series ----------------------------------------------------------------------------------------------------------

def _num(v) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _list(s: pd.Series, dates: pd.DatetimeIndex) -> list[float | None]:
    return [_num(v) for v in s.reindex(dates).to_numpy()]


def common_window(frames: list[pd.DataFrame]) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """``(max first bar, min last bar)``, or None when a backtest has no bar or the windows do not overlap."""
    if not frames or any(len(f) == 0 for f in frames):
        return None
    start, end = max(f.index[0] for f in frames), min(f.index[-1] for f in frames)
    return (start, end) if start <= end else None


def _within(f: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DataFrame:
    return f[(f.index >= lo) & (f.index <= hi)]


def aligned_series(frames: list[pd.DataFrame]) -> dict | None:
    """Series of every backtest on the union of their bar instants inside the common window (null where a backtest has no
    bar; nothing filled). None when there is no common window."""
    w = common_window(frames)
    if w is None:
        return None
    slices = [_within(f, *w) for f in frames]
    dates = pd.DatetimeIndex(sorted(set().union(*[set(s.index) for s in slices])))
    out = {"dates": [d.isoformat() for d in dates], "equity": [], "drawdown": [], "net_exposure": [],
           "gross_exposure": [], "turnover": []}
    for s in slices:
        eq = s["equity"]
        base = eq.iloc[0]
        rebased = eq / base if math.isfinite(base) and base > 0 else eq * np.nan
        out["equity"].append(_list(rebased, dates))
        out["drawdown"].append(_list(drawdown_series(eq), dates))
        for col in ("net_exposure", "gross_exposure", "turnover"):
            out[col].append(_list(s[col], dates) if col in s else [None] * len(dates))
    return out


def _scalar(v):
    if isinstance(v, bool | np.bool_):
        return bool(v)
    if isinstance(v, int | np.integer):
        return int(v)
    if isinstance(v, float | np.floating):
        return _num(v)
    return v


def _clean(d: dict) -> dict:
    """JSON-safe: NaN / inf -> None, numpy scalars -> Python (an integer stays an integer)."""
    return {k: _scalar(v) for k, v in d.items()}


def window_metrics(f: pd.DataFrame, ppy: float) -> dict:
    """Metrics of a (common-window) slice: ``performance_metrics`` on equity / risk-free, plus turnover and exposure as
    ``build_report`` computes them (turnover summed over the slice's bars / years)."""
    pm = performance_metrics(f["equity"], ppy, f["risk_free"]) if len(f) else {}
    out = {k: pm.get(k) for k in WINDOW_METRICS}
    years = pm.get("years") or 0
    out["observations"] = max(len(f) - 1, 0)
    out["annual_turnover"] = _num(f["turnover"].sum() / years) if years > 0 and "turnover" in f else None
    out["average_exposure"] = _num(f["gross_exposure"].mean()) if len(f) and "gross_exposure" in f else None
    out["time_in_market"] = _num(float((f["gross_exposure"] > 1e-9).mean())) if len(f) and "gross_exposure" in f else None
    return _clean(out)


def subperiods(start: pd.Timestamp, end: pd.Timestamp) -> dict[str, list[tuple[str, pd.Timestamp, pd.Timestamp]]]:
    """Calendar years (UTC) and the two halves of ``[start, end]`` (split at the calendar midpoint: H1 = [start, mid),
    H2 = [mid, end])."""
    tz = start.tz
    yearly = []
    for y in range(start.year, end.year + 1):
        lo = max(start, pd.Timestamp(year=y, month=1, day=1, tz=tz))
        hi = min(end, pd.Timestamp(year=y + 1, month=1, day=1, tz=tz) - pd.Timedelta(1, "ns"))
        yearly.append((str(y), lo, hi))
    mid = start + (end - start) / 2
    return {"yearly": yearly, "halves": [("H1", start, mid - pd.Timedelta(1, "ns")), ("H2", mid, end)]}


def anchored(f: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp, window_start: pd.Timestamp) -> pd.DataFrame:
    """Bars of ``[lo, hi]`` preceded by the last bar before ``lo`` that is still inside the common window (the subperiod's
    returns start from it, like the out-of-sample sample starts from the last in-sample value)."""
    inside = f[(f.index >= lo) & (f.index <= hi)]
    before = f[(f.index >= window_start) & (f.index < lo)]
    return pd.concat([before.iloc[-1:], inside]) if len(before) else inside


def subperiod_stability(frames: list[pd.DataFrame], ppys: list[float]) -> dict | None:
    """Return, volatility, Sharpe and max drawdown per subperiod of the common window, per backtest (same order)."""
    w = common_window(frames)
    if w is None:
        return None
    slices = [_within(f, *w) for f in frames]
    out = {}
    for kind, periods in subperiods(*w).items():
        rows = []
        for label, lo, hi in periods:
            values = []
            for s, ppy in zip(slices, ppys, strict=True):
                part = anchored(s, lo, hi, w[0])
                pm = performance_metrics(part["equity"], ppy, part["risk_free"]) if len(part) >= 2 else {}
                values.append(_clean({**{k: pm.get(k) for k in SUBPERIOD_METRICS},
                                      "observations": max(len(part) - 1, 0),
                                      "first_bar": part.index[0].isoformat() if len(part) else None,
                                      "last_bar": part.index[-1].isoformat() if len(part) else None}))
            rows.append({"label": label, "start": lo.isoformat(), "end": hi.isoformat(), "values": values})
        out[kind] = rows
    return out


@dataclass
class ComparedRun:
    """A stored backtest as the comparison payload reads it."""

    record: RunRecord
    timeseries: pd.DataFrame          # stored columns, UTC index (equity, drawdown, exposures, turnover, risk_free)
    ppy: float
    stored_metrics: dict              # strategy / full, as recorded
    name: str | None = None
    created_at: str | None = None
    config_hash: str | None = None
    stored_all: dict = field(default_factory=dict)    # every stored scope / sample ({scope: {sample: metrics}})


def _scalars(m: dict | None) -> dict | None:
    """The scalar metrics of a stored block (lists / dicts such as the drawdown episodes left out); None when absent."""
    if not m:
        return None
    return _clean({k: v for k, v in m.items() if not isinstance(v, list | dict)})


def _dim(comp: dict, key: str) -> dict:
    return next(d for d in comp["dimensions"] if d["key"] == key)


def samples_block(runs: list[ComparedRun], comp: dict) -> dict:
    """Stored metrics per sample (full / in_sample / out_of_sample) - only when every backtest has the same
    ``out_of_sample_start`` (the ``samples`` dimension is equal); else the reason (audit M2)."""
    d = _dim(comp, "samples")
    if d["status"] != "equal":
        return {"status": "not_comparable", "reason": d["reason"], "out_of_sample_start": d["values"]}
    oos = d["values"][0]
    out = {"status": "ok", "out_of_sample_start": oos,
           "full": [_scalars(r.stored_all.get("strategy", {}).get("full")) for r in runs]}
    for sample in ("in_sample", "out_of_sample"):
        out[sample] = [_scalars(r.stored_all.get("strategy", {}).get(sample)) for r in runs] if oos else None
    return out


def relative_block(runs: list[ComparedRun], comp: dict, w, samples: dict) -> dict:
    """Benchmark-relative metrics - only when every backtest has the same benchmark (the ``benchmark`` dimension is equal):
    the stored ``relative`` blocks (per sample, in / out of sample only when ``samples`` is ok) and, on the common window,
    ``analytics.performance._versus`` on the stored ``benchmark_equity`` (the computation of ``build_report``)."""
    d = _dim(comp, "benchmark")
    if d["status"] != "equal":
        return {"status": "not_comparable", "reason": d["reason"]}
    code = (d["values"][0] or {}).get("benchmark")
    if not code:
        return {"status": "no_benchmark"}
    shown = ["full"] + (["in_sample", "out_of_sample"] if samples.get("status") == "ok" and samples.get("out_of_sample_start")
                        else [])
    stored = {sample: [_scalars(r.stored_all.get("relative", {}).get(sample)) for r in runs] for sample in shown}
    common = None
    if w is not None:
        common = []
        for r in runs:
            f = _within(r.timeseries, *w)
            bench = f["benchmark_equity"].dropna() if "benchmark_equity" in f else pd.Series(dtype="float64")
            if len(bench) < 2:
                common.append(None)
                continue
            bm, rel = _versus(f["equity"], f["benchmark_equity"], window_metrics(f, r.ppy), r.ppy, f["risk_free"])
            common.append({"benchmark": _clean({k: bm.get(k) for k in WINDOW_METRICS}), "relative": _clean(rel)})
    return {"status": "ok", "benchmark": code, "stored": stored, "common_window": common}


def comparison_payload(runs: list[ComparedRun]) -> dict:
    """The read-only comparison of stored backtests: comparability, aligned series, metrics, trades, stability."""
    frames = [r.timeseries for r in runs]
    w = common_window(frames)
    backtests = []
    for r in runs:
        c = r.record.config
        backtests.append({"id": r.record.id, "name": r.name, "strategy": c.get("strategy"),
                          "parameters": c.get("parameters"), "created_at": r.created_at, "config_hash": r.config_hash,
                          "dataset_hash": r.record.dataset_hash, "engine_version": r.record.engine_version,
                          "periods_per_year": r.ppy,
                          "window": {"start_date": c.get("start_date"), "end_date": c.get("end_date"),
                                     "first_bar": r.record.first_bar, "last_bar": r.record.last_bar,
                                     "bars": r.record.bars}})
    common = None
    if w is not None:
        common = {"start": w[0].isoformat(), "end": w[1].isoformat(),
                  "bars": [int(((r.timeseries.index >= w[0]) & (r.timeseries.index <= w[1])).sum()) for r in runs]}
    comp = comparability([r.record for r in runs])
    samples = samples_block(runs, comp)
    return {
        "ids": [r.record.id for r in runs],
        "backtests": backtests,
        "comparability": comp,
        "common_window": common,
        "series": aligned_series(frames),
        "metrics": {"full": [_clean({k: r.stored_metrics.get(k) for k in FULL_METRICS}) for r in runs],
                    "common_window": None if w is None else [window_metrics(_within(r.timeseries, *w), r.ppy)
                                                             for r in runs],
                    "samples": samples, "relative": relative_block(runs, comp, w, samples)},
        "trades": [_clean({k: r.stored_metrics.get(k) for k in TRADE_METRICS}) for r in runs],
        "stability": subperiod_stability(frames, [r.ppy for r in runs]),
        "note": "Values side by side; no ranking or score is computed.",
    }
