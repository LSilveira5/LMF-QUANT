"""B4 F0.2: data tier, licence and version traceability of an experiment (and of a backtest's sources).

Everything here is READ-ONLY and INFORMATIONAL: it is computed at read time from what the run recorded (the backtest
and its ``data_snapshot``, the research run, the dataset snapshot manifest) and is in no hash (``spec_hash``,
``config_hash``, ``dataset_hash``) nor in the compared results of a reproduction. No migration, nothing is stored.

Licence statuses are shown EXACTLY as ``data/licensing.py`` records them. A status is never translated into an approval:
``permitted`` means the reviewed terms allow the use; ``academic_use_assumed`` is an assumption pending written
confirmation; ``accepted_risk_internal`` is a risk the LMF accepted; ``not_reviewed`` / ``per_series`` / a provider
absent from the table are NOT reviewed. This module changes no status.
"""

from __future__ import annotations

from datetime import date

from sqlalchemy.orm import Session

from lmf_quant.data.attribute_pit import PIT_WARNING_CODES
from lmf_quant.data.data_tier import (
    DATA_WARNING_CODES,
    EXPLORATORY_WARNING_CODES,
    NOT_IN_LICENCE_TABLE,
    UNREVIEWED_STATUSES,
    data_tier_of_backtest,
    data_tier_of_providers,
    merge_warnings,
    reference_resolver,
)
from lmf_quant.data.licensing import EXPLORATORY_STATUSES, license_info
from lmf_quant.data.snapshots import SnapshotError, manifest_execution_rules
from lmf_quant.database.models import Backtest, DatasetSnapshot, ResearchRun

PROVENANCE_VERSION = 1
TERMS_CHARS = 240

# warnings that restrict how the result may be read (the two the user asked to see by name come first)
RESTRICTION_FLAGS = ("attributes_not_pit", "event_knowledge_text_tier")
_COVERAGE = frozenset({
    "asset_no_data_in_period", "data_ends", "delisted", "late_data_start", "factor_coverage", "fx_coverage",
    "fx_stale_tail", "fx_staleness", "risk_free_coverage", "risk_free_tail", "synthetic_series_ends", "warmup",
    "futures_chain_gap", "futures_after_last_trade", "universe_empty", "universe_candidate_unresolved",
    "universe_attribute_missing", "universe_members_not_candidates", "close_only_history", "close_only_volume_unknown",
    "calendar_unavailable", "calendar_library_bound", "calendar_low_confidence", "source_backfill",
    "source_backfill_refused", "source_backfill_stale", "source_backfill_unavailable", "source_backfill_boundary_open",
    "backfill_volume_unavailable", "complemented"})
_QUALITY = frozenset({
    "data_quality", "data_quality_grave", "series_discontinuity", "source_discrepancy", "raw_prices", "fund_quota",
    "bar_instants_fallback", "unsupported_corporate_action", "corporate_action_reconciliation",
    "possible_duplicate_corporate_action", "duplicate_corporate_action_in_bars", "br_unadjusted_event_in_window",
    "br_event_unconfirmed", "br_event_not_confirmed", "br_event_not_applied", "br_marker_without_yahoo_event",
    "dividend_payment_date_anomaly", "dividend_payment_date_missing", "cn_return_outside_price_limit",
    "tw_return_outside_price_limit", "model_prices", "synthetic_fixed_income", "synthetic_benchmark"})
_RESTRICTION = (EXPLORATORY_WARNING_CODES | frozenset(RESTRICTION_FLAGS)
                | frozenset({"event_knowledge_after_ex", "market_rules_not_modelled", "universe_survivorship",
                             "fx_onshore_proxy_for_offshore_rmb", "strategy_changed",
                             "strategy_implementation_diverged", "history_splice"}))


def warning_category(code: str | None) -> str | None:
    """``restriction`` | ``coverage`` | ``quality`` for a data warning; None for any other (run diagnostics)."""
    if code in _RESTRICTION:
        return "restriction"
    if code in _COVERAGE:
        return "coverage"
    if code in _QUALITY or code in DATA_WARNING_CODES:
        return "quality"
    return None


def source_license(provider_code: str) -> dict:
    """The licence record of one source, summarised: the EXACT recorded ``status`` (``not_in_licence_table`` when the
    provider is absent from ``data/licensing.py``), ``confidence`` when the record carries one (``CONFIRMED`` ...), the
    review date and the terms cut to ``TERMS_CHARS``. ``reviewed`` is False for the statuses whose terms were not
    reviewed; it says nothing about approval."""
    info = license_info(provider_code)
    if info is None:
        return {"provider": provider_code, "in_table": False, "status": NOT_IN_LICENCE_TABLE, "confidence": None,
                "checked": None, "terms": None, "reviewed": False, "exploratory": False}
    terms = " ".join(str(info.get("terms") or "").split())
    if len(terms) > TERMS_CHARS:
        terms = terms[:TERMS_CHARS - 1].rstrip() + "…"
    return {"provider": provider_code, "in_table": True, "status": info["status"], "confidence": info.get("confidence"),
            "checked": info.get("checked"), "terms": terms or None, "reviewed": info["status"] not in UNREVIEWED_STATUSES,
            "exploratory": info["status"] in EXPLORATORY_STATUSES}


def source_licenses(providers) -> list[dict]:
    return [source_license(p) for p in sorted({str(p) for p in providers if p})]


def classify_warnings(warnings: list[dict] | None) -> tuple[list[dict], int]:
    """(data warnings with their ``category``, count of the other run diagnostics left out)."""
    out, other = [], 0
    for w in warnings or []:
        category = warning_category(w.get("code"))
        if category is None:
            other += 1
        else:
            out.append({"level": w.get("level"), "code": w.get("code"), "message": w.get("message"),
                        "category": category, **{k: w[k] for k in ("rows", "context") if k in w}})
    order = {"restriction": 0, "coverage": 1, "quality": 2}
    out.sort(key=lambda w: (w["code"] not in RESTRICTION_FLAGS, order[w["category"]]))
    return out, other


def _manifest_providers(manifest: dict | None) -> set[str]:
    """Provider codes the dataset snapshot recorded: bars, series observations, fundamentals regulators."""
    found: set[str] = set()
    for item in (manifest or {}).get("items") or []:
        if item.get("provider"):
            found.add(str(item["provider"]))
        for reg, rows in (item.get("rows_by_regulator") or {}).items():
            if rows:
                found.add(str(reg).lower())
        value = item.get("value")
        if item.get("type") == "ref" and isinstance(value, dict):       # series:CODE / asset:SYM@period references
            asset = value.get("asset")
            code = value.get("provider_code") or (asset.get("provider_code") if isinstance(asset, dict) else None)
            if code:
                found.add(str(code))
    return found


def _strategy_block(identity: dict | None) -> dict | None:
    if not identity:
        return None
    return {k: identity.get(k) for k in ("code", "version", "source_hash", "implementation_hash",
                                         "implementation_scheme")}


def backtest_data_tier(session: Session | None, bt: Backtest) -> dict | None:
    """Recorded tier, or one derived from an older snapshot; unrecorded reference providers (asset benchmarks before
    2026-10-09, risk factors) are resolved from the run's dataset snapshot, else the database (``reference_resolver``),
    else counted as ``provider_unknown`` (exploratory). (Moved here from the backtests router: B4 F0.2 audit L6.)"""
    if session is None:
        return data_tier_of_backtest(bt.config, bt.data_snapshot)
    cfg = bt.config or {}
    try:
        period = (date.fromisoformat(str(cfg["start_date"])), date.fromisoformat(str(cfg["end_date"])))
    except (KeyError, ValueError):
        period = None
    return data_tier_of_backtest(cfg, bt.data_snapshot, reference_resolver(session, bt.id, period))


def backtest_source_providers(tier: dict | None, data_snapshot: dict | None) -> list[str]:
    """Providers of a backtest as the LICENCE view needs them: the tier's (bars, asset references) plus those of the
    SERIES the run read - the risk-free rate, the benchmark, extra benchmarks and risk factors recorded in
    ``data_snapshot`` - which the tier does not count (they are not price bars). The tier itself is not changed."""
    found = set((tier or {}).get("providers") or [])
    snap = data_snapshot or {}
    refs = [snap.get("risk_free"), snap.get("benchmark"), *(snap.get("extra_benchmarks") or {}).values(),
            *(snap.get("risk_factors") or {}).values()]
    for r in refs:
        if isinstance(r, dict) and r.get("provider"):
            found.add(str(r["provider"]))
    return sorted(found)


def experiment_provenance(session: Session, exp) -> dict:
    """Tier, sources with their licence, strategy version/hash, execution rules, dataset identity and the coverage /
    quality / restriction warnings of one experiment, whatever its study. Never raises for missing parts: an experiment
    that has not run (or failed before recording) says ``tier_origin: unavailable``."""
    from lmf_quant.services.experiments import STRATEGY_KEY, STUDIES_RUNNING_THE_STRATEGY

    snap = session.get(DatasetSnapshot, exp.dataset_snapshot_id) if exp.dataset_snapshot_id else None
    manifest = snap.manifest if snap is not None else None
    bt = session.get(Backtest, exp.backtest_id) if exp.backtest_id else None
    run = session.get(ResearchRun, exp.research_run_id) if exp.research_run_id else None
    result = (run.result or {}) if run is not None else {}
    shown = ((exp.results or {}).get("display") or {})

    tier = None
    if bt is not None:
        tier = backtest_data_tier(session, bt)
    elif run is not None and result.get("data_tier"):
        tier = result["data_tier"]
    elif exp.study == "fundamentals" and exp.status == "succeeded":
        tier = data_tier_of_providers(_manifest_providers(manifest))
    if tier is not None and "unreviewed_providers" not in tier:
        tier = {**tier, "unreviewed_providers": data_tier_of_providers(tier.get("providers") or [])["unreviewed_providers"]}
    origin = "unavailable" if tier is None else ("derived" if tier.get("derived") else "recorded")

    providers = set((tier or {}).get("providers") or []) | _manifest_providers(manifest)

    identity = None
    if exp.study in STUDIES_RUNNING_THE_STRATEGY:
        identity = (exp.resolved or {}).get(STRATEGY_KEY) or ((bt.data_snapshot or {}).get("strategy") if bt else None)

    rules = None
    if exp.study != "fundamentals":
        if bt is not None and (bt.data_snapshot or {}).get("execution_rules"):
            rules = bt.data_snapshot["execution_rules"].get("version")
        elif manifest is not None:
            try:
                rules = manifest_execution_rules(manifest)
            except SnapshotError:
                rules = None

    # B4.0.2: the experiment's point-in-time warnings (all four codes, with their context) come first, so the entry that
    # carries the context is the one kept when the run's own warning says the same
    warnings = merge_warnings(*[shown.get(code) for code in sorted(PIT_WARNING_CODES)],
                              bt.warnings if bt is not None else None, result.get("warnings"))
    data_warnings, other = classify_warnings(warnings)
    codes = {w["code"] for w in data_warnings}
    hashes = sorted({h for h in [((exp.results or {}).get("backtest") or {}).get("dataset_hash"),
                                 result.get("dataset_hash"), *(result.get("dataset_hashes") or [])] if h})
    return {"version": PROVENANCE_VERSION, "study": exp.study, "data_tier": tier, "tier_origin": origin,
            "sources": source_licenses(providers), "strategy": _strategy_block(identity), "execution_rules": rules,
            "engine_version": exp.engine_version,
            "dataset": {"snapshot_id": exp.dataset_snapshot_id, "snapshot_format": (manifest or {}).get("format"),
                        "dataset_hashes": hashes},
            "warnings": data_warnings, "other_warning_count": other,
            "restrictions": {flag: flag in codes for flag in RESTRICTION_FLAGS}}


def provenance_rows(blocks: list[dict]) -> list[dict]:
    """The same blocks as comparable rows (``key``, ``values`` per experiment, ``differs``): side by side, no ordering."""
    def flat(b: dict) -> dict:
        tier = b.get("data_tier") or {}
        row = {"data_tier": tier.get("tier") or "unavailable", "data_tier_origin": b["tier_origin"],
               "exploratory_providers": ", ".join(tier.get("exploratory_providers") or []) or "-",
               "execution_rules": b.get("execution_rules"),
               "strategy.version": (b.get("strategy") or {}).get("version"),
               "strategy.implementation_hash": (b.get("strategy") or {}).get("implementation_hash"),
               "dataset.snapshot_id": b["dataset"]["snapshot_id"],
               "attributes_not_pit": b["restrictions"]["attributes_not_pit"],
               "event_knowledge_text_tier": b["restrictions"]["event_knowledge_text_tier"],
               "warnings.coverage": sum(w["category"] == "coverage" for w in b["warnings"]),
               "warnings.quality": sum(w["category"] == "quality" for w in b["warnings"]),
               "warnings.restriction": sum(w["category"] == "restriction" for w in b["warnings"])}
        for s in b["sources"]:
            row[f"license.{s['provider']}"] = s["status"] + (f" ({s['confidence']})" if s.get("confidence") else "")
        return row

    flats = [flat(b) for b in blocks]
    keys = list(dict.fromkeys(k for f in flats for k in f))
    out = []
    for k in keys:
        vals = [f.get(k) for f in flats]
        out.append({"key": k, "values": vals, "differs": any(v != vals[0] for v in vals)})
    return out
