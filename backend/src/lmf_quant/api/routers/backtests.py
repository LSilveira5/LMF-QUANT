import io
import json
import math
import zipfile
from datetime import date
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy import String, case, cast, delete, func, select
from sqlalchemy.orm import Session

from lmf_quant.analytics.charts import chart_payload
from lmf_quant.analytics.comparison import ComparedRun, RunRecord, comparability, comparison_payload
from lmf_quant.api.schemas import BacktestDetail, BacktestSummary, CompareRequest, ComparisonRequest
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.annualization import stored_periods_per_year
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.data.availability import BY_DATE_V0
from lmf_quant.services import org
from lmf_quant.services import tax as tax_svc
from lmf_quant.services.provenance import backtest_data_tier, backtest_source_providers, source_licenses
from lmf_quant.database.models import (
    Backtest,
    BacktestMetrics,
    BacktestOrder,
    BacktestPosition,
    BacktestTimeseries,
    BacktestTrade,
)
from lmf_quant.database.session import get_session
from lmf_quant.risk.fixed_income import portfolio_rate_risk
from lmf_quant.strategies.identity import compare_identities, divergence_note

router = APIRouter(prefix="/backtests", tags=["backtests"])
EXTRA_PREFIX = "benchmark_equity:"   # timeseries columns of the extra benchmarks

HEADLINE = ["total_return", "cagr", "annualized_volatility", "sharpe", "sortino", "max_drawdown",
            "calmar", "number_of_trades"]


# --- loaders -------------------------------------------------------------------------------

def _get(session: Session, backtest_id: UUID) -> Backtest:
    bt = session.get(Backtest, backtest_id)
    if bt is None:
        raise NotFoundError(f"Backtest {backtest_id} not found")
    return bt


# B4.0.3: the order the runner writes the metrics (``analytics.performance.build_report``, then ``risk``): the table has no
# insertion id, and without an ORDER BY the served / exported key order followed the physical rows (moved by an UPDATE / VACUUM)
_SCOPE_ORDER = {"strategy": 0, "benchmark": 1, "relative": 2, "benchmarks": 3, "risk": 4}
_SAMPLE_ORDER = {"full": 0, "in_sample": 1, "out_of_sample": 2}


def _metrics(session: Session, bt_id: UUID) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    order = (case(_SCOPE_ORDER, value=BacktestMetrics.scope, else_=len(_SCOPE_ORDER)),
             case(_SAMPLE_ORDER, value=BacktestMetrics.sample, else_=len(_SAMPLE_ORDER)),
             BacktestMetrics.scope, BacktestMetrics.sample)      # total: the primary key closes any unknown label
    for m in session.scalars(select(BacktestMetrics).where(BacktestMetrics.backtest_id == bt_id).order_by(*order)):
        out.setdefault(m.scope, {})[m.sample] = m.metrics
    return out


def _timeseries(session: Session, bt_id: UUID) -> pd.DataFrame:
    rows = session.execute(
        select(BacktestTimeseries).where(BacktestTimeseries.backtest_id == bt_id).order_by(BacktestTimeseries.ts)
    ).scalars().all()
    cols = ["equity", "cash", "gross_exposure", "net_exposure", "leverage", "drawdown",
            "benchmark_equity", "turnover", "risk_free"]
    # B4.3: a run with no stored rows gets an EMPTY UTC index (a tz-naive empty index made tz_convert below raise); with rows
    # the index is built exactly as before
    index = pd.DatetimeIndex([r.ts for r in rows], name="ts") if rows else pd.DatetimeIndex([], tz="UTC", name="ts")
    df = pd.DataFrame([{c: getattr(r, c) for c in cols} for r in rows], index=index, columns=cols)
    extra = pd.DataFrame([r.extra_benchmarks or {} for r in rows], index=index)
    df = pd.concat([df, extra.add_prefix(EXTRA_PREFIX)], axis=1)
    recv = [r.income_receivable for r in rows]
    if any(v is not None for v in recv):          # rules_v7 runs only: equity = cash + positions + receivable
        df["income_receivable"] = recv
    df.index = df.index.tz_convert("UTC")
    return df.astype(float)


def _rows(session: Session, model, bt_id: UUID, order_by) -> list[dict]:
    cols = [c.name for c in model.__table__.columns if c.name not in ("backtest_id",)]
    # B4.0.3: total order. Many rows share a timestamp and Postgres' sort is not stable, so without the
    # tie-breaker the list followed the physical row order; ``id`` is the engine's insertion order
    items = session.scalars(select(model).where(model.backtest_id == bt_id).order_by(order_by, model.id)).all()
    return [{c: getattr(i, c) for c in cols} for i in items]


def _summary(bt: Backtest, metrics: dict | None, session: Session | None = None) -> BacktestSummary:
    cfg = bt.config
    full = (metrics or {}).get("strategy", {}).get("full", {})
    return BacktestSummary(
        id=bt.id, name=bt.name, status=bt.status, strategy=cfg["strategy"], assets=cfg["assets"],
        start_date=cfg["start_date"], end_date=cfg["end_date"], frequency=cfg["frequency"],
        created_at=bt.created_at, engine_version=bt.engine_version, duration_ms=bt.duration_ms,
        headline={k: full.get(k) for k in HEADLINE},
        data_tier_level=(backtest_data_tier(session, bt) or {}).get("tier"),
    )


def _detail(session: Session, bt: Backtest) -> BacktestDetail:
    metrics = _metrics(session, bt.id)
    s = _summary(bt, metrics, session)
    tier = backtest_data_tier(session, bt)
    return BacktestDetail(
        **s.model_dump(), config=bt.config, config_hash=bt.config_hash, dataset_hash=bt.dataset_hash,
        app_version=bt.app_version, execution_model=bt.execution_model,
        data_snapshot=bt.data_snapshot, warnings=bt.warnings, metrics=metrics,
        data_tier=tier, source_licenses=source_licenses(backtest_source_providers(tier, bt.data_snapshot)),
    )


# --- endpoints -----------------------------------------------------------------------------

@router.post("", response_model=BacktestDetail, status_code=201)
def run_backtest(config: BacktestConfig, session: Session = Depends(get_session)):
    """Run and persist a backtest. The request body is the complete, reproducible configuration.
    ``commission`` and ``slippage`` are required (use 0 explicitly to model free trading)."""
    out = BacktestRunner(session).run(config)
    session.commit()  # visible to the client's next request before the response is sent
    return _detail(session, out.backtest)


@router.get("", response_model=list[BacktestSummary])
def list_backtests(limit: int = Query(100, le=500), tag: str | None = None, project_id: int | None = None,
                   favorite: bool | None = None, session: Session = Depends(get_session)):
    q = select(Backtest).order_by(Backtest.created_at.desc())
    if (u3 := org.filter_clause("backtest", cast(Backtest.id, String), tag, project_id, favorite)) is not None:
        q = q.where(u3)              # B4.4 U3 filters (additive; absent = the previous query)
    bts = session.scalars(q.limit(limit)).all()
    heads = {}
    if bts:
        for m in session.scalars(select(BacktestMetrics).where(
                BacktestMetrics.backtest_id.in_([b.id for b in bts]),
                BacktestMetrics.scope == "strategy", BacktestMetrics.sample == "full")):
            heads[m.backtest_id] = {"strategy": {"full": m.metrics}}
    return [_summary(b, heads.get(b.id), session) for b in bts]


def _provenance_of(session: Session, bt: Backtest) -> dict:
    """B4 F0.2: what a comparison column needs to be read honestly (informational; no metric changes): the data tier, the
    licence of each source as recorded, the strategy version / implementation hash and the execution rules."""
    tier = backtest_data_tier(session, bt)
    strategy = (bt.data_snapshot or {}).get("strategy") or {}
    return {"data_tier_level": (tier or {}).get("tier"), "data_tier": tier,
            "source_licenses": source_licenses(backtest_source_providers(tier, bt.data_snapshot)),
            "strategy_version": strategy.get("version"), "strategy_implementation_hash": strategy.get("implementation_hash"),
            "execution_rules": ((bt.data_snapshot or {}).get("execution_rules") or {}).get("version")}


def _bar_span(session: Session, bt_id: UUID) -> tuple[pd.DatetimeIndex, int]:
    """First and last stored bar (a 2-element index, or empty) - what comparability needs without loading the series."""
    lo, hi, n = session.execute(select(func.min(BacktestTimeseries.ts), func.max(BacktestTimeseries.ts),
                                       func.count()).where(BacktestTimeseries.backtest_id == bt_id)).one()
    return pd.DatetimeIndex([lo, hi]).tz_convert("UTC") if n else pd.DatetimeIndex([], tz="UTC"), int(n)


def _record(session: Session, bt: Backtest) -> RunRecord:
    span, n = _bar_span(session, bt.id)
    return RunRecord(str(bt.id), bt.config, bt.data_snapshot or {}, bt.dataset_hash, bt.engine_version,
                     span[0].isoformat() if n else None, span[-1].isoformat() if n else None, n)


def comparison_of(session: Session, ids: list[UUID]) -> dict:
    """B4.1.5 S5a: comparability + aligned series + metrics + stability of stored backtests (read-only)."""
    if len(set(ids)) != len(ids):
        raise ValidationError("Each backtest can be compared once: the ids must be distinct.")
    runs = []
    for bt_id in ids:
        bt = _get(session, bt_id)
        ts = _timeseries(session, bt.id)
        stored = _metrics(session, bt.id)
        runs.append(ComparedRun(
            record=RunRecord.of(bt.id, bt.config, bt.data_snapshot, bt.dataset_hash, bt.engine_version, ts.index),
            timeseries=ts, ppy=stored_periods_per_year(bt.config, bt.data_snapshot),
            stored_metrics=stored.get("strategy", {}).get("full", {}), stored_all=stored,
            name=bt.name, created_at=bt.created_at.isoformat() if bt.created_at else None, config_hash=bt.config_hash))
    return comparison_payload(runs)


@router.post("/comparison")
def comparison(body: ComparisonRequest, session: Session = Depends(get_session)):
    """B4.1.5 S5a: whether the backtests are comparable (dimension by dimension, each difference classified as strategy /
    data / execution), their series on the common window (equity rebased, drawdown, exposure, turnover), metrics side by
    side (as stored and on the common window), trade summary and stability by subperiod. Read-only. No ranking."""
    return comparison_of(session, body.ids)


@router.post("/compare")
def compare(body: CompareRequest, session: Session = Depends(get_session)):
    """Side-by-side metrics. No ranking or score is computed: results are shown as they are.
    B4.1.5 (additive): ``comparability`` - the verdict of ``POST /backtests/comparison`` for the same ids."""
    columns, records = [], []
    for bt_id in body.ids:
        bt = _get(session, bt_id)
        records.append(_record(session, bt))
        m = _metrics(session, bt.id)
        if body.sample not in m.get("strategy", {}):
            raise ValidationError(f"Backtest {bt_id} has no '{body.sample}' sample")
        columns.append({"id": str(bt.id), "name": bt.name or bt.config["strategy"],
                        "strategy": bt.config["strategy"], "parameters": bt.config["parameters"],
                        "assets": bt.config["assets"], "metrics": m["strategy"][body.sample],
                        "relative": m.get("relative", {}).get(body.sample),
                        **_provenance_of(session, bt)})
    return {"sample": body.sample, "columns": columns, "comparability": comparability(records)}


@router.get("/{backtest_id}", response_model=BacktestDetail)
def get_backtest(backtest_id: UUID, session: Session = Depends(get_session)):
    return _detail(session, _get(session, backtest_id))


@router.delete("/{backtest_id}", status_code=204)
def delete_backtest(backtest_id: UUID, session: Session = Depends(get_session)):
    _get(session, backtest_id)
    session.execute(delete(Backtest).where(Backtest.id == backtest_id))
    session.commit()


@router.get("/{backtest_id}/performance")
def performance(backtest_id: UUID, session: Session = Depends(get_session)):
    bt = _get(session, backtest_id)
    ppy = stored_periods_per_year(bt.config, bt.data_snapshot)
    ts = _timeseries(session, bt.id)
    charts = chart_payload(ts, ppy)
    charts["weights"] = _weights(session, bt.id, ts.index)
    return {"metrics": _metrics(session, bt.id), "charts": charts}


def _weights(session: Session, bt_id: UUID, index: pd.DatetimeIndex) -> dict[str, list[float]]:
    """Portfolio weight of each asset per bar (fraction of equity), in config asset order."""
    rows = session.execute(
        select(BacktestPosition.ts, BacktestPosition.symbol, BacktestPosition.weight)
        .where(BacktestPosition.backtest_id == bt_id)
    ).all()
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["ts", "symbol", "weight"]).pivot(index="ts", columns="symbol", values="weight")
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    df = df.reindex(index).fillna(0.0)
    return {s: [round(float(v), 6) for v in df[s].to_numpy()] for s in df.columns}


@router.get("/{backtest_id}/risk")
def risk(backtest_id: UUID, session: Session = Depends(get_session)):
    bt = _get(session, backtest_id)
    m = _metrics(session, bt.id).get("strategy", {})
    keys = ["annualized_volatility", "downside_volatility", "max_drawdown", "average_drawdown",
            "max_drawdown_duration_days", "max_drawdown_peak", "max_drawdown_trough",
            "max_drawdown_recovery", "var_95", "cvar_95", "worst_period", "average_exposure"]
    out = {sample: {**{k: v.get(k) for k in keys}, "drawdowns": v.get("drawdowns")}
           for sample, v in m.items()}
    rel = _metrics(session, bt.id).get("relative", {})
    for sample, r in rel.items():
        if sample in out:
            out[sample]["relative"] = {k: r.get(k) for k in ("beta", "alpha", "correlation", "tracking_error",
                                                              "information_ratio", "active_return")}
    report = _metrics(session, bt.id).get("risk", {}).get("full")
    out["risk_report"] = report or {
        "status": "not available",
        "reason": f"backtest ran with engine {bt.engine_version}; the risk report exists from engine 0.5.0 "
                  "(re-run it to compute)"}
    return out


@router.get("/{backtest_id}/fixed-income-risk")
def fixed_income_risk(backtest_id: UUID, on: date | None = None, session: Session = Depends(get_session)):
    """Rate risk of the fixed income positions held at the close of ``on`` (default: last bar):
    durations, convexity, DV01, key rate durations and curve exposure (stored quotes and curves)."""
    bt = _get(session, backtest_id)
    q = select(BacktestPosition.ts).where(BacktestPosition.backtest_id == bt.id)
    if on is not None:
        q = q.where(BacktestPosition.ts < pd.Timestamp(on, tz="UTC") + pd.Timedelta(days=1))
    ts = session.scalar(q.order_by(BacktestPosition.ts.desc()).limit(1))
    if ts is None:
        raise NotFoundError(f"No positions on or before {on}")
    rows = session.execute(select(BacktestPosition.symbol, BacktestPosition.market_value).where(
        BacktestPosition.backtest_id == bt.id, BacktestPosition.ts == ts)).all()
    out = portfolio_rate_risk(session, {s: mv for s, mv in rows if abs(mv) > 1e-9}, ts.date())
    out["positions_at"] = ts.isoformat()
    out["market_value_basis"] = "weight x equity at that close, in the backtest currency"
    return out


@router.get("/{backtest_id}/timeseries")
def timeseries(backtest_id: UUID, session: Session = Depends(get_session)):
    _get(session, backtest_id)
    ts = _timeseries(session, backtest_id)
    return {"columns": ["ts", *ts.columns],
            "data": [[i.isoformat(), *(None if not math.isfinite(v) else v for v in row)]
                     for i, row in zip(ts.index, ts.to_numpy().tolist(), strict=True)]}


@router.get("/{backtest_id}/trades")
def trades(backtest_id: UUID, session: Session = Depends(get_session)):
    _get(session, backtest_id)
    return _rows(session, BacktestTrade, backtest_id, BacktestTrade.entry_ts)


@router.get("/{backtest_id}/tax")
def tax(backtest_id: UUID, profile: str = Query("pf", pattern="^(pf|fund)$"),
        fund_type: str = Query("long_term", pattern="^(long_term|short_term|equity)$"),
        session: Session = Depends(get_session)):
    """v2.0: after-tax estimate of the run for a Brazilian investor profile (individual, or the investor of a fund).
    Computed from the recorded trades and equity curve; the stored results are never changed."""
    return tax_svc.backtest_tax(session, _get(session, backtest_id), profile, fund_type)


@router.get("/{backtest_id}/orders")
def orders(backtest_id: UUID, session: Session = Depends(get_session)):
    _get(session, backtest_id)
    return _rows(session, BacktestOrder, backtest_id, BacktestOrder.exec_ts)


@router.post("/{backtest_id}/rerun", status_code=201)
def rerun(backtest_id: UUID, session: Session = Depends(get_session)):
    """Re-execute from the stored configuration and report whether results reproduce."""
    original = _get(session, backtest_id)
    cfg = BacktestConfig.model_validate(original.config)
    # D6: a rerun uses the availability rule of the ORIGINAL (recorded since engine 0.7.0; absent -> by_date_v0)
    rule = (original.data_snapshot or {}).get("availability_rule") or BY_DATE_V0
    # a rerun reproduces a stored run: grave data errors only warn (data-quality policy 2026-10-12)
    # engine 0.8.0: and the original's execution rules (absent -> rules_v0: late entry cash_v0, legacy whole shares)
    # B3.7: and the instant it was recorded (a rules_v2 run recorded before the XTAI suspension rule existed)
    # B4.2c: resolve_record = version_of_record + the components of rules_v11; V12: record_version = + rules_v12
    try:        # B4.2c audit L2: a record of another meaning (any version) is a 422, not a 500
        rules = xr.record_version((original.data_snapshot or {}).get("execution_rules"), recorded_at=original.created_at)
    except ValueError as exc:
        raise ValidationError(f"rerun refused: {exc}") from exc
    # rules_v7: and the state of the event-knowledge layer the original read (its recorded instant)
    kas = ((original.data_snapshot or {}).get("event_knowledge") or {}).get("as_of")
    if kas is None:     # rules_v10: the same one state when the run read only the attribute ledger
        kas = (((original.data_snapshot or {}).get("universe") or {}).get("attributes_pit") or {}).get("as_of")
    out = BacktestRunner(session, availability_rule=rule, reproduction=True, execution_rules=rules,
                         knowledge_as_of=kas).run(cfg)
    orig_full = _metrics(session, original.id).get("strategy", {}).get("full", {})
    new_full = out.report["strategy"]["full"]
    diffs = {k: {"original": orig_full.get(k), "rerun": new_full.get(k)} for k in HEADLINE
             if not _close(orig_full.get(k), new_full.get(k))}
    # B4 F0.1: a rerun is never refused for a changed strategy, it says so
    implementation = compare_identities((original.data_snapshot or {}).get("strategy"),
                                        out.backtest.data_snapshot["strategy"])
    note = divergence_note(implementation, "rerun")
    if note:
        out.backtest.warnings = [*out.backtest.warnings,
                                 {"level": "warning", "code": "strategy_implementation_diverged", "message": note}]
    session.commit()
    return {
        "new_backtest_id": str(out.backtest.id),
        "config_identical": original.config_hash == out.backtest.config_hash,
        "dataset_identical": original.dataset_hash == out.backtest.dataset_hash,
        "engine_version": {"original": original.engine_version, "rerun": out.backtest.engine_version},
        # red team L6: say it explicitly - identical metrics under another engine version are not a same-engine check
        "engine_version_identical": original.engine_version == out.backtest.engine_version,
        "metrics_identical": not diffs,
        "differences": diffs,
        "strategy_implementation": implementation,
    }


def _naive_utc(v):
    return v.replace(tzinfo=None) if getattr(v, "tzinfo", None) is not None else v


def _tier_rows(tier: dict | None, licenses: list[dict] | None = None) -> list[tuple[str, object]]:
    """Summary rows of the XLSX export: the data tier and its reasons (the ``data_tier`` sheet lists them)."""
    if not tier:
        return [("data tier", "not available (backtest without a data snapshot)")]
    return [("data tier", tier.get("tier") + (" (derived from an older snapshot)" if tier.get("derived") else "")),
            ("data tier providers", ", ".join(tier.get("providers") or [])),
            ("exploratory providers", ", ".join(tier.get("exploratory_providers") or []) or "-"),
            ("exploratory symbols", ", ".join(tier.get("exploratory_symbols") or []) or "-"),
            ("data tier reasons", "; ".join(r.get("code") for r in tier.get("reasons") or []) or "-"),
            ("providers with unreviewed terms",
             ", ".join(f"{u['provider']} ({u['status']})" for u in tier.get("unreviewed_providers") or []) or "-"),
            ("source licences (status as recorded)",
             ", ".join(f"{x['provider']} ({x['status']}" + (f", {x['confidence']}" if x.get("confidence") else "") + ")"
                       for x in licenses or []) or "-")]


def _warnings_table(warnings: list[dict]) -> pd.DataFrame:
    """The ``warnings`` table of the CSV / XLSX export. A warning may carry ``rows`` (the ledger versions that caused it) or a
    ``context`` (B4.0.2): both are written as JSON text, a list or a dict is not a cell (the XLSX writer refuses it)."""
    df = pd.DataFrame(warnings)
    for col in ("rows", "context"):
        if col in df.columns:
            df[col] = df[col].map(lambda v: v if v is None or (isinstance(v, float) and v != v) else json.dumps(v, default=str))
    return df


def _close(a, b, tol=1e-10) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol * max(1.0, abs(a))


@router.get("/{backtest_id}/export")
def export(backtest_id: UUID, format: str = Query("json", pattern="^(json|csv|xlsx)$"),
           session: Session = Depends(get_session)):
    bt = _get(session, backtest_id)
    detail = _detail(session, bt).model_dump(mode="json")
    ts = _timeseries(session, bt.id)
    tr = pd.DataFrame(_rows(session, BacktestTrade, bt.id, BacktestTrade.entry_ts))
    od = pd.DataFrame(_rows(session, BacktestOrder, bt.id, BacktestOrder.exec_ts))
    flat = {sc: samples for sc, samples in detail["metrics"].items() if sc != "benchmarks"}
    for sa, by_code in detail["metrics"].get("benchmarks", {}).items():      # extra benchmarks: scope:CODE
        for code, scopes in by_code.items():
            for sc, mm in scopes.items():
                flat.setdefault(f"{sc}:{code}", {})[sa] = mm
    metrics_rows = [{"scope": sc, "sample": sa, "metric": k, "value": v}
                    for sc, samples in flat.items() for sa, mm in samples.items()
                    for k, v in mm.items() if not isinstance(v, (list, dict))]
    stem = f"backtest_{str(bt.id)[:8]}_{date.today().isoformat()}"

    if format == "json":
        payload = {**detail, "timeseries": json.loads(ts.reset_index().to_json(orient="records", date_format="iso")),
                   "trades": json.loads(tr.to_json(orient="records", date_format="iso")) if len(tr) else [],
                   "orders": json.loads(od.to_json(orient="records", date_format="iso")) if len(od) else []}
        return Response(json.dumps(payload, indent=2, default=str), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{stem}.json"'})

    tables = {"metrics": pd.DataFrame(metrics_rows), "timeseries": ts.reset_index(), "trades": tr,
              "orders": od, "warnings": _warnings_table(detail["warnings"])}
    if format == "csv":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("config.json", json.dumps({k: detail[k] for k in (
                "config", "config_hash", "dataset_hash", "app_version", "engine_version",
                "execution_model", "data_snapshot")}, indent=2, default=str))
            # the data tier on its own (also for older snapshots, where it is derived and absent from data_snapshot)
            z.writestr("data_tier.json", json.dumps(detail.get("data_tier"), indent=2, default=str))
            z.writestr("source_licenses.json", json.dumps(detail.get("source_licenses"), indent=2, default=str))
            for name, df in tables.items():
                z.writestr(f"{name}.csv", df.to_csv(index=False))
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{stem}.zip"'})

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        info = pd.DataFrame(
            [("id", str(bt.id)), ("name", bt.name), ("strategy", bt.config["strategy"]),
             ("parameters", json.dumps(bt.config["parameters"])), ("assets", ", ".join(bt.config["assets"])),
             ("period", f'{bt.config["start_date"]} to {bt.config["end_date"]}'),
             ("execution", bt.data_snapshot.get("execution_description")),
             ("price basis", bt.data_snapshot.get("price_adjustment")),
             ("config_hash", bt.config_hash), ("dataset_hash", bt.dataset_hash),
             ("engine_version", bt.engine_version), ("app_version", bt.app_version),
             *_tier_rows(detail.get("data_tier"), detail.get("source_licenses"))],
            columns=["field", "value"])
        info.to_excel(xw, sheet_name="summary", index=False)
        tier = detail.get("data_tier")
        pd.DataFrame([{"code": r.get("code"), "provider": r.get("provider"), "message": r.get("message")}
                      for r in (tier or {}).get("reasons") or []],
                     columns=["code", "provider", "message"]).to_excel(xw, sheet_name="data_tier", index=False)
        for name, df in tables.items():
            df = df.copy()
            for c in df.columns:  # Excel cannot store tz-aware datetimes (all ours are UTC)
                if isinstance(df[c].dtype, pd.DatetimeTZDtype):
                    df[c] = df[c].dt.tz_localize(None)
                elif df[c].dtype == object:
                    df[c] = df[c].map(_naive_utc)
            df.to_excel(xw, sheet_name=name, index=False)
    return Response(buf.getvalue(),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{stem}.xlsx"'})
