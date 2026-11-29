"""Robustness over a STORED backtest or walk-forward study (B4.3) - database reads only; the math is in
``analytics.robustness``. Nothing of a run or study changes; nothing is reconstructed from today's market data (the IPCA of
the heatmap is an ex-post deflator read from the stored series, stated in the payload).

Trial count of the Deflated Sharpe of ONE backtest (R5; docs/ROBUSTNESS.md "Número de tentativas"): ``TRIAL_RULE``.
Key = (strategy code, sorted asset list, frequency) - the key of ``research.sensitivity.prior_trials``. N = distinct trials among
the runs and studies STORED at the request instant (``counted_at``; it goes DOWN when runs / studies are deleted): backtests by
distinct config_hash (cost-study and, V12, delay-study cells excluded by MEMBERSHIP), one trial per cost / delay study (its base configuration) unless already
counted, sensitivity / walk-forward cells not repeating a counted config_hash. V only from Sharpes measured on THIS run's sample
(same start and end dates). ``prior_trials`` itself is NOT changed (it feeds the stored sensitivity / walk-forward results and
their reproductions): strategy / allocator comparison cells keep counting zero there.
"""

from __future__ import annotations

import json
import math
from datetime import date
from uuid import UUID

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.analytics import robustness as rb
from lmf_quant.core.annualization import stored_periods_per_year
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.database import repositories as repo
from lmf_quant.data.series import RETURN_UNITS
from lmf_quant.database.models import Backtest, BacktestMetrics, BacktestPosition, ResearchCell, ResearchRun
from lmf_quant.research import crisis_windows as cw
from lmf_quant.research.cost_sensitivity import KIND as COST_KIND
from lmf_quant.research.delay_sensitivity import KIND as DELAY_KIND
from lmf_quant.research.overfitting import sharpe_moments

TRIAL_RULE = ("N = tentativas DISTINTAS com a mesma estratégia, ativos e frequência, entre os runs e estudos GRAVADOS no instante "
              "counted_at: (1) backtests por config_hash distinto, este incluído, células de estudos de comparação incluídas, "
              "células de estudos custo × slippage excluídas por PERTENCEREM ao estudo (um backtest avulso com o mesmo "
              "config_hash de uma célula continua contando); (2) cada estudo custo × slippage conta UMA tentativa (os seus "
              "parâmetros base; custos não são uma busca de parâmetros), salvo se essa configuração já foi contada; (3) células "
              "de estudos de sensibilidade e walk-forward, sem repetir um config_hash já contado. N pode DIMINUIR quando runs ou "
              "estudos são apagados: o DSR de um run gravado não é um número fixo. Variância V = só dos Sharpes medidos na MESMA "
              "amostra deste run (backtests e células de sensibilidade com a mesma data inicial e final); células de walk-forward "
              "(janelas de treino), estudos de custo e backtests de outras janelas contam em N mas não em V. Células de estudos "
              "de atraso de execução (rules_v12) contam exatamente como as de custo: células excluídas, UMA tentativa pela configuração base "
              "de cada estudo (chave delay_studies).")
WF_TRIAL_RULE = ("N = estudos walk-forward gravados no instante counted_at com a mesma estratégia, ativos e frequência (cada um "
                 "produz UMA trilha fora da amostra); as combinações da grade de cada walk-forward são escolhidas DENTRO da amostra "
                 "e não são tentativas fora da amostra. N pode DIMINUIR quando estudos são apagados. V = só das trilhas fora da "
                 "amostra com as MESMAS datas desta (mesma amostra).")
WF_RF_NOTE = ("O risk-free por barra não é gravado com o estudo: usa-se uma taxa constante por barra equivalente ao risk-free "
              "anualizado gravado do trecho fora da amostra; o Sharpe aqui pode diferir levemente do Sharpe gravado.")
TRIAL_DROP = ("commission", "slippage", "name")


def _key(cfg: dict) -> tuple:
    return (cfg.get("strategy"), tuple(sorted(cfg.get("assets") or [])), cfg.get("frequency"))


def _window(cfg: dict) -> tuple:
    return (str(cfg.get("start_date")), str(cfg.get("end_date")))


def trial_identity(cfg: dict) -> str:
    """The strategy configuration a cost study tries: the config without costs and name (None values dropped, so a field
    absent from one stored form and null in another is the same configuration)."""
    return json.dumps({k: v for k, v in (cfg or {}).items() if k not in TRIAL_DROP and v is not None}, sort_keys=True,
                      default=str)


def _now(session: Session) -> str:
    from sqlalchemy import text

    return pd.Timestamp(session.scalar(text("SELECT clock_timestamp()"))).tz_convert("UTC").isoformat()


def cost_studies(session: Session) -> list[tuple]:
    """(id, base_config, cell backtest ids) of every stored cost_sensitivity study."""
    return [(rid, base or {}, set((result or {}).get("backtest_ids") or [])) for rid, base, result in session.execute(
        select(ResearchRun.id, ResearchRun.base_config, ResearchRun.result).where(ResearchRun.kind == COST_KIND)
        .order_by(ResearchRun.created_at, ResearchRun.id)).all()]


def _per_period(s, ppy: float) -> float | None:
    return float(s) / math.sqrt(ppy) if isinstance(s, (int, float)) and math.isfinite(s) else None


def trial_count(session: Session, bt: Backtest, ppy: float) -> dict:
    """{"n_trials", "backtests", "cost_studies", "study_cells", "with_sharpe", "comparable", "sharpes_per_period",
    "counted_at", "rule"} (``TRIAL_RULE``; docs/ROBUSTNESS.md "Número de tentativas")."""
    cfg = bt.config or {}
    key, window = _key(cfg), _window(cfg)
    studies = cost_studies(session)
    cell_ids = set().union(*[ids for _, _, ids in studies]) if studies else set()
    delays = delay_studies(session)         # V12 (audit L1): a delay study counts EXACTLY like a cost study
    cell_ids |= set().union(*[ids for _, _, ids in delays]) if delays else set()
    rows = session.execute(select(Backtest.id, Backtest.config, Backtest.config_hash, Backtest.created_at)
                           .where(Backtest.config["strategy"].as_string() == str(cfg.get("strategy")))).all()
    counted: dict[str, tuple] = {bt.config_hash: (bt.id, cfg)}          # the run's own Sharpe stands for its config_hash
    for bid, c, h, _ in sorted(rows, key=lambda r: (str(r[3]), str(r[0]))):
        if _key(c or {}) != key or h in counted or (str(bid) in cell_ids and bid != bt.id):
            continue                                                       # audit H1: exclusion by MEMBERSHIP, never by hash
        counted[h] = (bid, c or {})
    identities = {trial_identity(c) for _, c in counted.values()}
    n_cost = 0
    for _, base, _ in studies:
        if _key(base) == key and trial_identity(base) not in identities:
            identities.add(trial_identity(base))
            n_cost += 1
    n_delay = 0
    for _, base, _ in delays:                # one trial for its base configuration unless already counted; cells excluded
        if _key(base) == key and trial_identity(base) not in identities:
            identities.add(trial_identity(base))
            n_delay += 1
    comparable: dict[str, float] = {}
    ids = [bid for bid, _ in counted.values()]
    by_id = {bid: (h, c) for h, (bid, c) in counted.items()}
    for m in session.scalars(select(BacktestMetrics).where(BacktestMetrics.backtest_id.in_(ids), BacktestMetrics.scope == "strategy",
                                                           BacktestMetrics.sample == "full")):
        h, c = by_id[m.backtest_id]
        v = _per_period((m.metrics or {}).get("sharpe"), ppy)
        if v is not None and _window(c) == window:
            comparable[h] = v
    seen = set(counted)
    cells = cmp_cells = 0
    runs = session.execute(select(ResearchRun.id, ResearchRun.kind, ResearchRun.base_config)
                           .where(ResearchRun.kind.in_(["sensitivity", "walk_forward"]))).all()
    meta = {rid: (kind, base or {}) for rid, kind, base in runs if _key(base or {}) == key}
    if meta:
        for c in session.scalars(select(ResearchCell).where(ResearchCell.research_run_id.in_(list(meta)))
                                 .order_by(ResearchCell.id)):
            if c.config_hash and c.config_hash in seen:                  # audit L5: one trial per distinct configuration
                continue
            if c.config_hash:
                seen.add(c.config_hash)
            cells += 1
            kind, base = meta[c.research_run_id]
            v = _per_period((c.metrics or {}).get("sharpe"), ppy) if c.valid else None
            if v is not None and kind == "sensitivity" and _window(base) == window and c.config_hash:
                comparable[c.config_hash] = v
                cmp_cells += 1
    return {"n_trials": len(counted) + n_cost + n_delay + cells, "backtests": len(counted), "cost_studies": n_cost,
            "delay_studies": n_delay, "study_cells": cells,
            "with_sharpe": len(comparable),
            "comparable": {"start": window[0], "end": window[1], "backtests": len(comparable) - cmp_cells,
                           "study_cells": cmp_cells},
            "sharpes_per_period": list(comparable.values()), "counted_at": _now(session), "rule": TRIAL_RULE}


def latest_pbo(session: Session, cfg: dict) -> dict:
    key = _key(cfg)
    rows = session.execute(select(ResearchRun.id, ResearchRun.base_config, ResearchRun.result)
                           .where(ResearchRun.kind == "sensitivity").order_by(ResearchRun.created_at.desc(),
                                                                                ResearchRun.id)).all()
    for rid, base, result in rows:
        if _key(base or {}) != key:
            continue
        v = (((result or {}).get("diagnostics") or {}).get("overfitting") or {}).get("pbo")
        if isinstance(v, (int, float)) and math.isfinite(v):
            return {"value": float(v), "study_id": str(rid)}
    return {"value": None, "study_id": None, "reason": None}


def linked_cost_study(session: Session, bt: Backtest) -> dict | None:
    """The most recent ``cost_sensitivity`` study of which this backtest is a cell: the break-even along its slippage row."""
    rows = session.execute(select(ResearchRun.id, ResearchRun.result).where(ResearchRun.kind == COST_KIND)
                           .order_by(ResearchRun.created_at.desc(), ResearchRun.id)).all()
    me = str(bt.id)
    for rid, result in rows:
        if me not in ((result or {}).get("backtest_ids") or []):
            continue
        cell = next(c for c in result["cells"] if c["backtest_id"] == me)
        row = next((r for r in (result.get("break_even") or {}).get("along_commission") or []
                    if r["slippage"] == cell["slippage"]), None)
        if row is None:
            return {"status": "not_computable", "study_id": str(rid), "reason": "estudo sem custo de equilíbrio"}
        out = {"status": row["status"], "value": row["commission"], "study_id": str(rid)}
        if row["status"] == "not_computable":
            out["reason"] = "o custo de equilíbrio não é calculável na linha de slippage deste backtest (sinal não decresce)"
        return out
    return None


def delay_studies(session: Session) -> list[tuple]:
    """V12: (id, base_config, cell backtest ids) of every stored delay_sensitivity study (the shape of ``cost_studies``)."""
    return [(rid, base or {}, set((result or {}).get("backtest_ids") or [])) for rid, base, result in session.execute(
        select(ResearchRun.id, ResearchRun.base_config, ResearchRun.result).where(ResearchRun.kind == DELAY_KIND)
        .order_by(ResearchRun.created_at, ResearchRun.id)).all()]


def delay_cells(session: Session) -> set[str]:
    """V12: the backtest ids of every stored ``delay_sensitivity`` study's cells."""
    out: set[str] = set()
    for (result,) in session.execute(select(ResearchRun.result).where(ResearchRun.kind == DELAY_KIND)).all():
        out |= set((result or {}).get("backtest_ids") or [])
    return out


def linked_delay_study(session: Session, bt: Backtest) -> dict | None:
    """V12: the most recent ``delay_sensitivity`` study of which this backtest is a cell: its break-even delay."""
    rows = session.execute(select(ResearchRun.id, ResearchRun.result).where(ResearchRun.kind == DELAY_KIND)
                           .order_by(ResearchRun.created_at.desc(), ResearchRun.id)).all()
    me = str(bt.id)
    for rid, result in rows:
        if me not in ((result or {}).get("backtest_ids") or []):
            continue
        be = (result or {}).get("break_even") or {}
        out = {"status": be.get("status") or "not_computable", "value": be.get("delay"), "study_id": str(rid)}
        if out["status"] == "not_computable":
            out["reason"] = "o atraso de equilíbrio não é calculável neste estudo (célula sem valor ou sinal não decresce)"
        return out
    return None


def ipca_monthly(session: Session, index: pd.DatetimeIndex) -> tuple[dict[str, float] | None, str | None]:
    """{"YYYY-MM": % change} of the stored IPCA series over the run's years (read-only; never downloads)."""
    row = repo.get_data_series(session, "IPCA")
    if row is None:
        return None, "série IPCA não cadastrada na plataforma"
    if row.unit != "percent_change":
        return None, f"série IPCA com unidade inesperada ({row.unit})"
    if not len(index):
        return None, "backtest sem barras"
    y0, y1 = int(index[0].year) - 1, int(index[-1].year)
    obs = repo.load_series_observations(session, row.id, date(y0, 1, 1), date(y1, 12, 31))
    if obs.empty:
        return None, "nenhuma observação do IPCA gravada no período"
    return {f"{d.year:04d}-{d.month:02d}": float(v) for d, v in obs["value"].items()}, None


def robustness(session: Session, bt: Backtest, ts: pd.DataFrame, metrics: dict) -> dict:
    """``GET /backtests/{id}/robustness`` (``ts`` / ``metrics``: ``api.routers.backtests._timeseries`` / ``_metrics``)."""
    cfg = bt.config or {}
    ppy = stored_periods_per_year(cfg, bt.data_snapshot)
    windows = cw.windows()
    base = {"backtest_id": str(bt.id), "currency": cfg.get("currency"), "frequency": cfg.get("frequency"),
            "periods_per_year": ppy, "note": "Painel de critérios lado a lado; nenhuma nota geral, ranking ou cor de vencedor "
                                             "é calculada."}
    if not len(ts):
        na = {"status": "not_available", "reason": "o backtest não tem série temporal gravada"}
        sharpe = rb.sharpe_block(pd.Series(dtype=float), None, ppy, None, None)
        dd = rb.drawdown_block(pd.Series(dtype=float), None)
        reg = {**na, "rule": None, "regimes": [], "unclassified_bars": None, "uninformative_bars": None, "ruin_note": None,
               "dates": {"first_classified": None, "last": None}}
        wins = rb.window_metrics(pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")), None, windows, None,
                                 str(cfg.get("frequency")))
        hm = rb.heatmap(pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")), date.today(), date.today(),
                        str(cfg.get("frequency")), cfg.get("currency"), None, "backtest sem barras")
        return {**base, "status": "not_recorded", "reason": na["reason"], "has_benchmark": False, "sharpe": sharpe,
                "drawdown": dd, "crisis_windows": {"version": cw.VERSION, "items": wins, "note": cw.NOTE}, "regimes": reg,
                "heatmap": hm, "criteria": rb.criteria(sharpe, dd, wins, reg, None, None)}
    equity, rf = ts["equity"], ts["risk_free"]
    bench = ts["benchmark_equity"] if "benchmark_equity" in ts.columns and ts["benchmark_equity"].notna().any() else None
    stored = ((metrics.get("strategy") or {}).get("full") or {}).get("sharpe")
    sharpe = rb.sharpe_block(equity, rf, ppy, stored, trial_count(session, bt, ppy))
    dd = rb.drawdown_block(equity, bench)
    end = date.fromisoformat(str(cfg["end_date"])) if cfg.get("end_date") else None
    start = date.fromisoformat(str(cfg["start_date"])) if cfg.get("start_date") else equity.index[0].date()
    wins = rb.window_metrics(equity, bench, windows, end, str(cfg.get("frequency")))
    reg = rb.regime_block(equity, rf, bench, ppy, regime_static_reason(bt))
    ipca, why = ipca_monthly(session, ts.index) if (cfg.get("currency") or "").upper() == "BRL" else (None, None)
    hm = rb.heatmap(equity, start, end or equity.index[-1].date(), str(cfg.get("frequency")), cfg.get("currency"), ipca, why)
    pbo = latest_pbo(session, cfg)
    cost = linked_cost_study(session, bt)
    delay = linked_delay_study(session, bt)
    return {**base, "status": "ok", "reason": None, "has_benchmark": bench is not None, "sharpe": sharpe, "drawdown": dd,
            "crisis_windows": {"version": cw.VERSION, "items": wins, "note": cw.NOTE}, "regimes": reg, "heatmap": hm,
            "criteria": rb.criteria(sharpe, dd, wins, reg, pbo, cost, delay)}


def regime_static_reason(bt: Backtest) -> str | None:
    """Audit H2, decided from what the run RECORDED about its primary benchmark (static: the same at every bar, so the
    availability is trivially truncation-invariant): a rate / index series (CDI, IPCA, Selic... - not a market price; a return
    series such as a factor portfolio is kept) or a synthetic rate instrument (contractual accrual) -> no volatility regimes."""
    info = (bt.data_snapshot or {}).get("benchmark") or {}
    if not isinstance(info, dict):
        return None
    code = info.get("code") or info.get("symbol") or (bt.config or {}).get("benchmark")
    if info.get("type") == "series" and info.get("unit") not in RETURN_UNITS:
        return (f"o benchmark {code} é uma série de taxa ou índice ({info.get('unit')}), não um preço de mercado: a "
                "volatilidade realizada dele não indica regimes de mercado")
    if info.get("synthetic") or (info.get("type") == "asset" and info.get("provider") == "model"):
        return (f"o benchmark {code} é um instrumento sintético (acúmulo contratual de uma taxa), não um preço de mercado: a "
                "volatilidade realizada dele não indica regimes de mercado")
    return None


def parse_overrides(raw: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in raw or []:
        sym, sep, val = item.rpartition(":")
        try:
            mv = float(val)
        except ValueError:
            mv = float("nan")
        if not sep or not sym.strip() or not math.isfinite(mv) or not -1.0 <= mv <= 1.0:
            raise ValidationError(f"override '{item}': expected SYMBOL:move with -1 <= move <= 1")
        if sym.strip().upper() in out:
            raise ValidationError(f"override '{item}': symbol given twice")
        out[sym.strip().upper()] = mv
    return out


def shock(session: Session, bt: Backtest, ts: pd.DataFrame, on: date | None, move: float, raw_overrides: list[str] | None) -> dict:
    """``GET /backtests/{id}/robustness/shock`` (``analytics.robustness.shock``: linear, not a re-simulation)."""
    if not math.isfinite(move) or not -1.0 <= move <= 1.0:
        raise ValidationError("move must be in [-1, 1] (a fraction: -0.2 = -20%)")
    overrides = parse_overrides(raw_overrides)
    held = {s.upper(): s for s in session.scalars(select(BacktestPosition.symbol).where(
        BacktestPosition.backtest_id == bt.id).distinct())}
    unknown = sorted(set(overrides) - set(held))
    if unknown:
        raise ValidationError(f"override symbol(s) {unknown} never held by this backtest")
    overrides = {held[k]: v for k, v in overrides.items()}
    base = {"backtest_id": str(bt.id), "requested_date": on.isoformat() if on else None, "move": move, "overrides": overrides,
            "method": rb.SHOCK_METHOD}
    if not len(ts) or not held:
        return {**base, "status": "not_available", "reason": "o backtest não tem posições / série temporal gravadas",
                "date": None, "equity": None, "pnl": None, "pnl_fraction": None, "equity_after": None, "gross_exposure": None,
                "net_exposure": None, "cash_weight": None, "positions": []}
    dates = rb.bar_dates(ts.index)
    k = len(ts) - 1 if on is None else (int(np.nonzero(dates <= on)[0][-1]) if (dates <= on).any() else None)
    if k is None:
        return {**base, "status": "not_available", "reason": f"a data {on} é anterior à primeira barra do backtest",
                "date": None, "equity": None, "pnl": None, "pnl_fraction": None, "equity_after": None, "gross_exposure": None,
                "net_exposure": None, "cash_weight": None, "positions": []}
    t = ts.index[k]
    eq = float(ts["equity"].iloc[k])
    rows = session.execute(select(BacktestPosition.symbol, BacktestPosition.weight).where(
        BacktestPosition.backtest_id == bt.id, BacktestPosition.ts == t.to_pydatetime(), BacktestPosition.weight != 0)).all()
    weights = {s: float(w) for s, w in sorted(rows)}
    if not (math.isfinite(eq) and eq > 0):
        return {**base, "status": "not_available", "reason": "patrimônio não positivo nessa barra", "date": t.isoformat(),
                "equity": None, "pnl": None, "pnl_fraction": None, "equity_after": None, "gross_exposure": None,
                "net_exposure": None, "cash_weight": None, "positions": []}
    res = rb.shock(weights, eq, move, overrides)
    cash = float(ts["cash"].iloc[k]) / eq if "cash" in ts.columns and math.isfinite(float(ts["cash"].iloc[k])) else None
    return {**base, "status": "ok", "reason": None, "date": t.isoformat(), "cash_weight": cash, **res}


def walk_forward_robustness(session: Session, run_id: UUID) -> dict:
    """``GET /research/{id}/robustness``: PSR of the stitched out-of-sample track and its DSR across walk-forward studies."""
    r = session.get(ResearchRun, run_id)
    if r is None:
        raise NotFoundError(f"Research run {run_id} not found")
    if r.kind != "walk_forward":
        raise ValidationError(f"Research run {run_id} is a '{r.kind}' study; PSR / DSR of an out-of-sample track exist only for "
                              "'walk_forward' studies (a sensitivity study shows its DSR / PBO in its result).")
    base = {"research_run_id": str(r.id), "kind": r.kind, "threshold": rb.PSR_MIN,
            "citation": f"{rb.CITE_PSR}; {rb.CITE_DSR}",
            "definition": "PSR da trilha fora da amostra costurada (probabilidade de o Sharpe verdadeiro ser maior que zero) e "
                          "DSR contra o maior Sharpe esperado entre os estudos walk-forward da mesma estratégia, ativos e "
                          "frequência. Curtose de Pearson."}
    mom = _oos_moments(r.result or {})
    if mom is None:
        return {**base, "status": "not_available", "reason": "sem trilha fora da amostra com ao menos 3 retornos e variância",
                "oos": None, "dsr": {"status": "not_available", "reason": "PSR não calculável", "value": None, "n_trials": None,
                                     "sharpe_variance_per_period": None, "expected_max_sharpe_per_period": None,
                                     "trials": None}}
    from lmf_quant.research.overfitting import probabilistic_sharpe

    psr = probabilistic_sharpe(mom["sharpe_per_period"], mom["observations"], mom["skewness"], mom["kurtosis"], 0.0)
    key = _key(r.base_config or {})
    dates = ((r.result or {}).get("equity") or {}).get("dates") or []
    sharpes = []
    n = 0
    for rid, bc, res in session.execute(select(ResearchRun.id, ResearchRun.base_config, ResearchRun.result)
                                        .where(ResearchRun.kind == "walk_forward")).all():
        if _key(bc or {}) != key:
            continue
        n += 1
        if (((res or {}).get("equity") or {}).get("dates") or []) != dates:     # audit M4: V only from the same sample
            continue
        m = mom if rid == r.id else _oos_moments(res or {})
        if m is not None:
            sharpes.append(m["sharpe_per_period"])
    trials = {"n_trials": n, "walk_forward_studies": n, "with_sharpe": len(sharpes), "sharpes_per_period": sharpes,
              "counted_at": _now(session), "rule": WF_TRIAL_RULE}
    oos = r.result.get("oos") or {}
    return {**base, "status": "ok" if psr is not None else "not_available",
            "reason": None if psr is not None else "estimativa da variância do Sharpe não positiva",
            "oos": {"observations": mom["observations"], "sharpe_per_period": mom["sharpe_per_period"], "sharpe_annualized": None,
                    "stored_oos_sharpe": oos.get("sharpe"), "skewness": mom["skewness"], "kurtosis": mom["kurtosis"],
                    "psr": psr, "risk_free_note": WF_RF_NOTE},
            "dsr": rb.dsr_block(mom, trials)}


def _oos_moments(result: dict) -> dict | None:
    eq = [v for v in ((result.get("equity") or {}).get("walk_forward") or []) if v is not None]
    if len(eq) < 4:
        return None
    v = np.asarray(eq, float)
    rets = v[1:] / v[:-1] - 1.0
    oos = result.get("oos") or {}
    rf_ann, years, obs = oos.get("risk_free_annualized"), oos.get("years"), oos.get("observations")
    rf = 0.0
    if all(isinstance(x, (int, float)) and math.isfinite(x) for x in (rf_ann, years, obs)) and obs:
        rf = (1.0 + rf_ann) ** (years / obs) - 1.0
    return sharpe_moments(rets - rf)


__all__ = ["robustness", "shock", "walk_forward_robustness", "trial_count", "latest_pbo", "linked_cost_study", "ipca_monthly",
           "parse_overrides"]
