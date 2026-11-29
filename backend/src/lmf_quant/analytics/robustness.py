"""Robustness analytics over a STORED run (B4.3) - pure functions (pandas / NumPy), no database. Definitions, conventions and
citations: docs/ROBUSTNESS.md. Inputs are exactly what a run stores: the equity curve, the per-bar risk-free return and the
primary benchmark's equity (``backtest_timeseries``), the per-bar weights (``backtest_positions``).

Conventions
-----------
* returns are simple per-bar returns of the stored equity, r_t = V_t / V_{t-1} - 1 (``analytics.metrics``); excess returns
  subtract the stored per-bar risk-free return (the same series the run's Sharpe used);
* Sharpe ratios are PER PERIOD (mean / std ddof=1) unless named ``annualized`` (x sqrt(ppy), ppy = the run's stored factor);
* kurtosis is Pearson (3 for a normal);
* nothing is filled: a bar without a value is left out where it would otherwise enter an estimate, and a block without its
  input says so (``not_available`` + reason).
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from lmf_quant.analytics.metrics import ZERO_TOL
from lmf_quant.research.overfitting import expected_max_sharpe, probabilistic_sharpe, sharpe_moments
from lmf_quant.risk.drawdown import drawdown_episodes, drawdown_series

PSR_MIN = 0.95                    # Bailey & Lopez de Prado (2012): 95% confidence that the true Sharpe exceeds the threshold
DSR_MIN = 0.95                    # = research.sensitivity.DSR_MIN (Bailey & Lopez de Prado 2014)
PBO_MAX = 0.5                     # = research.sensitivity.PBO_MAX (Bailey, Borwein, Lopez de Prado & Zhu 2016)
DAYS_PER_MONTH = 30.4375          # 365.25 / 12
REGIME_LOOKBACK = 63              # bars of benchmark returns in the realised volatility at t
REGIME_MIN_HISTORY = 252          # realised-volatility values needed before the expanding terciles are used
REGIME_MIN_BARS = 63              # a regime with fewer classified returns is shown but not used by the panel
REGIME_ZERO_SHARE_MAX = 0.5       # a window with more zero returns than this is a step / flat series (no market volatility)
REGIME_KEYS = ("low", "mid", "high")
REGIME_LABELS = {"low": "Volatilidade baixa", "mid": "Volatilidade média", "high": "Volatilidade alta"}
PLATFORM = "convenção da plataforma (não é um limiar da literatura)"
CITE_PSR = ("Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. Journal of Risk 15(2) - "
            "Probabilistic Sharpe Ratio")
CITE_DSR = ("Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest "
            "Overfitting and Non-Normality. Journal of Portfolio Management 40(5)")
CITE_PBO = ("Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2016). The Probability of Backtest Overfitting. "
            "Journal of Computational Finance 20(4)")
CITE_ULCER = "Martin, P. G. & McCann, B. B. (1989). The Investor's Guide to Fidelity Funds. Wiley - Ulcer Index"


def _f(v) -> float | None:
    """A finite float or None (JSON-safe)."""
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _iso(t) -> str | None:
    return None if t is None else pd.Timestamp(t).isoformat()


def bar_dates(index: pd.DatetimeIndex) -> np.ndarray:
    """Calendar date of each stored bar (the stored timestamp in UTC)."""
    ix = index.tz_convert("UTC") if index.tz is not None else index
    return np.array([t.date() for t in ix], dtype=object)


def end_tolerance_days(frequency: str) -> int:
    """Calendar days a window / year end may lie after the last bar and still count as reached (weekends and holidays at the
    end of a period; one bar spacing for weekly / monthly runs)."""
    return {"1w": 8, "1mo": 32}.get(str(frequency), 5)


# --- R5: Probabilistic / Deflated Sharpe -----------------------------------------------------------------------------------

def excess_returns(equity: pd.Series, rf: pd.Series | None) -> tuple[pd.Series, pd.Series]:
    """(simple returns, excess returns) of the stored equity, exactly as ``analytics.performance.performance_metrics``
    forms them (equity without NaN; risk-free reindexed to the returns, missing = 0, as the stored Sharpe did)."""
    eq = equity.dropna()
    rets = eq.pct_change().iloc[1:]
    rf_r = (rf.reindex(rets.index).fillna(0.0) if rf is not None else pd.Series(0.0, index=rets.index))
    return rets, rets - rf_r


def ruin_cut(equity: pd.Series) -> tuple[pd.Series, pd.Timestamp | None]:
    """(equity up to the last bar BEFORE the first bar with equity <= 0, that first bar or None). The engine stores ruin
    (equity <= 0) and halts; simple returns across or after it have no economic meaning (they flip sign)."""
    eq = equity.dropna()
    bad = np.nonzero(eq.to_numpy(dtype=float) <= 0)[0]
    if not len(bad):
        return eq, None
    return eq.iloc[:int(bad[0])], eq.index[int(bad[0])]


def ruin_reason(at) -> str:
    return (f"ruína: patrimônio <= 0 em {pd.Timestamp(at).date().isoformat()}; os retornos a partir daí não têm sentido "
            "econômico (trocam de sinal)")


def sharpe_block(equity: pd.Series, rf: pd.Series | None, ppy: float, stored_sharpe, trials: dict | None) -> dict:
    """PSR of the run (SR* = 0) and, with ``trials`` = {"sharpes_per_period": [...], "n_trials": N, ...}, its DSR."""
    base = {"threshold": PSR_MIN, "citation": f"{CITE_PSR}; {CITE_DSR}",
            "definition": "PSR = probabilidade de o Sharpe verdadeiro ser maior que zero, dados o número de retornos, a "
                          "assimetria e a curtose (Bailey & López de Prado 2012). DSR = o mesmo teste contra o maior Sharpe "
                          "esperado entre N tentativas sem habilidade (Bailey & López de Prado 2014). Sharpe por período "
                          "sobre os retornos excedentes gravados; curtose de Pearson."}
    _, ex = excess_returns(equity, rf)
    mom = sharpe_moments(ex.to_numpy(dtype=float))
    ruin = ruin_cut(equity)[1]
    if mom is None or ruin is not None:
        why = ruin_reason(ruin) if ruin is not None else "menos de 3 retornos ou retornos excedentes sem variância"
        return {**base, "status": "not_available", "reason": why,
                "observations": int(len(ex)), "sharpe_per_period": None, "sharpe_annualized": None,
                "stored_sharpe": _f(stored_sharpe), "skewness": None, "kurtosis": None, "psr": None,
                "dsr": {"status": "not_available", "reason": f"PSR não calculável ({why})", "value": None, "n_trials": None,
                        "sharpe_variance_per_period": None, "expected_max_sharpe_per_period": None, "trials": None}}
    sr, T = mom["sharpe_per_period"], mom["observations"]
    psr = probabilistic_sharpe(sr, T, mom["skewness"], mom["kurtosis"], 0.0)
    out = {**base, "status": "ok" if psr is not None else "not_available",
           "reason": None if psr is not None else "estimativa da variância do Sharpe não positiva",
           "observations": T, "sharpe_per_period": sr, "sharpe_annualized": _f(sr * math.sqrt(ppy)) if ppy else None,
           "stored_sharpe": _f(stored_sharpe), "skewness": mom["skewness"], "kurtosis": mom["kurtosis"], "psr": _f(psr)}
    out["dsr"] = dsr_block(mom, trials)
    return out


def dsr_block(mom: dict, trials: dict | None) -> dict:
    """DSR of a track with moments ``mom`` against SR0 = E[max of N skill-less trials] (``research.overfitting``); N and the
    variance of the per-period Sharpe across the trials from ``trials``."""
    empty = {"value": None, "n_trials": None, "sharpe_variance_per_period": None, "expected_max_sharpe_per_period": None}
    if trials is None:
        return {"status": "not_available", "reason": "contagem de tentativas indisponível", **empty, "trials": None}
    info = {k: v for k, v in trials.items() if k != "sharpes_per_period"}
    sharpes = [s for s in trials.get("sharpes_per_period") or [] if s is not None and math.isfinite(s)]
    n = int(trials.get("n_trials") or 0)
    if n < 2:
        return {"status": "not_available", **empty, "n_trials": n or None, "trials": info,
                "reason": "uma única tentativa encontrada (N = 1): o DSR coincide com o PSR; só o PSR se aplica"}
    if len(sharpes) < 2:
        return {"status": "not_available", **empty, "n_trials": n, "trials": info,
                "reason": ("é preciso ao menos 2 Sharpes medidos na MESMA amostra para estimar a variância entre as tentativas "
                           f"(comparáveis encontrados: {len(sharpes)}; regra em trials.rule); só o PSR se aplica")}
    var = float(np.var(sharpes, ddof=1))
    if not var > 0:
        return {"status": "not_available", **empty, "n_trials": n, "sharpe_variance_per_period": var, "trials": info,
                "reason": "variância zero entre os Sharpes comparáveis: o limiar SR0 seria 0 e o DSR igual ao PSR, sem deflação "
                          "alguma; não é mostrado"}
    sr0 = expected_max_sharpe(n, var)
    value = probabilistic_sharpe(mom["sharpe_per_period"], mom["observations"], mom["skewness"], mom["kurtosis"], sr0)
    return {"status": "ok" if value is not None else "not_available",
            "reason": None if value is not None else "estimativa da variância do Sharpe não positiva",
            "value": _f(value), "n_trials": n, "sharpe_variance_per_period": var, "expected_max_sharpe_per_period": sr0,
            "trials": info}


# --- Ulcer index and recovery ----------------------------------------------------------------------------------------------

def ulcer_index(equity: pd.Series) -> float | None:
    """sqrt(mean(D_t^2)), D_t = V_t / max_{s<=t} V_s - 1 over every bar (fraction, not percent points)."""
    eq = equity.dropna()
    if len(eq) < 2:
        return None
    dd = drawdown_series(eq).to_numpy(dtype=float)
    return _f(math.sqrt(float(np.mean(dd ** 2))))


def _months(a, b) -> float:
    return (pd.Timestamp(b) - pd.Timestamp(a)).days / DAYS_PER_MONTH


def drawdown_block(equity: pd.Series, benchmark: pd.Series | None) -> dict:
    eq = equity.dropna()
    base = {"definition": "Ulcer index = raiz da média dos quadrados do drawdown de cada barra (Martin & McCann 1989): mede "
                          "profundidade E duração das quedas. Meses = dias corridos / 30,4375. Recuperação = primeira barra que "
                          "volta ao pico anterior ao drawdown mais profundo.", "citation": CITE_ULCER}
    if len(eq) < 2:
        return {**base, "status": "not_available", "reason": "menos de 2 barras gravadas", "max_drawdown": None, "peak": None,
                "trough": None, "recovery": None, "recovered": None, "months_peak_to_trough": None, "months_to_recovery": None,
                "months_underwater": None, "ulcer_index": None, "benchmark": None}
    eps = drawdown_episodes(eq)
    ruin = ruin_cut(eq)[1]
    out = {**base, "status": "ok", "reason": None, "ulcer_index": ulcer_index(eq),
           "ruin_date": _iso(ruin), "ruin_note": ruin_reason(ruin) if ruin is not None else None}
    if not eps:
        out.update(max_drawdown=0.0, peak=None, trough=None, recovery=None, recovered=True, months_peak_to_trough=None,
                   months_to_recovery=None, months_underwater=None)
    else:
        w = deepest_episode(eps)
        out.update(max_drawdown=w.depth, peak=_iso(w.peak), trough=_iso(w.trough), recovery=_iso(w.recovery),
                   recovered=w.recovery is not None, months_peak_to_trough=_months(w.peak, w.trough),
                   months_to_recovery=_months(w.trough, w.recovery) if w.recovery is not None else None,
                   months_underwater=_months(w.peak, w.recovery if w.recovery is not None else eq.index[-1]))
    b = benchmark.reindex(eq.index).dropna() if benchmark is not None else None
    if b is not None and len(b) >= 2 and (b > 0).all():
        s = eq.reindex(b.index)          # audit M2: the strategy on the SAME bars as the benchmark
        out["benchmark"] = {"max_drawdown": _f(drawdown_series(b).min()), "ulcer_index": ulcer_index(b), "bars": int(len(b)),
                            "first": _iso(b.index[0]), "last": _iso(b.index[-1]),
                            "strategy_max_drawdown": _f(drawdown_series(s).min()) if (s > 0).all() else None,
                            "strategy_ulcer_index": ulcer_index(s) if (s > 0).all() else None,
                            "note": f"comparação nas {len(b)} barras em que o benchmark existe (de {len(eq)} do backtest); "
                                    "o drawdown da estratégia nessas barras parte do primeiro valor delas"}
    else:
        out["benchmark"] = None
    return out


def deepest_episode(eps: list):
    """The deepest drawdown episode; among episodes equally deep (1e-12 relative), the one still OPEN at the end, else the most
    recent (audit L1: a recovered first episode must not hide an equally deep one that is open)."""
    d = eps[0].depth
    tied = [e for e in eps if e.depth <= d + 1e-12 * max(1.0, abs(d))]
    open_ = [e for e in tied if e.recovery is None]
    return open_[0] if open_ else max(tied, key=lambda e: e.peak)


# --- R1: crisis windows ----------------------------------------------------------------------------------------------------

def _path_stats(v: np.ndarray) -> tuple[float | None, float | None]:
    if len(v) < 2 or not np.all(np.isfinite(v)) or np.any(v <= 0):      # audit L3: no return across a ruin
        return None, None
    run_max = np.maximum.accumulate(v)
    return _f(v[-1] / v[0] - 1.0), _f(min(0.0, float(np.min(v / run_max - 1.0))))


def window_metrics(equity: pd.Series, benchmark: pd.Series | None, windows: list[dict], config_end: date | None,
                   frequency: str) -> list[dict]:
    """Result of the stored equity inside each window (module notes; docs/ROBUSTNESS.md "Janelas de crise")."""
    eq = equity.dropna()
    dates = bar_dates(eq.index)
    vals = eq.to_numpy(dtype=float)
    bvals = benchmark.reindex(eq.index).to_numpy(dtype=float) if benchmark is not None else None
    tol = end_tolerance_days(frequency)
    out = []
    for w in windows:
        s, e = date.fromisoformat(w["start"]), date.fromisoformat(w["end"])
        item = {**w, "coverage": "none", "coverage_note": None, "effective_start": None, "effective_end": None, "bars": 0,
                "return": None, "max_drawdown": None, "benchmark_return": None, "benchmark_max_drawdown": None,
                "excess_return": None}
        inside = np.nonzero((dates >= s) & (dates <= e))[0]
        if not len(inside):
            before, after = np.nonzero(dates < s)[0], np.nonzero(dates > e)[0]
            if str(frequency) in ("1w", "1mo") and len(before) and len(after):
                # audit L7: a window shorter than one bar of a weekly / monthly run is covered by the bar that CONTAINS it
                b0, k = int(before[-1]), int(after[0])
                item.update(coverage="partial", effective_start=_iso(eq.index[b0]), effective_end=_iso(eq.index[k]), bars=1,
                            coverage_note=f"janela mais curta que uma barra ({frequency}): medida na barra que a contém, de "
                                          f"{dates[b0].isoformat()} a {dates[k].isoformat()} (inclui dias fora da janela)")
                item["return"], item["max_drawdown"] = _path_stats(vals[b0:k + 1])
                if bvals is not None:
                    item["benchmark_return"], item["benchmark_max_drawdown"] = _path_stats(bvals[b0:k + 1])
                if item["return"] is not None and item["benchmark_return"] is not None:
                    item["excess_return"] = item["return"] - item["benchmark_return"]
            else:
                item["coverage_note"] = ("o backtest não tem barra dentro da janela" if len(dates) else "backtest sem barras")
            out.append(item)
            continue
        before = np.nonzero(dates < s)[0]
        last = int(inside[-1])
        end_ok = bool((dates > e).any()) or (config_end is not None and config_end >= e and (e - dates[last]).days <= tol)
        notes = []
        if len(before):
            b0 = int(before[-1])
        else:
            b0 = int(inside[0])
            notes.append("o backtest começa depois do início da janela: medido a partir da primeira barra dentro dela")
        if not end_ok:
            notes.append("o backtest termina antes do fim da janela: medido até a última barra dentro dela")
        item["coverage"] = "full" if not notes else "partial"
        item["coverage_note"] = "; ".join(notes) or None
        item["effective_start"], item["effective_end"] = _iso(eq.index[b0]), _iso(eq.index[last])
        item["bars"] = int(len(inside))
        item["return"], item["max_drawdown"] = _path_stats(vals[b0:last + 1])
        if bvals is not None:
            item["benchmark_return"], item["benchmark_max_drawdown"] = _path_stats(bvals[b0:last + 1])
        if item["return"] is not None and item["benchmark_return"] is not None:
            item["excess_return"] = item["return"] - item["benchmark_return"]
        if b0 == last:
            item["coverage"], item["return"], item["max_drawdown"] = "partial", None, None
            item["coverage_note"] = "; ".join([*notes, "uma única barra: sem retorno mensurável"])
            item["benchmark_return"] = item["benchmark_max_drawdown"] = item["excess_return"] = None
        out.append(item)
    return out


# --- R3: causal regimes ----------------------------------------------------------------------------------------------------

def regime_frame(benchmark: pd.Series, lookback: int = REGIME_LOOKBACK,
                 min_history: int = REGIME_MIN_HISTORY) -> pd.DataFrame:
    """Per bar t, computed ONLY from the benchmark up to t (every operation is a trailing rolling / expanding window):

    sigma_t = std (ddof=1) of the benchmark's last ``lookback`` simple returns ending at t (all present);
    informative_t = sigma_t > |mean of those returns| AND at most ``REGIME_ZERO_SHARE_MAX`` of them are exactly zero - the
      volatility carries market information. Scale-free guard (audit H2): a deterministic accrual (CDI, a synthetic rate, an
      LFT) has |mean| >> std (a daily Sharpe above 1, impossible for a market price; its std is float noise), and a series
      published in steps (monthly IPCA held flat) or held flat after its data end is mostly zero returns;
    q1_t, q2_t = 1/3 and 2/3 quantiles (linear interpolation) of the INFORMATIVE sigma_s, s <= t - expanding, ``min_history``
      values needed;
    label_t = low if sigma_t <= q1_t, mid if <= q2_t, high otherwise; None when not informative or before the history.
    The label of t classifies the NEXT return (t, t+1]."""
    b = benchmark.astype(float)
    rb = b / b.shift(1) - 1.0
    roll = rb.rolling(lookback, min_periods=lookback)
    sigma = roll.std(ddof=1)
    mean_abs = roll.mean().abs()
    zero_share = (rb == 0).astype(float).where(rb.notna()).rolling(lookback, min_periods=lookback).mean()
    informative = sigma.notna() & (sigma > mean_abs) & (zero_share <= REGIME_ZERO_SHARE_MAX)
    s_inf = sigma.where(informative)
    q1 = s_inf.expanding(min_periods=min_history).quantile(1 / 3)
    q2 = s_inf.expanding(min_periods=min_history).quantile(2 / 3)
    lab = pd.Series([None] * len(b), index=b.index, dtype=object)
    ok = informative & q1.notna() & q2.notna()
    lab[ok & (sigma <= q1)] = "low"
    lab[ok & (sigma > q1) & (sigma <= q2)] = "mid"
    lab[ok & (sigma > q2)] = "high"
    return pd.DataFrame({"sigma": sigma, "informative": informative, "evaluable": sigma.notna(), "label": lab})


def regime_labels(benchmark: pd.Series, lookback: int = REGIME_LOOKBACK, min_history: int = REGIME_MIN_HISTORY) -> pd.Series:
    """Label of each bar t (``regime_frame``)."""
    return regime_frame(benchmark, lookback, min_history)["label"]


def regime_block(equity: pd.Series, rf: pd.Series | None, benchmark: pd.Series | None, ppy: float,
                 static_reason: str | None = None) -> dict:
    """Metrics per causal regime. ``static_reason``: a fact of the stored benchmark that rules the rule out (a rate / index
    series or a synthetic rate instrument, ``services.robustness``) - decided from what the run recorded, never from data."""
    rule = {"key": "benchmark_vol_terciles_v1", "lookback": REGIME_LOOKBACK, "min_history": REGIME_MIN_HISTORY,
            "description": f"Em cada barra t: volatilidade realizada do benchmark nos últimos {REGIME_LOOKBACK} retornos até t; "
                           "comparada aos tercis (1/3 e 2/3) de TODAS as volatilidades informativas observadas até t (limiares "
                           f"em expansão, a partir de {REGIME_MIN_HISTORY} valores). Uma janela só é informativa se o desvio dos "
                           "retornos supera o valor absoluto da média (um acúmulo de taxa tem média muito maior que o desvio) e "
                           f"no máximo {REGIME_ZERO_SHARE_MAX:.0%} dos retornos são exatamente zero (série em degraus ou parada). "
                           "O rótulo de t classifica o retorno seguinte (t, t+1]: só dados até t entram na regra."}
    empty = {"rule": rule, "regimes": [], "unclassified_bars": None, "uninformative_bars": None, "ruin_note": None,
             "dates": {"first_classified": None, "last": None}}
    if benchmark is None or benchmark.reindex(equity.index).notna().sum() < 2:
        return {"status": "not_available", "reason": "o backtest não gravou um benchmark: a regra de regime usa o benchmark",
                **empty}
    if static_reason:
        return {"status": "not_available", "reason": static_reason, **empty}
    eq, ruin = ruin_cut(equity)
    rets, ex = excess_returns(eq, rf)
    b = benchmark.reindex(eq.index)
    fr = regime_frame(b)
    lab = fr["label"].shift(1).reindex(rets.index)
    uninf = int((fr["evaluable"] & ~fr["informative"]).shift(1, fill_value=False).reindex(rets.index, fill_value=False).sum())
    rb = (b / b.shift(1) - 1.0).reindex(rets.index)
    classified = lab.notna()
    ruin_note = (ruin_reason(ruin) + ": só as barras anteriores são classificadas") if ruin is not None else None
    if not classified.any():
        evaluable, informative = int(fr["evaluable"].sum()), int(fr["informative"].sum())
        if evaluable and not informative:
            why = ("a volatilidade realizada do benchmark não é informativa (série de taxa, acúmulo contratual ou publicada em "
                   "degraus): os regimes não se aplicam")
        else:
            why = (f"histórico curto: a regra precisa de {REGIME_LOOKBACK + REGIME_MIN_HISTORY} barras de benchmark "
                   "informativas antes do primeiro rótulo")
        if ruin is not None:
            why = f"{why}; {ruin_note}"
        return {"status": "not_available", **empty, "unclassified_bars": int(len(rets)), "uninformative_bars": uninf,
                "ruin_note": ruin_note, "reason": why}
    n_cls = int(classified.sum())
    regimes = []
    for k in REGIME_KEYS:
        m = (lab == k).to_numpy()
        r, x, br = rets[m], ex[m], rb[m].dropna()
        n = int(m.sum())
        sd = float(x.std(ddof=1)) if n >= 2 else float("nan")
        regimes.append({
            "key": k, "label": REGIME_LABELS[k], "bars": n, "share": n / n_cls,
            "annualized_return": _f(r.mean() * ppy) if n else None,
            "annualized_volatility": _f(r.std(ddof=1) * math.sqrt(ppy)) if n >= 2 else None,
            "annualized_excess_return": _f(x.mean() * ppy) if n else None,
            "sharpe": _f(x.mean() / sd * math.sqrt(ppy)) if n >= 2 and sd > ZERO_TOL else None,
            "total_return": _f((1.0 + r).prod() - 1.0) if n else None,
            "benchmark_annualized_return": _f(br.mean() * ppy) if len(br) else None,
            "enough_bars": n >= REGIME_MIN_BARS})
    first = rets.index[classified.to_numpy()][0]
    return {"status": "ok", "reason": None, "rule": rule, "regimes": regimes, "unclassified_bars": int(len(rets)) - n_cls,
            "uninformative_bars": uninf, "ruin_note": ruin_note,
            "dates": {"first_classified": _iso(first), "last": _iso(rets.index[-1])}}


# --- start year x horizon heatmap ------------------------------------------------------------------------------------------

def _ym(y: int, m: int) -> str:
    return f"{y:04d}-{m:02d}"


def heatmap(equity: pd.Series, config_start: date, config_end: date, frequency: str, currency: str | None,
            ipca: dict[str, float] | None, ipca_reason: str | None = None) -> dict:
    """CAGR per calendar start year x horizon from the stored equity (docs/ROBUSTNESS.md "Mapa início x horizonte").

    ``ipca``: {"YYYY-MM": monthly % change} of the stored IPCA series (None = not read)."""
    definition = ("Retorno anual composto (por ano-calendário) entre o fechamento do último pregão do ano anterior ao ano de "
                  "início e o último pregão do ano final; o primeiro ano só entra se o backtest começa nos primeiros dias "
                  "de janeiro (partindo da sua primeira barra). Real = deflacionado pelo IPCA mensal dos mesmos meses.")
    eq, ruin = ruin_cut(equity)
    ruin_note = (ruin_reason(ruin) + ": só os anos completos antes dela entram no mapa") if ruin is not None else None
    if ruin is not None and len(eq):
        config_end = min(config_end, bar_dates(eq.index)[-1])         # the run ends, for the map, at its last solvent bar
    dates = bar_dates(eq.index)
    vals = eq.to_numpy(dtype=float)
    tol = end_tolerance_days(frequency)
    na = {"basis": "nominal", "basis_note": None, "start_years": [], "horizons": [], "nominal": [], "real": None, "periods": [],
          "deflator": {"series": "IPCA", "status": "not_available", "reason": None, "months": None, "note": None},
          "definition": definition, "ruin_note": ruin_note}
    if len(eq) < 2:
        return {"status": "not_available", "reason": ruin_note or "menos de 2 barras gravadas", **na}
    years = sorted({d.year for d in dates})
    complete = []
    for y in years:
        ye = date(y, 12, 31)
        in_y = np.nonzero(np.array([d.year == y for d in dates]))[0]
        if len(in_y) and ((dates > ye).any() or (config_end >= ye and (ye - dates[in_y[-1]]).days <= tol)):
            complete.append(y)
    def anchor_start(y: int) -> int | None:
        prev = np.nonzero(dates <= date(y - 1, 12, 31))[0]
        if len(prev):
            return int(prev[-1])
        if dates[0].year == y and (dates[0] - date(y, 1, 1)).days <= tol and config_start <= dates[0]:
            return 0
        return None

    def anchor_end(y: int) -> int:
        return int(np.nonzero(dates <= date(y, 12, 31))[0][-1])

    starts = [y for y in complete if anchor_start(y) is not None]
    if not starts:
        return {"status": "not_available", "reason": "o backtest não cobre nenhum ano-calendário completo" +
                (f" ({ruin_note})" if ruin_note else ""), **na}
    last = max(complete)
    starts = [y for y in starts if y <= last]
    horizons = list(range(1, last - starts[0] + 2))
    need = [_ym(y, m) for y in range(starts[0], last + 1) for m in range(1, 13)]
    if (currency or "").upper() != "BRL":
        real_ok, note = False, f"moeda do backtest {currency}: o IPCA só deflaciona valores em BRL; mostrado o retorno nominal"
    elif ipca is None:
        real_ok, note = False, f"IPCA não disponível ({ipca_reason or 'série não lida'}); mostrado o retorno nominal"
    else:
        missing = [k for k in need if k not in ipca or ipca[k] is None or not math.isfinite(ipca[k])]
        real_ok = not missing
        note = None if real_ok else (f"IPCA gravado não cobre {len(missing)} mês(es) necessários (primeiro: {missing[0]}); "
                                     "mostrado o retorno nominal")
    nominal, real, periods = [], [], []
    for y in starts:
        rn, rr, rp = [], [], []
        s = anchor_start(y)
        for h in horizons:
            e_year = y + h - 1
            if e_year > last or e_year not in complete or vals[s] <= 0:
                rn.append(None), rr.append(None), rp.append(None)
                continue
            e = anchor_end(e_year)
            g = vals[e] / vals[s]
            rn.append(_f(g ** (1.0 / h) - 1.0) if g > 0 else -1.0)
            if real_ok:
                infl = float(np.prod([1.0 + ipca[_ym(yy, m)] / 100.0 for yy in range(y, e_year + 1) for m in range(1, 13)]))
                rr.append(_f((g / infl) ** (1.0 / h) - 1.0) if g > 0 else -1.0)
            else:
                rr.append(None)
            rp.append({"start": dates[s].isoformat(), "end": dates[e].isoformat()})
        nominal.append(rn), real.append(rr), periods.append(rp)
    deflator = {"series": "IPCA", "status": "ok" if real_ok else "not_available", "reason": None if real_ok else note,
                "months": [need[0], need[-1]] if real_ok else None,
                "note": "Deflator ex post: variação mensal do IPCA (IBGE, série BCB SGS 433) como gravada na plataforma no "
                        "momento da consulta; não é um insumo de decisão do backtest."}
    return {"status": "ok", "reason": None, "basis": "real" if real_ok else "nominal", "basis_note": None if real_ok else note,
            "start_years": starts, "horizons": horizons, "nominal": nominal, "real": real if real_ok else None,
            "periods": periods, "deflator": deflator, "definition": definition, "ruin_note": ruin_note}


# --- R2: break-even by interpolation ---------------------------------------------------------------------------------------

def break_even_axis(xs: list[float], ms: list[float | None]) -> dict:
    """Along ascending ``xs`` (costs) with metric values ``ms``. Reported as ``crossed`` ONLY for the sign pattern
    + ... + - ... - with no gap (every cell computed): the metric is > 0 at the lowest cost, stays > 0 up to a pair of
    ADJACENT cells where it becomes <= 0 and stays <= 0 after - then x* = x_a + (x_b - x_a) m_a / (m_a - m_b), linear
    interpolation between those two computed cells (never a backtest; labelled as interpolated). All > 0: always_positive;
    all <= 0: always_non_positive; any other pattern (a missing cell, a non-monotone sign, the lowest-cost cell <= 0 and a
    later one > 0): not_computable (audit M3)."""
    vals = [m if m is not None and math.isfinite(m) else None for m in ms]
    if not vals or any(m is None for m in vals):
        return {"status": "not_computable", "value": None, "between": None}
    pos = [m > 0 for m in vals]
    if all(pos):
        return {"status": "always_positive", "value": None, "between": None}
    if not any(pos):
        return {"status": "always_non_positive", "value": None, "between": None}
    k = pos.index(False)
    if k == 0 or any(pos[k:]):
        return {"status": "not_computable", "value": None, "between": None}
    xa, ma, xb, mb = xs[k - 1], vals[k - 1], xs[k], vals[k]
    return {"status": "crossed", "value": xa + (xb - xa) * ma / (ma - mb), "between": [xa, xb]}


# --- R1: synthetic instantaneous shock -------------------------------------------------------------------------------------

SHOCK_METHOD = ("Choque instantâneo e LINEAR sobre as posições gravadas na barra: variação do patrimônio = soma de "
                "peso x choque de cada posição (peso = exposição com sinal / patrimônio; futuros pelo nocional). O choque é "
                "um retorno de PREÇO aplicado igualmente a cada posição - inclusive títulos de renda fixa e o nocional de "
                "futuros -, não um choque de taxa de juros. Não é uma nova simulação: sem trajetória, sem rebalanceamento, "
                "sem convexidade, sem efeito cambial de segunda ordem, sem liquidez, sem chamada de margem.")


def shock(weights: dict[str, float], equity: float, move: float, overrides: dict[str, float]) -> dict:
    rows = []
    for sym, w in weights.items():
        mv = overrides.get(sym, move)
        rows.append({"symbol": sym, "weight": w, "move": mv, "pnl_fraction": w * mv, "pnl": w * mv * equity})
    rows.sort(key=lambda r: (-abs(r["pnl"]), r["symbol"]))
    frac = float(sum(r["pnl_fraction"] for r in rows))
    ruin = (1.0 + frac) <= 0
    return {"equity": equity, "pnl": frac * equity, "pnl_fraction": frac, "equity_after": equity * (1.0 + frac),
            "ruin": ruin, "ruin_note": ("o choque linear leva o patrimônio a zero ou abaixo (perda maior que o patrimônio, "
                                        "possível com alavancagem ou futuros); na prática haveria liquidação antes")
            if ruin else None,
            "gross_exposure": float(sum(abs(w) for w in weights.values())), "net_exposure": float(sum(weights.values())),
            "positions": rows, "method": SHOCK_METHOD}


# --- R4: criteria panel ----------------------------------------------------------------------------------------------------

def _row(key, label, value, unit, status, reason, threshold, source, study_id=None) -> dict:
    """One panel row. ``status``: ok / attention (about the value - or, for a study outcome without a number, about that
    outcome - against the stated rule), info (a value exists but the rule has no reference to judge it, e.g. no benchmark) or
    not_available (no value and nothing to judge). Invariant: not_available => value null; a value => ok / attention / info."""
    value = _f(value) if value is not None else None
    if status == "not_available":
        value = None
    return {"key": key, "label": label, "value": value, "unit": unit, "status": status, "reason": reason,
            "threshold": threshold, "source": source, "study_id": study_id}


def fmt_vs(v: float, threshold: float, pct: bool = False) -> str:
    """``v`` with enough decimals that its text never equals the threshold's unless the values are equal (audit L8)."""
    for d in range(2 if pct else 4, 12):
        txt = f"{v:.{d}%}" if pct else f"{v:.{d}f}"
        shown = float(txt.rstrip("%")) / (100 if pct else 1)
        if shown != threshold or v == threshold:
            return txt
    return repr(v)


def criteria(sharpe: dict, drawdown: dict, windows: list[dict], regimes: dict, pbo: dict | None, cost: dict | None,
             delay: dict | None = None) -> list[dict]:
    """The rows of the panel (docs/ROBUSTNESS.md "Painel"), in fixed order: the nine of B4.3 and, last, ``delay_break_even`` (V12:
    the execution-delay study ``delay`` = ``services.robustness.linked_delay_study``). No total, no ranking."""
    rows = []
    psr = sharpe.get("psr")
    if psr is None:
        rows.append(_row("psr", "Sharpe probabilístico (PSR)", None, "probability", "not_available",
                         sharpe.get("reason") or "não calculável", f"ok se PSR >= {PSR_MIN:.2f}", CITE_PSR))
    else:
        t = fmt_vs(psr, PSR_MIN)
        rows.append(_row("psr", "Sharpe probabilístico (PSR)", psr, "probability", "ok" if psr >= PSR_MIN else "attention",
                         f"PSR {t} >= {PSR_MIN:.2f}: Sharpe positivo com 95% de confiança" if psr >= PSR_MIN else
                         f"PSR {t} < {PSR_MIN:.2f}: o Sharpe positivo não é significativo a 5%",
                         f"ok se PSR >= {PSR_MIN:.2f}", CITE_PSR))
    d = sharpe.get("dsr") or {}
    dv = d.get("value")
    if dv is None:
        rows.append(_row("dsr", "Sharpe deflacionado (DSR)", None, "probability", "not_available",
                         d.get("reason") or "não calculável", f"ok se DSR >= {DSR_MIN:.2f}", CITE_DSR))
    else:
        t = fmt_vs(dv, DSR_MIN)
        rows.append(_row("dsr", "Sharpe deflacionado (DSR)", dv, "probability", "ok" if dv >= DSR_MIN else "attention",
                         f"DSR {t} com {d['n_trials']} tentativas (N dos runs gravados no instante da consulta): " +
                         ("significativo a 5% mesmo contando as tentativas" if dv >= DSR_MIN else
                          "não significativo a 5% quando se contam as tentativas"),
                         f"ok se DSR >= {DSR_MIN:.2f}", CITE_DSR))
    if pbo and pbo.get("value") is not None:
        v = pbo["value"]
        rows.append(_row("pbo", "Probabilidade de sobreajuste (PBO)", v, "probability", "ok" if v < PBO_MAX else "attention",
                         f"PBO {fmt_vs(v, PBO_MAX, pct=True)} no estudo de sensibilidade mais recente da mesma estratégia, "
                         "ativos e frequência" +
                         (": escolher a melhor combinação dentro da amostra não é melhor que o acaso" if v >= PBO_MAX else ""),
                         f"ok se PBO < {PBO_MAX:.2f}", CITE_PBO, pbo.get("study_id")))
    else:
        rows.append(_row("pbo", "Probabilidade de sobreajuste (PBO)", None, "probability", "not_available",
                         (pbo or {}).get("reason") or "nenhum estudo de sensibilidade da mesma estratégia, ativos e frequência "
                                                       "com PBO calculado", f"ok se PBO < {PBO_MAX:.2f}", CITE_PBO))
    bench = drawdown.get("benchmark")
    same = "ok se não for pior que o do benchmark nas mesmas barras (as barras em que o benchmark existe)"
    for key, label, field in (("max_drawdown", "Drawdown máximo", "max_drawdown"), ("ulcer_index", "Ulcer index", "ulcer_index")):
        v = drawdown.get(field)
        if v is None:
            rows.append(_row(key, label, None, "fraction", "not_available", drawdown.get("reason") or "não calculável", same,
                             PLATFORM))
            continue
        sv = bench.get(f"strategy_{field}") if bench else None
        if not bench or bench.get(field) is None or sv is None:
            rows.append(_row(key, label, v, "fraction", "info",
                             "sem referência: o backtest não gravou um benchmark para comparar (valor do backtest inteiro)",
                             same, PLATFORM))
            continue
        bv = bench[field]
        worse = sv < bv if field == "max_drawdown" else sv > bv
        rows.append(_row(key, label, sv, "fraction", "attention" if worse else "ok",
                         f"nas {bench['bars']} barras em que o benchmark existe: {sv:.2%} contra {bv:.2%} do benchmark "
                         f"({'pior' if worse else 'não é pior'})", same, PLATFORM))
    rule_rec = "ok se o drawdown máximo foi recuperado até o fim"
    if drawdown.get("status") != "ok":
        rows.append(_row("recovery", "Recuperação do drawdown máximo", None, "months", "not_available",
                         drawdown.get("reason") or "não calculável", rule_rec, PLATFORM))
    elif drawdown.get("recovered"):
        mt = drawdown.get("months_to_recovery")
        rows.append(_row("recovery", "Recuperação do drawdown máximo", mt if mt is not None else 0.0, "months", "ok",
                         "sem drawdown" if mt is None else f"recuperado em {mt:.1f} meses após o fundo", rule_rec, PLATFORM))
    else:
        rows.append(_row("recovery", "Recuperação do drawdown máximo", drawdown.get("months_underwater"), "months", "attention",
                         f"não recuperado até o fim do backtest ({drawdown.get('months_underwater'):.1f} meses abaixo do pico)",
                         rule_rec, PLATFORM))
    full = [w for w in windows if w["coverage"] == "full" and w["return"] is not None]
    rule_w = "ok se, na pior janela coberta por inteiro, o retorno não ficou abaixo do benchmark"
    if not full:
        rows.append(_row("worst_window", "Pior janela de crise", None, "fraction", "not_available",
                         "nenhuma janela de crise coberta por inteiro pelo backtest", rule_w, PLATFORM))
    else:
        w = min(full, key=lambda x: x["return"])
        if w["benchmark_return"] is None:
            rows.append(_row("worst_window", "Pior janela de crise", w["return"], "fraction", "info",
                             f"sem referência: {w['label']}: {w['return']:.2%}; sem benchmark gravado na janela para comparar",
                             rule_w, PLATFORM))
        else:
            below = w["return"] < w["benchmark_return"]
            rows.append(_row("worst_window", "Pior janela de crise", w["return"], "fraction", "attention" if below else "ok",
                             f"{w['label']}: {w['return']:.2%} contra {w['benchmark_return']:.2%} do benchmark", rule_w,
                             PLATFORM))
    rule_c = "ok se o resultado fica positivo em toda a grade de custos do estudo"
    st = (cost or {}).get("status")
    if st == "crossed":
        rows.append(_row("cost_break_even", "Custo de equilíbrio (interpolado)", cost.get("value"), "cost_fraction", "attention",
                         "o resultado cruza zero dentro da grade testada (comissão de equilíbrio ~"
                         f"{(cost.get('value') or 0):.4%} na linha de slippage deste backtest, interpolada entre células "
                         "calculadas)", rule_c, PLATFORM, cost.get("study_id")))
    elif st in ("always_positive", "always_non_positive"):      # the study answered; there is no break-even number
        rows.append(_row("cost_break_even", "Custo de equilíbrio (interpolado)", None, "cost_fraction",
                         "ok" if st == "always_positive" else "attention",
                         ("o resultado fica positivo em toda a grade de custos testada" if st == "always_positive" else
                          "o resultado não é positivo em nenhum ponto da grade de custos testada") +
                         " - não há custo de equilíbrio dentro da grade", rule_c, PLATFORM, cost.get("study_id")))
    else:
        rows.append(_row("cost_break_even", "Custo de equilíbrio (interpolado)", None, "cost_fraction", "not_available",
                         (cost or {}).get("reason") or "este backtest não é célula de um estudo custo × slippage", rule_c,
                         PLATFORM, (cost or {}).get("study_id")))
    used = [r for r in regimes.get("regimes") or [] if r["enough_bars"] and r["annualized_excess_return"] is not None]
    rule_r = "ok se o retorno excedente tem o mesmo sinal em todos os regimes com retornos suficientes"
    if regimes.get("status") != "ok" or len(used) < 2:
        rows.append(_row("regime_dispersion", "Dispersão entre regimes", None, "sharpe", "not_available",
                         regimes.get("reason") or f"menos de 2 regimes com ao menos {REGIME_MIN_BARS} retornos", rule_r,
                         PLATFORM))
    else:
        sh = [r["sharpe"] for r in used if r["sharpe"] is not None]
        signs = {r["annualized_excess_return"] > 0 for r in used}
        rows.append(_row("regime_dispersion", "Dispersão entre regimes", (max(sh) - min(sh)) if len(sh) >= 2 else None,
                         "sharpe", "attention" if len(signs) > 1 else "ok",
                         ("o retorno excedente muda de sinal entre regimes: o resultado depende do regime" if len(signs) > 1
                          else "o retorno excedente tem o mesmo sinal em todos os regimes") +
                         " (valor = maior menos menor Sharpe entre regimes)", rule_r, PLATFORM))
    rule_d = "ok se o resultado fica positivo em todos os atrasos de execução testados no estudo"
    label_d = "Atraso de execução de equilíbrio (interpolado)"
    st = (delay or {}).get("status")
    if st == "crossed":
        rows.append(_row("delay_break_even", label_d, delay.get("value"), "bars", "attention",
                         f"o resultado cruza zero dentro dos atrasos testados (~{(delay.get('value') or 0):.2f} barras, "
                         "interpolado entre células calculadas)", rule_d, PLATFORM, delay.get("study_id")))
    elif st in ("always_positive", "always_non_positive"):
        rows.append(_row("delay_break_even", label_d, None, "bars", "ok" if st == "always_positive" else "attention",
                         ("o resultado fica positivo em todos os atrasos testados" if st == "always_positive" else
                          "o resultado não é positivo em nenhum dos atrasos testados") +
                         " - não há atraso de equilíbrio dentro do estudo", rule_d, PLATFORM, delay.get("study_id")))
    else:
        rows.append(_row("delay_break_even", label_d, None, "bars", "not_available",
                         (delay or {}).get("reason") or "este backtest não é célula de um estudo de atraso de execução", rule_d,
                         PLATFORM, (delay or {}).get("study_id")))
    return rows


__all__ = ["sharpe_block", "dsr_block", "drawdown_block", "ulcer_index", "window_metrics", "regime_labels", "regime_block",
           "heatmap", "break_even_axis", "ruin_cut", "regime_frame", "deepest_episode", "fmt_vs", "shock", "criteria", "excess_returns", "bar_dates", "end_tolerance_days"]
