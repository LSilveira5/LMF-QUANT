"""Definitions of every reported metric: the text the UI shows when a metric is clicked.

Single source of truth next to the code that computes them (analytics/metrics.py,
analytics/performance.py, analytics/relative.py, analytics/trades.py, risk/, research/).
A test checks that every metric a backtest reports has a definition here.

Fields: name, formula (plain text), unit (return | ratio | currency | count | days | date |
fraction | number), annualization (how the per-bar value becomes annual, or null), notes.
"""

# ruff: noqa: E501  (a table of user-facing texts: one metric per line reads better than wrapped strings)
from __future__ import annotations

R, RATIO, CUR, CNT, DAYS, DATE, FRAC, NUM = "return", "ratio", "currency", "count", "days", "date", "fraction", "number"
SQRT = ("valor por barra x raiz(ppy); ppy = barras por ano: 1d = 252 em calendários de bolsa, 365 quando a carteira "
        "tem ativo 24/7 (cripto); 1w = 52, 1mo = 12 (o valor usado fica no backtest)")
GEOM = "geométrica: (1 + total)^(ppy / n) - 1"


def _d(name: str, formula: str, unit: str, annualization: str | None = None, notes: str = "") -> dict:
    return {"name": name, "formula": formula, "unit": unit, "annualization": annualization, "notes": notes}


DEFINITIONS: dict[str, dict] = {
    # --- sample --------------------------------------------------------------------------
    "start": _d("Início da amostra", "primeira barra da amostra (após o aquecimento)", DATE),
    "end": _d("Fim da amostra", "última barra da amostra", DATE),
    "observations": _d("Observações", "número de retornos por barra r_t = V_t / V_{t-1} - 1", CNT),
    "years": _d("Anos", "(fim - início) em dias corridos / 365,25", NUM),
    "final_equity": _d("Patrimônio final", "V_T (caixa + posições marcadas no fechamento)", CUR),
    # --- return ------------------------------------------------------------------------------
    "total_return": _d("Retorno total", "V_T / V_0 - 1", R),
    "cagr": _d("CAGR", "(V_T / V_0)^(365,25 / dias corridos) - 1", R, "calendário (dias corridos)"),
    "annualized_return": _d("Retorno anualizado", "(1 + retorno total)^(ppy / n) - 1", R, GEOM),
    "risk_free_annualized": _d("Taxa livre de risco (a.a.)", "(prod(1 + rf_t))^(ppy / n) - 1 da série usada", R, GEOM),
    "excess_return": _d("Retorno em excesso", "CAGR - taxa livre de risco anualizada no período", R),
    "best_period": _d("Melhor barra", "max_t r_t", R),
    "worst_period": _d("Pior barra", "min_t r_t", R),
    "positive_periods": _d("Barras positivas", "fração de barras com r_t > 0", FRAC),
    # --- risk --------------------------------------------------------------------------------
    "annualized_volatility": _d("Volatilidade", "desvio-padrão amostral (ddof=1) de r_t", R, SQRT),
    "downside_volatility": _d("Volatilidade negativa", "sqrt(média(min(r_t - rf_t, 0)^2)) sobre TODAS as barras", R, SQRT),
    "max_drawdown": _d("Drawdown máximo", "min_t (V_t / max_{s<=t} V_s - 1)", R),
    "average_drawdown": _d("Drawdown médio", "média das profundidades dos episódios (pico -> fundo -> recuperação)", R),
    "max_drawdown_duration_days": _d("Maior duração de drawdown", "dias corridos do pico à recuperação (ou ao fim, se não recuperou)", DAYS),
    "max_drawdown_peak": _d("Pico do maior drawdown", "data do pico", DATE),
    "max_drawdown_trough": _d("Fundo do maior drawdown", "data do fundo", DATE),
    "max_drawdown_recovery": _d("Recuperação do maior drawdown", "primeira data que supera o pico (vazio = não recuperou)", DATE),
    "var_95": _d("VaR 95% (histórico)", "quantil 5% de r_t (interpolação linear); negativo = perda", R, None, "por barra"),
    "cvar_95": _d("CVaR 95% (histórico)", "média de r_t <= VaR 95%", R, None, "por barra"),
    # --- risk-adjusted -----------------------------------------------------------------------
    "sharpe": _d("Sharpe", "média(r_t - rf_t) / desvio(r_t - rf_t)", RATIO, SQRT,
                 "dispersão < 1e-12 é tratada como zero (resultado indefinido)"),
    "sortino": _d("Sortino", "média(r_t - rf_t) / sqrt(média(min(r_t - rf_t, 0)^2))", RATIO, SQRT),
    "calmar": _d("Calmar", "CAGR / |drawdown máximo|", RATIO),
    "omega": _d("Omega", "soma dos ganhos acima de 0 / soma das perdas abaixo de 0", RATIO),
    # --- activity & costs ----------------------------------------------------------------------
    "annual_turnover": _d("Turnover anual", "soma(valor negociado / patrimônio anterior) / anos", FRAC),
    "average_exposure": _d("Exposição média", "média de soma|valor das posições| / patrimônio", FRAC),
    "time_in_market": _d("Tempo no mercado", "fração de barras com exposição bruta > 0", FRAC),
    "total_commission": _d("Comissões", "soma de taxa x notional + taxa fixa por ordem", CUR),
    "total_slippage": _d("Slippage", "soma de |quantidade| x preço de referência x slippage", CUR),
    "number_of_orders": _d("Ordens", "ordens executadas no período", CNT),
    "open_trades": _d("Trades abertos", "trades ainda abertos no fim (marcados a mercado, fora das estatísticas)", CNT),
    # --- trades ------------------------------------------------------------------------------------
    "number_of_trades": _d("Trades", "trades fechados: abre quando a posição sai de zero, fecha quando volta a zero", CNT),
    "win_rate": _d("Taxa de acerto", "trades com P&L > 0 / trades fechados", FRAC, None, "P&L líquido de comissões"),
    "loss_rate": _d("Taxa de erro", "trades com P&L < 0 / trades fechados", FRAC),
    "average_win": _d("Ganho médio", "média do P&L dos trades vencedores", CUR),
    "average_loss": _d("Perda média", "média do P&L dos trades perdedores", CUR),
    "profit_factor": _d("Profit factor", "soma dos ganhos / |soma das perdas|", RATIO),
    "expectancy": _d("Expectativa", "P&L médio por trade fechado", CUR),
    "average_holding_bars": _d("Duração média", "barras entre abertura e fechamento do trade", NUM),
    # --- relative to the benchmark ---------------------------------------------------------------
    "beta": _d("Beta", "Cov(r_p, r_b) / Var(r_b) (amostral)", RATIO),
    "alpha": _d("Alfa (Jensen)", "[média(r_p - rf) - beta x média(r_b - rf)] x ppy", R, "aritmética x ppy"),
    "correlation": _d("Correlação", "correlação de Pearson entre r_p e r_b", RATIO),
    "tracking_error": _d("Tracking error", "desvio(r_p - r_b)", R, SQRT),
    "information_ratio": _d("Information ratio", "média(r_p - r_b) x ppy / tracking error", RATIO),
    "active_return": _d("Retorno ativo", "retorno anualizado da carteira - do benchmark", R, GEOM),
    "strategy_return": _d("Retorno da estratégia", "retorno total da carteira na amostra", R),
    "benchmark_return": _d("Retorno do benchmark", "retorno total do benchmark na amostra", R),
    # --- ex-ante risk (risk report) -------------------------------------------------------------
    "ex_ante_volatility": _d("Volatilidade ex-ante", "sqrt(w' Σ w), pesos do último fechamento, Σ da janela", R, SQRT),
    "var_parametric": _d("VaR paramétrico", "-z_α x sqrt(w' Σ w) (normal, média zero, 1 barra)", R),
    "var_historical": _d("VaR histórico (pesos atuais)", "quantil 1-α de R w na janela", R),
    "es_historical": _d("ES histórico (pesos atuais)", "média de R w nos cenários <= VaR", R),
    # --- research ---------------------------------------------------------------------------------------
    "dsr": _d("Deflated Sharpe", "P(SR verdadeiro > SR máximo esperado entre N tentativas), Bailey & López de Prado (2014)",
              FRAC, None, "N = combinações testadas (no estudo e acumuladas)"),
    "pbo": _d("PBO", "fração das divisões CSCV em que a melhor configuração in-sample fica abaixo da mediana "
                     "out-of-sample (logit <= 0), Bailey et al. (2017)", FRAC),
    "ic": _d("IC", "correlação de Spearman entre score e retorno seguinte, por data; média, IR = média/desvio", RATIO),
    "fama_macbeth": _d("Fama-MacBeth", "média das inclinações das regressões cross-section; t = média / desvio x sqrt(n)",
                       RATIO),
}

ALIASES = {"sharpe_ratio": "sharpe"}


def definition(key: str) -> dict | None:
    return DEFINITIONS.get(ALIASES.get(key, key))
