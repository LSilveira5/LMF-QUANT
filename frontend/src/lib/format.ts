const nf = (min: number, max: number) =>
  new Intl.NumberFormat("pt-BR", { minimumFractionDigits: min, maximumFractionDigits: max });

export const DASH = "—";

export function pct(v: unknown, digits = 2): string {
  return typeof v === "number" && Number.isFinite(v) ? `${nf(digits, digits).format(v * 100)}%` : DASH;
}

/** A value that would print as "-0,0…" at `digits` decimals (negative zero or a tiny negative) becomes 0; anything else is kept. */
export function noNegativeZero(v: unknown, digits: number): unknown {
  if (typeof v !== "number" || !Number.isFinite(v)) return v;
  return v < 0 && Number(Math.abs(v).toFixed(digits)) === 0 ? 0 : Object.is(v, -0) ? 0 : v;
}

/** pct() that never shows "-0,0%" (B4.2a portfolio sections). */
export const pctNz = (v: unknown, digits = 2): string => pct(noNegativeZero(typeof v === "number" ? v * 100 : v, digits) === 0 ? 0 : v, digits);
/** num() that never shows "-0,00". */
export const numNz = (v: unknown, digits = 2): string => num(noNegativeZero(v, digits), digits);
/** money() that never shows "-R$ 0,00". */
export const moneyNz = (v: unknown, currency = "BRL", digits = 0): string => money(noNegativeZero(v, digits), currency, digits);

export function num(v: unknown, digits = 2): string {
  return typeof v === "number" && Number.isFinite(v) ? nf(digits, digits).format(v) : DASH;
}

export function money(v: unknown, currency = "BRL", digits = 0): string {
  return typeof v === "number" && Number.isFinite(v)
    ? new Intl.NumberFormat("pt-BR", { style: "currency", currency, maximumFractionDigits: digits, minimumFractionDigits: digits }).format(v)
    : DASH;
}

export function date(v: unknown): string {
  return typeof v === "string" && v ? v.slice(0, 10) : DASH;
}

export function signClass(v: unknown): string {
  return typeof v === "number" ? (v > 0 ? "pos" : v < 0 ? "neg" : "") : "";
}

/** Metric catalog: label + formatter. Only metrics listed here are shown in tables. */
export const METRICS: Array<{ key: string; label: string; fmt: (v: unknown) => string; group: string }> = [
  { key: "total_return", label: "Total Return", fmt: (v) => pct(v), group: "Retorno" },
  { key: "cagr", label: "CAGR", fmt: (v) => pct(v), group: "Retorno" },
  { key: "annualized_return", label: "Annualized Return", fmt: (v) => pct(v), group: "Retorno" },
  { key: "excess_return", label: "Excess Return (vs rf)", fmt: (v) => pct(v), group: "Retorno" },
  { key: "risk_free_annualized", label: "Risk-free (a.a.)", fmt: (v) => pct(v), group: "Retorno" },
  { key: "best_period", label: "Best Period", fmt: (v) => pct(v), group: "Retorno" },
  { key: "worst_period", label: "Worst Period", fmt: (v) => pct(v), group: "Retorno" },
  { key: "annualized_volatility", label: "Volatility", fmt: (v) => pct(v), group: "Risco" },
  { key: "downside_volatility", label: "Downside Volatility", fmt: (v) => pct(v), group: "Risco" },
  { key: "max_drawdown", label: "Max Drawdown", fmt: (v) => pct(v), group: "Risco" },
  { key: "average_drawdown", label: "Average Drawdown", fmt: (v) => pct(v), group: "Risco" },
  { key: "max_drawdown_duration_days", label: "Max DD Duration (days)", fmt: (v) => num(v, 0), group: "Risco" },
  { key: "var_95", label: "VaR 95% (per bar)", fmt: (v) => pct(v), group: "Risco" },
  { key: "cvar_95", label: "CVaR 95% (per bar)", fmt: (v) => pct(v), group: "Risco" },
  { key: "sharpe", label: "Sharpe", fmt: (v) => num(v), group: "Ajustado ao risco" },
  { key: "sortino", label: "Sortino", fmt: (v) => num(v), group: "Ajustado ao risco" },
  { key: "calmar", label: "Calmar", fmt: (v) => num(v), group: "Ajustado ao risco" },
  { key: "omega", label: "Omega", fmt: (v) => num(v), group: "Ajustado ao risco" },
  { key: "number_of_trades", label: "Closed Trades", fmt: (v) => num(v, 0), group: "Trades" },
  { key: "win_rate", label: "Win Rate", fmt: (v) => pct(v, 1), group: "Trades" },
  { key: "loss_rate", label: "Loss Rate", fmt: (v) => pct(v, 1), group: "Trades" },
  { key: "average_win", label: "Average Win", fmt: (v) => num(v), group: "Trades" },
  { key: "average_loss", label: "Average Loss", fmt: (v) => num(v), group: "Trades" },
  { key: "profit_factor", label: "Profit Factor", fmt: (v) => num(v), group: "Trades" },
  { key: "expectancy", label: "Expectancy", fmt: (v) => num(v), group: "Trades" },
  { key: "average_holding_bars", label: "Avg Holding (bars)", fmt: (v) => num(v, 1), group: "Trades" },
  { key: "annual_turnover", label: "Turnover (a.a.)", fmt: (v) => pct(v, 0), group: "Trades" },
  { key: "time_in_market", label: "Time in Market", fmt: (v) => pct(v, 1), group: "Trades" },
  { key: "total_commission", label: "Commission Paid", fmt: (v) => num(v), group: "Trades" },
  { key: "total_slippage", label: "Slippage Cost", fmt: (v) => num(v), group: "Trades" },
];

export const RELATIVE: Array<{ key: string; label: string; fmt: (v: unknown) => string }> = [
  { key: "strategy_return", label: "Strategy Return", fmt: (v) => pct(v) },
  { key: "benchmark_return", label: "Benchmark Return", fmt: (v) => pct(v) },
  { key: "active_return", label: "Active Return (a.a.)", fmt: (v) => pct(v) },
  { key: "alpha", label: "Alpha (a.a.)", fmt: (v) => pct(v) },
  { key: "beta", label: "Beta", fmt: (v) => num(v) },
  { key: "correlation", label: "Correlation", fmt: (v) => num(v) },
  { key: "tracking_error", label: "Tracking Error", fmt: (v) => pct(v) },
  { key: "information_ratio", label: "Information Ratio", fmt: (v) => num(v) },
];
