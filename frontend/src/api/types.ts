export type Metrics = Record<string, number | string | null | Drawdown[] | undefined> & {
  drawdowns?: Drawdown[];
};

export interface Drawdown {
  peak: string;
  trough: string;
  recovery: string | null;
  depth: number;
  bars_to_trough: number;
  bars_to_recovery: number | null;
  duration_days: number;
}

/** Onde uma condição ocorreu num estudo (B4.0.2): célula da grade, janela walk-forward (fase), período. */
export interface WarningPlace {
  cell?: Record<string, unknown>;
  params?: Record<string, unknown>;
  fold?: number;
  phase?: "train" | "test" | "static";
  start?: string;
  end?: string;
  [key: string]: unknown;
}

/** Contexto de um aviso point-in-time num estudo: quantas vezes e onde (ausente nos avisos de uma execução avulsa). */
export interface WarningContext extends WarningPlace {
  study?: string;
  count?: number;
  where?: WarningPlace[];
  window?: { start: string; end: string };
  pit_codes?: string[];
  cell_errors?: string[];
}

export interface Warning {
  level: "info" | "warning";
  code: string;
  message: string;
  /** Linhas do registro que causaram o aviso (point-in-time), quando o backend as informa. */
  rows?: Array<Record<string, unknown>>;
  context?: WarningContext;
}

/** Data tier of a result (backend data/data_tier.py, version 1; policy 2026-10-09). */
export type DataTierLevel = "exploratory" | "standard";

export interface DataTierReason {
  code: string;
  /** null for `provider_unknown` (provider not recorded). */
  provider: string | null;
  message: string;
}

/** Provider whose terms were not reviewed: does not change the tier ("standard" is not "licensed"). */
export interface UnreviewedProvider {
  provider: string;
  status: "not_reviewed" | "per_series" | "not_in_licence_table" | string;
}

export interface DataTier {
  version: number;
  tier: DataTierLevel;
  providers: string[];
  exploratory_providers: string[];
  /** Asset references appear as "benchmark:CODE" / "factor:CODE". */
  exploratory_symbols: string[];
  reasons: DataTierReason[];
  /** symbol -> secondary providers compared against */
  crosschecked: Record<string, string[]>;
  /** Additive (absent in older data). */
  unreviewed_providers?: UnreviewedProvider[];
  /** B4.2b: synthetic instruments of the run ("benchmark:CODE" for references); absent when none. */
  synthetic_symbols?: string[];
  /** B4.2b: assets whose history before a cut comes from a declared proxy; absent when none. */
  spliced_symbols?: string[];
  policy: { decision: string; license_status: Record<string, string | null> };
  /** true: computed at read time from an older snapshot (not recorded by the run). */
  derived: boolean;
}

/** B4.2b SY: a synthetic instrument (accrual of a published rate, not a market quote). `maturity` may be absent in a run record. */
export interface SyntheticInfo {
  kind: "synthetic_accrual";
  indexer: "CDI" | "IPCA" | "PRE";
  /** "CDI + 3,00% a.a.", "110% do CDI", "IPCA + 5,00% a.a.", "12,00% a.a." */
  rate_label: string;
  issue_date: string;
  maturity?: string | null;
}

/** B4.2b SY2: declared history splice of one asset (config). `annual_drag` absent/null = not modelled. */
export interface HistorySplice { proxy: string; cut_date: string; annual_drag?: number | null }

/** B4.2b SY2: what the run recorded for a spliced asset. */
export interface HistorySpliceRecord {
  symbol: string; proxy: string; proxy_listing_id?: number; proxy_provider?: string | null; proxy_currency?: string | null;
  cut_date: string; cut_bar: string; anchor_bar: string; level_ratio: number; proxy_bars_used: number;
  first_proxy_bar: string | null; last_proxy_bar: string | null; annual_drag: number | null; drag_modelled: boolean;
  drag_convention?: string; asset_dividend_at_cut_dropped?: unknown; calendar?: { asset: string | null; proxy: string | null }; method?: string;
}

export interface Asset {
  id: number;
  symbol: string;
  name: string | null;
  asset_class: string;
  currency: string;
  exchange: string;
  timezone: string;
  provider_symbol: string | null;
  provider_code: string | null;
  listed_at: string | null;
  delisted_at?: string | null;
  is_active?: boolean;
  security_id?: number | null;
  instrument_type?: string | null;
  listing_country?: string | null;
  price_scale?: number;
  calendar?: string | null;
  is_benchmark: boolean;
  sources: Array<{ provider: string; provider_symbol: string; role: "primary" | "secondary"; price_basis: string; alias: string | null }>;
  merged: boolean;
  /** B4.2b: null for a real listing; absent in older responses. */
  synthetic?: SyntheticInfo | null;
}

export interface JsonSchemaProp {
  type?: string;
  title?: string;
  description?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  enum?: Array<string | number>;
}

export interface StrategyInfo {
  code: string;
  name: string;
  version: string;
  description: string;
  param_schema: { properties?: Record<string, JsonSchemaProp>; required?: string[] };
  source_hash: string;
}

/** Uma saída de um indicador do catálogo `GET /indicators` (B4.1.1). */
export interface IndicatorOutput {
  name: string;
  /** price: escala com o preço; ratio: adimensional; volume: escala com o volume; price_volume: volume financeiro. */
  invariance: "price" | "ratio" | "volume" | "price_volume";
  /** Sob ajuste aditivo de futuros contínuos: shift (move com o preço), invariant, unsafe (muda de significado). */
  additive: "shift" | "invariant" | "unsafe";
  additive_safe: boolean;
  /** O NÍVEL depende de quanto histórico foi carregado (acumulado desde a primeira barra: OBV). */
  history_dependent: boolean;
  /** Barras antes do primeiro valor, parâmetros padrão. */
  warmup: number;
}

/** Propriedade do JSON Schema de um parâmetro de indicador: um campo opcional vem como `anyOf` (ex.: número ou null). */
export interface IndicatorParamProp extends JsonSchemaProp {
  exclusiveMaximum?: number;
  anyOf?: Array<{ type?: string; minimum?: number; maximum?: number; exclusiveMinimum?: number; exclusiveMaximum?: number }>;
}

/** Regra entre campos que o JSON Schema não expressa (validada pelo backend). less_than: params[left] < params[right]. */
export interface IndicatorConstraint {
  kind: "less_than";
  left: string;
  right: string;
  message: string;
}

/** Indicador do catálogo somente leitura `GET /indicators` (sem UI nesta fase). */
export interface IndicatorInfo {
  code: string;
  name: string;
  description: string;
  param_schema: { properties?: Record<string, IndicatorParamProp>; required?: string[] };
  constraints: IndicatorConstraint[];
  inputs: Array<"open" | "high" | "low" | "close" | "volume">;
  outputs: IndicatorOutput[];
  /** A maior das janelas de aquecimento das saídas (parâmetros padrão). */
  warmup: number;
  missing_data: string;
  reference: string;
}

export interface Benchmark {
  code: string;
  name: string | null;
  type: "series" | "asset";
  currency: string;
  suggested?: boolean;
  /** asset class of an asset benchmark (e.g. "index"); absent for series. */
  asset_class?: string | null;
}

export type PortfolioMethod =
  | "strategy" | "equal_weight" | "fixed_weight" | "inverse_vol" | "risk_parity" | "momentum" | "vol_target"
  | "min_variance" | "max_sharpe" | "max_diversification" | "hrp";

export interface CovarianceConfig {
  method: "sample" | "ledoit_wolf" | "ewma";
  halflife: number | null;
}

export interface PortfolioConstraints {
  long_only: boolean;
  min_weight: number;
  max_weight: number;
  asset_bounds?: Record<string, [number, number]> | null;
  groups?: Array<{ name: string; assets: string[]; min: number | null; max: number | null }> | null;
  invested: number;
  max_gross: number | null;
  max_turnover: number | null;
}

/** B4.2b P5: drift bands (absent / null = rebalance on every calendar bar, as before). Bands are fractions of the target, in (0, 1]. */
export interface DriftBand {
  relative: number | null;
  /** {group name (constraints.groups[].name): band} */
  groups: Record<string, number> | null;
}

export interface PortfolioConfig {
  method: PortfolioMethod;
  /** S = semestral, A = anual (B4.2b P5, allocator calendar only). */
  rebalance: "D" | "W" | "M" | "Q" | "S" | "A";
  lookback: number;
  weights: Record<string, number> | null;
  target_vol: number;
  covariance?: CovarianceConfig | null;
  expected_returns?: "historical_mean" | null;
  constraints?: PortfolioConstraints | null;
  drift_band?: DriftBand | null;
}

export interface OptimizerRebalance {
  date: string;
  method: string;
  status: string;
  iterations: number;
  primal_residual: number | null;
  dual_residual: number | null;
  reason: string | null;
  excluded: string[];
  action?: string;
  weights?: Record<string, number>;
  turnover?: number;
  ex_ante_vol?: number;
  covariance?: { method: string; observations: number; shrinkage: number | null; halflife: number | null; condition_number: number | null };
  turnover_constraint?: string;
}

export interface BacktestConfig {
  name?: string | null;
  assets: string[];
  strategy: string;
  parameters: Record<string, unknown>;
  start_date: string;
  end_date: string;
  frequency: string;
  initial_capital: number;
  currency: string;
  commission: number;
  slippage: number;
  fixed_fee: number;
  execution: "next_open" | "next_close";
  price_adjustment: "total_return" | "split_only" | "cash_income";
  fractional_shares: boolean;
  max_leverage: number;
  rebalance_threshold: number | null;
  interest_on_cash: boolean;
  financing_spread?: number;
  short_borrow_rate?: number;
  short_rebate?: number;
  maintenance_margin?: number | null;
  delisting_value?: "last_price" | "zero";
  benchmark: string | null;
  /** Further comparisons next to the primary benchmark (max 5). */
  extra_benchmarks?: string[] | null;
  risk_free: string | number | null;
  out_of_sample_start: string | null;
  portfolio?: PortfolioConfig | null;
  risk?: RiskConfig | null;
  universe?: UniverseConfig | null;
  /** Permissão explícita para rodar sobre erros graves de dado (usados como servidos); fora do config_hash. */
  data_quality_override?: boolean | null;
  /** B4.2b SY2: asset -> declared proxy history before a cut; absent while unset (out of the hash). */
  history_splices?: Record<string, HistorySplice> | null;
  /** Permissão explícita para tratar como conhecidos atributos sem disponibilidade comprovada (rules_v10); separada da acima, fora do config_hash. */
  attributes_pit_override?: boolean | null;
  /** B4.2c (rules_v11): participation cap. Absent while unset (out of the config_hash): NEVER null. */
  liquidity?: { max_participation: number; adv_lookback: number };
  /** V12 (rules_v12): bars between decision and execution, 2..10. Absent while unset (out of the config_hash): NEVER null. */
  execution_delay?: number;
}

export interface UniverseFilter {
  criterion: string;
  op: ">=" | "<=" | ">" | "<" | "in" | "not_in";
  value: number | string[];
  window: number | null;
  skip: number;
}

export interface UniverseRanking {
  criterion: string;
  window: number | null;
  skip: number;
  descending: boolean;
  select: "top" | "bottom" | "quantile" | "long_short";
  n: number | null;
  quantiles: number | null;
  quantile: number | null;
}

export interface UniverseConfig {
  type: "static" | "dynamic" | "membership";
  membership_set: string | null;
  rebalance: "D" | "W" | "M" | "Q";
  filters: UniverseFilter[];
  ranking: UniverseRanking | null;
  stale_bars: number;
}

export interface UniverseSelection {
  date: string;
  members: string[];
  short_members: string[];
  eligible: number;
  candidates: number;
  excluded: Record<string, { count: number; symbols: string[] }>;
}

export interface RiskConfig {
  lookback: number;
  confidence: number;
  covariance: CovarianceConfig;
  factors: string[];
  drawdowns: number;
}

export interface BacktestSummary {
  id: string;
  name: string | null;
  status: string;
  strategy: string;
  assets: string[];
  start_date: string;
  end_date: string;
  frequency: string;
  created_at: string | null;
  engine_version: string;
  duration_ms: number | null;
  headline: Record<string, number | null>;
  data_tier_level?: DataTierLevel | null;
}

export interface BacktestDetail extends BacktestSummary {
  config: BacktestConfig;
  config_hash: string;
  dataset_hash: string | null;
  app_version: string;
  execution_model: string;
  data_snapshot: {
    assets?: Array<Record<string, unknown>>;
    annualization?: { periods_per_year: number; basis: string };
    benchmark?: Record<string, unknown> | null;
    risk_free?: Record<string, unknown>;
    price_adjustment?: string;
    execution_description?: string;
    strategy?: Record<string, unknown>;
    trading_bars?: number;
    execution_quotes?: Record<string, string>;
    income?: { mode: string; total_cash_income: number };
    carry?: { interest: number; financing: number; borrow_fee: number };
    redemptions?: Record<string, { maturity: string; bar: string }>;
    tax?: { model: string; name?: string; tax_on_gains?: number; tax_on_income?: number; note: string };
    /** B4.2b SY2 (absent in runs without splices). */
    history_splices?: Record<string, HistorySpliceRecord>;
    /** B4.2b P5 (runs with a band): closes whose weights broke a band. */
    drift_band?: { band_rebalances: number; decision_dates: string[] };
    /** B4.2c: the rules of execution of the run (`version` "rules_v11", ...); older runs may lack the field. */
    execution_rules?: { version?: string } & Record<string, unknown>;
    universe?: {
      config: UniverseConfig; selections: UniverseSelection[]; selection_dates_in_period: number; average_members: number;
      ever_members: string[]; survivorship: { candidates: number; delisted_or_stopped: string[]; listed_after_start: string[] };
      price_basis_of_criteria: Record<string, string>;
    } | null;
    portfolio_optimizer?: {
      rebalances_total: number; failures: number; excluded_assets: string[]; status_counts: Record<string, number>;
      max_condition_number: number | null; mean_turnover: number | null; rebalances: OptimizerRebalance[];
    } | null;
    currency?: {
      base: string;
      conversions: Record<string, { pair: string; transformation: string; legs: Array<Record<string, unknown>>; notes: string[]; max_staleness_days: number; rule: string }>;
      decomposition: { assets: Record<string, { local_return: number; fx_return: number; total_return: number; foreign: boolean }>; portfolio_fx_contribution: number; method: string };
    };
  };
  warnings: Warning[];
  metrics: Record<string, Record<string, Metrics>>;
  data_tier?: DataTier | null;
  /** Licença de cada fonte (status como registrado). Ausente em respostas antigas. */
  source_licenses?: import("../lib/provenance").SourceLicense[];
}

export interface Charts {
  dates: string[];
  equity: (number | null)[];
  benchmark: (number | null)[] | null;
  /** Equity of each extra benchmark (absent in backtests stored before the feature). */
  benchmarks?: Record<string, (number | null)[]>;
  drawdown: (number | null)[];
  exposure: (number | null)[];
  gross_exposure: (number | null)[];
  turnover: (number | null)[];
  cash: (number | null)[];
  rolling: Record<string, (number | null)[]>;
  monthly_returns: Array<Record<string, number | null> & { year: number }>;
  weights?: Record<string, number[]>;
  returns_histogram: { counts?: number[]; edges?: number[]; mean?: number; std?: number; skew?: number; kurtosis?: number };
}

export interface Trade {
  id: number;
  symbol: string;
  direction: string;
  entry_ts: string;
  exit_ts: string | null;
  quantity: number;
  entry_price: number;
  exit_price: number | null;
  pnl: number | null;
  return_pct: number | null;
  fees: number;
  holding_bars: number | null;
  is_open: boolean;
}

export interface ApiError {
  error: string;
  detail: unknown;
  suggestion?: string | null;
}

export type CellMetrics = Record<string, number | null>;

export interface SensitivityCell {
  params: Record<string, number | string>;
  valid: boolean;
  metrics: CellMetrics | null;
  in_sample: CellMetrics | null;
  out_of_sample: CellMetrics | null;
  error: string | null;
}

export interface SensitivityResult {
  base_config: BacktestConfig;
  params: string[];
  values: Record<string, Array<number | string>>;
  metric: string;
  cells: SensitivityCell[];
  diagnostics: Record<string, number | null | undefined> & {
    best_params?: Record<string, unknown>;
    overfitting?: { trials_in_study?: number; trials_before?: number; dsr?: number | null; dsr_cumulative?: number | null;
      pbo?: number | null; best_cell_params?: Record<string, unknown>; status?: string;
      pbo_detail?: { splits?: number; median_logit?: number; logit_histogram?: { counts: number[]; edges: number[] } } } | number | null;
  };
  warnings: Warning[];
  engine_version: string;
  duration_ms: number;
  /** Merge of the valid cells' tiers (absent/null in older studies). */
  data_tier?: DataTier | null;
}

export interface ResearchRunSummary {
  id: string;
  kind: "sensitivity" | "walk_forward" | "monte_carlo" | "factor" | "strategy_comparison" | "allocator_comparison" | "cost_sensitivity" | "delay_sensitivity";
  name: string | null;
  created_at: string;
  /** null em `strategy_comparison`: o estudo compara várias estratégias (estão em `study_params.strategies`). */
  strategy: string | null;
  assets: string[];
  study_params: Record<string, unknown>;
  engine_version: string;
  duration_ms: number | null;
  data_tier_level?: DataTierLevel | null;
}

export interface WalkForwardFold {
  fold: number;
  train_start: string; train_end: string; test_start: string; test_end: string;
  chosen_params: Record<string, number | string> | null;
  in_sample: CellMetrics | null;
  out_of_sample: CellMetrics | null;
  static: CellMetrics | null;
  error: string | null;
}

export interface WalkForwardResult {
  base_config: BacktestConfig;
  settings: { grid: Record<string, Array<number | string>>; metric: string; train_months: number; test_months: number; mode: string };
  folds: WalkForwardFold[];
  oos: Record<string, number | string | null>;
  oos_static: Record<string, number | string | null> | null;
  efficiency: Record<string, number | null>;
  equity: { dates: string[]; walk_forward: number[]; static: number[]; fold_starts: string[] };
  warnings: Warning[];
  duration_ms: number;
  /** Merged tier of the out-of-sample runs (absent in studies saved before 2026-10-09). */
  data_tier?: DataTier | null;
}

export interface Percentiles { p5: number; p25: number; p50: number; p75: number; p95: number; mean: number }

export interface MonteCarloResult {
  settings: { method: string; n_sims: number; block_size: number | null; seed: number; dd_thresholds: number[]; length: number };
  stats: Record<"total_return" | "max_drawdown" | "cagr", Percentiles | undefined>;
  probabilities: Record<string, number>;
  /** Ausente em experimentos (não armazenado: derivado dos mesmos sorteios). */
  fan?: { x: number[]; unit: "bar" | "trade"; p5: number[]; p25: number[]; p50: number[]; p75: number[]; p95: number[] };
  histograms: Record<string, { counts: number[]; edges: number[] }>;
  original: Record<string, number>;
  warnings: Warning[];
  backtest_id: string;
  backtest_name: string | null;
  duration_ms: number;
  data_tier?: DataTier | null;
}

export interface CrossCheck {
  symbol: string; start: string; end: string;
  primary: { provider: string | null; price_basis: string | null; bars: number };
  secondaries: Array<{
    provider: string; provider_symbol: string; alias: string | null; price_basis: string; verdict: string;
    transformation?: string; error?: string; overlap?: number; only_primary?: number; only_secondary?: number;
    only_primary_dates?: string[]; only_secondary_dates?: string[]; median_abs_diff?: number | null;
    max_abs_diff?: number | null; discrepancies?: number; tolerance?: number;
    worst?: Array<{ date: string; primary_close: number; secondary_close: number; diff: number }>;
  }>;
}

export type FiBond = { symbol: string; market_value: number; rate_pct: number; rate_date: string; rate_basis: string; macaulay_duration: number;
  modified_duration: number; convexity: number; dv01: number; key_rates: { curve: string; effective_duration: number; z_spread_bps: number } | null;
  key_rates_reason?: string; notes: string[] };
export type FixedIncomeRiskData = { valuation_date: string; bonds: FiBond[]; excluded: Array<{ symbol: string; reason: string }>;
  covered_fraction: number | null;
  by_rate_basis?: Record<string, { market_value: number; macaulay_duration: number; modified_duration: number; convexity: number; dv01: number }>;
  portfolio?: { macaulay_duration: number; modified_duration: number; convexity: number; dv01: number; note: string };
  curve_exposure?: Record<string, { key_rate_dv01: Record<string, number>; market_value: number }> };

/** POST /backtests/{id}/rerun: reexecução do config salvo (erros graves de dado só avisam). */
export interface RerunResult {
  new_backtest_id: string;
  config_identical: boolean;
  dataset_identical: boolean;
  engine_version: { original: string; rerun: string };
  /** Ausente em respostas de APIs anteriores ao campo. */
  engine_version_identical?: boolean;
  metrics_identical: boolean;
  differences: Record<string, { original: unknown; rerun: unknown }>;
}

/** risk_report.correlation (absent in backtests run before this feature). */
export interface CorrelationReport {
  status: "ok" | "DATA NOT AVAILABLE" | "not computed" | string;
  reason?: string;
  method?: "pearson";
  returns?: string;
  window?: { start: string; end: string };
  min_overlap?: number;
  series?: Array<{ key: string; label: string }>;
  matrix?: Array<Array<number | null>>;
  observations?: number[][];
}
