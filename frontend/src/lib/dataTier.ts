import type { DataTier, UnreviewedProvider, Warning } from "../api/types";
import { RULE_TREE_WARNING_TITLES } from "./ruleText";

/** Texto da política de 2026-10-09 (fonte exploratória com risco de licença aceito). */
export const POLICY_TEXT =
  "Fonte sem licença institucional; risco aceito em 09/10/2026 para uso interno. " +
  "Não redistribuir dados brutos; publicar apenas resultados derivados.";

const REASONS: Record<string, string> = {
  license_accepted_risk: "Licença restritiva: risco aceito para uso interno, acadêmico e não comercial",
  license_not_licensed: "Fonte não licenciada para uso institucional",
  survivorship_unverified: "Viés de sobrevivência não verificado: ativos deslistados podem faltar",
  identity_not_point_in_time: "Identidade do ativo não é point-in-time: só o ticker atual é conhecido",
  provider_adjustment_retroactive: "Ajustes do provedor são retroativos: a série histórica pode mudar entre coletas",
  dynamic_universe_exploratory_source: "Universo dinâmico com candidatos de fonte exploratória",
  provider_unknown: "Fonte do dado desconhecida (tratado como exploratório)",
};

const LICENSE_STATUS: Record<string, string> = {
  accepted_risk_internal: "risco aceito (uso interno)",
  not_licensed_institutional: "sem licença institucional",
};

const PROVIDERS: Record<string, string> = { yahoo: "Yahoo Finance" };

/** Rótulo em português de um código de razão; código desconhecido aparece como veio. */
export function reasonLabel(code: string): string {
  return REASONS[code] ?? code;
}

export function licenseStatusLabel(status: string | null | undefined): string {
  if (!status) return "status não informado";
  return LICENSE_STATUS[status] ?? status.replace(/_/g, " ");
}

export function providerLabel(code: string): string {
  return PROVIDERS[code] ?? code;
}

const SYMBOL_PREFIXES: Array<[string, string]> = [["benchmark:", "benchmark"], ["factor:", "fator"]];

/** "benchmark:IBOV" → "IBOV (benchmark)"; "factor:SMB" → "SMB (fator)". */
export function symbolLabel(symbol: string): string {
  for (const [prefix, label] of SYMBOL_PREFIXES) {
    if (symbol.startsWith(prefix)) return `${symbol.slice(prefix.length)} (${label})`;
  }
  return symbol;
}

const UNREVIEWED_STATUS: Record<string, string> = {
  not_reviewed: "termos não revisados",
  per_series: "licença varia por série",
  not_in_licence_table: "fora da tabela de licenças",
};

export function unreviewedStatusLabel(status: string): string {
  return UNREVIEWED_STATUS[status] ?? status.replace(/_/g, " ");
}

/** Fontes cujos termos não foram revisados ("standard" não significa "licenciado"); [] em dados antigos. */
export function unreviewedProviders(tier: DataTier | null | undefined): UnreviewedProvider[] {
  return tier?.unreviewed_providers ?? [];
}

/** "fred (licença varia por série) · x (termos não revisados)". */
export function unreviewedText(items: UnreviewedProvider[]): string {
  return items.map((u) => `${providerLabel(u.provider)} (${unreviewedStatusLabel(u.status)})`).join(" · ");
}

/** Título pt-BR de avisos de dados cujo texto vem do backend em inglês; null = sem título próprio. */
const WARNING_TITLES: Record<string, string> = {
  synthetic_benchmark: "Benchmark sintético (acúmulo de taxa, não cotação de mercado)",
  history_splice: "Histórico emendado com proxy antes da data de corte",
  drift_band_frequent: "A banda de tolerância rebalanceou em mais da metade das datas de decisão (banda estreita demais para o calendário?)",
  calendar_library_bound: "Calendário de pregões além do limite conhecido",
  calendar_low_confidence: "Calendário de pregões de baixa confiança neste período",
  provider_unknown: "Fonte do dado desconhecida (tratado como exploratório)",
};

export function warningTitle(code: string): string | null {
  // B4.1.3b: warnings of a builder strategy's rules (`rule_tree_<code>`) have their own pt-BR titles
  return WARNING_TITLES[code] ?? RULE_TREE_WARNING_TITLES[code] ?? null;
}

/** Texto legível do evento `data_tier` do log do paper trading (payload `{data_tier: {...}}`). */
export function paperTierEventText(payload: Record<string, unknown>): string {
  const tier = payload.data_tier as DataTier | null | undefined;
  if (!tier || typeof tier !== "object") return "Nível do dado não informado";
  const parts: string[] = [];
  if (tier.tier === "exploratory") {
    const provs = (tier.exploratory_providers ?? []).map(providerLabel).join(", ");
    const syms = tier.exploratory_symbols ?? [];
    parts.push(`Nível do dado: exploratório${provs ? ` (fonte ${provs})` : ""}`);
    if (syms.length) parts.push(`${syms.length} ativo(s): ${syms.slice(0, 8).map(symbolLabel).join(", ")}${syms.length > 8 ? "…" : ""}`);
  } else {
    parts.push("Nível do dado: padrão");
  }
  const unrev = unreviewedProviders(tier);
  if (unrev.length) parts.push(`fontes sem revisão de licença: ${unreviewedText(unrev)}`);
  return parts.join(" · ");
}

export function isExploratory(tier: DataTier | null | undefined): tier is DataTier {
  return tier?.tier === "exploratory";
}

/** Prefixo com que o backend marca o aviso de universo dinâmico com fonte exploratória. */
const STRONG_PREFIX = /^STRONG WARNING\s*[-–—:]\s*/i;

/** Avisos fortes por código, com o título pt-BR do destaque. */
const STRONG_TITLES: Record<string, string> = {
  universe_dynamic_yahoo: "Aviso forte — universo dinâmico com fonte exploratória",
  data_quality_grave: "Erros graves de dado usados como servidos",
};

/** Aviso forte (precisa de destaque acima dos demais): universo dinâmico precificado por fonte exploratória,
 * erros graves de dado usados como servidos, ou mensagem marcada "STRONG WARNING". */
export function isStrongWarning(w: Warning): boolean {
  return Object.prototype.hasOwnProperty.call(STRONG_TITLES, w.code) || STRONG_PREFIX.test(w.message);
}

/** Título do destaque de um aviso forte. */
export function strongWarningTitle(w: Warning): string {
  return (Object.prototype.hasOwnProperty.call(STRONG_TITLES, w.code) ? STRONG_TITLES[w.code] : null) ?? STRONG_TITLES.universe_dynamic_yahoo;
}

/** Mensagem sem o prefixo "STRONG WARNING -" (o destaque visual o substitui). */
export function stripStrongPrefix(message: string): string {
  return message.replace(STRONG_PREFIX, "");
}

/** Valor do seletor de provider que deixa a escolha ao backend (fonte licenciada quando houver; senão Yahoo). */
export const AUTO_PROVIDER = "auto";

/** Corpo de POST /assets: no modo automático `provider` é OMITIDO (não enviado como null nem "auto"). */
export function assetCreateBody(symbol: string, provider: string, providerSymbol: string):
  { symbol: string; provider?: string; provider_symbol?: string } {
  const body: { symbol: string; provider?: string; provider_symbol?: string } = { symbol };
  if (provider && provider !== AUTO_PROVIDER) body.provider = provider;
  if (providerSymbol) body.provider_symbol = providerSymbol;
  return body;
}
