import type { DataTier, Warning } from "../api/types";
import { providerLabel } from "./dataTier";

/** B4 F0.2 — rastreabilidade de nível do dado, licença e versões (lógica pura, sem React).
 *  O status da licença é mostrado EXATAMENTE como o backend o registra; nenhum rótulo converte "não revisada",
 *  "presumida" ou "risco aceito" em "aprovada". */

export interface SourceLicense {
  provider: string;
  in_table: boolean;
  status: string;
  confidence: string | null;
  checked: string | null;
  terms: string | null;
  reviewed: boolean;
  exploratory: boolean;
}

export type WarningCategory = "restriction" | "coverage" | "quality";
export interface ProvenanceWarning extends Warning { category: WarningCategory }

export interface StrategyIdentity {
  code: string | null; version: string | number | null; source_hash: string | null;
  implementation_hash: string | null; implementation_scheme?: string | null;
}

export interface Provenance {
  version: number;
  study: string;
  data_tier: DataTier | null;
  /** recorded: gravado pela execução · derived: calculado na leitura · unavailable: não há dado para classificar. */
  tier_origin: "recorded" | "derived" | "unavailable";
  sources: SourceLicense[];
  strategy: StrategyIdentity | null;
  execution_rules: string | null;
  engine_version: string;
  dataset: { snapshot_id: string | null; snapshot_format: number | null; dataset_hashes: string[] };
  warnings: ProvenanceWarning[];
  other_warning_count: number;
  restrictions: { attributes_not_pit: boolean; event_knowledge_text_tier: boolean };
}

/** Campos de procedência que cada coluna do POST /backtests/compare traz (ausentes em respostas antigas). */
export interface ComparedProvenance {
  data_tier_level?: string | null; data_tier?: DataTier | null; source_licenses?: SourceLicense[];
  strategy_version?: string | number | null; strategy_implementation_hash?: string | null; execution_rules?: string | null;
}

export type LicenseKind =
  | "terms_allow"      // termos revisados permitem o uso
  | "assumed"          // presunção do LMF, sem confirmação escrita
  | "risk_accepted"    // restritiva; risco aceito
  | "user_supplied"
  | "per_series"
  | "not_reviewed"     // termos não lidos (inclui fora da tabela)
  | "not_licensed"
  | "sandbox"
  | "blocked"
  | "unknown";

interface StatusInfo { label: string; kind: LicenseKind }

const STATUS: Record<string, StatusInfo> = {
  permitted: { label: "uso permitido pelos termos revisados", kind: "terms_allow" },
  academic_use_assumed: { label: "uso acadêmico presumido (sem confirmação escrita)", kind: "assumed" },
  accepted_risk_internal: { label: "risco aceito (uso interno)", kind: "risk_accepted" },
  user_supplied: { label: "informada pelo usuário (direitos do arquivo de origem)", kind: "user_supplied" },
  per_series: { label: "licença varia por série", kind: "per_series" },
  not_reviewed: { label: "termos não revisados", kind: "not_reviewed" },
  not_in_licence_table: { label: "fora da tabela de licenças", kind: "not_reviewed" },
  not_licensed_institutional: { label: "sem licença institucional", kind: "not_licensed" },
  sandbox_only: { label: "somente ambiente de teste", kind: "sandbox" },
  blocked: { label: "bloqueada", kind: "blocked" },
};

const CONFIDENCE: Record<string, string> = { CONFIRMED: "confirmado", PARTIAL: "parcial" };

export function licenseStatusInfo(status: string | null | undefined): StatusInfo {
  if (!status) return { label: "status não informado", kind: "unknown" };
  return STATUS[status] ?? { label: status.replace(/_/g, " "), kind: "unknown" };
}

export function confidenceLabel(confidence: string | null | undefined): string | null {
  if (!confidence) return null;
  return CONFIDENCE[confidence] ?? confidence.toLowerCase();
}

/** Tom visual: só "ok" para termos revisados que permitem o uso; nada de verde para presunção, risco ou não revisada. */
export function licenseTone(kind: LicenseKind): "ok" | "caution" | "bad" {
  if (kind === "terms_allow") return "ok";
  if (kind === "not_licensed" || kind === "blocked") return "bad";
  return "caution";
}

/** "uso permitido pelos termos revisados (permitted, confirmado)" — rótulo, código exato e confiança. */
export function licenseText(s: { status: string; confidence?: string | null }): string {
  const conf = confidenceLabel(s.confidence);
  return `${licenseStatusInfo(s.status).label} (${s.status}${conf ? `, ${conf}` : ""})`;
}

/** "Yahoo Finance: risco aceito (uso interno) (accepted_risk_internal)". */
export function sourceLicenseLine(s: SourceLicense): string {
  return `${providerLabel(s.provider)}: ${licenseText(s)}`;
}

export function tierLevelLabel(tier: DataTier | null | undefined): string {
  if (!tier) return "não disponível";
  return tier.tier === "exploratory" ? "exploratório" : "padrão";
}

const ORIGIN: Record<string, string> = {
  recorded: "registrado na execução",
  derived: "calculado na leitura a partir do snapshot",
  unavailable: "sem dados gravados para classificar (experimento não executado ou falhou antes de gravar)",
};
export function tierOriginLabel(origin: string): string {
  return ORIGIN[origin] ?? origin;
}

/** "padrão" não é "licenciado": nota quando há fontes cujos termos não foram revisados. */
export function standardNotLicensedNote(p: Provenance): string | null {
  if (p.data_tier?.tier !== "standard") return null;
  const open = p.sources.filter((s) => !s.reviewed);
  if (!open.length) return null;
  return `Nível padrão não significa licenciado: ${open.map((s) => `${providerLabel(s.provider)} (${licenseStatusInfo(s.status).label})`).join(", ")}.`;
}

export function shortHash(h: string | null | undefined, n = 12): string {
  return h ? h.slice(0, n) : "—";
}

export function strategyText(s: StrategyIdentity | null | undefined): string {
  if (!s) return "não se aplica a este estudo";
  const v = s.version != null ? ` v${s.version}` : "";
  return `${s.code ?? "?"}${v} · implementação ${shortHash(s.implementation_hash)}${s.implementation_hash ? "" : ` · texto da classe ${shortHash(s.source_hash)}`}`;
}

const CATEGORY_TITLE: Record<WarningCategory, string> = { restriction: "Restrições", coverage: "Cobertura", quality: "Qualidade" };
export function categoryTitle(c: WarningCategory): string {
  return CATEGORY_TITLE[c];
}

export function groupWarnings(items: ProvenanceWarning[]): Array<{ category: WarningCategory; items: ProvenanceWarning[] }> {
  return (["restriction", "coverage", "quality"] as WarningCategory[])
    .map((category) => ({ category, items: items.filter((w) => w.category === category) }))
    .filter((g) => g.items.length > 0);
}

const RESTRICTION_TITLE: Record<string, string> = {
  attributes_not_pit: "Atributos sem disponibilidade point-in-time comprovada",
  event_knowledge_text_tier: "Conhecimento de eventos por texto de comunicados (CVM IPE) — precisão não medida",
};
export function restrictionTitle(code: string): string | null {
  return RESTRICTION_TITLE[code] ?? null;
}

/** Restrições nomeadas presentes (as duas pedidas pelo usuário), para o selo de topo. */
export function activeRestrictions(p: Pick<Provenance, "restrictions"> | null | undefined): string[] {
  if (!p) return [];
  return (Object.keys(p.restrictions) as Array<keyof Provenance["restrictions"]>).filter((k) => p.restrictions[k]);
}

const ROW_LABEL: Record<string, string> = {
  data_tier: "Nível do dado", data_tier_origin: "Origem do nível", exploratory_providers: "Fontes exploratórias",
  execution_rules: "Regras de execução", "strategy.version": "Versão da estratégia",
  "strategy.implementation_hash": "Hash da implementação", "dataset.snapshot_id": "Snapshot dos dados",
  attributes_not_pit: "Atributos sem PIT comprovado", event_knowledge_text_tier: "Eventos por texto (CVM IPE)",
  "warnings.coverage": "Avisos de cobertura", "warnings.quality": "Avisos de qualidade", "warnings.restriction": "Avisos de restrição",
};
export function provenanceRowLabel(key: string): string {
  if (key.startsWith("license.")) return `Licença: ${providerLabel(key.slice("license.".length))}`;
  return ROW_LABEL[key] ?? key;
}

/** Valor de uma linha comparável, legível (booleanos, nível, hash curto e status de licença com rótulo exato). */
export function provenanceCell(key: string, v: unknown): string {
  if (v == null) return "—";
  if (typeof v === "boolean") return v ? "sim" : "não";
  if (key === "data_tier") return v === "exploratory" ? "exploratório" : v === "standard" ? "padrão" : "não disponível";
  if (key === "data_tier_origin") return tierOriginLabel(String(v)).split(" (")[0];
  if (key.endsWith("hash") || key === "dataset.snapshot_id") return shortHash(String(v), 16);
  if (key.startsWith("license.")) {
    const m = /^(\S+?)(?: \((.+)\))?$/.exec(String(v));
    return m ? licenseText({ status: m[1], confidence: m[2] ?? null }) : String(v);
  }
  return String(v);
}

/** Cabeçalho da coluna de licença da tela de fontes: rótulo + código exato; sem registro = fora da tabela. */
export function providerLicenseCell(license: { status?: string; confidence?: string; terms?: string; checked?: string } | null | undefined):
  { label: string; code: string; kind: LicenseKind; tone: "ok" | "caution" | "bad"; terms: string | null; confidence: string | null } {
  const code = license?.status ?? "not_in_licence_table";
  const info = licenseStatusInfo(code);
  return { label: info.label, code, kind: info.kind, tone: licenseTone(info.kind), terms: license?.terms ?? null,
    confidence: confidenceLabel(license?.confidence) };
}

/** Aviso PIT do FactorResearch: o aviso gravado `attributes_not_pit` quando houver; senão, um aviso genérico
 *  sempre que o fator usa atributos (ainda sem classificação gravada). null quando o fator não usa atributos. */
export function attributePitNotice(usesAttributes: boolean, warnings: Array<{ code: string; message: string }> | null | undefined):
  { kind: "recorded" | "generic"; text: string } | null {
  const recorded = (warnings ?? []).find((w) => w.code === "attributes_not_pit");
  if (recorded) return { kind: "recorded", text: recorded.message };
  if (!usesAttributes) return null;
  return { kind: "generic", text: "Este fator usa atributos importados (valor de mercado, patrimônio, lucro…). A disponibilidade point-in-time dessas séries não está comprovada: o resultado pode usar informação que ainda não era pública na data do sinal." };
}

/** O fator usa algum atributo importado (fatores built-in baseados em atributos, ou `attribute:NOME`). */
export function factorUsesAttributes(names: string[], attributeFactors: string[] = ["size", "value", "quality"]): boolean {
  return names.some((n) => n.startsWith("attribute:") || attributeFactors.includes(n));
}

/** Valores resolvidos do experimento, resumidos: a identidade da estratégia vira "versão + hash curto" (os componentes ficam
 *  à parte, sob demanda) e os demais valores aparecem como chave = valor. Vazio → "—". */
export function resolvedSummary(resolved: Record<string, unknown> | null | undefined): { text: string; components: Array<{ component: string; hash: string }> } {
  const r = { ...(resolved ?? {}) } as Record<string, unknown>;
  const impl = r.strategy_implementation as (StrategyIdentity & { components?: Array<{ component: string; hash: string }> }) | undefined;
  delete r.strategy_implementation;
  const parts: string[] = [];
  if (impl) parts.push(`estratégia ${impl.code ?? "?"}${impl.version != null ? ` v${impl.version}` : ""} · ${shortHash(impl.implementation_hash ?? impl.source_hash)}`);
  for (const [k, v] of Object.entries(r)) parts.push(`${k} = ${typeof v === "object" && v !== null ? JSON.stringify(v) : String(v)}`);
  return { text: parts.length ? parts.join(" · ") : "—", components: impl?.components ?? [] };
}

/** Avisos que o aviso PIT do FactorResearch não mostra: todos, menos o primeiro `attributes_not_pit` (que ele mostra);
 *  qualquer outro aviso point-in-time (nível, linhas, contexto) continua na lista. */
export function warningsBesideNotice<T extends { code: string }>(warnings: T[] | null | undefined): T[] {
  const shown = (warnings ?? []).find((w) => w.code === "attributes_not_pit");
  return (warnings ?? []).filter((w) => w !== shown);
}
