import { describe, expect, it } from "vitest";
import {
  activeRestrictions, attributePitNotice, confidenceLabel, factorUsesAttributes, groupWarnings, licenseStatusInfo, licenseText,
  licenseTone, provenanceCell, provenanceRowLabel, providerLicenseCell, resolvedSummary, standardNotLicensedNote, strategyText, tierLevelLabel,
  type Provenance, type SourceLicense,
} from "./provenance";

const ALL = ["permitted", "academic_use_assumed", "accepted_risk_internal", "user_supplied", "per_series", "not_reviewed",
  "not_in_licence_table", "not_licensed_institutional", "sandbox_only", "blocked"];

describe("licença: status exato, nunca aprovada por engano", () => {
  it("todo status do backend tem rótulo próprio e distinto", () => {
    const labels = ALL.map((s) => licenseStatusInfo(s).label);
    expect(new Set(labels).size).toBe(ALL.length);
    for (const s of ALL) expect(licenseStatusInfo(s).kind).not.toBe("unknown");
  });
  it("not_reviewed nunca aparece como aprovada, permitida ou licenciada", () => {
    for (const s of ["not_reviewed", "not_in_licence_table", "per_series"]) {
      expect(licenseStatusInfo(s).label).not.toMatch(/aprovad|permitid|licenciad(?!a)/i);
      expect(licenseTone(licenseStatusInfo(s).kind)).toBe("caution");
    }
    expect(licenseStatusInfo("not_reviewed").label).toContain("não revisados");
  });
  it("presunção e risco aceito não são termos permitidos", () => {
    expect(licenseStatusInfo("academic_use_assumed").kind).toBe("assumed");
    expect(licenseStatusInfo("academic_use_assumed").label).toMatch(/presumido/);
    expect(licenseStatusInfo("accepted_risk_internal").kind).toBe("risk_accepted");
    for (const s of ["academic_use_assumed", "accepted_risk_internal", "user_supplied"]) expect(licenseTone(licenseStatusInfo(s).kind)).toBe("caution");
    expect(licenseTone(licenseStatusInfo("permitted").kind)).toBe("ok");
    expect(licenseTone(licenseStatusInfo("blocked").kind)).toBe("bad");
  });
  it("o texto traz o código exato e a confiança registrada", () => {
    expect(licenseText({ status: "permitted", confidence: "CONFIRMED" })).toContain("(permitted, confirmado)");
    expect(licenseText({ status: "not_reviewed", confidence: null })).toContain("(not_reviewed)");
    expect(confidenceLabel("PARTIAL")).toBe("parcial");
    expect(confidenceLabel(null)).toBeNull();
  });
  it("status desconhecido aparece como veio (nunca vira aprovação)", () => {
    expect(licenseStatusInfo("novo_status")).toEqual({ label: "novo status", kind: "unknown" });
    expect(licenseTone("unknown")).toBe("caution");
    expect(licenseStatusInfo(null).kind).toBe("unknown");
  });
  it("coluna de licença de Fontes de dados: sem registro = fora da tabela; sem papéis internos", () => {
    const none = providerLicenseCell(null);
    expect(none.code).toBe("not_in_licence_table");
    expect(none.tone).toBe("caution");
    const c = providerLicenseCell({ status: "accepted_risk_internal", terms: "t" });
    expect(c.code).toBe("accepted_risk_internal");
    expect(JSON.stringify(c)).not.toMatch(/events/);
  });
});

const prov = (over: Partial<Provenance> = {}): Provenance => ({
  version: 1, study: "backtest", data_tier: null, tier_origin: "unavailable", sources: [], strategy: null, execution_rules: null,
  engine_version: "0.15.2", dataset: { snapshot_id: null, snapshot_format: null, dataset_hashes: [] }, warnings: [], other_warning_count: 0,
  restrictions: { attributes_not_pit: false, event_knowledge_text_tier: false }, ...over,
});
const src = (provider: string, status: string, reviewed: boolean): SourceLicense =>
  ({ provider, in_table: true, status, confidence: null, checked: null, terms: null, reviewed, exploratory: false });
const tier = (level: "standard" | "exploratory") => ({ version: 1, tier: level, providers: [], exploratory_providers: [], exploratory_symbols: [],
  reasons: [], crosschecked: {}, policy: { decision: "2026-10-09", license_status: {} }, derived: false });

describe("procedência", () => {
  it("nível 'padrão' não é 'licenciado' quando há fonte não revisada", () => {
    const p = prov({ data_tier: tier("standard"), sources: [src("bcb", "not_reviewed", false), src("cvm", "permitted", true)] });
    const note = standardNotLicensedNote(p);
    expect(note).toContain("não significa licenciado");
    expect(note).toContain("bcb");
    expect(note).not.toContain("cvm");
    expect(standardNotLicensedNote(prov({ data_tier: tier("standard"), sources: [src("cvm", "permitted", true)] }))).toBeNull();
    expect(standardNotLicensedNote(prov({ data_tier: tier("exploratory"), sources: [src("bcb", "not_reviewed", false)] }))).toBeNull();
  });
  it("rótulos de nível e estratégia", () => {
    expect(tierLevelLabel(null)).toBe("não disponível");
    expect(tierLevelLabel(tier("exploratory"))).toBe("exploratório");
    expect(strategyText(null)).toContain("não se aplica");
    expect(strategyText({ code: "SMA", version: 2, source_hash: "s".repeat(64), implementation_hash: "a".repeat(64) })).toBe(`SMA v2 · implementação ${"a".repeat(12)}`);
  });
  it("restrições nomeadas e agrupamento de avisos", () => {
    expect(activeRestrictions(prov({ restrictions: { attributes_not_pit: true, event_knowledge_text_tier: true } }))).toEqual(["attributes_not_pit", "event_knowledge_text_tier"]);
    expect(activeRestrictions(prov())).toEqual([]);
    const g = groupWarnings([{ level: "warning", code: "a", message: "x", category: "quality" }, { level: "warning", code: "b", message: "y", category: "restriction" }]);
    expect(g.map((x) => x.category)).toEqual(["restriction", "quality"]);
  });
  it("linhas da comparação com rótulo e valor legíveis", () => {
    expect(provenanceRowLabel("license.yahoo")).toBe("Licença: Yahoo Finance");
    expect(provenanceCell("license.bcb", "not_reviewed")).toContain("(not_reviewed)");
    expect(provenanceCell("license.cvm", "permitted (CONFIRMED)")).toContain("(permitted, confirmado)");
    expect(provenanceCell("data_tier", "exploratory")).toBe("exploratório");
    expect(provenanceCell("attributes_not_pit", true)).toBe("sim");
    expect(provenanceCell("strategy.implementation_hash", "f".repeat(64))).toBe("f".repeat(16));
    expect(provenanceCell("execution_rules", null)).toBe("—");
  });
});

describe("aviso PIT de atributos no FactorResearch", () => {
  it("usa o aviso gravado quando existe, genérico quando o fator usa atributo, nada quando não usa", () => {
    expect(attributePitNotice(true, [{ code: "attributes_not_pit", message: "recorded" }])).toEqual({ kind: "recorded", text: "recorded" });
    expect(attributePitNotice(false, [{ code: "attributes_not_pit", message: "recorded" }])?.kind).toBe("recorded");
    expect(attributePitNotice(true, [])?.kind).toBe("generic");
    expect(attributePitNotice(true, undefined)?.text).toMatch(/point-in-time/);
    expect(attributePitNotice(false, [])).toBeNull();
  });
  it("fatores que usam atributos", () => {
    expect(factorUsesAttributes(["momentum"])).toBe(false);
    expect(factorUsesAttributes(["momentum", "size"])).toBe(true);
    expect(factorUsesAttributes(["attribute:roe"])).toBe(true);
  });
});

describe("valores resolvidos", () => {
  it("resume a identidade da estratégia sem despejar os componentes", () => {
    const comps = Array.from({ length: 57 }, (_, i) => ({ component: `m:c${i}`, hash: "h".repeat(64) }));
    const r = resolvedSummary({ prior_trials: 0, mc_seed: 7, strategy_implementation: { code: "SMA", version: 1, implementation_hash: "a".repeat(64), components: comps } });
    expect(r.text).toBe(`estratégia SMA v1 · ${"a".repeat(12)} · prior_trials = 0 · mc_seed = 7`);
    expect(r.text).not.toContain("m:c1");
    expect(r.components).toHaveLength(57);
    expect(resolvedSummary(null).text).toBe("—");
  });
});
