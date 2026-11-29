import type { CSSProperties } from "react";
import type { DataTier } from "../api/types";
import {
  POLICY_TEXT, isExploratory, licenseStatusLabel, providerLabel, reasonLabel, symbolLabel, unreviewedProviders, unreviewedText,
} from "../lib/dataTier";

const chip: CSSProperties = {
  background: "var(--warn-bg)", color: "var(--warn)", border: "1px solid var(--warn)",
};

/**
 * Selo "Dados exploratórios" (política de 2026-10-09) com painel expansível: provedores, símbolos,
 * razões e texto da política. Tier "standard" não ganha selo positivo — "standard" não significa
 * "tudo licenciado": quando há fontes sem revisão de licença, só um detalhe discreto as lista.
 */
export function DataTierBadge({ tier, derivedLabel = "snapshot anterior", derivedNote, defaultOpen }: {
  tier: DataTier | null | undefined;
  /** Painel já aberto (ex.: aba Disclaimers, onde o detalhe é o conteúdo principal). */
  defaultOpen?: boolean;
  /** Texto curto no selo quando `derived` (ex.: paper: "até o próximo avanço"). */
  derivedLabel?: string;
  /** Explicação no painel quando `derived`. */
  derivedNote?: string;
}) {
  const unreviewed = unreviewedProviders(tier);
  if (!isExploratory(tier)) {
    if (!tier || unreviewed.length === 0) return null;
    return (
      <details className="data-tier text-xs" style={{ color: "var(--text-muted)" }} open={defaultOpen}>
        <summary className="inline-flex items-center gap-1 cursor-pointer select-none">
          Fontes sem revisão de licença ({unreviewed.length})
          <span aria-hidden="true" className="data-tier-caret">▸</span>
        </summary>
        <p className="mt-1 max-w-3xl">
          <span className="mono">{unreviewedText(unreviewed)}</span>.
          {" "}Não mudam o nível do dado, mas o uso ainda não foi confirmado pela tabela de licenças.
        </p>
      </details>
    );
  }
  const symbols = tier.exploratory_symbols;
  const checked = Object.entries(tier.crosschecked ?? {}).filter(([, ps]) => ps.length > 0);
  return (
    <details className="data-tier text-xs" open={defaultOpen}>
      <summary className="inline-flex items-center gap-1 px-2 py-0.5 rounded font-semibold cursor-pointer select-none" style={chip}>
        <span aria-hidden="true">⚠</span> Dados exploratórios
        {tier.derived && <span className="font-normal">· {derivedLabel}</span>}
        <span className="sr-only"> — ver fontes, ativos e razões</span>
        <span aria-hidden="true" className="data-tier-caret">▸</span>
      </summary>
      <div className="mt-2 p-3 rounded space-y-2 max-w-3xl" style={{ background: "var(--warn-bg)", border: "1px solid var(--border)", color: "var(--text-secondary)" }}>
        <p style={{ color: "var(--text-primary)" }}><b>Política:</b> {POLICY_TEXT}</p>
        {tier.derived && (
          <p>{derivedNote ?? "Calculado a partir de snapshot anterior: o resultado foi gravado antes da política e o nível foi derivado na leitura."}</p>
        )}
        {tier.exploratory_providers.length > 0 && <div>
          <b>Provedores exploratórios:</b>{" "}
          {tier.exploratory_providers.map((p, i) => (
            <span key={p}>{i > 0 && " · "}<span className="mono">{providerLabel(p)}</span> ({licenseStatusLabel(tier.policy?.license_status?.[p])})</span>
          ))}
        </div>}
        {symbols.length > 0 && (
          <div>
            <b>Ativos com dados exploratórios ({symbols.length}):</b>{" "}
            <span className="mono">{symbols.map(symbolLabel).join(", ")}</span>
          </div>
        )}
        {tier.reasons.length > 0 && (
          <div>
            <b>Razões:</b>
            <ul className="list-disc pl-5 mt-1 space-y-1">
              {tier.reasons.map((r, i) => (
                <li key={`${r.code}-${r.provider}-${i}`}>
                  {reasonLabel(r.code)}{r.provider && <> <span className="mono" style={{ color: "var(--text-muted)" }}>({providerLabel(r.provider)})</span></>}
                  {r.message && <div lang="en" style={{ color: "var(--text-muted)" }}>{r.message}</div>}
                </li>
              ))}
            </ul>
          </div>
        )}
        {checked.length > 0 && (
          <div>
            <b>Dupla checagem com fonte secundária:</b>{" "}
            <span className="mono">{checked.map(([s, ps]) => `${symbolLabel(s)} (${ps.join(", ")})`).join(" · ")}</span>
          </div>
        )}
        {unreviewed.length > 0 && (
          <p style={{ color: "var(--text-muted)" }}>Fontes sem revisão de licença: <span className="mono">{unreviewedText(unreviewed)}</span></p>
        )}
      </div>
    </details>
  );
}

/** Indicador compacto para listas (ex.: backtests salvos) quando `data_tier_level == "exploratory"`. */
export function DataTierMark({ level }: { level: string | null | undefined }) {
  if (level !== "exploratory") return null;
  return (
    <span className="ml-1 text-xs px-1.5 py-0.5 rounded font-semibold whitespace-nowrap align-middle" style={chip}
      title={`Dados exploratórios. ${POLICY_TEXT}`}>
      <span aria-hidden="true">⚠ </span>Exploratório<span className="sr-only">: dados de fonte sem licença institucional</span>
    </span>
  );
}
