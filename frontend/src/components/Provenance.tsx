import type { CSSProperties } from "react";
import { DataTierBadge } from "./DataTier";
import { WarningWhere } from "./WarningWhere";
import { providerLabel } from "../lib/dataTier";
import {
  activeRestrictions, categoryTitle, groupWarnings, licenseStatusInfo, licenseText, licenseTone, provenanceCell, provenanceRowLabel,
  restrictionTitle, shortHash, standardNotLicensedNote, strategyText, tierLevelLabel, tierOriginLabel,
  type Provenance, type SourceLicense,
} from "../lib/provenance";
import type { CompareRow } from "../api/experiments";
import { capacityWarningText } from "../lib/capacity";

const TONE: Record<"ok" | "caution" | "bad", CSSProperties> = {
  ok: { color: "var(--text-secondary)", border: "1px solid var(--border)" },
  caution: { background: "var(--warn-bg)", color: "var(--warn)", border: "1px solid var(--warn)" },
  bad: { background: "var(--warn-bg)", color: "var(--bad)", border: "1px solid var(--bad)" },
};

/** Status da licença com rótulo e código exato; só termos revisados que permitem o uso ficam em tom neutro. */
export function LicenseChip({ status, confidence, title }: { status: string; confidence?: string | null; title?: string }) {
  const info = licenseStatusInfo(status);
  return (
    <span className="text-xs px-1.5 py-0.5 rounded whitespace-nowrap" style={TONE[licenseTone(info.kind)]} title={title}>
      {licenseText({ status, confidence })}
    </span>
  );
}

const td: CSSProperties = { color: "var(--text-muted)", width: 240 };

/** Procedência do experimento: nível do dado, fontes e licenças, versões, snapshot e avisos. */
export function ProvenancePanel({ p }: { p: Provenance }) {
  const groups = groupWarnings(p.warnings);
  const restrictions = activeRestrictions(p);
  const note = standardNotLicensedNote(p);
  return (
    <div className="space-y-3">
      <table className="data"><tbody>
        <tr><td style={td}>Nível do dado</td>
          <td>{p.data_tier ? <><b>{tierLevelLabel(p.data_tier)}</b> <span className="text-xs" style={{ color: "var(--text-muted)" }}>· {tierOriginLabel(p.tier_origin)}</span></> : <span style={{ color: "var(--text-muted)" }}>{tierOriginLabel(p.tier_origin)}</span>}</td></tr>
        <tr><td style={td}>Estratégia</td><td className="mono text-xs">{strategyText(p.strategy)}</td></tr>
        <tr><td style={td}>Regras de execução</td><td className="mono text-xs">{p.execution_rules ?? "não se aplica a este estudo"}</td></tr>
        <tr><td style={td}>Snapshot dos dados</td><td className="mono text-xs">{p.dataset.snapshot_id ? shortHash(p.dataset.snapshot_id, 24) : "—"}{p.dataset.dataset_hashes.length > 0 && ` · dataset ${p.dataset.dataset_hashes.map((h) => shortHash(h, 12)).join(", ")}`}</td></tr>
        <tr><td style={td}>Engine</td><td className="mono text-xs">{p.engine_version}</td></tr>
      </tbody></table>
      <DataTierBadge tier={p.data_tier} />
      {note && <p className="text-xs" style={{ color: "var(--text-muted)" }}>{note}</p>}
      {restrictions.map((code) => (
        <div key={code} role="alert" className="text-xs px-3 py-1.5 rounded" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          ⚠ <b>{restrictionTitle(code) ?? code}.</b>
        </div>
      ))}
      <div>
        <h3 className="label mb-1" style={{ color: "var(--text-secondary)" }}>Fontes e licenças ({p.sources.length})</h3>
        {p.sources.length === 0 ? <div className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhuma fonte registrada.</div> : (
          <table className="data"><thead><tr><th>Fonte</th><th>Licença (status como registrado)</th><th>Termos</th></tr></thead>
            <tbody>{p.sources.map((s: SourceLicense) => (
              <tr key={s.provider}><td className="mono text-xs">{providerLabel(s.provider)}</td>
                <td><LicenseChip status={s.status} confidence={s.confidence} /></td>
                <td className="text-xs" style={{ color: "var(--text-muted)" }} lang="en" title={s.checked ? `revisado em ${s.checked}` : undefined}>{s.terms ?? "—"}</td></tr>))}
            </tbody></table>
        )}
      </div>
      {groups.map((g) => (
        <div key={g.category}>
          <h3 className="label mb-1" style={{ color: "var(--text-secondary)" }}>{categoryTitle(g.category)} ({g.items.length})</h3>
          <ul className="text-xs space-y-1">{g.items.map((w, i) => (
            <li key={`${w.code}-${i}`} className="px-3 py-1" style={{ background: w.level === "warning" ? "var(--warn-bg)" : "var(--info-bg)", color: "var(--text-secondary)" }}>
              <span className="mono">{w.code}</span> <span style={{ color: "var(--text-muted)" }}>[{w.level === "warning" ? "aviso" : "nota"}]</span>{" "}
              {capacityWarningText(w.code) ? <span>{capacityWarningText(w.code)}</span> : <span lang="en">{w.message}</span>}<WarningWhere w={w} /></li>))}</ul>
        </div>
      ))}
      {p.other_warning_count > 0 && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Mais {p.other_warning_count} aviso(s) de execução no backtest/estudo de origem.</p>}
    </div>
  );
}

/** Comparação: uma linha por campo, valores lado a lado; diferenças destacadas, sem ordenar nem pontuar. */
export function ProvenanceCompare({ rows, heads }: { rows: CompareRow[]; heads: string[] }) {
  return (
    <div style={{ maxHeight: 360, overflow: "auto" }}>
      <table className="data"><thead><tr><th>Campo</th>{heads.map((h, i) => <th key={i}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={r.key} style={{ background: r.differs ? "var(--warn-bg)" : undefined }}>
            <td className="text-xs">{provenanceRowLabel(r.key)}</td>
            {r.values.map((v, i) => <td key={i} className="text-xs">{provenanceCell(r.key, v)}</td>)}</tr>))}
        </tbody></table>
    </div>
  );
}
