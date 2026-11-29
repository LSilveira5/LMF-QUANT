import { useEffect, useRef, useState } from "react";
import { ATTRIBUTES_OVERRIDE_FIELD, dataQualityBlock, graveTypeLabel, OVERRIDE_FIELD, overridesOf, type DataQualityBlock } from "../lib/dataQuality";
import { symbolLabel } from "../lib/dataTier";
import { ErrorState } from "./State";
import { RuleErrorsPanel } from "./builder/RuleIssues";
import { ruleErrorsOf } from "../lib/ruleValidation";

const MAX_ROWS = 12;

/** Run bloqueado por erros graves de dado e/ou atributos sem disponibilidade comprovada (HTTP 422 DataQualityError ou erro de
 * tarefa). ``onOverride`` reenvia a mesma requisição com as permissões confirmadas (cada bloqueio tem a sua: `data_quality_override`,
 * `attributes_pit_override`); sem ele, ``noOverride`` explica como rodar mesmo assim. */
export function DataQualityPanel({ block, onOverride, pending, noOverride }: {
  block: DataQualityBlock; onOverride?: (fields: string[]) => void; pending?: boolean; noOverride?: React.ReactNode;
}) {
  const fields = overridesOf(block);
  const grave = fields.includes(OVERRIDE_FIELD);
  const attributes = fields.includes(ATTRIBUTES_OVERRIDE_FIELD);
  const [confirming, setConfirming] = useState(false);
  const confirmRef = useRef<HTMLButtonElement>(null);
  useEffect(() => { if (confirming) confirmRef.current?.focus(); }, [confirming]);
  const symbols = Object.keys(block.errors).sort();
  return (
    <div role="alert" className="panel p-3 text-xs space-y-2"
      style={{ background: "var(--warn-bg)", color: "var(--text-primary)", borderColor: "var(--bad)", borderLeftWidth: 4 }}>
      <div className="text-sm font-semibold" style={{ color: "var(--bad)" }}>
        {grave && attributes ? "Erros graves de dado e atributos sem disponibilidade comprovada" : attributes ? "Atributos sem disponibilidade comprovada" : "Erros graves de dado no período"}
      </div>
      {grave && (
        <p style={{ color: "var(--text-secondary)" }}>
          O run foi bloqueado porque os dados de {symbols.length ? `${symbols.length} ativo(s)` : "algum ativo"} têm erros graves dentro do período.
          Nada foi corrigido nem estimado. Você pode corrigir ou reimportar o dado, mudar o período ou os ativos — ou continuar:
          nesse caso <b>o dado é usado como servido</b> pela fonte e retornos, proventos e sinais nessas datas podem estar errados
          (o resultado leva um aviso forte listando os erros).
        </p>
      )}
      {attributes && (
        <p style={{ color: "var(--text-secondary)" }}>
          O universo usa atributos importados sem prova de que eram conhecidos nas datas de decisão. Você pode reimportá-los com a data de
          publicação e o documento que a comprova, mudar os critérios ou o período — ou continuar: nesse caso <b>cada versão listada é
          tratada como conhecida</b> desde a data declarada ou, sem ela, desde o início da validade, e as decisões podem usar informação
          do futuro (o resultado leva um aviso forte listando as versões).
        </p>
      )}
      {symbols.length > 0 && (
        <div style={{ overflow: "auto", maxHeight: 280 }}>
          <table className="data">
            <thead><tr><th>Ativo</th><th>Data</th><th>Tipo</th></tr></thead>
            <tbody>
              {symbols.flatMap((sym) => {
                const list = block.errors[sym];
                const rows = list.slice(0, MAX_ROWS).map((e, i) => (
                  <tr key={`${sym}-${i}`}>
                    <td className="mono">{i === 0 ? symbolLabel(sym) : ""}</td>
                    <td className="mono">{e.date}</td>
                    <td title={e.detail}>{graveTypeLabel(e.type)}</td>
                  </tr>));
                const hidden = list.length - Math.min(list.length, MAX_ROWS) + (block.more[sym] ?? 0);
                if (hidden > 0) rows.push(<tr key={`${sym}-more`}><td /><td colSpan={2} style={{ color: "var(--text-muted)" }}>… e mais {hidden} erro(s)</td></tr>);
                return rows;
              })}
            </tbody>
          </table>
        </div>
      )}
      <details>
        <summary className="cursor-pointer" style={{ color: "var(--text-muted)" }}>Detalhe técnico</summary>
        <p className="mono mt-1" lang="en" style={{ color: "var(--text-muted)", whiteSpace: "pre-wrap" }}>{block.message}</p>
      </details>
      {onOverride ? (
        !confirming ? (
          <button type="button" className="btn" disabled={pending} onClick={() => setConfirming(true)}>Rodar mesmo assim…</button>
        ) : (
          <div className="space-y-1.5" role="group" aria-label={attributes ? "Confirmar execução com os bloqueios listados" : "Confirmar execução sobre dados com erros graves"}>
            {grave && (
              <p style={{ color: "var(--bad)" }}>
                Confirma rodar sobre o dado <b>como servido</b>, com os erros acima? A permissão fica registrada na configuração
                (<span className="mono">data_quality_override</span>) e não altera o hash da configuração.
              </p>
            )}
            {attributes && (
              <p style={{ color: "var(--bad)" }}>
                Confirma tratar como <b>conhecidos</b> os atributos listados, sem prova? A permissão fica registrada na configuração
                (<span className="mono">attributes_pit_override</span>), é separada da de erros graves e não altera o hash da configuração.
              </p>
            )}
            <div className="flex flex-wrap gap-2">
              <button ref={confirmRef} type="button" className="btn btn-primary" disabled={pending}
                onClick={() => { setConfirming(false); onOverride(fields); }}>
                {pending ? "Executando…" : "Rodar mesmo assim"}</button>
              <button type="button" className="btn" onClick={() => setConfirming(false)}>Cancelar</button>
            </div>
          </div>
        )
      ) : noOverride ? <p style={{ color: "var(--text-secondary)" }}>{noOverride}</p> : null}
    </div>
  );
}

/** Erro de uma execução: o painel de qualidade de dados quando é esse o bloqueio; senão o ErrorState de sempre. */
export function RunError({ error, action, onOverride, pending, noOverride }: {
  error: unknown; action?: string; onOverride?: (fields: string[]) => void; pending?: boolean; noOverride?: React.ReactNode;
}) {
  if (!error) return null;
  const block = dataQualityBlock(error);
  if (block) return <DataQualityPanel block={block} onOverride={onOverride} pending={pending} noOverride={noOverride} />;
  // B4.1.3b: a refused rule tree / grid (422 RuleValidationError): every issue in pt-BR with where it is
  const rules = ruleErrorsOf(error);
  if (rules) return <RuleErrorsPanel issues={rules.issues} location={rules.location} />;
  return <ErrorState error={error} action={action} compact />;
}
