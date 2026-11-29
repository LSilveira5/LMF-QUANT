import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { org } from "../api/org";
import { robustness } from "../api/robustness";
import { CriteriaTable } from "../components/Robustness";
import { Empty, ErrorState, Loading } from "../components/State";
import { decisionBody, firstStep, FLOW_STEPS, OUTCOMES, recordDecision, stepStatuses, type Outcome, type StepKey } from "../lib/ideaFlow";
import { checkNote, decisionsOf, orgErrorText } from "../lib/org";
import { date, num, pct } from "../lib/format";
import { navigate } from "../lib/router";
import { strategyLabel } from "../lib/builderHandoff";

const STATUS_MARK = { done: "✓", current: "●", seen: "○", todo: "" } as const;
const STATUS_TEXT = { done: "feito", current: "aberto", seen: "visto", todo: "a fazer" } as const;

/** "Ideia → decisão" (U4): five steps over the screens that already exist. The candidate backtest is in the address (`#/research/flow/<id>`); the
 * decision is a note of kind "decision" (and an outcome tag) saved through U3. Nothing here runs or computes anything new. */
export function IdeaFlowView({ id, selected, onSelect, initialStep }: { id: string | null; selected: string[]; onSelect: (id: string) => void; initialStep?: StepKey }) {
  const [step, setStep] = useState<StepKey>(() => initialStep ?? firstStep(!!id));
  const [seen, setSeen] = useState<StepKey[]>([]);
  const bt = useQuery({ queryKey: ["backtest", id], queryFn: () => api.backtest(id!), enabled: !!id });
  const ann = useQuery({ queryKey: ["org", "object", "backtest", id], queryFn: () => org.annotations("backtest", id!), enabled: !!id });
  const go = (k: StepKey) => { setSeen((s) => (s.includes(step) ? s : [...s, step])); setStep(k); };
  const status = stepStatuses({ current: step, hasCandidate: !!id && !!bt.data, hasDecision: decisionsOf(ann.data?.notes ?? []).length > 0, seen });
  const at = FLOW_STEPS.findIndex((s) => s.key === step);
  return (
    <div className="space-y-4">
      <div className="space-y-1">
        <h2 className="text-base font-semibold">Da ideia à decisão</h2>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          Um roteiro sobre as telas que já existem: nada é calculado de novo aqui. Escolher entre alternativas é um teste múltiplo, então a decisão fica
          registrada com o motivo, e os números das telas seguem sendo só os gravados.
        </p>
      </div>
      <ol className="flex flex-wrap gap-2" aria-label="Etapas">
        {FLOW_STEPS.map((s, i) => (
          <li key={s.key}>
            <button type="button" className="tab text-sm" aria-current={status[s.key] === "current" ? "step" : undefined} aria-pressed={status[s.key] === "current"}
              onClick={() => go(s.key)}>
              <span className="mono" style={{ color: "var(--text-muted)" }}>{i + 1}</span> {s.label}
              {status[s.key] !== "todo" && (
                <span className="text-xs ml-1" style={{ color: status[s.key] === "done" ? "var(--good)" : "var(--text-muted)" }}>
                  <span aria-hidden>{STATUS_MARK[status[s.key]]}</span><span className="sr-only"> ({STATUS_TEXT[status[s.key]]})</span>
                </span>
              )}
            </button>
          </li>
        ))}
      </ol>
      {id && (bt.isLoading ? <Loading what="Abrindo o candidato" />
        : bt.error ? <ErrorState error={bt.error} action="abrir o candidato" onRetry={() => bt.refetch()} />
        : bt.data ? <Candidate bt={bt.data} /> : null)}
      <section className="panel p-4 space-y-3" aria-label={FLOW_STEPS[at].label}>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>{FLOW_STEPS[at].what}</p>
        {step === "define" && <DefineStep onNext={() => go("run")} />}
        {step === "run" && <RunStep id={id} />}
        {step === "compare" && <CompareStep id={id} selected={selected} onSelect={onSelect} onPickCandidate={() => go("run")} />}
        {step === "robust" && <RobustStep id={id} onPickCandidate={() => go("run")} />}
        {step === "decide" && <DecideStep id={id} onPickCandidate={() => go("run")} />}
        <div className="flex gap-2 pt-1">
          {at > 0 && <button type="button" className="btn text-xs" onClick={() => go(FLOW_STEPS[at - 1].key)}>← Etapa anterior</button>}
          {at < FLOW_STEPS.length - 1 && <button type="button" className="btn text-xs" onClick={() => go(FLOW_STEPS[at + 1].key)}>Próxima etapa →</button>}
        </div>
      </section>
    </div>
  );
}

function Candidate({ bt }: { bt: { id: string; name: string | null; strategy: string; assets: string[]; start_date: string; end_date: string; headline: Record<string, number | null> } }) {
  return (
    <section className="panel px-3 py-2 text-xs flex flex-wrap items-baseline gap-x-4 gap-y-1" aria-label="Candidato">
      <span className="label">Candidato</span>
      <b>{bt.name ?? `${strategyLabel(bt.strategy)} · ${bt.assets.join(", ")}`}</b>
      <span className="mono" style={{ color: "var(--text-muted)" }}>{bt.start_date} → {bt.end_date}</span>
      <span className="mono">CAGR {pct(bt.headline.cagr)} · Sharpe {num(bt.headline.sharpe)} · Max DD {pct(bt.headline.max_drawdown)}</span>
      <button type="button" className="underline" onClick={() => navigate({ section: "research", page: "new", id: bt.id })}>Abrir o resultado completo</button>
    </section>
  );
}

function NeedCandidate({ onPick }: { onPick: () => void }) {
  return (
    <Empty title="Escolha o candidato primeiro" action={<button type="button" className="btn" onClick={onPick}>Escolher o backtest</button>}>
      Esta etapa olha para um backtest salvo. Escolha um na etapa “Rodar”.
    </Empty>
  );
}

function DefineStep({ onNext }: { onNext: () => void }) {
  return (
    <div className="space-y-2 text-sm">
      <p>Monte a estratégia em um destes lugares e rode. Custos e premissas vêm preenchidos e aparecem no formulário.</p>
      <div className="flex flex-wrap gap-2">
        <button type="button" className="btn btn-primary" onClick={() => navigate({ section: "research", page: "new" })}>Novo estudo</button>
        <button type="button" className="btn" onClick={() => navigate({ section: "research", page: "builder" })}>Construtor de regras</button>
        <button type="button" className="btn" onClick={onNext}>Já tenho um backtest</button>
      </div>
    </div>
  );
}

function RunStep({ id }: { id: string | null }) {
  const list = useQuery({ queryKey: ["backtests"], queryFn: () => api.backtests() });
  if (list.isLoading) return <Loading what="Carregando os backtests" />;
  if (list.error) return <ErrorState error={list.error} action="carregar os backtests" onRetry={() => list.refetch()} />;
  if (!list.data?.length) {
    return (
      <Empty title="Nenhum backtest salvo" action={<button type="button" className="btn btn-primary" onClick={() => navigate({ section: "research", page: "new" })}>Novo estudo</button>}>
        Rode um backtest para ter um candidato.
      </Empty>
    );
  }
  return (
    <label className="block text-sm space-y-1"><span className="label">Backtest candidato</span>
      <select className="field" value={id ?? ""} onChange={(e) => { if (e.target.value) navigate({ section: "research", page: "flow", id: e.target.value }); }}>
        <option value="">Escolha…</option>
        {list.data.map((b) => <option key={b.id} value={b.id}>{b.name ?? strategyLabel(b.strategy)} · {b.assets.join(",")} · {date(b.created_at)}</option>)}
      </select>
    </label>
  );
}

function CompareStep({ id, selected, onSelect, onPickCandidate }: { id: string | null; selected: string[]; onSelect: (id: string) => void; onPickCandidate: () => void }) {
  if (!id) return <NeedCandidate onPick={onPickCandidate} />;
  const on = selected.includes(id);
  return (
    <div className="space-y-2 text-sm">
      <p>Ponha o candidato ao lado de alternativas: outras estratégias, parâmetros vizinhos ou cenários de custo. A comparação unificada mostra o que muda na
        configuração e as métricas lado a lado, sem ranking.</p>
      <div className="flex flex-wrap gap-2">
        {!on && <button type="button" className="btn" onClick={() => onSelect(id)}>Incluir o candidato na seleção</button>}
        {on && <span className="text-xs self-center" role="status">O candidato está na seleção ({selected.length} {selected.length === 1 ? "item" : "itens"}).</span>}
        <button type="button" className="btn btn-primary" onClick={() => navigate({ section: "research", page: "unified" })}>Abrir a comparação unificada</button>
        <button type="button" className="btn" onClick={() => navigate({ section: "research", page: "new" })}>Rodar uma alternativa</button>
      </div>
    </div>
  );
}

function RobustStep({ id, onPickCandidate }: { id: string | null; onPickCandidate: () => void }) {
  const q = useQuery({ queryKey: ["robustness", id], queryFn: () => robustness.ofBacktest(id!), enabled: !!id });
  if (!id) return <NeedCandidate onPick={onPickCandidate} />;
  return (
    <div className="space-y-3">
      {q.isLoading ? <Loading what="Calculando a robustez" detail="Lê só a série gravada do backtest; nada é rodado de novo." />
        : q.error ? <ErrorState error={q.error} action="carregar a robustez deste backtest" onRetry={() => q.refetch()} />
        : q.data ? <CriteriaTable data={q.data} /> : null}
      <div className="flex flex-wrap gap-2">
        <button type="button" className="btn" onClick={() => navigate({ section: "research", page: "new", id })}>Ver a aba Robustez completa</button>
        <button type="button" className="btn" onClick={() => navigate({ section: "research", page: "studies" })}>Estudos: sensibilidade, walk-forward, custos</button>
      </div>
    </div>
  );
}

const PREMISES = [
  "O backtest é só o gravado: custos, janela e dados estão em “Dados” e “Disclaimers” do resultado.",
  "Entre várias alternativas testadas, o melhor resultado tende a ser otimista (teste múltiplo): conte quantas você olhou.",
  "A decisão é uma anotação sua: não muda o resultado, a configuração nem a reprodução.",
];

export function Premises({ items }: { items: string[] }) {
  return (
    <div className="text-xs p-2 rounded" style={{ background: "var(--surface-2)", color: "var(--text-secondary)" }} aria-label="Premissas da decisão">
      <div className="label">Premissas</div>
      <ul className="list-disc pl-4">{items.map((p) => <li key={p}>{p}</li>)}</ul>
    </div>
  );
}

function DecideStep({ id, onPickCandidate }: { id: string | null; onPickCandidate: () => void }) {
  const qc = useQueryClient();
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const [reason, setReason] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const ann = useQuery({ queryKey: ["org", "object", "backtest", id], queryFn: () => org.annotations("backtest", id!), enabled: !!id });
  const save = useMutation({
    mutationFn: () => recordDecision(id!, outcome, reason, ann.data?.tags ?? []),
    onSuccess: () => {
      setReason(""); setOutcome(null);
      void qc.invalidateQueries({ queryKey: ["org"] });
    },
  });
  if (!id) return <NeedCandidate onPick={onPickCandidate} />;
  if (ann.isLoading) return <Loading what="Carregando as anotações" />;
  if (ann.error || !ann.data) return <ErrorState error={ann.error} action="carregar as anotações" onRetry={() => ann.refetch()} />;
  const decisions = decisionsOf(ann.data.notes);
  const submit = () => {
    if (!checkNote(decisionBody(outcome, reason)).ok) { setProblem("Escolha um desfecho ou escreva o motivo da decisão."); return; }
    setProblem(null); save.mutate();
  };
  return (
    <div className="space-y-3">
      <Premises items={PREMISES} />
      {decisions.length > 0 && (
        <ul className="space-y-1" aria-label="Decisões registradas">
          {decisions.map((d, i) => (
            <li key={d.id} className="text-xs rounded px-2 py-1.5" style={{ background: "var(--info-bg)" }}>
              <b>{i === 0 ? "Decisão atual" : "Decisão anterior"}</b> <span className="mono" style={{ color: "var(--text-muted)" }}>{date(d.created_at)}</span>
              <div className="whitespace-pre-wrap break-words">{d.body}</div>
            </li>
          ))}
        </ul>
      )}
      <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); submit(); }}>
        <div className="flex flex-wrap gap-1" role="group" aria-label="Desfecho">
          {OUTCOMES.map((o) => <button key={o.key} type="button" className="tab text-sm" aria-pressed={outcome?.key === o.key} onClick={() => setOutcome(outcome?.key === o.key ? null : o)}>{o.label}</button>)}
        </div>
        <textarea className="field text-sm" rows={3} value={reason} aria-label="Motivo da decisão" placeholder="Por que? O que você viu nas etapas anteriores…"
          onChange={(e) => { setReason(e.target.value); setProblem(null); }} />
        <div className="flex items-center gap-2">
          <button type="submit" className="btn btn-primary" disabled={save.isPending}>{save.isPending ? "Salvando…" : "Registrar decisão"}</button>
          {problem && <span className="text-xs neg" role="alert">{problem}</span>}
          {save.error && <span className="text-xs neg" role="alert">{orgErrorText(save.error)}</span>}
          {save.isSuccess && !save.isPending && <span className="text-xs" role="status" style={{ color: "var(--good)" }}>Decisão registrada.</span>}
        </div>
      </form>
    </div>
  );
}
