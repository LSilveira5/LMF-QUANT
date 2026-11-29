// B4.4 (U4) — "ideia -> decisão": a guided path over the EXISTING screens. Pure helpers (no React): the five steps, what each one links to,
// the decision outcomes and the text saved through U3 (a note of kind "decision" and, optionally, a tag). No new engine concept.
import { org } from "../api/org";
import { normalizeTag } from "./org";

export type StepKey = "define" | "run" | "compare" | "robust" | "decide";

export const FLOW_STEPS: Array<{ key: StepKey; label: string; what: string }> = [
  { key: "define", label: "Definir", what: "Escreva a ideia como uma estratégia, ativos e período." },
  { key: "run", label: "Rodar", what: "Rode o backtest e escolha o candidato." },
  { key: "compare", label: "Comparar", what: "Ponha o candidato ao lado de alternativas." },
  { key: "robust", label: "Robustez", what: "Veja se o resultado resiste a custos, janelas e regimes." },
  { key: "decide", label: "Decidir", what: "Registre a decisão e o porquê." },
];

export type StepStatus = "done" | "current" | "todo" | "seen";

/** The status of each step: `done` only for what the data proves (a candidate exists; a decision was recorded); `seen` for steps the user
 * already opened; the open one is `current`. */
export function stepStatuses(s: { current: StepKey; hasCandidate: boolean; hasDecision: boolean; seen: StepKey[] }): Record<StepKey, StepStatus> {
  const out = {} as Record<StepKey, StepStatus>;
  for (const { key } of FLOW_STEPS) {
    out[key] = key === s.current ? "current"
      : (key === "define" || key === "run") && s.hasCandidate ? "done"
      : key === "decide" && s.hasDecision ? "done"
      : s.seen.includes(key) ? "seen" : "todo";
  }
  return out;
}

/** The step a flow opens on: without a candidate, the start; with one, the comparison. */
export const firstStep = (hasCandidate: boolean): StepKey => (hasCandidate ? "compare" : "define");

export interface Outcome { key: "go" | "more" | "drop"; label: string; tag: string }
export const OUTCOMES: Outcome[] = [
  { key: "go", label: "Seguir adiante", tag: "decisão: seguir" },
  { key: "more", label: "Estudar mais", tag: "decisão: estudar mais" },
  { key: "drop", label: "Descartar", tag: "decisão: descartar" },
];
/** Every tag a decision can add (the flow replaces the previous one, so an item never carries two outcomes). */
export const OUTCOME_TAGS: string[] = OUTCOMES.map((o) => normalizeTag(o.tag)).filter((t): t is string => !!t);

/** The text of the decision note: the outcome, then the reason. */
export function decisionBody(outcome: Outcome | null, reason: string): string {
  const why = reason.trim();
  const head = outcome ? outcome.label : "";
  return head && why ? `${head}. ${why}` : head || why;
}

/** The tag set after recording `outcome`: the previous outcome tag leaves, the new one enters; the user's other tags stay. */
export function tagsAfterDecision(current: string[], outcome: Outcome | null): string[] {
  const kept = current.filter((t) => !OUTCOME_TAGS.includes(t));
  if (!outcome) return kept;
  const t = normalizeTag(outcome.tag);
  return t ? [...kept, t].sort() : kept;
}

/** Saves the decision through the organisation notes: a note of kind "decision" and, when an outcome was chosen, its tag (the previous outcome tag leaves). */
export async function recordDecision(backtestId: string, outcome: Outcome | null, reason: string, currentTags: string[]): Promise<void> {
  await org.addNote("backtest", backtestId, decisionBody(outcome, reason), "decision");
  if (outcome) await org.setTags("backtest", backtestId, tagsAfterDecision(currentTags, outcome));
}
