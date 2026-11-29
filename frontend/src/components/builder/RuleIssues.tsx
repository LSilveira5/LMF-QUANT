import type { RuleIssue } from "../../api/builder";
import { issueHasDetail, issueText, pathLabel, ruleWarningText, shownWarnings, type Line, type RulesSection } from "../../lib/ruleText";

/** One error in pt-BR (the backend's English message only as a technical detail, when the pt-BR text drops information). */
export function IssueText({ issue }: { issue: RuleIssue & { local?: boolean } }) {
  return (
    <>
      {issueText(issue)}
      {issueHasDetail(issue) && <span className="block mono" lang="en" style={{ color: "var(--text-muted)", fontSize: 11 }}>{issue.message}</span>}
    </>
  );
}

/** The errors of a refused tree outside the editor (a 422 of a backtest / study submit): pt-BR, each with where it is in the rules.
 * `location`: where the tree is in the request (`parameters`, `strategies[i].parameters`, `grid`). */
export function RuleErrorsPanel({ issues, location, onOpenBuilder }: { issues: RuleIssue[]; location: string | null; onOpenBuilder?: () => void }) {
  const where = location === "grid" ? "A grade de parâmetros livres foi recusada"
    : location && /^strategies\[(\d+)\]/.test(location) ? `As regras da estratégia ${+/^strategies\[(\d+)\]/.exec(location)![1] + 1} foram recusadas`
    : "As regras da estratégia foram recusadas";
  return (
    <div role="alert" className="text-xs p-2 rounded space-y-1" style={{ background: "var(--warn-bg)", border: "1px solid var(--bad)" }}>
      <div className="font-semibold" style={{ color: "var(--bad)" }}>{where}: nada foi executado.</div>
      <ul className="space-y-1">
        {issues.map((i, k) => (
          <li key={k}><span style={{ color: "var(--text-muted)" }}>{pathLabel(i.path, location === "grid")}: </span><IssueText issue={i} /></li>
        ))}
      </ul>
      {onOpenBuilder && <button type="button" className="btn text-xs" onClick={onOpenBuilder}>Abrir no construtor</button>}
    </div>
  );
}

/** Warnings of a tree in plain pt-BR (with where each one is). */
export function RuleWarnings({ warnings: all }: { warnings: RuleIssue[] }) {
  // quiet ones (additive_exit_fraction on every fraction exit) are a note in the exits section instead (audit L7)
  const warnings = shownWarnings(all);
  if (!warnings.length) return null;
  return (
    <ul className="space-y-1 text-xs" aria-label="Avisos das regras">
      {warnings.map((w, k) => (
        <li key={k} className="px-2 py-1 rounded" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          ⚠ {ruleWarningText(w.code) ?? "Aviso sobre esta regra."}
          <span className="block" style={{ color: "var(--text-muted)" }}>{pathLabel(w.path)}</span>
        </li>
      ))}
    </ul>
  );
}

function LineItem({ line }: { line: Line }) {
  return (
    <li>
      {line.text}
      {line.children && <ul className="pl-4 list-disc space-y-0.5">{line.children.map((c, i) => <LineItem key={i} line={c} />)}</ul>}
    </li>
  );
}

/** Read-only plain-language rendering of the rules (editor preview, result pages). */
export function RulesSummary({ sections, compact }: { sections: RulesSection[]; compact?: boolean }) {
  return (
    <div className={compact ? "space-y-1 text-xs" : "space-y-2 text-sm"} style={{ color: "var(--text-secondary)" }}>
      {sections.map((s) => (
        <div key={s.title}>
          <div className="label">{s.title}</div>
          <ul className="space-y-0.5">{s.lines.map((l, i) => <LineItem key={i} line={l} />)}</ul>
        </div>
      ))}
    </div>
  );
}
