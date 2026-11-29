import { describeWarning } from "../lib/warningContext";
import type { Warning } from "../api/types";

/** Onde o aviso ocorreu (estudos): resumo curto e, sob demanda, todos os lugares. Nada se renderiza sem contexto. */
export function WarningWhere({ w }: { w: Pick<Warning, "context" | "rows"> }) {
  const d = describeWarning(w);
  if (!d) return null;
  return (
    <details className="mt-0.5" style={{ color: "var(--text-secondary)" }}>
      <summary className="cursor-pointer">{d.summary}</summary>
      {d.places.length > 0 && <ul className="mono pl-4">{d.places.map((p, i) => <li key={i}>{p}</li>)}</ul>}
    </details>
  );
}
