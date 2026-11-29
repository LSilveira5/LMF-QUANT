import { Component, type ReactNode } from "react";
import { friendly } from "../lib/errors";

/** Shared UI states: loading, empty, error, partial result, stale data. */

export function Loading({ what = "Carregando", detail }: { what?: string; detail?: string }) {
  return (
    <div className="panel p-6 text-sm" role="status" aria-live="polite" style={{ color: "var(--text-muted)" }}>
      <div>{what}…</div>
      {detail && <div className="text-xs mt-1">{detail}</div>}
      <div aria-hidden className="mt-4 space-y-2">
        <div className="skeleton h-3 w-2/3" /><div className="skeleton h-3 w-1/2" /><div className="skeleton h-3 w-5/6" />
      </div>
    </div>
  );
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="panel p-8 text-center space-y-2" style={{ color: "var(--text-muted)" }}>
      <div className="text-sm font-semibold" style={{ color: "var(--text-secondary)" }}>{title}</div>
      {children && <div className="text-xs">{children}</div>}
      {action && <div className="pt-1">{action}</div>}
    </div>
  );
}

export function ErrorState({ error, action, onRetry, compact }: { error: unknown; action?: string; onRetry?: () => void; compact?: boolean }) {
  if (!error) return null;
  const f = friendly(error, action);
  return (
    <div role="alert" className={compact ? "text-xs p-2 rounded" : "panel p-4 text-sm space-y-1"}
      style={{ background: "var(--warn-bg)", color: "var(--text-primary)", borderColor: "var(--bad)" }}>
      <div className="font-semibold" style={{ color: "var(--bad)" }}>{f.title}</div>
      {f.detail && <div className="text-xs" style={{ color: "var(--text-secondary)" }}>{f.detail}</div>}
      {f.hint && <div className="text-xs" style={{ color: "var(--text-muted)" }}>{f.hint}</div>}
      {onRetry && <button className="btn text-xs mt-1" onClick={onRetry}>Tentar de novo</button>}
    </div>
  );
}

/** A result that exists but is incomplete (some sections unavailable, cells failed, ...). */
export function Partial({ items }: { items: string[] }) {
  if (!items.length) return null;
  return (
    <div className="text-xs px-3 py-2 rounded" role="note" style={{ background: "var(--info-bg)", color: "var(--text-secondary)" }}>
      <b>Resultado parcial.</b> {items.join(" · ")}
    </div>
  );
}

/** Data older than expected: shown next to anything computed from it. */
export function Stale({ label, title }: { label: string; title?: string }) {
  return (
    <span className="text-xs px-1.5 py-0.5 rounded mono" title={title} style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
      ⚠ {label}
    </span>
  );
}

/** Rendering failures become a readable message instead of a blank page. */
export class ErrorBoundary extends Component<{ children: ReactNode; area?: string }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  componentDidCatch(error: Error) {
    console.error("render error", this.props.area, error);
  }
  render() {
    if (this.state.error) {
      return (
        <div role="alert" className="panel p-4 text-sm space-y-2">
          <div className="font-semibold" style={{ color: "var(--bad)" }}>Não foi possível exibir {this.props.area ?? "esta tela"}</div>
          <div className="text-xs" style={{ color: "var(--text-secondary)" }}>
            Um dado veio em um formato inesperado. Os dados salvos não foram alterados. Detalhe técnico: {this.state.error.message}
          </div>
          <button className="btn text-xs" onClick={() => this.setState({ error: null })}>Tentar de novo</button>
        </div>
      );
    }
    return this.props.children;
  }
}
