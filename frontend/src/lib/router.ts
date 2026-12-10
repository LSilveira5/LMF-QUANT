import { useEffect, useState } from "react";

/** Navigation architecture: sections and their pages (hash routes: #/section/page/id). */
export const SECTIONS = [
  { id: "dashboard", label: "Dashboard", pages: [] as Array<[string, string]> },
  { id: "research", label: "Research", pages: [["new", "Novo estudo"], ["builder", "Construtor"], ["studies", "Estudos"], ["strategies", "Estratégias"],
    ["universes", "Universos"], ["experiments", "Experimentos"], ["compare", "Comparação"], ["unified", "Comparação unificada"],
    ["flow", "Ideia → decisão"]] as Array<[string, string]> },
  { id: "portfolio", label: "Portfolio", pages: [["portfolios", "Carteiras"], ["optimization", "Otimização"], ["frontier", "Fronteira eficiente"], ["risk", "Risco"],
    ["exposure", "Exposição"]] as Array<[string, string]> },
  { id: "equity", label: "Equity Research", pages: [] as Array<[string, string]> },
  { id: "market", label: "Market Data", pages: [["assets", "Ativos"], ["import", "Importar CSV"], ["explore", "Explorar"], ["fixed", "Renda fixa"],
    ["curves", "Curvas"], ["macro", "Macro"], ["fx", "FX"], ["factors", "Fatores"], ["sources", "Fontes"]] as Array<[string, string]> },
  { id: "paper", label: "Paper Trading", pages: [] as Array<[string, string]> },
  { id: "history", label: "History", pages: [["backtests", "Backtests"], ["studies", "Estudos"], ["projects", "Projetos"], ["jobs", "Tarefas"]] as Array<[string, string]> },
] as const;

export type SectionId = (typeof SECTIONS)[number]["id"];

export interface Route {
  section: SectionId;
  page: string | null;
  id: string | null;
}

export function parseHash(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent);
  // company pages lived under Market Data before they got their own section: old links keep working
  if (parts[0] === "market" && parts[1] === "companies") return { section: "equity", page: null, id: parts[2] ?? null };
  const section = SECTIONS.find((s) => s.id === parts[0]);
  if (!section) return { section: "dashboard", page: null, id: null };
  const pages = section.pages.map(([p]) => p);
  const page = parts[1] && pages.includes(parts[1]) ? parts[1] : pages[0] ?? null;
  const id = page && parts[1] === page ? parts[2] ?? null : section.pages.length === 0 ? parts[1] ?? null : null;
  return { section: section.id, page, id };
}

export function toHash(r: Partial<Route> & { section: SectionId }): string {
  const parts: string[] = [r.section];
  if (r.page) parts.push(r.page);
  if (r.id) parts.push(encodeURIComponent(r.id));
  return "#/" + parts.join("/");
}

// ---- leave guard (B4.1.3b): a screen with unsaved edits asks before the route changes ------------------------------------------------

/** Returns false to stay (the screen asked the user and they chose to stay). */
export type LeaveGuard = (to: Route) => boolean;
let leaveGuard: LeaveGuard | null = null;
let approvedHash: string | null = null;

/** Installs the guard of the current screen; returns the function that removes it. */
export function setLeaveGuard(fn: LeaveGuard): () => void {
  leaveGuard = fn;
  return () => { if (leaveGuard === fn) leaveGuard = null; };
}

/** Asks the installed guard about a route change (true = go on). Also used by back/forward (hashchange). */
export function mayLeave(to: Route): boolean {
  return !leaveGuard || leaveGuard(to);
}

/** Goes to `r` if the leave guard accepts. `onApproved` runs only then, right before the address changes (e.g. the builder's "Testar"
 * stores its hand-off there, so a cancelled leave leaves nothing pending). Returns whether it navigated. */
export function navigate(r: Partial<Route> & { section: SectionId }, onApproved?: () => void): boolean {
  const hash = toHash(r);
  if (!mayLeave(parseHash(hash))) return false;
  onApproved?.();
  if (typeof window === "undefined") return true;
  // only a CHANGE of address fires hashchange; approving the current address would stay pending and later let a Back/Forward to it
  // skip the guard (audit L1)
  approvedHash = window.location.hash === hash ? null : hash;
  window.location.hash = hash;
  return true;
}

/** A hashchange: true = follow it; false = the user chose to stay (the caller puts the previous address back). An address change
 * made by `navigate` was approved already; any other one (Back / Forward, a typed address) asks the guard. */
export function acceptHashChange(hash: string): boolean {
  const approved = approvedHash !== null && hash === approvedHash;
  approvedHash = null;
  return approved || mayLeave(parseHash(hash));
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseHash(window.location.hash));
  useEffect(() => {
    let current = window.location.hash;
    const on = () => {
      const hash = window.location.hash;
      if (!acceptHashChange(hash)) {
        // back/forward or a typed address left a screen with unsaved edits and the user chose to stay: put the address back
        try { window.history.replaceState(null, "", current || "#/"); } catch { /* no history API */ }
        return;
      }
      current = hash;
      setRoute(parseHash(hash));
    };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}
