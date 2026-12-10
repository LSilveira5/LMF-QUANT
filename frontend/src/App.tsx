import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api/client";
import { ErrorBoundary } from "./components/State";
import { SECTIONS, navigate, useRoute } from "./lib/router";
import { AssetsView } from "./views/AssetsView";
import { BuilderView } from "./views/BuilderView";
import { StrategiesView, UniversesView } from "./views/CatalogViews";
import { CompareView } from "./views/CompareView";
import { DashboardView } from "./views/DashboardView";
import { ExperimentsView } from "./views/ExperimentsView";
import { IdeaFlowView } from "./views/IdeaFlowView";
import { ProjectsView } from "./views/ProjectsView";
import { UnifiedCompareView } from "./views/UnifiedCompareView";
import { SessionBanner } from "./components/SessionBanner";
import { HistoryView } from "./views/HistoryView";
import { ImportCsvView } from "./views/ImportCsvView";
import { JobsHistory, StudiesHistory } from "./views/HistoryPages";
import { MarketDataView } from "./views/MarketDataView";
import { NewStudyView } from "./views/NewStudyView";
import { PaperView } from "./views/PaperView";
import { PortfolioView } from "./views/PortfolioView";
import { CompanyView } from "./views/CompanyView";
import { ResearchView } from "./views/ResearchView";

function ThemeToggle() {
  const [theme, setTheme] = useState<string | null>(() => {
    try { return localStorage.getItem("theme"); } catch { return null; }
  });
  const apply = (t: string | null) => {
    setTheme(t);
    if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme;
    try { if (t) localStorage.setItem("theme", t); else localStorage.removeItem("theme"); } catch { /* storage unavailable */ }
  };
  return (
    <select className="field" style={{ width: 156 }} value={theme ?? ""} onChange={(e) => apply(e.target.value || null)} aria-label="Tema">
      <option value="">Tema: sistema</option><option value="light">Claro</option><option value="dark">Escuro</option>
    </select>
  );
}

/** Backtests picked in History for comparison (kept for this browser only). */
function useSelection(): [string[], (fn: (s: string[]) => string[]) => void] {
  const [sel, setSel] = useState<string[]>(() => {
    try { return JSON.parse(localStorage.getItem("compare") ?? "[]"); } catch { return []; }
  });
  useEffect(() => {
    try { localStorage.setItem("compare", JSON.stringify(sel)); } catch { /* storage unavailable */ }
  }, [sel]);
  return [sel, setSel];
}

export default function App() {
  const route = useRoute();
  const [selected, setSelected] = useSelection();
  const health = useQuery({ queryKey: ["health"], queryFn: api.health, retry: false, refetchInterval: 30000 });
  const section = SECTIONS.find((s) => s.id === route.section)!;
  const [studyKind, studyId] = route.section === "research" && route.page === "studies" && route.id ? route.id.split(":") : [null, null];

  return (
    <div className="min-h-dvh">
      {/* focus only: a "#main" href would be parsed by the hash router as a route */}
      <a href="#" className="skip-link" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}>Pular para o conteúdo</a>
      <header className="md:sticky top-0 z-40 border-b" style={{ borderColor: "var(--border)", background: "var(--glass)", backdropFilter: "blur(12px)" }}>
      <div className="mx-auto max-w-[1440px] flex flex-wrap items-center gap-4 px-4">
        <button className="flex items-center gap-2 font-semibold py-3 tracking-tight text-base" onClick={() => navigate({ section: "dashboard" })}
          aria-label="LMF Quant: início">
          <span aria-hidden className="inline-grid place-items-center w-7 h-7 rounded-lg text-xs font-bold"
            style={{ background: "var(--accent-strong)", color: "var(--accent-contrast)" }}>L</span>
          LMF Quant
        </button>
        <nav className="flex flex-wrap" aria-label="Seções">
          {SECTIONS.map((s) => (
            <button key={s.id} className="tab" aria-current={route.section === s.id ? "page" : undefined} aria-selected={route.section === s.id}
              onClick={() => navigate({ section: s.id })}>{s.label}</button>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-3 text-xs mono" style={{ color: "var(--text-muted)" }}>
          {health.data ? <>API ok · engine {health.data.engine_version}</> : health.isLoading ? "conectando…"
            : <span className="neg" title="Verifique se os serviços estão rodando (docker compose --profile full up)">API indisponível</span>}
          <ThemeToggle />
        </div>
      </div>
      {section.pages.length > 0 && (
        <nav className="mx-auto max-w-[1440px] flex flex-wrap px-4 border-t" style={{ borderColor: "var(--border)" }} aria-label={section.label}>
          {section.pages.map(([p, label]) => (
            <button key={p} className="tab text-sm" aria-current={route.page === p ? "page" : undefined} aria-selected={route.page === p}
              onClick={() => navigate({ section: route.section, page: p })}>{label}</button>
          ))}
        </nav>
      )}
      </header>

      <main id="main" tabIndex={-1} className="mx-auto max-w-[1440px] px-4 py-6 outline-none">
        <SessionBanner />
        <ErrorBoundary area={section.label} key={`${route.section}/${route.page}`}>
          {route.section === "dashboard" && <DashboardView />}
          {route.section === "research" && route.page === "new" && <NewStudyView id={route.id} />}
          {route.section === "research" && route.page === "builder" && <BuilderView id={route.id} />}
          {route.section === "research" && route.page === "studies" && <ResearchView key={route.id ?? ""} openRun={studyId ? { kind: studyKind!, id: studyId } : null} />}
          {route.section === "research" && route.page === "strategies" && <StrategiesView />}
          {route.section === "research" && route.page === "universes" && <UniversesView />}
          {route.section === "research" && route.page === "experiments" && <ExperimentsView openId={route.id} />}
          {route.section === "research" && route.page === "compare" && <CompareView ids={selected} studyId={route.id} onClearSelection={() => setSelected(() => [])} />}
          {route.section === "research" && route.page === "unified" && <UnifiedCompareView initialBacktestIds={selected} />}
          {route.section === "research" && route.page === "flow" && <IdeaFlowView id={route.id} selected={selected} onSelect={(id) => setSelected((s) => (s.includes(id) ? s : [...s, id]))} />}
          {route.section === "portfolio" && <PortfolioView page={route.page ?? "portfolios"} id={route.id} />}
          {route.section === "equity" && <CompanyView id={route.id ?? null} />}
          {route.section === "market" && route.page === "assets" && <AssetsView />}
          {route.section === "market" && route.page === "import" && <ImportCsvView />}
          {route.section === "market" && route.page !== "assets" && route.page !== "import" &&
            <MarketDataView page={route.page ?? "explore"} onNavigate={(p) => navigate({ section: "market", page: p })} />}
          {route.section === "paper" && <PaperView openId={route.id} />}
          {route.section === "history" && route.page === "backtests" && (
            <HistoryView selected={selected} onOpen={(id) => navigate({ section: "research", page: "new", id })}
              onToggle={(id) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))}
              onCompare={() => navigate({ section: "research", page: "compare" })} onCompareUnified={() => navigate({ section: "research", page: "unified" })} />
          )}
          {route.section === "history" && route.page === "studies" && <StudiesHistory />}
          {route.section === "history" && route.page === "projects" && <ProjectsView />}
          {route.section === "history" && route.page === "jobs" && <JobsHistory />}
        </ErrorBoundary>
      </main>
    </div>
  );
}
