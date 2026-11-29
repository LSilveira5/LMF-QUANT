// B4.4 (U2) contract tests: the report is fetched through the single API layer (so the session token travels with it), read as a blob and
// opened / saved from it. The REAL headers and bodies (src/lib/__fixtures__/report) go through the real client and component.
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ExportButtons, ReportButton } from "../components/ReportButton";
import { fetchExport, fetchReport, filenameOf, reportPath } from "../api/reports";
import { ReportRefused, openReport, saveFile, showFile } from "./download";
import { REPORT_CSP, hardenReport } from "./reportSafety";
import { FakeDOMParser } from "./miniHtml.testhelper";
import { configureAuth, resetAuth } from "./auth";
import { ApiRequestError } from "./http";
import { friendly } from "./errors";

const raw = import.meta.glob("./__fixtures__/report/{report_headers.json,report_backtest.html,report_study_sensitivity.html}", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const byName = (n: string) => Object.entries(raw).find(([p]) => p.endsWith(n))![1];
const HEADERS = JSON.parse(byName("report_headers.json")) as Record<"backtest" | "study", Record<string, string | number>>;
// the fixtures were normalised with placeholders written as tags (<id-1>, <timestamp>...): in the real output they are escaped text
const unplaceholder = (h: string) => h.replace(/<(id-\d+|timestamp|duration_ms|created_at|updated_at|sha256|digest)>/g, "&lt;$1&gt;");
const HTML = { backtest: unplaceholder(byName("report_backtest.html")), study: unplaceholder(byName("report_study_sensitivity.html")) };

beforeAll(() => { configureAuth({ token: null, parentOrigins: [] }); });
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); resetAuth(); configureAuth({ token: null, parentOrigins: [] }); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/\s+/g, " ");
const html = (el: React.ReactElement) => renderToStaticMarkup(<QueryClientProvider client={new QueryClient()}>{el}</QueryClientProvider>);

const answer = (kind: "backtest" | "study") => {
  const h = HEADERS[kind];
  return new Response(HTML[kind], { status: Number(h.status_code), headers: {
    "Content-Type": String(h.content_type), "X-Report-Version": String(h.x_report_version), "X-Report-Sha256": "a".repeat(64),
    "Content-Disposition": String(h.content_disposition).replace("<id8>", "ab12cd34"), "Cache-Control": String(h.cache_control),
  } });
};

describe("the real report headers", () => {
  it("both kinds: 200, html, versioned, no-store, a CSP that blocks everything", () => {
    for (const kind of ["backtest", "study"] as const) {
      const h = HEADERS[kind];
      expect(h.status_code).toBe(200);
      expect(h.content_type).toBe("text/html; charset=utf-8");
      expect(h.x_report_version).toBe("report_v1");
      expect(h.cache_control).toBe("no-store");
      expect(String(h.content_security_policy)).toContain("default-src 'none'");
    }
  });
  it("filenameOf reads the Content-Disposition of the server", () => {
    expect(filenameOf(String(HEADERS.backtest.content_disposition))).toBe("relatorio_backtest_<id8>.html");
    expect(filenameOf(String(HEADERS.study.content_disposition))).toBe("relatorio_estudo_<id8>.html");
    expect(filenameOf('attachment; filename="a/b\\c.xlsx"')).toBe("a_b_c.xlsx");
    expect(filenameOf("attachment; filename*=UTF-8''relat%C3%B3rio.html")).toBe("relatório.html");
    expect(filenameOf(null)).toBeNull();
    expect(filenameOf("inline")).toBeNull();
  });
  it("the real bodies are self-contained pages (the reader needs nothing else)", () => {
    for (const body of Object.values(HTML)) {
      expect(body.startsWith("<!DOCTYPE html>") || body.startsWith("<!doctype html>")).toBe(true);
      expect(body).not.toMatch(/<script|<link|<img|src=|@import|url\(/i);
      for (const h of body.match(/href="[^"]*"/g) ?? []) expect(h.startsWith('href="#'), h).toBe(true);   // only the table of contents: links inside the page
      expect(body).toContain("fim-do-corpo-deterministico");
    }
  });
});

describe("fetching the report", () => {
  it("backtest and study: right route, blob with the page, file name and hash from the headers", async () => {
    const f = vi.fn().mockImplementation((u: string) => Promise.resolve(answer(u.includes("/backtests/") ? "backtest" : "study")));
    vi.stubGlobal("fetch", f);
    const b = await fetchReport("backtest", "bt-1");
    const s = await fetchReport("study", "run-1", true);
    expect(f.mock.calls.map((c) => c[0])).toEqual(["/api/backtests/bt-1/report", "/api/research/run-1/report?stamp=true"]);
    expect(await b.blob.text()).toBe(HTML.backtest);
    expect(b.blob.type).toContain("text/html");
    expect(b.filename).toBe("relatorio_backtest_ab12cd34.html");
    expect(b.sha256).toBe("a".repeat(64));
    expect(b.version).toBe("report_v1");
    expect(await s.blob.text()).toBe(HTML.study);
    expect(s.filename).toBe("relatorio_estudo_ab12cd34.html");
    expect(reportPath("backtest", "x y")).toBe("/backtests/x%20y/report");
  });
  it("without Content-Disposition the name is built from the id", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(() => Promise.resolve(new Response("<html></html>", { status: 200, headers: { "Content-Type": "text/html" } }))));
    expect((await fetchReport("study", "abcdef0123456789")).filename).toBe("relatorio_estudo_abcdef01.html");
    expect((await fetchExport("abcdef0123456789", "csv")).filename).toBe("backtest_abcdef01.csv");
  });
  it("jwt mode: the bearer token travels with the report (a plain link could not carry it)", async () => {
    configureAuth({ token: "tok-r", parentOrigins: [] });
    const f = vi.fn().mockImplementation(() => Promise.resolve(answer("backtest")));
    vi.stubGlobal("fetch", f);
    await fetchReport("backtest", "bt-1");
    await fetchExport("bt-1", "xlsx");
    expect(f.mock.calls.map((c) => new Headers(c[1].headers).get("Authorization"))).toEqual(["Bearer tok-r", "Bearer tok-r"]);
  });
  it("404 and 401 are plain errors with their friendly text", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.stubGlobal("fetch", vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify({ error: "NotFoundError", detail: "Backtest x not found" }), { status: 404 }))));
    const e = (await fetchReport("backtest", "x").catch((x) => x)) as ApiRequestError;
    expect(e.kind).toBe("not_found");
    expect(friendly(e, "gerar o relatório").title).toBe("Não foi possível gerar o relatório");
    configureAuth({ token: "t", parentOrigins: [] });
    vi.stubGlobal("fetch", vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify({ error: "Unauthorized", detail: "Token expired." }), { status: 401 }))));
    const e2 = (await fetchReport("backtest", "x").catch((x) => x)) as ApiRequestError;
    expect(e2.kind).toBe("unauthorized");
  });
});

describe("opening and saving", () => {
  const anchor = () => ({ href: "", download: "", rel: "", click: vi.fn(), remove: vi.fn() });
  it("saveFile: a temporary link with the file name, clicked once", () => {
    const a = anchor();
    vi.stubGlobal("document", { createElement: () => a, body: { appendChild: vi.fn() } });
    saveFile({ blob: new Blob(["x"]), filename: "r.html" });
    expect(a.download).toBe("r.html");
    expect(a.href).toMatch(/^blob:/);
    expect(a.click).toHaveBeenCalledTimes(1);
    expect(a.remove).toHaveBeenCalled();
  });
  it("showFile: the window opened inside the click gets the blob URL and loses its opener; no window (blocked) = saved instead", () => {
    const win = { closed: false, opener: {} as unknown, location: { href: "" } };
    showFile(win as unknown as Window, { blob: new Blob(["x"]), filename: "r.html" });
    expect(win.location.href).toMatch(/^blob:/);
    expect(win.opener).toBeNull();
    const a = anchor();
    vi.stubGlobal("document", { createElement: () => a, body: { appendChild: vi.fn() } });
    showFile(null, { blob: new Blob(["x"]), filename: "blocked.html" });
    expect(a.download).toBe("blocked.html");
    const a2 = anchor();
    vi.stubGlobal("document", { createElement: () => a2, body: { appendChild: vi.fn() } });
    showFile({ closed: true } as unknown as Window, { blob: new Blob(["x"]), filename: "closed.html" });
    expect(a2.download).toBe("closed.html");
  });
});

describe("the buttons", () => {
  it("'Gerar relatório' says what it does; the exports are three buttons, not links without a token", () => {
    const r = html(<ReportButton kind="backtest" id="bt-1" />);
    expect(textOf(r)).toContain("Gerar relatório");
    expect(r).toContain("Imprimir → Salvar como PDF");
    expect(r).not.toContain("disabled");
    expect(r).not.toContain("<a ");
    const e = html(<ExportButtons id="bt-1" />);
    expect(textOf(e)).toContain("XLSX");
    expect(textOf(e)).toContain("CSV");
    expect(textOf(e)).toContain("JSON");
    expect(e).not.toContain("<a ");
    expect(e).not.toContain("href=");
  });
});

describe("L3: the report is shown only after it was checked and given the server's policy (a blob has no response headers)", () => {
  beforeEach(() => { vi.stubGlobal("DOMParser", FakeDOMParser); });   // no DOM in node: the tolerant test parser stands in (see miniHtml.testhelper.ts)
  const META = `<meta http-equiv="Content-Security-Policy" content="${REPORT_CSP}">`;
  it("the policy is the server's: nothing is allowed but inline style", () => {
    expect(REPORT_CSP).toBe(String(HEADERS.backtest.content_security_policy));
    expect(REPORT_CSP).not.toMatch(/script-src|unsafe-eval|\*|data:|https?:/);
  });
  it("both real reports pass the check; the shown copy is the server's body plus ONE meta line, the first thing inside <head>", () => {
    for (const body of Object.values(HTML)) {
      const h = hardenReport(body);
      expect(h.ok).toBe(true);
      if (!h.ok) continue;
      expect(h.html.replace(META, "")).toBe(body);   // nothing else changed
      expect(h.html.split(META).length).toBe(2);
      expect(/<head>\s*<meta http-equiv="Content-Security-Policy"/.test(h.html)).toBe(true);
      expect(h.html.indexOf(META)).toBeLessThan(h.html.search(/<style|<title|<meta charset/));
    }
  });
  const base = (inner: string) => `<!DOCTYPE html><html><head><title>x</title></head><body>${inner}</body></html>`;
  it("a document with anything active in it is refused, whatever the case or the shape", () => {
    const bad = [
      "<script>fetch('/api/backtests')</script>", "<SCRIPT SRC=//evil></SCRIPT>", "<img src=x onerror=alert(1)>", '<p onmouseover="x()">a</p>',
      '<iframe src="/api"></iframe>', "<object data=x></object>", "<embed src=x>", '<a href="javascript:alert(1)">a</a>', '<a href=" JavaScript :x">a</a>',
      "<svg onload=alert(1)></svg>", "<form action=x></form>", '<base href="//evil/">', "<link rel=stylesheet href=//evil>",
      '<meta http-equiv="refresh" content="0;url=//evil">', "<video src=x></video>",
    ];
    for (const b of bad) expect(hardenReport(base(b)).ok, b).toBe(false);
    expect(hardenReport("<!DOCTYPE html><html><body>sem cabeça</body></html>")).toEqual({ ok: false, problem: "sem <head>" });
    // the same words as TEXT (escaped by the server) are fine, and so are inline SVG charts and in-page links
    expect(hardenReport(base('&lt;script&gt;alert(1)&lt;/script&gt; onclick= online=3 <svg viewBox="0 0 1 1"><path d="M0 0"/></svg> <a href="#dados">dados</a>')).ok).toBe(true);
  });
  it("the policy meta is inserted at the first <head>: parsed before anything the document has", () => {
    const h = hardenReport("<!DOCTYPE html><html><head><title>t</title></head><body>ok</body></html>");
    expect(h.ok && h.html.indexOf(META) < h.html.indexOf("<title>")).toBe(true);
  });
  const win = () => ({ closed: false, opener: {} as unknown, location: { href: "" }, close: vi.fn() });
  it("openReport: the window gets a blob made from the hardened copy; the fetched (server) bytes are not modified", async () => {
    const made: Blob[] = [];
    vi.spyOn(URL, "createObjectURL").mockImplementation((b) => { made.push(b as Blob); return "blob:test"; });
    const w = win();
    const file = { blob: new Blob([HTML.backtest], { type: "text/html" }), filename: "r.html" };
    await openReport(w as unknown as Window, file);
    expect(w.location.href).toBe("blob:test");
    expect(w.opener).toBeNull();
    expect(made.length).toBe(1);
    const shown = await made[0].text();
    expect(shown.startsWith("<!DOCTYPE html>")).toBe(true);
    expect(shown).toContain(META);
    expect(made[0].type).toBe("text/html; charset=utf-8");
    expect(await file.blob.text()).toBe(HTML.backtest);   // "Baixar o arquivo" saves exactly what the server sent
  });
  it("openReport refuses an active document: nothing is shown, the window is closed, the reason is plain pt-BR", async () => {
    const spy = vi.spyOn(URL, "createObjectURL");
    const w = win();
    const err = (await openReport(w as unknown as Window, { blob: new Blob([base("<script>x()</script>")]), filename: "r.html" }).catch((e) => e)) as Error;
    expect(err).toBeInstanceOf(ReportRefused);
    expect(err.message).toContain("conteúdo inesperado (elemento <script>)");
    expect(friendly(err, "gerar o relatório").detail).toContain("não foi aberto");
    expect(spy).not.toHaveBeenCalled();
    expect(w.close).toHaveBeenCalled();
    expect(w.location.href).toBe("");
  });
  it("without a window (popup blocked) the hardened copy is saved, never the raw one", async () => {
    const made: Blob[] = [];
    vi.spyOn(URL, "createObjectURL").mockImplementation((b) => { made.push(b as Blob); return "blob:x"; });
    vi.stubGlobal("document", { createElement: () => ({ click: vi.fn(), remove: vi.fn() }), body: { appendChild: vi.fn() } });
    await openReport(null, { blob: new Blob([HTML.study]), filename: "e.html" });
    expect(await made[0].text()).toContain(META);
  });
});

describe("M1: the report works when the browser cannot read the headers a cross-origin API does not expose", () => {
  beforeEach(() => { vi.stubGlobal("DOMParser", FakeDOMParser); });
  it("no X-Report-* / Content-Disposition: no hash, no version, a name from the id, no error", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(() => Promise.resolve(new Response(HTML.backtest, { status: 200, headers: { "Content-Type": "text/html" } }))));
    const f = await fetchReport("backtest", "abcdef0123456789");
    expect(f.sha256).toBeNull();
    expect(f.version).toBeNull();
    expect(f.filename).toBe("relatorio_backtest_abcdef01.html");
    vi.spyOn(URL, "createObjectURL").mockImplementation(() => "blob:y");
    await expect(openReport({ closed: false, location: { href: "" } } as unknown as Window, f)).resolves.toBeUndefined();
  });
});
