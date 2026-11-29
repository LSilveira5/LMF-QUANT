// Opening / saving a file that was fetched with the session token (blob), see api/reports.ts. Browser only (no DOM = no-op).
import type { DownloadedFile } from "../api/reports";
import { hardenReport } from "./reportSafety";

/** Blob URLs are released after a while: long enough to read a report, short enough not to pile up. */
const REVOKE_AFTER_MS = 10 * 60_000;

/** Saves the file through a temporary link. */
export function saveFile(f: Pick<DownloadedFile, "blob" | "filename">): void {
  if (typeof document === "undefined") return;
  const url = URL.createObjectURL(f.blob);
  const a = document.createElement("a");
  a.href = url; a.download = f.filename; a.rel = "noopener";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

/** Shows the file in a window opened BEFORE the request (so the popup blocker sees the click); without a window it is saved instead. */
export function showFile(win: Window | null, f: Pick<DownloadedFile, "blob" | "filename">): void {
  if (!win || win.closed) { saveFile(f); return; }
  const url = URL.createObjectURL(f.blob);
  try { win.opener = null; } catch { /* cross-origin window: nothing to cut */ }
  win.location.href = url;
  setTimeout(() => URL.revokeObjectURL(url), REVOKE_AFTER_MS);
}

/** The report is not shown when the browser's parser sees anything outside the allow-list, or when it cannot be checked (lib/reportSafety.ts: fails closed). */
export class ReportRefused extends Error {
  constructor(problem: string) { super(`O relatório não foi aberto: veio com conteúdo inesperado (${problem}) ou não pôde ser verificado. Nada foi alterado; o arquivo do servidor pode ser baixado.`); }
}

/** Shows a report: the policy-hardened copy in the window (refused when it has active content, window closed then); saving keeps the server's bytes. */
export async function openReport(win: Window | null, f: Pick<DownloadedFile, "blob" | "filename">): Promise<void> {
  const h = hardenReport(await f.blob.text());
  if (!h.ok) { try { win?.close(); } catch { /* already gone */ } throw new ReportRefused(h.problem); }
  showFile(win, { blob: new Blob([h.html], { type: "text/html; charset=utf-8" }), filename: f.filename });
}
