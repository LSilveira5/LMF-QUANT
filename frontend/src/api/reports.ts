// B4.4 (U2) — relatório HTML autocontido (GET /backtests/{id}/report, GET /research/{id}/report) e as exportações do backtest. Os dois
// vão pela camada única de HTTP (lib/http.ts): num servidor com LMF_AUTH_MODE=jwt um link comum não leva o cabeçalho Authorization,
// então a resposta é lida como blob e aberta / salva a partir dele (funciona nos dois modos).
import { requestBlob } from "../lib/http";

export type ReportKind = "backtest" | "study";

export interface DownloadedFile { blob: Blob; filename: string; sha256: string | null; version: string | null }

/** `filename="..."` do Content-Disposition; null quando ausente. */
export function filenameOf(disposition: string | null | undefined): string | null {
  const m = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(disposition ?? "");
  if (!m) return null;
  try { return decodeURIComponent(m[1]).replace(/[\\/]/g, "_"); } catch { return m[1].replace(/[\\/]/g, "_"); }
}

export const reportPath = (kind: ReportKind, id: string, stamp = false): string =>
  `/${kind === "backtest" ? "backtests" : "research"}/${encodeURIComponent(id)}/report${stamp ? "?stamp=true" : ""}`;

/** Gera o relatório no servidor (a partir do que está gravado) e devolve o arquivo. `stamp`: acrescenta a data/hora de geração, fora do corpo hasheado. */
export async function fetchReport(kind: ReportKind, id: string, stamp = false): Promise<DownloadedFile> {
  const { blob, headers } = await requestBlob(reportPath(kind, id, stamp), undefined, { timeoutMs: 120_000 });
  return {
    blob: blob.type ? blob : new Blob([blob], { type: "text/html; charset=utf-8" }),
    filename: filenameOf(headers.get("Content-Disposition")) ?? `relatorio_${kind === "backtest" ? "backtest" : "estudo"}_${id.slice(0, 8)}.html`,
    sha256: headers.get("X-Report-Sha256"), version: headers.get("X-Report-Version"),
  };
}

export type ExportFormat = "json" | "csv" | "xlsx";

/** GET /backtests/{id}/export — o mesmo arquivo do link antigo, agora com o token da sessão quando há um. */
export async function fetchExport(id: string, format: ExportFormat): Promise<DownloadedFile> {
  const { blob, headers } = await requestBlob(`/backtests/${encodeURIComponent(id)}/export?format=${format}`, undefined, { timeoutMs: 120_000 });
  return { blob, filename: filenameOf(headers.get("Content-Disposition")) ?? `backtest_${id.slice(0, 8)}.${format}`, sha256: null, version: null };
}
