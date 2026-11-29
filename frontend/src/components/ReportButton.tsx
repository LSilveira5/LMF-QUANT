import { useState } from "react";
import { fetchExport, fetchReport, type DownloadedFile, type ExportFormat, type ReportKind } from "../api/reports";
import { ErrorState } from "./State";
import { ReportRefused, openReport, saveFile } from "../lib/download";

/** "Gerar relatório" (U2): the server renders a self-contained HTML page from what is stored; it opens in a new tab (fetched with the
 * session token, then opened as a blob URL, so it works with and without login). */
export function ReportButton({ kind, id }: { kind: ReportKind; id: string }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [done, setDone] = useState<DownloadedFile | null>(null);
  const [refused, setRefused] = useState<DownloadedFile | null>(null);   // not shown (see lib/reportSafety.ts); the server's file can still be saved
  const run = async () => {
    setBusy(true); setError(null); setRefused(null);
    // opened now, inside the click, so the popup blocker lets it through; filled when the report arrives
    const win = typeof window !== "undefined" ? window.open("", "_blank") : null;
    let f: DownloadedFile | null = null;
    try {
      f = await fetchReport(kind, id);
      await openReport(win, f);
      setDone(f);
    } catch (e) {
      if (e instanceof ReportRefused && f) setRefused(f);
      win?.close();
      setError(e);
    } finally { setBusy(false); }
  };
  return (
    <div className="space-y-1">
      <button type="button" className="btn" disabled={busy} onClick={run}
        title="Relatório HTML autocontido, montado só com o que está gravado. Para PDF, abra e use Imprimir → Salvar como PDF.">
        {busy ? "Gerando…" : "Gerar relatório"}
      </button>
      {done && !busy && (
        <div className="text-xs" role="status" style={{ color: "var(--text-muted)" }}>
          Relatório aberto em outra aba.{" "}
          <button type="button" className="underline" onClick={() => saveFile(done)}>Baixar o arquivo</button>
          {done.sha256 && <span className="mono" title="SHA-256 do corpo do relatório (o mesmo run gera sempre o mesmo corpo)"> · {done.sha256.slice(0, 12)}</span>}
        </div>
      )}
      {error != null && <ErrorState error={error} action="gerar o relatório" compact />}
      {refused && !busy && (
        <div className="text-xs" style={{ color: "var(--text-muted)" }}>
          O arquivo do servidor, sem alteração, pode ser baixado: <button type="button" className="underline" onClick={() => saveFile(refused)}>Baixar o arquivo</button>
        </div>
      )}
    </div>
  );
}

/** The three exports of a backtest, fetched through the same layer as everything else (a plain link has no token). */
export function ExportButtons({ id }: { id: string }) {
  const [busy, setBusy] = useState<ExportFormat | null>(null);
  const [error, setError] = useState<unknown>(null);
  const run = async (f: ExportFormat) => {
    setBusy(f); setError(null);
    try { saveFile(await fetchExport(id, f)); } catch (e) { setError(e); } finally { setBusy(null); }
  };
  return (
    <div className="space-y-1">
      <div className="flex gap-2">
        {(["xlsx", "csv", "json"] as const).map((f) => (
          <button key={f} type="button" className="btn" disabled={busy !== null} onClick={() => run(f)}>⭳ {f.toUpperCase()}</button>
        ))}
      </div>
      {error != null && <ErrorState error={error} action="baixar a exportação" compact />}
    </div>
  );
}
