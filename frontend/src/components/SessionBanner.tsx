import { useEffect, useRef, useSyncExternalStore } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { isSessionExpired, retryAuth, subscribeAuth } from "../lib/auth";

/** The "sessão expirada" state (U6): shown only after the API answered 401 (LMF_AUTH_MODE=jwt). Nothing was lost on the screen; once the
 * site hands over a new token the screen loads again by itself. With no auth provider configured this never renders. */
export function SessionBanner() {
  const expired = useSyncExternalStore(subscribeAuth, isSessionExpired, () => false);
  const qc = useQueryClient();
  const was = useRef(false);
  useEffect(() => {
    // expired -> ok (a new token arrived, or "Já entrei de novo"): everything that failed is asked again
    if (was.current && !expired) void qc.invalidateQueries();
    was.current = expired;
  }, [expired, qc]);
  if (!expired) return null;
  return <ExpiredNotice onRetry={() => retryAuth()} />;
}

/** The notice itself (pure): plain words, nothing lost, one way back. */
export function ExpiredNotice({ onRetry }: { onRetry: () => void }) {
  return (
    <div role="alert" className="panel p-4 mb-4 text-sm space-y-1" style={{ background: "var(--warn-bg)", borderColor: "var(--bad)" }}>
      <div className="font-semibold" style={{ color: "var(--bad)" }}>Sessão expirada</div>
      <div className="text-xs" style={{ color: "var(--text-secondary)" }}>
        Sua sessão terminou, então a plataforma não consegue mais buscar seus dados. Entre de novo no site e volte a esta tela: o que você estava
        fazendo não foi perdido.
      </div>
      <button type="button" className="btn text-xs mt-1" onClick={onRetry}>Já entrei de novo</button>
    </div>
  );
}
