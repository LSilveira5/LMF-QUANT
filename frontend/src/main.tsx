import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import App from "./App";
import { retryDelay, shouldRetry } from "./lib/http";
import { markAppRendered, settleAccountState } from "./lib/accountScope";
import "./index.css";

try {
  const saved = localStorage.getItem("theme");
  if (saved) document.documentElement.dataset.theme = saved;
} catch { /* storage unavailable: follow the OS theme */ }

// Retrying only makes sense for transient failures (network, 5xx); a 4xx answer will not change.
const queryClient = new QueryClient({
  defaultOptions: { queries: { refetchOnWindowFocus: false, staleTime: 60_000, retry: shouldRetry, retryDelay: (n) => retryDelay(n) } },
});

// With an auth provider configured, the state of another account in this browser is cleared before anything reads it (lib/accountScope.ts);
// without one this resolves at once and nothing changes.
void settleAccountState().catch(() => {}).then(() => {
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <QueryClientProvider client={queryClient}>
        <App />
      </QueryClientProvider>
    </StrictMode>,
  );
  markAppRendered();
});
