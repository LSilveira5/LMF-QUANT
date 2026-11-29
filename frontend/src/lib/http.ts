/** Single HTTP layer for every API module: JSON in/out and structured errors. */
import { authConfigured, getAuthToken, isRejectedToken, noteUnauthorized } from "./auth";
import { trackAccount } from "./accountScope";

export const DEFAULT_API_BASE = "/api";

/** The API base from `VITE_API_BASE` (B4.4 hosting): a path on this origin ("/api", the default: the dev proxy / nginx rewrite) or an absolute
 * http(s) URL of a cross-origin API (the site's CORS_ORIGINS must list this frontend). Trailing slashes are dropped; anything else is
 * refused (the default is used, with a console warning) rather than building URLs from a malformed base. */
export function normalizeApiBase(raw: unknown): string {
  if (raw == null || (typeof raw === "string" && raw.trim() === "")) return DEFAULT_API_BASE;
  const v = typeof raw === "string" ? raw.trim().replace(/\/+$/, "") : "";
  if (/^\/(?!\/)[^\s?#]*$/.test(v) || /^https?:\/\/[^\s/?#]+(\/[^\s?#]*)?$/.test(v)) return v;
  try { console.warn(`[api] VITE_API_BASE inválido (${String(raw)}): usando ${DEFAULT_API_BASE}`); } catch { /* no console */ }
  return DEFAULT_API_BASE;
}

/** Every API URL is built from this (fetch, exports, reports, blobs): see `apiUrl`. */
export const BASE = normalizeApiBase(import.meta.env.VITE_API_BASE);
export const apiUrl = (path: string): string => BASE + path;

export type ErrorKind =
  | "network" | "offline" | "client_timeout" | "gateway" | "unavailable" | "timeout"
  | "busy" | "validation" | "data_unavailable" | "not_found" | "provider" | "conflict" | "internal" | "unknown"
  | "unauthorized" | "forbidden" | "too_large";

/** `type` markers for failures that never reached an HTTP answer (status 0). */
export const OFFLINE_TYPE = "Offline";
export const CLIENT_TIMEOUT_TYPE = "ClientTimeout";

export class ApiRequestError extends Error {
  suggestion?: string | null;
  status: number;
  type: string | null;
  kind: ErrorKind;
  /** Full JSON error body: extra structured fields (e.g. `data_quality_errors`); {} when absent. */
  body: Record<string, unknown>;
  constructor(message: string, suggestion?: string | null, status = 0, type: string | null = null, body: Record<string, unknown> = {}) {
    super(message);
    this.body = body;
    this.suggestion = suggestion;
    this.status = status;
    this.type = type;
    this.kind = errorKind(status, type);
  }
}

export function errorKind(status: number, type: string | null): ErrorKind {
  if (status === 0) return type === OFFLINE_TYPE ? "offline" : type === CLIENT_TIMEOUT_TYPE ? "client_timeout" : "network";
  if (type === "DataUnavailableError") return "data_unavailable";
  if (type === "ProviderError") return "provider";
  // proxy/gateway answers: 502 = the API did not answer properly; 503 = temporarily unavailable;
  // 504 = timeout, the operation MAY still be running on the server.
  if (status === 502) return "gateway";
  if (status === 503) return "unavailable";
  if (status === 504) return "timeout";
  if (status === 429) return "busy";
  // B4.4 (LMF_AUTH_MODE=jwt): 401 = missing / expired / invalid token; 403 = admin-only action; 413 = body above the account cap
  if (status === 401) return "unauthorized";
  if (status === 403) return "forbidden";
  if (status === 413) return "too_large";
  if (status === 404) return "not_found";
  if (status === 409) return "conflict";
  if (status === 400 || status === 422) return "validation";
  if (status >= 500) return "internal";
  return "unknown";
}

/** Readable text for FastAPI/pydantic validation errors and platform errors. */
export function describe(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => `${(d.loc ?? []).slice(1).join(".") || "body"}: ${d.msg}`)
      .join("; ");
  }
  return detail == null ? "" : JSON.stringify(detail);
}

/** Default client timeout for reads (GET). Writes have none unless asked: a POST that may have started work must not be
 * abandoned silently (and is never retried automatically). */
export const GET_TIMEOUT_MS = 30_000;

export interface RequestOptions { timeoutMs?: number }

function logTechnical(method: string, path: string, detail: unknown): void {
  // technical detail stays in the console only; the UI shows friendly text (lib/errors.ts)
  try { console.warn(`[api] ${method} ${BASE}${path} falhou`, detail); } catch { /* no console */ }
}

/** Headers of `init` plus the bearer token (kept as the caller built them otherwise: FormData keeps its own content type). */
function withBearer(init: RequestInit | undefined, token: string): RequestInit {
  const headers = new Headers(init?.headers);
  headers.set("Authorization", `Bearer ${token}`);
  return { ...init, headers };
}

/** One fetch through the single API layer: bearer token (when a provider is configured), client timeout, structured errors. Resolves
 * with an OK response (the body is not read). A 401 marks the token as refused and is never retried with the same token. */
async function fetchChecked(path: string, init?: RequestInit, opts?: RequestOptions): Promise<Response> {
  const method = (init?.method ?? "GET").toUpperCase();
  const token = authConfigured() ? await getAuthToken() : null;
  if (token && path !== "/health" && isRejectedToken(token)) {
    noteUnauthorized(token);
    throw new ApiRequestError("Sessão expirada.", null, 401, "Unauthorized", { error: "Unauthorized", detail: "Sessão expirada." });
  }
  if (token) void trackAccount(token).catch(() => {});   // L7: another account's browser state is cleared when the account changes
  const sent = token ? withBearer(init, token) : init;
  const timeoutMs = opts?.timeoutMs ?? (method === "GET" ? GET_TIMEOUT_MS : 0);
  const ctrl = timeoutMs > 0 && !sent?.signal ? new AbortController() : null;
  const timer = ctrl ? setTimeout(() => ctrl.abort(), timeoutMs) : null;
  let res: Response;
  try {
    res = await fetch(apiUrl(path), ctrl ? { ...sent, signal: ctrl.signal } : sent);
  } catch (err) {
    logTechnical(method, path, err);
    if (ctrl?.signal.aborted) throw new ApiRequestError("A API demorou demais para responder.", null, 0, CLIENT_TIMEOUT_TYPE);
    const offline = typeof navigator !== "undefined" && navigator.onLine === false;
    throw new ApiRequestError("A API não respondeu.", null, 0, offline ? OFFLINE_TYPE : null);
  } finally {
    if (timer) clearTimeout(timer);
  }
  if (!res.ok) {
    let body: { error?: string; detail?: unknown; suggestion?: string | null; [k: string]: unknown } = {};
    try { body = await res.json(); } catch { /* non-JSON error body (e.g. proxy HTML page) */ }
    if (res.status >= 500) logTechnical(method, path, { status: res.status, body });
    if (res.status === 401 && path !== "/health") noteUnauthorized(token);
    throw new ApiRequestError(describe(body.detail ?? res.statusText), body.suggestion, res.status, body.error ?? null, body);
  }
  return res;
}

export async function request<T>(path: string, init?: RequestInit, opts?: RequestOptions): Promise<T> {
  const res = await fetchChecked(path, init, opts);
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

/** A binary / text answer (report, export) through the same layer, so the bearer token travels with it: a plain link cannot carry it. */
export async function requestBlob(path: string, init?: RequestInit, opts?: RequestOptions): Promise<{ blob: Blob; headers: Headers }> {
  const res = await fetchChecked(path, init, opts);
  return { blob: await res.blob(), headers: res.headers };
}

export const send = <T,>(method: string, path: string, body?: unknown, opts?: RequestOptions & { headers?: Record<string, string> }) =>
  request<T>(path, {
    method, headers: { "Content-Type": "application/json", ...(opts?.headers ?? {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  }, opts);

/** React Query retry policy (queries = idempotent GETs only; mutations/POSTs are never retried automatically):
 * at most 2 retries, only for network / gateway / server errors, none for 4xx. */
export function shouldRetry(failures: number, error: unknown): boolean {
  if (error instanceof ApiRequestError && error.status >= 400 && error.status < 500) return false;
  return failures < 2;
}

/** Exponential backoff for retries: ~1s, ~2s (capped at 8s), plus a little jitter. */
export function retryDelay(attempt: number, jitter: () => number = Math.random): number {
  return Math.min(1000 * 2 ** attempt, 8000) + Math.floor(jitter() * 250);
}
