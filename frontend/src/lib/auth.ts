// B4.4 (U6) — the bearer token of the hosting site (LMF_AUTH_MODE=jwt), taken from a configurable provider and kept in memory only.
// With NO provider configured nothing here does anything: no header, no
// listener, no state change, the app behaves exactly as with LMF_AUTH_MODE=off.
//
// Where the token comes from (first one that answers wins):
//  1. `window.lmfAuth.getToken()` — a hook the host page installs (may return a Promise; asked again before EVERY request, so the
//     site can rotate the token as it likes);
//  2. a `postMessage` from the embedding site (`{ type: "lmf-auth-token", token }`), accepted only from `window.parent` and only from
//     an origin listed in `VITE_AUTH_PARENT_ORIGINS` (comma separated). The app tells the parent it is ready
//     (`{ type: "lmf-auth-ready" }`) and when a token was refused (`{ type: "lmf-auth-expired" }`) so the site can answer with a new one;
//  3. `VITE_AUTH_TOKEN` — local development only (a build-time value: never set it for a deployed build).
// The token is never written to localStorage / sessionStorage / cookies / URLs.

export const AUTH_TOKEN_MESSAGE = "lmf-auth-token";
export const AUTH_READY_MESSAGE = "lmf-auth-ready";
export const AUTH_EXPIRED_MESSAGE = "lmf-auth-expired";

export interface AuthHook { getToken: () => string | null | undefined | Promise<string | null | undefined> }

declare global {
  interface Window { lmfAuth?: AuthHook }
}

export interface AuthConfig { token?: string | null; parentOrigins?: string[] }

let override: AuthConfig | null = null;
let memoryToken: string | null = null;
let rejectedToken: string | null = null;
let expired = false;
let listening = false;
const listeners = new Set<() => void>();

function envConfig(): AuthConfig {
  if (override) return override;
  const origins = String(import.meta.env.VITE_AUTH_PARENT_ORIGINS ?? "").split(",").map((s: string) => s.trim()).filter(Boolean);
  const token = import.meta.env.VITE_AUTH_TOKEN;
  return { token: typeof token === "string" && token.trim() ? token.trim() : null, parentOrigins: origins };
}

/** Replaces the build-time configuration (tests; or a host that configures the app in code). */
export function configureAuth(c: AuthConfig | null): void { override = c; }

/** Back to the initial state (tests). */
export function resetAuth(): void {
  override = null; memoryToken = null; rejectedToken = null; expired = false; listeners.clear();
  if (listening && typeof window !== "undefined") window.removeEventListener("message", onMessage);
  listening = false;
}

const clean = (t: unknown): string | null => (typeof t === "string" && t.trim() ? t.trim() : null);
const notify = () => listeners.forEach((l) => l());

/** True when some provider may give a token: the hook exists, a token was received, a token is configured, or a parent site may send one. */
export function authConfigured(): boolean {
  const c = envConfig();
  return !!((typeof window !== "undefined" && window.lmfAuth) || memoryToken || clean(c.token) || (c.parentOrigins ?? []).length > 0);
}

function onMessage(ev: MessageEvent): void {
  const origins = envConfig().parentOrigins ?? [];
  if (!origins.includes(ev.origin) || typeof window === "undefined" || ev.source !== window.parent) return;
  const d = ev.data as { type?: unknown; token?: unknown } | null;
  if (!d || d.type !== AUTH_TOKEN_MESSAGE) return;
  setAuthToken(clean(d.token));
}

function postToParent(type: string): void {
  if (typeof window === "undefined" || window.parent === window) return;
  for (const o of envConfig().parentOrigins ?? []) {
    try { window.parent.postMessage({ type }, o); } catch { /* the parent is gone or the origin is not valid */ }
  }
}

function ensureListener(): void {
  if (listening || typeof window === "undefined" || !(envConfig().parentOrigins ?? []).length) return;
  listening = true;
  window.addEventListener("message", onMessage);
  postToParent(AUTH_READY_MESSAGE);
}

/** A token handed over by the site (postMessage). A token that differs from the refused one clears the "sessão expirada" state. */
export function setAuthToken(token: string | null): void {
  memoryToken = token;
  if (token && token !== rejectedToken && expired) expired = false;
  notify();
}

/** The token to send now (null = send no Authorization header). Never throws: a failing hook counts as "no token". */
export async function getAuthToken(): Promise<string | null> {
  ensureListener();
  if (typeof window !== "undefined" && window.lmfAuth && typeof window.lmfAuth.getToken === "function") {
    try {
      const t = clean(await window.lmfAuth.getToken());
      if (t) return t;
    } catch { /* hook failed: fall through to the other sources */ }
  }
  return memoryToken ?? clean(envConfig().token);
}

/** The API answered 401 to `token`: that token is not tried again; the screen shows "sessão expirada" until a different one arrives. */
export function noteUnauthorized(token: string | null): void {
  if (expired && rejectedToken === token) return;   // already announced: parallel requests do not repeat it
  rejectedToken = token;
  expired = true;
  notify();
  postToParent(AUTH_EXPIRED_MESSAGE);
}

/** Was this exact token refused already? (then no request is sent with it.) */
export const isRejectedToken = (token: string | null): boolean => !!token && token === rejectedToken;

export const isSessionExpired = (): boolean => expired;

/** "Já entrei de novo": forget the expired flag and ask the site for a fresh token. The next request decides. */
export function retryAuth(): void {
  expired = false;
  notify();
  postToParent(AUTH_READY_MESSAGE);
}

export function subscribeAuth(fn: () => void): () => void {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}
