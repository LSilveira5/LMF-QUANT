// B4.4 (L7) — per-account browser state on a shared computer. The unsaved builder draft, the compare selection (localStorage) and the active job id /
// hand-off / asset filter (sessionStorage) belong to whoever was using the browser. When an auth provider is configured this module keeps them from
// leaking to the next account:
//  * the account of the token is read from its payload (claim `VITE_AUTH_ACCOUNT_CLAIM`, default `sub`, with `iss`) — read only, the signature is the
//    API's business — and only a one-way marker (SHA-256, 32 hex) is kept, in localStorage `lmf.account`. The token and the raw account id are never stored;
//  * before the app is drawn (main.tsx waits a moment for the token): marker != stored marker -> that state is cleared; no token at all -> cleared too
//    (an unknown account must not see someone's draft), the stored marker stays so the same account coming back is not reloaded;
//  * while the page lives: a token of ANOTHER account -> state cleared, marker stored, page reloaded (drops the in-memory cache of the previous account);
//    a late first token whose marker differs from the stored one -> the same.
// A session that merely expires keeps its state: the same account logging in again finds its draft; another account clears it (marker). With NO provider
// configured nothing here runs and the browser state behaves exactly as before (tested).
import { authConfigured, getAuthToken } from "./auth";

export const MARKER_KEY = "lmf.account";
/** What belongs to the account using the browser (exact names and prefixes); the theme is a browser preference and stays. */
export const ACCOUNT_STATE = {
  local: { exact: ["compare"], prefixes: ["lmf.builder."] },
  session: { exact: ["asset-explorer-filter"], prefixes: ["lmf.activeJob.", "lmf.builder."] },
};

type Store = Pick<Storage, "getItem" | "setItem" | "removeItem" | "key" | "length">;
export interface Stores { local: Store | null; session: Store | null }

export function browserStores(): Stores {
  const get = (f: () => Storage): Store | null => { try { return f(); } catch { return null; } };
  return {
    local: typeof localStorage === "undefined" ? null : get(() => localStorage),
    session: typeof sessionStorage === "undefined" ? null : get(() => sessionStorage),
  };
}

function base64urlJson(part: string): Record<string, unknown> | null {
  try {
    const b64 = part.replace(/-/g, "+").replace(/_/g, "/").padEnd(Math.ceil(part.length / 4) * 4, "=");
    const bin = atob(b64);
    const o = JSON.parse(decodeURIComponent(Array.from(bin, (c: string) => `%${c.charCodeAt(0).toString(16).padStart(2, "0")}`).join("")));
    return o && typeof o === "object" ? (o as Record<string, unknown>) : null;
  } catch { return null; }
}

/** The account of a token as "iss|claim" (unverified, only to tell accounts apart); null when the payload has none. */
export function accountOf(token: string, claim = "sub"): string | null {
  const p = base64urlJson(token.split(".")[1] ?? "");
  const v = p?.[claim];
  if (typeof v !== "string" || !v) return null;
  return `${typeof p?.iss === "string" ? p.iss : ""}|${v}`;
}

/** A one-way marker of the account (SHA-256, 32 hex chars); null when the token has no account. */
export async function markerOf(token: string, claim = "sub"): Promise<string | null> {
  const acct = accountOf(token, claim);
  if (!acct) return null;
  const data = new TextEncoder().encode(`lmf-account-marker|${acct}`);
  const subtle = (globalThis as { crypto?: Crypto }).crypto?.subtle;
  if (subtle) return Array.from(new Uint8Array(await subtle.digest("SHA-256", data)), (b) => b.toString(16).padStart(2, "0")).join("").slice(0, 32);
  // no WebCrypto (insecure context): a plain 128-bit mix, still not reversible to the id
  let h1 = 0xdeadbeef, h2 = 0x41c6ce57, h3 = 0x9e3779b9, h4 = 0x85ebca6b;
  for (const c of data) { h1 = Math.imul(h1 ^ c, 2654435761); h2 = Math.imul(h2 ^ c, 1597334677); h3 = Math.imul(h3 ^ c, 2246822507); h4 = Math.imul(h4 ^ c, 3266489909); }
  return [h1, h2, h3, h4].map((x) => (x >>> 0).toString(16).padStart(8, "0")).join("");
}

function clearStore(s: Store | null, spec: { exact: string[]; prefixes: string[] }): void {
  if (!s) return;
  const keys: string[] = [];
  try { for (let i = 0; i < s.length; i++) { const k = s.key(i); if (k && (spec.exact.includes(k) || spec.prefixes.some((p) => k.startsWith(p)))) keys.push(k); } } catch { return; }
  for (const k of keys) { try { s.removeItem(k); } catch { /* ignore */ } }
}

/** Removes everything that belongs to the account that used this browser. */
export function clearAccountState(st: Stores = browserStores()): void {
  clearStore(st.local, ACCOUNT_STATE.local);
  clearStore(st.session, ACCOUNT_STATE.session);
}

export type Reconcile = "same" | "cleared";

/** Compares the marker with the stored one: different -> the state is cleared and the marker stored. `null` (no token) clears the state and
 * leaves the stored marker. */
export function reconcileAccount(marker: string | null, st: Stores = browserStores()): Reconcile {
  let stored: string | null = null;
  try { stored = st.local?.getItem(MARKER_KEY) ?? null; } catch { stored = null; }
  if (marker === null) { clearAccountState(st); return "cleared"; }
  if (stored === marker) return "same";
  clearAccountState(st);
  try { st.local?.setItem(MARKER_KEY, marker); } catch { /* storage unavailable: nothing to protect either */ }
  return "cleared";
}

// ---- the runtime ---------------------------------------------------------------------------------------------------------------

let appRendered = false;
let lastToken: string | null = null;
let pending: Promise<void> = Promise.resolve();
let known: string | null = null;   // the marker of the account using this page
let reload: () => void = () => { if (typeof window !== "undefined") window.location.reload(); };

/** Tests: forget the page's own state and replace the reload. */
export function resetAccountScope(onReload?: () => void): void {
  appRendered = false; lastToken = null; known = null; pending = Promise.resolve();
  reload = onReload ?? (() => { if (typeof window !== "undefined") window.location.reload(); });
}

export const markAppRendered = (): void => { appRendered = true; };

/** Called with every token the API client is about to send (cheap when it did not change). */
export function trackAccount(token: string, claim = claimName(), st: Stores = browserStores()): Promise<void> {
  if (token === lastToken) return pending;   // the same token: whoever came first is already (or was) reconciling
  lastToken = token;
  pending = reconcileToken(token, claim, st);
  return pending;
}

async function reconcileToken(token: string, claim: string, st: Stores): Promise<void> {
  const marker = await markerOf(token, claim);
  if (!marker) return;   // a token with no account claim: the API will refuse it; nothing to compare
  const switched = known !== null && known !== marker;
  const first = known === null;
  known = marker;
  if (!switched && !first) return;
  const r = reconcileAccount(marker, st);
  if (r === "cleared" && appRendered) reload();   // the page already showed (or holds in memory) another account's state
}

function claimName(): string {
  const c = import.meta.env.VITE_AUTH_ACCOUNT_CLAIM;
  return typeof c === "string" && c.trim() ? c.trim() : "sub";
}

/** Before the first paint: with a provider configured, wait (a moment) for the token, then reconcile. No provider: nothing happens. */
export async function settleAccountState(timeoutMs = 1500, st: Stores = browserStores()): Promise<void> {
  if (!authConfigured()) return;
  const token = await Promise.race([getAuthToken(), new Promise<null>((r) => setTimeout(() => r(null), timeoutMs))]).catch(() => null);
  if (!token) { reconcileAccount(null, st); return; }
  await trackAccount(token, claimName(), st);
}
