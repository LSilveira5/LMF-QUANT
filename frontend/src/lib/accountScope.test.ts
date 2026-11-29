// B4.4 (L7): the browser state of one account (builder draft, compare selection, job id...) is not left for the next account that uses the browser.
// With no auth provider nothing of this runs. Only a one-way marker is stored: never the token, never the raw account id.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  MARKER_KEY, accountOf, clearAccountState, markAppRendered, markerOf, reconcileAccount, resetAccountScope, settleAccountState, trackAccount, type Stores,
} from "./accountScope";
import { configureAuth, resetAuth } from "./auth";
import { request } from "./http";

class FakeStore {
  m = new Map<string, string>();
  getItem = vi.fn((k: string) => this.m.get(k) ?? null);
  setItem = vi.fn((k: string, v: string) => { this.m.set(k, v); });
  removeItem = vi.fn((k: string) => { this.m.delete(k); });
  key(i: number) { return [...this.m.keys()][i] ?? null; }
  get length() { return this.m.size; }
}
const b64u = (o: unknown) => btoa(JSON.stringify(o)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const jwt = (sub: string | null, extra: Record<string, unknown> = {}) => `${b64u({ alg: "RS256" })}.${b64u({ iss: "https://site.example", ...(sub ? { sub } : {}), ...extra })}.sig-${sub}`;

let local: FakeStore, session: FakeStore, st: Stores, reloaded: ReturnType<typeof vi.fn>;
const fill = () => {
  local.m.set("theme", "dark");
  local.m.set("compare", '["a","b"]');
  local.m.set("lmf.builder.draft:new", '{"tree":1}');
  local.m.set("other-app", "x");
  session.m.set("lmf.activeJob.backtest", "job-1");
  session.m.set("lmf.builder.handoff", "{}");
  session.m.set("asset-explorer-filter", "{}");
  session.m.set("unrelated", "y");
};
const left = (s: FakeStore) => [...s.m.keys()].sort();

beforeEach(() => {
  local = new FakeStore(); session = new FakeStore(); st = { local, session };
  reloaded = vi.fn();
  resetAccountScope(reloaded as unknown as () => void);
  resetAuth(); configureAuth({ token: null, parentOrigins: [] });
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); resetAuth(); resetAccountScope(); });

describe("the account marker", () => {
  it("accountOf reads the claim (default sub, with the issuer); no claim, no payload, a broken token = null", () => {
    expect(accountOf(jwt("u1"))).toBe("https://site.example|u1");
    expect(accountOf(jwt("u1", { uid: "z9" }), "uid")).toBe("https://site.example|z9");
    expect(accountOf(jwt(null))).toBeNull();
    expect(accountOf("not-a-jwt")).toBeNull();
    expect(accountOf("a.%%%.c")).toBeNull();
    expect(accountOf(jwt("u1", { sub: 5 }))).toBeNull();
  });
  it("markerOf is one-way (32 hex), stable per account, different per account, and carries neither the id nor the token", async () => {
    const a1 = await markerOf(jwt("user_2f8a-secret-id")), a2 = await markerOf(jwt("user_2f8a-secret-id", { exp: 999 })), b = await markerOf(jwt("u2"));
    expect(a1).toMatch(/^[0-9a-f]{32}$/);
    expect(a1).toBe(a2);   // a refreshed token of the same account is the same account
    expect(a1).not.toBe(b);
    expect(a1).not.toContain("user_2f8a");
    expect(await markerOf("nope")).toBeNull();
  });
  it("without WebCrypto the fallback is still stable, 32 hex and different per account", async () => {
    vi.stubGlobal("crypto", {});
    const a = await markerOf(jwt("u1")), b = await markerOf(jwt("u2"));
    expect(a).toMatch(/^[0-9a-f]{32}$/);
    expect(a).toBe(await markerOf(jwt("u1")));
    expect(a).not.toBe(b);
  });
});

describe("clearing and reconciling", () => {
  it("clears the draft, the selection, the job id, the hand-off and the filter; keeps the theme and what is not ours", () => {
    fill();
    clearAccountState(st);
    expect(left(local)).toEqual(["other-app", "theme"]);
    expect(left(session)).toEqual(["unrelated"]);
  });
  it("a first marker clears (state of an unknown owner) and is stored; the same marker keeps; another clears again", () => {
    fill();
    expect(reconcileAccount("m1", st)).toBe("cleared");
    expect(local.m.get(MARKER_KEY)).toBe("m1");
    local.m.set("compare", '["x"]');
    expect(reconcileAccount("m1", st)).toBe("same");
    expect(local.m.get("compare")).toBe('["x"]');
    expect(reconcileAccount("m2", st)).toBe("cleared");
    expect(local.m.has("compare")).toBe(false);
    expect(local.m.get(MARKER_KEY)).toBe("m2");
  });
  it("no token: the state is cleared and the stored marker stays (the same account coming back is not treated as new)", () => {
    local.m.set(MARKER_KEY, "m1"); fill();
    expect(reconcileAccount(null, st)).toBe("cleared");
    expect(local.m.has("compare")).toBe(false);
    expect(local.m.get(MARKER_KEY)).toBe("m1");
  });
  it("unavailable storage never throws", () => {
    expect(() => clearAccountState({ local: null, session: null })).not.toThrow();
    expect(reconcileAccount("m", { local: null, session: null })).toBe("cleared");
  });
});

describe("while the page lives", () => {
  it("before the first paint: no reload, even when the state is cleared", async () => {
    fill(); local.m.set(MARKER_KEY, "someone-else");
    await trackAccount(jwt("u1"), "sub", st);
    expect(reloaded).not.toHaveBeenCalled();
    expect(local.m.has("compare")).toBe(false);
  });
  it("after the first paint: another account -> state cleared, new marker stored, page reloaded once; the same account again changes nothing", async () => {
    const tokA = jwt("a"), tokB = jwt("b");
    await trackAccount(tokA, "sub", st);
    markAppRendered();
    fill();
    await trackAccount(jwt("a", { exp: 2 }), "sub", st);   // a refreshed token of the same account
    expect(reloaded).not.toHaveBeenCalled();
    expect(local.m.has("compare")).toBe(true);
    await trackAccount(tokB, "sub", st);
    await trackAccount(tokB, "sub", st);
    expect(reloaded).toHaveBeenCalledTimes(1);
    expect(local.m.has("compare")).toBe(false);
    expect(session.m.has("lmf.activeJob.backtest")).toBe(false);
    expect(local.m.get(MARKER_KEY)).toBe(await markerOf(tokB));
  });
  it("a late first token of the account that owns the stored state keeps it; of another account clears it and reloads", async () => {
    local.m.set(MARKER_KEY, (await markerOf(jwt("a")))!);
    markAppRendered(); fill();
    await trackAccount(jwt("a"), "sub", st);
    expect(reloaded).not.toHaveBeenCalled();
    expect(local.m.has("compare")).toBe(true);
    resetAccountScope(reloaded as unknown as () => void); markAppRendered();
    await trackAccount(jwt("b"), "sub", st);
    expect(reloaded).toHaveBeenCalledTimes(1);
    expect(local.m.has("compare")).toBe(false);
  });
  it("a token without an account claim touches nothing", async () => {
    markAppRendered(); fill();
    await trackAccount(jwt(null), "sub", st);
    expect(left(local)).toContain("compare");
    expect(reloaded).not.toHaveBeenCalled();
  });
  it("neither the token nor the raw account id is stored anywhere", async () => {
    const tok = jwt("user_2f8a-raw-id");
    await trackAccount(tok, "sub", st);
    fill();
    reconcileAccount(await markerOf(tok), st);
    for (const s of [local, session]) for (const v of [...s.m.values(), ...s.m.keys()]) {
      expect(v).not.toContain(tok);
      expect(v).not.toContain("user_2f8a");
      expect(v).not.toContain("sig-");
    }
  });
});

describe("before the first paint (main.tsx)", () => {
  it("no provider: nothing is read or written, the state stays as it is", async () => {
    fill();
    await settleAccountState(10, st);
    expect(left(local)).toContain("compare");
    expect(local.getItem).not.toHaveBeenCalled();
    expect(local.setItem).not.toHaveBeenCalled();
    expect(local.removeItem).not.toHaveBeenCalled();
    expect(session.removeItem).not.toHaveBeenCalled();
  });
  it("provider with a token of another account: state cleared before anything reads it", async () => {
    configureAuth({ token: jwt("b"), parentOrigins: [] });
    local.m.set(MARKER_KEY, "marker-of-a"); fill();
    await settleAccountState(50, st);
    expect(local.m.has("compare")).toBe(false);
    expect(local.m.get("lmf.account")).toBe(await markerOf(jwt("b")));
    expect(reloaded).not.toHaveBeenCalled();
  });
  it("provider with the token of the account that owns the state: kept", async () => {
    configureAuth({ token: jwt("a"), parentOrigins: [] });
    local.m.set(MARKER_KEY, (await markerOf(jwt("a")))!); fill();
    await settleAccountState(50, st);
    expect(local.m.get("compare")).toBe('["a","b"]');
  });
  it("provider but no token in time: the state is cleared, the stored marker stays", async () => {
    vi.stubGlobal("window", { addEventListener: vi.fn(), removeEventListener: vi.fn(), parent: { postMessage: vi.fn() } });
    configureAuth({ token: null, parentOrigins: ["https://site.example"] });
    local.m.set(MARKER_KEY, "m1"); fill();
    await settleAccountState(10, st);
    expect(local.m.has("compare")).toBe(false);
    expect(local.m.get(MARKER_KEY)).toBe("m1");
  });
});

describe("through the API client", () => {
  const stubFetch = () => vi.stubGlobal("fetch", vi.fn().mockImplementation(() => Promise.resolve(new Response("{}", { status: 200 }))));
  it("a request with the token of another account clears the state and reloads the page; the same account does not", async () => {
    vi.stubGlobal("localStorage", local); vi.stubGlobal("sessionStorage", session);
    stubFetch();
    const markerA = (await markerOf(jwt("a")))!;
    configureAuth({ token: jwt("a"), parentOrigins: [] });
    await request("/x");
    // the client itself reports the token it sends (nothing here calls trackAccount): the marker of the account appears
    await vi.waitFor(() => expect(local.m.get(MARKER_KEY)).toBe(markerA));
    markAppRendered(); fill();
    await request("/x");
    await new Promise((r) => setTimeout(r, 20));
    expect(reloaded).not.toHaveBeenCalled();
    expect(local.m.has("compare")).toBe(true);
    configureAuth({ token: jwt("b"), parentOrigins: [] });
    await request("/x");
    await vi.waitFor(() => expect(reloaded).toHaveBeenCalledTimes(1));
    expect(local.m.has("compare")).toBe(false);
  });
  it("no provider: requests never touch the browser state", async () => {
    vi.stubGlobal("localStorage", local); vi.stubGlobal("sessionStorage", session);
    stubFetch(); fill();
    await request("/x");
    expect(local.getItem).not.toHaveBeenCalled();
    expect(left(local)).toContain("compare");
    expect(reloaded).not.toHaveBeenCalled();
  });
});
