import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { StrategyInfo } from "../api/types";
import { INTERPRETER_STRATEGIES, plainFormStrategies } from "./strategyCatalog";

const info = (code: string): StrategyInfo => ({
  code, name: code, version: "1.0.0", description: "", param_schema: { properties: {} }, source_hash: "x".repeat(64),
});

describe("strategy pickers (B4.1.3a)", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("RULE_BUILDER is an interpreter strategy, never a plain form", () => {
    expect(INTERPRETER_STRATEGIES.has("RULE_BUILDER")).toBe(true);
    const list = [info("BUY_AND_HOLD"), info("RULE_BUILDER"), info("SMA_CROSSOVER")];
    expect(plainFormStrategies(list).map((s) => s.code)).toEqual(["BUY_AND_HOLD", "SMA_CROSSOVER"]);
  });

  it("the catalog every picker reads (api.strategies) leaves RULE_BUILDER out", async () => {
    const body = [info("BUY_AND_HOLD"), info("RULE_BUILDER"), info("VOL_TARGET")];
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(body), {
      status: 200, headers: { "Content-Type": "application/json" } })));
    const got = await api.strategies();
    expect(got.map((s) => s.code)).toEqual(["BUY_AND_HOLD", "VOL_TARGET"]);
  });
});
