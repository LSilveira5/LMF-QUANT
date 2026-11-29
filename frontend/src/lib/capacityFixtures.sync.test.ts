// B4.2c: the frontend copy of the capacity fixtures (rules_v11, GET /backtests/{id}/capacity, liquidity 422s) must be
// byte-identical to the backend's (backend/tests/integration/test_capacity_runs.py regenerates and guards them).
import { describe, expect, it } from "vitest";

const read = (m: Record<string, unknown>): Map<string, string> =>
  new Map(Object.entries(m).map(([path, text]) => [path.split("/").pop()!, text as string]));

const front = read(import.meta.glob("./__fixtures__/capacity/*.json", { query: "?raw", import: "default", eager: true }));
const back = read(import.meta.glob("../../../backend/tests/fixtures/capacity/*.json", { query: "?raw", import: "default", eager: true }));

describe("fixtures of the capacity API: frontend copy == backend copy", () => {
  it("the frontend has the fixtures (10 files)", () => {
    expect([...front.keys()].sort()).toEqual([
      "backtest_liquidity_extract.json", "capacity_capped.json", "capacity_exempt.json", "capacity_not_daily.json", "capacity_not_recorded.json",
      "capacity_uncapped_exceeded.json", "liquidity_422_extra.json", "liquidity_422_frequency.json", "liquidity_422_range.json",
      "paper_liquidity_422.json",
    ]);
  });

  const skip = back.size === 0;
  it.skipIf(skip)(`same file names${skip ? " (SKIPPED: backend/tests/fixtures/capacity not found)" : ""}`, () => {
    expect([...front.keys()].sort()).toEqual([...back.keys()].sort());
  });
  it.skipIf(skip)(`each file is byte-identical${skip ? " (SKIPPED: backend/tests/fixtures/capacity not found)" : ""}`, () => {
    const different = [...front].filter(([name, text]) => back.get(name) !== text).map(([name]) => name);
    expect(different, "regenerate with backend/tools/fixtures/b42c/write_fixtures_capacity.py (writes both copies)").toEqual([]);
  });
});
