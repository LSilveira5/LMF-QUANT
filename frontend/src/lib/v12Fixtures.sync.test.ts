// V12: the frontend copy of the rules_v12 fixtures (execution_delay, delay_sensitivity study, its robustness row, the 422s) must be
// byte-identical to the backend's (backend/tests/integration/test_v12_fixtures.py regenerates and guards them).
import { describe, expect, it } from "vitest";

const read = (m: Record<string, unknown>): Map<string, string> =>
  new Map(Object.entries(m).map(([path, text]) => [path.split("/").pop()!, text as string]));

const front = read(import.meta.glob("./__fixtures__/v12/*.json", { query: "?raw", import: "default", eager: true }));
const back = read(import.meta.glob("../../../backend/tests/fixtures/v12/*.json", { query: "?raw", import: "default", eager: true }));

describe("fixtures of rules_v12: frontend copy == backend copy", () => {
  it("the frontend has the fixtures (8 files)", () => {
    expect([...front.keys()].sort()).toEqual([
      "backtest_execution_delay_extract.json", "delay_422_config_key.json", "delay_422_values.json", "delay_job_succeeded.json",
      "delay_study.json", "execution_delay_422_range.json", "paper_execution_delay_422.json", "robustness_delay_row.json",
    ]);
  });

  const skip = back.size === 0;
  it.skipIf(skip)(`same file names${skip ? " (SKIPPED: backend/tests/fixtures/v12 not found)" : ""}`, () => {
    expect([...front.keys()].sort()).toEqual([...back.keys()].sort());
  });
  it.skipIf(skip)(`each file is byte-identical${skip ? " (SKIPPED: backend/tests/fixtures/v12 not found)" : ""}`, () => {
    const different = [...front].filter(([name, text]) => back.get(name) !== text).map(([name]) => name);
    expect(different, "regenerate with backend/tools/fixtures/v12/regen.py --write v12 (writes both copies)").toEqual([]);
  });
});
