// B4.3: the frontend copy of the robustness fixtures (crisis windows, /backtests/{id}/robustness, shock, walk-forward PSR / DSR,
// study "custo x slippage") must be byte-identical to the backend's (backend/tests/fixtures/robustness).
import { describe, expect, it } from "vitest";

const read = (m: Record<string, unknown>): Map<string, string> =>
  new Map(Object.entries(m).map(([path, text]) => [path.split("/").pop()!, text as string]));

const front = read(import.meta.glob("./__fixtures__/robustness/*.json", { query: "?raw", import: "default", eager: true }));
const back = read(import.meta.glob("../../../backend/tests/fixtures/robustness/*.json", { query: "?raw", import: "default", eager: true }));

describe("fixtures of the robustness API: frontend copy == backend copy", () => {
  it("the frontend has the fixtures (12 files)", () => {
    expect([...front.keys()].sort()).toEqual([
      "cost_422_cells.json", "cost_422_config_key.json", "cost_job_succeeded.json", "cost_study.json", "crisis_windows.json",
      "robustness_full.json", "robustness_no_benchmark.json", "robustness_not_recorded.json", "shock_422.json", "shock_basic.json",
      "wf_robustness.json", "wf_robustness_422.json",
    ]);
  });

  const skip = back.size === 0;
  it.skipIf(skip)(`same file names${skip ? " (SKIPPED: backend/tests/fixtures/robustness not found)" : ""}`, () => {
    expect([...front.keys()].sort()).toEqual([...back.keys()].sort());
  });
  it.skipIf(skip)(`each file is byte-identical${skip ? " (SKIPPED: backend/tests/fixtures/robustness not found)" : ""}`, () => {
    const different = [...front].filter(([name, text]) => back.get(name) !== text).map(([name]) => name);
    expect(different, "the backend agent regenerates both copies").toEqual([]);
  });
});
