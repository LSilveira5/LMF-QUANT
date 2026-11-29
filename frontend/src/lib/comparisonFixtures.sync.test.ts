// The frontend copy of the comparison fixtures must be byte-identical to the backend's (the backend test regenerates them from the
// code and fails when they differ), so the frontend contract tests can never run against a stale copy.
import { describe, expect, it } from "vitest";

const read = (m: Record<string, unknown>): Map<string, string> =>
  new Map(Object.entries(m).map(([path, text]) => [path.split("/").pop()!, text as string]));

const front = read(import.meta.glob("./__fixtures__/comparison/*.json", { query: "?raw", import: "default", eager: true }));
const back = read(import.meta.glob("../../../backend/tests/fixtures/comparison/*.json", { query: "?raw", import: "default", eager: true }));

describe("fixtures of the comparison API: frontend copy == backend copy", () => {
  it("the frontend has the fixtures (16 files)", () => {
    expect([...front.keys()].sort()).toEqual([
      "comparison_caveat_no_period_data.json", "comparison_comparable.json", "comparison_no_benchmark_samples_differ.json",
      "comparison_not_comparable.json", "job_422_candidate_field.json", "job_422_common_config.json", "job_422_duplicate.json",
      "job_422_unknown_strategy.json", "job_backtest.json", "job_downloading.json", "job_failed_candidate.json", "job_succeeded.json",
      "research_list_row.json", "study_comparison.json", "study_comparison_409.json", "study_comparison_after_delete.json",
    ]);
  });

  const skip = back.size === 0;
  it.skipIf(skip)(`same file names${skip ? " (SKIPPED: backend/tests/fixtures/comparison not found)" : ""}`, () => {
    expect([...front.keys()].sort()).toEqual([...back.keys()].sort());
  });
  it.skipIf(skip)(`each file is byte-identical${skip ? " (SKIPPED: backend/tests/fixtures/comparison not found)" : ""}`, () => {
    const different = [...front].filter(([name, text]) => back.get(name) !== text).map(([name]) => name);
    expect(different, "regenerate with the backend fixture generator and copy to frontend/src/lib/__fixtures__/comparison").toEqual([]);
  });
});
