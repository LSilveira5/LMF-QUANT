// B4.4: the frontend copies of the real-API fixtures of the unified comparison / HTML report (src/lib/__fixtures__/report) and of the
// organisation / auth answers (src/lib/__fixtures__/org) must be byte-identical to the backend's (backend/tests/fixtures/{report,org}), so
// the contract tests can never run against a stale copy.
import { describe, expect, it } from "vitest";

const read = (m: Record<string, unknown>): Map<string, string> =>
  new Map(Object.entries(m).map(([path, text]) => [path.split("/").pop()!, text as string]));

const front = {
  report: read(import.meta.glob("./__fixtures__/report/*.{json,html}", { query: "?raw", import: "default", eager: true })),
  org: read(import.meta.glob("./__fixtures__/org/*.json", { query: "?raw", import: "default", eager: true })),
};
const back = {
  report: read(import.meta.glob("../../../backend/tests/fixtures/report/*.{json,html}", { query: "?raw", import: "default", eager: true })),
  org: read(import.meta.glob("../../../backend/tests/fixtures/org/*.json", { query: "?raw", import: "default", eager: true })),
};

const NAMES = {
  report: [
    "cells_422_kind.json", "cells_sensitivity.json", "report_backtest.html", "report_headers.json", "report_study_sensitivity.html",
    "unified_404_cell.json", "unified_422_cell_kind.json", "unified_422_duplicate.json", "unified_backtests.json", "unified_cost_cells.json",
    "unified_mixed.json", "unified_study_cells.json",
  ],
  org: [
    "auth_401_expired.json", "auth_401_missing.json", "auth_403_admin_only.json", "auth_404_cross_account.json", "body_413_account.json",
    "note_422_empty.json", "note_created.json", "object_404.json", "object_annotations.json", "object_tags_put.json", "objects_batch.json",
    "project_422_duplicate.json", "project_created.json", "project_detail.json", "project_list.json", "queue_429_account.json", "tags_list.json",
  ],
};

for (const set of ["report", "org"] as const) {
  describe(`fixtures of the ${set} API: frontend copy == backend copy`, () => {
    it(`the frontend has the fixtures (${NAMES[set].length} files)`, () => {
      expect([...front[set].keys()].sort()).toEqual(NAMES[set]);
    });
    const skip = back[set].size === 0;
    it.skipIf(skip)(`same file names${skip ? ` (SKIPPED: backend/tests/fixtures/${set} not found)` : ""}`, () => {
      expect([...front[set].keys()].sort()).toEqual([...back[set].keys()].sort());
    });
    it.skipIf(skip)(`each file is byte-identical${skip ? ` (SKIPPED: backend/tests/fixtures/${set} not found)` : ""}`, () => {
      const different = [...front[set]].filter(([name, text]) => back[set].get(name) !== text).map(([name]) => name);
      expect(different, "the backend agent regenerates both copies").toEqual([]);
    });
  });
}
