// P7: the frontend copy of the paper2 fixtures (multi-asset paper accounts: instruments, positions, cash-flow events,
// reconciliation, 422s) must be byte-identical to the backend's (backend/tests/integration/test_paper_multi_asset.py
// regenerates and guards them).
import { describe, expect, it } from "vitest";

const read = (m: Record<string, unknown>): Map<string, string> =>
  new Map(Object.entries(m).map(([path, text]) => [path.split("/").pop()!, text as string]));

const front = read(import.meta.glob("./__fixtures__/paper2/*.json", { query: "?raw", import: "default", eager: true }));
const back = read(import.meta.glob("../../../backend/tests/fixtures/paper2/*.json", { query: "?raw", import: "default", eager: true }));

describe("fixtures of the paper2 API: frontend copy == backend copy", () => {
  it("the frontend has the fixtures (11 files)", () => {
    expect([...front.keys()].sort()).toEqual([
      "paper2_422_bands_redeemable.json", "paper2_422_continuous.json", "paper2_422_forced_order_cancel.json",
      "paper2_422_futures_delisting_zero.json", "paper2_422_futures_unsettled_margin.json", "paper2_account_equity_v0.json",
      "paper2_account_mixed.json", "paper2_account_row.json", "paper2_events_cashflows.json", "paper2_events_halt.json",
      "paper2_reconcile_mixed.json",
    ]);
  });

  const skip = back.size === 0;
  it.skipIf(skip)(`same file names${skip ? " (SKIPPED: backend/tests/fixtures/paper2 not found)" : ""}`, () => {
    expect([...front.keys()].sort()).toEqual([...back.keys()].sort());
  });
  it.skipIf(skip)(`each file is byte-identical${skip ? " (SKIPPED: backend/tests/fixtures/paper2 not found)" : ""}`, () => {
    const different = [...front].filter(([name, text]) => back.get(name) !== text).map(([name]) => name);
    expect(different, "regenerate with backend/tools/fixtures/p7/write_fixtures_paper2.py (writes both copies)").toEqual([]);
  });
});
