// B4.2a: the frontend copy of the portfolio-research fixtures (exposure, costs, orders, allocator study) must be byte-identical to
// the backend's (the backend test regenerates them from the code), so the contract tests never run against a stale copy.
import { describe, expect, it } from "vitest";

const read = (m: Record<string, unknown>): Map<string, string> =>
  new Map(Object.entries(m).map(([path, text]) => [path.split("/").pop()!, text as string]));

const front = read(import.meta.glob("./__fixtures__/portfolio/*.json", { query: "?raw", import: "default", eager: true }));
const back = read(import.meta.glob("../../../backend/tests/fixtures/portfolio/*.json", { query: "?raw", import: "default", eager: true }));

describe("fixtures of the portfolio-research API: frontend copy == backend copy", () => {
  const skip = back.size === 0;
  it.skipIf(skip)(`the frontend has the fixtures${skip ? " (SKIPPED: backend/tests/fixtures/portfolio not found)" : ""}`, () => {
    expect(front.size).toBeGreaterThan(0);
  });
  it.skipIf(skip)(`same file names${skip ? " (SKIPPED)" : ""}`, () => {
    expect([...front.keys()].sort()).toEqual([...back.keys()].sort());
  });
  it.skipIf(skip)(`each file is byte-identical${skip ? " (SKIPPED)" : ""}`, () => {
    const different = [...front].filter(([name, text]) => back.get(name) !== text).map(([name]) => name);
    expect(different, "copy backend/tests/fixtures/portfolio to frontend/src/lib/__fixtures__/portfolio").toEqual([]);
  });
});
