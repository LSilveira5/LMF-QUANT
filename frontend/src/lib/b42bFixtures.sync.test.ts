// B4.2b: the frontend copies of the real-API fixtures (portfolio2 = P5/P6, synthetic = SY) must be byte-identical to the backend's.
import { describe, expect, it } from "vitest";

const read = (m: Record<string, unknown>): Map<string, string> =>
  new Map(Object.entries(m).map(([path, text]) => [path.split("/").pop()!, text as string]));

const SETS = {
  portfolio2: {
    front: read(import.meta.glob("./__fixtures__/portfolio2/*.json", { query: "?raw", import: "default", eager: true })),
    back: read(import.meta.glob("../../../backend/tests/fixtures/portfolio2/*.json", { query: "?raw", import: "default", eager: true })),
  },
  synthetic: {
    front: read(import.meta.glob("./__fixtures__/synthetic/*.json", { query: "?raw", import: "default", eager: true })),
    back: read(import.meta.glob("../../../backend/tests/fixtures/synthetic/*.json", { query: "?raw", import: "default", eager: true })),
  },
};

for (const [name, { front, back }] of Object.entries(SETS)) {
  describe(`fixtures ${name}: frontend copy == backend copy`, () => {
    const skip = back.size === 0;
    const why = skip ? ` (SKIPPED: backend/tests/fixtures/${name} not found)` : "";
    it.skipIf(skip)(`the frontend has the fixtures${why}`, () => { expect(front.size).toBeGreaterThan(0); });
    it.skipIf(skip)(`same file names${why}`, () => { expect([...front.keys()].sort()).toEqual([...back.keys()].sort()); });
    it.skipIf(skip)(`each file is byte-identical${why}`, () => {
      const different = [...front].filter(([f, text]) => back.get(f) !== text).map(([f]) => f);
      expect(different, `copy backend/tests/fixtures/${name} to frontend/src/lib/__fixtures__/${name}`).toEqual([]);
    });
  });
}
