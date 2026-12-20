// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { describe, expect, test } from "vitest";

import { inferBinning } from "../src/charts/common/binning.js";

describe("inferBinning", () => {
  test.each(["linear", "log", "symlog"] as const)(
    "a constant field gets a finite bin holding its value (%s)",
    (scale) => {
      let binning = inferBinning({ min: 5, max: 5, minPositive: 5, median: 5, count: 10 }, { scale });
      let index = binning.binIndex(5);
      expect(Number.isFinite(index)).toBe(true);
      let [lo, hi] = binning.rangeForIndex(index);
      expect(lo).toBeLessThanOrEqual(5);
      expect(hi).toBeGreaterThan(5);
    },
  );
});
