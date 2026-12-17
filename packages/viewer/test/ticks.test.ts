// Copyright (c) 2026 Apple Inc. Licensed under MIT License.

import { describe, expect, test } from "vitest";

import { inferBinning } from "../src/charts/common/binning.js";
import { continuousTicks } from "../src/charts/common/ticks.js";

function symlogAxisTicks(dataMin: number, dataMax: number, options: { constant?: number } = {}): number[] {
  return continuousTicks({ type: "symlog", dataMin, dataMax, desiredCount: 5, ...options }).values;
}

describe("continuousTicks for symlog scales", () => {
  test("uses linear ticks when the domain lies inside the linear region", () => {
    // Symlog is linear for |x| <= 5 * constant (the constant defaults to 1). Log-spaced ticks
    // would leave these domains with no ticks at all, or only the zero tick.
    expect(symlogAxisTicks(1, 4)).toEqual([1, 1.5, 2, 2.5, 3, 3.5, 4]);
    expect(symlogAxisTicks(0, 5)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(symlogAxisTicks(-3, 3)).toEqual([-3, -2, -1, 0, 1, 2, 3]);
    expect(symlogAxisTicks(-4, -1)).toEqual([-4, -3.5, -3, -2.5, -2, -1.5, -1]);
  });

  test("keeps log-spaced ticks outside the linear region", () => {
    expect(symlogAxisTicks(0, 10)).toEqual([0, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    expect(symlogAxisTicks(1, 10)).toEqual([2, 3, 4, 5, 6, 7, 8, 9, 10]);
    expect(symlogAxisTicks(-6, 6)).toEqual([-2, -3, -4, -5, -6, 0, 2, 3, 4, 5, 6]);
  });

  test("respects a custom symlog constant", () => {
    // With constant 10 the linear region is [-50, 50].
    expect(symlogAxisTicks(-2, 2, { constant: 10 })).toEqual([-2, -1, 0, 1, 2]);
    expect(symlogAxisTicks(0, 60, { constant: 10 })).toEqual([0, 20, 30, 40, 50, 60]);
  });

  test("produces ticks for a histogram binned over a domain inside the linear region", () => {
    // A histogram with values in [1, 4] whose axis is switched to symlog. Binning extends the
    // last bin a little past the maximum, and the resulting domain is still within [-5, 5].
    let binning = inferBinning(
      { min: 1, max: 4, minPositive: 1, median: 2.5, count: 100 },
      { scale: "symlog", desiredCount: 20 },
    );
    let low = Infinity;
    let high = -Infinity;
    for (let i = binning.binIndex(1); i <= binning.binIndex(4); i++) {
      let [a, b] = binning.rangeForIndex(i);
      low = Math.min(low, a);
      high = Math.max(high, b);
    }
    expect(low).toBeCloseTo(1, 6);
    expect(high).toBeGreaterThan(4);
    expect(high).toBeLessThan(5);
    let ticks = continuousTicks({ type: "symlog", dataMin: low, dataMax: high, desiredCount: 5 }).values;
    expect(ticks.length).toBeGreaterThanOrEqual(2);
  });
});
