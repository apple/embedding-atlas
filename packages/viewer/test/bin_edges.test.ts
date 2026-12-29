// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import * as SQL from "@uwdata/mosaic-sql";
import { describe, expect, test } from "vitest";

import { inferBinning, inferTimeBinning, type Binning } from "../src/charts/common/binning.js";

/** The bin index that the SQL expression gives for a value, evaluated with the same double arithmetic as the database. */
function sqlBinIndex(binning: Binning, value: number): number {
  let sql = String(binning.binIndexExpr(SQL.column("x")));
  let match = sql.match(/THEN floor\((.*)\) ELSE NULL END$/i);
  if (match == null) {
    throw new Error(`unexpected expression: ${sql}`);
  }
  return Math.floor(new Function("x", `return ${match[1].replaceAll('"x"', "x")};`)(value));
}

describe("values on a bin edge", () => {
  test("linear bins put each edge value in the bin that it starts", () => {
    for (let [min, max, decimals] of [
      [0.1, 2.5, 1],
      [4, 9, 1],
      [5, 8, 1],
      [1, 2, 2],
      [-1, 1, 2],
      [0, 100, 0],
    ]) {
      let stats = { min, max, minPositive: max, median: (min + max) / 2, count: 10 };
      let binning = inferBinning(stats, { scale: "linear", desiredCount: 20 });
      let factor = 10 ** decimals;
      let [start, next] = binning.rangeForIndex(0);
      let first = Math.round(start * factor * 100);
      let step = Math.round(next * factor * 100) - first;
      for (let i = Math.round(min * factor); i <= Math.round(max * factor); i++) {
        let value = i / factor;
        let expected = Math.floor((i * 100 - first) / step);
        expect(binning.binIndex(value), `binIndex(${value})`).toBe(expected);
        expect(sqlBinIndex(binning, value), `SQL bin index of ${value}`).toBe(expected);
        // Selecting a bar filters by its range, so the range has to include the value.
        let [lower, upper] = binning.rangeForIndex(expected);
        expect(lower).toBeLessThanOrEqual(value);
        expect(upper).toBeGreaterThan(value);
      }
    }
  });

  test("time bins put each hour of the day in its own bin", () => {
    let hour = 3_600_000;
    let start = Date.UTC(2026, 0, 1);
    let binning = inferTimeBinning({ min: start, max: start + 23 * hour, count: 24 }, { desiredCount: 20 });
    expect(binning.rangeForIndex(1)).toEqual([start + hour, start + 2 * hour]);
    for (let i = 0; i < 24; i++) {
      expect(binning.binIndex(start + i * hour)).toBe(i);
      expect(sqlBinIndex(binning, start + i * hour)).toBe(i);
    }
  });
});
