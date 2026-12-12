import { describe, expect, test } from "vitest";

import { XYBinning } from "../src/lib/utils.js";

describe("XYBinning.inferFromRegions", () => {
  test("a single rectangle gets a 200 x 200 grid over its bounds", () => {
    let rect = { xMin: 10, yMin: -4, xMax: 13, yMax: -1 };
    let binning = XYBinning.inferFromRegions([[rect]]);
    // 201 x 201 cells (the upper bounds fall in an extra row and column).
    expect(binning.keys([rect]).size).toBe(201 * 201);
    let cells = binning.keys([rect]);
    expect(cells.has(binning.key(11.5, -2.5))).toBe(true);
    // A point just outside the rectangle isn't in its cells.
    expect(cells.has(binning.key(13.2, -2.5))).toBe(false);
  });

  test("the bounds cover all the rectangles", () => {
    let a = { xMin: 0, yMin: 0, xMax: 1, yMax: 1 };
    let b = { xMin: -5, yMin: -5, xMax: 20, yMax: 20 };
    let binning = XYBinning.inferFromRegions([[a], [b]]);
    let cells = binning.keys([b]);
    expect(cells.size).toBe(201 * 201);
    expect(cells.has(binning.key(19.9, 19.9))).toBe(true);
  });
});
