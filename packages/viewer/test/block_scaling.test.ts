// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { describe, expect, test } from "vitest";

import { combineBlocks, scaleBlock } from "../src/app/block_scaling.js";

function expectClose(actual: ArrayLike<number> | null, expected: number[], digits = 9) {
  expect(actual).not.toBeNull();
  expect(Array.from(actual!).length).toBe(expected.length);
  expected.forEach((v, i) => expect(actual![i]).toBeCloseTo(v, digits));
}

describe("scaleBlock", () => {
  // Reference values from `_scale_block` in the Python backend.
  test("matches the backend for scalars", () => {
    let values = new Float64Array([0, 1, 2, 3, 100]);
    expectClose(
      scaleBlock({ kind: "scalar", dimension: 1, values }),
      [-0.538660116010072, -0.5133014600974755, -0.486886193521854, -0.46047092694623265, 1.999318696575634],
    );
  });

  test("matches the backend for vectors with a missing value", () => {
    let values = new Float64Array([3, 4, 1, 0, 0, 2, NaN, 1]);
    expectClose(
      scaleBlock({ kind: "vector", dimension: 2, values }),
      [
        0.0, 0.3779644730092273, 0.7559289460184544, -1.1338934190276815, -1.1338934190276815, 0.7559289460184544,
        0.3779644730092271, 0.0,
      ],
    );
  });

  test("returns null for constant or missing blocks", () => {
    expect(scaleBlock({ kind: "vector", dimension: 2, values: new Float64Array([1, 1, 1, 1]) })).toBeNull();
    expect(scaleBlock({ kind: "scalar", dimension: 1, values: new Float64Array([NaN, NaN]) })).toBeNull();
  });
});

describe("combineBlocks", () => {
  test("concatenates scaled blocks row by row and skips constant blocks", () => {
    let { data, dimension, skipped } = combineBlocks([
      { kind: "scalar", dimension: 1, values: new Float64Array([0, 2]) },
      { kind: "scalar", dimension: 1, values: new Float64Array([5, 5]) },
      { kind: "vector", dimension: 2, values: new Float64Array([1, 0, 0, 1]) },
    ]);
    expect(dimension).toBe(3);
    expect(skipped).toEqual([1]);
    expectClose(data, [-1, 1 / Math.SQRT2, -1 / Math.SQRT2, 1, -1 / Math.SQRT2, 1 / Math.SQRT2], 6);
  });
});
