import { describe, expect, test } from "vitest";

import { approximateDensity2D, approximateDensity2DByCategory, median } from "../src/lib/embedding_view/statistics.js";

/** A straightforward implementation, for comparison. */
function naiveByCategory(x: Float32Array, y: Float32Array, c: Uint8Array, binWidth: number, xs: number, ys: number) {
  let counts = new Map<string, number>();
  let max = 0;
  for (let i = 0; i < x.length; i++) {
    let bx = Math.floor((x[i] - xs) / binWidth) + 128;
    let by = Math.floor((y[i] - ys) / binWidth) + 128;
    if (bx < 0 || bx >= 256 || by < 0 || by >= 256) continue;
    let k = `${bx},${by},${c[i]}`;
    let v = (counts.get(k) ?? 0) + 1;
    counts.set(k, v);
    max = Math.max(max, v);
  }
  return max / (binWidth * binWidth);
}

function data(n: number, categories: number, seed: number) {
  let s = seed;
  let rand = () => (s = (s * 16807) % 2147483647) / 2147483647;
  let x = new Float32Array(n),
    y = new Float32Array(n),
    c = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    c[i] = Math.floor(rand() * categories);
    x[i] = (c[i] % 7) + rand() * 2 - 1 + (rand() < 0.01 ? 1000 : 0); // some points outside the grid
    y[i] = Math.floor(c[i] / 7) + rand() * 2 - 1;
  }
  return { x, y, c };
}

describe("approximateDensity2DByCategory", () => {
  for (let categories of [2, 10, 100, 256]) {
    test(`matches a straightforward implementation (${categories} categories)`, () => {
      let { x, y, c } = data(20000, categories, categories);
      let expected = naiveByCategory(x, y, c, 0.05, 0.5, -0.2);
      expect(approximateDensity2DByCategory(x, y, c, categories, 0.05, 0.5, -0.2)).toBe(expected);
    });
  }

  test("doesn't change the shared grid used by approximateDensity2D", () => {
    let { x, y, c } = data(5000, 5, 1);
    let before = approximateDensity2D(x, y, 0.05, 0, 0);
    approximateDensity2DByCategory(x, y, c, 5, 0.05, 0, 0);
    expect(approximateDensity2D(x, y, 0.05, 0, 0)).toBe(before);
  });
});

/** The element at index floor(n / 2) of the sorted non-NaN values (0 if none). */
function referenceMedian(values: Float32Array): number {
  let sorted = Array.from(values).filter((v) => !Number.isNaN(v));
  if (sorted.length == 0) {
    return 0;
  }
  sorted.sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

describe("median", () => {
  let random = (seed: number) => () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  test("matches sorting", () => {
    let r = random(1);
    let cases: Float32Array[] = [
      new Float32Array([]),
      new Float32Array([3]),
      new Float32Array([2, 1]),
      new Float32Array([5, 1, 4, 2, 3]),
      new Float32Array([-0, 0, -0, 0]),
      new Float32Array([7, 7, 7, 7, 7, 7]),
      new Float32Array([-Infinity, 1, Infinity, -2, 3]),
      new Float32Array([NaN, NaN]),
      new Float32Array([NaN, 2, NaN, -1, 5, NaN]),
      new Float32Array([1e-30, -1e-30, 1e30, -1e30, 0]),
    ];
    for (let n of [10, 101, 1000, 4096, 100001]) {
      cases.push(Float32Array.from({ length: n }, () => (r() - 0.5) * 100));
      cases.push(Float32Array.from({ length: n }, () => -r() * 1e6 - 1));
      cases.push(Float32Array.from({ length: n }, () => Math.floor(r() * 5) - 2)); // many duplicates
      cases.push(Float32Array.from({ length: n }, () => 1000 + r() * 1e-3)); // one high-bits bucket
    }
    // NaNs with the sign bit set (their keys sort first), with and without infinities (the path with a NaN test per
    // value).
    let withNegativeNaNs = Float32Array.from({ length: 1001 }, () => r() * 4 - 2);
    let ints = new Int32Array(withNegativeNaNs.buffer);
    for (let i = 0; i < ints.length; i += 7) {
      ints[i] = i % 2 == 0 ? 0xffc00000 | i : 0x7fc00000 | i;
    }
    cases.push(withNegativeNaNs);
    cases.push(Float32Array.from([...withNegativeNaNs, -Infinity, -Infinity]));
    cases.push(Float32Array.from([...withNegativeNaNs, Infinity]));
    cases.push(new Float32Array([-Infinity, -Infinity, -Infinity]));
    cases.push(new Float32Array([Infinity, NaN]));
    // A view with an offset into a larger buffer.
    let big = Float32Array.from({ length: 1000 }, () => r() * 10 - 5);
    cases.push(big.subarray(13, 913));
    for (let values of cases) {
      let expected = referenceMedian(values);
      let actual = median(values);
      expect(Object.is(actual, expected) || actual == expected).toBe(true);
    }
  });
});
