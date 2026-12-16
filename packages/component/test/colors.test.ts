import { describe, expect, test } from "vitest";

import { parseColorNormalizedRgb } from "../src/lib/colors.js";

describe("parseColorNormalizedRgb", () => {
  test("transparent and invalid colors are transparent black (not NaN)", () => {
    for (let c of ["transparent", "#00000000", "rgba(255,0,0,0)", "not a color"]) {
      expect(parseColorNormalizedRgb(c)).toEqual({ r: 0, g: 0, b: 0, a: 0 });
    }
  });

  test("opaque and semi-transparent colors", () => {
    expect(parseColorNormalizedRgb("#ff0000")).toEqual({ r: 1, g: 0, b: 0, a: 1 });
    let c = parseColorNormalizedRgb("#0000ff80");
    expect(c.b).toBe(1);
    expect(c.a).toBeCloseTo(0.5, 2);
  });

  test.each([
    { color: "rgb(300,-20,128)", expected: { r: 1, g: 0, b: 128 / 255, a: 1 } },
    { color: "rgb(120%,-10%,50%)", expected: { r: 1, g: 0, b: 0.5, a: 1 } },
    { color: "rgba(255,0,0,2)", expected: { r: 1, g: 0, b: 0, a: 1 } },
    { color: "rgba(12.5%,30%,110%,1.5)", expected: { r: 0.125, g: 0.3, b: 1, a: 1 } },
  ])("out-of-range channels in $color stay normalized", ({ color, expected }) => {
    expect(parseColorNormalizedRgb(color)).toEqual(expected);
  });

  test.each([
    { color: "rgb(50%,12.5%,0%)", expected: { r: 0.5, g: 0.125, b: 0, a: 1 } },
    { color: "rgba(25%,50%,75%,0.35)", expected: { r: 0.25, g: 0.5, b: 0.75, a: 0.35 } },
    { color: "rgba(25,50,75,0.35)", expected: { r: 25 / 255, g: 50 / 255, b: 75 / 255, a: 0.35 } },
  ])("valid fractional channels in $color keep their precision", ({ color, expected }) => {
    expect(parseColorNormalizedRgb(color)).toEqual(expected);
  });

  test("negative opacity remains fully transparent", () => {
    expect(parseColorNormalizedRgb("rgba(300,0,-20,-1)")).toEqual({ r: 0, g: 0, b: 0, a: 0 });
  });
});
