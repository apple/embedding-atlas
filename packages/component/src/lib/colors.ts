// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { rgb } from "d3-color";

const category10 = [
  "#1f77b4",
  "#ff7f0e",
  "#2ca02c",
  "#d62728",
  "#9467bd",
  "#8c564b",
  "#e377c2",
  "#7f7f7f",
  "#bcbd22",
  "#17becf",
];

const category20 = [
  "#1f77b4",
  "#aec7e8",
  "#ff7f0e",
  "#ffbb78",
  "#2ca02c",
  "#98df8a",
  "#d62728",
  "#ff9896",
  "#9467bd",
  "#c5b0d5",
  "#8c564b",
  "#c49c94",
  "#e377c2",
  "#f7b6d2",
  "#7f7f7f",
  "#c7c7c7",
  "#bcbd22",
  "#dbdb8d",
  "#17becf",
  "#9edae5",
];

export function defaultCategoryColors(count: number): string[] {
  if (count < 1) {
    count = 1;
  }
  if (count <= category10.length) {
    return category10.slice(0, count);
  } else if (count <= category20.length) {
    return category20.slice(0, count);
  } else {
    let colors: string[] = [];
    for (let i = 0; i < count; i++) {
      colors[i] = category20[i % category20.length];
    }
    return colors;
  }
}

/** Parse color string into normalized sRGB values (all between 0 and 1). Fully transparent colors (for which d3
 *  gives NaN channels, e.g., "transparent" or "#00000000") and invalid colors are transparent black. */
export function parseColorNormalizedRgb(str: string): { r: number; g: number; b: number; a: number } {
  let { r, g, b, opacity } = rgb(str);
  if (!(opacity > 0) || isNaN(r) || isNaN(g) || isNaN(b)) {
    return { r: 0, g: 0, b: 0, a: 0 };
  }
  // Preserve fractional channels while keeping out-of-range CSS colors normalized.
  let clamp = (value: number) => Math.max(0, Math.min(1, value));
  return { r: clamp(r / 255.0), g: clamp(g / 255.0), b: clamp(b / 255.0), a: clamp(opacity) };
}
