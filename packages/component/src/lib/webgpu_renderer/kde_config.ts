// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Vector4 } from "../matrix.js";

/** The max kernel radius (MAX_KDE_RADIUS in program.wgsl). */
const MAX_RADIUS = 255;

/** The gaussian kernel with standard deviation `sigma` (in density cells), truncated at 4 sigma (or MAX_RADIUS cells
 *  for very large sigmas): (sigma, radius, normalization, 0), see `kde` in program.wgsl (its `w` is set by the
 *  renderer: nearest-cell accumulation). */
export function kdeConfig(sigma: number): Vector4 {
  sigma = Math.max(sigma, 1e-3);
  let radius = Math.min(Math.ceil(sigma * 4), MAX_RADIUS);
  let sum = 0;
  for (let k = -radius; k <= radius; k++) {
    sum += Math.exp(-(k * k) / (2 * sigma * sigma));
  }
  return [sigma, radius, 1 / sum, 0];
}
