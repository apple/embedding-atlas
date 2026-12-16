// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

// The histogram of `median` (radix select), allocated on first use.
let medianHistogram: Uint32Array | null = null;

// The buckets of the high 16 bits of the keys (see `median`) that hold NaNs: negative NaNs are in 0x0000-0x007f and
// positive NaNs in 0xff80-0xffff. Only the edge buckets 0x007f and 0xff80 also hold other values (-Infinity and
// Infinity).
const LOW_NAN_END = 0x007f;
const HIGH_NAN_START = 0xff80;

/** The median of the values: the element at index `floor(n / 2)` of the sorted values, ignoring NaNs (0 if there are
 *  none). Exact, without copying the values: a radix select over the floats' bits, as order-preserving keys, in two
 *  passes (the high 16 bits, then the low 16 bits of the keys in the median's bucket). */
export function median(values: Float32Array): number {
  let ints = new Int32Array(values.buffer, values.byteOffset, values.length);
  let histogram = (medianHistogram ??= new Uint32Array(65536));
  // Pass 1: the high 16 bits of the keys. The key flips all the bits of negative values, and the sign bit of others.
  histogram.fill(0);
  for (let i = 0; i < ints.length; i++) {
    let s = ints[i];
    histogram[(s ^ ((s >> 31) | 0x80000000)) >>> 16]++;
  }
  if (histogram[LOW_NAN_END] != 0 || histogram[HIGH_NAN_START] != 0) {
    // Infinities (or NaNs in the edge buckets): the NaNs must be told apart from the other values.
    return medianSkippingNaNs(ints, histogram);
  }
  let lowNaNs = 0;
  for (let b = 0; b < LOW_NAN_END; b++) {
    lowNaNs += histogram[b];
  }
  let highNaNs = 0;
  for (let b = HIGH_NAN_START + 1; b < 65536; b++) {
    highNaNs += histogram[b];
  }
  let n = ints.length - lowNaNs - highNaNs;
  if (n == 0) {
    return 0;
  }
  // The index of the median among all the keys (the negative NaNs sort first).
  let k = lowNaNs + Math.floor(n / 2);
  let high = 0;
  while (k >= histogram[high]) {
    k -= histogram[high];
    high++;
  }
  // Pass 2: the low 16 bits of the keys in the median's bucket (which has no NaNs).
  histogram.fill(0);
  for (let i = 0; i < ints.length; i++) {
    let s = ints[i];
    let key = s ^ ((s >> 31) | 0x80000000);
    if (key >>> 16 == high) {
      histogram[key & 0xffff]++;
    }
  }
  return medianFromBucket(high, k, histogram);
}

/** `median` with a NaN test per value (when the edge buckets are used). */
function medianSkippingNaNs(ints: Int32Array, histogram: Uint32Array): number {
  histogram.fill(0);
  let n = 0;
  for (let i = 0; i < ints.length; i++) {
    let s = ints[i];
    if ((s & 0x7fffffff) > 0x7f800000) {
      continue; // NaN
    }
    histogram[(s ^ ((s >> 31) | 0x80000000)) >>> 16]++;
    n++;
  }
  if (n == 0) {
    return 0;
  }
  let k = Math.floor(n / 2);
  let high = 0;
  while (k >= histogram[high]) {
    k -= histogram[high];
    high++;
  }
  histogram.fill(0);
  for (let i = 0; i < ints.length; i++) {
    let s = ints[i];
    if ((s & 0x7fffffff) > 0x7f800000) {
      continue;
    }
    let key = s ^ ((s >> 31) | 0x80000000);
    if (key >>> 16 == high) {
      histogram[key & 0xffff]++;
    }
  }
  return medianFromBucket(high, k, histogram);
}

/** The value of the `k`-th key of the bucket `high`, from the histogram of the low 16 bits of its keys. */
function medianFromBucket(high: number, k: number, histogram: Uint32Array): number {
  let low = 0;
  while (k >= histogram[low]) {
    k -= histogram[low];
    low++;
  }
  let key = (high << 16) | low;
  // Invert the key: keys with the sign bit set are of non-negative values.
  let s = key < 0 ? key & 0x7fffffff : ~key;
  return new Float32Array(new Int32Array([s]).buffer)[0];
}

export function mean(values: Float32Array): number {
  let n = values.length;
  if (n === 0) {
    return 0;
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += values[i];
  }
  return sum / n;
}

export function stdev(values: Float32Array): number {
  let n = values.length;
  if (n === 0) {
    return 0;
  }
  // Single pass over the data: accumulate sum and sum-of-squares of values
  // shifted by `values[0]` (the shift avoids catastrophic cancellation for
  // large-magnitude coordinates while keeping it to one loop).
  let shift = values[0];
  let sum = 0;
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    let d = values[i] - shift;
    sum += d;
    sumSq += d * d;
  }
  let m = sum / n;
  let variance = sumSq / n - m * m;
  return Math.sqrt(variance > 0 ? variance : 0);
}

// Reusable bin grid for `approximateDensity2D`, allocated lazily on first use so
// merely importing this module costs no memory. Bins are centered on
// `xBinStart`/`yBinStart`; points that fall outside the grid are sparse outliers
// and are ignored (rather than clamped to the edge, which would manufacture a
// spurious high-density edge).
const DENSITY_GRID = 256;
let densityGrid: Int32Array | null = null;

export function approximateDensity2D(
  x: Float32Array,
  y: Float32Array,
  binWidth: number,
  xBinStart: number = 0,
  yBinStart: number = 0,
): number {
  const g = DENSITY_GRID;
  const h = g >> 1;
  let grid = densityGrid;
  if (grid == null) {
    grid = new Int32Array(g * g); // freshly zeroed
    densityGrid = grid;
  } else {
    grid.fill(0);
  }
  let maxValue = 0;
  for (let i = 0; i < x.length; i++) {
    let bx = Math.floor((x[i] - xBinStart) / binWidth) + h;
    let by = Math.floor((y[i] - yBinStart) / binWidth) + h;
    if (bx < 0 || bx >= g || by < 0 || by >= g) {
      continue; // outside the grid — ignore
    }
    let v = ++grid[by * g + bx];
    if (v > maxValue) {
      maxValue = v;
    }
  }
  return maxValue / (binWidth * binWidth);
}

/** Like `approximateDensity2D`, but counts the points of each category separately (the max over cells and
 *  categories), matching how categorical density is drawn. The points are grouped by category (a counting sort of
 *  their cells), then counted one category at a time in one reused grid: O(n) time and 4 bytes per point. */
export function approximateDensity2DByCategory(
  x: Float32Array,
  y: Float32Array,
  category: Uint8Array,
  categoryCount: number,
  binWidth: number,
  xBinStart: number = 0,
  yBinStart: number = 0,
): number {
  const g = DENSITY_GRID;
  const h = g >> 1;
  let cellOf = (i: number): number => {
    let bx = Math.floor((x[i] - xBinStart) / binWidth) + h;
    let by = Math.floor((y[i] - yBinStart) / binWidth) + h;
    return bx < 0 || bx >= g || by < 0 || by >= g ? -1 : by * g + bx;
  };
  // Count the points (in the grid) of each category, then place their cells, grouped by category.
  let starts = new Uint32Array(categoryCount + 1);
  for (let i = 0; i < x.length; i++) {
    if (cellOf(i) >= 0) {
      starts[category[i] + 1] += 1;
    }
  }
  for (let c = 0; c < categoryCount; c++) {
    starts[c + 1] += starts[c];
  }
  let cells = new Int32Array(starts[categoryCount]);
  let offsets = starts.slice(0, categoryCount);
  for (let i = 0; i < x.length; i++) {
    let cell = cellOf(i);
    if (cell >= 0) {
      cells[offsets[category[i]]++] = cell;
    }
  }
  let grid = densityGrid;
  if (grid == null) {
    grid = new Int32Array(g * g);
    densityGrid = grid;
  } else {
    grid.fill(0);
  }
  let maxValue = 0;
  for (let c = 0; c < categoryCount; c++) {
    let end = starts[c + 1];
    for (let j = starts[c]; j < end; j++) {
      let v = ++grid[cells[j]];
      if (v > maxValue) {
        maxValue = v;
      }
    }
    // Reset the cells of this category for the next one.
    for (let j = starts[c]; j < end; j++) {
      grid[cells[j]] = 0;
    }
  }
  return maxValue / (binWidth * binWidth);
}
