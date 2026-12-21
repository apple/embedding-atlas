// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

export type BlockKind = "scalar" | "vector";

/** One input column as a row-major `count × dimension` matrix. Missing values are NaN. */
export interface Block {
  kind: BlockKind;
  dimension: number;
  values: Float64Array;
}

/**
 * Scale one block to unit total variance, or return null if it is constant.
 *
 * Missing values are set to the column mean. Scalars are clipped to their
 * 1st-99th percentile so that one outlier does not compress all other rows;
 * vector rows are L2-normalized so that Euclidean distance ranks neighbors
 * like cosine distance does within the block. Matches `_scale_block` in the
 * Python backend.
 */
export function scaleBlock({ kind, dimension, values: input }: Block): Float64Array | null {
  let values = input.slice();
  let count = values.length / dimension;
  let column = new Float64Array(count);

  for (let j = 0; j < dimension; j++) {
    let sum = 0;
    let present = 0;
    for (let i = 0; i < count; i++) {
      let v = values[i * dimension + j];
      if (!Number.isNaN(v)) {
        sum += v;
        present += 1;
      }
    }
    if (present == 0) {
      return null;
    }
    for (let i = 0; i < count; i++) {
      let v = values[i * dimension + j];
      column[i] = Number.isNaN(v) ? sum / present : v;
    }
    if (kind == "scalar") {
      let sorted = column.slice().sort();
      let low = quantile(sorted, 0.01);
      let high = quantile(sorted, 0.99);
      column = column.map((v) => Math.min(Math.max(v, low), high));
    }
    for (let i = 0; i < count; i++) {
      values[i * dimension + j] = column[i];
    }
  }

  if (kind == "vector") {
    for (let i = 0; i < count; i++) {
      let row = values.subarray(i * dimension, (i + 1) * dimension);
      let norm = Math.hypot(...row);
      if (norm > 0) {
        row.forEach((v, k) => (row[k] = v / norm));
      }
    }
  }

  let totalVariance = 0;
  for (let j = 0; j < dimension; j++) {
    let mean = 0;
    for (let i = 0; i < count; i++) {
      mean += values[i * dimension + j] / count;
    }
    for (let i = 0; i < count; i++) {
      let centered = values[i * dimension + j] - mean;
      values[i * dimension + j] = centered;
      totalVariance += (centered * centered) / count;
    }
  }
  if (totalVariance < 1e-12) {
    return null;
  }
  let scale = 1 / Math.sqrt(totalVariance);
  return values.map((v) => v * scale);
}

/** Linear-interpolated quantile of sorted values, like NumPy's default `percentile`. */
function quantile(sorted: Float64Array, q: number): number {
  let position = q * (sorted.length - 1);
  let lower = Math.floor(position);
  let upper = Math.min(lower + 1, sorted.length - 1);
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

/**
 * Scale each block with {@link scaleBlock} and concatenate them into one
 * row-major matrix. Constant blocks are left out; `skipped` lists their indices.
 */
export function combineBlocks(blocks: Block[]): { data: Float32Array; dimension: number; skipped: number[] } {
  let scaled: { values: Float64Array; dimension: number }[] = [];
  let skipped: number[] = [];
  blocks.forEach((block, index) => {
    let values = scaleBlock(block);
    if (values == null) {
      skipped.push(index);
    } else {
      scaled.push({ values, dimension: block.dimension });
    }
  });

  let dimension = scaled.reduce((sum, block) => sum + block.dimension, 0);
  let count = blocks.length > 0 ? blocks[0].values.length / blocks[0].dimension : 0;
  let data = new Float32Array(count * dimension);
  let offset = 0;
  for (let block of scaled) {
    for (let i = 0; i < count; i++) {
      data.set(block.values.subarray(i * block.dimension, (i + 1) * block.dimension), i * dimension + offset);
    }
    offset += block.dimension;
  }
  return { data, dimension, skipped };
}
