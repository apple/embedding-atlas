// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import maskCode from "./mask.wgsl?raw";
import sortCode from "./sort.wgsl?raw";
import { correctedBufferSize, dispatch2D } from "./utils.js";

/** The grid size of the sort (SORT_GRID in sort.wgsl). */
export const SORT_GRID = 64;
const SORT_CELLS = SORT_GRID * SORT_GRID;
const STATE_SIZE = (4 + SORT_CELLS * 2) * 4;

/** The number of points in each cell of a grid over the points' bounds (in data coordinates). */
export interface PointGrid {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  /** The number of points in each cell, row-major (SORT_GRID x SORT_GRID). */
  counts: Uint32Array;
  total: number;
}

export interface SortPipelines {
  layout: GPUBindGroupLayout;
  bounds: GPUComputePipeline;
  histogram: GPUComputePipeline;
  offsets: GPUComputePipeline;
  scatter: GPUComputePipeline;
  /** Filtering points with a mask (see mask.wgsl and `compactPoints`). */
  mask: {
    gatherLayout: GPUBindGroupLayout;
    scanLayout: GPUBindGroupLayout;
    scatterLayout: GPUBindGroupLayout;
    gather: GPUComputePipeline;
    count: GPUComputePipeline;
    blocks: GPUComputePipeline;
    offsets: GPUComputePipeline;
    scatter: GPUComputePipeline;
  };
}

export function makeSortPipelines(device: GPUDevice): SortPipelines {
  let module = device.createShaderModule({ code: sortCode });
  const { COMPUTE } = GPUShaderStage;
  let layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 4, visibility: COMPUTE, buffer: { type: "storage" } },
      { binding: 5, visibility: COMPUTE, buffer: { type: "storage" } },
      { binding: 6, visibility: COMPUTE, buffer: { type: "storage" } },
      { binding: 7, visibility: COMPUTE, buffer: { type: "storage" } },
      { binding: 8, visibility: COMPUTE, buffer: { type: "storage" } },
    ],
  });
  let pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  let pipeline = (entryPoint: string) =>
    device.createComputePipeline({ layout: pipelineLayout, compute: { module, entryPoint } });
  // The passes of mask.wgsl use subsets of its bindings (with at most 8 storage buffers each).
  let maskModule = device.createShaderModule({ code: maskCode });
  let maskLayout = (entries: [number, GPUBufferBindingType][]) =>
    device.createBindGroupLayout({
      entries: entries.map(([binding, type]) => ({ binding, visibility: COMPUTE, buffer: { type } })),
    });
  let gatherLayout = maskLayout([
    [0, "uniform"],
    [1, "read-only-storage"],
    [2, "read-only-storage"],
    [3, "storage"],
  ]);
  let scanLayout = maskLayout([
    [0, "uniform"],
    [3, "storage"],
    [4, "storage"],
    [5, "storage"],
  ]);
  let scatterLayout = maskLayout([
    [0, "uniform"],
    [3, "storage"],
    [4, "storage"],
    [6, "read-only-storage"],
    [7, "read-only-storage"],
    [8, "read-only-storage"],
    [9, "storage"],
    [10, "storage"],
    [11, "storage"],
  ]);
  let maskPipeline = (layout: GPUBindGroupLayout, entryPoint: string) =>
    device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: maskModule, entryPoint },
    });
  return {
    layout,
    bounds: pipeline("sort_bounds"),
    histogram: pipeline("sort_histogram"),
    offsets: pipeline("sort_offsets"),
    scatter: pipeline("sort_scatter"),
    mask: {
      gatherLayout,
      scanLayout,
      scatterLayout,
      gather: maskPipeline(gatherLayout, "mask_gather"),
      count: maskPipeline(scanLayout, "compact_count"),
      blocks: maskPipeline(scanLayout, "compact_blocks"),
      offsets: maskPipeline(scanLayout, "compact_offsets"),
      scatter: maskPipeline(scatterLayout, "compact_scatter"),
    },
  };
}

/** The sorted points' GPU buffers. */
export interface SortedPointBuffers {
  x: GPUBuffer;
  y: GPUBuffer;
  /** Categories, 4 per u32. */
  category: GPUBuffer;
}

/** Write categories (bytes, so 4 per u32) to a buffer. */
function writeCategories(device: GPUDevice, buffer: GPUBuffer, category: Uint8Array<ArrayBuffer>) {
  // writeBuffer needs a multiple of 4 bytes.
  let padded = category.byteLength % 4 == 0 ? category : new Uint8Array(correctedBufferSize(category.byteLength));
  if (padded !== category) {
    padded.set(category);
  }
  device.queue.writeBuffer(buffer, 0, padded);
}

/** Upload the points as they are (unsorted) into `output` (sized for the points). */
export function uploadPoints(
  device: GPUDevice,
  x: Float32Array<ArrayBuffer>,
  y: Float32Array<ArrayBuffer>,
  category: Uint8Array<ArrayBuffer> | null,
  output: SortedPointBuffers,
) {
  let count = Math.min(x.length, y.length);
  device.queue.writeBuffer(output.x, 0, x, 0, count);
  device.queue.writeBuffer(output.y, 0, y, 0, count);
  if (category != null) {
    writeCategories(device, output.category, category.length > count ? category.subarray(0, count) : category);
  } else {
    let encoder = device.createCommandEncoder();
    encoder.clearBuffer(output.category);
    device.queue.submit([encoder.finish()]);
  }
}

/** The words of a mask of `count` points (32 points per u32). */
export function maskWords(count: number): number {
  return Math.ceil(count / 32);
}

/** Copy the points set in a mask (in the order the points were given: bit i % 32 of word i / 32 for point i) from
 *  `input` (`count` points) to `output` (sized for the set points), keeping their order. With an `order` buffer (see
 *  `uploadSortedPoints`), the input points are sorted, and the mask is reordered into their order first. */
export function compactPoints(
  device: GPUDevice,
  pipelines: SortPipelines,
  mask: Uint32Array,
  count: number,
  order: GPUBuffer | null,
  input: SortedPointBuffers,
  output: SortedPointBuffers,
) {
  let words = maskWords(count);
  if (words == 0) {
    return;
  }
  let { STORAGE, COPY_DST, UNIFORM } = GPUBufferUsage;
  let temporary: GPUBuffer[] = [];
  let buffer = (size: number, usage: GPUBufferUsageFlags) => {
    let b = device.createBuffer({ size: correctedBufferSize(size), usage });
    temporary.push(b);
    return b;
  };
  // The mask's words, padded (or truncated) to the words of the points.
  let bits = new Uint32Array(words);
  bits.set(mask.length > words ? mask.subarray(0, words) : mask);
  let params = buffer(16, UNIFORM | COPY_DST);
  device.queue.writeBuffer(params, 0, new Uint32Array([count, words, 0, 0]));
  let sortedMask = buffer(words * 4, STORAGE | COPY_DST);
  let wordOffsets = buffer(words * 4, STORAGE);
  let blockSums = buffer(Math.ceil(words / 256) * 4, STORAGE);
  let groups = (layout: GPUBindGroupLayout, entries: [number, GPUBuffer][]) =>
    device.createBindGroup({ layout, entries: entries.map(([binding, b]) => ({ binding, resource: { buffer: b } })) });

  let encoder = device.createCommandEncoder();
  encoder.clearBuffer(output.category);
  let pass = encoder.beginComputePass();
  let m = pipelines.mask;
  if (order != null) {
    let maskIn = buffer(words * 4, STORAGE | COPY_DST);
    device.queue.writeBuffer(maskIn, 0, bits);
    pass.setPipeline(m.gather);
    pass.setBindGroup(
      0,
      groups(m.gatherLayout, [
        [0, params],
        [1, order],
        [2, maskIn],
        [3, sortedMask],
      ]),
    );
    pass.dispatchWorkgroups(...dispatch2D(words));
  } else {
    device.queue.writeBuffer(sortedMask, 0, bits);
  }
  let scan = groups(m.scanLayout, [
    [0, params],
    [3, sortedMask],
    [4, wordOffsets],
    [5, blockSums],
  ]);
  pass.setBindGroup(0, scan);
  pass.setPipeline(m.count);
  pass.dispatchWorkgroups(...dispatch2D(words));
  pass.setPipeline(m.blocks);
  pass.dispatchWorkgroups(1);
  pass.setPipeline(m.offsets);
  pass.dispatchWorkgroups(...dispatch2D(words));
  pass.setPipeline(m.scatter);
  pass.setBindGroup(
    0,
    groups(m.scatterLayout, [
      [0, params],
      [3, sortedMask],
      [4, wordOffsets],
      [6, input.x],
      [7, input.y],
      [8, input.category],
      [9, output.x],
      [10, output.y],
      [11, output.category],
    ]),
  );
  pass.dispatchWorkgroups(...dispatch2D(count));
  pass.end();
  device.queue.submit([encoder.finish()]);
  // Freed once the GPU is done with them.
  for (let b of temporary) {
    b.destroy();
  }
}

/** Upload the points sorted by cell (see sort.wgsl) into `output` (sized for the points), and get the grid of the
 *  points (asynchronously) with `onGrid`. The sort also writes the index of each sorted point into `order` (4 bytes
 *  per point), to reorder masks of the points (see `compactPoints`). */
export function uploadSortedPoints(
  device: GPUDevice,
  pipelines: SortPipelines,
  x: Float32Array<ArrayBuffer>,
  y: Float32Array<ArrayBuffer>,
  category: Uint8Array<ArrayBuffer> | null,
  output: SortedPointBuffers,
  order: GPUBuffer,
  onGrid: (grid: PointGrid) => void,
) {
  let count = Math.min(x.length, y.length);
  let { STORAGE, COPY_DST, COPY_SRC, UNIFORM, MAP_READ } = GPUBufferUsage;
  let temporary: GPUBuffer[] = [];
  let buffer = (size: number, usage: GPUBufferUsageFlags) => {
    let b = device.createBuffer({ size: correctedBufferSize(size), usage });
    temporary.push(b);
    return b;
  };
  let params = buffer(16, UNIFORM | COPY_DST);
  device.queue.writeBuffer(params, 0, new Uint32Array([count, 0, 0, 0]));
  let inX = buffer(count * 4, STORAGE | COPY_DST);
  let inY = buffer(count * 4, STORAGE | COPY_DST);
  let inCategory = buffer(count, STORAGE | COPY_DST);
  device.queue.writeBuffer(inX, 0, x, 0, count);
  device.queue.writeBuffer(inY, 0, y, 0, count);
  if (category != null) {
    writeCategories(device, inCategory, category.length > count ? category.subarray(0, count) : category);
  }
  let state = buffer(STATE_SIZE, STORAGE | COPY_DST | COPY_SRC);
  let initial = new Uint32Array(STATE_SIZE / 4);
  initial[0] = 0xffffffff;
  initial[1] = 0xffffffff;
  device.queue.writeBuffer(state, 0, initial);
  let readback = buffer((4 + SORT_CELLS) * 4, MAP_READ | COPY_DST);

  let bindGroup = device.createBindGroup({
    layout: pipelines.layout,
    entries: [params, inX, inY, inCategory, output.x, output.y, output.category, state, order].map((b, i) => ({
      binding: i,
      resource: { buffer: b },
    })),
  });

  let encoder = device.createCommandEncoder();
  encoder.clearBuffer(output.category);
  let [wx, wy] = dispatch2D(count);
  let pass = encoder.beginComputePass();
  pass.setBindGroup(0, bindGroup);
  if (count > 0) {
    pass.setPipeline(pipelines.bounds);
    pass.dispatchWorkgroups(wx, wy);
    pass.setPipeline(pipelines.histogram);
    pass.dispatchWorkgroups(wx, wy);
    pass.setPipeline(pipelines.offsets);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(pipelines.scatter);
    pass.dispatchWorkgroups(wx, wy);
  }
  pass.end();
  // The bounds and counts, for the grid.
  encoder.copyBufferToBuffer(state, 0, readback, 0, (4 + SORT_CELLS) * 4);
  device.queue.submit([encoder.finish()]);

  // The temporary buffers are freed once the GPU is done with them (except the readback, mapped below).
  for (let b of temporary) {
    if (b !== readback) {
      b.destroy();
    }
  }
  readback.mapAsync(GPUMapMode.READ).then(
    () => {
      let data = new Uint32Array(readback.getMappedRange().slice(0));
      readback.destroy();
      onGrid(gridFromState(data, count));
    },
    () => readback.destroy(),
  );
}

function fromOrderable(u: number): number {
  let bits = u & 0x80000000 ? u & 0x7fffffff : ~u >>> 0;
  return new Float32Array(new Uint32Array([bits]).buffer)[0];
}

function compactBits(v: number): number {
  v &= 0x55555555;
  v = (v | (v >>> 1)) & 0x33333333;
  v = (v | (v >>> 2)) & 0x0f0f0f0f;
  v = (v | (v >>> 4)) & 0x00ff00ff;
  v = (v | (v >>> 8)) & 0x0000ffff;
  return v;
}

function gridFromState(data: Uint32Array, count: number): PointGrid {
  let counts = new Uint32Array(SORT_CELLS);
  for (let key = 0; key < SORT_CELLS; key++) {
    let cx = compactBits(key);
    let cy = compactBits(key >>> 1);
    counts[cy * SORT_GRID + cx] = data[4 + key];
  }
  return {
    x0: fromOrderable(data[0]),
    y0: fromOrderable(data[1]),
    x1: fromOrderable(data[2]),
    y1: fromOrderable(data[3]),
    counts,
    total: count,
  };
}
