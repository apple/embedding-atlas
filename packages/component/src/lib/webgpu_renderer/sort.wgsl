// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

// Reorders points by cell, with a counting sort: the cells are a SORT_GRID x SORT_GRID grid over the points' bounds,
// in Morton (Z) order. Points within a cell keep an arbitrary order.
//
// Drawing order doesn't matter for the rendering (blending is order-independent), but it matters a lot for the speed
// on tile-based GPUs: points that are close in the buffer are close on screen (so the tiles' primitive lists are
// coherent), and the arbitrary order within cells avoids drawing many overlapping points back to back (which
// serializes the blending of the same pixels).

const SORT_GRID: u32 = 64;
const SORT_CELLS: u32 = SORT_GRID * SORT_GRID;
// Threads per row of 2D dispatches (256 workgroups of 256 threads).
const SORT_STRIDE: u32 = 65536;

struct SortParams {
  count: u32,
}

@group(0) @binding(0) var<uniform> params: SortParams;
@group(0) @binding(1) var<storage, read> in_x: array<f32>;
@group(0) @binding(2) var<storage, read> in_y: array<f32>;
@group(0) @binding(3) var<storage, read> in_category: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_x: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;
// Categories are packed 4 per u32 (8 bits each); out_category must be zeroed.
@group(0) @binding(6) var<storage, read_write> out_category: array<atomic<u32>>;
// [0..4): the bounds (x min, y min, x max, y max) as orderable u32s, initialized to (max, max, 0, 0);
// [4..4 + SORT_CELLS): the number of points in each cell (zeroed); then [.. + SORT_CELLS): the cells' offsets.
@group(0) @binding(7) var<storage, read_write> sort_state: array<atomic<u32>>;
// The index of each sorted point in the input, e.g. to reorder a mask of the points (see mask.wgsl).
@group(0) @binding(8) var<storage, read_write> out_order: array<u32>;

const COUNTS_OFFSET: u32 = 4;
const OFFSETS_OFFSET: u32 = 4 + SORT_CELLS;

/** A u32 with the same order as the f32 (for atomic min/max). */
fn orderable(v: f32) -> u32 {
  let b = bitcast<u32>(v);
  return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn from_orderable(u: u32) -> f32 {
  return bitcast<f32>(select(~u, u & 0x7fffffffu, (u & 0x80000000u) != 0u));
}

fn is_finite(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

var<workgroup> wg_bounds: array<atomic<u32>, 4>;

@compute @workgroup_size(256)
fn sort_bounds(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  if (li == 0) {
    atomicStore(&wg_bounds[0], 0xffffffffu);
    atomicStore(&wg_bounds[1], 0xffffffffu);
  }
  workgroupBarrier();
  let index = id.y * SORT_STRIDE + id.x;
  if (index < params.count) {
    let x = in_x[index];
    let y = in_y[index];
    if (is_finite(x) && is_finite(y)) {
      atomicMin(&wg_bounds[0], orderable(x));
      atomicMin(&wg_bounds[1], orderable(y));
      atomicMax(&wg_bounds[2], orderable(x));
      atomicMax(&wg_bounds[3], orderable(y));
    }
  }
  workgroupBarrier();
  if (li == 0) {
    atomicMin(&sort_state[0], atomicLoad(&wg_bounds[0]));
    atomicMin(&sort_state[1], atomicLoad(&wg_bounds[1]));
    atomicMax(&sort_state[2], atomicLoad(&wg_bounds[2]));
    atomicMax(&sort_state[3], atomicLoad(&wg_bounds[3]));
  }
}

/** Interleave the lower 16 bits of v with zeros. */
fn spread_bits(v: u32) -> u32 {
  var r = v & 0xffffu;
  r = (r | (r << 8u)) & 0x00ff00ffu;
  r = (r | (r << 4u)) & 0x0f0f0f0fu;
  r = (r | (r << 2u)) & 0x33333333u;
  r = (r | (r << 1u)) & 0x55555555u;
  return r;
}

fn cell_coordinate(v: f32, lo: f32, hi: f32) -> u32 {
  if (!(hi > lo) || !is_finite(v)) {
    return 0u;
  }
  let t = (v - lo) / (hi - lo) * f32(SORT_GRID);
  return u32(clamp(t, 0.0, f32(SORT_GRID - 1)));
}

var<workgroup> wg_sort_bounds: vec4<f32>;

/** The bounds (x0, y0, x1, y1), loaded once per workgroup (atomic loads of the same address by every thread are
 *  slow). */
fn load_bounds(li: u32) -> vec4<f32> {
  if (li == 0) {
    wg_sort_bounds = vec4(
      from_orderable(atomicLoad(&sort_state[0])), from_orderable(atomicLoad(&sort_state[1])),
      from_orderable(atomicLoad(&sort_state[2])), from_orderable(atomicLoad(&sort_state[3])),
    );
  }
  return workgroupUniformLoad(&wg_sort_bounds);
}

/** The cell of a point (the Morton code of its cell coordinates). */
fn sort_key(index: u32, bounds: vec4<f32>) -> u32 {
  let cx = cell_coordinate(in_x[index], bounds.x, bounds.z);
  let cy = cell_coordinate(in_y[index], bounds.y, bounds.w);
  return spread_bits(cx) | (spread_bits(cy) << 1u);
}

@compute @workgroup_size(256)
fn sort_histogram(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let bounds = load_bounds(li);
  let index = id.y * SORT_STRIDE + id.x;
  if (index >= params.count) { return; }
  atomicAdd(&sort_state[COUNTS_OFFSET + sort_key(index, bounds)], 1u);
}

var<workgroup> wg_sums: array<u32, 256>;

// The cells' offsets (exclusive prefix sum of the counts), with one workgroup: each thread sums 16 cells.
@compute @workgroup_size(256)
fn sort_offsets(@builtin(local_invocation_index) li: u32) {
  let per_thread = SORT_CELLS / 256u;
  var sum = 0u;
  for (var i = 0u; i < per_thread; i++) {
    sum += atomicLoad(&sort_state[COUNTS_OFFSET + li * per_thread + i]);
  }
  wg_sums[li] = sum;
  workgroupBarrier();
  // Inclusive prefix sum of the threads' sums (Hillis-Steele).
  for (var offset = 1u; offset < 256u; offset <<= 1u) {
    var v = wg_sums[li];
    if (li >= offset) {
      v += wg_sums[li - offset];
    }
    workgroupBarrier();
    wg_sums[li] = v;
    workgroupBarrier();
  }
  var running = wg_sums[li] - sum;
  for (var i = 0u; i < per_thread; i++) {
    let cell = li * per_thread + i;
    atomicStore(&sort_state[OFFSETS_OFFSET + cell], running);
    running += atomicLoad(&sort_state[COUNTS_OFFSET + cell]);
  }
}

@compute @workgroup_size(256)
fn sort_scatter(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let bounds = load_bounds(li);
  let index = id.y * SORT_STRIDE + id.x;
  if (index >= params.count) { return; }
  let p = atomicAdd(&sort_state[OFFSETS_OFFSET + sort_key(index, bounds)], 1u);
  out_x[p] = in_x[index];
  out_y[p] = in_y[index];
  out_order[p] = index;
  let category = (in_category[index >> 2u] >> ((index & 3u) << 3u)) & 0xffu;
  if (category != 0u) {
    atomicOr(&out_category[p >> 2u], category << ((p & 3u) << 3u));
  }
}
