// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

// Filtering points with a mask (a bitset: bit i % 32 of word i / 32 for point i) on the GPU: the points that are set
// in the mask are copied (compacted, in their order) into other buffers, which are drawn instead of all the points.
// The mask is given in the order the points were given; mask_gather reorders it into the sorted order of the points
// (see sort.wgsl). Then the compaction: exclusive prefix sums of the words' bit counts (compact_count within blocks of
// 256 words, compact_blocks over the blocks, compact_offsets), and compact_scatter copies each set point to its
// offset. Each pass uses a subset of the bindings (with its own bind group layout, see sort_points.ts).

struct MaskParams {
  // The number of points.
  count: u32,
  // The number of words of the mask (ceil(count / 32)).
  words: u32,
}

@group(0) @binding(0) var<uniform> params: MaskParams;
// The index of each sorted point in the given points (see out_order in sort.wgsl).
@group(0) @binding(1) var<storage, read> order: array<u32>;
// The mask in the order of the given points.
@group(0) @binding(2) var<storage, read> mask_in: array<u32>;
// The mask in the order of the points to compact.
@group(0) @binding(3) var<storage, read_write> mask: array<u32>;
// The offset of each word's first set point in the compacted points.
@group(0) @binding(4) var<storage, read_write> word_offsets: array<u32>;
// The number of set points of each block of 256 words, then the blocks' offsets.
@group(0) @binding(5) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(6) var<storage, read> in_x: array<f32>;
@group(0) @binding(7) var<storage, read> in_y: array<f32>;
@group(0) @binding(8) var<storage, read> in_category: array<u32>;
@group(0) @binding(9) var<storage, read_write> out_x: array<f32>;
@group(0) @binding(10) var<storage, read_write> out_y: array<f32>;
// Categories are packed 4 per u32 (8 bits each); out_category must be zeroed.
@group(0) @binding(11) var<storage, read_write> out_category: array<atomic<u32>>;

// Threads per row of 2D dispatches (256 workgroups of 256 threads, see dispatch2D).
const MASK_STRIDE: u32 = 65536;

// Reorders the mask into the sorted order of the points: bit p of the output is the given bit of point order[p]. One
// thread per output word (32 points), so no atomics are needed.
@compute @workgroup_size(256)
fn mask_gather(@builtin(global_invocation_id) id: vec3<u32>) {
  let word = id.y * MASK_STRIDE + id.x;
  let start = word * 32u;
  if (start >= params.count) {
    return;
  }
  let end = min(start + 32u, params.count);
  var bits = 0u;
  for (var p = start; p < end; p++) {
    let i = order[p];
    bits |= ((mask_in[i >> 5u] >> (i & 31u)) & 1u) << (p - start);
  }
  mask[word] = bits;
}

var<workgroup> wg_scan: array<u32, 256>;

/** The inclusive prefix sum of wg_scan (Hillis-Steele). Must be called in uniform control flow. */
fn scan_workgroup(li: u32) {
  for (var offset = 1u; offset < 256u; offset <<= 1u) {
    var v = wg_scan[li];
    if (li >= offset) {
      v += wg_scan[li - offset];
    }
    workgroupBarrier();
    wg_scan[li] = v;
    workgroupBarrier();
  }
}

// The exclusive prefix sums of the words' bit counts within each block of 256 words, and the blocks' totals.
@compute @workgroup_size(256)
fn compact_count(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let word = id.y * MASK_STRIDE + id.x;
  var n = 0u;
  if (word < params.words) {
    n = countOneBits(mask[word]);
  }
  wg_scan[li] = n;
  workgroupBarrier();
  scan_workgroup(li);
  if (word < params.words) {
    word_offsets[word] = wg_scan[li] - n;
  }
  if (li == 255u && (word >> 8u) < (params.words + 255u) / 256u) {
    block_sums[word >> 8u] = wg_scan[255];
  }
}

// The exclusive prefix sums of the blocks' totals, in place (one workgroup, 256 blocks at a time).
@compute @workgroup_size(256)
fn compact_blocks(@builtin(local_invocation_index) li: u32) {
  let blocks = (params.words + 255u) / 256u;
  var running = 0u;
  for (var start = 0u; start < blocks; start += 256u) {
    let b = start + li;
    var n = 0u;
    if (b < blocks) {
      n = block_sums[b];
    }
    wg_scan[li] = n;
    workgroupBarrier();
    scan_workgroup(li);
    if (b < blocks) {
      block_sums[b] = running + wg_scan[li] - n;
    }
    running += wg_scan[255];
    workgroupBarrier();
  }
}

// The offset of each word in the compacted points.
@compute @workgroup_size(256)
fn compact_offsets(@builtin(global_invocation_id) id: vec3<u32>) {
  let word = id.y * MASK_STRIDE + id.x;
  if (word >= params.words) {
    return;
  }
  word_offsets[word] += block_sums[word >> 8u];
}

// Copies each set point to its offset (in order: the offset of its word, plus the set points before it in the word).
@compute @workgroup_size(256)
fn compact_scatter(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.y * MASK_STRIDE + id.x;
  if (i >= params.count) {
    return;
  }
  let bits = mask[i >> 5u];
  let b = i & 31u;
  if (((bits >> b) & 1u) == 0u) {
    return;
  }
  let j = word_offsets[i >> 5u] + countOneBits(bits & ((1u << b) - 1u));
  out_x[j] = in_x[i];
  out_y[j] = in_y[i];
  let category = (in_category[i >> 2u] >> ((i & 3u) << 3u)) & 0xffu;
  if (category != 0u) {
    atomicOr(&out_category[j >> 2u], category << ((j & 3u) << 3u));
  }
}
