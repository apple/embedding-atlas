// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

enable f16;

struct Uniforms {
  count: u32,
  category_count: u32,
  framebuffer_width: i32,
  framebuffer_height: i32,
  density_width: i32,
  density_height: i32,
  gamma: f32,
  point_size: f32,
  point_alpha: f32,
  points_alpha: f32,
  density_scaler: f32,
  quantization_step: f32,
  density_alpha: f32,
  contours_alpha: f32,
  matrix: mat3x3<f32>,
  view_xy_scaler: vec2<f32>,
  // The gaussian kernel of the density: (sigma, radius, normalization, nearest-cell accumulation if > 0), in density
  // cells.
  kde: vec4<f32>,
  background_color: vec4<f32>,
  category_colors: array<vec4<f32>, 256>,
}

struct DownsampleUniforms {
  render_limit: u32,
  density_weight: f32,
  // The number of 4-category groups of the density (which may differ from the layer's categories).
  density_group_count: u32,
}

struct PointData {
  position: vec3<f32>,
  category: u32,
}

struct FragmentOutput {
  @location(0) color: vec4<f32>,
  @location(1) log1malpha: f32, // log(1 - alpha)
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@group(1) @binding(0) var<storage, read> x_buffer: array<f32>;
@group(1) @binding(1) var<storage, read> y_buffer: array<f32>;
@group(1) @binding(2) var<storage, read> category_buffer: array<u32>;

// Densities are stored with 4 categories packed per element (category c is in group c / 4, lane c % 4), in
// [group][y][x] order, so the blur processes 4 categories per thread and the density map reads 4 per load.
// count_buffer holds the fixed-point accumulated counts (as u32, 4 lanes per cell: [group][y][x][lane]).
// blur_swap_buffer holds the first (vertical) blur pass, density_buffer the final density.
@group(2) @binding(0) var<storage, read_write> count_buffer: array<atomic<u32>>;
@group(2) @binding(1) var<storage, read_write> density_buffer: array<vec4<f16>>;
@group(2) @binding(2) var<storage, read_write> blur_swap_buffer: array<vec4<f16>>;
// Read-only view of density_buffer, for the density map and downsampling.
@group(2) @binding(1) var<storage, read> density_buffer_read: array<vec4<f16>>;
// What the density map draws around each cell, CELL_INFO_SIZE u32s per cell (see density_cell_info).
@group(2) @binding(3) var<storage, read_write> cell_info: array<u32>;
@group(2) @binding(3) var<storage, read> cell_info_read: array<u32>;

@group(3) @binding(0) var framebuffer_sampler: sampler;
@group(3) @binding(1) var color_texture: texture_2d<f32>;
@group(3) @binding(2) var log1malpha_texture: texture_2d<f32>;

// Downsampling and culling (group 3 of the compute passes, see downsample.ts): the uniforms and 2 storage buffers.
@group(3) @binding(0) var<uniform> downsample_uniforms: DownsampleUniforms;
// [0..5): the indexed indirect draw arguments (index count = a chunk of points, instance count = chunks, first index,
// base vertex, first instance; see points_vs), then the COUNTER_* values.
@group(3) @binding(1) var<storage, read_write> downsample_counters: array<atomic<u32>>;
// The indices of the accepted points (the first `instance count` entries).
@group(3) @binding(2) var<storage, read_write> point_indices: array<u32>;

// Separate binding for vertex shader in downsampled draw pipeline
// Uses group 2 since the pipeline only needs groups 0, 1, 2
// (read-only access required by WebGPU for vertex shaders)
@group(2) @binding(0) var<storage, read> point_indices_read: array<u32>; // same as point_indices above
@group(2) @binding(1) var<storage, read> accepted_count_read: array<u32>; // downsample_counters

/** The category of a point (categories are packed 4 per u32). */
fn point_category(index: u32) -> u32 {
  return (category_buffer[index >> 2] >> ((index & 3) << 3)) & 0xff;
}

fn get_point(index: u32) -> PointData {
  var result: PointData;
  result.position = vec3(x_buffer[index], y_buffer[index], 1.0);
  if (uniforms.category_count > 1) {
    result.category = point_category(index);
  } else {
    result.category = 0;
  }
  return result;
}

// The fixed-point unit of the accumulated counts (one point): 256 keeps a cell's u32 count from wrapping below about
// 16.7M points in the cell.
const ACCUMULATE_UNIT: u32 = 256;
// The largest finite f16: densities are clamped to it when stored (a larger value would be stored as infinity).
const F16_MAX: f32 = 65504.0;

fn increment_count(x: i32, y: i32, category: u32, value: u32) {
  let width = uniforms.density_width;
  let height = uniforms.density_height;
  if (x < 0 || x >= width || y < 0 || y >= height || category >= uniforms.category_count || value == 0) {
    return;
  }
  let cell = (i32(category >> 2) * height + y) * width + x;
  atomicAdd(&count_buffer[cell * 4 + i32(category & 3)], value);
}

/** The number of 4-category groups. */
fn category_group_count() -> u32 {
  return (uniforms.category_count + 3) / 4;
}

@compute @workgroup_size(64, 1)
fn accumulate(@builtin(global_invocation_id) id: vec3<u32>) {
  let width = uniforms.density_width;
  let height = uniforms.density_height;
  let index = id.y * 4096 + id.x; // 4096 = 64 * 64
  if (index >= uniforms.count) { return; }
  let point = get_point(index);
  let pos = uniforms.matrix * point.position;
  let x = (pos.x + 1.0) / 2.0 * f32(width) - 0.5;
  let y = (pos.y + 1.0) / 2.0 * f32(height) - 0.5;
  if (uniforms.kde.w > 0.0) {
    // One cell (one atomic per point): for densities that are only used for downsampling, not drawn. It must be the
    // cell that `downsample_point` reads: the density only gets the vertical blur pass, so a point counted in another
    // column isn't in the density there.
    increment_count(i32(floor(x)), i32(floor(y)), point.category, ACCUMULATE_UNIT);
    return;
  }
  let ix = i32(x);
  let iy = i32(y);
  let tx = x - f32(ix);
  let ty = y - f32(iy);
  let w1: u32 = u32((1 - tx) * (1 - ty) * f32(ACCUMULATE_UNIT));
  let w2: u32 = u32(tx * (1 - ty) * f32(ACCUMULATE_UNIT));
  let w3: u32 = u32((1 - tx) * ty * f32(ACCUMULATE_UNIT));
  let w123 = w1 + w2 + w3;
  var w4: u32 = select(0, ACCUMULATE_UNIT - w123, w123 < ACCUMULATE_UNIT);
  increment_count(ix, iy, point.category, w1);
  increment_count(ix + 1, iy, point.category, w2);
  increment_count(ix, iy + 1, point.category, w3);
  increment_count(ix + 1, iy + 1, point.category, w4);
}

// =====================================================
// Draw Discrete Points
// =====================================================

// Points are drawn by area coverage: each pixel gets the fraction of its area covered by the point's footprint
// (times the point's opacity), so the total "ink" of a point doesn't depend on where it falls within a pixel, and
// changes continuously with its size and position (points don't pop while panning, and stay visible when smaller
// than a pixel). See `point_coverage` (and test/point_coverage.test.ts for a reference implementation).

struct PointsVertexOutput {
  @builtin(position) position: vec4<f32>,
  // The offset of the vertex from the point's center, in framebuffer pixels (interpolated: the pixel's offset).
  @location(0) offset: vec2<f32>,
  // The point's category. Points are geometry bound, so the vertex outputs are kept small: the color, the
  // footprint's radius, and the optical depth are computed in the fragment shader (see points_fs).
  @location(1) @interpolate(flat) category: u32,
}

/** The radius of a point's footprint (a disk of that area), in pixels, for the point size (the radius of the
 *  drawn disk's outer edge). Large points are disks of radius `size - 0.5` with a 1px antialiased edge, as before;
 *  below 1.5px, the radius shrinks smoothly (C1) to zero with the size. */
fn footprint_radius(size: f32) -> f32 {
  if (size >= 1.5) {
    return size - 0.5;
  }
  let s = max(size, 0.0);
  return s * s * (2.0 / 9.0) + s / 3.0;
}

/** The length of [x - 0.5, x + 0.5] ∩ [-h, h]. */
fn overlap_1d(x: f32, h: f32) -> f32 {
  return clamp(min(x + 0.5, h) - max(x - 0.5, -h), 0.0, 1.0);
}

/** The fraction of the pixel at `offset` (from the point's center) covered by a footprint of radius `re`.
 *  Small footprints are squares of the disk's area (exact area coverage, separable); larger ones are disks with
 *  a 1px ramp (normalized to the disk's area). The two are blended for radii in [1, 2] (the ramp sampled at
 *  pixel centers doesn't conserve the area of smaller disks). */
fn point_coverage(offset: vec2<f32>, re: f32) -> f32 {
  // re is uniform (the layer's point size), so only the needed coverage is computed.
  if (re >= 2.0) {
    return point_coverage_ramp(offset, re);
  }
  let square = point_coverage_square(offset, re);
  if (re <= 1.0) {
    return square;
  }
  return mix(square, point_coverage_ramp(offset, re), re - 1.0);
}

fn point_coverage_square(offset: vec2<f32>, re: f32) -> f32 {
  let h = 0.886226925 * re; // half the side of a square of area pi * re^2
  return overlap_1d(offset.x, h) * overlap_1d(offset.y, h);
}

fn point_coverage_ramp(offset: vec2<f32>, re: f32) -> f32 {
  return clamp(re + 0.5 - length(offset), 0.0, 1.0) * (re * re / (re * re + 1.0 / 12.0));
}

fn point_vertex(point: PointData, part: u32) -> PointsVertexOutput {
  let framebuffer_size = vec2(f32(uniforms.framebuffer_width), f32(uniforms.framebuffer_height));
  let dp = vec2<f32>(f32(part % 2), f32(part / 2)) * 2.0 - 1.0;
  let pos = uniforms.matrix * point.position;
  let re = footprint_radius(uniforms.point_size);
  // The footprint reaches pixels whose centers are within re + 0.5 of the point's center.
  let half_size = re + 0.5;
  var out: PointsVertexOutput;
  out.position = vec4<f32>(pos.xy + dp * half_size / framebuffer_size * 2.0, 0.0, 1.0);
  out.offset = dp * half_size;
  out.category = point.category;
  return out;
}

// Points are drawn in chunks of POINT_CHUNK points: an indexed draw (two triangles of 4 vertices per point, from a
// shared index buffer of one chunk), instanced over the chunks: GPUs handle many tiny (4-vertex) instances poorly,
// so this is much faster than an instance per point. Points beyond the count are degenerate. 16383 (not 16384) keeps
// the 16-bit indices below 0xffff, the primitive restart value (which some backends honor even for triangle lists).
const POINT_CHUNK: u32 = 16383;

fn degenerate_point() -> PointsVertexOutput {
  var out: PointsVertexOutput;
  out.position = vec4(2.0, 2.0, 0.0, 1.0);
  return out;
}

@vertex
fn points_vs(
  @builtin(instance_index) chunk: u32,
  @builtin(vertex_index) vertex: u32,
) -> PointsVertexOutput {
  let index = chunk * POINT_CHUNK + vertex / 4;
  if (index >= uniforms.count) {
    return degenerate_point();
  }
  return point_vertex(get_point(index), vertex % 4);
}

@fragment
fn points_fs(in: PointsVertexOutput) -> FragmentOutput {
  let color = uniforms.category_colors[in.category] * (uniforms.point_alpha * uniforms.points_alpha);
  let coverage = point_coverage(in.offset, footprint_radius(uniforms.point_size));
  var out: FragmentOutput;
  // Colors are weighted by coverage; opacity accumulates as optical depth -log(1 - alpha) (linear in coverage), so
  // a point spread over several pixels adds the same total as one covering a single pixel.
  out.color = color * coverage;
  out.log1malpha = log(max(1.0 - color.a, 1e-6)) * coverage;
  return out;
}

// =====================================================
// Draw Density Map
// =====================================================

struct DrawDensityMapVertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) texture_coord: vec2<f32>,
}

@vertex
fn draw_density_map_vs(
  @builtin(vertex_index) part: u32,
) -> DrawDensityMapVertexOutput {
  let framebuffer_size = vec2(f32(uniforms.framebuffer_width), f32(uniforms.framebuffer_height));
  let dp = vec2<f32>(f32(part % 2), f32(part / 2)) * 2.0 - 1.0;
  var out: DrawDensityMapVertexOutput;
  out.position = vec4(dp, 0.0, 1.0);
  out.texture_coord = (vec2(dp.x, dp.y) + 1.0) / 2.0 * framebuffer_size;
  return out;
}

/** The scaled density of 4 categories at a cell (zero outside the grid). */
fn density_cell(x: i32, y: i32, group: u32) -> vec4<f32> {
  let width = uniforms.density_width;
  let height = uniforms.density_height;
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return vec4(0.0);
  }
  let v = vec4<f32>(density_buffer_read[(i32(group) * height + y) * width + x]);
  return max(vec4(0.0), v * uniforms.density_scaler);
}

/** Linear interpolation within 3 consecutive cells: between a and b (i == 0) or b and c (i == 1). */
fn lerp3(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, i: i32, t: f32) -> vec4<f32> {
  return select(mix(a, b, t), mix(b, c, t), i == 1);
}

/** Lanes of the group that are actual categories (the last group may be partial). */
fn group_lane_mask(group: u32) -> vec4<f32> {
  let c = vec4<u32>(0, 1, 2, 3) + group * 4;
  return select(vec4(0.0), vec4(1.0), c < vec4(uniforms.category_count));
}

/** The colors of the 4 categories of a group. */
fn group_colors(group: u32) -> mat4x4<f32> {
  let c = min(vec4<u32>(0, 1, 2, 3) + group * 4, vec4(255u));
  return mat4x4(
    uniforms.category_colors[c.x], uniforms.category_colors[c.y],
    uniforms.category_colors[c.z], uniforms.category_colors[c.w],
  );
}

struct DensityMapAccumulator {
  color: vec4<f32>,
  log1malpha: f32,
}

/** Add the 4 categories of a group, each with its color scaled by the alpha in the lane. */
fn accumulate_group(acc: ptr<function, DensityMapAccumulator>, colors: mat4x4<f32>, alpha: vec4<f32>, mask: vec4<f32>) {
  let a = alpha * mask;
  (*acc).color += colors * a;
  let ca = vec4(colors[0].a, colors[1].a, colors[2].a, colors[3].a) * a;
  (*acc).log1malpha += dot(log(1.0 - ca), vec4(1.0));
}

/** The bit of a group in the active group masks (groups beyond 31 share the last bit). */
fn group_bit(group: u32) -> u32 {
  return 1u << min(group, 31u);
}

// For each density cell, from the 3x3 block of cells around it (the cells the density map uses at the pixels whose
// block is centered on the cell, see draw_density_map_fs):
// - [0] the active groups: the groups with a density at or above the first level. The density map draws nothing for
//   the other groups.
// - [1] the flat groups (of the first FLAT_GROUPS groups): the active groups whose block is within one level in every
//   lane. The density map's samples are interpolated between the cells, so they're all in that level: there are no
//   contours, and the fill is the level.
// - [2..6) the levels of the flat groups, 4 bits per category (FLAT_SATURATED: at least the level of alpha 1).
const CELL_INFO_SIZE: u32 = 6;
const FLAT_GROUPS: u32 = 8;
const FLAT_SATURATED: u32 = 15;

@compute @workgroup_size(64, 1, 1)
fn density_cell_info(@builtin(global_invocation_id) id: vec3<u32>) {
  let width = uniforms.density_width;
  let height = uniforms.density_height;
  let x = i32(id.x);
  let y = i32(id.y);
  if (x >= width || y >= height) { return; }
  let q = uniforms.quantization_step;
  var active_bits: u32 = 0;
  var flat: u32 = 0;
  var levels = vec4<u32>(0);
  let groups = category_group_count();
  for (var g: u32 = 0; g < groups; g++) {
    var m = vec4(0.0);
    var n = vec4(1e30);
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let c = density_cell(x + dx, y + dy, g);
        m = max(m, c);
        n = min(n, c);
      }
    }
    if (any(m >= vec4(q))) {
      active_bits |= group_bit(g);
      let lo = floor(n / q);
      let saturated = lo >= vec4(f32(FLAT_SATURATED));
      // Levels from FLAT_SATURATED are stored as FLAT_SATURATED, so they must have alpha 1.
      if (g < FLAT_GROUPS && all(lo == floor(m / q)) && all(!saturated | (lo * q >= vec4(1.0)))) {
        flat |= 1u << g;
        let l = vec4<u32>(select(lo, vec4(f32(FLAT_SATURATED)), saturated));
        levels[g >> 1] |= (l.x | (l.y << 4) | (l.z << 8) | (l.w << 12)) << ((g & 1) * 16);
      }
    }
  }
  let o = u32(y * width + x) * CELL_INFO_SIZE;
  cell_info[o] = active_bits;
  cell_info[o + 1] = flat;
  cell_info[o + 2] = levels.x;
  cell_info[o + 3] = levels.y;
  cell_info[o + 4] = levels.z;
  cell_info[o + 5] = levels.w;
}

struct CellInfo {
  active_bits: u32,
  flat: u32,
  levels: vec4<u32>,
}

/** The cell info of the 3x3 block of cells centered at (x, y) (all groups active and none flat outside the grid). */
fn cell_info_at(x: i32, y: i32) -> CellInfo {
  if (x < 0 || x >= uniforms.density_width || y < 0 || y >= uniforms.density_height) {
    return CellInfo(0xffffffffu, 0u, vec4<u32>(0));
  }
  let o = u32(y * uniforms.density_width + x) * CELL_INFO_SIZE;
  return CellInfo(
    cell_info_read[o],
    cell_info_read[o + 1],
    vec4(cell_info_read[o + 2], cell_info_read[o + 3], cell_info_read[o + 4], cell_info_read[o + 5]),
  );
}

// The density map is the bilinear interpolation of the density grid at the pixel, quantized into
// `quantization_step` levels, plus contours: the Sobel gradient of the quantized levels at the pixel and its 8
// neighbors (1 framebuffer pixel apart). The density grid is 4x coarser than the framebuffer (densityPixelRatio), so
// the 9 samples (at most 0.25 cells apart) fall within a 3x3 block of cells: each group of 4 categories is loaded once
// (9 loads) and the 9 bilinear samples are interpolated from registers.
@fragment
fn draw_density_map_fs(in: DrawDensityMapVertexOutput) -> FragmentOutput {
  let fb = vec2(f32(uniforms.framebuffer_width), f32(uniforms.framebuffer_height));
  let dsize = vec2(f32(uniforms.density_width), f32(uniforms.density_height));
  let q = uniforms.quantization_step;
  let with_contours = uniforms.contours_alpha > 0.0;

  // Sample locations in grid coordinates (x - 1, x, x + 1; y - 1, y, y + 1).
  let px = (vec3(-1.0, 0.0, 1.0) + in.texture_coord.x) / fb.x * dsize.x - 0.5;
  let py = (vec3(-1.0, 0.0, 1.0) + in.texture_coord.y) / fb.y * dsize.y - 0.5;
  // Without contours only the center sample is needed (a 2x2 block from the center's cell).
  let base = select(vec2<i32>(i32(floor(px.y)), i32(floor(py.y))), vec2<i32>(i32(floor(px.x)), i32(floor(py.x))), with_contours);
  let ix = vec3<i32>(floor(px)) - base.x;
  let iy = vec3<i32>(floor(py)) - base.y;
  let tx = fract(px);
  let ty = fract(py);

  var acc: DensityMapAccumulator;
  acc.color = vec4(0.0);
  acc.log1malpha = 0.0;

  // The cells used below are within the 3x3 block centered at base + 1.
  let info = cell_info_at(base.x + 1, base.y + 1);
  let groups = category_group_count();
  for (var g: u32 = 0; g < groups; g++) {
    if ((info.active_bits & group_bit(g)) == 0) {
      continue;
    }
    if (g < FLAT_GROUPS && (info.flat & (1u << g)) != 0) {
      // All samples are in one level (see density_cell_info): no contours, and the fill is the level.
      let bits = (info.levels[g >> 1] >> ((g & 1) * 16)) & 0xffffu;
      let level = vec4<f32>(vec4<u32>(bits & 15, (bits >> 4) & 15, (bits >> 8) & 15, bits >> 12));
      if (any(level > vec4(0.0))) {
        let alpha = select(min(vec4(1.0), level * q), vec4(1.0), level == vec4(f32(FLAT_SATURATED)));
        accumulate_group(&acc, group_colors(g), alpha * uniforms.density_alpha, group_lane_mask(g));
      }
      continue;
    }
    if (!with_contours) {
      let c00 = density_cell(base.x, base.y, g);
      let c10 = density_cell(base.x + 1, base.y, g);
      let c01 = density_cell(base.x, base.y + 1, g);
      let c11 = density_cell(base.x + 1, base.y + 1, g);
      // Below the first level everywhere: nothing is drawn (see below).
      if (all(max(max(c00, c10), max(c01, c11)) < vec4(q))) {
        continue;
      }
      let density = mix(mix(c00, c10, tx.y), mix(c01, c11, tx.y), ty.y);
      let alpha = min(vec4(1.0), floor(density / q) * q) * uniforms.density_alpha;
      accumulate_group(&acc, group_colors(g), alpha, group_lane_mask(g));
      continue;
    }

    // 3x3 cells: c<column><row>.
    let c00 = density_cell(base.x, base.y, g);
    let c10 = density_cell(base.x + 1, base.y, g);
    let c20 = density_cell(base.x + 2, base.y, g);
    let c01 = density_cell(base.x, base.y + 1, g);
    let c11 = density_cell(base.x + 1, base.y + 1, g);
    let c21 = density_cell(base.x + 2, base.y + 1, g);
    let c02 = density_cell(base.x, base.y + 2, g);
    let c12 = density_cell(base.x + 1, base.y + 2, g);
    let c22 = density_cell(base.x + 2, base.y + 2, g);
    let cmax = max(max(max(c00, c10), max(c20, c01)), max(max(c11, c21), max(max(c02, c12), c22)));
    let cmin = min(min(min(c00, c10), min(c20, c01)), min(min(c11, c21), min(min(c02, c12), c22)));
    let colors = group_colors(g);
    let mask = group_lane_mask(g);
    // The samples are interpolated between the cells, so they are within [cmin, cmax]. If that range is within one
    // level (in every lane), so are all the samples: the gradient is zero (no contours), and the fill is the level.
    let level = floor(cmin / q);
    if (all(level == floor(cmax / q))) {
      // (Level 0 everywhere adds nothing.)
      if (any(level > vec4(0.0))) {
        accumulate_group(&acc, colors, min(vec4(1.0), level * q) * uniforms.density_alpha, mask);
      }
      continue;
    }

    // Horizontal interpolation of each cell row at the 3 sample columns: h<row>_<sample column>.
    let h0_0 = lerp3(c00, c10, c20, ix.x, tx.x);
    let h0_1 = lerp3(c00, c10, c20, ix.y, tx.y);
    let h0_2 = lerp3(c00, c10, c20, ix.z, tx.z);
    let h1_0 = lerp3(c01, c11, c21, ix.x, tx.x);
    let h1_1 = lerp3(c01, c11, c21, ix.y, tx.y);
    let h1_2 = lerp3(c01, c11, c21, ix.z, tx.z);
    let h2_0 = lerp3(c02, c12, c22, ix.x, tx.x);
    let h2_1 = lerp3(c02, c12, c22, ix.y, tx.y);
    let h2_2 = lerp3(c02, c12, c22, ix.z, tx.z);
    // Vertical interpolation: v<sample column><sample row>, numbered 1-3 (as in the Sobel kernel below).
    let v11 = lerp3(h0_0, h1_0, h2_0, iy.x, ty.x);
    let v12 = lerp3(h0_0, h1_0, h2_0, iy.y, ty.y);
    let v13 = lerp3(h0_0, h1_0, h2_0, iy.z, ty.z);
    let v21 = lerp3(h0_1, h1_1, h2_1, iy.x, ty.x);
    let v22 = lerp3(h0_1, h1_1, h2_1, iy.y, ty.y);
    let v23 = lerp3(h0_1, h1_1, h2_1, iy.z, ty.z);
    let v31 = lerp3(h0_2, h1_2, h2_2, iy.x, ty.x);
    let v32 = lerp3(h0_2, h1_2, h2_2, iy.y, ty.y);
    let v33 = lerp3(h0_2, h1_2, h2_2, iy.z, ty.z);

    let fill_alpha = min(vec4(1.0), floor(v22 / q) * q) * uniforms.density_alpha;
    accumulate_group(&acc, colors, fill_alpha, mask);

    let l11 = floor(clamp(v11, vec4(0.0), vec4(1.0)) / q);
    let l12 = floor(clamp(v12, vec4(0.0), vec4(1.0)) / q);
    let l13 = floor(clamp(v13, vec4(0.0), vec4(1.0)) / q);
    let l21 = floor(clamp(v21, vec4(0.0), vec4(1.0)) / q);
    let l23 = floor(clamp(v23, vec4(0.0), vec4(1.0)) / q);
    let l31 = floor(clamp(v31, vec4(0.0), vec4(1.0)) / q);
    let l32 = floor(clamp(v32, vec4(0.0), vec4(1.0)) / q);
    let l33 = floor(clamp(v33, vec4(0.0), vec4(1.0)) / q);
    let gx = l11 + l12 * 2.0 + l13 - l31 - l32 * 2.0 - l33;
    let gy = l11 + l21 * 2.0 + l31 - l13 - l23 * 2.0 - l33;
    let contour_alpha = clamp(sqrt(gx * gx + gy * gy) * 0.2, vec4(0.0), vec4(1.0)) * uniforms.contours_alpha;
    accumulate_group(&acc, colors, contour_alpha, mask);
  }

  var out: FragmentOutput;
  out.color = acc.color;
  out.log1malpha = acc.log1malpha;
  return out;
}

// =====================================================
// Gamma Correction
// =====================================================

struct GammaCorrectionVertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) texture_coord: vec2<f32>,
}

@vertex
fn gamma_correction_vs(
  @builtin(vertex_index) part: u32,
) -> GammaCorrectionVertexOutput {
  let dp = vec2<f32>(f32(part % 2), f32(part / 2)) * 2.0 - 1.0;
  var out: GammaCorrectionVertexOutput;
  out.position = vec4(dp * uniforms.view_xy_scaler, 0.0, 1.0);
  out.texture_coord = (vec2(dp.x, -dp.y) + 1.0) / 2.0;
  return out;
}

@fragment
fn gamma_correction_fs(in: GammaCorrectionVertexOutput) -> @location(0) vec4<f32> {
  let sum_color = textureSample(color_texture, framebuffer_sampler, in.texture_coord);
  let sum_log_one_minus_alpha = textureSample(log1malpha_texture, framebuffer_sampler, in.texture_coord).r;
  var color: vec4<f32>;
  if (sum_color.a > 0.0) {
    color = sum_color / sum_color.a * (1.0 - exp(sum_log_one_minus_alpha));
    color = color + uniforms.background_color * (1 - color.a);
  } else {
    color = uniforms.background_color;
  }
  let rgb = pow(color.rgb, vec3(1.0 / uniforms.gamma));
  return vec4(rgb, 1.0);
}

// =====================================================
// Gaussian Blur
// =====================================================

// The gaussian blur is a separable convolution: vertical (count_buffer -> blur_swap_buffer), then horizontal
// (blur_swap_buffer -> density_buffer), with a gaussian kernel truncated at `radius` (4 sigma) and normalized to sum
// to 1, and zero outside the grid. Each thread computes BLUR_OUTPUTS cells of a group of 4 categories (filtered
// together as vec4s), independently of the other threads, so the whole grid is blurred in parallel.

// The accumulated counts, read as plain u32s (the blur doesn't need atomics). Aliases count_buffer.
@group(2) @binding(0) var<storage, read_write> count_buffer_u32: array<vec4<u32>>;

// The kernel weights for offsets -(MAX_KDE_RADIUS + 7)..(MAX_KDE_RADIUS + 7), zero beyond the radius, computed once
// per workgroup (the radius is at most MAX_KDE_RADIUS). The padding lets the blur look up the weights of 8 outputs
// with constant offsets and no bounds checks.
const MAX_KDE_RADIUS: i32 = 255;
const KDE_PAD: i32 = MAX_KDE_RADIUS + 7;
var<workgroup> kde_weights: array<f32, 525>; // 2 * KDE_PAD + 1

fn init_kde_weights(local_index: u32) {
  let sigma = uniforms.kde.x;
  let radius = i32(uniforms.kde.y);
  for (var i = i32(local_index); i <= 2 * KDE_PAD; i += 64) {
    let k = i - KDE_PAD;
    kde_weights[i] = select(0.0, exp(-f32(k * k) / (2.0 * sigma * sigma)) * uniforms.kde.z, abs(k) <= radius);
  }
  workgroupBarrier();
}

// Each thread computes 8 consecutive cells along the blur's axis, from a window of 8 + 2 * radius inputs: each input is
// loaded once and added to the outputs it contributes to (accumulators in registers, so the loop is written out).
const BLUR_OUTPUTS: i32 = 8;

struct BlurAccumulator {
  a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>, a3: vec4<f32>,
  a4: vec4<f32>, a5: vec4<f32>, a6: vec4<f32>, a7: vec4<f32>,
}

/** Add input v at position j (relative to the first output, within [-radius, 7 + radius]) to the outputs. */
fn blur_add(acc: ptr<function, BlurAccumulator>, v: vec4<f32>, j: i32) {
  let b = j + KDE_PAD;
  (*acc).a0 += v * kde_weights[b];
  (*acc).a1 += v * kde_weights[b - 1];
  (*acc).a2 += v * kde_weights[b - 2];
  (*acc).a3 += v * kde_weights[b - 3];
  (*acc).a4 += v * kde_weights[b - 4];
  (*acc).a5 += v * kde_weights[b - 5];
  (*acc).a6 += v * kde_weights[b - 6];
  (*acc).a7 += v * kde_weights[b - 7];
}

fn blur_output(acc: BlurAccumulator, t: i32) -> vec4<f32> {
  switch (t) {
    case 0: { return acc.a0; }
    case 1: { return acc.a1; }
    case 2: { return acc.a2; }
    case 3: { return acc.a3; }
    case 4: { return acc.a4; }
    case 5: { return acc.a5; }
    case 6: { return acc.a6; }
    default: { return acc.a7; }
  }
}

@compute @workgroup_size(64, 1, 1)
fn gaussian_blur_stage_1(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  init_kde_weights(li);
  let width = uniforms.density_width;
  let height = uniforms.density_height;
  let x = i32(id.x);
  let y0 = i32(id.y) * BLUR_OUTPUTS;
  if (x >= width || y0 >= height) { return; }
  let group_offset = i32(id.z) * width * height;
  let radius = i32(uniforms.kde.y);
  var acc: BlurAccumulator;
  let j0 = max(0, y0 - radius);
  let j1 = min(height - 1, y0 + BLUR_OUTPUTS - 1 + radius);
  for (var j = j0; j <= j1; j++) {
    blur_add(&acc, vec4<f32>(count_buffer_u32[group_offset + j * width + x]), j - y0);
  }
  for (var t = 0; t < BLUR_OUTPUTS; t++) {
    if (y0 + t < height) {
      blur_swap_buffer[group_offset + (y0 + t) * width + x] = vec4<f16>(min(blur_output(acc, t) / f32(ACCUMULATE_UNIT), vec4(F16_MAX)));
    }
  }
}

@compute @workgroup_size(64, 1, 1)
fn gaussian_blur_stage_2(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  init_kde_weights(li);
  let width = uniforms.density_width;
  let height = uniforms.density_height;
  let x0 = i32(id.x) * BLUR_OUTPUTS;
  let y = i32(id.y);
  if (x0 >= width || y >= height) { return; }
  let row_offset = (i32(id.z) * height + y) * width;
  let radius = i32(uniforms.kde.y);
  var acc: BlurAccumulator;
  let j0 = max(0, x0 - radius);
  let j1 = min(width - 1, x0 + BLUR_OUTPUTS - 1 + radius);
  for (var j = j0; j <= j1; j++) {
    blur_add(&acc, vec4<f32>(blur_swap_buffer[row_offset + j]), j - x0);
  }
  for (var t = 0; t < BLUR_OUTPUTS; t++) {
    if (x0 + t < width) {
      density_buffer[row_offset + x0 + t] = vec4<f16>(min(blur_output(acc, t), vec4(F16_MAX)));
    }
  }
}

// =====================================================
// Downsampling: PCG hash for deterministic randomness
// =====================================================

fn pcg_hash(input: u32) -> u32 {
  var state = input * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

/** A seed for a point, from its coordinates and category. Not from its index: points are reordered (arbitrarily within
 *  a cell) each time they're uploaded, see sort.wgsl, and the sample would change. Points at the same position with
 *  different categories are sampled independently (points with the same position and category look the same). */
fn point_seed(index: u32) -> u32 {
  let category = point_category(index);
  return pcg_hash(bitcast<u32>(x_buffer[index]) ^ pcg_hash(bitcast<u32>(y_buffer[index]) ^ pcg_hash(category)));
}

fn random_float(seed: u32) -> f32 {
  return f32(pcg_hash(seed)) / 4294967295.0;
}

// =====================================================
// Downsampling
// =====================================================
// Pass 1 counts the visible points and finds their max density; pass 2 accepts visible points (all of them if
// there are at most render_limit, otherwise with a probability based on their density) and appends the accepted
// points to point_indices, which are drawn with an indirect draw (so rejected points cost nothing to draw).
// Uses 2D dispatch for large point counts: 256 workgroups * 256 threads = 65536 threads per row.

const DOWNSAMPLE_STRIDE: u32 = 65536u;
// The indices of downsample_counters after the indirect draw arguments ([1] is the draw's instance count: the chunks).
const COUNTER_CHUNKS: u32 = 1;
const COUNTER_VISIBLE: u32 = 5;
// The max density of the visible points, in fixed point.
const COUNTER_MAX_DENSITY: u32 = 6;
const COUNTER_ACCEPTED: u32 = 7;
// The seed of the sampling (fixed, so the same points are accepted in every frame).
const SAMPLE_SEED: u32 = 42u;

struct DownsamplePoint {
  visible: bool,
  density: f32,
}

/** Whether the point is in the viewport, and the (total) density at its location. */
fn downsample_point(index: u32) -> DownsamplePoint {
  var result: DownsamplePoint;
  result.visible = false;
  result.density = 0.0;
  if (index >= uniforms.count) {
    return result;
  }
  let pos = uniforms.matrix * get_point(index).position;
  if (!(pos.x >= -1.0 && pos.x <= 1.0 && pos.y >= -1.0 && pos.y <= 1.0)) {
    return result;
  }
  result.visible = true;
  let width = uniforms.density_width;
  let height = uniforms.density_height;
  let ix = clamp(i32((pos.x + 1.0) / 2.0 * f32(width) - 0.5), 0, width - 1);
  let iy = clamp(i32((pos.y + 1.0) / 2.0 * f32(height) - 0.5), 0, height - 1);
  var density: f32 = 0.0;
  for (var g: u32 = 0; g < downsample_uniforms.density_group_count; g++) {
    density += dot(vec4<f32>(density_buffer_read[(i32(g) * height + iy) * width + ix]), vec4(1.0));
  }
  // Add a small epsilon so visible points have a positive density.
  result.density = min(max(density, 0.0001), 65535.0);
  return result;
}

/** Reserve n slots of point_indices (returns the first), and update the number of chunks to draw. */
fn append_points(n: u32) -> u32 {
  let base = atomicAdd(&downsample_counters[COUNTER_ACCEPTED], n);
  atomicMax(&downsample_counters[COUNTER_CHUNKS], (base + n + POINT_CHUNK - 1) / POINT_CHUNK);
  return base;
}

var<workgroup> wg_count: atomic<u32>;
var<workgroup> wg_max: atomic<u32>;
var<workgroup> wg_base: u32;
var<workgroup> wg_counters: vec2<u32>;

/** Append the accepted points of the workgroup to point_indices: reserve a range for the workgroup, then write within
 *  it. Must be called in uniform control flow (it has a barrier). */
fn append_to_workgroup(accepted: bool, index: u32, li: u32) {
  var slot: u32 = 0;
  if (accepted) {
    slot = atomicAdd(&wg_count, 1u);
  }
  workgroupBarrier();
  if (li == 0) {
    let n = atomicLoad(&wg_count);
    // (Not `select`, which evaluates both arguments: workgroups without accepted points skip the global atomics.)
    var base = 0u;
    if (n > 0) {
      base = append_points(n);
    }
    wg_base = base;
  }
  let base = workgroupUniformLoad(&wg_base);
  if (accepted) {
    point_indices[base + slot] = index;
  }
}

@compute @workgroup_size(256)
fn downsample_viewport_cull(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let p = downsample_point(id.y * DOWNSAMPLE_STRIDE + id.x);
  // Reduce within the workgroup, then update the global counters once per workgroup.
  if (p.visible) {
    atomicAdd(&wg_count, 1u);
    atomicMax(&wg_max, u32(p.density * 65536.0));
  }
  workgroupBarrier();
  if (li == 0) {
    let n = atomicLoad(&wg_count);
    if (n > 0) {
      atomicAdd(&downsample_counters[COUNTER_VISIBLE], n);
      atomicMax(&downsample_counters[COUNTER_MAX_DENSITY], atomicLoad(&wg_max));
    }
  }
}

@compute @workgroup_size(256)
fn downsample_density_sample(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let index = id.y * DOWNSAMPLE_STRIDE + id.x;
  let p = downsample_point(index);

  // The counters of the first pass, loaded once per workgroup (atomic loads of the same address by every thread are
  // slow).
  if (li == 0) {
    wg_counters = vec2(
      atomicLoad(&downsample_counters[COUNTER_VISIBLE]),
      atomicLoad(&downsample_counters[COUNTER_MAX_DENSITY]),
    );
  }
  let counters = workgroupUniformLoad(&wg_counters);
  var accepted = p.visible;
  let visible_count = counters.x;
  let render_limit = downsample_uniforms.render_limit;
  // If the visible points are within the limit, accept all of them.
  if (accepted && visible_count > render_limit) {
    let max_density = f32(counters.y) / 65536.0;
    // Base acceptance rate
    let base_rate = f32(render_limit) / f32(visible_count);
    // Inverse density weighting: sparse areas get higher probability
    let normalized_density = select(0.0, p.density / max_density, max_density > 0.0001);
    let inverse_weight = 1.0 / (1.0 + normalized_density * downsample_uniforms.density_weight);
    // Final probability (scaled by ~2 to compensate for the average inverse_weight)
    let final_prob = min(1.0, base_rate * inverse_weight * 2.0);
    // Deterministic random for frame stability, from the point (see point_seed).
    let rand = random_float(point_seed(index) ^ SAMPLE_SEED);
    accepted = rand < final_prob;
  }
  append_to_workgroup(accepted, index, li);
}

// Culling (without downsampling): append the points whose footprint overlaps the framebuffer to point_indices (drawn with an
// indirect draw, so points outside the viewport cost nothing to draw).
@compute @workgroup_size(256)
fn points_cull(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let index = id.y * DOWNSAMPLE_STRIDE + id.x;
  var visible = false;
  if (index < uniforms.count) {
    let pos = uniforms.matrix * get_point(index).position;
    let framebuffer_size = vec2(f32(uniforms.framebuffer_width), f32(uniforms.framebuffer_height));
    let extent = 1.0 + (footprint_radius(uniforms.point_size) + 0.5) * 2.0 / framebuffer_size;
    visible = all(abs(pos.xy) <= extent);
  }
  append_to_workgroup(visible, index, li);
}

// =====================================================
// Draw points accepted by culling or downsampling
// =====================================================

@vertex
fn points_downsampled_vs(
  @builtin(instance_index) chunk: u32,
  @builtin(vertex_index) vertex: u32,
) -> PointsVertexOutput {
  let slot = chunk * POINT_CHUNK + vertex / 4;
  if (slot >= accepted_count_read[COUNTER_ACCEPTED]) {
    return degenerate_point();
  }
  return point_vertex(get_point(point_indices_read[slot]), vertex % 4);
}
