// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { Dataflow, DataflowNode, DataflowValue } from "@embedding-atlas/utils";

import { defaultCategoryColors, parseColorNormalizedRgb } from "../colors.js";
import {
  matrix3_inverse,
  matrix3_matrix_mul_matrix,
  matrix3_vector_mul_matrix,
  type Matrix3,
  type Vector2,
  type Vector4,
} from "../matrix.js";
import type { Point, ViewportState } from "../utils.js";
import { Viewport } from "../viewport_utils.js";
import {
  makeSortPipelines,
  SORT_GRID,
  maskWords,
  compactPoints,
  uploadPoints,
  uploadSortedPoints,
  type PointGrid,
  type SortedPointBuffers,
  type SortPipelines,
} from "./sort_points.js";
import { makeModuleUniforms, type ModuleUniforms } from "./uniforms.js";
import { gpuBuffer } from "./utils.js";

import { makeAccumulateCommand } from "./accumulate.js";
import { makeBindGroupLayouts, makeBindGroups, type BindGroupLayouts } from "./bind_groups.js";
import { makeDownsampleCommand, makeDownsampleResources } from "./downsample.js";
import { makeDrawDensityMapCommand } from "./draw_density_map.js";
import { beginLayerPass, makeFramebufferTextures, type FramebufferTextures } from "./framebuffer.js";
import { makeChunkIndexBuffer, makeDrawPointsCommand, makeDrawPointsDownsampledCommand } from "./draw_points.js";
import { makeGammaCorrectionCommand } from "./gamma_correction.js";
import { makeGaussianBlurCommand } from "./gaussian_blur.js";
import { kdeConfig } from "./kde_config.js";

import programCode from "./program.wgsl?raw";

/** A data source (point coordinates and categories) uploaded to the GPU. Sources can be shared by multiple layers. */
export interface RendererSource {
  x: Float32Array<ArrayBuffer>;
  y: Float32Array<ArrayBuffer>;
  category: Uint8Array<ArrayBuffer> | null;
  /** The points to draw, as a bitset (bit i % 32 of word i / 32 for point i), or null (or absent) to draw all of them.
   *  Changing the mask doesn't upload the points again: it's applied on the GPU. */
  mask?: Uint32Array | null;
}

/** A layer drawn by the renderer. */
export interface RendererLayer {
  /** A unique key for the layer. GPU resources are reused across updates with the same key. */
  key: string;
  type: "points" | "density";
  /** The key of the source in `EmbeddingRendererProps.sources`. */
  source: string;

  categoryCount: number;
  categoryColors: string[] | null;

  pointSize: number;
  pointAlpha: number;
  pointsAlpha: number;

  densityScaler: number;
  densityQuantizationStep: number;
  densityAlpha: number;
  contoursAlpha: number;

  /** Approximate maximum points to render. null/Infinity = no limit. */
  downsampleMaxPoints: number | null;
  /** Density weight for downsampling (0-10). */
  downsampleDensityWeight: number;
}

export interface EmbeddingRendererProps {
  colorScheme: "light" | "dark";

  viewportX: number;
  viewportY: number;
  viewportScale: number;

  densityBandwidth: number;

  gamma: number;
  width: number;
  height: number;

  sources: Record<string, RendererSource>;
  layers: RendererLayer[];
}

export interface DensityMap {
  data: Float32Array;
  width: number;
  height: number;
  coordinateAtPixel: (x: number, y: number) => Point;
}

interface SourceState {
  df: Dataflow;
  inputs: DataInputs;
  buffers: DataBuffers;
  /** The grid of the points (from sorting them, see sort_points.ts), to estimate how many are in the viewport.
   *  Null until the GPU has computed it. */
  grid: { value: PointGrid | null };
}

/** An upper bound of the fraction of points within `margin` of the clip space viewport ([-1, 1]^2), with the given
 *  data to clip space matrix (scale and translation): the points in the grid cells overlapping the viewport.
 *  The last result of each grid is cached (it's used several times per frame with the same arguments). */
function visibleFraction(grid: PointGrid, matrix: Matrix3, margin: number): number {
  if (grid.total == 0) {
    return 0;
  }
  let [sx, , , , sy, , tx, ty] = matrix;
  let cached = visibleFractionCache.get(grid);
  if (
    cached != null &&
    cached.sx == sx &&
    cached.sy == sy &&
    cached.tx == tx &&
    cached.ty == ty &&
    cached.margin == margin
  ) {
    return cached.value;
  }
  // The visible cells along each axis (cells are closed intervals: the last cell includes the max).
  let visibleCells = (v0: number, v1: number, s: number, t: number): boolean[] => {
    let size = (v1 - v0) / SORT_GRID;
    let result: boolean[] = [];
    for (let i = 0; i < SORT_GRID; i++) {
      let a = (v0 + i * size) * s + t;
      let b = (v0 + (i + 1) * size) * s + t;
      result.push(!(Math.max(a, b) < -1 - margin || Math.min(a, b) > 1 + margin));
    }
    return result;
  };
  let columns = visibleCells(grid.x0, grid.x1, sx, tx);
  let rows = visibleCells(grid.y0, grid.y1, sy, ty);
  let visible = 0;
  for (let cy = 0; cy < SORT_GRID; cy++) {
    if (!rows[cy]) {
      continue;
    }
    for (let cx = 0; cx < SORT_GRID; cx++) {
      if (columns[cx]) {
        visible += grid.counts[cy * SORT_GRID + cx];
      }
    }
  }
  let value = visible / grid.total;
  visibleFractionCache.set(grid, { sx, sy, tx, ty, margin, value });
  return value;
}

const visibleFractionCache = new WeakMap<
  PointGrid,
  { sx: number; sy: number; tx: number; ty: number; margin: number; value: number }
>();

/** The shared density of a source with a given number of categories. */
interface DensityState {
  df: Dataflow;
  /** Whether any layer may need the density (see layerMayNeedDensity). If not, the buffers are not allocated. */
  enabled: DataflowValue<boolean>;
  /** The number of categories of the density. */
  categoryCount: number;
  buffers: DensityBuffers;
  encode: DataflowNode<(encoder: GPUCommandEncoder, frame: FrameParameters) => void>;
}

interface LayerState {
  type: RendererLayer["type"];
  source: SourceState;
  density: DensityState;
  df: Dataflow;
  inputs: LayerInputs;
  encode: DataflowNode<LayerEncoder>;
}

export class EmbeddingRenderer {
  readonly props: EmbeddingRendererProps;

  private viewport: Viewport;
  private df: Dataflow;
  private device: DataflowNode<GPUDevice>;
  private module: DataflowNode<GPUShaderModule>;
  private sortPipelines: DataflowNode<SortPipelines>;
  private context: GPUCanvasContext;
  private frame: FrameResources;
  private sources: Map<string, SourceState> = new Map();
  private layers: Map<string, LayerState> = new Map();
  /** Shared densities, keyed by source and category count. */
  private densities: Map<string, DensityState> = new Map();

  constructor(context: GPUCanvasContext, device: GPUDevice, format: GPUTextureFormat, width: number, height: number) {
    this.context = context;

    this.props = {
      colorScheme: "light",

      viewportX: 0,
      viewportY: 0,
      viewportScale: 1,

      densityBandwidth: 20,

      gamma: 2.2,
      width: width,
      height: height,

      sources: {},
      layers: [],
    };

    this.viewport = new Viewport({ x: 0, y: 0, scale: 1 }, width, height);

    this.df = new Dataflow();
    let df = this.df;
    this.device = df.value(device);
    this.module = df.derive([this.device], (device) => device.createShaderModule({ code: programCode }));
    this.sortPipelines = df.derive([this.device], makeSortPipelines);
    this.frame = makeFrameResources(df, this.device, this.module, format, {
      width: df.value(width),
      height: df.value(height),
      densityBandwidth: df.value(this.props.densityBandwidth),
    });
  }

  /** Set renderer props. Returns true if a render is needed. */
  setProps(newProps: Partial<EmbeddingRendererProps>): boolean {
    let needsRender = false;
    let key: keyof EmbeddingRendererProps;
    for (key in newProps) {
      let value = newProps[key];
      if (key == "sources") {
        if (sourcesEqual(value as any, this.props.sources)) {
          continue;
        }
      } else if (key == "layers") {
        if (layersEqual(value as any, this.props.layers)) {
          continue;
        }
      } else if (value === this.props[key]) {
        continue;
      }
      (this.props as any)[key] = value;
      needsRender = true;
    }
    this.viewport.update(
      { x: this.props.viewportX, y: this.props.viewportY, scale: this.props.viewportScale },
      this.props.width,
      this.props.height,
    );
    this.frame.inputs.width.value = this.props.width;
    this.frame.inputs.height.value = this.props.height;
    this.frame.inputs.densityBandwidth.value = this.props.densityBandwidth;
    // Add and update sources first, then layers (and their densities), and destroy removed sources last,
    // so resources are always destroyed after the resources that depend on them.
    this.syncSources();
    this.syncLayers();
    this.removeStaleSources();
    return needsRender;
  }

  private syncSources() {
    let sources = this.props.sources;
    for (let key in sources) {
      let source = sources[key];
      let state = this.sources.get(key);
      if (state == null) {
        let df = this.df.subgraph();
        let inputs: DataInputs = {
          xData: df.value(source.x),
          yData: df.value(source.y),
          categoryData: df.value(source.category),
          maskData: df.value(source.mask ?? null),
        };
        let grid: SourceState["grid"] = { value: null };
        let buffers = makeDataBuffers(df, this.device, this.sortPipelines, inputs, (g) => (grid.value = g));
        state = { df, inputs, buffers, grid };
        this.sources.set(key, state);
      } else {
        state.inputs.xData.value = source.x;
        state.inputs.yData.value = source.y;
        state.inputs.categoryData.value = source.category;
        state.inputs.maskData.value = source.mask ?? null;
      }
    }
  }

  /** Destroy sources that are no longer in the props (after the layers and densities using them). */
  private removeStaleSources() {
    for (let [key, state] of this.sources) {
      if (!(key in this.props.sources)) {
        state.df.destroy();
        this.sources.delete(key);
      }
    }
  }

  private syncLayers() {
    let visited = new Set<string>();
    let usedDensities = new Set<string>();
    let enabledDensities = new Set<string>();
    // Points layers only use the total density (for downsampling): they share the density of a density layer of the
    // same source if there is one, otherwise they use a density without categories.
    let densityCategoryCounts = new Map<string, number>();
    for (let layer of this.props.layers) {
      if (layer.type == "density" && !densityCategoryCounts.has(layer.source)) {
        densityCategoryCounts.set(layer.source, this.layerCategoryCount(layer));
      }
    }
    for (let layer of this.props.layers) {
      // Only sources in the current props (removed sources are destroyed after this, see setProps).
      let source = layer.source in this.props.sources ? this.sources.get(layer.source) : undefined;
      let categoryCount = this.layerCategoryCount(layer);
      let sharedCount = densityCategoryCounts.get(layer.source);
      let densityCategoryCount = layer.type == "density" ? categoryCount : (sharedCount ?? 1);
      // A points layer's own density (no density layer of the source) is only used for downsampling, not drawn: it
      // uses nearest-cell accumulation (cheaper; the density only weights the sampling).
      let samplingOnly = layer.type == "points" && sharedCount == null;
      let densityKey = samplingOnly ? `${layer.source}#sampling` : `${layer.source}#${densityCategoryCount}`;
      let density = source != null ? this.densityFor(densityKey, source, densityCategoryCount, samplingOnly) : null;
      let state = this.layers.get(layer.key);
      if (
        state != null &&
        (density == null || state.source !== source || state.density !== density || state.type != layer.type)
      ) {
        state.df.destroy();
        this.layers.delete(layer.key);
        state = undefined;
      }
      if (source == null || density == null) {
        continue;
      }
      visited.add(layer.key);
      usedDensities.add(densityKey);
      if (layerMayNeedDensity(layer, source.buffers.count.value)) {
        enabledDensities.add(densityKey);
      }
      if (state == null) {
        let df = this.df.subgraph();
        let inputs: LayerInputs = {
          categoryCount: df.value(categoryCount),
          categoryColors: df.value(layer.categoryColors),
        };
        let make = layer.type == "points" ? makePointsLayerCommand : makeDensityLayerCommand;
        let encode = make(df, this.device, this.module, this.frame, source, density, inputs);
        state = { type: layer.type, source, density, df, inputs, encode };
        this.layers.set(layer.key, state);
      } else {
        // (A points layer keeps its density, and so its state, when its category count changes.)
        state.inputs.categoryCount.value = categoryCount;
        state.inputs.categoryColors.value = layer.categoryColors;
      }
    }
    for (let [key, state] of this.layers) {
      if (!visited.has(key)) {
        state.df.destroy();
        this.layers.delete(key);
      }
    }
    // Destroy densities after the layers that use them.
    for (let [key, density] of this.densities) {
      if (!usedDensities.has(key)) {
        density.df.destroy();
        this.densities.delete(key);
      } else {
        density.enabled.value = enabledDensities.has(key);
      }
    }
  }

  /** The category count of a layer (1 if its source has no categories). */
  private layerCategoryCount(layer: RendererLayer): number {
    let source = this.props.sources[layer.source];
    return source != null && source.category != null ? layer.categoryCount : 1;
  }

  private densityFor(key: string, source: SourceState, categoryCount: number, samplingOnly: boolean): DensityState {
    // Densities are keyed by source key, and are destroyed (in syncLayers) before their source
    // (in removeStaleSources), so an existing density always belongs to the current source.
    let density = this.densities.get(key);
    if (density == null) {
      let df = this.df.subgraph();
      let enabled = df.value(false);
      let { buffers, encode } = makeSharedDensityCommand(
        df,
        this.device,
        this.module,
        this.frame,
        source.buffers,
        df.value(categoryCount),
        enabled,
        samplingOnly,
      );
      density = { df, enabled, categoryCount, buffers, encode };
      this.densities.set(key, density);
    }
    return density;
  }

  /** Render */
  render(): void {
    let props = this.props;
    let device = this.device.value;
    let fbWidth = this.frame.fbWidth.value;
    let fbHeight = this.frame.fbHeight.value;
    let scalerX = props.width / fbWidth;
    let scalerY = props.height / fbHeight;
    let safeMarginAdjustmentMatrix: Matrix3 = [scalerX, 0, 0, 0, scalerY, 0, 0, 0, 1];
    let frame: FrameParameters = {
      matrix: matrix3_matrix_mul_matrix(safeMarginAdjustmentMatrix, this.viewport.matrix()),
      viewXYScaler: [1 / scalerX, 1 / scalerY],
      backgroundColor: props.colorScheme == "light" ? [1, 1, 1, 1] : [0, 0, 0, 1],
      gamma: props.gamma,
      downsampledLayers: new Set(),
    };

    this.frame.uniforms.update.value({
      ...emptyUniforms(),
      framebuffer_width: fbWidth,
      framebuffer_height: fbHeight,
      gamma: frame.gamma,
      view_xy_scaler: frame.viewXYScaler,
      background_color: frame.backgroundColor,
    });

    let encoder = device.createCommandEncoder();
    // The first layer render pass clears the framebuffer (see `layerLoadOp`), or the clear pass below if none.
    this.frame.textures.frameState.cleared = false;
    // Estimate each shared density once, if any layer needs it in this frame. This is also where points layers decide
    // to downsample (with the density), once per frame.
    let densities = new Set<DensityState>();
    for (let layer of props.layers) {
      let state = this.layers.get(layer.key);
      if (state == null) {
        continue;
      }
      let count = state.source.buffers.count.value;
      if (layer.type == "points") {
        if (!pointsLayerVisible(layer)) {
          continue;
        }
        // Upload changed points first (that resets the grid used by visiblePointsBound).
        state.source.buffers.x.value;
        let bound = visiblePointsBound(state.source, frame.matrix, pointsCullMargin(layer, this.frame));
        if (layerNeedsDensity(layer, count, bound)) {
          frame.downsampledLayers.add(layer.key);
          densities.add(state.density);
        }
      } else if (layerNeedsDensity(layer, count)) {
        densities.add(state.density);
      }
    }
    for (let density of densities) {
      density.encode.value(encoder, frame);
    }
    // Layers accumulate into the shared framebuffer with order-independent blending
    // (sum of premultiplied colors and sum of log(1 - alpha)), so draw order doesn't matter.
    for (let layer of props.layers) {
      this.layers.get(layer.key)?.encode.value(encoder, layer, frame);
    }
    if (!this.frame.textures.frameState.cleared) {
      this.frame.clear.value(encoder);
      this.frame.textures.frameState.cleared = true;
    }
    this.frame.gammaCorrection.value(encoder, this.context.getCurrentTexture().createView());
    device.queue.submit([encoder.finish()]);
  }

  /** Destroy the renderer and free any resource */
  destroy(): void {
    this.sources.clear();
    this.layers.clear();
    this.densities.clear();
    this.df.destroy();
  }

  /** Produce a density map of points. */
  async densityMap(
    data: { x: Float32Array<ArrayBuffer>; y: Float32Array<ArrayBuffer> },
    width: number,
    height: number,
    radius: number,
    viewportState: ViewportState,
  ): Promise<DensityMap> {
    let subgraph = this.df.subgraph();
    // Use the GPU buffers of a source that holds exactly these arrays, otherwise upload them temporarily.
    // The buffers are read when the command is encoded, synchronously below, so they hold these arrays.
    let buffers: DataBuffers | null = null;
    for (let state of this.sources.values()) {
      // (Not a source with a mask: the density map is of all the given points.)
      if (
        state.inputs.xData.value === data.x &&
        state.inputs.yData.value === data.y &&
        state.inputs.maskData.value == null
      ) {
        buffers = state.buffers;
        break;
      }
    }
    if (buffers == null) {
      buffers = makeDataBuffers(
        subgraph,
        this.device,
        this.sortPipelines,
        {
          xData: subgraph.value(data.x),
          yData: subgraph.value(data.y),
          categoryData: subgraph.value(null),
          maskData: subgraph.value(null),
        },
        undefined,
        false,
      );
    }
    let { x, y, scale: s } = viewportState;
    let positionMatrix: Matrix3 = [s, 0, 0, 0, s, 0, -x * s, -y * s, 1];
    let inv_matrix = matrix3_inverse(positionMatrix);
    let cmd = makeDensityMapCommand(
      subgraph,
      this.device,
      this.module,
      this.frame.layouts,
      makeModuleUniforms(subgraph, this.device),
      subgraph.value(width),
      subgraph.value(height),
      subgraph.value(radius),
      subgraph.value(positionMatrix),
      buffers,
    );
    let result: Float32Array;
    try {
      result = await cmd.value();
    } finally {
      subgraph.destroy();
    }
    return {
      data: result,
      width: width,
      height: height,
      coordinateAtPixel: (x: number, y: number) => {
        let tx = (x / width) * 2 - 1;
        let ty = (y / height) * 2 - 1;
        let r = matrix3_vector_mul_matrix([tx, ty, 1], inv_matrix);
        return { x: r[0], y: r[1] };
      },
    };
  }
}

function sourcesEqual(a: Record<string, RendererSource>, b: Record<string, RendererSource>): boolean {
  let aKeys = Object.keys(a);
  if (aKeys.length != Object.keys(b).length) {
    return false;
  }
  for (let key of aKeys) {
    let sa = a[key];
    let sb = b[key];
    if (
      sb == null ||
      sa.x !== sb.x ||
      sa.y !== sb.y ||
      sa.category !== sb.category ||
      (sa.mask ?? null) !== (sb.mask ?? null)
    ) {
      return false;
    }
  }
  return true;
}

function layersEqual(a: RendererLayer[], b: RendererLayer[]): boolean {
  if (a.length != b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i++) {
    let la = a[i] as any;
    let lb = b[i] as any;
    for (let key in la) {
      if (la[key] !== lb[key]) {
        return false;
      }
    }
  }
  return true;
}

interface FrameParameters {
  matrix: Matrix3;
  viewXYScaler: Vector2;
  backgroundColor: Vector4;
  gamma: number;
  /** The points layers that downsample in this frame (their shared density is computed first, see `render`). */
  downsampledLayers: Set<string>;
}

type LayerEncoder = (encoder: GPUCommandEncoder, layer: RendererLayer, frame: FrameParameters) => void;

export interface DataInputs {
  xData: DataflowValue<Float32Array<ArrayBuffer>>;
  yData: DataflowValue<Float32Array<ArrayBuffer>>;
  categoryData: DataflowValue<Uint8Array<ArrayBuffer> | null>;
  maskData: DataflowValue<Uint32Array | null>;
}

interface LayerInputs {
  categoryCount: DataflowValue<number>;
  categoryColors: DataflowValue<string[] | null>;
}

export interface DataBuffers {
  x: DataflowNode<GPUBuffer>;
  y: DataflowNode<GPUBuffer>;
  category: DataflowNode<GPUBuffer>;
  /** The number of points in the buffers: the points to draw (with a mask, only the points in the mask are in the
   *  buffers). */
  count: DataflowNode<number>;
  /** The number of points of the source, including those outside the mask (the grid counts all of them). */
  allCount: DataflowNode<number>;
}

/** Densities are stored in groups of 4 categories (see program.wgsl). */
export interface DensityBuffers {
  /** Accumulated counts (u32), 4 per cell. */
  countBuffer: DataflowNode<GPUBuffer>;
  /** The first blur pass (vec4<f16> per cell). */
  swapBuffer: DataflowNode<GPUBuffer>;
  /** The density (vec4<f16> per cell). */
  densityBuffer: DataflowNode<GPUBuffer>;
}

interface FrameResources {
  inputs: {
    width: DataflowValue<number>;
    height: DataflowValue<number>;
    densityBandwidth: DataflowValue<number>;
  };
  fbWidth: DataflowNode<number>;
  fbHeight: DataflowNode<number>;
  /** The visible part of the framebuffer (x, y, width, height). */
  visibleRect: DataflowNode<[number, number, number, number]>;
  densityWidth: DataflowNode<number>;
  densityHeight: DataflowNode<number>;
  densityPixelRatio: number;
  kdeCoeffs: DataflowNode<Vector4>;
  textures: FramebufferTextures;
  /** The bind group layouts shared by the layers and densities. */
  layouts: DataflowNode<BindGroupLayouts>;
  uniforms: ModuleUniforms;
  /** The index buffer of the points layers' chunked draws. */
  chunkIndexBuffer: DataflowNode<GPUBuffer>;
  clear: DataflowNode<(encoder: GPUCommandEncoder) => void>;
  gammaCorrection: DataflowNode<(encoder: GPUCommandEncoder, textureView: GPUTextureView) => void>;
}

/** Upload points to the GPU, sorted by cell (see sort_points.ts): the order doesn't change the rendering, but drawing
 *  is much faster. `onGrid` gets the grid of the points (or null when they change). With `sort` false, the points are
 *  uploaded as they are (for computations where the order doesn't matter), and there's no grid. */
function makeDataBuffers(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  sortPipelines: DataflowNode<SortPipelines>,
  inputs: DataInputs,
  onGrid: (grid: PointGrid | null) => void = () => {},
  sort: boolean = true,
): DataBuffers {
  const count = df.derive([inputs.xData, inputs.yData], (x: Float32Array, y: Float32Array) =>
    Math.min(x.length, y.length),
  );
  // The output buffers (reallocated when the count changes).
  const xState: Parameters<typeof gpuBuffer>[0] = {};
  const yState: Parameters<typeof gpuBuffer>[0] = {};
  const categoryState: Parameters<typeof gpuBuffer>[0] = {};
  const orderState: Parameters<typeof gpuBuffer>[0] = {};
  const sorted = df.statefulDerive(
    [device, sortPipelines, inputs.xData, inputs.yData, inputs.categoryData, count],
    (
      state: {
        x?: Float32Array;
        y?: Float32Array;
        version?: number;
        destroy?: () => void;
      },
      device: GPUDevice,
      pipelines: SortPipelines,
      x: Float32Array<ArrayBuffer>,
      y: Float32Array<ArrayBuffer>,
      category: Uint8Array<ArrayBuffer> | null,
      count: number,
    ): SortedPointBuffers & { order: GPUBuffer | null } => {
      let usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      let buffers: SortedPointBuffers = {
        x: gpuBuffer(xState, device, count * 4, usage),
        y: gpuBuffer(yState, device, count * 4, usage),
        category: gpuBuffer(categoryState, device, count, usage),
      };
      state.destroy ??= () => {
        xState.destroy?.();
        yState.destroy?.();
        categoryState.destroy?.();
        orderState.destroy?.();
      };
      if (!sort) {
        uploadPoints(device, x, y, category, buffers);
        return { ...buffers, order: null };
      }
      // The index of each sorted point, to reorder masks (4 bytes per point). Always written, so that the first mask
      // of a source doesn't sort its points again.
      let order = gpuBuffer(orderState, device, count * 4, GPUBufferUsage.STORAGE);
      // Ignore the grid of previous data (whose sort may complete after this). When only the categories change, the
      // points (and so the grid) are the same, so keep the grid: culling stays on while they're sorted again.
      // (Re-sorting is needed because the order within a cell isn't deterministic, see sort.wgsl.)
      let version = (state.version = (state.version ?? 0) + 1);
      if (state.x !== x || state.y !== y) {
        onGrid(null);
      }
      state.x = x;
      state.y = y;
      uploadSortedPoints(device, pipelines, x, y, category, buffers, order, (grid) => {
        if (state.version == version) {
          onGrid(grid);
        }
      });
      return { ...buffers, order };
    },
  );
  // The number of points in the mask.
  const maskedCount = df.derive([inputs.maskData, count], (maskData: Uint32Array | null, count: number) =>
    maskData == null ? count : maskPopulation(maskData, count),
  );
  // With a mask, the points in the mask, compacted (in their sorted order) on the GPU into other buffers: changing the
  // mask doesn't upload the points again. The buffers grow as needed (and are freed without a mask).
  const compactedXState: Parameters<typeof gpuBuffer>[0] = {};
  const compactedYState: Parameters<typeof gpuBuffer>[0] = {};
  const compactedCategoryState: Parameters<typeof gpuBuffer>[0] = {};
  const compacted = df.statefulDerive(
    [device, sortPipelines, sorted, inputs.maskData, count, maskedCount],
    (
      state: { capacity?: number; destroy?: () => void },
      device: GPUDevice,
      pipelines: SortPipelines,
      sorted: SortedPointBuffers & { order: GPUBuffer | null },
      maskData: Uint32Array | null,
      count: number,
      maskedCount: number,
    ): SortedPointBuffers | null => {
      state.destroy ??= () => {
        compactedXState.destroy?.();
        compactedYState.destroy?.();
        compactedCategoryState.destroy?.();
        state.capacity = undefined;
      };
      if (maskData == null) {
        state.destroy();
        return null;
      }
      if (state.capacity == null || state.capacity < maskedCount) {
        state.capacity = Math.min(count, Math.ceil(maskedCount * 1.25));
      }
      let usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      let output: SortedPointBuffers = {
        x: gpuBuffer(compactedXState, device, state.capacity * 4, usage),
        y: gpuBuffer(compactedYState, device, state.capacity * 4, usage),
        category: gpuBuffer(compactedCategoryState, device, state.capacity, usage),
      };
      compactPoints(device, pipelines, maskData, count, sorted.order, sorted, output);
      return output;
    },
  );
  let buffer = (key: "x" | "y" | "category") =>
    df.derive([sorted, compacted], (sorted: SortedPointBuffers, compacted: SortedPointBuffers | null) =>
      compacted != null ? compacted[key] : sorted[key],
    );
  return {
    x: buffer("x"),
    y: buffer("y"),
    category: buffer("category"),
    count: maskedCount,
    allCount: count,
  };
}

/** The number of points (of `count`) set in a mask. */
function maskPopulation(mask: Uint32Array, count: number): number {
  let n = 0;
  let words = Math.min(mask.length, maskWords(count));
  for (let i = 0; i < words; i++) {
    let w = mask[i];
    if (i == words - 1 && count % 32 != 0) {
      w &= (1 << (count % 32)) - 1;
    }
    w = w - ((w >>> 1) & 0x55555555);
    w = (w & 0x33333333) + ((w >>> 2) & 0x33333333);
    n += (((w + (w >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
  }
  return n;
}

function makeDensityBuffers(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  densityWidth: DataflowNode<number>,
  densityHeight: DataflowNode<number>,
  categoryCount: DataflowNode<number>,
  enabled: DataflowNode<boolean> | null = null,
  /** Without the final density (a placeholder): only the first blur pass (blur_swap_buffer) is computed. */
  firstPassOnly: boolean = false,
): DensityBuffers {
  // When disabled, use minimal placeholder buffers (so bind groups stay valid).
  let enabledNode = enabled ?? df.value(true);
  // Cells of all groups of 4 categories.
  let cells = df.derive(
    [densityWidth, densityHeight, categoryCount, enabledNode],
    (w: number, h: number, c: number, e: boolean) => (e ? w * h * Math.ceil(c / 4) : 0),
  );
  let countBufferSize = df.derive([cells], (n) => n * 16); // 4 x u32
  let densityBufferSize = df.derive([cells], (n) => n * 8); // vec4<f16>
  let countBuffer = df.statefulDerive(
    [device, countBufferSize, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST],
    gpuBuffer,
  );
  let swapBuffer = df.statefulDerive([device, densityBufferSize, GPUBufferUsage.STORAGE], gpuBuffer);
  let densityBuffer = df.statefulDerive(
    [device, firstPassOnly ? df.value(8) : densityBufferSize, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC],
    gpuBuffer,
  );
  return { countBuffer, swapBuffer, densityBuffer };
}

function makeFrameResources(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  module: DataflowNode<GPUShaderModule>,
  format: GPUTextureFormat,
  inputs: FrameResources["inputs"],
): FrameResources {
  const densityPixelRatio = 4;
  let safeMargin = df.derive([inputs.densityBandwidth], (r: number) => Math.ceil(r * 3) + 1);
  let fbWidth = df.derive([inputs.width, safeMargin], (x: number, safeMargin: number) => x + safeMargin * 2);
  let fbHeight = df.derive([inputs.height, safeMargin], (x: number, safeMargin: number) => x + safeMargin * 2);
  // The visible part of the framebuffer (without the safe margin).
  let visibleRect = df.derive(
    [inputs.width, inputs.height, safeMargin],
    (w: number, h: number, m: number): [number, number, number, number] => [m, m, w, h],
  );
  let densityWidth = df.derive([fbWidth], (x) => Math.ceil(x / densityPixelRatio));
  let densityHeight = df.derive([fbHeight], (x) => Math.ceil(x / densityPixelRatio));
  let kdeCoeffs = df.derive(
    [inputs.densityBandwidth, fbWidth, densityWidth],
    (bandwidth: number, fbWidth: number, densityWidth: number) => kdeConfig((bandwidth / fbWidth) * densityWidth),
  );

  let textures = makeFramebufferTextures(df, device, fbWidth, fbHeight);
  let uniforms = makeModuleUniforms(df, device);

  let layouts = df.derive([device], (device) => makeBindGroupLayouts(device));
  let group0Layout = df.derive([layouts], (l) => l.group0);
  let group3Layout = df.derive([layouts], (l) => l.group3);
  let group0 = df.derive([device, group0Layout, uniforms.buffer], (device, layout, uniformBuffer) =>
    device.createBindGroup({ layout: layout, entries: [{ binding: 0, resource: { buffer: uniformBuffer } }] }),
  );
  let group3 = df.derive(
    [device, group3Layout, textures.colorTexture, textures.alphaTexture],
    (device, layout, colorTexture, alphaTexture) =>
      device.createBindGroup({
        layout: layout,
        entries: [
          { binding: 0, resource: device.createSampler({}) },
          { binding: 1, resource: colorTexture.createView() },
          { binding: 2, resource: alphaTexture.createView() },
        ],
      }),
  );

  // Clears the framebuffer if no layer pass did (see `render`).
  let clear = df.derive(
    [textures.colorTexture, textures.alphaTexture],
    (colorTexture, alphaTexture) => (encoder: GPUCommandEncoder) => {
      beginLayerPass(encoder, textures, colorTexture, alphaTexture).end();
    },
  );

  let gammaCorrection = makeGammaCorrectionCommand(
    df,
    device,
    module,
    format,
    group0Layout,
    group3Layout,
    group0,
    group3,
  );

  return {
    inputs,
    chunkIndexBuffer: makeChunkIndexBuffer(df, device),
    fbWidth,
    fbHeight,
    visibleRect,
    densityWidth,
    densityHeight,
    densityPixelRatio,
    kdeCoeffs,
    textures,
    layouts,
    uniforms,
    clear,
    gammaCorrection,
  };
}

function emptyUniforms() {
  return {
    count: 0,
    category_count: 1,
    framebuffer_width: 0,
    framebuffer_height: 0,
    density_width: 0,
    density_height: 0,
    gamma: 1,
    point_size: 0,
    point_alpha: 0,
    points_alpha: 0,
    density_scaler: 0,
    quantization_step: 0,
    density_alpha: 0,
    contours_alpha: 0,
    matrix: [1, 0, 0, 0, 1, 0, 0, 0, 1] as Matrix3,
    view_xy_scaler: [1, 1] as Vector2,
    kde: [0, 0, 0, 0] as Vector4,
    background_color: [0, 0, 0, 0] as Vector4,
    category_colors: [],
  };
}

/** The density of a source, estimated once per frame and shared by the layers that need it
 *  (density layers, and points layers that downsample). */
function makeSharedDensityCommand(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  module: DataflowNode<GPUShaderModule>,
  frame: FrameResources,
  dataBuffers: DataBuffers,
  categoryCount: DataflowNode<number>,
  enabled: DataflowNode<boolean>,
  /** Only used for downsampling (not drawn): accumulate points in their nearest cell (see `accumulate`). */
  samplingOnly: boolean = false,
): { buffers: DensityBuffers; encode: DataflowNode<(encoder: GPUCommandEncoder, frame: FrameParameters) => void> } {
  let uniforms = makeModuleUniforms(df, device);
  // Downsampling only reads the first blur pass (see makePointsLayerCommand).
  let buffers = makeDensityBuffers(
    df,
    device,
    frame.densityWidth,
    frame.densityHeight,
    categoryCount,
    enabled,
    samplingOnly,
  );
  let bindGroups = makeBindGroups(df, device, frame.layouts, uniforms.buffer, dataBuffers, buffers);
  let accumulate = makeAccumulateCommand(df, device, module, bindGroups, dataBuffers, buffers);
  let gaussianBlur = makeGaussianBlurCommand(
    df,
    device,
    module,
    bindGroups,
    frame.densityWidth,
    frame.densityHeight,
    categoryCount,
    samplingOnly,
  );
  let encode = df.derive(
    [
      uniforms.update,
      frame.fbWidth,
      frame.fbHeight,
      frame.densityWidth,
      frame.densityHeight,
      frame.kdeCoeffs,
      dataBuffers.count,
      categoryCount,
      accumulate,
      gaussianBlur,
    ],
    (update, fbWidth, fbHeight, densityWidth, densityHeight, kde, count, categoryCount, accumulate, gaussianBlur) =>
      (encoder: GPUCommandEncoder, frameParams: FrameParameters) => {
        update({
          ...emptyUniforms(),
          count: count,
          category_count: categoryCount,
          framebuffer_width: fbWidth,
          framebuffer_height: fbHeight,
          density_width: densityWidth,
          density_height: densityHeight,
          matrix: frameParams.matrix,
          kde: [kde[0], kde[1], kde[2], samplingOnly ? 1 : 0],
        });
        accumulate(encoder);
        gaussianBlur(encoder);
      },
  );
  return { buffers, encode };
}

/** Resources shared by points and density layers: uniforms and bind groups (reading the shared density). */
function makeLayerResources(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  frame: FrameResources,
  dataBuffers: DataBuffers,
  densityBuffers: DensityBuffers,
  inputs: LayerInputs,
) {
  let uniforms = makeModuleUniforms(df, device);
  let bindGroups = makeBindGroups(df, device, frame.layouts, uniforms.buffer, dataBuffers, densityBuffers);
  let categoryColors = df.derive(
    [inputs.categoryColors, inputs.categoryCount],
    (colors: string[] | null, count: number) => {
      if (colors == null) {
        colors = defaultCategoryColors(count);
      }
      return colors.map((x) => parseColorNormalizedRgb(x));
    },
  );
  let updateUniforms = df.derive(
    [
      uniforms.update,
      frame.fbWidth,
      frame.fbHeight,
      frame.densityWidth,
      frame.densityHeight,
      frame.kdeCoeffs,
      dataBuffers.count,
      inputs.categoryCount,
      categoryColors,
    ],
    (update, fbWidth, fbHeight, densityWidth, densityHeight, kde, count, categoryCount: number, categoryColors) =>
      (layer: RendererLayer, frameParams: FrameParameters) => {
        update({
          count: count,
          category_count: categoryCount,
          framebuffer_width: fbWidth,
          framebuffer_height: fbHeight,
          density_width: densityWidth,
          density_height: densityHeight,
          gamma: frameParams.gamma,
          point_size: layer.pointSize,
          point_alpha: layer.pointAlpha,
          points_alpha: layer.pointsAlpha,
          density_scaler: layer.densityScaler / (frame.densityPixelRatio * frame.densityPixelRatio),
          quantization_step: layer.densityQuantizationStep,
          density_alpha: layer.densityAlpha,
          contours_alpha: layer.contoursAlpha,
          matrix: frameParams.matrix,
          view_xy_scaler: frameParams.viewXYScaler,
          kde: kde,
          background_color: frameParams.backgroundColor,
          category_colors: categoryColors,
        });
      },
  );
  return { bindGroups, updateUniforms };
}

/** The effective max points of a points layer, or null if downsampling is disabled.
 *  null, Infinity, or invalid values (<=0, NaN) disable downsampling. */
function effectiveMaxPoints(layer: RendererLayer): number | null {
  const maxPoints = layer.downsampleMaxPoints;
  return maxPoints === null || !Number.isFinite(maxPoints) || maxPoints <= 0 ? null : maxPoints;
}

/** Whether a layer may need its source's density, regardless of its per-frame opacity
 *  (so the density buffers aren't reallocated when, e.g., zooming changes a density layer's alpha). */
function layerMayNeedDensity(layer: RendererLayer, count: number): boolean {
  return layer.type == "density" || layerNeedsDensity(layer, count);
}

/** Whether a layer needs its source's density in this frame. `visibleBound` is an upper bound of the number of
 *  points in the viewport: points layers only downsample (with the density) if more points than their max points may
 *  be visible (otherwise downsampling accepts all the visible points, the same as culling). */
function layerNeedsDensity(layer: RendererLayer, count: number, visibleBound: number = count): boolean {
  if (layer.type == "density") {
    return layer.densityAlpha > 0 || layer.contoursAlpha > 0;
  }
  // Points layers use the density for density-based downsampling.
  let maxPoints = effectiveMaxPoints(layer);
  return maxPoints !== null && count > maxPoints && visibleBound > maxPoints;
}

/** An upper bound of the number of points of a source (matching its mask) within `margin` of the viewport (all of
 *  them until the grid of the source is available). The grid counts all the points, so it bounds the masked ones. */
function visiblePointsBound(source: SourceState, matrix: Matrix3, margin: number): number {
  let count = source.buffers.count.value;
  let grid = source.grid.value;
  return grid == null
    ? count
    : Math.min(count, Math.ceil(visibleFraction(grid, matrix, margin) * source.buffers.allCount.value));
}

/** An upper bound of the size of a points layer's footprint, in clip space. */
function pointsCullMargin(layer: RendererLayer, frame: FrameResources): number {
  return ((layer.pointSize + 1) * 2) / Math.min(frame.fbWidth.value, frame.fbHeight.value);
}

function makePointsLayerCommand(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  module: DataflowNode<GPUShaderModule>,
  frame: FrameResources,
  source: SourceState,
  density: DensityState,
  inputs: LayerInputs,
): DataflowNode<LayerEncoder> {
  let dataBuffers = source.buffers;
  let { bindGroups, updateUniforms } = makeLayerResources(df, device, frame, dataBuffers, density.buffers, inputs);

  // (Sized for all the points, so a filter doesn't reallocate them.)
  let downsampleResources = makeDownsampleResources(df, device, dataBuffers.allCount);
  let drawPoints = makeDrawPointsCommand(
    df,
    device,
    module,
    bindGroups,
    dataBuffers,
    frame.textures,
    frame.chunkIndexBuffer,
  );
  let drawPointsDownsampled = makeDrawPointsDownsampledCommand(
    df,
    device,
    module,
    bindGroups,
    downsampleResources,
    frame.textures,
    frame.chunkIndexBuffer,
  );
  let downsample = makeDownsampleCommand(
    df,
    device,
    module,
    bindGroups,
    // The density that weights the sampling: its first (vertical) blur pass, not the final density. That is enough to
    // weight the sampling, and a points layer's own density only computes that pass (see `firstPassOnly`).
    density.buffers.swapBuffer,
    downsampleResources,
    dataBuffers.count,
  );

  return df.derive(
    [updateUniforms, drawPoints, drawPointsDownsampled, downsample],
    (updateUniforms, drawPoints, drawPointsDownsampled, downsample) => (encoder, layer, frameParams) => {
      if (!pointsLayerVisible(layer)) {
        return;
      }
      updateUniforms(layer, frameParams);
      let margin = pointsCullMargin(layer, frame);
      // The fraction of the points in the viewport (and the footprint margin), from the grid of all the points of the
      // source: an upper bound for all of them, and an estimate for the points in a mask.
      let fraction = source.grid.value != null ? visibleFraction(source.grid.value, frameParams.matrix, margin) : 1;
      if (fraction == 0) {
        return;
      }

      if (frameParams.downsampledLayers.has(layer.key)) {
        // Downsample with the shared density (computed before the layers are drawn, see `render`): fill the accepted
        // point indices and the indirect draw arguments, then draw them.
        downsample.downsample(encoder, {
          maxPoints: effectiveMaxPoints(layer)!,
          densityWeight: layer.downsampleDensityWeight,
          densityGroupCount: Math.ceil(density.categoryCount / 4),
        });
        drawPointsDownsampled(encoder);
      } else if (fraction < CULL_THRESHOLD) {
        // Most points are outside the viewport: cull them and draw the rest. (Otherwise drawing all the points is
        // faster: a direct draw overlaps with the previous render pass, which the indirect draw doesn't.)
        downsample.cull(encoder);
        drawPointsDownsampled(encoder);
      } else {
        drawPoints(encoder);
      }
    },
  );
}

/** Whether a points layer draws anything (its points' alpha is not zero). */
function pointsLayerVisible(layer: RendererLayer): boolean {
  return layer.pointAlpha * layer.pointsAlpha > 0;
}

/** Cull points (without downsampling) if fewer than this fraction of them may be in the viewport. */
const CULL_THRESHOLD = 0.5;

function makeDensityLayerCommand(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  module: DataflowNode<GPUShaderModule>,
  frame: FrameResources,
  source: SourceState,
  density: DensityState,
  inputs: LayerInputs,
): DataflowNode<LayerEncoder> {
  let { bindGroups, updateUniforms } = makeLayerResources(df, device, frame, source.buffers, density.buffers, inputs);
  let drawDensityMap = makeDrawDensityMapCommand(
    df,
    device,
    module,
    bindGroups,
    frame.textures,
    density.buffers.densityBuffer,
    frame.densityWidth,
    frame.densityHeight,
    frame.visibleRect,
  );

  return df.derive(
    [updateUniforms, drawDensityMap],
    (updateUniforms, drawDensityMap) => (encoder, layer, frameParams) => {
      if (!layerNeedsDensity(layer, 0)) {
        return;
      }
      // The shared density was computed before the layers are drawn (see `render`).
      updateUniforms(layer, frameParams);
      drawDensityMap(encoder);
    },
  );
}

function makeDensityMapCommand(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  module: DataflowNode<GPUShaderModule>,
  layouts: DataflowNode<BindGroupLayouts>,
  uniforms: ModuleUniforms,
  width: DataflowNode<number>,
  height: DataflowNode<number>,
  radius: DataflowNode<number>,
  matrix: DataflowNode<Matrix3>,
  dataBuffers: DataBuffers,
): DataflowNode<() => Promise<Float32Array>> {
  let densityBuffers = makeDensityBuffers(df, device, width, height, df.value(1));
  let bindGroups = makeBindGroups(df, device, layouts, uniforms.buffer, dataBuffers, densityBuffers);
  let accumulate = makeAccumulateCommand(df, device, module, bindGroups, dataBuffers, densityBuffers);
  let gaussianBlur = makeGaussianBlurCommand(df, device, module, bindGroups, width, height, df.value(1));

  return df.derive(
    [
      device,
      width,
      height,
      dataBuffers.count,
      uniforms.update,
      radius,
      matrix,
      accumulate,
      gaussianBlur,
      densityBuffers.densityBuffer,
    ],
    (device, width, height, count, updateUniforms, radius, matrix, accumulate, gaussianBlur, densityBuffer) => () => {
      let encoder = device.createCommandEncoder();
      let kde = kdeConfig(radius);
      updateUniforms({
        ...emptyUniforms(),
        count: count,
        category_count: 1,
        framebuffer_width: width,
        framebuffer_height: height,
        density_width: width,
        density_height: height,
        matrix: matrix,
        kde: kde,
      });
      accumulate(encoder);
      gaussianBlur(encoder);

      // The density has one category: the first lane of each vec4<f16>.
      let size = width * height * 8;
      let outputBuffer = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      encoder.copyBufferToBuffer(densityBuffer, 0, outputBuffer, 0, size);
      device.queue.submit([encoder.finish()]);
      return outputBuffer.mapAsync(GPUMapMode.READ, 0, size).then(
        () => {
          let result = convertFloat16ToFloat32Array(outputBuffer.getMappedRange(), 4);
          outputBuffer.destroy();
          return result;
        },
        (error) => {
          outputBuffer.destroy();
          throw error;
        },
      );
    },
  );
}

/** Convert every `stride`-th f16 to f32. */
function convertFloat16ToFloat32Array(inputs: ArrayBuffer, stride: number = 1): Float32Array {
  let view = new Uint16Array(inputs);
  let result = new Uint32Array(Math.floor(view.length / stride));
  for (let i = 0; i < result.length; i++) {
    let h = view[i * stride];
    let t1 = h & 0x7fff;
    let t2 = h & 0x8000;
    let t3 = h & 0x7c00;
    t1 <<= 13;
    t2 <<= 16;
    t1 += 0x38000000;
    t1 = t3 == 0 ? 0 : t1;
    t1 |= t2;
    result[i] = t1;
  }
  return new Float32Array(result.buffer);
}
