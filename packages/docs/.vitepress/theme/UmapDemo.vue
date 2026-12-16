<!-- Copyright (c) 2025 Apple Inc. Licensed under MIT License. -->

<script setup>
import { useData } from "vitepress";
import { onMounted, onUnmounted, reactive, ref, watch } from "vue";

import { DATASETS } from "./umap-demo/datasets.js";

const { isDark } = useData();

const OPTIMIZERS = [
  { value: "adam", label: "Adam" },
  { value: "momentum", label: "Momentum" },
  { value: "sgd", label: "SGD" },
];
const INITS = [
  { value: "auto", label: "Auto" },
  { value: "random", label: "Random" },
  { value: "spectral", label: "Spectral" },
  { value: "pca", label: "PCA" },
];
const COUNTS = [2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000];
const NEIGHBORS = [5, 10, 15, 30, 50, 100];

// The learning rate slider is log scale (log10 of the rate).
const LEARNING_RATE_RANGE = { min: -3, max: 1, step: 0.01 };
const SLIDERS = [
  { key: "minDist", label: "Min distance", min: 0, max: 1, step: 0.01 },
  { key: "spread", label: "Spread", min: 0.2, max: 3, step: 0.05 },
  { key: "repulsionStrength", label: "Repulsion", min: 0.1, max: 8, step: 0.1 },
  { key: "negativeSampleRate", label: "Negative samples", min: 1, max: 20, step: 1 },
];

const settings = reactive({
  dataset: DATASETS[0].id,
  count: 20000,
  nNeighbors: 15,
  seed: 1,
  optimizer: "adam",
  init: "auto",
  speed: 2,
});
const DEFAULT_PARAMS = {
  minDist: 0.1,
  spread: 1,
  repulsionStrength: 1,
  negativeSampleRate: 5,
};
const params = reactive({ ...DEFAULT_PARAMS });

const root = ref(null);
const container = ref(null);
const status = ref("Loading…");
const error = ref(null);
const ready = ref(false);
const running = ref(false);
const gpu = ref(false);
const epoch = ref(0);
// The live learning rate reported by the worker, and whether it's held at a user-picked value.
const learningRate = ref(1);
const learningRateHeld = ref(false);
const annealing = ref(false);
// While the learning rate slider is dragged, it shows the dragged value, not the reported one.
let draggingLearningRate = false;

let worker = null;
let started = false;
// The id of the latest load. The worker tags messages about a load with its id, and
// messages of a replaced load are dropped.
let loadId = 0;
let view = null;
let EmbeddingView = null;
let latest = null;
let category = null;
let categoryColors = null;
let raf = 0;
let follow = true;
let viewport = null;
let pausedByVisibility = false;
let disposed = false;

function send(message) {
  worker?.postMessage(message);
}

function load() {
  loadId++;
  ready.value = false;
  error.value = null;
  latest = null;
  follow = true;
  viewport = null;
  send({
    type: "load",
    id: loadId,
    dataset: settings.dataset,
    count: settings.count,
    nNeighbors: settings.nNeighbors,
    seed: settings.seed,
    optimizer: settings.optimizer,
    init: settings.init,
    params: { ...params },
    speed: settings.speed,
  });
}

function setParam(spec, value) {
  params[spec.key] = value;
  // Restarts the anneal, unless the learning rate is held.
  send({ type: "setParams", params: { [spec.key]: value } });
}

function formatParam(spec) {
  const v = params[spec.key];
  return spec.step >= 1 ? v.toFixed(0) : v.toFixed(2);
}

function setLearningRate(logValue) {
  draggingLearningRate = true;
  learningRate.value = Math.pow(10, logValue);
  learningRateHeld.value = true;
  annealing.value = false;
  // Stops the anneal and holds the rate.
  send({ type: "setLearningRate", learningRate: learningRate.value });
}

function endLearningRateDrag() {
  draggingLearningRate = false;
}

function formatLearningRate(v) {
  return v < 0.01 ? v.toFixed(4) : v < 0.1 ? v.toFixed(3) : v.toFixed(2);
}

function resetParams() {
  Object.assign(params, DEFAULT_PARAMS);
  send({ type: "resetParams", params: { ...DEFAULT_PARAMS } });
}

function togglePlay() {
  send({ type: running.value ? "pause" : "play" });
}

function reset() {
  follow = true;
  viewport = null;
  send({ type: "reset", init: settings.init });
}

function newSeed() {
  settings.seed = Math.floor(Math.random() * 1e6);
  load();
}

function fit() {
  follow = true;
}

// Viewport: follow the layout while it grows, until the user pans or zooms.

// The fit uses a strided sample, so it stays cheap to run every frame with many points.
const FIT_SAMPLES = 5000;

function medianAndStdev(a, stride) {
  const sample = new Float32Array(Math.ceil(a.length / stride));
  for (let i = 0, j = 0; i < a.length; i += stride, j++) sample[j] = a[i];
  const n = sample.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += sample[i];
  const mean = sum / n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (sample[i] - mean) * (sample[i] - mean);
  sample.sort();
  return { median: sample[n >> 1], stdev: Math.sqrt(variance / n) };
}

function computeFit(x, y) {
  const stride = Math.max(1, Math.floor(x.length / FIT_SAMPLES));
  const sx = medianAndStdev(x, stride);
  const sy = medianAndStdev(y, stride);
  const half = Math.max(sx.stdev, sy.stdev, 1e-6) * 2.5;
  return { x: sx.median, y: sy.median, scale: 1 / half };
}

function nextViewport(target) {
  if (viewport == null) return target;
  // Smooth the camera; interpolate the scale in log space.
  const t = 0.2;
  return {
    x: viewport.x + (target.x - viewport.x) * t,
    y: viewport.y + (target.y - viewport.y) * t,
    scale: viewport.scale * Math.pow(target.scale / viewport.scale, t),
  };
}

function render() {
  raf = requestAnimationFrame(render);
  if (latest == null || EmbeddingView == null || container.value == null) return;
  const frame = latest;
  latest = null;
  epoch.value = frame.epoch;
  const props = { data: { x: frame.x, y: frame.y, category } };
  if (follow) {
    viewport = nextViewport(computeFit(frame.x, frame.y));
    props.viewportState = viewport;
  }
  if (view == null) {
    const rect = container.value.getBoundingClientRect();
    view = new EmbeddingView(container.value, {
      ...props,
      categoryColors,
      width: rect.width,
      height: rect.height,
      config: { colorScheme: isDark.value ? "dark" : "light", autoLabelEnabled: false },
      layers: [{ type: "points" }],
      onViewportState: (value) => {
        // Only called on user interaction: stop following the layout.
        follow = false;
        viewport = value;
      },
    });
  } else {
    view.update(props);
  }
}

watch(isDark, (dark) => {
  view?.update({ config: { colorScheme: dark ? "dark" : "light", autoLabelEnabled: false } });
});

watch(
  () => [settings.dataset, settings.count, settings.nNeighbors],
  () => load(),
);
watch(
  () => settings.optimizer,
  (optimizer) => send({ type: "setOptimizer", optimizer }),
);
watch(
  () => settings.init,
  () => reset(),
);
watch(
  () => settings.speed,
  (speed) => send({ type: "setSpeed", speed }),
);

function onMessage(event) {
  const msg = event.data;
  switch (msg.type) {
    case "status":
      if (msg.id == loadId) status.value = msg.message;
      break;
    case "ready":
      if (msg.id != loadId) break;
      category = msg.category;
      categoryColors = msg.categoryColors;
      gpu.value = msg.gpu;
      ready.value = true;
      view?.update({ categoryColors });
      break;
    case "frame":
      if (msg.id != loadId || !ready.value) break;
      latest = msg;
      // The layout runs again after an error, for example a failed step.
      error.value = null;
      break;
    case "learningRate":
      if (!draggingLearningRate) learningRate.value = msg.learningRate;
      learningRateHeld.value = msg.held;
      annealing.value = msg.annealing;
      break;
    case "running":
      running.value = msg.running;
      break;
    case "error":
      if (msg.id == loadId) error.value = msg.message;
      break;
  }
}

function errorMessage(e) {
  return e instanceof Error ? e.message : String(e);
}

async function start() {
  started = true;
  try {
    ({ EmbeddingView } = await import("embedding-atlas"));
  } catch (e) {
    error.value = errorMessage(e);
    return;
  }
  if (disposed) return;
  worker = new Worker(new URL("./umap-demo/umap.worker.js", import.meta.url), { type: "module" });
  worker.onmessage = onMessage;
  // Errors the worker does not report itself, such as a failure to load its script.
  worker.onerror = (event) => {
    error.value = event.message || "The demo worker failed to load.";
  };
  load();
  raf = requestAnimationFrame(render);
}

let intersectionObserver = null;
let resizeObserver = null;

function onVisibilityChange(visible) {
  if (!visible && running.value) {
    pausedByVisibility = true;
    send({ type: "pause" });
  } else if (visible && pausedByVisibility) {
    pausedByVisibility = false;
    send({ type: "play" });
  }
}

let inView = false;
function updateVisibility() {
  onVisibilityChange(inView && document.visibilityState == "visible");
}

onMounted(() => {
  // Defer loading the algorithm until the demo scrolls into view.
  intersectionObserver = new IntersectionObserver((entries) => {
    inView = entries[0].isIntersecting;
    // `started`, not `worker`: the worker is created only after an async import.
    if (inView && !started) start();
    updateVisibility();
  });
  intersectionObserver.observe(root.value);
  document.addEventListener("visibilitychange", updateVisibility);

  resizeObserver = new ResizeObserver((entries) => {
    const { width, height } = entries[0].contentRect;
    view?.update({ width, height });
  });
  resizeObserver.observe(container.value);
});

onUnmounted(() => {
  disposed = true;
  cancelAnimationFrame(raf);
  intersectionObserver?.disconnect();
  resizeObserver?.disconnect();
  document.removeEventListener("visibilitychange", updateVisibility);
  worker?.terminate();
  worker = null;
  view?.destroy();
  view = null;
});
</script>

<template>
  <div class="umap-demo" ref="root">
    <div class="view">
      <div class="canvas" ref="container"></div>
      <div v-if="!ready || error" class="placeholder">
        <span>{{ error ? `Error: ${error}` : status }}</span>
      </div>
      <div v-if="ready" class="stats">
        <span>Epoch {{ epoch }}</span>
        <span>
          Learning rate {{ formatLearningRate(learningRate) }}
          {{ learningRateHeld ? "(held)" : annealing ? "(annealing)" : "" }}
        </span>
        <span>{{ gpu ? "WebGPU" : "CPU" }}</span>
      </div>
    </div>
    <div class="toolbar">
      <button class="primary" :disabled="!ready" @click="togglePlay">{{ running ? "Pause" : "Play" }}</button>
      <button
        :disabled="!ready"
        @click="send({ type: 'anneal' })"
        title="Raise the learning rate and decay it again (releases a held learning rate)"
      >
        Anneal
      </button>
      <button :disabled="!ready" @click="reset" title="Re-initialize the layout">Reset layout</button>
      <button :disabled="!ready" @click="resetParams" title="Set all parameters to their defaults and anneal">
        Reset parameters
      </button>
      <button :disabled="!ready" @click="fit" title="Follow the layout again">Fit</button>
      <button :disabled="!ready" @click="newSeed" title="Generate the dataset again with a new seed">New data</button>
    </div>
    <div class="controls">
      <label>
        <span>Dataset</span>
        <select v-model="settings.dataset">
          <option v-for="d in DATASETS" :key="d.id" :value="d.id">{{ d.label }}</option>
        </select>
      </label>
      <label>
        <span>Points</span>
        <select v-model.number="settings.count">
          <option v-for="c in COUNTS" :key="c" :value="c">{{ c.toLocaleString() }}</option>
        </select>
      </label>
      <label>
        <span>Neighbors</span>
        <select v-model.number="settings.nNeighbors">
          <option v-for="k in NEIGHBORS" :key="k" :value="k">{{ k }}</option>
        </select>
      </label>
      <!-- The controls below change the built instance, so they wait until it is ready. -->
      <label>
        <span>Optimizer</span>
        <select v-model="settings.optimizer" :disabled="!ready">
          <option v-for="o in OPTIMIZERS" :key="o.value" :value="o.value">{{ o.label }}</option>
        </select>
      </label>
      <label>
        <span>Initialization</span>
        <select v-model="settings.init" :disabled="!ready">
          <option v-for="o in INITS" :key="o.value" :value="o.value">{{ o.label }}</option>
        </select>
      </label>
      <label>
        <span>
          Learning rate <code>{{ formatLearningRate(learningRate) }}</code>
        </span>
        <input
          type="range"
          :min="LEARNING_RATE_RANGE.min"
          :max="LEARNING_RATE_RANGE.max"
          :step="LEARNING_RATE_RANGE.step"
          :value="Math.log10(learningRate)"
          :disabled="!ready"
          @input="setLearningRate(Number($event.target.value))"
          @change="endLearningRateDrag"
          @pointerup="endLearningRateDrag"
        />
      </label>
      <label v-for="spec in SLIDERS" :key="spec.key">
        <span>
          {{ spec.label }} <code>{{ formatParam(spec) }}</code>
        </span>
        <input
          type="range"
          :min="spec.min"
          :max="spec.max"
          :step="spec.step"
          :value="params[spec.key]"
          :disabled="!ready"
          @input="setParam(spec, Number($event.target.value))"
        />
      </label>
      <label>
        <span>
          Epochs per frame <code>{{ settings.speed }}</code>
        </span>
        <input type="range" min="1" max="10" step="1" v-model.number="settings.speed" />
      </label>
    </div>
  </div>
</template>

<style scoped>
.umap-demo {
  margin: 16px 0;
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  overflow: hidden;
  background: var(--vp-c-bg-soft);
}

.view {
  position: relative;
  height: 440px;
  background: var(--vp-c-bg);
  border-bottom: 1px solid var(--vp-c-divider);
}

.canvas {
  position: absolute;
  inset: 0;
}

.placeholder {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--vp-c-text-2);
  font-size: 14px;
  pointer-events: none;
}

/* The message shows over the previous layout during a reload, so give it a backdrop. */
.placeholder > span {
  padding: 4px 12px;
  border-radius: 6px;
  background: color-mix(in srgb, var(--vp-c-bg) 80%, transparent);
}

.stats {
  position: absolute;
  left: 8px;
  top: 8px;
  display: flex;
  gap: 12px;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  color: var(--vp-c-text-2);
  pointer-events: none;
}

.toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 12px 12px 0 12px;
}

.toolbar button {
  padding: 2px 12px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 6px;
  background: var(--vp-c-bg);
  font-size: 13px;
  line-height: 24px;
}

.toolbar button:hover:not(:disabled) {
  border-color: var(--vp-c-brand-1);
}

.toolbar button.primary {
  min-width: 64px;
  background: var(--vp-c-brand-3);
  border-color: var(--vp-c-brand-3);
  color: var(--vp-c-white);
}

.toolbar button:disabled {
  opacity: 0.5;
  cursor: default;
}

.controls {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
  gap: 8px 16px;
  padding: 12px;
  font-size: 13px;
}

.controls label {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.controls label > span {
  color: var(--vp-c-text-2);
}

.controls code {
  font-size: 12px;
  color: var(--vp-c-text-1);
  background: none;
  padding: 0;
}

.controls select {
  padding: 2px 6px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 6px;
  background: var(--vp-c-bg);
}

.controls input[type="range"] {
  accent-color: var(--vp-c-brand-1);
}
</style>
