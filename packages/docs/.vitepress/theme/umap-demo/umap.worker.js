// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

// Runs the real-time UMAP layout off the main thread. The worker generates the
// synthetic data, owns the UMAP instance, and streams coordinates back.
//
// The learning rate is either annealed (decays from ANNEAL_START_RATE, then the
// layout stops) or held at a value the user picked (runs until paused).

import { createUMAP } from "embedding-atlas";

import { generateDataset } from "./datasets.js";

// The learning rate decays exponentially from ANNEAL_START_RATE to
// ANNEAL_START_RATE * FINAL_RATIO over ANNEAL_EPOCHS.
const ANNEAL_START_RATE = 1;
const ANNEAL_EPOCHS = 600;
const FINAL_RATIO = 0.01;
// Minimum time between steps, so `speed` means epochs per display frame.
const FRAME_MS = 1000 / 60;

let umap = null;
let data = null;
// The id of the latest load request. `umap`, when set, belongs to it. Messages about a
// load carry its id, so the page can drop the ones of a load it has replaced.
let loadId = 0;
let running = false;
let looping = false;
let speed = 2;
let currentRate = ANNEAL_START_RATE;
// The active anneal, or null.
let anneal = null;
// Whether the learning rate is held at a user-picked value (no annealing).
let held = false;

function post(message, transfer = []) {
  self.postMessage(message, transfer);
}

function postError(e, id = loadId) {
  console.error(e);
  post({ type: "error", id, message: e instanceof Error ? e.message : String(e) });
}

function postFrame() {
  if (umap == null) return;
  const embedding = umap.embedding;
  const count = embedding.length >> 1;
  const x = new Float32Array(count);
  const y = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    x[i] = embedding[i * 2];
    y[i] = embedding[i * 2 + 1];
  }
  post({ type: "frame", id: loadId, x, y, epoch: umap.epoch }, [x.buffer, y.buffer]);
}

function postRate() {
  post({ type: "learningRate", learningRate: currentRate, held, annealing: anneal != null });
}

function setRate(rate) {
  currentRate = rate;
  umap?.setParameters({ learningRate: rate });
}

function setRunning(value) {
  running = value;
  post({ type: "running", running });
  if (running) void runLoop();
}

function startAnneal() {
  if (umap == null) return;
  held = false;
  // Count the epochs stepped since the start instead of reading `umap.epoch`: during a
  // GPU step it reports the epoch before the step, and a reset restarts it from 0.
  anneal = { epochs: 0 };
  setRate(ANNEAL_START_RATE);
  postRate();
  setRunning(true);
}

/** Restart the anneal after a change, unless the learning rate is held (then just keep running). */
function restart() {
  if (umap == null) return;
  if (held) setRunning(true);
  else startAnneal();
}

function holdRate(rate) {
  if (umap == null) return;
  held = true;
  anneal = null;
  setRate(rate);
  postRate();
  setRunning(true);
}

/** Advance the anneal by the given number of stepped epochs. Returns false once it is done. */
function tickAnneal(epochs) {
  if (anneal == null) return held;
  anneal.epochs += epochs;
  const progress = Math.min(1, anneal.epochs / ANNEAL_EPOCHS);
  setRate(ANNEAL_START_RATE * Math.pow(FINAL_RATIO, progress));
  if (progress >= 1) anneal = null;
  postRate();
  return anneal != null;
}

async function runLoop() {
  if (looping) return;
  looping = true;
  try {
    while (running && umap != null) {
      const start = performance.now();
      const instance = umap;
      const epochs = speed;
      try {
        await instance.step(epochs);
      } catch (e) {
        // Ignore the failure of an instance that a new load has replaced.
        if (instance == umap) throw e;
      }
      // A load replaced the instance during the step. Go on with the new instance; the
      // load's own runLoop call returned early because this loop was still running.
      if (instance != umap) continue;
      const keepGoing = tickAnneal(epochs);
      postFrame();
      if (!keepGoing) {
        // The anneal is done: stop until the user changes something.
        setRunning(false);
        break;
      }
      // Yield to the message queue, and pace the loop to the display rate.
      const elapsed = performance.now() - start;
      await new Promise((resolve) => setTimeout(resolve, Math.max(0, FRAME_MS - elapsed)));
    }
  } catch (e) {
    setRunning(false);
    postError(e);
  } finally {
    looping = false;
  }
}

async function load({ id, dataset, count, nNeighbors, seed, optimizer, init, params }) {
  loadId = id;
  running = false;
  anneal = null;
  umap?.destroy();
  umap = null;

  post({ type: "status", id, message: "Generating data…" });
  const generated = generateDataset(dataset, count, seed);

  const options = {
    optimizer,
    // The umap-learn 0.6 pipeline for every optimizer. With "sgd" the default would be
    // the 0.5 pipeline, which differs from switching to SGD at runtime and does not
    // support a later switch to "adam" or "momentum".
    compatibilityLayout: false,
    nNeighbors,
    initializeMethod: init,
    seed,
    ...params,
    learningRate: held ? currentRate : ANNEAL_START_RATE,
    progress: (progress, stage) => {
      if (id == loadId) post({ type: "status", id, message: `${stage} (${Math.round(progress * 100)}%)` });
    },
  };

  let instance = null;
  let gpu = typeof navigator != "undefined" && navigator.gpu != null;
  if (gpu) {
    try {
      instance = await createUMAP(count, generated.dim, 2, generated.data, { ...options, gpu: true });
    } catch (e) {
      console.warn("WebGPU UMAP failed, falling back to CPU", e);
      gpu = false;
    }
  }
  if (instance == null) {
    instance = await createUMAP(count, generated.dim, 2, generated.data, options);
  }
  if (id != loadId) {
    instance.destroy();
    return;
  }

  umap = instance;
  data = generated.data;
  post(
    {
      type: "ready",
      id,
      count,
      category: generated.category,
      categoryColors: generated.categoryColors,
      gpu,
    },
    [generated.category.buffer],
  );
  postFrame();
  if (held) holdRate(currentRate);
  else startAnneal();
}

self.onmessage = (event) => {
  try {
    handleMessage(event.data);
  } catch (e) {
    postError(e);
  }
};

function handleMessage(msg) {
  switch (msg.type) {
    case "load":
      speed = msg.speed;
      load(msg).catch((e) => {
        if (msg.id == loadId) postError(e, msg.id);
      });
      break;
    case "play":
      // Resume an anneal or a held rate; after an anneal finished, start a new one.
      if (umap == null) break;
      if (anneal == null && !held) startAnneal();
      else setRunning(true);
      break;
    case "pause":
      setRunning(false);
      break;
    case "anneal":
      // Clears a held learning rate.
      startAnneal();
      break;
    case "reset":
      if (umap == null) break;
      umap.reset(msg.init, data);
      postFrame();
      restart();
      break;
    case "setLearningRate":
      holdRate(msg.learningRate);
      break;
    case "setParams":
      if (umap == null) break;
      umap.setParameters(msg.params);
      restart();
      break;
    case "resetParams":
      // Back to the defaults, including the annealed learning rate.
      if (umap == null) break;
      umap.setParameters(msg.params);
      startAnneal();
      break;
    case "setOptimizer":
      if (umap == null) break;
      umap.setOptimizer(msg.optimizer);
      setRate(currentRate);
      restart();
      break;
    case "setSpeed":
      speed = msg.speed;
      break;
  }
}
