// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import {
  dynamicLabelPlacement,
  findClusters,
  textSummarizerAdd,
  textSummarizerCreate,
  textSummarizerDestroy,
  textSummarizerSummarize,
} from "./worker_functions.js";

/** @type Record<string, (...args: any[]) => any> */
let functions = {
  dynamicLabelPlacement,
  findClusters,
  textSummarizerCreate,
  textSummarizerAdd,
  textSummarizerDestroy,
  textSummarizerSummarize,
};

onmessage = async (msg) => {
  let { id, name, payload } = msg.data;
  try {
    let func = functions[name];
    if (func == null) {
      throw new Error(`Unknown worker function: ${name}`);
    }
    let result = await func(...payload);
    postMessage({ id: id, payload: result });
  } catch (error) {
    // Reply with the error (including a result that can't be cloned), so the call fails instead of never settling.
    postMessage({ id: id, error: String(error instanceof Error ? (error.stack ?? error.message) : error) });
  }
};

postMessage({
  ready: true,
});

export {};
