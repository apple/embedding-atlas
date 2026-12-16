// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type * as Functions from "./worker_functions.js";

let global_worker: Promise<Worker> | null = null;
let callbacks = new Map<number, { resolve: (value: any) => void; reject: (error: any) => void }>();
let nextId = 1;

function worker(): Promise<Worker> {
  if (global_worker == null) {
    let created: Promise<Worker> = new Promise((resolve, reject) => {
      let w = new Worker(new URL("./clustering.worker.js", import.meta.url), { type: "module" });
      w.onmessage = (msg) => {
        if (msg.data.ready) {
          resolve(w);
          return;
        }
        let callback = msg.data.id != null ? callbacks.get(msg.data.id) : undefined;
        if (callback != null) {
          callbacks.delete(msg.data.id);
          if (msg.data.error != null) {
            callback.reject(new Error(msg.data.error));
          } else {
            callback.resolve(msg.data.payload);
          }
        }
      };
      // The worker failed to load or crashed (calls catch their own errors, see clustering.worker.js): fail the
      // pending calls, and start a new worker for the next call.
      w.onerror = (event) => {
        let error = new Error(`Worker error: ${event.message ?? "unknown"}`);
        reject(error);
        for (let callback of callbacks.values()) {
          callback.reject(error);
        }
        callbacks.clear();
        if (global_worker === created) {
          global_worker = null;
        }
        w.terminate();
      };
    });
    global_worker = created;
  }
  return global_worker;
}

function invokeWorker(name: string, payload: any, transfer: Transferable[] = []): Promise<any> {
  return worker().then(
    (w) =>
      new Promise((resolve, reject) => {
        let id = nextId++;
        callbacks.set(id, { resolve, reject });
        try {
          w.postMessage({ id: id, name: name, payload: payload }, transfer);
        } catch (error) {
          // E.g., a payload that can't be cloned.
          callbacks.delete(id);
          reject(error);
        }
      }),
  );
}

type PromiseReturn<F extends (...args: any) => any> = (...args: Parameters<F>) => Promise<ReturnType<F>>;

export let findClusters: PromiseReturn<typeof Functions.findClusters> = (densityMap, width, height, options) => {
  return invokeWorker("findClusters", [densityMap, width, height, options], [densityMap.buffer]);
};

export let dynamicLabelPlacement: PromiseReturn<typeof Functions.dynamicLabelPlacement> = (...args) => {
  return invokeWorker("dynamicLabelPlacement", args);
};

export let textSummarizerCreate: PromiseReturn<typeof Functions.textSummarizerCreate> = (...args) => {
  return invokeWorker("textSummarizerCreate", args);
};

export let textSummarizerDestroy: PromiseReturn<typeof Functions.textSummarizerDestroy> = (...args) => {
  return invokeWorker("textSummarizerDestroy", args);
};

export let textSummarizerAdd: PromiseReturn<typeof Functions.textSummarizerAdd> = (...args) => {
  return invokeWorker("textSummarizerAdd", args);
};

export let textSummarizerSummarize: PromiseReturn<typeof Functions.textSummarizerSummarize> = (...args) => {
  return invokeWorker("textSummarizerSummarize", args);
};
