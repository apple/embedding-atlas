// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { UMAPOptions } from "@embedding-atlas/umap-wasm";
import { connectWorker, transfer, type WorkerConnection, type WorkerProxy } from "@embedding-atlas/utils";

import type { EmbeddingProjector, EmbeddingProjectorArgs } from "./projector.js";
import type { EmbeddingScorer, EmbeddingScorerArgs } from "./scorer.js";
import type { FeatureSimilarity, FeatureSimilarityArgs } from "./similarity.js";

export type EmbeddingProjectorHandle = WorkerProxy<EmbeddingProjector>;
export type EmbeddingScorerHandle = WorkerProxy<EmbeddingScorer>;
export type FeatureSimilarityHandle = WorkerProxy<FeatureSimilarity>;

export type { FeatureSimilarityArgs, SimilarFeature } from "./similarity.js";

/** Global worker instance, created as needed. */
let _connection: Promise<WorkerConnection> | null = null;

function connect(): Promise<WorkerConnection> {
  if (_connection == null) {
    let worker = new Worker(new URL("./embedding.worker.js", import.meta.url), { type: "module" });
    let p = connectWorker(worker);
    _connection = p;
    // Evict a failed connection so the next caller can retry instead of
    // reusing a permanently-rejected promise.
    p.catch(() => {
      if (_connection === p) {
        _connection = null;
      }
    });
  }
  return _connection;
}

/** Create an embedding projector that computes embedding and projects the result with UMAP. */
export async function createEmbeddingProjector(args: EmbeddingProjectorArgs): Promise<EmbeddingProjectorHandle> {
  let conn = await connect();
  return conn.create<EmbeddingProjector>("EmbeddingProjector", args);
}

/** Project `count` precomputed vectors of `dimension` values each to 2D with UMAP in the worker. */
export async function projectVectors(
  count: number,
  dimension: number,
  data: Float32Array,
  options: UMAPOptions = {},
): Promise<Float32Array> {
  let conn = await connect();
  return conn.call("projectVectors", count, dimension, transfer(data, [data.buffer as ArrayBuffer]), options);
}

/** Create an embedding scorer that computes character-level similarity scores. */
export async function createEmbeddingScorer(args: EmbeddingScorerArgs): Promise<EmbeddingScorerHandle> {
  let conn = await connect();
  return conn.create<EmbeddingScorer>("EmbeddingScorer", args);
}

/** Create a nearest-neighbor index over feature labels (top-k semantic similarity). */
export async function createFeatureSimilarity(args: FeatureSimilarityArgs): Promise<FeatureSimilarityHandle> {
  let conn = await connect();
  return conn.create<FeatureSimilarity>("FeatureSimilarity", args);
}
