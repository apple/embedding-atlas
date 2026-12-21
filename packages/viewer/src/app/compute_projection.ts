// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { type Coordinator } from "@uwdata/mosaic-core";
import * as SQL from "@uwdata/mosaic-sql";
import { get } from "svelte/store";

import { imageToDataUrl } from "@embedding-atlas/utils";

import { createEmbeddingProjector, projectVectors } from "../embedding/index.js";
import { providerConfigs } from "../inference/model_config_store.js";
import { inferProvider } from "../inference/resolve.js";
import { combineBlocks, type Block, type BlockKind } from "./block_scaling.js";
import { withPipeline, type UMAPPipelineOptions } from "./umap_optimizer.js";

type ProjectionUMAPOptions = { minDist?: number; nNeighbors?: number; gpu?: boolean } & UMAPPipelineOptions;

/**
 * SQL page size — caps the working set extracted from DuckDB at a time, not
 * the embedding batch size (the model layer chunks internally to provider
 * limits). Sized so that on typical OpenAI/transformers settings each page
 * yields a handful of progress ticks: too small and we pay per-page RPC
 * overhead, too large and small datasets only see one or two ticks.
 */
const BATCH_SIZE = 2048;

async function* inputBatches(
  coordinator: Coordinator,
  table: string,
  idColumn: string,
  select: Record<string, SQL.ExprNode>,
): AsyncGenerator<any> {
  // Keyset pagination on the id column: a stable cross-page order (so every
  // row appears in exactly one page — no morsel-scan gaps or duplicates) and
  // O(n) total cost instead of OFFSET's repeated scan-from-start. Relies on
  // idColumn being unique, which is already assumed by the WHERE id = t1.id
  // update in setResultColumns.
  let lastId: unknown = undefined;
  while (true) {
    let query = SQL.Query.from(table)
      .select({ id: SQL.column(idColumn), ...select })
      .orderby(SQL.column(idColumn))
      .limit(BATCH_SIZE);
    if (lastId !== undefined) {
      query = query.where(SQL.gt(SQL.column(idColumn), SQL.literal(lastId)));
    }
    let data = await coordinator.query(query);
    if (data.numRows === 0) {
      break;
    }
    lastId = data.get(data.numRows - 1).id;
    yield data;
    if (data.numRows < BATCH_SIZE) {
      break;
    }
  }
}

async function setResultColumns(
  coordinator: Coordinator,
  table: string,
  idColumn: string,
  xColumn: string,
  yColumn: string,
  allIDs: any[][],
  coordinates: Float32Array,
) {
  let offset = 0;

  await coordinator.exec(`
    ALTER TABLE ${table} ADD COLUMN IF NOT EXISTS ${SQL.column(xColumn)} DOUBLE DEFAULT 0;
    ALTER TABLE ${table} ADD COLUMN IF NOT EXISTS ${SQL.column(yColumn)} DOUBLE DEFAULT 0;
  `);

  for (let ids of allIDs) {
    let xy = coordinates.subarray(offset, offset + ids.length * 2);

    await coordinator.exec(`
        WITH t1 AS (
            SELECT
                UNNEST([${ids.map((x) => SQL.literal(x)).join(",")}]) AS id,
                UNNEST([${ids.map((_, i) => SQL.literal(xy[i * 2])).join(",")}]) AS x,
                UNNEST([${ids.map((_, i) => SQL.literal(xy[i * 2 + 1])).join(",")}]) AS y
        )
        UPDATE ${table}
            SET ${SQL.column(xColumn)} = t1.x, ${SQL.column(yColumn)} = t1.y
            FROM t1 WHERE ${SQL.column(idColumn, table)} = t1.id
    `);

    offset += ids.length * 2;
  }
}

export async function computeProjection(options: {
  coordinator: Coordinator;
  table: string;
  idColumn: string;
  dataColumn: string;
  xColumn: string;
  yColumn: string;
  type: "text" | "image";
  model: string;
  umapOptions?: ProjectionUMAPOptions;
  callback?: (message: string, progress?: number) => void;
}) {
  function progress(message: string, progress?: number) {
    options.callback?.(message, progress);
  }

  progress(`Loading ${options.model}...`);

  // Count up front so the projector can pre-allocate its output buffer in one
  // go — avoids the peak-2x-memory window of the previous accumulate-then-concat
  // shape.
  let countResult = await options.coordinator.query(SQL.Query.from(options.table).select({ count: SQL.count() }));
  let total: number = countResult.get(0).count;

  let config = get(providerConfigs)[inferProvider(options.model)] ?? {};
  let projector = await createEmbeddingProjector({
    model: options.model,
    config,
    modality: options.type,
    total,
  });

  let allIDs: any[][] = [];
  let idsCount = 0;

  let select = { value: SQL.column(options.dataColumn) };
  for await (const data of inputBatches(options.coordinator, options.table, options.idColumn, select)) {
    progress("Embedding...", (idsCount / total) * 100);

    let ids = Array.from(data.getChild("id"));
    let values = Array.from(data.getChild("value"));
    await projector.batch(values);
    allIDs.push(ids);
    idsCount += ids.length;
  }

  progress("UMAP...");

  let coordinates = await projector.umap({
    ...withPipeline(options.umapOptions),
    progress: (p: number, stage: string) => {
      progress(`UMAP: ${stage}...`, p * 100);
    },
  });

  await setResultColumns(
    options.coordinator,
    options.table,
    options.idColumn,
    options.xColumn,
    options.yColumn,
    allIDs,
    coordinates,
  );

  await projector.destroy();
}

/**
 * Project one or more numeric scalar or vector columns with UMAP.
 *
 * A single vector column is projected as is with the cosine metric. Otherwise
 * each column is scaled to unit total variance (see {@link combineBlocks}) and
 * the concatenation is projected with the Euclidean metric, like the Python backend.
 */
export async function computeVectorProjection(options: {
  coordinator: Coordinator;
  table: string;
  idColumn: string;
  columns: { name: string; kind: BlockKind }[];
  xColumn: string;
  yColumn: string;
  umapOptions?: ProjectionUMAPOptions;
  callback?: (message: string, progress?: number) => void;
}) {
  function progress(message: string, progress?: number) {
    options.callback?.(message, progress);
  }

  let countResult = await options.coordinator.query(SQL.Query.from(options.table).select({ count: SQL.count() }));
  let total: number = countResult.get(0).count;

  let select = Object.fromEntries(
    options.columns.map((column, i) => [
      `c${i}`,
      SQL.cast(SQL.column(column.name), column.kind == "scalar" ? "DOUBLE" : "DOUBLE[]"),
    ]),
  );
  let allIDs: any[][] = [];
  let values: any[][] = options.columns.map(() => []);
  let count = 0;
  for await (const data of inputBatches(options.coordinator, options.table, options.idColumn, select)) {
    progress("Loading columns...", (count / total) * 100);
    let ids = Array.from(data.getChild("id"));
    options.columns.forEach((_, i) => values[i].push(...data.getChild(`c${i}`)));
    allIDs.push(ids);
    count += ids.length;
  }

  let blocks = options.columns.map((column, i) => toBlock(column, values[i]));
  let input: { data: Float32Array; dimension: number; metric: "cosine" | "euclidean" };
  if (blocks.length == 1 && blocks[0].kind == "vector") {
    input = { data: Float32Array.from(blocks[0].values), dimension: blocks[0].dimension, metric: "cosine" };
  } else {
    let { data, dimension, skipped } = combineBlocks(blocks);
    if (skipped.length > 0) {
      console.warn(`Skipping constant columns: ${skipped.map((i) => options.columns[i].name).join(", ")}`);
    }
    if (dimension < 2) {
      throw new Error(
        "The non-constant input columns have fewer than two dimensions; add more columns or chart a single scalar column directly",
      );
    }
    input = { data, dimension, metric: "euclidean" };
  }

  progress("UMAP...");
  let coordinates = await projectVectors(count, input.dimension, input.data, {
    metric: input.metric,
    ...withPipeline(options.umapOptions),
    progress: (p: number, stage: string) => {
      progress(`UMAP: ${stage}...`, p * 100);
    },
  });

  await setResultColumns(
    options.coordinator,
    options.table,
    options.idColumn,
    options.xColumn,
    options.yColumn,
    allIDs,
    coordinates,
  );
}

function toBlock(column: { name: string; kind: BlockKind }, values: any[]): Block {
  if (column.kind == "scalar") {
    return { kind: "scalar", dimension: 1, values: Float64Array.from(values, (v) => v ?? NaN) };
  }
  let dimension: number = values.find((v) => v != null)?.length ?? 0;
  let result = new Float64Array(values.length * dimension).fill(NaN);
  values.forEach((v, i) => {
    if (v == null) {
      return;
    }
    if (v.length != dimension) {
      throw new Error(`Column ${column.name} has vectors of different lengths (${dimension} and ${v.length})`);
    }
    result.set(v.toArray(), i * dimension);
  });
  return { kind: "vector", dimension, values: result };
}

/** Guess whether a column holds text or images from a sample of its values. */
export async function detectContentType(
  coordinator: Coordinator,
  table: string,
  column: string,
): Promise<"text" | "image"> {
  let result = await coordinator.query(
    SQL.Query.from(table)
      .select({ value: SQL.column(column) })
      .where(SQL.isNotNull(SQL.column(column)))
      .limit(20),
  );
  let values = Array.from(result.getChild("value"));
  let images = values.filter(isImageValue).length;
  return values.length > 0 && images > values.length / 2 ? "image" : "text";
}

function isImageValue(value: any): boolean {
  if (value instanceof Uint8Array || value?.bytes instanceof Uint8Array) {
    return true;
  }
  if (typeof value != "string") {
    return false;
  }
  let url = imageToDataUrl(value);
  return (
    url != null &&
    (url.startsWith("data:image/") || /^https?:\/\/[^?#]+\.(png|jpe?g|gif|webp|bmp|avif|heic|svg)([?#]|$)/i.test(url))
  );
}
