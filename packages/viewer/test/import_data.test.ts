// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import * as duckdb from "@duckdb/duckdb-wasm/blocking";
import { createRequire } from "node:module";
import { gzipSync, zstdCompressSync } from "node:zlib";
import { afterAll, afterEach, beforeAll, describe, expect, test, vi } from "vitest";

import { importDataTable } from "../src/app/import_data.js";

const require = createRequire(import.meta.url);

let db: duckdb.DuckDBBindings;

// The JSON and .zst tests download DuckDB extensions, which can take longer than the default 1 second.
vi.setConfig({ testTimeout: 30_000 });

beforeAll(async () => {
  // resolveAppConfig() reads window.EMBEDDING_ATLAS_CONFIG.
  vi.stubGlobal("window", {});
  db = await duckdb.createDuckDB(
    {
      base: {
        mainModule: require.resolve("@duckdb/duckdb-wasm/dist/duckdb-base.wasm"),
        mainWorker: require.resolve("@duckdb/duckdb-wasm/dist/duckdb-node-base.worker.cjs"),
      },
    },
    new duckdb.VoidLogger(),
    duckdb.NODE_RUNTIME,
  );
  await db.instantiate(() => {});
}, 30_000);

afterEach(() => {
  vi.restoreAllMocks();
});

afterAll(() => {
  vi.unstubAllGlobals();
});

async function importFiles(files: (File | { url: string })[]) {
  let conn = db.connect();
  conn.query("DROP TABLE IF EXISTS dataset");
  // importDataTable expects the async API; wrap the blocking bindings.
  let asyncDB = {
    registerFileBuffer: async (name: string, buffer: Uint8Array) => db.registerFileBuffer(name, buffer),
    dropFile: async (name: string) => db.dropFile(name),
  };
  let asyncConnection = { query: async (sql: string) => conn.query(sql) };
  await importDataTable(files, asyncDB as any, asyncConnection as any, "dataset");
  let result = conn.query("SELECT * FROM dataset ORDER BY ALL");
  let rows = result.toArray().map((row) => row.toJSON());
  let columns = result.schema.fields.map((f) => f.name);
  conn.close();
  return { columns, rows };
}

describe("importDataTable", () => {
  test("matches columns by name when files list them in a different order", async () => {
    let { columns, rows } = await importFiles([
      new File(["x,y,text\n1.5,10.5,a\n2.5,20.5,b\n"], "a.csv"),
      new File(["y,x,text\n30.5,3.5,c\n40.5,4.5,d\n"], "b.csv"),
    ]);
    expect(columns).toEqual(["x", "y", "text", "filename"]);
    expect(rows).toEqual([
      { x: 1.5, y: 10.5, text: "a", filename: "a.csv" },
      { x: 2.5, y: 20.5, text: "b", filename: "a.csv" },
      { x: 3.5, y: 30.5, text: "c", filename: "b.csv" },
      { x: 4.5, y: 40.5, text: "d", filename: "b.csv" },
    ]);
  });

  test("keeps a filename column that is already in the files", async () => {
    let { columns, rows } = await importFiles([
      new File(["filename,x\nq,1.5\n"], "a.csv"),
      new File(["filename,x\nr,2.5\n"], "b.csv"),
    ]);
    expect(columns).toEqual(["filename", "x", "filename_1"]);
    expect(rows).toEqual([
      { filename: "q", x: 1.5, filename_1: "a.csv" },
      { filename: "r", x: 2.5, filename_1: "b.csv" },
    ]);
  });

  const CSV = "x,text\n1.5,a\n2.5,b\n";
  const JSONL = '{"x":1.5,"text":"a"}\n{"x":2.5,"text":"b"}\n';
  const JSON_ARRAY = '[{"x":1.5,"text":"a"},{"x":2.5,"text":"b"}]';
  const ROWS = [
    { x: 1.5, text: "a" },
    { x: 2.5, text: "b" },
  ];

  test.each([
    ["data.csv.gz", gzipSync(CSV)],
    ["data.csv.zst", zstdCompressSync(CSV)],
    ["data.jsonl.gz", gzipSync(JSONL)],
    ["data.jsonl.zst", zstdCompressSync(JSONL)],
    ["data.json.gz", gzipSync(JSON_ARRAY)],
    ["data.json.zst", zstdCompressSync(JSON_ARRAY)],
    ["DATA.CSV.GZ", gzipSync(CSV)],
    ["my.data.v1.csv.gz", gzipSync(CSV)],
  ])("loads the compressed file %s", async (name, contents) => {
    let { rows } = await importFiles([new File([contents], name)]);
    expect(rows).toEqual(ROWS);
  });

  test.each([
    ["data.csv", CSV],
    ["DATA.CSV", CSV],
    ["my.data.v1.csv", CSV],
    ["data.gz.csv", CSV],
    ["data.jsonl", JSONL],
  ])("loads the uncompressed file %s", async (name, contents) => {
    let { rows } = await importFiles([new File([contents], name)]);
    expect(rows).toEqual(ROWS);
  });

  test.each(["data", "data.gz"])("rejects %s, which does not name a format", async (name) => {
    await expect(importFiles([new File([gzipSync(CSV)], name)])).rejects.toThrow();
  });

  test.each([
    ["still compressed", gzipSync(CSV)],
    ["already decompressed by the browser", CSV],
  ])("loads a .csv.gz URL when the response is %s", async (_, body) => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(body));
    let { rows } = await importFiles([{ url: "https://example.com/v1.0/data.csv.gz?file=a.json#top.txt" }]);
    expect(rows).toEqual(ROWS);
  });
});
