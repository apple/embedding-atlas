// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import * as duckdb from "@duckdb/duckdb-wasm";

// See https://duckdb.org/docs/api/wasm/instantiation

import duckdb_worker_base from "@duckdb/duckdb-wasm/dist/duckdb-browser-base.worker.js?url";
import duckdb_wasm_base from "@duckdb/duckdb-wasm/dist/duckdb-base.wasm?url";

// Threads version: not enabled yet. selectBundle() would pick it on cross-origin isolated pages (COOP/COEP),
// and queries work there, but extensions don't (tested with 1.33.1-dev114.0 / DuckDB v2.0.0):
// - The published `wasm_threads` extensions (parquet, json, fts) are built with non-shared memory and cannot
//   link against the threads bundle's shared memory, so LOAD fails with an empty error message.
//   Fixed in duckdb/extension-ci-tools#490, but the extensions have not been republished yet.
// - Even with rebuilt extensions, loading can hang with more than one thread (duckdb/duckdb-wasm#2288).
// To enable: uncomment below, add "wasm_threads" to scripts/download_duckdb_extensions.py, and
// serve the viewer with COOP/COEP headers.
// import duckdb_pthread_worker_threads from "@duckdb/duckdb-wasm/dist/duckdb-browser-threads.pthread.worker.js?url";
// import duckdb_worker_threads from "@duckdb/duckdb-wasm/dist/duckdb-browser-threads.worker.js?url";
// import duckdb_wasm_threads from "@duckdb/duckdb-wasm/dist/duckdb-threads.wasm?url";

export function extensionRepositoryUrl(pageUrl: string = window.location.href): string {
  return new URL("duckdb-wasm", pageUrl).toString();
}

export async function createDuckDB({ log = false } = {}) {
  const MANUAL_BUNDLES: duckdb.DuckDBBundles = {
    base: {
      mainModule: duckdb_wasm_base,
      mainWorker: duckdb_worker_base,
    },
    // threads: {
    //   mainModule: duckdb_wasm_threads,
    //   mainWorker: duckdb_worker_threads,
    //   pthreadWorker: duckdb_pthread_worker_threads,
    // },
  };
  // Select a bundle based on browser checks
  const bundle = await duckdb.selectBundle(MANUAL_BUNDLES);
  // Instantiate the asynchronous version of DuckDB-wasm
  const worker = new Worker(bundle.mainWorker!);
  const logger = log ? new duckdb.ConsoleLogger() : new duckdb.VoidLogger();
  const db = new duckdb.AsyncDuckDB(logger, worker);
  await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
  await db.open({
    filesystem: {
      // Suppresses the use of HTTP range requests for DuckDB-WASM running in the browser.
      forceFullHTTPReads: true,
    },
  });
  const connection = await db.connect();
  // Use a local extension repository to avoid CSP issues
  await connection.query(`SET custom_extension_repository = '${extensionRepositoryUrl()}';`);
  return { duckdb: db, connection: connection };
}
