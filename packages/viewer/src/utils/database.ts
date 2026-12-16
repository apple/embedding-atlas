// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { Coordinator, restConnector, wasmConnector, type Selection } from "@uwdata/mosaic-core";
import * as SQL from "@uwdata/mosaic-sql";

import { isFloatingPointDBType, jsTypeFromDBType, type ColumnDesc, type JSType, type TableDesc } from "./db_types.js";
import { createDuckDB } from "./duckdb.js";

// Re-export the pure type-classification helpers so existing imports from
// "./database.js" keep working.
export { isFloatingPointDBType, jsTypeFromDBType, type ColumnDesc, type JSType, type TableDesc };

/** Initialize the database connector for a Mosaic coordinator */
export async function initializeDatabase(
  coordinator: Coordinator,
  type: "wasm" | "rest",
  uri: string | null | undefined = undefined,
) {
  if (type == "wasm") {
    // Only the in-browser connector needs a DuckDB-WASM instance; rest queries a server.
    const db = await createDuckDB();
    const conn = wasmConnector({ duckdb: db.duckdb, connection: db.connection });
    coordinator.databaseConnector(conn);
  } else if (type == "rest") {
    const conn = restConnector({ uri: uri ?? "" });
    coordinator.databaseConnector(conn);
  }
}

/** Convert a Mosaic predicate to SQL string */
export function predicateToString(predicate: ReturnType<Selection["predicate"]>): string | null {
  if (predicate == null) {
    return null;
  }
  if (predicate instanceof Array) {
    if (predicate.length == 0) {
      return null;
    }
    return SQL.and(predicate).toString().trim();
  }
  if (typeof predicate == "string") {
    return predicate.trim();
  }
  if (typeof predicate == "boolean") {
    return SQL.literal(predicate).toString();
  }
  return predicate.toString().trim();
}

export function resolveSQLTemplate(template: string, vars: Record<string, string>): string {
  return template.replace(/\$([a-zA-Z][a-zA-Z0-9\_]+)/g, (original, name) => {
    if (vars[name] != undefined) {
      return vars[name];
    } else {
      return original;
    }
  });
}

export async function columnDescriptions(coordinator: Coordinator, table: string): Promise<ColumnDesc[]> {
  let result = Array.from(await coordinator.query(`DESCRIBE ${table}`));
  return result.map((column) => ({
    name: column.column_name,
    type: column.column_type,
    jsType: jsTypeFromDBType(column.column_type),
  }));
}

export async function distinctCount(coordinator: Coordinator, table: string, column: string): Promise<number> {
  let r = await coordinator.query(`SELECT COUNT(DISTINCT ${SQL.column(column)}) AS count FROM ${table}`);
  return r.get(0).count;
}

/** The number of distinct non-null values of an expression (optionally of the rows matching a predicate). */
export async function distinctCountExpr(
  coordinator: Coordinator,
  table: string,
  expr: SQL.ExprNode,
  predicate: SQL.ExprNode | null = null,
): Promise<number> {
  let q = SQL.Query.from(table).select({ count: SQL.sql`COUNT(DISTINCT ${expr})::INT` });
  if (predicate != null) {
    q = q.where(predicate);
  }
  let r: any = await coordinator.query(q);
  return Number(r.get(0).count);
}
