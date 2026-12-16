// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import * as SQL from "@uwdata/mosaic-sql";
import { describe, expect, test } from "vitest";

import { computeFieldStats } from "../src/charts/common/aggregate.js";

describe("computeFieldStats", () => {
  test("treats DECIMAL columns as quantitative", async () => {
    // Answers the DESCRIBE query with the column type, and every other query with one row of stats.
    let coordinator: any = {
      query: async (query: any) => {
        let row = query.type == "DESCRIBE_QUERY" ? { column_type: "DECIMAL(18,3)" } : { count: 2, min: 1.5, max: 2.5 };
        return { get: () => row };
      },
    };
    let stats = await computeFieldStats(coordinator, "data", SQL.column("price"));
    expect(stats?.kind).toBe("quantitative");
  });

  test("treats HUGEINT columns as quantitative", async () => {
    // HUGEINT is what DuckDB reports for 128-bit integers, including SUM() over integer columns.
    let coordinator: any = {
      query: async (query: any) => {
        let row =
          query.type == "DESCRIBE_QUERY"
            ? { column_type: "HUGEINT" }
            : { count: 2, min: 1, minPositive: 1, max: 2, mean: 1.5, median: 1.5 };
        return { get: () => row };
      },
    };
    let stats = await computeFieldStats(coordinator, "data", SQL.column("total"));
    expect(stats?.kind).toBe("quantitative");
  });

  test("treats timestamp precision columns as temporal", async () => {
    // TIMESTAMP_NS is what DuckDB reports for nanosecond timestamps (e.g. parquet written by pandas/pyarrow);
    // TIMESTAMP_S and TIMESTAMP_MS appear for explicit second/millisecond timestamp columns.
    for (let type of ["TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS"]) {
      let coordinator: any = {
        query: async (query: any) => {
          let row = query.type == "DESCRIBE_QUERY" ? { column_type: type } : { count: 2, min: 0, max: 1000 };
          return { get: () => row };
        },
      };
      let stats = await computeFieldStats(coordinator, "data", SQL.column("ts"));
      expect(stats?.kind, type).toBe("temporal");
      expect(stats?.temporal?.hasTimezone, type).toBe(false);
    }
  });
});
