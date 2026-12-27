// Copyright (c) 2026 Apple Inc. Licensed under MIT License.

import * as SQL from "@uwdata/mosaic-sql";
import { get } from "svelte/store";
import { afterAll, beforeAll, describe, expect, test, vi } from "vitest";

// Only the default category colors are needed to build a chart theme; the component
// package's built output is not required for these tests.
vi.mock("@embedding-atlas/component", () => ({
  defaultCategoryColors: ["#000000", "#ffffff"],
}));

import { ChartContextCache } from "../src/charts/chart.js";
import { inferAggregate, type FieldStats } from "../src/charts/common/aggregate.js";
import { makeScale } from "../src/charts/common/infer.js";
import { resolveChartTheme } from "../src/charts/common/theme.js";
import { ChartRuntime } from "../src/charts/spec/runtime.js";
import type { ChartSpec } from "../src/charts/spec/spec.js";

// makeScale measures label text on a 2D canvas, which Node does not provide.
vi.stubGlobal("document", {
  createElement: () => ({
    width: 0,
    height: 0,
    getContext: () => ({ font: "", measureText: (text: string) => ({ width: text.length * 6 }) }),
  }),
});

const originalTimezone = process.env.TZ;

beforeAll(() => {
  // Tokyo is UTC+9, so 06:00 UTC is 15:00 local and the two clocks disagree by 9 hours.
  process.env.TZ = "Asia/Tokyo";
});

afterAll(() => {
  if (originalTimezone === undefined) {
    delete process.env.TZ;
  } else {
    process.env.TZ = originalTimezone;
  }
});

const start = Date.UTC(2026, 0, 10, 6, 0);
const end = Date.UTC(2026, 0, 10, 18, 0);

function temporalStats(hasTimezone: boolean): FieldStats {
  return {
    field: SQL.column("ts"),
    kind: "temporal",
    temporal: { count: 720, min: start, max: end - 60_000, countNonFinite: 0, hasTimezone },
  };
}

function runtimeWithTemporalField(columnType: string, stats: Record<string, any>) {
  let clients: any[] = [];
  let filter = { update: () => {} };
  let coordinator: any = {
    connect: (client: any) => clients.push(client),
    query: async (query: any) => {
      if (query.type == "DESCRIBE_QUERY") {
        return { get: () => ({ column_type: columnType }) };
      }
      return { get: () => stats };
    },
  };
  let context: any = {
    coordinator,
    table: "events",
    id: "id",
    tables: {},
    filter,
    filterFor: () => filter,
    cache: new ChartContextCache(),
  };
  return { runtime: new ChartRuntime(context), clients };
}

describe("time axis timezone", () => {
  test("inferAggregate preserves hasTimezone from temporal field stats", () => {
    let aware = inferAggregate({ stats: temporalStats(true), binCount: 20 });
    expect(aware?.scale.type).toBe("time");
    expect(aware?.scale.hasTimezone).toBe(true);

    let naive = inferAggregate({ stats: temporalStats(false), binCount: 20 });
    expect(naive?.scale.hasTimezone).toBe(false);
  });

  test("makeScale formats time axis labels in the current timezone when hasTimezone is true", () => {
    let theme = resolveChartTheme("light");
    let axis = { desiredTickCount: 5 };

    let local = makeScale({ type: "time", domain: [start, end], hasTimezone: true }, axis, "x", theme);
    expect(local.labels.map((label) => label.text)).toEqual(["03 PM", "06 PM", "09 PM", "Jan 11", "03 AM"]);

    let utc = makeScale({ type: "time", domain: [start, end] }, axis, "x", theme);
    expect(utc.labels.map((label) => label.text)).toEqual(["06 AM", "09 AM", "12 PM", "03 PM", "06 PM"]);
  });

  test("histogram time axis uses local time for TIMESTAMPTZ columns", async () => {
    let stats = { count: 720, min: start, max: end - 60_000, countNonFinite: 0 };
    let { runtime, clients } = runtimeWithTemporalField("TIMESTAMPTZ", stats);
    let spec: ChartSpec = {
      layers: [
        { mark: "bar", filter: "$filter", encoding: { x: { field: "ts", bin: {} }, y: { aggregate: "count" } } },
      ],
    };

    await runtime.update(spec, undefined);
    expect(clients).toHaveLength(1);
    // The SQL groups by bin index; hand the runtime one row per 30-minute bin.
    clients[0].queryResult({
      numRows: 2,
      names: ["x", "y"],
      getChild: (name: string) => (name == "x" ? [0, 1] : [10, 20]),
    });

    let outputs = get(runtime.outputs);
    expect(outputs?.scale.x?.type).toBe("time");
    expect(outputs?.scale.x?.hasTimezone).toBe(true);

    let scale = makeScale(outputs!.scale.x!, outputs!.axis.x!, "x", resolveChartTheme("light"));
    expect(scale.labels.map((label) => label.text)).toEqual(["03 PM", "06 PM", "09 PM", "Jan 11", "03 AM"]);
    runtime.destroy();
  });

  test("unbinned time axis uses local time for TIMESTAMPTZ columns", async () => {
    let stats = { count: 2, min: start, max: end, countNonFinite: 0 };
    let { runtime, clients } = runtimeWithTemporalField("TIMESTAMPTZ", stats);
    let spec: ChartSpec = {
      layers: [{ mark: "point", encoding: { x: { field: "ts" }, y: { value: 1 } } }],
    };

    await runtime.update(spec, undefined);
    expect(clients).toHaveLength(1);
    clients[0].queryResult({
      numRows: 2,
      names: ["x"],
      getChild: () => [start, end],
    });

    let outputs = get(runtime.outputs);
    expect(outputs?.scale.x?.type).toBe("time");
    expect(outputs?.scale.x?.hasTimezone).toBe(true);
    runtime.destroy();
  });
});
