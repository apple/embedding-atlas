// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { Selection } from "@uwdata/mosaic-core";
import * as SQL from "@uwdata/mosaic-sql";
import { describe, expect, it } from "vitest";

import type { SearchResultItem } from "../src/search/search";
import { SearchStore } from "../src/stores/search_store";

function makeStore(selection = Selection.crossfilter()) {
  const store = new SearchStore();
  store.config.set({
    coordinator: null as any,
    table: "data",
    id: "id",
    getCurrentPredicate: () => null,
    getColumns: () => [],
    selection,
  });
  return { store, selection };
}

function setSearchResult(store: SearchStore, ids: any[]) {
  const items: SearchResultItem[] = ids.map((id) => ({ id, fields: {} }));
  store.result.set({
    query: "alpha",
    mode: "full-text",
    limit: 500,
    label: "alpha",
    highlight: "alpha",
    overlay: { nodes: ids },
    items,
  });
}

function predicateStrings(selection: Selection): string[] {
  return (selection.predicate(null) as any[]).map((p) => p.toString());
}

describe("select search results", () => {
  it("turns the current search results into a selection", () => {
    const { store, selection } = makeStore();
    setSearchResult(store, [1, "two"]);
    store.selectResults();
    expect(selection.clauses).toHaveLength(1);
    expect(predicateStrings(selection)).toEqual(["(\"id\" IN (1, 'two'))"]);
  });

  it("combines the results with existing filters", () => {
    const { store, selection } = makeStore();
    selection.update({
      source: {},
      clients: new Set(),
      value: "x",
      predicate: SQL.asVerbatim("category = 'a'"),
    });
    setSearchResult(store, [3]);
    store.selectResults();
    expect(predicateStrings(selection)).toEqual(["category = 'a'", '("id" IN (3))']);
  });

  it("replaces the previous result selection when used again", () => {
    const { store, selection } = makeStore();
    setSearchResult(store, [1]);
    store.selectResults();
    setSearchResult(store, [2]);
    store.selectResults();
    expect(predicateStrings(selection)).toEqual(['("id" IN (2))']);
  });
});
