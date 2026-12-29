// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { describe, expect, it } from "vitest";

import { resolveMessage } from "../src/renderers/messages.js";

const URL = "https://example.com/cat.png";

describe("resolveMessage", () => {
  it.each([
    ["a string", URL],
    ["an object with a url", { url: URL, detail: "low" }],
  ])("reads image_url given as %s", (_, image_url) => {
    let message = resolveMessage({ role: "user", content: [{ type: "image_url", image_url }] });

    expect(message?.content).toEqual([{ type: "image", imageUrl: URL }]);
  });

  it("ignores an empty image_url", () => {
    expect(resolveMessage({ role: "user", content: [{ image_url: null }, { image_url: {} }] })?.content).toEqual([]);
  });
});
