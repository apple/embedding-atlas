// Copyright (c) 2026 Apple Inc. Licensed under MIT License.

import { get } from "svelte/store";
import { afterEach, describe, expect, test, vi } from "vitest";

import { devicePixelRatio } from "../src/lib/device_pixel_ratio.js";

/** A fake window whose ratio can be changed, firing "change" on the media queries listening to it. */
function fakeWindow(ratio: number) {
  let listeners = new Set<() => void>();
  let window = {
    devicePixelRatio: ratio,
    matchMedia: (_: string) => ({
      addEventListener: (_: string, f: () => void) => listeners.add(f),
      removeEventListener: (_: string, f: () => void) => listeners.delete(f),
    }),
  };
  let setRatio = (r: number) => {
    window.devicePixelRatio = r;
    [...listeners].forEach((f) => f());
  };
  vi.stubGlobal("window", window);
  return { listeners, setRatio };
}

describe("devicePixelRatio", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  test("is 1 without a window (and importing it doesn't touch window)", () => {
    expect(typeof window).toBe("undefined");
    expect(get(devicePixelRatio)).toBe(1);
  });

  test("follows the window's ratio while subscribed", () => {
    let { listeners, setRatio } = fakeWindow(2);
    let values: number[] = [];
    let unsubscribe = devicePixelRatio.subscribe((v) => values.push(v));
    expect(listeners.size).toBe(1);
    setRatio(1.5);
    setRatio(3);
    expect(values).toEqual([2, 1.5, 3]);
    // Each change replaces the media query listener rather than adding one.
    expect(listeners.size).toBe(1);
    unsubscribe();
    expect(listeners.size).toBe(0);
  });

  test("picks up a change made while unsubscribed", () => {
    let { setRatio } = fakeWindow(2);
    expect(get(devicePixelRatio)).toBe(2);
    setRatio(1.25);
    expect(get(devicePixelRatio)).toBe(1.25);
  });
});
