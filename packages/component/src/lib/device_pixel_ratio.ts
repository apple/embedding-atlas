// Copyright (c) 2026 Apple Inc. Licensed under MIT License.

import { readable } from "svelte/store";

/**
 * A store of the display's pixel ratio (`window.devicePixelRatio`), updated when it changes (e.g., when the window
 * moves to another display). It is 1 without a window (SSR, Node, tests).
 *
 * Use this rather than `devicePixelRatio` from "svelte/reactivity/window": that one decides whether it's in a browser at
 * build time, so in our browser-targeted bundle it reads `window` as soon as the module is imported, and the bundle
 * fails to import outside a browser.
 */
export const devicePixelRatio = readable(1, (set) => {
  if (typeof window == "undefined") {
    return;
  }
  // Called on the first subscription and on each change. The media query matches only the current ratio, so listen
  // again with the new ratio each time.
  let query: MediaQueryList | null = null;
  let update = () => {
    query?.removeEventListener("change", update);
    set(window.devicePixelRatio);
    query = window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
    query.addEventListener("change", update);
  };
  update();
  return () => query?.removeEventListener("change", update);
});
