<!-- Copyright (c) 2025 Apple Inc. Licensed under MIT License. -->
<script>
  import { onMount } from "svelte";

  import { EmbeddingViewMosaic as Component } from "../dist/index.js";

  /** @type import("../dist/index.js").EmbeddingViewMosaicProps */
  let props = $props();

  /** @type {HTMLElement} */
  let container;

  onMount(() => {
    let component = new Component(container, props);
    // The keys of the props from the last update. A prop that is no longer given is reset to undefined
    // (so it falls back to its default), instead of keeping its last value.
    let lastKeys = Object.keys(props);

    $effect(() => {
      /** @type {Record<string, any>} */
      let updates = { ...props };
      for (let key of lastKeys) {
        if (!(key in updates)) {
          updates[key] = undefined;
        }
      }
      lastKeys = Object.keys(props);
      component.update(updates);
    });

    return () => {
      component.destroy();
    };
  });
</script>

<div bind:this={container} style:display="flex"></div>
