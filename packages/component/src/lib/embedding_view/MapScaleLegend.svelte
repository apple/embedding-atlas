<!-- Copyright (c) 2025 Apple Inc. Licensed under MIT License. -->
<script lang="ts">
  import { onFontsLoaded } from "./label_canvas.js";

  interface Props {
    distancePerPoint: number;
    pixelRatio?: number;
    scale?: number;
    color?: string;
    fontFamily?: string;
  }

  let { distancePerPoint, pixelRatio = 1, scale = 1, color, fontFamily = "system-ui,sans-serif" }: Props = $props();

  const desiredLength = 30;
  // The longest bar: just past the 2 -> 5 step, 5 / sqrt(10) of the desired length.
  const maxLength = Math.ceil((desiredLength * 5) / Math.sqrt(10));

  function findLabelUnit(distancePerPoint: number, desiredLength: number) {
    let log10t = Math.log10(desiredLength * distancePerPoint);
    let x = Math.round(log10t);
    let offsets = [0.1, 0.2, 0.5, 1, 2, 5, 10];
    let minOffset = 0;
    let minDiff = 1e10;
    for (let d of offsets) {
      let diff = Math.abs(Math.log10(d) + x - log10t);
      if (diff < minDiff) {
        minOffset = d;
        minDiff = diff;
      }
    }
    return minOffset * Math.pow(10, x);
  }

  let height = $derived(20 * scale);
  let gap = $derived(4 * scale);
  let labelUnit = $derived(findLabelUnit(distancePerPoint, desiredLength));
  let length = $derived(labelUnit / distancePerPoint);
  let text = $derived(labelUnit.toLocaleString());
  let font = $derived(`${12 * scale}px ${fontFamily}`);

  let canvas: HTMLCanvasElement | null = $state(null);
  // Bumped when web fonts load, to measure and draw the text again.
  let fontLoads = $state(0);
  $effect(() => onFontsLoaded(() => fontLoads++));
  let textMetrics = $derived.by(() => {
    fontLoads;
    let ctx = canvas?.getContext("2d");
    if (ctx == null) {
      return null;
    }
    ctx.font = font;
    return ctx.measureText(text);
  });
  // The canvas width changes only with the label text: zooming redraws the canvas without changing the page layout
  // (which would make the browser re-layerize the whole page in every frame).
  let width = $derived(textMetrics == null ? 0 : Math.ceil(textMetrics.width) + gap + maxLength + 2);

  $effect(() => {
    if (canvas == null || textMetrics == null) {
      return;
    }
    let pw = Math.max(1, Math.round(width * pixelRatio));
    let ph = Math.round(height * pixelRatio);
    if (canvas.width != pw || canvas.height != ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    let ctx = canvas.getContext("2d")!;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, pw, ph);
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    ctx.fillStyle = color ?? getComputedStyle(canvas).color;
    // The text, placed like a line of HTML text centered in the canvas.
    ctx.font = font;
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    // (The font's ascent and descent, or the text's where they're not supported.)
    let ascent = textMetrics.fontBoundingBoxAscent ?? textMetrics.actualBoundingBoxAscent;
    let descent = textMetrics.fontBoundingBoxDescent ?? textMetrics.actualBoundingBoxDescent;
    ctx.fillText(text, 0, height / 2 + (ascent - descent) / 2);
    // The bar, with a tick at each end, snapped to device pixels.
    let snap = (v: number) => Math.round(v * pixelRatio) / pixelRatio;
    let base = Math.ceil(textMetrics.width) + gap;
    let x0 = snap(base + 0.5);
    let x1 = snap(base + length + 0.5);
    let top = (height - 6) / 2;
    let px = 1 / pixelRatio;
    ctx.fillRect(snap(base + 1), top + 2, snap(base + length + 1) - snap(base + 1), 2);
    ctx.fillRect(x0, top, Math.max(px, snap(1)), 6);
    ctx.fillRect(x1, top, Math.max(px, snap(1)), 6);
  });
</script>

<canvas bind:this={canvas} style:display="block" style:width="{width}px" style:height="{height}px"></canvas>
