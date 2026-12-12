// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Point } from "../utils.js";
import type { LabelWithPlacement } from "./labels.js";
import type { EmbeddingViewTheme } from "./theme.js";

/** A cluster label with the key of its layer. */
export type ClusterLabel = LabelWithPlacement & { layer: string };

// Image labels, per label canvas (so each view is notified when its images load, and they're freed with the view).
const imageCaches = new WeakMap<
  HTMLCanvasElement,
  { images: Map<string, HTMLImageElement>; labels: ClusterLabel[] | null }
>();
const xHeights = new Map<string, number>();
let scratch: HTMLCanvasElement | null = null;

/** Call `callback` when web fonts finish loading (text drawn in a canvas doesn't update by itself, unlike DOM text),
 *  after clearing the cached font metrics. Returns a function to stop. */
export function onFontsLoaded(callback: () => void): () => void {
  let fonts = typeof document != "undefined" ? document.fonts : undefined;
  if (fonts == null) {
    return () => {};
  }
  let listener = () => {
    xHeights.clear();
    callback();
  };
  fonts.addEventListener("loadingdone", listener);
  return () => fonts.removeEventListener("loadingdone", listener);
}

/** The x-height of a font (to place text like SVG's `dominant-baseline="middle"`: half the x-height above the
 *  alphabetic baseline). */
function xHeight(ctx: CanvasRenderingContext2D, font: string): number {
  let h = xHeights.get(font);
  if (h == null) {
    ctx.font = font;
    h = ctx.measureText("x").actualBoundingBoxAscent;
    xHeights.set(font, h);
  }
  return h;
}

/** Draw the visible cluster labels (at the given view scale) into a 2D canvas: text with an outline (stroke under the
 *  fill), or images. Each label is drawn opaque and composited with its layer's opacity (like an SVG element with
 *  `opacity`). Drawing into a canvas (instead of positioning SVG elements) keeps the browser from re-layerizing the
 *  page in every frame while the view moves. `onImageLoad` is called when an image label finishes loading. */
export function drawClusterLabels(
  canvas: HTMLCanvasElement,
  labels: ClusterLabel[],
  location: (x: number, y: number) => Point,
  scale: number,
  opacities: Record<string, number>,
  theme: EmbeddingViewTheme,
  width: number,
  height: number,
  pixelRatio: number,
  onImageLoad: () => void,
) {
  let pw = Math.max(1, Math.round(width * pixelRatio));
  let ph = Math.max(1, Math.round(height * pixelRatio));
  if (canvas.width != pw || canvas.height != ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  let ctx = canvas.getContext("2d");
  if (ctx == null) {
    return;
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, pw, ph);

  let cache = imageCaches.get(canvas);
  if (cache == null) {
    imageCaches.set(canvas, (cache = { images: new Map(), labels: null }));
  }
  let images = cache.images;
  // Drop the images of labels that are gone (when the labels change).
  if (cache.labels !== labels && images.size > 0) {
    let used = new Set<string>();
    for (let label of labels) {
      if (typeof label.content !== "string") {
        used.add(label.content.image);
      }
    }
    for (let key of images.keys()) {
      if (!used.has(key)) {
        images.delete(key);
      }
    }
  }
  cache.labels = labels;

  // Group the visible labels by opacity.
  let groups = new Map<number, ClusterLabel[]>();
  for (let label of labels) {
    let p = label.placement;
    if (p == null || p.minScale > scale || scale > p.maxScale) {
      continue;
    }
    let opacity = opacities[label.layer] ?? theme.clusterLabelOpacity;
    if (!(opacity > 0)) {
      continue;
    }
    let group = groups.get(opacity);
    if (group == null) {
      groups.set(opacity, (group = []));
    }
    group.push(label);
  }

  // With a single opacity (the common case), draw the labels opaque and let the compositor apply the opacity to the
  // whole canvas, which avoids a full-canvas composite per frame.
  let canvasOpacity = groups.size == 1 ? [...groups.keys()][0] : 1;
  let opacityStyle = canvasOpacity < 1 ? String(canvasOpacity) : "";
  if (canvas.style.opacity != opacityStyle) {
    canvas.style.opacity = opacityStyle;
  }

  for (let [opacity, group] of groups) {
    // Opaque labels are drawn directly, others in a scratch canvas composited with the opacity.
    let target: CanvasRenderingContext2D = ctx;
    if (opacity < 1 && groups.size > 1) {
      scratch ??= document.createElement("canvas");
      if (scratch.width != pw || scratch.height != ph) {
        scratch.width = pw;
        scratch.height = ph;
      }
      let s = scratch.getContext("2d");
      if (s == null) {
        continue;
      }
      s.setTransform(1, 0, 0, 1, 0, 0);
      s.clearRect(0, 0, pw, ph);
      target = s;
    }
    target.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    // The text style shared by the labels (the font is set per label, when it changes).
    target.textAlign = "center";
    target.textBaseline = "alphabetic";
    target.lineJoin = "round";
    target.lineCap = "round";
    target.lineWidth = 4;
    target.strokeStyle = theme.clusterLabelOutlineColor;
    target.fillStyle = theme.clusterLabelColor;
    let font = { current: "" };
    for (let label of group) {
      let at = location(label.coordinate.x, label.coordinate.y);
      drawLabel(target, label, at, theme, font, images, onImageLoad);
    }
    if (target !== ctx && scratch != null) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalAlpha = opacity;
      ctx.drawImage(scratch, 0, 0);
      ctx.globalAlpha = 1;
    }
  }
}

function drawLabel(
  ctx: CanvasRenderingContext2D,
  label: ClusterLabel,
  at: Point,
  theme: EmbeddingViewTheme,
  font: { current: string },
  images: Map<string, HTMLImageElement>,
  onImageLoad: () => void,
) {
  if (!isFinite(at.x) || !isFinite(at.y)) {
    return;
  }
  let content = label.content;
  if (typeof content !== "string") {
    let image = images.get(content.image);
    if (image == null) {
      image = new Image();
      image.onload = onImageLoad;
      image.src = content.image;
      images.set(content.image, image);
    }
    if (image.complete && image.naturalWidth > 0) {
      ctx.drawImage(image, at.x - content.width / 2, at.y - content.height / 2, content.width, content.height);
    }
    return;
  }
  let labelFont = `${label.fontSize}px ${theme.fontFamily}`;
  let baseline = xHeight(ctx, labelFont) / 2;
  if (font.current != labelFont) {
    ctx.font = labelFont;
    font.current = labelFont;
  }
  let rows = content.split("\n");
  for (let i = 0; i < rows.length; i++) {
    let y = at.y + (i - (rows.length - 1) / 2) * label.fontSize + baseline;
    ctx.strokeText(rows[i], at.x, y);
    ctx.fillText(rows[i], at.x, y);
  }
}
