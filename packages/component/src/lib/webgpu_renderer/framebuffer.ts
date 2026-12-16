// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Dataflow, DataflowNode } from "@embedding-atlas/utils";

import { gpuTexture } from "./utils.js";

/** The framebuffer that layers accumulate into, with order-independent blending: the sum of premultiplied colors,
 *  and the sum of log(1 - alpha). */
export interface FramebufferTextures {
  /** Whether the framebuffer was cleared in this frame: the first layer render pass clears it (see `layerLoadOp`). */
  frameState: { cleared: boolean };
  colorTexture: DataflowNode<GPUTexture>;
  colorTextureFormat: GPUTextureFormat;
  alphaTexture: DataflowNode<GPUTexture>;
  alphaTextureFormat: GPUTextureFormat;
}

export function makeFramebufferTextures(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  framebufferWidth: DataflowNode<number>,
  framebufferHeight: DataflowNode<number>,
): FramebufferTextures {
  let colorTextureFormat: GPUTextureFormat = "rgba16float";
  let alphaTextureFormat: GPUTextureFormat = "r16float";
  let usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
  let colorTexture = df.statefulDerive(
    [device, framebufferWidth, framebufferHeight, colorTextureFormat, usage],
    gpuTexture,
  );
  let alphaTexture = df.statefulDerive(
    [device, framebufferWidth, framebufferHeight, alphaTextureFormat, usage],
    gpuTexture,
  );
  return {
    frameState: { cleared: true },
    colorTexture: colorTexture,
    alphaTexture: alphaTexture,
    colorTextureFormat: colorTextureFormat,
    alphaTextureFormat: alphaTextureFormat,
  };
}

/** The load op of a layer render pass: the first pass of the frame clears the framebuffer. */
function layerLoadOp(textures: FramebufferTextures): GPULoadOp {
  if (textures.frameState.cleared) {
    return "load";
  }
  textures.frameState.cleared = true;
  return "clear";
}

/** The color targets of a layer pipeline: additive blending into the color and log(1 - alpha) textures. */
export function layerTargets(textures: FramebufferTextures): GPUColorTargetState[] {
  const blend: GPUBlendState = {
    color: { srcFactor: "one", dstFactor: "one" },
    alpha: { srcFactor: "one", dstFactor: "one" },
  };
  return [
    { format: textures.colorTextureFormat, blend },
    { format: textures.alphaTextureFormat, blend },
  ];
}

/** Begin a layer render pass into the framebuffer (`colorTexture` and `alphaTexture` are the current values of the
 *  textures' nodes). */
export function beginLayerPass(
  encoder: GPUCommandEncoder,
  textures: FramebufferTextures,
  colorTexture: GPUTexture,
  alphaTexture: GPUTexture,
): GPURenderPassEncoder {
  let loadOp = layerLoadOp(textures);
  return encoder.beginRenderPass({
    colorAttachments: [
      { clearValue: [0, 0, 0, 0], loadOp, storeOp: "store", view: colorTexture.createView() },
      { clearValue: [0, 0, 0, 0], loadOp, storeOp: "store", view: alphaTexture.createView() },
    ],
  });
}
