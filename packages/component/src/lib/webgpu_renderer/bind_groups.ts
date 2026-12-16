// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Dataflow, DataflowNode } from "@embedding-atlas/utils";

import type { DataBuffers, DensityBuffers } from "./renderer.js";

/** The bind group layouts shared by the renderer's pipelines (created once per renderer). Downsampling has its own
 *  group 2 and 3 layouts (see downsample.ts), as does the density map's group 2 (see draw_density_map.ts). */
export interface BindGroupLayouts {
  group0: GPUBindGroupLayout;
  group1: GPUBindGroupLayout;
  group2A: GPUBindGroupLayout;
  group2Blur: GPUBindGroupLayout;
  /** The framebuffer textures, for gamma correction. */
  group3: GPUBindGroupLayout;
}

export interface BindGroups {
  layouts: DataflowNode<BindGroupLayouts>;
  group0: DataflowNode<GPUBindGroup>;
  group1: DataflowNode<GPUBindGroup>;
  group2A: DataflowNode<GPUBindGroup>;
  group2Blur: DataflowNode<GPUBindGroup>;
}

export function makeBindGroupLayouts(device: GPUDevice): BindGroupLayouts {
  const { COMPUTE, VERTEX, FRAGMENT } = GPUShaderStage;
  return {
    // Group 0: the uniforms.
    group0: device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: COMPUTE | VERTEX | FRAGMENT, buffer: { type: "uniform" } }],
    }),
    // Group 1: the points (x, y, category).
    group1: device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: COMPUTE | VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: COMPUTE | VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: COMPUTE | VERTEX, buffer: { type: "read-only-storage" } },
      ],
    }),
    // Group 2 of the accumulation: count_buffer (0).
    group2A: device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: COMPUTE, buffer: { type: "storage" } }],
    }),
    // Group 2 of the blur: count_buffer (0), density_buffer (1), blur_swap_buffer (2).
    group2Blur: device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: COMPUTE, buffer: { type: "storage" } },
        { binding: 1, visibility: COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: COMPUTE, buffer: { type: "storage" } },
      ],
    }),
    group3: device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: FRAGMENT, sampler: { type: "non-filtering" } },
        { binding: 1, visibility: FRAGMENT, texture: { sampleType: "float" } },
        { binding: 2, visibility: FRAGMENT, texture: { sampleType: "float" } },
      ],
    }),
  };
}

export function makeBindGroups(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  layouts: DataflowNode<BindGroupLayouts>,
  uniformBuffer: DataflowNode<GPUBuffer>,
  dataBuffers: DataBuffers,
  densityBuffers: DensityBuffers,
): BindGroups {
  let group0 = df.derive([device, layouts, uniformBuffer], (device, layouts, uniformBuffer) =>
    device.createBindGroup({
      layout: layouts.group0,
      entries: [{ binding: 0, resource: { buffer: uniformBuffer } }],
    }),
  );
  let group1 = df.derive(
    [device, layouts, dataBuffers.x, dataBuffers.y, dataBuffers.category],
    (device, layouts, x, y, category) =>
      device.createBindGroup({
        layout: layouts.group1,
        entries: [
          { binding: 0, resource: { buffer: x } },
          { binding: 1, resource: { buffer: y } },
          { binding: 2, resource: { buffer: category } },
        ],
      }),
  );
  let group2A = df.derive([device, layouts, densityBuffers.countBuffer], (device, layouts, countBuffer) =>
    device.createBindGroup({
      layout: layouts.group2A,
      entries: [{ binding: 0, resource: { buffer: countBuffer } }],
    }),
  );
  let group2Blur = df.derive(
    [device, layouts, densityBuffers.countBuffer, densityBuffers.densityBuffer, densityBuffers.swapBuffer],
    (device, layouts, countBuffer, densityBuffer, swapBuffer) =>
      device.createBindGroup({
        layout: layouts.group2Blur,
        entries: [
          { binding: 0, resource: { buffer: countBuffer } },
          { binding: 1, resource: { buffer: densityBuffer } },
          { binding: 2, resource: { buffer: swapBuffer } },
        ],
      }),
  );
  return { layouts, group0, group1, group2A, group2Blur };
}
