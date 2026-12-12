// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Dataflow, DataflowNode } from "@embedding-atlas/utils";

import type { BindGroups } from "./bind_groups.js";
import { beginLayerPass, layerTargets, type FramebufferTextures } from "./framebuffer.js";
import { gpuBuffer } from "./utils.js";

const WORKGROUP_SIZE = 64;
/** The u32s per density cell of the cell info (CELL_INFO_SIZE in program.wgsl). */
const CELL_INFO_SIZE = 6;

/** Draw the density map: compute what may be drawn around each density cell (`density_cell_info`), then draw the
 *  density map. */
export function makeDrawDensityMapCommand(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  module: DataflowNode<GPUShaderModule>,
  bindGroups: BindGroups,
  textures: FramebufferTextures,
  densityBuffer: DataflowNode<GPUBuffer>,
  densityWidth: DataflowNode<number>,
  densityHeight: DataflowNode<number>,
  /** The visible part of the framebuffer: the density map is only drawn there. */
  visibleRect: DataflowNode<[number, number, number, number]>,
): DataflowNode<(encoder: GPUCommandEncoder) => void> {
  const { COMPUTE, FRAGMENT } = GPUShaderStage;
  // Group 2: density_buffer_read (1), and cell_info (3), written by the compute pass and read by the draw.
  const layouts = df.derive([device], (device) => ({
    compute: device.createBindGroupLayout({
      entries: [
        { binding: 1, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: COMPUTE, buffer: { type: "storage" } },
      ],
    }),
    draw: device.createBindGroupLayout({
      entries: [
        { binding: 1, visibility: FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: FRAGMENT, buffer: { type: "read-only-storage" } },
      ],
    }),
  }));

  const cellInfoBufferSize = df.derive([densityWidth, densityHeight], (w, h) => w * h * CELL_INFO_SIZE * 4);
  const cellInfoBuffer = df.statefulDerive([device, cellInfoBufferSize, GPUBufferUsage.STORAGE], gpuBuffer);

  const groups = df.derive(
    [device, layouts, densityBuffer, cellInfoBuffer],
    (device, layouts, densityBuffer, cellInfoBuffer) => {
      let entries = [
        { binding: 1, resource: { buffer: densityBuffer } },
        { binding: 3, resource: { buffer: cellInfoBuffer } },
      ];
      return {
        compute: device.createBindGroup({ layout: layouts.compute, entries }),
        draw: device.createBindGroup({ layout: layouts.draw, entries }),
      };
    },
  );

  const cellInfoPipeline = df.derive([device, module, bindGroups.layouts, layouts], (device, module, common, layouts) =>
    device.createComputePipeline({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [common.group0, common.group1, layouts.compute],
      }),
      compute: { module: module, entryPoint: "density_cell_info" },
    }),
  );

  const pipeline = df.derive([device, module, bindGroups.layouts, layouts], (device, module, common, layouts) =>
    device.createRenderPipeline({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [common.group0, common.group1, layouts.draw],
      }),
      vertex: { entryPoint: "draw_density_map_vs", module: module },
      fragment: {
        entryPoint: "draw_density_map_fs",
        module: module,
        targets: layerTargets(textures),
      },
      primitive: { topology: "triangle-strip" },
    }),
  );

  return df.derive(
    [
      cellInfoPipeline,
      pipeline,
      bindGroups.group0,
      bindGroups.group1,
      groups,
      densityWidth,
      densityHeight,
      visibleRect,
      textures.colorTexture,
      textures.alphaTexture,
    ],
    (
      cellInfoPipeline,
      pipeline,
      group0,
      group1,
      groups,
      densityWidth,
      densityHeight,
      visibleRect,
      colorTexture,
      alphaTexture,
    ) =>
      (encoder) => {
        let compute = encoder.beginComputePass();
        compute.setPipeline(cellInfoPipeline);
        compute.setBindGroup(0, group0);
        compute.setBindGroup(1, group1);
        compute.setBindGroup(2, groups.compute);
        compute.dispatchWorkgroups(Math.ceil(densityWidth / WORKGROUP_SIZE), densityHeight);
        compute.end();

        let pass = beginLayerPass(encoder, textures, colorTexture, alphaTexture);
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group0);
        pass.setBindGroup(1, group1);
        pass.setBindGroup(2, groups.draw);
        pass.setScissorRect(...visibleRect);
        pass.draw(4);
        pass.end();
      },
  );
}
