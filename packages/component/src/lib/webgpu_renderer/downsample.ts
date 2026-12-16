// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Dataflow, DataflowNode } from "@embedding-atlas/utils";

import type { BindGroups } from "./bind_groups.js";
import { POINT_CHUNK } from "./draw_points.js";
import { dispatch2D, gpuBuffer } from "./utils.js";

export interface DownsampleResources {
  uniformBuffer: DataflowNode<GPUBuffer>;
  countersBuffer: DataflowNode<GPUBuffer>;
  pointIndexBuffer: DataflowNode<GPUBuffer>;
  /** Group 3 of the compute passes: the uniforms, the counters and the accepted point indices (read-write). */
  bindGroupLayout: DataflowNode<GPUBindGroupLayout>;
  bindGroup: DataflowNode<GPUBindGroup>;
  /** Group 2 of the downsampled draw: the accepted point indices and the counters (read-only). */
  vertexBindGroupLayout: DataflowNode<GPUBindGroupLayout>;
  vertexBindGroup: DataflowNode<GPUBindGroup>;
}

/** The initial counters: the indexed indirect draw of chunks of POINT_CHUNK points (no chunks yet), and the
 *  COUNTER_* values (see program.wgsl). */
function initialCounters() {
  return new Uint32Array([POINT_CHUNK * 6, 0, 0, 0, 0, 0, 0, 0]);
}

export interface DownsampleConfig {
  maxPoints: number;
  densityWeight: number;
  /** The number of 4-category groups of the density. */
  densityGroupCount: number;
}

export interface DownsampleCommands {
  /** Append the points whose footprint overlaps the framebuffer to the accepted points (no downsampling). */
  cull: (encoder: GPUCommandEncoder) => void;
  /** Accept the visible points, sampled with a probability based on their density if there are more than
   *  `maxPoints`. */
  downsample: (encoder: GPUCommandEncoder, config: DownsampleConfig) => void;
}

export function makeDownsampleResources(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  count: DataflowNode<number>,
): DownsampleResources {
  // DownsampleUniforms in program.wgsl (render_limit, density_weight, density_group_count).
  const uniformBuffer = df.statefulDerive(
    [device, df.value(16), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST],
    gpuBuffer,
  );

  // The indexed indirect draw arguments, then the COUNTER_* values (see downsample_counters in program.wgsl).
  const countersBuffer = df.statefulDerive(
    [device, df.value(32), GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST],
    gpuBuffer,
  );

  // The indices of the accepted points (4 bytes per point).
  const pointBufferSize = df.derive([count], (c) => Math.max(4, c * 4));
  const pointIndexBuffer = df.statefulDerive([device, pointBufferSize, GPUBufferUsage.STORAGE], gpuBuffer);

  const { COMPUTE, VERTEX } = GPUShaderStage;
  const bindGroupLayout = df.derive([device], (device) =>
    device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: COMPUTE, buffer: { type: "storage" } }, // downsample_counters
        { binding: 2, visibility: COMPUTE, buffer: { type: "storage" } }, // point_indices
      ],
    }),
  );
  const bindGroup = df.derive(
    [device, bindGroupLayout, uniformBuffer, countersBuffer, pointIndexBuffer],
    (device, layout, uniform, counters, pointIndices) =>
      device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: uniform } },
          { binding: 1, resource: { buffer: counters } },
          { binding: 2, resource: { buffer: pointIndices } },
        ],
      }),
  );

  const vertexBindGroupLayout = df.derive([device], (device) =>
    device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: VERTEX, buffer: { type: "read-only-storage" } }, // point_indices_read
        { binding: 1, visibility: VERTEX, buffer: { type: "read-only-storage" } }, // accepted_count_read
      ],
    }),
  );
  const vertexBindGroup = df.derive(
    [device, vertexBindGroupLayout, pointIndexBuffer, countersBuffer],
    (device, layout, pointIndices, counters) =>
      device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: pointIndices } },
          { binding: 1, resource: { buffer: counters } },
        ],
      }),
  );

  return {
    uniformBuffer,
    countersBuffer,
    pointIndexBuffer,
    bindGroupLayout,
    bindGroup,
    vertexBindGroupLayout,
    vertexBindGroup,
  };
}

export function makeDownsampleCommand(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  module: DataflowNode<GPUShaderModule>,
  bindGroups: BindGroups,
  /** A density (vec4<f16> per cell, see program.wgsl), for the density of each point. */
  densityBuffer: DataflowNode<GPUBuffer>,
  resources: DownsampleResources,
  count: DataflowNode<number>,
): DataflowNode<DownsampleCommands> {
  // Group 2: the density (density_buffer_read, binding 1). This keeps the passes under the limit of 8 storage buffers
  // per stage: group 1 (3) + the density (1) + group 3 (2).
  const densityLayout = df.derive([device], (device) =>
    device.createBindGroupLayout({
      entries: [{ binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }],
    }),
  );
  const densityBindGroup = df.derive([device, densityLayout, densityBuffer], (device, layout, buffer) =>
    device.createBindGroup({ layout, entries: [{ binding: 1, resource: { buffer } }] }),
  );

  const pipelines = df.derive(
    [device, module, bindGroups.layouts, densityLayout, resources.bindGroupLayout],
    (device, module, layouts, densityLayout, group3Layout) => {
      let layout = device.createPipelineLayout({
        bindGroupLayouts: [layouts.group0, layouts.group1, densityLayout, group3Layout],
      });
      let pipeline = (entryPoint: string) => device.createComputePipeline({ layout, compute: { module, entryPoint } });
      return {
        cull: pipeline("points_cull"),
        // Pass 1 of downsampling: count the visible points and find their max density.
        viewportCull: pipeline("downsample_viewport_cull"),
        // Pass 2: accept points (with a probability based on their density) and append them to point_indices.
        densitySample: pipeline("downsample_density_sample"),
      };
    },
  );

  return df.derive(
    [
      device,
      pipelines,
      bindGroups.group0,
      bindGroups.group1,
      densityBindGroup,
      resources.bindGroup,
      resources.uniformBuffer,
      resources.countersBuffer,
      count,
    ],
    (device, pipelines, group0, group1, densityGroup, group3, uniformBuffer, countersBuffer, count) => {
      let run = (encoder: GPUCommandEncoder, pipeline: GPUComputePipeline) => {
        let pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group0);
        pass.setBindGroup(1, group1);
        pass.setBindGroup(2, densityGroup);
        pass.setBindGroup(3, group3);
        pass.dispatchWorkgroups(...dispatch2D(count));
        pass.end();
      };
      return {
        cull: (encoder) => {
          // Reset the counters (and the indirect draw arguments: no chunks).
          device.queue.writeBuffer(countersBuffer, 0, initialCounters());
          if (count > 0) {
            run(encoder, pipelines.cull);
          }
        },
        downsample: (encoder, config) => {
          device.queue.writeBuffer(countersBuffer, 0, initialCounters());
          if (count == 0 || config.maxPoints <= 0) {
            return;
          }
          let uniforms = new DataView(new ArrayBuffer(16));
          uniforms.setUint32(0, config.maxPoints, true);
          uniforms.setFloat32(4, config.densityWeight, true);
          uniforms.setUint32(8, config.densityGroupCount, true);
          device.queue.writeBuffer(uniformBuffer, 0, uniforms.buffer);
          run(encoder, pipelines.viewportCull);
          run(encoder, pipelines.densitySample);
        },
      };
    },
  );
}
