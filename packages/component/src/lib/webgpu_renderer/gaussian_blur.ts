// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Dataflow, DataflowNode } from "@embedding-atlas/utils";

import type { BindGroups } from "./bind_groups.js";

const WORKGROUP_SIZE = 64;
/** The cells computed by each thread (BLUR_OUTPUTS in program.wgsl). */
const BLUR_OUTPUTS = 8;

export function makeGaussianBlurCommand(
  df: Dataflow,
  device: DataflowNode<GPUDevice>,
  module: DataflowNode<GPUShaderModule>,
  bindGroups: BindGroups,
  width: DataflowNode<number>,
  height: DataflowNode<number>,
  categoryCount: DataflowNode<number>,
  /** Only the first (vertical) pass, into blur_swap_buffer (for densities only used for downsampling, which reads it). */
  firstPassOnly: boolean = false,
): DataflowNode<(encoder: GPUCommandEncoder) => void> {
  let pipelines = df.derive([device, module, bindGroups.layouts], (device, module, layouts) => {
    let layout = device.createPipelineLayout({
      bindGroupLayouts: [layouts.group0, layouts.group1, layouts.group2Blur],
    });
    return [
      device.createComputePipeline({ layout, compute: { module: module, entryPoint: "gaussian_blur_stage_1" } }),
      device.createComputePipeline({ layout, compute: { module: module, entryPoint: "gaussian_blur_stage_2" } }),
    ];
  });
  return df.derive(
    [pipelines, bindGroups.group0, bindGroups.group1, bindGroups.group2Blur, width, height, categoryCount],
    ([pipeline1, pipeline2], group0, group1, group2Blur, width, height, categoryCount) =>
      (encoder) => {
        // For each group of 4 categories, one thread per BLUR_OUTPUTS cells along the axis (see program.wgsl).
        let groups = Math.ceil(categoryCount / 4);
        let pass = encoder.beginComputePass();
        pass.setBindGroup(0, group0);
        pass.setBindGroup(1, group1);
        pass.setBindGroup(2, group2Blur);
        // Vertical pass (count_buffer -> blur_swap_buffer).
        pass.setPipeline(pipeline1);
        pass.dispatchWorkgroups(Math.ceil(width / WORKGROUP_SIZE), Math.ceil(height / BLUR_OUTPUTS), groups);
        // Horizontal pass (blur_swap_buffer -> density_buffer).
        if (!firstPassOnly) {
          pass.setPipeline(pipeline2);
          pass.dispatchWorkgroups(Math.ceil(width / BLUR_OUTPUTS / WORKGROUP_SIZE), height, groups);
        }
        pass.end();
      },
  );
}
