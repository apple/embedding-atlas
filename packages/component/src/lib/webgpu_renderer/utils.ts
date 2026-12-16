// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

/** Request a WebGPU device with `shader-f16` and the given features; null if any of them is unsupported. */
export async function requestWebGPUDevice(requiredFeatures: GPUFeatureName[] = []): Promise<GPUDevice | null> {
  if (
    navigator.gpu == undefined ||
    navigator.gpu.requestAdapter == undefined ||
    navigator.gpu.wgslLanguageFeatures == undefined
  ) {
    return null;
  }

  let adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    console.error("Could not request WebGPU adapter");
    return null;
  }

  let features: GPUFeatureName[] = ["shader-f16", ...requiredFeatures];
  let missing = features.filter((f) => !adapter.features.has(f));
  if (missing.length > 0) {
    console.error("WebGPU adapter does not support required features:", missing.join(", "));
    return null;
  }

  let descriptors: GPUDeviceDescriptor[] = [
    // First attempt to request the maximum limit
    {
      requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      },
      requiredFeatures: features,
    },
    // If we cannot get the maximum limit, try lower limits
    ...[512, 256, 128, 64, 32].map((sz): GPUDeviceDescriptor => ({
      requiredLimits: {
        maxBufferSize: Math.min(sz * 1048576, adapter.limits.maxBufferSize),
        maxStorageBufferBindingSize: Math.min(sz * 1048576, adapter.limits.maxStorageBufferBindingSize),
      },
      requiredFeatures: features,
    })),
  ];

  for (let descriptor of descriptors) {
    try {
      return await adapter.requestDevice(descriptor);
    } catch (error) {
      console.error(error);
      continue;
    }
  }
  return null;
}

export function correctedBufferSize(size: number): number {
  if (size == 0) {
    size = 4;
  }
  if (size % 4 != 0) {
    size += 4 - (size % 4);
  }
  return size;
}

export function gpuBuffer(
  state: {
    buffer?: GPUBuffer;
    byteSize?: number;
    usage?: GPUBufferUsageFlags;
    destroy?: () => void;
  },
  device: GPUDevice,
  byteSize: number,
  usage: GPUBufferUsageFlags,
): GPUBuffer {
  if (state.buffer == null || state.byteSize != byteSize || state.usage != usage) {
    if (state.buffer != null) {
      state.buffer.destroy();
    }
    state.buffer = device.createBuffer({ size: correctedBufferSize(byteSize), usage: usage });
    state.byteSize = byteSize;
    state.usage = usage;
    state.destroy = () => {
      // Forget the buffer, so that the next call creates one (instead of returning the destroyed buffer).
      state.buffer?.destroy();
      state.buffer = undefined;
    };
  }
  return state.buffer;
}

export function gpuBufferData(
  state: {
    buffer?: GPUBuffer;
    data?: BufferSource | null;
    destroy?: () => void;
  },
  device: GPUDevice,
  buffer: GPUBuffer,
  data: BufferSource | null,
) {
  if (state.buffer !== buffer || state.data !== data) {
    if (data != null) {
      if (data.byteLength % 4 != 0) {
        let n = data.byteLength - (data.byteLength % 4);
        device.queue.writeBuffer(buffer, 0, data, 0, n);
        if (data instanceof Uint8Array) {
          let remaining = new Uint8Array(4);
          for (let i = 0; i < 4; i++) {
            if (n + i < data.length) {
              remaining[i] = data[n + i];
            }
          }
          device.queue.writeBuffer(buffer, n, remaining);
        }
      } else {
        device.queue.writeBuffer(buffer, 0, data, 0);
      }
    } else {
      device.queue.writeBuffer(buffer, 0, new ArrayBuffer(buffer.size));
    }
    state.buffer = buffer;
    state.data = data;
  }
  return buffer;
}

export function gpuTexture(
  state: {
    texture?: GPUTexture;
    width?: number;
    height?: number;
    format?: GPUTextureFormat;
    usage?: GPUTextureUsageFlags;
    destroy?: () => void;
  },
  device: GPUDevice,
  width: number,
  height: number,
  format: GPUTextureFormat,
  usage: GPUTextureUsageFlags,
): GPUTexture {
  if (
    state.texture == null ||
    state.width != width ||
    state.height != height ||
    state.format != format ||
    state.usage != usage
  ) {
    if (state.texture != null) {
      state.texture.destroy();
    }
    state.texture = device.createTexture({ size: [width, height], format: format, usage: usage });
    state.width = width;
    state.height = height;
    state.format = format;
    state.usage = usage;
    state.destroy = () => {
      state.texture?.destroy();
      state.texture = undefined;
    };
  }
  return state.texture;
}

/** The threads per row of `dispatch2D` (256 workgroups of 256 threads): a thread's index is `id.y * 65536 + id.x`. */
export const DISPATCH_2D_STRIDE = 65536;

/** The workgroups of a dispatch of `count` threads in workgroups of 256 (at least one workgroup): one row of up to 256
 *  workgroups, or rows of 256 (see `DISPATCH_2D_STRIDE`). */
export function dispatch2D(count: number): [number, number] {
  let workgroups = Math.ceil(count / 256);
  return workgroups <= 256 ? [Math.max(1, workgroups), 1] : [256, Math.ceil(count / DISPATCH_2D_STRIDE)];
}
