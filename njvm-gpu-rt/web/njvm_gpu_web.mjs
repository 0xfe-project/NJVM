// njvm_gpu_web.mjs — zero-dependency WebGPU host glue for njvm::wasm heterogeneous
// wasm32 + WGSL modules (format = NJVM_GPU_FORMAT_WGSL = 3).
//
// Reads the 40-byte njvm_gpu_desc_t + inline WGSL source directly out of a
// WebAssembly.Memory at the address the wasm module passes as desc_ptr, caches one
// GPUComputePipeline per desc_ptr, and maintains a single shared linear storage heap
// (GPUBuffer, STORAGE | COPY_SRC | COPY_DST) with an 8-byte-aligned bump+free-list
// byte allocator for njvm_gpu_buf_alloc/free/upload/download. Standard ESM exports;
// no bundler, no npm dependency — usable from browsers or directly under Node.
//
// njvm_gpu_buf_t — Wasm32 (ILP32) ABI layout written by njvm_gpu_buf_alloc, 32 bytes,
// 8-byte aligned (matches C struct njvm_gpu_buf in njvm-gpu-rt/include/njvm_gpu_rt.h
// compiled for wasm32 ILP32 where void* is 4 bytes and uint64_t is 8-byte aligned):
//   offset  0: host_ptr     u32   (0: allocations live in the shared GPU storage heap)
//   offset  4: _pad         u32   (natural alignment padding before u64 device_addr)
//   offset  8: device_addr  u64   (little-endian byte offset into the shared heap)
//   offset 16: size         u64   (little-endian byte size requested by buf_alloc)
//   offset 24: handle       u32   (opaque allocator handle; 0 is invalid)
//   offset 28: _pad2        u32   (trailing padding to 32-byte, 8-byte-aligned size)
export const NJVM_GPU_BUF_T_SIZE = 32;
export const NJVM_GPU_BUF_OFF_HOST_PTR = 0;
export const NJVM_GPU_BUF_OFF_DEVICE_ADDR = 8;
export const NJVM_GPU_BUF_OFF_SIZE = 16;
export const NJVM_GPU_BUF_OFF_HANDLE = 24;

export const NJVM_GPU_DESC_MAGIC = 0x4e4a4750; // 'NJGP'
export const NJVM_GPU_FORMAT_SPIRV = 1;
export const NJVM_GPU_FORMAT_MSL = 2;
export const NJVM_GPU_FORMAT_WGSL = 3;
export const NJVM_GPU_DESC_SIZE = 40;

export const NJVM_GPU_OK = 0;
export const NJVM_GPU_ERR_INVALID_ARG = -1;
export const NJVM_GPU_ERR_NO_DEVICE = -2;
export const NJVM_GPU_ERR_FORMAT = -3;
export const NJVM_GPU_ERR_COMPILE = -4;
export const NJVM_GPU_ERR_ALLOC = -5;
export const NJVM_GPU_ERR_DISPATCH = -6;
export const NJVM_GPU_ERR_UNSUPPORTED = -7;

const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
const GPU_BUFFER_USAGE_COPY_SRC = 0x0004;
const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
const GPU_BUFFER_USAGE_STORAGE = 0x0080;
const GPU_MAP_MODE_READ = 0x0001;
const GPU_SHADER_STAGE_COMPUTE = 0x0004;

const HEAP_INITIAL_BYTES = 1 << 20; // 1 MiB; grown (doubled) on demand.

function align8(n) {
  return (n + 7) & ~7;
}

function align4(n) {
  return (n + 3) & ~3;
}

/** Extract the @compute entry point function name from WGSL source. */
export function parseWgslComputeEntryPoint(wgsl) {
  const match = /@compute\b[\s\S]*?\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/.exec(wgsl);
  return match ? match[1] : 'main';
}

/** Error thrown by NjvmGpuRuntime methods; carries the matching NJVM_GPU_ERR_* code. */
export class NjvmGpuError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'NjvmGpuError';
    this.code = code;
  }
}

/**
 * Default backend: real navigator.gpu (browser, or Node with a WebGPU polyfill).
 * Supply a custom `backend` object with `async requestDevice()` via
 * `createNjvmGpuRuntime({ backend })` to test without a real WebGPU device.
 */
class DefaultWebGpuBackend {
  async requestDevice() {
    const gpu = typeof navigator !== 'undefined' ? navigator.gpu : undefined;
    if (!gpu) return null;
    const adapter = await gpu.requestAdapter();
    if (!adapter) return null;
    return adapter.requestDevice();
  }
}

/** 8-byte-aligned bump + first-fit-free-list byte allocator over the shared heap.
 *  Offset [0, 8) is reserved as a NULL guard slot so valid device_addr values are always >= 8. */
class HeapAllocator {
  constructor() {
    this.cursor = 8;
    this.freeList = [];
  }

  alloc(size) {
    const need = align8(Math.max(1, size));
    for (let i = 0; i < this.freeList.length; i++) {
      const blk = this.freeList[i];
      if (blk.size >= need) {
        const offset = blk.offset;
        if (blk.size === need) {
          this.freeList.splice(i, 1);
        } else {
          blk.offset += need;
          blk.size -= need;
        }
        return offset;
      }
    }
    const offset = this.cursor;
    this.cursor += need;
    return offset;
  }

  free(offset, size) {
    this.freeList.push({ offset, size: align8(Math.max(1, size)) });
  }

  get required() {
    return this.cursor;
  }
}

/**
 * Synchronous readback bridge built on SharedArrayBuffer + Atomics.wait.
 *
 * Intended for a Web Worker / Node Worker thread running the Wasm instance while
 * the main thread (or GPU owner thread) drives async WebGPU `mapAsync` readback.
 *
 * Layout of `controlSab` (Int32Array, >= 16 bytes):
 *   [0] state: 0 = idle, 1 = request pending, 2 = done OK, <0 = error code
 *   [1] byte length written into `dataSab`
 *
 * Worker side passes `{ syncDownload: createAtomicsSyncDownload(controlSab, dataSab, postReq) }`
 * to `createNjvmGpuRuntime(...)`. Owner thread receives the request, copies bytes
 * into `dataSab`, writes `[1] = len`, `Atomics.store(ctrl, 0, 2)`, `Atomics.notify(ctrl, 0, 1)`.
 */
export function createAtomicsSyncDownload(controlSab, dataSab, sendRequest, timeoutMs = 30000) {
  const ctrl = new Int32Array(controlSab);
  const dataBytes = new Uint8Array(dataSab);
  return function syncDownload(handle, byteLen, srcOffset, dstBytes) {
    if (byteLen > dataBytes.byteLength) {
      throw new NjvmGpuError(
        NJVM_GPU_ERR_INVALID_ARG,
        'syncDownload transfer (' + byteLen + 'B) exceeds SharedArrayBuffer capacity (' + dataBytes.byteLength + 'B)',
      );
    }
    Atomics.store(ctrl, 0, 1);
    Atomics.store(ctrl, 1, 0);
    sendRequest({ handle, len: byteLen, srcOffset });
    const waitRes = Atomics.wait(ctrl, 0, 1, timeoutMs);
    if (waitRes === 'timed-out') {
      Atomics.store(ctrl, 0, 0);
      throw new NjvmGpuError(NJVM_GPU_ERR_DISPATCH, 'syncDownload timed out waiting on Atomics.wait');
    }
    const status = Atomics.load(ctrl, 0);
    const copied = Atomics.load(ctrl, 1);
    Atomics.store(ctrl, 0, 0);
    if (status !== 2) {
      throw new NjvmGpuError(status < 0 ? status : NJVM_GPU_ERR_DISPATCH, 'syncDownload failed with status ' + status);
    }
    dstBytes.set(dataBytes.subarray(0, Math.min(byteLen, copied)));
  };
}

/**
 * Complete a single SharedArrayBuffer + Atomics.wait readback request on the GPU owner thread.
 */
export async function fulfillAtomicsSyncDownload(rt, controlSab, dataSab, req) {
  const ctrl = new Int32Array(controlSab);
  const dataBytes = new Uint8Array(dataSab);
  try {
    const bytes = await rt.downloadBufBytes(req.handle, req.len, req.srcOffset);
    dataBytes.set(bytes, 0);
    Atomics.store(ctrl, 1, bytes.byteLength);
    Atomics.store(ctrl, 0, 2);
  } catch (e) {
    const code = e instanceof NjvmGpuError ? e.code : NJVM_GPU_ERR_DISPATCH;
    Atomics.store(ctrl, 1, 0);
    Atomics.store(ctrl, 0, code < 0 ? code : NJVM_GPU_ERR_DISPATCH);
  }
  Atomics.notify(ctrl, 0, 1);
}

/**
 * A runtime bound to one heterogeneous wasm32+WGSL module instance: one WebGPU
 * device, one shared linear storage heap, one pipeline cache keyed by desc_ptr.
 *
 * Lifecycle:
 *   1. Call `await rt.init()` before instantiating the wasm module so the
 *      synchronous `njvm_gpu_init` import reports a ready device.
 *   2. Pass `createNjvmGpuImports(rt)` to `WebAssembly.instantiate`.
 *   3. Call `rt.attachMemory(instance.exports.memory)`.
 *   4. `buf_alloc`/`buf_free`/`buf_upload`/`dispatch` enqueue synchronously.
 *   5. Readback uses either async `await rt.sync(); await rt.downloadBuf(...)`
 *      on the main thread, or a Worker + `Atomics.wait` bridge passed via
 *      `options.syncDownload` for synchronous `env.njvm_gpu_buf_download`.
 */
export class NjvmGpuRuntime {
  constructor(options = {}) {
    this.backend = options.backend ?? new DefaultWebGpuBackend();
    this.memory = options.memory ?? null;
    this.syncDownload = options.syncDownload ?? null;
    this.device = null;
    this.heapBuffer = null;
    this.heapCapacity = 0;
    this.allocator = new HeapAllocator();
    this.pipelines = new Map(); // descPtr -> { pipeline, entryPoint, wgX, wgY, wgZ, paramSize, wgsl }
    this.buffers = new Map(); // handle -> { offset, size }
    this.nextHandle = 1;
    this._initPromise = null;
    this._retiredBuffers = [];
    this._bindGroupLayout = null;
    this._pipelineLayout = null;
  }

  /** Bind the instantiated module's exported linear memory. */
  attachMemory(memory) {
    this.memory = memory;
  }

  /** Acquire a WebGPU device (idempotent). Call before instantiating the wasm module. */
  async init() {
    if (this.device) return NJVM_GPU_OK;
    if (!this._initPromise) {
      this._initPromise = this.backend.requestDevice().then((device) => {
        this.device = device;
        return device;
      });
    }
    const device = await this._initPromise;
    return device ? NJVM_GPU_OK : NJVM_GPU_ERR_NO_DEVICE;
  }

  available() {
    return this.device ? 1 : 0;
  }

  _retireBuffer(buf) {
    if (!buf || typeof buf.destroy !== 'function') return;
    this._retiredBuffers.push(buf);
  }

  _flushRetiredBuffers() {
    for (const buf of this._retiredBuffers) {
      if (typeof buf.destroy === 'function') buf.destroy();
    }
    this._retiredBuffers.length = 0;
  }

  shutdown() {
    this.buffers.clear();
    this.allocator = new HeapAllocator();
    this.pipelines.clear();
    this._flushRetiredBuffers();
    if (this.heapBuffer && typeof this.heapBuffer.destroy === 'function') {
      this.heapBuffer.destroy();
    }
    this.heapBuffer = null;
    this.heapCapacity = 0;
    this._bindGroupLayout = null;
    this._pipelineLayout = null;
    this.device = null;
    this._initPromise = null;
  }

  /** Wait for every submitted GPU command to complete and release retired transient buffers. */
  async sync() {
    if (this.device && typeof this.device.queue.onSubmittedWorkDone === 'function') {
      await this.device.queue.onSubmittedWorkDone();
    }
    this._flushRetiredBuffers();
  }

  _requireMemory() {
    if (!this.memory) {
      throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'NjvmGpuRuntime.attachMemory was never called');
    }
    return this.memory;
  }

  _requireDevice() {
    if (!this.device) {
      throw new NjvmGpuError(NJVM_GPU_ERR_NO_DEVICE, 'no WebGPU device (call await rt.init() first)');
    }
    return this.device;
  }

  _ensureHeapCapacity(minBytes) {
    const device = this._requireDevice();
    if (this.heapCapacity >= minBytes && this.heapBuffer) return;
    let newCapacity = Math.max(HEAP_INITIAL_BYTES, this.heapCapacity || 0);
    while (newCapacity < minBytes) newCapacity *= 2;
    const newBuffer = device.createBuffer({
      size: newCapacity,
      usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST,
    });
    if (this.heapBuffer && this.heapCapacity > 0) {
      const oldBuffer = this.heapBuffer;
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(oldBuffer, 0, newBuffer, 0, this.heapCapacity);
      device.queue.submit([encoder.finish()]);
      this._retireBuffer(oldBuffer);
    }
    this.heapBuffer = newBuffer;
    this.heapCapacity = newCapacity;
  }

  /** Read a njvm_gpu_desc_t (40 bytes) plus its inline, NUL-terminated WGSL source at
   *  `descPtr` in wasm linear memory. */
  readDesc(descPtr) {
    const ptr = descPtr >>> 0;
    const mem = this._requireMemory();
    if (ptr === 0 || ptr + NJVM_GPU_DESC_SIZE > mem.buffer.byteLength) {
      throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'out-of-bounds njvm_gpu_desc_t at ' + ptr);
    }
    const view = new DataView(mem.buffer);
    const magic = view.getUint32(ptr + 0, true);
    const format = view.getUint32(ptr + 4, true);
    const blobLen = view.getBigUint64(ptr + 8, true);
    const blobOffset = view.getBigInt64(ptr + 16, true);
    const wgX = view.getUint32(ptr + 24, true);
    const wgY = view.getUint32(ptr + 28, true);
    const wgZ = view.getUint32(ptr + 32, true);
    const paramSize = view.getUint32(ptr + 36, true);
    if (magic !== NJVM_GPU_DESC_MAGIC) {
      throw new NjvmGpuError(NJVM_GPU_ERR_FORMAT, 'bad njvm_gpu_desc_t magic at ' + ptr);
    }
    if (format !== NJVM_GPU_FORMAT_WGSL) {
      throw new NjvmGpuError(
        NJVM_GPU_ERR_FORMAT,
        'unsupported njvm_gpu_desc_t format ' + format + ' (expected NJVM_GPU_FORMAT_WGSL=3)',
      );
    }
    const blobStart = ptr + Number(blobOffset);
    const len = Number(blobLen);
    if (blobStart < 0 || len <= 0 || blobStart + len > mem.buffer.byteLength) {
      throw new NjvmGpuError(NJVM_GPU_ERR_FORMAT, 'out-of-bounds WGSL blob in njvm_gpu_desc_t at ' + ptr);
    }
    const raw = new Uint8Array(mem.buffer, blobStart, len);
    const textLen = raw[len - 1] === 0 ? len - 1 : len;
    const wgsl = new TextDecoder('utf-8').decode(raw.subarray(0, textLen));
    return { wgX, wgY, wgZ, paramSize, wgsl };
  }

  _getExplicitLayouts(device) {
    if (
      typeof device.createBindGroupLayout !== 'function' ||
      typeof device.createPipelineLayout !== 'function'
    ) {
      return null;
    }
    if (!this._bindGroupLayout) {
      this._bindGroupLayout = device.createBindGroupLayout({
        entries: [
          {
            binding: 0,
            visibility: GPU_SHADER_STAGE_COMPUTE,
            buffer: { type: 'storage' },
          },
          {
            binding: 1,
            visibility: GPU_SHADER_STAGE_COMPUTE,
            buffer: { type: 'read-only-storage' },
          },
        ],
      });
      this._pipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [this._bindGroupLayout],
      });
    }
    return {
      bindGroupLayout: this._bindGroupLayout,
      pipelineLayout: this._pipelineLayout,
    };
  }

  _getPipeline(descPtr) {
    const key = descPtr >>> 0;
    let entry = this.pipelines.get(key);
    if (entry) return entry;
    const device = this._requireDevice();
    const desc = this.readDesc(key);
    const entryPoint = parseWgslComputeEntryPoint(desc.wgsl);
    const module = device.createShaderModule({ code: desc.wgsl });
    const layouts = this._getExplicitLayouts(device);
    const pipeline = device.createComputePipeline({
      layout: layouts ? layouts.pipelineLayout : 'auto',
      compute: { module, entryPoint },
    });
    const bindGroupLayout = layouts ? layouts.bindGroupLayout : pipeline.getBindGroupLayout(0);
    entry = { pipeline, bindGroupLayout, entryPoint, ...desc };
    this.pipelines.set(key, entry);
    return entry;
  }

  /** njvm_gpu_buf_alloc: reserve `size` bytes in the shared heap; returns a handle. */
  allocBuf(size) {
    const n = Number(size);
    if (!Number.isFinite(n) || n <= 0) {
      throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'njvm_gpu_buf_alloc requires size > 0');
    }
    const offset = this.allocator.alloc(n);
    this._ensureHeapCapacity(this.allocator.required);
    const handle = this.nextHandle++;
    this.buffers.set(handle, { offset, size: n });
    return handle;
  }

  /** njvm_gpu_buf_free: release a handle returned by allocBuf. */
  freeBuf(handle) {
    const info = this.buffers.get(handle);
    if (!info) throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'unknown buffer handle ' + handle);
    this.allocator.free(info.offset, info.size);
    this.buffers.delete(handle);
  }

  /** njvm_gpu_buf_upload: copy `len` bytes from wasm linear memory into heap allocation `handle`. */
  uploadBuf(handle, srcPtr, len, dstOffset = 0) {
    const info = this.buffers.get(handle);
    if (!info) throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'unknown buffer handle ' + handle);
    const device = this._requireDevice();
    const n = Number(len);
    const off = Number(dstOffset);
    if (
      !Number.isFinite(n) ||
      !Number.isFinite(off) ||
      !Number.isInteger(n) ||
      !Number.isInteger(off) ||
      n < 0 ||
      off < 0 ||
      off + n > info.size
    ) {
      throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'uploadBuf range exceeds buffer size');
    }
    if (n === 0) return;
    if (off % 4 !== 0) {
      throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'uploadBuf dstOffset must be 4-byte aligned');
    }
    const mem = this._requireMemory();
    const ptr = srcPtr >>> 0;
    if (ptr === 0 || ptr + n > mem.buffer.byteLength) {
      throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'uploadBuf srcPtr out of linear memory bounds');
    }
    const src = new Uint8Array(mem.buffer, ptr, n);
    if (n % 4 === 0) {
      device.queue.writeBuffer(this.heapBuffer, info.offset + off, src);
    } else if (off + n === info.size) {
      const padded = new Uint8Array(align4(n));
      padded.set(src, 0);
      device.queue.writeBuffer(this.heapBuffer, info.offset + off, padded);
    } else {
      throw new NjvmGpuError(
        NJVM_GPU_ERR_INVALID_ARG,
        'uploadBuf non-4-byte-aligned length is only supported when writing to end of buffer',
      );
    }
  }

  /** Read `len` bytes of heap allocation `handle` (at `srcOffset`) into a fresh Uint8Array. */
  async downloadBufBytes(handle, len, srcOffset = 0) {
    const info = this.buffers.get(handle);
    if (!info) throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'unknown buffer handle ' + handle);
    const device = this._requireDevice();
    const n = Number(len);
    const off = Number(srcOffset);
    if (
      !Number.isFinite(n) ||
      !Number.isFinite(off) ||
      !Number.isInteger(n) ||
      !Number.isInteger(off) ||
      n < 0 ||
      off < 0 ||
      off + n > info.size ||
      (n > 0 && off % 4 !== 0)
    ) {
      throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'downloadBuf range or alignment invalid');
    }
    if (n === 0) return new Uint8Array(0);
    const copyBytes = align4(n);
    const staging = device.createBuffer({
      size: copyBytes,
      usage: GPU_BUFFER_USAGE_MAP_READ | GPU_BUFFER_USAGE_COPY_DST,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.heapBuffer, info.offset + off, staging, 0, copyBytes);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPU_MAP_MODE_READ, 0, copyBytes);
    const out = new Uint8Array(n);
    out.set(new Uint8Array(staging.getMappedRange(0, copyBytes), 0, n));
    staging.unmap();
    if (typeof staging.destroy === 'function') staging.destroy();
    return out;
  }

  /** njvm_gpu_buf_download (async): copy `len` bytes from heap allocation `handle` into wasm memory. */
  async downloadBuf(handle, dstPtr, len, srcOffset = 0) {
    const n = Number(len);
    if (n === 0) return;
    const bytes = await this.downloadBufBytes(handle, n, srcOffset);
    new Uint8Array(this._requireMemory().buffer, dstPtr >>> 0, n).set(bytes);
  }

  /** njvm_gpu_dispatch: run the kernel at `descPtr` with `(gridX, gridY, gridZ)` workgroups. */
  dispatch(descPtr, gridX, gridY, gridZ, paramsPtr, paramsLen) {
    const device = this._requireDevice();
    const gx = Number(gridX);
    const gy = Number(gridY);
    const gz = Number(gridZ);
    if (
      !Number.isFinite(gx) ||
      !Number.isFinite(gy) ||
      !Number.isFinite(gz) ||
      !Number.isInteger(gx) ||
      !Number.isInteger(gy) ||
      !Number.isInteger(gz) ||
      gx <= 0 ||
      gy <= 0 ||
      gz <= 0
    ) {
      throw new NjvmGpuError(
        NJVM_GPU_ERR_INVALID_ARG,
        'njvm_gpu_dispatch requires positive integer grid dimensions',
      );
    }
    const n = Number(paramsLen);
    if (!Number.isFinite(n) || !Number.isInteger(n) || n < 0) {
      throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'njvm_gpu_dispatch requires non-negative integer paramsLen');
    }
    let pPtr = 0;
    if (n > 0) {
      const mem = this._requireMemory();
      pPtr = paramsPtr >>> 0;
      if (pPtr === 0 || pPtr + n > mem.buffer.byteLength) {
        throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'njvm_gpu_dispatch paramsPtr out of linear memory bounds');
      }
    }
    const entry = this._getPipeline(descPtr);
    this._ensureHeapCapacity(Math.max(this.allocator.required, 8));
    const paramsBufSize = Math.max(4, align4(n));
    const paramsBuffer = device.createBuffer({
      size: paramsBufSize,
      usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
    });
    if (n > 0) {
      const src = new Uint8Array(this._requireMemory().buffer, pPtr, n);
      if (n % 4 === 0) {
        device.queue.writeBuffer(paramsBuffer, 0, src);
      } else {
        const padded = new Uint8Array(paramsBufSize);
        padded.set(src, 0);
        device.queue.writeBuffer(paramsBuffer, 0, padded);
      }
    }
    const bindGroup = device.createBindGroup({
      layout: entry.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.heapBuffer } },
        { binding: 1, resource: { buffer: paramsBuffer } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(entry.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(gx, gy, gz);
    pass.end();
    device.queue.submit([encoder.finish()]);
    this._retireBuffer(paramsBuffer);
  }
}

export function createNjvmGpuRuntime(options = {}) {
  return new NjvmGpuRuntime(options);
}

function writeBufT(memory, bufPtr, hostPtr, deviceAddr, size, handle) {
  const ptr = bufPtr >>> 0;
  if (ptr === 0 || ptr + NJVM_GPU_BUF_T_SIZE > memory.buffer.byteLength) {
    throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'invalid njvm_gpu_buf_t pointer ' + ptr);
  }
  const view = new DataView(memory.buffer);
  view.setUint32(ptr + NJVM_GPU_BUF_OFF_HOST_PTR, hostPtr >>> 0, true);
  view.setUint32(ptr + 4, 0, true);
  view.setBigUint64(ptr + NJVM_GPU_BUF_OFF_DEVICE_ADDR, BigInt(deviceAddr), true);
  view.setBigUint64(ptr + NJVM_GPU_BUF_OFF_SIZE, BigInt(size), true);
  view.setUint32(ptr + NJVM_GPU_BUF_OFF_HANDLE, handle >>> 0, true);
  view.setUint32(ptr + 28, 0, true);
}

function readBufHandle(memory, bufPtr) {
  const ptr = bufPtr >>> 0;
  if (ptr === 0 || ptr + NJVM_GPU_BUF_T_SIZE > memory.buffer.byteLength) {
    throw new NjvmGpuError(NJVM_GPU_ERR_INVALID_ARG, 'invalid njvm_gpu_buf_t pointer ' + ptr);
  }
  const view = new DataView(memory.buffer);
  return view.getUint32(ptr + NJVM_GPU_BUF_OFF_HANDLE, true);
}

/**
 * Build the `env.njvm_gpu_*` wasm import object for `rt` (an NjvmGpuRuntime).
 *
 * - `njvm_gpu_init`/`njvm_gpu_available` report the device pre-initialized by `await rt.init()`.
 * - `njvm_gpu_buf_alloc`/`buf_free`/`buf_upload`/`dispatch` enqueue synchronous WebGPU work.
 * - `njvm_gpu_buf_download`: when `rt.syncDownload` is configured (e.g. Worker +
 *   `createAtomicsSyncDownload` using `SharedArrayBuffer` + `Atomics.wait`), performs
 *   synchronous readback into wasm linear memory and returns `NJVM_GPU_OK`; otherwise
 *   returns `NJVM_GPU_ERR_UNSUPPORTED` so callers use `await rt.downloadBuf(...)`.
 */
export function createNjvmGpuImports(rt) {
  return {
    env: {
      njvm_gpu_init() {
        return rt.device ? NJVM_GPU_OK : NJVM_GPU_ERR_NO_DEVICE;
      },
      njvm_gpu_shutdown() {
        rt.shutdown();
      },
      njvm_gpu_available() {
        return rt.available();
      },
      njvm_gpu_buf_alloc(size, outBufPtr) {
        try {
          const mem = rt._requireMemory();
          const ptr = outBufPtr >>> 0;
          if (ptr === 0 || ptr + NJVM_GPU_BUF_T_SIZE > mem.buffer.byteLength) {
            return NJVM_GPU_ERR_INVALID_ARG;
          }
          const handle = rt.allocBuf(size);
          const info = rt.buffers.get(handle);
          writeBufT(mem, ptr, 0, info.offset, info.size, handle);
          return NJVM_GPU_OK;
        } catch (e) {
          return e instanceof NjvmGpuError ? e.code : NJVM_GPU_ERR_ALLOC;
        }
      },
      njvm_gpu_buf_free(bufPtr) {
        try {
          const mem = rt._requireMemory();
          const ptr = bufPtr >>> 0;
          if (ptr === 0) return;
          const handle = readBufHandle(mem, ptr);
          if (handle !== 0) {
            rt.freeBuf(handle);
            writeBufT(mem, ptr, 0, 0, 0, 0);
          }
        } catch (_e) {
          // njvm_gpu_buf_free returns void in the C ABI.
        }
      },
      njvm_gpu_buf_upload(bufPtr, srcPtr, len, dstOffset) {
        try {
          const handle = readBufHandle(rt._requireMemory(), bufPtr);
          rt.uploadBuf(handle, srcPtr, len, dstOffset);
          return NJVM_GPU_OK;
        } catch (e) {
          return e instanceof NjvmGpuError ? e.code : NJVM_GPU_ERR_DISPATCH;
        }
      },
      njvm_gpu_buf_download(bufPtr, dstPtr, len, srcOffset) {
        if (typeof rt.syncDownload !== 'function') {
          return NJVM_GPU_ERR_UNSUPPORTED;
        }
        try {
          const mem = rt._requireMemory();
          const handle = readBufHandle(mem, bufPtr);
          const info = rt.buffers.get(handle);
          if (!info) return NJVM_GPU_ERR_INVALID_ARG;
          const n = Number(len);
          const off = Number(srcOffset);
          if (n < 0 || off < 0 || off + n > info.size) return NJVM_GPU_ERR_INVALID_ARG;
          if (n === 0) return NJVM_GPU_OK;
          const dPtr = dstPtr >>> 0;
          if (dPtr === 0 || dPtr + n > mem.buffer.byteLength) return NJVM_GPU_ERR_INVALID_ARG;
          const dst = new Uint8Array(mem.buffer, dPtr, n);
          rt.syncDownload(handle, n, off, dst);
          return NJVM_GPU_OK;
        } catch (e) {
          return e instanceof NjvmGpuError ? e.code : NJVM_GPU_ERR_DISPATCH;
        }
      },
      njvm_gpu_dispatch(descPtr, gridX, gridY, gridZ, paramsPtr, paramsLen) {
        try {
          rt.dispatch(descPtr, gridX, gridY, gridZ, paramsPtr, paramsLen);
          return NJVM_GPU_OK;
        } catch (e) {
          return e instanceof NjvmGpuError ? e.code : NJVM_GPU_ERR_DISPATCH;
        }
      },
    },
  };
}
