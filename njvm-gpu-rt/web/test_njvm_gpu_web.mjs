// test_njvm_gpu_web.mjs — Node end-to-end test for njvm_gpu_web.mjs.
//
// Emits a real heterogeneous wasm32 + WGSL binary via `njvm::wasm::emit`
// (invoking the `emit_wasm_fixture_for_node_test` helper in njvm/tests/wasm_wgsl_embed.rs),
// instantiates it with `WebAssembly.instantiate` + `createNjvmGpuImports(rt)`,
// and verifies the full alloc -> upload -> dispatch -> download -> free call chain,
// WGSL descriptor + entry-point parsing, pipeline caching, params byte stream,
// async readback, and Worker + SharedArrayBuffer/Atomics.wait synchronous readback.
//
// Run: node njvm-gpu-rt/web/test_njvm_gpu_web.mjs

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import {
  createNjvmGpuRuntime,
  createNjvmGpuImports,
  createAtomicsSyncDownload,
  fulfillAtomicsSyncDownload,
  NJVM_GPU_BUF_OFF_DEVICE_ADDR,
  NJVM_GPU_BUF_OFF_HANDLE,
  NJVM_GPU_BUF_OFF_SIZE,
  NJVM_GPU_DESC_MAGIC,
  NJVM_GPU_DESC_SIZE,
  NJVM_GPU_ERR_INVALID_ARG,
  NJVM_GPU_ERR_UNSUPPORTED,
  NJVM_GPU_FORMAT_WGSL,
  NJVM_GPU_OK,
} from './njvm_gpu_web.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');

// ---------------------------------------------------------------------------------
// Emit a real heterogeneous .wasm via `njvm::wasm::emit`
// ---------------------------------------------------------------------------------

function emitRealHeterogeneousWasm() {
  const workDir = mkdtempSync(path.join(tmpdir(), 'njvm-gpu-web-'));
  const wasmPath = path.join(workDir, 'vec_add_embed.wasm');
  try {
    execFileSync(
      'cargo',
      [
        'test',
        '-p',
        'njvm',
        '--test',
        'wasm_wgsl_embed',
        '--locked',
        '--',
        '--ignored',
        '--exact',
        'emit_wasm_fixture_for_node_test',
      ],
      {
        cwd: REPO_ROOT,
        env: { ...process.env, NJVM_EMIT_WASM_OUT: wasmPath },
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    );
    return readFileSync(wasmPath);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------------
// Mock WebGPU backend with byte-accurate storage buffers & vec_add compute sim
// ---------------------------------------------------------------------------------

class MockGpuBuffer {
  constructor(size, usage) {
    this.size = size;
    this.usage = usage;
    this.store = new Uint8Array(size);
    this.destroyed = false;
    this._mapped = null;
  }
  destroy() {
    this.destroyed = true;
  }
  async mapAsync(_mode, offset = 0, size = this.size) {
    this._mapped = { offset, size };
  }
  getMappedRange(offset = 0, size) {
    const o = this._mapped ? this._mapped.offset + offset : offset;
    const s = size ?? (this._mapped ? this._mapped.size : this.size);
    return this.store.buffer.slice(this.store.byteOffset + o, this.store.byteOffset + o + s);
  }
  unmap() {
    this._mapped = null;
  }
}

class MockGpuDevice {
  constructor(log, { explicitLayouts = false } = {}) {
    this.log = log;
    this._explicitLayouts = explicitLayouts;
    const self = this;
    this.queue = {
      writeBuffer(buffer, offset, data) {
        const src = data instanceof Uint8Array ? data : new Uint8Array(data);
        // WebGPU spec requires both bufferOffset and byteLength to be multiples of 4.
        assert.equal(offset % 4, 0, 'WebGPU writeBuffer offset must be 4-byte aligned, got ' + offset);
        assert.equal(src.byteLength % 4, 0, 'WebGPU writeBuffer size must be 4-byte aligned, got ' + src.byteLength);
        buffer.store.set(src, offset);
        self.log.writes.push({ buffer, offset, bytes: Buffer.from(src) });
      },
      submit(commandBuffers) {
        for (const cmd of commandBuffers) cmd._run();
      },
      async onSubmittedWorkDone() {},
    };
    if (explicitLayouts) {
      this.createBindGroupLayout = (desc) => {
        const bgl = { _kind: 'explicit-bgl', entries: desc.entries };
        this.log.bindGroupLayouts.push(bgl);
        return bgl;
      };
      this.createPipelineLayout = (desc) => {
        const pl = { _kind: 'explicit-pl', bindGroupLayouts: desc.bindGroupLayouts };
        this.log.pipelineLayouts.push(pl);
        return pl;
      };
    }
  }

  createBuffer({ size, usage }) {
    return new MockGpuBuffer(size, usage);
  }

  createShaderModule({ code }) {
    this.log.shaderModules.push(code);
    return { code };
  }

  createComputePipeline({ layout, compute }) {
    this.log.pipelines.push({ layout, entryPoint: compute.entryPoint, code: compute.module.code });
    return {
      _layout: layout,
      _module: compute.module,
      _entryPoint: compute.entryPoint,
      getBindGroupLayout() {
        return { _kind: 'auto-bgl' };
      },
    };
  }

  createBindGroup({ layout, entries }) {
    this.log.bindGroups.push({ layout, entries });
    return { layout, entries };
  }

  createCommandEncoder() {
    const ops = [];
    const self = this;
    return {
      beginComputePass() {
        let currentPipeline = null;
        let currentBindGroup = null;
        return {
          setPipeline(p) {
            currentPipeline = p;
          },
          setBindGroup(_idx, bg) {
            currentBindGroup = bg;
          },
          dispatchWorkgroups(x, y, z) {
            ops.push({
              kind: 'dispatch',
              pipeline: currentPipeline,
              bindGroup: currentBindGroup,
              grid: { x, y, z },
            });
          },
          end() {},
        };
      },
      copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
        ops.push({ kind: 'copy', src, srcOffset, dst, dstOffset, size });
      },
      finish() {
        return {
          _run() {
            for (const op of ops) {
              if (op.kind === 'copy') {
                const slice = op.src.store.subarray(op.srcOffset, op.srcOffset + op.size);
                op.dst.store.set(slice, op.dstOffset);
              } else if (op.kind === 'dispatch') {
                const heapBuf = op.bindGroup.entries.find((e) => e.binding === 0).resource.buffer;
                const paramsBuf = op.bindGroup.entries.find((e) => e.binding === 1).resource.buffer;
                if (op.pipeline._entryPoint === 'vec_add') {
                  const paramsView = new DataView(
                    paramsBuf.store.buffer,
                    paramsBuf.store.byteOffset,
                    paramsBuf.store.byteLength,
                  );
                  const aOff = Number(paramsView.getBigUint64(0, true));
                  const bOff = Number(paramsView.getBigUint64(8, true));
                  const outOff = Number(paramsView.getBigUint64(16, true));
                  const n = paramsView.getUint32(24, true);
                  self.log.dispatches.push({
                    entryPoint: op.pipeline._entryPoint,
                    grid: op.grid,
                    paramsBytes: Buffer.from(paramsBuf.store.subarray(0, 28)),
                    decoded: { aOff, bOff, outOff, n },
                  });
                  // Execute vec_add(a, b, out, n) on the shared storage heap buffer.
                  const heapView = new DataView(
                    heapBuf.store.buffer,
                    heapBuf.store.byteOffset,
                    heapBuf.store.byteLength,
                  );
                  for (let i = 0; i < n; i++) {
                    const va = heapView.getFloat32(aOff + i * 4, true);
                    const vb = heapView.getFloat32(bOff + i * 4, true);
                    heapView.setFloat32(outOff + i * 4, Math.fround(va + vb), true);
                  }
                } else {
                  self.log.dispatches.push({
                    entryPoint: op.pipeline._entryPoint,
                    grid: op.grid,
                    paramsBytes: Buffer.from(paramsBuf.store),
                  });
                }
              }
            }
          },
        };
      },
    };
  }
}

class MockBackend {
  constructor(log, options = {}) {
    this.log = log;
    this.options = options;
  }
  async requestDevice() {
    return new MockGpuDevice(this.log, this.options);
  }
}

async function testWorkerAtomicsSyncDownload(rt, handle, byteLen) {
  const controlSab = new SharedArrayBuffer(16);
  const dataSab = new SharedArrayBuffer(byteLen);
  const workerCode = `
    import { parentPort, workerData } from 'node:worker_threads';
    import { createAtomicsSyncDownload } from ${JSON.stringify(new URL('./njvm_gpu_web.mjs', import.meta.url).href)};
    const { controlSab, dataSab, handle, byteLen } = workerData;
    const syncDownload = createAtomicsSyncDownload(controlSab, dataSab, (req) => parentPort.postMessage(req));
    const out = new Uint8Array(byteLen);
    syncDownload(handle, byteLen, 0, out);
    parentPort.postMessage({ done: true, bytes: Array.from(out) });
  `;
  const worker = new Worker(workerCode, {
    eval: true,
    workerData: { controlSab, dataSab, handle, byteLen },
  });
  return await new Promise((resolve, reject) => {
    worker.on('error', reject);
    worker.on('message', async (msg) => {
      if (msg && msg.done) {
        await worker.terminate();
        resolve(Uint8Array.from(msg.bytes));
      } else {
        await fulfillAtomicsSyncDownload(rt, controlSab, dataSab, msg);
      }
    });
  });
}

async function main() {
  const wasmBytes = emitRealHeterogeneousWasm();
  assert.ok(wasmBytes.length > 0, 'emitted .wasm must be non-empty');

  const log = { shaderModules: [], pipelines: [], bindGroups: [], dispatches: [], writes: [] };
  const rt = createNjvmGpuRuntime({ backend: new MockBackend(log) });

  const initCode = await rt.init();
  assert.equal(initCode, NJVM_GPU_OK, 'rt.init() must acquire the mock device');

  const imports = createNjvmGpuImports(rt);
  const { instance } = await WebAssembly.instantiate(wasmBytes, imports);
  rt.attachMemory(instance.exports.memory);

  // 1. Verify embedded descriptor/blob linear addresses & static DataReloc patching.
  const descPtr = instance.exports.get_desc_ptr() >>> 0;
  const blobPtr = instance.exports.get_blob_ptr() >>> 0;
  assert.ok(descPtr >= 1024 + 21, 'descPtr must sit after static data segment');
  assert.equal(descPtr % 8, 0, 'descPtr must be 8-byte aligned');
  assert.equal(blobPtr, descPtr + NJVM_GPU_DESC_SIZE, 'blobPtr must equal descPtr + 40');

  const memView = new DataView(instance.exports.memory.buffer);
  const relocatedDescPtr = memView.getUint32(1024, true);
  assert.equal(relocatedDescPtr, descPtr, 'static DataReloc at offset 1024 must hold descPtr');

  // 2. Verify njvm_gpu_desc_t header and real njvm::wgsl source in linear memory.
  const desc = rt.readDesc(descPtr);
  assert.equal(desc.wgX, 64);
  assert.equal(desc.wgY, 1);
  assert.equal(desc.wgZ, 1);
  assert.equal(desc.paramSize, 28);
  assert.ok(desc.wgsl.includes('@compute @workgroup_size(64, 1, 1)'), 'WGSL must contain @compute @workgroup_size(64, 1, 1)');
  assert.ok(desc.wgsl.includes('fn vec_add('), 'WGSL must define fn vec_add');
  assert.ok(desc.wgsl.includes('_njvm_heap') && desc.wgsl.includes('_njvm_params'), 'WGSL must bind _njvm_heap and _njvm_params');

  // 3. Drive full Wasm -> env.njvm_gpu_* chain (alloc -> upload -> dispatch) + async readback + free.
  const N = 128;
  const byteLen = N * 4;
  const scratchPtr = 65536; // page 1, well clear of static data + embedded desc
  const aHostPtr = scratchPtr + 256;
  const bHostPtr = aHostPtr + byteLen;
  const outHostPtr = bHostPtr + byteLen;
  for (let i = 0; i < N; i++) {
    memView.setFloat32(aHostPtr + i * 4, Math.fround(i * 0.5), true);
    memView.setFloat32(bHostPtr + i * 4, Math.fround((N - i) * 0.25), true);
    memView.setFloat32(outHostPtr + i * 4, 0, true);
  }

  // Without syncDownload configured, synchronous env.njvm_gpu_buf_download returns NJVM_GPU_ERR_UNSUPPORTED.
  const rcSyncUnsupported = instance.exports.run_full_pipeline(scratchPtr, aHostPtr, bHostPtr, outHostPtr, N, 1);
  assert.equal(rcSyncUnsupported, NJVM_GPU_ERR_UNSUPPORTED, 'sync download import must return NJVM_GPU_ERR_UNSUPPORTED without syncDownload bridge');
  instance.exports.free_three_bufs(scratchPtr);
  assert.equal(rt.buffers.size, 0, 'free_three_bufs must release all 3 handles');

  // Now run with do_download = 0, then async sync + downloadBuf + free.
  const rc = instance.exports.run_full_pipeline(scratchPtr, aHostPtr, bHostPtr, outHostPtr, N, 0);
  assert.equal(rc, NJVM_GPU_OK, 'run_full_pipeline (alloc -> upload -> dispatch) must return NJVM_GPU_OK');

  // Verify Wasm32 njvm_gpu_buf_t ABI layout written into scratch memory.
  const bufADev = Number(memView.getBigUint64(scratchPtr + NJVM_GPU_BUF_OFF_DEVICE_ADDR, true));
  const bufBDev = Number(memView.getBigUint64(scratchPtr + 32 + NJVM_GPU_BUF_OFF_DEVICE_ADDR, true));
  const bufOutDev = Number(memView.getBigUint64(scratchPtr + 64 + NJVM_GPU_BUF_OFF_DEVICE_ADDR, true));
  const bufOutSize = Number(memView.getBigUint64(scratchPtr + 64 + NJVM_GPU_BUF_OFF_SIZE, true));
  const bufOutHandle = memView.getUint32(scratchPtr + 64 + NJVM_GPU_BUF_OFF_HANDLE, true);
  assert.ok(bufADev >= 8, 'bufA device_addr must be non-zero (>= 8) to avoid NULL sentinel collision');
  assert.ok(bufBDev >= 8, 'bufB device_addr must be non-zero (>= 8)');
  assert.ok(bufOutDev >= 8, 'bufOut device_addr must be non-zero (>= 8)');
  assert.equal(bufADev % 8, 0, 'bufA device_addr must be 8-byte aligned');
  assert.equal(bufBDev % 8, 0, 'bufB device_addr must be 8-byte aligned');
  assert.equal(bufOutDev % 8, 0, 'bufOut device_addr must be 8-byte aligned');
  assert.equal(bufOutSize, byteLen);
  assert.ok(bufOutHandle > 0);

  // Pipeline cache must have compiled the embedded WGSL exactly once across both runs.
  assert.equal(log.shaderModules.length, 1, 'WGSL shader must be compiled once and cached by desc_ptr');
  assert.equal(log.shaderModules[0], desc.wgsl);
  assert.equal(log.pipelines[0].entryPoint, 'vec_add', 'entryPoint must be parsed from embedded WGSL');

  // Verify the latest dispatch grid and 28-byte parameter stream.
  const lastDispatch = log.dispatches.at(-1);
  assert.deepEqual(lastDispatch.grid, { x: Math.ceil(N / 64), y: 1, z: 1 });
  assert.equal(lastDispatch.paramsBytes.length, 28);
  assert.deepEqual(lastDispatch.decoded, { aOff: bufADev, bOff: bufBDev, outOff: bufOutDev, n: N });

  // Async sync + downloadBuf verification.
  await rt.sync();
  await rt.downloadBuf(bufOutHandle, outHostPtr, byteLen, 0);
  for (let i = 0; i < N; i++) {
    const got = memView.getFloat32(outHostPtr + i * 4, true);
    const want = Math.fround(Math.fround(i * 0.5) + Math.fround((N - i) * 0.25));
    assert.equal(got, want, `async download vec_add[${i}]: got ${got}, want ${want}`);
  }

  // 4. Verify Worker + SharedArrayBuffer + Atomics.wait synchronous readback path.
  const workerBytes = await testWorkerAtomicsSyncDownload(rt, bufOutHandle, byteLen);
  const workerView = new DataView(workerBytes.buffer, workerBytes.byteOffset, workerBytes.byteLength);
  for (let i = 0; i < N; i++) {
    const got = workerView.getFloat32(i * 4, true);
    const want = Math.fround(Math.fround(i * 0.5) + Math.fround((N - i) * 0.25));
    assert.equal(got, want, `Atomics.wait syncDownload vec_add[${i}]: got ${got}, want ${want}`);
  }

  instance.exports.free_three_bufs(scratchPtr);
  assert.equal(rt.buffers.size, 0, 'free_three_bufs must release all handles');
  assert.equal(memView.getUint32(scratchPtr + 64 + NJVM_GPU_BUF_OFF_HANDLE, true), 0, 'freed njvm_gpu_buf_t handle must be zeroed');

  // 5. Verify full synchronous Wasm path (alloc -> upload -> dispatch -> download -> free)
  //    using a pluggable syncDownload hook.
  const rtSync = createNjvmGpuRuntime({
    backend: new MockBackend({ shaderModules: [], pipelines: [], bindGroups: [], dispatches: [], writes: [] }),
    syncDownload(handle, len, srcOffset, dst) {
      const info = rtSync.buffers.get(handle);
      dst.set(rtSync.heapBuffer.store.subarray(info.offset + srcOffset, info.offset + srcOffset + len));
    },
  });
  assert.equal(await rtSync.init(), NJVM_GPU_OK);
  const syncInst = (await WebAssembly.instantiate(wasmBytes, createNjvmGpuImports(rtSync))).instance;
  rtSync.attachMemory(syncInst.exports.memory);
  const syncView = new DataView(syncInst.exports.memory.buffer);
  for (let i = 0; i < N; i++) {
    syncView.setFloat32(aHostPtr + i * 4, Math.fround(i * 1.5), true);
    syncView.setFloat32(bHostPtr + i * 4, Math.fround(i * 0.25), true);
    syncView.setFloat32(outHostPtr + i * 4, 0, true);
  }
  const rcFullSync = syncInst.exports.run_full_pipeline(scratchPtr, aHostPtr, bHostPtr, outHostPtr, N, 1);
  assert.equal(rcFullSync, NJVM_GPU_OK, 'full sync Wasm pipeline (alloc -> upload -> dispatch -> download -> free) must return NJVM_GPU_OK');
  for (let i = 0; i < N; i++) {
    const got = syncView.getFloat32(outHostPtr + i * 4, true);
    const want = Math.fround(Math.fround(i * 1.5) + Math.fround(i * 0.25));
    assert.equal(got, want, `sync Wasm vec_add[${i}]: got ${got}, want ${want}`);
  }
  assert.equal(rtSync.buffers.size, 0, 'all buffers must be freed after full sync pipeline');

  // 6. Verify WebGPU spec & C-ABI edge cases:
  //    (a) First allocation returns non-zero device_addr === 8 (NULL guard slot).
  //    (b) gridX/Y/Z == 0 and invalid paramsPtr/paramsLen return NJVM_GPU_ERR_INVALID_ARG.
  //    (c) Non-4B-aligned uploadBuf / dispatch params zero-pad to 4B multiples; unaligned offset / mid-buffer fail.
  //    (d) Explicit bind group & pipeline layout used when device supports createBindGroupLayout/createPipelineLayout
  //        (supporting 0-parameter kernels that omit @binding(1) references), with 'auto' fallback otherwise.
  {
    const strictLog = {
      shaderModules: [],
      pipelines: [],
      bindGroupLayouts: [],
      pipelineLayouts: [],
      bindGroups: [],
      dispatches: [],
      writes: [],
    };
    const rtStrict = createNjvmGpuRuntime({
      backend: new MockBackend(strictLog, { explicitLayouts: true }),
    });
    assert.equal(await rtStrict.init(), NJVM_GPU_OK);
    const strictMem = new WebAssembly.Memory({ initial: 1 });
    rtStrict.attachMemory(strictMem);
    const strictImports = createNjvmGpuImports(rtStrict);
    const strictView = new DataView(strictMem.buffer);
    const strictBytes = new Uint8Array(strictMem.buffer);

    // (a) First buffer allocation must start at device_addr === 8 (never 0).
    const bufPtr5 = 64;
    assert.equal(strictImports.env.njvm_gpu_buf_alloc(5, bufPtr5), NJVM_GPU_OK);
    const firstDevAddr = Number(strictView.getBigUint64(bufPtr5 + NJVM_GPU_BUF_OFF_DEVICE_ADDR, true));
    assert.equal(firstDevAddr, 8, 'first allocation device_addr must be 8 (NULL guard [0, 8))');
    const handle5 = strictView.getUint32(bufPtr5 + NJVM_GPU_BUF_OFF_HANDLE, true);

    // (c1) Non-4B length upload to end of 5-byte buffer succeeds with 4B zero-padding.
    const src5 = 256;
    strictBytes.set([0x11, 0x22, 0x33, 0x44, 0x55], src5);
    assert.equal(strictImports.env.njvm_gpu_buf_upload(bufPtr5, src5, 5, 0), NJVM_GPU_OK);
    const lastWrite = strictLog.writes.at(-1);
    assert.equal(lastWrite.offset, 8);
    assert.equal(lastWrite.bytes.length, 8, '5-byte tail upload must zero-pad to 8 bytes for WebGPU writeBuffer');
    assert.deepEqual(Array.from(lastWrite.bytes), [0x11, 0x22, 0x33, 0x44, 0x55, 0, 0, 0]);
    const downloaded5 = await rtStrict.downloadBufBytes(handle5, 5, 0);
    assert.deepEqual(Array.from(downloaded5), [0x11, 0x22, 0x33, 0x44, 0x55]);

    // (c2) Unaligned dstOffset, mid-buffer non-4B length, and OOB/NULL srcPtr must fail with INVALID_ARG.
    const bufPtr12 = 128;
    assert.equal(strictImports.env.njvm_gpu_buf_alloc(12, bufPtr12), NJVM_GPU_OK);
    assert.equal(
      strictImports.env.njvm_gpu_buf_upload(bufPtr12, src5, 4, 2),
      NJVM_GPU_ERR_INVALID_ARG,
      'unaligned dstOffset must return NJVM_GPU_ERR_INVALID_ARG',
    );
    assert.equal(
      strictImports.env.njvm_gpu_buf_upload(bufPtr12, src5, 5, 0),
      NJVM_GPU_ERR_INVALID_ARG,
      'mid-buffer non-4B upload must return NJVM_GPU_ERR_INVALID_ARG',
    );
    assert.equal(
      strictImports.env.njvm_gpu_buf_upload(bufPtr12, 0, 4, 0),
      NJVM_GPU_ERR_INVALID_ARG,
      'NULL srcPtr with len > 0 must return NJVM_GPU_ERR_INVALID_ARG',
    );
    assert.equal(
      strictImports.env.njvm_gpu_buf_upload(bufPtr12, strictMem.buffer.byteLength - 2, 4, 0),
      NJVM_GPU_ERR_INVALID_ARG,
      'out-of-bounds srcPtr must return NJVM_GPU_ERR_INVALID_ARG',
    );

    // Write a 0-parameter WGSL kernel descriptor (does not reference @binding(1)) into strictMem.
    const zeroParamWgsl = [
      '@group(0) @binding(0) var<storage, read_write> _njvm_heap: array<u32>;',
      '@compute @workgroup_size(1, 1, 1) fn zero_param_kernel() { _njvm_heap[2] = 42u; }',
    ].join('\n') + '\0';
    const wgslEncoded = new TextEncoder().encode(zeroParamWgsl);
    const descOff = 512;
    strictView.setUint32(descOff + 0, NJVM_GPU_DESC_MAGIC, true);
    strictView.setUint32(descOff + 4, NJVM_GPU_FORMAT_WGSL, true);
    strictView.setBigUint64(descOff + 8, BigInt(wgslEncoded.byteLength), true);
    strictView.setBigInt64(descOff + 16, BigInt(NJVM_GPU_DESC_SIZE), true);
    strictView.setUint32(descOff + 24, 1, true);
    strictView.setUint32(descOff + 28, 1, true);
    strictView.setUint32(descOff + 32, 1, true);
    strictView.setUint32(descOff + 36, 0, true);
    strictBytes.set(wgslEncoded, descOff + NJVM_GPU_DESC_SIZE);

    // (b) grid == 0 and invalid paramsPtr must return NJVM_GPU_ERR_INVALID_ARG.
    assert.equal(strictImports.env.njvm_gpu_dispatch(descOff, 0, 1, 1, 0, 0), NJVM_GPU_ERR_INVALID_ARG);
    assert.equal(strictImports.env.njvm_gpu_dispatch(descOff, 1, 0, 1, 0, 0), NJVM_GPU_ERR_INVALID_ARG);
    assert.equal(strictImports.env.njvm_gpu_dispatch(descOff, 1, 1, 0, 0, 0), NJVM_GPU_ERR_INVALID_ARG);
    assert.equal(strictImports.env.njvm_gpu_dispatch(descOff, 1, 1, 1, 0, 4), NJVM_GPU_ERR_INVALID_ARG);
    assert.equal(
      strictImports.env.njvm_gpu_dispatch(descOff, 1, 1, 1, strictMem.buffer.byteLength - 2, 4),
      NJVM_GPU_ERR_INVALID_ARG,
    );
    assert.equal(strictLog.dispatches.length, 0, 'invalid dispatches must not submit GPU work');

    // (d) Dispatch 0-parameter kernel via explicit bind group & pipeline layout.
    assert.equal(strictImports.env.njvm_gpu_dispatch(descOff, 1, 1, 1, 0, 0), NJVM_GPU_OK);
    assert.equal(strictLog.bindGroupLayouts.length, 1, 'explicit bindGroupLayout must be created once');
    assert.deepEqual(
      strictLog.bindGroupLayouts[0].entries.map((e) => [e.binding, e.buffer.type]),
      [
        [0, 'storage'],
        [1, 'read-only-storage'],
      ],
    );
    assert.equal(strictLog.pipelineLayouts.length, 1, 'explicit pipelineLayout must be created once');
    assert.equal(strictLog.pipelines[0].layout, strictLog.pipelineLayouts[0]);
    assert.equal(strictLog.bindGroups[0].layout, strictLog.bindGroupLayouts[0]);
    assert.equal(strictLog.dispatches[0].entryPoint, 'zero_param_kernel');

    // (c3) Dispatch with non-4B paramsLen (5 bytes) must zero-pad to 8 bytes.
    assert.equal(strictImports.env.njvm_gpu_dispatch(descOff, 2, 1, 1, src5, 5), NJVM_GPU_OK);
    assert.deepEqual(
      Array.from(strictLog.dispatches.at(-1).paramsBytes),
      [0x11, 0x22, 0x33, 0x44, 0x55, 0, 0, 0],
    );

    // Confirm lightweight mock without createBindGroupLayout still uses 'auto' fallback.
    assert.equal(log.pipelines[0].layout, 'auto');
    assert.equal(log.bindGroups[0].layout._kind, 'auto-bgl');

    rtStrict.shutdown();
  }

  rt.shutdown();
  rtSync.shutdown();
  assert.equal(rt.available(), 0, 'shutdown must clear the device');

  console.log(
    'test_njvm_gpu_web: PASS (real njvm-emitted .wasm, alloc -> upload -> dispatch -> download -> free, WGSL + params + Atomics.wait + WebGPU spec edge cases verified)',
  );
}

main().catch((err) => {
  console.error('test_njvm_gpu_web: FAIL');
  console.error(err);
  process.exitCode = 1;
});
