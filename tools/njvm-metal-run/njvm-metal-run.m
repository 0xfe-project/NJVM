// njvm-metal-run: Native macOS Metal 3 compute runner for NJVM MSL 3.x kernels.
//
// Zero MoltenVK. Compiles .metal source at runtime via MTLDevice.newLibraryWithSource,
// binds NjvmParams at [[buffer(0)]], and passes 64-bit MTLBuffer.gpuAddress pointers.
//
// Build on macOS (Apple Silicon / macOS 13+):
//   clang -O2 -fobjc-arc -framework Metal -framework Foundation -o njvm-metal-run njvm-metal-run.m

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  char name[64];
  size_t size;
  char in_path[512];
  char out_path[512];
  id<MTLBuffer> buf;
  uint64_t addr;
} NamedBuf;

typedef struct {
  char kind[16];
  char val[128];
} ArgSpec;

static int parse_buf_spec(const char *s, NamedBuf *b) {
  b->name[0] = 0;
  b->size = 0;
  b->in_path[0] = 0;
  b->out_path[0] = 0;
  b->buf = nil;
  b->addr = 0;
  char tmp[1024];
  strncpy(tmp, s, sizeof(tmp) - 1);
  tmp[sizeof(tmp) - 1] = 0;
  char *p1 = strchr(tmp, ':');
  if (!p1) return 0;
  *p1 = 0;
  strncpy(b->name, tmp, sizeof(b->name) - 1);
  b->name[sizeof(b->name) - 1] = 0;
  char *p2 = p1 + 1;
  char *p3 = strchr(p2, ':');
  if (p3) *p3 = 0;
  b->size = (size_t)strtoull(p2, NULL, 0);
  if (b->size == 0) return 0;
  while (p3) {
    char *tok = p3 + 1;
    p3 = strchr(tok, ',');
    if (p3) *p3 = 0;
    if (strncmp(tok, "in=", 3) == 0) {
      strncpy(b->in_path, tok + 3, sizeof(b->in_path) - 1);
      b->in_path[sizeof(b->in_path) - 1] = 0;
    } else if (strncmp(tok, "out=", 4) == 0) {
      strncpy(b->out_path, tok + 4, sizeof(b->out_path) - 1);
      b->out_path[sizeof(b->out_path) - 1] = 0;
    }
  }
  return 1;
}

static uint8_t *read_file_all(const char *path, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "njvm-metal-run: cannot open %s\n", path); return NULL; }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (sz < 0) { fclose(f); return NULL; }
  uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
  if (!buf) { fclose(f); return NULL; }
  if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
  buf[sz] = 0;
  fclose(f);
  *out_len = (size_t)sz;
  return buf;
}

static void parse_workgroup_size(const char *src, NSUInteger *wx, NSUInteger *wy, NSUInteger *wz) {
  const char *tag = strstr(src, "// njvm_workgroup_size:");
  if (!tag) return;
  unsigned x = 1, y = 1, z = 1;
  if (sscanf(tag, "// njvm_workgroup_size: %u %u %u", &x, &y, &z) == 3) {
    if (x > 0) *wx = x;
    if (y > 0) *wy = y;
    if (z > 0) *wz = z;
  }
}

int main(int argc, char **argv) {
  @autoreleasepool {
    int info_only = 0;
    const char *msl_path = NULL;
    const char *entry = "main";
    uint32_t gx = 1, gy = 1, gz = 1;
    NSUInteger wx = 1, wy = 1, wz = 1;
    int wg_override = 0;
    int warmup = 0;
    int iters = 1;
    NamedBuf bufs[32]; int nbufs = 0;
    ArgSpec args[32]; int nargs = 0;

    for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "--info") == 0) { info_only = 1; }
      else if (strcmp(argv[i], "--entry") == 0 && i + 1 < argc) { entry = argv[++i]; }
      else if (strcmp(argv[i], "--grid") == 0 && i + 1 < argc) {
        gx = (uint32_t)strtoul(argv[++i], NULL, 0);
        if (i + 1 < argc && argv[i + 1][0] != '-') gy = (uint32_t)strtoul(argv[++i], NULL, 0);
        if (i + 1 < argc && argv[i + 1][0] != '-') gz = (uint32_t)strtoul(argv[++i], NULL, 0);
      } else if (strcmp(argv[i], "--wg") == 0 && i + 1 < argc) {
        wx = (NSUInteger)strtoul(argv[++i], NULL, 0);
        if (i + 1 < argc && argv[i + 1][0] != '-') wy = (NSUInteger)strtoul(argv[++i], NULL, 0);
        if (i + 1 < argc && argv[i + 1][0] != '-') wz = (NSUInteger)strtoul(argv[++i], NULL, 0);
        wg_override = 1;
      } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
        warmup = atoi(argv[++i]);
      } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
        iters = atoi(argv[++i]); if (iters < 1) iters = 1;
      } else if (strcmp(argv[i], "--buf") == 0 && i + 1 < argc) {
        if (nbufs >= 32 || !parse_buf_spec(argv[++i], &bufs[nbufs])) {
          fprintf(stderr, "njvm-metal-run: bad --buf\n"); return 2;
        }
        nbufs++;
      } else if (strcmp(argv[i], "--arg") == 0 && i + 1 < argc) {
        const char *s = argv[++i];
        const char *c = strchr(s, ':');
        if (!c || nargs >= 32) { fprintf(stderr, "njvm-metal-run: bad --arg\n"); return 2; }
        size_t klen = (size_t)(c - s);
        if (klen >= 16) klen = 15;
        memcpy(args[nargs].kind, s, klen); args[nargs].kind[klen] = 0;
        strncpy(args[nargs].val, c + 1, sizeof(args[nargs].val) - 1);
        args[nargs].val[sizeof(args[nargs].val) - 1] = 0;
        nargs++;
      } else if (!msl_path) {
        msl_path = argv[i];
      }
    }

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      fprintf(stderr, "njvm-metal-run: no Metal device available\n");
      return 1;
    }

    if (info_only) {
      printf("GPU: %s (unified=%d, maxThreadsPerThreadgroup=%lux%lux%lu)\n",
             [device.name UTF8String],
             (int)device.hasUnifiedMemory,
             (unsigned long)device.maxThreadsPerThreadgroup.width,
             (unsigned long)device.maxThreadsPerThreadgroup.height,
             (unsigned long)device.maxThreadsPerThreadgroup.depth);
      return 0;
    }
    if (!msl_path) {
      fprintf(stderr, "usage: njvm-metal-run [--info] [--entry <name>] [--grid gx gy gz] [--wg wx wy wz] [--buf name:size[:in=...,out=...]] [--arg kind:val] <shader.metal>\n");
      return 2;
    }

    size_t src_len = 0;
    uint8_t *src_bytes = read_file_all(msl_path, &src_len);
    if (!src_bytes) return 1;
    if (!wg_override) {
      parse_workgroup_size((const char *)src_bytes, &wx, &wy, &wz);
    }

    NSString *src = [[NSString alloc] initWithBytes:src_bytes length:src_len encoding:NSUTF8StringEncoding];
    free(src_bytes);
    if (!src) { fprintf(stderr, "njvm-metal-run: invalid UTF-8 in %s\n", msl_path); return 1; }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 13.0, *)) {
      opts.languageVersion = MTLLanguageVersion3_0;
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
      fprintf(stderr, "njvm-metal-run: Metal compile failed:\n%s\n",
              err ? [[err localizedDescription] UTF8String] : "unknown error");
      return 1;
    }

    NSString *entry_ns = [NSString stringWithUTF8String:entry];
    id<MTLFunction> fn = [lib newFunctionWithName:entry_ns];
    if (!fn) {
      fprintf(stderr, "njvm-metal-run: kernel entry '%s' not found\n", entry);
      return 1;
    }

    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      fprintf(stderr, "njvm-metal-run: pipeline creation failed: %s\n",
              err ? [[err localizedDescription] UTF8String] : "unknown error");
      return 1;
    }

    // Allocate shared buffers and capture 64-bit GPU virtual addresses.
    for (int i = 0; i < nbufs; i++) {
      bufs[i].buf = [device newBufferWithLength:bufs[i].size options:MTLResourceStorageModeShared];
      if (!bufs[i].buf) {
        fprintf(stderr, "njvm-metal-run: failed to allocate buffer %s (%zu bytes)\n",
                bufs[i].name, bufs[i].size);
        return 1;
      }
      memset(bufs[i].buf.contents, 0, bufs[i].size);
      if (bufs[i].in_path[0]) {
        size_t flen = 0;
        uint8_t *fdata = read_file_all(bufs[i].in_path, &flen);
        if (!fdata) return 1;
        memcpy(bufs[i].buf.contents, fdata, flen < bufs[i].size ? flen : bufs[i].size);
        free(fdata);
      }
      if (@available(macOS 13.0, *)) {
        bufs[i].addr = (uint64_t)bufs[i].buf.gpuAddress;
      } else {
        fprintf(stderr, "njvm-metal-run: MTLBuffer.gpuAddress requires macOS 13.0+\n");
        return 1;
      }
    }

    // Pack NjvmParams with natural alignment (1:1 symmetry with Vulkan push constants).
    uint8_t pc_bytes[256];
    memset(pc_bytes, 0, sizeof(pc_bytes));
    uint32_t pc_off = 0;
    for (int i = 0; i < nargs; i++) {
      if (strcmp(args[i].kind, "f32") == 0) {
        pc_off = (pc_off + 3u) & ~3u;
        float v = strtof(args[i].val, NULL);
        memcpy(pc_bytes + pc_off, &v, 4); pc_off += 4;
      } else if (strcmp(args[i].kind, "u32") == 0) {
        pc_off = (pc_off + 3u) & ~3u;
        uint32_t v = (uint32_t)strtoul(args[i].val, NULL, 0);
        memcpy(pc_bytes + pc_off, &v, 4); pc_off += 4;
      } else if (strcmp(args[i].kind, "i32") == 0) {
        pc_off = (pc_off + 3u) & ~3u;
        int32_t v = (int32_t)strtol(args[i].val, NULL, 0);
        memcpy(pc_bytes + pc_off, &v, 4); pc_off += 4;
      } else if (strcmp(args[i].kind, "u64") == 0) {
        pc_off = (pc_off + 7u) & ~7u;
        uint64_t v = (uint64_t)strtoull(args[i].val, NULL, 0);
        memcpy(pc_bytes + pc_off, &v, 8); pc_off += 8;
      } else if (strcmp(args[i].kind, "ptr") == 0) {
        pc_off = (pc_off + 7u) & ~7u;
        uint64_t addr = 0; int found = 0;
        for (int b = 0; b < nbufs; b++) {
          if (strcmp(bufs[b].name, args[i].val) == 0) { addr = bufs[b].addr; found = 1; break; }
        }
        if (!found) {
          fprintf(stderr, "njvm-metal-run: unknown buffer %s\n", args[i].val);
          return 1;
        }
        memcpy(pc_bytes + pc_off, &addr, 8); pc_off += 8;
      } else {
        fprintf(stderr, "njvm-metal-run: unknown arg kind %s\n", args[i].kind);
        return 1;
      }
    }
    uint32_t pc_size = (pc_off + 7u) & ~7u;

    id<MTLCommandQueue> queue = [device newCommandQueue];
    MTLSize tg_count = MTLSizeMake(gx, gy, gz);
    MTLSize tg_size = MTLSizeMake(wx, wy, wz);
    double *times_ms = (double *)calloc((size_t)iters, sizeof(double));
    for (int run = -warmup; run < iters; run++) {
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        for (int i = 0; i < nbufs; i++) {
          [enc useResource:bufs[i].buf usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        }
        if (pc_size > 0) {
          [enc setBytes:pc_bytes length:pc_size atIndex:0];
        }
        [enc dispatchThreadgroups:tg_count threadsPerThreadgroup:tg_size];
        [enc endEncoding];
        CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        [cmd commit];
        [cmd waitUntilCompleted];
        CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
        if (cmd.status == MTLCommandBufferStatusError) {
          fprintf(stderr, "njvm-metal-run: GPU execution failed: %s\n",
                  cmd.error ? [[cmd.error localizedDescription] UTF8String] : "unknown error");
          free(times_ms);
          return 1;
        }
        if (run >= 0) {
          double gpu_s = cmd.GPUEndTime - cmd.GPUStartTime;
          times_ms[run] = (gpu_s > 0.0) ? (gpu_s * 1000.0) : ((t1 - t0) * 1000.0);
        }
      }
    }
    if (warmup > 0 || iters > 1) {
      // Sort copy for min & median
      double sum = 0.0;
      for (int i = 0; i < iters; i++) sum += times_ms[i];
      for (int i = 0; i < iters; i++) {
        for (int j = i + 1; j < iters; j++) {
          if (times_ms[j] < times_ms[i]) { double tmp = times_ms[i]; times_ms[i] = times_ms[j]; times_ms[j] = tmp; }
        }
      }
      double med = (iters % 2 == 1) ? times_ms[iters / 2] : 0.5 * (times_ms[iters / 2 - 1] + times_ms[iters / 2]);
      printf("TIMING min_ms=%.4f median_ms=%.4f avg_ms=%.4f iters=%d warmup=%d\n",
             times_ms[0], med, sum / (double)iters, iters, warmup);
    }
    free(times_ms);

    for (int i = 0; i < nbufs; i++) {
      if (bufs[i].out_path[0]) {
        FILE *f = fopen(bufs[i].out_path, "wb");
        if (!f) { fprintf(stderr, "njvm-metal-run: cannot write %s\n", bufs[i].out_path); return 1; }
        fwrite(bufs[i].buf.contents, 1, bufs[i].size, f);
        fclose(f);
      }
    }

    printf("DISPATCH OK (grid=%ux%ux%u, wg=%lux%lux%lu, entry=%s, gpu=%s)\n",
           gx, gy, gz,
           (unsigned long)wx, (unsigned long)wy, (unsigned long)wz,
           entry, [device.name UTF8String]);
    return 0;
  }
}
