/* njvm_gpu_rt.h — C ABI for NJVM GPU Runtime (libnjvm_gpu_rt.a) */
#ifndef NJVM_GPU_RT_H
#define NJVM_GPU_RT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NJVM_GPU_DESC_MAGIC   0x4E4A4750u /* "NJGP" */
#define NJVM_GPU_FORMAT_SPIRV 1u          /* Vulkan 1.2+ SPIR-V 1.5 */
#define NJVM_GPU_FORMAT_MSL   2u          /* Apple Metal Shading Language 3.x */
#define NJVM_GPU_FORMAT_WGSL  3u          /* WebGPU Shading Language, UTF-8, NUL-terminated (njvm::wasm embed) */

#define NJVM_GPU_OK                  0
#define NJVM_GPU_ERR_INVALID_ARG    -1
#define NJVM_GPU_ERR_NO_DEVICE      -2
#define NJVM_GPU_ERR_FORMAT         -3
#define NJVM_GPU_ERR_COMPILE        -4
#define NJVM_GPU_ERR_ALLOC          -5
#define NJVM_GPU_ERR_DISPATCH       -6
#define NJVM_GPU_ERR_UNSUPPORTED    -7

/* Embedded in .rodata.__njvm_gpu_<sym> as __njvm_gpu_desc_<sym> (40 bytes). */
typedef struct njvm_gpu_desc {
    uint32_t magic;       /* NJVM_GPU_DESC_MAGIC */
    uint32_t format;      /* NJVM_GPU_FORMAT_SPIRV, NJVM_GPU_FORMAT_MSL, or NJVM_GPU_FORMAT_WGSL */
    uint64_t blob_len;    /* Shader byte length (excluding NUL for MSL) */
    int64_t  blob_offset; /* Byte offset from &desc to shader blob (40 when inline) */
    uint32_t wg_x;        /* Workgroup X dimension */
    uint32_t wg_y;        /* Workgroup Y dimension */
    uint32_t wg_z;        /* Workgroup Z dimension */
    uint32_t param_size;  /* Byte size of NjvmParams / PushConstant block */
} njvm_gpu_desc_t;

/* Host-visible GPU buffer with 64-bit device virtual address. */
typedef struct njvm_gpu_buf {
    void     *host_ptr;    /* Host-mapped pointer */
    uint64_t  device_addr; /* 64-bit GPU virtual address (VkDeviceAddress / MTLBuffer.gpuAddress) */
    uint64_t  size;        /* Buffer size in bytes */
    void     *handle;      /* Opaque backend handle */
} njvm_gpu_buf_t;

int32_t njvm_gpu_init(void);
void    njvm_gpu_shutdown(void);
int32_t njvm_gpu_available(void);

int32_t njvm_gpu_buf_alloc(uint64_t size, njvm_gpu_buf_t *out_buf);
void    njvm_gpu_buf_free(njvm_gpu_buf_t *buf);
int32_t njvm_gpu_buf_upload(njvm_gpu_buf_t *buf, const void *src, uint64_t len, uint64_t dst_offset);
int32_t njvm_gpu_buf_download(const njvm_gpu_buf_t *buf, void *dst, uint64_t len, uint64_t src_offset);

int32_t njvm_gpu_dispatch(
    const njvm_gpu_desc_t *desc,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    const void *params,
    uint32_t params_len
);

#ifdef __cplusplus
}
#endif

#endif /* NJVM_GPU_RT_H */
