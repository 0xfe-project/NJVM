//! `njvm-gpu-rt`: Lightweight static GPU runtime (`libnjvm_gpu_rt.a`) for NJVM Fat Objects.
//!
//! - Linux / Windows: dynamically loads `libvulkan.so.1` / `vulkan-1.dll` (Vulkan 1.2+ BDA).
//! - macOS: links system `Metal.framework` + `Foundation.framework` using native `objc_msgSend`.
//! - Caches compiled compute pipelines keyed by `desc_ptr`.
//! - Supports PushConstant <= 128B + `PhysicalStorageBuffer64` fallback for larger parameter blocks.
//! - Zero constructors / `#[used]` items: pure CPU programs linked against `libnjvm_gpu_rt.a`
//!   strip all GPU runtime symbols with zero binary size increase.

use std::ffi::c_void;

#[cfg(target_os = "macos")]
mod metal;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vulkan;

pub const NJVM_GPU_DESC_MAGIC: u32 = 0x4E4A_4750;
pub const NJVM_GPU_FORMAT_SPIRV: u32 = 1;
pub const NJVM_GPU_FORMAT_MSL: u32 = 2;
pub const NJVM_GPU_FORMAT_WGSL: u32 = 3;

pub const NJVM_GPU_OK: i32 = 0;
pub const NJVM_GPU_ERR_INVALID_ARG: i32 = -1;
pub const NJVM_GPU_ERR_NO_DEVICE: i32 = -2;
pub const NJVM_GPU_ERR_FORMAT: i32 = -3;
pub const NJVM_GPU_ERR_COMPILE: i32 = -4;
pub const NJVM_GPU_ERR_ALLOC: i32 = -5;
pub const NJVM_GPU_ERR_DISPATCH: i32 = -6;
pub const NJVM_GPU_ERR_UNSUPPORTED: i32 = -7;

/// Maximum inline push-constant payload size in bytes (Vulkan minimum guarantee).
pub const NJVM_GPU_MAX_PUSH_CONSTANTS: usize = 128;

/// Descriptor embedded in `.rodata.__njvm_gpu_<sym>` as `__njvm_gpu_desc_<sym>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct njvm_gpu_desc_t {
    pub magic: u32,
    pub format: u32,
    pub blob_len: u64,
    pub blob_offset: i64,
    pub wg_x: u32,
    pub wg_y: u32,
    pub wg_z: u32,
    pub param_size: u32,
}

/// Host-visible GPU buffer with 64-bit device virtual address.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct njvm_gpu_buf_t {
    pub host_ptr: *mut c_void,
    pub device_addr: u64,
    pub size: u64,
    pub handle: *mut c_void,
}

impl Default for njvm_gpu_buf_t {
    fn default() -> Self {
        Self {
            host_ptr: std::ptr::null_mut(),
            device_addr: 0,
            size: 0,
            handle: std::ptr::null_mut(),
        }
    }
}

/// Extract the shader blob slice from a validated `njvm_gpu_desc_t`.
///
/// # Safety
/// `desc` must point to a valid `njvm_gpu_desc_t` whose `blob_offset` and `blob_len`
/// refer to a live readable byte range.
pub(crate) unsafe fn desc_blob<'a>(desc: *const njvm_gpu_desc_t) -> Result<&'a [u8], i32> {
    if desc.is_null() {
        return Err(NJVM_GPU_ERR_INVALID_ARG);
    }
    let d = &*desc;
    if d.magic != NJVM_GPU_DESC_MAGIC || d.blob_len == 0 {
        return Err(NJVM_GPU_ERR_INVALID_ARG);
    }
    let ptr = (desc as *const u8).offset(d.blob_offset as isize);
    Ok(std::slice::from_raw_parts(ptr, d.blob_len as usize))
}

#[no_mangle]
pub extern "C" fn njvm_gpu_init() -> i32 {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        vulkan::init()
    }
    #[cfg(target_os = "macos")]
    {
        metal::init()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        NJVM_GPU_ERR_UNSUPPORTED
    }
}

#[no_mangle]
pub extern "C" fn njvm_gpu_shutdown() {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        vulkan::shutdown();
    }
    #[cfg(target_os = "macos")]
    {
        metal::shutdown();
    }
}

#[no_mangle]
pub extern "C" fn njvm_gpu_available() -> i32 {
    if njvm_gpu_init() == NJVM_GPU_OK {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn njvm_gpu_buf_alloc(size: u64, out_buf: *mut njvm_gpu_buf_t) -> i32 {
    if out_buf.is_null() || size == 0 {
        return NJVM_GPU_ERR_INVALID_ARG;
    }
    *out_buf = njvm_gpu_buf_t::default();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        vulkan::buf_alloc(size, &mut *out_buf)
    }
    #[cfg(target_os = "macos")]
    {
        metal::buf_alloc(size, &mut *out_buf)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        NJVM_GPU_ERR_UNSUPPORTED
    }
}

#[no_mangle]
pub unsafe extern "C" fn njvm_gpu_buf_free(buf: *mut njvm_gpu_buf_t) {
    if buf.is_null() {
        return;
    }
    let b = &mut *buf;
    if b.handle.is_null() {
        return;
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        vulkan::buf_free(b);
    }
    #[cfg(target_os = "macos")]
    {
        metal::buf_free(b);
    }
    *b = njvm_gpu_buf_t::default();
}

#[no_mangle]
pub unsafe extern "C" fn njvm_gpu_buf_upload(
    buf: *mut njvm_gpu_buf_t,
    src: *const c_void,
    len: u64,
    dst_offset: u64,
) -> i32 {
    if buf.is_null() || (len > 0 && src.is_null()) {
        return NJVM_GPU_ERR_INVALID_ARG;
    }
    let b = &*buf;
    if b.host_ptr.is_null() || dst_offset.saturating_add(len) > b.size {
        return NJVM_GPU_ERR_INVALID_ARG;
    }
    if len > 0 {
        std::ptr::copy_nonoverlapping(
            src as *const u8,
            (b.host_ptr as *mut u8).add(dst_offset as usize),
            len as usize,
        );
    }
    NJVM_GPU_OK
}

#[no_mangle]
pub unsafe extern "C" fn njvm_gpu_buf_download(
    buf: *const njvm_gpu_buf_t,
    dst: *mut c_void,
    len: u64,
    src_offset: u64,
) -> i32 {
    if buf.is_null() || (len > 0 && dst.is_null()) {
        return NJVM_GPU_ERR_INVALID_ARG;
    }
    let b = &*buf;
    if b.host_ptr.is_null() || src_offset.saturating_add(len) > b.size {
        return NJVM_GPU_ERR_INVALID_ARG;
    }
    if len > 0 {
        std::ptr::copy_nonoverlapping(
            (b.host_ptr as *const u8).add(src_offset as usize),
            dst as *mut u8,
            len as usize,
        );
    }
    NJVM_GPU_OK
}

#[no_mangle]
pub unsafe extern "C" fn njvm_gpu_dispatch(
    desc: *const njvm_gpu_desc_t,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    params: *const c_void,
    params_len: u32,
) -> i32 {
    if desc.is_null() || grid_x == 0 || grid_y == 0 || grid_z == 0 {
        return NJVM_GPU_ERR_INVALID_ARG;
    }
    if params_len > 0 && params.is_null() {
        return NJVM_GPU_ERR_INVALID_ARG;
    }
    let param_slice = if params_len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(params as *const u8, params_len as usize)
    };
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        vulkan::dispatch(desc, [grid_x, grid_y, grid_z], param_slice)
    }
    #[cfg(target_os = "macos")]
    {
        metal::dispatch(desc, [grid_x, grid_y, grid_z], param_slice)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        let _ = param_slice;
        NJVM_GPU_ERR_UNSUPPORTED
    }
}
