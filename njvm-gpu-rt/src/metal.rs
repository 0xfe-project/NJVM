//! Native macOS Metal 3 compute backend using `Metal.framework` + `objc_msgSend`.
//!
//! Zero MoltenVK, zero third-party Objective-C crates.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::Mutex;

use crate::{
    desc_blob, njvm_gpu_buf_t, njvm_gpu_desc_t, NJVM_GPU_ERR_ALLOC, NJVM_GPU_ERR_COMPILE,
    NJVM_GPU_ERR_DISPATCH, NJVM_GPU_ERR_FORMAT, NJVM_GPU_ERR_NO_DEVICE, NJVM_GPU_FORMAT_MSL,
    NJVM_GPU_OK,
};

type Id = *mut c_void;
type Sel = *mut c_void;
type Class = *mut c_void;
type NSUInteger = usize;

const MTL_RESOURCE_STORAGE_MODE_SHARED: NSUInteger = 0;
const MTL_RESOURCE_USAGE_READ_WRITE: NSUInteger = 1 | 2;
const MTL_LANGUAGE_VERSION_3_0: NSUInteger = 0x30000;
const MTL_COMMAND_BUFFER_STATUS_COMPLETED: NSUInteger = 4;
const MTL_COMMAND_BUFFER_STATUS_ERROR: NSUInteger = 5;

#[repr(C)]
#[derive(Clone, Copy)]
struct MTLSize {
    width: NSUInteger,
    height: NSUInteger,
    depth: NSUInteger,
}

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "Foundation", kind = "framework")]
extern "C" {}

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Class;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[inline(always)]
unsafe fn sel(name: &[u8]) -> Sel {
    sel_registerName(name.as_ptr() as *const c_char)
}

#[inline(always)]
unsafe fn msg0(obj: Id, s: Sel) -> Id {
    let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline(always)]
unsafe fn msg0_void(obj: Id, s: Sel) {
    let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s);
}

#[inline(always)]
unsafe fn msg0_u64(obj: Id, s: Sel) -> u64 {
    let f: unsafe extern "C" fn(Id, Sel) -> u64 =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline(always)]
unsafe fn msg0_usize(obj: Id, s: Sel) -> NSUInteger {
    let f: unsafe extern "C" fn(Id, Sel) -> NSUInteger =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline(always)]
unsafe fn msg1_id(obj: Id, s: Sel, a1: Id) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, Id) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a1)
}

#[inline(always)]
unsafe fn msg1_id_void(obj: Id, s: Sel, a1: Id) {
    let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a1);
}

#[inline(always)]
unsafe fn msg1_usize(obj: Id, s: Sel, a1: NSUInteger) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, NSUInteger) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a1)
}

#[inline(always)]
unsafe fn msg1_usize_void(obj: Id, s: Sel, a1: NSUInteger) {
    let f: unsafe extern "C" fn(Id, Sel, NSUInteger) =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a1);
}

unsafe fn nsstring_from_bytes(bytes: &[u8]) -> Id {
    let cls = objc_getClass(b"NSString\0".as_ptr() as *const c_char);
    let alloc = msg0(cls, sel(b"alloc\0"));
    // initWithBytes:length:encoding: (NSUTF8StringEncoding = 4)
    let f: unsafe extern "C" fn(Id, Sel, *const c_void, NSUInteger, NSUInteger) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    f(
        alloc,
        sel(b"initWithBytes:length:encoding:\0"),
        bytes.as_ptr() as *const c_void,
        bytes.len(),
        4,
    )
}

struct AutoreleasePool(*mut c_void);

impl AutoreleasePool {
    unsafe fn new() -> Self {
        Self(objc_autoreleasePoolPush())
    }
}

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        unsafe {
            objc_autoreleasePoolPop(self.0);
        }
    }
}

struct MetalContext {
    device: Id,
    queue: Id,
    pipelines: HashMap<usize, Id>,
    live_buffers: Vec<Id>,
}

unsafe impl Send for MetalContext {}

static STATE: Mutex<Option<MetalContext>> = Mutex::new(None);

unsafe fn create_context() -> Result<MetalContext, i32> {
    let device = MTLCreateSystemDefaultDevice();
    if device.is_null() {
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    }
    let queue = msg0(device, sel(b"newCommandQueue\0"));
    if queue.is_null() {
        msg0_void(device, sel(b"release\0"));
        return Err(NJVM_GPU_ERR_NO_DEVICE);
    }
    Ok(MetalContext {
        device,
        queue,
        pipelines: HashMap::new(),
        live_buffers: Vec::new(),
    })
}

pub fn init() -> i32 {
    let mut guard = STATE.lock().unwrap();
    if guard.is_some() {
        return NJVM_GPU_OK;
    }
    match unsafe { create_context() } {
        Ok(ctx) => {
            *guard = Some(ctx);
            NJVM_GPU_OK
        }
        Err(e) => e,
    }
}

pub fn shutdown() {
    let mut guard = STATE.lock().unwrap();
    if let Some(ctx) = guard.take() {
        unsafe {
            let rel = sel(b"release\0");
            for (_, pso) in ctx.pipelines {
                msg0_void(pso, rel);
            }
            msg0_void(ctx.queue, rel);
            msg0_void(ctx.device, rel);
        }
    }
}

pub fn buf_alloc(size: u64, out: &mut njvm_gpu_buf_t) -> i32 {
    let mut guard = STATE.lock().unwrap();
    if guard.is_none() {
        match unsafe { create_context() } {
            Ok(ctx) => *guard = Some(ctx),
            Err(e) => return e,
        }
    }
    let ctx = guard.as_mut().unwrap();
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, NSUInteger, NSUInteger) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        let mtl_buf = f(
            ctx.device,
            sel(b"newBufferWithLength:options:\0"),
            size as NSUInteger,
            MTL_RESOURCE_STORAGE_MODE_SHARED,
        );
        if mtl_buf.is_null() {
            return NJVM_GPU_ERR_ALLOC;
        }
        let host_ptr = msg0(mtl_buf, sel(b"contents\0"));
        let device_addr = msg0_u64(mtl_buf, sel(b"gpuAddress\0"));
        ctx.live_buffers.push(mtl_buf);
        *out = njvm_gpu_buf_t {
            host_ptr,
            device_addr,
            size,
            handle: mtl_buf,
        };
        NJVM_GPU_OK
    }
}

pub fn buf_free(buf: &mut njvm_gpu_buf_t) {
    let mut guard = STATE.lock().unwrap();
    if let Some(ctx) = guard.as_mut() {
        ctx.live_buffers.retain(|&b| b != buf.handle);
    }
    unsafe {
        if !buf.handle.is_null() {
            msg0_void(buf.handle, sel(b"release\0"));
        }
    }
}

pub unsafe fn dispatch(desc: *const njvm_gpu_desc_t, grid: [u32; 3], params: &[u8]) -> i32 {
    let _pool = AutoreleasePool::new();
    let d = &*desc;
    if d.format != NJVM_GPU_FORMAT_MSL {
        return NJVM_GPU_ERR_FORMAT;
    }
    let blob = match desc_blob(desc) {
        Ok(b) => b,
        Err(e) => return e,
    };

    let mut guard = STATE.lock().unwrap();
    if guard.is_none() {
        match create_context() {
            Ok(ctx) => *guard = Some(ctx),
            Err(e) => return e,
        }
    }
    let ctx = guard.as_mut().unwrap();

    let key = desc as usize;
    if !ctx.pipelines.contains_key(&key) {
        let src_ns = nsstring_from_bytes(blob);
        if src_ns.is_null() {
            return NJVM_GPU_ERR_COMPILE;
        }
        let opts_cls = objc_getClass(b"MTLCompileOptions\0".as_ptr() as *const c_char);
        let opts = msg0(opts_cls, sel(b"new\0"));
        if !opts.is_null() {
            msg1_usize_void(
                opts,
                sel(b"setLanguageVersion:\0"),
                MTL_LANGUAGE_VERSION_3_0,
            );
        }
        let mut err: Id = ptr::null_mut();
        let new_lib: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        let lib = new_lib(
            ctx.device,
            sel(b"newLibraryWithSource:options:error:\0"),
            src_ns,
            opts,
            &mut err,
        );
        if !opts.is_null() {
            msg0_void(opts, sel(b"release\0"));
        }
        msg0_void(src_ns, sel(b"release\0"));
        if lib.is_null() {
            return NJVM_GPU_ERR_COMPILE;
        }

        // Query [lib functionNames] and use the first entry point (fallback to "main").
        let fn_names = msg0(lib, sel(b"functionNames\0"));
        let fn_count = if fn_names.is_null() {
            0
        } else {
            msg0_usize(fn_names, sel(b"count\0"))
        };
        let (entry_ns, owned_entry) = if fn_count > 0 {
            (msg1_usize(fn_names, sel(b"objectAtIndex:\0"), 0), false)
        } else {
            (nsstring_from_bytes(b"main"), true)
        };
        let func = msg1_id(lib, sel(b"newFunctionWithName:\0"), entry_ns);
        if owned_entry {
            msg0_void(entry_ns, sel(b"release\0"));
        }
        msg0_void(lib, sel(b"release\0"));
        if func.is_null() {
            return NJVM_GPU_ERR_COMPILE;
        }
        let new_pso: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        let pso = new_pso(
            ctx.device,
            sel(b"newComputePipelineStateWithFunction:error:\0"),
            func,
            &mut err,
        );
        msg0_void(func, sel(b"release\0"));
        if pso.is_null() {
            return NJVM_GPU_ERR_COMPILE;
        }
        ctx.pipelines.insert(key, pso);
    }

    let pso = *ctx.pipelines.get(&key).unwrap();
    let cmd_buf = msg0(ctx.queue, sel(b"commandBuffer\0"));
    if cmd_buf.is_null() {
        return NJVM_GPU_ERR_DISPATCH;
    }
    let enc = msg0(cmd_buf, sel(b"computeCommandEncoder\0"));
    if enc.is_null() {
        return NJVM_GPU_ERR_DISPATCH;
    }
    msg1_id_void(enc, sel(b"setComputePipelineState:\0"), pso);

    // Make all live GPU buffers resident for 64-bit raw pointer (gpuAddress) access.
    let use_res: unsafe extern "C" fn(Id, Sel, Id, NSUInteger) =
        std::mem::transmute(objc_msgSend as *const c_void);
    let use_res_sel = sel(b"useResource:usage:\0");
    for &mtl_buf in &ctx.live_buffers {
        use_res(enc, use_res_sel, mtl_buf, MTL_RESOURCE_USAGE_READ_WRITE);
    }

    let mut staging_buf: Id = ptr::null_mut();
    if !params.is_empty() {
        if params.len() <= 4096 {
            let set_bytes: unsafe extern "C" fn(Id, Sel, *const c_void, NSUInteger, NSUInteger) =
                std::mem::transmute(objc_msgSend as *const c_void);
            set_bytes(
                enc,
                sel(b"setBytes:length:atIndex:\0"),
                params.as_ptr() as *const c_void,
                params.len(),
                0,
            );
        } else {
            let new_buf: unsafe extern "C" fn(
                Id,
                Sel,
                *const c_void,
                NSUInteger,
                NSUInteger,
            ) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            staging_buf = new_buf(
                ctx.device,
                sel(b"newBufferWithBytes:length:options:\0"),
                params.as_ptr() as *const c_void,
                params.len(),
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            );
            if staging_buf.is_null() {
                msg0_void(enc, sel(b"endEncoding\0"));
                return NJVM_GPU_ERR_ALLOC;
            }
            let set_buf: unsafe extern "C" fn(Id, Sel, Id, NSUInteger, NSUInteger) =
                std::mem::transmute(objc_msgSend as *const c_void);
            set_buf(enc, sel(b"setBuffer:offset:atIndex:\0"), staging_buf, 0, 0);
        }
    }

    let grid_sz = MTLSize {
        width: grid[0] as NSUInteger,
        height: grid[1] as NSUInteger,
        depth: grid[2] as NSUInteger,
    };
    let wg_sz = MTLSize {
        width: d.wg_x.max(1) as NSUInteger,
        height: d.wg_y.max(1) as NSUInteger,
        depth: d.wg_z.max(1) as NSUInteger,
    };
    let dispatch_fn: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize) =
        std::mem::transmute(objc_msgSend as *const c_void);
    dispatch_fn(
        enc,
        sel(b"dispatchThreadgroups:threadsPerThreadgroup:\0"),
        grid_sz,
        wg_sz,
    );
    msg0_void(enc, sel(b"endEncoding\0"));
    msg0_void(cmd_buf, sel(b"commit\0"));
    msg0_void(cmd_buf, sel(b"waitUntilCompleted\0"));

    let status = msg0_usize(cmd_buf, sel(b"status\0"));
    if !staging_buf.is_null() {
        msg0_void(staging_buf, sel(b"release\0"));
    }
    if status == MTL_COMMAND_BUFFER_STATUS_ERROR || status != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
        NJVM_GPU_ERR_DISPATCH
    } else {
        NJVM_GPU_OK
    }
}
