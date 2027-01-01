//! Unit & end-to-end tests for `njvm-gpu-rt` (`libnjvm_gpu_rt.a`).

use std::ffi::c_void;
use std::ptr;

#[allow(unused_imports)]
use njvm_gpu_rt::{
    njvm_gpu_available, njvm_gpu_buf_alloc, njvm_gpu_buf_download, njvm_gpu_buf_free,
    njvm_gpu_buf_t, njvm_gpu_buf_upload, njvm_gpu_desc_t, njvm_gpu_dispatch, NJVM_GPU_DESC_MAGIC,
    NJVM_GPU_ERR_INVALID_ARG, NJVM_GPU_FORMAT_MSL, NJVM_GPU_FORMAT_SPIRV, NJVM_GPU_OK,
};
use njvm_ir::{
    BinaryOp, ConstVal, Expr, Function, GpuBuiltin, GpuKernel, MemType, Module, Op, TargetLayout,
    Type,
};

#[test]
fn c_abi_validates_invalid_arguments() {
    unsafe {
        assert_eq!(
            njvm_gpu_dispatch(ptr::null(), 1, 1, 1, ptr::null(), 0),
            NJVM_GPU_ERR_INVALID_ARG
        );
        let mut buf = njvm_gpu_buf_t::default();
        assert_eq!(njvm_gpu_buf_alloc(0, &mut buf), NJVM_GPU_ERR_INVALID_ARG);
        assert_eq!(
            njvm_gpu_buf_alloc(16, ptr::null_mut()),
            NJVM_GPU_ERR_INVALID_ARG
        );
        assert_eq!(
            njvm_gpu_buf_upload(&mut buf, ptr::null(), 4, 0),
            NJVM_GPU_ERR_INVALID_ARG
        );
        assert_eq!(
            njvm_gpu_buf_download(&buf, ptr::null_mut(), 4, 0),
            NJVM_GPU_ERR_INVALID_ARG
        );
    }
}

fn build_saxpy_module() -> Module {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    let mut f = Function::new(
        vec![Type::F32, Type::Ptr, Type::Ptr, Type::Ptr, Type::U32],
        vec![],
        vec![Type::U32, Type::Ptr, Type::F32, Type::F32],
    );
    f.body = vec![
        Op::LocalSet {
            idx: 5,
            val: Expr::GpuBuiltin(GpuBuiltin::GlobalInvocationIdX),
        },
        Op::If {
            cond: Expr::binary(
                BinaryOp::Ge,
                Expr::LocalGet(5),
                Expr::LocalGet(4),
                Type::U32,
            ),
            then_body: vec![Op::Return { vals: vec![] }],
            else_body: vec![],
        },
        Op::LocalSet {
            idx: 6,
            val: Expr::Convert {
                from: Type::U32,
                to: Type::Ptr,
                val: Box::new(Expr::binary(
                    BinaryOp::Mul,
                    Expr::LocalGet(5),
                    Expr::Const {
                        ty: Type::U32,
                        val: ConstVal::I32(4),
                    },
                    Type::U32,
                )),
            },
        },
        Op::LocalSet {
            idx: 7,
            val: Expr::Load {
                ty: MemType::F32,
                ptr: Box::new(Expr::binary(
                    BinaryOp::Add,
                    Expr::LocalGet(1),
                    Expr::LocalGet(6),
                    Type::Ptr,
                )),
                offset: 0,
                align: 4,
            },
        },
        Op::LocalSet {
            idx: 8,
            val: Expr::Load {
                ty: MemType::F32,
                ptr: Box::new(Expr::binary(
                    BinaryOp::Add,
                    Expr::LocalGet(2),
                    Expr::LocalGet(6),
                    Type::Ptr,
                )),
                offset: 0,
                align: 4,
            },
        },
        Op::Store {
            ty: MemType::F32,
            ptr: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(3),
                Expr::LocalGet(6),
                Type::Ptr,
            ),
            val: Expr::binary(
                BinaryOp::Add,
                Expr::binary(
                    BinaryOp::Mul,
                    Expr::LocalGet(0),
                    Expr::LocalGet(7),
                    Type::F32,
                ),
                Expr::LocalGet(8),
                Type::F32,
            ),
            offset: 0,
            align: 4,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(f);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "saxpy".into(),
        workgroup_size: [64, 1, 1],
    });
    m
}

#[repr(C)]
struct SaxpyParams {
    a: f32,
    _pad0: u32,
    x_ptr: u64,
    y_ptr: u64,
    out_ptr: u64,
    n: u32,
    _pad1: u32,
}

fn require_gpu_or_skip(test_name: &str) -> bool {
    if njvm_gpu_available() != 0 {
        return true;
    }
    if std::env::var("NJVM_REQUIRE_GPU_RT").as_deref() == Ok("1") {
        panic!("{test_name}: NJVM_REQUIRE_GPU_RT=1 is set but njvm_gpu_available() == 0");
    }
    eprintln!("skipping {test_name}: no Vulkan 1.2 BDA / Metal 3 device available");
    false
}

#[test]
fn e2e_saxpy_dispatch_and_pipeline_cache() {
    if !require_gpu_or_skip("e2e_saxpy_dispatch_and_pipeline_cache") {
        return;
    }

    let m = build_saxpy_module();
    #[cfg(target_os = "macos")]
    let (format, blob): (u32, Vec<u8>) = {
        let msl = njvm::metal::compile_module_to_metal(&m, Some("saxpy")).expect("compile msl");
        (NJVM_GPU_FORMAT_MSL, msl.into_bytes())
    };
    #[cfg(not(target_os = "macos"))]
    let (format, blob): (u32, Vec<u8>) = {
        let spv = njvm::spirv::compile_module_to_spirv(&m, Some("saxpy")).expect("compile spirv");
        (NJVM_GPU_FORMAT_SPIRV, spv)
    };

    // Pack njvm_gpu_desc_t + blob contiguously in memory (identical to .rodata.__njvm_gpu_saxpy).
    let desc_size = std::mem::size_of::<njvm_gpu_desc_t>();
    let mut backing = vec![0u8; desc_size + blob.len()];
    let desc = njvm_gpu_desc_t {
        magic: NJVM_GPU_DESC_MAGIC,
        format,
        blob_len: blob.len() as u64,
        blob_offset: desc_size as i64,
        wg_x: 64,
        wg_y: 1,
        wg_z: 1,
        param_size: std::mem::size_of::<SaxpyParams>() as u32,
    };
    unsafe {
        ptr::copy_nonoverlapping(
            &desc as *const _ as *const u8,
            backing.as_mut_ptr(),
            desc_size,
        );
        ptr::copy_nonoverlapping(
            blob.as_ptr(),
            backing.as_mut_ptr().add(desc_size),
            blob.len(),
        );
    }
    let desc_ptr = backing.as_ptr() as *const njvm_gpu_desc_t;

    const N: usize = 256;
    let bytes = (N * std::mem::size_of::<f32>()) as u64;
    let x_host: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let y_host: Vec<f32> = (0..N).map(|i| (i * 2) as f32).collect();
    let mut out_host = vec![0.0f32; N];

    unsafe {
        let mut bx = njvm_gpu_buf_t::default();
        let mut by = njvm_gpu_buf_t::default();
        let mut bout = njvm_gpu_buf_t::default();
        assert_eq!(njvm_gpu_buf_alloc(bytes, &mut bx), NJVM_GPU_OK);
        assert_eq!(njvm_gpu_buf_alloc(bytes, &mut by), NJVM_GPU_OK);
        assert_eq!(njvm_gpu_buf_alloc(bytes, &mut bout), NJVM_GPU_OK);
        assert_ne!(bx.device_addr, 0);
        assert_ne!(by.device_addr, 0);
        assert_ne!(bout.device_addr, 0);

        assert_eq!(
            njvm_gpu_buf_upload(&mut bx, x_host.as_ptr() as *const c_void, bytes, 0),
            NJVM_GPU_OK
        );
        assert_eq!(
            njvm_gpu_buf_upload(&mut by, y_host.as_ptr() as *const c_void, bytes, 0),
            NJVM_GPU_OK
        );

        let params = SaxpyParams {
            a: 3.0,
            _pad0: 0,
            x_ptr: bx.device_addr,
            y_ptr: by.device_addr,
            out_ptr: bout.device_addr,
            n: N as u32,
            _pad1: 0,
        };

        // Dispatch twice to exercise both cold compile and desc_ptr pipeline cache hit.
        for _ in 0..2 {
            assert_eq!(
                njvm_gpu_dispatch(
                    desc_ptr,
                    (N as u32).div_ceil(64),
                    1,
                    1,
                    &params as *const _ as *const c_void,
                    std::mem::size_of::<SaxpyParams>() as u32,
                ),
                NJVM_GPU_OK
            );
        }

        assert_eq!(
            njvm_gpu_buf_download(&bout, out_host.as_mut_ptr() as *mut c_void, bytes, 0),
            NJVM_GPU_OK
        );

        for i in 0..N {
            let expected = 3.0 * x_host[i] + y_host[i];
            assert!(
                (out_host[i] - expected).abs() < 1e-4,
                "mismatch at {i}: got {}, expected {expected}",
                out_host[i]
            );
        }

        njvm_gpu_buf_free(&mut bx);
        njvm_gpu_buf_free(&mut by);
        njvm_gpu_buf_free(&mut bout);
    }
}

#[test]
fn e2e_large_params_over_128b_bda_fallback() {
    // 18 x u64 (144 bytes > 128B Vulkan push constant limit):
    // param 0..16 = 16 u64 addends, param 16 = out_ptr (Ptr), param 17 = n (U32)
    // Writes sum(params[0..16]) + gid to out[gid].
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    let mut params_ty = vec![Type::U64; 16];
    params_ty.push(Type::Ptr); // idx 16: out_ptr
    params_ty.push(Type::U32); // idx 17: n
    let mut f = Function::new(params_ty, vec![], vec![Type::U32, Type::U64, Type::Ptr]);
    let mut sum_expr = Expr::LocalGet(0);
    for i in 1..16u32 {
        sum_expr = Expr::binary(BinaryOp::Add, sum_expr, Expr::LocalGet(i), Type::U64);
    }
    f.body = vec![
        Op::LocalSet {
            idx: 18,
            val: Expr::GpuBuiltin(GpuBuiltin::GlobalInvocationIdX),
        },
        Op::If {
            cond: Expr::binary(
                BinaryOp::Ge,
                Expr::LocalGet(18),
                Expr::LocalGet(17),
                Type::U32,
            ),
            then_body: vec![Op::Return { vals: vec![] }],
            else_body: vec![],
        },
        Op::LocalSet {
            idx: 19,
            val: Expr::binary(
                BinaryOp::Add,
                sum_expr,
                Expr::Convert {
                    from: Type::U32,
                    to: Type::U64,
                    val: Box::new(Expr::LocalGet(18)),
                },
                Type::U64,
            ),
        },
        Op::LocalSet {
            idx: 20,
            val: Expr::Convert {
                from: Type::U32,
                to: Type::Ptr,
                val: Box::new(Expr::binary(
                    BinaryOp::Mul,
                    Expr::LocalGet(18),
                    Expr::Const {
                        ty: Type::U32,
                        val: ConstVal::I32(8),
                    },
                    Type::U32,
                )),
            },
        },
        Op::Store {
            ty: MemType::I64,
            ptr: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(16),
                Expr::LocalGet(20),
                Type::Ptr,
            ),
            val: Expr::LocalGet(19),
            offset: 0,
            align: 8,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(f);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "large_params".into(),
        workgroup_size: [64, 1, 1],
    });

    // Always verify shader emission succeeds even without a GPU device.
    #[cfg(target_os = "macos")]
    let (format, blob): (u32, Vec<u8>) = {
        let msl = njvm::metal::compile_module_to_metal(&m, Some("large_params"))
            .expect("compile msl large_params");
        (NJVM_GPU_FORMAT_MSL, msl.into_bytes())
    };
    #[cfg(not(target_os = "macos"))]
    let (format, blob): (u32, Vec<u8>) = {
        let spv = njvm::spirv::compile_module_to_spirv(&m, Some("large_params"))
            .expect("compile spirv large_params");
        (NJVM_GPU_FORMAT_SPIRV, spv)
    };
    assert!(!blob.is_empty());

    if !require_gpu_or_skip("e2e_large_params_over_128b_bda_fallback") {
        return;
    }

    #[repr(C)]
    struct LargeParams {
        vals: [u64; 16],
        out_ptr: u64,
        n: u32,
        _pad: u32,
    }
    assert!(std::mem::size_of::<LargeParams>() > 128);

    let desc_size = std::mem::size_of::<njvm_gpu_desc_t>();
    let mut backing = vec![0u8; desc_size + blob.len()];
    let desc = njvm_gpu_desc_t {
        magic: NJVM_GPU_DESC_MAGIC,
        format,
        blob_len: blob.len() as u64,
        blob_offset: desc_size as i64,
        wg_x: 64,
        wg_y: 1,
        wg_z: 1,
        param_size: std::mem::size_of::<LargeParams>() as u32,
    };
    unsafe {
        ptr::copy_nonoverlapping(
            &desc as *const _ as *const u8,
            backing.as_mut_ptr(),
            desc_size,
        );
        ptr::copy_nonoverlapping(
            blob.as_ptr(),
            backing.as_mut_ptr().add(desc_size),
            blob.len(),
        );
    }
    let desc_ptr = backing.as_ptr() as *const njvm_gpu_desc_t;

    const N: usize = 64;
    let bytes = (N * std::mem::size_of::<u64>()) as u64;
    let mut out_host = vec![0u64; N];
    let vals: [u64; 16] = std::array::from_fn(|i| (i as u64) + 1);
    let base_sum: u64 = vals.iter().sum();

    unsafe {
        let mut bout = njvm_gpu_buf_t::default();
        assert_eq!(njvm_gpu_buf_alloc(bytes, &mut bout), NJVM_GPU_OK);
        let params = LargeParams {
            vals,
            out_ptr: bout.device_addr,
            n: N as u32,
            _pad: 0,
        };
        assert_eq!(
            njvm_gpu_dispatch(
                desc_ptr,
                1,
                1,
                1,
                &params as *const _ as *const c_void,
                std::mem::size_of::<LargeParams>() as u32,
            ),
            NJVM_GPU_OK
        );
        assert_eq!(
            njvm_gpu_buf_download(&bout, out_host.as_mut_ptr() as *mut c_void, bytes, 0),
            NJVM_GPU_OK
        );
        for (i, &got) in out_host.iter().enumerate() {
            assert_eq!(got, base_sum + i as u64, "mismatch at {i}");
        }
        njvm_gpu_buf_free(&mut bout);
    }
}
