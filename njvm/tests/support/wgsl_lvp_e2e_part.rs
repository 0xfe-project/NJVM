//! Real numeric end-to-end execution of njvm::wgsl-generated WGSL, lowered to SPIR-V via
//! naga (wgsl-in, spv-out) and dispatched for real on a Vulkan device -- the Mesa lavapipe
//! software rasterizer in this environment -- via a minimal descriptor-set compute
//! dispatcher (tests/support/lvp_dispatch.rs; deliberately not the njvm-gpu-rt BDA/
//! push-constant runtime, which targets an incompatible binding model).
//!
//! Covers 3 real numeric kernels as required by the task: vector add, a shared-memory
//! tile reduction with workgroupBarrier, and a 32-bit global atomic accumulation. Every
//! result is checked for exact (0 error) agreement with the host-computed expected value.
//!
//! Gated like njvm-gpu-rt's own e2e tests: skipped (with a diagnostic) when no Vulkan
//! device is reachable, unless NJVM_REQUIRE_GPU_RT=1 is set, in which case a missing
//! device is a hard failure.

#[path = "lvp_dispatch.rs"]
pub(crate) mod lvp_dispatch;

use njvm::wgsl::compile_module_to_wgsl;
use njvm_ir::{
    AtomicOp, BinaryOp, ConstVal, Expr, Function, GpuBarrierKind, GpuBuiltin, GpuKernel, GpuScope,
    GpuSharedVar, MemType, Module, Op, TargetLayout, Type,
};

fn require_gpu_or_skip(test_name: &str) -> bool {
    if lvp_dispatch::vulkan_available() {
        return true;
    }
    if std::env::var("NJVM_REQUIRE_GPU_RT").as_deref() == Ok("1") {
        panic!("{test_name}: NJVM_REQUIRE_GPU_RT=1 is set but no Vulkan device is reachable");
    }
    eprintln!("skipping {test_name}: no Vulkan device available (lavapipe ICD not reachable)");
    false
}

/// njvm::wgsl -> naga wgsl-in -> naga spv-out, ready for real dispatch.
fn compile_to_spirv(m: &Module, kernel_name: &str) -> Vec<u8> {
    njvm_ir::verify_module(m).unwrap();
    let wgsl = compile_module_to_wgsl(m, Some(kernel_name))
        .unwrap_or_else(|e| panic!("{kernel_name}: njvm::wgsl compilation failed: {e}"));
    let module = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
        panic!(
            "{kernel_name}: naga parse failed: {}",
            e.emit_to_string(&wgsl)
        )
    });
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "{kernel_name}: naga validate failed: {}",
            e.emit_to_string(&wgsl)
        )
    });
    let options = naga::back::spv::Options {
        lang_version: (1, 3),
        ..naga::back::spv::Options::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, None)
        .unwrap_or_else(|e| panic!("{kernel_name}: naga spv lowering failed: {e}"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in &words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn byte_idx4(elem_index: Expr) -> Expr {
    Expr::binary(
        BinaryOp::Mul,
        elem_index,
        Expr::Const {
            ty: Type::U32,
            val: ConstVal::I32(4),
        },
        Type::U32,
    )
}

fn global_elem_addr(base_ptr: Expr, elem_index: Expr) -> Expr {
    Expr::binary(
        BinaryOp::Add,
        base_ptr,
        Expr::Convert {
            from: Type::U32,
            to: Type::Ptr,
            val: Box::new(byte_idx4(elem_index)),
        },
        Type::Ptr,
    )
}

fn shared_elem_addr(elem_index: Expr) -> Expr {
    Expr::binary(
        BinaryOp::Add,
        Expr::GpuSharedAddr(0),
        Expr::Convert {
            from: Type::U32,
            to: Type::Ptr,
            val: Box::new(byte_idx4(elem_index)),
        },
        Type::Ptr,
    )
}

#[test]
fn wgsl_lvp_vector_add_real_execution() {
    if !require_gpu_or_skip("wgsl_lvp_vector_add_real_execution") {
        return;
    }
    const N: u32 = 256;
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    let mut f = Function::new(
        vec![Type::Ptr, Type::Ptr, Type::Ptr, Type::U32],
        vec![],
        vec![Type::U32, Type::Ptr, Type::F32, Type::F32],
    );
    f.body = vec![
        Op::LocalSet {
            idx: 4,
            val: Expr::GpuBuiltin(GpuBuiltin::GlobalInvocationIdX),
        },
        Op::If {
            cond: Expr::binary(
                BinaryOp::Ge,
                Expr::LocalGet(4),
                Expr::LocalGet(3),
                Type::U32,
            ),
            then_body: vec![Op::Return { vals: vec![] }],
            else_body: vec![],
        },
        Op::LocalSet {
            idx: 6,
            val: Expr::Load {
                ty: MemType::F32,
                ptr: Box::new(global_elem_addr(Expr::LocalGet(0), Expr::LocalGet(4))),
                offset: 0,
                align: 4,
            },
        },
        Op::LocalSet {
            idx: 7,
            val: Expr::Load {
                ty: MemType::F32,
                ptr: Box::new(global_elem_addr(Expr::LocalGet(1), Expr::LocalGet(4))),
                offset: 0,
                align: 4,
            },
        },
        Op::Store {
            ty: MemType::F32,
            ptr: global_elem_addr(Expr::LocalGet(2), Expr::LocalGet(4)),
            val: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(6),
                Expr::LocalGet(7),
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
        name: "vec_add".into(),
        workgroup_size: [64, 1, 1],
    });

    let spv = compile_to_spirv(&m, "vec_add");

    let a: Vec<f32> = (0..N).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..N).map(|i| (N - i) as f32 * 0.25).collect();
    let a_off: u64 = 0;
    let b_off: u64 = (N as u64) * 4;
    let out_off: u64 = 2 * (N as u64) * 4;
    let mut heap = vec![0u8; (out_off + (N as u64) * 4) as usize];
    heap[a_off as usize..(a_off as usize + a.len() * 4)].copy_from_slice(&bytemuck_f32_slice(&a));
    heap[b_off as usize..(b_off as usize + b.len() * 4)].copy_from_slice(&bytemuck_f32_slice(&b));

    let mut params = Vec::new();
    params.extend_from_slice(&a_off.to_le_bytes());
    params.extend_from_slice(&b_off.to_le_bytes());
    params.extend_from_slice(&out_off.to_le_bytes());
    params.extend_from_slice(&N.to_le_bytes());

    let workgroups = ((N + 63) / 64, 1, 1);
    lvp_dispatch::dispatch_compute(&spv, "vec_add", &mut heap, &params, workgroups)
        .expect("vec_add dispatch failed");

    for i in 0..N as usize {
        let got = f32::from_le_bytes(
            heap[out_off as usize + i * 4..out_off as usize + i * 4 + 4]
                .try_into()
                .unwrap(),
        );
        let want = a[i] + b[i];
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "vec_add[{i}]: got {got}, want {want} (0 error required)"
        );
    }
}

fn bytemuck_f32_slice(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}
#[test]
fn wgsl_lvp_shared_memory_tile_reduction_real_execution() {
    if !require_gpu_or_skip("wgsl_lvp_shared_memory_tile_reduction_real_execution") {
        return;
    }
    // One workgroup of 64 lanes: each lane writes its global index into shared memory,
    // barrier, then lane 0 sums the whole 64-element tile and writes it to heap[0..4].
    const WG: u32 = 64;
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.gpu_shared_vars.push(GpuSharedVar {
        name: "tile".into(),
        elem_ty: Type::U32,
        elem_count: WG,
        align: 4,
    });
    let mut f = Function::new(
        vec![Type::Ptr],
        vec![],
        vec![Type::U32, Type::I32, Type::U32, Type::U32],
    );
    f.body = vec![
        Op::LocalSet {
            idx: 1,
            val: Expr::GpuBuiltin(GpuBuiltin::LocalInvocationIdX),
        },
        Op::Store {
            ty: MemType::I32,
            ptr: shared_elem_addr(Expr::LocalGet(1)),
            val: Expr::Convert {
                from: Type::U32,
                to: Type::I32,
                val: Box::new(Expr::LocalGet(1)),
            },
            offset: 0,
            align: 4,
        },
        Op::GpuBarrier {
            kind: GpuBarrierKind::Control,
            scope: GpuScope::Workgroup,
        },
        Op::If {
            cond: Expr::binary(
                BinaryOp::Eq,
                Expr::LocalGet(1),
                Expr::Const {
                    ty: Type::U32,
                    val: ConstVal::I32(0),
                },
                Type::U32,
            ),
            then_body: vec![
                Op::LocalSet {
                    idx: 2,
                    val: Expr::Const {
                        ty: Type::I32,
                        val: ConstVal::I32(0),
                    },
                },
                Op::LocalSet {
                    idx: 3,
                    val: Expr::Const {
                        ty: Type::U32,
                        val: ConstVal::I32(0),
                    },
                },
                Op::Label {
                    id: 1,
                    params: vec![],
                },
                Op::JmpIf {
                    cond: Expr::binary(
                        BinaryOp::Ge,
                        Expr::LocalGet(3),
                        Expr::Const {
                            ty: Type::U32,
                            val: ConstVal::I32(WG as i32),
                        },
                        Type::U32,
                    ),
                    target: 2,
                },
                Op::LocalSet {
                    idx: 2,
                    val: Expr::binary(
                        BinaryOp::Add,
                        Expr::LocalGet(2),
                        Expr::Load {
                            ty: MemType::I32,
                            ptr: Box::new(shared_elem_addr(Expr::LocalGet(3))),
                            offset: 0,
                            align: 4,
                        },
                        Type::I32,
                    ),
                },
                Op::LocalSet {
                    idx: 3,
                    val: Expr::binary(
                        BinaryOp::Add,
                        Expr::LocalGet(3),
                        Expr::Const {
                            ty: Type::U32,
                            val: ConstVal::I32(1),
                        },
                        Type::U32,
                    ),
                },
                Op::Jmp { target: 1 },
                Op::Label {
                    id: 2,
                    params: vec![],
                },
                Op::Store {
                    ty: MemType::I32,
                    ptr: Expr::LocalGet(0),
                    val: Expr::LocalGet(2),
                    offset: 0,
                    align: 4,
                },
            ],
            else_body: vec![],
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(f);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "tile_reduce".into(),
        workgroup_size: [WG, 1, 1],
    });

    let spv = compile_to_spirv(&m, "tile_reduce");

    let mut heap = vec![0u8; 4];
    let params: Vec<u8> = 0u64.to_le_bytes().to_vec();
    lvp_dispatch::dispatch_compute(&spv, "tile_reduce", &mut heap, &params, (1, 1, 1))
        .expect("tile_reduce dispatch failed");

    let got = u32::from_le_bytes(heap[0..4].try_into().unwrap());
    let want: u32 = (0..WG).sum();
    assert_eq!(
        got, want,
        "tile_reduce: got {got}, want {want} (0 error required)"
    );
}

#[test]
fn wgsl_lvp_global_atomic_accumulation_real_execution() {
    if !require_gpu_or_skip("wgsl_lvp_global_atomic_accumulation_real_execution") {
        return;
    }
    // N lanes across multiple workgroups each atomically add 1 to heap[0..4]; the final
    // sum must equal N exactly (atomics make this race-free, unlike a plain store).
    const N: u32 = 1024;
    let mut f = Function::new(vec![Type::Ptr], vec![], vec![]);
    f.body = vec![
        Op::Atomic {
            op: AtomicOp::Add,
            width: 4,
            offset: 0,
            ptr: Some(Expr::LocalGet(0)),
            val: Some(Expr::Const {
                ty: Type::U32,
                val: ConstVal::I32(1),
            }),
            replacement: None,
            dest: None,
        },
        Op::Return { vals: vec![] },
    ];
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.functions.push(f);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "atomic_sum".into(),
        workgroup_size: [64, 1, 1],
    });

    let spv = compile_to_spirv(&m, "atomic_sum");

    let mut heap = vec![0u8; 4];
    let params: Vec<u8> = 0u64.to_le_bytes().to_vec();
    let workgroups = (N / 64, 1, 1);
    lvp_dispatch::dispatch_compute(&spv, "atomic_sum", &mut heap, &params, workgroups)
        .expect("atomic_sum dispatch failed");

    let got = u32::from_le_bytes(heap[0..4].try_into().unwrap());
    assert_eq!(got, N, "atomic_sum: got {got}, want {N} (0 error required)");
}
