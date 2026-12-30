//! Unit tests for `njvm-metal` covering all required MSL 3.x capabilities:
//! 1. 64-bit raw device pointer read/write (SAXPY) + NjvmParams ABI layout
//! 2. threadgroup shared memory + threadgroup_barrier / simdgroup_barrier + atomics
//! 3. Explicit private call stack recursion elimination (fib)
//! 4. Function pointer ID switch dispatch + irreducible multi-entry loop CFG
//! 5. Divergent workgroup barrier reconvergence
//!
//! On macOS hosts where `xcrun -sdk macosx metal` is available, each emitted
//! `.metal` shader is also statically compiled to AIR for zero-error verification.

use std::io::Write;
use std::process::{Command, Stdio};

use njvm_ir::{
    AbiType, AtomicOp, BinaryOp, CallCSig, ConstVal, Expr, Function, GpuBarrierKind, GpuBuiltin,
    GpuKernel, GpuScope, GpuSharedVar, MemType, Module, Op, TargetLayout, Type,
};
use njvm_metal::compile_module_to_metal;

fn maybe_xcrun_metal_validate(name: &str, msl: &str) {
    // Only invoke xcrun metal when available (macOS); skip cleanly on Linux/Windows CI.
    if !cfg!(target_os = "macos") {
        return;
    }
    let probe = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "--version"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if !matches!(probe, Ok(s) if s.success()) {
        return;
    }
    let tmp_dir = std::env::temp_dir();
    let air_path = tmp_dir.join(format!("njvm_metal_test_{name}_{}.air", std::process::id()));
    let mut child = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-std=metal3.0",
            "-x",
            "metal",
            "-c",
            "-",
            "-o",
            air_path.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn xcrun metal");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(msl.as_bytes())
        .expect("write msl to xcrun metal stdin");
    let out = child.wait_with_output().expect("wait xcrun metal");
    let _ = std::fs::remove_file(&air_path);
    assert!(
        out.status.success(),
        "xcrun metal failed for {name}:
STDERR:
{}
MSL:
{msl}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn metal_emit_saxpy_raw_ptr64() {
    // saxpy(a: f32, x: ptr, y: ptr, out: ptr, n: u32)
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
    njvm_ir::verify_module(&m).unwrap();
    let msl = compile_module_to_metal(&m, Some("saxpy")).unwrap();

    assert!(msl.contains("#include <metal_stdlib>"));
    assert!(msl.contains("struct NjvmParams"));
    assert!(
        msl.contains("uint8_t _pad0[4];"),
        "8-byte alignment padding after f32 arg0:
{msl}"
    );
    assert!(msl.contains("kernel void saxpy("));
    assert!(msl.contains("constant NjvmParams& _njvm_params [[buffer(0)]]"));
    assert!(msl.contains("[[thread_position_in_grid]]"));
    assert!(msl.contains("reinterpret_cast<device const float*>"));
    assert!(msl.contains("reinterpret_cast<device float*>"));
    assert!(
        !msl.contains("goto "),
        "MSL must not emit unstructured goto"
    );
    maybe_xcrun_metal_validate("saxpy", &msl);
}

#[test]
fn metal_emit_shared_memory_barriers_and_atomics() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.gpu_shared_vars.push(GpuSharedVar {
        name: "sdata".into(),
        elem_ty: Type::U32,
        elem_count: 64,
        align: 4,
    });
    let mut f = Function::new(
        vec![Type::Ptr],
        vec![],
        vec![Type::U32, Type::Ptr, Type::U32],
    );
    f.body = vec![
        Op::LocalSet {
            idx: 1,
            val: Expr::GpuBuiltin(GpuBuiltin::LocalInvocationIdX),
        },
        Op::LocalSet {
            idx: 2,
            val: Expr::binary(
                BinaryOp::Add,
                Expr::GpuSharedAddr(0),
                Expr::Convert {
                    from: Type::U32,
                    to: Type::Ptr,
                    val: Box::new(Expr::binary(
                        BinaryOp::Mul,
                        Expr::LocalGet(1),
                        Expr::Const {
                            ty: Type::U32,
                            val: ConstVal::I32(4),
                        },
                        Type::U32,
                    )),
                },
                Type::Ptr,
            ),
        },
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::LocalGet(2),
            val: Expr::LocalGet(1),
            offset: 0,
            align: 4,
        },
        Op::GpuBarrier {
            kind: GpuBarrierKind::Control,
            scope: GpuScope::Workgroup,
        },
        Op::GpuBarrier {
            kind: GpuBarrierKind::Control,
            scope: GpuScope::Subgroup,
        },
        Op::Atomic {
            op: AtomicOp::Add,
            width: 4,
            offset: 0,
            ptr: Some(Expr::LocalGet(0)),
            val: Some(Expr::Load {
                ty: MemType::I32,
                ptr: Box::new(Expr::LocalGet(2)),
                offset: 0,
                align: 4,
            }),
            replacement: None,
            dest: Some(3),
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(f);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "reduce".into(),
        workgroup_size: [64, 1, 1],
    });
    njvm_ir::verify_module(&m).unwrap();
    let msl = compile_module_to_metal(&m, Some("reduce")).unwrap();

    assert!(
        msl.contains("threadgroup uint32_t _sh_0[64];"),
        "shared decl missing:
{msl}"
    );
    assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"));
    assert!(msl.contains("reinterpret_cast<device atomic_uint*>"));
    assert!(msl.contains("atomic_fetch_add_explicit("));
    maybe_xcrun_metal_validate("reduce", &msl);
}

#[test]
fn metal_emit_recursive_fib_explicit_call_stack() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    let mut fib = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::I32, Type::I32]);
    fib.body = vec![
        Op::If {
            cond: Expr::binary(
                BinaryOp::Le,
                Expr::LocalGet(0),
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(1),
                },
                Type::I32,
            ),
            then_body: vec![Op::Return {
                vals: vec![Expr::LocalGet(0)],
            }],
            else_body: vec![],
        },
        Op::LocalSet {
            idx: 1,
            val: Expr::Call {
                func_idx: 0,
                args: vec![Expr::binary(
                    BinaryOp::Sub,
                    Expr::LocalGet(0),
                    Expr::Const {
                        ty: Type::I32,
                        val: ConstVal::I32(1),
                    },
                    Type::I32,
                )],
            },
        },
        Op::LocalSet {
            idx: 2,
            val: Expr::Call {
                func_idx: 0,
                args: vec![Expr::binary(
                    BinaryOp::Sub,
                    Expr::LocalGet(0),
                    Expr::Const {
                        ty: Type::I32,
                        val: ConstVal::I32(2),
                    },
                    Type::I32,
                )],
            },
        },
        Op::Return {
            vals: vec![Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(1),
                Expr::LocalGet(2),
                Type::I32,
            )],
        },
    ];
    let mut kernel = Function::new(vec![Type::Ptr], vec![], vec![Type::I32]);
    kernel.body = vec![
        Op::LocalSet {
            idx: 1,
            val: Expr::Call {
                func_idx: 0,
                args: vec![Expr::Convert {
                    from: Type::U32,
                    to: Type::I32,
                    val: Box::new(Expr::GpuBuiltin(GpuBuiltin::GlobalInvocationIdX)),
                }],
            },
        },
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::LocalGet(0),
            val: Expr::LocalGet(1),
            offset: 0,
            align: 4,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(fib);
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 1,
        name: "fib_kernel".into(),
        workgroup_size: [16, 1, 1],
    });
    njvm_ir::verify_module(&m).unwrap();
    let msl = compile_module_to_metal(&m, Some("fib_kernel")).unwrap();

    assert!(
        msl.contains("uint64_t _call_stack["),
        "explicit private call stack missing:
{msl}"
    );
    assert!(
        msl.contains("uint64_t _arg_regs["),
        "arg_regs missing:
{msl}"
    );
    assert!(msl.contains("while (true) {"));
    assert!(msl.contains("switch ("));
    assert!(
        !msl.contains("fib("),
        "must not emit recursive MSL function calls"
    );
    maybe_xcrun_metal_validate("fib_kernel", &msl);
}

#[test]
fn metal_emit_fnptr_switch_and_irreducible_cfg() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.call_c_sigs.push(CallCSig {
        params: vec![AbiType::I32],
        ret: AbiType::I32,
        fixed_args: None,
    });
    let mut add1 = Function::new(vec![Type::I32], vec![Type::I32], vec![]);
    add1.body = vec![Op::Return {
        vals: vec![Expr::binary(
            BinaryOp::Add,
            Expr::LocalGet(0),
            Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(1),
            },
            Type::I32,
        )],
    }];
    let mut mul2 = Function::new(vec![Type::I32], vec![Type::I32], vec![]);
    mul2.body = vec![Op::Return {
        vals: vec![Expr::binary(
            BinaryOp::Mul,
            Expr::LocalGet(0),
            Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(2),
            },
            Type::I32,
        )],
    }];
    let mut kernel = Function::new(
        vec![Type::Ptr],
        vec![],
        vec![Type::Ptr, Type::I32, Type::U32],
    );
    kernel.body = vec![
        Op::LocalSet {
            idx: 3,
            val: Expr::GpuBuiltin(GpuBuiltin::GlobalInvocationIdX),
        },
        Op::LocalSet {
            idx: 2,
            val: Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(1),
            },
        },
        Op::JmpIf {
            cond: Expr::binary(
                BinaryOp::And,
                Expr::LocalGet(3),
                Expr::Const {
                    ty: Type::U32,
                    val: ConstVal::I32(1),
                },
                Type::U32,
            ),
            target: 2,
        },
        Op::Label {
            id: 1,
            params: vec![],
        },
        Op::LocalSet {
            idx: 1,
            val: Expr::FuncAddr(0),
        },
        Op::LocalSet {
            idx: 2,
            val: Expr::CallCIndirect {
                sig_idx: 0,
                callee: Box::new(Expr::LocalGet(1)),
                args: vec![Expr::LocalGet(2)],
            },
        },
        Op::JmpIf {
            cond: Expr::binary(
                BinaryOp::Lt,
                Expr::LocalGet(2),
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(10),
                },
                Type::I32,
            ),
            target: 2,
        },
        Op::Jmp { target: 3 },
        Op::Label {
            id: 2,
            params: vec![],
        },
        Op::LocalSet {
            idx: 1,
            val: Expr::FuncAddr(1),
        },
        Op::LocalSet {
            idx: 2,
            val: Expr::CallCIndirect {
                sig_idx: 0,
                callee: Box::new(Expr::LocalGet(1)),
                args: vec![Expr::LocalGet(2)],
            },
        },
        Op::JmpIf {
            cond: Expr::binary(
                BinaryOp::Lt,
                Expr::LocalGet(2),
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(10),
                },
                Type::I32,
            ),
            target: 1,
        },
        Op::Label {
            id: 3,
            params: vec![],
        },
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::LocalGet(0),
            val: Expr::LocalGet(2),
            offset: 0,
            align: 4,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(add1);
    m.functions.push(mul2);
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 2,
        name: "fnptr_irred".into(),
        workgroup_size: [32, 1, 1],
    });
    njvm_ir::verify_module(&m).unwrap();
    let msl = compile_module_to_metal(&m, Some("fnptr_irred")).unwrap();

    assert!(msl.contains("while (true) {"));
    // Must have nested switch for indirect fn-ptr dispatch inside the state-machine switch
    assert!(
        msl.matches("switch (").count() >= 2,
        "expected state-machine + fnptr switch:
{msl}"
    );
    assert!(msl.contains("case 1u:") && msl.contains("case 2u:"));
    assert!(!msl.contains("goto "), "irreducible CFG must be structured");
    maybe_xcrun_metal_validate("fnptr_irred", &msl);
}

#[test]
fn metal_emit_divergent_barrier_reconvergence() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.gpu_shared_vars.push(GpuSharedVar {
        name: "sbuf".into(),
        elem_ty: Type::U32,
        elem_count: 32,
        align: 4,
    });
    let mut kernel = Function::new(vec![Type::Ptr], vec![], vec![Type::U32]);
    kernel.body = vec![
        Op::LocalSet {
            idx: 1,
            val: Expr::GpuBuiltin(GpuBuiltin::LocalInvocationIdX),
        },
        Op::If {
            cond: Expr::binary(
                BinaryOp::Lt,
                Expr::LocalGet(1),
                Expr::Const {
                    ty: Type::U32,
                    val: ConstVal::I32(16),
                },
                Type::U32,
            ),
            then_body: vec![
                Op::Store {
                    ty: MemType::I32,
                    ptr: Expr::GpuSharedAddr(0),
                    val: Expr::LocalGet(1),
                    offset: 0,
                    align: 4,
                },
                Op::GpuBarrier {
                    kind: GpuBarrierKind::Control,
                    scope: GpuScope::Workgroup,
                },
            ],
            else_body: vec![],
        },
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::LocalGet(0),
            val: Expr::Load {
                ty: MemType::I32,
                ptr: Box::new(Expr::GpuSharedAddr(0)),
                offset: 0,
                align: 4,
            },
            offset: 0,
            align: 4,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "div_barrier".into(),
        workgroup_size: [32, 1, 1],
    });
    njvm_ir::verify_module(&m).unwrap();
    let msl = compile_module_to_metal(&m, Some("div_barrier")).unwrap();

    assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"));
    // Outer uniform reconvergence loop + inner state-machine loop
    assert!(
        msl.matches("while (true) {").count() >= 2,
        "expected outer + inner loops:
{msl}"
    );
    maybe_xcrun_metal_validate("div_barrier", &msl);
}

#[test]
fn metal_emit_subgroup_barrier_and_shared_atomics() {
    use njvm_gpu_lower::{
        GpuExpr, GpuKernelFn, GpuModule, GpuParam, GpuScalarType, GpuSharedDecl, GpuStmt,
        LoweredKernelStats,
    };
    use njvm_metal::emit_kernel_msl;

    let gpu = GpuModule {
        shared_vars: vec![GpuSharedDecl {
            name: "sh_cnt".into(),
            elem_ty: GpuScalarType::U32,
            elem_count: 16,
            align: 4,
            internal: false,
        }],
        kernels: vec![GpuKernelFn {
            name: "sg_atomic".into(),
            workgroup_size: [32, 1, 1],
            params: vec![GpuParam {
                name: "arg0".into(),
                ty: GpuScalarType::U64,
                offset: 0,
            }],
            locals: vec![GpuScalarType::U32, GpuScalarType::U64],
            call_stack_slots: 0,
            arg_reg_slots: 0,
            body: vec![
                GpuStmt::SharedAtomic {
                    op: AtomicOp::Add,
                    var_idx: 0,
                    byte_offset: GpuExpr::Const {
                        ty: GpuScalarType::U64,
                        val: ConstVal::I64(0),
                    },
                    val: Some(GpuExpr::Builtin(GpuBuiltin::SubgroupLocalInvocationId)),
                    replacement: None,
                    dest: Some(0),
                },
                GpuStmt::Barrier {
                    kind: GpuBarrierKind::Control,
                    scope: GpuScope::Subgroup,
                },
                GpuStmt::GlobalAtomic {
                    op: AtomicOp::Cmpxchg,
                    width: 4,
                    addr: GpuExpr::ParamGet(0),
                    val: Some(GpuExpr::Const {
                        ty: GpuScalarType::U32,
                        val: ConstVal::I32(0),
                    }),
                    replacement: Some(GpuExpr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(GpuExpr::Builtin(GpuBuiltin::SubgroupId)),
                        rhs: Box::new(GpuExpr::Builtin(GpuBuiltin::SubgroupSize)),
                        op_ty: GpuScalarType::U32,
                        res_ty: GpuScalarType::U32,
                    }),
                    dest: Some(0),
                },
                GpuStmt::Return,
            ],
            stats: LoweredKernelStats::default(),
        }],
    };

    let msl = emit_kernel_msl(&gpu, 0).unwrap();
    assert!(
        msl.contains("threadgroup atomic_uint _sh_0[16];"),
        "atomic shared decl:
{msl}"
    );
    assert!(
        msl.contains("simdgroup_barrier(mem_flags::mem_threadgroup);"),
        "simdgroup barrier:
{msl}"
    );
    assert!(msl.contains("[[simdgroup_index_in_threadgroup]]"));
    assert!(msl.contains("[[thread_index_in_simdgroup]]"));
    assert!(msl.contains("[[threads_per_simdgroup]]"));
    assert!(msl.contains("reinterpret_cast<device atomic_uint*>"));
    assert!(msl.contains("atomic_compare_exchange_weak_explicit("));
    maybe_xcrun_metal_validate("sg_atomic", &msl);
}

#[test]
fn metal_emit_rejects_64bit_global_atomics() {
    use njvm_gpu_lower::{
        GpuExpr, GpuKernelFn, GpuModule, GpuParam, GpuScalarType, GpuStmt, LoweredKernelStats,
    };
    use njvm_metal::emit_kernel_msl;

    for op in [AtomicOp::Add, AtomicOp::Cmpxchg, AtomicOp::Load] {
        let gpu = GpuModule {
            shared_vars: vec![],
            kernels: vec![GpuKernelFn {
                name: "g64_atomic".into(),
                workgroup_size: [32, 1, 1],
                params: vec![GpuParam {
                    name: "arg0".into(),
                    ty: GpuScalarType::U64,
                    offset: 0,
                }],
                locals: vec![GpuScalarType::U64],
                call_stack_slots: 0,
                arg_reg_slots: 0,
                body: vec![
                    GpuStmt::GlobalAtomic {
                        op,
                        width: 8,
                        addr: GpuExpr::ParamGet(0),
                        val: if op == AtomicOp::Load {
                            None
                        } else {
                            Some(GpuExpr::Const {
                                ty: GpuScalarType::U64,
                                val: ConstVal::I64(1),
                            })
                        },
                        replacement: if op == AtomicOp::Cmpxchg {
                            Some(GpuExpr::Const {
                                ty: GpuScalarType::U64,
                                val: ConstVal::I64(2),
                            })
                        } else {
                            None
                        },
                        dest: Some(0),
                    },
                    GpuStmt::Return,
                ],
                stats: LoweredKernelStats::default(),
            }],
        };
        let err = emit_kernel_msl(&gpu, 0)
            .expect_err("64-bit global atomic should be rejected in MSL 3.x");
        assert!(
            err.message.contains("64-bit global atomic"),
            "unexpected error: {err}"
        );
    }
}

#[test]
fn metal_emit_reducible_loop_structured_and_restrict() {
    // Reducible counted loop: sum = 0; for (i = 0; i < n; i++) sum += a[i]; *out = sum;
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    let mut f = Function::new(
        vec![Type::Ptr, Type::Ptr, Type::U32],
        vec![],
        vec![Type::U32, Type::F32],
    );
    f.body = vec![
        Op::LocalSet {
            idx: 3,
            val: Expr::Const {
                ty: Type::U32,
                val: ConstVal::I32(0),
            },
        },
        Op::LocalSet {
            idx: 4,
            val: Expr::Const {
                ty: Type::F32,
                val: ConstVal::F32(0.0f32.to_bits()),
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
                Expr::LocalGet(2),
                Type::U32,
            ),
            target: 2,
        },
        Op::LocalSet {
            idx: 4,
            val: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(4),
                Expr::Load {
                    ty: MemType::F32,
                    ptr: Box::new(Expr::binary(
                        BinaryOp::Add,
                        Expr::LocalGet(0),
                        Expr::Convert {
                            from: Type::U32,
                            to: Type::Ptr,
                            val: Box::new(Expr::binary(
                                BinaryOp::Mul,
                                Expr::LocalGet(3),
                                Expr::Const {
                                    ty: Type::U32,
                                    val: ConstVal::I32(4),
                                },
                                Type::U32,
                            )),
                        },
                        Type::Ptr,
                    )),
                    offset: 0,
                    align: 4,
                },
                Type::F32,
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
            ty: MemType::F32,
            ptr: Expr::LocalGet(1),
            val: Expr::LocalGet(4),
            offset: 0,
            align: 4,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(f);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "reducible_dot".into(),
        workgroup_size: [64, 1, 1],
    });
    njvm_ir::verify_module(&m).unwrap();
    let msl = compile_module_to_metal(&m, Some("reducible_dot")).unwrap();
    assert!(
        !msl.contains("switch ("),
        "reducible loop must not emit switch:
{msl}"
    );
    assert!(
        !msl.contains("_brk_"),
        "reducible loop must not emit _brk_ flag:
{msl}"
    );
    assert!(
        msl.contains("while ("),
        "reducible loop must emit native while:
{msl}"
    );
    assert!(
        msl.contains("device const float* __restrict _p0"),
        "read-only param should get __restrict:
{msl}"
    );
    assert!(
        msl.contains("device float* __restrict _p1"),
        "read-write param should get __restrict:
{msl}"
    );
    maybe_xcrun_metal_validate("reducible_dot", &msl);
}
