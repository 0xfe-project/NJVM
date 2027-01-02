//! Unit tests for `njvm-gpu-lower` covering all 4 Shady core capabilities:
//! 1. Irreducible multi-entry loop CFG -> structured state-machine loop + switch
//! 2. Recursive function call -> explicit private call stack (no recursive calls)
//! 3. Function pointer indirect call -> 1-based fn_id table + switch dispatch
//! 4. Divergent workgroup barrier -> uniform top-level reconvergence loop

use njvm_gpu_lower::{lower_module_to_gpu, verify_gpu_module, GpuStmt, LowerOptions};
use njvm_ir::{
    AbiType, BinaryOp, CallCSig, ConstVal, Expr, Function, GpuBarrierKind, GpuBuiltin, GpuKernel,
    GpuScope, GpuSharedVar, MemType, Module, Op, TargetLayout, Type,
};

fn count_barriers(stmts: &[GpuStmt]) -> usize {
    let mut n = 0;
    for s in stmts {
        match s {
            GpuStmt::Barrier { .. } => n += 1,
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                n += count_barriers(then_body) + count_barriers(else_body);
            }
            GpuStmt::Switch { cases, default, .. } => {
                for (_, b) in cases {
                    n += count_barriers(b);
                }
                n += count_barriers(default);
            }
            GpuStmt::Loop { body, .. } => n += count_barriers(body),
            _ => {}
        }
    }
    n
}

#[test]
fn shady_irreducible_multi_entry_loop() {
    // Classic irreducible 2-entry loop:
    //   entry: if (tid & 1) goto L2 else goto L1
    //   L1: acc += 1; if (acc < 5) goto L2 else goto Lexit
    //   L2: acc += 2; if (acc < 5) goto L1 else goto Lexit
    //   Lexit: *out = acc; return
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    let mut f = Function::new(vec![Type::Ptr], vec![], vec![Type::I32, Type::U32]);
    f.body = vec![
        Op::LocalSet {
            idx: 2,
            val: Expr::GpuBuiltin(GpuBuiltin::GlobalInvocationIdX),
        },
        Op::LocalSet {
            idx: 1,
            val: Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(0),
            },
        },
        Op::JmpIf {
            cond: Expr::binary(
                BinaryOp::And,
                Expr::LocalGet(2),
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
            val: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(1),
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(1),
                },
                Type::I32,
            ),
        },
        Op::JmpIf {
            cond: Expr::binary(
                BinaryOp::Lt,
                Expr::LocalGet(1),
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(5),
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
            val: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(1),
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(2),
                },
                Type::I32,
            ),
        },
        Op::JmpIf {
            cond: Expr::binary(
                BinaryOp::Lt,
                Expr::LocalGet(1),
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(5),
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
            val: Expr::LocalGet(1),
            offset: 0,
            align: 4,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(f);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "irred_kernel".into(),
        workgroup_size: [32, 1, 1],
    });

    njvm_ir::verify_module(&m).expect("ir verifies");
    let gpu = lower_module_to_gpu(&m, &LowerOptions::default()).expect("lower");
    verify_gpu_module(&gpu).expect("gpu module verifies");

    let k = &gpu.kernels[0];
    assert!(k.stats.had_irreducible_cfg, "must detect irreducible CFG");
    assert!(k.stats.state_count >= 4);
}

#[test]
fn shady_recursive_function_explicit_call_stack() {
    // func 0: fib(n: i32) -> i32 { if n <= 1 return n; return fib(n-1) + fib(n-2); }
    // func 1 (kernel): *out = fib(tid)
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

    njvm_ir::verify_module(&m).expect("ir verifies");
    let gpu = lower_module_to_gpu(&m, &LowerOptions::default()).expect("lower");
    verify_gpu_module(&gpu).expect("gpu module verifies");

    let k = &gpu.kernels[0];
    assert!(k.stats.had_recursion, "must detect recursion");
    assert!(k.stats.uses_call_stack, "must allocate explicit call stack");
    assert!(k.call_stack_slots >= 256);
    assert!(k.arg_reg_slots >= 1);
}

#[test]
fn shady_function_pointer_switch_dispatch() {
    // func 0: add1(x) = x + 1
    // func 1: mul2(x) = x * 2
    // func 2 (kernel): fp = (tid & 1) ? &mul2 : &add1; *out = fp(tid)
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

    let mut kernel = Function::new(vec![Type::Ptr], vec![], vec![Type::Ptr, Type::I32]);
    kernel.body = vec![
        Op::LocalSet {
            idx: 1,
            val: Expr::Select {
                cond: Box::new(Expr::binary(
                    BinaryOp::And,
                    Expr::GpuBuiltin(GpuBuiltin::GlobalInvocationIdX),
                    Expr::Const {
                        ty: Type::U32,
                        val: ConstVal::I32(1),
                    },
                    Type::U32,
                )),
                then_val: Box::new(Expr::FuncAddr(1)),
                else_val: Box::new(Expr::FuncAddr(0)),
            },
        },
        Op::LocalSet {
            idx: 2,
            val: Expr::CallCIndirect {
                sig_idx: 0,
                callee: Box::new(Expr::LocalGet(1)),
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
        name: "fnptr_kernel".into(),
        workgroup_size: [32, 1, 1],
    });

    njvm_ir::verify_module(&m).expect("ir verifies");
    let gpu = lower_module_to_gpu(&m, &LowerOptions::default()).expect("lower");
    verify_gpu_module(&gpu).expect("gpu module verifies");

    let k = &gpu.kernels[0];
    assert!(k.stats.had_indirect_calls, "must detect indirect call");
    assert_eq!(k.stats.fn_table_entries, 2, "both add1 and mul2 registered");
    assert!(k.stats.uses_call_stack);
}

#[test]
fn shady_divergent_workgroup_barrier_reconvergence() {
    // Barrier inside a divergent branch:
    //   if (lid < 16) { shared[lid] = lid; barrier(); }
    //   *out = shared[0];
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.gpu_shared_vars.push(GpuSharedVar {
        name: "buf".into(),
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
                    ptr: Expr::binary(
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
        name: "div_barrier_kernel".into(),
        workgroup_size: [32, 1, 1],
    });

    njvm_ir::verify_module(&m).expect("ir verifies");
    let gpu = lower_module_to_gpu(&m, &LowerOptions::default()).expect("lower");
    // verify_gpu_module strictly enforces that NO Barrier exists inside any divergent If/Switch/Loop!
    verify_gpu_module(&gpu).expect("all barriers must be uniform after reconvergence");

    let k = &gpu.kernels[0];
    assert!(
        k.stats.had_divergent_barriers,
        "must detect divergent barrier"
    );
    assert!(
        k.stats.uses_barrier_reconvergence,
        "must emit uniform reconvergence loop"
    );
    assert!(
        count_barriers(&k.body) >= 2,
        "init barrier + outer loop uniform barrier"
    );
    assert!(
        gpu.shared_vars.iter().any(|sv| sv.internal),
        "internal ring buffer allocated"
    );
}

#[test]
fn shady_rejects_unsupported_gpu_ops() {
    let cases: Vec<(&str, Op)> = vec![
        (
            "GotoIndirect",
            Op::GotoIndirect {
                target: Expr::Const {
                    ty: Type::Ptr,
                    val: ConstVal::I64(0),
                },
            },
        ),
        (
            "Setjmp",
            Op::Setjmp {
                buf: Expr::LocalGet(0),
                dest: 1,
            },
        ),
        (
            "Longjmp",
            Op::Longjmp {
                buf: Expr::LocalGet(0),
                val: Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(1),
                },
            },
        ),
        (
            "CallC",
            Op::CallC {
                func_idx: 0,
                sig_override: None,
                args: vec![],
                sret_dst: None,
                ret_local: None,
            },
        ),
        (
            "MemoryCopy",
            Op::MemoryCopy {
                dest: Expr::LocalGet(0),
                src: Expr::LocalGet(0),
                len: Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(4),
                },
            },
        ),
    ];

    for (label, bad_op) in cases {
        let mut m = Module::with_target_layout(TargetLayout::gpu64());
        let mut kernel = Function::new(vec![Type::Ptr], vec![], vec![Type::I32]);
        kernel.body = vec![bad_op, Op::Return { vals: vec![] }];
        m.functions.push(kernel);
        m.gpu_kernels.push(GpuKernel {
            func_idx: 0,
            name: format!("bad_{label}"),
            workgroup_size: [32, 1, 1],
        });
        let err = lower_module_to_gpu(&m, &LowerOptions::default())
            .expect_err(&format!("{label} must be rejected by njvm-gpu-lower"));
        assert!(
            err.message.contains("unsupported op in GPU kernel") && err.message.contains(label),
            "unexpected error for {label}: {err}"
        );
    }
}

#[test]
fn reducible_loop_emits_native_structured_control_flow() {
    // Reducible counted loop: sum = 0; for (i = 0; i < n; i++) sum += a[i]; *out = sum;
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    // params: 0=a_ptr, 1=out_ptr, 2=n (u32)
    // locals: 3=i (u32), 4=sum (f32), 5=dead_copy (u32)
    let mut f = Function::new(
        vec![Type::Ptr, Type::Ptr, Type::U32],
        vec![],
        vec![Type::U32, Type::F32, Type::U32],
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
        // Dead local copy that opt pass should eliminate.
        Op::LocalSet {
            idx: 5,
            val: Expr::LocalGet(2),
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
        name: "reducible_sum".into(),
        workgroup_size: [64, 1, 1],
    });

    njvm_ir::verify_module(&m).expect("ir verifies");
    let gpu = lower_module_to_gpu(&m, &LowerOptions::default()).expect("lower");
    verify_gpu_module(&gpu).expect("verify gpu");

    let k = &gpu.kernels[0];
    assert_eq!(
        k.stats.state_count, 0,
        "reducible kernel must not use state-machine switch"
    );
    assert!(!k.stats.had_irreducible_cfg);
    assert!(!k.stats.uses_barrier_reconvergence);
    // Must have a native Loop and zero Switch statements.
    fn has_switch(stmts: &[GpuStmt]) -> bool {
        stmts.iter().any(|s| match s {
            GpuStmt::Switch { .. } => true,
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => has_switch(then_body) || has_switch(else_body),
            GpuStmt::Loop { body, .. } => has_switch(body),
            _ => false,
        })
    }
    fn has_loop(stmts: &[GpuStmt]) -> bool {
        stmts.iter().any(|s| match s {
            GpuStmt::Loop { .. } => true,
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => has_loop(then_body) || has_loop(else_body),
            _ => false,
        })
    }
    assert!(!has_switch(&k.body), "reducible loop must not emit Switch");
    assert!(has_loop(&k.body), "reducible loop must emit native Loop");
    // Dead local 5 + parameter copy compaction should reduce local count well below original 6.
    assert!(
        k.locals.len() <= 3,
        "expected compacted locals <= 3, got {}",
        k.locals.len()
    );
}

#[test]
fn uniform_barrier_inside_reducible_loop_avoids_reconvergence_ring() {
    // Uniform loop with workgroup barrier (like tiled GEMM / reduction):
    // for (t = 0; t < tiles; t++) { shared[lid] = ...; barrier(); }
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.gpu_shared_vars.push(GpuSharedVar {
        name: "tile".into(),
        elem_ty: Type::U32,
        elem_count: 64,
        align: 4,
    });
    // params: 0=out_ptr, 1=tiles (u32)
    // locals: 2=t (u32), 3=lid (u32)
    let mut f = Function::new(
        vec![Type::Ptr, Type::U32],
        vec![],
        vec![Type::U32, Type::U32],
    );
    f.body = vec![
        Op::LocalSet {
            idx: 3,
            val: Expr::GpuBuiltin(GpuBuiltin::LocalInvocationIdX),
        },
        Op::LocalSet {
            idx: 2,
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
                Expr::LocalGet(2),
                Expr::LocalGet(1),
                Type::U32,
            ),
            target: 2,
        },
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::binary(
                BinaryOp::Add,
                Expr::GpuSharedAddr(0),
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
            ),
            val: Expr::LocalGet(2),
            offset: 0,
            align: 4,
        },
        Op::GpuBarrier {
            kind: GpuBarrierKind::Control,
            scope: GpuScope::Workgroup,
        },
        Op::LocalSet {
            idx: 2,
            val: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(2),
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
    m.functions.push(f);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "tiled_uniform_barrier".into(),
        workgroup_size: [64, 1, 1],
    });

    njvm_ir::verify_module(&m).expect("ir verifies");
    let gpu = lower_module_to_gpu(&m, &LowerOptions::default()).expect("lower");
    verify_gpu_module(&gpu).expect("verify gpu");

    let k = &gpu.kernels[0];
    assert_eq!(
        k.stats.state_count, 0,
        "uniform barrier loop should stay structured"
    );
    assert!(
        !k.stats.uses_barrier_reconvergence,
        "no 3-slot ring buffer needed"
    );
    assert_eq!(count_barriers(&k.body), 1);
    assert!(
        gpu.shared_vars.iter().all(|s| !s.internal),
        "no internal barrier ring var"
    );
}

fn build_saxpy_module(layout: TargetLayout) -> Module {
    let mut m = Module::with_target_layout(layout);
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

/// lower_module_to_gpu must accept GPU-kernel-bearing modules regardless of the *host*
/// target_layout's pointer width: Wasm32 hosts (ptr_bytes == 4, e.g. a fat object produced
/// for the njvm::wasm target with embedded GPU kernels) and Native64 hosts (ptr_bytes == 8)
/// must lower to the exact same backend-neutral GpuModule as the existing Gpu64 target,
/// since GPU device addresses are always represented as a 64-bit GpuScalarType::U64
/// regardless of the host word size -- this is a 100%-no-regression requirement versus the
/// existing Gpu64-only SPIR-V/Metal call sites.
#[test]
fn lower_module_to_gpu_supports_wasm32_and_native64_host_layouts() {
    let gpu64_module = build_saxpy_module(TargetLayout::gpu64());
    let wasm32_module = build_saxpy_module(TargetLayout::wasm32());
    let native64_module = build_saxpy_module(TargetLayout::linux_x86_64());

    njvm_ir::verify_module(&gpu64_module).expect("gpu64 module must verify");
    njvm_ir::verify_module(&wasm32_module).expect("wasm32 module must verify");
    njvm_ir::verify_module(&native64_module).expect("native64 module must verify");

    let gpu64 = lower_module_to_gpu(&gpu64_module, &LowerOptions::default())
        .expect("gpu64 host layout must lower");
    let wasm32 = lower_module_to_gpu(&wasm32_module, &LowerOptions::default())
        .expect("wasm32 host layout (ptr_bytes == 4) must lower with no regression");
    let native64 = lower_module_to_gpu(&native64_module, &LowerOptions::default())
        .expect("native64 host layout (ptr_bytes == 8) must lower with no regression");

    verify_gpu_module(&gpu64).expect("gpu64-lowered module must verify");
    verify_gpu_module(&wasm32).expect("wasm32-lowered module must verify");
    verify_gpu_module(&native64).expect("native64-lowered module must verify");

    // Device-side GPU addresses are always 64-bit regardless of host ptr_bytes, so the three
    // lowered GpuModule values must be structurally identical.
    assert_eq!(
        gpu64, wasm32,
        "wasm32 host layout must lower identically to gpu64"
    );
    assert_eq!(
        gpu64, native64,
        "native64 host layout must lower identically to gpu64"
    );
}

/// Heterogeneous Wasm32 modules (such as WCC --target wasm32 with embedded libc)
/// carry Wasm function-table ElementSegments listing host/libc functions that use
/// host-only ops like MemoryFill or CallC. lower_module_to_gpu must ignore host
/// element segments and only flatten functions actually reachable from the kernel.
#[test]
fn wasm32_host_element_segment_does_not_drag_host_funcs_into_gpu_kernel() {
    use njvm_ir::{ElementSegment, InitExpr, SegmentMode, TableType};

    let mut m = build_saxpy_module(TargetLayout::wasm32());
    // func 1: host-only function using Op::MemoryFill (unsupported on GPU)
    let mut host_fn = Function::new(vec![Type::Ptr], vec![], vec![]);
    host_fn.body = vec![
        Op::MemoryFill {
            dest: Expr::LocalGet(0),
            val: Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(0),
            },
            len: Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(64),
            },
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(host_fn);
    m.tables.push(TableType { min: 2, max: None });
    m.elements.push(ElementSegment {
        mode: SegmentMode::Active {
            index: 0,
            offset: InitExpr::i32(0),
        },
        funcs: vec![0, 1],
    });

    njvm_ir::verify_module(&m).expect("heterogeneous wasm32 module must verify");
    let gpu = lower_module_to_gpu(&m, &LowerOptions::default())
        .expect("host element segment must not drag host MemoryFill into GPU kernel");
    verify_gpu_module(&gpu).expect("lowered gpu module must verify");
    assert_eq!(gpu.kernels.len(), 1);
}
