//! End-to-end SPIR-V 1.5 generation + `spirv-val --target-env vulkan1.2` validation tests.

use std::io::Write;
use std::process::{Command, Stdio};

use njvm::spirv::compile_module_to_spirv;
use njvm_ir::{
    AbiType, AtomicOp, BinaryOp, CallCSig, ConstVal, Expr, Function, GpuBarrierKind, GpuBuiltin,
    GpuKernel, GpuScope, GpuSharedVar, MemType, Module, Op, TargetLayout, Type,
};

fn find_tool(name: &str) -> Option<String> {
    if let Ok(path) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().into_owned());
            }
            #[cfg(windows)]
            {
                let exe = dir.join(format!("{name}.exe"));
                if exe.is_file() {
                    return Some(exe.to_string_lossy().into_owned());
                }
            }
        }
    }
    let fallback = format!("/usr/sbin/{name}");
    if std::path::Path::new(&fallback).is_file() {
        return Some(fallback);
    }
    None
}

fn validate_spirv(name: &str, spv: &[u8]) {
    assert!(
        spv.len() >= 20 && spv.len().is_multiple_of(4),
        "{name}: invalid spv size"
    );
    let Some(spirv_val) = find_tool("spirv-val") else {
        eprintln!("skipping spirv-val for {name}: spirv-val not found in PATH or /usr/sbin");
        return;
    };
    let mut child = Command::new(&spirv_val)
        .args(["--target-env", "vulkan1.2", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {spirv_val}: {e}"));
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(spv)
        .expect("write spv to spirv-val stdin");
    let out = child.wait_with_output().expect("wait spirv-val");
    if !out.status.success() {
        let dis_text = if let Some(spirv_dis) = find_tool("spirv-dis") {
            let dis = Command::new(&spirv_dis)
                .arg("-")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .ok();
            if let Some(mut d) = dis {
                let _ = d.stdin.as_mut().unwrap().write_all(spv);
                d.wait_with_output()
                    .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                    .unwrap_or_default()
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        panic!(
            "spirv-val failed for {name}:
STDERR:
{}
DISASM:
{}",
            String::from_utf8_lossy(&out.stderr),
            dis_text
        );
    }
}

#[test]
fn spirv_val_saxpy_psb64() {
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
    let spv = compile_module_to_spirv(&m, Some("saxpy")).unwrap();
    validate_spirv("saxpy", &spv);
}

#[test]
fn spirv_val_shared_memory_barrier_and_atomics() {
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
    let spv = compile_module_to_spirv(&m, Some("reduce")).unwrap();
    validate_spirv("reduce", &spv);
}

#[test]
fn spirv_val_recursive_fib_no_recursive_call() {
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
    let spv = compile_module_to_spirv(&m, Some("fib_kernel")).unwrap();
    validate_spirv("fib_kernel", &spv);
}

#[test]
fn spirv_val_fnptr_and_irreducible_loop() {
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
                val: ConstVal::I32(0),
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
    let spv = compile_module_to_spirv(&m, Some("fnptr_irred")).unwrap();
    validate_spirv("fnptr_irred", &spv);
}

#[test]
fn spirv_val_divergent_barrier() {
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
    let spv = compile_module_to_spirv(&m, Some("div_barrier")).unwrap();
    validate_spirv("div_barrier", &spv);
}

#[test]
fn spirv_val_reducible_loop_structured() {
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
    let spv = compile_module_to_spirv(&m, Some("reducible_dot")).unwrap();
    validate_spirv("reducible_dot", &spv);
}
