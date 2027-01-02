//! End-to-end WGSL generation + naga (wgsl-in, spv-out) static validation tests
//! for the njvm::wgsl backend.
//!
//! Every generated kernel is required to:
//! 1. Parse as valid WGSL via naga::front::wgsl::parse_str.
//! 2. Fully validate via naga::valid::Validator.
//! 3. Convert to SPIR-V via naga::back::spv::write_vec and pass spirv-val
//!    (--target-env vulkan1.2) when spirv-val is available on PATH or at
//!    /usr/sbin/spirv-val.
//!
//! A subset of these kernels are additionally executed for real on the
//! Vulkan/Mesa lavapipe software rasterizer (njvm-gpu-rt-independent minimal
//! descriptor-set compute dispatcher in tests/support/lvp_dispatch.rs) and
//! their numeric results are compared byte-for-byte against the expected
//! host-computed values.

use std::io::Write;
use std::process::{Command, Stdio};

/// Real numeric execution of a subset of these kernels on a Vulkan device (the Mesa
/// lavapipe software rasterizer in this environment), via a minimal descriptor-set
/// compute dispatcher -- see tests/support/wgsl_lvp_e2e_part.rs and
/// tests/support/lvp_dispatch.rs. Kept as a submodule (rather than a second `tests/*.rs`
/// integration-test binary) so that `cargo test -p njvm --test wgsl_val` alone exercises
/// both the naga static validation and the real lavapipe execution, as required by this
/// task's acceptance criteria.
#[path = "support/wgsl_lvp_e2e_part.rs"]
mod wgsl_lvp_e2e_part;

use njvm::wgsl::compile_module_to_wgsl;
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
            if cfg!(windows) {
                let candidate_exe = dir.join(format!("{name}.exe"));
                if candidate_exe.is_file() {
                    return Some(candidate_exe.to_string_lossy().into_owned());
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

/// Parse + fully validate WGSL source via naga, then lower it to SPIR-V via
/// naga::back::spv and (if available) validate that SPIR-V with spirv-val.
/// Panics with the WGSL source and the naga/spirv-val diagnostic on failure.
fn validate_wgsl(name: &str, wgsl_src: &str) -> Vec<u8> {
    let module = naga::front::wgsl::parse_str(wgsl_src).unwrap_or_else(|e| {
        panic!(
            "{name}: naga failed to parse generated WGSL: {}\n--- WGSL ---\n{wgsl_src}",
            e.emit_to_string(wgsl_src)
        )
    });
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "{name}: naga validation failed: {}\n--- WGSL ---\n{wgsl_src}",
            e.emit_to_string(wgsl_src)
        )
    });

    // SPIR-V 1.3 / Vulkan 1.1: this backend never uses PhysicalStorageBuffer64 (no BDA; it
    // uses ordinary descriptor-set storage buffers), so it does not need SPIR-V 1.5 /
    // Vulkan 1.2. Staying at 1.3 avoids naga emitting the VulkanMemoryModel capability,
    // whose relaxed-atomics-on-storage-class validation rule WGSL's ordering-free atomics
    // would otherwise trip (WGSL atomics have no explicit memory order to map to a
    // non-relaxed Vulkan-memory-model semantics value).
    let options = naga::back::spv::Options {
        lang_version: (1, 3),
        ..naga::back::spv::Options::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, None).unwrap_or_else(|e| {
        panic!("{name}: naga WGSL->SPIR-V lowering failed: {e}\n--- WGSL ---\n{wgsl_src}")
    });
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in &words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }

    let Some(spirv_val) = find_tool("spirv-val") else {
        eprintln!("skipping spirv-val for {name}: spirv-val not found in PATH or /usr/sbin");
        return bytes;
    };
    let mut child = Command::new(&spirv_val)
        .args(["--target-env", "spv1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {spirv_val}: {e}"));
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(&bytes)
        .expect("write spv to spirv-val stdin");
    let out = child.wait_with_output().expect("wait spirv-val");
    if !out.status.success() {
        panic!(
            "spirv-val failed for {name} (via naga wgsl->spv):\nSTDERR:\n{}\n--- WGSL ---\n{wgsl_src}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    bytes
}

fn compile_and_validate(name: &str, m: &Module) -> Vec<u8> {
    njvm_ir::verify_module(m).unwrap();
    let wgsl = compile_module_to_wgsl(m, Some(name))
        .unwrap_or_else(|e| panic!("{name}: njvm::wgsl compilation failed: {e}"));
    validate_wgsl(name, &wgsl)
}

#[test]
fn wgsl_val_vector_add_saxpy() {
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
    compile_and_validate("saxpy", &m);
}

#[test]
fn wgsl_val_shared_memory_barrier_and_atomics() {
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
    compile_and_validate("reduce", &m);
}

#[test]
fn wgsl_val_recursive_fib_no_recursive_call() {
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
    compile_and_validate("fib_kernel", &m);
}
#[test]
fn wgsl_val_fnptr_and_irreducible_loop() {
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
    compile_and_validate("fnptr_irred", &m);
}

#[test]
fn wgsl_val_divergent_barrier() {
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
    compile_and_validate("div_barrier", &m);
}

#[test]
fn wgsl_val_reducible_loop_structured() {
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
    compile_and_validate("reducible_dot", &m);
}
#[test]
fn wgsl_val_mixed_width_global_and_shared_access() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.gpu_shared_vars.push(GpuSharedVar {
        name: "sbytes".into(),
        elem_ty: Type::U32,
        elem_count: 8,
        align: 4,
    });
    let mut kernel = Function::new(
        vec![Type::Ptr],
        vec![],
        vec![Type::I8, Type::U16, Type::I32],
    );
    kernel.body = vec![
        // 8-bit signed global load/store at byte offset 1 (unaligned within a word).
        Op::LocalSet {
            idx: 1,
            val: Expr::Load {
                ty: MemType::I8,
                ptr: Box::new(Expr::LocalGet(0)),
                offset: 1,
                align: 1,
            },
        },
        Op::Store {
            ty: MemType::I8,
            ptr: Expr::LocalGet(0),
            val: Expr::LocalGet(1),
            offset: 9,
            align: 1,
        },
        // 16-bit global load/store at byte offset 2.
        Op::LocalSet {
            idx: 2,
            val: Expr::Load {
                ty: MemType::U16,
                ptr: Box::new(Expr::LocalGet(0)),
                offset: 2,
                align: 2,
            },
        },
        Op::Store {
            ty: MemType::U16,
            ptr: Expr::LocalGet(0),
            val: Expr::LocalGet(2),
            offset: 18,
            align: 2,
        },
        // 32-bit shared load/store.
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::GpuSharedAddr(0),
            val: Expr::Convert {
                from: Type::I8,
                to: Type::I32,
                val: Box::new(Expr::LocalGet(1)),
            },
            offset: 4,
            align: 4,
        },
        Op::GpuBarrier {
            kind: GpuBarrierKind::Memory,
            scope: GpuScope::Workgroup,
        },
        Op::LocalSet {
            idx: 3,
            val: Expr::Load {
                ty: MemType::I32,
                ptr: Box::new(Expr::GpuSharedAddr(0)),
                offset: 4,
                align: 4,
            },
        },
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::LocalGet(0),
            val: Expr::LocalGet(3),
            offset: 32,
            align: 4,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "mixed_width".into(),
        workgroup_size: [32, 1, 1],
    });
    compile_and_validate("mixed_width", &m);
}

#[test]
fn wgsl_val_params_over_128_bytes() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    // 1 Ptr (8B) + 34 U32 (136B) = 144 bytes > 128 bytes total params.
    let mut params = vec![Type::Ptr];
    params.extend(std::iter::repeat_n(Type::U32, 34));
    let mut kernel = Function::new(params, vec![], vec![Type::U32]);
    let mut sum: Option<Expr> = None;
    for i in 0..34u32 {
        let term = Expr::LocalGet(1 + i);
        sum = Some(match sum {
            None => term,
            Some(acc) => Expr::binary(BinaryOp::Add, acc, term, Type::U32),
        });
    }
    kernel.body = vec![
        Op::LocalSet {
            idx: 35,
            val: sum.unwrap(),
        },
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::LocalGet(0),
            val: Expr::LocalGet(35),
            offset: 0,
            align: 4,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "many_params".into(),
        workgroup_size: [1, 1, 1],
    });
    compile_and_validate("many_params", &m);
}

#[test]
fn wgsl_f64_is_explicit_error_not_illegal_wgsl() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    let mut kernel = Function::new(vec![Type::Ptr], vec![], vec![Type::F64]);
    kernel.body = vec![
        Op::LocalSet {
            idx: 1,
            val: Expr::Load {
                ty: MemType::F64,
                ptr: Box::new(Expr::LocalGet(0)),
                offset: 0,
                align: 8,
            },
        },
        Op::Store {
            ty: MemType::F64,
            ptr: Expr::LocalGet(0),
            val: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(1),
                Expr::Const {
                    ty: Type::F64,
                    val: ConstVal::f64(1.0),
                },
                Type::F64,
            ),
            offset: 0,
            align: 8,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "uses_f64".into(),
        workgroup_size: [1, 1, 1],
    });
    njvm_ir::verify_module(&m).unwrap();
    let err = compile_module_to_wgsl(&m, Some("uses_f64")).unwrap_err();
    assert!(
        err.contains("f64"),
        "expected an explicit f64-unsupported WgslError, got: {err}"
    );
}

#[test]
fn wgsl_64bit_atomic_is_explicit_error_not_illegal_wgsl() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    let mut kernel = Function::new(vec![Type::Ptr], vec![], vec![Type::I64]);
    kernel.body = vec![
        Op::Atomic {
            op: AtomicOp::Add,
            width: 8,
            offset: 0,
            ptr: Some(Expr::LocalGet(0)),
            val: Some(Expr::Const {
                ty: Type::I64,
                val: ConstVal::I64(1),
            }),
            replacement: None,
            dest: Some(1),
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "atomic64".into(),
        workgroup_size: [1, 1, 1],
    });
    njvm_ir::verify_module(&m).unwrap();
    let err = compile_module_to_wgsl(&m, Some("atomic64")).unwrap_err();
    assert!(
        err.contains("64-bit") || err.contains("atomic"),
        "expected an explicit 64-bit-atomic-unsupported WgslError, got: {err}"
    );
}

#[test]
fn wgsl_volatile_global_and_shared_without_rmw_validate() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.gpu_shared_vars.push(GpuSharedVar {
        name: "scratch".into(),
        elem_ty: Type::I32,
        elem_count: 16,
        align: 4,
    });
    // Params: (ptr: Ptr); locals: (v: I32, s: I32)
    let mut kernel = Function::new(vec![Type::Ptr], vec![], vec![Type::I32, Type::I32]);
    let ptr_plus_4 = Expr::Binary {
        op: BinaryOp::Add,
        ty: Type::Ptr,
        lhs: Box::new(Expr::LocalGet(0)),
        rhs: Box::new(Expr::Const {
            ty: Type::Ptr,
            val: ConstVal::I64(4),
        }),
    };
    kernel.body = vec![
        Op::VolatileLoad {
            ty: MemType::I32,
            ptr: Expr::LocalGet(0),
            dst: 1,
        },
        Op::VolatileStore {
            ty: MemType::I32,
            ptr: Expr::GpuSharedAddr(0),
            val: Expr::LocalGet(1),
        },
        Op::VolatileLoad {
            ty: MemType::I32,
            ptr: Expr::GpuSharedAddr(0),
            dst: 2,
        },
        Op::VolatileStore {
            ty: MemType::I32,
            ptr: ptr_plus_4,
            val: Expr::LocalGet(2),
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "vol_only".into(),
        workgroup_size: [1, 1, 1],
    });
    njvm_ir::verify_module(&m).unwrap();
    let wgsl = compile_module_to_wgsl(&m, Some("vol_only")).unwrap();
    assert!(wgsl.contains("atomic<u32>"));
    validate_wgsl("vol_only", &wgsl);
}

#[test]
fn wgsl_i64_arithmetic_shr_preserves_sign_on_lavapipe() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    // Params: (out_ptr: Ptr); writes (-16i64 >> 2) == -4i64 to out_ptr[0]
    let mut kernel = Function::new(vec![Type::Ptr], vec![], vec![]);
    let neg16 = Expr::Const {
        ty: Type::I64,
        val: ConstVal::I64(-16),
    };
    let shift2 = Expr::Const {
        ty: Type::I64,
        val: ConstVal::I64(2),
    };
    let shifted = Expr::Binary {
        op: BinaryOp::Shr,
        ty: Type::I64,
        lhs: Box::new(neg16),
        rhs: Box::new(shift2),
    };
    kernel.body = vec![
        Op::Store {
            ty: MemType::I64,
            ptr: Expr::LocalGet(0),
            offset: 0,
            align: 8,
            val: shifted,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "i64_ashr".into(),
        workgroup_size: [1, 1, 1],
    });
    njvm_ir::verify_module(&m).unwrap();
    let wgsl = compile_module_to_wgsl(&m, Some("i64_ashr")).unwrap();
    assert!(
        wgsl.contains("_ashr64("),
        "expected _ashr64 call in WGSL:\n{wgsl}"
    );
    let spv = validate_wgsl("i64_ashr", &wgsl);

    if !wgsl_lvp_e2e_part::lvp_dispatch::vulkan_available() {
        if std::env::var("NJVM_REQUIRE_GPU_RT").as_deref() == Ok("1") {
            panic!("NJVM_REQUIRE_GPU_RT=1 but Vulkan is unavailable");
        }
        return;
    }
    let mut heap = vec![0u8; 64];
    let mut params = vec![0u8; 8];
    params[0..4].copy_from_slice(&0u32.to_le_bytes());
    wgsl_lvp_e2e_part::lvp_dispatch::dispatch_compute(
        &spv,
        "i64_ashr",
        &mut heap,
        &params,
        (1, 1, 1),
    )
    .expect("lavapipe dispatch i64_ashr failed");
    let got = i64::from_le_bytes(heap[0..8].try_into().unwrap());
    assert_eq!(got, -4i64, "arithmetic right shift -16i64 >> 2 must be -4");
}

#[test]
fn wgsl_cli_target_wgsl_smoke() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    let mut kernel = Function::new(vec![Type::Ptr], vec![], vec![]);
    kernel.body = vec![
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::LocalGet(0),
            offset: 0,
            align: 4,
            val: Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(42),
            },
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "cli_smoke".into(),
        workgroup_size: [1, 1, 1],
    });
    let nir = njvm_io::write_module(&m);
    let dir = std::env::temp_dir().join(format!("njvm_wgsl_cli_smoke_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let nir_path = dir.join("smoke.nir");
    let wgsl_path = dir.join("smoke.wgsl");
    std::fs::write(&nir_path, &nir).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_njvm"))
        .args([
            "--target",
            "wgsl",
            "-o",
            wgsl_path.to_str().unwrap(),
            nir_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute njvm --target wgsl");
    assert!(
        out.status.success(),
        "njvm --target wgsl failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let wgsl = std::fs::read_to_string(&wgsl_path).unwrap();
    validate_wgsl("cli_smoke", &wgsl);
    let _ = std::fs::remove_dir_all(&dir);
}
