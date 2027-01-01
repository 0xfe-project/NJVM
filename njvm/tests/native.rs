use codegen_core::{CompiledObject, RelocKind, RelocTarget, TargetSpec};
use njvm_ir::*;
use std::{
    io::Write,
    process::{Command, Stdio},
};
use tracked_alloc::{vec, Vec};
use Expr::LocalGet as get;
use Type::*;
const X: TargetSpec = TargetSpec::linux_x86_64_native();
const A: TargetSpec = TargetSpec::linux_arm64_native();
fn num(x: i32) -> Expr {
    Expr::Const {
        ty: I32,
        val: ConstVal::I32(x),
    }
}
fn label(id: u32) -> Op {
    Op::Label { id, params: vec![] }
}
fn ret(x: Expr) -> Op {
    Op::Return { vals: vec![x] }
}
fn add(m: &mut Module, name: &str, params: Vec<Type>, locals: Vec<Type>, body: Vec<Op>) {
    m.exports.push(Export {
        name: name.into(),
        index: m.functions.len() as u32,
        kind: ExportKind::Function,
    });
    m.functions.push(Function {
        params,
        locals,
        results: vec![I32],
        body,
    });
}
fn fixture(t: TargetSpec) -> Module {
    let mut m = Module::with_target_layout(if t == X {
        TargetLayout::linux_x86_64()
    } else {
        TargetLayout::linux_arm64()
    });
    let shape = SimdLaneShape::I32x4;
    let splat = |x: Expr| Expr::SimdSplat {
        shape,
        val: x.boxed(),
    };
    let simd = |op, l: Expr, r: Expr| Expr::SimdBinary {
        op,
        lhs: l.boxed(),
        rhs: r.boxed(),
    };
    let bin = |op, l, r| Expr::binary(op, l, r, I32);
    add(
        &mut m,
        "dispatch",
        vec![I32],
        vec![I32, V128],
        vec![
            Op::Jmp { target: 42 },
            label(7),
            Op::LocalSet {
                idx: 2,
                val: simd(SimdBinaryOp::Add(shape), get(2), splat(num(2))),
            },
            Op::LocalSet {
                idx: 1,
                val: bin(BinaryOp::Add, get(1), num(1)),
            },
            label(42),
            Op::JmpIf {
                cond: bin(BinaryOp::Lt, get(1), num(5)),
                target: 7,
            },
            Op::BrTable {
                index: get(0),
                targets: vec![80, 90, 80],
                default: 100,
            },
            label(80),
            ret(Expr::SimdExtractLane {
                shape,
                signed: false,
                lane: 3,
                vec: simd(SimdBinaryOp::Mul(shape), get(2), splat(num(3))).boxed(),
            }),
            label(90),
            ret(get(1)),
            label(100),
            ret(num(-1)),
        ],
    );
    add(
        &mut m,
        "indirect",
        vec![],
        vec![],
        vec![
            Op::GotoIndirect {
                target: Expr::LabelAddr(43),
            },
            Op::Unreachable,
            label(43),
            ret(num(17)),
        ],
    );
    add(
        &mut m,
        "resume",
        vec![Ptr],
        vec![I32],
        vec![
            Op::Setjmp {
                buf: get(0),
                dest: 1,
            },
            Op::JmpIf {
                cond: get(1),
                target: 64,
            },
            Op::Longjmp {
                buf: get(0),
                val: num(23),
            },
            label(64),
            ret(get(1)),
        ],
    );
    m.extern_globals.push(ExternGlobal {
        name: "counter".into(),
        ty: I32,
        mutable: true,
        size: 4,
        align: 4,
    });
    let pair = AbiType::Struct(AbiStructId(0));
    m.abi_structs.push(AbiStructLayout {
        size: 16,
        align: 8,
        fields: vec![
            AbiField {
                offset: 0,
                ty: AbiType::I64,
            },
            AbiField {
                offset: 8,
                ty: AbiType::I64,
            },
        ],
    });
    m.call_c_sigs = vec![
        CallCSig {
            params: vec![pair],
            ret: pair,
            fixed_args: None,
        },
        CallCSig {
            params: vec![AbiType::I32],
            ret: AbiType::I32,
            fixed_args: Some(1),
        },
        CallCSig {
            params: vec![AbiType::I32, AbiType::F32],
            ret: AbiType::I32,
            fixed_args: Some(1),
        },
    ];
    m.extern_funcs = vec![
        ExternFunc {
            name: "twice".into(),
            sig: 0,
            noreturn: false,
        },
        ExternFunc {
            name: "sum".into(),
            sig: 1,
            noreturn: false,
        },
    ];
    add(
        &mut m,
        "mixed",
        vec![Ptr, Ptr, I32],
        vec![I32],
        vec![
            Op::CallC {
                func_idx: 0,
                sig_override: None,
                args: vec![get(0)],
                sret_dst: Some(get(1)),
                ret_local: None,
            },
            Op::Store {
                ty: MemType::I32,
                ptr: Expr::ExternGlobalAddr(0),
                val: Expr::CallC {
                    func_idx: 1,
                    sig_override: Some(2),
                    args: vec![
                        Expr::Call {
                            func_idx: 0,
                            args: vec![get(2)],
                        },
                        Expr::Const {
                            ty: F32,
                            val: ConstVal::f32(4.),
                        },
                    ],
                },
                offset: 0,
                align: 4,
            },
            ret(Expr::Load {
                ty: MemType::I32,
                ptr: Expr::ExternGlobalAddr(0).boxed(),
                offset: 0,
                align: 4,
            }),
        ],
    );
    let triple = AbiType::Struct(AbiStructId(1));
    m.abi_structs.push(AbiStructLayout {
        size: 24,
        align: 8,
        fields: [0, 8, 16]
            .into_iter()
            .map(|offset| AbiField {
                offset,
                ty: AbiType::I64,
            })
            .collect(),
    });
    m.call_c_sigs.push(CallCSig {
        params: vec![triple],
        ret: triple,
        fixed_args: None,
    });
    add(
        &mut m,
        "aggregate",
        vec![Ptr, Ptr, Ptr],
        vec![],
        vec![
            Op::CallCIndirect {
                sig_idx: 3,
                callee: get(2),
                args: vec![get(0)],
                sret_dst: Some(get(1)),
                ret_local: None,
            },
            Op::SimdStoreLane {
                width_bits: 32,
                lane: 2,
                ptr: get(0),
                offset: 8,
                align: 4,
                vec: Expr::SimdLoadLane {
                    width_bits: 32,
                    lane: 2,
                    ptr: get(1).boxed(),
                    offset: 16,
                    align: 4,
                    vec: splat(num(0)).boxed(),
                },
            },
            ret(num(0)),
        ],
    );
    m
}
#[test]
fn native_relocations() {
    for t in [X, A] {
        let obj = njvm::compile(t, &fixture(t)).unwrap();
        assert_eq!(obj.symbols.len(), 5);
        let text = &obj.sections[0].bytes;
        assert!(obj
            .symbols
            .iter()
            .all(|s| s.size > 0 && s.offset + s.size <= text.len() as u64));
        assert_eq!(obj.relocations.len(), if t == X { 7 } else { 9 });
        for r in &obj.relocations {
            assert!(r.offset + 4 <= text.len() as u64);
            assert_eq!(r.addend, if t == X { -4 } else { 0 });
            match r.target {
                RelocTarget::SectionOffset { .. } => panic!(),
                RelocTarget::LocalSymbol(i) => {
                    assert_eq!(obj.symbols[i.0 as usize].name, "dispatch")
                }
                RelocTarget::ExternSymbol(i) => {
                    let name = obj.extern_symbols[i.0 as usize].name.as_str();
                    match name {
                        "counter" => assert!(matches!(
                            r.kind,
                            RelocKind::X64GotPcRel32
                                | RelocKind::Arm64GotAdrpPage21
                                | RelocKind::Arm64GotLdPageOff12
                        )),
                        "twice" | "sum" | "setjmp" | "longjmp" => assert!(matches!(
                            r.kind,
                            RelocKind::X64CallRel32 | RelocKind::Arm64Call26
                        )),
                        _ => panic!("unexpected external: {name}"),
                    }
                }
            }
        }
    }
}
#[test]
fn rejects_invalid_edges_and_target() {
    let mut m = fixture(X);
    assert!(njvm::compile(A, &m).is_err());
    m.functions[0].body[0] = Op::Jmp { target: 999 };
    assert!(njvm::compile(X, &m).is_err());
}
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn run_linux_abi() {
    run_linux_object(
        &njvm::compile(X, &fixture(X)).unwrap(),
        "tests/native.c",
        "abi",
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn run_linux_object(obj: &CompiledObject, source: &str, name: &str) {
    let mut asm = String::from(".text\n");
    for external in &obj.extern_symbols {
        asm += &format!(".globl {}\n", external.name);
    }
    for s in &obj.symbols {
        asm += &format!(".globl {0}\n.set {0}, .text+{1}\n", s.name, s.offset)
    }
    let mut i = 0;
    for r in &obj.relocations {
        for byte in &obj.sections[0].bytes[i..r.offset as usize] {
            asm += &format!(".byte {byte}\n")
        }
        let name = match r.target {
            RelocTarget::SectionOffset { .. } => panic!(),
            RelocTarget::ExternSymbol(id) => &obj.extern_symbols[id.0 as usize].name,
            RelocTarget::LocalSymbol(id) => &obj.symbols[id.0 as usize].name,
        };
        let kind = match r.kind {
            RelocKind::X64CallRel32 => "R_X86_64_PLT32",
            RelocKind::X64GotPcRel32 => "R_X86_64_GOTPCREL",
            _ => panic!(),
        };
        asm += &format!(".reloc ., {kind}, {name}{}\n.long 0\n", r.addend);
        i = r.offset as usize + 4;
    }
    for byte in &obj.sections[0].bytes[i..] {
        asm += &format!(".byte {byte}\n")
    }
    asm += ".section .note.GNU-stack,\"\",@progbits\n";
    let dir = std::env::temp_dir().join(format!("njvm-test-{}-{name}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("text.s"), asm).unwrap();
    let exe = dir.join("check");
    let built = Command::new("cc")
        .arg(dir.join("text.s"))
        .args([source, "-o"])
        .arg(&exe)
        .status()
        .unwrap();
    assert!(built.success());
    let status = Command::new(&exe).status().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(status.success(), "{status}");
}
#[test]
#[ignore = "requires python3 with unicorn"]
fn execute_cross_arch() {
    for t in [X, A] {
        let obj: CompiledObject = njvm::compile(t, &fixture(t)).unwrap();
        let mut cmd = Command::new("python3")
            .args([
                "tests/execute.py",
                if t == X { "x86" } else { "arm" },
                &obj.symbols[1].offset.to_string(),
            ])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        cmd.stdin
            .take()
            .unwrap()
            .write_all(&obj.sections[0].bytes)
            .unwrap();
        assert!(cmd.wait().unwrap().success());
    }
}

#[test]
fn native_optimization_folds_literal_branches_on_both_targets() {
    use njvm::OptimizationLevel::{O0, O1, O2, O3};
    for (target, layout) in [
        (X, TargetLayout::linux_x86_64()),
        (A, TargetLayout::linux_arm64()),
    ] {
        let mut module = Module::with_target_layout(layout);
        for (name, cond, params) in [
            ("taken", num(-1), vec![]),
            ("untaken", num(0), vec![]),
            ("dynamic", get(0), vec![I32]),
        ] {
            add(
                &mut module,
                name,
                params,
                vec![],
                vec![
                    Op::JmpIf { cond, target: 1 },
                    ret(num(73)),
                    label(1),
                    ret(num(42)),
                ],
            );
        }
        let baseline = njvm::compile_with_optimization(target, &module, O0).unwrap();
        assert_eq!(
            njvm::compile(target, &module).unwrap().sections[0].bytes,
            baseline.sections[0].bytes
        );
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if target == X {
            run_linux_object(&baseline, "tests/native_branches.c", "branches");
        }
        for level in [O1, O2, O3] {
            let object = njvm::compile_with_optimization(target, &module, level).unwrap();
            assert!(object.symbols[0].size < baseline.symbols[0].size);
            assert!(object.symbols[1].size < baseline.symbols[1].size);
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if target == X {
                run_linux_object(&object, "tests/native_branches.c", "branches");
            }
            // `dynamic` must remain unfolded (both branches preserved), though O1/O2/O3
            // may pick different registers via regalloc2 Fastalloc/Ion.
            let function = &object.symbols[2];
            let original = &baseline.symbols[2];
            assert!(function.size >= original.size.saturating_sub(8));
            assert!(function.size > object.symbols[0].size);
            assert!(function.size > object.symbols[1].size);
        }
    }
}

#[test]
fn native_cfg_preserves_direct_edges_into_a_two_entry_cycle() {
    let mut m = Module::with_target_layout(TargetLayout::linux_x86_64());
    add(
        &mut m,
        "cycle",
        vec![I32],
        vec![],
        vec![
            Op::JmpIf {
                cond: get(0),
                target: 77,
            },
            label(5),
            Op::Jmp { target: 77 },
            label(77),
            Op::JmpIf {
                cond: get(0),
                target: 5,
            },
            ret(num(0)),
        ],
    );
    assert!(njvm::compile(X, &m).is_ok());
    m.target_layout = TargetLayout::wasm32();
    assert!(matches!(
        verify_module(&m).unwrap_err().kind,
        VerifyErrorKind::Irreducible { .. }
    ));
    m.target_layout = TargetLayout::linux_x86_64();
    m.functions[0].body.push(Op::GotoIndirect {
        target: Expr::LabelAddr(77),
    });
    let native = lower_module(&m).unwrap();
    assert!(native.functions[0]
        .body
        .windows(2)
        .any(|ops| matches!(ops, [Op::Jmp { target: 77 }, Op::Label { id: 77, .. }])));
    assert!(njvm::compile(X, &m).is_ok());
}

#[test]
fn regalloc_native_calls() {
    use njvm::OptimizationLevel::{O0, O1, O2, O3};
    for target in [X, A] {
        let module = fixture(target);
        for level in [O0, O1, O2, O3] {
            let object = njvm::compile_with_optimization(target, &module, level).unwrap();
            assert!(!object.sections[0].bytes.is_empty());
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if target == X {
                run_linux_object(&object, "tests/native.c", "registers");
            }
        }
    }
}

#[test]
fn c_abi_int_fp_v128_stack_align_and_callee_saved() {
    use njvm::OptimizationLevel::{O0, O2};
    for target in [X, A] {
        let mut m = Module::with_target_layout(if target == X {
            TargetLayout::linux_x86_64()
        } else {
            TargetLayout::linux_arm64()
        });
        let helper_sig = m.call_c_sigs.len() as u32;
        m.call_c_sigs.push(CallCSig {
            params: vec![AbiType::I32],
            ret: AbiType::I32,
            fixed_args: None,
        });
        m.extern_funcs.push(ExternFunc {
            name: "c_check_align_helper".into(),
            sig: helper_sig,
            noreturn: false,
        });
        let mutate_sig = m.call_c_sigs.len() as u32;
        m.call_c_sigs.push(CallCSig {
            params: vec![AbiType::Ptr],
            ret: AbiType::Void,
            fixed_args: None,
        });
        m.extern_funcs.push(ExternFunc {
            name: "c_mutate_i32".into(),
            sig: mutate_sig,
            noreturn: false,
        });
        m.extern_globals.push(ExternGlobal {
            name: "__wcc_frame_16".into(),
            ty: Ptr,
            mutable: true,
            size: 16,
            align: 16,
        });

        // 1. check_int_stack_args(8 x I64) -> I64
        m.exports.push(Export {
            name: "check_int_stack_args".into(),
            index: 0,
            kind: ExportKind::Function,
        });
        let mut sum_i = get(0);
        for idx in 1..8u32 {
            sum_i = Expr::binary(BinaryOp::Add, sum_i, get(idx), I64);
        }
        m.functions.push(Function {
            params: vec![I64; 8],
            locals: vec![],
            results: vec![I64],
            body: vec![ret(sum_i)],
        });

        // 2. check_fp_args(F32, F64, F32, F64, F32, F64, F32, F64, F64) -> F64
        m.exports.push(Export {
            name: "check_fp_args".into(),
            index: 1,
            kind: ExportKind::Function,
        });
        let to_f64 = |idx: u32, is_f32: bool| {
            if is_f32 {
                Expr::Convert {
                    from: F32,
                    to: F64,
                    val: get(idx).boxed(),
                }
            } else {
                get(idx)
            }
        };
        let mut sum_f = to_f64(0, true);
        for (idx, is_f32) in [
            (1, false),
            (2, true),
            (3, false),
            (4, true),
            (5, false),
            (6, true),
            (7, false),
            (8, false),
        ] {
            sum_f = Expr::binary(BinaryOp::Add, sum_f, to_f64(idx, is_f32), F64);
        }
        m.functions.push(Function {
            params: vec![F32, F64, F32, F64, F32, F64, F32, F64, F64],
            locals: vec![],
            results: vec![F64],
            body: vec![ret(sum_f)],
        });

        // 3. check_v128_add(V128, V128) -> V128
        m.exports.push(Export {
            name: "check_v128_add".into(),
            index: 2,
            kind: ExportKind::Function,
        });
        m.functions.push(Function {
            params: vec![V128, V128],
            locals: vec![],
            results: vec![V128],
            body: vec![ret(Expr::SimdBinary {
                op: SimdBinaryOp::Add(SimdLaneShape::I32x4),
                lhs: get(0).boxed(),
                rhs: get(1).boxed(),
            })],
        });

        // 4. check_stack_align_and_callee_saved(I32) -> I32
        m.exports.push(Export {
            name: "check_stack_align_and_callee_saved".into(),
            index: 3,
            kind: ExportKind::Function,
        });
        m.functions.push(Function {
            params: vec![I32],
            locals: vec![I32],
            results: vec![I32],
            body: vec![
                Op::CallC {
                    func_idx: 0,
                    sig_override: None,
                    args: vec![get(0)],
                    sret_dst: None,
                    ret_local: Some(1),
                },
                ret(get(1)),
            ],
        });

        let store_i32 = |ptr: Expr, val: Expr| Op::Store {
            ty: MemType::I32,
            ptr,
            val,
            offset: 0,
            align: 4,
        };
        let load_i32 = |ptr: Expr| Expr::Load {
            ty: MemType::I32,
            ptr: ptr.boxed(),
            offset: 0,
            align: 4,
        };

        // 5. check_store_callc_load(p: Ptr) -> I32:
        //    *p = 7; c_mutate_i32(p); return *p;  (expected 107, must not forward 7)
        m.exports.push(Export {
            name: "check_store_callc_load".into(),
            index: 4,
            kind: ExportKind::Function,
        });
        m.functions.push(Function {
            params: vec![Ptr],
            locals: vec![],
            results: vec![I32],
            body: vec![
                store_i32(get(0), num(7)),
                Op::CallC {
                    func_idx: 1,
                    sig_override: None,
                    args: vec![get(0)],
                    sret_dst: None,
                    ret_local: None,
                },
                ret(load_i32(get(0))),
            ],
        });

        // 6. check_load_callc_load(p: Ptr) -> I32:
        //    a = *p; c_mutate_i32(p); b = *p; return a + b; (expected 12 + 112 = 124)
        m.exports.push(Export {
            name: "check_load_callc_load".into(),
            index: 5,
            kind: ExportKind::Function,
        });
        m.functions.push(Function {
            params: vec![Ptr],
            locals: vec![I32],
            results: vec![I32],
            body: vec![
                Op::LocalSet {
                    idx: 1,
                    val: load_i32(get(0)),
                },
                Op::CallC {
                    func_idx: 1,
                    sig_override: None,
                    args: vec![get(0)],
                    sret_dst: None,
                    ret_local: None,
                },
                ret(Expr::binary(BinaryOp::Add, get(1), load_i32(get(0)), I32)),
            ],
        });

        // 7. check_store_memcpy_load(dst: Ptr, src: Ptr) -> I32:
        //    *dst = 5; memcpy(dst, src, 4); return *dst; (expected 99, must not forward 5)
        m.exports.push(Export {
            name: "check_store_memcpy_load".into(),
            index: 6,
            kind: ExportKind::Function,
        });
        m.functions.push(Function {
            params: vec![Ptr, Ptr],
            locals: vec![],
            results: vec![I32],
            body: vec![
                store_i32(get(0), num(5)),
                Op::MemoryCopy {
                    dest: get(0),
                    src: get(1),
                    len: num(4),
                },
                ret(load_i32(get(0))),
            ],
        });

        // 8. check_frame_addr_alias() -> I32:
        //    fp = __wcc_frame_16; *fp = 1; p = fp + 0; *p = 2; return *fp; (expected 2)
        m.exports.push(Export {
            name: "check_frame_addr_alias".into(),
            index: 7,
            kind: ExportKind::Function,
        });
        m.functions.push(Function {
            params: vec![],
            locals: vec![Ptr, Ptr],
            results: vec![I32],
            body: vec![
                Op::LocalSet {
                    idx: 0,
                    val: Expr::ExternGlobalAddr(0),
                },
                store_i32(get(0), num(1)),
                Op::LocalSet {
                    idx: 1,
                    val: Expr::binary(
                        BinaryOp::Add,
                        get(0),
                        Expr::Const {
                            ty: Ptr,
                            val: ConstVal::I64(0),
                        },
                        Ptr,
                    ),
                },
                store_i32(get(1), num(2)),
                ret(load_i32(get(0))),
            ],
        });

        for level in [O0, O2] {
            let obj = njvm::compile_with_optimization(target, &m, level).unwrap();
            assert!(!obj.sections[0].bytes.is_empty());
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if target == X {
                run_linux_object(&obj, "tests/native_c_abi.c", "c_abi_full");
            }
        }
    }
}

#[test]
fn fixture_lowers_to_validated_shared_ssa_on_both_targets_and_all_opt_levels() {
    use njvm::OptimizationLevel::{O0, O1, O2, O3};
    for target in [X, A] {
        let module = fixture(target);
        for level in [O0, O1, O2, O3] {
            let ssa = njvm::lower_to_ssa(target, &module, level).unwrap();
            assert_eq!(ssa.functions.len(), module.functions.len());
            for func in &ssa.functions {
                codegen_core::middle::ssa_ir::validate_program(&func.program).unwrap();
                assert!(!func.program.blocks.is_empty());
            }
        }
    }
}

#[test]
fn fast_fp_gp_prologue_and_call_compiles_cleanly_at_o2() {
    use njvm::OptimizationLevel::O2;
    use njvm_ir::{
        BinaryOp, ConstVal, Export, ExportKind, Expr, Function, Module, Op, TargetLayout, Type,
    };

    let mut m = Module::default();
    m.target_layout = TargetLayout::linux_x86_64();
    // Helper: (a: I64, x: F64, b: I64, y: F64) -> F64 { return x + y + (double)(a + b); }
    m.functions.push(Function {
        params: vec![Type::I64, Type::F64, Type::I64, Type::F64],
        results: vec![Type::F64],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::Binary {
                op: BinaryOp::Add,
                ty: Type::F64,
                lhs: Box::new(Expr::Binary {
                    op: BinaryOp::Add,
                    ty: Type::F64,
                    lhs: Box::new(Expr::LocalGet(1)),
                    rhs: Box::new(Expr::LocalGet(3)),
                }),
                rhs: Box::new(Expr::Convert {
                    from: Type::I64,
                    to: Type::F64,
                    val: Box::new(Expr::Binary {
                        op: BinaryOp::Add,
                        ty: Type::I64,
                        lhs: Box::new(Expr::LocalGet(0)),
                        rhs: Box::new(Expr::LocalGet(2)),
                    }),
                }),
            }],
        }],
    });
    // Caller: calls helper with mixed GP/F64 args (tests fast_reg_call + fast_reg_prologue).
    m.functions.push(Function {
        params: vec![Type::I64, Type::F64],
        results: vec![Type::F64],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::Call {
                func_idx: 0,
                args: vec![
                    Expr::LocalGet(0),
                    Expr::LocalGet(1),
                    Expr::Const {
                        ty: Type::I64,
                        val: ConstVal::I64(3),
                    },
                    Expr::Const {
                        ty: Type::F64,
                        val: ConstVal::f64(2.5),
                    },
                ],
            }],
        }],
    });
    m.exports.push(Export {
        name: "mixed_fp_gp_caller".into(),
        kind: ExportKind::Function,
        index: 1,
    });
    for (target, layout) in [
        (X, TargetLayout::linux_x86_64()),
        (A, TargetLayout::linux_arm64()),
    ] {
        m.target_layout = layout;
        let obj = njvm::compile_with_optimization(target, &m, O2).unwrap();
        assert!(!obj.sections[0].bytes.is_empty());
    }
    // Portable64 must compile across Linux x86_64, Linux ARM64, and Windows x86_64/ARM64.
    m.target_layout = TargetLayout::portable64();
    for target in [
        X,
        A,
        TargetSpec::windows_x86_64_aot(),
        TargetSpec::windows_arm64_aot(),
    ] {
        let obj = njvm::compile_with_optimization(target, &m, O2).unwrap();
        assert!(!obj.sections[0].bytes.is_empty());
    }
}

#[test]
fn fp_store_gp_load_return_does_not_alias_fp_into_scalar_gp_return() {
    let mut m = Module::with_target_layout(TargetLayout::linux_x86_64());
    m.extern_globals.push(ExternGlobal {
        name: "__wcc_frame_16".into(),
        ty: Type::Ptr,
        mutable: true,
        size: 16,
        align: 16,
    });
    m.functions.push(Function {
        params: vec![Type::F32],
        results: vec![Type::U32],
        locals: vec![Type::Ptr, Type::U32],
        body: vec![
            Op::LocalSet {
                idx: 1,
                val: Expr::ExternGlobalAddr(0),
            },
            Op::Store {
                ty: MemType::F32,
                ptr: Expr::LocalGet(1),
                val: Expr::LocalGet(0),
                offset: 0,
                align: 4,
            },
            Op::LocalSet {
                idx: 2,
                val: Expr::Convert {
                    from: Type::I32,
                    to: Type::U32,
                    val: Box::new(Expr::Load {
                        ty: MemType::I32,
                        ptr: Box::new(Expr::LocalGet(1)),
                        offset: 0,
                        align: 4,
                    }),
                },
            },
            Op::Return {
                vals: vec![Expr::LocalGet(2)],
            },
        ],
    });
    m.exports.push(Export {
        name: "f32_bits".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    for lvl in [
        njvm::OptimizationLevel::O0,
        njvm::OptimizationLevel::O1,
        njvm::OptimizationLevel::O2,
    ] {
        let obj = njvm::compile_with_optimization(X, &m, lvl).unwrap();
        assert!(!obj.sections[0].bytes.is_empty());
    }
    m.target_layout = TargetLayout::linux_arm64();
    let obj_arm = njvm::compile_with_optimization(A, &m, njvm::OptimizationLevel::O2).unwrap();
    assert!(!obj_arm.sections[0].bytes.is_empty());
}

#[test]
fn arm64_linux_elf_tls_emits_tlsie_relocs() {
    let mut m = Module::with_target_layout(TargetLayout::linux_arm64());
    m.extern_globals.push(ExternGlobal {
        name: "my_tls_var".into(),
        ty: Type::Ptr,
        mutable: true,
        size: 8,
        align: 8,
    });
    m.extern_tls_globals.push(0);
    m.functions.push(Function {
        params: vec![],
        results: vec![Type::Ptr],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::ExternGlobalAddr(0)],
        }],
    });
    m.exports.push(Export {
        name: "get_tls_addr".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    let artifact = njvm::compile_artifact(A, &m, njvm::OptimizationLevel::O2, None).unwrap();
    assert!(artifact
        .object
        .relocations
        .iter()
        .any(|r| r.kind == codegen_core::RelocKind::Arm64TlsIeAdrpPage21));
    assert!(artifact
        .object
        .relocations
        .iter()
        .any(|r| r.kind == codegen_core::RelocKind::Arm64TlsIeLdPageOff12));
    let elf = aot_core::emit_artifact_elf(&artifact).unwrap();
    assert_eq!(&elf[0..4], b"\x7fELF");
}

#[test]
fn native_simd_cmp_and_bitmask_compile_x64_and_arm64() {
    let mut m = Module::with_target_layout(TargetLayout::portable64());
    m.functions.push(Function {
        params: vec![Type::U8, Type::Ptr],
        results: vec![Type::I32],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::SimdUnary {
                op: SimdUnaryOp::Bitmask(SimdLaneShape::I8x16),
                val: Box::new(Expr::SimdBinary {
                    op: SimdBinaryOp::Eq(SimdLaneShape::I8x16),
                    lhs: Box::new(Expr::Load {
                        ty: MemType::V128,
                        ptr: Box::new(Expr::LocalGet(1)),
                        offset: 0,
                        align: 1,
                    }),
                    rhs: Box::new(Expr::SimdSplat {
                        shape: SimdLaneShape::I8x16,
                        val: Box::new(Expr::Convert {
                            from: Type::U8,
                            to: Type::I32,
                            val: Box::new(Expr::LocalGet(0)),
                        }),
                    }),
                }),
            }],
        }],
    });
    m.exports.push(Export {
        name: "find_byte_mask".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    for target in [
        X,
        A,
        TargetSpec::darwin_arm64_aot(),
        TargetSpec::windows_x86_64_aot(),
    ] {
        let obj = njvm::compile_with_optimization(target, &m, njvm::OptimizationLevel::O2).unwrap();
        assert!(!obj.sections[0].bytes.is_empty());
    }
}

#[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn jit_executes_njvm_tls_end_to_end() {
    use jit_core::{dlsym::HostProcess, LoadedArtifact};

    // Multi-threaded TLS counter in NJVM IR
    let mut m_tls = Module::with_target_layout(TargetLayout::linux_x86_64());
    m_tls.extern_globals.push(ExternGlobal {
        name: "__njvm_jit_e2e_tls_val".into(),
        ty: Type::Ptr,
        mutable: true,
        size: 8,
        align: 8,
    });
    m_tls.extern_tls_globals.push(0);
    m_tls.functions.push(Function {
        params: vec![Type::I64],
        results: vec![Type::I64],
        locals: vec![Type::I64],
        body: vec![
            Op::LocalSet {
                idx: 1,
                val: Expr::Binary {
                    op: BinaryOp::Add,
                    ty: Type::I64,
                    lhs: Box::new(Expr::Load {
                        ty: MemType::I64,
                        ptr: Box::new(Expr::ExternGlobalAddr(0)),
                        offset: 0,
                        align: 8,
                    }),
                    rhs: Box::new(Expr::LocalGet(0)),
                },
            },
            Op::Store {
                ty: MemType::I64,
                ptr: Expr::ExternGlobalAddr(0),
                val: Expr::LocalGet(1),
                offset: 0,
                align: 8,
            },
            Op::Return {
                vals: vec![Expr::LocalGet(1)],
            },
        ],
    });
    m_tls.exports.push(Export {
        name: "tls_add".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    let art_tls = njvm::compile_artifact(X, &m_tls, njvm::OptimizationLevel::O2, None).unwrap();
    let loaded_tls = LoadedArtifact::load(&art_tls, &HostProcess::open().unwrap()).unwrap();
    let addr_tls = loaded_tls.symbol_addr("tls_add").unwrap();

    let handles: Vec<_> = (1i64..=3)
        .map(|tid| {
            std::thread::spawn(move || {
                let f: extern "C" fn(i64) -> i64 = unsafe { core::mem::transmute(addr_tls) };
                (f(tid * 100), f(5))
            })
        })
        .collect();
    for (i, h) in handles.into_iter().enumerate() {
        let tid = (i + 1) as i64;
        assert_eq!(h.join().unwrap(), (tid * 100, tid * 100 + 5));
    }
}

#[cfg(all(feature = "jit", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn jit_executes_merged_nir_cross_module_call() {
    use jit_core::{dlsym::HostProcess, LoadedArtifact};
    use njvm_io::{merge_nir_bytes, read_module, write_module, MergeOptions};
    use njvm_ir::{
        AbiType, BinaryOp, CallCSig, ConstVal, Export, ExportKind, Expr, ExternFunc, Function,
        Module, Op, TargetLayout, Type,
    };

    // Module A: exports entry(x) calling extern helper(x, 30)
    let mut mod_a = Module::with_target_layout(TargetLayout::linux_x86_64());
    mod_a.call_c_sigs.push(CallCSig {
        params: vec![AbiType::I32, AbiType::I32],
        ret: AbiType::I32,
        fixed_args: None,
    });
    mod_a.extern_funcs.push(ExternFunc {
        name: "helper".into(),
        sig: 0,
        noreturn: false,
    });
    let mut entry = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::I32]);
    entry.body = vec![
        Op::CallC {
            func_idx: 0,
            sig_override: None,
            args: vec![
                Expr::LocalGet(0),
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(30),
                },
            ],
            sret_dst: None,
            ret_local: Some(1),
        },
        Op::Return {
            vals: vec![Expr::LocalGet(1)],
        },
    ];
    mod_a.functions.push(entry);
    mod_a.exports.push(Export {
        name: "entry".into(),
        kind: ExportKind::Function,
        index: 0,
    });

    // Module B: exports helper(a, b) -> a + b + 2, plus dead_fn
    let mut mod_b = Module::with_target_layout(TargetLayout::linux_x86_64());
    let mut helper = Function::new(vec![Type::I32, Type::I32], vec![Type::I32], vec![]);
    helper.body = vec![Op::Return {
        vals: vec![Expr::Binary {
            op: BinaryOp::Add,
            lhs: Box::new(Expr::Binary {
                op: BinaryOp::Add,
                lhs: Box::new(Expr::LocalGet(0)),
                rhs: Box::new(Expr::LocalGet(1)),
                ty: Type::I32,
            }),
            rhs: Box::new(Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(2),
            }),
            ty: Type::I32,
        }],
    }];
    let mut dead = Function::new(vec![], vec![Type::I32], vec![]);
    dead.body = vec![Op::Return {
        vals: vec![Expr::Const {
            ty: Type::I32,
            val: ConstVal::I32(999),
        }],
    }];
    mod_b.functions.push(helper);
    mod_b.functions.push(dead);
    mod_b.exports.push(Export {
        name: "helper".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    mod_b.exports.push(Export {
        name: "dead_fn".into(),
        kind: ExportKind::Function,
        index: 1,
    });

    let ba = write_module(&mod_a);
    let bb = write_module(&mod_b);
    let merged_out = merge_nir_bytes(
        &[&ba, &bb],
        &MergeOptions {
            gc_roots: Some(vec!["entry".into()]),
            ..Default::default()
        },
    )
    .expect("merge_nir_bytes");
    assert_eq!(merged_out.stats.live_functions, 2);
    assert_eq!(merged_out.stats.stripped_functions, 1);
    assert_eq!(merged_out.stats.internalized_calls, 1);

    let merged = read_module(&merged_out.bytes).expect("read_module");
    let art = njvm::compile_artifact(X, &merged, njvm::OptimizationLevel::O2, None)
        .expect("compile_artifact");
    let loaded =
        LoadedArtifact::load(&art, &HostProcess::open().unwrap()).expect("LoadedArtifact::load");
    let addr = loaded.symbol_addr("entry").expect("entry symbol");
    let f: extern "C" fn(i32) -> i32 = unsafe { core::mem::transmute(addr) };
    assert_eq!(f(10), 42);
}
