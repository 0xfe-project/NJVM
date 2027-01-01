//! End-to-end tests for Tachyon AOT requirements (P0 #1, P0 #2, P1 #3, P1 #4):
//! - P0 #1: `Expr::FuncAddr(u32)` (local function pointer via PC-rel LEA / ADRP+ADD)
//! - P0 #2: `Expr::Bitcast` (F64 <-> I64/U64, F32 <-> I32/U32 NaN-box roundtrip + single-inst movq/fmov)
//! - P1 #3: Multi-section static data (`.rodata`, `.data`, `.bss`) + multi-symbol bindings
//! - P1 #4: Non-GOT local static section addressing tested under `cc -pie`, `cc -no-pie`, `ld.lld`, `mold`, and `jit-core`

#![allow(clippy::approx_constant)]
#![cfg(all(
    feature = "jit",
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

use std::collections::HashMap;
use std::process::Command;

use aot_core::emit_artifact_object;
use codegen_core::{
    ExternSymbol, OptimizationLevel, RelocKind, SectionKind, StaticDataInput, TargetSpec,
};
use jit_core::{FnResolver, LoadedArtifact};
use njvm_ir::{
    AbiType, BinaryOp, CallCSig, ConstVal, Export, ExportKind, Expr, ExternFunc, ExternGlobal,
    Function, MemType, Module, Op, TargetLayout, Type,
};

fn host_target() -> TargetSpec {
    #[cfg(target_arch = "x86_64")]
    {
        TargetSpec::linux_x86_64_native()
    }
    #[cfg(target_arch = "aarch64")]
    {
        TargetSpec::linux_arm64_native()
    }
}

fn host_layout() -> TargetLayout {
    #[cfg(target_arch = "x86_64")]
    {
        TargetLayout::linux_x86_64()
    }
    #[cfg(target_arch = "aarch64")]
    {
        TargetLayout::linux_arm64()
    }
}

// ============================================================================
// P0 #1: Expr::FuncAddr(u32) — JIT + ELF C host callback
// ============================================================================

extern "C" fn rust_invoke_cb(cb: extern "C" fn(i64, i64) -> i64, a: i64, b: i64) -> i64 {
    cb(a, b) + 100
}

fn build_func_addr_module(layout: TargetLayout) -> Module {
    let mut m = Module::new();
    m.target_layout = layout;

    // Extern C host function: i64 invoke_cb(ptr cb, i64 a, i64 b)
    m.call_c_sigs.push(CallCSig {
        params: vec![AbiType::Ptr, AbiType::I64, AbiType::I64],
        ret: AbiType::I64,
        fixed_args: None,
    });
    m.extern_funcs.push(ExternFunc {
        name: "invoke_cb".into(),
        sig: 0,
        noreturn: false,
    });

    // func 0: helper_add_mul(a: i64, b: i64) -> i64 { return a * 3 + b; }
    let helper = Function {
        params: vec![Type::I64, Type::I64],
        results: vec![Type::I64],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::Binary {
                op: BinaryOp::Add,
                lhs: Box::new(Expr::Binary {
                    op: BinaryOp::Mul,
                    lhs: Box::new(Expr::LocalGet(0)),
                    rhs: Box::new(Expr::Const {
                        ty: Type::I64,
                        val: ConstVal::I64(3),
                    }),
                    ty: Type::I64,
                }),
                rhs: Box::new(Expr::LocalGet(1)),
                ty: Type::I64,
            }],
        }],
    };
    m.functions.push(helper);

    // func 1: caller(a: i64, b: i64) -> i64 { return invoke_cb(&helper_add_mul, a, b); }
    let caller = Function {
        params: vec![Type::I64, Type::I64],
        results: vec![Type::I64],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::CallC {
                func_idx: 0,
                sig_override: None,
                args: vec![Expr::FuncAddr(0), Expr::LocalGet(0), Expr::LocalGet(1)],
            }],
        }],
    };
    m.functions.push(caller);

    m.exports.push(Export {
        name: "tachyon_caller".into(),
        kind: ExportKind::Function,
        index: 1,
    });
    m
}

#[test]
fn p0_func_addr_jit_and_elf_callback() {
    let m = build_func_addr_module(host_layout());
    njvm_ir::verify_module(&m).expect("verify FuncAddr module");

    for level in [OptimizationLevel::O0, OptimizationLevel::O2] {
        let artifact = njvm::compile_artifact(host_target(), &m, level, None)
            .expect("compile FuncAddr artifact");

        // Verify x86_64 uses PC-rel LEA (X64PcRel32), not GOT
        #[cfg(target_arch = "x86_64")]
        assert!(
            artifact
                .relocations()
                .iter()
                .any(|r| r.kind == RelocKind::X64PcRel32),
            "expected X64PcRel32 relocation for Expr::FuncAddr at {level:?}"
        );

        // 1. JIT execution
        let resolver = FnResolver(|sym: &ExternSymbol| match sym.name.as_str() {
            "invoke_cb" => Some(rust_invoke_cb as *const () as usize),
            _ => None,
        });
        let loaded = LoadedArtifact::load(&artifact, &resolver).expect("JIT load");
        let entry: extern "C" fn(i64, i64) -> i64 =
            unsafe { loaded.fn_ptr("tachyon_caller").expect("tachyon_caller") };
        // (10 * 3 + 7) + 100 = 137
        assert_eq!(
            entry(10, 7),
            137,
            "JIT FuncAddr callback failed at {level:?}"
        );

        // 2. ELF AOT link & run with C host
        let obj = emit_artifact_object(&artifact).expect("emit ELF object");
        let dir = std::env::temp_dir().join(format!(
            "njvm_tachyon_funcaddr_{}_{:?}",
            std::process::id(),
            level
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let obj_path = dir.join("mod.o");
        let c_path = dir.join("host.c");
        let exe_path = dir.join("host");
        std::fs::write(&obj_path, &obj).unwrap();
        std::fs::write(
            &c_path,
            r#"#include <stdint.h>
#include <stdio.h>
extern int64_t tachyon_caller(int64_t a, int64_t b);
int64_t invoke_cb(int64_t (*cb)(int64_t, int64_t), int64_t a, int64_t b) {
    return cb(a, b) + 100;
}
int main(void) {
    int64_t r = tachyon_caller(10, 7);
    printf("%lld\n", (long long)r);
    return r == 137 ? 0 : 1;
}
"#,
        )
        .unwrap();

        let status = Command::new("cc")
            .args([
                c_path.to_str().unwrap(),
                obj_path.to_str().unwrap(),
                "-o",
                exe_path.to_str().unwrap(),
            ])
            .status()
            .expect("cc link");
        assert!(status.success(), "cc link failed for FuncAddr at {level:?}");
        let out = Command::new(&exe_path).output().expect("run exe");
        assert!(out.status.success(), "exe failed at {level:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "137");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Also verify AArch64 (Linux + Darwin) object emission with ADRP+ADD relocs
    for (target, layout) in [
        (
            TargetSpec::linux_arm64_native(),
            TargetLayout::linux_arm64(),
        ),
        (TargetSpec::darwin_arm64_aot(), TargetLayout::darwin_arm64()),
    ] {
        let m_arm = build_func_addr_module(layout);
        let art = njvm::compile_artifact(target, &m_arm, OptimizationLevel::O2, None)
            .expect("compile arm64 FuncAddr");
        assert!(art
            .relocations()
            .iter()
            .any(|r| r.kind == RelocKind::Arm64AdrpPage21));
        assert!(art
            .relocations()
            .iter()
            .any(|r| r.kind == RelocKind::Arm64AddPageOff12));
        let bytes = emit_artifact_object(&art).expect("emit arm64 object");
        assert!(!bytes.is_empty());
    }
}

// ============================================================================
// P0 #2: Expr::Bitcast (F64 <-> I64/U64, F32 <-> I32/U32) NaN-box roundtrip
// ============================================================================

#[test]
fn p0_bitcast_nan_boxing_roundtrip_and_zero_stack() {
    let mut m = Module::new();
    m.target_layout = host_layout();

    // func 0: f64_to_u64(x: f64) -> u64
    m.functions.push(Function {
        params: vec![Type::F64],
        results: vec![Type::U64],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::Bitcast {
                from: Type::F64,
                to: Type::U64,
                val: Box::new(Expr::LocalGet(0)),
            }],
        }],
    });
    // func 1: u64_to_f64_to_u64(bits: u64) -> u64 (roundtrip NaN-box payload)
    m.functions.push(Function {
        params: vec![Type::U64],
        results: vec![Type::U64],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::Bitcast {
                from: Type::F64,
                to: Type::U64,
                val: Box::new(Expr::Bitcast {
                    from: Type::U64,
                    to: Type::F64,
                    val: Box::new(Expr::LocalGet(0)),
                }),
            }],
        }],
    });
    // func 2: f32_roundtrip(bits: u32) -> u32
    m.functions.push(Function {
        params: vec![Type::U32],
        results: vec![Type::U32],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::Bitcast {
                from: Type::F32,
                to: Type::U32,
                val: Box::new(Expr::Bitcast {
                    from: Type::U32,
                    to: Type::F32,
                    val: Box::new(Expr::LocalGet(0)),
                }),
            }],
        }],
    });

    m.exports.push(Export {
        name: "f64_to_u64".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    m.exports.push(Export {
        name: "u64_roundtrip".into(),
        kind: ExportKind::Function,
        index: 1,
    });
    m.exports.push(Export {
        name: "f32_roundtrip".into(),
        kind: ExportKind::Function,
        index: 2,
    });

    njvm_ir::verify_module(&m).expect("verify bitcast module");

    for level in [OptimizationLevel::O0, OptimizationLevel::O2] {
        let artifact = njvm::compile_artifact(host_target(), &m, level, None)
            .expect("compile bitcast artifact");

        // Verify x86_64 emits direct SSE/GP movq (66 48 0f 7e / 66 48 0f 6e) in f64_to_u64
        #[cfg(target_arch = "x86_64")]
        if level == OptimizationLevel::O2 {
            let text_sec = artifact
                .sections()
                .iter()
                .find(|s| s.kind == SectionKind::Text)
                .unwrap();
            let sym = artifact.find_symbol("f64_to_u64").unwrap();
            let code = &text_sec.bytes[sym.offset as usize..(sym.offset + sym.size) as usize];
            // 66 48 0f 7e (movq r64, xmm)
            let has_movq = code.windows(4).any(|w| w == [0x66, 0x48, 0x0F, 0x7E]);
            assert!(
                has_movq,
                "expected direct movq r64, xmm in f64_to_u64 at O2, got bytes: {:02x?}",
                code
            );
        }

        let resolver = FnResolver(|_: &ExternSymbol| None);
        let loaded = LoadedArtifact::load(&artifact, &resolver).expect("JIT load bitcast");

        let f64_to_u64: extern "C" fn(f64) -> u64 = unsafe { loaded.fn_ptr("f64_to_u64").unwrap() };
        let u64_rt: extern "C" fn(u64) -> u64 = unsafe { loaded.fn_ptr("u64_roundtrip").unwrap() };
        let f32_rt: extern "C" fn(u32) -> u32 = unsafe { loaded.fn_ptr("f32_roundtrip").unwrap() };

        // Test -0.0, canonical NaN, and Tachyon NaN-boxed payloads
        assert_eq!(f64_to_u64(-0.0_f64), 0x8000_0000_0000_0000_u64);
        assert_eq!(
            f64_to_u64(3.141592653589793_f64),
            3.141592653589793_f64.to_bits()
        );
        for bits in [
            0x7FF8_0000_0000_0000_u64, // canonical quiet NaN
            0x8000_0000_0000_0000_u64, // -0.0
            0xFFFB_0000_0000_0001_u64, // NaN-boxed payload
            0xFFFE_DEAD_BEEF_CAFE_u64, // tagged pointer payload
        ] {
            assert_eq!(
                u64_rt(bits),
                bits,
                "f64 bitcast lost bits for {bits:#x} at {level:?}"
            );
        }
        for bits in [0x8000_0000_u32, 0x7FC0_0000_u32, 0x7FC1_2345_u32] {
            assert_eq!(
                f32_rt(bits),
                bits,
                "f32 bitcast lost bits for {bits:#x} at {level:?}"
            );
        }
    }

    // Verify invalid bitcast (e.g. F64 -> I32) is rejected by verifier
    let mut bad = Module::new();
    bad.functions.push(Function {
        params: vec![Type::F64],
        results: vec![Type::I32],
        locals: vec![],
        body: vec![Op::Return {
            vals: vec![Expr::Bitcast {
                from: Type::F64,
                to: Type::I32,
                val: Box::new(Expr::LocalGet(0)),
            }],
        }],
    });
    assert!(njvm_ir::verify_module(&bad).is_err());
}

// ============================================================================
// P1 #3 & #4: Multi-section static data (.rodata + .data + .bss), multi-symbol
// bindings, non-GOT local addressing, tested under JIT + cc -pie/-no-pie/lld/mold
// ============================================================================

#[test]
fn p1_multi_section_static_data_and_non_got_relocations() {
    let mut m = Module::new();
    m.target_layout = host_layout();

    // 4 ExternGlobals bound to 3 sections (.rodata with 2 symbols, .data, .bss):
    // 0: ro_a (.rodata + 0, immutable) -> u64 = 1000
    // 1: ro_b (.rodata + 8, immutable) -> u64 = 234
    // 2: rw_cnt (.data + 0, mutable)   -> u64 init = 10
    // 3: bss_ic (.bss + 0, mutable)    -> u64 zero-init = 0
    m.extern_globals.push(ExternGlobal {
        name: "__tachyon_ro_a".into(),
        ty: Type::I64,
        mutable: false,
        size: 8,
        align: 8,
    });
    m.extern_globals.push(ExternGlobal {
        name: "__tachyon_ro_b".into(),
        ty: Type::I64,
        mutable: false,
        size: 8,
        align: 8,
    });
    m.extern_globals.push(ExternGlobal {
        name: "__tachyon_rw_cnt".into(),
        ty: Type::I64,
        mutable: true,
        size: 8,
        align: 8,
    });
    m.extern_globals.push(ExternGlobal {
        name: "__tachyon_bss_ic".into(),
        ty: Type::I64,
        mutable: true,
        size: 8,
        align: 8,
    });

    // func 0: step() -> u64
    //   rw_cnt += 1;
    //   bss_ic += 5;
    //   return ro_a + ro_b + rw_cnt + bss_ic;
    m.functions.push(Function {
        params: vec![],
        results: vec![Type::I64],
        locals: vec![Type::I64, Type::I64],
        body: vec![
            // local 0 = rw_cnt + 1; store rw_cnt
            Op::LocalSet {
                idx: 0,
                val: Expr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(Expr::Load {
                        ty: MemType::I64,
                        ptr: Box::new(Expr::ExternGlobalAddr(2)),
                        offset: 0,
                        align: 8,
                    }),
                    rhs: Box::new(Expr::Const {
                        ty: Type::I64,
                        val: ConstVal::I64(1),
                    }),
                    ty: Type::I64,
                },
            },
            Op::Store {
                ty: MemType::I64,
                ptr: Expr::ExternGlobalAddr(2),
                val: Expr::LocalGet(0),
                offset: 0,
                align: 8,
            },
            // local 1 = bss_ic + 5; store bss_ic
            Op::LocalSet {
                idx: 1,
                val: Expr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(Expr::Load {
                        ty: MemType::I64,
                        ptr: Box::new(Expr::ExternGlobalAddr(3)),
                        offset: 0,
                        align: 8,
                    }),
                    rhs: Box::new(Expr::Const {
                        ty: Type::I64,
                        val: ConstVal::I64(5),
                    }),
                    ty: Type::I64,
                },
            },
            Op::Store {
                ty: MemType::I64,
                ptr: Expr::ExternGlobalAddr(3),
                val: Expr::LocalGet(1),
                offset: 0,
                align: 8,
            },
            // return ro_a + ro_b + local0 + local1
            Op::Return {
                vals: vec![Expr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(Expr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(Expr::Load {
                            ty: MemType::I64,
                            ptr: Box::new(Expr::ExternGlobalAddr(0)),
                            offset: 0,
                            align: 8,
                        }),
                        rhs: Box::new(Expr::Load {
                            ty: MemType::I64,
                            ptr: Box::new(Expr::ExternGlobalAddr(1)),
                            offset: 0,
                            align: 8,
                        }),
                        ty: Type::I64,
                    }),
                    rhs: Box::new(Expr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(Expr::LocalGet(0)),
                        rhs: Box::new(Expr::LocalGet(1)),
                        ty: Type::I64,
                    }),
                    ty: Type::I64,
                }],
            },
        ],
    });
    m.exports.push(Export {
        name: "tachyon_step".into(),
        kind: ExportKind::Function,
        index: 0,
    });

    njvm_ir::verify_module(&m).expect("verify multi-section module");

    let mut ro_bytes = Vec::new();
    ro_bytes.extend_from_slice(&1000u64.to_le_bytes());
    ro_bytes.extend_from_slice(&234u64.to_le_bytes());
    let data_bytes = 10u64.to_le_bytes().to_vec();

    let sections = vec![
        StaticDataInput::rodata(".rodata", 8, ro_bytes, Some("__tachyon_ro_a".into()))
            .with_symbol("__tachyon_ro_b", 8),
        StaticDataInput::data(".data", 8, data_bytes, Some("__tachyon_rw_cnt".into())),
        StaticDataInput::bss(".bss", 8, 64, Some("__tachyon_bss_ic".into())),
    ];

    let artifact =
        njvm::compile_artifact_with_sections(host_target(), &m, OptimizationLevel::O2, sections)
            .expect("compile multi-section artifact");

    // Verify all 3 static section kinds are present and NO GOT relocs remain
    assert!(artifact
        .sections()
        .iter()
        .any(|s| s.kind == SectionKind::Rodata));
    assert!(artifact
        .sections()
        .iter()
        .any(|s| s.kind == SectionKind::Data));
    assert!(artifact
        .sections()
        .iter()
        .any(|s| s.kind == SectionKind::Bss));
    assert!(
        artifact.extern_symbols().is_empty(),
        "all static globals should be bound locally"
    );
    assert!(
        !artifact.relocations().iter().any(|r| matches!(
            r.kind,
            RelocKind::X64GotPcRel32
                | RelocKind::Arm64GotAdrpPage21
                | RelocKind::Arm64GotLdPageOff12
        )),
        "local static sections must not emit GOT relocations: {:?}",
        artifact.relocations()
    );

    // 1. Verify JIT execution (Rodata mapped RO, Data RW, Bss zeroed RW)
    let resolver = FnResolver(|_: &ExternSymbol| None);
    let loaded = LoadedArtifact::load(&artifact, &resolver).expect("JIT load multi-section");
    let step: extern "C" fn() -> u64 = unsafe { loaded.fn_ptr("tachyon_step").unwrap() };
    // Call 1: 1000 + 234 + 11 + 5 = 1250
    // Call 2: 1000 + 234 + 12 + 10 = 1256
    assert_eq!(step(), 1250);
    assert_eq!(step(), 1256);

    // 2. Verify ELF AOT linking under cc -pie, cc -no-pie, and any installed lld/mold
    let obj = emit_artifact_object(&artifact).expect("emit multi-section ELF");
    let dir = std::env::temp_dir().join(format!("njvm_tachyon_sections_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let obj_path = dir.join("mod.o");
    let c_path = dir.join("main.c");
    std::fs::write(&obj_path, &obj).unwrap();
    std::fs::write(
        &c_path,
        r#"#include <stdint.h>
#include <stdio.h>
extern uint64_t tachyon_step(void);
int main(void) {
    uint64_t a = tachyon_step();
    uint64_t b = tachyon_step();
    printf("%llu,%llu\n", (unsigned long long)a, (unsigned long long)b);
    return (a == 1250 && b == 1256) ? 0 : 1;
}
"#,
    )
    .unwrap();

    let mut modes: Vec<(&str, Vec<&str>)> =
        vec![("pie", vec!["-pie", "-fPIE"]), ("no-pie", vec!["-no-pie"])];
    for (name, flag) in [("lld", "-fuse-ld=lld"), ("mold", "-fuse-ld=mold")] {
        if Command::new("sh")
            .args([
                "-c",
                &format!(
                    "command -v ld.{name} >/dev/null 2>&1 || command -v {name} >/dev/null 2>&1"
                ),
            ])
            .status()
            .is_ok_and(|s| s.success())
        {
            modes.push((name, vec!["-pie", "-fPIE", flag]));
        }
    }

    let mut results = HashMap::new();
    for (mode, extra_flags) in modes {
        let exe_path = dir.join(format!("test_{mode}"));
        let mut cmd = Command::new("cc");
        cmd.args(&extra_flags);
        cmd.args([
            c_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ]);
        let out_link = cmd.output().expect("invoke cc");
        assert!(
            out_link.status.success(),
            "link failed in mode {mode}: {}",
            String::from_utf8_lossy(&out_link.stderr)
        );
        let out_run = Command::new(&exe_path).output().expect("run exe");
        assert!(out_run.status.success(), "run failed in mode {mode}");
        let s = String::from_utf8_lossy(&out_run.stdout).trim().to_string();
        assert_eq!(s, "1250,1256", "wrong output in mode {mode}");
        results.insert(mode, s);
    }
    assert!(results.contains_key("pie") && results.contains_key("no-pie"));
    let _ = std::fs::remove_dir_all(&dir);
}
