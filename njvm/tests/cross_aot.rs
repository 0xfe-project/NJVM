use aot_core::emit_artifact_object;
use codegen_core::*;
use njvm_ir::*;
use std::process::Command;

fn build_cross_module(layout: TargetLayout) -> (Module, Vec<u8>) {
    let mut m = Module::new();
    m.target_layout = layout;

    let fmt = b"sum=%lld pi=%.2f\n\0".to_vec();

    m.extern_globals.push(ExternGlobal {
        name: "__wcc_data".into(),
        ty: Type::Ptr,
        size: fmt.len() as u32,
        align: 16,
        mutable: false,
    });

    // CallCSig 0: int printf(const char *fmt, long long sum, double val) [fixed_args = 1]
    m.call_c_sigs.push(CallCSig {
        params: vec![AbiType::Ptr, AbiType::I64, AbiType::F64],
        ret: AbiType::I32,
        fixed_args: Some(1),
    });
    m.extern_funcs.push(ExternFunc {
        name: "printf".into(),
        sig: 0,
        noreturn: false,
    });

    // Func 0: add6(i64 x 6) -> i64
    let mut add6 = Function::new(vec![Type::I64; 6], vec![Type::I64], vec![]);
    let mut sum_expr = Expr::LocalGet(0);
    for idx in 1..6u32 {
        sum_expr = Expr::Binary {
            op: BinaryOp::Add,
            ty: Type::I64,
            lhs: sum_expr.boxed(),
            rhs: Expr::LocalGet(idx).boxed(),
        };
    }
    add6.body.push(Op::Return {
        vals: vec![sum_expr],
    });
    m.functions.push(add6);

    // Func 1: aot_main(i32 argc, ptr argv) -> i32
    let mut main_fn = Function::new(vec![Type::I32, Type::Ptr], vec![Type::I32], vec![Type::I64]);
    main_fn.body.push(Op::LocalSet {
        idx: 2,
        val: Expr::Call {
            func_idx: 0,
            args: vec![
                Expr::Const {
                    ty: Type::I64,
                    val: ConstVal::I64(1),
                },
                Expr::Const {
                    ty: Type::I64,
                    val: ConstVal::I64(2),
                },
                Expr::Const {
                    ty: Type::I64,
                    val: ConstVal::I64(3),
                },
                Expr::Const {
                    ty: Type::I64,
                    val: ConstVal::I64(4),
                },
                Expr::Const {
                    ty: Type::I64,
                    val: ConstVal::I64(5),
                },
                Expr::Const {
                    ty: Type::I64,
                    val: ConstVal::I64(6),
                },
            ],
        },
    });
    main_fn.body.push(Op::CallC {
        func_idx: 0,
        sig_override: None,
        args: vec![
            Expr::ExternGlobalAddr(0),
            Expr::LocalGet(2),
            Expr::Const {
                ty: Type::F64,
                val: ConstVal::F64(3.25f64.to_bits()),
            },
        ],
        sret_dst: None,
        ret_local: None,
    });
    main_fn.body.push(Op::Return {
        vals: vec![Expr::Convert {
            from: Type::I64,
            to: Type::I32,
            val: Expr::LocalGet(2).boxed(),
        }],
    });
    m.functions.push(main_fn);

    m.exports.push(Export {
        name: "add6".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    m.exports.push(Export {
        name: "aot_main".into(),
        kind: ExportKind::Function,
        index: 1,
    });

    (m, fmt)
}

#[test]
fn cross_compile_windows_x86_64_and_run_in_wsl() {
    let (m, fmt) = build_cross_module(TargetLayout::windows_x86_64());
    verify_module(&m).expect("verify windows_x86_64 module");

    for level in [OptimizationLevel::O0, OptimizationLevel::O2] {
        let static_data = Some(StaticDataInput::data(
            ".data",
            16,
            fmt.clone(),
            Some("__wcc_data".into()),
        ));
        let artifact =
            njvm::compile_artifact(TargetSpec::windows_x86_64_aot(), &m, level, static_data)
                .expect("compile windows_x86_64 artifact");
        let obj_bytes = emit_artifact_object(&artifact).expect("emit COFF .obj");
        assert_eq!(&obj_bytes[..2], &0x8664u16.to_le_bytes());

        let tag = format!("win64-{level:?}-{}", std::process::id());
        let obj_path = std::env::temp_dir().join(format!("{tag}.obj"));
        let start_path = std::env::temp_dir().join(format!("{tag}-start.c"));
        let exe_path = std::env::temp_dir().join(format!("{tag}.exe"));
        std::fs::write(&obj_path, &obj_bytes).unwrap();
        std::fs::write(
            &start_path,
            "extern int aot_main(int argc, char **argv); int main(int c, char **v) { return aot_main(c, v); }\n",
        )
        .unwrap();

        if let Ok(link) = Command::new("zig")
            .args(["cc", "-target", "x86_64-windows-gnu"])
            .arg(&obj_path)
            .arg(&start_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
        {
            assert!(
                link.status.success(),
                "zig cc link failed ({level:?}):\n{}",
                String::from_utf8_lossy(&link.stderr)
            );
            if let Ok(run) = Command::new(&exe_path).output() {
                let stdout = String::from_utf8_lossy(&run.stdout);
                eprintln!(
                    "[WSL .exe {level:?}] exit={:?} stdout={:?}",
                    run.status.code(),
                    stdout
                );
                assert_eq!(
                    run.status.code(),
                    Some(21),
                    "unexpected exit code ({level:?}); stdout={stdout:?}"
                );
                assert_eq!(
                    stdout.trim(),
                    "sum=21 pi=3.25",
                    "unexpected stdout ({level:?})"
                );
            }
        }
        let _ = std::fs::remove_file(&obj_path);
        let _ = std::fs::remove_file(&start_path);
        let _ = std::fs::remove_file(&exe_path);
    }
}

#[test]
fn cross_compile_darwin_arm64_macho() {
    let (m, fmt) = build_cross_module(TargetLayout::darwin_arm64());
    verify_module(&m).expect("verify darwin_arm64 module");

    for level in [OptimizationLevel::O0, OptimizationLevel::O2] {
        let static_data = Some(StaticDataInput::data(
            ".data",
            16,
            fmt.clone(),
            Some("__wcc_data".into()),
        ));
        let artifact =
            njvm::compile_artifact(TargetSpec::darwin_arm64_aot(), &m, level, static_data)
                .expect("compile darwin_arm64 artifact");
        let obj_bytes = emit_artifact_object(&artifact).expect("emit Mach-O .o");
        assert_eq!(&obj_bytes[..4], &0xFEED_FACFu32.to_le_bytes());

        let tag = format!("darwin-arm64-{level:?}-{}", std::process::id());
        let obj_path = std::env::temp_dir().join(format!("{tag}.o"));
        std::fs::write(&obj_path, &obj_bytes).unwrap();
        if let Ok(ro) = Command::new("llvm-readobj")
            .args(["--file-headers", "--sections", "--symbols", "--relocations"])
            .arg(&obj_path)
            .output()
        {
            let out = String::from_utf8_lossy(&ro.stdout);
            assert!(
                ro.status.success(),
                "llvm-readobj failed: {}",
                String::from_utf8_lossy(&ro.stderr)
            );
            assert!(out.contains("Mach-O arm64"), "missing Mach-O arm64 header");
            assert!(out.contains("_aot_main"), "missing _aot_main symbol");
            assert!(out.contains("_printf"), "missing _printf extern symbol");
            assert!(
                out.contains("ARM64_RELOC_BRANCH26"),
                "missing BRANCH26 reloc"
            );
            assert!(
                out.contains("ARM64_RELOC_PAGE21") && out.contains("ARM64_RELOC_PAGEOFF12"),
                "missing direct PAGE21/PAGEOFF12 local section relocs"
            );
        }
        let _ = std::fs::remove_file(&obj_path);
    }
}
