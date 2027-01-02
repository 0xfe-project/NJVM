//! Integration tests for Host/Device slicing and single-platform `.rodata` Fat Object embedding.

use codegen_core::object::SectionKind;
use codegen_core::{OptimizationLevel, TargetSpec};
use njvm::gpu_embed::{
    NJVM_GPU_DESC_MAGIC, NJVM_GPU_DESC_SIZE, NJVM_GPU_FORMAT_MSL, NJVM_GPU_FORMAT_SPIRV,
};
use njvm_ir::{
    BinaryOp, ConstVal, Export, ExportKind, Expr, Function, GpuBuiltin, GpuKernel, MemType, Module,
    Op, TargetLayout, Type,
};

fn build_hybrid_module() -> Module {
    let mut m = Module::with_target_layout(TargetLayout::portable64());

    // Function 0: host CPU function `host_add(a: i32, b: i32) -> i32`
    let mut host_fn = Function::new(vec![Type::I32, Type::I32], vec![Type::I32], vec![]);
    host_fn.body = vec![Op::Return {
        vals: vec![Expr::binary(
            BinaryOp::Add,
            Expr::LocalGet(0),
            Expr::LocalGet(1),
            Type::I32,
        )],
    }];

    // Function 1: GPU kernel `saxpy(a: f32, x: ptr, y: ptr, out: ptr, n: u32)`
    let mut kernel_fn = Function::new(
        vec![Type::F32, Type::Ptr, Type::Ptr, Type::Ptr, Type::U32],
        vec![],
        vec![Type::U32, Type::Ptr, Type::F32, Type::F32],
    );
    kernel_fn.body = vec![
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

    m.functions.push(host_fn);
    m.functions.push(kernel_fn);
    m.exports.push(Export {
        name: "host_add".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    m.gpu_kernels.push(GpuKernel {
        func_idx: 1,
        name: "saxpy".into(),
        workgroup_size: [64, 1, 1],
    });
    m
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

#[test]
fn linux_embeds_only_spirv_and_emits_elf() {
    let m = build_hybrid_module();
    let art = njvm::compile_artifact_with_options(
        TargetSpec::linux_x86_64_native(),
        &m,
        OptimizationLevel::O1,
        Default::default(),
        true,
    )
    .expect("compile linux fat object");

    let sec = art
        .object
        .sections
        .iter()
        .find(|s| s.name.as_str() == ".rodata.__njvm_gpu_saxpy")
        .expect("missing .rodata.__njvm_gpu_saxpy");
    assert_eq!(sec.kind, SectionKind::Rodata);
    assert!(sec.bytes.len() > NJVM_GPU_DESC_SIZE);

    assert_eq!(read_u32_le(&sec.bytes, 0), NJVM_GPU_DESC_MAGIC);
    assert_eq!(read_u32_le(&sec.bytes, 4), NJVM_GPU_FORMAT_SPIRV);
    let blob_len = read_u64_le(&sec.bytes, 8) as usize;
    assert_eq!(read_u64_le(&sec.bytes, 16), NJVM_GPU_DESC_SIZE as u64);
    assert_eq!(read_u32_le(&sec.bytes, 24), 64);
    assert_eq!(read_u32_le(&sec.bytes, 28), 1);
    assert_eq!(read_u32_le(&sec.bytes, 32), 1);

    let blob = &sec.bytes[NJVM_GPU_DESC_SIZE..NJVM_GPU_DESC_SIZE + blob_len];
    assert_eq!(read_u32_le(blob, 0), 0x0723_0203);
    assert!(!String::from_utf8_lossy(blob).contains("metal_stdlib"));

    assert!(art
        .object
        .symbols
        .iter()
        .any(|s| s.name.as_str() == "__njvm_gpu_desc_saxpy"));
    assert!(art
        .object
        .symbols
        .iter()
        .any(|s| s.name.as_str() == "__njvm_gpu_blob_saxpy"));

    let elf = aot_core::emit_elf(&art.object).expect("emit ELF");
    assert_eq!(&elf[0..4], b"\x7fELF");
}

#[test]
fn windows_embeds_only_spirv_and_emits_coff() {
    let m = build_hybrid_module();
    let art = njvm::compile_artifact_with_options(
        TargetSpec::windows_x86_64_aot(),
        &m,
        OptimizationLevel::O1,
        Default::default(),
        false,
    )
    .expect("compile windows fat object");

    let sec = art
        .object
        .sections
        .iter()
        .find(|s| s.name.as_str() == ".rodata.__njvm_gpu_saxpy")
        .expect("missing .rodata.__njvm_gpu_saxpy");
    assert_eq!(read_u32_le(&sec.bytes, 4), NJVM_GPU_FORMAT_SPIRV);
    let blob = &sec.bytes[NJVM_GPU_DESC_SIZE..];
    assert_eq!(read_u32_le(blob, 0), 0x0723_0203);

    let coff = aot_core::emit_coff(&art.object).expect("emit COFF");
    assert!(coff.len() > 64);
}

#[test]
fn macos_embeds_only_msl_and_emits_macho() {
    let m = build_hybrid_module();
    let art = njvm::compile_artifact_with_options(
        TargetSpec::darwin_arm64_aot(),
        &m,
        OptimizationLevel::O1,
        Default::default(),
        false,
    )
    .expect("compile darwin fat object");

    let sec = art
        .object
        .sections
        .iter()
        .find(|s| s.name.as_str() == ".rodata.__njvm_gpu_saxpy")
        .expect("missing .rodata.__njvm_gpu_saxpy");
    assert_eq!(read_u32_le(&sec.bytes, 4), NJVM_GPU_FORMAT_MSL);
    let blob_len = read_u64_le(&sec.bytes, 8) as usize;
    let msl = std::str::from_utf8(&sec.bytes[NJVM_GPU_DESC_SIZE..NJVM_GPU_DESC_SIZE + blob_len])
        .expect("MSL must be valid UTF-8");
    assert!(msl.contains("#include <metal_stdlib>"));
    assert!(msl.contains("kernel void"));
    assert_eq!(sec.bytes[NJVM_GPU_DESC_SIZE + blob_len], 0);

    let macho = aot_core::emit_macho(&art.object).expect("emit Mach-O");
    assert!(macho.len() > 64);
}

#[test]
fn pure_cpu_module_has_zero_gpu_sections() {
    let mut m = Module::with_target_layout(TargetLayout::portable64());
    let mut f = Function::new(vec![Type::I32], vec![Type::I32], vec![]);
    f.body = vec![Op::Return {
        vals: vec![Expr::LocalGet(0)],
    }];
    m.functions.push(f);
    m.exports.push(Export {
        name: "id".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    let art = njvm::compile_artifact_with_options(
        TargetSpec::linux_x86_64_native(),
        &m,
        OptimizationLevel::O1,
        Default::default(),
        false,
    )
    .expect("compile cpu module");

    assert!(!art
        .object
        .sections
        .iter()
        .any(|s| s.name.as_str().contains("__njvm_gpu_")));
    assert!(!art
        .object
        .symbols
        .iter()
        .any(|s| s.name.as_str().contains("__njvm_gpu_")));
}

#[test]
fn host_ref_to_gpu_desc_has_no_duplicate_extern_symbol() {
    let mut m = build_hybrid_module();
    m.extern_globals.push(njvm_ir::ExternGlobal {
        name: "__njvm_gpu_desc_saxpy".into(),
        ty: Type::Ptr,
        mutable: false,
        size: 40,
        align: 8,
    });
    // Host function returns the address of __njvm_gpu_desc_saxpy.
    let mut get_desc = Function::new(vec![], vec![Type::Ptr], vec![]);
    get_desc.body = vec![Op::Return {
        vals: vec![Expr::ExternGlobalAddr(0)],
    }];
    let fn_idx = m.functions.len() as u32;
    m.functions.push(get_desc);
    m.exports.push(Export {
        name: "get_saxpy_desc".into(),
        kind: ExportKind::Function,
        index: fn_idx,
    });

    for (target, kind) in [
        (TargetSpec::linux_x86_64_native(), 0u8),
        (TargetSpec::windows_x86_64_aot(), 1u8),
        (TargetSpec::darwin_arm64_aot(), 2u8),
    ] {
        let art = njvm::compile_artifact_with_options(
            target,
            &m,
            OptimizationLevel::O1,
            Default::default(),
            false,
        )
        .expect("compile fat object with desc ref");

        assert!(
            !art.object
                .extern_symbols
                .iter()
                .any(|e| e.name.as_str() == "__njvm_gpu_desc_saxpy"),
            "resolved __njvm_gpu_desc_saxpy must be removed from extern_symbols"
        );
        assert!(
            art.object
                .symbols
                .iter()
                .any(|s| s.name.as_str() == "__njvm_gpu_desc_saxpy"),
            "__njvm_gpu_desc_saxpy must be defined as a Global symbol"
        );
        let obj = match kind {
            0 => aot_core::emit_elf(&art.object).expect("emit ELF"),
            1 => aot_core::emit_coff(&art.object).expect("emit COFF"),
            _ => aot_core::emit_macho(&art.object).expect("emit Mach-O"),
        };
        assert!(obj.len() > 64);
    }
}
