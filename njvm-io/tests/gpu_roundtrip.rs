//! Roundtrip and verifier tests for GPU/SIMT primitives in `.nir` v1.

use njvm_io::wire::{
    decode_gpu_barrier_kind, decode_gpu_builtin, decode_gpu_scope, encode_gpu_barrier_kind,
    encode_gpu_builtin, encode_gpu_scope, SEC_GPU_META,
};
use njvm_io::{decode_module_header, read_module, write_module};
use njvm_ir::{
    AtomicOp, BinaryOp, ConstVal, Expr, Function, GpuBarrierKind, GpuBuiltin, GpuKernel, GpuScope,
    GpuSharedVar, MemType, Module, Op, TargetLayout, Type,
};

#[test]
fn gpu_wire_enum_roundtrip() {
    let builtins = [
        GpuBuiltin::GlobalInvocationIdX,
        GpuBuiltin::GlobalInvocationIdY,
        GpuBuiltin::GlobalInvocationIdZ,
        GpuBuiltin::LocalInvocationIdX,
        GpuBuiltin::LocalInvocationIdY,
        GpuBuiltin::LocalInvocationIdZ,
        GpuBuiltin::WorkgroupIdX,
        GpuBuiltin::WorkgroupIdY,
        GpuBuiltin::WorkgroupIdZ,
        GpuBuiltin::WorkgroupSizeX,
        GpuBuiltin::WorkgroupSizeY,
        GpuBuiltin::WorkgroupSizeZ,
        GpuBuiltin::NumWorkgroupsX,
        GpuBuiltin::NumWorkgroupsY,
        GpuBuiltin::NumWorkgroupsZ,
        GpuBuiltin::SubgroupId,
        GpuBuiltin::SubgroupLocalInvocationId,
        GpuBuiltin::SubgroupSize,
    ];
    for (i, &b) in builtins.iter().enumerate() {
        let enc = encode_gpu_builtin(b);
        assert_eq!(enc, i as u32);
        assert_eq!(decode_gpu_builtin(enc), Some(b));
    }
    assert_eq!(decode_gpu_builtin(99), None);

    for (i, &s) in [GpuScope::Workgroup, GpuScope::Subgroup, GpuScope::Device]
        .iter()
        .enumerate()
    {
        let enc = encode_gpu_scope(s);
        assert_eq!(enc, i as u32);
        assert_eq!(decode_gpu_scope(enc), Some(s));
    }
    assert_eq!(decode_gpu_scope(99), None);

    for (i, &k) in [GpuBarrierKind::Control, GpuBarrierKind::Memory]
        .iter()
        .enumerate()
    {
        let enc = encode_gpu_barrier_kind(k);
        assert_eq!(enc, i as u32);
        assert_eq!(decode_gpu_barrier_kind(enc), Some(k));
    }
    assert_eq!(decode_gpu_barrier_kind(99), None);
}

#[test]
fn gpu_module_roundtrip_and_verify() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.gpu_shared_vars.push(GpuSharedVar {
        name: "sdata".into(),
        elem_ty: Type::U32,
        elem_count: 64,
        align: 4,
    });
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "reduce_kernel".into(),
        workgroup_size: [64, 1, 1],
    });

    // params: (out_ptr: Ptr)
    let mut f = Function::new(vec![Type::Ptr], vec![], vec![Type::U32, Type::Ptr]);
    f.body = vec![
        Op::LocalSet {
            idx: 1,
            val: Expr::GpuBuiltin(GpuBuiltin::LocalInvocationIdX),
        },
        Op::LocalSet {
            idx: 2,
            val: Expr::GpuSharedAddr(0),
        },
        Op::Store {
            ty: MemType::I32,
            ptr: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(2),
                Expr::Convert {
                    from: Type::U32,
                    to: Type::Ptr,
                    val: Expr::binary(
                        BinaryOp::Mul,
                        Expr::LocalGet(1),
                        Expr::Const {
                            ty: Type::U32,
                            val: ConstVal::I32(4),
                        },
                        Type::U32,
                    )
                    .boxed(),
                },
                Type::Ptr,
            ),
            val: Expr::GpuBuiltin(GpuBuiltin::GlobalInvocationIdX),
            offset: 0,
            align: 4,
        },
        Op::GpuBarrier {
            kind: GpuBarrierKind::Control,
            scope: GpuScope::Workgroup,
        },
        Op::GpuBarrier {
            kind: GpuBarrierKind::Memory,
            scope: GpuScope::Subgroup,
        },
        Op::Atomic {
            op: AtomicOp::Add,
            width: 4,
            offset: 0,
            ptr: Some(Expr::LocalGet(0)),
            val: Some(Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(1),
            }),
            replacement: None,
            dest: None,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(f);

    let bytes = write_module(&m);
    let hdr = decode_module_header(&bytes).expect("header");
    assert!(hdr.find_section(SEC_GPU_META).is_some());

    let decoded = read_module(&bytes).expect("decode + verify");
    assert_eq!(decoded, m);
}

#[test]
fn gpu_verifier_rejects_invalid_metadata() {
    let mut m = Module::with_target_layout(TargetLayout::gpu64());
    m.functions.push(Function::new(vec![], vec![], vec![]));
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "bad_wg".into(),
        workgroup_size: [64, 0, 1],
    });
    assert!(njvm_ir::verify_module(&m).is_err());

    m.gpu_kernels[0].workgroup_size = [64, 1, 1];
    m.functions[0].body.push(Op::Drop {
        val: Expr::GpuSharedAddr(0),
    });
    assert!(njvm_ir::verify_module(&m).is_err());
}
