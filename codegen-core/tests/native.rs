use codegen_core::{
    native::{classify, lower_block_to_ssa, Place::*},
    *,
};
use njvm_ir::{AbiType::*, *};

const SYS: TargetSpec = TargetSpec::linux_x86_64_native();
const ARM: TargetSpec = TargetSpec::linux_arm64_native();
const DARWIN: TargetSpec = TargetSpec::darwin_arm64_aot();

fn module(t: TargetSpec) -> Module {
    Module::with_target_layout(if t == SYS {
        TargetLayout::linux_x86_64()
    } else {
        TargetLayout::linux_arm64()
    })
}

fn layout(fields: &[AbiType]) -> AbiStructLayout {
    AbiStructLayout {
        size: fields.len() as u32 * 8,
        align: 8,
        fields: fields
            .iter()
            .enumerate()
            .map(|(i, &ty)| AbiField {
                ty,
                offset: i as u32 * 8,
            })
            .collect(),
    }
}

fn sig(params: &[AbiType], ret: AbiType) -> CallCSig {
    CallCSig {
        params: params.iter().copied().collect(),
        ret,
        fixed_args: None,
    }
}

#[test]
fn registers_stack_and_rollback() {
    let ls = [layout(&[I64, I64]), layout(&[F64, F64, F64, F64])];
    let pair = Struct(AbiStructId(0));
    let hfa = Struct(AbiStructId(1));
    let s = sig(&[I64, I64, I64, I64, I64, pair, Ptr], pair);
    let p = classify(SYS.abi, &ls, &s).unwrap();
    assert_eq!(p.args[5].pieces[0].place, Stack(0));
    assert_eq!(p.args[6].pieces[0].place, Gp(5));
    assert_eq!(p.result[1].place, Gp(1));
    let p = classify(ARM.abi, &ls, &sig(&[hfa, hfa, hfa, F32], hfa)).unwrap();
    assert_eq!(p.result[3].place, Fp(3));
    assert_eq!(p.args[1].pieces[3].place, Fp(7));
    assert_eq!(p.args[2].pieces[0].place, Stack(0));
    assert_eq!(p.args[3].pieces[0].place, Stack(32));
    let mut s = sig(&[F32; 10], Void);
    s.fixed_args = Some(1);
    for t in [SYS, ARM] {
        let p = classify(t.abi, &[], &s).unwrap();
        assert_eq!(p.args[8].pieces[0].bytes, 8);
        assert_eq!(p.frame, 16);
        assert_eq!(p.xmm, (t == SYS).then_some(8))
    }
}

fn aligned(align: u32, fields: &[AbiType]) -> AbiStructLayout {
    let layout = layout(fields);
    AbiStructLayout {
        size: layout.size.next_multiple_of(align),
        align,
        ..layout
    }
}

#[test]
fn darwin_ignores_the_alignment_of_a_pair_in_registers_and_of_an_hfa() {
    let ls = [aligned(16, &[I64, I64]), aligned(16, &[F64, F64])];
    let pair = Struct(AbiStructId(0));
    let hfa = Struct(AbiStructId(1));
    let in_registers = sig(&[I32, pair], Void);
    let p = classify(DARWIN.abi, &ls, &in_registers).unwrap();
    assert_eq!(p.args[1].pieces[0].place, Gp(1));
    let p = classify(ARM.abi, &ls, &in_registers).unwrap();
    assert_eq!(p.args[1].pieces[0].place, Gp(2));

    let mut on_the_stack = vec![F64; 9];
    on_the_stack.push(hfa);
    let on_the_stack = sig(&on_the_stack, Void);
    let p = classify(DARWIN.abi, &ls, &on_the_stack).unwrap();
    assert_eq!(p.args[9].pieces[0].place, Stack(8));
    let p = classify(ARM.abi, &ls, &on_the_stack).unwrap();
    assert_eq!(p.args[9].pieces[0].place, Stack(16));
}

#[test]
fn an_over_aligned_aggregate_raises_the_alignment_of_the_call() {
    let ls = [aligned(64, &[I64]), aligned(32, &[F64, F64, F64, F64])];
    let wide = Struct(AbiStructId(0));
    let hfa = Struct(AbiStructId(1));
    let on_the_stack = sig(&[F64, F64, F64, F64, F64, F64, F64, F64, F64, hfa], Void);

    let p = classify(SYS.abi, &ls, &sig(&[wide, I64], wide)).unwrap();
    assert_eq!(p.args[0].pieces[0].place, Stack(0));
    assert_eq!(p.args[1].pieces[0].place, Gp(1));
    assert_eq!((p.align, p.frame), (64, 64));
    let p = classify(SYS.abi, &ls, &on_the_stack).unwrap();
    assert_eq!(p.args[9].pieces[0].place, Stack(32));
    assert_eq!(p.align, 32);

    for target in [ARM, DARWIN] {
        let p = classify(target.abi, &ls, &sig(&[wide, I64], wide)).unwrap();
        assert_eq!(p.args[0].pieces[0].place, Gp(0));
        assert_eq!((p.args[0].copy, p.align), (Some(0), 64));
        let p = classify(target.abi, &ls, &sig(&[hfa], hfa)).unwrap();
        assert_eq!(p.args[0].pieces[3].place, Fp(3));
        assert_eq!((p.align, p.frame), (16, 0));
    }
    let p = classify(ARM.abi, &ls, &on_the_stack).unwrap();
    assert_eq!((p.args[9].pieces[0].place, p.align), (Stack(16), 16));
    let p = classify(DARWIN.abi, &ls, &on_the_stack).unwrap();
    assert_eq!((p.args[9].pieces[0].place, p.align), (Stack(8), 16));
}

#[test]
fn reject_wrong_mode_and_layout() {
    for t in [SYS, ARM] {
        let m = module(t);
        let mut sandbox = t;
        sandbox.exec_mode = ExecMode::WasmSandbox {
            memory0_is64: true,
            memory0_is_shared: false,
        };
        for wrong in [
            sandbox,
            TargetSpec::darwin_arm64_aot(),
            if t == SYS { ARM } else { SYS },
        ] {
            assert!(lower_block_to_ssa(wrong, &m, &[], &[], OptimizationLevel::O0).is_err())
        }
    }
}
