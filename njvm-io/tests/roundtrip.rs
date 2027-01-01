//! Round-trip: write -> read reconstructs an equal module, the verifier
//! accepts every good fixture, and the dump is stable across two runs.

mod common;

use njvm_io::{dump::dump_module, read_module, write_module, FORMAT_VERSION};

#[test]
fn write_then_read_is_identity() {
    for (name, module) in common::all() {
        let bytes = write_module(&module);
        let back = read_module(&bytes).unwrap_or_else(|e| panic!("{name}: read failed: {e}"));
        assert_eq!(back, module, "{name}: round-trip changed the module");
    }
}

#[test]
fn write_is_deterministic() {
    for (name, module) in common::all() {
        let a = write_module(&module);
        let b = write_module(&module);
        assert_eq!(a, b, "{name}: write is not byte-stable");
    }
}

#[test]
fn dump_is_deterministic() {
    for (name, module) in common::all() {
        let a = dump_module(&module, FORMAT_VERSION);
        let b = dump_module(&module, FORMAT_VERSION);
        assert_eq!(a, b, "{name}: dump is not stable");
    }
}

#[test]
fn dump_round_trips_through_bytes() {
    // Dumping the module and dumping the module read back from bytes agree:
    // the text is a function of the module alone.
    for (name, module) in common::all() {
        let bytes = write_module(&module);
        let back = read_module(&bytes).unwrap();
        assert_eq!(
            dump_module(&module, FORMAT_VERSION),
            dump_module(&back, FORMAT_VERSION),
            "{name}: dump differs after a round-trip"
        );
    }
}

#[test]
fn extern_func_noreturn_roundtrip_and_dump() {
    use njvm_link::{AbiType, CallCSig, ExternFunc, ModuleBuilder, TargetLayout};

    let mut mb = ModuleBuilder::with_target_layout(TargetLayout::linux_x86_64());
    let sig = mb.add_call_c_sig(CallCSig {
        params: vec![],
        ret: AbiType::Void,
        fixed_args: None,
    });
    mb.add_extern_func(ExternFunc {
        name: "normal_fn".into(),
        sig,
        noreturn: false,
    });
    mb.add_extern_func(ExternFunc {
        name: "fatal_fn".into(),
        sig,
        noreturn: true,
    });
    let m = mb.build();

    let bytes = write_module(&m);
    let back = read_module(&bytes).expect("read_module");
    assert_eq!(back, m);
    assert!(!back.extern_funcs[0].noreturn);
    assert!(back.extern_funcs[1].noreturn);

    let text = dump_module(&back, FORMAT_VERSION);
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    assert!(
        lines
            .iter()
            .any(|l| *l == r#"extern_func 0 "normal_fn": sig 0"#),
        "{text}"
    );
    assert!(
        lines
            .iter()
            .any(|l| *l == r#"extern_func 1 "fatal_fn": sig 0 noreturn"#),
        "{text}"
    );
}

#[test]
fn volatile_load_store_roundtrip_and_dump() {
    use njvm_link::{ConstVal, Expr, Function, MemType, ModuleBuilder, Op, TargetLayout, Type};

    let mut mb = ModuleBuilder::with_target_layout(TargetLayout::linux_x86_64());
    let mut f = Function::new(vec![Type::Ptr], vec![Type::I32], vec![Type::I32]);
    f.body = vec![
        Op::VolatileStore {
            ptr: Expr::LocalGet(0),
            ty: MemType::I32,
            val: Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(42),
            },
        },
        Op::VolatileLoad {
            ptr: Expr::LocalGet(0),
            ty: MemType::I32,
            dst: 1,
        },
        Op::Return {
            vals: vec![Expr::LocalGet(1)],
        },
    ];
    mb.add_function(f);
    let m = mb.build();
    njvm_ir::verify_module(&m).expect("verify volatile module");

    let bytes = write_module(&m);
    let back = read_module(&bytes).expect("read_module");
    assert_eq!(back, m);
    njvm_ir::verify_module(&back).expect("verify roundtripped volatile module");

    let text = dump_module(&back, FORMAT_VERSION);
    assert!(text.contains("volatile.store i32"), "{text}");
    assert!(text.contains("volatile.load i32 -> local.1"), "{text}");
}

#[test]
fn roundtrip_and_dump_alloca_stack_ops() {
    use njvm_link::{Expr, Function, ModuleBuilder, Op, TargetLayout, Type};
    let mut mb = ModuleBuilder::with_target_layout(TargetLayout::linux_x86_64());
    let mut f = Function::new(vec![Type::I64], vec![Type::Ptr], vec![Type::Ptr, Type::Ptr]);
    f.body = vec![
        Op::StackSave { dst: 1 },
        Op::Alloca {
            size: Expr::LocalGet(0),
            align: 64,
            dst: 2,
        },
        Op::StackRestore {
            ptr: Expr::LocalGet(1),
        },
        Op::Return {
            vals: vec![Expr::LocalGet(2)],
        },
    ];
    mb.add_function(f);
    let m = mb.build();
    njvm_ir::verify_module(&m).expect("verify alloca module");

    let bytes = write_module(&m);
    let back = read_module(&bytes).expect("read_module");
    assert_eq!(back, m);
    njvm_ir::verify_module(&back).expect("verify roundtripped alloca module");

    let text = dump_module(&back, FORMAT_VERSION);
    assert!(text.contains("stack.save -> local.1"), "{text}");
    assert!(text.contains("alloca align=64 -> local.2"), "{text}");
    assert!(text.contains("stack.restore"), "{text}");
}
