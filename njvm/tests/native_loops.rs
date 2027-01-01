mod support;

use codegen_core::{OptimizationLevel, TargetSpec};
use njvm_ir::*;
use support::{Runner, LEVELS};
use tracked_alloc::{vec, Vec};
use Expr::LocalGet as get;
use Type::{I32, I64, U32};

fn number(ty: Type, value: i64) -> Expr {
    let val = match ty {
        I32 | U32 => ConstVal::I32(value as i32),
        _ => ConstVal::I64(value),
    };
    Expr::Const { ty, val }
}

fn set(idx: u32, val: Expr) -> Op {
    Op::LocalSet { idx, val }
}

fn label(id: u32) -> Op {
    Op::Label { id, params: vec![] }
}

fn export(module: &mut Module, name: &str, params: Vec<Type>, locals: Vec<Type>, body: Vec<Op>) {
    let results = match body.last() {
        Some(Op::Return { vals }) if vals.is_empty() => vec![],
        _ => vec![params[0]],
    };
    module.exports.push(Export {
        name: name.into(),
        index: module.functions.len() as u32,
        kind: ExportKind::Function,
    });
    module.functions.push(Function {
        params,
        locals,
        results,
        body,
    });
}

fn fibonacci(layout: TargetLayout) -> Module {
    let (count, older, newer, at, sum) = (0, 1, 2, 3, 4);
    let add = |lhs, rhs| Expr::binary(BinaryOp::Add, lhs, rhs, I64);
    let compare = |op| Expr::binary(op, get(at), get(count), I64);
    let body = vec![
        set(older, number(I64, 0)),
        set(newer, number(I64, 1)),
        set(at, number(I64, 0)),
        Op::JmpIf {
            cond: compare(BinaryOp::Ge),
            target: 2,
        },
        label(1),
        set(sum, add(get(older), get(newer))),
        set(older, get(newer)),
        set(newer, get(sum)),
        set(at, add(get(at), number(I64, 1))),
        Op::JmpIf {
            cond: compare(BinaryOp::Lt),
            target: 1,
        },
        label(2),
        Op::Return {
            vals: vec![get(older)],
        },
    ];
    let mut module = Module::with_target_layout(layout);
    export(&mut module, "fibonacci", vec![I64], vec![I64; 4], body);
    verify_module(&module).expect("a valid module");
    module
}

fn arm64_words(module: &Module) -> std::vec::Vec<u32> {
    let target = TargetSpec::linux_arm64_native();
    let object = njvm::compile_with_optimization(target, module, OptimizationLevel::O2).unwrap();
    let words = object.sections[0].bytes.chunks_exact(4);
    words
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

#[test]
fn a_loop_without_calls_leaves_the_link_register_alone() {
    let words = arm64_words(&fibonacci(TargetLayout::linux_arm64()));
    let stores_link = |word: &u32| word & 0xffc0_001f == 0xf900_001e;
    assert!(!words.iter().any(stores_link), "{words:08x?}");
}

#[test]
fn a_loop_without_calls_returns_to_its_caller() {
    let driver = "
long long fibonacci(long long);
int main(void) {
  return fibonacci(0) != 0 || fibonacci(1) != 1 || fibonacci(90) != 2880067194370816120LL;
}
";
    for runner in Runner::available() {
        let module = fibonacci(runner.layout());
        for level in LEVELS {
            runner.run("fibonacci", &module, level, driver);
        }
    }
}
