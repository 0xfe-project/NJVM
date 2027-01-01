mod support;

use codegen_core::{OptimizationLevel, TargetSpec};
use njvm_ir::*;
use std::fmt::Write;
use support::{Runner, LEVELS};
use tracked_alloc::{vec, Vec};
use Expr::LocalGet as get;
use Type::{Ptr, I32, I64, U32, U64};

const COMPARISONS: [(BinaryOp, &str, &str); 6] = [
    (BinaryOp::Lt, "lt", "<"),
    (BinaryOp::Le, "le", "<="),
    (BinaryOp::Gt, "gt", ">"),
    (BinaryOp::Ge, "ge", ">="),
    (BinaryOp::Eq, "eq", "=="),
    (BinaryOp::Ne, "ne", "!="),
];
const INTEGERS: [(Type, &str); 4] = [
    (I32, "int"),
    (U32, "unsigned"),
    (I64, "long long"),
    (U64, "unsigned long long"),
];
const COMPARED: [i64; 15] = [
    0,
    1,
    -1,
    4095,
    -4095,
    4096,
    -4096,
    4097,
    -4097,
    0xfff000,
    -0xfff000,
    0x1000000,
    -0x1000000,
    i32::MAX as i64,
    i32::MIN as i64,
];
const FACTORS: [i64; 12] = [
    0,
    1,
    2,
    3,
    5,
    7,
    9,
    0x10001,
    0x4000_0001,
    i32::MIN as i64 + 1,
    -1,
    i32::MIN as i64,
];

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

fn scatter(layout: TargetLayout) -> Module {
    let (to, from, count, offset, at, slot) = (0, 1, 2, 3, 4, 5);
    let i32_op = |op, lhs, rhs| Expr::binary(op, lhs, rhs, I32);
    let convert = |from, to, val: Expr| Expr::Convert {
        from,
        to,
        val: val.boxed(),
    };
    let element = |array, index| {
        let wide = convert(I32, I64, get(index));
        let bytes = Expr::binary(BinaryOp::Mul, wide, number(I64, 4), I64);
        Expr::binary(BinaryOp::Add, get(array), convert(I64, Ptr, bytes), Ptr)
    };
    let in_range = || i32_op(BinaryOp::Lt, get(at), get(count));
    let body = vec![
        set(at, number(I32, 0)),
        Op::JmpIf {
            cond: i32_op(BinaryOp::Ge, get(at), get(count)),
            target: 2,
        },
        label(1),
        set(slot, i32_op(BinaryOp::Sub, get(at), get(offset))),
        Op::Store {
            ty: MemType::I32,
            ptr: element(to, slot),
            val: i32_op(
                BinaryOp::Add,
                Expr::Load {
                    ty: MemType::I32,
                    ptr: element(from, at).boxed(),
                    offset: 0,
                    align: 4,
                },
                get(at),
            ),
            offset: 0,
            align: 4,
        },
        set(at, i32_op(BinaryOp::Add, get(at), number(I32, 1))),
        Op::JmpIf {
            cond: in_range(),
            target: 1,
        },
        label(2),
        Op::Return { vals: vec![] },
    ];
    let mut module = Module::with_target_layout(layout);
    let params = vec![Ptr, Ptr, I32, I32];
    export(&mut module, "scatter", params, vec![I32, I32], body);
    verify_module(&module).expect("a valid module");
    module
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
fn a_load_and_a_store_in_a_loop_both_scale_the_index_while_addressing() {
    let words = arm64_words(&scatter(TargetLayout::linux_arm64()));
    let count = |mask: u32, pattern: u32| words.iter().filter(|w| **w & mask == pattern).count();
    assert_eq!(count(0xffe0_fc00, 0xb860_7800), 1, "{words:08x?}");
    assert_eq!(count(0xffe0_fc00, 0xb820_7800), 1, "{words:08x?}");
}

#[test]
fn a_loop_without_calls_leaves_the_link_register_alone() {
    let words = arm64_words(&fibonacci(TargetLayout::linux_arm64()));
    let stores_link = |word: &u32| word & 0xffc0_001f == 0xf900_001e;
    assert!(!words.iter().any(stores_link), "{words:08x?}");
}

#[test]
fn a_loop_scatters_through_signed_indices_and_overlapping_arrays() {
    let driver = "
void scatter(int *, int *, int, int);
static int actual[300], expected[300];
static int check(int to, int from, int count, int offset) {
  for (int i = 0; i < 300; i++) actual[i] = expected[i] = i * 7919;
  scatter(actual + to, actual + from, count, offset);
  for (int i = 0; i < count; i++)
    expected[to + i - offset] = expected[from + i] + i;
  for (int i = 0; i < 300; i++) if (actual[i] != expected[i]) return 1;
  return 0;
}
int main(void) {
  return check(150, 20, 100, 0) | check(150, 50, 100, 40) | check(101, 100, 100, 50)
       | check(100, 101, 100, 50) | check(100, 100, 100, 100) | check(0, 0, 0, 0);
}
";
    for runner in Runner::available() {
        let module = scatter(runner.layout());
        for level in LEVELS {
            runner.run("scatter", &module, level, driver);
        }
    }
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

fn arithmetic(layout: TargetLayout) -> (Module, String) {
    let mut module = Module::with_target_layout(layout);
    let mut declarations = String::new();
    let mut checks = String::new();
    let mut add = |ty: Type, c_type: &str, name: String, op, operand: i64, c_op: &str| {
        let result = Expr::binary(op, get(0), number(ty, operand), ty);
        let returned = if c_op == "*" {
            vec![Op::Return { vals: vec![result] }]
        } else {
            vec![
                Op::JmpIf {
                    cond: result,
                    target: 1,
                },
                Op::Return {
                    vals: vec![number(ty, 0)],
                },
                label(1),
                Op::Return {
                    vals: vec![number(ty, 1)],
                },
            ]
        };
        export(&mut module, &name, vec![ty], vec![], returned);
        writeln!(declarations, "{c_type} {name}({c_type});").unwrap();
        let expected = if c_op == "*" {
            format!("({c_type})((unsigned long long)x * (unsigned long long){operand}LL)")
        } else {
            format!("({c_type})(x {c_op} ({c_type}){operand}LL)")
        };
        writeln!(
            checks,
            "    {{ {c_type} x = ({c_type})((unsigned long long){operand}LL + (unsigned long long)near[i]); if ({name}(x) != {expected}) {{ puts(\"{name}\"); failures++; }} }}
    {{ {c_type} x = ({c_type})near[i]; if ({name}(x) != {expected}) {{ puts(\"{name}\"); failures++; }} }}"
        )
        .unwrap();
    };
    for (kind, (ty, c_type)) in INTEGERS.into_iter().enumerate() {
        for (at, operand) in COMPARED.into_iter().enumerate() {
            for (op, name, c_op) in COMPARISONS {
                add(ty, c_type, format!("{name}_{kind}_{at}"), op, operand, c_op);
            }
        }
        for (at, factor) in FACTORS.into_iter().enumerate() {
            let name = format!("mul_{kind}_{at}");
            add(ty, c_type, name, BinaryOp::Mul, factor, "*");
        }
    }
    verify_module(&module).expect("a valid module");
    let driver = format!(
        "#include <stdio.h>
{declarations}int main(void) {{
  static const long long near[] = {{0, 1, -1, 4096, -4096, 1LL << 31, -(1LL << 31), 1LL << 32, 1LL << 62, 1LL << 63, 0x7fffffffffffffffLL}};
  int failures = 0;
  for (int i = 0; i < (int)(sizeof near / sizeof *near); i++) {{
{checks}  }}
  return failures != 0;
}}"
    );
    (module, driver)
}

#[test]
fn comparing_with_and_multiplying_by_constants_agrees_with_c() {
    for runner in Runner::available() {
        let (module, driver) = arithmetic(runner.layout());
        for level in LEVELS {
            runner.run("constants", &module, level, &driver);
        }
    }
}

fn single(op: BinaryOp, operand: i64) -> Module {
    let mut module = Module::with_target_layout(TargetLayout::linux_arm64());
    let value = Expr::binary(op, get(0), number(I64, operand), I64);
    let body = if op == BinaryOp::Mul {
        vec![Op::Return { vals: vec![value] }]
    } else {
        vec![
            Op::JmpIf {
                cond: value,
                target: 1,
            },
            Op::Return { vals: vec![get(0)] },
            label(1),
            Op::Return {
                vals: vec![number(I64, 1)],
            },
        ]
    };
    export(&mut module, "single", vec![I64], vec![], body);
    module
}

#[test]
fn a_constant_an_instruction_can_hold_takes_no_register() {
    let holds = |module: &Module, mask: u32, pattern: u32| {
        let words = arm64_words(module);
        assert!(
            words.iter().any(|word| word & mask == pattern),
            "{words:08x?}"
        );
    };
    holds(&single(BinaryOp::Lt, 4096), 0xffff_fc1f, 0xf140_041f);
    holds(&single(BinaryOp::Lt, -1), 0xffff_fc1f, 0xb100_041f);
    holds(&single(BinaryOp::Lt, -4096), 0xffff_fc1f, 0xb140_041f);
    holds(&single(BinaryOp::Mul, 5), 0xffe0_fc00, 0x8b00_0800);
}
