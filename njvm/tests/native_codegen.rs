mod support;

use njvm_ir::*;
use std::fmt::Write;
use support::{Runner, LEVELS};

fn list<T>(items: impl IntoIterator<Item = T>) -> tracked_alloc::Vec<T> {
    items.into_iter().collect()
}

fn constant(ty: Type, value: i64) -> Expr {
    let val = match ty {
        Type::I64 | Type::U64 => ConstVal::I64(value),
        Type::F64 => ConstVal::F64((value as f64).to_bits()),
        _ => ConstVal::I32(value as i32),
    };
    Expr::Const { ty, val }
}

fn load(ty: MemType, ptr: Expr) -> Expr {
    Expr::Load {
        ty,
        ptr: Box::new(ptr),
        offset: 0,
        align: 1,
    }
}

fn export(module: &mut Module, name: &str, function: Function) {
    module.exports.push(Export {
        name: name.into(),
        index: module.functions.len() as u32,
        kind: ExportKind::Function,
    });
    module.functions.push(function);
}

fn run_everywhere(name: &str, driver: &str, build: impl Fn(&mut Module)) {
    for runner in Runner::available() {
        let mut module = Module::with_target_layout(runner.layout());
        build(&mut module);
        for level in LEVELS {
            runner.run(name, &module, level, driver);
        }
    }
}

const ATOMIC_OPS: [(AtomicOp, &str); 9] = [
    (AtomicOp::Load, "old"),
    (AtomicOp::Store, "given"),
    (AtomicOp::Add, "old + given"),
    (AtomicOp::Sub, "old - given"),
    (AtomicOp::And, "old & given"),
    (AtomicOp::Or, "old | given"),
    (AtomicOp::Xor, "old ^ given"),
    (AtomicOp::Xchg, "given"),
    (AtomicOp::Cmpxchg, "old == given ? other : old"),
];

fn atomic_on_the_second_item(op: AtomicOp, width: u8) -> Function {
    let (items, given, other, out, old) = (0, 1, 2, 3, 4);
    let ty = if width == 8 { Type::I64 } else { Type::I32 };
    let mem = if width == 8 {
        MemType::I64
    } else {
        MemType::I32
    };
    let store = |offset, ty, local| Op::Store {
        ty,
        ptr: Expr::LocalGet(out),
        val: Expr::LocalGet(local),
        offset,
        align: 1,
    };
    let takes = |yes: bool, local| yes.then_some(Expr::LocalGet(local));
    Function {
        params: list([Type::Ptr, ty, ty, Type::Ptr]),
        locals: list([ty]),
        results: list([]),
        body: list([
            Op::Atomic {
                op,
                width,
                offset: u32::from(width),
                ptr: Some(Expr::LocalGet(items)),
                val: takes(op != AtomicOp::Load, given),
                replacement: takes(op == AtomicOp::Cmpxchg, other),
                dest: (op != AtomicOp::Store).then_some(old),
            },
            store(0, mem, old),
            store(8, mem, given),
            store(16, mem, other),
            store(24, MemType::Ptr, items),
            Op::Return { vals: list([]) },
        ]),
    }
}

#[test]
fn atomics_use_the_field_they_name_and_keep_their_operands() {
    let mut functions = Vec::new();
    let mut driver = String::from("static int failures;\n");
    let mut calls = String::new();
    for (width, item, operand) in [
        (1, "unsigned char", "unsigned"),
        (2, "unsigned short", "unsigned"),
        (4, "unsigned", "unsigned"),
        (8, "unsigned long long", "unsigned long long"),
    ] {
        for (op, expected) in ATOMIC_OPS {
            let name = format!("{op:?}_{width}");
            let seen = if op == AtomicOp::Store { "0" } else { "old" };
            writeln!(
                driver,
                "void {name}({item} *, {operand}, {operand}, unsigned long long *);
static void check_{name}({item} old, {item} given, {item} other) {{
  {item} items[] = {{0x5a, old, 0x5a}}, want = {expected};
  unsigned long long out[4] = {{0}};
  {name}(items, given, other, out);
  if (items[0] != 0x5a || items[1] != want || items[2] != 0x5a || out[0] != {seen}
      || out[1] != given || out[2] != other || out[3] != (unsigned long long)items) failures++;
}}"
            )
            .unwrap();
            for values in ["200, 100, 7", "3, 3, 250", "0, -1, -2"] {
                writeln!(calls, "  check_{name}({values});").unwrap();
            }
            functions.push((name, atomic_on_the_second_item(op, width)));
        }
    }
    writeln!(driver, "int main(void) {{\n{calls}  return failures;\n}}").unwrap();
    run_everywhere("atomics", &driver, |module| {
        for (name, function) in &functions {
            export(module, name, function.clone());
        }
    });
}

fn sums_a_constant_per_statement(statements: i64) -> Function {
    let (times, out) = (0, 1);
    let label = |id| Op::Label {
        id,
        params: tracked_alloc::Vec::new(),
    };
    let mut body = list([
        Op::JmpIf {
            cond: Expr::binary(
                BinaryOp::Eq,
                Expr::LocalGet(times),
                constant(Type::I32, 0),
                Type::I32,
            ),
            target: 2,
        },
        label(1),
    ]);
    for i in 0..statements {
        body.push(Op::Store {
            ty: MemType::F64,
            ptr: Expr::LocalGet(out),
            val: Expr::binary(
                BinaryOp::Add,
                load(MemType::F64, Expr::LocalGet(out)),
                constant(Type::F64, 1000 + i % 3),
                Type::F64,
            ),
            offset: 0,
            align: 8,
        });
    }
    body.extend([
        Op::LocalSet {
            idx: times,
            val: Expr::binary(
                BinaryOp::Sub,
                Expr::LocalGet(times),
                constant(Type::I32, 1),
                Type::I32,
            ),
        },
        Op::JmpIf {
            cond: Expr::binary(
                BinaryOp::Ne,
                Expr::LocalGet(times),
                constant(Type::I32, 0),
                Type::I32,
            ),
            target: 1,
        },
        label(2),
        Op::Return {
            vals: list([Expr::LocalGet(times)]),
        },
    ]);
    Function {
        params: list([Type::I32, Type::Ptr]),
        locals: list([]),
        results: list([Type::I32]),
        body,
    }
}

#[test]
fn branches_and_constants_reach_across_a_function_longer_than_a_megabyte() {
    let statements = 100_000;
    let mut driver = String::new();
    writeln!(
        driver,
        "int sums(int, double *);
int main(void) {{
  double skipped = 0, sum = 0, expected = 0;
  if (sums(0, &skipped) || skipped) return 1;
  for (int k = 0; k < 2; k++) for (int i = 0; i < {statements}; i++) expected += 1000 + i % 3;
  if (sums(2, &sum) || sum != expected) return 2;
  return 0;
}}"
    )
    .unwrap();
    run_everywhere("far", &driver, |module| {
        export(module, "sums", sums_a_constant_per_statement(statements));
    });
}
