mod support;

use njvm_ir::*;
use std::fmt::Write;
use support::{Runner, LEVELS};

const OPS: [(OverflowOp, &str); 3] = [
    (OverflowOp::Add, "add"),
    (OverflowOp::Sub, "sub"),
    (OverflowOp::Mul, "mul"),
];
const TYPES: [(Type, &str, &str); 4] = [
    (Type::I32, "i32", "int"),
    (Type::U32, "u32", "unsigned"),
    (Type::I64, "i64", "long long"),
    (Type::U64, "u64", "unsigned long long"),
];
const CONSTANTS: [i64; 12] = [
    0,
    1,
    -1,
    2,
    7,
    -5,
    4095,
    -4096,
    i32::MAX as i64,
    i32::MIN as i64,
    i64::MAX,
    i64::MIN,
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Use {
    Branch,
    NegatedBranch,
    Value,
    BranchAndValue,
}

const USES: [Use; 4] = [
    Use::Branch,
    Use::NegatedBranch,
    Use::Value,
    Use::BranchAndValue,
];

fn list<T>(items: impl IntoIterator<Item = T>) -> tracked_alloc::Vec<T> {
    items.into_iter().collect()
}

fn constant(ty: Type, value: i64) -> Expr {
    let val = match ty {
        Type::I32 | Type::U32 => ConstVal::I32(value as i32),
        _ => ConstVal::I64(value),
    };
    Expr::Const { ty, val }
}

fn checked(op: OverflowOp, ty: Type, lhs: Expr, rhs: Expr, usage: Use) -> Function {
    let (out, value, overflowed) = (2, 3, 4);
    let store = |val| Op::Store {
        ty: match ty {
            Type::I32 | Type::U32 => MemType::I32,
            _ => MemType::I64,
        },
        ptr: Expr::LocalGet(out),
        val,
        offset: 0,
        align: 4,
    };
    let give = |val| Op::Return { vals: list([val]) };
    let flag = Expr::LocalGet(overflowed);
    let unsigned_flag = constant(Type::I32, 0);
    let mut body = list([Op::OverflowArith {
        op,
        ty,
        lhs,
        rhs,
        value,
        overflowed,
    }]);
    let label = Op::Label {
        id: 1,
        params: tracked_alloc::Vec::new(),
    };
    match usage {
        Use::Value => body.extend([store(Expr::LocalGet(value)), give(flag)]),
        Use::Branch | Use::BranchAndValue => {
            let taken = if usage == Use::Branch {
                constant(Type::I32, 1)
            } else {
                flag.clone()
            };
            body.extend([
                Op::JmpIf {
                    cond: flag,
                    target: 1,
                },
                store(Expr::LocalGet(value)),
                give(unsigned_flag),
                label,
                store(Expr::LocalGet(value)),
                give(taken),
            ]);
        }
        Use::NegatedBranch => body.extend([
            Op::JmpIf {
                cond: Expr::binary(BinaryOp::Eq, flag, unsigned_flag.clone(), Type::I32),
                target: 1,
            },
            store(Expr::LocalGet(value)),
            give(constant(Type::I32, 1)),
            label,
            store(Expr::LocalGet(value)),
            give(unsigned_flag),
        ]),
    }
    Function {
        params: list([ty, ty, Type::Ptr]),
        locals: list([ty, Type::I32]),
        results: list([Type::I32]),
        body,
    }
}

#[test]
fn overflow_arithmetic_matches_the_c_builtins() {
    for runner in Runner::available() {
        let mut module = Module::with_target_layout(runner.layout());
        let mut driver = String::from(
            "#include <stdio.h>
static int failures;
static const long long edges[] = {0, 1, -1, 2, -2, 3, 7, -5, 46340, 46341, 65535, 65536, -65536,
  0x7fffffff, 0x7ffffffe, -0x7fffffff - 1, 0x80000000ll, 0xffffffffll, 0x100000000ll, 3037000499ll,
  3037000500ll, 0x7fffffffffffffffll, 0x7ffffffffffffffell, -0x7fffffffffffffffll - 1,
  -0x7fffffffffffffffll};
enum { COUNT = sizeof edges / sizeof *edges };
",
        );
        let mut calls = String::new();
        let mut add = |name: String, op: &str, c_type: &str, fixed: [Option<i64>; 2], f| {
            module.exports.push(Export {
                name: name.as_str().into(),
                index: module.functions.len() as u32,
                kind: ExportKind::Function,
            });
            module.functions.push(f);
            writeln!(driver, "int {name}({c_type}, {c_type}, {c_type} *);").unwrap();
            let operand = |position: usize, name: &str| match fixed[position] {
                Some(value) => format!("({c_type}){value:#x}ull"),
                None => format!("({c_type})edges[{name}]"),
            };
            let count = |position: usize| match fixed[position] {
                Some(_) => "1",
                None => "COUNT",
            };
            writeln!(
                calls,
                "  for (int i = 0; i < {}; i++) for (int j = 0; j < {}; j++) {{
    {c_type} a = {}, b = {}, got = 0, want;
    int overflowed = __builtin_{op}_overflow(a, b, &want);
    if ({name}(a, b, &got) != overflowed || got != want) {{
      failures++; printf(\"{name} %lld %lld\\n\", (long long)a, (long long)b);
    }}
  }}",
                count(0),
                count(1),
                operand(0, "i"),
                operand(1, "j")
            )
            .unwrap();
        };
        let (left, right) = (Expr::LocalGet(0), Expr::LocalGet(1));
        for (op, op_name) in OPS {
            for (ty, ty_name, c_type) in TYPES {
                for usage in USES {
                    let name = format!("{op_name}_{ty_name}_{usage:?}");
                    let function = checked(op, ty, left.clone(), right.clone(), usage);
                    add(name, op_name, c_type, [None, None], function);
                    if usage == Use::Value {
                        for (i, a) in CONSTANTS.into_iter().enumerate() {
                            for (j, b) in CONSTANTS.into_iter().enumerate().skip(i % 5).step_by(5) {
                                let name = format!("{op_name}_{ty_name}_constants_{i}_{j}");
                                let (lhs, rhs) = (constant(ty, a), constant(ty, b));
                                let function = checked(op, ty, lhs, rhs, usage);
                                add(name, op_name, c_type, [Some(a), Some(b)], function);
                            }
                        }
                    }
                    if usage == Use::NegatedBranch || usage == Use::BranchAndValue {
                        continue;
                    }
                    for (index, value) in CONSTANTS.into_iter().enumerate() {
                        let fixed = constant(ty, value);
                        let name = format!("{op_name}_{ty_name}_{usage:?}_rhs{index}");
                        let function = checked(op, ty, left.clone(), fixed.clone(), usage);
                        add(name, op_name, c_type, [None, Some(value)], function);
                        let name = format!("{op_name}_{ty_name}_{usage:?}_lhs{index}");
                        let function = checked(op, ty, fixed, right.clone(), usage);
                        add(name, op_name, c_type, [Some(value), None], function);
                    }
                }
            }
        }
        writeln!(
            driver,
            "int main(void) {{\n{calls}  return failures != 0;\n}}"
        )
        .unwrap();
        verify_module(&module).unwrap();
        let mut expanded = module.clone();
        overflow::expand_module(&mut expanded);
        runner.run("overflow-expanded", &expanded, LEVELS[2], &driver);
        for level in LEVELS {
            runner.run("overflow", &module, level, &driver);
        }
    }
}

#[test]
fn a_branch_on_overflow_reads_the_flags_of_the_arithmetic() {
    use codegen_core::{OptimizationLevel, TargetSpec};
    for usage in [Use::Branch, Use::NegatedBranch] {
        let compile = |layout, target| -> Vec<u8> {
            let mut module = Module::with_target_layout(layout);
            let (left, right) = (Expr::LocalGet(0), Expr::LocalGet(1));
            let function = checked(OverflowOp::Add, Type::I64, left, right, usage);
            module.functions.push(function);
            let object =
                njvm::compile_with_optimization(target, &module, OptimizationLevel::O2).unwrap();
            object.sections[0].bytes.to_vec()
        };
        let arm64 = compile(
            TargetLayout::linux_arm64(),
            TargetSpec::linux_arm64_native(),
        );
        let words: Vec<u32> = arm64
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let is_adds = |word: u32| word & 0xffe0_fc00 == 0xab00_0000;
        let is_overflow_branch = |word: u32| word & 0xff00_001e == 0x5400_0006;
        assert!(
            words
                .windows(2)
                .any(|pair| is_adds(pair[0]) && is_overflow_branch(pair[1])),
            "{usage:?}: {words:08x?}"
        );
        let x86_64 = compile(
            TargetLayout::linux_x86_64(),
            TargetSpec::linux_x86_64_native(),
        );
        let contains = |code: [u8; 2]| x86_64.windows(2).any(|pair| pair == code);
        assert!(
            contains([0x0f, 0x80]) || contains([0x0f, 0x81]),
            "{usage:?}: {x86_64:02x?}"
        );
        assert!(!contains([0x0f, 0x90]), "{usage:?}: {x86_64:02x?}");
    }
}
