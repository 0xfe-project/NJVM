mod support;

use codegen_core::TargetSpec;
use njvm_ir::*;
use std::fmt::Write;
use support::{Runner, LEVELS};
use tracked_alloc::{vec, Vec};
use Expr::LocalGet as get;
use Type::{I32, I64};

const ENTRY_COUNTS: [u32; 11] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 33, 700];
const DEFAULT_LABEL: u32 = 10_000;
const JOIN_LABEL: u32 = 10_001;

fn number(value: i32) -> Expr {
    Expr::Const {
        ty: I32,
        val: ConstVal::I32(value),
    }
}

fn label(id: u32) -> Op {
    Op::Label { id, params: vec![] }
}

fn set(idx: u32, val: Expr) -> Op {
    Op::LocalSet { idx, val }
}

fn binary(op: BinaryOp, lhs: Expr, rhs: Expr) -> Expr {
    Expr::binary(op, lhs, rhs, I32)
}

fn export(module: &mut Module, name: String, params: Vec<Type>, locals: Vec<Type>, body: Vec<Op>) {
    module.exports.push(Export {
        name: name.as_str().into(),
        index: module.functions.len() as u32,
        kind: ExportKind::Function,
    });
    module.functions.push(Function {
        params,
        locals,
        results: vec![I32],
        body,
    });
}

fn selecting_body(index: Expr, entries: u32, padding: u32) -> Vec<Op> {
    let (carried, result) = (1, 2);
    let mut body = vec![Op::BrTable {
        index,
        targets: (0..entries).collect(),
        default: DEFAULT_LABEL,
    }];
    for case in 0..entries {
        body.push(label(case));
        for step in 0..padding {
            let mixed = binary(
                BinaryOp::Xor,
                binary(
                    BinaryOp::Mul,
                    get(carried),
                    number(0x0123_4567 + step as i32),
                ),
                number(0x7654_3210 - step as i32),
            );
            body.push(set(carried, mixed));
        }
        let value = if case % 2 == 0 {
            number(1000 + case as i32)
        } else {
            binary(BinaryOp::Add, get(carried), number(case as i32))
        };
        body.push(set(result, value));
        body.push(Op::Jmp { target: JOIN_LABEL });
    }
    body.extend([
        label(DEFAULT_LABEL),
        set(result, number(-7)),
        label(JOIN_LABEL),
        Op::Return {
            vals: vec![get(result)],
        },
    ]);
    body
}

fn expectation(entries: u32, padding: u32) -> String {
    format!(
        "static int expect_{entries}(long long wide, int carried) {{
  unsigned index = (unsigned)wide;
  unsigned mixed = (unsigned)carried;
  if (index >= {entries}u) return -7;
  for (int step = 0; step < {padding}; step++)
    mixed = (mixed * (0x01234567u + step)) ^ (0x76543210u - step);
  return index % 2 == 0 ? 1000 + (int)index : (int)(mixed + index);
}}
int narrow_{entries}(long long, int);
int wide_{entries}(long long, int);
"
    )
}

fn driver(entry_counts: &[u32], padding: u32) -> String {
    let mut driver = String::from("#include <stdio.h>\n");
    let mut checks = String::new();
    for &entries in entry_counts {
        driver += &expectation(entries, padding);
        for function in ["narrow", "wide"] {
            writeln!(
                checks,
                "  for (int i = 0; i < count; i++) for (long long near = -3; near <= {entries} + 3; near++) {{
    long long index = bases[i] + near;
    int got = {function}_{entries}(index, 41), want = expect_{entries}(index, 41);
    if (got != want) {{ printf(\"{function}_{entries}(%llx) = %d, not %d\\n\", index, got, want); failures++; }}
  }}"
            )
            .unwrap();
        }
    }
    writeln!(
        driver,
        "int main(void) {{
  static const long long bases[] = {{0, 1LL << 31, -(1LL << 31), 1LL << 32, -(1LL << 32), 1LL << 62, 0x7fffffff00000000LL, 64, 4096, 65536}};
  int count = sizeof bases / sizeof *bases, failures = 0;
{checks}  return failures != 0;
}}"
    )
    .unwrap();
    driver
}

fn module_of_tables(runner: Runner, entry_counts: &[u32], padding: u32) -> Module {
    let mut module = Module::with_target_layout(runner.layout());
    for &entries in entry_counts {
        export(
            &mut module,
            format!("narrow_{entries}"),
            vec![I32, I32],
            vec![I32],
            selecting_body(get(0), entries, padding),
        );
        let truncated = Expr::Convert {
            from: I64,
            to: I32,
            val: get(0).boxed(),
        };
        export(
            &mut module,
            format!("wide_{entries}"),
            vec![I64, I32],
            vec![I32],
            selecting_body(truncated, entries, padding),
        );
    }
    verify_module(&module).expect("a valid module");
    module
}

#[test]
fn every_index_reaches_its_own_entry_or_the_default() {
    let driver = driver(&ENTRY_COUNTS, 0);
    for runner in Runner::available() {
        let module = module_of_tables(runner, &ENTRY_COUNTS, 0);
        for level in LEVELS {
            runner.run("tables", &module, level, &driver);
        }
    }
}

#[test]
fn dispatch_does_not_compare_the_index_with_every_case() {
    const JE_REL32: [u8; 2] = [0x0f, 0x84];
    let count_arm64 = |text: &[u8]| {
        let (words, _) = text.as_chunks();
        words
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .filter(|word| word & 0xff00_001f == 0x5400_0000)
            .count()
    };
    let count_x86_64 = |text: &[u8]| text.windows(2).filter(|pair| *pair == JE_REL32).count();
    for (layout, target) in [
        (
            TargetLayout::linux_x86_64(),
            TargetSpec::linux_x86_64_native(),
        ),
        (
            TargetLayout::linux_arm64(),
            TargetSpec::linux_arm64_native(),
        ),
    ] {
        let mut module = Module::with_target_layout(layout);
        export(
            &mut module,
            "select".into(),
            vec![I32, I32],
            vec![I32],
            selecting_body(get(0), 700, 0),
        );
        for level in LEVELS {
            let object = njvm::compile_with_optimization(target, &module, level).unwrap();
            let text = &object.sections[0].bytes;
            let equality_branches = if target == TargetSpec::linux_arm64_native() {
                count_arm64(text)
            } else {
                count_x86_64(text)
            };
            assert!(
                equality_branches < 10,
                "{target:?} {level:?}: {equality_branches}"
            );
        }
    }
}

#[cfg(all(
    feature = "jit",
    any(all(target_os = "macos", target_arch = "aarch64"), target_os = "linux")
))]
#[test]
fn a_table_works_in_code_loaded_into_this_process() {
    use jit_core::{dlsym::HostProcess, LoadedArtifact};
    let module = module_of_tables(Runner::Host, &[33], 0);
    for level in LEVELS {
        let artifact = njvm::compile_artifact(Runner::Host.target(), &module, level, None).unwrap();
        let loaded = LoadedArtifact::load(&artifact, &HostProcess::open().unwrap()).unwrap();
        let address = loaded.symbol_addr("wide_33").unwrap();
        let select: extern "C" fn(i64, i32) -> i32 = unsafe { core::mem::transmute(address) };
        for index in -3i64..40 {
            for high_bits in [0, 1 << 32, i64::MIN] {
                let expected = match index {
                    0..33 if index % 2 == 0 => 1000 + index as i32,
                    0..33 => 41 + index as i32,
                    _ => -7,
                };
                assert_eq!(select(index ^ high_bits, 41), expected);
            }
        }
    }
}

#[test]
fn a_table_reaches_entries_beyond_conditional_branch_range() {
    const ENTRIES: [u32; 2] = [3, 24];
    const PADDING: u32 = 9000;
    const CONDITIONAL_BRANCH_RANGE: usize = 1 << 20;
    let driver = driver(&ENTRIES, PADDING);
    for runner in Runner::available() {
        let module = module_of_tables(runner, &ENTRIES, PADDING);
        for level in LEVELS {
            let object = runner
                .compile(&module, level)
                .expect("compile a large table");
            assert!(object.len() > 2 * CONDITIONAL_BRANCH_RANGE);
            runner.run_object("far-tables", &object, level, &driver);
        }
    }
}

#[test]
fn a_table_inside_a_loop_keeps_the_values_carried_around_it() {
    let (code, length, sum, at) = (0, 1, 2, 3);
    let (head, next, done) = (100, 101, 102);
    let opcode = Expr::Load {
        ty: MemType::U8,
        ptr: Expr::binary(
            BinaryOp::Add,
            get(code),
            Expr::Convert {
                from: I32,
                to: Type::Ptr,
                val: get(at).boxed(),
            },
            Type::Ptr,
        )
        .boxed(),
        offset: 0,
        align: 0,
    };
    let step = |op, operand: Expr| set(sum, binary(op, get(sum), operand));
    let steps = [
        step(BinaryOp::Add, get(at)),
        step(BinaryOp::Mul, number(3)),
        step(BinaryOp::Xor, get(length)),
        step(BinaryOp::Sub, number(11)),
        step(BinaryOp::Or, number(5)),
        step(BinaryOp::And, number(0x00ff_ffff)),
    ];
    let mut body = vec![
        set(sum, number(1)),
        set(at, number(0)),
        label(head),
        Op::JmpIf {
            cond: binary(BinaryOp::Ge, get(at), get(length)),
            target: done,
        },
        Op::BrTable {
            index: Expr::Convert {
                from: Type::U8,
                to: I32,
                val: opcode.boxed(),
            },
            targets: (0..steps.len() as u32).collect(),
            default: next,
        },
    ];
    for (case, step) in steps.into_iter().enumerate() {
        body.extend([label(case as u32), step, Op::Jmp { target: next }]);
    }
    body.extend([
        label(next),
        set(at, binary(BinaryOp::Add, get(at), number(1))),
        Op::Jmp { target: head },
        label(done),
        Op::Return {
            vals: vec![get(sum)],
        },
    ]);
    let driver = "
int interpret(const unsigned char *, int);
static int expected(const unsigned char *code, int length) {
  unsigned sum = 1;
  for (int at = 0; at < length; at++) switch (code[at]) {
    case 0: sum += at; break;
    case 1: sum *= 3; break;
    case 2: sum ^= length; break;
    case 3: sum -= 11; break;
    case 4: sum |= 5; break;
    case 5: sum &= 0xffffff; break;
  }
  return sum;
}
int main(void) {
  unsigned char code[500];
  unsigned random = 1;
  for (int at = 0; at < 500; at++) {
    random = random * 1103515245 + 12345;
    code[at] = (random >> 16) % 8 == 7 ? 255 : (random >> 16) % 8;
  }
  for (int length = 0; length <= 500; length++)
    if (interpret(code, length) != expected(code, length)) return 1;
  return 0;
}
";
    for runner in Runner::available() {
        let mut module = Module::with_target_layout(runner.layout());
        export(
            &mut module,
            "interpret".into(),
            vec![Type::Ptr, I32],
            vec![I32, I32],
            body.clone(),
        );
        verify_module(&module).expect("a valid module");
        for level in LEVELS {
            runner.run("looping-table", &module, level, driver);
        }
    }
}

fn table_with_holes(layout: TargetLayout, stride: u32) -> Module {
    const CASES: u32 = 40;
    let mut body = selecting_body(get(0), CASES, 1);
    let holes = (0..CASES * stride).map(|index| {
        if index % stride == 0 {
            index / stride
        } else {
            JOIN_LABEL
        }
    });
    body[0] = Op::BrTable {
        index: get(0),
        targets: holes.collect(),
        default: JOIN_LABEL,
    };
    let (carried, result) = (1, 2);
    body.insert(0, set(result, get(carried)));
    let mut module = Module::with_target_layout(layout);
    export(
        &mut module,
        "select".into(),
        vec![I32, I32],
        vec![I32],
        body,
    );
    verify_module(&module).expect("a valid module");
    module
}

#[test]
fn entries_that_share_a_target_reach_it() {
    let driver = "
int select(unsigned, int);
int main(void) {
  for (unsigned index = 0; index < 300; index++) {
    unsigned at = index / 5, mixed = (41u * 0x01234567u) ^ 0x76543210u;
    int want = index % 5 || at >= 40 ? 41 : at % 2 ? (int)(mixed + at) : 1000 + (int)at;
    if (select(index, 41) != want) return 1;
  }
  return select(-1, 41) != 41 || select(1u << 31, 41) != 41;
}
";
    for runner in Runner::available() {
        let module = table_with_holes(runner.layout(), 5);
        for level in LEVELS {
            runner.run("holes", &module, level, driver);
        }
    }
}

#[test]
fn an_entry_that_shares_a_target_costs_only_its_offset() {
    for (layout, target) in [
        (
            TargetLayout::linux_x86_64(),
            TargetSpec::linux_x86_64_native(),
        ),
        (
            TargetLayout::linux_arm64(),
            TargetSpec::linux_arm64_native(),
        ),
    ] {
        for level in LEVELS {
            let size = |stride| {
                let module = table_with_holes(layout, stride);
                let object = njvm::compile_with_optimization(target, &module, level).unwrap();
                object.sections[0].bytes.len()
            };
            let (few, many) = (size(2), size(12));
            assert!(
                many - few <= 40 * 10 * 4 + 64,
                "{target:?} {level:?}: {few} {many}"
            );
        }
    }
}
