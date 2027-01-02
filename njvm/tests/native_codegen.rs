mod support;

use codegen_core::TargetSpec;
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

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn atomic_pair(op: AtomicOp) -> Function {
    let (object, value, replacement, exchanged) = (0, 1, 2, 3);
    let exchanges = op == AtomicOp::Cmpxchg;
    Function {
        params: list([Type::Ptr, Type::Ptr, Type::Ptr]),
        locals: list([Type::I32]),
        results: list([Type::I32]),
        body: list([
            Op::Atomic {
                op,
                width: 16,
                offset: 16,
                ptr: Some(Expr::LocalGet(object)),
                val: Some(Expr::LocalGet(value)),
                replacement: exchanges.then_some(Expr::LocalGet(replacement)),
                dest: exchanges.then_some(exchanged),
            },
            Op::Return {
                vals: list([Expr::LocalGet(exchanged)]),
            },
        ]),
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const PAIR_DRIVER: &str = "#include <pthread.h>
typedef struct { _Alignas(16) unsigned long long low; unsigned long long high; } Pair;
int pair_load(Pair *, Pair *, void *), pair_store(Pair *, Pair *, void *);
int pair_exchange(Pair *, Pair *, Pair *);
static _Atomic Pair items[2];
enum { ROUNDS = 100000 };
static int torn;
static void *ours(void *unused) {
  Pair seen;
  for (int i = 0; i < ROUNDS; i++) {
    pair_load((Pair *)items, &seen, 0);
    Pair next;
    do {
      if (seen.high != ~seen.low) torn++;
      next = (Pair){seen.low + 1, ~(seen.low + 1)};
    } while (!pair_exchange((Pair *)items, &seen, &next));
  }
  return 0;
}
static void *theirs(void *unused) {
  Pair seen = __c11_atomic_load(&items[1], 5), next;
  for (int i = 0; i < ROUNDS; i++)
    do {
      if (seen.high != ~seen.low) torn++;
      next = (Pair){seen.low + 1, ~(seen.low + 1)};
    } while (!__c11_atomic_compare_exchange_strong(&items[1], &seen, next, 5, 5));
  return 0;
}
int main(void) {
  Pair zero = {0, ~0ull}, seen;
  pair_store((Pair *)items, &zero, 0);
  pthread_t threads[4];
  for (int i = 0; i < 4; i++) pthread_create(&threads[i], 0, i % 2 ? ours : theirs, 0);
  for (int i = 0; i < 4; i++) pthread_join(threads[i], 0);
  pair_load((Pair *)items, &seen, 0);
  if (torn || seen.low != 4 * ROUNDS || seen.high != ~seen.low) return 1;
  Pair half = {seen.low, 0};
  if (pair_exchange((Pair *)items, &half, &zero) || half.high != seen.high) return 2;
  return 0;
}";

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn sixteen_byte_atomics_work_with_those_of_the_c_compiler() {
    let functions = [
        ("pair_load", AtomicOp::Load),
        ("pair_store", AtomicOp::Store),
        ("pair_exchange", AtomicOp::Cmpxchg),
    ];
    for runner in Runner::available() {
        let mut module = Module::with_target_layout(runner.layout());
        for (name, op) in functions {
            export(&mut module, name, atomic_pair(op));
        }
        for level in LEVELS {
            if runner.target() == TargetSpec::darwin_arm64_aot() {
                runner.run("atomic-pairs", &module, level, PAIR_DRIVER);
            } else {
                let error = runner.compile(&module, level).unwrap_err();
                assert!(error.message.contains("AtomicWidth"), "{error:?}");
            }
        }
    }
}

fn passes_on(module: &mut Module, layout: AbiStructLayout, leading: usize, name: &str) {
    let aggregate = AbiType::Struct(AbiStructId(module.abi_structs.len() as u32));
    module.abi_structs.push(layout);
    let mut params = vec![AbiType::F64; leading];
    params.extend([aggregate, AbiType::I32]);
    let sig = CallCSig {
        params: list(params),
        ret: aggregate,
        fixed_args: None,
    };
    let signature = module.call_c_sigs.len() as u32;
    module.call_c_sigs.push(sig);
    let func_idx = module.extern_funcs.len() as u32;
    module.extern_funcs.push(ExternFunc {
        name: format!("host_{name}").as_str().into(),
        sig: signature,
        noreturn: false,
    });
    let mut args: Vec<Expr> = (0..leading)
        .map(|index| constant(Type::F64, index as i64))
        .collect();
    args.extend([Expr::LocalGet(1), constant(Type::I32, 7)]);
    export(
        module,
        &format!("pass_{name}"),
        Function {
            params: list([Type::Ptr, Type::Ptr]),
            locals: list([]),
            results: list([]),
            body: list([
                Op::CallC {
                    func_idx,
                    sig_override: None,
                    args: list(args),
                    sret_dst: Some(Expr::LocalGet(0)),
                    ret_local: None,
                },
                Op::Return { vals: list([]) },
            ]),
        },
    );
}

#[test]
fn aggregates_aligned_above_sixteen_bytes_reach_the_c_compiler() {
    let mut driver = String::new();
    let mut checks = String::new();
    let mut shapes = Vec::new();
    for (element, c_name, kind) in [
        (AbiType::I64, "long long", "words"),
        (AbiType::F64, "double", "doubles"),
    ] {
        for align in [32, 128] {
            for leading in [0, 9] {
                let name = format!("{kind}_{align}_{leading}");
                let doubles: String = (0..leading).map(|i| format!("double a{i}, ")).collect();
                let arrived: String = (0..leading).map(|i| format!(" || a{i} != {i}")).collect();
                let count = align / 8;
                writeln!(
                    driver,
                    "typedef struct {{ _Alignas({align}) {c_name} v[{count}]; }} T_{name};
void pass_{name}(T_{name} *, T_{name} *);
static int failed_{name} = 1;
T_{name} host_{name}({doubles}T_{name} t, int last) {{
  unsigned long address = (unsigned long)&t;
  __asm__(\"\" : \"+r\"(address));
  failed_{name} = last != 7 || address % {align}{arrived};
  for (int i = 0; i < {count}; i++) {{ if (t.v[i] != i + 3) failed_{name} = 1; t.v[i] *= 2; }}
  return t;
}}
static int check_{name}(void) {{
  T_{name} in, out;
  for (int i = 0; i < {count}; i++) in.v[i] = i + 3;
  pass_{name}(&out, &in);
  for (int i = 0; i < {count}; i++) if (in.v[i] != i + 3 || out.v[i] != 2 * i + 6) return 1;
  return failed_{name};
}}"
                )
                .unwrap();
                writeln!(checks, "  failures += check_{name}();").unwrap();
                let layout = AbiStructLayout {
                    size: align,
                    align,
                    fields: list((0..count).map(|i| AbiField {
                        ty: element,
                        offset: i * 8,
                    })),
                };
                shapes.push((name, layout, leading));
            }
        }
    }
    writeln!(
        driver,
        "int main(void) {{ int failures = 0;\n{checks}  return failures; }}"
    )
    .unwrap();
    run_everywhere("over-aligned", &driver, |module| {
        for (name, layout, leading) in &shapes {
            passes_on(module, layout.clone(), *leading, name);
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

#[test]
fn a_narrow_result_of_a_local_call_fills_its_register() {
    let converted = Function {
        params: list([Type::F64]),
        locals: list([]),
        results: list([Type::U32]),
        body: list([Op::Return {
            vals: list([Expr::Convert {
                from: Type::F64,
                to: Type::U32,
                val: Box::new(Expr::LocalGet(0)),
            }]),
        }]),
    };
    let widened = Function {
        params: list([Type::F64]),
        locals: list([]),
        results: list([Type::I64]),
        body: list([Op::Return {
            vals: list([Expr::Convert {
                from: Type::U32,
                to: Type::I64,
                val: Box::new(Expr::Call {
                    func_idx: 0,
                    args: list([Expr::LocalGet(0)]),
                }),
            }]),
        }]),
    };
    let tested = Function {
        params: list([Type::F64]),
        locals: list([]),
        results: list([Type::I32]),
        body: list([
            Op::JmpIf {
                cond: Expr::Call {
                    func_idx: 0,
                    args: list([Expr::LocalGet(0)]),
                },
                target: 1,
            },
            Op::Return {
                vals: list([constant(Type::I32, 0)]),
            },
            Op::Label {
                id: 1,
                params: list([]),
            },
            Op::Return {
                vals: list([constant(Type::I32, 1)]),
            },
        ]),
    };
    let driver = "long long widened(double);
int tested(double);
__attribute__((noinline)) void fill_the_stack(void) {
  volatile char bytes[4096];
  for (int i = 0; i < 4096; i++) bytes[i] = -1;
}
int main(void) {
  fill_the_stack(); if (widened(7) != 7) return 1;
  fill_the_stack(); if (widened(4e9) != 4000000000ll) return 2;
  fill_the_stack(); if (tested(0)) return 3;
  fill_the_stack(); return !tested(3) * 4;
}
";
    run_everywhere("narrow-result", driver, |module| {
        export(module, "converted", converted.clone());
        export(module, "widened", widened.clone());
        export(module, "tested", tested.clone());
    });
}

const LONGEST_BLOCK: i64 = 140;

fn block_functions(name: &str, contents: AbiType, len: i64, module: &mut Module) {
    let func_idx = module.extern_funcs.len() as u32;
    module.extern_funcs.push(ExternFunc {
        name: name.into(),
        sig: module.call_c_sigs.len() as u32,
        noreturn: false,
    });
    module.call_c_sigs.push(CallCSig {
        params: list([AbiType::Ptr, contents, AbiType::I64]),
        ret: AbiType::Ptr,
        fixed_args: None,
    });
    let result = 2;
    let shifted = |local, by| {
        let by = Expr::Const {
            ty: Type::Ptr,
            val: ConstVal::I64(by),
        };
        Expr::binary(BinaryOp::Add, Expr::LocalGet(local), by, Type::Ptr)
    };
    let given = match contents {
        AbiType::Ptr => shifted(1, 5),
        _ => constant(Type::I32, 0x1a5),
    };
    let function = Function {
        params: list([Type::Ptr, Type::Ptr]),
        locals: list([Type::Ptr]),
        results: list([Type::Ptr]),
        body: list([
            Op::CallC {
                func_idx,
                sig_override: None,
                args: list([shifted(0, 3), given, constant(Type::I64, len)]),
                sret_dst: None,
                ret_local: Some(result),
            },
            Op::Return {
                vals: list([Expr::LocalGet(result)]),
            },
        ]),
    };
    export(module, &format!("{name}_{len}"), function);
}

#[test]
fn blocks_of_every_length_are_written_as_the_c_library_does() {
    let mut driver = String::from(
        "#include <string.h>
static unsigned char want[400], got[400];
static void fill(unsigned char *p) { for (int i = 0; i < 400; i++) p[i] = i * 7 + 1; }
",
    );
    let mut checks = String::new();
    for len in 0..=LONGEST_BLOCK {
        for name in ["memcpy", "memmove", "memset"] {
            writeln!(driver, "void *{name}_{len}(void *, void *);").unwrap();
        }
        for (to, from) in [(0, 200), (10, 0), (0, 9), (40, 40)] {
            writeln!(
                checks,
                "  fill(want); fill(got); memmove(want + {to} + 3, want + {from} + 5, {len});
  if (memmove_{len}(got + {to}, got + {from}) != got + {to} + 3 || memcmp(want, got, 400)) return 1;"
            )
            .unwrap();
        }
        writeln!(
            checks,
            "  fill(want); fill(got); memcpy(want + 3, want + 205, {len});
  if (memcpy_{len}(got, got + 200) != got + 3 || memcmp(want, got, 400)) return 2;
  fill(want); fill(got); memset(want + 3, 0xa5, {len});
  if (memset_{len}(got, got) != got + 3 || memcmp(want, got, 400)) return 3;"
        )
        .unwrap();
    }
    writeln!(driver, "int main(void) {{\n{checks}  return 0;\n}}").unwrap();
    run_everywhere("blocks", &driver, |module| {
        for len in 0..=LONGEST_BLOCK {
            block_functions("memcpy", AbiType::Ptr, len, module);
            block_functions("memmove", AbiType::Ptr, len, module);
            block_functions("memset", AbiType::I32, len, module);
        }
    });
}

const DIVISORS: [i64; 26] = [
    1, 2, 3, 5, 6, 7, 8, 9, 10, 25, 60, 64, 100, 127, 128, 255, 641, 1000, 65535, 65536, 65537,
    1000003, 1073741823, 1073741824, 1073741825, 2147483647,
];

const DIVIDED: [(Type, &str); 4] = [
    (Type::I32, "int"),
    (Type::U32, "unsigned"),
    (Type::I64, "long long"),
    (Type::U64, "unsigned long long"),
];

fn division(op: BinaryOp, ty: Type, divisor: i64) -> Function {
    let quotient = Expr::binary(op, Expr::LocalGet(0), constant(ty, divisor), ty);
    Function {
        params: list([ty]),
        locals: list([]),
        results: list([ty]),
        body: list([Op::Return {
            vals: list([quotient]),
        }]),
    }
}

#[test]
fn a_constant_divisor_gives_what_the_divide_instruction_gives() {
    let operations = [(BinaryOp::Div, "div", "/"), (BinaryOp::Rem, "rem", "%")];
    let mut declarations = String::new();
    let mut checks = String::new();
    for (t, (_, c_type)) in DIVIDED.iter().enumerate() {
        for (_, name, symbol) in operations {
            for divisor in DIVISORS {
                writeln!(declarations, "{c_type} {name}{t}_{divisor}({c_type});").unwrap();
                writeln!(
                    checks,
                    "  {{ volatile {c_type} by = {divisor}; {c_type} of = ({c_type})v;
    if ({name}{t}_{divisor}(of) != ({c_type})(of {symbol} by)) return 1; }}"
                )
                .unwrap();
            }
        }
    }
    let driver = format!(
        "{declarations}
static int check(unsigned long long v) {{
{checks}  return 0;
}}
int main(void) {{
  unsigned long long mixed = 1;
  for (int bit = 0; bit < 64; bit++)
    for (int near = -3; near <= 3; near++)
      if (check((1ull << bit) + near) || check(near - (1ull << bit))) return 1;
  for (int i = 0; i < 2000; i++) {{
    mixed = mixed * 6364136223846793005ull + 1442695040888963407ull;
    if (check(mixed >> (i % 64))) return 2;
  }}
  return 0;
}}
"
    );
    run_everywhere("divisions", &driver, |module| {
        for (t, (ty, _)) in DIVIDED.into_iter().enumerate() {
            for (op, name, _) in operations {
                for divisor in DIVISORS {
                    let function = division(op, ty, divisor);
                    export(module, &format!("{name}{t}_{divisor}"), function);
                }
            }
        }
    });
}

#[test]
fn a_word_divided_by_a_wide_constant() {
    let operations = [(BinaryOp::Div, "div", "/"), (BinaryOp::Rem, "rem", "%")];
    let divisors: [i64; 7] = [
        0x7fff_ffff,
        0x8000_000b,
        0xffff_fffb,
        0xffff_ffff,
        0x1_0000_0001,
        152_298_216_576_673,
        7_360_295_674_890_676_661,
    ];
    let mut declarations = String::new();
    let mut checks = String::new();
    for (_, name, symbol) in operations {
        for divisor in divisors {
            writeln!(
                declarations,
                "unsigned long long {name}_{divisor}(unsigned long long);"
            )
            .unwrap();
            writeln!(
                checks,
                "  {{ volatile unsigned long long by = {divisor}; if ({name}_{divisor}(v) != (v & 0xffffffff) {symbol} by) return 1; }}"
            )
            .unwrap();
        }
    }
    let driver = format!(
        "{declarations}
static int check(unsigned long long v) {{
{checks}  return 0;
}}
int main(void) {{
  for (int bit = 0; bit < 64; bit++)
    for (int near = -6; near <= 6; near++)
      if (check((1ull << bit) + near)) return 1;
  return 0;
}}
"
    );
    run_everywhere("wide-divisors", &driver, |module| {
        for (op, name, _) in operations {
            for divisor in divisors {
                let ty = Type::U64;
                let word = Expr::binary(
                    BinaryOp::And,
                    Expr::LocalGet(0),
                    constant(ty, 0xffff_ffff),
                    ty,
                );
                let mut function = division(op, ty, divisor);
                function.body = list([Op::Return {
                    vals: list([Expr::binary(op, word, constant(ty, divisor), ty)]),
                }]);
                export(module, &format!("{name}_{divisor}"), function);
            }
        }
    });
}

const SHORT_CIRCUITS: [&str; 6] = [
    "a && b && c",
    "a || b || c",
    "(a && b) || c",
    "(a || b) && c",
    "!(a && b) && c",
    "!(a || !b) || !c",
];

enum Condition {
    Param(u32),
    Not(Box<Condition>),
    And(Box<Condition>, Box<Condition>),
    Or(Box<Condition>, Box<Condition>),
}

fn parse_or(text: &mut std::iter::Peekable<std::str::Chars>) -> Condition {
    let mut left = parse_and(text);
    while text.next_if_eq(&'|').is_some() {
        text.next();
        left = Condition::Or(Box::new(left), Box::new(parse_and(text)));
    }
    left
}

fn parse_and(text: &mut std::iter::Peekable<std::str::Chars>) -> Condition {
    let mut left = parse_atom(text);
    while text.next_if_eq(&'&').is_some() {
        text.next();
        left = Condition::And(Box::new(left), Box::new(parse_atom(text)));
    }
    left
}

fn parse_atom(text: &mut std::iter::Peekable<std::str::Chars>) -> Condition {
    match text.next().unwrap() {
        '!' => Condition::Not(Box::new(parse_atom(text))),
        '(' => {
            let inner = parse_or(text);
            text.next();
            inner
        }
        name => Condition::Param(name as u32 - 'a' as u32),
    }
}

struct Evaluator {
    body: tracked_alloc::Vec<Op>,
    locals: u32,
    labels: u32,
}

impl Evaluator {
    fn set(&mut self, idx: u32, op: BinaryOp, lhs: Expr, rhs: i64) {
        let val = Expr::binary(op, lhs, constant(Type::I32, rhs), Type::I32);
        self.body.push(Op::LocalSet { idx, val });
    }

    fn evaluate(&mut self, condition: &Condition) -> u32 {
        let result = self.locals;
        self.locals += 1;
        match condition {
            Condition::Param(param) => {
                self.set(result, BinaryOp::Gt, Expr::LocalGet(*param), 3);
            }
            Condition::Not(inner) => {
                let inner = self.evaluate(inner);
                self.set(result, BinaryOp::Eq, Expr::LocalGet(inner), 0);
            }
            Condition::And(left, right) | Condition::Or(left, right) => {
                let decided = match condition {
                    Condition::And(..) => BinaryOp::Eq,
                    _ => BinaryOp::Ne,
                };
                let target = self.labels;
                self.labels += 1;
                let left = self.evaluate(left);
                self.set(result, BinaryOp::Ne, Expr::LocalGet(left), 0);
                let zero = constant(Type::I32, 0);
                self.body.push(Op::JmpIf {
                    cond: Expr::binary(decided, Expr::LocalGet(result), zero, Type::I32),
                    target,
                });
                let right = self.evaluate(right);
                self.set(result, BinaryOp::Ne, Expr::LocalGet(right), 0);
                self.body.push(Op::Label {
                    id: target,
                    params: list([]),
                });
            }
        }
        result
    }
}

fn short_circuit(text: &str, is_returned: bool) -> Function {
    let compact: String = text.split_whitespace().collect();
    let condition = parse_or(&mut compact.chars().peekable());
    let mut evaluator = Evaluator {
        body: list([]),
        locals: 3,
        labels: 1,
    };
    let result = evaluator.evaluate(&condition);
    if !is_returned {
        evaluator.body.push(Op::JmpIf {
            cond: Expr::LocalGet(result),
            target: 0,
        });
        evaluator.body.push(Op::Return {
            vals: list([constant(Type::I32, 0)]),
        });
        evaluator.body.push(Op::Label {
            id: 0,
            params: list([]),
        });
        evaluator.set(result, BinaryOp::Add, constant(Type::I32, 1), 0);
    }
    evaluator.body.push(Op::Return {
        vals: list([Expr::LocalGet(result)]),
    });
    Function {
        params: list([Type::I32; 3]),
        locals: list((3..evaluator.locals).map(|_| Type::I32)),
        results: list([Type::I32]),
        body: evaluator.body,
    }
}

#[test]
fn short_circuits_give_what_c_gives() {
    let mut driver = String::new();
    let mut checks = String::new();
    for (i, text) in SHORT_CIRCUITS.iter().enumerate() {
        writeln!(
            driver,
            "int kept{i}(int, int, int); int tested{i}(int, int, int);"
        )
        .unwrap();
        writeln!(
            checks,
            "    if (kept{i}(x, y, z) != ({text}) || tested{i}(x, y, z) != ({text})) return {i} + 1;"
        )
        .unwrap();
    }
    writeln!(
        driver,
        "int main(void) {{
  for (int i = 0; i < 8; i++) {{
    int x = i & 1 ? 9 : 2, y = i & 2 ? 4 : 3, z = i & 4 ? 100 : -1;
    int a = x > 3, b = y > 3, c = z > 3;
{checks}  }}
  return 0;
}}"
    )
    .unwrap();
    run_everywhere("circuits", &driver, |module| {
        for (i, text) in SHORT_CIRCUITS.iter().enumerate() {
            export(module, &format!("kept{i}"), short_circuit(text, true));
            export(module, &format!("tested{i}"), short_circuit(text, false));
        }
    });
}

const ELEMENTS: [(MemType, Type, i64, &str); 6] = [
    (MemType::U8, Type::U32, 1, "unsigned char"),
    (MemType::I16, Type::I32, 2, "short"),
    (MemType::I32, Type::I32, 4, "int"),
    (MemType::I64, Type::I64, 8, "long long"),
    (MemType::F32, Type::F32, 4, "float"),
    (MemType::F64, Type::F64, 8, "double"),
];

fn element_address(bytes: i64) -> Expr {
    let scaled = Expr::binary(
        BinaryOp::Mul,
        Expr::LocalGet(1),
        constant(Type::I64, bytes),
        Type::I64,
    );
    let offset = Expr::Convert {
        from: Type::I64,
        to: Type::Ptr,
        val: Box::new(scaled),
    };
    Expr::binary(BinaryOp::Add, Expr::LocalGet(0), offset, Type::Ptr)
}

#[derive(Clone, Copy)]
enum ElementUse {
    Read,
    Added,
    Compared,
    Updated,
}

const ELEMENT_USES: [(ElementUse, &str); 4] = [
    (ElementUse::Read, "read"),
    (ElementUse::Added, "added"),
    (ElementUse::Compared, "compared"),
    (ElementUse::Updated, "updated"),
];

fn element_function(element: MemType, ty: Type, bytes: i64, usage: ElementUse) -> Function {
    let given = || Expr::LocalGet(2);
    let old = || {
        let val = Box::new(load(element, element_address(bytes)));
        let from = match element {
            MemType::U8 => Type::U8,
            MemType::I16 => Type::I16,
            _ => return *val,
        };
        Expr::Convert { from, to: ty, val }
    };
    let sum = || Expr::binary(BinaryOp::Add, given(), old(), ty);
    let (result, returned) = match usage {
        ElementUse::Read => (ty, old()),
        ElementUse::Added => (ty, sum()),
        ElementUse::Compared => (Type::I32, Expr::binary(BinaryOp::Lt, old(), given(), ty)),
        ElementUse::Updated => (ty, given()),
    };
    let mut body = list([]);
    if matches!(usage, ElementUse::Updated) {
        body.push(Op::Store {
            ty: element,
            ptr: element_address(bytes),
            val: sum(),
            offset: 0,
            align: 1,
        });
    }
    body.push(Op::Return {
        vals: list([returned]),
    });
    Function {
        params: list([Type::Ptr, Type::I64, ty]),
        locals: list([]),
        results: list([result]),
        body,
    }
}

#[test]
fn elements_of_every_size_are_reached_through_an_index() {
    let mut driver = String::new();
    let mut checks = String::new();
    for (i, (_, ty, _, c_type)) in ELEMENTS.iter().enumerate() {
        let wide = match ty {
            Type::U32 => "unsigned",
            Type::I32 => "int",
            _ => c_type,
        };
        writeln!(
            driver,
            "{wide} read{i}({c_type} *, long long, {wide}); {wide} added{i}({c_type} *, long long, {wide});
int compared{i}({c_type} *, long long, {wide}); {wide} updated{i}({c_type} *, long long, {wide});
static int check{i}(void) {{
  static {c_type} data[64], *middle = data + 32;
  for (int i = -32; i < 32; i++) middle[i] = ({c_type})(i * 3 + 100);
  for (int i = -32; i < 32; i++) {{
    {wide} given = ({wide})(i * 7 + 90), old = middle[i];
    if (read{i}(middle, i, given) != old) return 1;
    if (added{i}(middle, i, given) != ({wide})(given + old)) return 2;
    if (compared{i}(middle, i, given) != (old < given)) return 3;
    if (updated{i}(middle, i, given) != given || middle[i] != ({c_type})(given + old)) return 4;
    if (i < 31 && middle[i + 1] != ({c_type})((i + 1) * 3 + 100)) return 5;
  }}
  return 0;
}}"
        )
        .unwrap();
        writeln!(checks, "  if (check{i}()) return {i} * 10 + check{i}();").unwrap();
    }
    writeln!(driver, "int main(void) {{\n{checks}  return 0;\n}}").unwrap();
    run_everywhere("elements", &driver, |module| {
        for (i, (element, ty, bytes, _)) in ELEMENTS.into_iter().enumerate() {
            for (usage, name) in ELEMENT_USES {
                let function = element_function(element, ty, bytes, usage);
                export(module, &format!("{name}{i}"), function);
            }
        }
    });
}

fn leaves_early_or_calls(module: &mut Module) -> Function {
    const PARAMS: u32 = 12;
    let signature = u32::try_from(module.call_c_sigs.len()).unwrap();
    module.call_c_sigs.push(CallCSig {
        params: list((0..PARAMS).map(|_| AbiType::I64)),
        ret: AbiType::I64,
        fixed_args: None,
    });
    let combine = u32::try_from(module.extern_funcs.len()).unwrap();
    module.extern_funcs.push(ExternFunc {
        name: "combine".into(),
        sig: signature,
        noreturn: false,
    });
    let param = Expr::LocalGet;
    let add = |lhs, rhs| Expr::binary(BinaryOp::Add, lhs, rhs, Type::I64);
    let jump_when_first_is = |value, target| Op::JmpIf {
        cond: Expr::binary(
            BinaryOp::Eq,
            param(0),
            constant(Type::I64, value),
            Type::I64,
        ),
        target,
    };
    let label = |id| Op::Label {
        id,
        params: list([]),
    };
    let result = PARAMS;
    Function {
        params: list((0..PARAMS).map(|_| Type::I64)),
        locals: list([Type::I64]),
        results: list([Type::I64]),
        body: list([
            jump_when_first_is(0, 0),
            jump_when_first_is(1, 1),
            Op::CallC {
                func_idx: combine,
                sig_override: None,
                args: list((0..PARAMS).map(param)),
                sret_dst: None,
                ret_local: Some(result),
            },
            Op::Return {
                vals: list([add(param(result), add(param(1), param(10)))]),
            },
            label(0),
            Op::Return {
                vals: list([add(param(8), param(11))]),
            },
            label(1),
            Op::ReturnCallC {
                func_idx: combine,
                args: list((0..PARAMS).rev().map(param)),
            },
        ]),
    }
}

#[test]
fn a_function_that_leaves_early_reads_its_stack_arguments_with_and_without_a_frame() {
    let driver =
        "#define TWELVE long long, long long, long long, long long, long long, long long, \\
  long long, long long, long long, long long, long long, long long
long long early(TWELVE);
long long combine(long long a, long long b, long long c, long long d, long long e, long long f,
                  long long g, long long h, long long i, long long j, long long k, long long l) {
  long long all[] = {a, b, c, d, e, f, g, h, i, j, k, l}, sum = 0;
  for (int at = 0; at < 12; at++) sum = sum * 31 + all[at];
  return sum;
}
int main(void) {
  if (early(0, 2, 3, 4, 5, 6, 7, 8, 90, 10, 11, 1200) != 1290) return 1;
  if (early(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) !=
      combine(12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)) return 2;
  if (early(2, 20, 3, 4, 5, 6, 7, 8, 9, 10, 1100, 12) !=
      combine(2, 20, 3, 4, 5, 6, 7, 8, 9, 10, 1100, 12) + 1120) return 3;
  return 0;
}
";
    run_everywhere("leaves_early", driver, |module| {
        let function = leaves_early_or_calls(module);
        export(module, "early", function);
    });
}

const HELD_AT_ONCE: u32 = 40;
const ROUNDS: u32 = 20;

fn recurses_after_many_short_lived_values() -> Function {
    let (times, total, held) = (0, 1, 2);
    let sum = |lhs, rhs| Expr::binary(BinaryOp::Add, lhs, rhs, Type::I64);
    let is_last = Expr::binary(
        BinaryOp::Eq,
        Expr::LocalGet(times),
        constant(Type::I32, 0),
        Type::I32,
    );
    let mut body = list([Op::JmpIf {
        cond: is_last,
        target: 1,
    }]);
    for _ in 0..ROUNDS {
        body.extend((0..HELD_AT_ONCE).map(|i| Op::LocalSet {
            idx: held + i,
            val: sum(
                load(MemType::I64, Expr::LocalGet(total)),
                constant(Type::I64, i64::from(i)),
            ),
        }));
        body.push(Op::Store {
            ty: MemType::I64,
            ptr: Expr::LocalGet(total),
            val: (held..held + HELD_AT_ONCE)
                .map(Expr::LocalGet)
                .reduce(sum)
                .unwrap(),
            offset: 0,
            align: 8,
        });
    }
    let one_less = Expr::binary(
        BinaryOp::Sub,
        Expr::LocalGet(times),
        constant(Type::I32, 1),
        Type::I32,
    );
    let deeper = Expr::Call {
        func_idx: 0,
        args: list([one_less, Expr::LocalGet(total)]),
    };
    body.extend([
        Op::Return {
            vals: list([Expr::binary(
                BinaryOp::Add,
                deeper,
                constant(Type::I32, 1),
                Type::I32,
            )]),
        },
        Op::Label {
            id: 1,
            params: list([]),
        },
        Op::Return {
            vals: list([Expr::LocalGet(times)]),
        },
    ]);
    Function {
        params: list([Type::I32, Type::Ptr]),
        locals: list((0..HELD_AT_ONCE).map(|_| Type::I64)),
        results: list([Type::I32]),
        body,
    }
}

#[test]
fn a_deep_recursion_keeps_stack_only_for_values_in_use() {
    let driver = format!(
        "int recurse(int, unsigned long long *);
int main(void) {{
  unsigned long long total = 3, expected = 3;
  for (int i = 0; i < 2000 * {ROUNDS}; i++)
    expected = expected * {HELD_AT_ONCE} + {HELD_AT_ONCE} * ({HELD_AT_ONCE} - 1) / 2;
  if (recurse(2000, &total) != 2000) return 1;
  return total != expected;
}}
"
    );
    run_everywhere("deep", &driver, |module| {
        export(module, "recurse", recurses_after_many_short_lived_values());
    });
}

fn repeats_a_step_on_values_all_in_use(count: u32) -> Function {
    let (times, out, held) = (0, 1, 2);
    let binary = |op, lhs, rhs| Expr::binary(op, lhs, rhs, Type::I64);
    let value = |i: u32| Expr::LocalGet(held + i % count);
    let label = |id| Op::Label {
        id,
        params: list([]),
    };
    let mut body = list((0..count).map(|i| Op::LocalSet {
        idx: held + i,
        val: Expr::Load {
            ty: MemType::I64,
            ptr: Box::new(Expr::LocalGet(out)),
            offset: i * 8,
            align: 8,
        },
    }));
    body.push(label(0));
    for i in 0..count {
        body.extend([
            Op::JmpIf {
                cond: Expr::binary(
                    BinaryOp::Eq,
                    binary(BinaryOp::And, value(i), constant(Type::I64, 1)),
                    constant(Type::I64, 0),
                    Type::I64,
                ),
                target: i + 1,
            },
            Op::LocalSet {
                idx: held + i,
                val: binary(
                    BinaryOp::Add,
                    binary(BinaryOp::Mul, value(i), constant(Type::I64, 3)),
                    value(i + 1),
                ),
            },
            label(i + 1),
        ]);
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
            target: 0,
        },
    ]);
    body.extend((0..count).map(|i| Op::Store {
        ty: MemType::I64,
        ptr: Expr::LocalGet(out),
        val: value(i),
        offset: i * 8,
        align: 8,
    }));
    body.push(Op::Return { vals: list([]) });
    Function {
        params: list([Type::I32, Type::Ptr]),
        locals: list((0..count).map(|_| Type::I64)),
        results: list([]),
        body,
    }
}

const VALUES_IN_USE: [u32; 5] = [20, 120, 130, 200, 400];

#[test]
fn many_values_in_use_keep_their_contents_across_blocks() {
    for count in VALUES_IN_USE {
        let driver = format!(
            "void repeat(int, unsigned long long *);
int main(void) {{
  unsigned long long values[{count}], expected[{count}];
  for (int i = 0; i < {count}; i++) values[i] = expected[i] = i * 7919ull;
  for (int k = 0; k < 5; k++) for (int i = 0; i < {count}; i++)
    if (expected[i] & 1) expected[i] = expected[i] * 3 + expected[(i + 1) % {count}];
  repeat(5, values);
  for (int i = 0; i < {count}; i++) if (values[i] != expected[i]) return 1;
  return 0;
}}"
        );
        run_everywhere("in-use", &driver, |module| {
            export(module, "repeat", repeats_a_step_on_values_all_in_use(count));
        });
    }
}

#[test]
fn code_grows_in_proportion_to_the_values_in_use() {
    const MOST_BYTES_PER_VALUE: usize = 200;
    for (target, layout) in [
        (
            TargetSpec::linux_x86_64_native(),
            TargetLayout::linux_x86_64(),
        ),
        (
            TargetSpec::linux_arm64_native(),
            TargetLayout::linux_arm64(),
        ),
    ] {
        for level in LEVELS {
            for count in VALUES_IN_USE {
                let mut module = Module::with_target_layout(layout);
                export(
                    &mut module,
                    "repeat",
                    repeats_a_step_on_values_all_in_use(count),
                );
                let object = njvm::compile_with_optimization(target, &module, level).unwrap();
                let bytes = object.sections[0].bytes.len();
                assert!(
                    bytes < MOST_BYTES_PER_VALUE * count as usize,
                    "{target:?} {level:?}: {count} values take {bytes} bytes"
                );
            }
        }
    }
}

fn returns_a_value_after_two_branches_meet(
    computed: [Expr; 3],
    condition: Expr,
    stored: Expr,
) -> Function {
    let (out, first, second, returned) = (5, 6, 7, 8);
    let store = |offset, val| Op::Store {
        ty: MemType::I32,
        ptr: Expr::LocalGet(out),
        val,
        offset,
        align: 4,
    };
    let label = |id| Op::Label {
        id,
        params: list([]),
    };
    let set = |idx, val| Op::LocalSet { idx, val };
    let [first_value, second_value, returned_value] = computed;
    Function {
        params: list([
            Type::F64,
            Type::Ptr,
            Type::I32,
            Type::I32,
            Type::I32,
            Type::Ptr,
        ]),
        locals: list([Type::I32, Type::I32, Type::I32]),
        results: list([Type::I32]),
        body: list([
            set(first, first_value),
            set(second, second_value),
            set(returned, returned_value),
            Op::JmpIf {
                cond: condition,
                target: 1,
            },
            store(4, stored.clone()),
            Op::Jmp { target: 2 },
            label(1),
            store(0, stored),
            label(2),
            store(12, constant(Type::I32, 4)),
            Op::Return {
                vals: list([Expr::LocalGet(returned)]),
            },
        ]),
    }
}

#[test]
fn a_value_read_by_a_fused_instruction_survives_past_the_next_block() {
    let driver = "typedef int function(double, const unsigned char *, int, int, int, int *);
function below_one, same_byte, same_half, differing_bits, cleared_bits, chosen;
static int expect(function *f, double x, int word, int other, int choose,
                  int result, int first, int second) {
  static const unsigned char bytes[] = {7, 9};
  int out[4] = {0};
  return f(x, bytes, word, other, choose, out) != result || out[0] != first ||
         out[1] != second || out[3] != 4;
}
int main(void) {
  if (expect(below_one, 0.5, 0, 9, 0, 1, 9, 0)) return 1;
  if (expect(below_one, 2, 0, 9, 0, 0, 0, 9)) return 2;
  if (expect(same_byte, 0, 0x107, 9, 0, 7, 9, 0)) return 3;
  if (expect(same_byte, 0, 0x308, 9, 0, 8, 0, 9)) return 4;
  if (expect(same_half, 0, 0x50907, 9, 0, 0x907, 9, 0)) return 5;
  if (expect(same_half, 0, 0x50908, 9, 0, 0x908, 0, 9)) return 6;
  if (expect(differing_bits, 0, 0x107, 9, 0, 0, 9, 0)) return 7;
  if (expect(differing_bits, 0, 0x108, 9, 0, 15, 0, 9)) return 8;
  if (expect(cleared_bits, 0, 12345, 99, 1, ~12345, 99 & ~12345, 0)) return 9;
  if (expect(cleared_bits, 0, 12345, 99, 0, ~12345, 0, 99 & ~12345)) return 10;
  if (expect(chosen, 0, 3, 4, 1, 1, 3, 0)) return 11;
  if (expect(chosen, 0, 4, 3, 0, 0, 0, 3)) return 12;
  return 0;
}
";
    let (x, bytes, word, other, choose, first, second) = (0, 1, 2, 3, 4, 6, 7);
    let get = Expr::LocalGet;
    let int = |value| constant(Type::I32, value);
    let binary = |op, lhs, rhs| Expr::binary(op, lhs, rhs, Type::I32);
    let equal = |lhs, rhs| binary(BinaryOp::Eq, lhs, rhs);
    let first_item = |from, width| Expr::Convert {
        from,
        to: Type::I32,
        val: Box::new(load(width, get(bytes))),
    };
    run_everywhere("survives", driver, |module| {
        let below_one = Expr::binary(BinaryOp::Lt, get(x), constant(Type::F64, 1), Type::F64);
        let mut add = |name, computed, condition, stored| {
            export(
                module,
                name,
                returns_a_value_after_two_branches_meet(computed, condition, stored),
            );
        };
        add(
            "below_one",
            [below_one, int(0), get(first)],
            get(first),
            get(other),
        );
        for (name, ty, width, mask) in [
            ("same_byte", Type::U8, MemType::U8, 0xff),
            ("same_half", Type::U16, MemType::U16, 0xffff),
        ] {
            add(
                name,
                [
                    first_item(ty, width),
                    binary(BinaryOp::And, get(word), int(mask)),
                    get(second),
                ],
                equal(get(first), get(second)),
                get(other),
            );
        }
        add(
            "differing_bits",
            [
                first_item(Type::U8, MemType::U8),
                binary(
                    BinaryOp::Xor,
                    get(first),
                    binary(BinaryOp::And, get(word), int(0xff)),
                ),
                get(second),
            ],
            equal(get(second), int(0)),
            get(other),
        );
        add(
            "cleared_bits",
            [
                binary(BinaryOp::Xor, get(word), int(-1)),
                binary(BinaryOp::And, get(first), get(other)),
                get(first),
            ],
            get(choose),
            get(second),
        );
        add(
            "chosen",
            [
                binary(BinaryOp::Lt, get(word), get(other)),
                Expr::Select {
                    cond: Box::new(get(first)),
                    then_val: Box::new(get(word)),
                    else_val: Box::new(get(other)),
                },
                get(first),
            ],
            get(choose),
            get(second),
        );
    });
}

#[test]
fn volatile_load_and_store_roundtrip_all_opt_levels() {
    let driver = r#"
#include <stdint.h>
int vol_rw_i32(volatile int *p, int v);
int64_t vol_rw_i64(volatile int64_t *p, int64_t v);
int vol_rw_u8(volatile uint8_t *p, int v);
int vol_rw_i16(volatile int16_t *p, int v);
double vol_rw_f64(volatile double *p, double v);
int main(void) {
  volatile int a = 10;
  if (vol_rw_i32(&a, 42) != 10 + 42 || a != 42) return 1;
  volatile int64_t b = 100000000000LL;
  if (vol_rw_i64(&b, -7LL) != 99999999993LL || b != -7LL) return 2;
  volatile uint8_t c = 200;
  if (vol_rw_u8(&c, 250) != 450 || c != 250) return 3;
  volatile int16_t d = -12;
  if (vol_rw_i16(&d, -30) != -42 || d != -30) return 4;
  volatile double e = 1.5;
  if (vol_rw_f64(&e, 2.25) != 3.75 || e != 2.25) return 5;
  return 0;
}
"#;
    run_everywhere("volatile_rw", driver, |module| {
        // vol_rw_i32(ptr, val): old = vload(ptr); vstore(ptr, val); cur = vload(ptr); return old + cur
        let make_rw = |mem: MemType, ty: Type, ret_ty: Type| -> Function {
            let old = Expr::LocalGet(2);
            let cur = Expr::LocalGet(3);
            let (old_e, cur_e) = if ty == ret_ty {
                (old, cur)
            } else {
                (
                    Expr::Convert {
                        from: ty,
                        to: ret_ty,
                        val: Box::new(old),
                    },
                    Expr::Convert {
                        from: ty,
                        to: ret_ty,
                        val: Box::new(cur),
                    },
                )
            };
            Function {
                params: list([Type::Ptr, ret_ty]),
                locals: list([ty, ty]),
                results: list([ret_ty]),
                body: list([
                    Op::VolatileLoad {
                        ptr: Expr::LocalGet(0),
                        ty: mem,
                        dst: 2,
                    },
                    Op::VolatileStore {
                        ptr: Expr::LocalGet(0),
                        ty: mem,
                        val: Expr::LocalGet(1),
                    },
                    Op::VolatileLoad {
                        ptr: Expr::LocalGet(0),
                        ty: mem,
                        dst: 3,
                    },
                    Op::Return {
                        vals: list([Expr::binary(BinaryOp::Add, old_e, cur_e, ret_ty)]),
                    },
                ]),
            }
        };
        export(
            module,
            "vol_rw_i32",
            make_rw(MemType::I32, Type::I32, Type::I32),
        );
        export(
            module,
            "vol_rw_i64",
            make_rw(MemType::I64, Type::I64, Type::I64),
        );
        export(
            module,
            "vol_rw_u8",
            make_rw(MemType::U8, Type::U8, Type::I32),
        );
        export(
            module,
            "vol_rw_i16",
            make_rw(MemType::I16, Type::I16, Type::I32),
        );
        export(
            module,
            "vol_rw_f64",
            make_rw(MemType::F64, Type::F64, Type::F64),
        );
    });
}

#[test]
fn native_alloca_basic_align_and_loop_reclaim() {
    let c_main = r#"
#include <stdint.h>
#include <stdio.h>
extern int64_t alloca_sum(int64_t n);
extern int64_t alloca_align64(int64_t n);
extern int64_t alloca_loop_reclaim(int64_t iters);
int main(void) {
    int64_t s1 = alloca_sum(10);
    if (s1 != 45) return 1;
    int64_t s2 = alloca_sum(1024);
    if (s2 != 523776) return 2;
    int64_t a = alloca_align64(128);
    if (a != 0) return 3;
    int64_t r = alloca_loop_reclaim(5000);
    if (r != 5000) return 4;
    return 0;
}
"#;
    run_everywhere("native_alloca", c_main, |module| {
        export(
            module,
            "alloca_sum",
            Function {
                params: list([Type::I64]),
                locals: list([Type::Ptr, Type::I64, Type::I64]),
                results: list([Type::I64]),
                body: list([
                    Op::Alloca {
                        size: Expr::binary(
                            BinaryOp::Mul,
                            Expr::LocalGet(0),
                            Expr::Const {
                                ty: Type::I64,
                                val: ConstVal::I64(8),
                            },
                            Type::I64,
                        ),
                        align: 16,
                        dst: 1,
                    },
                    Op::LocalSet {
                        idx: 2,
                        val: Expr::Const {
                            ty: Type::I64,
                            val: ConstVal::I64(0),
                        },
                    },
                    Op::LocalSet {
                        idx: 3,
                        val: Expr::Const {
                            ty: Type::I64,
                            val: ConstVal::I64(0),
                        },
                    },
                    Op::Label {
                        id: 0,
                        params: list([]),
                    },
                    Op::JmpIf {
                        cond: Expr::binary(
                            BinaryOp::Ge,
                            Expr::LocalGet(2),
                            Expr::LocalGet(0),
                            Type::I64,
                        ),
                        target: 1,
                    },
                    Op::Store {
                        ptr: Expr::Convert {
                            from: Type::I64,
                            to: Type::Ptr,
                            val: Box::new(Expr::binary(
                                BinaryOp::Add,
                                Expr::Convert {
                                    from: Type::Ptr,
                                    to: Type::I64,
                                    val: Box::new(Expr::LocalGet(1)),
                                },
                                Expr::binary(
                                    BinaryOp::Mul,
                                    Expr::LocalGet(2),
                                    Expr::Const {
                                        ty: Type::I64,
                                        val: ConstVal::I64(8),
                                    },
                                    Type::I64,
                                ),
                                Type::I64,
                            )),
                        },
                        ty: MemType::I64,
                        val: Expr::LocalGet(2),
                        offset: 0,
                        align: 8,
                    },
                    Op::LocalSet {
                        idx: 3,
                        val: Expr::binary(
                            BinaryOp::Add,
                            Expr::LocalGet(3),
                            Expr::Load {
                                ptr: Box::new(Expr::Convert {
                                    from: Type::I64,
                                    to: Type::Ptr,
                                    val: Box::new(Expr::binary(
                                        BinaryOp::Add,
                                        Expr::Convert {
                                            from: Type::Ptr,
                                            to: Type::I64,
                                            val: Box::new(Expr::LocalGet(1)),
                                        },
                                        Expr::binary(
                                            BinaryOp::Mul,
                                            Expr::LocalGet(2),
                                            Expr::Const {
                                                ty: Type::I64,
                                                val: ConstVal::I64(8),
                                            },
                                            Type::I64,
                                        ),
                                        Type::I64,
                                    )),
                                }),
                                ty: MemType::I64,
                                offset: 0,
                                align: 8,
                            },
                            Type::I64,
                        ),
                    },
                    Op::LocalSet {
                        idx: 2,
                        val: Expr::binary(
                            BinaryOp::Add,
                            Expr::LocalGet(2),
                            Expr::Const {
                                ty: Type::I64,
                                val: ConstVal::I64(1),
                            },
                            Type::I64,
                        ),
                    },
                    Op::Jmp { target: 0 },
                    Op::Label {
                        id: 1,
                        params: list([]),
                    },
                    Op::Return {
                        vals: list([Expr::LocalGet(3)]),
                    },
                ]),
            },
        );
        export(
            module,
            "alloca_align64",
            Function {
                params: list([Type::I64]),
                locals: list([Type::Ptr]),
                results: list([Type::I64]),
                body: list([
                    Op::Alloca {
                        size: Expr::LocalGet(0),
                        align: 64,
                        dst: 1,
                    },
                    Op::Return {
                        vals: list([Expr::binary(
                            BinaryOp::And,
                            Expr::Convert {
                                from: Type::Ptr,
                                to: Type::I64,
                                val: Box::new(Expr::LocalGet(1)),
                            },
                            Expr::Const {
                                ty: Type::I64,
                                val: ConstVal::I64(63),
                            },
                            Type::I64,
                        )]),
                    },
                ]),
            },
        );
        export(
            module,
            "alloca_loop_reclaim",
            Function {
                params: list([Type::I64]),
                locals: list([Type::I64, Type::Ptr, Type::Ptr, Type::I64]),
                results: list([Type::I64]),
                body: list([
                    Op::LocalSet {
                        idx: 1,
                        val: Expr::Const {
                            ty: Type::I64,
                            val: ConstVal::I64(0),
                        },
                    },
                    Op::LocalSet {
                        idx: 4,
                        val: Expr::Const {
                            ty: Type::I64,
                            val: ConstVal::I64(0),
                        },
                    },
                    Op::Label {
                        id: 0,
                        params: list([]),
                    },
                    Op::JmpIf {
                        cond: Expr::binary(
                            BinaryOp::Ge,
                            Expr::LocalGet(1),
                            Expr::LocalGet(0),
                            Type::I64,
                        ),
                        target: 1,
                    },
                    Op::StackSave { dst: 2 },
                    Op::Alloca {
                        size: Expr::Const {
                            ty: Type::I64,
                            val: ConstVal::I64(4096),
                        },
                        align: 16,
                        dst: 3,
                    },
                    Op::Store {
                        ptr: Expr::LocalGet(3),
                        ty: MemType::I64,
                        val: Expr::Const {
                            ty: Type::I64,
                            val: ConstVal::I64(1),
                        },
                        offset: 0,
                        align: 8,
                    },
                    Op::LocalSet {
                        idx: 4,
                        val: Expr::binary(
                            BinaryOp::Add,
                            Expr::LocalGet(4),
                            Expr::Load {
                                ptr: Box::new(Expr::LocalGet(3)),
                                ty: MemType::I64,
                                offset: 0,
                                align: 8,
                            },
                            Type::I64,
                        ),
                    },
                    Op::StackRestore {
                        ptr: Expr::LocalGet(2),
                    },
                    Op::LocalSet {
                        idx: 1,
                        val: Expr::binary(
                            BinaryOp::Add,
                            Expr::LocalGet(1),
                            Expr::Const {
                                ty: Type::I64,
                                val: ConstVal::I64(1),
                            },
                            Type::I64,
                        ),
                    },
                    Op::Jmp { target: 0 },
                    Op::Label {
                        id: 1,
                        params: list([]),
                    },
                    Op::Return {
                        vals: list([Expr::LocalGet(4)]),
                    },
                ]),
            },
        );
    });
}

#[test]
fn cross_target_alloca_arm64_and_win64_chkstk() {
    use njvm_ir::{Export, ExportKind, TargetLayout};
    let make_mod = |layout: TargetLayout| {
        let mut m = Module::default();
        m.target_layout = layout;
        m.functions.push(Function {
            params: list([Type::I64]),
            locals: list([Type::Ptr, Type::Ptr]),
            results: list([Type::Ptr]),
            body: list([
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
                    vals: list([Expr::LocalGet(2)]),
                },
            ]),
        });
        m.exports.push(Export {
            name: "test_alloca".into(),
            kind: ExportKind::Function,
            index: 0,
        });
        njvm_ir::verify_module(&m).expect("verify");
        m
    };

    let arm_mod = make_mod(TargetLayout::linux_arm64());
    let arm_art = njvm::compile_artifact(
        codegen_core::TargetSpec::linux_arm64_native(),
        &arm_mod,
        njvm::OptimizationLevel::O2,
        None,
    )
    .expect("arm64 alloca compile");
    let arm_obj = aot_core::emit_artifact_object(&arm_art).expect("arm64 object");
    assert!(!arm_obj.is_empty());

    let win_mod = make_mod(TargetLayout::windows_x86_64());
    let win_art = njvm::compile_artifact(
        codegen_core::TargetSpec::windows_x86_64_aot(),
        &win_mod,
        njvm::OptimizationLevel::O2,
        None,
    )
    .expect("win64 alloca compile");
    let win_obj = aot_core::emit_artifact_object(&win_art).expect("win64 object");
    assert!(
        win_obj.windows(b"__chkstk".len()).any(|w| w == b"__chkstk"),
        "Win64 alloca object must emit __chkstk symbol reference"
    );
}

const WIDE_ALIGNS: [u32; 4] = [16, 32, 64, 4096];

fn misalignment(local: u32, align: u32) -> Expr {
    let address = Expr::Convert {
        from: Type::Ptr,
        to: Type::I64,
        val: Box::new(Expr::LocalGet(local)),
    };
    let low_bits = constant(Type::I64, i64::from(align) - 1);
    Expr::binary(BinaryOp::And, address, low_bits, Type::I64)
}

fn word_at(local: u32, offset: u32) -> Expr {
    Expr::Load {
        ty: MemType::I64,
        ptr: Box::new(Expr::LocalGet(local)),
        offset,
        align: 8,
    }
}

fn aligned_storage(reserve: impl Fn(u32) -> Op, align: u32) -> Function {
    let store = |offset| Op::Store {
        ty: MemType::I64,
        ptr: Expr::LocalGet(1),
        val: Expr::LocalGet(0),
        offset,
        align: 8,
    };
    let differs = Expr::binary(
        BinaryOp::Sub,
        Expr::binary(BinaryOp::Add, word_at(1, 0), word_at(1, 24), Type::I64),
        Expr::binary(
            BinaryOp::Add,
            Expr::LocalGet(0),
            Expr::LocalGet(0),
            Type::I64,
        ),
        Type::I64,
    );
    Function {
        params: list([Type::I64]),
        locals: list([Type::Ptr]),
        results: list([Type::I64]),
        body: list([
            reserve(1),
            store(0),
            store(24),
            Op::Return {
                vals: list([Expr::binary(
                    BinaryOp::Or,
                    misalignment(1, align),
                    differs,
                    Type::I64,
                )]),
            },
        ]),
    }
}

fn bytes_moving_the_stack_by_every_multiple_of_16(calls: &str) -> String {
    format!(
        "#include <stdint.h>\n#include <string.h>\n\
         #define EACH(X) X(16) X(32) X(64) X(4096)\n\
         #define DECLARE(align) extern int64_t in_frame_##align(int64_t), \
         in_alloca_##align(int64_t), calls_in_frame_##align(int64_t);\n\
         EACH(DECLARE)\n\
         static int check(int64_t shift) {{\n\
           volatile char moved[shift * 16 + 1]; memset((void *)moved, 1, sizeof moved);\n\
           {calls}\n\
           return 0; }}\n\
         int main(void) {{ for (int64_t shift = 0; shift < 16; shift++) \
         if (check(shift)) return 1; return 0; }}\n"
    )
}

#[test]
fn stack_storage_is_aligned_as_it_asks() {
    let driver = bytes_moving_the_stack_by_every_multiple_of_16(
        "#define CHECK(align) if (in_frame_##align(shift) || in_alloca_##align(shift) || \
         calls_in_frame_##align(shift)) return 1;\n EACH(CHECK)",
    );
    run_everywhere("stack_alignment", &driver, |module| {
        for align in WIDE_ALIGNS {
            let frame = module.extern_globals.len() as u32;
            module.extern_globals.push(ExternGlobal {
                name: "__wcc_frame_32".into(),
                ty: Type::Ptr,
                mutable: true,
                size: 32,
                align,
            });
            let in_frame = module.functions.len() as u32;
            let bind = |idx| Op::LocalSet {
                idx,
                val: Expr::ExternGlobalAddr(frame),
            };
            export(
                module,
                &format!("in_frame_{align}"),
                aligned_storage(bind, align),
            );
            let allocate = |dst| Op::Alloca {
                size: constant(Type::I64, 32),
                align,
                dst,
            };
            export(
                module,
                &format!("in_alloca_{align}"),
                aligned_storage(allocate, align),
            );
            let mut caller = aligned_storage(bind, align);
            let call = |func_idx| Expr::Call {
                func_idx,
                args: list([Expr::LocalGet(0)]),
            };
            let in_narrower_frame = 0;
            let calls = Expr::binary(
                BinaryOp::Or,
                call(in_narrower_frame),
                call(in_frame),
                Type::I64,
            );
            let Some(Op::Return { vals }) = caller.body.last_mut() else {
                unreachable!()
            };
            vals[0] = Expr::binary(BinaryOp::Or, calls, vals[0].clone(), Type::I64);
            export(module, &format!("calls_in_frame_{align}"), caller);
        }
    });
}

fn calls_a_cold_function_in_a_loop(module: &mut Module) -> Function {
    let signature = u32::try_from(module.call_c_sigs.len()).unwrap();
    module.call_c_sigs.push(CallCSig {
        params: list([AbiType::I64, AbiType::F64, AbiType::I64]),
        ret: AbiType::I64,
        fixed_args: None,
    });
    let rescue = u32::try_from(module.extern_funcs.len()).unwrap();
    module.extern_funcs.push(ExternFunc {
        name: "rescue".into(),
        sig: signature,
        noreturn: false,
    });
    module.cold_extern_funcs.push(rescue);
    let (rounds, every, sum, scale, at) = (0, 1, 2, 3, 4);
    let local = Expr::LocalGet;
    let whole = |op, lhs, rhs| Expr::binary(op, lhs, rhs, Type::I64);
    let set = |idx, val| Op::LocalSet { idx, val };
    let label = |id| Op::Label {
        id,
        params: list([]),
    };
    let one = || constant(Type::I64, 1);
    Function {
        params: list([Type::I64, Type::I64, Type::I64, Type::F64]),
        locals: list([Type::I64]),
        results: list([Type::I64]),
        body: list([
            set(at, constant(Type::I64, 0)),
            label(0),
            Op::JmpIf {
                cond: whole(BinaryOp::Ge, local(at), local(rounds)),
                target: 3,
            },
            Op::JmpIf {
                cond: whole(
                    BinaryOp::Ne,
                    whole(BinaryOp::And, local(at), local(every)),
                    constant(Type::I64, 0),
                ),
                target: 1,
            },
            Op::CallC {
                func_idx: rescue,
                sig_override: None,
                args: list([local(at), local(scale), local(sum)]),
                sret_dst: None,
                ret_local: Some(sum),
            },
            label(1),
            set(
                sum,
                whole(
                    BinaryOp::Add,
                    whole(BinaryOp::Mul, local(sum), constant(Type::I64, 3)),
                    local(at),
                ),
            ),
            set(
                scale,
                Expr::binary(
                    BinaryOp::Add,
                    local(scale),
                    constant(Type::F64, 1),
                    Type::F64,
                ),
            ),
            set(at, whole(BinaryOp::Add, local(at), one())),
            Op::Jmp { target: 0 },
            label(3),
            Op::Return {
                vals: list([whole(BinaryOp::Add, local(sum), local(every))]),
            },
        ]),
    }
}

#[test]
fn values_held_across_a_cold_call_come_back_from_it() {
    let driver = "long long folds(long long rounds, long long every, long long sum, double scale);
long long rescue(long long at, double scale, long long sum) {
  volatile double held[40];
  for (int i = 0; i < 40; i++) held[i] = at * i + scale;
  return sum + at * 7 + (long long)(held[39] * 2);
}
int main(void) {
  for (long long every = 0; every < 9; every++) {
    long long sum = 5;
    double scale = 0.5;
    for (long long at = 0; at < 20; at++) {
      if (!(at & every)) sum = rescue(at, scale, sum);
      sum = sum * 3 + at;
      scale += 1;
    }
    if (folds(20, every, 5, 0.5) != sum + every) return (int)every + 1;
  }
  return 0;
}
";
    run_everywhere("cold_call", driver, |module| {
        let function = calls_a_cold_function_in_a_loop(module);
        export(module, "folds", function);
    });
}
