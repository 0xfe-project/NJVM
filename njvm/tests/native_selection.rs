mod support;

use njvm_ir::*;
use std::fmt::Write;
use support::{Runner, LEVELS};

fn list<T>(items: impl IntoIterator<Item = T>) -> tracked_alloc::Vec<T> {
    items.into_iter().collect()
}

fn get(local: u32) -> Expr {
    Expr::LocalGet(local)
}

fn constant(ty: Type, value: i64) -> Expr {
    let val = match ty {
        Type::I64 | Type::U64 => ConstVal::I64(value),
        Type::F64 => ConstVal::F64((value as f64).to_bits()),
        _ => ConstVal::I32(value as i32),
    };
    Expr::Const { ty, val }
}

fn label(id: u32) -> Op {
    Op::Label {
        id,
        params: list([]),
    }
}

fn load(ty: MemType, base: u32, offset: u32) -> Expr {
    Expr::Load {
        ty,
        ptr: Box::new(get(base)),
        offset,
        align: 1,
    }
}

fn store(ty: MemType, base: u32, offset: u32, val: Expr) -> Op {
    Op::Store {
        ty,
        ptr: get(base),
        val,
        offset,
        align: 1,
    }
}

fn run_everywhere(name: &str, driver: &str, functions: &[(String, Function)]) {
    for runner in Runner::available() {
        let mut module = Module::with_target_layout(runner.layout());
        for (name, function) in functions {
            module.exports.push(Export {
                name: name.clone(),
                index: module.functions.len() as u32,
                kind: ExportKind::Function,
            });
            module.functions.push(function.clone());
        }
        for level in LEVELS {
            runner.run(name, &module, level, driver);
        }
    }
}

const WIDE: u32 = 0;
const NARROW: u32 = 1;
const TIMES: u32 = 2;
const SUM: u32 = 3;

fn branches_over(condition: &Expr, statements: usize) -> Function {
    let filler = || {
        (0..statements).map(|_| {
            let sum = load(MemType::F64, SUM, 0);
            let one = constant(Type::F64, 1);
            store(
                MemType::F64,
                SUM,
                0,
                Expr::binary(BinaryOp::Add, sum, one, Type::F64),
            )
        })
    };
    let jump = |cond, target| Op::JmpIf { cond, target };
    let is_over = Expr::binary(BinaryOp::Gt, get(TIMES), constant(Type::I32, 2), Type::I32);
    let mut body = list([jump(condition.clone(), 1)]);
    body.extend(filler());
    body.push(label(1));
    body.push(Op::LocalSet {
        idx: TIMES,
        val: Expr::binary(BinaryOp::Add, get(TIMES), constant(Type::I32, 1), Type::I32),
    });
    body.extend(filler());
    body.push(jump(is_over, 2));
    body.push(jump(condition.clone(), 1));
    body.push(label(2));
    body.push(Op::Return {
        vals: list([get(TIMES)]),
    });
    Function {
        params: list([Type::I64, Type::I32, Type::I32, Type::Ptr]),
        locals: list([]),
        results: list([Type::I32]),
        body,
    }
}

fn bit_conditions() -> Vec<(&'static str, Expr)> {
    use BinaryOp::{And, Eq, Ge, Gt, Lt, Ne};
    let binary = Expr::binary;
    let wide = |op, mask, kind, expected| {
        let masked = binary(op, get(WIDE), constant(Type::I64, mask), Type::I64);
        binary(kind, masked, constant(Type::I64, expected), Type::I64)
    };
    let narrow = |mask| binary(And, get(NARROW), constant(Type::I32, mask), Type::I32);
    let compared = |kind, local, ty, expected| binary(kind, get(local), constant(ty, expected), ty);
    vec![
        ("(x & 1) != 0", wide(And, 1, Ne, 0)),
        ("(x & 1) == 0", wide(And, 1, Eq, 0)),
        ("(x & 1) == 1", wide(And, 1, Eq, 1)),
        ("(x & 1) != 1", wide(And, 1, Ne, 1)),
        ("(x & 1) == 2", wide(And, 1, Eq, 2)),
        ("(x & 3) == 1", wide(And, 3, Eq, 1)),
        ("(x & 3) != 2", wide(And, 3, Ne, 2)),
        ("(x & 6) != 0", wide(And, 6, Ne, 0)),
        (
            "(x & 1LL << 40) == 1LL << 40",
            wide(And, 1 << 40, Eq, 1 << 40),
        ),
        ("(x & 1LL << 40) == 0", wide(And, 1 << 40, Eq, 0)),
        ("(x & 1LL << 63) != 0", wide(And, i64::MIN, Ne, 0)),
        ("(x | 1) == 1", wide(BinaryOp::Or, 1, Eq, 1)),
        ("(w & 0x80000000u) != 0", narrow(i64::from(i32::MIN))),
        ("(w & 4) != 0", narrow(4)),
        ("(w & 5) != 0", narrow(5)),
        ("x < 0", compared(Lt, WIDE, Type::I64, 0)),
        ("x >= 0", compared(Ge, WIDE, Type::I64, 0)),
        ("x > 0", compared(Gt, WIDE, Type::I64, 0)),
        ("x < 1", compared(Lt, WIDE, Type::I64, 1)),
        ("w < 0", compared(Lt, NARROW, Type::I32, 0)),
        ("w >= 0", compared(Ge, NARROW, Type::I32, 0)),
    ]
}

#[test]
fn branches_on_bits_and_signs_go_where_c_goes_however_far_it_is() {
    for statements in [1, 1_000, 3_000] {
        let mut functions = Vec::new();
        let mut driver = String::from("static int failures;\n");
        let mut calls = String::new();
        for (at, (text, condition)) in bit_conditions().into_iter().enumerate() {
            writeln!(
                driver,
                "int over_{at}(long long, int, int, double *);
static void check_{at}(long long x, int w) {{
  int taken = ({text}), times = taken ? 3 : 1;
  double sum = 0, want = {statements}.0 * (times + !taken);
  if (over_{at}(x, w, 0, &sum) != times || sum != want) failures++;
}}"
            )
            .unwrap();
            writeln!(calls, "    check_{at}(values[i], (int)values[j]);").unwrap();
            functions.push((format!("over_{at}"), branches_over(&condition, statements)));
        }
        writeln!(
            driver,
            "int main(void) {{
  long long values[] = {{0, 1, 2, 3, 4, 5, -1, -2, -4, 1LL << 31, 1LL << 32, 1LL << 40, 1LL << 63, (1LL << 40) - 1}};
  int count = sizeof values / sizeof *values;
  for (int i = 0; i < count; i++) for (int j = 0; j < count; j++) {{\n{calls}  }}
  return failures != 0;\n}}"
        )
        .unwrap();
        run_everywhere("bit-branches", &driver, &functions);
    }
}

#[test]
fn neighbouring_words_keep_their_places() {
    let (from, to, a, b) = (0, 1, 2, 3);
    let (word, half) = (MemType::I64, MemType::I32);
    let set = |idx, val| Op::LocalSet { idx, val };
    let swapped = |ty, bytes, value: Type| Function {
        params: list([Type::Ptr, Type::Ptr]),
        locals: list([value, value]),
        results: list([]),
        body: list([
            set(a, load(ty, from, bytes)),
            set(b, load(ty, from, 0)),
            store(ty, to, 0, get(a)),
            store(ty, to, bytes, get(b)),
            store(ty, to, 3 * bytes, constant(value, 0)),
            store(ty, to, 2 * bytes, get(a)),
            Op::Return { vals: list([]) },
        ]),
    };
    let follows = Function {
        params: list([Type::Ptr, Type::Ptr]),
        locals: list([]),
        results: list([]),
        body: list([
            set(from, load(MemType::Ptr, from, 0)),
            store(word, to, 0, load(word, from, 8)),
            store(word, to, 8, load(word, from, 16)),
            Op::Return { vals: list([]) },
        ]),
    };
    let driver = "
void swap_words(long long *, long long *); void swap_halves(int *, int *);
void follows(void *, long long *);
int main(void) {
  long long words[2] = {11, 22}, moved[5] = {9, 9, 9, 9, 9};
  int halves[2] = {-3, 44}, placed[5] = {9, 9, 9, 9, 9};
  struct { void *next; long long a, b; } last = {0, 5, 6}, first = {&last, 7, 8};
  swap_words(words, moved);
  swap_halves(halves, placed);
  if (moved[0] != 22 || moved[1] != 11 || moved[2] != 22 || moved[3] != 0 || moved[4] != 9) return 1;
  if (placed[0] != 44 || placed[1] != -3 || placed[2] != 44 || placed[3] != 0 || placed[4] != 9) return 2;
  follows(&first, moved);
  return moved[0] != 5 || moved[1] != 6 ? 3 : 0;
}";
    let functions = [
        ("swap_words".into(), swapped(word, 8, Type::I64)),
        ("swap_halves".into(), swapped(half, 4, Type::I32)),
        ("follows".into(), follows),
    ];
    run_everywhere("pairs", driver, &functions);
}

#[test]
fn a_store_is_dropped_only_when_nothing_reads_it_before_it_is_overwritten() {
    let (at, other, out) = (0, 1, 2);
    let word = MemType::I64;
    let number = |value| constant(Type::I64, value);
    let function = |body: Vec<Op>| Function {
        params: list([Type::Ptr, Type::Ptr, Type::Ptr]),
        locals: list([Type::I64]),
        results: list([]),
        body: list(body.into_iter().chain([Op::Return { vals: list([]) }])),
    };
    let functions = [
        (
            "overwritten".into(),
            function(vec![
                store(word, at, 0, number(0)),
                store(word, at, 8, number(0)),
                store(word, at, 0, number(3)),
                store(word, at, 8, number(0)),
            ]),
        ),
        (
            "read_through_another_pointer".into(),
            function(vec![
                store(word, at, 0, number(1)),
                store(word, out, 0, load(word, other, 0)),
                store(word, at, 0, number(2)),
            ]),
        ),
        (
            "partly_overwritten".into(),
            function(vec![
                store(word, at, 0, number(-1)),
                store(MemType::I32, at, 0, constant(Type::I32, 0)),
                store(MemType::I16, at, 10, constant(Type::I32, 0)),
                store(MemType::I8, at, 13, constant(Type::I32, 0)),
            ]),
        ),
        (
            "volatile_".into(),
            function(vec![
                store(word, at, 0, number(1)),
                Op::VolatileLoad {
                    ptr: get(other),
                    ty: word,
                    dst: 3,
                },
                store(word, out, 0, get(3)),
                store(word, at, 0, number(2)),
            ]),
        ),
    ];
    let driver = "
typedef long long word;
void overwritten(word *, word *, word *), read_through_another_pointer(word *, word *, word *);
void partly_overwritten(word *, word *, word *), volatile_(word *, word *, word *);
int main(void) {
  word a[3] = {9, 9, 9}, out = 0;
  overwritten(a, a, &out);
  if (a[0] != 3 || a[1] != 0 || a[2] != 9) return 1;
  read_through_another_pointer(a, a, &out);
  if (a[0] != 2 || out != 1) return 2;
  a[1] = -1;
  partly_overwritten(a, a, &out);
  if (a[0] != -1LL << 32 || (unsigned long long)a[1] != 0xffff00ff0000ffffull) return 3;
  volatile_(a, a, &out);
  return a[0] != 2 || out != 1 ? 4 : 0;
}";
    run_everywhere("overwritten", driver, &functions);
}

#[test]
fn a_right_shift_narrowed_to_a_word_keeps_the_low_bits_alone() {
    let (value, out) = (0, 1);
    let shifted = |by| {
        Expr::binary(
            BinaryOp::Shr,
            get(value),
            constant(Type::U64, by),
            Type::U64,
        )
    };
    let narrowed = |from: Expr| Expr::Convert {
        from: Type::U64,
        to: Type::I32,
        val: Box::new(from),
    };
    let function = |by: i64| Function {
        params: list([Type::U64, Type::Ptr]),
        locals: list([Type::U64, Type::I32]),
        results: list([Type::I32]),
        body: list([
            Op::LocalSet {
                idx: 2,
                val: shifted(by),
            },
            Op::LocalSet {
                idx: 3,
                val: narrowed(get(2)),
            },
            store(MemType::I64, out, 0, get(2)),
            Op::Return {
                vals: list([Expr::binary(
                    BinaryOp::Add,
                    get(3),
                    narrowed(shifted(by + 1)),
                    Type::I32,
                )]),
            },
        ]),
    };
    let mut driver = String::from("static int failures;\n");
    let mut calls = String::new();
    let mut functions = Vec::new();
    for by in [0, 2, 30, 31, 32, 40] {
        writeln!(
            driver,
            "unsigned field_{by}(unsigned long long, unsigned long long *);
static void check_{by}(unsigned long long x) {{
  unsigned long long out = 0;
  if (field_{by}(x, &out) != (unsigned)(x >> {by}) + (unsigned)(x >> {by} + 1) || out != x >> {by}) failures++;
}}"
        )
        .unwrap();
        writeln!(
            calls,
            "  check_{by}(0x8123456789abcdefull); check_{by}(~0ull); check_{by}(1ull << 34);"
        )
        .unwrap();
        functions.push((format!("field_{by}"), function(by)));
    }
    writeln!(
        driver,
        "int main(void) {{\n{calls}  return failures != 0;\n}}"
    )
    .unwrap();
    run_everywhere("fields", &driver, &functions);
}

#[test]
fn neighbouring_constant_stores_leave_the_bytes_each_would() {
    let header = |middle: Vec<Op>| {
        let mut body = vec![store(MemType::I32, 0, 0, constant(Type::I32, 1))];
        body.extend(middle);
        body.extend([
            store(MemType::I16, 0, 4, constant(Type::I32, -2)),
            store(MemType::I16, 0, 6, constant(Type::I32, 0x1234)),
            store(MemType::I8, 0, 9, constant(Type::I32, 0)),
            store(MemType::I8, 0, 8, constant(Type::I32, 0)),
            store(MemType::I8, 0, 11, constant(Type::I32, 7)),
            Op::Return { vals: list([]) },
        ]);
        let mut f = Function::new(
            list([Type::Ptr, Type::Ptr, Type::Ptr]),
            list([]),
            list([Type::I32]),
        );
        f.body = list(body);
        f
    };
    let read = |offset| {
        vec![
            Op::LocalSet {
                idx: 3,
                val: load(MemType::I32, 1, offset),
            },
            store(MemType::I32, 2, 0, get(3)),
        ]
    };
    let functions = [
        ("joined".into(), header(vec![])),
        ("read_between".into(), header(read(0))),
        ("read_later_bytes".into(), header(read(4))),
        (
            "written_between".into(),
            header(vec![store(MemType::I32, 1, 0, constant(Type::I32, 9))]),
        ),
    ];
    let driver = r#"
#include <string.h>
#include <stdio.h>
typedef void Body(unsigned char *, unsigned char *, int *);
Body joined, read_between, read_later_bytes, written_between;
static void show(Body *body, int from, int apart) {
  unsigned char bytes[40];
  int out = -1;
  memset(bytes, 0xee, sizeof bytes);
  body(bytes + from, bytes + from + apart, &out);
  for (int i = 0; i < 40; i++) printf("%02x", bytes[i]);
  printf(" %d\n", out);
}
static int expected(Body *body, int from, int apart, int reads, int writes) {
  unsigned char got[40], want[40];
  int out = -1, seen = -1, one = 1, nine = 9;
  memset(got, 0xee, 40);
  memset(want, 0xee, 40);
  body(got + from, got + from + apart, &out);
  unsigned char *a = want + from, *b = a + apart;
  memcpy(a, &one, 4);
  if (reads >= 0) memcpy(&seen, b + reads, 4);
  if (writes) memcpy(b, &nine, 4);
  memcpy(a + 4, "\xfe\xff\x34\x12\x00\x00", 6);
  a[11] = 7;
  if (!memcmp(got, want, 40) && out == seen) return 0;
  show(body, from, apart);
  return 1;
}
int main(void) {
  int bad = 0;
  for (int from = 0; from < 8; from++)
    for (int apart = 0; apart < 8; apart++) {
      bad += expected(joined, from, apart, -1, 0);
      bad += expected(read_between, from, apart, 0, 0);
      bad += expected(read_later_bytes, from, apart, 4, 0);
      bad += expected(written_between, from, apart, -1, 1);
    }
  return bad != 0;
}
"#;
    run_everywhere("neighbouring", driver, &functions);
}
