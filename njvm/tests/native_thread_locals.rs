mod support;

use codegen_core::{SectionKind, StaticDataInput, SymbolLinkage};
use njvm_ir::*;
use support::{Runner, LEVELS};

fn list<T>(items: impl IntoIterator<Item = T>) -> tracked_alloc::Vec<T> {
    items.into_iter().collect()
}

fn i64c(value: i64) -> Expr {
    Expr::Const {
        ty: Type::I64,
        val: ConstVal::I64(value),
    }
}

fn field(global: u32, offset: i64) -> Expr {
    let address = Expr::ExternGlobalAddr(global);
    let bytes = Expr::Const {
        ty: Type::Ptr,
        val: ConstVal::I64(offset),
    };
    Expr::binary(BinaryOp::Add, address, bytes, Type::Ptr)
}

fn load(ptr: Expr) -> Expr {
    Expr::Load {
        ty: MemType::I64,
        ptr: Box::new(ptr),
        offset: 0,
        align: 8,
    }
}

fn store(ptr: Expr, val: Expr) -> Op {
    Op::Store {
        ty: MemType::I64,
        ptr,
        val,
        offset: 0,
        align: 8,
    }
}

fn add_to(ptr: Expr, amount: Expr) -> Op {
    let sum = Expr::binary(BinaryOp::Add, load(ptr.clone()), amount, Type::I64);
    store(ptr, sum)
}

fn label(id: u32) -> Op {
    Op::Label {
        id,
        params: list([]),
    }
}

const STARTS_AT_FORTY: u32 = 0;
const STARTS_AT_ZERO: u32 = 1;

fn adds_to_one_of_two_in_a_loop() -> Function {
    let (times, sum) = (0, 1);
    let is_odd = Expr::binary(BinaryOp::And, Expr::LocalGet(times), i64c(1), Type::I64);
    let both = Expr::binary(
        BinaryOp::Add,
        load(field(STARTS_AT_FORTY, 8)),
        load(field(STARTS_AT_ZERO, 0)),
        Type::I64,
    );
    Function {
        params: list([Type::I64]),
        locals: list([Type::I64]),
        results: list([Type::I64]),
        body: list([
            label(0),
            Op::JmpIf {
                cond: Expr::binary(BinaryOp::Eq, Expr::LocalGet(times), i64c(0), Type::I64),
                target: 3,
            },
            Op::JmpIf {
                cond: Expr::binary(BinaryOp::Eq, is_odd, i64c(0), Type::I64),
                target: 1,
            },
            add_to(field(STARTS_AT_FORTY, 8), Expr::LocalGet(times)),
            Op::Jmp { target: 2 },
            label(1),
            add_to(field(STARTS_AT_ZERO, 0), Expr::LocalGet(times)),
            label(2),
            Op::LocalSet {
                idx: sum,
                val: Expr::binary(BinaryOp::Add, Expr::LocalGet(sum), both, Type::I64),
            },
            Op::LocalSet {
                idx: times,
                val: Expr::binary(BinaryOp::Sub, Expr::LocalGet(times), i64c(1), Type::I64),
            },
            Op::Jmp { target: 0 },
            label(3),
            Op::Return {
                vals: list([Expr::LocalGet(sum)]),
            },
        ]),
    }
}

fn module(runner: Runner, names: [&str; 2]) -> Module {
    let mut module = Module::with_target_layout(runner.layout());
    for name in names {
        module
            .extern_tls_globals
            .push(module.extern_globals.len() as u32);
        module.extern_globals.push(ExternGlobal {
            name: name.into(),
            ty: Type::I64,
            mutable: true,
            size: 16,
            align: 8,
        });
    }
    let address = Function {
        params: list([Type::I64, Type::F64]),
        locals: list([]),
        results: list([Type::Ptr]),
        body: list([
            store(field(STARTS_AT_FORTY, 0), Expr::LocalGet(0)),
            Op::Return {
                vals: list([field(STARTS_AT_FORTY, 8)]),
            },
        ]),
    };
    for (name, function) in [
        ("add_up", adds_to_one_of_two_in_a_loop()),
        ("address_of_forty", address),
    ] {
        module.exports.push(Export {
            name: name.into(),
            index: module.functions.len() as u32,
            kind: ExportKind::Function,
        });
        module.functions.push(function);
    }
    module
}

const DRIVER: &str = "
#include <pthread.h>
long long add_up(long long);
long long *address_of_forty(long long, double);
static int check(void) {
  if (forty.value != 40 || forty.before || zero) return 1;
  long long want = 0, a = 40, b = 0;
  for (long long i = 9; i; i--) { if (i & 1) a += i; else b += i; want += a + b; }
  if (add_up(9) != want || forty.value != a || zero != b) return 2;
  if (address_of_forty(77, 1) != &forty.value || forty.before != 77) return 3;
  return 0;
}
static void *in_thread(void *result) { *(int *)result = check(); return 0; }
int main(void) {
  int failed = check(), results[2];
  pthread_t threads[2];
  for (int i = 0; i < 2; i++) pthread_create(&threads[i], 0, in_thread, &results[i]);
  for (int i = 0; i < 2; i++) { pthread_join(threads[i], 0); failed |= results[i]; }
  return failed;
}
";

#[test]
fn code_reaches_thread_locals_that_c_defines() {
    if !Runner::available().contains(&Runner::Host) {
        return;
    }
    let definitions = "_Thread_local struct { long long before, value; } forty = {0, 40};
_Thread_local long long zero;
";
    let module = module(Runner::Host, ["forty", "zero"]);
    for level in LEVELS {
        let driver = format!("{definitions}{DRIVER}");
        Runner::Host.run("tls-use", &module, level, &driver);
    }
}

#[test]
fn c_reaches_thread_locals_that_a_module_defines() {
    if !Runner::available().contains(&Runner::Host) {
        return;
    }
    let declarations = "extern _Thread_local struct { long long before, value; } forty;
extern _Thread_local long long zero;
";
    let module = module(Runner::Host, ["own_forty", "own_zero"]);
    let padding = 16u64;
    let initial: Vec<u8> = [99i64, 99, 0, 40].map(i64::to_le_bytes).concat();
    for level in LEVELS {
        let sections = vec![
            StaticDataInput::tls_data(".tdata", 16, list(initial.clone()), None)
                .with_symbol("own_forty", padding),
            StaticDataInput::tls_bss(".tbss", 16, 32, None).with_symbol("own_zero", padding),
        ];
        let mut artifact = njvm::compile_artifact_with_options(
            Runner::Host.target(),
            &module,
            level,
            sections,
            false,
        )
        .unwrap();
        for (name, kind, size) in [
            ("forty", SectionKind::TlsData, 16),
            ("zero", SectionKind::TlsBss, 8),
        ] {
            let sections = &artifact.object.sections;
            let section = sections.iter().find(|s| s.kind == kind).unwrap().id;
            artifact.define_tls_symbol(name, section, padding, size, SymbolLinkage::Global);
        }
        let object = aot_core::emit_artifact_object(&artifact).unwrap();
        let driver = format!("{declarations}{DRIVER}");
        Runner::Host.run_object("tls-define", &object, level, &driver);
    }
}

#[test]
fn a_target_without_thread_local_support_is_an_error() {
    let mut module = module(Runner::Host, ["forty", "zero"]);
    module.target_layout = TargetLayout::darwin_x86_64();
    for level in LEVELS {
        let target = codegen_core::TargetSpec::darwin_x86_64_aot();
        let error = njvm::compile_artifact(target, &module, level, None).unwrap_err();
        assert!(
            format!("{error:?}").contains("thread-local"),
            "{level:?}: {error:?}"
        );
    }
}
