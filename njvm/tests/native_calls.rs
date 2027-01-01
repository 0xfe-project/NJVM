mod support;

use njvm_ir::*;
use std::fmt::Write;
use support::{Runner, LEVELS};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() >> 16) as usize % bound
    }

    fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len())]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    I8,
    U8,
    I16,
    U16,
    I32,
    I64,
    F32,
    F64,
    Pair,
    Doubles,
    Small,
    Large,
}

const PARAMETER_KINDS: [Kind; 11] = [
    Kind::I8,
    Kind::U8,
    Kind::I16,
    Kind::U16,
    Kind::I32,
    Kind::I64,
    Kind::F32,
    Kind::F64,
    Kind::Pair,
    Kind::Doubles,
    Kind::Small,
];
const RETURN_KINDS: [Kind; 9] = [
    Kind::I8,
    Kind::U16,
    Kind::I32,
    Kind::I64,
    Kind::F32,
    Kind::F64,
    Kind::Pair,
    Kind::Doubles,
    Kind::Large,
];
const DECLARATIONS: &str = "
#include <stdio.h>
typedef struct { long long a, b; } Pair;
typedef struct { double a, b; } Doubles;
typedef struct { int a; signed char b; } Small;
typedef struct { long long a, b, c; } Large;
static int failures;
static long long expected_note;
void note(long long depth) { failures += depth != expected_note; }
#define CHECK(c) do { if (!(c)) { failures++; printf(\"%s:%d %s\\n\", __func__, __LINE__, #c); } } while (0)
";

impl Kind {
    fn c_type(self) -> &'static str {
        match self {
            Kind::I8 => "signed char",
            Kind::U8 => "unsigned char",
            Kind::I16 => "short",
            Kind::U16 => "unsigned short",
            Kind::I32 => "int",
            Kind::I64 => "long long",
            Kind::F32 => "float",
            Kind::F64 => "double",
            Kind::Pair => "Pair",
            Kind::Doubles => "Doubles",
            Kind::Small => "Small",
            Kind::Large => "Large",
        }
    }

    fn abi(self) -> AbiType {
        match self {
            Kind::I8 => AbiType::I8,
            Kind::U8 => AbiType::U8,
            Kind::I16 => AbiType::I16,
            Kind::U16 => AbiType::U16,
            Kind::I32 => AbiType::I32,
            Kind::I64 => AbiType::I64,
            Kind::F32 => AbiType::F32,
            Kind::F64 => AbiType::F64,
            Kind::Pair => AbiType::Struct(AbiStructId(0)),
            Kind::Doubles => AbiType::Struct(AbiStructId(1)),
            Kind::Small => AbiType::Struct(AbiStructId(2)),
            Kind::Large => AbiType::Struct(AbiStructId(3)),
        }
    }

    fn is_aggregate(self) -> bool {
        matches!(self.abi(), AbiType::Struct(_))
    }

    fn ir(self) -> Type {
        self.abi().to_ir_type().unwrap_or(Type::Ptr)
    }

    fn literal(self, seed: i64) -> String {
        match self {
            Kind::I8 | Kind::I16 => format!("{}", -(seed % 100) - 1),
            Kind::U8 => format!("{}", 255 - seed % 100),
            Kind::U16 => format!("{}", 65535 - seed % 100),
            Kind::I32 => format!("{}", -1_000_000 - seed),
            Kind::I64 => format!("{}LL", -5_000_000_000 - seed),
            Kind::F32 => format!("{seed}.25f"),
            Kind::F64 => format!("{seed}.125"),
            Kind::Pair => format!("(Pair){{{seed}, -{seed} - 1}}"),
            Kind::Doubles => format!("(Doubles){{{seed}.5, -{seed}.75}}"),
            Kind::Small => format!("(Small){{{seed}, -7}}"),
            Kind::Large => format!("(Large){{{seed}, -{seed}, 77}}"),
        }
    }

    fn equals(self, left: &str, right: &str) -> String {
        match self {
            Kind::Pair | Kind::Doubles | Kind::Small => {
                format!("({left}).a == ({right}).a && ({left}).b == ({right}).b")
            }
            Kind::Large => format!(
                "({left}).a == ({right}).a && ({left}).b == ({right}).b && ({left}).c == ({right}).c"
            ),
            _ => format!("({left}) == ({right})"),
        }
    }
}

fn layouts() -> tracked_alloc::Vec<AbiStructLayout> {
    let layout = |size, align, fields: &[(u32, AbiType)]| AbiStructLayout {
        size,
        align,
        fields: fields
            .iter()
            .map(|&(offset, ty)| AbiField { offset, ty })
            .collect(),
    };
    [
        layout(16, 8, &[(0, AbiType::I64), (8, AbiType::I64)]),
        layout(16, 8, &[(0, AbiType::F64), (8, AbiType::F64)]),
        layout(8, 4, &[(0, AbiType::I32), (4, AbiType::I8)]),
        layout(
            24,
            8,
            &[(0, AbiType::I64), (8, AbiType::I64), (16, AbiType::I64)],
        ),
    ]
    .into_iter()
    .collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Callee {
    Extern,
    Pointer,
    LocalAddress,
    LocalFunction,
}

#[derive(Debug)]
struct Case {
    callee: Callee,
    params: Vec<Kind>,
    forwarded: Vec<usize>,
    ret: Kind,
    calls_first: bool,
    is_tail: bool,
}

impl Case {
    fn random(random: &mut Random) -> Case {
        let callee = random.pick(&[
            Callee::Extern,
            Callee::Pointer,
            Callee::LocalAddress,
            Callee::LocalFunction,
        ]);
        let scalars_only = callee == Callee::LocalFunction;
        let kinds: &[Kind] = if scalars_only {
            &[Kind::I32, Kind::I64, Kind::F32, Kind::F64]
        } else {
            &PARAMETER_KINDS
        };
        let count = random.pick(&[1, 2, 3, 4, 6, 8, 9, 12, 17]);
        let params: Vec<Kind> = (0..count).map(|_| random.pick(kinds)).collect();
        let forwarded = (0..random.below(count + 3))
            .map(|_| random.below(count))
            .collect();
        let ret = loop {
            let ret = random.pick(&RETURN_KINDS);
            if !scalars_only || kinds.contains(&ret) {
                break ret;
            }
        };
        Case {
            callee,
            params,
            forwarded,
            ret,
            calls_first: random.below(2) == 0,
            is_tail: random.below(3) != 0,
        }
    }

    fn callee_params(&self) -> Vec<Kind> {
        self.forwarded.iter().map(|&i| self.params[i]).collect()
    }

    fn add_to(&self, module: &mut Module, index: usize) {
        let signature = |params: &[Kind]| CallCSig {
            params: params.iter().map(|kind| kind.abi()).collect(),
            ret: self.ret.abi(),
            fixed_args: None,
        };
        let takes_pointer = self.callee == Callee::Pointer;
        let mut caller_signature = signature(&self.params);
        if takes_pointer {
            caller_signature.params.push(AbiType::Ptr);
        }
        let callee_sig = module.call_c_sigs.len() as u32;
        module.call_c_sigs.push(signature(&self.callee_params()));
        module.call_c_sigs.push(caller_signature);

        let hidden = usize::from(self.ret.is_aggregate());
        let mut params: tracked_alloc::Vec<Type> = tracked_alloc::Vec::new();
        params.extend((0..hidden).map(|_| Type::Ptr));
        params.extend(self.params.iter().map(|kind| kind.ir()));
        params.extend(takes_pointer.then_some(Type::Ptr));
        let results: tracked_alloc::Vec<Type> = (!self.ret.is_aggregate())
            .then(|| self.ret.ir())
            .into_iter()
            .collect();
        let args: tracked_alloc::Vec<Expr> = self
            .forwarded
            .iter()
            .map(|&i| Expr::LocalGet((hidden + i) as u32))
            .collect();

        let mut body = tracked_alloc::Vec::new();
        if self.calls_first {
            body.push(Op::CallC {
                func_idx: 0,
                sig_override: None,
                args: [Expr::Const {
                    ty: Type::I64,
                    val: ConstVal::I64(index as i64),
                }]
                .into_iter()
                .collect(),
                sret_dst: None,
                ret_local: None,
            });
        }
        let forwarder = module.functions.len() as u32 + 1;
        let extern_target = module.extern_funcs.len() as u32;
        module.extern_funcs.push(ExternFunc {
            name: format!("target_{index}").into(),
            sig: callee_sig,
            noreturn: false,
        });
        let tail = match self.callee {
            Callee::Extern => Op::ReturnCallC {
                func_idx: extern_target,
                args,
            },
            Callee::Pointer => Op::ReturnCallCIndirect {
                sig_idx: callee_sig,
                callee: Expr::LocalGet(params.len() as u32 - 1),
                args,
            },
            Callee::LocalAddress => Op::ReturnCallCIndirect {
                sig_idx: callee_sig,
                callee: Expr::FuncAddr(forwarder),
                args,
            },
            Callee::LocalFunction => Op::ReturnCall {
                func_idx: forwarder,
                args,
            },
        };
        let mut locals: tracked_alloc::Vec<Type> = tracked_alloc::Vec::new();
        if self.is_tail {
            body.push(tail);
        } else {
            let result = params.len() as u32;
            locals.push(results.first().copied().unwrap_or(Type::I32));
            body.extend(self.call_then_return(tail, result));
        }
        let export = |module: &mut Module, name: String, sig: u32, function: Function| {
            let index = module.functions.len() as u32;
            module.exports.push(Export {
                name: name.into(),
                index,
                kind: ExportKind::Function,
            });
            module.func_c_abi_sigs.push((index, sig));
            module.functions.push(function);
        };
        let function = |params, locals, body| Function {
            params,
            locals,
            results: results.clone(),
            body,
        };
        export(
            module,
            format!("caller_{index}"),
            callee_sig + 1,
            function(params, locals, body),
        );
        let mut forwarder_params: tracked_alloc::Vec<Type> = tracked_alloc::Vec::new();
        forwarder_params.extend((0..hidden).map(|_| Type::Ptr));
        forwarder_params.extend(self.callee_params().iter().map(|kind| kind.ir()));
        let forwarded = (hidden..forwarder_params.len())
            .map(|i| Expr::LocalGet(i as u32))
            .collect();
        let forward = [Op::ReturnCallC {
            func_idx: extern_target,
            args: forwarded,
        }]
        .into_iter()
        .collect();
        export(
            module,
            format!("forwarder_{index}"),
            callee_sig,
            function(forwarder_params, tracked_alloc::Vec::new(), forward),
        );
    }

    fn call_then_return(&self, tail: Op, result: u32) -> [Op; 2] {
        let sret_dst = self.ret.is_aggregate().then_some(Expr::LocalGet(0));
        let ret_local = sret_dst.is_none().then_some(result);
        let call = match tail {
            Op::ReturnCallC { func_idx, args } => Op::CallC {
                func_idx,
                sig_override: None,
                args,
                sret_dst,
                ret_local,
            },
            Op::ReturnCallCIndirect {
                sig_idx,
                callee,
                args,
            } => Op::CallCIndirect {
                sig_idx,
                callee,
                args,
                sret_dst,
                ret_local,
            },
            Op::ReturnCall { func_idx, args } => Op::LocalSet {
                idx: result,
                val: Expr::Call { func_idx, args },
            },
            other => panic!("{other:?} is not a tail call"),
        };
        let vals = ret_local.map(Expr::LocalGet).into_iter().collect();
        [call, Op::Return { vals }]
    }

    fn declare(&self, index: usize, driver: &mut String) {
        let ret = self.ret.c_type();
        let list = |kinds: &[Kind], extra: &str| {
            let mut names: Vec<String> = kinds
                .iter()
                .enumerate()
                .map(|(i, kind)| format!("{} p{i}", kind.c_type()))
                .collect();
            if !extra.is_empty() {
                names.push(extra.into());
            }
            if names.is_empty() {
                names.push("void".into());
            }
            names.join(", ")
        };
        let callee_params = self.callee_params();
        let extra = if self.callee == Callee::Pointer {
            "void *callee"
        } else {
            ""
        };
        writeln!(
            driver,
            "{ret} caller_{index}({});",
            list(&self.params, extra)
        )
        .unwrap();
        writeln!(
            driver,
            "{ret} target_{index}({}) {{",
            list(&callee_params, "")
        )
        .unwrap();
        for (position, (&source, kind)) in self.forwarded.iter().zip(&callee_params).enumerate() {
            let expected = kind.literal(source as i64 + 3);
            let equal = kind.equals(&format!("p{position}"), &expected);
            writeln!(driver, "  CHECK({equal});").unwrap();
        }
        writeln!(driver, "  return {};\n}}", self.ret.literal(index as i64)).unwrap();
    }

    fn call(&self, index: usize, driver: &mut String) {
        let mut args: Vec<String> = self
            .params
            .iter()
            .enumerate()
            .map(|(i, kind)| kind.literal(i as i64 + 3))
            .collect();
        if self.callee == Callee::Pointer {
            args.push(format!("target_{index}"));
        }
        let ret = self.ret.c_type();
        let equal = self.ret.equals("result", &self.ret.literal(index as i64));
        writeln!(
            driver,
            "  {{ expected_note = {index}; {ret} result = caller_{index}({}); CHECK({equal}); }}",
            args.join(", ")
        )
        .unwrap();
    }
}

fn empty_module(runner: Runner) -> Module {
    let mut module = Module::with_target_layout(runner.layout());
    module.abi_structs = layouts();
    module.call_c_sigs.push(CallCSig {
        params: [AbiType::I64].into_iter().collect(),
        ret: AbiType::Void,
        fixed_args: None,
    });
    module.extern_funcs.push(ExternFunc {
        name: "note".into(),
        sig: 0,
        noreturn: false,
    });
    module
}

#[test]
fn calls_deliver_arguments_and_results() {
    for runner in Runner::available() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut module = empty_module(runner);
        let mut driver = String::from(DECLARATIONS);
        let mut calls = String::new();
        let mut refused = 0;
        for index in 0..400 {
            let case = Case::random(&mut random);
            let mut alone = empty_module(runner);
            case.add_to(&mut alone, index);
            verify_module(&alone).unwrap_or_else(|error| panic!("{case:?}: {error:?}"));
            if let Err(error) = runner.compile(&alone, codegen_core::OptimizationLevel::O0) {
                assert!(
                    error.message().contains("more stack for arguments"),
                    "{case:?}: {error:?}"
                );
                refused += 1;
                continue;
            }
            case.add_to(&mut module, index);
            case.declare(index, &mut driver);
            case.call(index, &mut calls);
        }
        assert!(refused < 120, "{refused} of 400 cases were refused");
        writeln!(
            driver,
            "int main(void) {{\n{calls}  return failures != 0;\n}}"
        )
        .unwrap();
        for level in LEVELS {
            runner.run("calls", &module, level, &driver);
        }
    }
}

#[test]
fn tail_calls_do_not_grow_the_stack() {
    for runner in Runner::available() {
        let mut module = Module::with_target_layout(runner.layout());
        let signature = CallCSig {
            params: [AbiType::I64, AbiType::I64, AbiType::Ptr]
                .into_iter()
                .collect(),
            ret: AbiType::I64,
            fixed_args: None,
        };
        module.call_c_sigs.push(signature);
        module.extern_funcs.push(ExternFunc {
            name: "bounce".into(),
            sig: 0,
            noreturn: false,
        });
        let get = Expr::LocalGet;
        let constant = |value| Expr::Const {
            ty: Type::I64,
            val: ConstVal::I64(value),
        };
        let binary = |op, lhs, rhs| Expr::binary(op, lhs, rhs, Type::I64);
        let args: tracked_alloc::Vec<Expr> = [
            binary(BinaryOp::Sub, get(0), constant(1)),
            binary(BinaryOp::Add, get(1), get(0)),
            get(2),
        ]
        .into_iter()
        .collect();
        let leave = |tail: Op| {
            [
                Op::JmpIf {
                    cond: binary(BinaryOp::Ne, get(0), constant(0)),
                    target: 1,
                },
                Op::Return {
                    vals: [get(1)].into_iter().collect(),
                },
                Op::Label {
                    id: 1,
                    params: tracked_alloc::Vec::new(),
                },
                tail,
            ]
        };
        let tails = [
            (
                "through_local",
                Op::ReturnCall {
                    func_idx: 0,
                    args: args.clone(),
                },
            ),
            (
                "through_extern",
                Op::ReturnCallC {
                    func_idx: 0,
                    args: args.clone(),
                },
            ),
            (
                "through_pointer",
                Op::ReturnCallCIndirect {
                    sig_idx: 0,
                    callee: get(2),
                    args,
                },
            ),
        ];
        for (index, (name, tail)) in tails.into_iter().enumerate() {
            module.exports.push(Export {
                name: name.into(),
                index: index as u32,
                kind: ExportKind::Function,
            });
            module.functions.push(Function {
                params: [Type::I64, Type::I64, Type::Ptr].into_iter().collect(),
                locals: tracked_alloc::Vec::new(),
                results: [Type::I64].into_iter().collect(),
                body: leave(tail).into_iter().collect(),
            });
        }
        let driver = "
#ifdef __clang__
#define TAIL __attribute__((musttail))
#define JUMPS
#else
#define TAIL
#define JUMPS __attribute__((optimize(\"O2\")))
#endif
typedef long long F(long long, long long, void *);
F through_local, through_extern, through_pointer;
JUMPS long long bounce(long long n, long long sum, void *next) {
  TAIL return ((F *)next)(n, sum, next);
}
int main(void) {
  long long n = 1000000, sum = n * (n + 1) / 2;
  return through_local(n, 0, 0) != sum || through_extern(n, 0, through_extern) != sum
      || through_pointer(n, 0, through_pointer) != sum;
}
";
        for level in LEVELS {
            runner.run("deep-tail-calls", &module, level, driver);
        }
    }
}

#[test]
fn vectors_beyond_the_registers_arrive_whole() {
    const COUNT: u32 = 10;
    for runner in Runner::available() {
        let mut module = Module::with_target_layout(runner.layout());
        let sum = (1..COUNT).fold(Expr::LocalGet(0), |sum, i| Expr::SimdBinary {
            op: SimdBinaryOp::Add(SimdLaneShape::I32x4),
            lhs: Box::new(sum),
            rhs: Box::new(Expr::LocalGet(i)),
        });
        module.exports.push(Export {
            name: "sum".into(),
            index: 0,
            kind: ExportKind::Function,
        });
        module.functions.push(Function {
            params: (0..COUNT).map(|_| Type::V128).collect(),
            locals: tracked_alloc::Vec::new(),
            results: [Type::V128].into_iter().collect(),
            body: [Op::Return {
                vals: [sum].into_iter().collect(),
            }]
            .into_iter()
            .collect(),
        });
        let driver = "
typedef int V __attribute__((vector_size(16)));
V sum(V, V, V, V, V, V, V, V, V, V);
int main(void) {
  V v[10];
  for (int i = 0; i < 10; i++) v[i] = (V){i + 1, 10 * i, 100 * i, 1000 * i};
  V got = sum(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]);
  return got[0] != 55 || got[1] != 450 || got[2] != 4500 || got[3] != 45000;
}
";
        for level in LEVELS {
            runner.run("stack-vectors", &module, level, driver);
        }
    }
}
