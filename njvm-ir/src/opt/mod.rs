//! Target-independent optimization of NJVM-IR modules.
//!
//! The passes run after computed-goto lowering and before a backend lowers the
//! module, so the native JIT and the native AOT object share one optimizer.
//! Level O0 leaves the module exactly as the frontend emitted it.
//!
//! Every pass is semantics preserving for a verified module, and the module is
//! verified again by the backend after optimization.

pub mod cfg;
mod copies;
pub mod fold;
mod frame;
pub mod inline;
mod liveness;
pub mod local;
pub mod loops;
mod noreturn;
mod specialize;
mod tail_call;
mod thread_jumps;
mod thread_locals;
mod unroll;
pub mod vectorize;

use crate::module::{ExternFunc, ExternGlobal, Function, Module};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    O0,
    O1,
    O2,
    O3,
}

impl Level {
    pub fn from_u8(n: u8) -> Option<Self> {
        match n {
            0 => Some(Level::O0),
            1 => Some(Level::O1),
            2 => Some(Level::O2),
            3 => Some(Level::O3),
            _ => None,
        }
    }

    fn cse(self) -> bool {
        self >= Level::O2
    }

    fn licm(self) -> bool {
        self >= Level::O2
    }

    fn inline(self) -> inline::Limits {
        if self >= Level::O2 {
            inline::Limits::FASTER_THAN_THE_CALL
        } else {
            inline::Limits::NO_LARGER_THAN_THE_CALL
        }
    }

    fn vectorize(self) -> bool {
        self >= Level::O2
    }
}

pub fn optimize_module(m: &mut Module, level: Level) -> bool {
    if level == Level::O0 {
        return false;
    }
    let mut changed = each_function(m, &|f, externs| prepare(f, level, externs));
    changed |= noreturn::module(m);
    changed |= inline::module(m, level.inline(), &|f, globals, functions| {
        optimize_with_frame(f, level, Externs { globals, functions });
    });
    let thread_locals = m.extern_tls_globals.clone();
    changed |= each_function(m, &|f, externs| {
        optimize_with_frame(f, level, externs) | thread_locals::share_addresses(f, &thread_locals)
    });
    changed | tail_call::module(m)
}

#[derive(Clone, Copy, Default)]
struct Externs<'a> {
    globals: &'a [ExternGlobal],
    functions: &'a [ExternFunc],
}

type FunctionPass<'a> = &'a (dyn Fn(&mut Function, Externs) -> bool + Sync);

fn each_function(m: &mut Module, pass: FunctionPass) -> bool {
    let externs = Externs {
        globals: &m.extern_globals,
        functions: &m.extern_funcs,
    };
    let run = |functions: &mut [Function]| {
        functions
            .iter_mut()
            .fold(false, |changed, f| pass(f, externs) | changed)
    };
    #[cfg(feature = "parallel")]
    {
        let n = m.functions.len();
        let threads = std::thread::available_parallelism()
            .map_or(1, |p| p.get())
            .min(n);
        if threads > 1 && n >= 16 {
            return std::thread::scope(|s| {
                let workers: std::vec::Vec<_> = m
                    .functions
                    .chunks_mut(n.div_ceil(threads))
                    .map(|chunk| s.spawn(|| run(chunk)))
                    .collect();
                workers
                    .into_iter()
                    .fold(false, |changed, worker| worker.join().unwrap() | changed)
            });
        }
    }
    run(&mut m.functions)
}

fn prepare(f: &mut Function, level: Level, externs: Externs) -> bool {
    let mut changed = copies::expand(f, externs.functions, level.vectorize());
    changed |= cfg::simplify(&mut f.body);
    changed |= fold::body(&mut f.body);
    changed |= local::simplify(f, level.cse());
    changed | frame::promote(f, externs.globals)
}

/// Optimize one function in place. Returns true when it changed something.
pub fn optimize_function(f: &mut Function, level: Level) -> bool {
    level != Level::O0 && optimize_with_frame(f, level, Externs::default())
}

fn optimize_with_frame(f: &mut Function, level: Level, externs: Externs) -> bool {
    let mut changed = false;
    for _ in 0..3 {
        changed |= cfg::simplify(&mut f.body);
        changed |= fold::body(&mut f.body);
        changed |= local::simplify(f, level.cse());
        changed |= copies::expand(f, externs.functions, level.vectorize());
        changed |= frame::promote(f, externs.globals);
        if level.cse() {
            changed |= thread_jumps::body(f);
        }
        let unrolled = level.vectorize() && unroll::body(f);
        changed |= unrolled;
        if level.licm() {
            changed |= loops::body(f);
        }
        if !unrolled {
            break;
        }
    }
    if level.vectorize() {
        if vectorize::vectorize_loops(f) {
            changed = true;
            cfg::simplify(&mut f.body);
            fold::body(&mut f.body);
            local::simplify(f, level.cse());
        }
    }
    if level.cse() && local::name_loads(f) {
        changed = true;
        local::simplify(f, true);
    }
    cfg::simplify(&mut f.body);
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;

    use crate::collections::{vec, Vec};
    use crate::computed_goto::visit_expr;
    use crate::expr::Expr;
    use crate::module::{AbiField, AbiStructLayout, CallCSig, Export, ExportKind};
    use crate::op::Op;
    use crate::types::{AbiStructId, AbiType, BinaryOp, ConstVal, MemType, TargetLayout, Type};

    fn i32c(v: i32) -> Expr {
        Expr::Const {
            ty: Type::I32,
            val: ConstVal::I32(v),
        }
    }

    fn read(i: u32) -> Expr {
        Expr::LocalGet(i)
    }

    fn set(i: u32, val: Expr) -> Op {
        Op::LocalSet { idx: i, val }
    }

    fn label(id: u32) -> Op {
        Op::Label { id, params: vec![] }
    }

    fn run(body: Vec<Op>, locals: usize) -> Vec<Op> {
        run_at(body, locals, Level::O1)
    }

    fn run_at(body: Vec<Op>, locals: usize, level: Level) -> Vec<Op> {
        let mut f = Function::new(vec![], vec![], vec![Type::I32; locals]);
        f.body = body;
        optimize_function(&mut f, level);
        f.body
    }

    /// `int r = (n < 5) ? 11 : 22;` branches in the middle of a block: the
    /// statements after the branch belong to the taken path only. The branch
    /// must survive even though its target is the block that follows it.
    #[test]
    fn keeps_a_branch_that_is_not_the_last_statement_of_its_block() {
        let body = vec![
            Op::JmpIf {
                cond: Expr::Binary {
                    op: BinaryOp::Lt,
                    lhs: Box::new(read(0)),
                    rhs: Box::new(i32c(5)),
                    ty: Type::I32,
                },
                target: 1,
            },
            set(3, i32c(11)),
            Op::Jmp { target: 2 },
            label(1),
            set(3, i32c(22)),
            label(2),
            Op::Return {
                vals: vec![read(3)],
            },
        ];
        let out = run(body, 4);
        assert!(
            out.iter().any(|o| matches!(o, Op::JmpIf { .. })),
            "the conditional branch was removed: {out:#?}"
        );
        // Both constants still reach the return, so neither arm was dropped.
        assert!(out.contains(&set(3, i32c(11))), "{out:#?}");
        assert!(out.contains(&set(3, i32c(22))), "{out:#?}");
    }

    /// A branch to the block that follows it *is* redundant, and the value it
    /// reads stays evaluated for its side effects.
    #[test]
    fn drops_a_branch_that_is_the_last_statement_of_its_block() {
        let body = vec![
            set(0, i32c(1)),
            Op::JmpIf {
                cond: read(0),
                target: 1,
            },
            label(1),
            Op::Return {
                vals: vec![read(0)],
            },
        ];
        let out = run(body, 2);
        assert!(
            !out.iter().any(|o| matches!(o, Op::JmpIf { .. })),
            "the redundant branch survived: {out:#?}"
        );
    }

    /// A select on a constant condition becomes the arm it takes, and never the
    /// other one.
    #[test]
    fn folds_select_on_a_constant_condition() {
        for (cond, want) in [(0, 22), (1, 11)] {
            let body = vec![
                set(
                    0,
                    Expr::Select {
                        cond: Box::new(i32c(cond)),
                        then_val: Box::new(i32c(11)),
                        else_val: Box::new(i32c(22)),
                    },
                ),
                Op::Return {
                    vals: vec![read(0)],
                },
            ];
            let out = run(body, 1);
            assert_eq!(
                out.as_slice(),
                [Op::Return {
                    vals: vec![i32c(want)]
                }],
                "cond {cond} did not fold to {want}: {out:#?}"
            );
        }
    }

    /// A copy of a constant local is replaced by the constant, and the local it
    /// read keeps its own value.
    #[test]
    fn propagates_a_constant_into_later_reads() {
        let body = vec![
            set(0, i32c(7)),
            set(1, read(0)),
            Op::Return {
                vals: vec![read(1)],
            },
        ];

        let out = run(body, 2);
        assert_eq!(
            out.as_slice(),
            [Op::Return {
                vals: vec![i32c(7)]
            }]
        );
    }

    fn bin(op: BinaryOp, lhs: Expr, rhs: Expr) -> Expr {
        Expr::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            ty: Type::I32,
        }
    }

    fn invariant_loop(inv: Op) -> Vec<Op> {
        vec![
            set(0, i32c(0)),
            Op::Jmp { target: 1 },
            label(1),
            Op::JmpIf {
                cond: bin(BinaryOp::Ge, read(0), read(1)),
                target: 2,
            },
            inv,
            Op::JmpIf {
                cond: read(2),
                target: 2,
            },
            set(0, bin(BinaryOp::Add, read(0), i32c(1))),
            Op::Jmp { target: 1 },
            label(2),
            Op::Return {
                vals: vec![read(0)],
            },
        ]
    }

    fn at(out: &[Op], inside: fn(&Op) -> bool) -> usize {
        out.iter().position(inside).unwrap()
    }

    fn is_inv(o: &Op) -> bool {
        matches!(o, Op::LocalSet { idx: 2, .. })
    }

    fn is_header(o: &Op) -> bool {
        matches!(o, Op::Label { id: 1, .. })
    }

    /// \`n * 4\` does not change inside the loop, so it is computed once in front
    /// of it. \`i + 1\` does change and stays where it is.
    #[test]
    fn moves_an_invariant_computation_out_of_a_loop() {
        let body = invariant_loop(set(2, bin(BinaryOp::Mul, read(1), i32c(4))));
        let out = run_at(body, 3, Level::O2);
        assert!(
            at(&out, is_inv) < at(&out, is_header),
            "still inside the loop: {out:#?}"
        );
        assert_eq!(out.iter().filter(|o| is_inv(o)).count(), 1);
        let step = set(0, bin(BinaryOp::Add, read(0), i32c(1)));
        assert!(out.contains(&step), "the loop lost its step: {out:#?}");
    }

    /// A loop that can run zero times keeps its work: the path that leaves
    /// before the body ran never computed it, so moving it would add work and
    /// traps to that path.
    #[test]
    fn keeps_the_work_of_a_loop_that_may_run_no_iterations() {
        let body = vec![
            set(0, i32c(0)),
            Op::Jmp { target: 1 },
            label(1),
            Op::JmpIf {
                cond: bin(BinaryOp::Ge, read(0), read(1)),
                target: 3,
            },
            Op::Jmp { target: 4 },
            label(4),
            set(2, bin(BinaryOp::Mul, read(1), i32c(4))),
            set(0, bin(BinaryOp::Add, read(0), i32c(1))),
            Op::Jmp { target: 1 },
            label(3),
            Op::Return {
                vals: vec![read(2)],
            },
        ];
        let out = run_at(body, 3, Level::O2);
        assert!(
            at(&out, is_inv) > at(&out, is_header),
            "hoisted out of a zero-trip loop: {out:#?}"
        );
    }

    /// \`i + 1\` reads what the loop writes, so it is not invariant.
    #[test]
    fn keeps_a_computation_that_carries_across_iterations() {
        let body = invariant_loop(set(2, bin(BinaryOp::Add, read(0), i32c(1))));
        let out = run_at(body, 3, Level::O2);
        assert!(
            at(&out, is_inv) > at(&out, is_header),
            "a loop-carried value moved: {out:#?}"
        );
    }

    #[test]
    fn keeps_a_constant_store_that_only_one_arm_of_the_loop_makes() {
        let body = vec![
            set(0, i32c(0)),
            Op::Jmp { target: 1 },
            label(1),
            Op::JmpIf {
                cond: read(1),
                target: 2,
            },
            set(2, i32c(-9)),
            Op::Jmp { target: 3 },
            label(2),
            set(0, bin(BinaryOp::Add, read(0), i32c(1))),
            label(3),
            Op::JmpIf {
                cond: bin(BinaryOp::Lt, read(0), i32c(5)),
                target: 1,
            },
            Op::Return {
                vals: vec![read(2)],
            },
        ];
        let out = run_at(body, 3, Level::O2);
        assert!(
            at(&out, is_inv) > at(&out, is_header),
            "the store left its arm: {out:#?}"
        );
    }

    #[test]
    fn keeps_a_store_whose_local_the_loop_reads_first() {
        let body = vec![
            set(0, i32c(0)),
            set(2, read(3)),
            Op::Jmp { target: 1 },
            label(1),
            set(0, bin(BinaryOp::Add, read(0), read(2))),
            set(2, bin(BinaryOp::Mul, read(1), i32c(4))),
            Op::JmpIf {
                cond: bin(BinaryOp::Lt, read(0), i32c(5)),
                target: 1,
            },
            Op::Return {
                vals: vec![read(0)],
            },
        ];
        let out = run_at(body, 4, Level::O2);
        let last_store = out.iter().rposition(is_inv).unwrap();
        assert!(
            last_store > at(&out, is_header),
            "the first iteration would read the hoisted value: {out:#?}"
        );
    }

    #[test]
    fn an_inlined_callee_starts_with_zeroed_locals() {
        let mut callee = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::I32]);
        callee.body = vec![
            Op::JmpIf {
                cond: read(0),
                target: 1,
            },
            set(1, i32c(7)),
            label(1),
            Op::Return {
                vals: vec![read(1)],
            },
        ];
        let mut caller = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::I32]);
        caller.body = vec![
            set(
                1,
                Expr::Call {
                    func_idx: 0,
                    args: vec![read(0)],
                },
            ),
            Op::Return {
                vals: vec![read(1)],
            },
        ];
        let mut m = Module::new();
        m.functions = vec![callee, caller];
        inline::module(&mut m, Level::O2.inline(), &|_, _, _| {});
        assert!(
            m.functions[1].body.contains(&set(3, i32c(0))),
            "{:#?}",
            m.functions[1].body
        );
    }

    #[test]
    fn leaves_loops_alone_below_o2() {
        let body = invariant_loop(set(2, bin(BinaryOp::Mul, read(1), i32c(4))));
        let out = run_at(body, 3, Level::O1);
        assert!(
            at(&out, is_inv) > at(&out, is_header),
            "O1 moved it: {out:#?}"
        );
    }

    /// Chained invariants whose op index exceeds `blocks.len()` must index `dom`
    /// by block id rather than op index, and hoist both statements in order.
    #[test]
    fn hoists_chained_invariants_when_op_index_exceeds_block_count() {
        let body = vec![
            set(0, i32c(0)),
            // Pad preheader with enough ops so loop body op indices exceed blocks.len().
            set(4, i32c(1)),
            set(4, i32c(2)),
            set(4, i32c(3)),
            set(4, i32c(4)),
            set(4, i32c(5)),
            set(4, i32c(6)),
            Op::Jmp { target: 1 },
            label(1),
            set(2, bin(BinaryOp::Mul, read(1), i32c(4))),
            set(3, bin(BinaryOp::Add, read(2), i32c(1))),
            set(0, bin(BinaryOp::Add, read(0), i32c(1))),
            Op::JmpIf {
                cond: bin(BinaryOp::Ge, read(0), read(1)),
                target: 2,
            },
            Op::Jmp { target: 1 },
            label(2),
            Op::Return {
                vals: vec![read(3)],
            },
        ];
        let out = run_at(body, 5, Level::O2);
        let is_inv2 = |o: &Op| matches!(o, Op::LocalSet { idx: 3, .. });
        assert!(
            at(&out, is_inv) < at(&out, is_header),
            "first invariant did not hoist: {out:#?}"
        );
        assert!(
            at(&out, is_inv2) < at(&out, is_header),
            "chained invariant did not hoist: {out:#?}"
        );
        assert!(
            at(&out, is_inv) < at(&out, is_inv2),
            "hoisted order reversed: {out:#?}"
        );
    }

    fn module_of(functions: Vec<Function>) -> Module {
        let mut m = Module::default();
        m.functions = functions;
        m
    }

    fn leaf(result: Expr) -> Function {
        let mut f = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::I32]);
        f.body = vec![
            Op::LocalSet {
                idx: 1,
                val: result,
            },
            Op::Return {
                vals: vec![read(1)],
            },
        ];
        f
    }

    fn calls_after(level: Level, callee_statements: usize) -> usize {
        let bump = || set(1, Expr::binary(BinaryOp::Xor, read(1), read(0), Type::I32));
        let mut callee = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::I32]);
        callee.body = (0..callee_statements).map(|_| bump()).collect();
        callee.body.push(Op::Return {
            vals: vec![read(1)],
        });
        let call = |arg| Expr::Call {
            func_idx: 0,
            args: vec![arg],
        };
        let mut caller = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::I32]);
        caller.body = (0..4).map(|_| set(1, call(read(0)))).collect();
        caller.body.push(Op::Return {
            vals: vec![read(1)],
        });
        let mut m = module_of(vec![callee, caller]);
        inline::module(&mut m, level.inline(), &|_, _, _| {});
        let is_call = |o: &&Op| {
            matches!(
                o,
                Op::LocalSet {
                    val: Expr::Call { .. },
                    ..
                }
            )
        };
        m.functions[1].body.iter().filter(is_call).count()
    }

    #[test]
    fn what_is_inlined_grows_with_the_level() {
        assert_eq!(calls_after(Level::O1, 4), 0);
        assert_eq!(calls_after(Level::O1, 30), 4);
        assert_eq!(calls_after(Level::O2, 30), 0);
        assert_eq!(calls_after(Level::O2, 100), 4);
    }

    #[test]
    fn inlines_a_small_leaf_function() {
        let callee = leaf(bin(BinaryOp::Mul, read(0), read(0)));
        let mut main = Function::new(vec![], vec![Type::I32], vec![Type::I32, Type::I32]);
        main.body = vec![
            Op::LocalSet {
                idx: 1,
                val: Expr::Call {
                    func_idx: 0,
                    args: vec![i32c(5)],
                },
            },
            Op::Return {
                vals: vec![read(1)],
            },
        ];
        let mut m = module_of(vec![callee, main]);
        assert!(inline::module(&mut m, Level::O2.inline(), &|_, _, _| {}));
        let body = &m.functions[1].body;
        assert!(
            !body.iter().any(|o| matches!(
                o,
                Op::LocalSet {
                    val: Expr::Call { .. },
                    ..
                }
            )),
            "the call is still there: {body:#?}"
        );
        // The result lands in local 1 of the caller, and the multiply is now
        // computed from the copy of the parameter.
        assert!(body
            .iter()
            .any(|o| matches!(o, Op::LocalSet { idx: 2, .. })));
        assert!(body
            .iter()
            .any(|o| matches!(o, Op::LocalSet { idx: 1, .. })));
        assert!(
            m.functions[1].locals.len() >= 3,
            "slice of locals: {:?}",
            m.functions[1].locals
        );
    }

    fn calls_to(f: &Function, callee: u32) -> usize {
        let calls = |o: &&Op| {
            matches!(o, Op::Call { func_idx, .. } | Op::ReturnCall { func_idx, .. }
                | Op::LocalSet { val: Expr::Call { func_idx, .. }, .. } if *func_idx == callee)
        };
        f.body.iter().filter(calls).count()
    }

    fn passes_on_to(func_idx: u32) -> Function {
        let mut f = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::I32]);
        f.body = vec![
            Op::JmpIf {
                cond: read(0),
                target: 1,
            },
            Op::Return {
                vals: vec![i32c(9)],
            },
            label(1),
            Op::ReturnCall {
                func_idx,
                args: vec![bin(BinaryOp::Sub, read(0), i32c(1))],
            },
        ];
        f
    }

    #[test]
    fn functions_that_call_each_other_are_expanded_once() {
        let mut main = Function::new(vec![], vec![Type::I32], vec![Type::I32]);
        main.body = vec![
            set(
                0,
                Expr::Call {
                    func_idx: 0,
                    args: vec![i32c(5)],
                },
            ),
            Op::Return {
                vals: vec![read(0)],
            },
        ];
        let mut m = module_of(vec![passes_on_to(1), passes_on_to(0), main]);
        assert!(inline::module(&mut m, Level::O2.inline(), &|_, _, _| {}));
        crate::verify::verify_module(&m).unwrap();
        let main = &m.functions[2];
        assert!(!main.body.iter().any(|o| o.is_return_call()), "{main:#?}");
        assert_eq!(calls_to(main, 0) + calls_to(main, 1), 1, "{main:#?}");
        assert!(m.functions.iter().all(|f| f.body.len() < 40));
    }

    #[test]
    fn a_tail_call_is_replaced_by_a_body_that_leaves_the_caller() {
        let mut long = leaf(read(0));
        long.body = (0..70)
            .map(|_| set(0, bin(BinaryOp::Mul, read(0), read(0))))
            .chain(long.body.iter().cloned())
            .collect();
        let mut caller = Function::new(vec![Type::I32], vec![Type::I32], vec![]);
        caller.body = vec![Op::ReturnCall {
            func_idx: 0,
            args: vec![read(0)],
        }];
        let mut m = module_of(vec![passes_on_to(2), caller, long]);
        m.exports.push(Export {
            name: "long".into(),
            index: 2,
            kind: ExportKind::Function,
        });
        assert!(inline::module(&mut m, Level::O2.inline(), &|_, _, _| {}));
        crate::verify::verify_module(&m).unwrap();
        let caller = &m.functions[1];
        assert_eq!(calls_to(caller, 0), 0, "{caller:#?}");
        let tail_calls = caller.body.iter().filter(|o| o.is_return_call()).count();
        assert_eq!(tail_calls, 1, "{caller:#?}");
    }

    const FRAME: Expr = Expr::ExternGlobalAddr(0);

    fn frame_at(offset: i64) -> Expr {
        Expr::binary(
            BinaryOp::Add,
            read(1),
            Expr::Const {
                ty: Type::Ptr,
                val: ConstVal::I64(offset),
            },
            Type::Ptr,
        )
    }

    fn store(ty: MemType, ptr: Expr, val: Expr) -> Op {
        Op::Store {
            ty,
            ptr,
            val,
            offset: 0,
            align: 1,
        }
    }

    fn load(ty: MemType, ptr: Expr) -> Expr {
        Expr::Load {
            ty,
            ptr: ptr.boxed(),
            offset: 0,
            align: 1,
        }
    }

    fn with_frame(body: Vec<Op>) -> Function {
        let mut m = Module::with_target_layout(TargetLayout::linux_arm64());
        m.extern_globals.push(ExternGlobal {
            name: "__wcc_frame_32".into(),
            ty: Type::Ptr,
            mutable: true,
            size: 32,
            align: 16,
        });
        let mut f = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::Ptr, Type::Ptr]);
        f.body = vec![set(1, FRAME)];
        f.body.extend(body);
        m.functions.push(f);
        crate::verify::verify_module(&m).unwrap();
        optimize_module(&mut m, Level::O2);
        crate::verify::verify_module(&m).unwrap();
        m.functions.pop().unwrap()
    }

    fn touches_memory(f: &Function) -> bool {
        let mut touches = false;
        for o in f.body.iter() {
            touches |= matches!(o, Op::Store { .. });
            crate::computed_goto::for_each_expr(o, &mut |e| {
                visit_expr(e, &mut |x| touches |= matches!(x, Expr::Load { .. }))
            });
        }
        touches
    }

    #[test]
    fn frame_memory_whose_address_stays_inside_becomes_a_local() {
        let f = with_frame(vec![
            store(MemType::I32, frame_at(8), read(0)),
            set(2, frame_at(4)),
            Op::JmpIf {
                cond: read(0),
                target: 1,
            },
            store(MemType::I32, frame_at(8), i32c(3)),
            label(1),
            Op::Return {
                vals: vec![load(
                    MemType::I32,
                    Expr::binary(
                        BinaryOp::Add,
                        read(2),
                        Expr::Const {
                            ty: Type::Ptr,
                            val: ConstVal::I64(4),
                        },
                        Type::Ptr,
                    ),
                )],
            },
        ]);
        assert!(!touches_memory(&f), "{f:#?}");
        assert!(!f.body.contains(&set(1, FRAME)), "{f:#?}");
    }

    fn reinterprets_bits(f: &Function) -> bool {
        let mut reinterprets = false;
        for o in f.body.iter() {
            crate::computed_goto::for_each_expr(o, &mut |e| {
                visit_expr(e, &mut |x| {
                    reinterprets |= matches!(x, Expr::Bitcast { .. });
                })
            });
        }
        reinterprets
    }

    fn convert(from: Type, to: Type, val: Expr) -> Expr {
        Expr::Convert {
            from,
            to,
            val: val.boxed(),
        }
    }

    #[test]
    fn a_double_copied_as_an_integer_stays_a_double() {
        let whole_copy = Op::MemoryCopy {
            dest: frame_at(8),
            src: frame_at(0),
            len: i32c(8),
        };
        let word_copy = store(MemType::I64, frame_at(8), load(MemType::I64, frame_at(0)));
        for copy in [whole_copy, word_copy] {
            let f = with_frame(vec![
                store(
                    MemType::F64,
                    frame_at(0),
                    convert(Type::I32, Type::F64, read(0)),
                ),
                copy,
                Op::Return {
                    vals: vec![convert(
                        Type::F64,
                        Type::I32,
                        load(MemType::F64, frame_at(8)),
                    )],
                },
            ]);
            assert!(!touches_memory(&f) && !reinterprets_bits(&f), "{f:#?}");
        }
    }

    #[test]
    fn inlined_aggregates_of_different_types_all_become_locals() {
        let mut m = Module::with_target_layout(TargetLayout::linux_arm64());
        let mut add_doubling_function = |ty: AbiType, memory: MemType| {
            let id = m.abi_structs.len() as u32;
            m.abi_structs.push(AbiStructLayout {
                size: 8,
                align: 8,
                fields: vec![AbiField { offset: 0, ty }],
            });
            let aggregate = AbiType::Struct(AbiStructId(id));
            m.call_c_sigs.push(CallCSig {
                params: vec![aggregate],
                ret: aggregate,
                fixed_args: None,
            });
            m.func_c_abi_sigs.push((id, id));
            let mut f = Function::new(vec![Type::Ptr, Type::Ptr], vec![], vec![]);
            let value = load(memory, read(1));
            let doubled = Expr::binary(
                BinaryOp::Add,
                value.clone(),
                value,
                ty.to_ir_type().unwrap(),
            );
            f.body = vec![store(memory, read(0), doubled), Op::Return { vals: vec![] }];
            m.functions.push(f);
        };
        add_doubling_function(AbiType::F64, MemType::F64);
        add_doubling_function(AbiType::I64, MemType::I64);
        m.extern_globals.push(ExternGlobal {
            name: "__wcc_frame_32".into(),
            ty: Type::Ptr,
            mutable: true,
            size: 32,
            align: 16,
        });
        let call = |callee: u32, object: i64| Op::CallCIndirect {
            sig_idx: callee,
            callee: Expr::FuncAddr(callee),
            args: vec![frame_at(object)],
            sret_dst: Some(frame_at(object)),
            ret_local: None,
        };
        let mut f = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::Ptr]);
        f.body = vec![
            set(1, FRAME),
            store(
                MemType::F64,
                frame_at(0),
                convert(Type::I32, Type::F64, read(0)),
            ),
            store(
                MemType::I64,
                frame_at(16),
                convert(Type::I32, Type::I64, read(0)),
            ),
            call(0, 0),
            call(1, 16),
            Op::Return {
                vals: vec![Expr::binary(
                    BinaryOp::Add,
                    convert(Type::F64, Type::I32, load(MemType::F64, frame_at(0))),
                    convert(Type::I64, Type::I32, load(MemType::I64, frame_at(16))),
                    Type::I32,
                )],
            },
        ];
        m.functions.push(f);
        crate::verify::verify_module(&m).unwrap();
        optimize_module(&mut m, Level::O2);
        crate::verify::verify_module(&m).unwrap();
        let caller = m.functions.last().unwrap();
        assert!(
            !touches_memory(caller) && !reinterprets_bits(caller),
            "{caller:#?}"
        );
        let calls = |o: &Op| matches!(o, Op::CallCIndirect { .. });
        assert!(!caller.body.iter().any(calls), "{caller:#?}");
    }

    #[test]
    fn frame_memory_stays_when_accesses_overlap_or_the_address_leaves() {
        let narrow_read = |ptr| Op::Return {
            vals: vec![Expr::Convert {
                from: Type::U8,
                to: Type::I32,
                val: load(MemType::U8, ptr).boxed(),
            }],
        };
        let overlapping = vec![
            store(MemType::I32, frame_at(8), read(0)),
            narrow_read(frame_at(9)),
        ];
        assert!(touches_memory(&with_frame(overlapping)));
        let leaving = vec![
            store(MemType::Ptr, read(2), frame_at(8)),
            store(MemType::I32, frame_at(8), read(0)),
            narrow_read(frame_at(8)),
        ];
        let kept = with_frame(leaving);
        assert!(kept.body.contains(&set(1, FRAME)), "{kept:#?}");
        let either_address = vec![
            store(MemType::I32, frame_at(8), read(0)),
            set(2, frame_at(8)),
            Op::JmpIf {
                cond: read(0),
                target: 1,
            },
            set(2, frame_at(12)),
            label(1),
            narrow_read(read(2)),
        ];
        assert!(touches_memory(&with_frame(either_address)));
    }

    #[test]
    fn frame_memory_narrower_than_a_register_keeps_its_wrapping() {
        let f = with_frame(vec![
            store(MemType::U8, frame_at(0), i32c(0x1ff)),
            Op::Return {
                vals: vec![Expr::Convert {
                    from: Type::I8,
                    to: Type::I32,
                    val: load(MemType::I8, frame_at(0)).boxed(),
                }],
            },
        ]);
        assert_eq!(
            f.body.as_slice(),
            [Op::Return {
                vals: vec![i32c(-1)]
            }]
        );
    }

    #[test]
    fn integers_round_once_to_single_precision() {
        let mut e = Expr::Convert {
            from: Type::U64,
            to: Type::F32,
            val: Expr::Const {
                ty: Type::U64,
                val: ConstVal::I64(0x8000_0080_0000_0001u64 as i64),
            }
            .boxed(),
        };
        assert!(fold::expr(&mut e));
        let rounded = 0x8000_0080_0000_0001u64 as f32;
        assert!(matches!(e, Expr::Const { val: ConstVal::F32(b), .. } if b == rounded.to_bits()));
    }

    /// A function with nothing to inline keeps its body: the pass must not
    /// hand back an emptied function.
    #[test]
    fn keeps_the_body_of_a_function_it_does_not_touch() {
        let callee = leaf(bin(BinaryOp::Mul, read(0), read(0)));
        let mut other = Function::new(vec![], vec![Type::I32], vec![Type::I32]);
        other.body = vec![
            set(0, i32c(3)),
            Op::Return {
                vals: vec![read(0)],
            },
        ];
        let mut m = module_of(vec![callee, other]);
        assert!(!inline::module(&mut m, Level::O2.inline(), &|_, _, _| {}));
        assert_eq!(m.functions[1].body.len(), 2, "{:#?}", m.functions[1].body);
    }

    #[test]
    fn a_function_the_linker_may_replace_is_neither_inlined_nor_known_to_never_return() {
        let mut never_returns = Function::new(vec![], vec![], vec![]);
        never_returns.body = vec![
            Op::Label {
                id: 0,
                params: vec![],
            },
            Op::Jmp { target: 0 },
        ];
        let mut caller = Function::new(vec![], vec![Type::I32], vec![Type::I32]);
        caller.body = vec![
            Op::Call {
                func_idx: 1,
                args: vec![],
            },
            set(
                0,
                Expr::Call {
                    func_idx: 0,
                    args: vec![i32c(5)],
                },
            ),
            Op::Return {
                vals: vec![read(0)],
            },
        ];
        let mut m = module_of(vec![leaf(read(0)), never_returns, caller]);
        for (index, name) in [(0, "value"), (1, "leave")] {
            m.exports.push(crate::Export {
                name: name.into(),
                kind: crate::ExportKind::Function,
                index,
            });
            m.weak_exports.push(name.into());
        }
        let before = m.functions[2].body.len();
        assert!(!noreturn::module(&mut m));
        assert!(!inline::module(&mut m, Level::O2.inline(), &|_, _, _| {}));
        assert_eq!(m.functions[2].body.len(), before);

        m.weak_exports.clear();
        assert!(noreturn::module(&mut m));
    }

    /// A long callee stays a call.
    #[test]
    fn keeps_a_call_to_a_long_function() {
        let mut callee = leaf(read(0));
        for _ in 0..80 {
            callee.body.insert(0, set(1, read(0)));
        }
        let mut main = Function::new(vec![], vec![Type::I32], vec![Type::I32]);
        main.body = vec![Op::LocalSet {
            idx: 0,
            val: Expr::Call {
                func_idx: 0,
                args: vec![i32c(5)],
            },
        }];
        let mut m = module_of(vec![callee, main]);
        assert!(!inline::module(&mut m, Level::O2.inline(), &|_, _, _| {}));
    }

    /// A small callee that only makes an external CallC (cold helper) is still
    /// safe to inline because it cannot recurse through NJVM-IR local calls.
    #[test]
    fn inlines_callee_with_extern_call_c() {
        let mut callee = leaf(read(0));
        callee.body.insert(
            0,
            Op::CallC {
                func_idx: 0,
                sig_override: None,
                args: vec![read(0)],
                sret_dst: None,
                ret_local: Some(1),
            },
        );
        let mut main = Function::new(vec![], vec![Type::I32], vec![Type::I32]);
        main.body = vec![
            Op::LocalSet {
                idx: 0,
                val: Expr::Call {
                    func_idx: 0,
                    args: vec![i32c(7)],
                },
            },
            Op::Return {
                vals: vec![read(0)],
            },
        ];
        let mut m = module_of(vec![callee, main]);
        assert!(inline::module(&mut m, Level::O2.inline(), &|_, _, _| {}));
        assert!(!m.functions[1].body.iter().any(|o| matches!(
            o,
            Op::LocalSet {
                val: Expr::Call { .. },
                ..
            }
        )));
        assert!(m.functions[1]
            .body
            .iter()
            .any(|o| matches!(o, Op::CallC { .. })));
    }

    /// Inlining a callee with `__wcc_frame_16` into a caller with `__wcc_frame_16`
    /// merges the frames into `__wcc_frame_32` and offsets the callee's frame slice,
    /// which every inlined call takes.
    #[test]
    fn inlines_callee_with_wcc_frame_merging_slices() {
        use crate::module::ExternGlobal;
        let mut callee = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::Ptr]);
        callee.body = vec![
            Op::LocalSet {
                idx: 1,
                val: Expr::ExternGlobalAddr(0),
            },
            Op::Return {
                vals: vec![read(0)],
            },
        ];
        let mut caller = Function::new(vec![], vec![Type::I32], vec![Type::Ptr, Type::I32]);
        let call = Op::LocalSet {
            idx: 1,
            val: Expr::Call {
                func_idx: 0,
                args: vec![i32c(42)],
            },
        };
        caller.body = vec![
            Op::LocalSet {
                idx: 0,
                val: Expr::ExternGlobalAddr(0),
            },
            call.clone(),
            call,
            Op::Return {
                vals: vec![read(1)],
            },
        ];
        let mut m = module_of(vec![callee, caller]);
        m.extern_globals.push(ExternGlobal {
            name: "__wcc_frame_16".into(),
            ty: Type::Ptr,
            mutable: true,
            size: 16,
            align: 16,
        });
        assert!(inline::module(&mut m, Level::O2.inline(), &|_, _, _| {}));
        let Op::LocalSet {
            idx: 0,
            val: Expr::ExternGlobalAddr(merged_gid),
        } = m.functions[1].body[0]
        else {
            panic!("expected leading merged frame binding");
        };
        assert_eq!(m.extern_globals[merged_gid as usize].name, "__wcc_frame_32");
        assert_eq!(m.extern_globals[merged_gid as usize].size, 32);
    }

    /// At O2, a small constant-trip counted loop is fully unrolled.
    #[test]
    fn unrolls_small_constant_counted_loop_at_o2() {
        let body = vec![
            set(0, i32c(0)),
            set(1, i32c(0)),
            label(1),
            Op::JmpIf {
                cond: Expr::Binary {
                    op: BinaryOp::Ge,
                    lhs: Box::new(read(1)),
                    rhs: Box::new(i32c(4)),
                    ty: Type::I32,
                },
                target: 2,
            },
            set(0, bin(BinaryOp::Add, read(0), read(1))),
            set(1, bin(BinaryOp::Add, read(1), i32c(1))),
            Op::Jmp { target: 1 },
            label(2),
            Op::Return {
                vals: vec![read(0)],
            },
        ];
        let out = run_at(body, 2, Level::O2);
        // Back-edge Jmp(1) is eliminated by full unrolling + constant folding.
        assert!(
            !out.iter().any(|o| matches!(o, Op::Jmp { target: 1 })),
            "expected small counted loop to unroll: {out:#?}"
        );
    }

    /// At O2, a contiguous F64 AXPY loop is auto-vectorized into Type::V128 (F64x2) ops,
    /// while O1 leaves it strictly scalar.
    #[test]
    fn vectorizes_contiguous_f64_axpy_loop_at_o2_only() {
        use crate::types::{MemType, SimdBinaryOp, SimdLaneShape};

        let make_axpy = || {
            let mut f = Function::new(
                vec![Type::Ptr, Type::Ptr, Type::I32, Type::F64],
                vec![],
                vec![Type::I32],
            );
            let elem_ptr = |base: u32| Expr::Binary {
                op: BinaryOp::Add,
                lhs: Box::new(Expr::LocalGet(base)),
                rhs: Box::new(Expr::Convert {
                    from: Type::U64,
                    to: Type::Ptr,
                    val: Box::new(Expr::Binary {
                        op: BinaryOp::Shl,
                        lhs: Box::new(Expr::Convert {
                            from: Type::U32,
                            to: Type::U64,
                            val: Box::new(Expr::Convert {
                                from: Type::I32,
                                to: Type::U32,
                                val: Box::new(Expr::LocalGet(4)),
                            }),
                        }),
                        rhs: Box::new(Expr::Const {
                            ty: Type::U64,
                            val: ConstVal::I64(3),
                        }),
                        ty: Type::U64,
                    }),
                }),
                ty: Type::Ptr,
            };
            f.body = vec![
                set(4, i32c(0)),
                label(1),
                Op::JmpIf {
                    cond: Expr::Binary {
                        op: BinaryOp::Ge,
                        lhs: Box::new(read(4)),
                        rhs: Box::new(read(2)),
                        ty: Type::I32,
                    },
                    target: 2,
                },
                Op::Store {
                    ty: MemType::F64,
                    ptr: elem_ptr(0),
                    val: Expr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(Expr::Load {
                            ty: MemType::F64,
                            ptr: Box::new(elem_ptr(0)),
                            offset: 0,
                            align: 8,
                        }),
                        rhs: Box::new(Expr::Binary {
                            op: BinaryOp::Mul,
                            lhs: Box::new(Expr::LocalGet(3)),
                            rhs: Box::new(Expr::Load {
                                ty: MemType::F64,
                                ptr: Box::new(elem_ptr(1)),
                                offset: 0,
                                align: 8,
                            }),
                            ty: Type::F64,
                        }),
                        ty: Type::F64,
                    },
                    offset: 0,
                    align: 8,
                },
                set(4, bin(BinaryOp::Add, read(4), i32c(1))),
                Op::Jmp { target: 1 },
                label(2),
                Op::Return { vals: vec![] },
            ];
            f
        };

        let mut f_o1 = make_axpy();
        optimize_function(&mut f_o1, Level::O1);
        assert!(
            !f_o1.body.iter().any(|o| matches!(
                o,
                Op::Store {
                    ty: MemType::V128,
                    ..
                }
            )),
            "O1 must not auto-vectorize"
        );

        let mut f_o2 = make_axpy();
        optimize_function(&mut f_o2, Level::O2);
        assert!(
            f_o2.body.iter().any(|o| matches!(
                o,
                Op::Store {
                    ty: MemType::V128,
                    ..
                }
            )),
            "O2 must emit V128 vector stores: {:#?}",
            f_o2.body
        );
        let mut saw_mul_f64x2 = false;
        let mut saw_add_f64x2 = false;
        for op in &f_o2.body {
            if let Op::Store { val, .. } = op {
                crate::computed_goto::visit_expr(val, &mut |e| {
                    if matches!(
                        e,
                        Expr::SimdBinary {
                            op: SimdBinaryOp::Mul(SimdLaneShape::F64x2),
                            ..
                        }
                    ) {
                        saw_mul_f64x2 = true;
                    }
                    if matches!(
                        e,
                        Expr::SimdBinary {
                            op: SimdBinaryOp::Add(SimdLaneShape::F64x2),
                            ..
                        }
                    ) {
                        saw_add_f64x2 = true;
                    }
                });
            }
        }
        assert!(
            saw_mul_f64x2 && saw_add_f64x2,
            "expected F64x2 mul and add in vectorized loop"
        );
    }

    /// Reassigning the same local with the same CSE expression or a self-copy
    /// must not create an alias cycle in `local::Env` (which previously caused
    /// unbounded recursion in `Env::constant` at O2).
    #[test]
    fn cse_self_reassign_does_not_cycle() {
        let body = vec![
            set(0, bin(BinaryOp::Add, read(1), i32c(1))),
            set(0, bin(BinaryOp::Add, read(1), i32c(1))),
            set(2, read(0)),
            Op::Return {
                vals: vec![read(2)],
            },
        ];
        let out = run_at(body, 3, Level::O2);
        assert!(out.iter().any(|o| matches!(o, Op::Return { .. })));
    }

    /// Inlining a callee with `Op::Atomic` must shift local indices inside
    /// `ptr`, `val`, and `replacement` so module verification succeeds.
    #[test]
    fn inline_shifts_atomic_operand_locals() {
        use crate::types::AtomicOp;
        let mut callee =
            Function::new(vec![Type::Ptr, Type::I64], vec![Type::I64], vec![Type::I64]);
        callee.body = vec![
            Op::Atomic {
                op: AtomicOp::Sub,
                width: 8,
                offset: 0,
                ptr: Some(Expr::LocalGet(0)),
                val: Some(Expr::LocalGet(1)),
                replacement: None,
                dest: Some(2),
            },
            Op::Return {
                vals: vec![Expr::LocalGet(2)],
            },
        ];
        let mut caller = Function::new(vec![Type::Ptr], vec![Type::I64], vec![Type::I64]);
        caller.body = vec![
            Op::LocalSet {
                idx: 1,
                val: Expr::Call {
                    func_idx: 0,
                    args: vec![
                        Expr::LocalGet(0),
                        Expr::Const {
                            ty: Type::I64,
                            val: ConstVal::I64(5),
                        },
                    ],
                },
            },
            Op::Return {
                vals: vec![Expr::LocalGet(1)],
            },
        ];
        let mut m = module_of(vec![callee, caller]);
        m.target_layout = crate::TargetLayout::linux_x86_64();
        optimize_module(&mut m, Level::O2);
        crate::verify_module(&m).expect("module must verify after inlining Op::Atomic");
    }

    #[test]
    fn volatile_load_not_hoisted_from_loop_at_o1_and_o2() {
        for level in [Level::O1, Level::O2] {
            let mut f = Function::new(
                vec![Type::Ptr, Type::I32],
                vec![Type::I32],
                vec![Type::I32, Type::I32],
            );
            // local 0 = ptr, local 1 = n, local 2 = i, local 3 = tmp
            f.body = vec![
                set(2, i32c(0)),
                Op::Jmp { target: 1 },
                label(1),
                Op::VolatileLoad {
                    ptr: read(0),
                    ty: MemType::I32,
                    dst: 3,
                },
                set(2, bin(BinaryOp::Add, read(2), i32c(1))),
                Op::JmpIf {
                    cond: bin(BinaryOp::Lt, read(2), read(1)),
                    target: 1,
                },
                Op::Return {
                    vals: vec![read(3)],
                },
            ];
            let mut m = module_of(vec![f]);
            m.target_layout = crate::TargetLayout::linux_x86_64();
            crate::verify_module(&m).unwrap();
            optimize_module(&mut m, level);
            crate::verify_module(&m).unwrap();
            let ops = &m.functions[0].body;
            let hdr = ops
                .iter()
                .position(|o| matches!(o, Op::Label { id: 1, .. }))
                .expect("loop header must remain");
            let vload = ops
                .iter()
                .position(|o| matches!(o, Op::VolatileLoad { .. }))
                .expect("VolatileLoad must not be eliminated");
            assert!(
                vload > hdr,
                "VolatileLoad must not be hoisted before loop header at {level:?}: {ops:#?}"
            );
        }
    }

    #[test]
    fn volatile_stores_not_merged_and_no_forwarding_at_o1_and_o2() {
        for level in [Level::O1, Level::O2] {
            let mut f = Function::new(
                vec![Type::Ptr, Type::Ptr],
                vec![Type::I32],
                vec![Type::I32, Type::I32, Type::I32],
            );
            // local 0 = vptr, local 1 = nptr
            // local 2 = vread, local 3 = nread, local 4 = dead_vread
            f.body = vec![
                // Normal store to nptr = 7
                store(MemType::I32, read(1), i32c(7)),
                // Two consecutive volatile stores to the same address
                Op::VolatileStore {
                    ptr: read(0),
                    ty: MemType::I32,
                    val: i32c(11),
                },
                Op::VolatileStore {
                    ptr: read(0),
                    ty: MemType::I32,
                    val: i32c(22),
                },
                // Volatile load from vptr (must NOT be forwarded as 22)
                Op::VolatileLoad {
                    ptr: read(0),
                    ty: MemType::I32,
                    dst: 2,
                },
                // Dead volatile load (dst 4 never used; must NOT be eliminated)
                Op::VolatileLoad {
                    ptr: read(0),
                    ty: MemType::I32,
                    dst: 4,
                },
                // Normal load from nptr after volatile barrier (must NOT forward 7)
                set(3, load(MemType::I32, read(1))),
                Op::Return {
                    vals: vec![bin(BinaryOp::Add, read(2), read(3))],
                },
            ];
            let mut m = module_of(vec![f]);
            m.target_layout = crate::TargetLayout::linux_x86_64();
            crate::verify_module(&m).unwrap();
            optimize_module(&mut m, level);
            crate::verify_module(&m).unwrap();
            let ops = &m.functions[0].body;
            let vstores = ops
                .iter()
                .filter(|o| matches!(o, Op::VolatileStore { .. }))
                .count();
            let vloads = ops
                .iter()
                .filter(|o| matches!(o, Op::VolatileLoad { .. }))
                .count();
            assert_eq!(
                vstores, 2,
                "consecutive VolatileStore must not merge at {level:?}"
            );
            assert_eq!(
                vloads, 2,
                "VolatileLoad (including dead dst) must survive at {level:?}"
            );
            let has_normal_load = ops.iter().any(|o| {
                let mut found = false;
                crate::computed_goto::for_each_expr(o, &mut |e| {
                    visit_expr(e, &mut |x| found |= matches!(x, Expr::Load { .. }));
                });
                found
            });
            assert!(
                has_normal_load,
                "normal load across volatile barrier must not be forwarded at {level:?}: {ops:#?}"
            );
        }
    }

    #[test]
    fn alloca_prevents_inlining_and_tail_call() {
        let mut m = Module::default();
        m.target_layout = crate::TargetLayout::linux_x86_64();
        m.functions.push(Function {
            params: vec![Type::I64],
            results: vec![Type::I64],
            locals: vec![Type::Ptr],
            body: vec![
                Op::Alloca {
                    size: Expr::LocalGet(0),
                    align: 16,
                    dst: 1,
                },
                Op::Store {
                    ptr: Expr::LocalGet(1),
                    ty: MemType::I64,
                    val: Expr::LocalGet(0),
                    offset: 0,
                    align: 8,
                },
                Op::Return {
                    vals: vec![Expr::Load {
                        ptr: Box::new(Expr::LocalGet(1)),
                        ty: MemType::I64,
                        offset: 0,
                        align: 8,
                    }],
                },
            ],
        });
        m.functions.push(Function {
            params: vec![Type::I64],
            results: vec![Type::I64],
            locals: vec![],
            body: vec![Op::Return {
                vals: vec![Expr::Call {
                    func_idx: 0,
                    args: vec![Expr::LocalGet(0)],
                }],
            }],
        });
        m.functions.push(Function {
            params: vec![Type::I64],
            results: vec![Type::I64],
            locals: vec![Type::Ptr],
            body: vec![
                Op::Alloca {
                    size: Expr::LocalGet(0),
                    align: 16,
                    dst: 1,
                },
                Op::Return {
                    vals: vec![Expr::Call {
                        func_idx: 1,
                        args: vec![Expr::LocalGet(0)],
                    }],
                },
            ],
        });

        crate::verify_module(&m).expect("verify");
        let _ = optimize_module(&mut m, Level::O2);
        crate::verify_module(&m).expect("verify after opt");

        assert!(
            !m.functions[1]
                .body
                .iter()
                .any(|op| matches!(op, Op::Alloca { .. })),
            "function containing Op::Alloca must not be inlined"
        );
        assert!(
            !m.functions[2]
                .body
                .iter()
                .any(|op| matches!(op, Op::ReturnCall { .. })),
            "function containing Op::Alloca must not undergo tail-call optimization"
        );
    }
}
