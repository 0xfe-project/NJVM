//! Target-independent optimization of NJVM-IR modules.
//!
//! The passes run after computed-goto lowering and before a backend lowers the
//! module, so the native JIT and the native AOT object share one optimizer.
//! Level O0 leaves the module exactly as the frontend emitted it.
//!
//! Passes, in the order the pipeline runs them:
//!
//! - control-flow cleanup: jump threading, unreachable blocks, fall-through jumps
//! - constant folding over expression trees
//! - block-local value numbering over locals: constants, copies, reuse
//! - dead store and dead value removal
//!
//! Every pass is semantics preserving for a verified module, and the module is
//! verified again by the backend after optimization.

pub mod cfg;
pub mod fold;
pub mod inline;
pub mod local;
pub mod loops;
pub mod vectorize;

use crate::module::{Function, Module};

/// Optimization level, matching the shared code generator policy.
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

    /// Reuse equal expressions already computed into a local.
    fn cse(self) -> bool {
        self >= Level::O2
    }

    /// Move loop-invariant computations in front of the loop.
    fn licm(self) -> bool {
        self >= Level::O2
    }

    /// Copy small leaf functions into their callers.
    fn inline(self) -> bool {
        self >= Level::O2
    }

    /// Unroll tiny constant-trip loops and auto-vectorize contiguous loops to V128.
    fn vectorize(self) -> bool {
        self >= Level::O2
    }
}

/// Optimize every function of a module in place.
pub fn optimize_module(m: &mut Module, level: Level) -> bool {
    if level == Level::O0 {
        return false;
    }
    let mut changed = false;
    if level.inline() {
        changed |= inline::module(m);
    }
    #[cfg(feature = "parallel")]
    {
        let n = m.functions.len();
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(n);
        if threads > 1 && n >= 16 {
            let chunk = n.div_ceil(threads);
            let any_changed = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|s| {
                for f_chunk in m.functions.chunks_mut(chunk) {
                    let flag = &any_changed;
                    s.spawn(move || {
                        let mut local_changed = false;
                        for f in f_chunk.iter_mut() {
                            local_changed |= optimize_function(f, level);
                        }
                        if local_changed {
                            flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    });
                }
            });
            changed |= any_changed.load(std::sync::atomic::Ordering::Relaxed);
        } else {
            for f in m.functions.iter_mut() {
                changed |= optimize_function(f, level);
            }
        }
    }
    #[cfg(not(feature = "parallel"))]
    for f in m.functions.iter_mut() {
        changed |= optimize_function(f, level);
    }
    changed
}

/// Optimize one function in place. Returns true when it changed something.
pub fn optimize_function(f: &mut Function, level: Level) -> bool {
    if level == Level::O0 {
        return false;
    }
    let mut changed = false;
    // Three rounds are enough for the transformations here to reach a fixed
    // point in practice: each round only exposes work for the next one by
    // removing a branch, a copy, or a store.
    for _ in 0..3 {
        let mut round = cfg::simplify(&mut f.body);
        round |= fold::body(&mut f.body);
        round |= local::simplify(f, level.cse());
        if level.licm() {
            round |= loops::body(f);
        }
        if !round {
            break;
        }
        changed = true;
    }
    if level.vectorize() {
        let mut vec_changed = vectorize::unroll_small_loops(f);
        vec_changed |= vectorize::vectorize_loops(f);
        if vec_changed {
            changed = true;
            cfg::simplify(&mut f.body);
            fold::body(&mut f.body);
            local::simplify(f, level.cse());
        }
    }
    cfg::simplify(&mut f.body);
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;

    use crate::collections::{vec, Vec};
    use crate::expr::Expr;
    use crate::op::Op;
    use crate::types::{BinaryOp, ConstVal, Type};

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
            set(3, i32c(9)),
            Op::JmpIf {
                cond: Expr::Binary {
                    op: BinaryOp::Lt,
                    lhs: Box::new(read(3)),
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
            assert!(
                out.contains(&set(0, i32c(want))),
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
        assert!(out.contains(&set(1, i32c(7))), "{out:#?}");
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
        inline::module(&mut m);
        assert!(
            m.functions[1].body.contains(&set(3, i32c(0))),
            "{:#?}",
            m.functions[1].body
        );
    }

    /// Nothing moves below O2.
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
        // locals: 0 = parameter, 1 = result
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

    /// A call to a small leaf function becomes its body.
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
        assert!(inline::module(&mut m));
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

    /// A callee that calls anything is left as a call: copying it could not
    /// recurse, but its own calls would multiply.
    #[test]
    fn keeps_a_call_to_a_function_that_calls() {
        let mut callee = leaf(bin(BinaryOp::Mul, read(0), read(0)));
        callee.body.insert(
            0,
            Op::Call {
                func_idx: 7,
                args: vec![],
            },
        );
        let mut main = Function::new(vec![], vec![Type::I32], vec![Type::I32]);
        main.body = vec![Op::LocalSet {
            idx: 0,
            val: Expr::Call {
                func_idx: 0,
                args: vec![i32c(5)],
            },
        }];
        let mut m = module_of(vec![callee, main]);
        assert!(!inline::module(&mut m));
        assert!(matches!(
            &m.functions[1].body[0],
            Op::LocalSet {
                val: Expr::Call { .. },
                ..
            }
        ));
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
        assert!(!inline::module(&mut m));
        assert_eq!(m.functions[1].body.len(), 2, "{:#?}", m.functions[1].body);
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
        assert!(!inline::module(&mut m));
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
        assert!(inline::module(&mut m));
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
    /// merges the frames into `__wcc_frame_32` and offsets the callee's frame slice.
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
        caller.body = vec![
            Op::LocalSet {
                idx: 0,
                val: Expr::ExternGlobalAddr(0),
            },
            Op::LocalSet {
                idx: 1,
                val: Expr::Call {
                    func_idx: 0,
                    args: vec![i32c(42)],
                },
            },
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
        assert!(inline::module(&mut m));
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
        // locals: 0 = acc, 1 = k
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
            // params: 0 = dst (Ptr), 1 = src (Ptr), 2 = lim (I32), 3 = scalar (F64)
            // locals: 4 = k (I32)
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
}
