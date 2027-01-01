use crate::collections::Vec;
use crate::computed_goto::{for_each_expr, for_each_expr_mut, replace_local, visit_expr};
use crate::expr::Expr;
use crate::module::Function;
use crate::op::{LabelId, Op};
use crate::types::ConstVal;

use super::cfg::{self, Jumps};
use super::fold;
use super::inline::{highest_label, retarget};
use super::local;

const MAX_TRIPS: usize = 8;
const MAX_UNROLLED_OPS: usize = 256;

struct CountedLoop {
    head: usize,
    latch: usize,
    exit: LabelId,
    counter: u32,
    trips: Vec<Expr>,
    after: Expr,
}

fn constant_i32(e: &Expr) -> Option<i32> {
    match e {
        Expr::Const {
            val: ConstVal::I32(v),
            ..
        } => Some(*v),
        _ => None,
    }
}

fn with_local(e: &Expr, local: u32, value: &Expr) -> Expr {
    let mut e = e.clone();
    replace_local(&mut e, local, value);
    while fold::expr(&mut e) {}
    e
}

fn writes(o: &Op, local: u32) -> bool {
    let mut found = o.written_locals().contains(&Some(local));
    for_each_expr(o, &mut |e| {
        visit_expr(e, &mut |x| {
            found |= matches!(x, Expr::LocalTee { idx, .. } if *idx == local)
        })
    });
    found
}

fn only_local_read(e: &Expr) -> Option<u32> {
    let mut read = None;
    let mut several = false;
    visit_expr(e, &mut |x| {
        if let Expr::LocalGet(i) = x {
            several |= read.is_some_and(|other| other != *i);
            read = Some(*i);
        }
    });
    read.filter(|_| !several && local::is_pure(e) && local::is_memory_free(e))
}

fn constant_before(ops: &[Op], at: usize, local: u32) -> Option<Expr> {
    for o in ops[..at].iter().rev() {
        match o {
            Op::LocalSet { idx, val } if *idx == local => {
                return matches!(val, Expr::Const { .. }).then(|| val.clone());
            }
            Op::Label { .. } => return None,
            _ if cfg::ends_transfer(o) || writes(o, local) => return None,
            _ => {}
        }
    }
    None
}

fn can_be_repeated(o: &Op) -> bool {
    !matches!(
        o,
        Op::Setjmp { .. } | Op::Alloca { .. } | Op::StackSave { .. } | Op::StackRestore { .. }
    )
}

fn counted_loop(ops: &[Op], jumps: &Jumps, head: usize) -> Option<CountedLoop> {
    let Op::Label { id, params } = &ops[head] else {
        return None;
    };
    let [(_, latch)] = *jumps.to(*id) else {
        return None;
    };
    if latch < head + 3 || !params.is_empty() || !matches!(ops[latch], Op::Jmp { .. }) {
        return None;
    }
    let Op::JmpIf { cond, target: exit } = &ops[head + 1] else {
        return None;
    };
    let counter = only_local_read(cond)?;
    let Op::LocalSet { idx, val: step } = &ops[latch - 1] else {
        return None;
    };
    if *idx != counter || only_local_read(step) != Some(counter) {
        return None;
    }
    let body = &ops[head + 2..latch - 1];
    if body
        .iter()
        .any(|o| matches!(o, Op::Label { id, .. } if id == exit))
    {
        return None;
    }
    let entered_only_inside = |o: &Op| match o {
        Op::Label { id, params } => {
            params.is_empty()
                && jumps
                    .to(*id)
                    .iter()
                    .all(|(_, from)| (head..latch).contains(from))
        }
        _ => true,
    };
    let stays_ahead = |at: usize| match &ops[at] {
        Op::Label { id, .. } => jumps.to(*id).iter().all(|(_, from)| *from < at),
        _ => true,
    };
    if !body
        .iter()
        .all(|o| can_be_repeated(o) && !writes(o, counter) && entered_only_inside(o))
        || !(head + 2..latch).all(stays_ahead)
    {
        return None;
    }
    let mut value = constant_before(ops, head, counter)?;
    let mut trips = Vec::new();
    while constant_i32(&with_local(cond, counter, &value))? == 0 {
        if trips.len() == MAX_TRIPS {
            return None;
        }
        let next = with_local(step, counter, &value);
        if !matches!(next, Expr::Const { .. }) {
            return None;
        }
        trips.push(core::mem::replace(&mut value, next));
    }
    (body.len() * trips.len() <= MAX_UNROLLED_OPS).then_some(CountedLoop {
        head,
        latch,
        exit: *exit,
        counter,
        trips,
        after: value,
    })
}

fn unrolled(ops: &[Op], found: &CountedLoop, next_label: &mut LabelId) -> Vec<Op> {
    let body = &ops[found.head + 2..found.latch - 1];
    let inside: Vec<LabelId> = body
        .iter()
        .filter_map(|o| match o {
            Op::Label { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let mut out = Vec::with_capacity(body.len() * found.trips.len() + 2);
    for value in &found.trips {
        out.push(Op::LocalSet {
            idx: found.counter,
            val: value.clone(),
        });
        let base = *next_label;
        *next_label += inside.len() as LabelId;
        let renamed = |label: LabelId| match inside.iter().position(|l| *l == label) {
            Some(at) => base + at as LabelId,
            None => label,
        };
        for o in body {
            let mut o = o.clone();
            retarget(&mut o, &renamed);
            for_each_expr_mut(&mut o, &mut |e| replace_local(e, found.counter, value));
            out.push(o);
        }
    }
    out.push(Op::LocalSet {
        idx: found.counter,
        val: found.after.clone(),
    });
    out.push(Op::Jmp { target: found.exit });
    out
}

pub(crate) fn body(f: &mut Function) -> bool {
    if !cfg::is_flat(&f.body) || f.body.iter().any(|o| matches!(o, Op::GotoIndirect { .. })) {
        return false;
    }
    let mut jumps = Jumps::of(&f.body);
    let mut next_label = None;
    let mut changed = false;
    let mut at = 0;
    while at < f.body.len() {
        if let Some(found) = counted_loop(&f.body, &jumps, at) {
            let next_label = next_label.get_or_insert_with(|| highest_label(&f.body) + 1);
            let replacement = unrolled(&f.body, &found, next_label);
            let past = at + replacement.len();
            f.body.splice(found.head..=found.latch, replacement);
            jumps = Jumps::of(&f.body);
            changed = true;
            at = past;
        } else {
            at += 1;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collections::vec;
    use crate::types::{BinaryOp, Type};
    use alloc::boxed::Box;

    const COUNTER: u32 = 0;
    const SUM: u32 = 1;

    fn i64c(v: i64) -> Expr {
        Expr::Const {
            ty: Type::I64,
            val: ConstVal::I64(v),
        }
    }

    fn of_counter(op: BinaryOp, by: i64) -> Expr {
        Expr::Binary {
            op,
            lhs: Box::new(Expr::LocalGet(COUNTER)),
            rhs: Box::new(i64c(by)),
            ty: Type::I64,
        }
    }

    fn set(idx: u32, val: Expr) -> Op {
        Op::LocalSet { idx, val }
    }

    fn label(id: LabelId) -> Op {
        Op::Label { id, params: vec![] }
    }

    fn call() -> Op {
        Op::CallC {
            func_idx: 0,
            sig_override: None,
            args: vec![Expr::LocalGet(COUNTER)],
            sret_dst: None,
            ret_local: None,
        }
    }

    fn counting(start: i64, end: i64, step: i64, body: Vec<Op>) -> Vec<Op> {
        let mut ops = vec![
            set(COUNTER, i64c(start)),
            label(1),
            Op::JmpIf {
                cond: of_counter(BinaryOp::Ge, end),
                target: 2,
            },
        ];
        ops.extend(body);
        ops.extend([
            set(COUNTER, of_counter(BinaryOp::Add, step)),
            Op::Jmp { target: 1 },
            label(2),
            Op::Return {
                vals: vec![Expr::LocalGet(COUNTER)],
            },
        ]);
        ops
    }

    fn run(ops: Vec<Op>) -> Option<Vec<Op>> {
        let mut f = Function::new(vec![], vec![Type::I64], vec![Type::I64; 2]);
        f.body = ops;
        body(&mut f).then_some(f.body)
    }

    fn called_with(ops: &[Op]) -> Vec<Expr> {
        ops.iter()
            .filter_map(|o| match o {
                Op::CallC { args, .. } => Some(args[0].clone()),
                _ => None,
            })
            .collect()
    }

    fn skipping_odd_counters() -> Vec<Op> {
        vec![
            Op::JmpIf {
                cond: of_counter(BinaryOp::And, 1),
                target: 3,
            },
            call(),
            label(3),
        ]
    }

    #[test]
    fn repeats_a_body_with_calls_and_branches_once_per_trip() {
        let ops = run(counting(0, 5, 2, skipping_odd_counters())).unwrap();
        assert_eq!(called_with(&ops), [i64c(0), i64c(2), i64c(4)]);
        assert!(ops.contains(&set(COUNTER, i64c(6))), "{ops:#?}");
        let mut labels: Vec<LabelId> = ops
            .iter()
            .filter_map(|o| match o {
                Op::Label { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let defined = labels.len();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!((labels.len(), defined), (4, 4), "{ops:#?}");
    }

    #[test]
    fn a_loop_that_never_runs_leaves_only_its_counter() {
        let ops = run(counting(3, 3, 1, vec![call()])).unwrap();
        assert_eq!(called_with(&ops), []);
        assert!(ops.contains(&set(COUNTER, i64c(3))), "{ops:#?}");
    }

    #[test]
    fn a_jump_out_of_the_body_keeps_its_target() {
        let leave = Op::JmpIf {
            cond: of_counter(BinaryOp::Eq, 1),
            target: 2,
        };
        let ops = run(counting(0, 2, 1, vec![leave, call()])).unwrap();
        let leaves = ops
            .iter()
            .filter(|o| matches!(o, Op::JmpIf { target: 2, .. }))
            .count();
        assert_eq!(leaves, 2, "{ops:#?}");
    }

    #[test]
    fn a_trip_that_leaves_early_has_set_its_counter() {
        let leave = Op::JmpIf {
            cond: Expr::LocalGet(SUM),
            target: 2,
        };
        let ops = run(counting(5, 7, 1, vec![leave, call()])).unwrap();
        let counted: Vec<&Op> = ops
            .iter()
            .filter(|o| !matches!(o, Op::CallC { .. }))
            .take(4)
            .collect();
        assert_eq!(counted[1], &set(COUNTER, i64c(5)), "{ops:#?}");
        assert!(matches!(counted[2], Op::JmpIf { .. }), "{ops:#?}");
        assert_eq!(counted[3], &set(COUNTER, i64c(6)), "{ops:#?}");
    }

    #[test]
    fn a_loop_whose_condition_skips_within_its_body_stays() {
        let leave = Op::JmpIf {
            cond: Expr::LocalGet(SUM),
            target: 2,
        };
        let mut ops = counting(0, 4, 1, vec![call(), label(3), leave]);
        let Op::JmpIf { target, .. } = &mut ops[2] else {
            unreachable!()
        };
        *target = 3;
        assert!(run(ops).is_none());
    }

    #[test]
    fn a_loop_that_repeats_more_often_or_never_ends_stays() {
        let trips = |n| run(counting(0, n, 1, vec![call()]));
        assert!(trips(MAX_TRIPS as i64).is_some());
        assert!(trips(MAX_TRIPS as i64 + 1).is_none());
        assert!(run(counting(0, 4, 0, vec![call()])).is_none());
    }

    #[test]
    fn a_body_that_sets_the_counter_stays() {
        let body = vec![call(), set(COUNTER, i64c(3)), call()];
        assert!(run(counting(0, 4, 1, body)).is_none());
    }

    #[test]
    fn a_body_entered_from_outside_stays() {
        let mut ops = vec![Op::JmpIf {
            cond: Expr::LocalGet(SUM),
            target: 3,
        }];
        ops.extend(counting(0, 4, 1, skipping_odd_counters()));
        assert!(run(ops).is_none());
    }

    #[test]
    fn a_counter_of_unknown_start_stays() {
        let mut ops = counting(0, 4, 1, vec![call()]);
        ops[0] = set(COUNTER, Expr::LocalGet(SUM));
        assert!(run(ops).is_none());
    }

    #[test]
    fn a_body_that_is_resumed_or_grows_the_stack_stays() {
        let setjmp = Op::Setjmp {
            buf: i64c(64),
            dest: SUM,
        };
        assert!(run(counting(0, 2, 1, vec![setjmp])).is_none());
    }

    #[test]
    fn the_inner_loop_goes_first_and_the_outer_one_in_the_next_round() {
        let inner = vec![
            set(SUM, i64c(0)),
            label(4),
            Op::JmpIf {
                cond: Expr::Binary {
                    op: BinaryOp::Ge,
                    lhs: Box::new(Expr::LocalGet(SUM)),
                    rhs: Box::new(i64c(2)),
                    ty: Type::I64,
                },
                target: 5,
            },
            call(),
            set(
                SUM,
                Expr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(Expr::LocalGet(SUM)),
                    rhs: Box::new(i64c(1)),
                    ty: Type::I64,
                },
            ),
            Op::Jmp { target: 4 },
            label(5),
        ];
        let once = run(counting(0, 3, 1, inner)).unwrap();
        assert_eq!(called_with(&once).len(), 2);
        let twice = run(once).unwrap();
        assert_eq!(called_with(&twice).len(), 6);
    }
}
