//! A path that already decides the branches ahead of it jumps past them.
//!
//! What a path decides is the constants it assigns and the conditions it has
//! branched on. Copying the few statements between the path and the branches it
//! skips is always sound, because locals are variables, not values.

use alloc::boxed::Box;

use crate::collections::{vec, Vec};
use crate::computed_goto::{for_each_expr, replace_local, visit_expr};
use crate::expr::Expr;
use crate::module::Function;
use crate::op::{LabelId, Op};
use crate::types::{BinaryOp, ConstVal, Type};

use super::cfg::{self, Jumps};
use super::fold;
use super::frame::type_of;
use super::inline::highest_label;
use super::local;

const MAX_COPIED_OPS: usize = 8;
const MAX_STEPS: usize = 64;
const MAX_REMEMBERED: usize = 16;

fn truth(holds: bool) -> Expr {
    Expr::Const {
        ty: Type::I32,
        val: ConstVal::I32(i32::from(holds)),
    }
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

fn opposite(op: BinaryOp, ty: Type) -> Option<BinaryOp> {
    Some(match op {
        BinaryOp::Eq => BinaryOp::Ne,
        BinaryOp::Ne => BinaryOp::Eq,
        _ if fold::int_bits(ty).is_none() => return None,
        BinaryOp::Lt => BinaryOp::Ge,
        BinaryOp::Ge => BinaryOp::Lt,
        BinaryOp::Gt => BinaryOp::Le,
        BinaryOp::Le => BinaryOp::Gt,
        _ => return None,
    })
}

fn negated(condition: &Expr) -> Option<Expr> {
    let Expr::Binary { op, lhs, rhs, ty } = condition else {
        return None;
    };
    Some(Expr::Binary {
        op: opposite(*op, *ty)?,
        lhs: lhs.clone(),
        rhs: rhs.clone(),
        ty: *ty,
    })
}

fn is_comparison(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Binary {
            op: BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge,
            ..
        }
    )
}

fn only_reads(e: &Expr) -> bool {
    let mut reads = true;
    visit_expr(e, &mut |x| {
        reads &= !matches!(
            x,
            Expr::LocalTee { .. }
                | Expr::MemoryGrow { .. }
                | Expr::Call { .. }
                | Expr::CallIndirect { .. }
                | Expr::CallC { .. }
                | Expr::CallCIndirect { .. }
        );
    });
    reads
}

fn mentions(e: &Expr, local: u32) -> bool {
    let mut found = false;
    visit_expr(e, &mut |x| {
        found |= matches!(x, Expr::LocalGet(i) if *i == local);
    });
    found
}

fn same_bits(from: Type, to: Type) -> bool {
    matches!(
        (from, to),
        (Type::I32 | Type::U32, Type::I32 | Type::U32)
            | (Type::I64 | Type::U64, Type::I64 | Type::U64)
    )
}

fn equals_constant(e: &Expr) -> Option<(u32, Expr)> {
    let Expr::Binary {
        op: BinaryOp::Eq,
        lhs,
        rhs,
        ty,
    } = e
    else {
        return None;
    };
    let Expr::Const { val, .. } = **rhs else {
        return None;
    };
    let (local, ty) = match &**lhs {
        Expr::LocalGet(i) if fold::int_bits(*ty).is_some() => (*i, *ty),
        Expr::Convert { from, to, val } if same_bits(*from, *to) => match **val {
            Expr::LocalGet(i) => (i, *from),
            _ => return None,
        },
        _ => return None,
    };
    Some((local, Expr::Const { ty, val }))
}

#[derive(Clone, Default)]
struct Known {
    constants: Vec<(u32, Expr)>,
    conditions: Vec<(Expr, bool)>,
}

impl Known {
    fn is_empty(&self) -> bool {
        self.constants.is_empty() && self.conditions.is_empty()
    }

    fn forget(&mut self, local: u32) {
        self.constants.retain(|(known, _)| *known != local);
        self.conditions.retain(|(e, _)| !mentions(e, local));
    }

    fn decide(&self, e: &mut Expr) {
        if is_comparison(e) {
            if let Some((_, holds)) = self.conditions.iter().find(|(known, _)| known == e) {
                *e = truth(*holds);
                return;
            }
        }
        e.visit_operands_mut(&mut |operand| self.decide(operand));
    }

    fn evaluate(&self, e: &Expr) -> Expr {
        let mut e = e.clone();
        self.decide(&mut e);
        for (local, value) in &self.constants {
            replace_local(&mut e, *local, value);
        }
        while fold::expr(&mut e) {}
        self.decide(&mut e);
        while fold::expr(&mut e) {}
        e
    }

    fn assign(&mut self, local: u32, value: &Expr) {
        self.forget(local);
        if matches!(value, Expr::Const { .. }) {
            if self.constants.len() == MAX_REMEMBERED {
                self.constants.remove(0);
            }
            self.constants.push((local, value.clone()));
        }
    }

    fn branched(&mut self, condition: &Expr, holds: bool, locals: &[Type]) {
        if !(local::is_pure(condition) && local::is_memory_free(condition)) {
            return;
        }
        let condition = if is_comparison(condition) {
            condition.clone()
        } else if type_of(condition, locals) == Some(Type::I32) {
            Expr::Binary {
                op: BinaryOp::Ne,
                lhs: Box::new(condition.clone()),
                rhs: Box::new(truth(false)),
                ty: Type::I32,
            }
        } else {
            return;
        };
        let opposite = negated(&condition);
        let held = if holds {
            Some(&condition)
        } else {
            opposite.as_ref()
        };
        if let Some((local, value)) = held.and_then(equals_constant) {
            self.assign(local, &value);
        }
        if self.conditions.len() + 2 > MAX_REMEMBERED {
            self.conditions.drain(..2);
        }
        self.conditions.push((condition, holds));
        self.conditions.extend(opposite.map(|e| (e, !holds)));
    }

    fn after(&mut self, o: &Op) {
        if let Op::LocalSet { idx, val } = o {
            if only_reads(val) {
                let value = self.evaluate(val);
                self.assign(*idx, &value);
                return;
            }
        }
        for local in o.written_locals().into_iter().flatten() {
            self.forget(local);
        }
        for_each_expr(o, &mut |e| {
            visit_expr(e, &mut |x| {
                if let Expr::LocalTee { idx, .. } = x {
                    self.forget(*idx);
                }
            })
        });
    }
}

struct Graph<'a> {
    ops: &'a [Op],
    labels: Vec<(LabelId, usize)>,
    jumps: Jumps,
}

impl<'a> Graph<'a> {
    fn of(ops: &'a [Op]) -> Self {
        let mut labels: Vec<(LabelId, usize)> = ops
            .iter()
            .enumerate()
            .filter_map(|(at, o)| match o {
                Op::Label { id, .. } => Some((*id, at)),
                _ => None,
            })
            .collect();
        labels.sort_unstable();
        Graph {
            ops,
            labels,
            jumps: Jumps::of(ops),
        }
    }

    fn position(&self, label: LabelId) -> Option<usize> {
        let at = self
            .labels
            .binary_search_by_key(&label, |(id, _)| *id)
            .ok()?;
        Some(self.labels[at].1)
    }

    fn starts_a_loop(&self, label: LabelId, at: usize) -> bool {
        self.jumps.to(label).iter().any(|(_, from)| *from > at)
    }

    fn only_source(&self, label: LabelId, at: usize) -> Option<usize> {
        let falls_in = at == 0 || !cfg::ends_transfer(&self.ops[at - 1]);
        match self.jumps.to(label) {
            [(_, from)] if !falls_in && *from < at => Some(*from),
            _ => None,
        }
    }

    fn detour(&self, from: usize, mut known: Known) -> Option<Detour> {
        if known.is_empty() {
            return None;
        }
        let mut found = None;
        let mut copied: Vec<Op> = Vec::new();
        let mut at = from;
        for _ in 0..MAX_STEPS {
            match self.ops.get(at)? {
                Op::Label { id, params } => {
                    if !params.is_empty() || self.starts_a_loop(*id, at) {
                        break;
                    }
                    at += 1;
                }
                Op::LocalSet { idx, val } if copied.len() < MAX_COPIED_OPS && only_reads(val) => {
                    let val = known.evaluate(val);
                    known.assign(*idx, &val);
                    copied.push(Op::LocalSet { idx: *idx, val });
                    at += 1;
                }
                Op::Jmp { target } => at = self.position(*target)?,
                Op::JmpIf { cond, target } if only_reads(cond) => {
                    let Some(taken) = constant_i32(&known.evaluate(cond)) else {
                        break;
                    };
                    at = if taken == 0 {
                        at + 1
                    } else {
                        self.position(*target)?
                    };
                    found = Some((copied.len(), at));
                }
                Op::BrTable {
                    targets,
                    default,
                    index,
                } if only_reads(index) => {
                    let Some(chosen) = constant_i32(&known.evaluate(index)) else {
                        break;
                    };
                    let target = targets.get(chosen as u32 as usize).unwrap_or(default);
                    at = self.position(*target)?;
                    found = Some((copied.len(), at));
                }
                _ => break,
            }
        }
        let (kept, to) = found?;
        copied.truncate(kept);
        Some(Detour { copied, to })
    }
}

struct Detour {
    copied: Vec<Op>,
    to: usize,
}

enum Change {
    Decide(bool),
    JumpTo(Detour),
    BranchTo(Detour),
    Insert(Detour),
}

impl Change {
    fn destination(&self) -> Option<usize> {
        match self {
            Change::Decide(_) => None,
            Change::JumpTo(d) | Change::BranchTo(d) | Change::Insert(d) => Some(d.to),
        }
    }
}

fn changes(graph: &Graph, locals: &[Type]) -> Vec<(usize, Change)> {
    let mut changes = Vec::new();
    let mut carried: Vec<Option<Known>> = vec![None; graph.ops.len()];
    let mut known = Known::default();
    let mut reachable = true;
    for (at, o) in graph.ops.iter().enumerate() {
        match o {
            Op::Label { id, .. } => {
                if reachable {
                    let detour = graph.detour(at, known);
                    changes.extend(detour.map(|d| (at, Change::Insert(d))));
                }
                known = graph
                    .only_source(*id, at)
                    .and_then(|from| carried[from].take())
                    .unwrap_or_default();
                reachable = true;
            }
            _ if !reachable => {}
            Op::Jmp { target } => {
                let detour = graph
                    .position(*target)
                    .and_then(|from| graph.detour(from, known.clone()));
                changes.extend(detour.map(|d| (at, Change::JumpTo(d))));
                carried[at] = Some(core::mem::take(&mut known));
                reachable = false;
            }
            Op::JmpIf { cond, target } if only_reads(cond) => {
                if let Some(taken) = constant_i32(&known.evaluate(cond)) {
                    changes.push((at, Change::Decide(taken != 0)));
                    if taken != 0 {
                        carried[at] = Some(core::mem::take(&mut known));
                        reachable = false;
                    }
                    continue;
                }
                let mut when_taken = known.clone();
                when_taken.branched(cond, true, locals);
                known.branched(cond, false, locals);
                let detour = graph
                    .position(*target)
                    .and_then(|from| graph.detour(from, when_taken.clone()));
                changes.extend(detour.map(|d| (at, Change::BranchTo(d))));
                carried[at] = Some(when_taken);
            }
            o if cfg::ends_transfer(o) => {
                known = Known::default();
                reachable = false;
            }
            o => known.after(o),
        }
    }
    changes
}

pub(crate) fn body(f: &mut Function) -> bool {
    let follows_other_paths = |o: &Op| {
        matches!(
            o,
            Op::GotoIndirect { .. } | Op::Setjmp { .. } | Op::Longjmp { .. }
        )
    };
    if !cfg::is_flat(&f.body)
        || f.body.iter().any(follows_other_paths)
        || !f.body.last().is_some_and(cfg::ends_transfer)
    {
        return false;
    }
    let locals: Vec<Type> = f.params.iter().chain(f.locals.iter()).copied().collect();
    let changes = changes(&Graph::of(&f.body), &locals);
    if changes.is_empty() {
        return false;
    }
    let mut next_label = highest_label(&f.body);
    let mut fresh_label = || {
        next_label += 1;
        next_label
    };
    let mut destinations: Vec<usize> = changes
        .iter()
        .filter_map(|(_, change)| change.destination())
        .filter(|to| !matches!(f.body[*to], Op::Label { .. }))
        .collect();
    destinations.sort_unstable();
    destinations.dedup();
    let added: Vec<(usize, LabelId)> = destinations
        .into_iter()
        .map(|to| (to, fresh_label()))
        .collect();
    let old = core::mem::take(&mut f.body);
    let label_at = |at: usize| match &old[at] {
        Op::Label { id, .. } => *id,
        _ => added[added.partition_point(|(to, _)| *to < at)].1,
    };
    let label = |id: LabelId| Op::Label { id, params: vec![] };
    let mut labels = added.iter().peekable();
    let mut pending = changes.into_iter().peekable();
    let mut out = Vec::with_capacity(old.len() + old.len() / 8);
    let mut outlined = Vec::new();
    for (at, o) in old.iter().enumerate() {
        let here = labels
            .next_if(|(to, _)| *to == at)
            .map(|(_, id)| label(*id));
        let change = pending.next_if(|(changed, _)| *changed == at);
        let jump = |d: &Detour| Op::Jmp {
            target: label_at(d.to),
        };
        match (change.map(|(_, change)| change), o) {
            (Some(Change::Insert(detour)), o) => {
                let jump = jump(&detour);
                out.extend(detour.copied);
                out.push(jump);
                out.push(o.clone());
            }
            (Some(Change::JumpTo(detour)), _) => {
                out.extend(here);
                let jump = jump(&detour);
                out.extend(detour.copied);
                out.push(jump);
            }
            (Some(Change::BranchTo(detour)), Op::JmpIf { cond, .. }) => {
                out.extend(here);
                let jump = jump(&detour);
                let target = if detour.copied.is_empty() {
                    label_at(detour.to)
                } else {
                    let id = fresh_label();
                    outlined.push(label(id));
                    outlined.extend(detour.copied);
                    outlined.push(jump);
                    id
                };
                out.push(Op::JmpIf {
                    cond: cond.clone(),
                    target,
                });
            }
            (Some(Change::Decide(taken)), Op::JmpIf { target, .. }) => {
                out.extend(here);
                if taken {
                    out.push(Op::Jmp { target: *target });
                }
            }
            (_, o) => {
                out.extend(here);
                out.push(o.clone());
            }
        }
    }
    out.extend(outlined);
    f.body = out;
    cfg::simplify(&mut f.body);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLAG: u32 = 0;
    const OTHER: u32 = 1;
    const OUT: u32 = 2;

    fn i32c(v: i32) -> Expr {
        Expr::Const {
            ty: Type::I32,
            val: ConstVal::I32(v),
        }
    }

    fn compare(op: BinaryOp, local: u32, with: i32) -> Expr {
        Expr::Binary {
            op,
            lhs: Box::new(Expr::LocalGet(local)),
            rhs: Box::new(i32c(with)),
            ty: Type::I32,
        }
    }

    fn set(idx: u32, val: Expr) -> Op {
        Op::LocalSet { idx, val }
    }

    fn label(id: LabelId) -> Op {
        Op::Label { id, params: vec![] }
    }

    fn jump(target: LabelId) -> Op {
        Op::Jmp { target }
    }

    fn branch(cond: Expr, target: LabelId) -> Op {
        Op::JmpIf { cond, target }
    }

    fn give(v: i32) -> Op {
        Op::Return {
            vals: vec![i32c(v)],
        }
    }

    fn call() -> Op {
        Op::CallC {
            func_idx: 0,
            sig_override: None,
            args: vec![],
            sret_dst: None,
            ret_local: Some(OTHER),
        }
    }

    fn run(ops: Vec<Op>) -> Option<Vec<Op>> {
        let mut f = Function::new(vec![Type::I32; 2], vec![Type::I32], vec![Type::I32; 2]);
        f.body = ops;
        body(&mut f).then_some(f.body)
    }

    fn result(ops: &[Op], flag: i32, other: i32) -> i32 {
        let mut locals = [flag, other, 0, 0];
        let position = |label: LabelId| {
            ops.iter()
                .position(|o| matches!(o, Op::Label { id, .. } if *id == label))
                .unwrap()
        };
        let value = |locals: &[i32], e: &Expr| {
            let mut e = e.clone();
            for (local, v) in locals.iter().enumerate() {
                replace_local(&mut e, local as u32, &i32c(*v));
            }
            while fold::expr(&mut e) {}
            constant_i32(&e).unwrap()
        };
        let mut at = 0;
        loop {
            at = match &ops[at] {
                Op::LocalSet { idx, val } => {
                    locals[*idx as usize] = value(&locals, val);
                    at + 1
                }
                Op::CallC { .. } => {
                    locals[OTHER as usize] = 7;
                    at + 1
                }
                Op::Jmp { target } => position(*target),
                Op::JmpIf { cond, target } if value(&locals, cond) != 0 => position(*target),
                Op::Return { vals } => return value(&locals, &vals[0]),
                _ => at + 1,
            };
        }
    }

    fn agrees(before: Vec<Op>) -> Vec<Op> {
        let after = run(before.clone()).expect("changes something");
        for flag in -2..3 {
            for other in -2..3 {
                assert_eq!(
                    result(&before, flag, other),
                    result(&after, flag, other),
                    "flag {flag}, other {other}: {after:#?}"
                );
            }
        }
        after
    }

    fn branches(ops: &[Op]) -> usize {
        ops.iter().filter(|o| matches!(o, Op::JmpIf { .. })).count()
    }

    #[test]
    fn a_constant_result_goes_straight_to_its_case() {
        let after = agrees(vec![
            branch(compare(BinaryOp::Lt, FLAG, 0), 1),
            set(OUT, i32c(1)),
            jump(2),
            label(1),
            set(OUT, i32c(-1)),
            label(2),
            set(
                3,
                Expr::Binary {
                    op: BinaryOp::Shl,
                    lhs: Box::new(Expr::LocalGet(OUT)),
                    rhs: Box::new(i32c(1)),
                    ty: Type::I32,
                },
            ),
            branch(compare(BinaryOp::Lt, 3, 0), 3),
            give(10),
            label(3),
            Op::Return {
                vals: vec![Expr::LocalGet(3)],
            },
        ]);
        assert_eq!(branches(&after), 1, "{after:#?}");
    }

    #[test]
    fn nothing_is_left_behind_a_jump_that_is_now_always_taken() {
        let after = agrees(vec![
            set(OUT, i32c(9)),
            branch(compare(BinaryOp::Ge, OUT, 8), 1),
            set(FLAG, i32c(3)),
            set(OUT, i32c(11)),
            label(1),
            Op::Return {
                vals: vec![Expr::LocalGet(FLAG)],
            },
        ]);
        assert!(!after.contains(&set(FLAG, i32c(3))), "{after:#?}");
    }

    #[test]
    fn a_wide_condition_never_becomes_a_narrow_constant() {
        let mut f = Function::new(vec![Type::I64], vec![Type::I64], vec![]);
        f.body = vec![
            branch(Expr::LocalGet(0), 1),
            branch(compare(BinaryOp::Eq, 0, 5), 1),
            Op::Return {
                vals: vec![Expr::LocalGet(0)],
            },
            label(1),
            Op::Return {
                vals: vec![Expr::LocalGet(0)],
            },
        ];
        assert!(!body(&mut f), "{:#?}", f.body);
    }

    #[test]
    fn a_short_circuit_condition_branches_once_per_part() {
        let after = agrees(vec![
            set(OUT, compare(BinaryOp::Eq, FLAG, 0)),
            branch(compare(BinaryOp::Eq, OUT, 0), 1),
            set(OUT, compare(BinaryOp::Gt, OTHER, 0)),
            label(1),
            branch(compare(BinaryOp::Eq, OUT, 0), 2),
            give(1),
            label(2),
            give(2),
        ]);
        let first = after.iter().find_map(|o| match o {
            Op::JmpIf { target, .. } => Some(*target),
            _ => None,
        });
        assert_eq!(first, Some(2), "{after:#?}");
    }

    #[test]
    fn a_condition_already_branched_on_is_not_tested_again() {
        for (again, op) in [BinaryOp::Lt, BinaryOp::Ge].into_iter().enumerate() {
            let after = agrees(vec![
                branch(compare(BinaryOp::Lt, FLAG, 1), 1),
                branch(compare(op, FLAG, 1), 2),
                give(again as i32),
                label(1),
                give(5),
                label(2),
                give(6),
            ]);
            assert_eq!(branches(&after), 1, "{after:#?}");
        }
    }

    #[test]
    fn a_condition_whose_local_changed_is_tested_again() {
        let changed = |change: Op| {
            run(vec![
                branch(compare(BinaryOp::Eq, OTHER, 1), 1),
                change,
                branch(compare(BinaryOp::Eq, OTHER, 1), 2),
                give(0),
                label(1),
                give(5),
                label(2),
                give(6),
            ])
        };
        assert!(changed(set(OTHER, Expr::LocalGet(FLAG))).is_none());
        assert!(changed(call()).is_none());
        assert!(changed(set(OUT, i32c(1))).is_some());
    }

    #[test]
    fn a_block_with_two_ways_in_knows_neither_condition() {
        assert!(run(vec![
            branch(compare(BinaryOp::Eq, FLAG, 1), 1),
            branch(compare(BinaryOp::Eq, FLAG, 2), 1),
            give(0),
            label(1),
            branch(compare(BinaryOp::Eq, FLAG, 1), 2),
            give(5),
            label(2),
            give(6),
        ])
        .is_some_and(|ops| result(&ops, 2, 0) == 5 && result(&ops, 1, 0) == 6));
    }

    #[test]
    fn an_order_of_floats_does_not_decide_its_opposite() {
        let order = |op| Expr::Binary {
            op,
            lhs: Box::new(Expr::LocalGet(FLAG)),
            rhs: Box::new(Expr::LocalGet(OTHER)),
            ty: Type::F64,
        };
        let mut f = Function::new(vec![Type::F64; 2], vec![Type::I32], vec![]);
        f.body = vec![
            branch(order(BinaryOp::Lt), 1),
            branch(order(BinaryOp::Ge), 2),
            give(0),
            label(1),
            give(1),
            label(2),
            give(2),
        ];
        assert!(!body(&mut f), "{:#?}", f.body);
    }

    #[test]
    fn a_loop_is_entered_through_its_head() {
        assert!(run(vec![
            set(OUT, i32c(0)),
            label(1),
            branch(compare(BinaryOp::Ge, OUT, 3), 2),
            call(),
            set(
                OUT,
                Expr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(Expr::LocalGet(OUT)),
                    rhs: Box::new(i32c(1)),
                    ty: Type::I32,
                },
            ),
            jump(1),
            label(2),
            give(0),
        ])
        .is_none());
    }

    #[test]
    fn a_statement_with_effects_is_not_copied() {
        assert!(run(vec![
            branch(compare(BinaryOp::Lt, FLAG, 0), 1),
            set(OUT, i32c(1)),
            jump(2),
            label(1),
            set(OUT, i32c(2)),
            label(2),
            call(),
            branch(compare(BinaryOp::Eq, OUT, 1), 3),
            give(0),
            label(3),
            give(1),
        ])
        .is_none());
    }
}
