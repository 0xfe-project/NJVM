//! Loop-invariant code motion on flat NJVM-IR bodies.
//!
//! A computation inside a loop whose inputs the loop never changes produces the
//! same value on every iteration, so it is computed once in front of the loop
//! instead. This pass is deliberately narrow: it only moves a statement that
//!
//! - is a `LocalSet` of a value that is pure and reads no memory,
//! - is the only write of its local in the loop, with every read of that local
//!   in a block the defining block dominates, so no iteration can see another
//!   iteration's value, and
//! - either sits in a block that dominates every way out of the loop, so it ran
//!   on every path the loop could take, or cannot trap and defines a local that
//!   nothing outside the loop reads.
//!
//! Loops with no exit at all are left alone, as are loops whose entry
//! block has more than one predecessor, or a predecessor that goes anywhere but
//! the entry: there is nowhere to put the work.

use crate::collections::{vec, Vec};
use crate::computed_goto::visit_expr;
use crate::expr::Expr;
use crate::module::Function;
use crate::op::Op;
use crate::types::{BinaryOp, Type};

use super::cfg::{self, Block};
use super::local;

fn words(n: usize) -> usize {
    n.div_ceil(64)
}

pub(super) fn has(set: &[u64], i: usize) -> bool {
    set[i / 64] >> (i % 64) & 1 == 1
}

fn add(set: &mut [u64], i: usize) {
    set[i / 64] |= 1 << (i % 64);
}

pub(super) fn predecessors(successors: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut pred: Vec<Vec<usize>> = vec![Vec::new(); successors.len()];
    for (i, out) in successors.iter().enumerate() {
        for s in out.iter() {
            if !pred[*s].contains(&i) {
                pred[*s].push(i);
            }
        }
    }
    pred
}

pub(super) fn dominators(pred: &[Vec<usize>], n: usize) -> Vec<Vec<u64>> {
    let w = words(n);
    let mut all = vec![0u64; w];
    for i in 0..n {
        add(&mut all, i);
    }
    let mut dom = vec![all; n];
    let mut entry = vec![0u64; w];
    add(&mut entry, 0);
    dom[0] = entry;
    loop {
        let mut changed = false;
        for i in 1..n {
            let mut next = vec![0u64; w];
            if pred[i].is_empty() {
                add(&mut next, i);
            } else {
                for k in 0..w {
                    next[k] = u64::MAX;
                }
                for p in pred[i].iter() {
                    for k in 0..w {
                        next[k] &= dom[*p][k];
                    }
                }
                add(&mut next, i);
            }
            if next != dom[i] {
                dom[i] = next;
                changed = true;
            }
        }
        if !changed {
            return dom;
        }
    }
}

fn for_each_expr(o: &Op, f: &mut dyn FnMut(&Expr)) {
    match o {
        Op::JmpIf { cond, .. } => f(cond),
        Op::BrTable { index, .. } => f(index),
        Op::GotoIndirect { target } => f(target),
        Op::Store { ptr, val, .. } | Op::VolatileStore { ptr, val, .. } => {
            f(ptr);
            f(val);
        }
        Op::VolatileLoad { ptr, .. } | Op::StackRestore { ptr } => f(ptr),
        Op::Alloca { size, .. } => f(size),
        Op::StackSave { .. } => {}
        Op::SimdStoreLane { ptr, vec: v, .. } => {
            f(ptr);
            f(v);
        }
        Op::Return { vals } => vals.iter().for_each(|v| f(v)),
        Op::Switch { scrutinee, .. } | Op::TypeSwitch { scrutinee, .. } => f(scrutinee),
        Op::Call { args, .. }
        | Op::Throw { args, .. }
        | Op::ReturnCall { args, .. }
        | Op::ReturnCallC { args, .. } => args.iter().for_each(|a| f(a)),
        Op::ReturnCallCIndirect { callee, args, .. } => {
            f(callee);
            args.iter().for_each(|a| f(a));
        }
        Op::OverflowArith { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        Op::CallIndirect { callee, args, .. } => {
            f(callee);
            args.iter().for_each(|a| f(a));
        }
        Op::CallC { args, sret_dst, .. } => {
            args.iter().for_each(|a| f(a));
            if let Some(d) = sret_dst {
                f(d);
            }
        }
        Op::CallCIndirect {
            callee,
            args,
            sret_dst,
            ..
        } => {
            f(callee);
            args.iter().for_each(|a| f(a));
            if let Some(d) = sret_dst {
                f(d);
            }
        }
        Op::Setjmp { buf, .. } => f(buf),
        Op::Longjmp { buf, val } => {
            f(buf);
            f(val);
        }
        Op::Await { channel, .. } => f(channel),
        Op::Yield { val } => f(val),
        Op::LocalSet { val, .. } | Op::GlobalSet { val, .. } => f(val),
        Op::MemoryCopy { dest, src, len } | Op::MemoryInit { dest, src, len, .. } => {
            f(dest);
            f(src);
            f(len);
        }
        Op::MemoryFill { dest, val, len } => {
            f(dest);
            f(val);
            f(len);
        }
        Op::MemoryGrow { delta } => f(delta),
        Op::Atomic {
            ptr,
            val,
            replacement,
            ..
        } => {
            if let Some(x) = ptr {
                f(x);
            }
            if let Some(x) = val {
                f(x);
            }
            if let Some(x) = replacement {
                f(x);
            }
        }
        Op::Drop { val } => f(val),
        Op::Label { .. }
        | Op::Jmp { .. }
        | Op::Unreachable
        | Op::DataDrop { .. }
        | Op::MemorySize
        | Op::Const { .. }
        | Op::GpuBarrier { .. }
        | Op::Nop => {}
        // A flat body carries none of these; is_flat rejects the function first.
        Op::Block { .. } | Op::Loop { .. } | Op::If { .. } | Op::TryTable { .. } => {}
    }
}

fn writes_of(o: &Op, out: &mut Vec<u32>) {
    out.extend(o.written_locals().into_iter().flatten());
    for_each_expr(o, &mut |e| {
        visit_expr(e, &mut |x| {
            if let Expr::LocalTee { idx, .. } = x {
                out.push(*idx);
            }
        })
    });
}

fn reads_of(e: &Expr, out: &mut Vec<u32>) {
    visit_expr(e, &mut |x| {
        if let Expr::LocalGet(i) = x {
            out.push(*i);
        }
    });
}

fn cannot_trap(e: &Expr) -> bool {
    let mut safe = true;
    visit_expr(e, &mut |x| {
        safe &= !matches!(
            x,
            Expr::Binary {
                op: BinaryOp::Div | BinaryOp::Rem,
                ..
            } | Expr::Convert {
                from: Type::F32 | Type::F64,
                to: Type::I8
                    | Type::U8
                    | Type::I16
                    | Type::U16
                    | Type::I32
                    | Type::U32
                    | Type::I64
                    | Type::U64,
                ..
            }
        );
    });
    safe
}

fn must_run(dom: &[Vec<u64>], exits: &[usize], block: usize) -> bool {
    exits.iter().all(|e| has(&dom[*e], block))
}

#[derive(Clone, Copy)]
struct Position {
    block: usize,
    op: usize,
}

fn reads_by_local(ops: &[Op], blocks: &[Block], locals: usize) -> Vec<Vec<Position>> {
    let mut reads = vec![Vec::new(); locals];
    for (block, range) in blocks.iter().enumerate() {
        for (op, o) in ops.iter().enumerate().take(range.end).skip(range.start) {
            for_each_expr(o, &mut |e| {
                visit_expr(e, &mut |x| {
                    if let Expr::LocalGet(i) = x {
                        reads[*i as usize].push(Position { block, op });
                    }
                })
            });
        }
    }
    reads
}

fn follows(dom: &[Vec<u64>], read: Position, def: Position) -> bool {
    if read.block == def.block {
        read.op > def.op
    } else {
        has(&dom[read.block], def.block)
    }
}

pub(super) fn loop_body(header: usize, latch: usize, predecessors: &[Vec<usize>]) -> Vec<bool> {
    let mut body = vec![false; predecessors.len()];
    body[header] = true;
    let mut pending = vec![latch];
    while let Some(b) = pending.pop() {
        if !core::mem::replace(&mut body[b], true) {
            pending.extend(predecessors[b].iter().copied());
        }
    }
    body
}

pub(crate) fn body(f: &mut Function) -> bool {
    let ops = &mut f.body;
    if ops.is_empty() || !cfg::is_flat(ops) {
        return false;
    }
    let blocks: Vec<Block> = cfg::split_basic(ops);
    let n = blocks.len();
    let successors = cfg::successors(ops, &blocks);
    let pred = predecessors(&successors);
    let dom = dominators(&pred, n);

    // Natural loops, one entry per header, each with every block that reaches a
    // latch without leaving through the header.
    let mut loops: Vec<(usize, Vec<usize>)> = Vec::new();
    for latch in 0..n {
        for header in successors[latch].iter().copied() {
            if !has(&dom[latch], header) {
                continue;
            }
            let inloop = loop_body(header, latch, &pred);
            let members: Vec<usize> = (0..n).filter(|i| inloop[*i]).collect();
            match loops.iter_mut().find(|(h, _)| *h == header) {
                Some((_, have)) => {
                    for m in members {
                        if !have.contains(&m) {
                            have.push(m);
                        }
                    }
                }
                None => loops.push((header, members)),
            }
        }
    }

    if loops.is_empty() {
        return false;
    }
    let reads = reads_by_local(ops, &blocks, f.params.len() + f.locals.len());
    let mut hoists: Vec<(usize, Vec<Op>)> = Vec::new();
    let mut moved = vec![false; ops.len()];
    for (header, members) in loops.iter() {
        let mut inloop = vec![false; n];
        for m in members.iter() {
            inloop[*m] = true;
        }
        let exits: Vec<usize> = members
            .iter()
            .copied()
            .filter(|b| successors[*b].iter().any(|s| !inloop[*s]))
            .collect();
        if exits.is_empty() {
            continue;
        }
        // The one way in, and it must lead nowhere else.
        let entry: Vec<usize> = pred[*header]
            .iter()
            .copied()
            .filter(|p| !inloop[*p])
            .collect();
        let [preheader] = entry[..] else { continue };
        if successors[preheader].len() != 1 || successors[preheader][0] != *header {
            continue;
        }
        if blocks[*header].label.is_none() {
            continue;
        }

        let mut written: Vec<u32> = Vec::new();
        for m in members.iter() {
            for o in ops[blocks[*m].start..blocks[*m].end].iter() {
                writes_of(o, &mut written);
            }
        }

        // Statements that could move: pure, memory-free, and somewhere that runs
        // on every way out of the loop.
        let mut candidates: Vec<(u32, &Expr, usize, usize)> = Vec::new();
        for m in members.iter() {
            let runs_whenever_the_loop_does = must_run(&dom, &exits, *m);
            for k in blocks[*m].start..blocks[*m].end {
                let Op::LocalSet { idx, val } = &ops[k] else {
                    continue;
                };
                if moved[k] {
                    continue;
                }
                if !local::is_pure(val) || !local::is_memory_free(val) {
                    continue;
                }
                if written.iter().filter(|w| **w == *idx).count() != 1 {
                    continue;
                }
                if !runs_whenever_the_loop_does && !cannot_trap(val) {
                    continue;
                }
                let def = Position { block: *m, op: k };
                let mut reads_that_matter = reads[*idx as usize]
                    .iter()
                    .filter(|read| !runs_whenever_the_loop_does || inloop[read.block]);
                if !reads_that_matter.all(|read| follows(&dom, *read, def)) {
                    continue;
                }
                candidates.push((*idx, val, *m, k));
            }
        }
        if candidates.is_empty() {
            continue;
        }

        // Invariant: a value whose reads the loop never writes, or that an
        // already chosen statement defines earlier in the same iteration.
        let mut chosen: Vec<usize> = Vec::new();
        let mut known: Vec<(u32, usize, usize)> = Vec::new();
        loop {
            let mut grew = false;
            for (i, (local, val, block, op_idx)) in candidates.iter().enumerate() {
                if chosen.contains(&i) {
                    continue;
                }
                let mut reads = Vec::new();
                reads_of(val, &mut reads);
                let settled = reads.iter().all(|r| {
                    !written.contains(r)
                        || known.iter().any(|(l, def_blk, def_op)| {
                            l == r
                                && ((*def_blk == *block && *def_op < *op_idx)
                                    || (*def_blk != *block && has(&dom[*block], *def_blk)))
                        })
                });
                if settled {
                    chosen.push(i);
                    known.push((*local, *block, *op_idx));
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
        if chosen.is_empty() {
            continue;
        }

        let mut target: Option<usize> = None;
        for i in chosen {
            let (_, val, _, k) = candidates[i];
            moved[k] = true;
            let at = *target.get_or_insert(hoists.len());
            if at == hoists.len() {
                hoists.push((preheader, Vec::new()));
            }
            let idx = match &ops[k] {
                Op::LocalSet { idx, .. } => *idx,
                _ => unreachable!(),
            };
            hoists[at].1.push(Op::LocalSet {
                idx,
                val: val.clone(),
            });
        }
    }

    if hoists.is_empty() {
        return false;
    }

    // Rebuild: the moved statements run at the end of the preheader's own
    // straight-line code and before it enters the loop.
    let mut out: Vec<Op> = Vec::with_capacity(ops.len());
    for (i, b) in blocks.iter().enumerate() {
        if let Some(label_op) = b.label_op {
            out.push(ops[label_op].clone());
        }
        let transfer = b.end > b.start && cfg::ends_transfer(&ops[b.end - 1]);
        let body_end = if transfer { b.end - 1 } else { b.end };
        for k in b.start..body_end {
            if !moved[k] {
                out.push(ops[k].clone());
            }
        }
        if let Some((_, list)) = hoists.iter().find(|(p, _)| *p == i) {
            out.extend(list.iter().cloned());
        }
        if transfer {
            out.push(ops[b.end - 1].clone());
        }
    }
    *ops = out;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::LabelId;
    use crate::types::ConstVal;
    use alloc::boxed::Box;

    fn i32c(v: i32) -> Expr {
        Expr::Const {
            ty: Type::I32,
            val: ConstVal::I32(v),
        }
    }

    fn of(op: BinaryOp, local: u32, with: i32) -> Expr {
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

    #[test]
    fn a_value_leaves_the_loop_after_the_ones_it_is_made_from_wherever_they_are_written() {
        const COUNTER: u32 = 0;
        const FIRST: u32 = 1;
        const SECOND: u32 = 2;
        let mut f = Function::new(vec![], vec![Type::I32], vec![Type::I32; 3]);
        f.body = vec![
            set(COUNTER, i32c(0)),
            label(1),
            Op::Jmp { target: 4 },
            label(2),
            set(SECOND, of(BinaryOp::Add, FIRST, 1)),
            set(COUNTER, of(BinaryOp::Add, COUNTER, 1)),
            Op::JmpIf {
                cond: of(BinaryOp::Lt, COUNTER, 9),
                target: 1,
            },
            Op::Return {
                vals: vec![Expr::LocalGet(SECOND)],
            },
            label(4),
            set(FIRST, i32c(4)),
            Op::Jmp { target: 2 },
        ];
        assert!(body(&mut f));
        let at = |op: Op| f.body.iter().position(|o| *o == op).unwrap();
        let first = at(set(FIRST, i32c(4)));
        let second = at(set(SECOND, of(BinaryOp::Add, FIRST, 1)));
        assert!(first < second && second < at(label(1)), "{:#?}", f.body);
    }

    #[test]
    fn a_value_does_not_leave_the_outer_loop_ahead_of_one_that_only_left_the_inner() {
        const OUTER: u32 = 0;
        const INNER: u32 = 1;
        const FIRST: u32 = 2;
        const SECOND: u32 = 3;
        let again = |counter, target| Op::JmpIf {
            cond: of(BinaryOp::Lt, counter, 9),
            target,
        };
        let mut f = Function::new(vec![], vec![Type::I32], vec![Type::I32; 4]);
        f.body = vec![
            set(OUTER, i32c(0)),
            label(1),
            set(INNER, i32c(0)),
            label(2),
            set(FIRST, i32c(4)),
            set(INNER, of(BinaryOp::Add, INNER, 1)),
            again(INNER, 2),
            set(SECOND, of(BinaryOp::Add, FIRST, 1)),
            set(OUTER, of(BinaryOp::Add, OUTER, 1)),
            again(OUTER, 1),
            Op::Return {
                vals: vec![Expr::LocalGet(SECOND)],
            },
        ];
        while body(&mut f) {
            let at = |op: Op| f.body.iter().position(|o| *o == op).unwrap();
            let first = at(set(FIRST, i32c(4)));
            let second = at(set(SECOND, of(BinaryOp::Add, FIRST, 1)));
            assert!(first < second, "{:#?}", f.body);
        }
        assert!(f.body[..4].contains(&set(SECOND, of(BinaryOp::Add, FIRST, 1))));
    }
}
