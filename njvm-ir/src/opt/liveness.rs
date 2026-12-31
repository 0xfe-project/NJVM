use super::cfg::{self, Block};
use super::local::{is_memory_free, is_pure};
use crate::collections::{vec, Vec};
use crate::computed_goto::{for_each_expr, visit_expr};
use crate::expr::Expr;
use crate::module::Function;
use crate::op::Op;

#[derive(Clone, PartialEq)]
pub(crate) struct LocalSet(Vec<u64>);

impl LocalSet {
    fn new(locals: usize) -> Self {
        LocalSet(vec![0; locals.div_ceil(64)])
    }

    fn all(locals: usize) -> Self {
        LocalSet(vec![u64::MAX; locals.div_ceil(64)])
    }

    pub(crate) fn contains(&self, local: u32) -> bool {
        self.0[local as usize / 64] >> (local % 64) & 1 == 1
    }

    fn insert(&mut self, local: u32) {
        self.0[local as usize / 64] |= 1 << (local % 64);
    }

    fn remove(&mut self, local: u32) {
        self.0[local as usize / 64] &= !(1 << (local % 64));
    }

    fn extend(&mut self, other: &LocalSet) {
        for (word, more) in self.0.iter_mut().zip(&other.0) {
            *word |= more;
        }
    }

    fn extend_within(&mut self, other: &LocalSet, allowed: &LocalSet) -> bool {
        let mut grew = false;
        for ((word, more), allowed) in self.0.iter_mut().zip(&other.0).zip(&allowed.0) {
            let more = more & allowed;
            grew |= more & !*word != 0;
            *word |= more;
        }
        grew
    }
}

fn before(o: &Op, live: &mut LocalSet) {
    for written in o.written_locals().into_iter().flatten() {
        live.remove(written);
    }
    for_each_expr(o, &mut |e| {
        visit_expr(e, &mut |x| {
            if let Expr::LocalGet(i) = x {
                live.insert(*i);
            }
        })
    });
}

fn live_out(successors: &[usize], live_in: &[LocalSet], locals: usize) -> LocalSet {
    let mut live = LocalSet::new(locals);
    for s in successors {
        live.extend(&live_in[*s]);
    }
    live
}

pub(crate) fn live_in(
    ops: &[Op],
    blocks: &[Block],
    successors: &[Vec<usize>],
    locals: usize,
) -> Vec<LocalSet> {
    let mut live_in = Vec::with_capacity(blocks.len());
    let mut passes_through = Vec::with_capacity(blocks.len());
    for block in blocks {
        let mut read_first = LocalSet::new(locals);
        let mut unwritten = LocalSet::all(locals);
        for o in ops[block.start..block.end].iter().rev() {
            before(o, &mut read_first);
            for written in o.written_locals().into_iter().flatten() {
                unwritten.remove(written);
            }
        }
        live_in.push(read_first);
        passes_through.push(unwritten);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..blocks.len()).rev() {
            let mut live = core::mem::replace(&mut live_in[b], LocalSet(Vec::new()));
            for s in successors[b].iter().filter(|s| **s != b) {
                changed |= live.extend_within(&live_in[*s], &passes_through[b]);
            }
            live_in[b] = live;
        }
    }
    live_in
}

pub(crate) fn remove_dead_stores(f: &mut Function) -> bool {
    let rejoins_saved_state = |o: &Op| matches!(o, Op::Setjmp { .. } | Op::GotoIndirect { .. });
    if f.body.iter().any(rejoins_saved_state) {
        return false;
    }
    let locals = f.params.len() + f.locals.len();
    let blocks = cfg::split_basic(&f.body);
    let successors = cfg::successors(&f.body, &blocks);
    let live_in = live_in(&f.body, &blocks, &successors, locals);
    let mut changed = false;
    for (b, block) in blocks.iter().enumerate() {
        let mut live = live_out(&successors[b], &live_in, locals);
        for o in f.body[block.start..block.end].iter_mut().rev() {
            changed |= drop_dead_results(o, &live);
            before(o, &mut live);
        }
    }
    f.body.retain(|o| !matches!(o, Op::Nop));
    changed
}

fn drop_dead_results(o: &mut Op, live: &LocalSet) -> bool {
    let has_no_effect = |val: &Expr| is_pure(val) && is_memory_free(val);
    *o = match core::mem::replace(o, Op::Nop) {
        Op::LocalSet { idx, val } if !live.contains(idx) => {
            if has_no_effect(&val) {
                Op::Nop
            } else {
                Op::Drop { val }
            }
        }
        Op::Drop { val } if has_no_effect(&val) => Op::Nop,
        Op::OverflowArith {
            op,
            ty,
            lhs,
            rhs,
            value,
            overflowed,
        } if !live.contains(overflowed) => Op::LocalSet {
            idx: value,
            val: Expr::binary(op.wrapping(), lhs, rhs, ty),
        },
        unchanged => {
            let is_removed = matches!(unchanged, Op::Nop);
            *o = unchanged;
            return is_removed;
        }
    };
    true
}
