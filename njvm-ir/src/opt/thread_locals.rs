use super::cfg::{self, Block};
use super::loops::{dominators, has, loop_body, predecessors};
use crate::collections::{vec, Vec};
use crate::computed_goto::{for_each_expr, for_each_expr_mut, visit_expr, walk_expr_mut};
use crate::expr::Expr;
use crate::module::Function;
use crate::op::Op;
use crate::types::Type;

struct Graph {
    blocks: Vec<Block>,
    successors: Vec<Vec<usize>>,
    dominators: Vec<Vec<u64>>,
    loops: Vec<Vec<bool>>,
}

impl Graph {
    fn of(ops: &[Op]) -> Self {
        let blocks = cfg::split_basic(ops);
        let successors = cfg::successors(ops, &blocks);
        let predecessors = predecessors(&successors);
        let dominators = dominators(&predecessors, blocks.len());
        let mut loops = Vec::new();
        for (latch, targets) in successors.iter().enumerate() {
            for &header in targets.iter().filter(|&&h| has(&dominators[latch], h)) {
                loops.push(loop_body(header, latch, &predecessors));
            }
        }
        Graph {
            blocks,
            successors,
            dominators,
            loops,
        }
    }

    fn always_leads_to(&self, used_in: &[bool], ops: &[Op]) -> Vec<bool> {
        let gives_up = |b: &Block| matches!(ops[b.start..b.end].last(), Some(Op::Unreachable));
        let mut leads = vec![true; self.blocks.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..self.blocks.len()).rev() {
                let next = &self.successors[b];
                let still = used_in[b]
                    || gives_up(&self.blocks[b])
                    || (!next.is_empty() && next.iter().all(|&s| leads[s]));
                changed |= leads[b] != still;
                leads[b] = still;
            }
        }
        leads
    }

    fn repeats_more_than(&self, block: usize, other: usize) -> bool {
        self.loops.iter().any(|body| body[block] && !body[other])
    }

    fn earliest_place(&self, used_in: usize, leads: &[bool]) -> usize {
        let dominating = &self.dominators[used_in];
        let depth = |b: usize| -> u32 { self.dominators[b].iter().map(|w| w.count_ones()).sum() };
        (0..self.blocks.len())
            .filter(|&b| has(dominating, b) && leads[b] && !self.repeats_more_than(b, used_in))
            .min_by_key(|&b| depth(b))
            .unwrap_or(used_in)
    }
}

fn uses(o: &Op, global: u32) -> usize {
    let mut count = 0;
    for_each_expr(o, &mut |e| {
        visit_expr(e, &mut |x| {
            count += usize::from(matches!(x, Expr::ExternGlobalAddr(g) if *g == global));
        })
    });
    count
}

fn read_instead(o: &mut Op, global: u32, local: u32) {
    for_each_expr_mut(o, &mut |e| {
        walk_expr_mut(e, &mut |x| {
            if matches!(x, Expr::ExternGlobalAddr(g) if *g == global) {
                *x = Expr::LocalGet(local);
            }
        })
    });
}

pub(crate) fn share_addresses(f: &mut Function, thread_locals: &[u32]) -> bool {
    let rejoins_saved_state = |o: &Op| matches!(o, Op::Setjmp { .. } | Op::GotoIndirect { .. });
    if !cfg::is_flat(&f.body) || f.body.iter().any(rejoins_saved_state) {
        return false;
    }
    thread_locals
        .iter()
        .fold(false, |changed, &global| share(f, global) | changed)
}

fn share(f: &mut Function, global: u32) -> bool {
    if f.body.iter().map(|o| uses(o, global)).sum::<usize>() < 2 {
        return false;
    }
    let graph = Graph::of(&f.body);
    let uses_in: Vec<usize> = graph
        .blocks
        .iter()
        .map(|b| f.body[b.start..b.end].iter().map(|o| uses(o, global)).sum())
        .collect();
    let used_in: Vec<bool> = uses_in.iter().map(|&count| count > 0).collect();
    let leads = graph.always_leads_to(&used_in, &f.body);
    let mut places: Vec<(usize, Vec<usize>)> = Vec::new();
    for b in (0..graph.blocks.len()).filter(|&b| used_in[b]) {
        let place = graph.earliest_place(b, &leads);
        match places.iter_mut().find(|(other, _)| *other == place) {
            Some((_, readers)) => readers.push(b),
            None => places.push((place, vec![b])),
        }
    }
    let mut lookups: Vec<(usize, u32)> = Vec::new();
    for (place, readers) in places {
        if readers.iter().map(|&b| uses_in[b]).sum::<usize>() < 2 {
            continue;
        }
        let local = (f.params.len() + f.locals.len()) as u32;
        f.locals.push(Type::Ptr);
        let Block { start, end, .. } = graph.blocks[place];
        let transfers = |o: &Op| cfg::ends_transfer(o) || matches!(o, Op::JmpIf { .. });
        let at = (start..end)
            .find(|&i| uses(&f.body[i], global) > 0 || transfers(&f.body[i]))
            .unwrap_or(end);
        lookups.push((at, local));
        for b in readers {
            let block = &graph.blocks[b];
            for o in &mut f.body[block.start..block.end] {
                read_instead(o, global, local);
            }
        }
    }
    lookups.sort_unstable();
    for &(at, idx) in lookups.iter().rev() {
        let val = Expr::ExternGlobalAddr(global);
        f.body.insert(at, Op::LocalSet { idx, val });
    }
    !lookups.is_empty()
}
