use alloc::collections::BTreeSet;

use crate::collections::{self, Vec};
use crate::machine::machine_ir::{
    MachineBlock, MachineBlockId, MachineEdge, MachineProgram, MachineTerminator,
};

use super::peephole::{visit_edges, visit_edges_mut};
use super::rarely_run::{rarely_run_blocks, RarelyCalled};

pub(super) fn arrange_blocks(program: &mut MachineProgram, rarely_called: Option<&RarelyCalled>) {
    skip_empty_blocks(program);
    let rarely_run = rarely_run_blocks(&program.blocks, program.entry, rarely_called);
    let order = fallthrough_order(program, &rarely_run);
    let mut position = collections::vec![MachineBlockId(0); program.blocks.len()];
    for (at, &block) in order.iter().enumerate() {
        position[block] = MachineBlockId(at as u32);
    }
    let mut unplaced: Vec<Option<MachineBlock>> = core::mem::take(&mut program.blocks)
        .into_iter()
        .map(Some)
        .collect();
    program.blocks = order
        .iter()
        .filter_map(|&block| unplaced[block].take())
        .collect();
    program.entry = position[program.entry.as_usize()];
    for (at, block) in program.blocks.iter_mut().enumerate() {
        block.id = MachineBlockId(at as u32);
        visit_edges_mut(&mut block.terminator, |edge| {
            edge.target = position[edge.target.as_usize()];
        });
    }
}

fn skip_empty_blocks(program: &mut MachineProgram) {
    let destinations: Vec<MachineBlockId> = (0..program.blocks.len())
        .map(|block| destination_of(program, block))
        .collect();
    for block in &mut program.blocks {
        visit_edges_mut(&mut block.terminator, |edge| {
            if edge.args.is_empty() {
                edge.target = destinations[edge.target.as_usize()];
            }
        });
        if let MachineTerminator::Branch {
            then_edge,
            else_edge,
            ..
        } = &block.terminator
        {
            if then_edge == else_edge {
                block.terminator = MachineTerminator::Jump(then_edge.clone());
            }
        }
    }
}

fn destination_of(program: &MachineProgram, from: usize) -> MachineBlockId {
    let mut at = from;
    for _ in 0..program.blocks.len() {
        let block = &program.blocks[at];
        match &block.terminator {
            MachineTerminator::Jump(MachineEdge { target, args })
                if block.ops.is_empty() && block.params.is_empty() && args.is_empty() =>
            {
                at = target.as_usize();
            }
            _ => break,
        }
    }
    MachineBlockId(at as u32)
}

fn fallthrough_order(program: &MachineProgram, rarely_run: &[bool]) -> Vec<usize> {
    let count = program.blocks.len();
    let loops = Loops::of(program);
    let mut unplaced_before = collections::vec![0usize; count];
    for (from, block) in program.blocks.iter().enumerate() {
        visit_edges(&block.terminator, |edge| {
            let target = edge.target.as_usize();
            if rarely_run[from] == rarely_run[target] && !loops.closes_one(from, target) {
                unplaced_before[target] += 1;
            }
        });
    }
    let mut placed = collections::vec![false; count];
    let mut order = Vec::with_capacity(count);
    let mut waiting = Vec::from_iter([program.entry.as_usize()]);
    let mut rarely = Vec::new();
    while let Some(start) = waiting.pop().or_else(|| rarely.pop()) {
        let mut next = Some(start);
        while let Some(at) = next.filter(|&at| !core::mem::replace(&mut placed[at], true)) {
            order.push(at);
            let mut successors = Vec::new();
            visit_edges(&program.blocks[at].terminator, |edge| {
                let target = edge.target.as_usize();
                if rarely_run[at] == rarely_run[target] && !loops.closes_one(at, target) {
                    unplaced_before[target] -= 1;
                }
                if !placed[target] {
                    successors.push(target);
                }
            });
            next = successors
                .iter()
                .copied()
                .filter(|&to| rarely_run[at] || !rarely_run[to])
                .max_by_key(|&to| (loops.depth[to], unplaced_before[to] == 0));
            for to in successors {
                if Some(to) == next {
                    continue;
                }
                if rarely_run[to] {
                    rarely.push(to);
                } else {
                    waiting.push(to);
                }
            }
        }
    }
    order
}

struct Loops {
    depth: Vec<u32>,
    back_edges: BTreeSet<(usize, usize)>,
}

impl Loops {
    fn of(program: &MachineProgram) -> Self {
        let count = program.blocks.len();
        let mut successors: Vec<Vec<usize>> = collections::vec![Vec::new(); count];
        let mut predecessors: Vec<Vec<usize>> = collections::vec![Vec::new(); count];
        for (from, block) in program.blocks.iter().enumerate() {
            visit_edges(&block.terminator, |edge| {
                let target = edge.target.as_usize();
                successors[from].push(target);
                predecessors[target].push(from);
            });
        }
        let mut back_edges = BTreeSet::new();
        let mut seen = collections::vec![false; count];
        let mut on_path = collections::vec![false; count];
        let entry = program.entry.as_usize();
        let mut path = Vec::from_iter([(entry, 0usize)]);
        seen[entry] = true;
        on_path[entry] = true;
        while let Some((at, next)) = path.last_mut() {
            let Some(&to) = successors[*at].get(*next) else {
                on_path[*at] = false;
                path.pop();
                continue;
            };
            *next += 1;
            if on_path[to] {
                back_edges.insert((to, *at));
            } else if !core::mem::replace(&mut seen[to], true) {
                on_path[to] = true;
                path.push((to, 0));
            }
        }
        let mut depth = collections::vec![0u32; count];
        let mut header_of = collections::vec![usize::MAX; count];
        let mut inside = Vec::new();
        for &(header, latch) in &back_edges {
            if header_of[header] != header {
                header_of[header] = header;
                depth[header] += 1;
            }
            inside.push(latch);
            while let Some(at) = inside.pop() {
                if core::mem::replace(&mut header_of[at], header) != header {
                    depth[at] += 1;
                    inside.extend_from_slice(&predecessors[at]);
                }
            }
        }
        Self { depth, back_edges }
    }

    fn closes_one(&self, from: usize, to: usize) -> bool {
        self.back_edges.contains(&(to, from))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::machine_ir::{MachineBranchCond, MachineReg, MachineValue};

    fn order(successors: &[&[u32]], rare: &[usize]) -> Vec<usize> {
        let edge = |target: u32| MachineEdge {
            target: MachineBlockId(target),
            args: Vec::new(),
        };
        let blocks: Vec<MachineBlock> = successors
            .iter()
            .enumerate()
            .map(|(at, targets)| MachineBlock {
                id: MachineBlockId(at as u32),
                params: Vec::new(),
                ops: Vec::new(),
                terminator: match **targets {
                    [] => MachineTerminator::Return,
                    [only] => MachineTerminator::Jump(edge(only)),
                    [yes, no, ..] => MachineTerminator::Branch {
                        cond: MachineBranchCond::Value(MachineValue::Reg(MachineReg(9))),
                        then_edge: edge(yes),
                        else_edge: edge(no),
                    },
                },
            })
            .collect();
        let program = MachineProgram {
            entry: MachineBlockId(0),
            fp_reg_init_widths: Vec::new(),
            blocks,
        };
        let rarely_run: Vec<bool> = (0..successors.len()).map(|at| rare.contains(&at)).collect();
        fallthrough_order(&program, &rarely_run)
    }

    #[test]
    fn the_common_path_is_contiguous_and_rare_blocks_come_last() {
        assert_eq!(
            order(&[&[2, 1], &[2], &[4, 3], &[4], &[]], &[1, 3]),
            [0, 2, 4, 3, 1]
        );
    }

    #[test]
    fn a_block_that_may_be_skipped_comes_before_the_block_that_follows_it_either_way() {
        assert_eq!(order(&[&[1, 2], &[2], &[]], &[]), [0, 1, 2]);
        assert_eq!(order(&[&[2, 1], &[2], &[]], &[]), [0, 1, 2]);
    }

    #[test]
    fn a_branch_without_a_better_choice_falls_through_to_its_else_side() {
        assert_eq!(order(&[&[1, 2], &[], &[]], &[]), [0, 2, 1]);
    }

    #[test]
    fn a_loop_is_placed_whole_before_the_block_after_it() {
        assert_eq!(
            order(&[&[1], &[2, 4], &[3], &[1], &[]], &[]),
            [0, 1, 2, 3, 4]
        );
        assert_eq!(
            order(&[&[1], &[4, 2], &[3], &[1], &[]], &[]),
            [0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn every_block_is_placed_once_when_loops_share_blocks() {
        let mut placed = order(&[&[1, 2], &[2], &[1, 3], &[0, 4], &[]], &[2]);
        placed.sort_unstable();
        assert_eq!(placed, [0, 1, 2, 3, 4]);
    }
}
