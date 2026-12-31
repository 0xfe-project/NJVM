use crate::collections::{self, Vec};
use crate::machine::machine_ir::{
    MachineBlock, MachineBlockId, MachineEdge, MachineInstKind, MachineProgram, MachineTerminator,
};

use super::peephole::{visit_edges, visit_edges_mut};

pub(super) fn arrange_blocks(program: &mut MachineProgram) {
    skip_empty_blocks(program);
    let order = fallthrough_order(program);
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

fn fallthrough_order(program: &MachineProgram) -> Vec<usize> {
    let count = program.blocks.len();
    let mut placed = collections::vec![false; count];
    let mut order = Vec::with_capacity(count);
    let mut waiting = Vec::from_iter([program.entry.as_usize()]);
    let mut rarely_run = Vec::new();
    while let Some(start) = waiting.pop().or_else(|| rarely_run.pop()) {
        let mut next = Some(start);
        while let Some(at) = next.filter(|at| !core::mem::replace(&mut placed[*at], true)) {
            order.push(at);
            next = None;
            let mut successors = Vec::new();
            visit_edges(&program.blocks[at].terminator, |edge| {
                successors.push(edge.target.as_usize());
            });
            for successor in successors {
                if placed[successor] {
                    continue;
                }
                if ends_in_trap(&program.blocks[successor]) {
                    rarely_run.push(successor);
                } else {
                    waiting.extend(next.replace(successor));
                }
            }
        }
    }
    order
}

fn ends_in_trap(block: &MachineBlock) -> bool {
    let is_tail_call =
        |kind: &MachineInstKind| matches!(kind, MachineInstKind::NativeCallC { is_tail: true, .. });
    matches!(block.terminator, MachineTerminator::Trap { .. })
        && !block.ops.last().is_some_and(|op| is_tail_call(&op.kind))
}
