use crate::collections::{self, Vec};
use crate::machine::machine_ir::{MachineBlock, MachineBlockId};
use crate::machine::peephole::visit_edges;

#[derive(Clone, Debug, Default)]
pub struct FramedBlocks {
    framed: Vec<bool>,
    entered_at: Vec<bool>,
}

impl FramedBlocks {
    pub fn plan(blocks: &[MachineBlock], entry: MachineBlockId, needs_frame: Vec<bool>) -> Self {
        let mut predecessors: Vec<Vec<usize>> = collections::vec![Vec::new(); blocks.len()];
        for (from, block) in blocks.iter().enumerate() {
            visit_edges(&block.terminator, |edge| {
                predecessors[edge.target.as_usize()].push(from);
            });
        }
        let mut framed = needs_frame;
        let mut waiting: Vec<usize> = (0..blocks.len()).filter(|&at| framed[at]).collect();
        while let Some(at) = waiting.pop() {
            visit_edges(&blocks[at].terminator, |edge| {
                let target = edge.target.as_usize();
                if !core::mem::replace(&mut framed[target], true) {
                    waiting.push(target);
                }
                if predecessors[target].iter().any(|&from| !framed[from]) {
                    for &from in &predecessors[target] {
                        if !core::mem::replace(&mut framed[from], true) {
                            waiting.push(from);
                        }
                    }
                }
            });
        }
        let entered_at = (0..blocks.len())
            .map(|at| {
                let from_outside = predecessors[at].iter().any(|&from| !framed[from]);
                framed[at] && (from_outside || at == entry.as_usize())
            })
            .collect();
        Self { framed, entered_at }
    }

    pub fn contains(&self, block: MachineBlockId) -> bool {
        self.framed.get(block.as_usize()).copied().unwrap_or(false)
    }

    pub fn is_entered_at(&self, block: MachineBlockId) -> bool {
        let entered = self.entered_at.get(block.as_usize());
        entered.copied().unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::machine_ir::{
        MachineBranchCond, MachineEdge, MachineReg, MachineTerminator, MachineValue,
    };

    fn edge(target: u32) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args: Vec::new(),
        }
    }

    fn plan(successors: &[&[u32]], needs: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let blocks: Vec<MachineBlock> = successors
            .iter()
            .enumerate()
            .map(|(at, targets)| MachineBlock {
                id: MachineBlockId(at as u32),
                params: Vec::new(),
                ops: Vec::new(),
                terminator: match *targets {
                    [] => MachineTerminator::Return,
                    [only] => MachineTerminator::Jump(edge(*only)),
                    [yes, no, ..] => MachineTerminator::Branch {
                        cond: MachineBranchCond::Value(MachineValue::Reg(MachineReg(9))),
                        then_edge: edge(*yes),
                        else_edge: edge(*no),
                    },
                },
            })
            .collect();
        let needs = (0..blocks.len()).map(|at| needs.contains(&at)).collect();
        let plan = FramedBlocks::plan(&blocks, MachineBlockId(0), needs);
        let ids = |included: fn(&FramedBlocks, MachineBlockId) -> bool| {
            (0..blocks.len())
                .filter(|&at| included(&plan, MachineBlockId(at as u32)))
                .collect()
        };
        (
            ids(FramedBlocks::contains),
            ids(FramedBlocks::is_entered_at),
        )
    }

    #[test]
    fn a_path_that_returns_early_has_no_frame() {
        let (framed, entered) = plan(&[&[1, 2], &[], &[3], &[]], &[2]);
        assert_eq!(
            (framed.as_slice(), entered.as_slice()),
            (&[2, 3][..], &[2][..])
        );
    }

    #[test]
    fn paths_that_meet_enter_the_frame_before_they_part() {
        let (framed, entered) = plan(&[&[1, 2], &[], &[3, 4], &[4], &[]], &[3]);
        assert_eq!(
            (framed.as_slice(), entered.as_slice()),
            (&[2, 3, 4][..], &[2][..])
        );
    }

    #[test]
    fn a_loop_enters_its_frame_once() {
        let (framed, entered) = plan(&[&[1, 4], &[2], &[3, 5], &[2], &[], &[]], &[3]);
        assert_eq!(
            (framed.as_slice(), entered.as_slice()),
            (&[1, 2, 3, 5][..], &[1][..])
        );
    }

    #[test]
    fn a_loop_back_to_the_entry_puts_the_frame_outside_it() {
        let (framed, entered) = plan(&[&[1, 2], &[0], &[]], &[1]);
        assert_eq!(
            (framed.as_slice(), entered.as_slice()),
            (&[0, 1, 2][..], &[0][..])
        );
    }
}
