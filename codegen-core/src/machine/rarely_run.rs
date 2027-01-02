use crate::collections::{self, Vec};
use crate::machine::machine_ir::{
    MachineBlock, MachineBlockId, MachineInst, MachineInstKind, MachineTerminator,
    NativeCallCTarget,
};

use super::peephole::visit_edges;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RarelyCalled {
    defined: Vec<bool>,
    external: Vec<bool>,
}

impl RarelyCalled {
    pub fn in_module(module: &njvm_ir::Module) -> Self {
        let listed = |count: usize, cold: &[u32]| {
            let mut listed = collections::vec![false; count];
            for &at in cold {
                if let Some(listed) = listed.get_mut(at as usize) {
                    *listed = true;
                }
            }
            listed
        };
        Self {
            defined: listed(module.functions.len(), &module.cold_functions),
            external: listed(module.extern_funcs.len(), &module.cold_extern_funcs),
        }
    }

    fn includes(&self, target: &NativeCallCTarget) -> bool {
        let listed = match target {
            NativeCallCTarget::LocalFunc(func) => self.defined.get(func.0 as usize),
            NativeCallCTarget::ExternFunc(func) => self.external.get(*func as usize),
            NativeCallCTarget::Indirect(_) => None,
        };
        listed.copied().unwrap_or(false)
    }

    fn is_called_by(&self, inst: &MachineInst) -> bool {
        matches!(&inst.kind, MachineInstKind::NativeCallC { target, .. } if self.includes(target))
    }
}

pub(super) fn rarely_run_blocks(
    blocks: &[MachineBlock],
    entry: MachineBlockId,
    rarely_called: Option<&RarelyCalled>,
) -> Vec<bool> {
    let mut rare: Vec<bool> = blocks
        .iter()
        .map(|block| {
            ends_in_trap(block)
                || rarely_called
                    .is_some_and(|cold| block.ops.iter().any(|op| cold.is_called_by(op)))
        })
        .collect();
    if !rare.contains(&true) {
        return rare;
    }
    let mut predecessors: Vec<Vec<usize>> = collections::vec![Vec::new(); blocks.len()];
    for (from, block) in blocks.iter().enumerate() {
        visit_edges(&block.terminator, |edge| {
            predecessors[edge.target.as_usize()].push(from);
        });
    }
    let mut waiting: Vec<usize> = (0..blocks.len()).filter(|&at| rare[at]).collect();
    while let Some(at) = waiting.pop() {
        for &from in &predecessors[at] {
            let mut only_leads_to_rare = true;
            visit_edges(&blocks[from].terminator, |edge| {
                only_leads_to_rare &= rare[edge.target.as_usize()];
            });
            if only_leads_to_rare && !core::mem::replace(&mut rare[from], true) {
                waiting.push(from);
            }
        }
    }
    let entry = entry.as_usize();
    if rare[entry] {
        return collections::vec![false; blocks.len()];
    }
    let mut commonly_reached = collections::vec![false; blocks.len()];
    commonly_reached[entry] = true;
    let mut waiting = Vec::from_iter([entry]);
    while let Some(at) = waiting.pop() {
        visit_edges(&blocks[at].terminator, |edge| {
            let target = edge.target.as_usize();
            if !rare[target] && !core::mem::replace(&mut commonly_reached[target], true) {
                waiting.push(target);
            }
        });
    }
    commonly_reached.iter().map(|reached| !reached).collect()
}

fn ends_in_trap(block: &MachineBlock) -> bool {
    let is_tail_call =
        |kind: &MachineInstKind| matches!(kind, MachineInstKind::NativeCallC { is_tail: true, .. });
    matches!(block.terminator, MachineTerminator::Trap { .. })
        && !block.ops.last().is_some_and(|op| is_tail_call(&op.kind))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::machine_ir::{
        MachineBranchCond, MachineEdge, MachineReg, MachineTrapKind, MachineValue,
        NATIVE_CALL_WITHOUT_C_SIGNATURE,
    };

    const COLD: u32 = 1;
    const COMMON: u32 = 0;

    fn edge(target: u32) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args: Vec::new(),
        }
    }

    fn to(successors: &[u32]) -> MachineTerminator {
        match *successors {
            [] => MachineTerminator::Return,
            [only] => MachineTerminator::Jump(edge(only)),
            [yes, no, ..] => MachineTerminator::Branch {
                cond: MachineBranchCond::Value(MachineValue::Reg(MachineReg(9))),
                then_edge: edge(yes),
                else_edge: edge(no),
            },
        }
    }

    fn call(target: NativeCallCTarget) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::NativeCallC {
                target,
                abi: crate::native::Plan {
                    args: Vec::new(),
                    result: Vec::new(),
                    frame: 0,
                    align: crate::native::STACK_ALIGN,
                    xmm: None,
                },
                sig_idx: NATIVE_CALL_WITHOUT_C_SIGNATURE,
                fixed_args: None,
                args: Vec::new(),
                sret_dst: None,
                result: None,
                is_tail: false,
            },
        }
    }

    fn rare(blocks: &[(&[u32], Option<NativeCallCTarget>)], traps: &[usize]) -> Vec<usize> {
        let blocks: Vec<MachineBlock> = blocks
            .iter()
            .enumerate()
            .map(|(at, (successors, called))| MachineBlock {
                id: MachineBlockId(at as u32),
                params: Vec::new(),
                ops: called.iter().cloned().map(call).collect(),
                terminator: if traps.contains(&at) {
                    MachineTerminator::Trap {
                        kind: MachineTrapKind::Unreachable,
                    }
                } else {
                    to(successors)
                },
            })
            .collect();
        let cold = RarelyCalled {
            defined: Vec::from_iter([false, true]),
            external: Vec::from_iter([false, true]),
        };
        let rare = rarely_run_blocks(&blocks, MachineBlockId(0), Some(&cold));
        (0..blocks.len()).filter(|&at| rare[at]).collect()
    }

    fn external(function: u32) -> Option<NativeCallCTarget> {
        Some(NativeCallCTarget::ExternFunc(function))
    }

    #[test]
    fn a_block_that_calls_a_cold_function_is_rare_and_the_block_it_rejoins_is_not() {
        let blocks: [(&[u32], _); 3] = [(&[1, 2], None), (&[2], external(COLD)), (&[], None)];
        assert_eq!(rare(&blocks, &[]), [1]);
        let local = Some(NativeCallCTarget::LocalFunc(
            crate::machine::machine_ir::MachineFuncId(COLD),
        ));
        let blocks: [(&[u32], _); 3] = [(&[1, 2], None), (&[2], local), (&[], None)];
        assert_eq!(rare(&blocks, &[]), [1]);
    }

    #[test]
    fn a_block_that_calls_an_unmarked_function_is_not_rare() {
        let blocks: [(&[u32], _); 3] = [(&[1, 2], None), (&[2], external(COMMON)), (&[], None)];
        assert!(rare(&blocks, &[]).is_empty());
        let pointer = Some(NativeCallCTarget::Indirect(MachineValue::Reg(MachineReg(
            9,
        ))));
        let blocks: [(&[u32], _); 3] = [(&[1, 2], None), (&[2], pointer), (&[], None)];
        assert!(rare(&blocks, &[]).is_empty());
    }

    #[test]
    fn rarity_spreads_to_blocks_that_only_lead_to_it_or_only_follow_it() {
        let blocks: [(&[u32], _); 7] = [
            (&[1, 5], None),
            (&[2, 6], None),
            (&[3], external(COLD)),
            (&[4], None),
            (&[5], None),
            (&[], None),
            (&[], None),
        ];
        assert_eq!(rare(&blocks, &[6]), [1, 2, 3, 4, 6]);
    }

    #[test]
    fn a_loop_entered_only_from_a_rare_block_is_rare() {
        let blocks: [(&[u32], _); 4] = [
            (&[1, 3], None),
            (&[2], external(COLD)),
            (&[2, 3], None),
            (&[], None),
        ];
        assert_eq!(rare(&blocks, &[]), [1, 2]);
    }

    #[test]
    fn nothing_is_rare_in_a_function_that_always_reaches_a_cold_call() {
        let blocks: [(&[u32], _); 4] = [
            (&[1, 2], None),
            (&[3], external(COLD)),
            (&[3], external(COLD)),
            (&[], None),
        ];
        assert!(rare(&blocks, &[]).is_empty());
    }
}
