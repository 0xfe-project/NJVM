use core::cell::OnceCell;

use crate::collections;
use crate::machine::machine_ir::{
    MachineBlock, MachineBlockId, MachineEdge, MachineInst, MachineReg, MachineTerminator,
    MachineValue,
};

use super::peephole::helpers::{
    inst_defines, inst_uses_value, terminator_non_edge_uses_reg, visit_source_values,
    visit_terminator_non_edge_source_regs,
};
use super::peephole::visit_edges;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RegSet(u128);

impl RegSet {
    fn bit(reg: MachineReg) -> Option<u128> {
        1u128.checked_shl(u32::from(reg.0))
    }

    fn insert(&mut self, reg: MachineReg) {
        self.0 |= Self::bit(reg).unwrap_or(0);
    }

    fn may_contain(self, reg: MachineReg) -> bool {
        Self::bit(reg).is_none_or(|bit| self.0 & bit != 0)
    }

    fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

#[derive(Debug)]
pub(crate) struct RegisterLiveness<'a> {
    blocks: &'a [MachineBlock],
    expected_by_block: OnceCell<collections::Vec<RegSet>>,
}

impl<'a> RegisterLiveness<'a> {
    pub(crate) fn new(blocks: &'a [MachineBlock]) -> Self {
        Self {
            blocks,
            expected_by_block: OnceCell::new(),
        }
    }

    pub(crate) fn live_after(&self, block: MachineBlockId, index: usize, reg: MachineReg) -> bool {
        let Some(block) = self.blocks.get(block.as_usize()) else {
            return true;
        };
        for inst in block.ops.get(index + 1..).unwrap_or(&[]) {
            if inst_uses_value(&inst.kind, reg) {
                return true;
            }
            if inst_defines(&inst.kind, reg) {
                return false;
            }
        }
        terminator_non_edge_uses_reg(&block.terminator, reg)
            || self.live_on_any_edge(&block.terminator, reg)
    }

    pub(crate) fn live_on_any_edge(&self, terminator: &MachineTerminator, reg: MachineReg) -> bool {
        let mut live = false;
        visit_edges(terminator, |edge| live |= self.live_on_edge(edge, reg));
        live
    }

    fn live_on_edge(&self, edge: &MachineEdge, reg: MachineReg) -> bool {
        edge_arguments(edge).may_contain(reg)
            || self
                .expected_by_block
                .get_or_init(|| registers_expected_by_blocks(self.blocks))
                .get(edge.target.as_usize())
                .is_none_or(|expected| expected.may_contain(reg))
    }
}

fn edge_arguments(edge: &MachineEdge) -> RegSet {
    let mut regs = RegSet::default();
    for arg in &edge.args {
        if let MachineValue::Reg(reg) | MachineValue::ReservedReg(reg) = *arg {
            regs.insert(reg);
        }
    }
    regs
}

struct BlockAccess {
    read_first: RegSet,
    written: RegSet,
    params: RegSet,
}

impl BlockAccess {
    fn of(block: &MachineBlock) -> Self {
        let mut access = Self {
            read_first: RegSet::default(),
            written: RegSet::default(),
            params: RegSet::default(),
        };
        for param in &block.params {
            access.params.insert(param.reg);
        }
        for inst in &block.ops {
            access.observe(inst);
        }
        let mut read_at_end = RegSet::default();
        visit_terminator_non_edge_source_regs(&block.terminator, |reg| read_at_end.insert(reg));
        visit_edges(&block.terminator, |edge| {
            read_at_end = read_at_end.union(edge_arguments(edge));
        });
        access.read_first = access.read_first.union(read_at_end.without(access.written));
        access
    }

    fn observe(&mut self, inst: &MachineInst) {
        let mut read = RegSet::default();
        visit_source_values(&inst.kind, |value| {
            if let MachineValue::Reg(reg) | MachineValue::ReservedReg(reg) = *value {
                read.insert(reg);
            }
        });
        self.read_first = self.read_first.union(read.without(self.written));
        inst.kind
            .for_each_defined_reg(|reg| self.written.insert(reg));
    }
}

fn registers_expected_by_blocks(blocks: &[MachineBlock]) -> collections::Vec<RegSet> {
    let accesses: collections::Vec<BlockAccess> = blocks.iter().map(BlockAccess::of).collect();
    let mut expected = collections::vec![RegSet::default(); blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (index, block) in blocks.iter().enumerate().rev() {
            let access = &accesses[index];
            let mut live_out = RegSet::default();
            visit_edges(&block.terminator, |edge| {
                live_out = live_out.union(expected[edge.target.as_usize()]);
            });
            let live_in = access
                .read_first
                .union(live_out.without(access.written))
                .without(access.params);
            if live_in != expected[index] {
                expected[index] = live_in;
                changed = true;
            }
        }
    }
    expected
}
