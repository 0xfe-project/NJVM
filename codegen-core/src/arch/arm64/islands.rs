use crate::error::WasmError;
use alloc::collections::BTreeMap;

use super::backend::{Arm64Backend, BranchFixup, BranchFixupKind};
use super::{enc, reg::Arm64Reg};

const CONDITIONAL_BRANCH_REACH: usize = (1 << 20) - 4;
const INSTRUCTION_BYTES: usize = 4;
const BIT_BRANCH_REACH: usize = (1 << 15) - 4;
const ONE_INSTRUCTION_AT_MOST: usize = 1 << 13;
const ISLAND_SPACING: usize = 1 << 18;

impl BranchFixupKind {
    fn is_conditional(self) -> bool {
        !matches!(self, Self::B | Self::Bl)
    }

    pub(super) fn encode(self, words: i32) -> u32 {
        match self {
            Self::B => enc::b(words),
            Self::Bl => enc::bl(words),
            Self::BCond(cond) => enc::b_cond(cond, words),
            Self::Cbz(reg) => enc::cbz_64(reg, words),
            Self::Cbnz(reg) => enc::cbnz_64(reg, words),
            Self::Tbz(reg, bit) => enc::tbz(reg, bit, words),
            Self::Tbnz(reg, bit) => enc::tbnz(reg, bit, words),
        }
    }

    fn tests_a_bit(self) -> bool {
        matches!(self, Self::Tbz(..) | Self::Tbnz(..))
    }

    fn reach(self) -> usize {
        if self.tests_a_bit() {
            BIT_BRANCH_REACH
        } else {
            CONDITIONAL_BRANCH_REACH
        }
    }

    pub(super) fn inverted(self) -> Self {
        match self {
            Self::BCond(cond) => Self::BCond(cond.invert()),
            Self::Cbz(reg) => Self::Cbnz(reg),
            Self::Cbnz(reg) => Self::Cbz(reg),
            Self::Tbz(reg, bit) => Self::Tbnz(reg, bit),
            Self::Tbnz(reg, bit) => Self::Tbz(reg, bit),
            Self::B | Self::Bl => self,
        }
    }
}

impl Arm64Backend<'_> {
    pub(super) fn lower_b(&mut self, label: usize) {
        self.emit_branch(BranchFixupKind::B, label);
    }

    pub(super) fn lower_bl(&mut self, label: usize) {
        self.emit_branch(BranchFixupKind::Bl, label);
    }

    pub(super) fn lower_b_cond(&mut self, cond: enc::Cond, label: usize) {
        self.emit_conditional_branch(BranchFixupKind::BCond(cond), label);
    }

    pub(super) fn lower_cbnz(&mut self, reg: Arm64Reg, label: usize) {
        self.emit_conditional_branch(BranchFixupKind::Cbnz(reg), label);
    }

    pub(super) fn lower_cbz(&mut self, reg: Arm64Reg, label: usize) {
        self.emit_conditional_branch(BranchFixupKind::Cbz(reg), label);
    }

    pub(super) fn emit_conditional_branch(&mut self, kind: BranchFixupKind, label: usize) {
        let too_far_back = self.core.labels[label]
            .is_some_and(|target| self.core.text.len() - target > kind.reach());
        if too_far_back {
            self.core.text.emit_u32(kind.inverted().encode(2));
            self.emit_branch(BranchFixupKind::B, label);
        } else {
            self.emit_branch(kind, label);
        }
    }

    fn emit_branch(&mut self, kind: BranchFixupKind, label: usize) {
        let inst_offset = self.core.text.emit_u32(kind.encode(0));
        if kind.tests_a_bit() && self.core.labels[label].is_none() {
            self.pending_bit_branches.push(self.fixups.len());
        }
        self.fixups.push(BranchFixup {
            inst_offset,
            label,
            kind,
        });
    }

    pub(super) fn place_island_when_due(&mut self) -> Result<(), WasmError> {
        if self.core.text.len() - self.last_island_at < ISLAND_SPACING {
            self.keep_bit_branches_in_reach_over(ONE_INSTRUCTION_AT_MOST);
            return Ok(());
        }
        let past_the_island = self.core.new_label();
        self.lower_b(past_the_island);
        let reaching_further = core::mem::take(&mut self.fixups_since_island);
        self.pending_bit_branches.clear();
        self.place_stepping_stones(reaching_further..self.fixups.len());
        self.fp_literals.flush(&mut self.core.text)?;
        self.core.bind_label(past_the_island);
        self.fixups_since_island = self.fixups.len();
        self.last_island_at = self.core.text.len();
        Ok(())
    }

    pub(super) fn keep_bit_branches_in_reach_over(&mut self, bytes: usize) {
        if self.bit_branches_reach_over(bytes) {
            return;
        }
        let (fixups, labels) = (&self.fixups, &self.core.labels);
        self.pending_bit_branches
            .retain(|&at| labels[fixups[at].label].is_none());
        if self.bit_branches_reach_over(bytes) {
            return;
        }
        let past_the_island = self.core.new_label();
        self.lower_b(past_the_island);
        let pending = core::mem::take(&mut self.pending_bit_branches);
        self.place_stepping_stones(pending);
        self.core.bind_label(past_the_island);
    }

    fn bit_branches_reach_over(&self, bytes: usize) -> bool {
        self.pending_bit_branches.first().is_none_or(|&oldest| {
            let island = (self.pending_bit_branches.len() + 1) * INSTRUCTION_BYTES;
            self.core.text.len() + bytes + island - self.fixups[oldest].inst_offset
                <= BIT_BRANCH_REACH
        })
    }

    fn place_stepping_stones(&mut self, fixups: impl IntoIterator<Item = usize>) {
        let mut stepping_stones = BTreeMap::new();
        for at in fixups {
            let BranchFixup { label, kind, .. } = self.fixups[at];
            if !kind.is_conditional() || self.core.labels[label].is_some() {
                continue;
            }
            let stone = match stepping_stones.get(&label) {
                Some(&stone) => stone,
                None => {
                    let stone = self.core.new_label();
                    self.core.bind_label(stone);
                    self.lower_b(label);
                    stepping_stones.insert(label, stone);
                    stone
                }
            };
            self.fixups[at].label = stone;
        }
    }
}
