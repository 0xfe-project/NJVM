use alloc::collections::BTreeMap;
use crate::error::WasmError;

use super::backend::{Arm64Backend, BranchFixup, BranchFixupKind};
use super::{enc, reg::Arm64Reg};

const CONDITIONAL_BRANCH_REACH: usize = (1 << 20) - 4;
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
        }
    }

    fn inverted(self) -> Self {
        match self {
            Self::BCond(cond) => Self::BCond(cond.invert()),
            Self::Cbz(reg) => Self::Cbnz(reg),
            Self::Cbnz(reg) => Self::Cbz(reg),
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

    fn emit_conditional_branch(&mut self, kind: BranchFixupKind, label: usize) {
        let too_far_back = self.core.labels[label]
            .is_some_and(|target| self.core.text.len() - target > CONDITIONAL_BRANCH_REACH);
        if too_far_back {
            self.core.text.emit_u32(kind.inverted().encode(2));
            self.emit_branch(BranchFixupKind::B, label);
        } else {
            self.emit_branch(kind, label);
        }
    }

    fn emit_branch(&mut self, kind: BranchFixupKind, label: usize) {
        let inst_offset = self.core.text.emit_u32(kind.encode(0));
        self.fixups.push(BranchFixup {
            inst_offset,
            label,
            kind,
        });
    }

    pub(super) fn place_island_when_due(&mut self) -> Result<(), WasmError> {
        if self.core.text.len() - self.last_island_at < ISLAND_SPACING {
            return Ok(());
        }
        let past_the_island = self.core.new_label();
        self.lower_b(past_the_island);
        let mut stepping_stones = BTreeMap::new();
        let reaching_further = core::mem::take(&mut self.fixups_since_island);
        for at in reaching_further..self.fixups.len() {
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
        self.fp_literals.flush(&mut self.core.text)?;
        self.core.bind_label(past_the_island);
        self.fixups_since_island = self.fixups.len();
        self.last_island_at = self.core.text.len();
        Ok(())
    }
}
