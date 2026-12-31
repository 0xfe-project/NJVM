use crate::arch::common::text_emitter::TextEmitter;
use crate::collections::Vec;

use super::enc;
use super::inst::materialize_u64_into;
use super::reg::{Arm64FpReg, Arm64Reg};

pub(super) const ADDRESS_SCRATCH: Arm64Reg = Arm64Reg::from_raw(16);
pub(super) const DATA_SCRATCH: Arm64Reg = Arm64Reg::from_raw(17);

const FP_CYCLE_SCRATCH_CANDIDATES: core::ops::Range<u8> = 0..32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Widening {
    FullWord,
    ZeroFrom8,
    ZeroFrom16,
    ZeroFrom32,
}

impl Widening {
    pub(super) fn zero_from_bytes(bytes: u32) -> Self {
        match bytes {
            1 => Self::ZeroFrom8,
            2 => Self::ZeroFrom16,
            4 => Self::ZeroFrom32,
            _ => Self::FullWord,
        }
    }

    fn inst(self, dst: Arm64Reg, src: Arm64Reg) -> u32 {
        match self {
            Self::FullWord => enc::mov_reg_64(dst, src),
            Self::ZeroFrom8 => enc::uxtb_32(dst, src),
            Self::ZeroFrom16 => enc::uxth_32(dst, src),
            Self::ZeroFrom32 => enc::mov_reg_32(dst, src),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GpSource {
    Register(Arm64Reg, Widening),
    Memory {
        base: Arm64Reg,
        offset: u32,
        bytes: u32,
    },
    Address {
        base: Arm64Reg,
        offset: u32,
    },
    Immediate(u64),
}

impl GpSource {
    fn register_mut(&mut self) -> Option<&mut Arm64Reg> {
        match self {
            Self::Register(reg, _) => Some(reg),
            Self::Memory { base, .. } | Self::Address { base, .. } => Some(base),
            Self::Immediate(_) => None,
        }
    }

    fn reads(mut self, reg: Arm64Reg) -> bool {
        self.register_mut().is_some_and(|read| *read == reg)
    }

    pub(super) fn emit(self, text: &mut TextEmitter, dst: Arm64Reg) {
        match self {
            Self::Register(src, Widening::FullWord) if src == dst => {}
            Self::Register(src, widening) => {
                text.emit_u32(widening.inst(dst, src));
            }
            Self::Memory {
                base,
                offset,
                bytes,
            } => emit_mem_gp(text, true, dst, base, offset, bytes),
            Self::Address { base, offset } => emit_add_sub_imm64(text, dst, base, offset, false),
            Self::Immediate(value) => materialize_u64_into(text, dst, value),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FpSource {
    Register(Arm64FpReg),
    Memory { base: Arm64Reg, offset: u32 },
}

#[derive(Clone, Copy, Debug)]
struct FpMove {
    dst: Arm64FpReg,
    src: FpSource,
    bytes: u32,
}

#[derive(Debug, Default)]
pub(super) struct ParallelMoves {
    gp: Vec<(Arm64Reg, GpSource)>,
    fp: Vec<FpMove>,
}

impl ParallelMoves {
    pub(super) fn gp(&mut self, dst: Arm64Reg, src: GpSource) {
        self.gp.push((dst, src));
    }

    pub(super) fn fp(&mut self, dst: Arm64FpReg, src: FpSource, bytes: u32) {
        self.fp.push(FpMove { dst, src, bytes });
    }

    pub(super) fn writes_gp(&self, reg: Arm64Reg) -> bool {
        self.gp.iter().any(|(dst, _)| *dst == reg)
    }

    pub(super) fn emit(self, text: &mut TextEmitter) {
        emit_fp_moves(text, self.fp);
        emit_gp_moves(text, self.gp);
    }
}

fn emit_fp_moves(text: &mut TextEmitter, mut pending: Vec<FpMove>) {
    let mut written = 0u32;
    while !pending.is_empty() {
        let ready = pending.iter().enumerate().position(|(i, m)| {
            !pending
                .iter()
                .enumerate()
                .any(|(j, other)| i != j && other.src == FpSource::Register(m.dst))
        });
        if let Some(index) = ready {
            let FpMove { dst, src, bytes } = pending.swap_remove(index);
            match src {
                FpSource::Register(src) if src == dst => {}
                FpSource::Register(src) => {
                    text.emit_u32(fp_copy(dst, src, bytes));
                }
                FpSource::Memory { base, offset } => {
                    emit_mem_fp(text, true, dst, base, offset, bytes)
                }
            }
            written |= 1 << dst.index();
            continue;
        }
        let busy = pending.iter().fold(written, |busy, m| {
            let src = match m.src {
                FpSource::Register(src) => 1 << src.index(),
                FpSource::Memory { .. } => 0,
            };
            busy | src | 1 << m.dst.index()
        });
        let scratch = FP_CYCLE_SCRATCH_CANDIDATES
            .rev()
            .filter(|index| !(8..16).contains(index))
            .find(|index| busy & (1 << index) == 0)
            .map(Arm64FpReg::from_raw)
            .expect("at most eight argument registers take part in a cycle");
        let blocked = pending[0].dst;
        text.emit_u32(enc::orr_16b(scratch, blocked, blocked));
        for m in &mut pending {
            if m.src == FpSource::Register(blocked) {
                m.src = FpSource::Register(scratch);
            }
        }
    }
}

fn fp_copy(dst: Arm64FpReg, src: Arm64FpReg, bytes: u32) -> u32 {
    if bytes > 8 {
        enc::orr_16b(dst, src, src)
    } else {
        enc::fmov_d(dst, src)
    }
}

fn emit_gp_moves(text: &mut TextEmitter, mut pending: Vec<(Arm64Reg, GpSource)>) {
    while !pending.is_empty() {
        let ready = pending.iter().enumerate().position(|(i, (dst, _))| {
            !pending
                .iter()
                .enumerate()
                .any(|(j, (_, src))| i != j && src.reads(*dst))
        });
        if let Some(index) = ready {
            let (dst, src) = pending.remove(index);
            src.emit(text, dst);
            continue;
        }
        let blocked = pending[0].0;
        text.emit_u32(enc::mov_reg_64(DATA_SCRATCH, blocked));
        for (_, src) in &mut pending {
            if let Some(read) = src.register_mut().filter(|read| **read == blocked) {
                *read = DATA_SCRATCH;
            }
        }
    }
}

pub(super) fn emit_add_sub_imm64(
    text: &mut TextEmitter,
    dst: Arm64Reg,
    src: Arm64Reg,
    amount: u32,
    sub: bool,
) {
    let (low, high) = (amount & 0xFFF, amount >> 12);
    let mut from = src;
    if high > 0xFFF {
        materialize_u64_into(text, ADDRESS_SCRATCH, u64::from(amount));
        text.emit_u32(enc::add_sub_reg_64_uxtx(sub, dst, src, ADDRESS_SCRATCH));
        return;
    }
    if high != 0 {
        text.emit_u32(enc::add_sub_imm_lsl12_inst(true, sub, dst, from, high));
        from = dst;
    }
    if low != 0 || (high == 0 && dst != src) {
        text.emit_u32(if sub {
            enc::sub_imm_64(dst, from, low)
        } else {
            enc::add_imm_64(dst, from, low)
        });
    }
}

fn encodable_offset(
    text: &mut TextEmitter,
    base: Arm64Reg,
    offset: u32,
    bytes: u32,
) -> (Arm64Reg, u32) {
    if offset.is_multiple_of(bytes) && offset / bytes < 0x1000 {
        return (base, offset / bytes);
    }
    emit_add_sub_imm64(text, ADDRESS_SCRATCH, base, offset, false);
    (ADDRESS_SCRATCH, 0)
}

pub(super) fn emit_mem_gp(
    text: &mut TextEmitter,
    load: bool,
    reg: Arm64Reg,
    base: Arm64Reg,
    offset: u32,
    bytes: u32,
) {
    debug_assert!(matches!(bytes, 1 | 2 | 4 | 8));
    let (base, scaled) = encodable_offset(text, base, offset, bytes);
    text.emit_u32(match (load, bytes) {
        (true, 1) => enc::ldrb_imm(reg, base, scaled),
        (true, 2) => enc::ldrh_imm(reg, base, scaled),
        (true, 4) => enc::ldr_32(reg, base, scaled),
        (true, _) => enc::ldr_64(reg, base, scaled),
        (false, 1) => enc::strb_imm(reg, base, scaled),
        (false, 2) => enc::strh_imm(reg, base, scaled),
        (false, 4) => enc::str_32(reg, base, scaled),
        (false, _) => enc::str_64(reg, base, scaled),
    });
}

pub(super) fn emit_mem_fp(
    text: &mut TextEmitter,
    load: bool,
    reg: Arm64FpReg,
    base: Arm64Reg,
    offset: u32,
    bytes: u32,
) {
    debug_assert!(matches!(bytes, 4 | 8 | 16));
    let (base, scaled) = encodable_offset(text, base, offset, bytes);
    text.emit_u32(match (load, bytes) {
        (true, 4) => enc::ldr_s(reg, base, scaled),
        (true, 8) => enc::ldr_d(reg, base, scaled),
        (true, _) => enc::ldr_q(reg, base, scaled),
        (false, 4) => enc::str_s(reg, base, scaled),
        (false, 8) => enc::str_d(reg, base, scaled),
        (false, _) => enc::str_q(reg, base, scaled),
    });
}

pub(super) fn emit_mem_copy(
    text: &mut TextEmitter,
    src_base: Arm64Reg,
    src_offset: u32,
    dst_base: Arm64Reg,
    dst_offset: u32,
    bytes: u32,
) {
    let mut done = 0;
    for width in [8, 4, 2, 1] {
        while bytes - done >= width {
            emit_mem_gp(text, true, DATA_SCRATCH, src_base, src_offset + done, width);
            emit_mem_gp(
                text,
                false,
                DATA_SCRATCH,
                dst_base,
                dst_offset + done,
                width,
            );
            done += width;
        }
    }
}
