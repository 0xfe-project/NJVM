//! ARM64 codegen fusion patterns: immediate selection and zero-store pair
//! fusion.
//!
//! These are pure functions — they inspect MachineIR and return optional
//! instruction encodings. No compiler state is accessed.

use crate::machine::machine_ir::{
    MachineAddr, MachineBranchCond, MachineCompareKind, MachineConvertOp, MachineIndexExtend,
    MachineInst, MachineInstKind, MachineIntBinaryOp, MachineIntWidth, MachineLoadExtension,
    MachineMemWidth, MachineReg, MachineSign, MachineStorageType, MachineValue,
    MACHINE_MEM0_BASE_REG,
};

use njvm_ir::OverflowOp;

use super::{
    enc::{self, Cond},
    reg::Arm64Reg,
};

// ── Immediate instruction selection ──────────────────────────────────────────

/// Try to select a reg+imm immediate form for a binary op.
/// Takes already-mapped physical registers — the caller handles MachineValue
/// matching and register mapping.
pub(super) fn int_binary_imm_inst(
    width: MachineIntWidth,
    op: MachineIntBinaryOp,
    dst: Arm64Reg,
    lhs: Arm64Reg,
    rhs: u64,
) -> Option<u32> {
    match (width, op) {
        (MachineIntWidth::I32, MachineIntBinaryOp::Add) => add_sub_imm_inst_32(true, dst, lhs, rhs),
        (MachineIntWidth::I64, MachineIntBinaryOp::Add) => add_sub_imm_inst_64(true, dst, lhs, rhs),
        (MachineIntWidth::I32, MachineIntBinaryOp::Sub) => {
            add_sub_imm_inst_32(false, dst, lhs, rhs)
        }
        (MachineIntWidth::I64, MachineIntBinaryOp::Sub) => {
            add_sub_imm_inst_64(false, dst, lhs, rhs)
        }
        (MachineIntWidth::I32, MachineIntBinaryOp::Mul) => mul_imm_inst_32(dst, lhs, rhs as u32),
        (MachineIntWidth::I64, MachineIntBinaryOp::Mul) => mul_imm_inst_64(dst, lhs, rhs),
        (
            MachineIntWidth::I32,
            op @ (MachineIntBinaryOp::And | MachineIntBinaryOp::Or | MachineIntBinaryOp::Xor),
        ) => logical_imm_inst_32(op, dst, lhs, rhs as u32),
        (
            MachineIntWidth::I64,
            op @ (MachineIntBinaryOp::And | MachineIntBinaryOp::Or | MachineIntBinaryOp::Xor),
        ) => logical_imm_inst_64(op, dst, lhs, rhs),
        (MachineIntWidth::I32, MachineIntBinaryOp::Shl) => {
            Some(enc::lsl_imm_32(dst, lhs, (rhs as u32) & 31))
        }
        (MachineIntWidth::I64, MachineIntBinaryOp::Shl) => {
            Some(enc::lsl_imm_64(dst, lhs, (rhs as u32) & 63))
        }
        (MachineIntWidth::I32, MachineIntBinaryOp::ShrU) => {
            Some(enc::lsr_imm_32(dst, lhs, (rhs as u32) & 31))
        }
        (MachineIntWidth::I64, MachineIntBinaryOp::ShrU) => {
            Some(enc::lsr_imm_64(dst, lhs, (rhs as u32) & 63))
        }
        (MachineIntWidth::I32, MachineIntBinaryOp::ShrS) => {
            Some(enc::asr_imm_32(dst, lhs, (rhs as u32) & 31))
        }
        (MachineIntWidth::I64, MachineIntBinaryOp::ShrS) => {
            Some(enc::asr_imm_64(dst, lhs, (rhs as u32) & 63))
        }
        (MachineIntWidth::I32, MachineIntBinaryOp::Rotr) => {
            Some(enc::ror_imm_32(dst, lhs, (rhs as u32) & 31))
        }
        (MachineIntWidth::I64, MachineIntBinaryOp::Rotr) => {
            Some(enc::ror_imm_64(dst, lhs, (rhs as u32) & 63))
        }
        (MachineIntWidth::I32, MachineIntBinaryOp::Rotl) => {
            let shift = 32_u32.wrapping_sub(rhs as u32) & 31;
            Some(enc::ror_imm_32(dst, lhs, shift))
        }
        (MachineIntWidth::I64, MachineIntBinaryOp::Rotl) => {
            let shift = 64_u32.wrapping_sub(rhs as u32) & 63;
            Some(enc::ror_imm_64(dst, lhs, shift))
        }
        _ => None,
    }
}

fn add_sub_imm_inst_32(is_add: bool, dst: Arm64Reg, lhs: Arm64Reg, imm: u64) -> Option<u32> {
    match add_sub_imm_split(MachineIntWidth::I32, is_add, imm)? {
        (sub, hi, 0) if hi != 0 => Some(enc::add_sub_imm_lsl12_inst(false, sub, dst, lhs, hi)),
        (sub, 0, lo) => Some(if sub {
            enc::sub_imm_32(dst, lhs, lo)
        } else {
            enc::add_imm_32(dst, lhs, lo)
        }),
        _ => None,
    }
}

fn add_sub_imm_inst_64(is_add: bool, dst: Arm64Reg, lhs: Arm64Reg, imm: u64) -> Option<u32> {
    match add_sub_imm_split(MachineIntWidth::I64, is_add, imm)? {
        (sub, hi, 0) if hi != 0 => Some(enc::add_sub_imm_lsl12_inst(true, sub, dst, lhs, hi)),
        (sub, 0, lo) => Some(if sub {
            enc::sub_imm_64(dst, lhs, lo)
        } else {
            enc::add_imm_64(dst, lhs, lo)
        }),
        _ => None,
    }
}

/// `lhs ± imm` as `(subtract, hi, lo)` with a 24-bit magnitude
/// `hi << 12 | lo`, taking the negated immediate when only that fits.
/// I32 operands wrap mod 2^32, so they are compared as `u32`.
fn add_sub_imm_split(width: MachineIntWidth, is_add: bool, imm: u64) -> Option<(bool, u32, u32)> {
    let (value, negated) = match width {
        MachineIntWidth::I32 => (
            u64::from(imm as u32),
            u64::from((imm as u32).wrapping_neg()),
        ),
        MachineIntWidth::I64 => (imm, imm.wrapping_neg()),
    };
    let (sub, magnitude) = if value < 1 << 24 {
        (!is_add, value)
    } else if negated < 1 << 24 {
        (is_add, negated)
    } else {
        return None;
    };
    Some((sub, (magnitude >> 12) as u32, (magnitude & 0xFFF) as u32))
}

/// `lhs ± imm` as two immediate instructions, `#hi, lsl #12` then `#lo`,
/// when the immediate's magnitude needs both halves of a 24-bit value.
/// Cheaper than materializing it: one instruction fewer than `mov`, `movk`
/// and a register add.
pub(super) fn add_sub_imm_pair(
    width: MachineIntWidth,
    op: MachineIntBinaryOp,
    dst: Arm64Reg,
    lhs: Arm64Reg,
    imm: u64,
) -> Option<[u32; 2]> {
    let is_add = match op {
        MachineIntBinaryOp::Add => true,
        MachineIntBinaryOp::Sub => false,
        _ => return None,
    };
    let (sub, hi, lo) = add_sub_imm_split(width, is_add, imm)?;
    if hi == 0 || lo == 0 {
        return None;
    }
    let w64 = width == MachineIntWidth::I64;
    let low = match (w64, sub) {
        (false, false) => enc::add_imm_32(dst, dst, lo),
        (false, true) => enc::sub_imm_32(dst, dst, lo),
        (true, false) => enc::add_imm_64(dst, dst, lo),
        (true, true) => enc::sub_imm_64(dst, dst, lo),
    };
    Some([enc::add_sub_imm_lsl12_inst(w64, sub, dst, lhs, hi), low])
}

fn mul_imm_inst_32(dst: Arm64Reg, lhs: Arm64Reg, imm: u32) -> Option<u32> {
    if imm == 0 {
        return Some(enc::movz_32(dst, 0, 0));
    }
    if imm == 1 {
        return Some(enc::mov_reg_32(dst, lhs));
    }
    if imm.is_power_of_two() {
        return Some(enc::lsl_imm_32(dst, lhs, imm.trailing_zeros()));
    }
    let all_but_one = imm - 1;
    all_but_one.is_power_of_two().then(|| {
        let amount = all_but_one.trailing_zeros();
        enc::add_reg_shifted_32(dst, lhs, lhs, enc::ShiftType::Lsl, amount)
    })
}

fn mul_imm_inst_64(dst: Arm64Reg, lhs: Arm64Reg, imm: u64) -> Option<u32> {
    if imm == 0 {
        return Some(enc::movz_64(dst, 0, 0));
    }
    if imm == 1 {
        return Some(enc::mov_reg_64(dst, lhs));
    }
    if imm.is_power_of_two() {
        return Some(enc::lsl_imm_64(dst, lhs, imm.trailing_zeros()));
    }
    let all_but_one = imm - 1;
    all_but_one.is_power_of_two().then(|| {
        let amount = all_but_one.trailing_zeros();
        enc::add_reg_shifted_64(dst, lhs, lhs, enc::ShiftType::Lsl, amount)
    })
}

fn logical_imm_inst_32(
    op: MachineIntBinaryOp,
    dst: Arm64Reg,
    lhs: Arm64Reg,
    imm: u32,
) -> Option<u32> {
    match op {
        MachineIntBinaryOp::And => {
            if imm == 0 {
                Some(enc::movz_32(dst, 0, 0))
            } else if imm == u32::MAX {
                Some(enc::mov_reg_32(dst, lhs))
            } else {
                enc::and_imm_32(dst, lhs, imm)
            }
        }
        MachineIntBinaryOp::Or => {
            if imm == 0 {
                Some(enc::mov_reg_32(dst, lhs))
            } else {
                enc::orr_imm_32(dst, lhs, imm)
            }
        }
        MachineIntBinaryOp::Xor => {
            if imm == 0 {
                Some(enc::mov_reg_32(dst, lhs))
            } else if imm == u32::MAX {
                Some(enc::mvn_32(dst, lhs))
            } else {
                enc::eor_imm_32(dst, lhs, imm)
            }
        }
        _ => None,
    }
}

fn logical_imm_inst_64(
    op: MachineIntBinaryOp,
    dst: Arm64Reg,
    lhs: Arm64Reg,
    imm: u64,
) -> Option<u32> {
    match op {
        MachineIntBinaryOp::And => {
            if imm == 0 {
                Some(enc::movz_64(dst, 0, 0))
            } else if imm == u64::MAX {
                Some(enc::mov_reg_64(dst, lhs))
            } else {
                enc::and_imm_64(dst, lhs, imm)
            }
        }
        MachineIntBinaryOp::Or => {
            if imm == 0 {
                Some(enc::mov_reg_64(dst, lhs))
            } else {
                enc::orr_imm_64(dst, lhs, imm)
            }
        }
        MachineIntBinaryOp::Xor => {
            if imm == 0 {
                Some(enc::mov_reg_64(dst, lhs))
            } else if imm == u64::MAX {
                Some(enc::mvn_64(dst, lhs))
            } else {
                enc::eor_imm_64(dst, lhs, imm)
            }
        }
        _ => None,
    }
}

// ── Compare immediate selection ──────────────────────────────────────────────

pub(super) fn cmp_imm_inst(width: MachineIntWidth, lhs: Arm64Reg, rhs: u64) -> Option<u32> {
    let w64 = width == MachineIntWidth::I64;
    match add_sub_imm_split(width, false, rhs)? {
        (sub, hi, 0) if hi != 0 => Some(enc::compare_imm_lsl12(w64, sub, lhs, hi)),
        (sub, 0, lo) => Some(enc::compare_imm(w64, sub, lhs, lo)),
        _ => None,
    }
}

pub(super) fn tested_bit(cond: &MachineBranchCond) -> Option<(MachineReg, u32, bool)> {
    match *cond {
        MachineBranchCond::TestBits {
            width,
            kind: kind @ (MachineCompareKind::Eq | MachineCompareKind::Ne),
            src: MachineValue::Reg(src),
            mask: MachineValue::Imm64(mask),
        } => {
            let mask = match width {
                MachineIntWidth::I32 => u64::from(mask as u32),
                MachineIntWidth::I64 => mask,
            };
            mask.is_power_of_two().then(|| {
                let taken_when_set = kind == MachineCompareKind::Ne;
                (src, mask.trailing_zeros(), taken_when_set)
            })
        }
        MachineBranchCond::IntCompare {
            width,
            kind: kind @ (MachineCompareKind::Lt | MachineCompareKind::Ge),
            sign: MachineSign::Signed,
            lhs: MachineValue::Reg(lhs),
            rhs: MachineValue::Imm64(0),
        } => {
            let sign_bit = match width {
                MachineIntWidth::I32 => 31,
                MachineIntWidth::I64 => 63,
            };
            Some((lhs, sign_bit, kind == MachineCompareKind::Lt))
        }
        _ => None,
    }
}

/// Whether a branch or trap condition is `reg != 0` or `reg == 0`.
pub(super) fn cond_tests_nonzero(cond: &MachineBranchCond, reg: MachineReg) -> bool {
    match *cond {
        MachineBranchCond::Value(MachineValue::Reg(r)) => r == reg,
        MachineBranchCond::IntCompare {
            kind: MachineCompareKind::Eq | MachineCompareKind::Ne,
            lhs,
            rhs,
            ..
        } => matches!(
            (lhs, rhs),
            (MachineValue::Reg(r), MachineValue::Imm64(0))
                | (MachineValue::Imm64(0), MachineValue::Reg(r)) if r == reg
        ),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NarrowedShift {
    pub(super) dst: MachineReg,
    pub(super) src: MachineReg,
    pub(super) lsb: u32,
    pub(super) shifted: MachineReg,
}

pub(super) fn narrowed_shift_fusion(a: &MachineInst, b: &MachineInst) -> Option<NarrowedShift> {
    match (&a.kind, &b.kind) {
        (
            &MachineInstKind::IntBinary {
                width: MachineIntWidth::I64,
                op: MachineIntBinaryOp::ShrU,
                dst: shifted,
                lhs: MachineValue::Reg(src),
                rhs: MachineValue::Imm64(lsb @ 0..=31),
            },
            &MachineInstKind::Convert {
                op: MachineConvertOp::I32WrapI64,
                dst,
                src: MachineValue::Reg(narrowed),
            },
        ) if narrowed == shifted => Some(NarrowedShift {
            dst,
            src,
            lsb: lsb as u32,
            shifted,
        }),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GpPair {
    pub is_load: bool,
    pub width: MachineMemWidth,
    pub base: MachineReg,
    pub offset: i32,
    pub first: MachineValue,
    pub second: MachineValue,
}

pub(super) fn gp_pair_fusion(a: &MachineInst, b: &MachineInst) -> Option<GpPair> {
    let (is_load, width, addr_a, value_a) = pairable_access(a)?;
    let (b_is_load, b_width, addr_b, value_b) = pairable_access(b)?;
    if (is_load, width, addr_a.base) != (b_is_load, b_width, addr_b.base) {
        return None;
    }
    let base = MachineValue::Reg(addr_a.base);
    if is_load && (value_a == value_b || value_a == base) {
        return None;
    }
    let bytes = width.bytes() as i32;
    let (offset, first, second) = if addr_b.offset == addr_a.offset.checked_add(bytes)? {
        (addr_a.offset, value_a, value_b)
    } else if addr_a.offset == addr_b.offset.checked_add(bytes)? {
        (addr_b.offset, value_b, value_a)
    } else {
        return None;
    };
    let is_encodable = offset % bytes == 0 && (-64..64).contains(&(offset / bytes));
    is_encodable.then_some(GpPair {
        is_load,
        width,
        base: addr_a.base,
        offset,
        first,
        second,
    })
}

fn pairable_access(
    inst: &MachineInst,
) -> Option<(bool, MachineMemWidth, MachineAddr, MachineValue)> {
    let (is_load, width, addr, value) = match inst.kind {
        MachineInstKind::Store {
            addr,
            width,
            src: src @ (MachineValue::Reg(_) | MachineValue::Imm64(0)),
            ..
        } => (false, width, addr, src),
        MachineInstKind::Load {
            dst,
            addr,
            width,
            extension: MachineLoadExtension::None,
            ..
        } => (true, width, addr, MachineValue::Reg(dst)),
        _ => return None,
    };
    matches!(width, MachineMemWidth::U32 | MachineMemWidth::U64)
        .then_some((is_load, width, addr, value))
}

// â”€â”€ LZ4-style 18-byte copy fusion â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

/// Exact six-op scalar copy emitted by LZ4's short-match wild-copy path.
///
/// The backend keeps the load/store order intact and only reuses the
/// destination address calculation for the non-zero-offset stores. Loads
/// continue to use the stable linear-memory base, which avoids the
/// scratch-base load shape that regressed on Apple Silicon in the removed
/// generic indexed-memory burst experiment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExactCopy18 {
    pub base: MachineReg,
    pub src_index: MachineReg,
    pub dst_index: MachineReg,
    pub value: MachineReg,
}

/// Match exactly:
///
/// `load64/store64 @ 0`, `load64/store64 @ 8`,
/// `load16_u/store16 @ 16`.
///
/// `MachineIndexExtend::None` is required: the whole-CFG index proof has
/// established that the AArch64 X-register values are already valid
/// zero-extended Wasm32 addresses. That lets the specialized lowering adjust
/// the source index with ordinary 64-bit adds without changing semantics.
pub(super) fn exact_copy18_fusion(ops: &[MachineInst]) -> Option<ExactCopy18> {
    let [load0, store0, load8, store8, load16, store16, ..] = ops else {
        return None;
    };

    let MachineInstKind::IndexedLoad {
        dst: value,
        base,
        index: src_index,
        index_extend: MachineIndexExtend::None,
        offset: 0,
        width: MachineMemWidth::U64,
        extension: MachineLoadExtension::None,
    } = load0.kind
    else {
        return None;
    };
    let MachineInstKind::IndexedStore {
        base: store_base,
        index: dst_index,
        index_extend: MachineIndexExtend::None,
        offset: 0,
        width: MachineMemWidth::U64,
        src: MachineValue::Reg(store_value),
    } = store0.kind
    else {
        return None;
    };

    if base != MACHINE_MEM0_BASE_REG
        || store_base != base
        || store_value != value
        || src_index == dst_index
        || value == base
        || value == src_index
        || value == dst_index
    {
        return None;
    }

    let matches_load = |inst: &MachineInst,
                        offset: i32,
                        width: MachineMemWidth,
                        extension: MachineLoadExtension| {
        matches!(
            inst.kind,
            MachineInstKind::IndexedLoad {
                dst,
                base: candidate_base,
                index,
                index_extend: MachineIndexExtend::None,
                offset: candidate_offset,
                width: candidate_width,
                extension: candidate_extension,
            } if dst == value
                && candidate_base == base
                && index == src_index
                && candidate_offset == offset
                && candidate_width == width
                && candidate_extension == extension
        )
    };
    let matches_store = |inst: &MachineInst, offset: i32, width: MachineMemWidth| {
        matches!(
            inst.kind,
            MachineInstKind::IndexedStore {
                base: candidate_base,
                index,
                index_extend: MachineIndexExtend::None,
                offset: candidate_offset,
                width: candidate_width,
                src: MachineValue::Reg(src),
            } if candidate_base == base
                && index == dst_index
                && candidate_offset == offset
                && candidate_width == width
                && src == value
        )
    };

    if !matches_load(load8, 8, MachineMemWidth::U64, MachineLoadExtension::None)
        || !matches_store(store8, 8, MachineMemWidth::U64)
        || !matches_load(
            load16,
            16,
            MachineMemWidth::U16,
            MachineLoadExtension::ZeroExtend,
        )
        || !matches_store(store16, 16, MachineMemWidth::U16)
    {
        return None;
    }

    Some(ExactCopy18 {
        base,
        src_index,
        dst_index,
        value,
    })
}

// ── Bitwise NOT + AND fusion ─────────────────────────────────────────────

/// `(~not_rhs) & lhs`, represented by an XOR-all-ones followed by AND.
/// ARM64 lowers this to one flag-setting BICS instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BitClear {
    pub width: MachineIntWidth,
    pub dst: MachineReg,
    pub lhs: MachineReg,
    pub not_rhs: MachineReg,
    pub not_result: MachineReg,
}

pub(super) fn bit_clear_fusion(invert: &MachineInst, and: &MachineInst) -> Option<BitClear> {
    let MachineInstKind::IntBinary {
        width,
        op: MachineIntBinaryOp::Xor,
        dst: not_result,
        lhs: invert_lhs,
        rhs: invert_rhs,
    } = invert.kind
    else {
        return None;
    };
    let all_ones = match width {
        MachineIntWidth::I32 => u64::from(u32::MAX),
        MachineIntWidth::I64 => u64::MAX,
    };
    let not_rhs = match (invert_lhs, invert_rhs) {
        (MachineValue::Reg(src), MachineValue::Imm64(imm))
        | (MachineValue::Imm64(imm), MachineValue::Reg(src))
            if imm == all_ones || (width == MachineIntWidth::I32 && imm as u32 == u32::MAX) =>
        {
            src
        }
        _ => return None,
    };

    let MachineInstKind::IntBinary {
        width: and_width,
        op: MachineIntBinaryOp::And,
        dst,
        lhs: and_lhs,
        rhs: and_rhs,
    } = and.kind
    else {
        return None;
    };
    if and_width != width {
        return None;
    }
    let lhs = match (and_lhs, and_rhs) {
        (MachineValue::Reg(lhs), MachineValue::Reg(rhs)) if rhs == not_result => lhs,
        (MachineValue::Reg(lhs), MachineValue::Reg(rhs)) if lhs == not_result => rhs,
        _ => return None,
    };
    // If both AND operands are the temporary, eliminating its producer would
    // also eliminate the non-inverted input required by BICS.
    if lhs == not_result {
        return None;
    }
    Some(BitClear {
        width,
        dst,
        lhs,
        not_rhs,
        not_result,
    })
}

// ── Compare + select fusion ────────────────────────────────────────────────

/// Integer comparison whose materialized boolean is consumed by the next
/// select. If the boolean is dead afterward, ARM64 can emit `cmp + csel`
/// directly and omit the otherwise redundant CSET.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IntCompareSelect {
    pub width: MachineIntWidth,
    pub kind: MachineCompareKind,
    pub sign: MachineSign,
    pub bool_reg: MachineReg,
    pub lhs: MachineValue,
    pub rhs: MachineValue,
    pub select_result: MachineReg,
}

pub(super) fn int_compare_select_fusion(
    compare: &MachineInst,
    select: &MachineInst,
) -> Option<IntCompareSelect> {
    let MachineInstKind::IntCompare {
        width,
        kind,
        sign,
        dst: bool_reg,
        lhs,
        rhs,
    } = compare.kind
    else {
        return None;
    };
    let MachineInstKind::Select {
        ty,
        dst: select_result,
        on_true,
        on_false,
        cond: MachineValue::Reg(cond),
    } = select.kind
    else {
        return None;
    };
    if ty == MachineStorageType::V128
        || cond != bool_reg
        || on_true == MachineValue::Reg(bool_reg)
        || on_false == MachineValue::Reg(bool_reg)
    {
        return None;
    }
    Some(IntCompareSelect {
        width,
        kind,
        sign,
        bool_reg,
        lhs,
        rhs,
        select_result,
    })
}

// ── Condition code mapping ───────────────────────────────────────────────────

pub(super) fn map_int_cond(kind: MachineCompareKind, sign: MachineSign) -> Cond {
    match (kind, sign) {
        (MachineCompareKind::Eq, _) => Cond::Eq,
        (MachineCompareKind::Ne, _) => Cond::Ne,
        (MachineCompareKind::Lt, MachineSign::Signed) => Cond::Lt,
        (MachineCompareKind::Lt, MachineSign::Unsigned) => Cond::Lo,
        (MachineCompareKind::Gt, MachineSign::Signed) => Cond::Gt,
        (MachineCompareKind::Gt, MachineSign::Unsigned) => Cond::Hi,
        (MachineCompareKind::Le, MachineSign::Signed) => Cond::Le,
        (MachineCompareKind::Le, MachineSign::Unsigned) => Cond::Ls,
        (MachineCompareKind::Ge, MachineSign::Signed) => Cond::Ge,
        (MachineCompareKind::Ge, MachineSign::Unsigned) => Cond::Hs,
        (MachineCompareKind::Overflows(OverflowOp::Mul), _) => Cond::Ne,
        (MachineCompareKind::Overflows(_), MachineSign::Signed) => Cond::Vs,
        (MachineCompareKind::Overflows(OverflowOp::Add), MachineSign::Unsigned) => Cond::Hs,
        (MachineCompareKind::Overflows(OverflowOp::Sub), MachineSign::Unsigned) => Cond::Lo,
    }
}

pub(super) fn map_float_cond(kind: MachineCompareKind) -> Cond {
    match kind {
        MachineCompareKind::Eq => Cond::Eq,
        MachineCompareKind::Ne => Cond::Ne,
        MachineCompareKind::Lt => Cond::Mi,
        MachineCompareKind::Gt => Cond::Gt,
        MachineCompareKind::Le => Cond::Ls,
        MachineCompareKind::Ge => Cond::Ge,
        MachineCompareKind::Overflows(_) => unreachable!("floats do not overflow into a flag"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::machine_ir::MachineRegOwner;

    fn access(
        is_load: bool,
        width: MachineMemWidth,
        offset: i32,
        value: MachineValue,
    ) -> MachineInst {
        let addr = MachineAddr {
            base: MachineReg(4),
            offset,
        };
        let ty = MachineStorageType::GpI64;
        let kind = match value {
            MachineValue::Reg(dst) if is_load => MachineInstKind::Load {
                owner: MachineRegOwner::LinearValue,
                ty,
                dst,
                addr,
                width,
                extension: MachineLoadExtension::None,
            },
            src => MachineInstKind::Store {
                ty,
                addr,
                width,
                src,
            },
        };
        MachineInst { kind }
    }

    #[test]
    fn neighbouring_words_form_a_pair_in_either_order() {
        use MachineMemWidth::{U16, U32, U64};
        let (x, y, zero) = (
            MachineValue::Reg(MachineReg(5)),
            MachineValue::Reg(MachineReg(6)),
            MachineValue::Imm64(0),
        );
        let pair = |is_load, width, (offset_a, a), (offset_b, b)| {
            gp_pair_fusion(
                &access(is_load, width, offset_a, a),
                &access(is_load, width, offset_b, b),
            )
            .map(|pair| (pair.offset, pair.first, pair.second))
        };
        assert_eq!(pair(true, U64, (8, x), (16, y)), Some((8, x, y)));
        assert_eq!(pair(true, U64, (16, x), (8, y)), Some((8, y, x)));
        assert_eq!(pair(false, U32, (-4, x), (0, zero)), Some((-4, x, zero)));
        assert_eq!(pair(false, U64, (504, x), (512, y)), Some((504, x, y)));
        assert_eq!(pair(false, U64, (0, x), (8, x)), Some((0, x, x)));
        assert_eq!(pair(true, U64, (0, x), (8, x)), None);
        assert_eq!(pair(false, U64, (512, x), (520, y)), None);
        assert_eq!(pair(false, U64, (4, x), (12, y)), None);
        assert_eq!(pair(false, U64, (0, x), (16, y)), None);
        assert_eq!(pair(false, U16, (0, x), (2, y)), None);
        assert_eq!(pair(false, U64, (0, x), (8, MachineValue::Imm64(1))), None);
    }

    #[test]
    fn a_narrowed_right_shift_is_one_bit_field() {
        let (shifted, src, dst) = (MachineReg(5), MachineReg(6), MachineReg(7));
        let fused = |op, amount, convert, narrowed| {
            let shift = MachineInstKind::IntBinary {
                width: MachineIntWidth::I64,
                op,
                dst: shifted,
                lhs: MachineValue::Reg(src),
                rhs: MachineValue::Imm64(amount),
            };
            let narrow = MachineInstKind::Convert {
                op: convert,
                dst,
                src: MachineValue::Reg(narrowed),
            };
            narrowed_shift_fusion(&MachineInst { kind: shift }, &MachineInst { kind: narrow })
        };
        use MachineConvertOp::{I32WrapI64, I64ExtendI32S};
        use MachineIntBinaryOp::{Shl, ShrU};
        let lsb = 2;
        let field = NarrowedShift {
            dst,
            src,
            lsb,
            shifted,
        };
        assert_eq!(fused(ShrU, 2, I32WrapI64, shifted), Some(field));
        assert!(fused(ShrU, 31, I32WrapI64, shifted).is_some());
        assert_eq!(fused(ShrU, 33, I32WrapI64, shifted), None);
        assert_eq!(fused(Shl, 2, I32WrapI64, shifted), None);
        assert_eq!(fused(ShrU, 2, I64ExtendI32S, shifted), None);
        assert_eq!(fused(ShrU, 2, I32WrapI64, src), None);
    }

    #[test]
    fn a_load_over_its_own_base_is_not_paired_with_the_next() {
        let (base, other) = (
            MachineValue::Reg(MachineReg(4)),
            MachineValue::Reg(MachineReg(5)),
        );
        let load = |offset, value| access(true, MachineMemWidth::U64, offset, value);
        assert_eq!(gp_pair_fusion(&load(0, base), &load(8, other)), None);
        assert!(gp_pair_fusion(&load(0, other), &load(8, base)).is_some());
        let store = access(false, MachineMemWidth::U64, 8, other);
        assert_eq!(gp_pair_fusion(&load(0, other), &store), None);
    }

    #[test]
    fn one_bit_and_sign_conditions_name_the_bit_they_test() {
        let src = MachineValue::Reg(MachineReg(5));
        let bits = |width, kind, mask| {
            tested_bit(&MachineBranchCond::TestBits {
                width,
                kind,
                src,
                mask: MachineValue::Imm64(mask),
            })
        };
        let compared = |width, kind, sign, rhs| {
            tested_bit(&MachineBranchCond::IntCompare {
                width,
                kind,
                sign,
                lhs: src,
                rhs: MachineValue::Imm64(rhs),
            })
        };
        use MachineCompareKind::{Eq, Ge, Gt, Lt, Ne};
        use MachineIntWidth::{I32, I64};
        use MachineSign::{Signed, Unsigned};
        let reg = MachineReg(5);
        assert_eq!(bits(I64, Ne, 1 << 40), Some((reg, 40, true)));
        assert_eq!(
            bits(I32, Eq, i32::MIN as i64 as u64),
            Some((reg, 31, false))
        );
        assert_eq!(bits(I64, Ne, i32::MIN as i64 as u64), None);
        assert_eq!(bits(I64, Ne, 3), None);
        assert_eq!(bits(I64, Ne, 0), None);
        assert_eq!(compared(I64, Lt, Signed, 0), Some((reg, 63, true)));
        assert_eq!(compared(I32, Ge, Signed, 0), Some((reg, 31, false)));
        assert_eq!(compared(I32, Gt, Signed, 0), None);
        assert_eq!(compared(I32, Lt, Unsigned, 0), None);
        assert_eq!(compared(I32, Lt, Signed, 1), None);
    }

    fn indexed_load(
        dst: MachineReg,
        index: MachineReg,
        offset: i32,
        width: MachineMemWidth,
        extension: MachineLoadExtension,
    ) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::IndexedLoad {
                dst,
                base: MACHINE_MEM0_BASE_REG,
                index,
                index_extend: MachineIndexExtend::None,
                offset,
                width,
                extension,
            },
        }
    }

    fn indexed_store(
        index: MachineReg,
        offset: i32,
        width: MachineMemWidth,
        src: MachineReg,
    ) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::IndexedStore {
                base: MACHINE_MEM0_BASE_REG,
                index,
                index_extend: MachineIndexExtend::None,
                offset,
                width,
                src: MachineValue::Reg(src),
            },
        }
    }

    fn exact_copy18_ops() -> [MachineInst; 6] {
        let value = MachineReg(4);
        let src = MachineReg(11);
        let dst = MachineReg(21);
        [
            indexed_load(
                value,
                src,
                0,
                MachineMemWidth::U64,
                MachineLoadExtension::None,
            ),
            indexed_store(dst, 0, MachineMemWidth::U64, value),
            indexed_load(
                value,
                src,
                8,
                MachineMemWidth::U64,
                MachineLoadExtension::None,
            ),
            indexed_store(dst, 8, MachineMemWidth::U64, value),
            indexed_load(
                value,
                src,
                16,
                MachineMemWidth::U16,
                MachineLoadExtension::ZeroExtend,
            ),
            indexed_store(dst, 16, MachineMemWidth::U16, value),
        ]
    }

    fn compare_select() -> (MachineInst, MachineInst) {
        let compare = MachineInst {
            kind: MachineInstKind::IntCompare {
                width: MachineIntWidth::I32,
                kind: MachineCompareKind::Eq,
                sign: MachineSign::Unsigned,
                dst: MachineReg(15),
                lhs: MachineValue::Reg(MachineReg(21)),
                rhs: MachineValue::Reg(MachineReg(4)),
            },
        };
        let select = MachineInst {
            kind: MachineInstKind::Select {
                ty: MachineStorageType::GpWord,
                dst: MachineReg(4),
                on_true: MachineValue::Reg(MachineReg(13)),
                on_false: MachineValue::Reg(MachineReg(14)),
                cond: MachineValue::Reg(MachineReg(15)),
            },
        };
        (compare, select)
    }

    #[test]
    fn recognizes_dead_compare_result_consumed_by_select() {
        let (compare, select) = compare_select();
        assert_eq!(
            int_compare_select_fusion(&compare, &select),
            Some(IntCompareSelect {
                width: MachineIntWidth::I32,
                kind: MachineCompareKind::Eq,
                sign: MachineSign::Unsigned,
                bool_reg: MachineReg(15),
                lhs: MachineValue::Reg(MachineReg(21)),
                rhs: MachineValue::Reg(MachineReg(4)),
                select_result: MachineReg(4),
            })
        );
    }

    #[test]
    fn recognizes_exact_18_byte_scalar_copy() {
        assert_eq!(
            exact_copy18_fusion(&exact_copy18_ops()),
            Some(ExactCopy18 {
                base: MACHINE_MEM0_BASE_REG,
                src_index: MachineReg(11),
                dst_index: MachineReg(21),
                value: MachineReg(4),
            })
        );
    }

    #[test]
    fn exact_copy_requires_prevalidated_clean_indices() {
        let mut ops = exact_copy18_ops();
        let MachineInstKind::IndexedLoad {
            ref mut index_extend,
            ..
        } = ops[2].kind
        else {
            unreachable!();
        };
        *index_extend = MachineIndexExtend::ZeroExtend32;
        assert_eq!(exact_copy18_fusion(&ops), None);
    }

    #[test]
    fn exact_copy_rejects_a_broken_load_store_chain() {
        let mut ops = exact_copy18_ops();
        let MachineInstKind::IndexedStore { ref mut src, .. } = ops[3].kind else {
            unreachable!();
        };
        *src = MachineValue::Reg(MachineReg(5));
        assert_eq!(exact_copy18_fusion(&ops), None);
    }

    #[test]
    fn exact_copy_rejects_wrong_offset_width_or_base() {
        let mut wrong_offset = exact_copy18_ops();
        let MachineInstKind::IndexedLoad { ref mut offset, .. } = wrong_offset[4].kind else {
            unreachable!();
        };
        *offset = 15;
        assert_eq!(exact_copy18_fusion(&wrong_offset), None);

        let mut wrong_width = exact_copy18_ops();
        let MachineInstKind::IndexedStore { ref mut width, .. } = wrong_width[5].kind else {
            unreachable!();
        };
        *width = MachineMemWidth::U32;
        assert_eq!(exact_copy18_fusion(&wrong_width), None);

        let mut wrong_base = exact_copy18_ops();
        let MachineInstKind::IndexedLoad { ref mut base, .. } = wrong_base[2].kind else {
            unreachable!();
        };
        *base = MachineReg(3);
        assert_eq!(exact_copy18_fusion(&wrong_base), None);
    }

    #[test]
    fn exact_copy_rejects_register_aliases() {
        let mut ops = exact_copy18_ops();
        for inst in &mut ops {
            match &mut inst.kind {
                MachineInstKind::IndexedLoad { index, .. } => *index = MachineReg(4),
                MachineInstKind::IndexedStore { .. } => {}
                _ => unreachable!(),
            }
        }
        assert_eq!(exact_copy18_fusion(&ops), None);
    }

    #[test]
    fn recognizes_not_and_as_bit_clear() {
        let invert = MachineInst {
            kind: MachineInstKind::IntBinary {
                width: MachineIntWidth::I64,
                op: MachineIntBinaryOp::Xor,
                dst: MachineReg(5),
                lhs: MachineValue::Reg(MachineReg(6)),
                rhs: MachineValue::Imm64(u64::MAX),
            },
        };
        let and = MachineInst {
            kind: MachineInstKind::IntBinary {
                width: MachineIntWidth::I64,
                op: MachineIntBinaryOp::And,
                dst: MachineReg(7),
                lhs: MachineValue::Reg(MachineReg(8)),
                rhs: MachineValue::Reg(MachineReg(5)),
            },
        };
        assert_eq!(
            bit_clear_fusion(&invert, &and),
            Some(BitClear {
                width: MachineIntWidth::I64,
                dst: MachineReg(7),
                lhs: MachineReg(8),
                not_rhs: MachineReg(6),
                not_result: MachineReg(5),
            })
        );
    }

    #[test]
    fn rejects_compare_boolean_used_as_a_select_value() {
        let (compare, mut select) = compare_select();
        let MachineInstKind::Select {
            ref mut on_true, ..
        } = select.kind
        else {
            unreachable!();
        };
        *on_true = MachineValue::Reg(MachineReg(15));
        assert_eq!(int_compare_select_fusion(&compare, &select), None);
    }

    #[test]
    fn selects_immediate_rotate_aliases() {
        let dst = Arm64Reg::from_raw(0);
        let src = Arm64Reg::from_raw(1);

        assert_eq!(enc::ror_imm_64(dst, src, 1), 0x93c1_0420);
        assert_eq!(enc::ror_imm_32(dst, src, 31), 0x1381_7c20);
        assert_eq!(
            int_binary_imm_inst(MachineIntWidth::I64, MachineIntBinaryOp::Rotr, dst, src, 65,),
            Some(enc::ror_imm_64(dst, src, 1)),
        );
        assert_eq!(
            int_binary_imm_inst(MachineIntWidth::I64, MachineIntBinaryOp::Rotl, dst, src, 1,),
            Some(enc::ror_imm_64(dst, src, 63)),
        );
        assert_eq!(
            int_binary_imm_inst(MachineIntWidth::I32, MachineIntBinaryOp::Rotl, dst, src, 33,),
            Some(enc::ror_imm_32(dst, src, 31)),
        );
    }
    #[test]
    fn splits_24_bit_add_sub_immediates() {
        let r = Arm64Reg::from_raw;
        let (w3, w4) = (r(3), r(4));
        let (add, sub) = (MachineIntBinaryOp::Add, MachineIntBinaryOp::Sub);
        let i32_ = MachineIntWidth::I32;
        let i64_ = MachineIntWidth::I64;

        // Reference bytes from GNU as.
        // add w4, w3, #0x201, lsl #12; add w4, w4, #0x470
        assert_eq!(
            add_sub_imm_pair(i32_, add, w4, w3, 0x20_1470),
            Some([0x1148_0464, 0x1111_c084])
        );
        // An I32 add of -0x201470 wraps to the same subtraction.
        let sub_pair = Some([0x5148_0464, 0x5111_c084]);
        assert_eq!(
            add_sub_imm_pair(i32_, add, w4, w3, u64::from(0x20_1470u32.wrapping_neg())),
            sub_pair
        );
        assert_eq!(add_sub_imm_pair(i32_, sub, w4, w3, 0x20_1470), sub_pair);
        // sub x5, x6, #0xfff, lsl #12; sub x5, x5, #0x1
        assert_eq!(
            add_sub_imm_pair(i64_, add, r(5), r(6), 0xFF_F001u64.wrapping_neg()),
            Some([0xd17f_fcc5, 0xd100_04a5])
        );

        // One instruction suffices: the low or high half is zero.
        // add w7, w8, #0x1, lsl #12 and sub x9, x10, #0x10, lsl #12
        assert_eq!(add_sub_imm_pair(i32_, add, r(7), r(8), 0x1000), None);
        assert_eq!(
            int_binary_imm_inst(i32_, add, r(7), r(8), 0x1000),
            Some(0x1140_0507)
        );
        assert_eq!(
            int_binary_imm_inst(i64_, sub, r(9), r(10), 0x1_0000),
            Some(0xd140_4149)
        );
        assert_eq!(
            int_binary_imm_inst(i64_, add, r(9), r(10), 0x1_0000u64.wrapping_neg()),
            Some(0xd140_4149)
        );

        // Beyond 24 bits, or not an add or subtract: materialize instead.
        assert_eq!(add_sub_imm_pair(i32_, add, w4, w3, 0x100_0001), None);
        assert_eq!(add_sub_imm_pair(i64_, add, w4, w3, 0x1_0000_1001), None);
        assert_eq!(int_binary_imm_inst(i32_, add, w4, w3, 0x20_1470), None);
        assert_eq!(
            add_sub_imm_pair(i32_, MachineIntBinaryOp::Or, w4, w3, 0x20_1470),
            None
        );
    }
    #[test]
    fn recognizes_zero_tests_of_a_register() {
        let reg = MachineReg(20);
        let other = MachineReg(21);
        let compare = |kind, lhs, rhs| MachineBranchCond::IntCompare {
            width: MachineIntWidth::I32,
            kind,
            sign: MachineSign::Unsigned,
            lhs,
            rhs,
        };
        let r = MachineValue::Reg;
        let zero = MachineValue::Imm64(0);

        assert!(cond_tests_nonzero(&MachineBranchCond::Value(r(reg)), reg));
        assert!(cond_tests_nonzero(
            &compare(MachineCompareKind::Ne, r(reg), zero),
            reg
        ));
        assert!(cond_tests_nonzero(
            &compare(MachineCompareKind::Eq, zero, r(reg)),
            reg
        ));

        assert!(!cond_tests_nonzero(
            &MachineBranchCond::Value(r(other)),
            reg
        ));
        assert!(!cond_tests_nonzero(
            &compare(MachineCompareKind::Ne, r(reg), MachineValue::Imm64(1)),
            reg
        ));
        assert!(!cond_tests_nonzero(
            &compare(MachineCompareKind::Lt, r(reg), zero),
            reg
        ));
        assert!(!cond_tests_nonzero(
            &compare(MachineCompareKind::Eq, r(reg), r(other)),
            reg
        ));
    }
}
