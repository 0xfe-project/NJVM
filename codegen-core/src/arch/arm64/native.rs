//! ARM64 AAPCS64 Native64 C-ABI prologue/epilogue, native frame/global addressing,
//! memcpy, and CallC/CallCIndirect lowering inside the shared Arm64Backend.

use crate::arch::common::framed_blocks::FramedBlocks;
use crate::arch::common::text_emitter::TextEmitter;
use crate::arch::common::types::{NativeFunctionEmitContext, NativeRelocPatch, NativeRelocTarget};
use crate::collections::{self, Vec};
use crate::error::WasmError;
use crate::machine::machine_ir::{
    MachineBlockId, MachineFloatWidth, MachineInstKind, MachineReg, MachineResultSrc,
    MachineReturnValue, MachineStorageType, MachineTerminator, MachineValue, NativeCallCArg,
    NativeCallCTarget, MACHINE_FP_REG, NATIVE_CALL_WITHOUT_C_SIGNATURE,
};
use crate::machine::peephole::helpers::{visit_source_values, visit_terminator_source_regs};
use crate::machine::peephole::visit_edges;
use crate::machine::NativeMachineFunctionMeta;
use crate::native::{Argument, Place, Plan, STACK_ALIGN};
use crate::object::RelocKind;
use njvm_ir::AbiType;

use super::abi;
use super::backend::Arm64Backend;
use super::enc;
use super::native_moves::{
    emit_add_sub_imm64, emit_mem_copy, emit_mem_fp, emit_mem_gp, FpSource, GpSource, ParallelMoves,
    Widening, ADDRESS_SCRATCH, DATA_SCRATCH,
};
use super::reg::{Arm64FpReg, Arm64Reg};

const FRAME_BASE: Arm64Reg = Arm64Reg::from_raw(20);
const STRUCT_RESULT_POINTER: Arm64Reg = Arm64Reg::from_raw(8);
const LINK_REGISTER: Arm64Reg = Arm64Reg::from_raw(30);
pub(super) const TEMPORARY: Arm64Reg = Arm64Reg::from_raw(15);
const CALLEE_SAVED_GP: core::ops::RangeInclusive<u8> = 19..=30;
const CALLEE_SAVED_FP: core::ops::Range<u8> = 8..16;
const VOLATILE_GP: [u8; 17] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 30];
const VOLATILE_GP_BYTES: u32 = 144;
const VOLATILE_FP_BYTES: u32 = 512;
const PAIR_OFFSET_LIMIT: u32 = 504;
const SINGLE_OFFSET_LIMIT: u32 = 255;

fn round16(n: u32) -> u32 {
    (n + 15) & !15
}

fn is_register_sized(bytes: u32) -> bool {
    matches!(bytes, 1 | 2 | 4 | 8 | 16)
}

#[derive(Clone, Copy, Debug)]
enum SaveUnit {
    GpPair(Arm64Reg, Arm64Reg),
    Gp(Arm64Reg),
    FpPair(Arm64FpReg, Arm64FpReg),
    Fp(Arm64FpReg),
}

impl SaveUnit {
    fn bytes(self) -> u32 {
        match self {
            Self::GpPair(..) | Self::FpPair(..) => 16,
            Self::Gp(_) | Self::Fp(_) => 8,
        }
    }

    fn emit(self, text: &mut TextEmitter, load: bool, offset: u32) {
        let sp = abi::stack_reg();
        let scaled = offset / 8;
        text.emit_u32(match (self, load) {
            (Self::GpPair(a, b), false) => enc::stp_64(a, b, sp, scaled as i32),
            (Self::GpPair(a, b), true) => enc::ldp_64(a, b, sp, scaled as i32),
            (Self::Gp(a), false) => enc::str_64(a, sp, scaled),
            (Self::Gp(a), true) => enc::ldr_64(a, sp, scaled),
            (Self::FpPair(a, b), false) => enc::stp_d(a, b, sp, scaled as i32),
            (Self::FpPair(a, b), true) => enc::ldp_d(a, b, sp, scaled as i32),
            (Self::Fp(a), false) => enc::str_d(a, sp, scaled),
            (Self::Fp(a), true) => enc::ldr_d(a, sp, scaled),
        });
    }

    fn adjusts_by_at_most(self) -> u32 {
        match self {
            Self::GpPair(..) | Self::FpPair(..) => PAIR_OFFSET_LIMIT,
            Self::Gp(_) | Self::Fp(_) => SINGLE_OFFSET_LIMIT,
        }
    }

    fn push(self, text: &mut TextEmitter, frame_bytes: u32) {
        let sp = abi::stack_reg();
        let down = -(frame_bytes as i32);
        text.emit_u32(match self {
            Self::GpPair(a, b) => enc::stp_64_pre_index(a, b, sp, down),
            Self::Gp(a) => enc::str_64_pre_index(a, sp, down),
            Self::FpPair(a, b) => enc::stp_d_pre_index(a, b, sp, down),
            Self::Fp(a) => enc::str_d_pre_index(a, sp, down),
        });
    }

    fn pop(self, text: &mut TextEmitter, frame_bytes: u32) {
        let sp = abi::stack_reg();
        let up = frame_bytes as i32;
        text.emit_u32(match self {
            Self::GpPair(a, b) => enc::ldp_64_post_index(a, b, sp, up),
            Self::Gp(a) => enc::ldr_64_post_index(a, sp, up),
            Self::FpPair(a, b) => enc::ldp_d_post_index(a, b, sp, up),
            Self::Fp(a) => enc::ldr_d_post_index(a, sp, up),
        });
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct NativeFrame {
    saves: Vec<SaveUnit>,
    save_bytes: u32,
    local_bytes: u32,
    has_alloca: bool,
}

impl NativeFrame {
    fn new(
        saved_gp: &[Arm64Reg],
        saved_fp: &[Arm64FpReg],
        local_bytes: u32,
        has_alloca: bool,
    ) -> Self {
        let mut saves: Vec<SaveUnit> = Vec::new();
        for pair in saved_gp.chunks(2) {
            saves.push(match *pair {
                [a, b] => SaveUnit::GpPair(a, b),
                _ => SaveUnit::Gp(pair[0]),
            });
        }
        for pair in saved_fp.chunks(2) {
            saves.push(match *pair {
                [a, b] => SaveUnit::FpPair(a, b),
                _ => SaveUnit::Fp(pair[0]),
            });
        }
        let save_bytes = round16(saves.iter().map(|unit| unit.bytes()).sum());
        Self {
            saves,
            save_bytes,
            local_bytes: round16(local_bytes),
            has_alloca,
        }
    }

    fn total_bytes(&self) -> u32 {
        self.save_bytes + self.local_bytes
    }

    fn adjusted_with_the_saves(&self) -> u32 {
        let total = self.total_bytes();
        match self.saves.first() {
            Some(first) if total <= first.adjusts_by_at_most() => total,
            _ => self.save_bytes,
        }
    }

    fn adjusted_separately(&self) -> u32 {
        self.total_bytes() - self.adjusted_with_the_saves()
    }

    fn locals_above_the_saves(&self) -> u32 {
        if self.adjusted_separately() == 0 {
            self.save_bytes
        } else {
            0
        }
    }

    fn emit_later_saves(&self, text: &mut TextEmitter, load: bool) {
        let mut offset = 0;
        for (at, unit) in self.saves.iter().enumerate() {
            if at > 0 {
                unit.emit(text, load, offset);
            }
            offset += unit.bytes();
        }
    }

    fn enter(&self, text: &mut TextEmitter) {
        let sp = abi::stack_reg();
        if let Some(first) = self.saves.first() {
            first.push(text, self.adjusted_with_the_saves());
        }
        self.emit_later_saves(text, false);
        if self.adjusted_separately() > 0 {
            emit_add_sub_imm64(text, sp, sp, self.adjusted_separately(), true);
        }
    }

    fn leave(&self, text: &mut TextEmitter) {
        let sp = abi::stack_reg();
        if self.has_alloca {
            let locals = self.locals_above_the_saves();
            emit_add_sub_imm64(text, sp, FRAME_BASE, locals, true);
        }
        if self.adjusted_separately() > 0 {
            emit_add_sub_imm64(text, sp, sp, self.adjusted_separately(), false);
        }
        self.emit_later_saves(text, true);
        if let Some(first) = self.saves.first() {
            first.pop(text, self.adjusted_with_the_saves());
        }
    }
}

#[derive(Clone, Copy)]
enum PhysicalRegister {
    Gp(Arm64Reg),
    Fp(Arm64FpReg),
}

#[derive(Default)]
struct SavedRegisters {
    gp_mask: u32,
    fp_mask: u32,
}

impl SavedRegisters {
    fn keep(&mut self, reg: PhysicalRegister) -> bool {
        let (mask, index, is_saved) = match reg {
            PhysicalRegister::Gp(reg) => {
                let index = reg.index() as u8;
                (&mut self.gp_mask, index, CALLEE_SAVED_GP.contains(&index))
            }
            PhysicalRegister::Fp(reg) => {
                let index = reg.index() as u8;
                (&mut self.fp_mask, index, CALLEE_SAVED_FP.contains(&index))
            }
        };
        if is_saved {
            *mask |= 1 << index;
        }
        is_saved
    }

    fn gp(&self) -> Vec<Arm64Reg> {
        CALLEE_SAVED_GP
            .filter(|index| self.gp_mask & (1 << index) != 0)
            .map(Arm64Reg::from_raw)
            .collect()
    }

    fn fp(&self) -> Vec<Arm64FpReg> {
        CALLEE_SAVED_FP
            .filter(|index| self.fp_mask & (1 << index) != 0)
            .map(Arm64FpReg::from_raw)
            .collect()
    }
}

fn entry_uses_frame(meta: &NativeMachineFunctionMeta) -> bool {
    let buffers = &meta.c_abi_param_buf_offsets;
    meta.c_abi_sret_save_offset.is_some()
        || meta.c_abi_ret_buf_offset.is_some()
        || buffers.iter().any(Option::is_some)
        || meta.param_spill_offsets.iter().any(Option::is_some)
}

fn instruction_uses_frame(kind: &MachineInstKind) -> bool {
    let mut uses_frame = match kind {
        MachineInstKind::NativeFrameAddr { .. } => true,
        MachineInstKind::NativeCallC { abi, args, .. } => {
            returns_through_pointer(abi)
                || args
                    .iter()
                    .any(|(arg, _)| matches!(arg, NativeCallCArg::FrameOffset(_)))
        }
        _ => false,
    };
    visit_source_values(kind, |value| {
        uses_frame |= *value == MachineValue::Reg(MACHINE_FP_REG);
    });
    uses_frame
}

fn terminator_uses_frame(terminator: &MachineTerminator, meta: &NativeMachineFunctionMeta) -> bool {
    let mut uses_frame = match terminator {
        MachineTerminator::Return => meta.signature.ret == AbiType::V128,
        MachineTerminator::ReturnScalar { value } => match value {
            MachineReturnValue::ScalarGp { src, .. } | MachineReturnValue::ScalarFp { src, .. } => {
                !matches!(src, MachineResultSrc::Reg(_))
            }
            MachineReturnValue::ScalarGpPair { .. } => true,
        },
        _ => false,
    };
    visit_terminator_source_regs(terminator, |reg| uses_frame |= reg == MACHINE_FP_REG);
    uses_frame
}

struct NativeCall<'c> {
    target: &'c NativeCallCTarget,
    plan: &'c Plan,
    sig_idx: u32,
    args: &'c [(NativeCallCArg, MachineStorageType)],
    sret_dst: Option<MachineValue>,
}

struct CallScratchLayout {
    stage_offsets: Vec<Option<u32>>,
    result_pointer: Option<u32>,
    result_stage: Option<u32>,
    bytes: u32,
}

impl<'a> Arm64Backend<'a> {
    fn native_ctx(&self) -> Result<NativeFunctionEmitContext<'a>, WasmError> {
        self.core
            .native_ctx
            .ok_or_else(|| WasmError::internal("missing native_ctx in arm64 native lowering"))
    }

    fn plan_native_frame(&self) -> Result<(NativeFrame, FramedBlocks), WasmError> {
        let ctx = self.native_ctx()?;
        let func = self.core.mir_function()?;
        let blocks = &func.program.blocks;
        let entry = func.program.entry;
        let mut saved = SavedRegisters::default();
        let mut needs_frame = collections::vec![false; blocks.len()];
        for param in ctx
            .entry_params
            .iter()
            .chain(&blocks[entry.as_usize()].params)
        {
            needs_frame[entry.as_usize()] |= saved.keep(self.physical_register(param.reg)?);
        }
        needs_frame[entry.as_usize()] |= entry_uses_frame(ctx.meta);
        for (at, block) in blocks.iter().enumerate() {
            let mut written: Vec<MachineReg> = Vec::new();
            let mut uses_frame = false;
            let mut calls = false;
            for inst in &block.ops {
                inst.kind.for_each_defined_reg(|reg| written.push(reg));
                calls |= matches!(
                    inst.kind,
                    MachineInstKind::NativeCallC { is_tail: false, .. }
                        | MachineInstKind::CallRuntime(_)
                        | MachineInstKind::NativeThreadLocalLookup { .. }
                );
                uses_frame |= instruction_uses_frame(&inst.kind);
            }
            uses_frame |= terminator_uses_frame(&block.terminator, ctx.meta);
            visit_edges(&block.terminator, |edge| {
                let target = &blocks[edge.target.as_usize()];
                written.extend(target.params.iter().map(|param| param.reg));
            });
            for reg in written {
                uses_frame |= saved.keep(self.physical_register(reg)?);
            }
            if calls {
                uses_frame |= saved.keep(PhysicalRegister::Gp(LINK_REGISTER));
            }
            needs_frame[at] |= uses_frame;
        }
        let has_alloca = blocks.iter().any(|b| {
            b.ops.iter().any(|inst| {
                matches!(
                    inst.kind,
                    MachineInstKind::NativeAlloca { .. }
                        | MachineInstKind::NativeStackSave { .. }
                        | MachineInstKind::NativeStackRestore { .. }
                )
            })
        });
        if has_alloca {
            needs_frame[entry.as_usize()] = true;
        }
        if ctx.meta.total_frame_bytes > 0 || has_alloca {
            saved.keep(PhysicalRegister::Gp(FRAME_BASE));
        }
        let frame = NativeFrame::new(
            &saved.gp(),
            &saved.fp(),
            ctx.meta.total_frame_bytes,
            has_alloca,
        );
        Ok((frame, FramedBlocks::plan(blocks, entry, needs_frame)))
    }

    fn physical_register(&self, reg: MachineReg) -> Result<PhysicalRegister, WasmError> {
        Ok(if self.core.is_fp_reg(reg) {
            PhysicalRegister::Fp(self.map_fp_reg(reg)?)
        } else {
            PhysicalRegister::Gp(self.map_gp_reg(reg)?)
        })
    }

    pub(super) fn enter_native_frame_at(&mut self, block: MachineBlockId) {
        if self.framed_blocks.is_entered_at(block) && !self.is_entry_block(block) {
            self.enter_native_frame();
        }
    }

    fn is_entry_block(&self, block: MachineBlockId) -> bool {
        let function = self.core.mir_function();
        function.is_ok_and(|function| function.program.entry == block)
    }

    fn enter_native_frame(&mut self) {
        let text = &mut self.core.text;
        self.native_frame.enter(text);
        if self.native_frame.local_bytes > 0 || self.native_frame.has_alloca {
            let locals = self.native_frame.locals_above_the_saves();
            emit_add_sub_imm64(text, FRAME_BASE, abi::stack_reg(), locals, false);
        }
    }

    fn is_in_native_frame(&self) -> bool {
        let block = self.core.current_block;
        block.is_some_and(|block| self.framed_blocks.contains(block))
    }

    fn leave_native_frame(&mut self) {
        if self.is_in_native_frame() {
            self.native_frame.leave(&mut self.core.text);
        }
    }

    pub(super) fn lower_native_alloca_arm64(
        &mut self,
        dst: MachineReg,
        size: MachineValue,
        align: u32,
    ) -> Result<(), WasmError> {
        let dst_reg = self.map_gp_reg(dst)?;
        let eff_align = align.max(16);
        let sp = abi::stack_reg();
        let t0 = Arm64Reg::from_raw(16);
        let t1 = Arm64Reg::from_raw(17);
        let emit_u64 = |text: &mut TextEmitter, rd: Arm64Reg, val: u64| {
            text.emit_u32(enc::movz_64(rd, (val & 0xffff) as u16, 0));
            for shift in [16u32, 32, 48] {
                let chunk = ((val >> shift) & 0xffff) as u16;
                if chunk != 0 {
                    text.emit_u32(enc::movk_64(rd, chunk, shift));
                }
            }
        };
        match size {
            MachineValue::Reg(r) => {
                let sr = self.map_gp_reg(r)?;
                self.core.text.emit_u32(enc::mov_reg_64(t0, sr));
            }
            MachineValue::Imm64(v) => {
                emit_u64(&mut self.core.text, t0, v);
            }
            _ => return Err(WasmError::internal("unsupported arm64 alloca size operand")),
        }
        // Round size up to 16-byte multiple: t0 = (t0 + 15) & ~15
        self.core.text.emit_u32(enc::add_imm_64(t0, t0, 15));
        self.core.text.emit_u32(enc::movz_64(t1, 15, 0));
        self.core.text.emit_u32(enc::bic_reg_64(t0, t0, t1));
        // t0 = sp - t0
        self.core
            .text
            .emit_u32(enc::add_sub_reg_64_uxtx(true, t0, sp, t0));
        if eff_align > 16 {
            let mask = u64::from(eff_align - 1);
            emit_u64(&mut self.core.text, t1, mask);
            self.core.text.emit_u32(enc::bic_reg_64(t0, t0, t1));
        }
        // sp = t0; dst = t0
        self.core.text.emit_u32(enc::add_imm_64(sp, t0, 0));
        self.core.text.emit_u32(enc::mov_reg_64(dst_reg, t0));
        Ok(())
    }

    pub(super) fn lower_native_stack_save_arm64(
        &mut self,
        dst: MachineReg,
    ) -> Result<(), WasmError> {
        let dst_reg = self.map_gp_reg(dst)?;
        self.core
            .text
            .emit_u32(enc::add_imm_64(dst_reg, abi::stack_reg(), 0));
        Ok(())
    }

    pub(super) fn lower_native_stack_restore_arm64(
        &mut self,
        src: MachineValue,
    ) -> Result<(), WasmError> {
        match src {
            MachineValue::Reg(r) => {
                let sr = self.map_gp_reg(r)?;
                self.core
                    .text
                    .emit_u32(enc::add_imm_64(abi::stack_reg(), sr, 0));
                Ok(())
            }
            _ => Err(WasmError::internal(
                "unsupported arm64 stack restore operand",
            )),
        }
    }

    pub(super) fn lower_native_prologue_arm64(&mut self) -> Result<(), WasmError> {
        let ctx = self.native_ctx()?;
        (self.native_frame, self.framed_blocks) = self.plan_native_frame()?;
        let sp = abi::stack_reg();
        let entry = self.core.mir_function()?.program.entry;
        let incoming_stack = if self.framed_blocks.contains(entry) {
            self.enter_native_frame();
            self.native_frame.total_bytes()
        } else {
            0
        };
        let text = &mut self.core.text;

        if let Some(save_off) = ctx.meta.c_abi_sret_save_offset {
            emit_mem_gp(text, false, STRUCT_RESULT_POINTER, FRAME_BASE, save_off, 8);
        }
        for (i, arg) in ctx.meta.abi_plan.args.iter().enumerate() {
            let Some(buffer) = ctx.meta.c_abi_param_buf_offsets.get(i).copied().flatten() else {
                continue;
            };
            for piece in &arg.pieces {
                let offset = buffer + piece.offset;
                match piece.place {
                    Place::Gp(idx) => {
                        let bytes = piece.bytes.next_power_of_two();
                        emit_mem_gp(
                            text,
                            false,
                            Arm64Reg::from_raw(idx),
                            FRAME_BASE,
                            offset,
                            bytes,
                        );
                    }
                    Place::Fp(idx) => emit_mem_fp(
                        text,
                        false,
                        Arm64FpReg::from_raw(idx),
                        FRAME_BASE,
                        offset,
                        piece.bytes,
                    ),
                    Place::Stack(off) => emit_mem_copy(
                        text,
                        sp,
                        incoming_stack + off,
                        FRAME_BASE,
                        offset,
                        piece.bytes,
                    ),
                    Place::Sret => {
                        return Err(WasmError::internal("aggregate argument in x8"));
                    }
                }
            }
        }

        let mut incoming = Vec::with_capacity(ctx.meta.abi_plan.args.len() + 1);
        if ctx.meta.c_abi_sret_save_offset.is_some() {
            incoming.push(IncomingParam::Gp(GpSource::Register(
                STRUCT_RESULT_POINTER,
                Widening::FullWord,
            )));
        } else if let Some(offset) = ctx.meta.c_abi_ret_buf_offset {
            incoming.push(IncomingParam::Gp(GpSource::Address {
                base: FRAME_BASE,
                offset,
            }));
        }
        for (i, arg) in ctx.meta.abi_plan.args.iter().enumerate() {
            let buffer = ctx.meta.c_abi_param_buf_offsets.get(i).copied().flatten();
            if let Some(offset) = buffer {
                incoming.push(IncomingParam::Gp(GpSource::Address {
                    base: FRAME_BASE,
                    offset,
                }));
                continue;
            }
            let &[piece] = arg.pieces.as_slice() else {
                return Err(WasmError::internal("scalar parameter in several pieces"));
            };
            incoming.push(match piece.place {
                Place::Gp(idx) => IncomingParam::Gp(GpSource::Register(
                    Arm64Reg::from_raw(idx),
                    Widening::zero_from_bytes(piece.bytes),
                )),
                Place::Fp(idx) => {
                    IncomingParam::Fp(FpSource::Register(Arm64FpReg::from_raw(idx)), piece.bytes)
                }
                Place::Stack(off) => IncomingParam::Stack {
                    offset: incoming_stack + off,
                    bytes: piece.bytes,
                },
                Place::Sret => return Err(WasmError::internal("scalar parameter in x8")),
            });
        }

        let mut moves = ParallelMoves::default();
        let mut entry_params = ctx.entry_params.iter();
        for (i, param) in incoming.into_iter().enumerate() {
            let spill = ctx.meta.param_spill_offsets.get(i).copied().flatten();
            if let Some(slot) = spill {
                param.store(&mut self.core.text, FRAME_BASE, slot);
                continue;
            }
            let Some(entry) = entry_params.next() else {
                continue;
            };
            match entry.ty {
                MachineStorageType::GpWord | MachineStorageType::GpI64 => {
                    moves.gp(self.map_gp_reg(entry.reg)?, param.gp_source(sp)?);
                }
                MachineStorageType::Fp32 | MachineStorageType::Fp64 | MachineStorageType::V128 => {
                    let (source, bytes) = param.fp_source(sp)?;
                    moves.fp(self.map_fp_reg(entry.reg)?, source, bytes);
                    if let Some(width) = entry.ty.float_width() {
                        self.core.set_fp_reg_width(entry.reg, width)?;
                    }
                }
            }
        }
        moves.emit(&mut self.core.text);
        Ok(())
    }

    pub(super) fn lower_native_return_arm64(
        &mut self,
        value: Option<&MachineReturnValue>,
    ) -> Result<(), WasmError> {
        let ctx = self.native_ctx()?;
        let frame_offset = |src: &MachineResultSrc| match *src {
            MachineResultSrc::Reg(_) => None,
            MachineResultSrc::FrameSlot(slot) => Some(u32::from(slot.0) * 8),
            MachineResultSrc::FrameSlotOffset { slot, byte_offset } => {
                Some((i32::from(slot.0) * 8 + i32::from(byte_offset)) as u32)
            }
        };
        let mut moves = ParallelMoves::default();
        let (gp_result, fp_result) = (Arm64Reg::from_raw(0), Arm64FpReg::from_raw(0));
        match value {
            Some(MachineReturnValue::ScalarGp { src, .. }) => {
                let source = match (*src, frame_offset(src)) {
                    (MachineResultSrc::Reg(reg), _) => {
                        GpSource::Register(self.map_gp_reg(reg)?, Widening::FullWord)
                    }
                    (_, offset) => GpSource::Memory {
                        base: FRAME_BASE,
                        offset: offset.unwrap_or(0),
                        bytes: 8,
                    },
                };
                moves.gp(gp_result, source);
            }
            Some(MachineReturnValue::ScalarFp { src, ty }) => {
                let bytes = match ty.float_width() {
                    Some(MachineFloatWidth::F32) => 4,
                    Some(MachineFloatWidth::F64) => 8,
                    None => 16,
                };
                let source = match (*src, frame_offset(src)) {
                    (MachineResultSrc::Reg(reg), _) => FpSource::Register(self.map_fp_reg(reg)?),
                    (_, offset) => FpSource::Memory {
                        base: FRAME_BASE,
                        offset: offset.unwrap_or(0),
                    },
                };
                moves.fp(fp_result, source, bytes);
            }
            Some(MachineReturnValue::ScalarGpPair { .. }) => {
                return Err(WasmError::internal(
                    "arm64 native return does not use GP pair",
                ));
            }
            None if ctx.meta.signature.ret == AbiType::V128 => {
                let source = FpSource::Memory {
                    base: FRAME_BASE,
                    offset: 0,
                };
                moves.fp(fp_result, source, 16);
            }
            None => {
                if let Some(buffer) = ctx.meta.c_abi_ret_buf_offset {
                    for piece in &ctx.meta.abi_plan.result {
                        let offset = buffer + piece.offset;
                        match piece.place {
                            Place::Gp(idx) => moves.gp(
                                Arm64Reg::from_raw(idx),
                                GpSource::Memory {
                                    base: FRAME_BASE,
                                    offset,
                                    bytes: piece.bytes.next_power_of_two(),
                                },
                            ),
                            Place::Fp(idx) => moves.fp(
                                Arm64FpReg::from_raw(idx),
                                FpSource::Memory {
                                    base: FRAME_BASE,
                                    offset,
                                },
                                piece.bytes,
                            ),
                            Place::Stack(_) | Place::Sret => {}
                        }
                    }
                }
            }
        }
        moves.emit(&mut self.core.text);
        self.leave_native_frame();
        self.core.text.emit_u32(enc::ret());
        Ok(())
    }

    pub(super) fn lower_native_frame_addr_arm64(
        &mut self,
        dst: MachineReg,
        offset: u32,
    ) -> Result<(), WasmError> {
        let dst_gp = self.map_gp_reg(dst)?;
        emit_add_sub_imm64(&mut self.core.text, dst_gp, FRAME_BASE, offset, false);
        Ok(())
    }

    pub(super) fn lower_native_thread_local_lookup_arm64(
        &mut self,
        dst: MachineReg,
        global_idx: u32,
    ) -> Result<(), WasmError> {
        let sp = abi::stack_reg();
        let dst = self.map_gp_reg(dst)?;
        let descriptor = Arm64Reg::from_raw(0);
        let keeps_registers = !self.native_ctx()?.meta.regalloc_handled_call_clobbers;
        if keeps_registers {
            let push = enc::stp_64_pre_index(descriptor, LINK_REGISTER, sp, -16);
            self.core.text.emit_u32(push);
        }
        let mut emit_at_symbol = |inst: u32, kind: RelocKind| {
            let offset = self.core.text.emit_u32(inst);
            self.core.native_relocs.push(NativeRelocPatch {
                offset,
                kind,
                target: NativeRelocTarget::ExternGlobal(global_idx),
                addend: 0,
            });
        };
        emit_at_symbol(enc::adrp_zero(descriptor), RelocKind::Arm64TlvpAdrpPage21);
        emit_at_symbol(
            enc::ldr_64_zero_offset(descriptor, descriptor),
            RelocKind::Arm64TlvpLdPageOff12,
        );
        let thunk = *self.gp_scratch.scoped_alloc();
        let text = &mut self.core.text;
        text.emit_u32(enc::ldr_64_zero_offset(thunk, descriptor));
        text.emit_u32(enc::blr(thunk));
        let address = if keeps_registers {
            text.emit_u32(enc::mov_reg_64(TEMPORARY, descriptor));
            text.emit_u32(enc::ldp_64_post_index(descriptor, LINK_REGISTER, sp, 16));
            TEMPORARY
        } else {
            descriptor
        };
        if dst != address {
            text.emit_u32(enc::mov_reg_64(dst, address));
        }
        Ok(())
    }

    pub(super) fn lower_native_extern_global_addr_arm64(
        &mut self,
        dst: MachineReg,
        global_idx: u32,
    ) -> Result<(), WasmError> {
        let dst_gp = self.map_gp_reg(dst)?;
        let is_tls = self
            .core
            .native_ctx
            .as_ref()
            .and_then(|c| c.extern_globals_tls.get(global_idx as usize).copied())
            .unwrap_or(false);
        let d = dst_gp.index() as u32;
        if is_tls && self.core.compiled.target().os == crate::target::TargetOs::Linux {
            // Linux ARM64 Initial-Exec TLS:
            //   adrp Xd, :gottprel:sym
            //   ldr  Xd, [Xd, #:gottprel_lo12:sym]
            //   mrs  X16, tpidr_el0
            //   add  Xd, X16, Xd
            let adrp_off = self.core.text.len();
            self.core.text.emit_u32(0x9000_0000 | d);
            self.core.native_relocs.push(NativeRelocPatch {
                offset: adrp_off,
                kind: RelocKind::Arm64TlsIeAdrpPage21,
                target: NativeRelocTarget::ExternGlobal(global_idx),
                addend: 0,
            });
            let ldr_off = self.core.text.len();
            self.core.text.emit_u32(0xF940_0000 | (d << 5) | d);
            self.core.native_relocs.push(NativeRelocPatch {
                offset: ldr_off,
                kind: RelocKind::Arm64TlsIeLdPageOff12,
                target: NativeRelocTarget::ExternGlobal(global_idx),
                addend: 0,
            });
            // mrs X16, TPIDR_EL0 (0xD53BD040 | 16)
            self.core.text.emit_u32(0xD53B_D040 | 16);
            // add Xd, X16, Xd (0x8B000000 | (Rm=d << 16) | (Rn=16 << 5) | Rd=d)
            self.core
                .text
                .emit_u32(0x8B00_0000 | (d << 16) | (16 << 5) | d);
            return Ok(());
        }
        let adrp_off = self.core.text.len();
        self.core.text.emit_u32(0x9000_0000 | d);
        self.core.native_relocs.push(NativeRelocPatch {
            offset: adrp_off,
            kind: RelocKind::Arm64GotAdrpPage21,
            target: NativeRelocTarget::ExternGlobal(global_idx),
            addend: 0,
        });
        let ldr_off = self.core.text.len();
        self.core.text.emit_u32(0xF940_0000 | (d << 5) | d);
        self.core.native_relocs.push(NativeRelocPatch {
            offset: ldr_off,
            kind: RelocKind::Arm64GotLdPageOff12,
            target: NativeRelocTarget::ExternGlobal(global_idx),
            addend: 0,
        });
        Ok(())
    }

    pub(super) fn lower_native_local_func_addr_arm64(
        &mut self,
        dst: MachineReg,
        func_idx: u32,
    ) -> Result<(), WasmError> {
        let dst_gp = self.map_gp_reg(dst)?;
        let adrp_off = self.core.text.len();
        // adrp Xd, sym@PAGE
        self.core
            .text
            .emit_u32(0x9000_0000 | (dst_gp.index() as u32));
        self.core.native_relocs.push(NativeRelocPatch {
            offset: adrp_off,
            kind: RelocKind::Arm64AdrpPage21,
            target: NativeRelocTarget::LocalFunc(crate::machine::machine_ir::MachineFuncId(
                func_idx,
            )),
            addend: 0,
        });
        let add_off = self.core.text.len();
        // add Xd, Xd, sym@PAGEOFF (64-bit ADD immediate, shift=0)
        self.core
            .text
            .emit_u32(0x9100_0000 | ((dst_gp.index() as u32) << 5) | (dst_gp.index() as u32));
        self.core.native_relocs.push(NativeRelocPatch {
            offset: add_off,
            kind: RelocKind::Arm64AddPageOff12,
            target: NativeRelocTarget::LocalFunc(crate::machine::machine_ir::MachineFuncId(
                func_idx,
            )),
            addend: 0,
        });
        Ok(())
    }

    pub(super) fn lower_native_memcpy_arm64(
        &mut self,
        dst_ptr: MachineValue,
        src_ptr: MachineValue,
        size: u32,
    ) -> Result<(), WasmError> {
        let dst_gp = match dst_ptr {
            MachineValue::Reg(r) => self.map_gp_reg(r)?,
            _ => return Err(WasmError::internal("NativeMemcpy dst_ptr must be a GP reg")),
        };
        let src_gp = match src_ptr {
            MachineValue::Reg(r) => self.map_gp_reg(r)?,
            _ => return Err(WasmError::internal("NativeMemcpy src_ptr must be a GP reg")),
        };
        emit_mem_copy(&mut self.core.text, src_gp, 0, dst_gp, 0, size);
        Ok(())
    }

    fn native_call_result_type(&self, call: &NativeCall<'_>) -> Result<AbiType, WasmError> {
        if call.sig_idx == NATIVE_CALL_WITHOUT_C_SIGNATURE {
            return Ok(AbiType::Void);
        }
        Ok(self.native_ctx()?.call_c_sigs[call.sig_idx as usize].ret)
    }

    fn pointer_operand(&self, value: MachineValue) -> Result<Arm64Reg, WasmError> {
        match value {
            MachineValue::Reg(reg) => self.map_gp_reg(reg),
            _ => Err(WasmError::internal(
                "pointer operand of a native call must be a GP register",
            )),
        }
    }

    fn plan_call_scratch(
        &self,
        call: &NativeCall<'_>,
        first_byte: u32,
    ) -> Result<CallScratchLayout, WasmError> {
        let mut bytes = first_byte;
        let mut reserve = |size: u32| {
            let offset = bytes;
            bytes += round16(size);
            offset
        };
        let mut stage_offsets = Vec::with_capacity(call.args.len());
        for (arg, plan) in call.args.iter().zip(&call.plan.args) {
            let in_registers = plan.copy.is_none()
                && !plan
                    .pieces
                    .iter()
                    .any(|piece| matches!(piece.place, Place::Stack(_)));
            let needs_stage = plan.is_aggregate
                && in_registers
                && (matches!(arg.0, NativeCallCArg::FrameOffset(_))
                    || plan.pieces.iter().any(|p| !is_register_sized(p.bytes)));
            stage_offsets.push(needs_stage.then(|| reserve(plan.size)));
        }
        let returns_in_registers =
            matches!(self.native_call_result_type(call)?, AbiType::Struct(_))
                && !returns_through_pointer(call.plan);
        let result_pointer = returns_in_registers.then(|| reserve(8));
        let odd_result = call.plan.result.iter().any(|p| !is_register_sized(p.bytes));
        let result_stage = (returns_in_registers && odd_result).then(|| reserve(16));
        Ok(CallScratchLayout {
            stage_offsets,
            result_pointer,
            result_stage,
            bytes: round16(bytes),
        })
    }

    fn place_call_arguments(
        &mut self,
        call: &NativeCall<'_>,
        stage_offsets: &[Option<u32>],
        stack_args: u32,
    ) -> Result<ParallelMoves, WasmError> {
        let sp = abi::stack_reg();
        let mut moves = ParallelMoves::default();
        for (i, (&(arg, storage), plan)) in call.args.iter().zip(&call.plan.args).enumerate() {
            if plan.is_aggregate {
                let pointer = match arg {
                    NativeCallCArg::Value(value) => self.pointer_operand(value)?,
                    NativeCallCArg::FrameOffset(offset) => {
                        emit_mem_gp(&mut self.core.text, true, TEMPORARY, FRAME_BASE, offset, 8);
                        TEMPORARY
                    }
                };
                self.place_struct_argument(pointer, plan, stage_offsets[i], stack_args, &mut moves);
                continue;
            }
            let &[piece] = plan.pieces.as_slice() else {
                return Err(WasmError::internal("scalar argument in several pieces"));
            };
            let source = self.scalar_argument(arg, storage)?;
            match (piece.place, source) {
                (Place::Gp(idx), ScalarSource::Gp(source)) => {
                    moves.gp(Arm64Reg::from_raw(idx), source)
                }
                (Place::Fp(idx), ScalarSource::Fp(source)) => {
                    moves.fp(Arm64FpReg::from_raw(idx), source, piece.bytes)
                }
                (Place::Stack(offset), ScalarSource::Gp(source)) => {
                    let text = &mut self.core.text;
                    let reg = match source {
                        GpSource::Register(reg, Widening::FullWord) => reg,
                        _ => {
                            source.emit(text, DATA_SCRATCH);
                            DATA_SCRATCH
                        }
                    };
                    emit_mem_gp(text, false, reg, sp, stack_args + offset, piece.bytes);
                }
                (Place::Stack(offset), ScalarSource::Fp(source)) => {
                    let text = &mut self.core.text;
                    let offset = stack_args + offset;
                    match source {
                        FpSource::Register(reg) => {
                            emit_mem_fp(text, false, reg, sp, offset, piece.bytes)
                        }
                        FpSource::Memory { base, offset: from } => {
                            emit_mem_copy(text, base, from, sp, offset, piece.bytes)
                        }
                    }
                }
                _ => {
                    return Err(WasmError::internal(
                        "argument storage does not match its C ABI register class",
                    ))
                }
            }
        }
        Ok(moves)
    }

    fn place_struct_argument(
        &mut self,
        pointer: Arm64Reg,
        plan: &Argument,
        stage: Option<u32>,
        stack_args: u32,
        moves: &mut ParallelMoves,
    ) {
        let sp = abi::stack_reg();
        let text = &mut self.core.text;
        if let Some(copy) = plan.copy {
            emit_mem_copy(text, pointer, 0, sp, stack_args + copy, plan.size);
            let address = GpSource::Address {
                base: sp,
                offset: stack_args + copy,
            };
            for piece in &plan.pieces {
                match piece.place {
                    Place::Gp(idx) => moves.gp(Arm64Reg::from_raw(idx), address),
                    Place::Stack(offset) => {
                        address.emit(text, DATA_SCRATCH);
                        emit_mem_gp(text, false, DATA_SCRATCH, sp, stack_args + offset, 8);
                    }
                    Place::Fp(_) | Place::Sret => {}
                }
            }
            return;
        }
        let base = if let Some(stage) = stage {
            emit_mem_copy(text, pointer, 0, sp, stage, plan.size);
            (sp, stage)
        } else {
            (pointer, 0)
        };
        for piece in &plan.pieces {
            let offset = base.1 + piece.offset;
            match piece.place {
                Place::Gp(idx) => moves.gp(
                    Arm64Reg::from_raw(idx),
                    GpSource::Memory {
                        base: base.0,
                        offset,
                        bytes: piece.bytes.next_power_of_two(),
                    },
                ),
                Place::Fp(idx) => moves.fp(
                    Arm64FpReg::from_raw(idx),
                    FpSource::Memory {
                        base: base.0,
                        offset,
                    },
                    piece.bytes,
                ),
                Place::Stack(to) => {
                    emit_mem_copy(text, base.0, offset, sp, stack_args + to, piece.bytes)
                }
                Place::Sret => {}
            }
        }
    }

    fn scalar_argument(
        &self,
        arg: NativeCallCArg,
        storage: MachineStorageType,
    ) -> Result<ScalarSource, WasmError> {
        let is_gp = matches!(
            storage,
            MachineStorageType::GpWord | MachineStorageType::GpI64
        );
        Ok(match arg {
            NativeCallCArg::FrameOffset(offset) if is_gp => ScalarSource::Gp(GpSource::Memory {
                base: FRAME_BASE,
                offset,
                bytes: 8,
            }),
            NativeCallCArg::FrameOffset(offset) => ScalarSource::Fp(FpSource::Memory {
                base: FRAME_BASE,
                offset,
            }),
            NativeCallCArg::Value(MachineValue::Reg(reg)) if is_gp => ScalarSource::Gp(
                GpSource::Register(self.map_gp_reg(reg)?, Widening::FullWord),
            ),
            NativeCallCArg::Value(MachineValue::Reg(reg)) => {
                ScalarSource::Fp(FpSource::Register(self.map_fp_reg(reg)?))
            }
            NativeCallCArg::Value(MachineValue::Imm64(value)) if is_gp => {
                ScalarSource::Gp(GpSource::Immediate(value))
            }
            NativeCallCArg::Value(_) => {
                return Err(WasmError::internal("unsupported native call argument"))
            }
        })
    }

    fn emit_native_branch(
        &mut self,
        target: &NativeCallCTarget,
        indirect: Option<Arm64Reg>,
        link: bool,
    ) -> Result<(), WasmError> {
        let target = match *target {
            NativeCallCTarget::LocalFunc(func) => NativeRelocTarget::LocalFunc(func),
            NativeCallCTarget::ExternFunc(func) => NativeRelocTarget::ExternFunc(func),
            NativeCallCTarget::Indirect(_) => {
                let reg = indirect
                    .ok_or_else(|| WasmError::internal("indirect native call without target"))?;
                self.core
                    .text
                    .emit_u32(if link { enc::blr(reg) } else { enc::br(reg) });
                return Ok(());
            }
        };
        let offset = self
            .core
            .text
            .emit_u32(if link { enc::bl(0) } else { enc::b(0) });
        self.core.native_relocs.push(NativeRelocPatch {
            offset,
            kind: RelocKind::Arm64Call26,
            target,
            addend: 0,
        });
        Ok(())
    }

    pub(super) fn lower_native_call_c_arm64(
        &mut self,
        target: &NativeCallCTarget,
        plan: &Plan,
        sig_idx: u32,
        args: &[(NativeCallCArg, MachineStorageType)],
        sret_dst: Option<MachineValue>,
        result: Option<(MachineReg, MachineStorageType)>,
    ) -> Result<(), WasmError> {
        let call = NativeCall {
            target,
            plan,
            sig_idx,
            args,
            sret_dst,
        };
        let sp = abi::stack_reg();
        let result_type = self.native_call_result_type(&call)?;
        let scratch = self.plan_call_scratch(&call, plan.frame)?;
        let save_volatiles = !self.native_ctx()?.meta.regalloc_handled_call_clobbers;
        let result_slot = scratch.bytes;
        let volatile_save = result_slot + 16;
        let caller_sp_slot = if save_volatiles {
            volatile_save + VOLATILE_GP_BYTES + VOLATILE_FP_BYTES
        } else {
            scratch.bytes
        };
        let realigns = plan.align > STACK_ALIGN;
        let frame = if realigns {
            (caller_sp_slot + 16).next_multiple_of(plan.align)
        } else {
            caller_sp_slot
        };
        if frame > 0 {
            emit_add_sub_imm64(&mut self.core.text, sp, sp, frame, true);
        }
        if realigns {
            let text = &mut self.core.text;
            text.emit_u32(enc::add_imm_64(ADDRESS_SCRATCH, sp, 0));
            emit_add_sub_imm64(text, DATA_SCRATCH, ADDRESS_SCRATCH, frame, false);
            text.emit_u32(enc::align_down_to_sp(ADDRESS_SCRATCH, plan.align));
            emit_mem_gp(text, false, DATA_SCRATCH, sp, caller_sp_slot, 8);
        }
        if save_volatiles {
            self.move_volatile_registers(false, volatile_save);
        }

        let sret_pointer = call
            .sret_dst
            .map(|value| self.pointer_operand(value))
            .transpose()?;
        if let (Some(offset), Some(pointer)) = (scratch.result_pointer, sret_pointer) {
            emit_mem_gp(&mut self.core.text, false, pointer, sp, offset, 8);
        }
        let mut moves = self.place_call_arguments(&call, &scratch.stage_offsets, 0)?;
        if let Some(pointer) = sret_pointer.filter(|_| returns_through_pointer(plan)) {
            moves.gp(
                STRUCT_RESULT_POINTER,
                GpSource::Register(pointer, Widening::FullWord),
            );
        }
        let indirect = self.indirect_target(target, &mut moves)?;
        moves.emit(&mut self.core.text);
        self.emit_native_branch(target, indirect, true)?;

        if let Some(pointer_offset) = scratch.result_pointer {
            let text = &mut self.core.text;
            emit_mem_gp(text, true, TEMPORARY, sp, pointer_offset, 8);
            for piece in &plan.result {
                let (base, offset, bytes) = match scratch.result_stage {
                    Some(stage) => (sp, stage, piece.bytes.next_power_of_two()),
                    None => (TEMPORARY, 0, piece.bytes),
                };
                let offset = offset + piece.offset;
                match piece.place {
                    Place::Gp(idx) => {
                        emit_mem_gp(text, false, Arm64Reg::from_raw(idx), base, offset, bytes)
                    }
                    Place::Fp(idx) => {
                        emit_mem_fp(text, false, Arm64FpReg::from_raw(idx), base, offset, bytes)
                    }
                    Place::Stack(_) | Place::Sret => {}
                }
            }
            if let (Some(stage), AbiType::Struct(id)) = (scratch.result_stage, result_type) {
                let size = self.native_ctx()?.abi_structs[id.0 as usize].size;
                emit_mem_copy(&mut self.core.text, sp, stage, TEMPORARY, 0, size);
            }
        }

        let (gp_result, fp_result) = (Arm64Reg::from_raw(0), Arm64FpReg::from_raw(0));
        if save_volatiles {
            let text = &mut self.core.text;
            match result {
                Some((_, MachineStorageType::GpWord | MachineStorageType::GpI64)) => {
                    emit_mem_gp(text, false, gp_result, sp, result_slot, 8)
                }
                Some(_) => emit_mem_fp(text, false, fp_result, sp, result_slot, 16),
                None => {}
            }
            self.move_volatile_registers(true, volatile_save);
        }
        if let Some((dst, ty)) = result {
            let mut moves = ParallelMoves::default();
            match ty {
                MachineStorageType::GpWord | MachineStorageType::GpI64 => {
                    let source = if save_volatiles {
                        GpSource::Memory {
                            base: sp,
                            offset: result_slot,
                            bytes: 8,
                        }
                    } else {
                        GpSource::Register(gp_result, Widening::FullWord)
                    };
                    let dst = self.map_gp_reg(dst)?;
                    moves.gp(dst, source);
                    moves.emit(&mut self.core.text);
                    self.widen_call_result(dst, result_type);
                }
                MachineStorageType::Fp32 | MachineStorageType::Fp64 | MachineStorageType::V128 => {
                    let source = if save_volatiles {
                        FpSource::Memory {
                            base: sp,
                            offset: result_slot,
                        }
                    } else {
                        FpSource::Register(fp_result)
                    };
                    let bytes = if ty == MachineStorageType::V128 {
                        16
                    } else {
                        8
                    };
                    moves.fp(self.map_fp_reg(dst)?, source, bytes);
                    moves.emit(&mut self.core.text);
                    if let Some(width) = ty.float_width() {
                        self.core.set_fp_reg_width(dst, width)?;
                    }
                }
            }
        }
        if realigns {
            let text = &mut self.core.text;
            emit_mem_gp(text, true, DATA_SCRATCH, sp, caller_sp_slot, 8);
            text.emit_u32(enc::add_imm_64(sp, DATA_SCRATCH, 0));
        } else if frame > 0 {
            emit_add_sub_imm64(&mut self.core.text, sp, sp, frame, false);
        }
        Ok(())
    }

    fn indirect_target(
        &self,
        target: &NativeCallCTarget,
        moves: &mut ParallelMoves,
    ) -> Result<Option<Arm64Reg>, WasmError> {
        let NativeCallCTarget::Indirect(pointer) = *target else {
            return Ok(None);
        };
        let pointer = self.pointer_operand(pointer)?;
        if !moves.writes_gp(pointer) {
            return Ok(Some(pointer));
        }
        moves.gp(TEMPORARY, GpSource::Register(pointer, Widening::FullWord));
        Ok(Some(TEMPORARY))
    }

    fn widen_call_result(&mut self, dst: Arm64Reg, result_type: AbiType) {
        let inst = match result_type {
            AbiType::I8 => enc::sxtb_64(dst, dst),
            AbiType::U8 => enc::uxtb_32(dst, dst),
            AbiType::I16 => enc::sxth_64(dst, dst),
            AbiType::U16 => enc::uxth_32(dst, dst),
            AbiType::I32 | AbiType::U32 => enc::mov_reg_32(dst, dst),
            _ => return,
        };
        self.core.text.emit_u32(inst);
    }

    fn move_volatile_registers(&mut self, load: bool, offset: u32) {
        let sp = abi::stack_reg();
        let text = &mut self.core.text;
        for (i, &index) in VOLATILE_GP.iter().enumerate() {
            let at = offset + i as u32 * 8;
            emit_mem_gp(text, load, Arm64Reg::from_raw(index), sp, at, 8);
        }
        for index in 0..32u8 {
            let at = offset + VOLATILE_GP_BYTES + u32::from(index) * 16;
            emit_mem_fp(text, load, Arm64FpReg::from_raw(index), sp, at, 16);
        }
    }

    pub(super) fn lower_native_tail_call_arm64(
        &mut self,
        target: &NativeCallCTarget,
        plan: &Plan,
        sig_idx: u32,
        args: &[(NativeCallCArg, MachineStorageType)],
    ) -> Result<(), WasmError> {
        let ctx = self.native_ctx()?;
        let sp = abi::stack_reg();
        let call = NativeCall {
            target,
            plan,
            sig_idx,
            args,
            sret_dst: None,
        };
        let scratch = self.plan_call_scratch(&call, 0)?;
        let scratch_bytes = scratch.result_pointer.unwrap_or(scratch.bytes);
        if scratch_bytes > 0 {
            emit_add_sub_imm64(&mut self.core.text, sp, sp, scratch_bytes, true);
        }
        let incoming_stack = if self.is_in_native_frame() {
            scratch_bytes + self.native_frame.total_bytes()
        } else {
            scratch_bytes
        };
        let mut moves = self.place_call_arguments(&call, &scratch.stage_offsets, incoming_stack)?;
        if returns_through_pointer(plan) {
            let offset = ctx.meta.c_abi_sret_save_offset.ok_or_else(|| {
                WasmError::internal("aggregate tail call from a function returning a scalar")
            })?;
            moves.gp(
                STRUCT_RESULT_POINTER,
                GpSource::Memory {
                    base: FRAME_BASE,
                    offset,
                    bytes: 8,
                },
            );
        }
        let indirect = match *target {
            NativeCallCTarget::Indirect(pointer) => {
                let pointer = self.pointer_operand(pointer)?;
                moves.gp(TEMPORARY, GpSource::Register(pointer, Widening::FullWord));
                Some(TEMPORARY)
            }
            _ => None,
        };
        moves.emit(&mut self.core.text);
        if scratch_bytes > 0 {
            emit_add_sub_imm64(&mut self.core.text, sp, sp, scratch_bytes, false);
        }
        self.leave_native_frame();
        self.emit_native_branch(target, indirect, false)
    }
}

enum ScalarSource {
    Gp(GpSource),
    Fp(FpSource),
}

enum IncomingParam {
    Gp(GpSource),
    Fp(FpSource, u32),
    Stack { offset: u32, bytes: u32 },
}

impl IncomingParam {
    fn gp_source(self, sp: Arm64Reg) -> Result<GpSource, WasmError> {
        match self {
            Self::Gp(source) => Ok(source),
            Self::Stack { offset, bytes } => Ok(GpSource::Memory {
                base: sp,
                offset,
                bytes,
            }),
            Self::Fp(..) => Err(WasmError::internal("integer parameter in an FP register")),
        }
    }

    fn fp_source(self, sp: Arm64Reg) -> Result<(FpSource, u32), WasmError> {
        match self {
            Self::Fp(source, bytes) => Ok((source, bytes)),
            Self::Stack { offset, bytes } => Ok((FpSource::Memory { base: sp, offset }, bytes)),
            Self::Gp(_) => Err(WasmError::internal(
                "floating-point parameter in a GP register",
            )),
        }
    }

    fn store(self, text: &mut TextEmitter, base: Arm64Reg, slot: u32) {
        match self {
            Self::Gp(GpSource::Register(reg, Widening::FullWord)) => {
                emit_mem_gp(text, false, reg, base, slot, 8)
            }
            Self::Gp(source) => {
                source.emit(text, DATA_SCRATCH);
                emit_mem_gp(text, false, DATA_SCRATCH, base, slot, 8);
            }
            Self::Fp(FpSource::Register(reg), bytes) => {
                emit_mem_fp(text, false, reg, base, slot, bytes.max(8))
            }
            Self::Fp(FpSource::Memory { base: from, offset }, bytes) => {
                emit_mem_copy(text, from, offset, base, slot, bytes)
            }
            Self::Stack { offset, bytes: 16 } => {
                emit_mem_copy(text, abi::stack_reg(), offset, base, slot, 16)
            }
            Self::Stack { offset, bytes } => {
                emit_mem_gp(text, true, DATA_SCRATCH, abi::stack_reg(), offset, bytes);
                emit_mem_gp(text, false, DATA_SCRATCH, base, slot, 8);
            }
        }
    }
}

fn returns_through_pointer(plan: &Plan) -> bool {
    plan.result.first().is_some_and(|p| p.place == Place::Sret)
}
