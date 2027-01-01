//! x86_64 SysV Native64 C-ABI prologue/epilogue, native frame/global addressing,
//! memcpy, and CallC/CallCIndirect lowering inside the shared X86_64Backend.

use crate::arch::common::types::{NativeRelocPatch, NativeRelocTarget};
use crate::collections::Vec;
use crate::error::WasmError;
use crate::machine::machine_ir::{
    MachineFloatWidth, MachineInstKind, MachineReg, MachineResultSrc, MachineReturnValue,
    MachineStorageType, MachineValue, NativeCallCArg, NativeCallCTarget, MACHINE_FP_REG,
    NATIVE_CALL_WITHOUT_C_SIGNATURE,
};
use crate::native::{Place, Plan, STACK_ALIGN};
use crate::object::RelocKind;
use crate::target::{TargetAbi, TargetOs};
use njvm_ir::AbiType;

use super::abi::{self, map_fixed_reg};
use super::backend::X86_64Backend;
use super::enc;
use super::reg::X86Reg;

const SYSV_GP_ARGS: [X86Reg; 6] = [
    X86Reg::RDI,
    X86Reg::RSI,
    X86Reg::RDX,
    X86Reg::RCX,
    X86Reg::R8,
    X86Reg::R9,
];
const WIN64_GP_ARGS: [X86Reg; 4] = [X86Reg::RCX, X86Reg::RDX, X86Reg::R8, X86Reg::R9];
const WIN64_CALLEE_SAVED_GP: [X86Reg; 8] = [
    X86Reg::RBX,
    X86Reg::RBP,
    X86Reg::RDI,
    X86Reg::RSI,
    X86Reg::R12,
    X86Reg::R13,
    X86Reg::R14,
    X86Reg::R15,
];
const WIN64_XMM_SAVE_BYTES: u32 = 10 * 16; // XMM6..XMM15
const SYSV_GP_RETS: [X86Reg; 2] = [X86Reg::RAX, X86Reg::RDX];

fn native_callee_saved_gp(abi: TargetAbi) -> &'static [X86Reg] {
    if abi == TargetAbi::Win64 {
        &WIN64_CALLEE_SAVED_GP
    } else {
        abi::callee_saved_gp_regs(abi)
    }
}

pub(super) fn native_gp_arg_regs(abi: TargetAbi) -> &'static [X86Reg] {
    if abi == TargetAbi::Win64 {
        &WIN64_GP_ARGS
    } else {
        &SYSV_GP_ARGS
    }
}

fn native_gp_arg_reg(abi: TargetAbi, idx: u8) -> X86Reg {
    native_gp_arg_regs(abi)[idx as usize]
}

fn native_sret_reg(abi: TargetAbi) -> X86Reg {
    if abi == TargetAbi::Win64 {
        X86Reg::RCX
    } else {
        X86Reg::RDI
    }
}

/// Emit a parallel move of (dst, src) XMM register pairs (128-bit MOVAPS),
/// picking a temporary XMM scratch register from `volatile_pool` that is not
/// currently live in any remaining move or already written as a final dst.
fn emit_parallel_fp_moves(
    e: &mut crate::arch::common::text_emitter::TextEmitter,
    pairs: &[(u8, u8)],
    volatile_pool: &[u8],
) {
    let mut pending: Vec<(u8, u8)> = pairs.iter().copied().filter(|(d, s)| d != s).collect();
    let mut written_dsts: u16 = 0;
    while !pending.is_empty() {
        if let Some(pos) = pending
            .iter()
            .position(|(d, _)| !pending.iter().any(|(_, s)| s == d))
        {
            let (d, s) = pending.swap_remove(pos);
            enc::movaps_rr(e, d, s);
            written_dsts |= 1u16 << d;
        } else {
            // Every remaining move is in a cycle. Pick any volatile XMM reg not in
            // remaining srcs/dsts and not already holding a finished destination.
            let mut busy = written_dsts;
            for &(d, s) in &pending {
                busy |= (1u16 << d) | (1u16 << s);
            }
            let scratch = volatile_pool
                .iter()
                .copied()
                .find(|&r| (busy & (1u16 << r)) == 0)
                .expect("free volatile XMM scratch for parallel FP move cycle");
            let (d, s) = pending[0];
            enc::movaps_rr(e, scratch, s);
            pending[0] = (d, scratch);
            for item in pending.iter_mut().skip(1) {
                if item.1 == s {
                    item.1 = scratch;
                }
            }
        }
    }
}

/// Emit a parallel move of `(dst, src)` GP register pairs using `scratch` (must not appear
/// in `dst` or `src`) to break any register cycles.
fn emit_parallel_gp_moves(
    e: &mut crate::arch::common::text_emitter::TextEmitter,
    pairs: &[(X86Reg, X86Reg)],
    scratch: X86Reg,
) {
    let mut pending: Vec<(X86Reg, X86Reg)> =
        pairs.iter().copied().filter(|(d, s)| d != s).collect();
    while !pending.is_empty() {
        if let Some(pos) = pending
            .iter()
            .position(|(d, _)| !pending.iter().any(|(_, s)| s == d))
        {
            let (d, s) = pending.swap_remove(pos);
            enc::mov_rr_64(e, d, s);
        } else {
            let (d, s) = pending[0];
            enc::mov_rr_64(e, scratch, s);
            pending[0] = (d, scratch);
            for item in pending.iter_mut().skip(1) {
                if item.1 == s {
                    item.1 = scratch;
                }
            }
        }
    }
}

fn emit_movdqu_load(
    e: &mut crate::arch::common::text_emitter::TextEmitter,
    xmm: u8,
    base: X86Reg,
    disp: i32,
) {
    e.emit_u8(0xF3);
    let r = (xmm >> 3) & 1;
    let b = if base.needs_rex_ext() { 1 } else { 0 };
    if r != 0 || b != 0 {
        e.emit_u8(0x40 | (r << 2) | b);
    }
    e.emit_u8(0x0F);
    e.emit_u8(0x6F);
    e.emit_u8(0x80 | ((xmm & 7) << 3) | base.idx3());
    if base.idx3() == 4 {
        e.emit_u8(0x24);
    }
    e.emit_bytes(&disp.to_le_bytes());
}

fn emit_movdqu_store(
    e: &mut crate::arch::common::text_emitter::TextEmitter,
    base: X86Reg,
    disp: i32,
    xmm: u8,
) {
    e.emit_u8(0xF3);
    let r = (xmm >> 3) & 1;
    let b = if base.needs_rex_ext() { 1 } else { 0 };
    if r != 0 || b != 0 {
        e.emit_u8(0x40 | (r << 2) | b);
    }
    e.emit_u8(0x0F);
    e.emit_u8(0x7F);
    e.emit_u8(0x80 | ((xmm & 7) << 3) | base.idx3());
    if base.idx3() == 4 {
        e.emit_u8(0x24);
    }
    e.emit_bytes(&disp.to_le_bytes());
}

fn emit_sub_rsp(e: &mut crate::arch::common::text_emitter::TextEmitter, bytes: u32) {
    if bytes == 0 {
        return;
    }
    if bytes <= 127 {
        enc::sub_rsp_imm8(e, bytes as u8);
    } else {
        enc::sub_rsp_imm32(e, bytes);
    }
}

fn emit_add_rsp(e: &mut crate::arch::common::text_emitter::TextEmitter, bytes: u32) {
    if bytes == 0 {
        return;
    }
    if bytes <= 127 {
        enc::add_rsp_imm8(e, bytes as u8);
    } else {
        enc::add_rsp_imm32(e, bytes);
    }
}

fn emit_mem_copy(
    e: &mut crate::arch::common::text_emitter::TextEmitter,
    src_base: X86Reg,
    src_off: i32,
    dst_base: X86Reg,
    dst_off: i32,
    bytes: u32,
    scratch: X86Reg,
) {
    let mut i = 0u32;
    while bytes - i >= 8 {
        enc::load_64(e, scratch, src_base, src_off + i as i32);
        enc::store_64(e, dst_base, dst_off + i as i32, scratch);
        i += 8;
    }
    if bytes - i >= 4 {
        enc::load_32(e, scratch, src_base, src_off + i as i32);
        enc::store_32(e, dst_base, dst_off + i as i32, scratch);
        i += 4;
    }
    if bytes - i >= 2 {
        enc::load_u16(e, scratch, src_base, src_off + i as i32);
        enc::store_16(e, dst_base, dst_off + i as i32, scratch);
        i += 2;
    }
    if bytes - i >= 1 {
        enc::load_u8(e, scratch, src_base, src_off + i as i32);
        enc::store_8(e, dst_base, dst_off + i as i32, scratch);
    }
}

fn emit_zero_extend(
    e: &mut crate::arch::common::text_emitter::TextEmitter,
    reg: X86Reg,
    bytes: u32,
) {
    match bytes {
        1 => enc::movzx_r32_r8(e, reg, reg),
        2 => enc::movzx_r32_r16(e, reg, reg),
        3 | 4 => enc::mov_rr_32(e, reg, reg),
        _ => {}
    }
}

fn round16(n: u32) -> u32 {
    (n + 15) & !15
}

fn native_frame_alloc(abi: TargetAbi, total_frame_bytes: u32, saved_gp_count: usize) -> u32 {
    let user = round16(total_frame_bytes);
    // On entry after `call`, RSP ≡ 8 (mod 16). After `saved_gp_count` 8-byte pushes,
    // RSP ≡ 0 (mod 16) iff `saved_gp_count` is odd, otherwise we need +8 bytes of alignment.
    let align_pad = if saved_gp_count % 2 == 0 { 8 } else { 0 };
    if abi == TargetAbi::Win64 {
        user + WIN64_XMM_SAVE_BYTES + align_pad
    } else {
        user + align_pad
    }
}

impl<'a> X86_64Backend<'a> {
    /// Computes the exact subset of callee-saved GP registers that must be saved/restored
    /// by this native function. Always includes `RBP` (frame pointer); on Win64 keeps the
    /// full callee-saved set; on SysV includes only callee-saved GP regs touched by entry
    /// params, block params, instruction defs/uses, or terminators.
    fn native_saved_gp_regs(&self, target_abi: TargetAbi) -> Result<Vec<X86Reg>, WasmError> {
        let all = native_callee_saved_gp(target_abi);
        if target_abi == TargetAbi::Win64 {
            return Ok(all.to_vec());
        }
        let ctx = self
            .core
            .native_ctx
            .ok_or_else(|| WasmError::internal("missing native_ctx"))?;
        let func = self.core.mir_function()?;
        let backend = self.core.compiled.backend();
        let mut used_mask: u16 = 1u16 << (X86Reg::RBP as u8);
        let mark_reg = |mreg: MachineReg, mask: &mut u16| {
            if !self.core.is_fp_reg(mreg) {
                if let Ok(xreg) = abi::map_reg_with_config(mreg, backend) {
                    *mask |= 1u16 << (xreg as u8);
                }
            }
        };
        for mp in ctx.entry_params {
            mark_reg(mp.reg, &mut used_mask);
        }
        for block in &func.program.blocks {
            for p in &block.params {
                mark_reg(p.reg, &mut used_mask);
            }
            for inst in &block.ops {
                inst.kind
                    .for_each_defined_reg(|r| mark_reg(r, &mut used_mask));
                crate::machine::peephole::helpers::visit_source_values(&inst.kind, |v| {
                    if let MachineValue::Reg(r) = *v {
                        mark_reg(r, &mut used_mask);
                    }
                });
            }
            crate::machine::peephole::helpers::visit_terminator_source_regs(
                &block.terminator,
                |r| mark_reg(r, &mut used_mask),
            );
        }
        if self.function_uses_alloca() {
            used_mask |= 1u16 << (map_fixed_reg(MACHINE_FP_REG) as u8);
        }
        let mut out = Vec::with_capacity(all.len());
        for &r in all {
            if (used_mask & (1u16 << (r as u8))) != 0 {
                out.push(r);
            }
        }
        Ok(out)
    }

    fn function_uses_alloca(&self) -> bool {
        let Ok(func) = self.core.mir_function() else {
            return false;
        };
        func.program.blocks.iter().any(|b| {
            b.ops.iter().any(|inst| {
                matches!(
                    inst.kind,
                    MachineInstKind::NativeAlloca { .. }
                        | MachineInstKind::NativeStackSave { .. }
                        | MachineInstKind::NativeStackRestore { .. }
                )
            })
        })
    }

    pub(super) fn lower_native_alloca_x64(
        &mut self,
        dst: MachineReg,
        size: MachineValue,
        align: u32,
    ) -> Result<(), WasmError> {
        let dst_reg = self.map_gp_reg(dst)?;
        let eff_align = align.max(16);
        let is_win64 = self.core.compiled.target().abi == TargetAbi::Win64;

        if is_win64 {
            let preserve_rax = dst_reg != X86Reg::RAX;
            if preserve_rax {
                enc::mov_rr_64(&mut self.core.text, X86Reg::R11, X86Reg::RAX);
            }
            match size {
                MachineValue::Reg(r) => {
                    let sr = self.map_gp_reg(r)?;
                    if sr != X86Reg::RAX {
                        enc::mov_rr_64(&mut self.core.text, X86Reg::RAX, sr);
                    }
                }
                MachineValue::Imm64(v) => enc::mov_ri_64(&mut self.core.text, X86Reg::RAX, v),
                _ => return Err(WasmError::internal("unsupported alloca size operand")),
            }
            // Round up to 16-byte multiple; if eff_align > 16, add extra alignment slack
            // so __chkstk probes every guard page touched after aligning RSP down.
            enc::add_ri_64(&mut self.core.text, X86Reg::RAX, 15);
            enc::and_ri_64(&mut self.core.text, X86Reg::RAX, -16);
            if eff_align > 16 {
                enc::add_ri_64(&mut self.core.text, X86Reg::RAX, (eff_align - 16) as i32);
            }
            enc::cmp_ri_64(&mut self.core.text, X86Reg::RAX, 4096);
            let skip_chkstk = enc::jcc_rel32(&mut self.core.text, enc::Cc::B);
            let call_off = enc::call_rel32(&mut self.core.text);
            self.core.native_relocs.push(NativeRelocPatch {
                offset: call_off,
                kind: RelocKind::X64CallRel32,
                target: NativeRelocTarget::RuntimeSymbol("__chkstk"),
                addend: -4,
            });
            let after_chkstk = self.core.text.len();
            enc::patch_rel32(&mut self.core.text, skip_chkstk, after_chkstk);

            enc::sub_rr_64(&mut self.core.text, X86Reg::RSP, X86Reg::RAX);
            if eff_align > 16 {
                enc::and_ri_64(&mut self.core.text, X86Reg::RSP, -(eff_align as i32));
            }
            if preserve_rax {
                enc::mov_rr_64(&mut self.core.text, X86Reg::RAX, X86Reg::R11);
            }
            enc::mov_rr_64(&mut self.core.text, dst_reg, X86Reg::RSP);
        } else {
            match size {
                MachineValue::Reg(r) => {
                    let sr = self.map_gp_reg(r)?;
                    enc::mov_rr_64(&mut self.core.text, X86Reg::R11, sr);
                }
                MachineValue::Imm64(v) => enc::mov_ri_64(&mut self.core.text, X86Reg::R11, v),
                _ => return Err(WasmError::internal("unsupported alloca size operand")),
            }
            enc::add_ri_64(&mut self.core.text, X86Reg::R11, 15);
            enc::and_ri_64(&mut self.core.text, X86Reg::R11, -16);
            enc::sub_rr_64(&mut self.core.text, X86Reg::RSP, X86Reg::R11);
            if eff_align > 16 {
                enc::and_ri_64(&mut self.core.text, X86Reg::RSP, -(eff_align as i32));
            }
            enc::mov_rr_64(&mut self.core.text, dst_reg, X86Reg::RSP);
        }
        Ok(())
    }

    pub(super) fn lower_native_stack_save_x64(&mut self, dst: MachineReg) -> Result<(), WasmError> {
        let dst_reg = self.map_gp_reg(dst)?;
        enc::mov_rr_64(&mut self.core.text, dst_reg, X86Reg::RSP);
        Ok(())
    }

    pub(super) fn lower_native_stack_restore_x64(
        &mut self,
        src: MachineValue,
    ) -> Result<(), WasmError> {
        match src {
            MachineValue::Reg(r) => {
                let sr = self.map_gp_reg(r)?;
                enc::mov_rr_64(&mut self.core.text, X86Reg::RSP, sr);
                Ok(())
            }
            _ => Err(WasmError::internal("unsupported stack restore operand")),
        }
    }

    pub(super) fn lower_native_prologue_x64(&mut self) -> Result<(), WasmError> {
        let ctx = self
            .core
            .native_ctx
            .ok_or_else(|| WasmError::internal("missing native_ctx in x86_64 native prologue"))?;
        let target_abi = self.core.compiled.target().abi;
        let is_win64 = target_abi == TargetAbi::Win64;
        let saved_gp = self.native_saved_gp_regs(target_abi)?;
        let alloc = native_frame_alloc(target_abi, ctx.meta.total_frame_bytes, saved_gp.len());

        for &reg in &saved_gp {
            enc::push(&mut self.core.text, reg);
        }
        emit_sub_rsp(&mut self.core.text, alloc);

        if is_win64 {
            let xmm_base = round16(ctx.meta.total_frame_bytes);
            for i in 0..10u8 {
                emit_movdqu_store(
                    &mut self.core.text,
                    X86Reg::RSP,
                    (xmm_base + u32::from(i) * 16) as i32,
                    i + 6,
                );
            }
        }

        let fp = map_fixed_reg(MACHINE_FP_REG);
        enc::mov_rr_64(&mut self.core.text, fp, X86Reg::RSP);

        let pushed_plus_ret = (saved_gp.len() as u32) * 8 + 8;
        let caller_stack_base = (alloc + pushed_plus_ret) as i32;
        let has_agg_ret =
            ctx.meta.c_abi_ret_buf_offset.is_some() || ctx.meta.c_abi_sret_save_offset.is_some();
        let has_agg_param = ctx.meta.c_abi_param_buf_offsets.iter().any(|o| o.is_some());
        let has_c_abi_agg = has_agg_ret || has_agg_param;
        let ir_param_count = usize::from(has_agg_ret) + ctx.meta.abi_plan.args.len();
        let fast_reg_prologue = !has_c_abi_agg && ir_param_count > 0 && {
            let mut cursor = 0usize;
            let mut ok = true;
            for (i, arg) in ctx.meta.abi_plan.args.iter().enumerate() {
                if arg.pieces.len() != 1 {
                    ok = false;
                    break;
                }
                let place = arg.pieces[0].place;
                if !matches!(place, Place::Gp(_) | Place::Fp(_)) {
                    ok = false;
                    break;
                }
                if ctx
                    .meta
                    .param_spill_offsets
                    .get(i)
                    .copied()
                    .flatten()
                    .is_none()
                {
                    let Some(mp) = ctx.entry_params.get(cursor) else {
                        ok = false;
                        break;
                    };
                    cursor += 1;
                    let ty_ok = match place {
                        Place::Gp(_) => {
                            matches!(
                                mp.ty,
                                MachineStorageType::GpWord | MachineStorageType::GpI64
                            )
                        }
                        Place::Fp(_) => matches!(
                            mp.ty,
                            MachineStorageType::Fp32
                                | MachineStorageType::Fp64
                                | MachineStorageType::V128
                        ),
                        _ => false,
                    };
                    if !ty_ok {
                        ok = false;
                        break;
                    }
                }
            }
            ok && cursor == ctx.entry_params.len()
        };
        if fast_reg_prologue {
            let mut gp_moves: Vec<(X86Reg, X86Reg)> = Vec::new();
            let mut fp_moves: Vec<(u8, u8)> = Vec::new();
            let mut fp_widths: Vec<(MachineReg, MachineFloatWidth)> = Vec::new();
            let mut narrow_params: Vec<(X86Reg, u32)> = Vec::new();
            let mut cursor = 0usize;
            for (i, arg) in ctx.meta.abi_plan.args.iter().enumerate() {
                let piece = arg.pieces[0];
                if let Some(spill_off) = ctx.meta.param_spill_offsets.get(i).copied().flatten() {
                    let off = spill_off as i32;
                    match piece.place {
                        Place::Gp(idx) => {
                            let src = native_gp_arg_reg(target_abi, idx);
                            emit_zero_extend(&mut self.core.text, src, piece.bytes);
                            enc::store_64(&mut self.core.text, fp, off, src);
                        }
                        Place::Fp(idx) => match piece.bytes {
                            4 => enc::movss_store(&mut self.core.text, fp, off, idx),
                            8 => enc::movsd_store(&mut self.core.text, fp, off, idx),
                            _ => emit_movdqu_store(&mut self.core.text, fp, off, idx),
                        },
                        _ => unreachable!(),
                    }
                } else {
                    let mp = ctx.entry_params[cursor];
                    cursor += 1;
                    match piece.place {
                        Place::Gp(idx) => {
                            let src = native_gp_arg_reg(target_abi, idx);
                            let dst = self.map_gp_reg(mp.reg)?;
                            gp_moves.push((dst, src));
                            if piece.bytes < 8 {
                                narrow_params.push((dst, piece.bytes));
                            }
                        }
                        Place::Fp(idx) => {
                            let dst = self.map_fp_reg(mp.reg)? as u8;
                            fp_moves.push((dst, idx));
                            match mp.ty {
                                MachineStorageType::Fp32 => {
                                    fp_widths.push((mp.reg, MachineFloatWidth::F32));
                                }
                                MachineStorageType::Fp64 => {
                                    fp_widths.push((mp.reg, MachineFloatWidth::F64));
                                }
                                _ => {}
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            }
            if !gp_moves.is_empty() {
                emit_parallel_gp_moves(&mut self.core.text, &gp_moves, X86Reg::RAX);
            }
            for (reg, bytes) in narrow_params {
                emit_zero_extend(&mut self.core.text, reg, bytes);
            }
            if !fp_moves.is_empty() {
                const ALL_XMM: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                emit_parallel_fp_moves(&mut self.core.text, &fp_moves, &ALL_XMM);
            }
            for (mreg, width) in fp_widths {
                self.core.set_fp_reg_width(mreg, width)?;
            }
        } else if ir_param_count > 0 {
            let stage_bytes = round16((ir_param_count as u32) * 16);
            emit_sub_rsp(&mut self.core.text, stage_bytes);
            let adj_caller_stack = caller_stack_base + stage_bytes as i32;

            if let Some(save_off) = ctx.meta.c_abi_sret_save_offset {
                let sret_reg = native_sret_reg(target_abi);
                enc::store_64(&mut self.core.text, fp, save_off as i32, sret_reg);
                enc::store_64(&mut self.core.text, X86Reg::RSP, 0, sret_reg);
            } else if let Some(ret_off) = ctx.meta.c_abi_ret_buf_offset {
                enc::lea_offset(&mut self.core.text, true, X86Reg::RAX, fp, ret_off as i32);
                enc::store_64(&mut self.core.text, X86Reg::RSP, 0, X86Reg::RAX);
            }

            let ir_base = usize::from(has_agg_ret);
            for (i, arg) in ctx.meta.abi_plan.args.iter().enumerate() {
                let stage_off = ((ir_base + i) as i32) * 16;
                if let Some(buf_off) = ctx.meta.c_abi_param_buf_offsets.get(i).copied().flatten() {
                    for &piece in &arg.pieces {
                        let dst_off = (buf_off + piece.offset) as i32;
                        match piece.place {
                            Place::Gp(idx) => {
                                let src = native_gp_arg_reg(target_abi, idx);
                                match piece.bytes {
                                    1 => enc::store_8(&mut self.core.text, fp, dst_off, src),
                                    2 => enc::store_16(&mut self.core.text, fp, dst_off, src),
                                    4 => enc::store_32(&mut self.core.text, fp, dst_off, src),
                                    _ => enc::store_64(&mut self.core.text, fp, dst_off, src),
                                }
                            }
                            Place::Fp(idx) => match piece.bytes {
                                4 => enc::movss_store(&mut self.core.text, fp, dst_off, idx),
                                8 => enc::movsd_store(&mut self.core.text, fp, dst_off, idx),
                                _ => emit_movdqu_store(&mut self.core.text, fp, dst_off, idx),
                            },
                            Place::Stack(off) => {
                                emit_mem_copy(
                                    &mut self.core.text,
                                    X86Reg::RSP,
                                    adj_caller_stack + off as i32,
                                    fp,
                                    dst_off,
                                    piece.bytes,
                                    X86Reg::RAX,
                                );
                            }
                            Place::Sret => {
                                enc::store_64(
                                    &mut self.core.text,
                                    fp,
                                    dst_off,
                                    native_sret_reg(target_abi),
                                );
                            }
                        }
                    }
                    enc::lea_offset(&mut self.core.text, true, X86Reg::RAX, fp, buf_off as i32);
                    enc::store_64(&mut self.core.text, X86Reg::RSP, stage_off, X86Reg::RAX);
                } else {
                    enc::xor_rr_32(&mut self.core.text, X86Reg::RAX, X86Reg::RAX);
                    enc::store_64(&mut self.core.text, X86Reg::RSP, stage_off, X86Reg::RAX);
                    enc::store_64(&mut self.core.text, X86Reg::RSP, stage_off + 8, X86Reg::RAX);
                    for &piece in &arg.pieces {
                        let dst_off = stage_off + piece.offset as i32;
                        match piece.place {
                            Place::Gp(idx) => {
                                let src = native_gp_arg_reg(target_abi, idx);
                                match piece.bytes {
                                    1 => {
                                        enc::store_8(&mut self.core.text, X86Reg::RSP, dst_off, src)
                                    }
                                    2 => enc::store_16(
                                        &mut self.core.text,
                                        X86Reg::RSP,
                                        dst_off,
                                        src,
                                    ),
                                    4 => enc::store_32(
                                        &mut self.core.text,
                                        X86Reg::RSP,
                                        dst_off,
                                        src,
                                    ),
                                    _ => enc::store_64(
                                        &mut self.core.text,
                                        X86Reg::RSP,
                                        dst_off,
                                        src,
                                    ),
                                }
                            }
                            Place::Fp(idx) => match piece.bytes {
                                4 => {
                                    enc::movss_store(&mut self.core.text, X86Reg::RSP, dst_off, idx)
                                }
                                8 => {
                                    enc::movsd_store(&mut self.core.text, X86Reg::RSP, dst_off, idx)
                                }
                                _ => emit_movdqu_store(
                                    &mut self.core.text,
                                    X86Reg::RSP,
                                    dst_off,
                                    idx,
                                ),
                            },
                            Place::Stack(off) => {
                                emit_mem_copy(
                                    &mut self.core.text,
                                    X86Reg::RSP,
                                    adj_caller_stack + off as i32,
                                    X86Reg::RSP,
                                    dst_off,
                                    piece.bytes,
                                    X86Reg::RAX,
                                );
                            }
                            Place::Sret => {
                                enc::store_64(
                                    &mut self.core.text,
                                    X86Reg::RSP,
                                    dst_off,
                                    native_sret_reg(target_abi),
                                );
                            }
                        }
                    }
                }
            }

            let mut param_cursor = 0usize;
            for i in 0..ir_param_count {
                let stage_off = (i as i32) * 16;
                if let Some(spill_off) = ctx.meta.param_spill_offsets.get(i).copied().flatten() {
                    let is_vector = i.checked_sub(ir_base).is_some_and(|arg| {
                        ctx.meta
                            .c_abi_param_buf_offsets
                            .get(arg)
                            .copied()
                            .flatten()
                            .is_none()
                            && ctx.meta.abi_plan.args[arg].size == 16
                    });
                    emit_mem_copy(
                        &mut self.core.text,
                        X86Reg::RSP,
                        stage_off,
                        fp,
                        spill_off as i32,
                        if is_vector { 16 } else { 8 },
                        X86Reg::RAX,
                    );
                } else if let Some(mparam) = ctx.entry_params.get(param_cursor) {
                    param_cursor += 1;
                    match mparam.ty {
                        MachineStorageType::GpWord | MachineStorageType::GpI64 => {
                            let dst = self.map_gp_reg(mparam.reg)?;
                            enc::load_64(&mut self.core.text, dst, X86Reg::RSP, stage_off);
                        }
                        MachineStorageType::Fp32 => {
                            let dst = self.map_fp_reg(mparam.reg)? as u8;
                            enc::movss_load(&mut self.core.text, dst, X86Reg::RSP, stage_off);
                            self.core
                                .set_fp_reg_width(mparam.reg, MachineFloatWidth::F32)?;
                        }
                        MachineStorageType::Fp64 => {
                            let dst = self.map_fp_reg(mparam.reg)? as u8;
                            enc::movsd_load(&mut self.core.text, dst, X86Reg::RSP, stage_off);
                            self.core
                                .set_fp_reg_width(mparam.reg, MachineFloatWidth::F64)?;
                        }
                        MachineStorageType::V128 => {
                            let dst = self.map_fp_reg(mparam.reg)? as u8;
                            emit_movdqu_load(&mut self.core.text, dst, X86Reg::RSP, stage_off);
                        }
                    }
                }
            }
            emit_add_rsp(&mut self.core.text, stage_bytes);
        }

        Ok(())
    }

    pub(super) fn lower_native_return_x64(
        &mut self,
        value: Option<&MachineReturnValue>,
    ) -> Result<(), WasmError> {
        let ctx = self
            .core
            .native_ctx
            .ok_or_else(|| WasmError::internal("missing native_ctx in x86_64 native return"))?;
        let target_abi = self.core.compiled.target().abi;
        let fp = map_fixed_reg(MACHINE_FP_REG);

        if let Some(val) = value {
            match val {
                MachineReturnValue::ScalarGp { src, .. } => match *src {
                    MachineResultSrc::Reg(r) => {
                        let g = self.map_gp_reg(r)?;
                        if g != X86Reg::RAX {
                            enc::mov_rr_64(&mut self.core.text, X86Reg::RAX, g);
                        }
                    }
                    MachineResultSrc::FrameSlot(slot) => {
                        enc::load_64(&mut self.core.text, X86Reg::RAX, fp, i32::from(slot.0) * 8);
                    }
                    MachineResultSrc::FrameSlotOffset { slot, byte_offset } => {
                        enc::load_64(
                            &mut self.core.text,
                            X86Reg::RAX,
                            fp,
                            i32::from(slot.0) * 8 + i32::from(byte_offset),
                        );
                    }
                },
                MachineReturnValue::ScalarFp { src, ty } => {
                    let w = ty.float_width().unwrap_or(MachineFloatWidth::F64);
                    match *src {
                        MachineResultSrc::Reg(r) => {
                            let f = self.map_fp_reg(r)? as u8;
                            if f != 0 {
                                enc::movaps_rr(&mut self.core.text, 0, f);
                            }
                        }
                        MachineResultSrc::FrameSlot(slot) => match w {
                            MachineFloatWidth::F32 => {
                                enc::movss_load(&mut self.core.text, 0, fp, i32::from(slot.0) * 8);
                            }
                            MachineFloatWidth::F64 => {
                                enc::movsd_load(&mut self.core.text, 0, fp, i32::from(slot.0) * 8);
                            }
                        },
                        MachineResultSrc::FrameSlotOffset { slot, byte_offset } => match w {
                            MachineFloatWidth::F32 => {
                                enc::movss_load(
                                    &mut self.core.text,
                                    0,
                                    fp,
                                    i32::from(slot.0) * 8 + i32::from(byte_offset),
                                );
                            }
                            MachineFloatWidth::F64 => {
                                enc::movsd_load(
                                    &mut self.core.text,
                                    0,
                                    fp,
                                    i32::from(slot.0) * 8 + i32::from(byte_offset),
                                );
                            }
                        },
                    }
                }
                MachineReturnValue::ScalarGpPair { .. } => {
                    return Err(WasmError::internal(
                        "x86_64 native return does not use GP pair",
                    ));
                }
            }
        } else if ctx.meta.signature.ret == AbiType::V128 {
            emit_movdqu_load(&mut self.core.text, 0, fp, 0);
        } else if let Some(ret_off) = ctx.meta.c_abi_ret_buf_offset {
            for &p in &ctx.meta.abi_plan.result {
                let src_off = (ret_off + p.offset) as i32;
                match p.place {
                    Place::Gp(idx) => {
                        let dst = SYSV_GP_RETS[idx as usize];
                        match p.bytes {
                            1 => enc::load_u8(&mut self.core.text, dst, fp, src_off),
                            2 => enc::load_u16(&mut self.core.text, dst, fp, src_off),
                            4 => enc::load_32(&mut self.core.text, dst, fp, src_off),
                            _ => enc::load_64(&mut self.core.text, dst, fp, src_off),
                        }
                    }
                    Place::Fp(idx) => match p.bytes {
                        4 => enc::movss_load(&mut self.core.text, idx, fp, src_off),
                        8 => enc::movsd_load(&mut self.core.text, idx, fp, src_off),
                        _ => emit_movdqu_load(&mut self.core.text, idx, fp, src_off),
                    },
                    Place::Stack(_) | Place::Sret => {}
                }
            }
        } else if let Some(save_off) = ctx.meta.c_abi_sret_save_offset {
            enc::load_64(&mut self.core.text, X86Reg::RAX, fp, save_off as i32);
        }

        self.emit_native_frame_teardown_x64()?;
        enc::ret(&mut self.core.text);
        Ok(())
    }

    fn emit_native_frame_teardown_x64(&mut self) -> Result<(), WasmError> {
        let ctx = self
            .core
            .native_ctx
            .ok_or_else(|| WasmError::internal("missing native_ctx in x86_64 epilogue"))?;
        let target_abi = self.core.compiled.target().abi;
        let saved_gp = self.native_saved_gp_regs(target_abi)?;
        let alloc = native_frame_alloc(target_abi, ctx.meta.total_frame_bytes, saved_gp.len());
        if self.function_uses_alloca() {
            let fp = map_fixed_reg(MACHINE_FP_REG);
            enc::mov_rr_64(&mut self.core.text, X86Reg::RSP, fp);
        }
        if target_abi == TargetAbi::Win64 {
            let xmm_base = round16(ctx.meta.total_frame_bytes);
            for i in 0..10u8 {
                emit_movdqu_load(
                    &mut self.core.text,
                    i + 6,
                    X86Reg::RSP,
                    (xmm_base + u32::from(i) * 16) as i32,
                );
            }
        }
        emit_add_rsp(&mut self.core.text, alloc);
        for &reg in saved_gp.iter().rev() {
            enc::pop(&mut self.core.text, reg);
        }
        Ok(())
    }

    fn emit_native_transfer_x64(&mut self, target: &NativeCallCTarget, is_tail: bool) {
        let text = &mut self.core.text;
        let target = match *target {
            NativeCallCTarget::Indirect(_) if is_tail => {
                return enc::jmp_reg(text, X86Reg::R11);
            }
            NativeCallCTarget::Indirect(_) => return enc::call_reg(text, X86Reg::R11),
            NativeCallCTarget::LocalFunc(func) => NativeRelocTarget::LocalFunc(func),
            NativeCallCTarget::ExternFunc(func) => NativeRelocTarget::ExternFunc(func),
        };
        let offset = if is_tail {
            enc::jmp_rel32(text)
        } else {
            enc::call_rel32(text)
        };
        self.core.native_relocs.push(NativeRelocPatch {
            offset,
            kind: RelocKind::X64CallRel32,
            target,
            addend: -4,
        });
    }

    pub(super) fn lower_native_frame_addr_x64(
        &mut self,
        dst: MachineReg,
        offset: u32,
    ) -> Result<(), WasmError> {
        let dst_gp = self.map_gp_reg(dst)?;
        let fp = map_fixed_reg(MACHINE_FP_REG);
        enc::lea_offset(&mut self.core.text, true, dst_gp, fp, offset as i32);
        Ok(())
    }

    pub(super) fn lower_native_extern_global_addr_x64(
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
        let rex = 0x48 | if dst_gp.needs_rex_ext() { 0x04 } else { 0 };
        if is_tls && self.core.compiled.target().os == TargetOs::Linux {
            // mov dst, QWORD PTR fs:[0]
            self.core.text.emit_u8(0x64); // FS segment override
            self.core.text.emit_u8(rex);
            self.core.text.emit_u8(0x8B);
            self.core.text.emit_u8(0x04 | (dst_gp.idx3() << 3));
            self.core.text.emit_u8(0x25); // SIB: disp32 absolute
            self.core.text.emit_bytes(&0i32.to_le_bytes());
            // add dst, QWORD PTR [rip + sym@GOTTPOFF]
            self.core.text.emit_u8(rex);
            self.core.text.emit_u8(0x03);
            self.core.text.emit_u8(0x05 | (dst_gp.idx3() << 3));
            let reloc_off = self.core.text.len();
            self.core.text.emit_bytes(&0i32.to_le_bytes());
            self.core.native_relocs.push(NativeRelocPatch {
                offset: reloc_off,
                kind: RelocKind::X64GotTpOff32,
                target: NativeRelocTarget::ExternGlobal(global_idx),
                addend: -4,
            });
            return Ok(());
        }
        let is_windows = self.core.compiled.target().os == TargetOs::Windows;
        self.core.text.emit_u8(rex);
        // Windows PE/COFF uses direct RIP-relative LEA (IMAGE_REL_AMD64_REL32),
        // while ELF/Mach-O PIC uses GOT-slot load (MOV via GOTPCREL).
        self.core.text.emit_u8(if is_windows { 0x8D } else { 0x8B });
        self.core.text.emit_u8(0x05 | (dst_gp.idx3() << 3));
        let reloc_off = self.core.text.len();
        self.core.text.emit_bytes(&0i32.to_le_bytes());
        self.core.native_relocs.push(NativeRelocPatch {
            offset: reloc_off,
            kind: if is_windows {
                RelocKind::X64PcRel32
            } else {
                RelocKind::X64GotPcRel32
            },
            target: NativeRelocTarget::ExternGlobal(global_idx),
            addend: -4,
        });
        Ok(())
    }

    pub(super) fn lower_native_local_func_addr_x64(
        &mut self,
        dst: MachineReg,
        func_idx: u32,
    ) -> Result<(), WasmError> {
        let dst_gp = self.map_gp_reg(dst)?;
        let rex = 0x48 | if dst_gp.needs_rex_ext() { 0x04 } else { 0 };
        self.core.text.emit_u8(rex);
        // lea dst, [rip + disp32]
        self.core.text.emit_u8(0x8D);
        self.core.text.emit_u8(0x05 | (dst_gp.idx3() << 3));
        let reloc_off = self.core.text.len();
        self.core.text.emit_bytes(&0i32.to_le_bytes());
        self.core.native_relocs.push(NativeRelocPatch {
            offset: reloc_off,
            kind: RelocKind::X64PcRel32,
            target: NativeRelocTarget::LocalFunc(crate::machine::machine_ir::MachineFuncId(
                func_idx,
            )),
            addend: -4,
        });
        Ok(())
    }

    pub(super) fn lower_native_memcpy_x64(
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
        emit_mem_copy(&mut self.core.text, src_gp, 0, dst_gp, 0, size, X86Reg::RAX);
        Ok(())
    }

    pub(super) fn lower_native_call_c_x64(
        &mut self,
        target: &NativeCallCTarget,
        plan: &Plan,
        sig_idx: u32,
        args: &[(NativeCallCArg, MachineStorageType)],
        sret_dst: Option<MachineValue>,
        result: Option<(MachineReg, MachineStorageType)>,
        is_tail: bool,
    ) -> Result<(), WasmError> {
        let ctx = self
            .core
            .native_ctx
            .ok_or_else(|| WasmError::internal("missing native_ctx in x86_64 NativeCallC"))?;
        let target_abi = self.core.compiled.target().abi;

        let (param_abi_types, ret_abi_type): (&[AbiType], AbiType) =
            if sig_idx == NATIVE_CALL_WITHOUT_C_SIGNATURE {
                (&[], AbiType::Void)
            } else {
                let sig = ctx.call_c_sigs.get(sig_idx as usize).ok_or_else(|| {
                    WasmError::internal("unknown CallC sig_idx in x86_64 backend")
                })?;
                (&sig.params, sig.ret)
            };

        const VOLATILE_GP: [X86Reg; 7] = [
            X86Reg::RSI,
            X86Reg::RDI,
            X86Reg::R8,
            X86Reg::R9,
            X86Reg::R10,
            X86Reg::RCX,
            X86Reg::R11,
        ];
        let save_volatiles = !ctx.meta.regalloc_handled_call_clobbers;
        let hidden_sret = plan.result.first().is_some_and(|p| p.place == Place::Sret);

        // Fast path: direct register-to-register call without stack staging when regalloc2
        // handled call clobbers, no stack args/sret/variadics/structs, and scalar/void return.
        let fast_reg_call = !save_volatiles
            && plan.frame == 0
            && sret_dst.is_none()
            && !hidden_sret
            && plan.xmm.is_none()
            && match target {
                NativeCallCTarget::LocalFunc(_) | NativeCallCTarget::ExternFunc(_) => true,
                NativeCallCTarget::Indirect(MachineValue::Reg(_)) => true,
                NativeCallCTarget::Indirect(_) => false,
            }
            && args.len() == plan.args.len()
            && args
                .iter()
                .zip(plan.args.iter())
                .enumerate()
                .all(|(i, ((src, st), a))| {
                    !param_abi_types
                        .get(i)
                        .is_some_and(|t| matches!(t, AbiType::Struct(_)))
                        && a.pieces.len() == 1
                        && match (src, st, a.pieces[0].place) {
                            (
                                NativeCallCArg::Value(
                                    MachineValue::Reg(_) | MachineValue::Imm64(_),
                                ),
                                MachineStorageType::GpWord | MachineStorageType::GpI64,
                                Place::Gp(_),
                            ) => true,
                            (
                                NativeCallCArg::Value(MachineValue::Reg(_)),
                                MachineStorageType::Fp32
                                | MachineStorageType::Fp64
                                | MachineStorageType::V128,
                                Place::Fp(_),
                            ) => true,
                            _ => false,
                        }
                })
            && match result {
                None => true,
                Some((_, MachineStorageType::GpWord | MachineStorageType::GpI64)) => {
                    plan.result.len() == 1 && matches!(plan.result[0].place, Place::Gp(0))
                }
                Some((
                    _,
                    MachineStorageType::Fp32 | MachineStorageType::Fp64 | MachineStorageType::V128,
                )) => plan.result.len() == 1 && matches!(plan.result[0].place, Place::Fp(0)),
            };

        if fast_reg_call {
            let mut gp_moves: Vec<(X86Reg, X86Reg)> = Vec::with_capacity(args.len() + 1);
            let mut gp_imms: Vec<(X86Reg, u64)> = Vec::new();
            let mut fp_moves: Vec<(u8, u8)> = Vec::new();
            if let NativeCallCTarget::Indirect(MachineValue::Reg(r)) = *target {
                let callee_reg = self.map_gp_reg(r)?;
                // R11 is volatile internal scratch (never a SysV/Win64 arg reg).
                gp_moves.push((X86Reg::R11, callee_reg));
            }
            for ((src, _), a) in args.iter().zip(plan.args.iter()) {
                match (src, a.pieces[0].place) {
                    (NativeCallCArg::Value(MachineValue::Reg(r)), Place::Gp(idx)) => {
                        let src_reg = self.map_gp_reg(*r)?;
                        let dst_reg = native_gp_arg_reg(target_abi, idx);
                        gp_moves.push((dst_reg, src_reg));
                    }
                    (NativeCallCArg::Value(MachineValue::Imm64(imm)), Place::Gp(idx)) => {
                        let dst_reg = native_gp_arg_reg(target_abi, idx);
                        gp_imms.push((dst_reg, *imm));
                    }
                    (NativeCallCArg::Value(MachineValue::Reg(r)), Place::Fp(idx)) => {
                        let src_xmm = self.map_fp_reg(*r)? as u8;
                        fp_moves.push((idx, src_xmm));
                    }
                    _ => unreachable!(),
                }
            }
            if !gp_moves.is_empty() {
                emit_parallel_gp_moves(&mut self.core.text, &gp_moves, X86Reg::RAX);
            }
            for (dst_reg, imm) in gp_imms {
                enc::mov_ri_64(&mut self.core.text, dst_reg, imm);
            }
            if !fp_moves.is_empty() {
                const SYSV_VOLATILE_XMM: [u8; 16] =
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
                const WIN64_VOLATILE_XMM: [u8; 6] = [0, 1, 2, 3, 4, 5];
                let pool: &[u8] = if target_abi == TargetAbi::Win64 {
                    &WIN64_VOLATILE_XMM
                } else {
                    &SYSV_VOLATILE_XMM
                };
                emit_parallel_fp_moves(&mut self.core.text, &fp_moves, pool);
            }
            if is_tail {
                self.emit_native_frame_teardown_x64()?;
            }
            self.emit_native_transfer_x64(target, is_tail);
            if is_tail {
                return Ok(());
            }
            if let Some((dst_mreg, dst_ty)) = result {
                match dst_ty {
                    MachineStorageType::GpWord | MachineStorageType::GpI64 => {
                        let dst_reg = self.map_gp_reg(dst_mreg)?;
                        match ret_abi_type {
                            AbiType::I8 => {
                                enc::movsx_r64_r8(&mut self.core.text, dst_reg, X86Reg::RAX)
                            }
                            AbiType::U8 => {
                                enc::movzx_r32_r8(&mut self.core.text, dst_reg, X86Reg::RAX)
                            }
                            AbiType::I16 => {
                                enc::movsx_r64_r16(&mut self.core.text, dst_reg, X86Reg::RAX)
                            }
                            AbiType::U16 => {
                                enc::movzx_r32_r16(&mut self.core.text, dst_reg, X86Reg::RAX)
                            }
                            AbiType::I32 | AbiType::U32 => {
                                enc::mov_rr_32(&mut self.core.text, dst_reg, X86Reg::RAX);
                            }
                            _ => {
                                if dst_reg != X86Reg::RAX {
                                    enc::mov_rr_64(&mut self.core.text, dst_reg, X86Reg::RAX);
                                }
                            }
                        }
                    }
                    MachineStorageType::Fp32 => {
                        let dst_xmm = self.map_fp_reg(dst_mreg)? as u8;
                        if dst_xmm != 0 {
                            enc::movaps_rr(&mut self.core.text, dst_xmm, 0);
                        }
                        self.core
                            .set_fp_reg_width(dst_mreg, MachineFloatWidth::F32)?;
                    }
                    MachineStorageType::Fp64 => {
                        let dst_xmm = self.map_fp_reg(dst_mreg)? as u8;
                        if dst_xmm != 0 {
                            enc::movaps_rr(&mut self.core.text, dst_xmm, 0);
                        }
                        self.core
                            .set_fp_reg_width(dst_mreg, MachineFloatWidth::F64)?;
                    }
                    MachineStorageType::V128 => {
                        let dst_xmm = self.map_fp_reg(dst_mreg)? as u8;
                        if dst_xmm != 0 {
                            enc::movaps_rr(&mut self.core.text, dst_xmm, 0);
                        }
                    }
                }
            }
            return Ok(());
        }

        let save_gp_bytes: u32 = if save_volatiles { 64 } else { 0 };
        let save_fp_bytes: u32 = if save_volatiles { 14 * 16 } else { 0 };

        let out_stack = plan.frame;
        let result_off = out_stack;
        let sret_off = result_off + 64;
        let target_off = sret_off + 16;
        let caller_rsp_off = target_off + 8;
        let save_gp_off = target_off + 16;
        let save_fp_off = save_gp_off + save_gp_bytes;
        let mut frame = save_fp_off + save_fp_bytes;

        let mut arg_slots = Vec::with_capacity(plan.args.len());
        for a in &plan.args {
            arg_slots.push(frame);
            frame = frame
                .checked_add(if a.copy.is_some() {
                    16
                } else {
                    round16(a.size.max(16))
                })
                .ok_or_else(|| WasmError::internal("x86_64 NativeCallC frame overflow"))?;
        }
        frame = frame.next_multiple_of(plan.align);

        let realigns = plan.align > STACK_ALIGN;
        if realigns {
            enc::mov_rr_64(&mut self.core.text, X86Reg::RAX, X86Reg::RSP);
        }
        emit_sub_rsp(&mut self.core.text, frame);
        if realigns {
            enc::and_ri_64(&mut self.core.text, X86Reg::RSP, -(plan.align as i32));
            enc::store_64(
                &mut self.core.text,
                X86Reg::RSP,
                caller_rsp_off as i32,
                X86Reg::RAX,
            );
        }

        if save_volatiles {
            for (i, &g) in VOLATILE_GP.iter().enumerate() {
                enc::store_64(
                    &mut self.core.text,
                    X86Reg::RSP,
                    (save_gp_off + (i as u32) * 8) as i32,
                    g,
                );
            }
            for i in 0..14u8 {
                emit_movdqu_store(
                    &mut self.core.text,
                    X86Reg::RSP,
                    (save_fp_off + u32::from(i) * 16) as i32,
                    i + 2,
                );
            }
        }

        if let NativeCallCTarget::Indirect(ptr_val) = target {
            let reg = match *ptr_val {
                MachineValue::Reg(r) => self.map_gp_reg(r)?,
                _ => return Err(WasmError::internal("indirect CallC target must be GP reg")),
            };
            enc::store_64(&mut self.core.text, X86Reg::RSP, target_off as i32, reg);
        }
        if let Some(sret_val) = sret_dst {
            let reg = match sret_val {
                MachineValue::Reg(r) => self.map_gp_reg(r)?,
                _ => return Err(WasmError::internal("CallC sret_dst must be GP reg")),
            };
            enc::store_64(&mut self.core.text, X86Reg::RSP, sret_off as i32, reg);
        }

        let fp = map_fixed_reg(MACHINE_FP_REG);
        for (i, ((arg_src, storage), a)) in args.iter().zip(plan.args.iter()).enumerate() {
            let slot_off = arg_slots[i] as i32;
            let is_struct = param_abi_types
                .get(i)
                .is_some_and(|t| matches!(t, AbiType::Struct(_)));
            match *arg_src {
                NativeCallCArg::FrameOffset(frame_off) => {
                    if is_struct {
                        enc::load_64(&mut self.core.text, X86Reg::RDX, fp, frame_off as i32);
                        let copy_dst = a.copy.map_or(slot_off, |c| c as i32);
                        emit_mem_copy(
                            &mut self.core.text,
                            X86Reg::RDX,
                            0,
                            X86Reg::RSP,
                            copy_dst,
                            a.size,
                            X86Reg::RAX,
                        );
                        if let Some(c) = a.copy {
                            enc::lea_offset(
                                &mut self.core.text,
                                true,
                                X86Reg::RAX,
                                X86Reg::RSP,
                                c as i32,
                            );
                            enc::store_64(&mut self.core.text, X86Reg::RSP, slot_off, X86Reg::RAX);
                        }
                    } else {
                        emit_mem_copy(
                            &mut self.core.text,
                            fp,
                            frame_off as i32,
                            X86Reg::RSP,
                            slot_off,
                            16,
                            X86Reg::RAX,
                        );
                    }
                }
                NativeCallCArg::Value(val) => {
                    if is_struct {
                        let src_ptr = match val {
                            MachineValue::Reg(r) => self.map_gp_reg(r)?,
                            _ => {
                                return Err(WasmError::internal(
                                    "CallC struct arg must be pointer reg",
                                ))
                            }
                        };
                        let copy_dst = a.copy.map_or(slot_off, |c| c as i32);
                        emit_mem_copy(
                            &mut self.core.text,
                            src_ptr,
                            0,
                            X86Reg::RSP,
                            copy_dst,
                            a.size,
                            X86Reg::RAX,
                        );
                        if let Some(c) = a.copy {
                            enc::lea_offset(
                                &mut self.core.text,
                                true,
                                X86Reg::RAX,
                                X86Reg::RSP,
                                c as i32,
                            );
                            enc::store_64(&mut self.core.text, X86Reg::RSP, slot_off, X86Reg::RAX);
                        }
                    } else {
                        match val {
                            MachineValue::Reg(r) => match storage {
                                MachineStorageType::GpWord | MachineStorageType::GpI64 => {
                                    let g = self.map_gp_reg(r)?;
                                    enc::store_64(&mut self.core.text, X86Reg::RSP, slot_off, g);
                                }
                                MachineStorageType::Fp32 => {
                                    let f = self.map_fp_reg(r)? as u8;
                                    enc::movss_store(&mut self.core.text, X86Reg::RSP, slot_off, f);
                                }
                                MachineStorageType::Fp64 => {
                                    let f = self.map_fp_reg(r)? as u8;
                                    enc::movsd_store(&mut self.core.text, X86Reg::RSP, slot_off, f);
                                }
                                MachineStorageType::V128 => {
                                    let f = self.map_fp_reg(r)? as u8;
                                    emit_movdqu_store(
                                        &mut self.core.text,
                                        X86Reg::RSP,
                                        slot_off,
                                        f,
                                    );
                                }
                            },
                            MachineValue::Imm64(imm) => {
                                enc::mov_ri_64(&mut self.core.text, X86Reg::RAX, imm);
                                enc::store_64(
                                    &mut self.core.text,
                                    X86Reg::RSP,
                                    slot_off,
                                    X86Reg::RAX,
                                );
                            }
                            MachineValue::ReservedReg(_) => {
                                return Err(WasmError::internal("CallC arg cannot be ReservedReg"));
                            }
                        }
                    }
                }
            }
        }

        if hidden_sret {
            let (base, offset) = match ctx.meta.c_abi_sret_save_offset {
                Some(incoming) if is_tail => (fp, incoming),
                _ => (X86Reg::RSP, sret_off),
            };
            enc::load_64(
                &mut self.core.text,
                native_sret_reg(target_abi),
                base,
                offset as i32,
            );
        }
        let stack_args_base = if is_tail {
            let saved_gp = self.native_saved_gp_regs(target_abi)?.len();
            let alloc = native_frame_alloc(target_abi, ctx.meta.total_frame_bytes, saved_gp);
            frame + alloc + saved_gp as u32 * 8 + 8
        } else {
            0
        };
        for (a, &slot) in plan.args.iter().zip(arg_slots.iter()) {
            for &p in &a.pieces {
                let src_off = (slot + p.offset) as i32;
                match p.place {
                    Place::Gp(idx) => {
                        let dst = native_gp_arg_reg(target_abi, idx);
                        match p.bytes {
                            1 => enc::load_u8(&mut self.core.text, dst, X86Reg::RSP, src_off),
                            2 => enc::load_u16(&mut self.core.text, dst, X86Reg::RSP, src_off),
                            4 => enc::load_32(&mut self.core.text, dst, X86Reg::RSP, src_off),
                            _ => enc::load_64(&mut self.core.text, dst, X86Reg::RSP, src_off),
                        }
                    }
                    Place::Fp(idx) => match p.bytes {
                        4 => enc::movss_load(&mut self.core.text, idx, X86Reg::RSP, src_off),
                        8 => enc::movsd_load(&mut self.core.text, idx, X86Reg::RSP, src_off),
                        _ => emit_movdqu_load(&mut self.core.text, idx, X86Reg::RSP, src_off),
                    },
                    Place::Stack(off) => {
                        emit_mem_copy(
                            &mut self.core.text,
                            X86Reg::RSP,
                            src_off,
                            X86Reg::RSP,
                            (stack_args_base + off) as i32,
                            p.bytes,
                            X86Reg::RAX,
                        );
                    }
                    Place::Sret => {
                        enc::load_64(
                            &mut self.core.text,
                            native_sret_reg(target_abi),
                            X86Reg::RSP,
                            src_off,
                        );
                    }
                }
            }
        }

        if let Some(xmm_count) = plan.xmm {
            self.core.text.emit_u8(0xB0);
            self.core.text.emit_u8(xmm_count);
        }
        if let NativeCallCTarget::Indirect(_) = target {
            enc::load_64(
                &mut self.core.text,
                X86Reg::R11,
                X86Reg::RSP,
                target_off as i32,
            );
        }
        if is_tail {
            emit_add_rsp(&mut self.core.text, frame);
            self.emit_native_frame_teardown_x64()?;
        }
        self.emit_native_transfer_x64(target, is_tail);
        if is_tail {
            return Ok(());
        }

        if !hidden_sret {
            for &p in &plan.result {
                let dst_off = (result_off + p.offset) as i32;
                match p.place {
                    Place::Gp(idx) => {
                        let src = SYSV_GP_RETS[idx as usize];
                        match p.bytes {
                            1 => enc::store_8(&mut self.core.text, X86Reg::RSP, dst_off, src),
                            2 => enc::store_16(&mut self.core.text, X86Reg::RSP, dst_off, src),
                            4 => enc::store_32(&mut self.core.text, X86Reg::RSP, dst_off, src),
                            _ => enc::store_64(&mut self.core.text, X86Reg::RSP, dst_off, src),
                        }
                    }
                    Place::Fp(idx) => match p.bytes {
                        4 => enc::movss_store(&mut self.core.text, X86Reg::RSP, dst_off, idx),
                        8 => enc::movsd_store(&mut self.core.text, X86Reg::RSP, dst_off, idx),
                        _ => emit_movdqu_store(&mut self.core.text, X86Reg::RSP, dst_off, idx),
                    },
                    Place::Stack(_) | Place::Sret => {}
                }
            }
            if let AbiType::Struct(sid) = ret_abi_type {
                let sz = ctx.abi_structs[sid.0 as usize].size;
                enc::load_64(
                    &mut self.core.text,
                    X86Reg::R10,
                    X86Reg::RSP,
                    sret_off as i32,
                );
                emit_mem_copy(
                    &mut self.core.text,
                    X86Reg::RSP,
                    result_off as i32,
                    X86Reg::R10,
                    0,
                    sz,
                    X86Reg::RAX,
                );
            }
        }

        if save_volatiles {
            for (i, &g) in VOLATILE_GP.iter().enumerate() {
                enc::load_64(
                    &mut self.core.text,
                    g,
                    X86Reg::RSP,
                    (save_gp_off + (i as u32) * 8) as i32,
                );
            }
            for i in 0..14u8 {
                emit_movdqu_load(
                    &mut self.core.text,
                    i + 2,
                    X86Reg::RSP,
                    (save_fp_off + u32::from(i) * 16) as i32,
                );
            }
        }

        if let Some((dst_reg, dst_ty)) = result {
            match dst_ty {
                MachineStorageType::GpWord | MachineStorageType::GpI64 => {
                    let g = self.map_gp_reg(dst_reg)?;
                    match ret_abi_type {
                        AbiType::I8 => {
                            enc::load_s8_64(&mut self.core.text, g, X86Reg::RSP, result_off as i32)
                        }
                        AbiType::U8 => {
                            enc::load_u8(&mut self.core.text, g, X86Reg::RSP, result_off as i32)
                        }
                        AbiType::I16 => {
                            enc::load_s16_64(&mut self.core.text, g, X86Reg::RSP, result_off as i32)
                        }
                        AbiType::U16 => {
                            enc::load_u16(&mut self.core.text, g, X86Reg::RSP, result_off as i32)
                        }
                        AbiType::I32 | AbiType::U32 => {
                            enc::load_32(&mut self.core.text, g, X86Reg::RSP, result_off as i32)
                        }
                        _ if plan.result.iter().all(|piece| piece.bytes == 4) => {
                            enc::load_32(&mut self.core.text, g, X86Reg::RSP, result_off as i32)
                        }
                        _ => enc::load_64(&mut self.core.text, g, X86Reg::RSP, result_off as i32),
                    }
                }
                MachineStorageType::Fp32 => {
                    let f = self.map_fp_reg(dst_reg)? as u8;
                    enc::movss_load(&mut self.core.text, f, X86Reg::RSP, result_off as i32);
                    self.core
                        .set_fp_reg_width(dst_reg, MachineFloatWidth::F32)?;
                }
                MachineStorageType::Fp64 => {
                    let f = self.map_fp_reg(dst_reg)? as u8;
                    enc::movsd_load(&mut self.core.text, f, X86Reg::RSP, result_off as i32);
                    self.core
                        .set_fp_reg_width(dst_reg, MachineFloatWidth::F64)?;
                }
                MachineStorageType::V128 => {
                    let f = self.map_fp_reg(dst_reg)? as u8;
                    emit_movdqu_load(&mut self.core.text, f, X86Reg::RSP, result_off as i32);
                }
            }
        }

        if realigns {
            enc::load_64(
                &mut self.core.text,
                X86Reg::RSP,
                X86Reg::RSP,
                caller_rsp_off as i32,
            );
        } else {
            emit_add_rsp(&mut self.core.text, frame);
        }
        Ok(())
    }
}
