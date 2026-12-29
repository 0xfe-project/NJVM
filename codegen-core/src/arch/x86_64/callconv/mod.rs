//! Runtime x86_64 C calling convention dispatch (System V AMD64 vs Win64).

use crate::target::TargetAbi;

use super::backend::X86_64Backend;
use super::reg::X86Reg;

pub(super) mod sysv;
pub(super) mod win64;

pub(in crate::arch::x86_64) const C_RET0: X86Reg = X86Reg::RAX;

#[inline]
pub(in crate::arch::x86_64) const fn c_arg0(abi: TargetAbi) -> X86Reg {
    match abi {
        TargetAbi::Win64 => win64::C_ARG0,
        _ => sysv::C_ARG0,
    }
}

#[inline]
pub(in crate::arch::x86_64) const fn c_arg1(abi: TargetAbi) -> X86Reg {
    match abi {
        TargetAbi::Win64 => win64::C_ARG1,
        _ => sysv::C_ARG1,
    }
}

#[inline]
pub(in crate::arch::x86_64) const fn c_arg2(abi: TargetAbi) -> X86Reg {
    match abi {
        TargetAbi::Win64 => win64::C_ARG2,
        _ => sysv::C_ARG2,
    }
}

#[inline]
pub(in crate::arch::x86_64) const fn callee_saved_gp(abi: TargetAbi) -> &'static [X86Reg] {
    match abi {
        TargetAbi::Win64 => win64::CALLEE_SAVED_GP,
        _ => sysv::CALLEE_SAVED_GP,
    }
}

#[inline]
pub(in crate::arch::x86_64) const fn callee_saved_xmm(abi: TargetAbi) -> &'static [u32] {
    match abi {
        TargetAbi::Win64 => win64::CALLEE_SAVED_XMM,
        _ => sysv::CALLEE_SAVED_XMM,
    }
}

#[inline]
pub(in crate::arch::x86_64) const fn call_shadow_bytes(abi: TargetAbi) -> u32 {
    match abi {
        TargetAbi::Win64 => win64::CALL_SHADOW_BYTES,
        _ => sysv::CALL_SHADOW_BYTES,
    }
}

#[inline]
pub(in crate::arch::x86_64) const fn stack_padding(abi: TargetAbi) -> u32 {
    match abi {
        TargetAbi::Win64 => win64::STACK_PADDING,
        _ => sysv::STACK_PADDING,
    }
}

#[inline]
pub(in crate::arch::x86_64) fn emit_prologue_extra(backend: &mut X86_64Backend) {
    match backend.core.compiled.target().abi {
        TargetAbi::Win64 => win64::emit_prologue_extra(backend),
        _ => sysv::emit_prologue_extra(backend),
    }
}

#[inline]
pub(in crate::arch::x86_64) fn emit_epilogue_extra(backend: &mut X86_64Backend) {
    match backend.core.compiled.target().abi {
        TargetAbi::Win64 => win64::emit_epilogue_extra(backend),
        _ => sysv::emit_epilogue_extra(backend),
    }
}
