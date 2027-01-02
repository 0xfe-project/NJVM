//! Wasm32 linear-memory embedding of GPU kernels compiled to WGSL.
//!
//! When `Module::gpu_kernels` is non-empty and the `gpu` feature is enabled,
//! [`embed_gpu_kernels`] turns an input NJVM-IR `Module` into a plain Wasm32
//! Host module ready for the ordinary `njvm::wasm` pipeline (`super::emit_checked`):
//!
//! 1. Every kernel is compiled to UTF-8 WGSL via `njvm::wgsl::emit_kernel_wgsl`
//!    (NUL-terminated).
//! 2. The module is sliced into a Host-only copy via `crate::gpu_embed::slice_host_module`
//!    (device function bodies become `Op::Unreachable`, indices preserved;
//!    `gpu_kernels`/`gpu_shared_vars` cleared).
//! 3. For each kernel an 8-byte-aligned `40B njvm_gpu_desc_t + WGSL` byte block
//!    (format = `NJVM_GPU_FORMAT_WGSL`) is appended to the Host module as its own
//!    Active Data Segment in linear memory 0, placed so it never overlaps static
//!    data, BSS, stack, or heap:
//!    - If an exported `__heap_base` global is present, blocks are placed at or
//!      above `max(static_data_end, stack_top, __heap_base, 16)` and `__heap_base`
//!      is raised (16-byte aligned) past the embedded blocks.
//!    - Otherwise, if `Module::stack_pointer` is present (e.g. WCC's Wasm32
//!      layout where initial heap occupies `[stack_top, memory.min * 65536)`),
//!      blocks are placed at `max(static_data_end, stack_top, memory0.min * 65536, 16)`
//!      so static data, BSS, stack, initial heap, and `sbrk()` never overlap them.
//!    - Otherwise (minimal Wasm32 module without stack/heap metadata), blocks are
//!      placed at `max(static_data_end, 16)` (never NULL address 0).
//!
//!    In all cases, memory 0's `min` (and `max`, if tighter) is raised to cover
//!    the embedded segments.
//! 4. Every `Expr::ExternGlobalAddr` naming `__njvm_gpu_desc_<kernel>` or
//!    `__njvm_gpu_blob_<kernel>` in `Module::extern_globals` is rewritten in
//!    place to `Expr::Const { ty: Type::Ptr, val: ConstVal::I32(<addr>) }`, and
//!    matching `Module::data_relocs` (`DataRelocTarget::ExternSymbol`) are
//!    patched into their Active Data Segments as 32-bit little-endian addresses.
//! 5. `njvm_gpu_*` calls are untouched `Op::CallC`/`Expr::CallC` against
//!    `Module::extern_funcs`; the existing `call_c` pass lowers them to standard
//!    `env.njvm_gpu_*` imports.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use njvm_gpu_lower::{lower_module_to_gpu, verify_gpu_module, GpuKernelFn, LowerOptions};
use njvm_ir::{
    ConstVal, DataRelocTarget, DataSegment, ExportKind, Expr, ImportKind, InitExpr, MemoryType,
    Module, Op, SegmentMode, Type,
};

use crate::gpu_embed::{
    slice_host_module, NJVM_GPU_DESC_MAGIC, NJVM_GPU_DESC_SIZE, NJVM_GPU_FORMAT_WGSL,
};
use crate::wgsl::emit_kernel_wgsl;

const WASM_PAGE_SIZE: u64 = 65536;
const MIN_NON_NULL_ADDR: u64 = 16;

fn kernel_param_size(kernel: &GpuKernelFn) -> u32 {
    kernel
        .params
        .iter()
        .map(|p| p.offset + p.ty.byte_size())
        .max()
        .unwrap_or(0)
}

fn align8(x: u64) -> u64 {
    (x + 7) & !7
}

fn align16(x: u64) -> u64 {
    (x + 15) & !15
}

/// Highest `offset + len` over every Active Data Segment targeting memory 0
/// with a compile-time-constant i32 offset.
fn static_data_end(module: &Module) -> u64 {
    let mut end = 0u64;
    for seg in &module.data {
        if let SegmentMode::Active {
            index: 0,
            offset: InitExpr::Const(ConstVal::I32(off)),
        } = seg.mode
        {
            let seg_end = u64::from(off as u32) + seg.bytes.len() as u64;
            end = end.max(seg_end);
        }
    }
    end
}

/// Look up linear memory 0 (imported first, then defined) mutably.
fn memory0_mut(module: &mut Module) -> Option<&mut MemoryType> {
    for imp in &mut module.imports {
        if let ImportKind::Memory(mt) = &mut imp.kind {
            return Some(mt);
        }
    }
    module.memories.first_mut()
}

/// Read a defined global's constant i32 initializer (given its unified global index).
fn defined_global_i32_init(module: &Module, unified_idx: u32) -> Option<u32> {
    let imported = module.imported_globals();
    let def_idx = unified_idx.checked_sub(imported)? as usize;
    let g = module.globals.get(def_idx)?;
    match g.init {
        InitExpr::Const(ConstVal::I32(v)) => Some(v as u32),
        _ => None,
    }
}

/// Find an exported defined global by name, returning its defined-global index.
fn find_exported_defined_global(module: &Module, name: &str) -> Option<usize> {
    let imported = module.imported_globals();
    for exp in &module.exports {
        if exp.kind == ExportKind::Global && exp.name == name {
            if let Some(def_idx) = exp.index.checked_sub(imported) {
                if (def_idx as usize) < module.globals.len() {
                    return Some(def_idx as usize);
                }
            }
        }
    }
    None
}

/// Build one `40B njvm_gpu_desc_t + WGSL source + NUL` byte block for `kernel`.
fn build_desc_blob(kernel: &GpuKernelFn, wgsl: String) -> Vec<u8> {
    let param_size = kernel_param_size(kernel);
    let wgsl_bytes = wgsl.into_bytes();
    let blob_len = wgsl_bytes.len() as u64 + 1; // NUL-terminated
    let mut out = Vec::with_capacity(NJVM_GPU_DESC_SIZE + wgsl_bytes.len() + 1);
    out.extend_from_slice(&NJVM_GPU_DESC_MAGIC.to_le_bytes());
    out.extend_from_slice(&NJVM_GPU_FORMAT_WGSL.to_le_bytes());
    out.extend_from_slice(&blob_len.to_le_bytes());
    out.extend_from_slice(&(NJVM_GPU_DESC_SIZE as i64).to_le_bytes());
    out.extend_from_slice(&kernel.workgroup_size[0].to_le_bytes());
    out.extend_from_slice(&kernel.workgroup_size[1].to_le_bytes());
    out.extend_from_slice(&kernel.workgroup_size[2].to_le_bytes());
    out.extend_from_slice(&param_size.to_le_bytes());
    debug_assert_eq!(out.len(), NJVM_GPU_DESC_SIZE);
    out.extend_from_slice(&wgsl_bytes);
    out.push(0);
    out
}

/// Resolve a GPU symbol name to its 32-bit linear-memory address.
fn lookup_gpu_symbol_addr(name: &str, desc_addrs: &BTreeMap<String, u32>) -> Option<u32> {
    if let Some(sym) = name.strip_prefix("__njvm_gpu_desc_") {
        desc_addrs.get(sym).copied()
    } else if let Some(sym) = name.strip_prefix("__njvm_gpu_blob_") {
        desc_addrs
            .get(sym)
            .map(|&addr| addr + NJVM_GPU_DESC_SIZE as u32)
    } else {
        None
    }
}

/// Patch a 32-bit little-endian address at `linear_offset` inside an existing
/// Active Data Segment targeting memory 0.
fn patch_active_data_u32(
    data: &mut [DataSegment],
    linear_offset: u64,
    value: u32,
) -> Result<(), String> {
    for seg in data {
        if let SegmentMode::Active {
            index: 0,
            offset: InitExpr::Const(ConstVal::I32(seg_off)),
        } = seg.mode
        {
            let seg_start = u64::from(seg_off as u32);
            let seg_end = seg_start + seg.bytes.len() as u64;
            if linear_offset >= seg_start && linear_offset + 4 <= seg_end {
                let rel = (linear_offset - seg_start) as usize;
                seg.bytes[rel..rel + 4].copy_from_slice(&value.to_le_bytes());
                return Ok(());
            }
        }
    }
    Err(format!(
        "gpu embed: data relocation at linear offset {linear_offset} does not fall inside any active data segment"
    ))
}

/// Produce a Host-only Wasm32 `Module` with every GPU kernel compiled to WGSL
/// and embedded as a linear-memory Active Data Segment. See the module docs.
pub fn embed_gpu_kernels(module: &Module) -> Result<Module, String> {
    if module.gpu_kernels.is_empty() {
        return Ok(module.clone());
    }

    let gpu = lower_module_to_gpu(module, &LowerOptions::default())
        .map_err(|e| format!("gpu lower failed: {e:?}"))?;
    verify_gpu_module(&gpu).map_err(|e| format!("gpu verify failed: {e:?}"))?;

    // Compile every kernel to WGSL before mutating anything, so a bad kernel
    // fails before the module is touched.
    let mut blobs: Vec<(String, Vec<u8>)> = Vec::with_capacity(gpu.kernels.len());
    for (idx, k) in gpu.kernels.iter().enumerate() {
        let wgsl = emit_kernel_wgsl(&gpu, idx)
            .map_err(|e| format!("wgsl emit failed for kernel '{}': {e}", k.name))?;
        blobs.push((k.name.clone(), build_desc_blob(k, wgsl)));
    }

    let mut host = slice_host_module(module);

    let mem0_min_pages = match memory0_mut(&mut host) {
        Some(mt) => mt.min,
        None => {
            return Err("gpu embed: module has gpu_kernels but declares no linear memory".into())
        }
    };
    let mem0_min_bytes = u64::from(mem0_min_pages) * WASM_PAGE_SIZE;
    let static_end = static_data_end(&host);
    let stack_top = host
        .stack_pointer
        .and_then(|sp| defined_global_i32_init(&host, sp))
        .map(u64::from)
        .unwrap_or(0);
    let heap_base_def_idx = find_exported_defined_global(&host, "__heap_base");
    let heap_base_val = heap_base_def_idx.and_then(|idx| match host.globals[idx].init {
        InitExpr::Const(ConstVal::I32(v)) => Some(u64::from(v as u32)),
        _ => None,
    });

    // Choose a placement base that cannot collide with static data, BSS, stack,
    // or initial heap.
    let start_cursor = if let Some(hb) = heap_base_val {
        align8(static_end.max(stack_top).max(hb).max(MIN_NON_NULL_ADDR))
    } else if host.stack_pointer.is_some() {
        // WCC/Wasm32 shadow-stack layout without an exported __heap_base global:
        // [stack_top, mem0.min * 65536) may already be reserved as the initial
        // heap, so place embedded descriptors strictly above mem0.min and grow
        // mem0.min to cover them.
        align8(
            static_end
                .max(stack_top)
                .max(mem0_min_bytes)
                .max(MIN_NON_NULL_ADDR),
        )
    } else {
        align8(static_end.max(MIN_NON_NULL_ADDR))
    };

    let mut cursor = start_cursor;
    let mut desc_addrs: BTreeMap<String, u32> = BTreeMap::new();
    for (name, blob) in &blobs {
        let addr = u32::try_from(cursor)
            .map_err(|_| "gpu embed: linear memory address exceeds 32 bits".to_string())?;
        desc_addrs.insert(name.clone(), addr);
        host.data.push(DataSegment {
            mode: SegmentMode::Active {
                index: 0,
                offset: InitExpr::i32(addr as i32),
            },
            bytes: blob.clone(),
        });
        cursor = align8(cursor + blob.len() as u64);
    }

    // Raise exported __heap_base global past the newly embedded segments if present.
    let mut min_required_bytes = cursor;
    if let Some(hb_idx) = heap_base_def_idx {
        let new_hb = align16(cursor);
        let new_hb_u32 = u32::try_from(new_hb)
            .map_err(|_| "gpu embed: updated __heap_base exceeds 32 bits".to_string())?;
        host.globals[hb_idx].init = InitExpr::i32(new_hb_u32 as i32);
        min_required_bytes = min_required_bytes.max(new_hb);
    }

    // Grow memory 0 (defined or imported) to cover the newly embedded segments.
    if let Some(mem0) = memory0_mut(&mut host) {
        let needed_pages = min_required_bytes.div_ceil(WASM_PAGE_SIZE) as u32;
        if needed_pages > mem0.min {
            mem0.min = needed_pages;
            if let Some(max) = mem0.max {
                if max < needed_pages {
                    mem0.max = Some(needed_pages);
                }
            }
        }
    }

    // Resolve __njvm_gpu_desc_<sym> / __njvm_gpu_blob_<sym> ExternGlobalAddr
    // references to Const(Type::Ptr, I32) linear-memory addresses.
    let mut const_addrs: BTreeMap<u32, i32> = BTreeMap::new();
    for (idx, eg) in host.extern_globals.iter().enumerate() {
        if let Some(addr) = lookup_gpu_symbol_addr(&eg.name, &desc_addrs) {
            const_addrs.insert(idx as u32, addr as i32);
        }
    }
    if !const_addrs.is_empty() {
        for f in &mut host.functions {
            for op in &mut f.body {
                rewrite_op(op, &const_addrs);
            }
        }
    }

    // Resolve static data relocations pointing to __njvm_gpu_desc_<sym> or
    // __njvm_gpu_blob_<sym> by patching the 32-bit little-endian address in place.
    if !host.data_relocs.is_empty() {
        let mut remaining_relocs = Vec::with_capacity(host.data_relocs.len());
        let relocs = core::mem::take(&mut host.data_relocs);
        for rel in relocs {
            if let DataRelocTarget::ExternSymbol(ref name) = rel.target {
                if let Some(base_addr) = lookup_gpu_symbol_addr(name, &desc_addrs) {
                    let resolved = i64::from(base_addr)
                        .checked_add(rel.addend)
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or_else(|| {
                            format!(
                                "gpu embed: data relocation for '{name}' with addend {} overflows 32 bits",
                                rel.addend
                            )
                        })?;
                    patch_active_data_u32(&mut host.data, rel.offset, resolved)?;
                    continue;
                }
            }
            remaining_relocs.push(rel);
        }
        host.data_relocs = remaining_relocs;
    }

    Ok(host)
}

fn rewrite_expr(expr: &mut Expr, addrs: &BTreeMap<u32, i32>) {
    if let Expr::ExternGlobalAddr(idx) = expr {
        if let Some(&addr) = addrs.get(idx) {
            *expr = Expr::Const {
                ty: Type::Ptr,
                val: ConstVal::I32(addr),
            };
            return;
        }
    }
    match expr {
        Expr::Const { .. }
        | Expr::LocalGet(_)
        | Expr::GlobalGet(_)
        | Expr::MemorySize
        | Expr::LabelAddr(_)
        | Expr::ExternGlobalAddr(_)
        | Expr::FuncAddr(_)
        | Expr::GpuBuiltin(_)
        | Expr::GpuSharedAddr(_) => {}
        Expr::Unary { val, .. }
        | Expr::Convert { val, .. }
        | Expr::Bitcast { val, .. }
        | Expr::Load { ptr: val, .. }
        | Expr::LocalTee { val, .. }
        | Expr::MemoryGrow { delta: val }
        | Expr::SimdUnary { val, .. }
        | Expr::SimdSplat { val, .. }
        | Expr::SimdExtractLane { vec: val, .. }
        | Expr::SimdLoadExt { ptr: val, .. } => rewrite_expr(val, addrs),
        Expr::Binary { lhs, rhs, .. }
        | Expr::SimdBinary { lhs, rhs, .. }
        | Expr::SimdShift {
            vec: lhs,
            shift: rhs,
            ..
        }
        | Expr::SimdReplaceLane {
            vec: lhs, val: rhs, ..
        }
        | Expr::SimdShuffle { lhs, rhs, .. }
        | Expr::SimdLoadLane {
            ptr: lhs, vec: rhs, ..
        } => {
            rewrite_expr(lhs, addrs);
            rewrite_expr(rhs, addrs);
        }
        Expr::Select {
            cond: a,
            then_val: b,
            else_val: c,
        }
        | Expr::SimdTernary { a, b, c, .. } => {
            rewrite_expr(a, addrs);
            rewrite_expr(b, addrs);
            rewrite_expr(c, addrs);
        }
        Expr::Call { args, .. } | Expr::CallC { args, .. } => {
            for a in args {
                rewrite_expr(a, addrs);
            }
        }
        Expr::CallIndirect { callee, args, .. } | Expr::CallCIndirect { callee, args, .. } => {
            rewrite_expr(callee, addrs);
            for a in args {
                rewrite_expr(a, addrs);
            }
        }
    }
}

fn rewrite_ops(ops: &mut [Op], addrs: &BTreeMap<u32, i32>) {
    for op in ops {
        rewrite_op(op, addrs);
    }
}

fn rewrite_op(op: &mut Op, addrs: &BTreeMap<u32, i32>) {
    match op {
        Op::Label { .. }
        | Op::Jmp { .. }
        | Op::StackSave { .. }
        | Op::Unreachable
        | Op::DataDrop { .. }
        | Op::MemorySize
        | Op::Const { .. }
        | Op::Nop
        | Op::GpuBarrier { .. } => {}
        Op::JmpIf { cond: val, .. }
        | Op::BrTable { index: val, .. }
        | Op::GotoIndirect { target: val }
        | Op::VolatileLoad { ptr: val, .. }
        | Op::Alloca { size: val, .. }
        | Op::StackRestore { ptr: val }
        | Op::Setjmp { buf: val, .. }
        | Op::Yield { val }
        | Op::LocalSet { val, .. }
        | Op::GlobalSet { val, .. }
        | Op::MemoryGrow { delta: val }
        | Op::Drop { val } => rewrite_expr(val, addrs),
        Op::Store { ptr: a, val: b, .. }
        | Op::VolatileStore { ptr: a, val: b, .. }
        | Op::SimdStoreLane { ptr: a, vec: b, .. }
        | Op::OverflowArith { lhs: a, rhs: b, .. }
        | Op::Longjmp { buf: a, val: b } => {
            rewrite_expr(a, addrs);
            rewrite_expr(b, addrs);
        }
        Op::MemoryCopy {
            dest: a,
            src: b,
            len: c,
        }
        | Op::MemoryFill {
            dest: a,
            val: b,
            len: c,
        }
        | Op::MemoryInit {
            dest: a,
            src: b,
            len: c,
            ..
        } => {
            rewrite_expr(a, addrs);
            rewrite_expr(b, addrs);
            rewrite_expr(c, addrs);
        }
        Op::Block { body } | Op::Loop { body } | Op::TryTable { body, .. } => {
            rewrite_ops(body, addrs);
        }
        Op::If {
            cond,
            then_body,
            else_body,
        } => {
            rewrite_expr(cond, addrs);
            rewrite_ops(then_body, addrs);
            rewrite_ops(else_body, addrs);
        }
        Op::Switch {
            scrutinee,
            cases,
            default,
        } => {
            rewrite_expr(scrutinee, addrs);
            for (_, body) in cases {
                rewrite_ops(body, addrs);
            }
            rewrite_ops(default, addrs);
        }
        Op::TypeSwitch { scrutinee, cases } => {
            rewrite_expr(scrutinee, addrs);
            for (_, body) in cases {
                rewrite_ops(body, addrs);
            }
        }
        Op::Await { channel, fallback } => {
            rewrite_expr(channel, addrs);
            rewrite_ops(fallback, addrs);
        }
        Op::Return { vals } | Op::Throw { args: vals, .. } => {
            for v in vals {
                rewrite_expr(v, addrs);
            }
        }
        Op::Call { args, .. } | Op::ReturnCall { args, .. } | Op::ReturnCallC { args, .. } => {
            for a in args {
                rewrite_expr(a, addrs);
            }
        }
        Op::CallC { args, sret_dst, .. } => {
            for a in args {
                rewrite_expr(a, addrs);
            }
            if let Some(s) = sret_dst {
                rewrite_expr(s, addrs);
            }
        }
        Op::CallIndirect { callee, args, .. } | Op::ReturnCallCIndirect { callee, args, .. } => {
            rewrite_expr(callee, addrs);
            for a in args {
                rewrite_expr(a, addrs);
            }
        }
        Op::CallCIndirect {
            callee,
            args,
            sret_dst,
            ..
        } => {
            rewrite_expr(callee, addrs);
            for a in args {
                rewrite_expr(a, addrs);
            }
            if let Some(s) = sret_dst {
                rewrite_expr(s, addrs);
            }
        }
        Op::Atomic {
            ptr,
            val,
            replacement,
            ..
        } => {
            if let Some(e) = ptr {
                rewrite_expr(e, addrs);
            }
            if let Some(e) = val {
                rewrite_expr(e, addrs);
            }
            if let Some(e) = replacement {
                rewrite_expr(e, addrs);
            }
        }
    }
}
