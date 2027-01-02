//! Host/Device slicing and single-platform `.rodata` Fat Object embedding.
//!
//! When an NJVM-IR `Module` contains `gpu_kernels`, `compile_artifact_with_options`:
//! 1. Compiles each GPU kernel to the single target-native shader format:
//!    - Linux / Windows: SPIR-V 1.5 (`NJVM_GPU_FORMAT_SPIRV = 1`)
//!    - macOS / iOS:     MSL 3.x    (`NJVM_GPU_FORMAT_MSL   = 2`)
//! 2. Slices the module into a Host-only module (replacing device-only function bodies
//!    with `Op::Unreachable` while preserving function indices) for CPU codegen.
//! 3. Embeds each kernel's `__njvm_gpu_desc_<sym>` (40-byte `njvm_gpu_desc_t`) and
//!    `__njvm_gpu_blob_<sym>` into a single PIE-safe `.rodata.__njvm_gpu_<sym>` section.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::collections::HashSet;

use codegen_core::object::{
    CompiledArtifact, RelocTarget, SectionData, SectionId, SectionKind, SymbolDef, SymbolId,
    SymbolKind, SymbolLinkage,
};
use codegen_core::{CodegenError, TargetOs, TargetSpec};
use njvm_gpu_lower::{lower_module_to_gpu, verify_gpu_module, GpuKernelFn, LowerOptions};
use njvm_ir::{Expr, Module, Op};

/// Magic value `"NJGP"` (0x4E4A4750) stored in `njvm_gpu_desc_t::magic`.
pub const NJVM_GPU_DESC_MAGIC: u32 = 0x4E4A_4750;
/// Shader blob format: Vulkan 1.2+ SPIR-V 1.5 binary.
pub const NJVM_GPU_FORMAT_SPIRV: u32 = 1;
/// Shader blob format: Native Apple Metal Shading Language (MSL 3.x) UTF-8 source.
pub const NJVM_GPU_FORMAT_MSL: u32 = 2;
/// Shader blob format: WebGPU Shading Language (WGSL) UTF-8 source, NUL-terminated,
/// inlined after the descriptor in a Wasm32 linear-memory Active Data Segment
/// (see `crate::wasm::gpu_embed`) rather than the native `.rodata` Fat Object path.
pub const NJVM_GPU_FORMAT_WGSL: u32 = 3;
/// Byte size of `njvm_gpu_desc_t` header (5 * 8 = 40 bytes, 8-byte aligned).
pub const NJVM_GPU_DESC_SIZE: usize = 40;

/// Embedded single-platform GPU kernel artifact ready to attach to a `CompiledArtifact`.
pub struct EmbeddedGpuKernel {
    pub name: String,
    pub format: u32,
    pub workgroup_size: [u32; 3],
    pub param_size: u32,
    pub blob: Vec<u8>,
    pub blob_len: u64,
}

fn kernel_param_size(kernel: &GpuKernelFn) -> u32 {
    kernel
        .params
        .iter()
        .map(|p| p.offset + p.ty.byte_size())
        .max()
        .unwrap_or(0)
}

/// Compile all GPU kernels in `module` to the single shader format for `target.os`.
pub fn compile_gpu_kernels_for_target(
    target: TargetSpec,
    module: &Module,
) -> Result<Vec<EmbeddedGpuKernel>, CodegenError> {
    if module.gpu_kernels.is_empty() {
        return Ok(Vec::new());
    }
    let gpu = lower_module_to_gpu(module, &LowerOptions::default())
        .map_err(|_| CodegenError::invalid("gpu lower failed"))?;
    verify_gpu_module(&gpu).map_err(|_| CodegenError::invalid("gpu verify failed"))?;

    let is_apple = matches!(target.os, TargetOs::Darwin | TargetOs::Ios);
    let mut out = Vec::with_capacity(gpu.kernels.len());

    for (idx, k) in gpu.kernels.iter().enumerate() {
        let param_size = kernel_param_size(k);
        if is_apple {
            let msl = njvm_metal::emit_kernel_msl(&gpu, idx)
                .map_err(|_| CodegenError::invalid("metal emit failed"))?;
            let blob_len = msl.len() as u64;
            let mut blob = msl.into_bytes();
            blob.push(0); // NUL-terminate for C callers / NSString
            out.push(EmbeddedGpuKernel {
                name: k.name.clone(),
                format: NJVM_GPU_FORMAT_MSL,
                workgroup_size: k.workgroup_size,
                param_size,
                blob,
                blob_len,
            });
        } else {
            let spv = crate::spirv::emit_kernel_spirv(&gpu, idx)
                .map_err(|_| CodegenError::invalid("spirv emit failed"))?;
            let blob_len = spv.len() as u64;
            out.push(EmbeddedGpuKernel {
                name: k.name.clone(),
                format: NJVM_GPU_FORMAT_SPIRV,
                workgroup_size: k.workgroup_size,
                param_size,
                blob: spv,
                blob_len,
            });
        }
    }

    Ok(out)
}

fn scan_expr_gpu(expr: &Expr, callees: &mut Vec<u32>) -> bool {
    match expr {
        Expr::GpuBuiltin(_) | Expr::GpuSharedAddr(_) => true,
        Expr::Const { .. }
        | Expr::LocalGet(_)
        | Expr::GlobalGet(_)
        | Expr::MemorySize
        | Expr::LabelAddr(_)
        | Expr::ExternGlobalAddr(_)
        | Expr::FuncAddr(_) => false,
        Expr::Unary { val, .. }
        | Expr::Convert { val, .. }
        | Expr::Bitcast { val, .. }
        | Expr::Load { ptr: val, .. }
        | Expr::LocalTee { val, .. }
        | Expr::MemoryGrow { delta: val }
        | Expr::SimdUnary { val, .. }
        | Expr::SimdSplat { val, .. }
        | Expr::SimdExtractLane { vec: val, .. }
        | Expr::SimdLoadExt { ptr: val, .. } => scan_expr_gpu(val, callees),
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
        } => scan_expr_gpu(lhs, callees) | scan_expr_gpu(rhs, callees),
        Expr::Select {
            cond: a,
            then_val: b,
            else_val: c,
        }
        | Expr::SimdTernary { a, b, c, .. } => {
            scan_expr_gpu(a, callees) | scan_expr_gpu(b, callees) | scan_expr_gpu(c, callees)
        }
        Expr::Call { func_idx, args } => {
            callees.push(*func_idx);
            let mut hit = false;
            for a in args {
                hit |= scan_expr_gpu(a, callees);
            }
            hit
        }
        Expr::CallC { args, .. } => {
            let mut hit = false;
            for a in args {
                hit |= scan_expr_gpu(a, callees);
            }
            hit
        }
        Expr::CallIndirect { callee, args, .. } | Expr::CallCIndirect { callee, args, .. } => {
            let mut hit = scan_expr_gpu(callee, callees);
            for a in args {
                hit |= scan_expr_gpu(a, callees);
            }
            hit
        }
    }
}

fn scan_ops_gpu(ops: &[Op], callees: &mut Vec<u32>) -> bool {
    let mut hit = false;
    for op in ops {
        match op {
            Op::GpuBarrier { .. } => hit = true,
            Op::Label { .. }
            | Op::Jmp { .. }
            | Op::StackSave { .. }
            | Op::Unreachable
            | Op::DataDrop { .. }
            | Op::MemorySize
            | Op::Const { .. }
            | Op::Nop => {}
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
            | Op::Drop { val } => {
                hit |= scan_expr_gpu(val, callees);
            }
            Op::Store { ptr: a, val: b, .. }
            | Op::VolatileStore { ptr: a, val: b, .. }
            | Op::SimdStoreLane { ptr: a, vec: b, .. }
            | Op::OverflowArith { lhs: a, rhs: b, .. }
            | Op::Longjmp { buf: a, val: b } => {
                hit |= scan_expr_gpu(a, callees) | scan_expr_gpu(b, callees);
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
                hit |= scan_expr_gpu(a, callees)
                    | scan_expr_gpu(b, callees)
                    | scan_expr_gpu(c, callees);
            }
            Op::Block { body } | Op::Loop { body } | Op::TryTable { body, .. } => {
                hit |= scan_ops_gpu(body, callees);
            }
            Op::If {
                cond,
                then_body,
                else_body,
            } => {
                hit |= scan_expr_gpu(cond, callees)
                    | scan_ops_gpu(then_body, callees)
                    | scan_ops_gpu(else_body, callees);
            }
            Op::Switch {
                scrutinee,
                cases,
                default,
            } => {
                hit |= scan_expr_gpu(scrutinee, callees);
                for (_, body) in cases {
                    hit |= scan_ops_gpu(body, callees);
                }
                hit |= scan_ops_gpu(default, callees);
            }
            Op::TypeSwitch { scrutinee, cases } => {
                hit |= scan_expr_gpu(scrutinee, callees);
                for (_, body) in cases {
                    hit |= scan_ops_gpu(body, callees);
                }
            }
            Op::Await { channel, fallback } => {
                hit |= scan_expr_gpu(channel, callees) | scan_ops_gpu(fallback, callees);
            }
            Op::Return { vals } | Op::Throw { args: vals, .. } => {
                for v in vals {
                    hit |= scan_expr_gpu(v, callees);
                }
            }
            Op::Call { func_idx, args } | Op::ReturnCall { func_idx, args } => {
                callees.push(*func_idx);
                for a in args {
                    hit |= scan_expr_gpu(a, callees);
                }
            }
            Op::ReturnCallC { args, .. } => {
                for a in args {
                    hit |= scan_expr_gpu(a, callees);
                }
            }
            Op::CallC { args, sret_dst, .. } => {
                for a in args {
                    hit |= scan_expr_gpu(a, callees);
                }
                if let Some(s) = sret_dst {
                    hit |= scan_expr_gpu(s, callees);
                }
            }
            Op::CallIndirect { callee, args, .. }
            | Op::ReturnCallCIndirect { callee, args, .. } => {
                hit |= scan_expr_gpu(callee, callees);
                for a in args {
                    hit |= scan_expr_gpu(a, callees);
                }
            }
            Op::CallCIndirect {
                callee,
                args,
                sret_dst,
                ..
            } => {
                hit |= scan_expr_gpu(callee, callees);
                for a in args {
                    hit |= scan_expr_gpu(a, callees);
                }
                if let Some(s) = sret_dst {
                    hit |= scan_expr_gpu(s, callees);
                }
            }
            Op::Atomic {
                ptr,
                val,
                replacement,
                ..
            } => {
                if let Some(e) = ptr {
                    hit |= scan_expr_gpu(e, callees);
                }
                if let Some(e) = val {
                    hit |= scan_expr_gpu(e, callees);
                }
                if let Some(e) = replacement {
                    hit |= scan_expr_gpu(e, callees);
                }
            }
        }
    }
    hit
}

/// Produce a Host-only copy of `module` by clearing `gpu_kernels` / `gpu_shared_vars`
/// and stubbing device-only function bodies with `Op::Unreachable` (preserving indices).
pub fn slice_host_module(module: &Module) -> Module {
    if module.gpu_kernels.is_empty() {
        return module.clone();
    }

    let mut device_funcs: HashSet<u32> = module.gpu_kernels.iter().map(|k| k.func_idx).collect();
    let mut call_graph: Vec<Vec<u32>> = Vec::with_capacity(module.functions.len());
    for (idx, f) in module.functions.iter().enumerate() {
        let mut callees = Vec::new();
        if scan_ops_gpu(&f.body, &mut callees) {
            device_funcs.insert(idx as u32);
        }
        call_graph.push(callees);
    }

    // Transitively mark any function that calls a device-only function as device-only.
    // Call targets use the unified function index space (imported functions first).
    let imported_funcs = module.imported_functions();
    let mut changed = true;
    while changed {
        changed = false;
        for (idx, callees) in call_graph.iter().enumerate() {
            let idx_u32 = idx as u32;
            if !device_funcs.contains(&idx_u32)
                && callees.iter().any(|&c| {
                    c.checked_sub(imported_funcs)
                        .is_some_and(|def_idx| device_funcs.contains(&def_idx))
                })
            {
                device_funcs.insert(idx_u32);
                changed = true;
            }
        }
    }

    let mut host = module.clone();
    host.gpu_kernels.clear();
    host.gpu_shared_vars.clear();

    for (idx, f) in host.functions.iter_mut().enumerate() {
        let idx_u32 = idx as u32;
        if device_funcs.contains(&idx_u32) {
            f.body.clear();
            f.body.push(Op::Unreachable);
        }
    }

    host
}

/// Attach embedded GPU descriptors and blobs as PIE-safe `.rodata` sections to `artifact`.
///
/// For each kernel `<sym>`:
/// - Section: `.rodata.__njvm_gpu_<sym>` (align 8, `SectionKind::Rodata`)
/// - Offset 0..40: `njvm_gpu_desc_t` exported as `__njvm_gpu_desc_<sym>`
/// - Offset 40.. : shader blob exported as `__njvm_gpu_blob_<sym>`
/// - Any `ExternSymbol` references in host code to `__njvm_gpu_desc_<sym>` or
///   `__njvm_gpu_blob_<sym>` are rewritten to target the newly defined symbols.
pub fn attach_gpu_kernels(artifact: &mut CompiledArtifact, kernels: &[EmbeddedGpuKernel]) {
    if kernels.is_empty() {
        return;
    }

    let mut next_sec_id = artifact
        .object
        .sections
        .iter()
        .map(|s| s.id.0)
        .max()
        .map_or(0, |m| m + 1);
    let mut next_sym_id = artifact
        .object
        .symbols
        .iter()
        .map(|s| s.id.0)
        .max()
        .map_or(0, |m| m + 1);

    let mut ext_rewrites: Vec<(u32, RelocTarget)> = Vec::new();

    for k in kernels {
        let sec_id = SectionId(next_sec_id);
        next_sec_id += 1;

        let mut bytes = Vec::with_capacity(NJVM_GPU_DESC_SIZE + k.blob.len());
        bytes.extend_from_slice(&NJVM_GPU_DESC_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&k.format.to_le_bytes());
        bytes.extend_from_slice(&k.blob_len.to_le_bytes());
        bytes.extend_from_slice(&(NJVM_GPU_DESC_SIZE as i64).to_le_bytes());
        bytes.extend_from_slice(&k.workgroup_size[0].to_le_bytes());
        bytes.extend_from_slice(&k.workgroup_size[1].to_le_bytes());
        bytes.extend_from_slice(&k.workgroup_size[2].to_le_bytes());
        bytes.extend_from_slice(&k.param_size.to_le_bytes());
        debug_assert_eq!(bytes.len(), NJVM_GPU_DESC_SIZE);
        bytes.extend_from_slice(&k.blob);

        let sec_name = format!(".rodata.__njvm_gpu_{}", k.name);
        let desc_sym_name = format!("__njvm_gpu_desc_{}", k.name);
        let blob_sym_name = format!("__njvm_gpu_blob_{}", k.name);

        let mut sec_bytes = codegen_core::collections::Vec::with_capacity(bytes.len());
        sec_bytes.extend_from_slice(&bytes);

        artifact.object.sections.push(SectionData {
            id: sec_id,
            kind: SectionKind::Rodata,
            name: sec_name.into(),
            align: 8,
            bytes: sec_bytes,
            bss_size: 0,
        });

        let desc_sym_id = SymbolId(next_sym_id);
        next_sym_id += 1;
        artifact.object.symbols.push(SymbolDef {
            id: desc_sym_id,
            name: desc_sym_name.clone().into(),
            section: sec_id,
            offset: 0,
            size: NJVM_GPU_DESC_SIZE as u64,
            linkage: SymbolLinkage::Global,
            kind: SymbolKind::Data,
        });

        let blob_sym_id = SymbolId(next_sym_id);
        next_sym_id += 1;
        artifact.object.symbols.push(SymbolDef {
            id: blob_sym_id,
            name: blob_sym_name.clone().into(),
            section: sec_id,
            offset: NJVM_GPU_DESC_SIZE as u64,
            size: k.blob.len() as u64,
            linkage: SymbolLinkage::Global,
            kind: SymbolKind::Data,
        });

        artifact.object.extern_symbols.retain(|ext| {
            if ext.name.as_str() == desc_sym_name {
                ext_rewrites.push((ext.id.0, RelocTarget::LocalSymbol(desc_sym_id)));
                false
            } else if ext.name.as_str() == blob_sym_name {
                ext_rewrites.push((ext.id.0, RelocTarget::LocalSymbol(blob_sym_id)));
                false
            } else {
                true
            }
        });
    }

    if !ext_rewrites.is_empty() {
        for reloc in &mut artifact.object.relocations {
            if let RelocTarget::ExternSymbol(ext_id) = reloc.target {
                if let Some((_, new_target)) = ext_rewrites.iter().find(|(id, _)| *id == ext_id.0) {
                    reloc.target = *new_target;
                }
            }
        }
    }
}
