//! Architecture backends (x86_64, arm64, riscv64) with runtime TargetSpec dispatch.
//!
//! All supported ISA backends are compiled unconditionally so any host can
//! cross-compile to any target and emit raw section bytes + abstract relocations.

use tracked_alloc::format;
use tracked_alloc::string::String;

use crate::backend::BackendConfig;
use crate::collections;
use crate::error::CodegenError;
use crate::machine::machine_ir::{
    MachineConstId, MachineFuncId, MachineFunction, MachineFunctionAbi, MachineModule,
    MachineModuleAbi,
};
use crate::object::{
    CompiledObject, ExternSymbol, ExternSymbolId, ExternSymbolKind, RelocKind, RelocTarget,
    Relocation, RuntimeHelperKind, SectionData, SectionId, SectionKind, SymbolDef, SymbolId,
    SymbolKind, SymbolLinkage,
};
use crate::runtime_abi::CodegenModuleView;
use crate::target::{TargetArch, TargetSpec};

pub mod arm64;
pub mod common;
pub mod riscv;
pub mod riscv64;
pub mod x86_64;

use common::backend::ArchBackend;
use common::types::{DirectCallPatchSite, FunctionArtifact, HostSymbol};

/// Return the backend register/budget config for a runtime TargetSpec.
#[inline]
pub const fn backend_config_for(target: TargetSpec) -> BackendConfig {
    target.backend_config()
}

/// Emit architecture-appropriate NOP/padding bytes into a raw section buffer.
pub fn emit_nop_padding_for(arch: TargetArch, buf: &mut collections::Vec<u8>, bytes: usize) {
    match arch {
        TargetArch::X86_64 => x86_64::backend::X86_64Backend::emit_nop_padding(buf, bytes),
        TargetArch::AArch64 => arm64::backend::Arm64Backend::emit_nop_padding(buf, bytes),
        TargetArch::Riscv64 => riscv64::backend::Riscv64Backend::emit_nop_padding(buf, bytes),
    }
}

/// Compile a single MachineFunction for the target specified by `compiled.target()`,
/// returning raw text bytes and unresolved function-local patches.
pub fn compile_function(
    compiled: &dyn CodegenModuleView,
    function: &MachineFunction,
) -> Result<FunctionArtifact, CodegenError> {
    match compiled.target().arch {
        TargetArch::X86_64 => {
            common::pipeline::compile_function::<x86_64::backend::X86_64Backend>(compiled, function)
        }
        TargetArch::AArch64 => {
            common::pipeline::compile_function::<arm64::backend::Arm64Backend>(compiled, function)
        }
        TargetArch::Riscv64 => {
            common::pipeline::compile_function::<riscv64::backend::Riscv64Backend>(
                compiled, function,
            )
        }
    }
}

#[derive(Debug)]
struct PureModuleView<'a> {
    target: TargetSpec,
    abi: &'a MachineModuleAbi,
}

impl<'a> CodegenModuleView for PureModuleView<'a> {
    fn target(&self) -> TargetSpec {
        self.target
    }

    fn runtime_for(&self, id: MachineFuncId) -> Option<&MachineFunctionAbi> {
        self.abi.functions.get(id.0 as usize)
    }

    fn const_ptr(&self, _id: MachineConstId) -> Option<*const u8> {
        None
    }
}

fn align_up(value: usize, align: usize) -> usize {
    if align <= 1 {
        return value;
    }
    (value + align - 1) & !(align - 1)
}

/// Compile a full MachineModule for any runtime `TargetSpec` into a pure
/// `CompiledObject` containing `.text` / `.rodata` section bytes, symbols,
/// external helper symbols, and abstract relocations.
/// Per-function emission offsets returned alongside CompiledObject.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmittedFunctionOffsets {
    pub func_id: MachineFuncId,
    pub internal_entry_offset: u64,
    pub body_local_error_offset: u64,
}

pub fn compile_module_to_object(
    target: TargetSpec,
    module: &MachineModule,
    abi: &MachineModuleAbi,
) -> Result<CompiledObject, CodegenError> {
    compile_module_to_object_with_offsets(target, module, abi).map(|(obj, _)| obj)
}

pub fn compile_module_to_object_with_offsets(
    target: TargetSpec,
    module: &MachineModule,
    abi: &MachineModuleAbi,
) -> Result<(CompiledObject, collections::Vec<EmittedFunctionOffsets>), CodegenError> {
    let view = PureModuleView { target, abi };

    let text_sec_id = SectionId(0);
    let rodata_sec_id = SectionId(1);

    let mut text_bytes: collections::Vec<u8> = collections::Vec::new();
    let mut rodata_bytes: collections::Vec<u8> = collections::Vec::new();
    let mut rodata_align: u32 = 16;

    let mut symbols: collections::Vec<SymbolDef> = collections::Vec::new();
    let mut extern_symbols: collections::Vec<ExternSymbol> = collections::Vec::new();
    let mut relocations: collections::Vec<Relocation> = collections::Vec::new();

    // 1. Lay out .rodata from module.consts
    let mut const_sym_ids: collections::Vec<SymbolId> =
        collections::Vec::with_capacity(module.consts.len());
    for c in &module.consts {
        let align = (c.align.max(1) as usize).next_power_of_two();
        if (align as u32) > rodata_align {
            rodata_align = align as u32;
        }
        let padded = align_up(rodata_bytes.len(), align);
        rodata_bytes.resize(padded, 0);
        let sym_id = SymbolId(symbols.len() as u32);
        symbols.push(SymbolDef {
            id: sym_id,
            name: format!("__const_{}", c.id.0),
            section: rodata_sec_id,
            offset: padded as u64,
            size: c.bytes.len() as u64,
            linkage: SymbolLinkage::Local,
            kind: SymbolKind::ConstPool,
        });
        rodata_bytes.extend_from_slice(&c.bytes);
        const_sym_ids.push(sym_id);
    }

    // 2. Compile every function and record per-function artifacts + text offsets
    let mut artifacts: collections::Vec<(MachineFuncId, FunctionArtifact)> =
        collections::Vec::with_capacity(module.functions.len());
    for func in &module.functions {
        let artifact = compile_function(&view, func)?;
        artifacts.push((func.id, artifact));
    }

    // Pre-assign function symbol IDs and compute aligned base offsets in .text
    let mut func_sym_map: collections::Vec<Option<(SymbolId, i64)>> = collections::Vec::new();
    let mut func_offsets: collections::Vec<usize> =
        collections::Vec::with_capacity(artifacts.len());
    let mut cursor = 0usize;
    for (func_id, artifact) in &artifacts {
        let aligned = align_up(cursor, 16);
        let func_len = artifact.text.len();
        let sym_id = SymbolId(symbols.len() as u32);
        symbols.push(SymbolDef {
            id: sym_id,
            name: format!("func_{}", func_id.0),
            section: text_sec_id,
            offset: aligned as u64,
            size: func_len as u64,
            linkage: SymbolLinkage::Global,
            kind: SymbolKind::Function,
        });
        let idx = func_id.0 as usize;
        if func_sym_map.len() <= idx {
            func_sym_map.resize(idx + 1, None);
        }
        func_sym_map[idx] = Some((sym_id, artifact.internal_entry_offset as i64));
        func_offsets.push(aligned);
        cursor = aligned + func_len;
    }

    let mut intern_helper = |helper: RuntimeHelperKind| -> ExternSymbolId {
        if let Some(existing) = extern_symbols
            .iter()
            .find(|s| s.kind == ExternSymbolKind::RuntimeHelper(helper))
        {
            return existing.id;
        }
        let id = ExternSymbolId(extern_symbols.len() as u32);
        extern_symbols.push(ExternSymbol {
            id,
            name: String::from(helper.symbol_name()),
            kind: ExternSymbolKind::RuntimeHelper(helper),
        });
        id
    };

    let mut emitted_offsets = collections::Vec::with_capacity(artifacts.len());

    // 3. Assemble .text and translate all backend patches into abstract Relocations
    for ((func_id, artifact), base_offset) in artifacts.into_iter().zip(func_offsets.into_iter()) {
        emitted_offsets.push(EmittedFunctionOffsets {
            func_id,
            internal_entry_offset: artifact.internal_entry_offset as u64,
            body_local_error_offset: artifact.body_local_error_offset as u64,
        });
        let pad = base_offset - text_bytes.len();
        if pad > 0 {
            emit_nop_padding_for(target.arch, &mut text_bytes, pad);
        }
        let fn_bytes = artifact.text.finish();
        text_bytes.extend_from_slice(&fn_bytes);

        for patch in artifact.local_ptr_patches {
            relocations.push(Relocation {
                section: text_sec_id,
                offset: (base_offset + patch.literal_offset) as u64,
                kind: RelocKind::Abs64,
                target: RelocTarget::SectionOffset {
                    section: text_sec_id,
                    offset: (base_offset + patch.target_offset) as u64,
                },
                addend: 0,
            });
        }

        for patch in artifact.direct_call_patches {
            let (callee_sym, internal_off) = func_sym_map
                .get(patch.callee.0 as usize)
                .copied()
                .flatten()
                .ok_or_else(|| {
                    CodegenError::unlinkable("direct call references unknown function")
                })?;
            match patch.site {
                DirectCallPatchSite::X64Rel32 { rel32_offset } => {
                    relocations.push(Relocation {
                        section: text_sec_id,
                        offset: (base_offset + rel32_offset) as u64,
                        kind: RelocKind::X64CallRel32,
                        target: RelocTarget::LocalSymbol(callee_sym),
                        addend: internal_off - 4,
                    });
                }
                DirectCallPatchSite::Arm64Bl { inst_offset, .. }
                | DirectCallPatchSite::Arm64B { inst_offset, .. } => {
                    relocations.push(Relocation {
                        section: text_sec_id,
                        offset: (base_offset + inst_offset) as u64,
                        kind: RelocKind::Arm64Call26,
                        target: RelocTarget::LocalSymbol(callee_sym),
                        addend: internal_off,
                    });
                }
                DirectCallPatchSite::AddressLiteral { offset } => {
                    relocations.push(Relocation {
                        section: text_sec_id,
                        offset: (base_offset + offset) as u64,
                        kind: RelocKind::Abs64,
                        target: RelocTarget::LocalSymbol(callee_sym),
                        addend: internal_off,
                    });
                }
            }
        }

        for patch in artifact.const_pool_patches {
            let const_sym = const_sym_ids
                .get(patch.const_id.0 as usize)
                .copied()
                .ok_or_else(|| {
                    CodegenError::unlinkable("const pool patch references unknown const")
                })?;
            match target.arch {
                TargetArch::X86_64 | TargetArch::Riscv64 => {
                    relocations.push(Relocation {
                        section: text_sec_id,
                        offset: (base_offset + patch.literal_offset) as u64,
                        kind: RelocKind::Abs64,
                        target: RelocTarget::LocalSymbol(const_sym),
                        addend: 0,
                    });
                }
                TargetArch::AArch64 => {
                    let off = (base_offset + patch.literal_offset) as u64;
                    relocations.push(Relocation {
                        section: text_sec_id,
                        offset: off,
                        kind: RelocKind::Arm64AdrpPage21,
                        target: RelocTarget::LocalSymbol(const_sym),
                        addend: 0,
                    });
                    relocations.push(Relocation {
                        section: text_sec_id,
                        offset: off + 4,
                        kind: RelocKind::Arm64AddPageOff12,
                        target: RelocTarget::LocalSymbol(const_sym),
                        addend: 0,
                    });
                }
            }
        }

        for patch in artifact.host_symbol_patches {
            let ext_id = intern_helper(patch.symbol.into_runtime_helper());
            match target.arch {
                TargetArch::X86_64 | TargetArch::Riscv64 => {
                    relocations.push(Relocation {
                        section: text_sec_id,
                        offset: (base_offset + patch.literal_offset) as u64,
                        kind: RelocKind::Abs64,
                        target: RelocTarget::ExternSymbol(ext_id),
                        addend: 0,
                    });
                }
                TargetArch::AArch64 => {
                    let off = (base_offset + patch.literal_offset) as u64;
                    relocations.push(Relocation {
                        section: text_sec_id,
                        offset: off,
                        kind: RelocKind::Arm64GotAdrpPage21,
                        target: RelocTarget::ExternSymbol(ext_id),
                        addend: 0,
                    });
                    relocations.push(Relocation {
                        section: text_sec_id,
                        offset: off + 4,
                        kind: RelocKind::Arm64GotLdPageOff12,
                        target: RelocTarget::ExternSymbol(ext_id),
                        addend: 0,
                    });
                }
            }
        }
    }

    let mut sections = collections::vec![SectionData {
        id: text_sec_id,
        kind: SectionKind::Text,
        name: String::from(".text"),
        align: 16,
        bytes: text_bytes,
        bss_size: 0,
    }];
    if !rodata_bytes.is_empty() {
        sections.push(SectionData {
            id: rodata_sec_id,
            kind: SectionKind::Rodata,
            name: String::from(".rodata"),
            align: rodata_align,
            bytes: rodata_bytes,
            bss_size: 0,
        });
    }

    Ok((
        CompiledObject {
            target,
            sections,
            symbols,
            extern_symbols,
            relocations,
            trap_sites: collections::Vec::new(),
        },
        emitted_offsets,
    ))
}

/// Compile a Native64 `LoweredNativeMachineModule` (lowered through the shared
/// SSA -> MachineIR pipeline) through the shared architecture backend into a
/// relocatable `CompiledObject`.
pub fn compile_native_machine_module_to_object(
    lowered: &crate::machine::LoweredNativeMachineModule,
) -> Result<CompiledObject, CodegenError> {
    compile_native_machine_module_to_object_with_options(lowered, false)
}

/// Compile a Native64 `LoweredNativeMachineModule` into a relocatable `CompiledObject`,
/// optionally placing each function (and each constant-pool entry) into its own section
/// (`.text.<sym>`, `.rodata.__const_<id>`) so linkers like `ld`/`lld`/`mold` can strip
/// unreachable code with `--gc-sections`.
pub fn compile_native_machine_module_to_object_with_options(
    lowered: &crate::machine::LoweredNativeMachineModule,
    function_sections: bool,
) -> Result<CompiledObject, CodegenError> {
    use common::types::{NativeFunctionEmitContext, NativeRelocTarget};

    let target = lowered.target;
    // Mach-O uses MH_SUBSECTIONS_VIA_SYMBOLS within a single __TEXT,__text (and caps sections at 255).
    let split_sections = function_sections
        && !matches!(
            target.os,
            crate::target::TargetOs::Darwin | crate::target::TargetOs::Ios
        );
    let view = PureModuleView {
        target,
        abi: &lowered.abi,
    };

    let mut sections: collections::Vec<SectionData> = collections::Vec::new();
    let mut text_bytes: collections::Vec<u8> = collections::Vec::new();
    let mut rodata_bytes: collections::Vec<u8> = collections::Vec::new();
    let mut rodata_align: u32 = 16;

    let mut symbols: collections::Vec<SymbolDef> = collections::Vec::new();
    let mut extern_symbols: collections::Vec<ExternSymbol> = collections::Vec::new();
    let mut relocations: collections::Vec<Relocation> = collections::Vec::new();

    // 1. Compile every MachineFunction through the shared arch backend in native C-ABI mode.
    let compile_one = |idx: usize,
                       func: &crate::machine::machine_ir::MachineFunction|
     -> Result<(usize, FunctionArtifact), CodegenError> {
        let meta = lowered
            .functions
            .get(idx)
            .ok_or_else(|| CodegenError::invalid("missing native function metadata"))?;
        let entry_params = func
            .program
            .blocks
            .get(func.program.entry.as_usize())
            .map(|b| b.params.as_slice())
            .unwrap_or(&[]);
        let native_ctx = NativeFunctionEmitContext {
            meta,
            abi_structs: &lowered.abi_structs,
            call_c_sigs: &lowered.call_c_sigs,
            entry_params,
            extern_globals_tls: &lowered.extern_globals_tls,
        };
        let artifact = match target.arch {
            TargetArch::X86_64 => common::pipeline::compile_native_function::<
                x86_64::backend::X86_64Backend,
            >(&view, func, native_ctx)?,
            TargetArch::AArch64 => common::pipeline::compile_native_function::<
                arm64::backend::Arm64Backend,
            >(&view, func, native_ctx)?,
            TargetArch::Riscv64 => {
                return Err(CodegenError::invalid(
                    "native C-ABI emission is not implemented for riscv64 yet",
                ));
            }
        };
        Ok((idx, artifact))
    };

    let mut artifacts: collections::Vec<(usize, FunctionArtifact)> =
        collections::Vec::with_capacity(lowered.module.functions.len());
    #[cfg(feature = "parallel")]
    {
        let n = lowered.module.functions.len();
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(n);
        if threads > 1 && n >= 16 {
            let chunk = n.div_ceil(threads);
            let mut chunk_results: collections::Vec<
                Result<collections::Vec<(usize, FunctionArtifact)>, CodegenError>,
            > = collections::Vec::new();
            std::thread::scope(|s| {
                let mut handles = collections::Vec::new();
                for (ci, f_chunk) in lowered.module.functions.chunks(chunk).enumerate() {
                    let base = ci * chunk;
                    handles.push(s.spawn(move || {
                        let mut out = collections::Vec::with_capacity(f_chunk.len());
                        for (off, func) in f_chunk.iter().enumerate() {
                            out.push(compile_one(base + off, func)?);
                        }
                        Ok(out)
                    }));
                }
                for h in handles {
                    chunk_results.push(h.join().unwrap());
                }
            });
            for r in chunk_results {
                artifacts.extend(r?);
            }
        } else {
            for (idx, func) in lowered.module.functions.iter().enumerate() {
                artifacts.push(compile_one(idx, func)?);
            }
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (idx, func) in lowered.module.functions.iter().enumerate() {
        artifacts.push(compile_one(idx, func)?);
    }

    // 2. Keep the first N SymbolIds identical to function indices (matching linker expectations).
    let single_text_sec_id = SectionId(0);
    let mut func_sections: collections::Vec<SectionId> =
        collections::Vec::with_capacity(artifacts.len());
    let mut func_offsets: collections::Vec<usize> =
        collections::Vec::with_capacity(artifacts.len());
    let mut cursor = 0usize;
    let mut next_sec_id = if split_sections {
        if artifacts.is_empty() {
            1u32
        } else {
            0u32
        }
    } else {
        1u32
    };
    for (idx, artifact) in &artifacts {
        let func_len = artifact.text.len();
        let meta = &lowered.functions[*idx];
        let (fn_sec_id, fn_off) = if split_sections {
            let sid = SectionId(next_sec_id);
            next_sec_id += 1;
            (sid, 0usize)
        } else {
            let aligned = align_up(cursor, 16);
            cursor = aligned + func_len;
            (single_text_sec_id, aligned)
        };
        symbols.push(SymbolDef {
            id: SymbolId(*idx as u32),
            name: meta.name.clone(),
            section: fn_sec_id,
            offset: fn_off as u64,
            size: func_len as u64,
            linkage: if meta.exported {
                SymbolLinkage::Global
            } else {
                SymbolLinkage::Local
            },
            kind: SymbolKind::Function,
        });
        func_sections.push(fn_sec_id);
        func_offsets.push(fn_off);
    }

    // Export aliases come after primary function symbols.
    for (func_idx, alias_name) in &lowered.export_aliases {
        let mut sym = symbols
            .get(*func_idx as usize)
            .ok_or_else(|| CodegenError::invalid("invalid export alias function index"))?
            .clone();
        sym.id = SymbolId(symbols.len() as u32);
        sym.name = alias_name.clone();
        sym.linkage = SymbolLinkage::Global;
        symbols.push(sym);
    }

    // Lay out any constant pool entries from MachineModule.
    let single_rodata_sec_id = SectionId(next_sec_id);
    if !split_sections {
        next_sec_id += 1;
    }
    let mut const_sym_ids: collections::Vec<SymbolId> =
        collections::Vec::with_capacity(lowered.module.consts.len());
    let mut split_rodata_sections: collections::Vec<SectionData> = collections::Vec::new();
    for c in &lowered.module.consts {
        let align = (c.align.max(1) as usize).next_power_of_two();
        let sym_id = SymbolId(symbols.len() as u32);
        let cname = format!("__const_{}", c.id.0);
        if split_sections {
            let sid = SectionId(next_sec_id);
            next_sec_id += 1;
            symbols.push(SymbolDef {
                id: sym_id,
                name: cname.clone(),
                section: sid,
                offset: 0,
                size: c.bytes.len() as u64,
                linkage: SymbolLinkage::Local,
                kind: SymbolKind::ConstPool,
            });
            split_rodata_sections.push(SectionData {
                id: sid,
                kind: SectionKind::Rodata,
                name: format!(".rodata.{cname}"),
                align: align as u32,
                bytes: c.bytes.clone(),
                bss_size: 0,
            });
        } else {
            if (align as u32) > rodata_align {
                rodata_align = align as u32;
            }
            let padded = align_up(rodata_bytes.len(), align);
            rodata_bytes.resize(padded, 0);
            symbols.push(SymbolDef {
                id: sym_id,
                name: cname,
                section: single_rodata_sec_id,
                offset: padded as u64,
                size: c.bytes.len() as u64,
                linkage: SymbolLinkage::Local,
                kind: SymbolKind::ConstPool,
            });
            rodata_bytes.extend_from_slice(&c.bytes);
        }
        const_sym_ids.push(sym_id);
    }

    let mut intern_extern = |name: &str, kind: ExternSymbolKind| -> ExternSymbolId {
        if let Some(existing) = extern_symbols
            .iter()
            .find(|s| s.name.as_str() == name && s.kind == kind)
        {
            return existing.id;
        }
        let id = ExternSymbolId(extern_symbols.len() as u32);
        extern_symbols.push(ExternSymbol {
            id,
            name: String::from(name),
            kind,
        });
        id
    };

    // 3. Assemble .text (single or per-function sections) and emit abstract relocations.
    for (((idx, artifact), fn_sec_id), base_offset) in artifacts
        .into_iter()
        .zip(func_sections.into_iter())
        .zip(func_offsets.into_iter())
    {
        let fn_bytes = artifact.text.finish();
        if split_sections {
            let meta = &lowered.functions[idx];
            let sec_name = if meta.exported && !meta.name.is_empty() {
                format!(".text.{}", meta.name)
            } else {
                format!(".text.f{idx}")
            };
            sections.push(SectionData {
                id: fn_sec_id,
                kind: SectionKind::Text,
                name: sec_name,
                align: 16,
                bytes: fn_bytes,
                bss_size: 0,
            });
        } else {
            let pad = base_offset - text_bytes.len();
            if pad > 0 {
                emit_nop_padding_for(target.arch, &mut text_bytes, pad);
            }
            text_bytes.extend_from_slice(&fn_bytes);
        }

        for patch in artifact.local_ptr_patches {
            relocations.push(Relocation {
                section: fn_sec_id,
                offset: (base_offset + patch.literal_offset) as u64,
                kind: RelocKind::Abs64,
                target: RelocTarget::SectionOffset {
                    section: fn_sec_id,
                    offset: (base_offset + patch.target_offset) as u64,
                },
                addend: 0,
            });
        }

        for patch in artifact.const_pool_patches {
            let const_sym = const_sym_ids
                .get(patch.const_id.0 as usize)
                .copied()
                .ok_or_else(|| {
                    CodegenError::unlinkable("const pool patch references unknown const")
                })?;
            match target.arch {
                TargetArch::X86_64 | TargetArch::Riscv64 => {
                    relocations.push(Relocation {
                        section: fn_sec_id,
                        offset: (base_offset + patch.literal_offset) as u64,
                        kind: RelocKind::Abs64,
                        target: RelocTarget::LocalSymbol(const_sym),
                        addend: 0,
                    });
                }
                TargetArch::AArch64 => {
                    let off = (base_offset + patch.literal_offset) as u64;
                    relocations.push(Relocation {
                        section: fn_sec_id,
                        offset: off,
                        kind: RelocKind::Arm64AdrpPage21,
                        target: RelocTarget::LocalSymbol(const_sym),
                        addend: 0,
                    });
                    relocations.push(Relocation {
                        section: fn_sec_id,
                        offset: off + 4,
                        kind: RelocKind::Arm64AddPageOff12,
                        target: RelocTarget::LocalSymbol(const_sym),
                        addend: 0,
                    });
                }
            }
        }

        for patch in artifact.native_relocs {
            let reloc_target = match patch.target {
                NativeRelocTarget::LocalFunc(fid) => RelocTarget::LocalSymbol(SymbolId(fid.0)),
                NativeRelocTarget::ExternFunc(ext_idx) => {
                    let name = lowered
                        .extern_funcs
                        .get(ext_idx as usize)
                        .ok_or_else(|| CodegenError::unlinkable("unknown extern func index"))?;
                    RelocTarget::ExternSymbol(intern_extern(name, ExternSymbolKind::Function))
                }
                NativeRelocTarget::ExternGlobal(glob_idx) => {
                    let name = lowered
                        .extern_globals
                        .get(glob_idx as usize)
                        .ok_or_else(|| CodegenError::unlinkable("unknown extern global index"))?;
                    let is_tls = lowered
                        .extern_globals_tls
                        .get(glob_idx as usize)
                        .copied()
                        .unwrap_or(false);
                    let kind = if is_tls {
                        ExternSymbolKind::TlsData
                    } else {
                        ExternSymbolKind::Data
                    };
                    RelocTarget::ExternSymbol(intern_extern(name, kind))
                }
                NativeRelocTarget::RuntimeSymbol(name) => {
                    RelocTarget::ExternSymbol(intern_extern(name, ExternSymbolKind::Function))
                }
            };
            relocations.push(Relocation {
                section: fn_sec_id,
                offset: (base_offset + patch.offset) as u64,
                kind: patch.kind,
                target: reloc_target,
                addend: patch.addend,
            });
        }
    }

    if split_sections {
        if sections.is_empty() {
            sections.push(SectionData {
                id: single_text_sec_id,
                kind: SectionKind::Text,
                name: String::from(".text"),
                align: 16,
                bytes: collections::Vec::new(),
                bss_size: 0,
            });
        }
        sections.extend(split_rodata_sections);
    } else {
        sections.push(SectionData {
            id: single_text_sec_id,
            kind: SectionKind::Text,
            name: String::from(".text"),
            align: 16,
            bytes: text_bytes,
            bss_size: 0,
        });
        if !rodata_bytes.is_empty() {
            sections.push(SectionData {
                id: single_rodata_sec_id,
                kind: SectionKind::Rodata,
                name: String::from(".rodata"),
                align: rodata_align,
                bytes: rodata_bytes,
                bss_size: 0,
            });
        }
    }

    Ok(CompiledObject {
        target,
        sections,
        symbols,
        extern_symbols,
        relocations,
        trap_sites: collections::Vec::new(),
    })
}
