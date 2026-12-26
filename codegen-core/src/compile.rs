//! Unified `codegen-core` compilation entry point producing `CompiledArtifact`.
//!
//! Both NJVM Native64 and Wasm frontends lower into the shared SSA-IR and enter
//! `compile_artifact` to run shared optimization, MachineIR lowering, register
//! allocation, and ISA emission, yielding one uniform `CompiledArtifact`
//! (sections, symbols, extern symbols, relocations, trap sites, and metadata)
//! consumed by both `jit-core` and `aot-core`.

use tracked_alloc::string::String;

use crate::arch;
use crate::collections::Vec;
use crate::error::CodegenError;
use crate::machine::{
    lower_module_with_table_dispatch_modes, lower_native_ssa_module, optimize_module,
    LowerModuleInput,
};
use crate::native::NativeSsaModule;
use crate::object::{
    ArtifactFrontend, ArtifactMetadata, CompiledArtifact, FunctionMetadata, SectionData,
    SectionId, SectionKind, SymbolKind, SymbolLinkage,
};
use crate::optimization::OptimizationLevel;
use crate::runtime_abi::{SelfAbsoluteFunctionRange, TableDispatchMode};
use crate::target::TargetSpec;

/// Static data section attached during compilation (for example WCC's
/// initialized static image `__wcc_data`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticDataInput {
    pub section_name: String,
    pub align: u32,
    pub bytes: Vec<u8>,
    /// If present, external relocations targeting this symbol name are bound
    /// directly to offset 0 of this data section inside the produced artifact.
    pub bind_extern_symbol: Option<String>,
}

/// Wasm frontend input lowered to shared SSA-IR and ready for unified
/// MachineIR lowering, optimization, register allocation, and artifact emission.
#[derive(Clone, Debug)]
pub struct WasmCompileInput {
    pub target: TargetSpec,
    pub level: OptimizationLevel,
    pub module: LowerModuleInput,
    pub table_dispatch_modes: Vec<TableDispatchMode>,
    pub self_absolute_range: SelfAbsoluteFunctionRange,
    pub memory0_is64: Option<bool>,
    pub memory0_shared: Option<bool>,
}

/// NJVM Native64 frontend input lowered to shared SSA-IR and ready for unified
/// MachineIR lowering, optimization, register allocation, and artifact emission.
#[derive(Clone, Debug)]
pub struct NjvmCompileInput {
    pub module: NativeSsaModule,
    pub level: OptimizationLevel,
    pub static_data: Option<StaticDataInput>,
}

/// Unified compilation request accepted by `codegen_core::compile_artifact`.
#[derive(Clone, Debug)]
pub enum CompileInput {
    NjvmNative(NjvmCompileInput),
    Wasm(WasmCompileInput),
}

/// Unified `codegen-core` compilation entry point for both NJVM and Wasm
/// frontends.
pub fn compile_artifact(input: CompileInput) -> Result<CompiledArtifact, CodegenError> {
    match input {
        CompileInput::NjvmNative(njvm_in) => compile_njvm_artifact(njvm_in),
        CompileInput::Wasm(wasm_in) => compile_wasm_artifact(wasm_in),
    }
}

fn compile_njvm_artifact(input: NjvmCompileInput) -> Result<CompiledArtifact, CodegenError> {
    let level = input.level;
    let lowered = lower_native_ssa_module(&input.module, level).map_err(CodegenError::from)?;
    let obj = arch::compile_native_machine_module_to_object(&lowered)?;

    let mut functions = Vec::with_capacity(lowered.functions.len());
    for (idx, meta) in lowered.functions.iter().enumerate() {
        let sym = obj
            .symbols
            .get(idx)
            .ok_or_else(|| CodegenError::invalid("missing function symbol in compiled object"))?;
        functions.push(FunctionMetadata {
            func_index: idx as u32,
            symbol: sym.id,
            name: sym.name.clone(),
            text_offset: sym.offset,
            text_size: sym.size,
            frame_bytes: meta.total_frame_bytes,
            exported: meta.exported,
            internal_entry_offset: 0,
            frame_prefix_slots: 0,
            body_local_error_offset: 0,
        });
    }

    let mut artifact = CompiledArtifact {
        object: obj,
        metadata: ArtifactMetadata {
            frontend: ArtifactFrontend::NjvmNative,
            optimization_level: level,
            functions,
        },
    };

    if let Some(static_data) = input.static_data {
        artifact.attach_data_section(
            &static_data.section_name,
            static_data.align,
            static_data.bytes,
            static_data.bind_extern_symbol.as_deref(),
        );
    }

    Ok(artifact)
}

fn compile_wasm_artifact(input: WasmCompileInput) -> Result<CompiledArtifact, CodegenError> {
    let mut module_input = input.module;
    let backend = {
        module_input.backend.optimization_level = input.level;
        module_input.backend
    };
    let mut lowered = lower_module_with_table_dispatch_modes(
        module_input,
        &input.table_dispatch_modes,
        input.self_absolute_range,
    )
    .map_err(CodegenError::from)?;
    lowered.abi.memory0_is64 = input.memory0_is64;
    lowered.abi.memory0_shared = input.memory0_shared;
    optimize_module(&mut lowered.module);
    if backend.is_32bit_gp_target() {
        lowered
            .module
            .validate_32bit_gp_target(backend.first_fp_reg())
            .map_err(CodegenError::from)?;
    }
    let (obj, emitted_offsets) =
        arch::compile_module_to_object_with_offsets(input.target, &lowered.module, &lowered.abi)?;

    let fn_syms: Vec<&crate::object::SymbolDef> = obj
        .symbols
        .iter()
        .filter(|sym| sym.kind == SymbolKind::Function)
        .collect();
    let mut functions = Vec::with_capacity(emitted_offsets.len());
    for (sym, emitted) in fn_syms.into_iter().zip(emitted_offsets.into_iter()) {
        let fn_abi = lowered.abi.functions.get(emitted.func_id.0 as usize);
        let frame_bytes = fn_abi.map_or(0, |a| u32::from(a.total_frame_slots) * 8);
        let frame_prefix_slots = fn_abi.map_or(0, |a| u32::from(a.frame_prefix_slots));
        functions.push(FunctionMetadata {
            func_index: emitted.func_id.0,
            symbol: sym.id,
            name: sym.name.clone(),
            text_offset: sym.offset,
            text_size: sym.size,
            frame_bytes,
            exported: sym.linkage == SymbolLinkage::Global,
            internal_entry_offset: emitted.internal_entry_offset,
            frame_prefix_slots,
            body_local_error_offset: emitted.body_local_error_offset,
        });
    }

    Ok(CompiledArtifact {
        object: obj,
        metadata: ArtifactMetadata {
            frontend: ArtifactFrontend::Wasm,
            optimization_level: input.level,
            functions,
        },
    })
}

/// Ensure a compiled artifact has at least one section with valid IDs.
pub fn validate_artifact_sections(artifact: &CompiledArtifact) -> Result<(), CodegenError> {
    let has_text = artifact
        .object
        .sections
        .iter()
        .any(|s| s.kind == SectionKind::Text);
    if !has_text {
        return Err(CodegenError::invalid(
            "compiled artifact must contain a Text section",
        ));
    }
    for s in &artifact.object.sections {
        if !s.align.is_power_of_two() {
            return Err(CodegenError::invalid("section alignment must be power of two"));
        }
        if s.kind == SectionKind::Bss && !s.bytes.is_empty() {
            return Err(CodegenError::invalid("BSS section must not have initialized bytes"));
        }
        let _ = SectionData {
            id: SectionId(s.id.0),
            kind: s.kind,
            name: String::new(),
            align: s.align,
            bytes: Vec::new(),
            bss_size: s.bss_size,
        };
    }
    Ok(())
}
