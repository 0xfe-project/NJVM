//! NJVM-IR v2 function and module structures.

use alloc::string::String;

use crate::collections::Vec;

use super::op::{LabelId, Op};
use super::types::{AbiType, ConstVal, TargetLayout, Type};

#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub params: Vec<Type>,
    pub results: Vec<Type>,
    pub locals: Vec<Type>,
    pub body: Vec<Op>,
}

impl Function {
    pub fn new(params: Vec<Type>, results: Vec<Type>, locals: Vec<Type>) -> Self {
        Function {
            params,
            results,
            locals,
            body: Vec::new(),
        }
    }

    pub fn signature(&self) -> FunctionType {
        FunctionType {
            params: self.params.clone(),
            results: self.results.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FunctionType {
    pub params: Vec<Type>,
    pub results: Vec<Type>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InitExpr {
    Const(ConstVal),
    GlobalGet(u32),
}

impl InitExpr {
    pub fn i32(v: i32) -> Self {
        InitExpr::Const(ConstVal::I32(v))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InlineHint {
    Never,
    Always,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SegmentMode {
    Active { index: u32, offset: InitExpr },
    Passive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TableType {
    pub min: u32,
    pub max: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ElementSegment {
    pub mode: SegmentMode,
    pub funcs: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryType {
    pub min: u32,
    pub max: Option<u32>,
    pub shared: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GlobalType {
    pub ty: Type,
    pub mutable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Global {
    pub ty: GlobalType,
    pub init: InitExpr,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DataSegment {
    pub mode: SegmentMode,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DataLabelFixup {
    pub segment: u32,
    pub offset: u32,
    pub function: u32,
    pub label: LabelId,
}

/// Target of a 64-bit absolute relocation inside static initialized data.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DataRelocTarget {
    /// Local data offset inside the module's initialized data section.
    DataOffset(u64),
    /// Local data offset inside the module's zero-initialized BSS section.
    BssOffset(u64),
    /// Local function defined in `module.functions[idx]`.
    LocalFunc(u32),
    /// External symbol resolved by the native linker.
    ExternSymbol(String),
}

/// 64-bit absolute relocation applied at `offset` inside the module's static data image.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DataReloc {
    pub offset: u64,
    pub target: DataRelocTarget,
    pub addend: i64,
}

/// Exported static data/BSS symbol defined inside the module's data image.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DataSymbol {
    pub name: String,
    pub offset: u64,
    pub size: u64,
    pub is_bss: bool,
    pub is_tls: bool,
    pub weak: bool,
    pub is_local: bool,
    pub align: u32,
    pub bind_name: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Tag {
    pub params: Vec<Type>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ImportKind {
    Function(u32),
    Table(TableType),
    Memory(MemoryType),
    Global(GlobalType),
    Tag(Tag),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Import {
    pub module: String,
    pub name: String,
    pub kind: ImportKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExportKind {
    Function,
    Table,
    Memory,
    Global,
    Tag,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Export {
    pub name: String,
    pub kind: ExportKind,
    pub index: u32,
}

/// External host data symbol (e.g. stdin, stdout, stderr, environ, __stdoutp).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternGlobal {
    pub name: String,
    pub ty: Type,
    pub mutable: bool,
    pub size: u32,
    pub align: u32,
}

/// One field inside an AbiStructLayout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AbiField {
    pub offset: u32,
    pub ty: AbiType,
}

/// Declarative C ABI layout of a struct or union passed/returned by value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AbiStructLayout {
    pub size: u32,
    pub align: u32,
    pub fields: Vec<AbiField>,
}

/// Signature for a platform-independent CallC / CallCIndirect.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CallCSig {
    pub params: Vec<AbiType>,
    pub ret: AbiType,
    pub fixed_args: Option<u32>,
}

/// An external C function declaration.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternFunc {
    pub name: String,
    pub sig: u32,
    pub noreturn: bool,
}

/// Compute kernel entry-point metadata for GPU targets.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GpuKernel {
    /// Index into `module.functions`.
    pub func_idx: u32,
    /// Exported kernel entry-point name.
    pub name: String,
    /// Compile-time workgroup dimensions `[x, y, z]`.
    pub workgroup_size: [u32; 3],
}

/// Workgroup-shared memory allocation for GPU targets.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GpuSharedVar {
    /// Optional symbol/debug name.
    pub name: String,
    /// Element scalar type.
    pub elem_ty: Type,
    /// Number of elements (1 for a scalar).
    pub elem_count: u32,
    /// Requested alignment in bytes (0 = natural alignment).
    pub align: u32,
}

/// An NJVM-IR v2 module.
#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    pub target_layout: TargetLayout,
    pub types: Vec<FunctionType>,
    pub imports: Vec<Import>,
    pub functions: Vec<Function>,
    pub tables: Vec<TableType>,
    pub memories: Vec<MemoryType>,
    pub globals: Vec<Global>,
    pub tags: Vec<Tag>,
    pub exports: Vec<Export>,
    pub start: Option<u32>,
    pub elements: Vec<ElementSegment>,
    pub data: Vec<DataSegment>,
    pub data_label_fixups: Vec<DataLabelFixup>,
    pub stack_pointer: Option<u32>,
    pub tls_base: Option<u32>,
    pub abi_structs: Vec<AbiStructLayout>,
    pub call_c_sigs: Vec<CallCSig>,
    pub extern_funcs: Vec<ExternFunc>,
    pub extern_globals: Vec<ExternGlobal>,
    pub data_relocs: Vec<DataReloc>,
    pub data_symbols: Vec<DataSymbol>,
    pub weak_exports: Vec<String>,
    /// Optional C ABI signature indices `(func_index, call_c_sig_index)` for defined
    /// functions whose external calling convention includes aggregate parameters or
    /// aggregate returns (e.g. structs, unions, 128-bit integers).
    pub func_c_abi_sigs: Vec<(u32, u32)>,
    /// Indices into `extern_globals` that refer to ELF/native thread-local (`STT_TLS`) symbols.
    pub extern_tls_globals: Vec<u32>,
    pub inline_hints: Vec<(u32, InlineHint)>,
    pub cold_functions: Vec<u32>,
    pub cold_extern_funcs: Vec<u32>,
    /// Optional native thread-local initialized data (`.tdata`) bytes.
    pub tls_data: Vec<u8>,
    /// Optional native thread-local zero-initialized size (`.tbss`) in bytes.
    pub tls_bss_size: u64,
    /// GPU compute kernel entry points.
    pub gpu_kernels: Vec<GpuKernel>,
    /// GPU workgroup-shared memory variables.
    pub gpu_shared_vars: Vec<GpuSharedVar>,
}

impl Module {
    pub(crate) fn functions_the_linker_may_replace(&self) -> Vec<bool> {
        let mut replaceable = alloc::vec![false; self.functions.len()];
        let weak = self.exports.iter().filter(|export| {
            export.kind == ExportKind::Function && self.weak_exports.contains(&export.name)
        });
        for export in weak {
            if let Some(function) = replaceable.get_mut(export.index as usize) {
                *function = true;
            }
        }
        replaceable
    }

    pub fn new() -> Self {
        Self::with_target_layout(TargetLayout::wasm32())
    }

    pub fn with_target_layout(target_layout: TargetLayout) -> Self {
        Module {
            target_layout,
            types: Vec::new(),
            imports: Vec::new(),
            functions: Vec::new(),
            tables: Vec::new(),
            memories: Vec::new(),
            globals: Vec::new(),
            tags: Vec::new(),
            exports: Vec::new(),
            start: None,
            elements: Vec::new(),
            data: Vec::new(),
            data_label_fixups: Vec::new(),
            stack_pointer: None,
            tls_base: None,
            abi_structs: Vec::new(),
            call_c_sigs: Vec::new(),
            extern_funcs: Vec::new(),
            extern_globals: Vec::new(),
            data_relocs: Vec::new(),
            data_symbols: Vec::new(),
            weak_exports: Vec::new(),
            func_c_abi_sigs: Vec::new(),
            extern_tls_globals: Vec::new(),
            inline_hints: Vec::new(),
            cold_functions: Vec::new(),
            cold_extern_funcs: Vec::new(),
            tls_data: Vec::new(),
            tls_bss_size: 0,
            gpu_kernels: Vec::new(),
            gpu_shared_vars: Vec::new(),
        }
    }

    fn count_imports(&self, f: impl Fn(&ImportKind) -> bool) -> u32 {
        self.imports.iter().filter(|i| f(&i.kind)).count() as u32
    }

    pub fn imported_functions(&self) -> u32 {
        self.count_imports(|k| matches!(k, ImportKind::Function(_)))
    }
    pub fn imported_tables(&self) -> u32 {
        self.count_imports(|k| matches!(k, ImportKind::Table(_)))
    }
    pub fn imported_memories(&self) -> u32 {
        self.count_imports(|k| matches!(k, ImportKind::Memory(_)))
    }
    pub fn imported_globals(&self) -> u32 {
        self.count_imports(|k| matches!(k, ImportKind::Global(_)))
    }
    pub fn imported_tags(&self) -> u32 {
        self.count_imports(|k| matches!(k, ImportKind::Tag(_)))
    }
}

impl Default for Module {
    fn default() -> Self {
        Self::new()
    }
}
