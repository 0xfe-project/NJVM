//! NJVM-IR v2 function and module structures.

use alloc::string::String;
use serde::{Deserialize, Serialize};

use crate::collections::Vec;

use super::op::{LabelId, Op};
use super::types::{AbiType, ConstVal, TargetLayout, Type};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FunctionType {
    pub params: Vec<Type>,
    pub results: Vec<Type>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InitExpr {
    Const(ConstVal),
    GlobalGet(u32),
}

impl InitExpr {
    pub fn i32(v: i32) -> Self {
        InitExpr::Const(ConstVal::I32(v))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SegmentMode {
    Active { index: u32, offset: InitExpr },
    Passive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TableType {
    pub min: u32,
    pub max: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ElementSegment {
    pub mode: SegmentMode,
    pub funcs: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MemoryType {
    pub min: u32,
    pub max: Option<u32>,
    pub shared: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GlobalType {
    pub ty: Type,
    pub mutable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Global {
    pub ty: GlobalType,
    pub init: InitExpr,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DataSegment {
    pub mode: SegmentMode,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DataLabelFixup {
    pub segment: u32,
    pub offset: u32,
    pub function: u32,
    pub label: LabelId,
}

/// Target of a 64-bit absolute relocation inside static initialized data.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DataReloc {
    pub offset: u64,
    pub target: DataRelocTarget,
    #[serde(default)]
    pub addend: i64,
}

/// Exported static data/BSS symbol defined inside the module's data image.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DataSymbol {
    pub name: String,
    pub offset: u64,
    pub size: u64,
    #[serde(default)]
    pub is_bss: bool,
    #[serde(default)]
    pub is_tls: bool,
    #[serde(default)]
    pub weak: bool,
    #[serde(default)]
    pub is_local: bool,
    #[serde(default)]
    pub align: u32,
    #[serde(default)]
    pub bind_name: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Tag {
    pub params: Vec<Type>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ImportKind {
    Function(u32),
    Table(TableType),
    Memory(MemoryType),
    Global(GlobalType),
    Tag(Tag),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Import {
    pub module: String,
    pub name: String,
    pub kind: ImportKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportKind {
    Function,
    Table,
    Memory,
    Global,
    Tag,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Export {
    pub name: String,
    pub kind: ExportKind,
    pub index: u32,
}

/// External host data symbol (e.g. stdin, stdout, stderr, environ, __stdoutp).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExternGlobal {
    pub name: String,
    pub ty: Type,
    pub mutable: bool,
    pub size: u32,
    pub align: u32,
}

/// One field inside an AbiStructLayout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AbiField {
    pub offset: u32,
    pub ty: AbiType,
}

/// Declarative C ABI layout of a struct or union passed/returned by value.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AbiStructLayout {
    pub size: u32,
    pub align: u32,
    pub fields: Vec<AbiField>,
}

/// Signature for a platform-independent CallC / CallCIndirect.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CallCSig {
    pub params: Vec<AbiType>,
    pub ret: AbiType,
    pub fixed_args: Option<u32>,
}

/// An external C function declaration.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExternFunc {
    pub name: String,
    pub sig: u32,
}

/// An NJVM-IR v2 module.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Module {
    #[serde(default = "TargetLayout::wasm32")]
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
    #[serde(default)]
    pub data_label_fixups: Vec<DataLabelFixup>,
    pub stack_pointer: Option<u32>,
    pub tls_base: Option<u32>,
    #[serde(default)]
    pub abi_structs: Vec<AbiStructLayout>,
    #[serde(default)]
    pub call_c_sigs: Vec<CallCSig>,
    #[serde(default)]
    pub extern_funcs: Vec<ExternFunc>,
    #[serde(default)]
    pub extern_globals: Vec<ExternGlobal>,
    #[serde(default)]
    pub data_relocs: Vec<DataReloc>,
    #[serde(default)]
    pub data_symbols: Vec<DataSymbol>,
    #[serde(default)]
    pub weak_exports: Vec<String>,
    /// Optional C ABI signature indices `(func_index, call_c_sig_index)` for defined
    /// functions whose external calling convention includes aggregate parameters or
    /// aggregate returns (e.g. structs, unions, 128-bit integers).
    #[serde(default)]
    pub func_c_abi_sigs: Vec<(u32, u32)>,
    /// Indices into `extern_globals` that refer to ELF/native thread-local (`STT_TLS`) symbols.
    #[serde(default)]
    pub extern_tls_globals: Vec<u32>,
    /// Optional native thread-local initialized data (`.tdata`) bytes.
    #[serde(default)]
    pub tls_data: Vec<u8>,
    /// Optional native thread-local zero-initialized size (`.tbss`) in bytes.
    #[serde(default)]
    pub tls_bss_size: u64,
}

impl Module {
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
            tls_data: Vec::new(),
            tls_bss_size: 0,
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
