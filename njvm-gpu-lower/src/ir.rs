//! Backend-neutral structured GPU IR produced by `njvm-gpu-lower`.
//!
//! Shared by `njvm-spirv` (Vulkan 1.2+ SPIR-V 1.5 + PhysicalStorageBuffer64)
//! and future `njvm-metal` (native MSL 3.x).

use njvm_ir::{AtomicOp, BinaryOp, ConstVal, GpuBarrierKind, GpuBuiltin, GpuScope, Type, UnaryOp};

/// Complete lowered GPU module ready for SPIR-V or MSL emission.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuModule {
    pub shared_vars: Vec<GpuSharedDecl>,
    pub kernels: Vec<GpuKernelFn>,
}

/// Workgroup-shared memory variable declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuSharedDecl {
    pub name: String,
    pub elem_ty: GpuScalarType,
    pub elem_count: u32,
    pub align: u32,
    /// True if synthesized internally by the restructurizer (e.g., barrier reconvergence flags).
    pub internal: bool,
}

/// Scalar value types in lowered GPU IR (64-bit pointers are represented as `U64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuScalarType {
    Bool,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

impl GpuScalarType {
    pub fn from_ir(ty: Type) -> Self {
        match ty {
            Type::I8 | Type::I16 | Type::I32 => Self::I32,
            Type::U8 | Type::U16 | Type::U32 => Self::U32,
            Type::I64 => Self::I64,
            Type::U64 | Type::Ptr => Self::U64,
            Type::F32 => Self::F32,
            Type::F64 => Self::F64,
            Type::V128 => Self::U64,
        }
    }

    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Bool | Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub const fn is_64(self) -> bool {
        matches!(self, Self::I64 | Self::U64 | Self::F64)
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::I32 | Self::I64)
    }
}

/// Memory access width and signedness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuMemWidth {
    I8,
    U8,
    I16,
    U16,
    I32,
    I64,
    F32,
    F64,
    U64,
}

impl GpuMemWidth {
    pub fn from_ir(m: njvm_ir::MemType) -> Self {
        match m {
            njvm_ir::MemType::I8 => Self::I8,
            njvm_ir::MemType::U8 => Self::U8,
            njvm_ir::MemType::I16 => Self::I16,
            njvm_ir::MemType::U16 => Self::U16,
            njvm_ir::MemType::I32 => Self::I32,
            njvm_ir::MemType::I64 => Self::I64,
            njvm_ir::MemType::F32 => Self::F32,
            njvm_ir::MemType::F64 => Self::F64,
            njvm_ir::MemType::Ptr | njvm_ir::MemType::V128 => Self::U64,
        }
    }

    pub const fn byte_size(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 | Self::U64 => 8,
        }
    }

    pub const fn scalar_type(self) -> GpuScalarType {
        match self {
            Self::I8 | Self::I16 | Self::I32 => GpuScalarType::I32,
            Self::U8 | Self::U16 => GpuScalarType::U32,
            Self::I64 => GpuScalarType::I64,
            Self::U64 => GpuScalarType::U64,
            Self::F32 => GpuScalarType::F32,
            Self::F64 => GpuScalarType::F64,
        }
    }
}

/// Kernel parameter passed via push constants / uniform parameter block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuParam {
    pub name: String,
    pub ty: GpuScalarType,
    /// Byte offset in the push-constant / argument buffer.
    pub offset: u32,
}

/// Diagnostics summarizing which Shady transformations fired for a kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoweredKernelStats {
    pub had_irreducible_cfg: bool,
    pub had_recursion: bool,
    pub had_indirect_calls: bool,
    pub had_divergent_barriers: bool,
    pub uses_call_stack: bool,
    pub uses_barrier_reconvergence: bool,
    pub fn_table_entries: usize,
    pub state_count: usize,
}

/// A single lowered, 100% structured GPU compute kernel.
///
/// Contains zero unstructured jumps, zero recursive calls, zero function pointers,
/// and all barriers guaranteed at uniform control-flow positions.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuKernelFn {
    pub name: String,
    pub workgroup_size: [u32; 3],
    /// Kernel ABI parameters (loaded from push constants at kernel entry).
    pub params: Vec<GpuParam>,
    /// All private scalar locals (`0..locals.len()`).
    pub locals: Vec<GpuScalarType>,
    /// Size of the private `u64` call stack array (0 if no calls/recursion).
    pub call_stack_slots: u32,
    /// Size of the private `u64` argument-passing register file (0 if no calls).
    pub arg_reg_slots: u32,
    /// Structured statement body.
    pub body: Vec<GpuStmt>,
    /// Transformation diagnostics.
    pub stats: LoweredKernelStats,
}

/// Pure value-producing expression in lowered GPU IR.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuExpr {
    Const {
        ty: GpuScalarType,
        val: ConstVal,
    },
    BoolConst(bool),
    LocalGet(u32),
    /// Load a kernel parameter from push constants by parameter index.
    ParamGet(u32),
    /// Read a built-in GPU/SIMT coordinate (produces `U32`).
    Builtin(GpuBuiltin),
    /// Read from private call stack: `call_stack[index]` (produces `U64`).
    CallStackLoad {
        index: Box<GpuExpr>,
    },
    /// Read from private arg register file: `arg_regs[slot]` (produces `U64`).
    ArgRegLoad(u32),
    /// Load from 64-bit global device pointer (`PhysicalStorageBuffer64` / Metal `device`).
    GlobalLoad {
        addr: Box<GpuExpr>,
        width: GpuMemWidth,
        align: u32,
    },
    /// Load from workgroup-shared memory variable `shared_vars[var_idx]` at `byte_offset`.
    SharedLoad {
        var_idx: u32,
        byte_offset: Box<GpuExpr>,
        width: GpuMemWidth,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<GpuExpr>,
        rhs: Box<GpuExpr>,
        /// Operand type.
        op_ty: GpuScalarType,
        /// Result type (`I32` for comparisons, else `op_ty`).
        res_ty: GpuScalarType,
    },
    Unary {
        op: UnaryOp,
        val: Box<GpuExpr>,
        ty: GpuScalarType,
    },
    Convert {
        from: GpuScalarType,
        to: GpuScalarType,
        val: Box<GpuExpr>,
    },
    Bitcast {
        from: GpuScalarType,
        to: GpuScalarType,
        val: Box<GpuExpr>,
    },
    Select {
        cond: Box<GpuExpr>,
        then_val: Box<GpuExpr>,
        else_val: Box<GpuExpr>,
        ty: GpuScalarType,
    },
}

/// Structured statement in lowered GPU IR.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuStmt {
    Nop,
    LocalSet {
        idx: u32,
        val: GpuExpr,
    },
    /// Write to private call stack: `call_stack[index] = val` (`val` is `U64`).
    CallStackStore {
        index: GpuExpr,
        val: GpuExpr,
    },
    /// Write to private arg register file: `arg_regs[slot] = val` (`val` is `U64`).
    ArgRegStore {
        slot: u32,
        val: GpuExpr,
    },
    /// Store to 64-bit global device pointer.
    GlobalStore {
        addr: GpuExpr,
        val: GpuExpr,
        width: GpuMemWidth,
        align: u32,
    },
    /// Store to workgroup-shared memory variable `shared_vars[var_idx]` at `byte_offset`.
    SharedStore {
        var_idx: u32,
        byte_offset: GpuExpr,
        val: GpuExpr,
        width: GpuMemWidth,
    },
    /// Volatile load from 64-bit global device pointer into `dest`.
    GlobalVolatileLoad {
        addr: GpuExpr,
        width: GpuMemWidth,
        align: u32,
        dest: u32,
    },
    /// Volatile load from workgroup-shared memory variable into `dest`.
    SharedVolatileLoad {
        var_idx: u32,
        byte_offset: GpuExpr,
        width: GpuMemWidth,
        dest: u32,
    },
    /// Volatile store to 64-bit global device pointer.
    GlobalVolatileStore {
        addr: GpuExpr,
        val: GpuExpr,
        width: GpuMemWidth,
        align: u32,
    },
    /// Volatile store to workgroup-shared memory variable.
    SharedVolatileStore {
        var_idx: u32,
        byte_offset: GpuExpr,
        val: GpuExpr,
        width: GpuMemWidth,
    },
    /// Atomic RMW/load/store on 64-bit global device pointer.
    GlobalAtomic {
        op: AtomicOp,
        width: u8,
        addr: GpuExpr,
        val: Option<GpuExpr>,
        replacement: Option<GpuExpr>,
        dest: Option<u32>,
    },
    /// Atomic RMW/load/store on workgroup-shared variable.
    SharedAtomic {
        op: AtomicOp,
        var_idx: u32,
        byte_offset: GpuExpr,
        val: Option<GpuExpr>,
        replacement: Option<GpuExpr>,
        dest: Option<u32>,
    },
    /// Uniform execution/memory barrier.
    Barrier {
        kind: GpuBarrierKind,
        scope: GpuScope,
    },
    /// Structured conditional.
    If {
        cond: GpuExpr,
        then_body: Vec<GpuStmt>,
        else_body: Vec<GpuStmt>,
    },
    /// Structured multi-way switch on a `u32` scrutinee.
    Switch {
        scrutinee: GpuExpr,
        cases: Vec<(u32, Vec<GpuStmt>)>,
        default: Vec<GpuStmt>,
    },
    /// Structured infinite loop (exited via `Break`).
    Loop {
        /// True if this loop is the uniform workgroup reconvergence loop.
        uniform: bool,
        body: Vec<GpuStmt>,
    },
    /// Break out of the innermost enclosing `Loop`.
    Break,
    /// Continue to the header of the innermost enclosing `Loop`.
    Continue,
    /// Return from the kernel entry point.
    Return,
}
