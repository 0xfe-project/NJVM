//! NJVM-IR v2 operation (statement/control flow) enum, groups A-H.

use crate::collections::Vec;

use super::expr::Expr;
use super::types::{AtomicOp, ConstVal, GpuBarrierKind, GpuScope, MemType, OverflowOp, Type};

pub type LabelId = u32;

#[derive(Clone, Debug, PartialEq)]
pub struct Catch {
    pub tag: Option<u32>,
    pub bind: Vec<u32>,
    pub body: Vec<Op>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Label {
        id: LabelId,
        params: Vec<Type>,
    },
    Jmp {
        target: LabelId,
    },
    JmpIf {
        cond: Expr,
        target: LabelId,
    },
    BrTable {
        index: Expr,
        targets: Vec<LabelId>,
        default: LabelId,
    },
    GotoIndirect {
        target: Expr,
    },
    Store {
        ty: MemType,
        ptr: Expr,
        val: Expr,
        offset: u32,
        align: u32,
    },
    /// Volatile memory load: `dst = volatile_load(ptr, ty)`.
    /// Statement-level side-effecting op; never eliminated, hoisted, CSE'd, or forwarded.
    VolatileLoad {
        ptr: Expr,
        ty: MemType,
        dst: u32,
    },
    /// Volatile memory store: `volatile_store(ptr, ty, val)`.
    /// Statement-level side-effecting op; never eliminated, merged, hoisted, or forwarded.
    VolatileStore {
        ptr: Expr,
        ty: MemType,
        val: Expr,
    },
    /// Dynamic native stack allocation: allocates `size` bytes aligned to `align`
    /// (power of two, >= 1; native backend enforces at least 16-byte ABI stack alignment)
    /// and stores the resulting pointer in `dst`.
    Alloca {
        size: Expr,
        align: u32,
        dst: u32,
    },
    /// Save the current native stack pointer into `dst` (for scoped VLA reclamation).
    StackSave {
        dst: u32,
    },
    /// Restore the native stack pointer to a value previously saved by `StackSave`.
    StackRestore {
        ptr: Expr,
    },
    SimdStoreLane {
        width_bits: u8,
        lane: u8,
        ptr: Expr,
        vec: Expr,
        offset: u32,
        align: u32,
    },
    Block {
        body: Vec<Op>,
    },
    Loop {
        body: Vec<Op>,
    },
    If {
        cond: Expr,
        then_body: Vec<Op>,
        else_body: Vec<Op>,
    },
    Return {
        vals: Vec<Expr>,
    },
    Unreachable,
    Switch {
        scrutinee: Expr,
        cases: Vec<(ConstVal, Vec<Op>)>,
        default: Vec<Op>,
    },
    TypeSwitch {
        scrutinee: Expr,
        cases: Vec<(Type, Vec<Op>)>,
    },
    Call {
        func_idx: u32,
        args: Vec<Expr>,
    },
    CallIndirect {
        type_idx: u32,
        table_idx: u32,
        callee: Expr,
        args: Vec<Expr>,
    },
    CallC {
        func_idx: u32,
        sig_override: Option<u32>,
        args: Vec<Expr>,
        sret_dst: Option<Expr>,
        ret_local: Option<u32>,
    },
    CallCIndirect {
        sig_idx: u32,
        callee: Expr,
        args: Vec<Expr>,
        sret_dst: Option<Expr>,
        ret_local: Option<u32>,
    },
    ReturnCall {
        func_idx: u32,
        args: Vec<Expr>,
    },
    ReturnCallC {
        func_idx: u32,
        args: Vec<Expr>,
    },
    ReturnCallCIndirect {
        sig_idx: u32,
        callee: Expr,
        args: Vec<Expr>,
    },
    OverflowArith {
        op: OverflowOp,
        ty: Type,
        lhs: Expr,
        rhs: Expr,
        value: u32,
        overflowed: u32,
    },
    TryTable {
        body: Vec<Op>,
        catches: Vec<Catch>,
    },
    Throw {
        tag_idx: u32,
        args: Vec<Expr>,
    },
    Setjmp {
        buf: Expr,
        dest: u32,
    },
    Longjmp {
        buf: Expr,
        val: Expr,
    },
    Await {
        channel: Expr,
        fallback: Vec<Op>,
    },
    Yield {
        val: Expr,
    },
    LocalSet {
        idx: u32,
        val: Expr,
    },
    GlobalSet {
        idx: u32,
        val: Expr,
    },
    MemoryCopy {
        dest: Expr,
        src: Expr,
        len: Expr,
    },
    MemoryFill {
        dest: Expr,
        val: Expr,
        len: Expr,
    },
    MemoryInit {
        data_idx: u32,
        dest: Expr,
        src: Expr,
        len: Expr,
    },
    DataDrop {
        data_idx: u32,
    },
    MemorySize,
    MemoryGrow {
        delta: Expr,
    },
    Atomic {
        op: AtomicOp,
        width: u8,
        offset: u32,
        ptr: Option<Expr>,
        val: Option<Expr>,
        replacement: Option<Expr>,
        dest: Option<u32>,
    },
    Const {
        ty: Type,
        val: ConstVal,
    },
    Drop {
        val: Expr,
    },
    /// GPU/SIMT execution and/or memory barrier.
    GpuBarrier {
        kind: GpuBarrierKind,
        scope: GpuScope,
    },
    Nop,
}

impl Op {
    pub fn written_locals(&self) -> [Option<u32>; 2] {
        match self {
            Op::LocalSet { idx, .. } => [Some(*idx), None],
            Op::Setjmp { dest, .. } => [Some(*dest), None],
            Op::CallC { ret_local, .. } | Op::CallCIndirect { ret_local, .. } => [*ret_local, None],
            Op::Atomic { dest, .. } => [*dest, None],
            Op::VolatileLoad { dst, .. } | Op::Alloca { dst, .. } | Op::StackSave { dst } => {
                [Some(*dst), None]
            }
            Op::OverflowArith {
                value, overflowed, ..
            } => [Some(*value), Some(*overflowed)],
            _ => [None, None],
        }
    }

    pub fn written_locals_mut(&mut self) -> [Option<&mut u32>; 2] {
        match self {
            Op::LocalSet { idx, .. } => [Some(idx), None],
            Op::Setjmp { dest, .. } => [Some(dest), None],
            Op::CallC { ret_local, .. } | Op::CallCIndirect { ret_local, .. } => {
                [ret_local.as_mut(), None]
            }
            Op::Atomic { dest, .. } => [dest.as_mut(), None],
            Op::VolatileLoad { dst, .. } | Op::Alloca { dst, .. } | Op::StackSave { dst } => {
                [Some(dst), None]
            }
            Op::OverflowArith {
                value, overflowed, ..
            } => [Some(value), Some(overflowed)],
            _ => [None, None],
        }
    }

    pub fn is_return_call(&self) -> bool {
        matches!(
            self,
            Op::ReturnCall { .. } | Op::ReturnCallC { .. } | Op::ReturnCallCIndirect { .. }
        )
    }

    pub fn leaves_function(&self) -> bool {
        self.is_return_call() || matches!(self, Op::Return { .. })
    }
}
