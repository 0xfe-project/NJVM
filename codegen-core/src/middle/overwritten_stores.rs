use alloc::vec::Vec;

use crate::middle::ssa_ir::core::{AliasClass, Effect};
use crate::middle::ssa_ir::ir::{SsaBlock, SsaOperand, SsaProgram};
use crate::sir::primitive_op::PrimitiveOpKind;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Access {
    Load,
    Store,
}

#[derive(Clone, Copy)]
pub(super) struct Span {
    pub(super) base: SsaOperand,
    pub(super) start: i64,
    pub(super) end: i64,
}

impl Span {
    fn covers(&self, other: &Self) -> bool {
        self.base == other.base && self.start <= other.start && other.end <= self.end
    }

    pub(super) fn is_apart_from(&self, other: &Self) -> bool {
        self.base == other.base && (self.end <= other.start || other.end <= self.start)
    }
}

pub(super) fn drop_overwritten_stores(program: &mut SsaProgram) -> bool {
    let pool = &program.primitive_pool;
    let mut changed = false;
    for block in &mut program.blocks {
        changed |= drop_in_block(block, pool);
    }
    changed
}

fn drop_in_block(block: &mut SsaBlock, pool: &[PrimitiveOpKind]) -> bool {
    let mut overwritten_later: Vec<Span> = Vec::new();
    let mut dropped: Vec<usize> = Vec::new();
    for (at, inst) in block.ops.iter().enumerate().rev() {
        let Some(kind) = inst.op.as_primitive_idx().map(|idx| &pool[idx as usize]) else {
            overwritten_later.clear();
            continue;
        };
        match plain_native_access(kind) {
            Some((access, offset, bytes)) => {
                let start = i64::from(offset);
                let span = Span {
                    base: inst.args[0],
                    start,
                    end: start + bytes,
                };
                if access == Access::Load {
                    overwritten_later.retain(|later| later.is_apart_from(&span));
                } else if overwritten_later.iter().any(|later| later.covers(&span)) {
                    dropped.push(at);
                } else {
                    overwritten_later.push(span);
                }
            }
            None if Effect::for_primitive(kind).can_eliminate(AliasClass::Unknown) => {}
            None => overwritten_later.clear(),
        }
    }
    let changed = !dropped.is_empty();
    let mut at = 0;
    block.ops.retain(|_| {
        let is_dropped = dropped.last() == Some(&at);
        if is_dropped {
            dropped.pop();
        }
        at += 1;
        !is_dropped
    });
    changed
}

pub(super) fn plain_native_access(kind: &PrimitiveOpKind) -> Option<(Access, i32, i64)> {
    use PrimitiveOpKind as P;
    Some(match *kind {
        P::NativeLoadI8S { offset } | P::NativeLoadI8U { offset } => (Access::Load, offset, 1),
        P::NativeLoadI16S { offset } | P::NativeLoadI16U { offset } => (Access::Load, offset, 2),
        P::NativeLoadI32 { offset } | P::NativeLoadF32 { offset } => (Access::Load, offset, 4),
        P::NativeLoadI64 { offset } | P::NativeLoadF64 { offset } | P::NativeLoadPtr { offset } => {
            (Access::Load, offset, 8)
        }
        P::NativeStoreI8 { offset } => (Access::Store, offset, 1),
        P::NativeStoreI16 { offset } => (Access::Store, offset, 2),
        P::NativeStoreI32 { offset } | P::NativeStoreF32 { offset } => (Access::Store, offset, 4),
        P::NativeStoreI64 { offset }
        | P::NativeStoreF64 { offset }
        | P::NativeStorePtr { offset } => (Access::Store, offset, 8),
        _ => return None,
    })
}
