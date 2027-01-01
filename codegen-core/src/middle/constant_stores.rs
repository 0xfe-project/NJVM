use alloc::vec::Vec;

use crate::middle::bits::Definitions;
use crate::middle::overwritten_stores::{plain_native_access, Access, Span};
use crate::middle::ssa_ir::core::{AliasClass, Effect};
use crate::middle::ssa_ir::ir::{SsaBlock, SsaOp, SsaOperand, SsaProgram};
use crate::sir::primitive_op::PrimitiveOpKind;

#[derive(Clone, Copy)]
struct ConstantStore {
    at: usize,
    span: Span,
    bits: u64,
}

struct Joined {
    parts: Vec<usize>,
    base: SsaOperand,
    offset: i32,
    bytes: i64,
    bits: u64,
}

pub(super) fn join_neighbours(program: &mut SsaProgram) {
    let known = Definitions::of(program);
    let found: Vec<(usize, Vec<Joined>)> = program
        .blocks
        .iter()
        .map(|block| joinable(block, program, &known))
        .enumerate()
        .filter(|(_, joined)| !joined.is_empty())
        .collect();
    for (block, all) in found {
        let mut dropped = Vec::new();
        for joined in all {
            if store_at_once(program, block, &joined) {
                let others = joined.parts.len() - 1;
                dropped.extend_from_slice(&joined.parts[..others]);
            }
        }
        let mut at = 0;
        program.blocks[block].ops.retain(|_| {
            at += 1;
            !dropped.contains(&(at - 1))
        });
    }
}

fn store_at_once(program: &mut SsaProgram, block: usize, joined: &Joined) -> bool {
    let offset = joined.offset;
    let kind = match joined.bytes {
        8 => PrimitiveOpKind::NativeStoreI64 { offset },
        4 => PrimitiveOpKind::NativeStoreI32 { offset },
        _ => PrimitiveOpKind::NativeStoreI16 { offset },
    };
    let (Ok(store), Some(last)) = (program.intern_primitive(kind), joined.parts.last()) else {
        return false;
    };
    let value = program.intern_const(joined.bits);
    let inst = &mut program.blocks[block].ops[*last];
    inst.op = SsaOp::primitive(store);
    inst.args = [joined.base, value];
    true
}

fn joinable(block: &SsaBlock, program: &SsaProgram, known: &Definitions) -> Vec<Joined> {
    let mut found = Vec::new();
    let mut open: Vec<ConstantStore> = Vec::new();
    for (at, inst) in block.ops.iter().enumerate() {
        let kind = inst
            .op
            .as_primitive_idx()
            .map(|idx| &program.primitive_pool[idx as usize]);
        let Some(kind) = kind else {
            join(&mut open, &mut found);
            continue;
        };
        let Some((access, offset, bytes)) = plain_native_access(kind) else {
            if !Effect::for_primitive(kind).can_eliminate(AliasClass::Unknown) {
                join(&mut open, &mut found);
            }
            continue;
        };
        let start = i64::from(offset);
        let span = Span {
            base: inst.args[0],
            start,
            end: start + bytes,
        };
        if !open.iter().all(|store| store.span.is_apart_from(&span)) {
            join(&mut open, &mut found);
        }
        if access == Access::Store {
            if let Some(bits) = integer_stored(kind, inst.args[1], known) {
                open.push(ConstantStore { at, span, bits });
            }
        }
    }
    join(&mut open, &mut found);
    found
}

fn integer_stored(kind: &PrimitiveOpKind, value: SsaOperand, known: &Definitions) -> Option<u64> {
    let is_integer = matches!(
        kind,
        PrimitiveOpKind::NativeStoreI8 { .. }
            | PrimitiveOpKind::NativeStoreI16 { .. }
            | PrimitiveOpKind::NativeStoreI32 { .. }
    );
    known.constant(value).filter(|_| is_integer)
}

fn join(open: &mut Vec<ConstantStore>, found: &mut Vec<Joined>) {
    open.sort_by_key(|store| store.span.start);
    let mut rest = open.as_slice();
    while let Some(first) = rest.first() {
        let joined = [8, 4, 2]
            .into_iter()
            .find_map(|bytes| filled(rest, first.span, bytes));
        rest = &rest[joined.as_ref().map_or(1, |joined| joined.parts.len())..];
        found.extend(joined);
    }
    open.clear();
}

fn filled(stores: &[ConstantStore], first: Span, bytes: i64) -> Option<Joined> {
    if first.start % bytes != 0 {
        return None;
    }
    let end = first.start + bytes;
    let mut reached = first.start;
    let mut bits = 0;
    let mut parts = Vec::new();
    let mut separately = 0;
    for store in stores {
        if reached == end {
            break;
        }
        if store.span.start != reached || store.span.end > end {
            return None;
        }
        let width = (store.span.end - store.span.start) * 8;
        let part = store.bits & (u64::MAX >> (64 - width));
        bits |= part << ((reached - first.start) * 8);
        separately += 1 + usize::from(part != 0);
        parts.push(store.at);
        reached = store.span.end;
    }
    let halfwords = (0..4).filter(|i| bits >> (i * 16) & 0xffff != 0).count();
    if reached != end || parts.len() < 2 || 1 + halfwords >= separately {
        return None;
    }
    parts.sort_unstable();
    Some(Joined {
        parts,
        base: first.base,
        offset: i32::try_from(first.start).ok()?,
        bytes,
        bits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::middle::frame::{FrameSlot, FrameSpan};
    use crate::middle::ssa_ir::core::{AddressSpace, Type};
    use crate::middle::ssa_ir::{
        validate_program, SsaBuilder, SsaInst, SsaScalarResultLoc, SsaTerminator,
    };
    use alloc::vec;
    use PrimitiveOpKind as P;

    const POINTER: Type = Type::Ptr {
        address_space: AddressSpace::Native,
        bits: 64,
    };

    fn stored(stores: &[(P, u32)]) -> Vec<(P, Option<u64>)> {
        let mut b = SsaBuilder::new();
        b.set_result_types(crate::collections::vec![POINTER]);
        let (block, params) = b.create_block(&[POINTER]);
        b.switch_to(block).unwrap();
        for (kind, value) in stores {
            let constant = b.value(Type::I32);
            let op = b.add_primitive(P::I32Const { value: *value }).unwrap();
            b.append_inst(SsaInst::primitive(op, constant, [SsaOperand::NONE; 2], 0))
                .unwrap();
            let op = b.add_primitive(kind.clone()).unwrap();
            let args = [SsaOperand::value(params[0]), SsaOperand::value(constant)];
            b.append_inst(SsaInst::primitive(
                op,
                crate::middle::ssa_ir::SsaValue::NONE,
                args,
                0,
            ))
            .unwrap();
        }
        b.set_terminator(SsaTerminator::ReturnScalar {
            result: SsaScalarResultLoc::Live {
                value: params[0],
                ty: POINTER,
                slot: FrameSlot(0),
            },
            results: FrameSpan::new(FrameSlot(0), 1),
        })
        .unwrap();
        let mut program = b.finish().unwrap();
        join_neighbours(&mut program);
        validate_program(&program).unwrap();
        let known = Definitions::of(&program);
        program.blocks[0]
            .ops
            .iter()
            .filter_map(|inst| {
                let kind = &program.primitive_pool[inst.op.as_primitive_idx()? as usize];
                plain_native_access(kind)?;
                Some((kind.clone(), known.constant(inst.args[1])))
            })
            .collect()
    }

    fn word(offset: i32, value: u32) -> (P, u32) {
        (P::NativeStoreI32 { offset }, value)
    }

    fn half(offset: i32, value: u32) -> (P, u32) {
        (P::NativeStoreI16 { offset }, value)
    }

    #[test]
    fn a_header_is_stored_at_once() {
        assert_eq!(
            stored(&[word(8, 1), half(12, 0), half(14, 5)]),
            vec![(P::NativeStoreI64 { offset: 8 }, Some(5 << 48 | 1))]
        );
        assert_eq!(
            stored(&[half(2, 0xffff_fffe), half(0, 3)]),
            vec![(P::NativeStoreI32 { offset: 0 }, Some(0xfffe_0003))]
        );
    }

    #[test]
    fn stores_with_a_gap_or_across_a_word_stay() {
        assert_eq!(stored(&[word(0, 1), half(6, 5)]).len(), 2);
        assert_eq!(stored(&[word(4, 1), word(8, 5)]).len(), 2);
    }

    #[test]
    fn a_constant_dearer_to_build_than_its_parts_to_store_stays() {
        assert_eq!(
            stored(&[word(0, 0x1234_5678), word(4, 0x1234_5678)]).len(),
            2
        );
    }
}
