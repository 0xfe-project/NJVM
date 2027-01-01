use crate::collections::{vec, Vec};
use crate::error::WasmError;
use crate::middle::bits::{Definitions, LONGEST_CHAIN};
use crate::middle::ssa_ir::core::Type;
use crate::middle::ssa_ir::ir::{SsaInst, SsaOperand, SsaProgram, SsaValue};
use crate::middle::ssa_passes::program_has_adapter_ops;
use crate::sir::primitive_op::PrimitiveOpKind;
use PrimitiveOpKind as P;

const DEEPEST_SOURCE: usize = 12;
const MOST_STEPS: u32 = 96;

type Bytes = [Byte; 8];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Byte {
    Zero,
    OfSource(u8),
}

#[derive(Clone, Copy)]
struct Swap {
    source: SsaOperand,
    bytes: usize,
    is_wide: bool,
}

struct Tracer<'a> {
    known: &'a Definitions<'a>,
    source: SsaOperand,
    of_source: Bytes,
    steps_left: u32,
}

fn source_bytes(known: &Definitions, source: SsaOperand) -> Bytes {
    let ones = known.possible_ones(source, LONGEST_CHAIN).to_le_bytes();
    core::array::from_fn(|i| match ones[i] {
        0 => Byte::Zero,
        _ => Byte::OfSource(i as u8),
    })
}

fn reversed(of_source: &Bytes, count: usize) -> Bytes {
    core::array::from_fn(|i| {
        if i < count {
            of_source[count - 1 - i]
        } else {
            Byte::Zero
        }
    })
}

impl Tracer<'_> {
    fn bytes_of(&mut self, operand: SsaOperand) -> Option<Bytes> {
        if operand == self.source {
            return Some(self.of_source);
        }
        self.steps_left = self.steps_left.checked_sub(1)?;
        let (kind, args) = self.known.definition(operand)?;
        match kind {
            P::I32And | P::I64And => {
                let (kept, mask) = self.known.masked(*args)?;
                let mask = mask.to_le_bytes();
                let mut bytes = self.bytes_of(kept)?;
                for (byte, mask) in bytes.iter_mut().zip(mask) {
                    match mask {
                        0 => *byte = Byte::Zero,
                        0xff => {}
                        _ if *byte == Byte::Zero => {}
                        _ => return None,
                    }
                }
                Some(bytes)
            }
            P::I32Or | P::I32Xor | P::I64Or | P::I64Xor => {
                let mut bytes = self.bytes_of(args[0])?;
                for (byte, other) in bytes.iter_mut().zip(self.bytes_of(args[1])?) {
                    match (*byte, other) {
                        (_, Byte::Zero) => {}
                        (Byte::Zero, _) => *byte = other,
                        _ => return None,
                    }
                }
                Some(bytes)
            }
            P::I32Shl | P::I32ShrU | P::I64Shl | P::I64ShrU => {
                let width = if matches!(kind, P::I32Shl | P::I32ShrU) {
                    4
                } else {
                    8
                };
                let by = self.known.constant(args[1])? as usize % (width * 8);
                if !by.is_multiple_of(8) {
                    return None;
                }
                let by = by / 8;
                let bytes = self.bytes_of(args[0])?;
                let goes_up = matches!(kind, P::I32Shl | P::I64Shl);
                Some(core::array::from_fn(|i| {
                    let from = if goes_up {
                        i.checked_sub(by)
                    } else {
                        Some(i + by)
                    };
                    from.filter(|from| i < width && *from < width)
                        .map_or(Byte::Zero, |from| bytes[from])
                }))
            }
            _ => None,
        }
    }
}

impl Swap {
    fn of(kind: &PrimitiveOpKind, result: SsaValue, known: &Definitions) -> Option<Self> {
        let is_wide = match kind {
            P::I32Or | P::I32Xor => false,
            P::I64Or | P::I64Xor => true,
            _ => return None,
        };
        let result = SsaOperand::value(result);
        let mut source = result;
        let mut deepest = None;
        for _ in 0..DEEPEST_SOURCE {
            let Some((_, args)) = known.definition(source) else {
                break;
            };
            source = match known.constant(args[0]) {
                Some(_) => args[1],
                None => args[0],
            };
            if source.as_value().is_none() {
                break;
            }
            let of_source = source_bytes(known, source);
            let mut tracer = Tracer {
                known,
                source,
                of_source,
                steps_left: MOST_STEPS,
            };
            let Some(bytes) = tracer.bytes_of(result) else {
                continue;
            };
            let counts: &[usize] = if is_wide { &[8] } else { &[4, 2] };
            let swapped = counts
                .iter()
                .find(|count| bytes == reversed(&of_source, **count));
            if let Some(bytes) = swapped {
                deepest = Some(Swap {
                    source,
                    bytes: *bytes,
                    is_wide,
                });
            }
        }
        deepest
    }

    fn write(self, program: &mut SsaProgram, result: SsaValue) -> Result<Vec<SsaInst>, WasmError> {
        let kind = if self.is_wide {
            P::I64ByteSwap
        } else {
            P::I32ByteSwap
        };
        let swap = program.intern_primitive(kind)?;
        let swapped_into =
            |result| SsaInst::primitive(swap, result, [self.source, SsaOperand::NONE], 0);
        if self.bytes != 2 {
            return Ok(vec![swapped_into(result)]);
        }
        let shift = program.intern_primitive(P::I32ShrU)?;
        let by = program.intern_const(16);
        let word = SsaValue(program.value_types.len() as u32);
        program.value_types.push(Type::I32);
        let high_half = [SsaOperand::value(word), by];
        Ok(vec![
            swapped_into(word),
            SsaInst::primitive(shift, result, high_half, 0),
        ])
    }
}

pub(crate) fn recognize_byte_swaps(program: &mut SsaProgram) -> bool {
    if program_has_adapter_ops(program) || !program.try_scopes.is_empty() {
        return false;
    }
    let mut found: Vec<(usize, usize, Swap)> = Vec::new();
    let known = Definitions::of(program);
    for (b, block) in program.blocks.iter().enumerate() {
        for (i, inst) in block.ops.iter().enumerate() {
            let kind = inst
                .op
                .as_primitive_idx()
                .and_then(|idx| program.primitive_pool.get(idx as usize));
            if let Some(swap) = kind.and_then(|kind| Swap::of(kind, inst.result, &known)) {
                found.push((b, i, swap));
            }
        }
    }
    let mut changed = false;
    for (b, i, swap) in found.into_iter().rev() {
        let result = program.blocks[b].ops[i].result;
        if let Ok(written) = swap.write(program, result) {
            program.blocks[b].ops.splice(i..=i, written);
            changed = true;
        }
    }
    changed
}
