use crate::collections::Vec;
use crate::error::WasmError;
use crate::middle::bits::{Definitions, LONGEST_CHAIN};
use crate::middle::ssa_ir::core::Type;
use crate::middle::ssa_ir::ir::{SsaInst, SsaOp, SsaOperand, SsaProgram, SsaValue};
use crate::middle::ssa_passes::program_has_adapter_ops;
use crate::sir::primitive_op::PrimitiveOpKind;
use PrimitiveOpKind as P;

#[derive(Clone, Copy)]
struct Division {
    dividend: SsaOperand,
    divisor: u64,
    bits: u32,
    signed: bool,
    wants_remainder: bool,
}

impl Division {
    fn of(kind: &PrimitiveOpKind, args: [SsaOperand; 2], known: &Definitions) -> Option<Self> {
        let (bits, signed, wants_remainder) = match kind {
            P::I32DivS => (32, true, false),
            P::I32DivU => (32, false, false),
            P::I32RemS => (32, true, true),
            P::I32RemU => (32, false, true),
            P::I64DivS => (64, true, false),
            P::I64DivU => (64, false, false),
            P::I64RemS => (64, true, true),
            P::I64RemU => (64, false, true),
            _ => return None,
        };
        let [dividend, divisor] = args;
        dividend.as_value()?;
        let divisor = known.constant(divisor)? & (u64::MAX >> (64 - bits));
        if divisor < 2 || divisor >> (bits - 1) != 0 {
            return None;
        }
        let is_never_negative = known.possible_ones(dividend, LONGEST_CHAIN) >> (bits - 1) == 0;
        let division = Division {
            dividend,
            divisor,
            bits,
            signed: signed && !is_never_negative,
            wants_remainder,
        };
        let fits_a_word = known.possible_ones(dividend, LONGEST_CHAIN) >> 32 == 0;
        let has_product = bits == 32 || (!division.signed && fits_a_word);
        (divisor.is_power_of_two() || (has_product && division.reciprocal().is_some()))
            .then_some(division)
    }

    fn reciprocal(&self) -> Option<(u64, u32)> {
        let enough = 32 + self.divisor.next_power_of_two().trailing_zeros();
        let largest_shift = enough.min(u64::BITS - 1);
        let spare_bits = if self.signed { 31 } else { 32 };
        (32..=largest_shift).find_map(|shift| {
            let quotient = (1u128 << shift) / u128::from(self.divisor) + 1;
            let excess = quotient * u128::from(self.divisor) - (1u128 << shift);
            let is_exact = excess <= 1u128 << (shift - spare_bits);
            (is_exact && quotient >> 32 == 0).then_some((quotient as u64, shift))
        })
    }
}

struct Writer<'a> {
    program: &'a mut SsaProgram,
    out: Vec<SsaInst>,
}

impl Writer<'_> {
    fn constant(&mut self, bits: u64) -> SsaOperand {
        self.program.intern_const(bits)
    }

    fn into(
        &mut self,
        result: SsaValue,
        kind: PrimitiveOpKind,
        args: [SsaOperand; 2],
    ) -> Result<(), WasmError> {
        let op = SsaOp::primitive(self.program.intern_primitive(kind)?);
        self.out.push(SsaInst {
            op,
            meta: 0,
            result,
            args,
        });
        Ok(())
    }

    fn value(
        &mut self,
        ty: Type,
        kind: PrimitiveOpKind,
        args: [SsaOperand; 2],
    ) -> Result<SsaOperand, WasmError> {
        let result = SsaValue(self.program.value_types.len() as u32);
        self.program.value_types.push(ty);
        self.into(result, kind, args)?;
        Ok(SsaOperand::value(result))
    }

    fn by_power_of_two(&mut self, division: Division, result: SsaValue) -> Result<(), WasmError> {
        let Division {
            dividend,
            divisor,
            bits,
            signed,
            wants_remainder,
        } = division;
        let is_wide = bits == 64;
        let of_width = |narrow: PrimitiveOpKind, wide: PrimitiveOpKind| {
            if is_wide {
                wide
            } else {
                narrow
            }
        };
        let ty = if is_wide { Type::I64 } else { Type::I32 };
        let shift = divisor.trailing_zeros();
        let all = u64::MAX >> (64 - bits);
        let by = self.constant(u64::from(shift));
        if !signed {
            return if wants_remainder {
                let low = self.constant(divisor - 1);
                self.into(result, of_width(P::I32And, P::I64And), [dividend, low])
            } else {
                self.into(result, of_width(P::I32ShrU, P::I64ShrU), [dividend, by])
            };
        }
        let to_sign = self.constant(u64::from(bits - 1));
        let to_bias = self.constant(u64::from(bits - shift));
        let sign = self.value(ty, of_width(P::I32ShrS, P::I64ShrS), [dividend, to_sign])?;
        let bias = self.value(ty, of_width(P::I32ShrU, P::I64ShrU), [sign, to_bias])?;
        let biased = self.value(ty, of_width(P::I32Add, P::I64Add), [dividend, bias])?;
        if !wants_remainder {
            return self.into(result, of_width(P::I32ShrS, P::I64ShrS), [biased, by]);
        }
        let high = self.constant(!(divisor - 1) & all);
        let whole = self.value(ty, of_width(P::I32And, P::I64And), [biased, high])?;
        self.into(result, of_width(P::I32Sub, P::I64Sub), [dividend, whole])
    }

    fn by_reciprocal(
        &mut self,
        division: Division,
        (reciprocal, shift): (u64, u32),
        result: SsaValue,
    ) -> Result<(), WasmError> {
        let Division {
            dividend,
            divisor,
            bits,
            signed,
            wants_remainder,
        } = division;
        let is_wide = bits == 64;
        let widen = if signed {
            P::I64ExtendI32S
        } else {
            P::I64ExtendI32U
        };
        let wide = if is_wide {
            dividend
        } else {
            self.value(Type::I64, widen, [dividend, SsaOperand::NONE])?
        };
        let reciprocal = self.constant(reciprocal);
        let by = self.constant(u64::from(shift));
        let product = self.value(Type::I64, P::I64Mul, [wide, reciprocal])?;
        let shifted = if signed { P::I64ShrS } else { P::I64ShrU };
        let ty = if is_wide { Type::I64 } else { Type::I32 };
        let (kind, args) = if is_wide {
            (shifted, [product, by])
        } else {
            let quotient = self.value(Type::I64, shifted, [product, by])?;
            let narrow = (P::I32WrapI64, [quotient, SsaOperand::NONE]);
            if signed {
                let truncated = self.value(ty, narrow.0, narrow.1)?;
                let to_sign = self.constant(31);
                let sign = self.value(ty, P::I32ShrS, [dividend, to_sign])?;
                (P::I32Sub, [truncated, sign])
            } else {
                narrow
            }
        };
        if !wants_remainder {
            return self.into(result, kind, args);
        }
        let quotient = self.value(ty, kind, args)?;
        let divisor = self.constant(divisor);
        let (times, minus) = if is_wide {
            (P::I64Mul, P::I64Sub)
        } else {
            (P::I32Mul, P::I32Sub)
        };
        let whole = self.value(ty, times, [quotient, divisor])?;
        self.into(result, minus, [dividend, whole])
    }
}

pub(crate) fn divide_by_constants(program: &mut SsaProgram) -> bool {
    if program_has_adapter_ops(program) || !program.try_scopes.is_empty() {
        return false;
    }
    let mut found: Vec<(usize, usize, Division)> = Vec::new();
    let known = Definitions::of(program);
    for (b, block) in program.blocks.iter().enumerate() {
        for (i, inst) in block.ops.iter().enumerate() {
            let kind = inst
                .op
                .as_primitive_idx()
                .and_then(|idx| program.primitive_pool.get(idx as usize));
            if let Some(division) = kind.and_then(|kind| Division::of(kind, inst.args, &known)) {
                found.push((b, i, division));
            }
        }
    }
    let mut changed = false;
    for (b, i, division) in found.into_iter().rev() {
        let result = program.blocks[b].ops[i].result;
        let mut writer = Writer {
            program,
            out: Vec::new(),
        };
        let written = match division.reciprocal() {
            _ if division.divisor.is_power_of_two() => writer.by_power_of_two(division, result),
            Some(reciprocal) => writer.by_reciprocal(division, reciprocal, result),
            None => continue,
        };
        let out = writer.out;
        if written.is_ok() {
            program.blocks[b].ops.splice(i..=i, out);
            changed = true;
        }
    }
    changed
}
