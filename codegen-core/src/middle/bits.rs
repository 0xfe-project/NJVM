use crate::collections::{vec, Vec};
use crate::middle::ssa_ir::core::Type;
use crate::middle::ssa_ir::ir::{
    DecodedOperand, SsaBlock, SsaInst, SsaOp, SsaOperand, SsaProgram, SsaValue,
};
use crate::middle::ssa_passes::{apply_value_aliases, program_has_adapter_ops, visit_term_edges};
use crate::sir::primitive_op::PrimitiveOpKind;
use PrimitiveOpKind as P;

pub(crate) const LONGEST_CHAIN: u32 = 6;
const LOW_WORD: u64 = 0xffff_ffff;

pub(crate) type Definition = (PrimitiveOpKind, [SsaOperand; 2]);

enum Simpler {
    Value(SsaValue),
    Primitive(PrimitiveOpKind, [Input; 2]),
}

enum Input {
    Operand(SsaOperand),
    Constant(u64),
    Nothing,
}

pub(crate) struct Definitions<'a> {
    of_value: Vec<Option<Definition>>,
    is_boolean_param: Vec<bool>,
    pub(crate) types: &'a [Type],
    constants: &'a [u64],
}

fn low_bits(count: u32) -> u64 {
    u64::MAX >> (64 - count)
}

pub(crate) fn yields_a_boolean(kind: &PrimitiveOpKind) -> bool {
    matches!(
        kind,
        P::I32Eqz
            | P::I32Eq
            | P::I32Ne
            | P::I32LtS
            | P::I32LtU
            | P::I32GtS
            | P::I32GtU
            | P::I32LeS
            | P::I32LeU
            | P::I32GeS
            | P::I32GeU
            | P::I64Eqz
            | P::I64Eq
            | P::I64Ne
            | P::I64LtS
            | P::I64LtU
            | P::I64GtS
            | P::I64GtU
            | P::I64LeS
            | P::I64LeU
            | P::I64GeS
            | P::I64GeU
            | P::F32Eq
            | P::F32Ne
            | P::F32Lt
            | P::F32Gt
            | P::F32Le
            | P::F32Ge
            | P::F64Eq
            | P::F64Ne
            | P::F64Lt
            | P::F64Gt
            | P::F64Le
            | P::F64Ge
    )
}

fn with_operands_swapped(compare: &PrimitiveOpKind) -> Option<PrimitiveOpKind> {
    Some(match compare {
        P::I32Eq => P::I32Eq,
        P::I32Ne => P::I32Ne,
        P::I32LtS => P::I32GtS,
        P::I32LtU => P::I32GtU,
        P::I32GtS => P::I32LtS,
        P::I32GtU => P::I32LtU,
        P::I32LeS => P::I32GeS,
        P::I32LeU => P::I32GeU,
        P::I32GeS => P::I32LeS,
        P::I32GeU => P::I32LeU,
        P::I64Eq => P::I64Eq,
        P::I64Ne => P::I64Ne,
        P::I64LtS => P::I64GtS,
        P::I64LtU => P::I64GtU,
        P::I64GtS => P::I64LtS,
        P::I64GtU => P::I64LtU,
        P::I64LeS => P::I64GeS,
        P::I64LeU => P::I64GeU,
        P::I64GeS => P::I64LeS,
        P::I64GeU => P::I64LeU,
        _ => return None,
    })
}

fn sign_extended_bits(kind: &PrimitiveOpKind) -> Option<u32> {
    match kind {
        P::I32Extend8S | P::I64Extend8S => Some(8),
        P::I32Extend16S | P::I64Extend16S => Some(16),
        P::I64Extend32S => Some(32),
        _ => None,
    }
}

impl<'a> Definitions<'a> {
    pub(crate) fn of(program: &'a SsaProgram) -> Self {
        let mut of_value = vec![None; program.value_types.len()];
        for inst in program.blocks.iter().flat_map(|block| &block.ops) {
            let kind = inst
                .op
                .as_primitive_idx()
                .and_then(|idx| program.primitive_pool.get(idx as usize));
            if let (Some(kind), true) = (kind, inst.result.is_some()) {
                of_value[inst.result.0 as usize] = Some((kind.clone(), inst.args));
            }
        }
        Definitions {
            of_value,
            is_boolean_param: Vec::new(),
            types: &program.value_types,
            constants: &program.const_pool,
        }
    }

    pub(crate) fn with_boolean_params(program: &'a SsaProgram) -> Self {
        let mut known = Self::of(program);
        known.is_boolean_param = vec![false; program.value_types.len()];
        for param in program.blocks.iter().flat_map(|block| &block.params) {
            known.is_boolean_param[param.0 as usize] = true;
        }
        for param in &program.blocks[program.entry.as_usize()].params {
            known.is_boolean_param[param.0 as usize] = false;
        }
        let mut is_settled = false;
        while !is_settled {
            is_settled = true;
            for block in &program.blocks {
                visit_term_edges(&block.terminator, &mut |edge| {
                    for binding in &edge.bindings {
                        let param = binding.param.0 as usize;
                        if known.is_boolean_param[param]
                            && !known.is_zero_or_one(SsaOperand::value(binding.value))
                        {
                            known.is_boolean_param[param] = false;
                            is_settled = false;
                        }
                    }
                });
            }
        }
        known
    }

    pub(crate) fn is_zero_or_one(&self, operand: SsaOperand) -> bool {
        self.possible_ones(operand, LONGEST_CHAIN) <= 1
    }

    pub(crate) fn definition(&self, operand: SsaOperand) -> Option<&Definition> {
        self.of_value.get(operand.as_value()?.0 as usize)?.as_ref()
    }

    pub(crate) fn constant(&self, operand: SsaOperand) -> Option<u64> {
        match operand.decode() {
            DecodedOperand::Const(idx) => self.constants.get(idx as usize).copied(),
            DecodedOperand::Value(_) => match self.definition(operand)?.0 {
                P::I32Const { value } => Some(value as u64),
                P::I64Const { value } => Some(value),
                _ => None,
            },
            DecodedOperand::None => None,
        }
    }

    pub(crate) fn masked(&self, args: [SsaOperand; 2]) -> Option<(SsaOperand, u64)> {
        let [lhs, rhs] = args;
        match (self.constant(lhs), self.constant(rhs)) {
            (None, Some(mask)) => Some((lhs, mask)),
            (Some(mask), None) => Some((rhs, mask)),
            _ => None,
        }
    }

    pub(crate) fn width(&self, operand: SsaOperand) -> u32 {
        let ty = operand
            .as_value()
            .and_then(|v| self.types.get(v.0 as usize).copied());
        match ty {
            Some(Type::I32) => 32,
            _ => 64,
        }
    }

    pub(crate) fn possible_ones(&self, operand: SsaOperand, chain: u32) -> u64 {
        let all = low_bits(self.width(operand));
        if let Some(value) = self.constant(operand) {
            return value;
        }
        let is_boolean_param = operand
            .as_value()
            .and_then(|value| self.is_boolean_param.get(value.0 as usize));
        if is_boolean_param == Some(&true) {
            return 1;
        }
        let Some((kind, args)) = self.definition(operand).filter(|_| chain > 0) else {
            return all;
        };
        let of = |arg: SsaOperand| self.possible_ones(arg, chain - 1);
        let ones = match kind {
            _ if yields_a_boolean(kind) => 1,
            P::NativeLoadI8U { .. } => 0xff,
            P::NativeLoadI16U { .. } => 0xffff,
            P::I32And | P::I64And => of(args[0]) & of(args[1]),
            P::I32Or | P::I32Xor | P::I64Or | P::I64Xor => of(args[0]) | of(args[1]),
            P::I64ExtendI32U | P::I32WrapI64 => of(args[0]) & LOW_WORD,
            P::I32ShrU => match self.constant(args[1]) {
                Some(by) => (of(args[0]) & LOW_WORD) >> (by & 31),
                None => all,
            },
            P::I64ShrU => match self.constant(args[1]) {
                Some(by) => of(args[0]) >> (by & 63),
                None => all,
            },
            _ => all,
        };
        ones & all
    }

    fn signed_bits(&self, operand: SsaOperand, chain: u32) -> u32 {
        let width = self.width(operand);
        let from_ones = 65 - self.possible_ones(operand, chain).leading_zeros();
        let Some((kind, args)) = self.definition(operand).filter(|_| chain > 0) else {
            return from_ones.min(width);
        };
        let from_kind = match kind {
            P::NativeLoadI8S { .. } => 8,
            P::NativeLoadI16S { .. } => 16,
            P::I64ExtendI32S => self.signed_bits(args[0], chain - 1).min(32),
            _ => sign_extended_bits(kind).unwrap_or(width),
        };
        from_kind.min(from_ones).min(width)
    }

    fn without_unstored_bits(&self, mut stored: SsaOperand, bits: u32) -> SsaOperand {
        let low = low_bits(bits);
        while let Some((kind, args)) = self.definition(stored) {
            let kept = match kind {
                P::I32And => self.masked(*args).filter(|(_, mask)| mask & low == low),
                P::I32Extend8S | P::I32Extend16S => sign_extended_bits(kind)
                    .filter(|extended| *extended >= bits)
                    .map(|_| (args[0], low)),
                _ => None,
            };
            match kept {
                Some((source, _)) if source.as_value().is_some() => stored = source,
                _ => break,
            }
        }
        stored
    }

    fn simpler(&self, kind: &PrimitiveOpKind, args: [SsaOperand; 2]) -> Option<Simpler> {
        let whole = |operand: SsaOperand| operand.as_value().map(Simpler::Value);
        let unary = |kind: PrimitiveOpKind, operand: SsaOperand| {
            Some(Simpler::Primitive(
                kind,
                [Input::Operand(operand), Input::Nothing],
            ))
        };
        match kind {
            P::I32And | P::I64And => {
                let width = if *kind == P::I32And { 32 } else { 64 };
                let (source, mask) = self.masked(args)?;
                let mask = mask & low_bits(width);
                if self.possible_ones(source, LONGEST_CHAIN) & low_bits(width) & !mask == 0 {
                    return whole(source);
                }
                let (inner_kind, inner_args) = self.definition(source)?;
                if inner_kind != kind {
                    return None;
                }
                let (source, inner_mask) = self.masked(*inner_args)?;
                Some(Simpler::Primitive(
                    kind.clone(),
                    [Input::Operand(source), Input::Constant(mask & inner_mask)],
                ))
            }
            P::I64ExtendI32U => {
                let (P::I32WrapI64, [source, _]) = self.definition(args[0])? else {
                    return None;
                };
                if self.possible_ones(*source, LONGEST_CHAIN) <= LOW_WORD {
                    return whole(*source);
                }
                Some(Simpler::Primitive(
                    P::I64And,
                    [Input::Operand(*source), Input::Constant(LOW_WORD)],
                ))
            }
            P::I64ExtendI32S => {
                let (P::I32WrapI64, [source, _]) = self.definition(args[0])? else {
                    return None;
                };
                if self.signed_bits(*source, LONGEST_CHAIN) <= 32 {
                    return whole(*source);
                }
                unary(P::I64Extend32S, *source)
            }
            P::I32WrapI64 => match self.definition(args[0])? {
                (P::I64ExtendI32S | P::I64ExtendI32U, [source, _]) => whole(*source),
                (P::I64Extend32S, [source, _]) => unary(P::I32WrapI64, *source),
                (P::I64And, inner_args) => {
                    let (source, mask) = self.masked(*inner_args)?;
                    if mask & LOW_WORD != LOW_WORD {
                        return None;
                    }
                    unary(P::I32WrapI64, source)
                }
                _ => None,
            },
            P::NativeStoreI8 { .. } | P::NativeStoreI16 { .. } => {
                let bits = if matches!(kind, P::NativeStoreI8 { .. }) {
                    8
                } else {
                    16
                };
                let stored = self.without_unstored_bits(args[1], bits);
                (stored != args[1]).then(|| {
                    Simpler::Primitive(
                        kind.clone(),
                        [Input::Operand(args[0]), Input::Operand(stored)],
                    )
                })
            }
            P::I32Ne if self.constant(args[1]) == Some(0) && self.is_zero_or_one(args[0]) => {
                whole(args[0])
            }
            P::I32Eq if self.constant(args[1]) == Some(1) && self.is_zero_or_one(args[0]) => {
                whole(args[0])
            }
            _ if yields_a_boolean(kind) => {
                let swapped = with_operands_swapped(kind)?;
                let constant = self.constant(args[0])?;
                self.constant(args[1]).is_none().then(|| {
                    Simpler::Primitive(
                        swapped,
                        [Input::Operand(args[1]), Input::Constant(constant)],
                    )
                })
            }
            _ => {
                let bits = sign_extended_bits(kind)?;
                if self.signed_bits(args[0], LONGEST_CHAIN) <= bits {
                    return whole(args[0]);
                }
                let (inner_kind, inner_args) = self.definition(args[0])?;
                let source = match inner_kind {
                    P::I32And | P::I64And => {
                        let (source, mask) = self.masked(*inner_args)?;
                        (mask & low_bits(bits) == low_bits(bits)).then_some(source)?
                    }
                    _ => sign_extended_bits(inner_kind).map(|_| inner_args[0])?,
                };
                unary(kind.clone(), source)
            }
        }
    }
}

pub(crate) fn drop_unneeded_masks(program: &mut SsaProgram) -> bool {
    if program_has_adapter_ops(program) || !program.try_scopes.is_empty() {
        return false;
    }
    let mut found: Vec<(usize, usize, Simpler)> = Vec::new();
    let definitions = Definitions::with_boolean_params(program);
    for (b, block) in program.blocks.iter().enumerate() {
        for (i, inst) in block.ops.iter().enumerate() {
            let kind = inst
                .op
                .as_primitive_idx()
                .and_then(|idx| program.primitive_pool.get(idx as usize));
            if let Some(simpler) = kind.and_then(|kind| definitions.simpler(kind, inst.args)) {
                found.push((b, i, simpler));
            }
        }
    }
    if found.is_empty() {
        return false;
    }
    let mut aliases = vec![None; program.value_types.len()];
    for (b, i, simpler) in found {
        match simpler {
            Simpler::Value(value) => {
                aliases[program.blocks[b].ops[i].result.0 as usize] = Some(value);
            }
            Simpler::Primitive(kind, inputs) => {
                let Ok(pool_idx) = program.intern_primitive(kind) else {
                    continue;
                };
                let args = inputs.map(|input| match input {
                    Input::Operand(operand) => operand,
                    Input::Constant(bits) => program.intern_const(bits),
                    Input::Nothing => SsaOperand::NONE,
                });
                let inst = &mut program.blocks[b].ops[i];
                inst.op = SsaOp::primitive(pool_idx);
                inst.args = args;
            }
        }
    }
    drop_aliased_definitions(&mut program.blocks, &aliases);
    apply_value_aliases(program, &aliases);
    true
}

fn drop_aliased_definitions(blocks: &mut [SsaBlock], aliases: &[Option<SsaValue>]) {
    let is_kept =
        |inst: &SsaInst| inst.result.is_none() || aliases[inst.result.0 as usize].is_none();
    for block in blocks {
        block.ops.retain(is_kept);
    }
}
