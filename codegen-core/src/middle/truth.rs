use crate::collections::{vec, Vec};
use crate::middle::bits::{yields_a_boolean, Definitions};
use crate::middle::optimize::rewrite_uses_in_block;
use crate::middle::ssa_ir::core::Type;
use crate::middle::ssa_ir::ir::{
    SsaBinding, SsaBlock, SsaEdge, SsaInst, SsaOperand, SsaProgram, SsaTerminator, SsaValue,
};
use crate::middle::ssa_passes::{
    is_strictly_pure_scalar, program_has_adapter_ops, visit_inst_uses, visit_term_edges,
    visit_term_uses,
};
use crate::sir::primitive_op::PrimitiveOpKind;
use PrimitiveOpKind as P;

#[derive(Clone, Copy)]
struct Truth {
    of: SsaValue,
    negated: bool,
}

struct Test {
    param: SsaValue,
    negated: bool,
    when_true: SsaEdge,
    when_false: SsaEdge,
}

impl Test {
    fn outcome(&self, param_is_nonzero: bool) -> &SsaEdge {
        if param_is_nonzero != self.negated {
            &self.when_true
        } else {
            &self.when_false
        }
    }
}

impl Definitions<'_> {
    fn is_zero(&self, operand: SsaOperand, bits: u32) -> bool {
        self.constant(operand)
            .is_some_and(|value| value << (64 - bits) == 0)
    }

    fn source_of(&self, truth: Truth) -> Option<Truth> {
        let (kind, args) = self.definition(SsaOperand::value(truth.of))?;
        let negated = match kind {
            P::I64ExtendI32S | P::I64ExtendI32U | P::NativePtrToInt | P::NativeIntToPtr => false,
            P::I32Eqz | P::I64Eqz => true,
            P::I32Eq | P::I32Ne if self.is_zero(args[1], 32) => matches!(kind, P::I32Eq),
            P::I64Eq | P::I64Ne if self.is_zero(args[1], 64) => matches!(kind, P::I64Eq),
            _ => return None,
        };
        Some(Truth {
            of: args[0].as_value()?,
            negated: negated != truth.negated,
        })
    }

    fn sources_of_truth(&self, value: SsaValue) -> impl Iterator<Item = Truth> + '_ {
        let itself = Truth {
            of: value,
            negated: false,
        };
        core::iter::successors(Some(itself), |truth| self.source_of(*truth))
    }

    fn origin(&self, value: SsaValue) -> Truth {
        let mut truth = Truth {
            of: value,
            negated: false,
        };
        while let Some(source) = self.source_of(truth) {
            truth = source;
        }
        truth
    }

    fn origin_when(&self, value: SsaValue, is_nonzero: bool) -> Truth {
        let origin = self.origin(value);
        Truth {
            of: origin.of,
            negated: origin.negated == is_nonzero,
        }
    }

    fn is_boolean(&self, value: SsaValue) -> bool {
        self.definition(SsaOperand::value(value))
            .is_some_and(|(kind, _)| yields_a_boolean(kind))
    }
}

fn values_that_leave_their_block(program: &SsaProgram) -> Vec<bool> {
    let mut home = vec![u32::MAX; program.value_types.len()];
    for (b, block) in program.blocks.iter().enumerate() {
        let results = block.ops.iter().map(|inst| inst.result);
        for value in block.params.iter().copied().chain(results) {
            if value.is_some() {
                home[value.0 as usize] = b as u32;
            }
        }
    }
    let mut leaves = vec![false; home.len()];
    for (b, block) in program.blocks.iter().enumerate() {
        let mut see = |value: SsaValue| {
            let is_foreign = home.get(value.0 as usize).is_some_and(|at| *at != b as u32);
            if is_foreign {
                leaves[value.0 as usize] = true;
            }
        };
        for inst in &block.ops {
            visit_inst_uses(program, block, inst, &mut see);
        }
        visit_term_uses(&block.terminator, &mut see);
    }
    leaves
}

fn test_of_a_param(
    program: &SsaProgram,
    known: &Definitions,
    leaves: &[bool],
    block: &SsaBlock,
) -> Option<Test> {
    let SsaTerminator::Branch {
        cond,
        then_edge,
        else_edge,
    } = &block.terminator
    else {
        return None;
    };
    let origin = known.origin(*cond);
    if !block.params.contains(&origin.of) {
        return None;
    }
    let is_passed_on = |value: SsaValue| {
        let mut edges = then_edge.bindings.iter().chain(&else_edge.bindings);
        leaves[value.0 as usize] || edges.any(|binding| binding.value == value)
    };
    let only_serves_the_test = block.ops.iter().all(|inst| {
        let kind = inst
            .op
            .as_primitive_idx()
            .and_then(|idx| program.primitive_pool.get(idx as usize));
        kind.is_some_and(is_strictly_pure_scalar)
            && inst.result.is_some()
            && !is_passed_on(inst.result)
    });
    let params_stay = block.params.iter().all(|param| !leaves[param.0 as usize]);
    (only_serves_the_test && params_stay).then(|| Test {
        param: origin.of,
        negated: origin.negated,
        when_true: then_edge.clone(),
        when_false: else_edge.clone(),
    })
}

fn bound(edge: &SsaEdge, param: SsaValue) -> Option<SsaValue> {
    let binding = edge
        .bindings
        .iter()
        .find(|binding| binding.param == param)?;
    Some(binding.value)
}

fn after(entering: &SsaEdge, leaving: &SsaEdge) -> SsaEdge {
    let bindings = leaving.bindings.iter().map(|binding| SsaBinding {
        param: binding.param,
        value: bound(entering, binding.value).unwrap_or(binding.value),
    });
    SsaEdge {
        target: leaving.target,
        bindings: bindings.collect(),
    }
}

#[derive(Clone, Copy)]
enum Entry {
    Nowhere,
    Single { from: usize, fact: Option<Truth> },
    Several,
}

fn entries(program: &SsaProgram, known: &Definitions) -> Vec<Entry> {
    let mut entries = vec![Entry::Nowhere; program.blocks.len()];
    entries[program.entry.as_usize()] = Entry::Several;
    for (from, block) in program.blocks.iter().enumerate() {
        let mut enter = |edge: &SsaEdge, fact: Option<Truth>| {
            let entry = &mut entries[edge.target.as_usize()];
            *entry = match entry {
                Entry::Nowhere => Entry::Single { from, fact },
                _ => Entry::Several,
            };
        };
        match &block.terminator {
            SsaTerminator::Branch {
                cond,
                then_edge,
                else_edge,
            } => {
                enter(then_edge, Some(known.origin_when(*cond, true)));
                enter(else_edge, Some(known.origin_when(*cond, false)));
            }
            terminator => visit_term_edges(terminator, &mut |edge| enter(edge, None)),
        }
    }
    entries
}

const FARTHEST_FACT: usize = 8;
const MOST_TESTS_PASSED: usize = 8;

struct Threading<'a> {
    known: Definitions<'a>,
    tests: Vec<Option<Test>>,
    entries: Vec<Entry>,
}

impl Threading<'_> {
    fn test(&self, edge: &SsaEdge) -> Option<(&Test, SsaValue)> {
        let test = self.tests.get(edge.target.as_usize())?.as_ref()?;
        Some((test, bound(edge, test.param)?))
    }

    fn facts(&self, block: usize) -> impl Iterator<Item = Truth> + '_ {
        let mut at = block;
        let entries = core::iter::from_fn(move || match self.entries[at] {
            Entry::Single { from, fact } => {
                at = from;
                Some(fact)
            }
            _ => None,
        });
        entries.take(FARTHEST_FACT).flatten()
    }

    fn is_nonzero(&self, value: SsaValue, block: usize, on_edge: Option<Truth>) -> Option<bool> {
        let origin = self.known.origin(value);
        let operand = SsaOperand::value(origin.of);
        let origin_is_nonzero = match self.known.constant(operand) {
            Some(constant) => constant << (64 - self.known.width(operand)) != 0,
            None => {
                let mut facts = on_edge.into_iter().chain(self.facts(block));
                !facts.find(|fact| fact.of == origin.of)?.negated
            }
        };
        Some(origin_is_nonzero != origin.negated)
    }

    fn past_known_tests(&self, edge: &SsaEdge, block: usize, on_edge: Option<Truth>) -> SsaEdge {
        let mut edge = edge.clone();
        for _ in 0..MOST_TESTS_PASSED {
            let outcome = self.test(&edge).and_then(|(test, value)| {
                let is_nonzero = self.is_nonzero(value, block, on_edge)?;
                Some(test.outcome(is_nonzero))
            });
            match outcome {
                Some(outcome) => edge = after(&edge, outcome),
                None => break,
            }
        }
        edge
    }

    fn own_branch(&self, edge: &SsaEdge) -> Option<SsaTerminator> {
        let (test, value) = self.test(edge)?;
        let decides = self
            .known
            .sources_of_truth(value)
            .filter(|truth| self.known.is_boolean(truth.of))
            .last()?;
        Some(SsaTerminator::Branch {
            cond: decides.of,
            then_edge: after(edge, test.outcome(!decides.negated)),
            else_edge: after(edge, test.outcome(decides.negated)),
        })
    }

    fn simpler(&self, block: usize, terminator: &SsaTerminator) -> Option<SsaTerminator> {
        let next = match terminator {
            SsaTerminator::Goto(edge) => {
                let edge = self.past_known_tests(edge, block, None);
                match self.own_branch(&edge) {
                    Some(branch) => self.simpler_branch(block, &branch).unwrap_or(branch),
                    None => SsaTerminator::Goto(edge),
                }
            }
            _ => self.simpler_branch(block, terminator)?,
        };
        (next != *terminator).then_some(next)
    }

    fn simpler_branch(&self, block: usize, terminator: &SsaTerminator) -> Option<SsaTerminator> {
        let SsaTerminator::Branch {
            cond,
            then_edge,
            else_edge,
        } = terminator
        else {
            return None;
        };
        if let Some(is_nonzero) = self.is_nonzero(*cond, block, None) {
            let taken = if is_nonzero { then_edge } else { else_edge };
            return Some(SsaTerminator::Goto(taken.clone()));
        }
        let tested = self
            .known
            .sources_of_truth(*cond)
            .filter(|truth| self.known.types[truth.of.0 as usize] == Type::I32)
            .last()?;
        let (nonzero, zero) = if tested.negated {
            (else_edge, then_edge)
        } else {
            (then_edge, else_edge)
        };
        let past = |edge: &SsaEdge, is_nonzero: bool| {
            let fact = self.known.origin_when(tested.of, is_nonzero);
            self.past_known_tests(edge, block, Some(fact))
        };
        Some(SsaTerminator::Branch {
            cond: tested.of,
            then_edge: past(nonzero, true),
            else_edge: past(zero, false),
        })
    }
}

struct Replacement {
    block: usize,
    value: SsaValue,
    constant: PrimitiveOpKind,
}

fn values_a_branch_decided(program: &SsaProgram, threading: &Threading) -> Vec<Replacement> {
    let mut found: Vec<Replacement> = Vec::new();
    for (b, block) in program.blocks.iter().enumerate() {
        if threading.facts(b).next().is_none() {
            continue;
        }
        let first = found.len();
        let mut see = |value: SsaValue| {
            let is_seen = found[first..].iter().any(|seen| seen.value == value);
            let operand = SsaOperand::value(value);
            if is_seen || threading.known.constant(operand).is_some() {
                return;
            }
            let bits = match threading.is_nonzero(value, b, None) {
                Some(false) => 0,
                Some(true) if threading.known.is_zero_or_one(operand) => 1,
                _ => return,
            };
            let constant = match threading.known.types[value.0 as usize] {
                Type::I32 => P::I32Const { value: bits },
                Type::I64 => P::I64Const { value: bits.into() },
                _ => return,
            };
            found.push(Replacement {
                block: b,
                value,
                constant,
            });
        };
        for inst in &block.ops {
            visit_inst_uses(program, block, inst, &mut see);
        }
        visit_term_uses(&block.terminator, &mut see);
    }
    found
}

fn replace_within_blocks(program: &mut SsaProgram, replacements: &[Replacement]) -> bool {
    let mut changed = false;
    let mut aliases = vec![None; program.value_types.len()];
    for in_block in replacements.chunk_by(|a, b| a.block == b.block) {
        let mut constants = Vec::new();
        for replacement in in_block {
            let Ok(pool_idx) = program.intern_primitive(replacement.constant.clone()) else {
                continue;
            };
            let result = SsaValue(program.value_types.len() as u32);
            let ty = program.value_types[replacement.value.0 as usize];
            program.value_types.push(ty);
            constants.push(SsaInst::primitive(
                pool_idx,
                result,
                [SsaOperand::NONE; 2],
                0,
            ));
            aliases[replacement.value.0 as usize] = Some(result);
        }
        changed |= !constants.is_empty();
        let block = in_block[0].block;
        rewrite_uses_in_block(program, block, &aliases);
        program.blocks[block].ops.splice(0..0, constants);
        for replacement in in_block {
            aliases[replacement.value.0 as usize] = None;
        }
    }
    changed
}

pub(crate) fn branch_where_the_truth_is_known(program: &mut SsaProgram) -> bool {
    if program_has_adapter_ops(program) || !program.try_scopes.is_empty() {
        return false;
    }
    let known = Definitions::with_boolean_params(program);
    let leaves = values_that_leave_their_block(program);
    let tests = program
        .blocks
        .iter()
        .map(|block| test_of_a_param(program, &known, &leaves, block))
        .collect();
    let entries = entries(program, &known);
    let threading = Threading {
        known,
        tests,
        entries,
    };
    let simpler: Vec<Option<SsaTerminator>> = program
        .blocks
        .iter()
        .enumerate()
        .map(|(b, block)| threading.simpler(b, &block.terminator))
        .collect();
    let decided = values_a_branch_decided(program, &threading);
    let mut changed = false;
    for (block, terminator) in program.blocks.iter_mut().zip(simpler) {
        if let Some(terminator) = terminator {
            block.terminator = terminator;
            changed = true;
        }
    }
    changed | replace_within_blocks(program, &decided)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::middle::frame::{FrameSlot, FrameSpan};
    use crate::middle::optimize::optimize_program;
    use crate::middle::ssa_ir::{validate_program, SsaBuilder, SsaScalarResultLoc};
    use crate::OptimizationLevel;

    fn compare(b: &mut SsaBuilder, kind: PrimitiveOpKind, lhs: SsaValue, rhs: u64) -> SsaValue {
        let op = b.add_primitive(kind).unwrap();
        let result = b.value(Type::I32);
        let rhs = b.constant(rhs);
        b.append_inst(SsaInst::primitive(
            op,
            result,
            [SsaOperand::value(lhs), rhs],
            0,
        ))
        .unwrap();
        result
    }

    fn all_params_are(expected: &[u64]) -> SsaProgram {
        let mut b = SsaBuilder::new();
        b.set_result_types(vec![Type::I32]);
        let param_types = vec![Type::I32; expected.len()];
        let (mut current, params) = b.create_block(&param_types);
        let mut holds = compare(&mut b, P::I32Eq, params[0], expected[0]);
        for (param, expected) in params.iter().zip(expected).skip(1) {
            let (more, _) = b.create_block(&[]);
            let (merged, both) = b.create_block(&[Type::I32]);
            b.switch_to(current).unwrap();
            b.set_terminator(SsaTerminator::Branch {
                cond: holds,
                then_edge: SsaBuilder::edge(more, &[], &[]),
                else_edge: SsaBuilder::edge(merged, &[holds], &both),
            })
            .unwrap();
            b.switch_to(more).unwrap();
            let also = compare(&mut b, P::I32Eq, *param, *expected);
            b.set_terminator(SsaTerminator::Goto(SsaBuilder::edge(
                merged,
                &[also],
                &both,
            )))
            .unwrap();
            b.switch_to(merged).unwrap();
            current = merged;
            holds = compare(&mut b, P::I32Ne, both[0], 0);
        }
        let (yes, _) = b.create_block(&[]);
        let (no, _) = b.create_block(&[]);
        b.switch_to(current).unwrap();
        b.set_terminator(SsaTerminator::Branch {
            cond: holds,
            then_edge: SsaBuilder::edge(yes, &[], &[]),
            else_edge: SsaBuilder::edge(no, &[], &[]),
        })
        .unwrap();
        for (block, returned) in [(yes, 10), (no, 20)] {
            b.switch_to(block).unwrap();
            let value = b.value(Type::I32);
            let op = b.add_primitive(P::I32Const { value: returned }).unwrap();
            b.append_inst(SsaInst::primitive(op, value, [SsaOperand::NONE; 2], 0))
                .unwrap();
            b.set_terminator(SsaTerminator::ReturnScalar {
                result: SsaScalarResultLoc::Live {
                    value,
                    ty: Type::I32,
                    slot: FrameSlot(0),
                },
                results: FrameSpan::new(FrameSlot(0), 1),
            })
            .unwrap();
        }
        b.finish().unwrap()
    }

    #[test]
    fn a_chain_of_conditions_branches_on_each_compare_once() {
        for level in [OptimizationLevel::O1, OptimizationLevel::O2] {
            let mut program = all_params_are(&[5, 6, 7, 8]);
            optimize_program(&mut program, level);
            validate_program(&program).unwrap();
            let branches = program
                .blocks
                .iter()
                .filter(|block| matches!(block.terminator, SsaTerminator::Branch { .. }));
            assert_eq!(branches.count(), 4);
            assert_eq!(program.blocks.len(), 6);
            assert!(program.blocks[1..].iter().all(|b| b.params.is_empty()));
        }
    }
}
