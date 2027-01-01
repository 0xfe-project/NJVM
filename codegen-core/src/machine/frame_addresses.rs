use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use regalloc2::{
    Allocation, Block, Edit, Function, Inst, InstOrEdit, Operand, OperandKind, Output, PReg,
};

use crate::machine::machine_ir::{
    MachineInstKind, MachineIntBinaryOp, MachineIntWidth, MachineStorageType, MachineValue,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Keep,
    Recompute(u32),
    Drop,
}

type Held = BTreeMap<usize, u32>;

struct Frame<'a, F> {
    function: &'a F,
    out: &'a Output,
    offset_of: Vec<Option<u32>>,
}

fn place(allocation: Allocation) -> Option<usize> {
    allocation
        .as_reg()
        .map(PReg::index)
        .or_else(|| Some(PReg::NUM_INDEX + allocation.as_stack()?.index()))
}

fn hold(held: &mut Held, at: Allocation, offset: Option<u32>) {
    let Some(at) = place(at) else { return };
    match offset {
        Some(offset) => held.insert(at, offset),
        None => held.remove(&at),
    };
}

fn is_definition(operand: &Operand) -> bool {
    operand.kind() == OperandKind::Def
}

fn offsets_of<'k, F: Function>(
    function: &F,
    kind_of: impl Fn(Inst) -> Option<&'k MachineInstKind>,
) -> Vec<Option<u32>> {
    let mut offset_of = vec![None; function.num_vregs()];
    for inst in (0..function.num_insts()).map(Inst::new) {
        let operands = function.inst_operands(inst);
        let source = || offset_of[operands.first()?.vreg().vreg()];
        let offset = match kind_of(inst) {
            Some(MachineInstKind::NativeFrameAddr { offset, .. }) => Some(*offset),
            Some(MachineInstKind::IntBinary {
                width: MachineIntWidth::I64,
                op: MachineIntBinaryOp::Add,
                lhs: MachineValue::Reg(_),
                rhs: MachineValue::Imm64(added),
                ..
            }) if operands.len() == 2 => source().and_then(|from: u32| {
                let sum = u64::from(from).wrapping_add(*added);
                u32::try_from(sum).ok()
            }),
            Some(MachineInstKind::Move {
                ty: MachineStorageType::GpI64 | MachineStorageType::GpWord,
                src: MachineValue::Reg(_),
                ..
            }) if operands.len() == 2 => source(),
            _ => None,
        };
        if let (Some(_), Some(result)) = (offset, operands.iter().find(|o| is_definition(o))) {
            offset_of[result.vreg().vreg()] = offset;
        }
    }
    offset_of
}

impl<F: Function> Frame<'_, F> {
    fn steps(&self, block: usize) -> impl Iterator<Item = InstOrEdit<'_>> {
        self.out
            .block_insts_and_edits(self.function, Block::new(block))
    }

    fn operands(&self, inst: Inst) -> impl Iterator<Item = (&Operand, Allocation)> {
        let places = self.out.inst_allocs(inst).iter().copied();
        self.function.inst_operands(inst).iter().zip(places)
    }

    fn offset_defined_by(&self, inst: Inst) -> Option<u32> {
        let mut operands = self.function.inst_operands(inst).iter();
        self.offset_of[operands.find(|o| is_definition(o))?.vreg().vreg()]
    }

    fn run(&self, step: &InstOrEdit, held: &mut Held) {
        match *step {
            InstOrEdit::Edit(Edit::Move { from, to }) => {
                let moved = place(*from).and_then(|from| held.get(&from).copied());
                hold(held, *to, moved);
            }
            InstOrEdit::Inst(inst) => {
                let clobbered = self.function.inst_clobbers(inst);
                held.retain(|at, _| {
                    *at >= PReg::NUM_INDEX || !clobbered.contains(PReg::from_index(*at))
                });
                for (operand, at) in self.operands(inst) {
                    if is_definition(operand) {
                        hold(held, at, self.offset_of[operand.vreg().vreg()]);
                    }
                }
            }
        }
    }

    fn held_on_entry(&self) -> Vec<Held> {
        let blocks = self.function.num_blocks();
        let mut on_entry: Vec<Option<Held>> = vec![None; blocks];
        on_entry[self.function.entry_block().index()] = Some(Held::new());
        let mut is_settled = false;
        while !is_settled {
            is_settled = true;
            for block in 0..blocks {
                let Some(mut held) = on_entry[block].clone() else {
                    continue;
                };
                for step in self.steps(block) {
                    self.run(&step, &mut held);
                }
                for successor in self.function.block_succs(Block::new(block)) {
                    match &mut on_entry[successor.index()] {
                        Some(met) => {
                            let before = met.len();
                            met.retain(|at, offset| held.get(at) == Some(offset));
                            is_settled &= met.len() == before;
                        }
                        unseen => {
                            *unseen = Some(held.clone());
                            is_settled = false;
                        }
                    }
                }
            }
        }
        on_entry
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect()
    }

    fn choice(&self, step: &InstOrEdit, held: &Held) -> Step {
        match *step {
            InstOrEdit::Edit(Edit::Move { from, to }) => {
                match place(*to).and_then(|to| held.get(&to)) {
                    Some(offset) if from.is_stack() => Step::Recompute(*offset),
                    Some(_) => Step::Drop,
                    None => Step::Keep,
                }
            }
            InstOrEdit::Inst(inst) if self.offset_defined_by(inst).is_some() => Step::Drop,
            InstOrEdit::Inst(_) => Step::Keep,
        }
    }

    fn cheapest_choices(&self) -> Vec<Vec<Step>> {
        let choices_in = |(block, mut held): (usize, Held)| {
            self.steps(block)
                .map(|step| {
                    self.run(&step, &mut held);
                    self.choice(&step, &held)
                })
                .collect()
        };
        let on_entry = self.held_on_entry().into_iter();
        on_entry.enumerate().map(choices_in).collect()
    }

    fn keep_what_is_read(&self, block: usize, choices: &mut [Step], live: &mut [bool]) {
        let steps: Vec<InstOrEdit> = self.steps(block).collect();
        for (step, choice) in steps.iter().zip(choices).rev() {
            let (written, read): (Vec<_>, Vec<_>) = match *step {
                InstOrEdit::Edit(Edit::Move { from, to }) => (vec![*to], vec![*from]),
                InstOrEdit::Inst(inst) => {
                    let (written, read): (Vec<_>, Vec<_>) =
                        self.operands(inst).partition(|(o, _)| is_definition(o));
                    let places = |operands: Vec<(_, Allocation)>| {
                        operands.into_iter().map(|(_, at)| at).collect()
                    };
                    (places(written), places(read))
                }
            };
            for at in written.into_iter().filter_map(place) {
                if core::mem::replace(&mut live[at], false) && *choice == Step::Drop {
                    *choice = Step::Keep;
                }
            }
            if *choice == Step::Keep {
                for at in read.into_iter().filter_map(place) {
                    live[at] = true;
                }
            }
        }
    }

    fn keep_what_any_block_reads(&self, choices: &mut [Vec<Step>]) {
        let places = PReg::NUM_INDEX + self.out.num_spillslots;
        let blocks = self.function.num_blocks();
        let mut live_on_entry = vec![vec![false; places]; blocks];
        let mut is_settled = false;
        while !is_settled {
            is_settled = true;
            for block in (0..blocks).rev() {
                let mut live = vec![false; places];
                for successor in self.function.block_succs(Block::new(block)) {
                    for (live, later) in live.iter_mut().zip(&live_on_entry[successor.index()]) {
                        *live |= later;
                    }
                }
                self.keep_what_is_read(block, &mut choices[block], &mut live);
                if live_on_entry[block] != live {
                    live_on_entry[block] = live;
                    is_settled = false;
                }
            }
        }
    }
}

pub(super) fn recompute_instead_of_reloading<'k, F: Function>(
    function: &F,
    out: &Output,
    kind_of: impl Fn(Inst) -> Option<&'k MachineInstKind>,
) -> Option<Vec<Vec<Step>>> {
    if out.num_spillslots == 0 {
        return None;
    }
    let offset_of = offsets_of(function, kind_of);
    offset_of.iter().flatten().next()?;
    let frame = Frame {
        function,
        out,
        offset_of,
    };
    let mut choices = frame.cheapest_choices();
    let recomputes = |step: &Step| matches!(step, Step::Recompute(_));
    if !choices.iter().flatten().any(recomputes) {
        return None;
    }
    frame.keep_what_any_block_reads(&mut choices);
    Some(choices)
}
