use crate::collections::{vec, Vec};
use crate::computed_goto::{for_each_expr, visit_expr};
use crate::expr::Expr;
use crate::module::{Function, Module};
use crate::op::Op;
use crate::types::{ConstVal, Type};

use super::frame::frame_binding;
use super::inline::{renumber_locals, InlinableCallee, Simplify};

const MAX_INLINED_WEIGHT: usize = 100;

pub(super) fn is_worth_inlining(f: &Function) -> bool {
    weight(f) <= MAX_INLINED_WEIGHT
}

fn weight(f: &Function) -> usize {
    let mut weight = f.body.len();
    for o in &f.body {
        for_each_expr(o, &mut |e| visit_expr(e, &mut |_| weight += 1));
    }
    weight
}

fn params_that_steer(f: &Function) -> Vec<bool> {
    let mut steers = vec![false; f.params.len() + f.locals.len()];
    for o in &f.body {
        let decides = match o {
            Op::JmpIf { cond, .. } => cond,
            Op::BrTable { index, .. } => index,
            _ => continue,
        };
        mark_reads(decides, &mut steers);
    }
    loop {
        let before = steers.iter().filter(|s| **s).count();
        for o in &f.body {
            if let Op::LocalSet { idx, val } = o {
                if steers[*idx as usize] {
                    mark_reads(val, &mut steers);
                }
            }
        }
        if steers.iter().filter(|s| **s).count() == before {
            break;
        }
    }
    steers.truncate(f.params.len());
    steers
}

fn mark_reads(e: &Expr, read: &mut [bool]) {
    visit_expr(e, &mut |x| {
        if let Expr::LocalGet(i) = x {
            read[*i as usize] = true;
        }
    });
}

fn called_mut(o: &mut Op) -> Option<(&mut u32, &mut Vec<Expr>)> {
    match o {
        Op::LocalSet {
            val: Expr::Call { func_idx, args },
            ..
        }
        | Op::Drop {
            val: Expr::Call { func_idx, args },
        }
        | Op::Call { func_idx, args }
        | Op::ReturnCall { func_idx, args } => Some((func_idx, args)),
        Op::Return { vals } => match vals.as_mut_slice() {
            [Expr::Call { func_idx, args }] => Some((func_idx, args)),
            _ => None,
        },
        _ => None,
    }
}

type Known = Vec<(u32, Type, ConstVal)>;

pub(super) struct Specialized {
    steering: Vec<Option<Vec<bool>>>,
    made: Vec<Vec<(Known, u32)>>,
}

impl Specialized {
    pub(super) fn new(m: &Module) -> Self {
        Specialized {
            steering: vec![None; m.functions.len()],
            made: vec![Vec::new(); m.functions.len()],
        }
    }

    pub(super) fn calls_in(
        &mut self,
        m: &mut Module,
        caller: usize,
        candidates: &[Option<InlinableCallee>],
        simplify: Simplify,
    ) -> Vec<usize> {
        let mut added = Vec::new();
        let mut body = core::mem::take(&mut m.functions[caller].body);
        for o in &mut body {
            let Some((func_idx, args)) = called_mut(o) else {
                continue;
            };
            let callee = *func_idx as usize;
            let Some(candidate) = candidates.get(callee).and_then(Option::as_ref) else {
                continue;
            };
            let func = &candidate.func;
            if callee == caller
                || !candidate.is_required
                || candidate.passes_aggregates()
                || func.params.len() != args.len()
            {
                continue;
            }
            let steering = self.steering[callee].get_or_insert_with(|| params_that_steer(func));
            let known: Known = args
                .iter()
                .enumerate()
                .filter(|(i, _)| steering[*i])
                .filter_map(|(i, arg)| match arg {
                    Expr::Const { ty, val } => Some((i as u32, *ty, *val)),
                    _ => None,
                })
                .collect();
            if known.is_empty() {
                continue;
            }
            let is_passed = |i: u32| known.iter().all(|(k, ..)| *k != i);
            let mut at = 0;
            args.retain(|_| {
                at += 1;
                is_passed(at - 1)
            });
            let made = self.made[callee].iter().find(|(k, _)| *k == known);
            *func_idx = match made {
                Some((_, made)) => *made,
                None => {
                    let mut f = with_known_params(func, &known, m);
                    simplify(&mut f, &m.extern_globals, &m.extern_funcs);
                    let made = m.functions.len();
                    m.functions.push(f);
                    added.push(made);
                    self.steering.push(None);
                    self.made.push(Vec::new());
                    self.made[callee].push((known, made as u32));
                    made as u32
                }
            };
        }
        m.functions[caller].body = body;
        added
    }
}

fn with_known_params(f: &Function, known: &Known, m: &Module) -> Function {
    let count = f.params.len() as u32;
    let is_known = |i: u32| known.iter().any(|(k, ..)| *k == i);
    let passed: Vec<u32> = (0..count).filter(|i| !is_known(*i)).collect();
    let mut renumbered = vec![0; f.params.len()];
    let order = passed.iter().copied().chain(known.iter().map(|k| k.0));
    for (new, old) in order.enumerate() {
        renumbered[old as usize] = new as u32;
    }
    let map = |local: u32| renumbered.get(local as usize).copied().unwrap_or(local);
    let type_of = |i: &u32| f.params[*i as usize];
    let locals = known.iter().map(|k| type_of(&k.0));
    let mut made = Function::new(
        passed.iter().map(type_of).collect(),
        f.results.clone(),
        locals.chain(f.locals.iter().copied()).collect(),
    );
    let bindings = usize::from(frame_binding(f, &m.extern_globals).is_some());
    made.body = f.body.clone();
    for o in &mut made.body {
        renumber_locals(o, &map);
    }
    let values = known.iter().map(|&(i, ty, val)| Op::LocalSet {
        idx: map(i),
        val: Expr::Const { ty, val },
    });
    made.body.splice(bindings..bindings, values);
    made
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;

    use crate::module::InlineHint;
    use crate::opt::{optimize_module, Level};
    use crate::types::{BinaryOp, MemType};

    fn int(v: i32) -> Expr {
        Expr::Const {
            ty: Type::I32,
            val: ConstVal::I32(v),
        }
    }

    fn less(lhs: Expr, rhs: Expr) -> Expr {
        Expr::Binary {
            op: BinaryOp::Lt,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            ty: Type::I32,
        }
    }

    fn stores(to: u32, values: core::ops::Range<i32>) -> Vec<Op> {
        values
            .map(|v| Op::Store {
                ty: MemType::I32,
                ptr: Expr::LocalGet(to),
                val: int(v),
                offset: v as u32 * 4,
                align: 4,
            })
            .collect()
    }

    fn stores_many_or_one(many: i32) -> Function {
        let mut f = Function::new(vec![Type::Ptr, Type::I32, Type::I32], vec![], vec![]);
        f.body = vec![Op::JmpIf {
            cond: less(Expr::LocalGet(1), int(5)),
            target: 1,
        }];
        f.body.extend(stores(0, 0..many));
        f.body.push(Op::Return { vals: vec![] });
        f.body.push(Op::Label {
            id: 1,
            params: vec![],
        });
        f.body.push(Op::Store {
            ty: MemType::I32,
            ptr: Expr::LocalGet(0),
            val: Expr::LocalGet(2),
            offset: 0,
            align: 4,
        });
        f.body.push(Op::Return { vals: vec![] });
        f
    }

    fn calls_it(steering: [i32; 2], stored: [i32; 2]) -> Function {
        let mut f = Function::new(vec![Type::Ptr], vec![], vec![]);
        for (steering, stored) in steering.into_iter().zip(stored) {
            f.body.push(Op::Call {
                func_idx: 1,
                args: vec![Expr::LocalGet(0), int(steering), int(stored)],
            });
        }
        f.body.push(Op::Return { vals: vec![] });
        f
    }

    fn module(steering: [i32; 2], many: i32) -> Module {
        let mut m = Module::with_target_layout(crate::types::TargetLayout::linux_x86_64());
        m.functions = vec![calls_it(steering, [8, 9]), stores_many_or_one(many)];
        m.exports.push(crate::module::Export {
            name: "caller".into(),
            kind: crate::module::ExportKind::Function,
            index: 0,
        });
        m.inline_hints.push((1, InlineHint::Always));
        m
    }

    fn called(m: &Module, caller: usize) -> Vec<u32> {
        let calls = m.functions[caller].body.iter().filter_map(|o| match o {
            Op::Call { func_idx, .. } | Op::ReturnCall { func_idx, .. } => Some(*func_idx),
            _ => None,
        });
        calls.collect()
    }

    #[test]
    fn only_params_that_reach_a_branch_steer() {
        assert_eq!(
            params_that_steer(&stores_many_or_one(1)),
            [false, true, false]
        );
    }

    #[test]
    fn what_is_short_once_its_constants_are_known_is_inlined() {
        let mut m = module([1, 1], 60);
        optimize_module(&mut m, Level::O2);
        assert_eq!(called(&m, 0), []);
        let stored = m.functions[0]
            .body
            .iter()
            .filter(|o| matches!(o, Op::Store { .. }));
        assert!(stored.count() <= 2, "{:#?}", m.functions[0].body);
    }

    #[test]
    fn what_stays_long_is_shared_by_calls_with_the_same_constants() {
        let mut m = module([9, 9], 60);
        optimize_module(&mut m, Level::O2);
        assert_eq!(called(&m, 0), [2, 2]);
        assert_eq!(m.functions.len(), 3);
        assert_eq!(m.functions[2].params, [Type::Ptr, Type::I32]);
        assert!(!m.functions[2]
            .body
            .iter()
            .any(|o| matches!(o, Op::JmpIf { .. })));
    }

    #[test]
    fn different_constants_make_different_functions() {
        let mut m = module([9, 8], 60);
        optimize_module(&mut m, Level::O2);
        assert_eq!(called(&m, 0), [2, 3]);
    }
}
