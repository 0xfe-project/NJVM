use super::cfg;
use crate::collections::{vec, Vec};
use crate::expr::Expr;
use crate::module::{Function, Module};
use crate::op::Op;

const C_FUNCTIONS_THAT_NEVER_RETURN: [&str; 5] = ["abort", "exit", "_exit", "_Exit", "quick_exit"];

struct NeverReturns {
    local: Vec<bool>,
    external: Vec<bool>,
}

impl NeverReturns {
    fn is_called_by(&self, o: &Op) -> bool {
        match o {
            Op::Call { func_idx, .. }
            | Op::ReturnCall { func_idx, .. }
            | Op::LocalSet {
                val: Expr::Call { func_idx, .. },
                ..
            }
            | Op::Drop {
                val: Expr::Call { func_idx, .. },
            } => self.local[*func_idx as usize],
            Op::CallC { func_idx, .. } | Op::ReturnCallC { func_idx, .. } => {
                self.external[*func_idx as usize]
            }
            _ => false,
        }
    }

    fn end_at_calls(&self, f: &mut Function) -> bool {
        let ops = &mut f.body;
        let ends = |at: usize, ops: &[Op]| {
            self.is_called_by(&ops[at])
                && !ops[at].is_return_call()
                && !matches!(ops.get(at + 1), Some(Op::Unreachable))
        };
        if !cfg::is_flat(ops) || !(0..ops.len()).any(|at| ends(at, ops)) {
            return false;
        }
        let mut out = Vec::with_capacity(ops.len() + 1);
        for o in core::mem::take(ops) {
            let last = self.is_called_by(&o) && !o.is_return_call();
            out.push(o);
            if last {
                out.push(Op::Unreachable);
            }
        }
        *ops = out;
        cfg::simplify(ops)
    }

    fn describes(&self, f: &Function) -> bool {
        cfg::is_flat(&f.body)
            && f.body.last().is_some_and(cfg::ends_transfer)
            && f.body.iter().all(|o| {
                !matches!(o, Op::GotoIndirect { .. })
                    && (!o.leaves_function() || self.is_called_by(o))
            })
    }
}

pub(crate) fn module(m: &mut Module) -> bool {
    let is_c_exit = |name: &str| C_FUNCTIONS_THAT_NEVER_RETURN.contains(&name);
    let mut known = NeverReturns {
        local: vec![false; m.functions.len()],
        external: m.extern_funcs.iter().map(|f| is_c_exit(&f.name)).collect(),
    };
    let mut changed = false;
    let mut learned = true;
    while learned {
        learned = false;
        for (i, f) in m.functions.iter_mut().enumerate() {
            changed |= known.end_at_calls(f);
            if !known.local[i] && known.describes(f) {
                known.local[i] = true;
                learned = true;
            }
        }
    }
    changed
}
