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
            Op::CallC { func_idx, .. }
            | Op::ReturnCallC { func_idx, .. }
            | Op::LocalSet {
                val: Expr::CallC { func_idx, .. },
                ..
            }
            | Op::Drop {
                val: Expr::CallC { func_idx, .. },
            } => self.external[*func_idx as usize],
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
        external: m
            .extern_funcs
            .iter()
            .map(|f| f.noreturn || is_c_exit(&f.name))
            .collect(),
    };
    let replaceable = m.functions_the_linker_may_replace();
    let mut changed = false;
    let mut learned = true;
    while learned {
        learned = false;
        for (i, f) in m.functions.iter_mut().enumerate() {
            changed |= known.end_at_calls(f);
            if !known.local[i] && !replaceable[i] && known.describes(f) {
                known.local[i] = true;
                learned = true;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use crate::collections::vec;
    use crate::opt::{optimize_module, Level};
    use crate::{
        AbiType, CallCSig, ConstVal, Expr, ExternFunc, Function, Module, Op, TargetLayout, Type,
    };

    #[test]
    fn custom_extern_noreturn_truncates_and_propagates_to_local_callers() {
        let mut m = Module::with_target_layout(TargetLayout::linux_x86_64());
        m.call_c_sigs.push(CallCSig {
            params: vec![],
            ret: AbiType::Void,
            fixed_args: None,
        });
        m.extern_funcs.push(ExternFunc {
            name: "custom_fatal".into(),
            sig: 0,
            noreturn: true,
        });

        // func 0: calls custom_fatal, followed by dead return 1
        let mut fatal_wrapper = Function::new(vec![], vec![Type::I32], vec![]);
        fatal_wrapper.body = vec![
            Op::CallC {
                func_idx: 0,
                sig_override: None,
                args: vec![],
                sret_dst: None,
                ret_local: None,
            },
            Op::Return {
                vals: vec![Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(1),
                }],
            },
        ];

        // func 1: calls func 0, followed by dead return 2
        let mut caller = Function::new(vec![], vec![Type::I32], vec![Type::I32]);
        caller.body = vec![
            Op::LocalSet {
                idx: 0,
                val: Expr::Call {
                    func_idx: 0,
                    args: vec![],
                },
            },
            Op::Return {
                vals: vec![Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(2),
                }],
            },
        ];

        m.functions.push(fatal_wrapper);
        m.functions.push(caller);
        crate::verify_module(&m).unwrap();

        assert!(optimize_module(&mut m, Level::O1));
        crate::verify_module(&m).unwrap();

        // Dead Return after CallC(custom_fatal) must be truncated to Unreachable.
        assert!(matches!(m.functions[0].body.last(), Some(Op::Unreachable)));
        assert!(!m.functions[0]
            .body
            .iter()
            .any(|op| matches!(op, Op::Return { .. })));

        // Propagated noreturn: dead Return in caller must also be truncated to Unreachable.
        assert!(matches!(m.functions[1].body.last(), Some(Op::Unreachable)));
        assert!(!m.functions[1]
            .body
            .iter()
            .any(|op| matches!(op, Op::Return { .. })));
    }
}
