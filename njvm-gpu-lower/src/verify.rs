//! Structural verifier for lowered `GpuModule`.
//!
//! Enforces the Shady post-lowering invariants:
//! - 100% structured control flow (no raw jumps or labels)
//! - Zero recursive calls (call graph fully lowered to private call stack)
//! - Every `GpuStmt::Barrier` sits at uniform control-flow depth
//!   (never inside a divergent `If` or `Switch` or non-uniform `Loop`).

use njvm_ir::GpuBuiltin;

use crate::ir::{GpuExpr, GpuKernelFn, GpuModule, GpuStmt};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuVerifyError {
    pub kernel: String,
    pub message: String,
}

impl std::fmt::Display for GpuVerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "gpu kernel '{}': {}", self.kernel, self.message)
    }
}

impl std::error::Error for GpuVerifyError {}

pub fn verify_gpu_module(module: &GpuModule) -> Result<(), GpuVerifyError> {
    for k in &module.kernels {
        verify_kernel(module, k)?;
    }
    Ok(())
}

fn expr_is_uniform(e: &GpuExpr, uniform_locals: &[bool]) -> bool {
    match e {
        GpuExpr::Const { .. } | GpuExpr::BoolConst(_) | GpuExpr::ParamGet(_) => true,
        GpuExpr::LocalGet(i) => uniform_locals.get(*i as usize).copied().unwrap_or(false),
        GpuExpr::Builtin(b) => matches!(
            b,
            GpuBuiltin::WorkgroupIdX
                | GpuBuiltin::WorkgroupIdY
                | GpuBuiltin::WorkgroupIdZ
                | GpuBuiltin::NumWorkgroupsX
                | GpuBuiltin::NumWorkgroupsY
                | GpuBuiltin::NumWorkgroupsZ
                | GpuBuiltin::WorkgroupSizeX
                | GpuBuiltin::WorkgroupSizeY
                | GpuBuiltin::WorkgroupSizeZ
        ),
        GpuExpr::Binary { lhs, rhs, .. } => {
            expr_is_uniform(lhs, uniform_locals) && expr_is_uniform(rhs, uniform_locals)
        }
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => expr_is_uniform(val, uniform_locals),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_is_uniform(cond, uniform_locals)
                && expr_is_uniform(then_val, uniform_locals)
                && expr_is_uniform(else_val, uniform_locals)
        }
        GpuExpr::GlobalLoad { .. }
        | GpuExpr::SharedLoad { .. }
        | GpuExpr::CallStackLoad { .. }
        | GpuExpr::ArgRegLoad(_) => false,
    }
}

fn compute_uniform_locals(k: &GpuKernelFn) -> Vec<bool> {
    let mut uniform = vec![true; k.locals.len()];
    fn walk(stmts: &[GpuStmt], in_uniform: bool, uniform: &mut [bool]) -> bool {
        let mut changed = false;
        for s in stmts {
            match s {
                GpuStmt::LocalSet { idx, val } => {
                    let i = *idx as usize;
                    if i < uniform.len()
                        && uniform[i]
                        && (!in_uniform || !expr_is_uniform(val, uniform))
                    {
                        uniform[i] = false;
                        changed = true;
                    }
                }
                GpuStmt::GlobalAtomic { dest: Some(d), .. }
                | GpuStmt::SharedAtomic { dest: Some(d), .. }
                | GpuStmt::GlobalVolatileLoad { dest: d, .. }
                | GpuStmt::SharedVolatileLoad { dest: d, .. } => {
                    let i = *d as usize;
                    if i < uniform.len() && uniform[i] {
                        uniform[i] = false;
                        changed = true;
                    }
                }
                GpuStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let branch_uniform = in_uniform && expr_is_uniform(cond, uniform);
                    changed |= walk(then_body, branch_uniform, uniform);
                    changed |= walk(else_body, branch_uniform, uniform);
                }
                GpuStmt::Switch {
                    scrutinee,
                    cases,
                    default,
                } => {
                    let branch_uniform = in_uniform && expr_is_uniform(scrutinee, uniform);
                    for (_, b) in cases {
                        changed |= walk(b, branch_uniform, uniform);
                    }
                    changed |= walk(default, branch_uniform, uniform);
                }
                GpuStmt::Loop {
                    uniform: lp_u,
                    body,
                } => {
                    changed |= walk(body, in_uniform && *lp_u, uniform);
                }
                _ => {}
            }
        }
        changed
    }
    while walk(&k.body, true, &mut uniform) {}
    uniform
}

fn verify_kernel(module: &GpuModule, k: &GpuKernelFn) -> Result<(), GpuVerifyError> {
    if k.workgroup_size.contains(&0) {
        return Err(GpuVerifyError {
            kernel: k.name.clone(),
            message: "workgroup_size must be non-zero".into(),
        });
    }
    let uniform_locals = compute_uniform_locals(k);
    verify_stmts(module, k, &k.body, &uniform_locals, true, 0)
}

fn verify_stmts(
    module: &GpuModule,
    k: &GpuKernelFn,
    stmts: &[GpuStmt],
    uniform_locals: &[bool],
    is_uniform: bool,
    loop_depth: usize,
) -> Result<(), GpuVerifyError> {
    for stmt in stmts {
        match stmt {
            GpuStmt::Barrier { .. } => {
                if !is_uniform {
                    return Err(GpuVerifyError {
                        kernel: k.name.clone(),
                        message: "Barrier found inside divergent control flow".into(),
                    });
                }
            }
            GpuStmt::Break | GpuStmt::Continue => {
                if loop_depth == 0 {
                    return Err(GpuVerifyError {
                        kernel: k.name.clone(),
                        message: "Break/Continue outside of Loop".into(),
                    });
                }
            }
            GpuStmt::LocalSet { idx, .. } => {
                if *idx as usize >= k.locals.len() {
                    return Err(GpuVerifyError {
                        kernel: k.name.clone(),
                        message: format!("local {idx} out of range (len {})", k.locals.len()),
                    });
                }
            }
            GpuStmt::GlobalVolatileLoad { dest, .. } => {
                if *dest as usize >= k.locals.len() {
                    return Err(GpuVerifyError {
                        kernel: k.name.clone(),
                        message: format!("local {dest} out of range (len {})", k.locals.len()),
                    });
                }
            }
            GpuStmt::SharedVolatileLoad { var_idx, dest, .. } => {
                if *var_idx as usize >= module.shared_vars.len() {
                    return Err(GpuVerifyError {
                        kernel: k.name.clone(),
                        message: format!("shared var {var_idx} out of range"),
                    });
                }
                if *dest as usize >= k.locals.len() {
                    return Err(GpuVerifyError {
                        kernel: k.name.clone(),
                        message: format!("local {dest} out of range (len {})", k.locals.len()),
                    });
                }
            }
            GpuStmt::SharedStore { var_idx, .. }
            | GpuStmt::SharedVolatileStore { var_idx, .. }
            | GpuStmt::SharedAtomic { var_idx, .. } => {
                if *var_idx as usize >= module.shared_vars.len() {
                    return Err(GpuVerifyError {
                        kernel: k.name.clone(),
                        message: format!("shared var {var_idx} out of range"),
                    });
                }
            }
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let branch_uniform = is_uniform && expr_is_uniform(cond, uniform_locals);
                verify_stmts(
                    module,
                    k,
                    then_body,
                    uniform_locals,
                    branch_uniform,
                    loop_depth,
                )?;
                verify_stmts(
                    module,
                    k,
                    else_body,
                    uniform_locals,
                    branch_uniform,
                    loop_depth,
                )?;
            }
            GpuStmt::Switch {
                scrutinee,
                cases,
                default,
            } => {
                let branch_uniform = is_uniform && expr_is_uniform(scrutinee, uniform_locals);
                for (_, body) in cases {
                    verify_stmts(module, k, body, uniform_locals, branch_uniform, loop_depth)?;
                }
                verify_stmts(
                    module,
                    k,
                    default,
                    uniform_locals,
                    branch_uniform,
                    loop_depth,
                )?;
            }
            GpuStmt::Loop { uniform, body } => {
                let child_uniform = is_uniform && *uniform;
                verify_stmts(
                    module,
                    k,
                    body,
                    uniform_locals,
                    child_uniform,
                    loop_depth + 1,
                )?;
            }
            GpuStmt::Nop
            | GpuStmt::CallStackStore { .. }
            | GpuStmt::ArgRegStore { .. }
            | GpuStmt::GlobalStore { .. }
            | GpuStmt::GlobalVolatileStore { .. }
            | GpuStmt::GlobalAtomic { .. }
            | GpuStmt::Return => {}
        }
    }
    Ok(())
}
