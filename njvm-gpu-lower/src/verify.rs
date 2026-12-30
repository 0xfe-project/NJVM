//! Structural verifier for lowered `GpuModule`.
//!
//! Enforces the Shady post-lowering invariants:
//! - 100% structured control flow (no raw jumps or labels)
//! - Zero recursive calls (call graph fully lowered to private call stack)
//! - Every `GpuStmt::Barrier` sits at uniform control-flow depth
//!   (never inside a divergent `If` or `Switch` or non-uniform `Loop`).

use crate::ir::{GpuKernelFn, GpuModule, GpuStmt};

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

fn verify_kernel(module: &GpuModule, k: &GpuKernelFn) -> Result<(), GpuVerifyError> {
    if k.workgroup_size.iter().any(|&d| d == 0) {
        return Err(GpuVerifyError {
            kernel: k.name.clone(),
            message: "workgroup_size must be non-zero".into(),
        });
    }
    verify_stmts(module, k, &k.body, true, 0)
}

fn verify_stmts(
    module: &GpuModule,
    k: &GpuKernelFn,
    stmts: &[GpuStmt],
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
            GpuStmt::SharedStore { var_idx, .. } | GpuStmt::SharedAtomic { var_idx, .. } => {
                if *var_idx as usize >= module.shared_vars.len() {
                    return Err(GpuVerifyError {
                        kernel: k.name.clone(),
                        message: format!("shared var {var_idx} out of range"),
                    });
                }
            }
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                // Inside a conditional branch, control flow is potentially divergent.
                verify_stmts(module, k, then_body, false, loop_depth)?;
                verify_stmts(module, k, else_body, false, loop_depth)?;
            }
            GpuStmt::Switch { cases, default, .. } => {
                for (_, body) in cases {
                    verify_stmts(module, k, body, false, loop_depth)?;
                }
                verify_stmts(module, k, default, false, loop_depth)?;
            }
            GpuStmt::Loop { uniform, body } => {
                let child_uniform = is_uniform && *uniform;
                verify_stmts(module, k, body, child_uniform, loop_depth + 1)?;
            }
            GpuStmt::Nop
            | GpuStmt::CallStackStore { .. }
            | GpuStmt::ArgRegStore { .. }
            | GpuStmt::GlobalStore { .. }
            | GpuStmt::GlobalAtomic { .. }
            | GpuStmt::Return => {}
        }
    }
    Ok(())
}
