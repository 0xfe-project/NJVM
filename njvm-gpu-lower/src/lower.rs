//! Shady-style GPU lowering pass:
//! - Arbitrary irreducible CFG -> structured state-machine loop + switch
//! - Recursion & device calls -> explicit private call stack + arg registers
//! - Function pointers -> 1-based function IDs + switch dispatch
//! - Divergent barriers -> uniform top-level reconvergence loop with 3-slot shared ring buffer

use std::collections::{BTreeMap, HashMap};

use njvm_ir::{BinaryOp, ConstVal, Expr, GpuBarrierKind, GpuBuiltin, GpuScope, Module, Type};

use crate::cfg::{
    analyze_call_graph, flatten_function, FlatFunction, FlatOp, KernelCallGraph, Terminator,
};
use crate::ir::{
    GpuExpr, GpuKernelFn, GpuMemWidth, GpuModule, GpuParam, GpuScalarType, GpuSharedDecl, GpuStmt,
    LoweredKernelStats,
};

/// Options controlling GPU lowering.
#[derive(Clone, Debug)]
pub struct LowerOptions {
    /// Private call-stack capacity in 64-bit slots when recursion is present.
    pub recursive_stack_slots: u32,
    /// Private call-stack capacity in 64-bit slots for non-recursive calls.
    pub non_recursive_stack_slots: u32,
}

impl Default for LowerOptions {
    fn default() -> Self {
        Self {
            recursive_stack_slots: 1024,
            non_recursive_stack_slots: 256,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowerError {
    pub message: String,
}

impl std::fmt::Display for LowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LowerError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PtrOrigin {
    Unknown,
    Shared(u32),
    Global,
}

impl PtrOrigin {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (PtrOrigin::Unknown, x) | (x, PtrOrigin::Unknown) => x,
            (PtrOrigin::Shared(a), PtrOrigin::Shared(b)) if a == b => PtrOrigin::Shared(a),
            _ => PtrOrigin::Global,
        }
    }
}

/// Flow-sensitive forward dataflow analysis for shared-memory pointer origins.
/// Returns the entry origin state for every basic block in `flat`.
fn analyze_shared_origins_bb(flat: &FlatFunction) -> Vec<Vec<PtrOrigin>> {
    let nbb = flat.blocks.len();
    let nloc = flat.local_types.len();
    let mut in_states: Vec<Vec<PtrOrigin>> = vec![vec![PtrOrigin::Unknown; nloc]; nbb];
    let mut visited = vec![false; nbb];
    if nbb > 0 {
        let entry = flat.entry_bb as usize;
        if entry < nbb {
            visited[entry] = true;
            for state in in_states[entry]
                .iter_mut()
                .take(flat.params.len().min(nloc))
            {
                *state = PtrOrigin::Global;
            }
        }
    }
    for _ in 0..64 {
        let mut changed = false;
        for bi in 0..nbb {
            if !visited[bi] {
                continue;
            }
            let mut cur = in_states[bi].clone();
            for op in &flat.blocks[bi].ops {
                if let FlatOp::LocalSet { idx, val } = op {
                    let o = expr_origin(val, &cur);
                    if (*idx as usize) < nloc {
                        cur[*idx as usize] = o;
                    }
                }
            }
            for succ in crate::cfg::succs(&flat.blocks[bi].term) {
                let si = succ as usize;
                if si >= nbb {
                    continue;
                }
                if !visited[si] {
                    visited[si] = true;
                    changed = true;
                }
                for li in 0..nloc {
                    let joined = in_states[si][li].join(cur[li]);
                    if joined != in_states[si][li] {
                        in_states[si][li] = joined;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    in_states
}

pub(crate) fn expr_origin(e: &Expr, origins: &[PtrOrigin]) -> PtrOrigin {
    match e {
        Expr::GpuSharedAddr(idx) => PtrOrigin::Shared(*idx),
        Expr::Const { .. } | Expr::GpuBuiltin(_) => PtrOrigin::Unknown,
        Expr::LocalGet(idx) => origins
            .get(*idx as usize)
            .copied()
            .unwrap_or(PtrOrigin::Global),
        Expr::Binary { lhs, rhs, .. } => {
            let l = expr_origin(lhs, origins);
            let r = expr_origin(rhs, origins);
            match (l, r) {
                (PtrOrigin::Shared(v), _) | (_, PtrOrigin::Shared(v)) => PtrOrigin::Shared(v),
                (PtrOrigin::Global, _) | (_, PtrOrigin::Global) => PtrOrigin::Global,
                _ => PtrOrigin::Unknown,
            }
        }
        Expr::Convert { val, .. } | Expr::Bitcast { val, .. } | Expr::Unary { val, .. } => {
            expr_origin(val, origins)
        }
        Expr::Select {
            then_val, else_val, ..
        } => expr_origin(then_val, origins).join(expr_origin(else_val, origins)),
        _ => PtrOrigin::Global,
    }
}

/// Lower an NJVM-IR module to a backend-neutral structured `GpuModule`.
pub fn lower_module_to_gpu(module: &Module, opts: &LowerOptions) -> Result<GpuModule, LowerError> {
    if module.gpu_kernels.is_empty() {
        return Err(LowerError {
            message: "module contains no gpu_kernels".into(),
        });
    }
    let mut expanded = module.clone();
    njvm_ir::overflow::expand_module(&mut expanded);
    let module = &expanded;

    let mut shared_vars: Vec<GpuSharedDecl> = module
        .gpu_shared_vars
        .iter()
        .map(|sv| GpuSharedDecl {
            name: sv.name.clone(),
            elem_ty: GpuScalarType::from_ir(sv.elem_ty),
            elem_count: sv.elem_count,
            align: if sv.align == 0 {
                GpuScalarType::from_ir(sv.elem_ty).byte_size()
            } else {
                sv.align
            },
            internal: false,
        })
        .collect();

    let mut kernels = Vec::with_capacity(module.gpu_kernels.len());
    for k in &module.gpu_kernels {
        let lowered = lower_kernel(module, k, &mut shared_vars, opts)?;
        kernels.push(lowered);
    }

    Ok(GpuModule {
        shared_vars,
        kernels,
    })
}

fn u32_const(v: u32) -> GpuExpr {
    GpuExpr::Const {
        ty: GpuScalarType::U32,
        val: ConstVal::I32(v as i32),
    }
}

fn i32_const(v: i32) -> GpuExpr {
    GpuExpr::Const {
        ty: GpuScalarType::I32,
        val: ConstVal::I32(v),
    }
}

fn u64_const(v: u64) -> GpuExpr {
    GpuExpr::Const {
        ty: GpuScalarType::U64,
        val: ConstVal::I64(v as i64),
    }
}

fn pack_to_u64(val: GpuExpr, ty: GpuScalarType) -> GpuExpr {
    match ty {
        GpuScalarType::U64 => val,
        GpuScalarType::I64 | GpuScalarType::F64 => GpuExpr::Bitcast {
            from: ty,
            to: GpuScalarType::U64,
            val: Box::new(val),
        },
        GpuScalarType::U32 => GpuExpr::Convert {
            from: GpuScalarType::U32,
            to: GpuScalarType::U64,
            val: Box::new(val),
        },
        GpuScalarType::I32 | GpuScalarType::F32 => GpuExpr::Convert {
            from: GpuScalarType::U32,
            to: GpuScalarType::U64,
            val: Box::new(GpuExpr::Bitcast {
                from: ty,
                to: GpuScalarType::U32,
                val: Box::new(val),
            }),
        },
        GpuScalarType::Bool => GpuExpr::Select {
            cond: Box::new(val),
            then_val: Box::new(u64_const(1)),
            else_val: Box::new(u64_const(0)),
            ty: GpuScalarType::U64,
        },
    }
}

fn unpack_from_u64(val: GpuExpr, ty: GpuScalarType) -> GpuExpr {
    match ty {
        GpuScalarType::U64 => val,
        GpuScalarType::I64 | GpuScalarType::F64 => GpuExpr::Bitcast {
            from: GpuScalarType::U64,
            to: ty,
            val: Box::new(val),
        },
        GpuScalarType::U32 => GpuExpr::Convert {
            from: GpuScalarType::U64,
            to: GpuScalarType::U32,
            val: Box::new(val),
        },
        GpuScalarType::I32 | GpuScalarType::F32 => GpuExpr::Bitcast {
            from: GpuScalarType::U32,
            to: ty,
            val: Box::new(GpuExpr::Convert {
                from: GpuScalarType::U64,
                to: GpuScalarType::U32,
                val: Box::new(val),
            }),
        },
        GpuScalarType::Bool => GpuExpr::Binary {
            op: BinaryOp::Ne,
            lhs: Box::new(val),
            rhs: Box::new(u64_const(0)),
            op_ty: GpuScalarType::U64,
            res_ty: GpuScalarType::Bool,
        },
    }
}

pub(crate) fn coerce_expr(expr: GpuExpr, from: GpuScalarType, to: GpuScalarType) -> GpuExpr {
    if from == to {
        return expr;
    }
    match (from, to) {
        (GpuScalarType::I32, GpuScalarType::U32) | (GpuScalarType::U32, GpuScalarType::I32) => {
            GpuExpr::Bitcast {
                from,
                to,
                val: Box::new(expr),
            }
        }
        (GpuScalarType::I64, GpuScalarType::U64) | (GpuScalarType::U64, GpuScalarType::I64) => {
            GpuExpr::Bitcast {
                from,
                to,
                val: Box::new(expr),
            }
        }
        (GpuScalarType::I32 | GpuScalarType::U32, GpuScalarType::Bool) => GpuExpr::Binary {
            op: BinaryOp::Ne,
            lhs: Box::new(expr),
            rhs: Box::new(GpuExpr::Const {
                ty: from,
                val: ConstVal::I32(0),
            }),
            op_ty: from,
            res_ty: GpuScalarType::Bool,
        },
        (GpuScalarType::I64 | GpuScalarType::U64, GpuScalarType::Bool) => GpuExpr::Binary {
            op: BinaryOp::Ne,
            lhs: Box::new(expr),
            rhs: Box::new(GpuExpr::Const {
                ty: from,
                val: ConstVal::I64(0),
            }),
            op_ty: from,
            res_ty: GpuScalarType::Bool,
        },
        (GpuScalarType::Bool, GpuScalarType::I32 | GpuScalarType::U32) => GpuExpr::Select {
            cond: Box::new(expr),
            then_val: Box::new(GpuExpr::Const {
                ty: to,
                val: ConstVal::I32(1),
            }),
            else_val: Box::new(GpuExpr::Const {
                ty: to,
                val: ConstVal::I32(0),
            }),
            ty: to,
        },
        _ => GpuExpr::Convert {
            from,
            to,
            val: Box::new(expr),
        },
    }
}

fn add_u64_offset(base: GpuExpr, offset: u32) -> GpuExpr {
    if offset == 0 {
        base
    } else {
        GpuExpr::Binary {
            op: BinaryOp::Add,
            lhs: Box::new(base),
            rhs: Box::new(u64_const(offset as u64)),
            op_ty: GpuScalarType::U64,
            res_ty: GpuScalarType::U64,
        }
    }
}

fn lower_kernel(
    module: &Module,
    kernel: &njvm_ir::GpuKernel,
    shared_vars: &mut Vec<GpuSharedDecl>,
    opts: &LowerOptions,
) -> Result<GpuKernelFn, LowerError> {
    let k_fid = kernel.func_idx;
    let k_func = module
        .functions
        .get(k_fid as usize)
        .ok_or_else(|| LowerError {
            message: format!(
                "kernel '{}' references invalid func_idx {k_fid}",
                kernel.name
            ),
        })?;

    let cg: KernelCallGraph = analyze_call_graph(module, k_fid);
    let imp = module.imported_functions();

    // Flatten every reachable function.
    let mut flat_funcs: BTreeMap<u32, FlatFunction> = BTreeMap::new();
    let mut shared_origins: BTreeMap<u32, Vec<Vec<PtrOrigin>>> = BTreeMap::new();
    for &fid in &cg.reachable_funcs {
        let f = module
            .functions
            .get(fid as usize)
            .ok_or_else(|| LowerError {
                message: format!("reachable func {fid} out of range"),
            })?;
        let ff = flatten_function(module, fid, f).map_err(|message| LowerError { message })?;
        let orig = analyze_shared_origins_bb(&ff);
        flat_funcs.insert(fid, ff);
        shared_origins.insert(fid, orig);
    }

    let had_irreducible_cfg = flat_funcs.values().any(|f| f.is_irreducible);
    let any_barriers = flat_funcs.values().any(|f| f.has_barriers);
    let had_divergent_barriers = flat_funcs.values().any(|f| f.has_divergent_barriers)
        || (any_barriers && (cg.has_calls || had_irreducible_cfg));

    // Layout kernel parameters (push constant block, natural alignment).
    let mut params = Vec::with_capacity(k_func.params.len());
    let mut pc_offset = 0u32;
    for (i, &ty) in k_func.params.iter().enumerate() {
        let gty = GpuScalarType::from_ir(ty);
        let align = gty.byte_size();
        pc_offset = (pc_offset + align - 1) & !(align - 1);
        params.push(GpuParam {
            name: format!("arg{i}"),
            ty: gty,
            offset: pc_offset,
        });
        pc_offset += gty.byte_size();
    }

    // Fast path: reducible, call-free kernel -> native structured control flow
    // (no top-level while(true){switch(state)} state machine, no barrier ring buffer).
    if !cg.has_calls && !had_irreducible_cfg {
        let ff = &flat_funcs[&k_fid];
        let origins = &shared_origins[&k_fid];
        if let Some(structured_body) =
            crate::structurize::try_structurize_kernel(ff, origins, 0, &cg.fn_table)
        {
            let locals: Vec<GpuScalarType> = ff
                .local_types
                .iter()
                .map(|&ty| GpuScalarType::from_ir(ty))
                .collect();
            let mut body: Vec<GpuStmt> =
                Vec::with_capacity(params.len() + structured_body.len() + 1);
            for (pi, _) in params.iter().enumerate() {
                body.push(GpuStmt::LocalSet {
                    idx: pi as u32,
                    val: GpuExpr::ParamGet(pi as u32),
                });
            }
            body.extend(structured_body);
            if !matches!(body.last(), Some(GpuStmt::Return)) {
                body.push(GpuStmt::Return);
            }
            let stats = LoweredKernelStats {
                had_irreducible_cfg: false,
                had_recursion: false,
                had_indirect_calls: false,
                had_divergent_barriers: false,
                uses_call_stack: false,
                uses_barrier_reconvergence: false,
                fn_table_entries: cg.fn_table.len(),
                state_count: 0,
            };
            let mut kfn = GpuKernelFn {
                name: kernel.name.clone(),
                workgroup_size: kernel.workgroup_size,
                params,
                locals,
                call_stack_slots: 0,
                arg_reg_slots: 0,
                body,
                stats,
            };
            crate::opt::optimize_kernel(&mut kfn);
            return Ok(kfn);
        }
    }

    // Allocate unified private locals array.
    let mut locals: Vec<GpuScalarType> = Vec::new();
    let mut alloc_local = |ty: GpuScalarType| -> u32 {
        let id = locals.len() as u32;
        locals.push(ty);
        id
    };

    let state_local = alloc_local(GpuScalarType::U32);
    let sp_local = if cg.has_calls {
        Some(alloc_local(GpuScalarType::U32))
    } else {
        None
    };
    let ret_val_local = if cg.has_calls {
        Some(alloc_local(GpuScalarType::U64))
    } else {
        None
    };
    let round_local = if any_barriers {
        Some(alloc_local(GpuScalarType::U32))
    } else {
        None
    };
    let active_flag_local = if any_barriers {
        Some(alloc_local(GpuScalarType::U32))
    } else {
        None
    };

    // Allocate private local ranges for each reachable function.
    let mut func_local_base: HashMap<u32, u32> = HashMap::new();
    for &fid in &cg.reachable_funcs {
        let ff = &flat_funcs[&fid];
        let base = locals.len() as u32;
        func_local_base.insert(fid, base);
        for &ty in &ff.local_types {
            locals.push(GpuScalarType::from_ir(ty));
        }
    }

    // Assign global state IDs (0 = EXIT/DONE).
    let mut next_state = 1u32;
    let mut func_prologue_state: HashMap<u32, u32> = HashMap::new();
    let mut bb_state: HashMap<(u32, u32), u32> = HashMap::new();
    for &fid in &cg.reachable_funcs {
        if fid != k_fid {
            func_prologue_state.insert(fid, next_state);
            next_state += 1;
        }
        let ff = &flat_funcs[&fid];
        for bb in &ff.blocks {
            bb_state.insert((fid, bb.id), next_state);
            next_state += 1;
        }
    }

    // Map each continuation BB of a Call / CallIndirect so we restore locals & return value.
    // cont_restore[(fid, cont_bb)] = (is_recursive_caller, ret_local_in_caller)
    let mut cont_restore: HashMap<(u32, u32), (bool, Option<u32>)> = HashMap::new();
    for &fid in &cg.reachable_funcs {
        let ff = &flat_funcs[&fid];
        let is_rec = cg.recursive_funcs.contains(&fid);
        for bb in &ff.blocks {
            match &bb.term {
                Terminator::Call {
                    ret_local, cont_bb, ..
                }
                | Terminator::CallIndirect {
                    ret_local, cont_bb, ..
                } => {
                    cont_restore.insert((fid, *cont_bb), (is_rec, *ret_local));
                }
                _ => {}
            }
        }
    }

    let call_stack_slots = if cg.has_recursion {
        opts.recursive_stack_slots
    } else if cg.has_calls {
        opts.non_recursive_stack_slots
    } else {
        0
    };
    let arg_reg_slots = if cg.has_calls {
        cg.reachable_funcs
            .iter()
            .map(|fid| flat_funcs[fid].params.len() as u32)
            .max()
            .unwrap_or(1)
            .max(1)
    } else {
        0
    };

    // Allocate internal 3-slot shared ring buffer if kernel uses barriers.
    let barrier_ring_var = if any_barriers {
        let idx = shared_vars.len() as u32;
        shared_vars.push(GpuSharedDecl {
            name: format!("__njvm_barrier_ring_{}", kernel.name),
            elem_ty: GpuScalarType::U32,
            elem_count: 3,
            align: 4,
            internal: true,
        });
        Some(idx)
    } else {
        None
    };

    // Build switch cases for every state.
    let mut cases: Vec<(u32, Vec<GpuStmt>)> = Vec::new();

    for &fid in &cg.reachable_funcs {
        let ff = &flat_funcs[&fid];
        let local_base = func_local_base[&fid];
        let origins = &shared_origins[&fid];

        // Prologue state for called functions: unpack ArgReg[0..params] into param locals.
        if let Some(&prol_st) = func_prologue_state.get(&fid) {
            let mut stmts = Vec::new();
            for (pi, &pty) in ff.params.iter().enumerate() {
                let gty = GpuScalarType::from_ir(pty);
                stmts.push(GpuStmt::LocalSet {
                    idx: local_base + pi as u32,
                    val: unpack_from_u64(GpuExpr::ArgRegLoad(pi as u32), gty),
                });
            }
            stmts.push(GpuStmt::LocalSet {
                idx: state_local,
                val: u32_const(bb_state[&(fid, ff.entry_bb)]),
            });
            cases.push((prol_st, stmts));
        }

        for bb in &ff.blocks {
            let st_id = bb_state[&(fid, bb.id)];
            let mut stmts = Vec::new();

            // If this BB is a call continuation, restore recursive caller frame & capture return value.
            if let Some(&(restore_frame, ret_local)) = cont_restore.get(&(fid, bb.id)) {
                if restore_frame {
                    let sp = sp_local.unwrap();
                    for li in (0..ff.local_types.len()).rev() {
                        let gty = GpuScalarType::from_ir(ff.local_types[li]);
                        stmts.push(GpuStmt::LocalSet {
                            idx: sp,
                            val: GpuExpr::Binary {
                                op: BinaryOp::Sub,
                                lhs: Box::new(GpuExpr::LocalGet(sp)),
                                rhs: Box::new(u32_const(1)),
                                op_ty: GpuScalarType::U32,
                                res_ty: GpuScalarType::U32,
                            },
                        });
                        stmts.push(GpuStmt::LocalSet {
                            idx: local_base + li as u32,
                            val: unpack_from_u64(
                                GpuExpr::CallStackLoad {
                                    index: Box::new(GpuExpr::LocalGet(sp)),
                                },
                                gty,
                            ),
                        });
                    }
                }
                if let Some(rl) = ret_local {
                    let rty = GpuScalarType::from_ir(ff.local_types[rl as usize]);
                    stmts.push(GpuStmt::LocalSet {
                        idx: local_base + rl,
                        val: unpack_from_u64(GpuExpr::LocalGet(ret_val_local.unwrap()), rty),
                    });
                }
            }

            // Lower straight-line ops with flow-sensitive origin updates.
            let mut bb_origins = origins[bb.id as usize].clone();
            for op in &bb.ops {
                {
                    let expr_ctx = ExprLowerCtx {
                        local_base,
                        local_types: &ff.local_types,
                        origins: &bb_origins,
                        fn_table: &cg.fn_table,
                    };
                    lower_flat_op(op, &expr_ctx, &mut stmts);
                }
                if let FlatOp::LocalSet { idx, val } = op {
                    let o = expr_origin(val, &bb_origins);
                    if (*idx as usize) < bb_origins.len() {
                        bb_origins[*idx as usize] = o;
                    }
                }
            }
            let expr_ctx = ExprLowerCtx {
                local_base,
                local_types: &ff.local_types,
                origins: &bb_origins,
                fn_table: &cg.fn_table,
            };

            // Lower block terminator.
            match &bb.term {
                Terminator::Jump(target) => {
                    stmts.push(GpuStmt::LocalSet {
                        idx: state_local,
                        val: u32_const(bb_state[&(fid, *target)]),
                    });
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let (c_expr, c_ty) = expr_ctx.lower_expr(cond);
                    let c_bool = coerce_expr(c_expr, c_ty, GpuScalarType::Bool);
                    stmts.push(GpuStmt::LocalSet {
                        idx: state_local,
                        val: GpuExpr::Select {
                            cond: Box::new(c_bool),
                            then_val: Box::new(u32_const(bb_state[&(fid, *then_bb)])),
                            else_val: Box::new(u32_const(bb_state[&(fid, *else_bb)])),
                            ty: GpuScalarType::U32,
                        },
                    });
                }
                Terminator::BrTable {
                    index,
                    targets,
                    default,
                } => {
                    let (idx_e, idx_ty) = expr_ctx.lower_expr(index);
                    let idx_u32 = coerce_expr(idx_e, idx_ty, GpuScalarType::U32);
                    let br_cases = targets
                        .iter()
                        .enumerate()
                        .map(|(i, t)| {
                            (
                                i as u32,
                                vec![GpuStmt::LocalSet {
                                    idx: state_local,
                                    val: u32_const(bb_state[&(fid, *t)]),
                                }],
                            )
                        })
                        .collect();
                    stmts.push(GpuStmt::Switch {
                        scrutinee: idx_u32,
                        cases: br_cases,
                        default: vec![GpuStmt::LocalSet {
                            idx: state_local,
                            val: u32_const(bb_state[&(fid, *default)]),
                        }],
                    });
                }
                Terminator::Call {
                    func_idx,
                    args,
                    cont_bb,
                    ..
                } => {
                    let callee_fid = func_idx.saturating_sub(imp);
                    let sp = sp_local.unwrap();
                    // 1. Pack arguments into arg_regs.
                    for (ai, a) in args.iter().enumerate() {
                        let (ae, aty) = expr_ctx.lower_expr(a);
                        stmts.push(GpuStmt::ArgRegStore {
                            slot: ai as u32,
                            val: pack_to_u64(ae, aty),
                        });
                    }
                    // 2. If caller is recursive, push its locals onto call_stack.
                    if cg.recursive_funcs.contains(&fid) {
                        for (li, &lty) in ff.local_types.iter().enumerate() {
                            let gty = GpuScalarType::from_ir(lty);
                            stmts.push(GpuStmt::CallStackStore {
                                index: GpuExpr::LocalGet(sp),
                                val: pack_to_u64(GpuExpr::LocalGet(local_base + li as u32), gty),
                            });
                            stmts.push(GpuStmt::LocalSet {
                                idx: sp,
                                val: GpuExpr::Binary {
                                    op: BinaryOp::Add,
                                    lhs: Box::new(GpuExpr::LocalGet(sp)),
                                    rhs: Box::new(u32_const(1)),
                                    op_ty: GpuScalarType::U32,
                                    res_ty: GpuScalarType::U32,
                                },
                            });
                        }
                    }
                    // 3. Push continuation state ID onto call_stack.
                    let cont_st = bb_state[&(fid, *cont_bb)];
                    stmts.push(GpuStmt::CallStackStore {
                        index: GpuExpr::LocalGet(sp),
                        val: u64_const(cont_st as u64),
                    });
                    stmts.push(GpuStmt::LocalSet {
                        idx: sp,
                        val: GpuExpr::Binary {
                            op: BinaryOp::Add,
                            lhs: Box::new(GpuExpr::LocalGet(sp)),
                            rhs: Box::new(u32_const(1)),
                            op_ty: GpuScalarType::U32,
                            res_ty: GpuScalarType::U32,
                        },
                    });
                    // 4. Jump to callee prologue.
                    let target_st = func_prologue_state
                        .get(&callee_fid)
                        .copied()
                        .unwrap_or_else(|| bb_state[&(callee_fid, 0)]);
                    stmts.push(GpuStmt::LocalSet {
                        idx: state_local,
                        val: u32_const(target_st),
                    });
                }
                Terminator::CallIndirect {
                    callee,
                    args,
                    cont_bb,
                    ..
                } => {
                    let sp = sp_local.unwrap();
                    let (callee_e, callee_ty) = expr_ctx.lower_expr(callee);
                    let callee_id = coerce_expr(callee_e, callee_ty, GpuScalarType::U32);
                    // 1. Pack arguments into arg_regs.
                    for (ai, a) in args.iter().enumerate() {
                        let (ae, aty) = expr_ctx.lower_expr(a);
                        stmts.push(GpuStmt::ArgRegStore {
                            slot: ai as u32,
                            val: pack_to_u64(ae, aty),
                        });
                    }
                    // 2. Save caller frame if recursive.
                    if cg.recursive_funcs.contains(&fid) {
                        for (li, &lty) in ff.local_types.iter().enumerate() {
                            let gty = GpuScalarType::from_ir(lty);
                            stmts.push(GpuStmt::CallStackStore {
                                index: GpuExpr::LocalGet(sp),
                                val: pack_to_u64(GpuExpr::LocalGet(local_base + li as u32), gty),
                            });
                            stmts.push(GpuStmt::LocalSet {
                                idx: sp,
                                val: GpuExpr::Binary {
                                    op: BinaryOp::Add,
                                    lhs: Box::new(GpuExpr::LocalGet(sp)),
                                    rhs: Box::new(u32_const(1)),
                                    op_ty: GpuScalarType::U32,
                                    res_ty: GpuScalarType::U32,
                                },
                            });
                        }
                    }
                    // 3. Push continuation state ID.
                    let cont_st = bb_state[&(fid, *cont_bb)];
                    stmts.push(GpuStmt::CallStackStore {
                        index: GpuExpr::LocalGet(sp),
                        val: u64_const(cont_st as u64),
                    });
                    stmts.push(GpuStmt::LocalSet {
                        idx: sp,
                        val: GpuExpr::Binary {
                            op: BinaryOp::Add,
                            lhs: Box::new(GpuExpr::LocalGet(sp)),
                            rhs: Box::new(u32_const(1)),
                            op_ty: GpuScalarType::U32,
                            res_ty: GpuScalarType::U32,
                        },
                    });
                    // 4. Switch dispatch on fn_id.
                    let mut fn_cases = Vec::new();
                    for (&target_fid, &fn_id) in &cg.fn_table {
                        let target_st = func_prologue_state
                            .get(&target_fid)
                            .copied()
                            .unwrap_or_else(|| bb_state[&(target_fid, 0)]);
                        fn_cases.push((
                            fn_id,
                            vec![GpuStmt::LocalSet {
                                idx: state_local,
                                val: u32_const(target_st),
                            }],
                        ));
                    }
                    stmts.push(GpuStmt::Switch {
                        scrutinee: callee_id,
                        cases: fn_cases,
                        default: vec![GpuStmt::LocalSet {
                            idx: state_local,
                            val: u32_const(0),
                        }],
                    });
                }
                Terminator::Barrier { cont_bb, .. } => {
                    // Yield to the uniform outer reconvergence loop!
                    stmts.push(GpuStmt::LocalSet {
                        idx: state_local,
                        val: u32_const(bb_state[&(fid, *cont_bb)]),
                    });
                    stmts.push(GpuStmt::Break);
                }
                Terminator::Return(opt_val) => {
                    if let Some(v) = opt_val {
                        if let Some(rv) = ret_val_local {
                            let (ve, vty) = expr_ctx.lower_expr(v);
                            stmts.push(GpuStmt::LocalSet {
                                idx: rv,
                                val: pack_to_u64(ve, vty),
                            });
                        }
                    }
                    if fid == k_fid && !cg.recursive_funcs.contains(&k_fid) {
                        stmts.push(GpuStmt::LocalSet {
                            idx: state_local,
                            val: u32_const(0),
                        });
                        stmts.push(GpuStmt::Break);
                    } else if let Some(sp) = sp_local {
                        // If sp == 0, exit kernel; else pop return state from call_stack.
                        stmts.push(GpuStmt::If {
                            cond: GpuExpr::Binary {
                                op: BinaryOp::Eq,
                                lhs: Box::new(GpuExpr::LocalGet(sp)),
                                rhs: Box::new(u32_const(0)),
                                op_ty: GpuScalarType::U32,
                                res_ty: GpuScalarType::Bool,
                            },
                            then_body: vec![
                                GpuStmt::LocalSet {
                                    idx: state_local,
                                    val: u32_const(0),
                                },
                                GpuStmt::Break,
                            ],
                            else_body: vec![
                                GpuStmt::LocalSet {
                                    idx: sp,
                                    val: GpuExpr::Binary {
                                        op: BinaryOp::Sub,
                                        lhs: Box::new(GpuExpr::LocalGet(sp)),
                                        rhs: Box::new(u32_const(1)),
                                        op_ty: GpuScalarType::U32,
                                        res_ty: GpuScalarType::U32,
                                    },
                                },
                                GpuStmt::LocalSet {
                                    idx: state_local,
                                    val: GpuExpr::Convert {
                                        from: GpuScalarType::U64,
                                        to: GpuScalarType::U32,
                                        val: Box::new(GpuExpr::CallStackLoad {
                                            index: Box::new(GpuExpr::LocalGet(sp)),
                                        }),
                                    },
                                },
                            ],
                        });
                    } else {
                        stmts.push(GpuStmt::LocalSet {
                            idx: state_local,
                            val: u32_const(0),
                        });
                        stmts.push(GpuStmt::Break);
                    }
                }
                Terminator::Unreachable => {
                    stmts.push(GpuStmt::LocalSet {
                        idx: state_local,
                        val: u32_const(0),
                    });
                    stmts.push(GpuStmt::Break);
                }
            }

            cases.push((st_id, stmts));
        }
    }

    // Assemble kernel body.
    let mut body: Vec<GpuStmt> = Vec::new();

    // 1. Load kernel parameters from push constants into kernel's param locals.
    let k_local_base = func_local_base[&k_fid];
    for (pi, _) in params.iter().enumerate() {
        body.push(GpuStmt::LocalSet {
            idx: k_local_base + pi as u32,
            val: GpuExpr::ParamGet(pi as u32),
        });
    }

    // 2. Initialize state = kernel entry state, sp = 0.
    body.push(GpuStmt::LocalSet {
        idx: state_local,
        val: u32_const(bb_state[&(k_fid, 0)]),
    });
    if let Some(sp) = sp_local {
        body.push(GpuStmt::LocalSet {
            idx: sp,
            val: u32_const(0),
        });
    }

    // Inner state-machine loop (non-uniform).
    let inner_loop = GpuStmt::Loop {
        uniform: false,
        body: vec![GpuStmt::Switch {
            scrutinee: GpuExpr::LocalGet(state_local),
            cases,
            default: vec![GpuStmt::Break],
        }],
    };

    if let Some(ring_var) = barrier_ring_var {
        let round = round_local.unwrap();
        let active_flag = active_flag_local.unwrap();

        // Initialize 3-slot shared ring buffer uniformly before entering outer loop.
        body.push(GpuStmt::If {
            cond: GpuExpr::Binary {
                op: BinaryOp::Eq,
                lhs: Box::new(GpuExpr::Builtin(GpuBuiltin::LocalInvocationIdX)),
                rhs: Box::new(u32_const(0)),
                op_ty: GpuScalarType::U32,
                res_ty: GpuScalarType::Bool,
            },
            then_body: vec![
                GpuStmt::SharedStore {
                    var_idx: ring_var,
                    byte_offset: u64_const(0),
                    val: u32_const(0),
                    width: GpuMemWidth::I32,
                },
                GpuStmt::SharedStore {
                    var_idx: ring_var,
                    byte_offset: u64_const(4),
                    val: u32_const(0),
                    width: GpuMemWidth::I32,
                },
                GpuStmt::SharedStore {
                    var_idx: ring_var,
                    byte_offset: u64_const(8),
                    val: u32_const(0),
                    width: GpuMemWidth::I32,
                },
            ],
            else_body: vec![],
        });
        body.push(GpuStmt::LocalSet {
            idx: round,
            val: u32_const(0),
        });
        // Uniform initial barrier so ring[0..3] = 0 is visible to all invocations.
        body.push(GpuStmt::Barrier {
            kind: GpuBarrierKind::Control,
            scope: GpuScope::Workgroup,
        });

        // Outer uniform reconvergence loop.
        let cur_off = GpuExpr::Binary {
            op: BinaryOp::Mul,
            lhs: Box::new(GpuExpr::Convert {
                from: GpuScalarType::U32,
                to: GpuScalarType::U64,
                val: Box::new(GpuExpr::LocalGet(round)),
            }),
            rhs: Box::new(u64_const(4)),
            op_ty: GpuScalarType::U64,
            res_ty: GpuScalarType::U64,
        };
        let next_round_expr = GpuExpr::Binary {
            op: BinaryOp::Rem,
            lhs: Box::new(GpuExpr::Binary {
                op: BinaryOp::Add,
                lhs: Box::new(GpuExpr::LocalGet(round)),
                rhs: Box::new(u32_const(1)),
                op_ty: GpuScalarType::U32,
                res_ty: GpuScalarType::U32,
            }),
            rhs: Box::new(u32_const(3)),
            op_ty: GpuScalarType::U32,
            res_ty: GpuScalarType::U32,
        };
        let next_off = GpuExpr::Binary {
            op: BinaryOp::Mul,
            lhs: Box::new(GpuExpr::Convert {
                from: GpuScalarType::U32,
                to: GpuScalarType::U64,
                val: Box::new(next_round_expr.clone()),
            }),
            rhs: Box::new(u64_const(4)),
            op_ty: GpuScalarType::U64,
            res_ty: GpuScalarType::U64,
        };

        body.push(GpuStmt::Loop {
            uniform: true,
            body: vec![
                // Run this thread until barrier or exit.
                GpuStmt::If {
                    cond: GpuExpr::Binary {
                        op: BinaryOp::Ne,
                        lhs: Box::new(GpuExpr::LocalGet(state_local)),
                        rhs: Box::new(u32_const(0)),
                        op_ty: GpuScalarType::U32,
                        res_ty: GpuScalarType::Bool,
                    },
                    then_body: vec![inner_loop],
                    else_body: vec![],
                },
                // Thread 0 clears ring[next] for the next iteration.
                GpuStmt::If {
                    cond: GpuExpr::Binary {
                        op: BinaryOp::Eq,
                        lhs: Box::new(GpuExpr::Builtin(GpuBuiltin::LocalInvocationIdX)),
                        rhs: Box::new(u32_const(0)),
                        op_ty: GpuScalarType::U32,
                        res_ty: GpuScalarType::Bool,
                    },
                    then_body: vec![GpuStmt::SharedStore {
                        var_idx: ring_var,
                        byte_offset: next_off,
                        val: u32_const(0),
                        width: GpuMemWidth::I32,
                    }],
                    else_body: vec![],
                },
                // Any still-active thread marks ring[cur] = 1.
                GpuStmt::If {
                    cond: GpuExpr::Binary {
                        op: BinaryOp::Ne,
                        lhs: Box::new(GpuExpr::LocalGet(state_local)),
                        rhs: Box::new(u32_const(0)),
                        op_ty: GpuScalarType::U32,
                        res_ty: GpuScalarType::Bool,
                    },
                    then_body: vec![GpuStmt::SharedStore {
                        var_idx: ring_var,
                        byte_offset: cur_off.clone(),
                        val: u32_const(1),
                        width: GpuMemWidth::I32,
                    }],
                    else_body: vec![],
                },
                // UNIFORM workgroup barrier: synchronizes user shared/global memory AND ring[cur].
                GpuStmt::Barrier {
                    kind: GpuBarrierKind::Control,
                    scope: GpuScope::Workgroup,
                },
                // Uniformly read ring[cur] and advance round.
                GpuStmt::LocalSet {
                    idx: active_flag,
                    val: GpuExpr::Bitcast {
                        from: GpuScalarType::I32,
                        to: GpuScalarType::U32,
                        val: Box::new(GpuExpr::SharedLoad {
                            var_idx: ring_var,
                            byte_offset: Box::new(cur_off),
                            width: GpuMemWidth::I32,
                        }),
                    },
                },
                GpuStmt::LocalSet {
                    idx: round,
                    val: next_round_expr,
                },
                // Uniform exit when no thread in the workgroup has remaining work.
                GpuStmt::If {
                    cond: GpuExpr::Binary {
                        op: BinaryOp::Eq,
                        lhs: Box::new(GpuExpr::LocalGet(active_flag)),
                        rhs: Box::new(u32_const(0)),
                        op_ty: GpuScalarType::U32,
                        res_ty: GpuScalarType::Bool,
                    },
                    then_body: vec![GpuStmt::Break],
                    else_body: vec![],
                },
            ],
        });
    } else {
        body.push(inner_loop);
    }

    body.push(GpuStmt::Return);

    let stats = LoweredKernelStats {
        had_irreducible_cfg,
        had_recursion: cg.has_recursion,
        had_indirect_calls: cg.has_indirect_calls,
        had_divergent_barriers,
        uses_call_stack: cg.has_calls,
        uses_barrier_reconvergence: any_barriers,
        fn_table_entries: cg.fn_table.len(),
        state_count: (next_state - 1) as usize,
    };

    Ok(GpuKernelFn {
        name: kernel.name.clone(),
        workgroup_size: kernel.workgroup_size,
        params,
        locals,
        call_stack_slots,
        arg_reg_slots,
        body,
        stats,
    })
}

pub(crate) struct ExprLowerCtx<'a> {
    pub(crate) local_base: u32,
    pub(crate) local_types: &'a [Type],
    pub(crate) origins: &'a [PtrOrigin],
    pub(crate) fn_table: &'a BTreeMap<u32, u32>,
}

impl<'a> ExprLowerCtx<'a> {
    pub(crate) fn lower_expr(&self, e: &Expr) -> (GpuExpr, GpuScalarType) {
        match e {
            Expr::Const { ty, val } => {
                let gty = GpuScalarType::from_ir(*ty);
                let cval = match (gty, *val) {
                    (GpuScalarType::U64 | GpuScalarType::I64, ConstVal::I32(v)) => {
                        ConstVal::I64(v as i64)
                    }
                    (_, v) => v,
                };
                (GpuExpr::Const { ty: gty, val: cval }, gty)
            }
            Expr::LocalGet(idx) => {
                let gty = self
                    .local_types
                    .get(*idx as usize)
                    .map(|t| GpuScalarType::from_ir(*t))
                    .unwrap_or(GpuScalarType::I32);
                (GpuExpr::LocalGet(self.local_base + *idx), gty)
            }
            Expr::GpuBuiltin(b) => (GpuExpr::Builtin(*b), GpuScalarType::U32),
            Expr::GpuSharedAddr(_) => (u64_const(0), GpuScalarType::U64),
            Expr::FuncAddr(fid) => {
                let fn_id = self.fn_table.get(fid).copied().unwrap_or(0);
                (u64_const(fn_id as u64), GpuScalarType::U64)
            }
            Expr::Binary { op, lhs, rhs, ty } => {
                let op_ty = GpuScalarType::from_ir(*ty);
                let (le, lty) = self.lower_expr(lhs);
                let (re, rty) = self.lower_expr(rhs);
                let le = coerce_expr(le, lty, op_ty);
                let re = coerce_expr(re, rty, op_ty);
                let is_cmp = matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                );
                let res_ty = if is_cmp { GpuScalarType::I32 } else { op_ty };
                (
                    GpuExpr::Binary {
                        op: *op,
                        lhs: Box::new(le),
                        rhs: Box::new(re),
                        op_ty,
                        res_ty,
                    },
                    res_ty,
                )
            }
            Expr::Unary { op, val, ty } => {
                let gty = GpuScalarType::from_ir(*ty);
                let (ve, vty) = self.lower_expr(val);
                let ve = coerce_expr(ve, vty, gty);
                (
                    GpuExpr::Unary {
                        op: *op,
                        val: Box::new(ve),
                        ty: gty,
                    },
                    gty,
                )
            }
            Expr::Convert { from, to, val } => {
                let fty = GpuScalarType::from_ir(*from);
                let tty = GpuScalarType::from_ir(*to);
                let (ve, vty) = self.lower_expr(val);
                let ve = coerce_expr(ve, vty, fty);
                (coerce_expr(ve, fty, tty), tty)
            }
            Expr::Bitcast { from, to, val } => {
                let fty = GpuScalarType::from_ir(*from);
                let tty = GpuScalarType::from_ir(*to);
                let (ve, vty) = self.lower_expr(val);
                let ve = coerce_expr(ve, vty, fty);
                if fty == tty {
                    (ve, tty)
                } else {
                    (
                        GpuExpr::Bitcast {
                            from: fty,
                            to: tty,
                            val: Box::new(ve),
                        },
                        tty,
                    )
                }
            }
            Expr::Select {
                cond,
                then_val,
                else_val,
            } => {
                let (ce, cty) = self.lower_expr(cond);
                let (te, tty) = self.lower_expr(then_val);
                let (fe, fty) = self.lower_expr(else_val);
                let c_bool = coerce_expr(ce, cty, GpuScalarType::Bool);
                let fe = coerce_expr(fe, fty, tty);
                (
                    GpuExpr::Select {
                        cond: Box::new(c_bool),
                        then_val: Box::new(te),
                        else_val: Box::new(fe),
                        ty: tty,
                    },
                    tty,
                )
            }
            Expr::Load {
                ty,
                ptr,
                offset,
                align,
            } => {
                let width = GpuMemWidth::from_ir(*ty);
                let res_ty = width.scalar_type();
                let (pe, pty) = self.lower_expr(ptr);
                let p_u64 = add_u64_offset(coerce_expr(pe, pty, GpuScalarType::U64), *offset);
                match expr_origin(ptr, self.origins) {
                    PtrOrigin::Shared(var_idx) => (
                        GpuExpr::SharedLoad {
                            var_idx,
                            byte_offset: Box::new(p_u64),
                            width,
                        },
                        res_ty,
                    ),
                    _ => (
                        GpuExpr::GlobalLoad {
                            addr: Box::new(p_u64),
                            width,
                            align: (*align).max(width.byte_size()),
                        },
                        res_ty,
                    ),
                }
            }
            _ => (i32_const(0), GpuScalarType::I32),
        }
    }
}

pub(crate) fn lower_flat_op(op: &FlatOp, ctx: &ExprLowerCtx<'_>, out: &mut Vec<GpuStmt>) {
    match op {
        FlatOp::Nop | FlatOp::Drop(_) => {}
        FlatOp::LocalSet { idx, val } => {
            let dst_ty = ctx
                .local_types
                .get(*idx as usize)
                .map(|t| GpuScalarType::from_ir(*t))
                .unwrap_or(GpuScalarType::I32);
            let (ve, vty) = ctx.lower_expr(val);
            out.push(GpuStmt::LocalSet {
                idx: ctx.local_base + *idx,
                val: coerce_expr(ve, vty, dst_ty),
            });
        }
        FlatOp::GlobalSet { .. } => {}
        FlatOp::Store {
            ty,
            ptr,
            val,
            offset,
            align,
        } => {
            let width = GpuMemWidth::from_ir(*ty);
            let (pe, pty) = ctx.lower_expr(ptr);
            let p_u64 = add_u64_offset(coerce_expr(pe, pty, GpuScalarType::U64), *offset);
            let (ve, vty) = ctx.lower_expr(val);
            let ve = coerce_expr(ve, vty, width.scalar_type());
            match expr_origin(ptr, ctx.origins) {
                PtrOrigin::Shared(var_idx) => {
                    out.push(GpuStmt::SharedStore {
                        var_idx,
                        byte_offset: p_u64,
                        val: ve,
                        width,
                    });
                }
                _ => {
                    out.push(GpuStmt::GlobalStore {
                        addr: p_u64,
                        val: ve,
                        width,
                        align: (*align).max(width.byte_size()),
                    });
                }
            }
        }
        FlatOp::VolatileLoad { ptr, ty, dst } => {
            let width = GpuMemWidth::from_ir(*ty);
            let (pe, pty) = ctx.lower_expr(ptr);
            let p_u64 = coerce_expr(pe, pty, GpuScalarType::U64);
            let mapped_dest = ctx.local_base + *dst;
            match expr_origin(ptr, ctx.origins) {
                PtrOrigin::Shared(var_idx) => {
                    out.push(GpuStmt::SharedVolatileLoad {
                        var_idx,
                        byte_offset: p_u64,
                        width,
                        dest: mapped_dest,
                    });
                }
                _ => {
                    out.push(GpuStmt::GlobalVolatileLoad {
                        addr: p_u64,
                        width,
                        align: width.byte_size(),
                        dest: mapped_dest,
                    });
                }
            }
        }
        FlatOp::VolatileStore { ptr, ty, val } => {
            let width = GpuMemWidth::from_ir(*ty);
            let (pe, pty) = ctx.lower_expr(ptr);
            let p_u64 = coerce_expr(pe, pty, GpuScalarType::U64);
            let (ve, vty) = ctx.lower_expr(val);
            let ve = coerce_expr(ve, vty, width.scalar_type());
            match expr_origin(ptr, ctx.origins) {
                PtrOrigin::Shared(var_idx) => {
                    out.push(GpuStmt::SharedVolatileStore {
                        var_idx,
                        byte_offset: p_u64,
                        val: ve,
                        width,
                    });
                }
                _ => {
                    out.push(GpuStmt::GlobalVolatileStore {
                        addr: p_u64,
                        val: ve,
                        width,
                        align: width.byte_size(),
                    });
                }
            }
        }
        FlatOp::Atomic {
            op,
            width,
            offset,
            ptr,
            val,
            replacement,
            dest,
        } => {
            let Some(ptr_expr) = ptr else {
                return;
            };
            let target_ty = if *width == 8 {
                GpuScalarType::U64
            } else {
                GpuScalarType::U32
            };
            let (pe, pty) = ctx.lower_expr(ptr_expr);
            let p_u64 = add_u64_offset(coerce_expr(pe, pty, GpuScalarType::U64), *offset);
            let ve = val.as_ref().map(|v| {
                let (e, t) = ctx.lower_expr(v);
                coerce_expr(e, t, target_ty)
            });
            let re = replacement.as_ref().map(|r| {
                let (e, t) = ctx.lower_expr(r);
                coerce_expr(e, t, target_ty)
            });
            let mapped_dest = dest.map(|d| ctx.local_base + d);
            match expr_origin(ptr_expr, ctx.origins) {
                PtrOrigin::Shared(var_idx) => {
                    out.push(GpuStmt::SharedAtomic {
                        op: *op,
                        var_idx,
                        byte_offset: p_u64,
                        val: ve,
                        replacement: re,
                        dest: mapped_dest,
                    });
                }
                _ => {
                    out.push(GpuStmt::GlobalAtomic {
                        op: *op,
                        width: *width,
                        addr: p_u64,
                        val: ve,
                        replacement: re,
                        dest: mapped_dest,
                    });
                }
            }
        }
    }
}
