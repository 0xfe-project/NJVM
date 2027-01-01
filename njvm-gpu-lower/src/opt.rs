//! Structured GPU IR optimization pass:
//! - Constant & copy propagation
//! - Redundant Convert / Bitcast / Select cleanup
//! - Straight-line single-use expression inlining
//! - Dead local elimination & local slot compaction

use njvm_ir::{BinaryOp, ConstVal, UnaryOp};

use crate::ir::{GpuExpr, GpuKernelFn, GpuScalarType, GpuStmt};

/// Run all local-slot and expression cleanup passes on a lowered kernel.
pub fn optimize_kernel(k: &mut GpuKernelFn) {
    // Skip aggressive local compaction on empty kernels.
    if k.body.is_empty() {
        return;
    }
    for _ in 0..6 {
        let mut changed = false;
        changed |= fold_and_simplify_stmts(&mut k.body);
        changed |= normalize_local_signedness(k);
        changed |= simplify_empty_ifs(&mut k.body);
        changed |= propagate_copies_stmts(&mut k.body, k.locals.len());
        changed |= inline_single_use_stmts(&mut k.body, k.locals.len());
        changed |= eliminate_dead_locals(&mut k.body, k.locals.len());
        changed |= strip_nops(&mut k.body);
        if !changed {
            break;
        }
    }
    compact_locals(k);
}

fn is_side_effect_free(e: &GpuExpr) -> bool {
    match e {
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::LocalGet(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_)
        | GpuExpr::ArgRegLoad(_) => true,
        GpuExpr::CallStackLoad { index } => is_side_effect_free(index),
        GpuExpr::GlobalLoad { .. } | GpuExpr::SharedLoad { .. } => true,
        GpuExpr::Binary { lhs, rhs, .. } => is_side_effect_free(lhs) && is_side_effect_free(rhs),
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => is_side_effect_free(val),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            is_side_effect_free(cond)
                && is_side_effect_free(then_val)
                && is_side_effect_free(else_val)
        }
    }
}

fn is_pure_no_mem(e: &GpuExpr) -> bool {
    match e {
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::LocalGet(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_) => true,
        GpuExpr::GlobalLoad { .. }
        | GpuExpr::SharedLoad { .. }
        | GpuExpr::CallStackLoad { .. }
        | GpuExpr::ArgRegLoad(_) => false,
        GpuExpr::Binary { lhs, rhs, .. } => is_pure_no_mem(lhs) && is_pure_no_mem(rhs),
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => is_pure_no_mem(val),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => is_pure_no_mem(cond) && is_pure_no_mem(then_val) && is_pure_no_mem(else_val),
    }
}

fn is_trivial_copy(e: &GpuExpr) -> bool {
    matches!(
        e,
        GpuExpr::Const { .. }
            | GpuExpr::BoolConst(_)
            | GpuExpr::LocalGet(_)
            | GpuExpr::ParamGet(_)
            | GpuExpr::Builtin(_)
    )
}

fn expr_cost(e: &GpuExpr) -> usize {
    match e {
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::LocalGet(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_) => 1,
        GpuExpr::CallStackLoad { index } => 2 + expr_cost(index),
        GpuExpr::ArgRegLoad(_) => 2,
        GpuExpr::GlobalLoad { addr, .. } => 3 + expr_cost(addr),
        GpuExpr::SharedLoad { byte_offset, .. } => 2 + expr_cost(byte_offset),
        GpuExpr::Binary { lhs, rhs, .. } => 1 + expr_cost(lhs) + expr_cost(rhs),
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => 1 + expr_cost(val),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => 1 + expr_cost(cond) + expr_cost(then_val) + expr_cost(else_val),
    }
}

fn expr_reads_local(e: &GpuExpr, target: u32) -> bool {
    match e {
        GpuExpr::LocalGet(i) => *i == target,
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_)
        | GpuExpr::ArgRegLoad(_) => false,
        GpuExpr::CallStackLoad { index } => expr_reads_local(index, target),
        GpuExpr::GlobalLoad { addr, .. } => expr_reads_local(addr, target),
        GpuExpr::SharedLoad { byte_offset, .. } => expr_reads_local(byte_offset, target),
        GpuExpr::Binary { lhs, rhs, .. } => {
            expr_reads_local(lhs, target) || expr_reads_local(rhs, target)
        }
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => expr_reads_local(val, target),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_reads_local(cond, target)
                || expr_reads_local(then_val, target)
                || expr_reads_local(else_val, target)
        }
    }
}

fn expr_reads_mem(e: &GpuExpr) -> bool {
    match e {
        GpuExpr::GlobalLoad { .. }
        | GpuExpr::SharedLoad { .. }
        | GpuExpr::CallStackLoad { .. }
        | GpuExpr::ArgRegLoad(_) => true,
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::LocalGet(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_) => false,
        GpuExpr::Binary { lhs, rhs, .. } => expr_reads_mem(lhs) || expr_reads_mem(rhs),
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => expr_reads_mem(val),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => expr_reads_mem(cond) || expr_reads_mem(then_val) || expr_reads_mem(else_val),
    }
}

fn count_local_reads_expr(e: &GpuExpr, counts: &mut [u32]) {
    match e {
        GpuExpr::LocalGet(i) => {
            if let Some(c) = counts.get_mut(*i as usize) {
                *c = c.saturating_add(1);
            }
        }
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_)
        | GpuExpr::ArgRegLoad(_) => {}
        GpuExpr::CallStackLoad { index } => count_local_reads_expr(index, counts),
        GpuExpr::GlobalLoad { addr, .. } => count_local_reads_expr(addr, counts),
        GpuExpr::SharedLoad { byte_offset, .. } => count_local_reads_expr(byte_offset, counts),
        GpuExpr::Binary { lhs, rhs, .. } => {
            count_local_reads_expr(lhs, counts);
            count_local_reads_expr(rhs, counts);
        }
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => count_local_reads_expr(val, counts),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            count_local_reads_expr(cond, counts);
            count_local_reads_expr(then_val, counts);
            count_local_reads_expr(else_val, counts);
        }
    }
}

fn count_local_reads_stmts(stmts: &[GpuStmt], counts: &mut [u32]) {
    for s in stmts {
        match s {
            GpuStmt::Nop | GpuStmt::Break | GpuStmt::Continue | GpuStmt::Return => {}
            GpuStmt::LocalSet { val, .. } | GpuStmt::ArgRegStore { val, .. } => {
                count_local_reads_expr(val, counts);
            }
            GpuStmt::CallStackStore { index, val } => {
                count_local_reads_expr(index, counts);
                count_local_reads_expr(val, counts);
            }
            GpuStmt::GlobalStore { addr, val, .. }
            | GpuStmt::GlobalVolatileStore { addr, val, .. } => {
                count_local_reads_expr(addr, counts);
                count_local_reads_expr(val, counts);
            }
            GpuStmt::SharedStore {
                byte_offset, val, ..
            }
            | GpuStmt::SharedVolatileStore {
                byte_offset, val, ..
            } => {
                count_local_reads_expr(byte_offset, counts);
                count_local_reads_expr(val, counts);
            }
            GpuStmt::GlobalVolatileLoad { addr, .. } => {
                count_local_reads_expr(addr, counts);
            }
            GpuStmt::SharedVolatileLoad { byte_offset, .. } => {
                count_local_reads_expr(byte_offset, counts);
            }
            GpuStmt::GlobalAtomic {
                addr,
                val,
                replacement,
                ..
            } => {
                count_local_reads_expr(addr, counts);
                if let Some(v) = val {
                    count_local_reads_expr(v, counts);
                }
                if let Some(r) = replacement {
                    count_local_reads_expr(r, counts);
                }
            }
            GpuStmt::SharedAtomic {
                byte_offset,
                val,
                replacement,
                ..
            } => {
                count_local_reads_expr(byte_offset, counts);
                if let Some(v) = val {
                    count_local_reads_expr(v, counts);
                }
                if let Some(r) = replacement {
                    count_local_reads_expr(r, counts);
                }
            }
            GpuStmt::Barrier { .. } => {}
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                count_local_reads_expr(cond, counts);
                count_local_reads_stmts(then_body, counts);
                count_local_reads_stmts(else_body, counts);
            }
            GpuStmt::Switch {
                scrutinee,
                cases,
                default,
            } => {
                count_local_reads_expr(scrutinee, counts);
                for (_, b) in cases {
                    count_local_reads_stmts(b, counts);
                }
                count_local_reads_stmts(default, counts);
            }
            GpuStmt::Loop { body, .. } => count_local_reads_stmts(body, counts),
        }
    }
}

fn collect_written_locals(stmts: &[GpuStmt], written: &mut [bool]) {
    for s in stmts {
        match s {
            GpuStmt::LocalSet { idx, .. } => {
                if let Some(w) = written.get_mut(*idx as usize) {
                    *w = true;
                }
            }
            GpuStmt::GlobalAtomic { dest: Some(d), .. }
            | GpuStmt::SharedAtomic { dest: Some(d), .. }
            | GpuStmt::GlobalVolatileLoad { dest: d, .. }
            | GpuStmt::SharedVolatileLoad { dest: d, .. } => {
                if let Some(w) = written.get_mut(*d as usize) {
                    *w = true;
                }
            }
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_written_locals(then_body, written);
                collect_written_locals(else_body, written);
            }
            GpuStmt::Switch { cases, default, .. } => {
                for (_, b) in cases {
                    collect_written_locals(b, written);
                }
                collect_written_locals(default, written);
            }
            GpuStmt::Loop { body, .. } => collect_written_locals(body, written),
            _ => {}
        }
    }
}

fn fold_expr(e: &mut GpuExpr) -> bool {
    let mut changed = false;
    match e {
        GpuExpr::CallStackLoad { index } => changed |= fold_expr(index),
        GpuExpr::GlobalLoad { addr, .. } => changed |= fold_expr(addr),
        GpuExpr::SharedLoad { byte_offset, .. } => changed |= fold_expr(byte_offset),
        GpuExpr::Binary { lhs, rhs, .. } => {
            changed |= fold_expr(lhs);
            changed |= fold_expr(rhs);
        }
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => changed |= fold_expr(val),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            changed |= fold_expr(cond);
            changed |= fold_expr(then_val);
            changed |= fold_expr(else_val);
        }
        _ => {}
    }

    // Local simplifications.
    let replacement = match e {
        GpuExpr::Convert { from, to, val } if from == to => Some((**val).clone()),
        GpuExpr::Bitcast { from, to, val } if from == to => Some((**val).clone()),
        GpuExpr::Convert { from: _, to, val } => match val.as_ref() {
            GpuExpr::Const { ty, val: cval } => fold_const_convert(*ty, *to, *cval),
            _ => None,
        },
        GpuExpr::Bitcast { from, to, val } => match val.as_ref() {
            GpuExpr::Bitcast {
                from: inner_from,
                to: inner_to,
                val: inner_val,
            } if inner_to == from && inner_from == to => Some((**inner_val).clone()),
            GpuExpr::Const { ty: _, val: cval }
                if !from.is_float() && !to.is_float() && from.byte_size() == to.byte_size() =>
            {
                Some(GpuExpr::Const {
                    ty: *to,
                    val: *cval,
                })
            }
            GpuExpr::Binary {
                op: bop @ (BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul),
                lhs,
                rhs,
                op_ty: GpuScalarType::I64,
                res_ty: GpuScalarType::I64,
            } if *from == GpuScalarType::I64 && *to == GpuScalarType::U64 => {
                let unwrap_u64 = |e: &GpuExpr| -> Option<GpuExpr> {
                    match e {
                        GpuExpr::Bitcast {
                            from: GpuScalarType::U64,
                            to: GpuScalarType::I64,
                            val,
                        } => Some((**val).clone()),
                        GpuExpr::Const {
                            ty: GpuScalarType::I64,
                            val,
                        } => Some(GpuExpr::Const {
                            ty: GpuScalarType::U64,
                            val: *val,
                        }),
                        _ => None,
                    }
                };
                match (unwrap_u64(lhs), unwrap_u64(rhs)) {
                    (Some(ul), Some(ur)) => Some(GpuExpr::Binary {
                        op: *bop,
                        lhs: Box::new(ul),
                        rhs: Box::new(ur),
                        op_ty: GpuScalarType::U64,
                        res_ty: GpuScalarType::U64,
                    }),
                    _ => None,
                }
            }
            _ => None,
        },
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => match cond.as_ref() {
            GpuExpr::BoolConst(true) => Some((**then_val).clone()),
            GpuExpr::BoolConst(false) => Some((**else_val).clone()),
            _ if then_val == else_val => Some((**then_val).clone()),
            _ => None,
        },
        GpuExpr::Binary {
            op,
            lhs,
            rhs,
            op_ty,
            res_ty,
        } => fold_binary(*op, lhs, rhs, *op_ty, *res_ty),
        GpuExpr::Unary { op, val, ty } => {
            if *op == UnaryOp::Not && *ty == GpuScalarType::Bool {
                if let GpuExpr::BoolConst(b) = val.as_ref() {
                    Some(GpuExpr::BoolConst(!*b))
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(new_e) = replacement {
        *e = new_e;
        changed = true;
    }
    changed
}

fn fold_const_convert(from: GpuScalarType, to: GpuScalarType, cval: ConstVal) -> Option<GpuExpr> {
    if from == to {
        return Some(GpuExpr::Const { ty: to, val: cval });
    }
    match (from, to, cval) {
        (GpuScalarType::I32, GpuScalarType::U32, ConstVal::I32(v)) => Some(GpuExpr::Const {
            ty: GpuScalarType::U32,
            val: ConstVal::I32(v),
        }),
        (GpuScalarType::U32, GpuScalarType::I32, ConstVal::I32(v)) => Some(GpuExpr::Const {
            ty: GpuScalarType::I32,
            val: ConstVal::I32(v),
        }),
        (GpuScalarType::I32, GpuScalarType::I64, ConstVal::I32(v)) => Some(GpuExpr::Const {
            ty: GpuScalarType::I64,
            val: ConstVal::I64(v as i64),
        }),
        (GpuScalarType::I32, GpuScalarType::U64, ConstVal::I32(v)) => Some(GpuExpr::Const {
            ty: GpuScalarType::U64,
            val: ConstVal::I64(v as i64),
        }),
        (GpuScalarType::U32, GpuScalarType::U64, ConstVal::I32(v)) => Some(GpuExpr::Const {
            ty: GpuScalarType::U64,
            val: ConstVal::I64(v as u32 as u64 as i64),
        }),
        (GpuScalarType::U32, GpuScalarType::I64, ConstVal::I32(v)) => Some(GpuExpr::Const {
            ty: GpuScalarType::I64,
            val: ConstVal::I64(v as u32 as i64),
        }),
        (GpuScalarType::I64 | GpuScalarType::U64, GpuScalarType::U32, ConstVal::I64(v)) => {
            Some(GpuExpr::Const {
                ty: GpuScalarType::U32,
                val: ConstVal::I32(v as u32 as i32),
            })
        }
        (GpuScalarType::I64 | GpuScalarType::U64, GpuScalarType::I32, ConstVal::I64(v)) => {
            Some(GpuExpr::Const {
                ty: GpuScalarType::I32,
                val: ConstVal::I32(v as i32),
            })
        }
        (GpuScalarType::I32, GpuScalarType::Bool, ConstVal::I32(v)) => {
            Some(GpuExpr::BoolConst(v != 0))
        }
        (GpuScalarType::U32, GpuScalarType::Bool, ConstVal::I32(v)) => {
            Some(GpuExpr::BoolConst(v != 0))
        }
        _ => None,
    }
}

fn const_is_zero(e: &GpuExpr) -> bool {
    matches!(
        e,
        GpuExpr::Const {
            val: ConstVal::I32(0) | ConstVal::I64(0),
            ..
        }
    )
}

fn const_is_one(e: &GpuExpr) -> bool {
    matches!(
        e,
        GpuExpr::Const {
            val: ConstVal::I32(1) | ConstVal::I64(1),
            ..
        }
    )
}

fn fold_binary(
    op: BinaryOp,
    lhs: &GpuExpr,
    rhs: &GpuExpr,
    op_ty: GpuScalarType,
    res_ty: GpuScalarType,
) -> Option<GpuExpr> {
    // Fold comparison-to-bool wrappers: (cmp_i32) != 0 -> cmp_bool, (cmp_i32) == 0 -> negated cmp_bool
    if res_ty == GpuScalarType::Bool
        && matches!(op, BinaryOp::Ne | BinaryOp::Eq)
        && const_is_zero(rhs)
    {
        let inner_cmp = match lhs {
            GpuExpr::Binary {
                op: cop,
                lhs: cl,
                rhs: cr,
                op_ty: cty,
                res_ty: GpuScalarType::I32 | GpuScalarType::U32,
            } if matches!(
                cop,
                BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
            ) =>
            {
                Some((*cop, cl.clone(), cr.clone(), *cty))
            }
            _ => None,
        };
        if let Some((cop, cl, cr, cty)) = inner_cmp {
            if op == BinaryOp::Ne {
                return Some(GpuExpr::Binary {
                    op: cop,
                    lhs: cl,
                    rhs: cr,
                    op_ty: cty,
                    res_ty: GpuScalarType::Bool,
                });
            } else if !cty.is_float() {
                let inv = match cop {
                    BinaryOp::Eq => BinaryOp::Ne,
                    BinaryOp::Ne => BinaryOp::Eq,
                    BinaryOp::Lt => BinaryOp::Ge,
                    BinaryOp::Le => BinaryOp::Gt,
                    BinaryOp::Gt => BinaryOp::Le,
                    BinaryOp::Ge => BinaryOp::Lt,
                    _ => unreachable!(),
                };
                return Some(GpuExpr::Binary {
                    op: inv,
                    lhs: cl,
                    rhs: cr,
                    op_ty: cty,
                    res_ty: GpuScalarType::Bool,
                });
            }
        }
    }
    // Algebraic identities for integer arithmetic.
    if !op_ty.is_float() {
        match op {
            BinaryOp::Add if const_is_zero(rhs) => return Some(lhs.clone()),
            BinaryOp::Add if const_is_zero(lhs) => return Some(rhs.clone()),
            BinaryOp::Sub if const_is_zero(rhs) => return Some(lhs.clone()),
            BinaryOp::Mul if const_is_one(rhs) => return Some(lhs.clone()),
            BinaryOp::Mul if const_is_one(lhs) => return Some(rhs.clone()),
            BinaryOp::Shl | BinaryOp::Shr if const_is_zero(rhs) => return Some(lhs.clone()),
            BinaryOp::Or | BinaryOp::Xor if const_is_zero(rhs) => return Some(lhs.clone()),
            BinaryOp::Or | BinaryOp::Xor if const_is_zero(lhs) => return Some(rhs.clone()),
            _ => {}
        }
    }
    // Constant folding for integer ops.
    match (lhs, rhs) {
        (
            GpuExpr::Const {
                val: ConstVal::I32(a),
                ..
            },
            GpuExpr::Const {
                val: ConstVal::I32(b),
                ..
            },
        ) if !op_ty.is_64() && !op_ty.is_float() => {
            let ua = *a as u32;
            let ub = *b as u32;
            let val = match op {
                BinaryOp::Add => ua.wrapping_add(ub) as i32,
                BinaryOp::Sub => ua.wrapping_sub(ub) as i32,
                BinaryOp::Mul => ua.wrapping_mul(ub) as i32,
                BinaryOp::And => (ua & ub) as i32,
                BinaryOp::Or => (ua | ub) as i32,
                BinaryOp::Xor => (ua ^ ub) as i32,
                BinaryOp::Shl => ua.wrapping_shl(ub) as i32,
                BinaryOp::Shr => {
                    if op_ty.is_signed_int() {
                        a.wrapping_shr(ub)
                    } else {
                        ua.wrapping_shr(ub) as i32
                    }
                }
                BinaryOp::Eq => {
                    return Some(if res_ty == GpuScalarType::Bool {
                        GpuExpr::BoolConst(a == b)
                    } else {
                        GpuExpr::Const {
                            ty: res_ty,
                            val: ConstVal::I32(i32::from(a == b)),
                        }
                    });
                }
                BinaryOp::Ne => {
                    return Some(if res_ty == GpuScalarType::Bool {
                        GpuExpr::BoolConst(a != b)
                    } else {
                        GpuExpr::Const {
                            ty: res_ty,
                            val: ConstVal::I32(i32::from(a != b)),
                        }
                    });
                }
                _ => return None,
            };
            Some(GpuExpr::Const {
                ty: res_ty,
                val: ConstVal::I32(val),
            })
        }
        (
            GpuExpr::Const {
                val: ConstVal::I64(a),
                ..
            },
            GpuExpr::Const {
                val: ConstVal::I64(b),
                ..
            },
        ) if op_ty.is_64() && !op_ty.is_float() => {
            let ua = *a as u64;
            let ub = *b as u64;
            let val = match op {
                BinaryOp::Add => ua.wrapping_add(ub) as i64,
                BinaryOp::Sub => ua.wrapping_sub(ub) as i64,
                BinaryOp::Mul => ua.wrapping_mul(ub) as i64,
                BinaryOp::And => (ua & ub) as i64,
                BinaryOp::Or => (ua | ub) as i64,
                BinaryOp::Xor => (ua ^ ub) as i64,
                _ => return None,
            };
            Some(GpuExpr::Const {
                ty: res_ty,
                val: ConstVal::I64(val),
            })
        }
        _ => None,
    }
}

fn fold_and_simplify_stmts(stmts: &mut [GpuStmt]) -> bool {
    let mut changed = false;
    for s in stmts {
        match s {
            GpuStmt::Nop | GpuStmt::Break | GpuStmt::Continue | GpuStmt::Return => {}
            GpuStmt::LocalSet { val, .. } | GpuStmt::ArgRegStore { val, .. } => {
                changed |= fold_expr(val);
            }
            GpuStmt::CallStackStore { index, val } => {
                changed |= fold_expr(index);
                changed |= fold_expr(val);
            }
            GpuStmt::GlobalStore { addr, val, .. }
            | GpuStmt::GlobalVolatileStore { addr, val, .. } => {
                changed |= fold_expr(addr);
                changed |= fold_expr(val);
            }
            GpuStmt::SharedStore {
                byte_offset, val, ..
            }
            | GpuStmt::SharedVolatileStore {
                byte_offset, val, ..
            } => {
                changed |= fold_expr(byte_offset);
                changed |= fold_expr(val);
            }
            GpuStmt::GlobalVolatileLoad { addr, .. } => {
                changed |= fold_expr(addr);
            }
            GpuStmt::SharedVolatileLoad { byte_offset, .. } => {
                changed |= fold_expr(byte_offset);
            }
            GpuStmt::GlobalAtomic {
                addr,
                val,
                replacement,
                ..
            } => {
                changed |= fold_expr(addr);
                if let Some(v) = val {
                    changed |= fold_expr(v);
                }
                if let Some(r) = replacement {
                    changed |= fold_expr(r);
                }
            }
            GpuStmt::SharedAtomic {
                byte_offset,
                val,
                replacement,
                ..
            } => {
                changed |= fold_expr(byte_offset);
                if let Some(v) = val {
                    changed |= fold_expr(v);
                }
                if let Some(r) = replacement {
                    changed |= fold_expr(r);
                }
            }
            GpuStmt::Barrier { .. } => {}
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                changed |= fold_expr(cond);
                changed |= fold_and_simplify_stmts(then_body);
                changed |= fold_and_simplify_stmts(else_body);
            }
            GpuStmt::Switch {
                scrutinee,
                cases,
                default,
            } => {
                changed |= fold_expr(scrutinee);
                for (_, b) in cases {
                    changed |= fold_and_simplify_stmts(b);
                }
                changed |= fold_and_simplify_stmts(default);
            }
            GpuStmt::Loop { body, .. } => {
                changed |= fold_and_simplify_stmts(body);
            }
        }
    }
    changed
}

fn subst_expr(e: &mut GpuExpr, env: &[Option<GpuExpr>]) -> bool {
    match e {
        GpuExpr::LocalGet(i) => {
            if let Some(Some(rep)) = env.get(*i as usize) {
                *e = rep.clone();
                return true;
            }
            false
        }
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_)
        | GpuExpr::ArgRegLoad(_) => false,
        GpuExpr::CallStackLoad { index } => subst_expr(index, env),
        GpuExpr::GlobalLoad { addr, .. } => subst_expr(addr, env),
        GpuExpr::SharedLoad { byte_offset, .. } => subst_expr(byte_offset, env),
        GpuExpr::Binary { lhs, rhs, .. } => subst_expr(lhs, env) || subst_expr(rhs, env),
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => subst_expr(val, env),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => subst_expr(cond, env) || subst_expr(then_val, env) || subst_expr(else_val, env),
    }
}

fn invalidate_local(env: &mut [Option<GpuExpr>], target: u32) {
    if let Some(slot) = env.get_mut(target as usize) {
        *slot = None;
    }
    for slot in env.iter_mut() {
        if let Some(expr) = slot {
            if expr_reads_local(expr, target) {
                *slot = None;
            }
        }
    }
}

fn propagate_copies_stmts(stmts: &mut [GpuStmt], num_locals: usize) -> bool {
    let mut env: Vec<Option<GpuExpr>> = vec![None; num_locals];
    propagate_with_env(stmts, &mut env)
}

fn propagate_with_env(stmts: &mut [GpuStmt], env: &mut [Option<GpuExpr>]) -> bool {
    let mut changed = false;
    let n = env.len();
    for s in stmts {
        match s {
            GpuStmt::Nop | GpuStmt::Break | GpuStmt::Continue | GpuStmt::Return => {}
            GpuStmt::LocalSet { idx, val } => {
                changed |= subst_expr(val, env);
                // Do not bind x -> LocalGet(x) self-cycle.
                let self_ref = matches!(val, GpuExpr::LocalGet(j) if j == idx);
                if self_ref {
                    *s = GpuStmt::Nop;
                    changed = true;
                    continue;
                }
                invalidate_local(env, *idx);
                if is_trivial_copy(val) && !expr_reads_local(val, *idx) {
                    if let Some(slot) = env.get_mut(*idx as usize) {
                        *slot = Some(val.clone());
                    }
                }
            }
            GpuStmt::ArgRegStore { val, .. } => {
                changed |= subst_expr(val, env);
            }
            GpuStmt::CallStackStore { index, val } => {
                changed |= subst_expr(index, env);
                changed |= subst_expr(val, env);
            }
            GpuStmt::GlobalStore { addr, val, .. }
            | GpuStmt::GlobalVolatileStore { addr, val, .. } => {
                changed |= subst_expr(addr, env);
                changed |= subst_expr(val, env);
            }
            GpuStmt::SharedStore {
                byte_offset, val, ..
            }
            | GpuStmt::SharedVolatileStore {
                byte_offset, val, ..
            } => {
                changed |= subst_expr(byte_offset, env);
                changed |= subst_expr(val, env);
            }
            GpuStmt::GlobalVolatileLoad { addr, dest, .. } => {
                changed |= subst_expr(addr, env);
                invalidate_local(env, *dest);
            }
            GpuStmt::SharedVolatileLoad {
                byte_offset, dest, ..
            } => {
                changed |= subst_expr(byte_offset, env);
                invalidate_local(env, *dest);
            }
            GpuStmt::GlobalAtomic {
                addr,
                val,
                replacement,
                dest,
                ..
            } => {
                changed |= subst_expr(addr, env);
                if let Some(v) = val {
                    changed |= subst_expr(v, env);
                }
                if let Some(r) = replacement {
                    changed |= subst_expr(r, env);
                }
                if let Some(d) = dest {
                    invalidate_local(env, *d);
                }
            }
            GpuStmt::SharedAtomic {
                byte_offset,
                val,
                replacement,
                dest,
                ..
            } => {
                changed |= subst_expr(byte_offset, env);
                if let Some(v) = val {
                    changed |= subst_expr(v, env);
                }
                if let Some(r) = replacement {
                    changed |= subst_expr(r, env);
                }
                if let Some(d) = dest {
                    invalidate_local(env, *d);
                }
            }
            GpuStmt::Barrier { .. } => {}
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                changed |= subst_expr(cond, env);
                let mut then_env = env.to_vec();
                let mut else_env = env.to_vec();
                changed |= propagate_with_env(then_body, &mut then_env);
                changed |= propagate_with_env(else_body, &mut else_env);
                // Keep only bindings identical on both paths.
                for i in 0..n {
                    if then_env[i] != else_env[i] {
                        env[i] = None;
                    } else {
                        env[i] = then_env[i].clone();
                    }
                }
            }
            GpuStmt::Switch {
                scrutinee,
                cases,
                default,
            } => {
                changed |= subst_expr(scrutinee, env);
                let mut written = vec![false; n];
                for (_, b) in cases.iter() {
                    collect_written_locals(b, &mut written);
                }
                collect_written_locals(default, &mut written);
                for (_, b) in cases.iter_mut() {
                    let mut c_env = env.to_vec();
                    changed |= propagate_with_env(b, &mut c_env);
                }
                let mut d_env = env.to_vec();
                changed |= propagate_with_env(default, &mut d_env);
                for (i, w) in written.iter().enumerate() {
                    if *w {
                        invalidate_local(env, i as u32);
                    }
                }
            }
            GpuStmt::Loop { body, .. } => {
                let mut written = vec![false; n];
                collect_written_locals(body, &mut written);
                for (i, w) in written.iter().enumerate() {
                    if *w {
                        invalidate_local(env, i as u32);
                    }
                }
                let mut l_env = env.to_vec();
                changed |= propagate_with_env(body, &mut l_env);
            }
        }
    }
    changed
}

fn subst_once_in_expr(e: &mut GpuExpr, target: u32, rep: &GpuExpr) -> bool {
    match e {
        GpuExpr::LocalGet(i) if *i == target => {
            *e = rep.clone();
            true
        }
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::LocalGet(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_)
        | GpuExpr::ArgRegLoad(_) => false,
        GpuExpr::CallStackLoad { index } => subst_once_in_expr(index, target, rep),
        GpuExpr::GlobalLoad { addr, .. } => subst_once_in_expr(addr, target, rep),
        GpuExpr::SharedLoad { byte_offset, .. } => subst_once_in_expr(byte_offset, target, rep),
        GpuExpr::Binary { lhs, rhs, .. } => {
            subst_once_in_expr(lhs, target, rep) || subst_once_in_expr(rhs, target, rep)
        }
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => subst_once_in_expr(val, target, rep),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            subst_once_in_expr(cond, target, rep)
                || subst_once_in_expr(then_val, target, rep)
                || subst_once_in_expr(else_val, target, rep)
        }
    }
}

fn inline_single_use_stmts(stmts: &mut [GpuStmt], num_locals: usize) -> bool {
    let mut global_reads = vec![0u32; num_locals];
    count_local_reads_stmts(stmts, &mut global_reads);
    inline_single_use_rec(stmts, &global_reads)
}

fn inline_single_use_rec(stmts: &mut [GpuStmt], global_reads: &[u32]) -> bool {
    let mut changed = false;
    for i in 0..stmts.len() {
        // Recurse into nested bodies first.
        match &mut stmts[i] {
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= inline_single_use_rec(then_body, global_reads);
                changed |= inline_single_use_rec(else_body, global_reads);
            }
            GpuStmt::Switch { cases, default, .. } => {
                for (_, b) in cases {
                    changed |= inline_single_use_rec(b, global_reads);
                }
                changed |= inline_single_use_rec(default, global_reads);
            }
            GpuStmt::Loop { body, .. } => {
                changed |= inline_single_use_rec(body, global_reads);
            }
            _ => {}
        }

        if i + 1 >= stmts.len() {
            continue;
        }

        let candidate = match &stmts[i] {
            GpuStmt::LocalSet { idx, val } => {
                let reads = global_reads.get(*idx as usize).copied().unwrap_or(0);
                if reads == 1
                    && !expr_reads_local(val, *idx)
                    && (is_pure_no_mem(val) || expr_cost(val) <= 8)
                {
                    Some((*idx, val.clone()))
                } else {
                    None
                }
            }
            _ => None,
        };

        let Some((idx, val)) = candidate else {
            continue;
        };

        let reads_mem = expr_reads_mem(&val);
        // Only inline into the immediately following straight-line statement if it reads `idx` once
        // and is safe w.r.t. memory ordering.
        if reads_mem
            && !matches!(
                stmts[i + 1],
                GpuStmt::LocalSet { .. }
                    | GpuStmt::GlobalStore { .. }
                    | GpuStmt::SharedStore { .. }
            )
        {
            continue;
        }
        let next_reads_idx = match &stmts[i + 1] {
            GpuStmt::LocalSet { val: nv, .. } => {
                let mut c = vec![0u32; global_reads.len()];
                count_local_reads_expr(nv, &mut c);
                c.get(idx as usize).copied().unwrap_or(0)
            }
            GpuStmt::GlobalStore { addr, val: nv, .. } => {
                let mut c = vec![0u32; global_reads.len()];
                count_local_reads_expr(addr, &mut c);
                count_local_reads_expr(nv, &mut c);
                c.get(idx as usize).copied().unwrap_or(0)
            }
            GpuStmt::SharedStore {
                byte_offset,
                val: nv,
                ..
            } => {
                let mut c = vec![0u32; global_reads.len()];
                count_local_reads_expr(byte_offset, &mut c);
                count_local_reads_expr(nv, &mut c);
                c.get(idx as usize).copied().unwrap_or(0)
            }
            GpuStmt::If { cond, .. } => {
                let mut c = vec![0u32; global_reads.len()];
                count_local_reads_expr(cond, &mut c);
                c.get(idx as usize).copied().unwrap_or(0)
            }
            _ => 0,
        };

        if next_reads_idx != 1 {
            continue;
        }

        let inlined = match &mut stmts[i + 1] {
            GpuStmt::LocalSet { val: nv, .. } => subst_once_in_expr(nv, idx, &val),
            GpuStmt::GlobalStore { addr, val: nv, .. } => {
                subst_once_in_expr(addr, idx, &val) || subst_once_in_expr(nv, idx, &val)
            }
            GpuStmt::SharedStore {
                byte_offset,
                val: nv,
                ..
            } => subst_once_in_expr(byte_offset, idx, &val) || subst_once_in_expr(nv, idx, &val),
            GpuStmt::If { cond, .. } => subst_once_in_expr(cond, idx, &val),
            _ => false,
        };

        if inlined {
            stmts[i] = GpuStmt::Nop;
            changed = true;
        }
    }
    changed
}

fn eliminate_dead_locals(stmts: &mut [GpuStmt], num_locals: usize) -> bool {
    let mut reads = vec![0u32; num_locals];
    count_local_reads_stmts(stmts, &mut reads);
    eliminate_dead_rec(stmts, &reads)
}

fn eliminate_dead_rec(stmts: &mut [GpuStmt], reads: &[u32]) -> bool {
    let mut changed = false;
    for s in stmts {
        match s {
            GpuStmt::LocalSet { idx, val } => {
                if reads.get(*idx as usize).copied().unwrap_or(0) == 0 && is_side_effect_free(val) {
                    *s = GpuStmt::Nop;
                    changed = true;
                }
            }
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= eliminate_dead_rec(then_body, reads);
                changed |= eliminate_dead_rec(else_body, reads);
            }
            GpuStmt::Switch { cases, default, .. } => {
                for (_, b) in cases {
                    changed |= eliminate_dead_rec(b, reads);
                }
                changed |= eliminate_dead_rec(default, reads);
            }
            GpuStmt::Loop { body, .. } => {
                changed |= eliminate_dead_rec(body, reads);
            }
            _ => {}
        }
    }
    changed
}

fn strip_nops(stmts: &mut Vec<GpuStmt>) -> bool {
    let before = stmts.len();
    stmts.retain(|s| !matches!(s, GpuStmt::Nop));
    let mut changed = stmts.len() != before;
    for s in stmts.iter_mut() {
        match s {
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= strip_nops(then_body);
                changed |= strip_nops(else_body);
            }
            GpuStmt::Switch { cases, default, .. } => {
                for (_, b) in cases {
                    changed |= strip_nops(b);
                }
                changed |= strip_nops(default);
            }
            GpuStmt::Loop { body, .. } => {
                changed |= strip_nops(body);
            }
            _ => {}
        }
    }
    changed
}

fn mark_used_expr(e: &GpuExpr, used: &mut [bool]) {
    match e {
        GpuExpr::LocalGet(i) => {
            if let Some(u) = used.get_mut(*i as usize) {
                *u = true;
            }
        }
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_)
        | GpuExpr::ArgRegLoad(_) => {}
        GpuExpr::CallStackLoad { index } => mark_used_expr(index, used),
        GpuExpr::GlobalLoad { addr, .. } => mark_used_expr(addr, used),
        GpuExpr::SharedLoad { byte_offset, .. } => mark_used_expr(byte_offset, used),
        GpuExpr::Binary { lhs, rhs, .. } => {
            mark_used_expr(lhs, used);
            mark_used_expr(rhs, used);
        }
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => mark_used_expr(val, used),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            mark_used_expr(cond, used);
            mark_used_expr(then_val, used);
            mark_used_expr(else_val, used);
        }
    }
}

fn mark_used_stmts(stmts: &[GpuStmt], used: &mut [bool]) {
    for s in stmts {
        match s {
            GpuStmt::LocalSet { idx, val } => {
                if let Some(u) = used.get_mut(*idx as usize) {
                    *u = true;
                }
                mark_used_expr(val, used);
            }
            GpuStmt::ArgRegStore { val, .. } => mark_used_expr(val, used),
            GpuStmt::CallStackStore { index, val } => {
                mark_used_expr(index, used);
                mark_used_expr(val, used);
            }
            GpuStmt::GlobalStore { addr, val, .. }
            | GpuStmt::GlobalVolatileStore { addr, val, .. } => {
                mark_used_expr(addr, used);
                mark_used_expr(val, used);
            }
            GpuStmt::SharedStore {
                byte_offset, val, ..
            }
            | GpuStmt::SharedVolatileStore {
                byte_offset, val, ..
            } => {
                mark_used_expr(byte_offset, used);
                mark_used_expr(val, used);
            }
            GpuStmt::GlobalVolatileLoad { addr, dest, .. } => {
                mark_used_expr(addr, used);
                if let Some(u) = used.get_mut(*dest as usize) {
                    *u = true;
                }
            }
            GpuStmt::SharedVolatileLoad {
                byte_offset, dest, ..
            } => {
                mark_used_expr(byte_offset, used);
                if let Some(u) = used.get_mut(*dest as usize) {
                    *u = true;
                }
            }
            GpuStmt::GlobalAtomic {
                addr,
                val,
                replacement,
                dest,
                ..
            } => {
                mark_used_expr(addr, used);
                if let Some(v) = val {
                    mark_used_expr(v, used);
                }
                if let Some(r) = replacement {
                    mark_used_expr(r, used);
                }
                if let Some(d) = dest {
                    if let Some(u) = used.get_mut(*d as usize) {
                        *u = true;
                    }
                }
            }
            GpuStmt::SharedAtomic {
                byte_offset,
                val,
                replacement,
                dest,
                ..
            } => {
                mark_used_expr(byte_offset, used);
                if let Some(v) = val {
                    mark_used_expr(v, used);
                }
                if let Some(r) = replacement {
                    mark_used_expr(r, used);
                }
                if let Some(d) = dest {
                    if let Some(u) = used.get_mut(*d as usize) {
                        *u = true;
                    }
                }
            }
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                mark_used_expr(cond, used);
                mark_used_stmts(then_body, used);
                mark_used_stmts(else_body, used);
            }
            GpuStmt::Switch {
                scrutinee,
                cases,
                default,
            } => {
                mark_used_expr(scrutinee, used);
                for (_, b) in cases {
                    mark_used_stmts(b, used);
                }
                mark_used_stmts(default, used);
            }
            GpuStmt::Loop { body, .. } => mark_used_stmts(body, used),
            _ => {}
        }
    }
}

fn remap_expr(e: &mut GpuExpr, map: &[u32]) {
    match e {
        GpuExpr::LocalGet(i) => {
            *i = map[*i as usize];
        }
        GpuExpr::Const { .. }
        | GpuExpr::BoolConst(_)
        | GpuExpr::ParamGet(_)
        | GpuExpr::Builtin(_)
        | GpuExpr::ArgRegLoad(_) => {}
        GpuExpr::CallStackLoad { index } => remap_expr(index, map),
        GpuExpr::GlobalLoad { addr, .. } => remap_expr(addr, map),
        GpuExpr::SharedLoad { byte_offset, .. } => remap_expr(byte_offset, map),
        GpuExpr::Binary { lhs, rhs, .. } => {
            remap_expr(lhs, map);
            remap_expr(rhs, map);
        }
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => remap_expr(val, map),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            remap_expr(cond, map);
            remap_expr(then_val, map);
            remap_expr(else_val, map);
        }
    }
}

fn remap_stmts(stmts: &mut [GpuStmt], map: &[u32]) {
    for s in stmts {
        match s {
            GpuStmt::LocalSet { idx, val } => {
                *idx = map[*idx as usize];
                remap_expr(val, map);
            }
            GpuStmt::ArgRegStore { val, .. } => remap_expr(val, map),
            GpuStmt::CallStackStore { index, val } => {
                remap_expr(index, map);
                remap_expr(val, map);
            }
            GpuStmt::GlobalStore { addr, val, .. }
            | GpuStmt::GlobalVolatileStore { addr, val, .. } => {
                remap_expr(addr, map);
                remap_expr(val, map);
            }
            GpuStmt::SharedStore {
                byte_offset, val, ..
            }
            | GpuStmt::SharedVolatileStore {
                byte_offset, val, ..
            } => {
                remap_expr(byte_offset, map);
                remap_expr(val, map);
            }
            GpuStmt::GlobalVolatileLoad { addr, dest, .. } => {
                remap_expr(addr, map);
                *dest = map[*dest as usize];
            }
            GpuStmt::SharedVolatileLoad {
                byte_offset, dest, ..
            } => {
                remap_expr(byte_offset, map);
                *dest = map[*dest as usize];
            }
            GpuStmt::GlobalAtomic {
                addr,
                val,
                replacement,
                dest,
                ..
            } => {
                remap_expr(addr, map);
                if let Some(v) = val {
                    remap_expr(v, map);
                }
                if let Some(r) = replacement {
                    remap_expr(r, map);
                }
                if let Some(d) = dest {
                    *d = map[*d as usize];
                }
            }
            GpuStmt::SharedAtomic {
                byte_offset,
                val,
                replacement,
                dest,
                ..
            } => {
                remap_expr(byte_offset, map);
                if let Some(v) = val {
                    remap_expr(v, map);
                }
                if let Some(r) = replacement {
                    remap_expr(r, map);
                }
                if let Some(d) = dest {
                    *d = map[*d as usize];
                }
            }
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                remap_expr(cond, map);
                remap_stmts(then_body, map);
                remap_stmts(else_body, map);
            }
            GpuStmt::Switch {
                scrutinee,
                cases,
                default,
            } => {
                remap_expr(scrutinee, map);
                for (_, b) in cases {
                    remap_stmts(b, map);
                }
                remap_stmts(default, map);
            }
            GpuStmt::Loop { body, .. } => remap_stmts(body, map),
            _ => {}
        }
    }
}

fn compact_locals(k: &mut GpuKernelFn) {
    let mut used = vec![false; k.locals.len()];
    mark_used_stmts(&k.body, &mut used);
    let mut map = vec![0u32; k.locals.len()];
    let mut new_locals = Vec::new();
    for (i, &is_used) in used.iter().enumerate() {
        if is_used {
            map[i] = new_locals.len() as u32;
            new_locals.push(k.locals[i]);
        }
    }
    if new_locals.len() != k.locals.len() {
        remap_stmts(&mut k.body, &map);
        k.locals = new_locals;
    }
}

fn simplify_empty_ifs(stmts: &mut [GpuStmt]) -> bool {
    let mut changed = false;
    for s in stmts {
        match s {
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                changed |= simplify_empty_ifs(then_body);
                changed |= simplify_empty_ifs(else_body);
                if then_body.is_empty() && else_body.is_empty() && is_side_effect_free(cond) {
                    *s = GpuStmt::Nop;
                    changed = true;
                }
            }
            GpuStmt::Switch { cases, default, .. } => {
                for (_, b) in cases {
                    changed |= simplify_empty_ifs(b);
                }
                changed |= simplify_empty_ifs(default);
            }
            GpuStmt::Loop { body, .. } => {
                changed |= simplify_empty_ifs(body);
            }
            _ => {}
        }
    }
    changed
}

/// If an I64 local is only read via Bitcast(I64->U64) and only written via Bitcast(U64->I64) or Const,
/// flip its type to U64 (and similarly I32 -> U32) so downstream GPU compilers see clean induction vars.
fn normalize_local_signedness(k: &mut GpuKernelFn) -> bool {
    let n = k.locals.len();
    // Track candidate target type for each local: None = ineligible, Some(target_ty) = eligible.
    let mut target: Vec<Option<GpuScalarType>> = k
        .locals
        .iter()
        .map(|&ty| match ty {
            GpuScalarType::I64 => Some(GpuScalarType::U64),
            GpuScalarType::I32 => Some(GpuScalarType::U32),
            _ => None,
        })
        .collect();
    let mut saw_cast = vec![false; n];

    fn check_expr(
        e: &GpuExpr,
        locals: &[GpuScalarType],
        target: &mut [Option<GpuScalarType>],
        saw_cast: &mut [bool],
    ) {
        match e {
            GpuExpr::Bitcast { from, to, val } => {
                if let GpuExpr::LocalGet(i) = val.as_ref() {
                    let idx = *i as usize;
                    if idx < target.len() && target[idx] == Some(*to) && locals[idx] == *from {
                        saw_cast[idx] = true;
                        return;
                    }
                }
                check_expr(val, locals, target, saw_cast);
            }
            GpuExpr::LocalGet(i) => {
                let idx = *i as usize;
                if idx < target.len() {
                    // Read directly without bitcast -> ineligible.
                    target[idx] = None;
                }
            }
            GpuExpr::CallStackLoad { index } => check_expr(index, locals, target, saw_cast),
            GpuExpr::GlobalLoad { addr, .. } => check_expr(addr, locals, target, saw_cast),
            GpuExpr::SharedLoad { byte_offset, .. } => {
                check_expr(byte_offset, locals, target, saw_cast)
            }
            GpuExpr::Binary { lhs, rhs, .. } => {
                check_expr(lhs, locals, target, saw_cast);
                check_expr(rhs, locals, target, saw_cast);
            }
            GpuExpr::Unary { val, .. } | GpuExpr::Convert { val, .. } => {
                check_expr(val, locals, target, saw_cast);
            }
            GpuExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                check_expr(cond, locals, target, saw_cast);
                check_expr(then_val, locals, target, saw_cast);
                check_expr(else_val, locals, target, saw_cast);
            }
            _ => {}
        }
    }

    fn check_stmts(
        stmts: &[GpuStmt],
        locals: &[GpuScalarType],
        target: &mut [Option<GpuScalarType>],
        saw_cast: &mut [bool],
    ) {
        for s in stmts {
            match s {
                GpuStmt::LocalSet { idx, val } => {
                    let i = *idx as usize;
                    if i < target.len() {
                        if let Some(want) = target[i] {
                            let ok = match val {
                                GpuExpr::Bitcast {
                                    from,
                                    to,
                                    val: inner,
                                } if *from == want && *to == locals[i] => {
                                    saw_cast[i] = true;
                                    check_expr(inner, locals, target, saw_cast);
                                    true
                                }
                                GpuExpr::Const { .. } => true,
                                _ => false,
                            };
                            if !ok {
                                target[i] = None;
                                check_expr(val, locals, target, saw_cast);
                            }
                            continue;
                        }
                    }
                    check_expr(val, locals, target, saw_cast);
                }
                GpuStmt::ArgRegStore { val, .. } => check_expr(val, locals, target, saw_cast),
                GpuStmt::CallStackStore { index, val } => {
                    check_expr(index, locals, target, saw_cast);
                    check_expr(val, locals, target, saw_cast);
                }
                GpuStmt::GlobalStore { addr, val, .. } => {
                    check_expr(addr, locals, target, saw_cast);
                    check_expr(val, locals, target, saw_cast);
                }
                GpuStmt::SharedStore {
                    byte_offset, val, ..
                } => {
                    check_expr(byte_offset, locals, target, saw_cast);
                    check_expr(val, locals, target, saw_cast);
                }
                GpuStmt::GlobalVolatileStore { addr, val, .. } => {
                    check_expr(addr, locals, target, saw_cast);
                    check_expr(val, locals, target, saw_cast);
                }
                GpuStmt::SharedVolatileStore {
                    byte_offset, val, ..
                } => {
                    check_expr(byte_offset, locals, target, saw_cast);
                    check_expr(val, locals, target, saw_cast);
                }
                GpuStmt::GlobalVolatileLoad { addr, dest, .. } => {
                    check_expr(addr, locals, target, saw_cast);
                    if let Some(t) = target.get_mut(*dest as usize) {
                        *t = None;
                    }
                }
                GpuStmt::SharedVolatileLoad {
                    byte_offset, dest, ..
                } => {
                    check_expr(byte_offset, locals, target, saw_cast);
                    if let Some(t) = target.get_mut(*dest as usize) {
                        *t = None;
                    }
                }
                GpuStmt::GlobalAtomic {
                    addr,
                    val,
                    replacement,
                    dest,
                    ..
                } => {
                    check_expr(addr, locals, target, saw_cast);
                    if let Some(v) = val {
                        check_expr(v, locals, target, saw_cast);
                    }
                    if let Some(r) = replacement {
                        check_expr(r, locals, target, saw_cast);
                    }
                    if let Some(d) = dest {
                        if let Some(t) = target.get_mut(*d as usize) {
                            *t = None;
                        }
                    }
                }
                GpuStmt::SharedAtomic {
                    byte_offset,
                    val,
                    replacement,
                    dest,
                    ..
                } => {
                    check_expr(byte_offset, locals, target, saw_cast);
                    if let Some(v) = val {
                        check_expr(v, locals, target, saw_cast);
                    }
                    if let Some(r) = replacement {
                        check_expr(r, locals, target, saw_cast);
                    }
                    if let Some(d) = dest {
                        if let Some(t) = target.get_mut(*d as usize) {
                            *t = None;
                        }
                    }
                }
                GpuStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    check_expr(cond, locals, target, saw_cast);
                    check_stmts(then_body, locals, target, saw_cast);
                    check_stmts(else_body, locals, target, saw_cast);
                }
                GpuStmt::Switch {
                    scrutinee,
                    cases,
                    default,
                } => {
                    check_expr(scrutinee, locals, target, saw_cast);
                    for (_, b) in cases {
                        check_stmts(b, locals, target, saw_cast);
                    }
                    check_stmts(default, locals, target, saw_cast);
                }
                GpuStmt::Loop { body, .. } => check_stmts(body, locals, target, saw_cast),
                _ => {}
            }
        }
    }

    check_stmts(&k.body, &k.locals, &mut target, &mut saw_cast);

    let mut flip = vec![None; n];
    let mut any = false;
    for i in 0..n {
        if saw_cast[i] {
            if let Some(want) = target[i] {
                flip[i] = Some(want);
                k.locals[i] = want;
                any = true;
            }
        }
    }
    if !any {
        return false;
    }

    fn rewrite_expr(e: &mut GpuExpr, flip: &[Option<GpuScalarType>]) {
        if let GpuExpr::Bitcast { to, val, .. } = e {
            if let GpuExpr::LocalGet(i) = val.as_ref() {
                if flip.get(*i as usize).copied().flatten() == Some(*to) {
                    *e = GpuExpr::LocalGet(*i);
                    return;
                }
            }
        }
        match e {
            GpuExpr::CallStackLoad { index } => rewrite_expr(index, flip),
            GpuExpr::GlobalLoad { addr, .. } => rewrite_expr(addr, flip),
            GpuExpr::SharedLoad { byte_offset, .. } => rewrite_expr(byte_offset, flip),
            GpuExpr::Binary { lhs, rhs, .. } => {
                rewrite_expr(lhs, flip);
                rewrite_expr(rhs, flip);
            }
            GpuExpr::Unary { val, .. }
            | GpuExpr::Convert { val, .. }
            | GpuExpr::Bitcast { val, .. } => {
                rewrite_expr(val, flip);
            }
            GpuExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                rewrite_expr(cond, flip);
                rewrite_expr(then_val, flip);
                rewrite_expr(else_val, flip);
            }
            _ => {}
        }
    }

    fn rewrite_stmts(stmts: &mut [GpuStmt], flip: &[Option<GpuScalarType>]) {
        for s in stmts {
            match s {
                GpuStmt::LocalSet { idx, val } => {
                    if let Some(want) = flip.get(*idx as usize).copied().flatten() {
                        match val {
                            GpuExpr::Bitcast {
                                from, val: inner, ..
                            } if *from == want => {
                                let mut inner_e = (**inner).clone();
                                rewrite_expr(&mut inner_e, flip);
                                *val = inner_e;
                                continue;
                            }
                            GpuExpr::Const { ty, .. } => {
                                *ty = want;
                                continue;
                            }
                            _ => {}
                        }
                    }
                    rewrite_expr(val, flip);
                }
                GpuStmt::ArgRegStore { val, .. } => rewrite_expr(val, flip),
                GpuStmt::CallStackStore { index, val } => {
                    rewrite_expr(index, flip);
                    rewrite_expr(val, flip);
                }
                GpuStmt::GlobalStore { addr, val, .. } => {
                    rewrite_expr(addr, flip);
                    rewrite_expr(val, flip);
                }
                GpuStmt::SharedStore {
                    byte_offset, val, ..
                } => {
                    rewrite_expr(byte_offset, flip);
                    rewrite_expr(val, flip);
                }
                GpuStmt::GlobalVolatileStore { addr, val, .. } => {
                    rewrite_expr(addr, flip);
                    rewrite_expr(val, flip);
                }
                GpuStmt::SharedVolatileStore {
                    byte_offset, val, ..
                } => {
                    rewrite_expr(byte_offset, flip);
                    rewrite_expr(val, flip);
                }
                GpuStmt::GlobalVolatileLoad { addr, .. } => {
                    rewrite_expr(addr, flip);
                }
                GpuStmt::SharedVolatileLoad { byte_offset, .. } => {
                    rewrite_expr(byte_offset, flip);
                }
                GpuStmt::GlobalAtomic {
                    addr,
                    val,
                    replacement,
                    ..
                } => {
                    rewrite_expr(addr, flip);
                    if let Some(v) = val {
                        rewrite_expr(v, flip);
                    }
                    if let Some(r) = replacement {
                        rewrite_expr(r, flip);
                    }
                }
                GpuStmt::SharedAtomic {
                    byte_offset,
                    val,
                    replacement,
                    ..
                } => {
                    rewrite_expr(byte_offset, flip);
                    if let Some(v) = val {
                        rewrite_expr(v, flip);
                    }
                    if let Some(r) = replacement {
                        rewrite_expr(r, flip);
                    }
                }
                GpuStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    rewrite_expr(cond, flip);
                    rewrite_stmts(then_body, flip);
                    rewrite_stmts(else_body, flip);
                }
                GpuStmt::Switch {
                    scrutinee,
                    cases,
                    default,
                } => {
                    rewrite_expr(scrutinee, flip);
                    for (_, b) in cases {
                        rewrite_stmts(b, flip);
                    }
                    rewrite_stmts(default, flip);
                }
                GpuStmt::Loop { body, .. } => rewrite_stmts(body, flip),
                _ => {}
            }
        }
    }

    rewrite_stmts(&mut k.body, &flip);
    true
}
