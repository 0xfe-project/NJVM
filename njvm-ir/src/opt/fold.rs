//! Constant folding over NJVM-IR expression trees.
//!
//! Every rule keeps the traps of the source program: no division by zero, no
//! signed overflow in division, no float-to-int conversion outside the target
//! range, and no float result a hardware unit would not produce. Anything that
//! is not exactly representable is left alone.

use alloc::boxed::Box;

use crate::collections::Vec;
use crate::expr::Expr;
use crate::op::Op;
use crate::types::{BinaryOp, ConstVal, Type, UnaryOp};

pub(crate) fn int_bits(ty: Type) -> Option<u32> {
    match ty {
        Type::I8 | Type::U8 => Some(8),
        Type::I16 | Type::U16 => Some(16),
        Type::I32 | Type::U32 => Some(32),
        Type::I64 | Type::U64 | Type::Ptr => Some(64),
        Type::F32 | Type::F64 | Type::V128 => None,
    }
}

pub(crate) fn is_signed(ty: Type) -> bool {
    matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
}

pub(super) fn read_int(val: ConstVal, ty: Type) -> Option<u64> {
    let bits = int_bits(ty)?;
    let raw = match val {
        ConstVal::I32(v) => v as u32 as u64,
        ConstVal::I64(v) => v as u64,
        _ => return None,
    };
    Some(match bits {
        64 => raw,
        32 => raw & 0xffff_ffff,
        16 => raw & 0xffff,
        _ => raw & 0xff,
    })
}

fn int_const(ty: Type, v: u64) -> Option<ConstVal> {
    let bits = int_bits(ty)?;
    let masked = match bits {
        64 => v,
        32 => v & 0xffff_ffff,
        16 => v & 0xffff,
        _ => v & 0xff,
    };
    Some(match bits {
        64 => ConstVal::I64(masked as i64),
        _ => ConstVal::I32(masked as i32),
    })
}

fn signed(v: u64, ty: Type) -> i64 {
    let bits = int_bits(ty).unwrap_or(64);
    if bits == 64 {
        v as i64
    } else {
        let shift = 64 - bits;
        ((v << shift) as i64) >> shift
    }
}

fn mask(ty: Type) -> u64 {
    let bits = int_bits(ty).unwrap_or(64);
    if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn bool_const(b: bool) -> Option<ConstVal> {
    Some(ConstVal::I32(b as i32))
}

fn f64_of(val: ConstVal) -> Option<f64> {
    match val {
        ConstVal::F32(b) => Some(f32::from_bits(b) as f64),
        ConstVal::F64(b) => Some(f64::from_bits(b)),
        _ => None,
    }
}

fn float_const(ty: Type, v: f64) -> Option<ConstVal> {
    match ty {
        Type::F32 => Some(ConstVal::F32((v as f32).to_bits())),
        Type::F64 => Some(ConstVal::F64(v.to_bits())),
        _ => None,
    }
}

fn in_int_range(truncated: f64, ty: Type) -> bool {
    let bits = int_bits(ty).unwrap_or(64);
    let modulus = 2.0 * (1u64 << (bits - 1)) as f64;
    if is_signed(ty) {
        truncated >= -modulus / 2.0 && truncated < modulus / 2.0
    } else {
        truncated >= 0.0 && truncated < modulus
    }
}

fn int_binary(op: BinaryOp, ty: Type, lhs: ConstVal, rhs: ConstVal) -> Option<ConstVal> {
    use BinaryOp::*;
    let bits = int_bits(ty)?;
    let l = read_int(lhs, ty)?;
    let r = read_int(rhs, ty)?;
    let (ls, rs) = (signed(l, ty), signed(r, ty));
    Some(match op {
        Add => int_const(ty, l.wrapping_add(r))?,
        Sub => int_const(ty, l.wrapping_sub(r))?,
        Mul => int_const(ty, l.wrapping_mul(r))?,
        Div => {
            if r == 0 {
                return None;
            }
            if is_signed(ty) {
                let min = i64::MIN >> (64 - bits);
                if ls == min && rs == -1 {
                    return None;
                }
                int_const(ty, (ls / rs) as u64)?
            } else {
                int_const(ty, l / r)?
            }
        }
        Rem => {
            if r == 0 {
                return None;
            }
            if is_signed(ty) {
                let min = i64::MIN >> (64 - bits);
                if ls == min && rs == -1 {
                    return int_const(ty, 0);
                }
                int_const(ty, (ls % rs) as u64)?
            } else {
                int_const(ty, l % r)?
            }
        }
        And => int_const(ty, l & r)?,
        Or => int_const(ty, l | r)?,
        Xor => int_const(ty, l ^ r)?,
        Shl => int_const(ty, l << (r & (bits as u64 - 1)))?,
        Shr => {
            let n = r & (bits as u64 - 1);
            if is_signed(ty) {
                int_const(ty, (ls >> n) as u64)?
            } else {
                int_const(ty, l >> n)?
            }
        }
        Rotl => {
            let n = (r % bits as u64) as u32;
            let m = mask(ty);
            let v = l & m;
            let out = if n == 0 {
                v
            } else {
                ((v << n) | (v >> (bits - n))) & m
            };
            int_const(ty, out)?
        }
        Rotr => {
            let n = (r % bits as u64) as u32;
            let m = mask(ty);
            let v = l & m;
            let out = if n == 0 {
                v
            } else {
                ((v >> n) | (v << (bits - n))) & m
            };
            int_const(ty, out)?
        }
        Lt => bool_const(if is_signed(ty) { ls < rs } else { l < r })?,
        Le => bool_const(if is_signed(ty) { ls <= rs } else { l <= r })?,
        Gt => bool_const(if is_signed(ty) { ls > rs } else { l > r })?,
        Ge => bool_const(if is_signed(ty) { ls >= rs } else { l >= r })?,
        Eq => bool_const(l == r)?,
        Ne => bool_const(l != r)?,
        Min => int_const(
            ty,
            if is_signed(ty) {
                ls.min(rs) as u64
            } else {
                l.min(r)
            },
        )?,
        Max => int_const(
            ty,
            if is_signed(ty) {
                ls.max(rs) as u64
            } else {
                l.max(r)
            },
        )?,
        Copysign => {
            let sign = 1u64 << (bits - 1);
            int_const(ty, (l & !sign) | (r & sign))?
        }
    })
}

fn float_binary(op: BinaryOp, ty: Type, lhs: ConstVal, rhs: ConstVal) -> Option<ConstVal> {
    use BinaryOp::*;
    let l = f64_of(lhs)?;
    let r = f64_of(rhs)?;
    let v = match op {
        Add => l + r,
        Sub => l - r,
        Mul => l * r,
        Div => l / r,
        Min => {
            if l.is_nan() || r.is_nan() {
                return float_const(ty, f64::NAN);
            }
            if l == r && l.is_sign_negative() {
                l
            } else if l < r {
                l
            } else {
                r
            }
        }
        Max => {
            if l.is_nan() || r.is_nan() {
                return float_const(ty, f64::NAN);
            }
            if l == r && !l.is_sign_negative() {
                l
            } else if l > r {
                l
            } else {
                r
            }
        }
        Copysign => {
            let magnitude = if l.is_sign_negative() { -l } else { l };
            if r.is_sign_negative() {
                -magnitude
            } else {
                magnitude
            }
        }
        Lt => return bool_const(l < r),
        Le => return bool_const(l <= r),
        Gt => return bool_const(l > r),
        Ge => return bool_const(l >= r),
        Eq => return bool_const(l == r),
        Ne => return bool_const(l != r),
        _ => return None,
    };
    float_const(ty, v)
}

/// Result of a constant binary operation, or None when it must stay as is.
pub(crate) fn eval_binary(
    op: BinaryOp,
    ty: Type,
    lhs: ConstVal,
    rhs: ConstVal,
) -> Option<ConstVal> {
    if int_bits(ty).is_some() {
        int_binary(op, ty, lhs, rhs)
    } else {
        float_binary(op, ty, lhs, rhs)
    }
}

pub(crate) fn eval_unary(op: UnaryOp, ty: Type, val: ConstVal) -> Option<ConstVal> {
    use UnaryOp::*;
    if let Some(bits) = int_bits(ty) {
        let v = read_int(val, ty)?;
        let m = mask(ty);
        return match op {
            Neg => int_const(ty, (0u64.wrapping_sub(v)) & m),
            Not => int_const(ty, (!v) & m),
            Popcnt => int_const(ty, v.count_ones() as u64),
            Clz => int_const(ty, (v.leading_zeros() - (64 - bits)) as u64),
            Ctz => int_const(
                ty,
                if v == 0 {
                    bits as u64
                } else {
                    v.trailing_zeros() as u64
                },
            ),
            _ => None,
        };
    }
    let f = f64_of(val)?;
    let v = match op {
        Neg => -f,
        Abs => {
            if f.is_sign_negative() {
                -f
            } else {
                f
            }
        }
        _ => return None,
    };
    float_const(ty, v)
}

pub(crate) fn eval_convert(from: Type, to: Type, val: ConstVal) -> Option<ConstVal> {
    if from == to {
        return None;
    }
    let from_int = int_bits(from);
    let to_int = int_bits(to);
    if from_int.is_some() && to_int.is_some() {
        let v = read_int(val, from)?;
        let widened = if is_signed(from) {
            signed(v, from) as u64
        } else {
            v
        };
        return int_const(to, widened);
    }
    if from_int.is_some() {
        let v = read_int(val, from)?;
        return Some(match (to, is_signed(from)) {
            (Type::F32, true) => ConstVal::F32((signed(v, from) as f32).to_bits()),
            (Type::F32, false) => ConstVal::F32((v as f32).to_bits()),
            (Type::F64, true) => ConstVal::F64((signed(v, from) as f64).to_bits()),
            (Type::F64, false) => ConstVal::F64((v as f64).to_bits()),
            _ => return None,
        });
    }
    if to_int.is_some() {
        let f = f64_of(val)?;
        if !f.is_finite() {
            return None;
        }
        let t = f.trunc();
        if !in_int_range(t, to) {
            return None;
        }
        let bits = if is_signed(to) {
            t as i64 as u64
        } else {
            t as u64
        };
        return int_const(to, bits);
    }
    float_const(to, f64_of(val)?)
}

pub(super) fn as_const(e: &Expr) -> Option<(Type, ConstVal)> {
    match e {
        Expr::Const { ty, val } => Some((*ty, *val)),
        _ => None,
    }
}

fn take(e: &mut Expr) -> Expr {
    core::mem::replace(e, Expr::MemorySize)
}

fn inverted_comparison(op: BinaryOp, ty: Type) -> Option<BinaryOp> {
    let ordered = int_bits(ty).is_some();
    Some(match op {
        BinaryOp::Eq => BinaryOp::Ne,
        BinaryOp::Ne => BinaryOp::Eq,
        BinaryOp::Lt if ordered => BinaryOp::Ge,
        BinaryOp::Ge if ordered => BinaryOp::Lt,
        BinaryOp::Gt if ordered => BinaryOp::Le,
        BinaryOp::Le if ordered => BinaryOp::Gt,
        _ => return None,
    })
}

fn is_comparison(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge | BinaryOp::Eq | BinaryOp::Ne
    )
}

fn simplify_binary(op: BinaryOp, lhs: &mut Expr, rhs: &mut Expr, ty: Type) -> Option<Expr> {
    let bits = int_bits(ty).filter(|bits| *bits >= 32)?;
    let (_, by) = as_const(rhs)?;
    let by = read_int(by, ty)?;
    if by == 0 {
        if let Expr::Binary {
            op: inner,
            ty: compared,
            ..
        } = lhs
        {
            if is_comparison(*inner) && bits == 32 {
                match op {
                    BinaryOp::Ne => return Some(take(lhs)),
                    BinaryOp::Eq => {
                        *inner = inverted_comparison(*inner, *compared)?;
                        return Some(take(lhs));
                    }
                    _ => {}
                }
            }
        }
        if matches!(
            op,
            BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Or
                | BinaryOp::Xor
                | BinaryOp::Shl
                | BinaryOp::Shr
        ) {
            return Some(take(lhs));
        }
    }
    if let (
        BinaryOp::And,
        Expr::Binary {
            op: BinaryOp::And,
            lhs: base,
            rhs: inner,
            ty: inner_ty,
        },
    ) = (op, &mut *lhs)
    {
        if let (true, Some((_, inner))) = (*inner_ty == ty, as_const(inner)) {
            let val = int_const(ty, by & read_int(inner, ty)?)?;
            return Some(Expr::binary(op, take(base), Expr::Const { ty, val }, ty));
        }
    }
    let by = match op {
        BinaryOp::Add => by,
        BinaryOp::Sub => by.wrapping_neg(),
        _ => return None,
    };
    let (base, total) = match lhs {
        Expr::Binary {
            op: BinaryOp::Add,
            lhs: base,
            rhs: inner,
            ty: inner_ty,
        } if *inner_ty == ty && as_const(inner).is_some() => {
            let (_, inner) = as_const(inner)?;
            (take(base), by.wrapping_add(read_int(inner, ty)?))
        }
        _ if op == BinaryOp::Sub => (take(lhs), by),
        _ => return None,
    };
    Some(Expr::binary(
        BinaryOp::Add,
        base,
        Expr::Const {
            ty,
            val: int_const(ty, total)?,
        },
        ty,
    ))
}

fn skip_same_width_convert(from: Type, to: Type, val: &mut Expr) -> Option<Expr> {
    let Expr::Convert {
        from: source,
        to: middle,
        val: inner,
    } = val
    else {
        return None;
    };
    let bits = int_bits(from).filter(|bits| *bits >= 32)?;
    let same_width =
        *middle == from && int_bits(*source) == Some(bits) && int_bits(to) == Some(bits);
    if !same_width {
        return None;
    }
    Some(if *source == to {
        take(inner)
    } else {
        Expr::Convert {
            from: *source,
            to,
            val: Box::new(take(inner)),
        }
    })
}

/// Fold one expression bottom up. Returns true when it changed.
pub(crate) fn expr(e: &mut Expr) -> bool {
    let mut changed = false;
    match e {
        Expr::Binary { op, lhs, rhs, ty } => {
            changed |= expr(lhs);
            changed |= expr(rhs);
            if let (Some((_, a)), Some((_, b))) = (as_const(lhs), as_const(rhs)) {
                if let Some(val) = eval_binary(*op, *ty, a, b) {
                    let out_ty = match op {
                        BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::Eq
                        | BinaryOp::Ne => Type::I32,
                        _ => *ty,
                    };
                    *e = Expr::Const { ty: out_ty, val };
                    return true;
                }
            }
            if let Some(simpler) = simplify_binary(*op, lhs, rhs, *ty) {
                *e = simpler;
                return true;
            }
        }
        Expr::Unary { op, val, ty } => {
            changed |= expr(val);
            if let Some((_, v)) = as_const(val) {
                if let Some(out) = eval_unary(*op, *ty, v) {
                    *e = Expr::Const { ty: *ty, val: out };
                    return true;
                }
            }
        }
        Expr::Convert { from, to, val } => {
            changed |= expr(val);
            if let Some((_, v)) = as_const(val) {
                if let Some(out) = eval_convert(*from, *to, v) {
                    *e = Expr::Const { ty: *to, val: out };
                    return true;
                }
            }
            if let Some(direct) = skip_same_width_convert(*from, *to, val) {
                *e = direct;
                return true;
            }
        }
        Expr::Bitcast { from, to, val } => {
            changed |= expr(val);
            let original = match &mut **val {
                Expr::Bitcast { from, val, .. } if from == to => {
                    Some(core::mem::replace(&mut **val, Expr::MemorySize))
                }
                _ => None,
            };
            if let Some(original) = original {
                *e = original;
                return true;
            }
            if let Some((_, v)) = as_const(val) {
                let folded = match (*from, *to, v) {
                    (Type::F64, Type::I64 | Type::U64, ConstVal::F64(bits)) => {
                        Some(ConstVal::I64(bits as i64))
                    }
                    (Type::I64 | Type::U64, Type::F64, ConstVal::I64(bits)) => {
                        Some(ConstVal::F64(bits as u64))
                    }
                    (Type::F32, Type::I32 | Type::U32, ConstVal::F32(bits)) => {
                        Some(ConstVal::I32(bits as i32))
                    }
                    (Type::I32 | Type::U32, Type::F32, ConstVal::I32(bits)) => {
                        Some(ConstVal::F32(bits as u32))
                    }
                    _ => None,
                };
                if let Some(out) = folded {
                    *e = Expr::Const { ty: *to, val: out };
                    return true;
                }
            }
        }
        Expr::Select {
            cond,
            then_val,
            else_val,
        } => {
            changed |= expr(cond);
            changed |= expr(then_val);
            changed |= expr(else_val);
            if let Some((_, ConstVal::I32(v))) = as_const(cond) {
                let taken = if v == 0 { else_val } else { then_val };
                *e = (**taken).clone();
                return true;
            }
        }
        Expr::LocalTee { val, .. } => changed |= expr(val),
        Expr::Load { ptr, .. } => changed |= expr(ptr),
        Expr::MemoryGrow { delta } => changed |= expr(delta),
        Expr::Call { args, .. } | Expr::CallC { args, .. } => {
            for a in args.iter_mut() {
                changed |= expr(a);
            }
        }
        Expr::CallIndirect { callee, args, .. } => {
            changed |= expr(callee);
            for a in args.iter_mut() {
                changed |= expr(a);
            }
        }
        Expr::CallCIndirect { callee, args, .. } => {
            changed |= expr(callee);
            for a in args.iter_mut() {
                changed |= expr(a);
            }
        }
        Expr::SimdUnary { val, .. } => changed |= expr(val),
        Expr::SimdBinary { lhs, rhs, .. } => {
            changed |= expr(lhs);
            changed |= expr(rhs);
        }
        Expr::SimdTernary { a, b, c, .. } => {
            changed |= expr(a);
            changed |= expr(b);
            changed |= expr(c);
        }
        Expr::SimdShift { vec, shift, .. } => {
            changed |= expr(vec);
            changed |= expr(shift);
        }
        Expr::SimdSplat { val, .. } => changed |= expr(val),
        Expr::SimdExtractLane { vec, .. } => changed |= expr(vec),
        Expr::SimdReplaceLane { vec, val, .. } => {
            changed |= expr(vec);
            changed |= expr(val);
        }
        Expr::SimdShuffle { lhs, rhs, .. } => {
            changed |= expr(lhs);
            changed |= expr(rhs);
        }
        Expr::SimdLoadExt { ptr, .. } => changed |= expr(ptr),
        Expr::SimdLoadLane { ptr, vec, .. } => {
            changed |= expr(ptr);
            changed |= expr(vec);
        }
        Expr::Const { .. }
        | Expr::LocalGet(_)
        | Expr::GlobalGet(_)
        | Expr::MemorySize
        | Expr::LabelAddr(_)
        | Expr::ExternGlobalAddr(_)
        | Expr::FuncAddr(_)
        | Expr::GpuBuiltin(_)
        | Expr::GpuSharedAddr(_) => {}
    }
    changed
}

/// Fold every expression of one statement. A branch on a folded constant is
/// left for the control-flow pass, which can retarget labels.
pub(crate) fn op(o: &mut Op) -> bool {
    let mut changed = false;
    match o {
        Op::JmpIf { cond, .. } => changed |= expr(cond),
        Op::BrTable { index, .. } => changed |= expr(index),
        Op::GotoIndirect { target } => changed |= expr(target),
        Op::Store { ptr, val, .. } | Op::VolatileStore { ptr, val, .. } => {
            changed |= expr(ptr);
            changed |= expr(val);
        }
        Op::VolatileLoad { ptr, .. } | Op::StackRestore { ptr } => changed |= expr(ptr),
        Op::Alloca { size, .. } => changed |= expr(size),
        Op::StackSave { .. } => {}
        Op::SimdStoreLane { ptr, vec, .. } => {
            changed |= expr(ptr);
            changed |= expr(vec);
        }
        Op::If {
            cond,
            then_body,
            else_body,
        } => {
            changed |= expr(cond);
            changed |= body(then_body);
            changed |= body(else_body);
        }
        Op::Block { body: b } | Op::Loop { body: b } => changed |= body(b),
        Op::Return { vals } => {
            for v in vals.iter_mut() {
                changed |= expr(v);
            }
        }
        Op::Switch {
            scrutinee,
            cases,
            default,
        } => {
            changed |= expr(scrutinee);
            for (_, b) in cases.iter_mut() {
                changed |= body(b);
            }
            changed |= body(default);
        }
        Op::TypeSwitch { scrutinee, cases } => {
            changed |= expr(scrutinee);
            for (_, b) in cases.iter_mut() {
                changed |= body(b);
            }
        }
        Op::Call { args, .. }
        | Op::CallC { args, .. }
        | Op::ReturnCall { args, .. }
        | Op::ReturnCallC { args, .. } => {
            for a in args.iter_mut() {
                changed |= expr(a);
            }
        }
        Op::OverflowArith { lhs, rhs, .. } => {
            changed |= expr(lhs);
            changed |= expr(rhs);
        }
        Op::CallIndirect { callee, args, .. } | Op::ReturnCallCIndirect { callee, args, .. } => {
            changed |= expr(callee);
            for a in args.iter_mut() {
                changed |= expr(a);
            }
        }
        Op::CallCIndirect {
            callee,
            args,
            sret_dst,
            ..
        } => {
            changed |= expr(callee);
            for a in args.iter_mut() {
                changed |= expr(a);
            }
            if let Some(d) = sret_dst {
                changed |= expr(d);
            }
        }
        Op::TryTable { body: b, catches } => {
            changed |= body(b);
            for c in catches.iter_mut() {
                changed |= body(&mut c.body);
            }
        }
        Op::Throw { args, .. } => {
            for a in args.iter_mut() {
                changed |= expr(a);
            }
        }
        Op::Setjmp { buf, .. } => changed |= expr(buf),
        Op::Longjmp { buf, val } => {
            changed |= expr(buf);
            changed |= expr(val);
        }
        Op::Await { channel, fallback } => {
            changed |= expr(channel);
            changed |= body(fallback);
        }
        Op::Yield { val }
        | Op::Drop { val }
        | Op::LocalSet { val, .. }
        | Op::GlobalSet { val, .. } => changed |= expr(val),
        Op::MemoryCopy { dest, src, len } | Op::MemoryInit { dest, src, len, .. } => {
            changed |= expr(dest);
            changed |= expr(src);
            changed |= expr(len);
        }
        Op::MemoryFill { dest, val, len } => {
            changed |= expr(dest);
            changed |= expr(val);
            changed |= expr(len);
        }
        Op::MemoryGrow { delta } => changed |= expr(delta),
        Op::Atomic {
            ptr,
            val,
            replacement,
            ..
        } => {
            if let Some(p) = ptr {
                changed |= expr(p)
            }
            if let Some(v) = val {
                changed |= expr(v)
            }
            if let Some(r) = replacement {
                changed |= expr(r)
            }
        }
        Op::Label { .. }
        | Op::Jmp { .. }
        | Op::Unreachable
        | Op::DataDrop { .. }
        | Op::MemorySize
        | Op::Const { .. }
        | Op::GpuBarrier { .. }
        | Op::Nop => {}
    }
    changed
}

pub(crate) fn body(ops: &mut Vec<Op>) -> bool {
    let mut changed = false;
    for o in ops.iter_mut() {
        changed |= op(o);
    }
    changed
}
