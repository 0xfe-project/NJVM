//! Loop unrolling and 128-bit SIMD (`Type::V128`) auto-vectorization on flat NJVM-IR bodies.
//!
//! Runs at optimization level O2 and above:
//! 1. **Small counted loop full unrolling**: unrolls tiny constant-trip-count
//!    straight-line counted loops (e.g. 6-iteration Newton-Raphson inner loops).
//! 2. **128-bit SIMD auto-vectorization**: detects single-block counted loops over
//!    contiguous `F64` (`F64x2`), `F32` (`F32x4`), or `I32` (`I32x4`) arrays, emits
//!    an exact runtime no-overlap guard for distinct pointers, a 2x-unrolled V128
//!    main loop + 1x V128 cleanup step, and keeps the original scalar loop as the
//!    tail/fallback path. Every elementwise lane is bit-for-bit IEEE-754 / two's
//!    complement identical to scalar execution.

use alloc::boxed::Box;

use crate::collections::{vec, Vec};
use crate::computed_goto::{for_each_expr_mut, visit_expr};
use crate::expr::Expr;
use crate::module::Function;
use crate::op::{LabelId, Op};
use crate::types::{
    BinaryOp, ConstVal, MemType, SimdBinaryOp, SimdLaneShape, SimdUnaryOp, Type, UnaryOp,
};

use super::cfg;

fn local_type(f: &Function, idx: u32) -> Option<Type> {
    let i = idx as usize;
    if i < f.params.len() {
        Some(f.params[i])
    } else {
        f.locals.get(i - f.params.len()).copied()
    }
}

fn add_local(f: &mut Function, ty: Type) -> u32 {
    let idx = (f.params.len() + f.locals.len()) as u32;
    f.locals.push(ty);
    idx
}

fn highest_label(ops: &[Op]) -> LabelId {
    let mut hi = 0;
    for o in ops {
        if let Op::Label { id, .. } = o {
            hi = hi.max(*id);
        }
    }
    hi
}

fn c_i32(v: i32) -> Expr {
    Expr::Const {
        ty: Type::I32,
        val: ConstVal::I32(v),
    }
}

fn c_u64(v: u64) -> Expr {
    Expr::Const {
        ty: Type::U64,
        val: ConstVal::I64(v as i64),
    }
}

fn bin(op: BinaryOp, lhs: Expr, rhs: Expr, ty: Type) -> Expr {
    Expr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        ty,
    }
}

fn conv(from: Type, to: Type, val: Expr) -> Expr {
    if from == to {
        return val;
    }
    Expr::Convert {
        from,
        to,
        val: Box::new(val),
    }
}

fn expr_uses_local(expr: &Expr, target: u32) -> bool {
    let mut found = false;
    visit_expr(expr, &mut |e| {
        if matches!(e, Expr::LocalGet(i) if *i == target)
            || matches!(e, Expr::LocalTee { idx, .. } if *idx == target)
        {
            found = true;
        }
    });
    found
}

fn op_reads_local(op: &Op, target: u32) -> bool {
    let mut found = false;
    let mut clone = op.clone();
    for_each_expr_mut(&mut clone, &mut |e| {
        if expr_uses_local(e, target) {
            found = true;
        }
    });
    found
}

fn op_writes_any(op: &Op, out: &mut Vec<u32>) {
    out.extend(op.written_locals().into_iter().flatten());
    let mut clone = op.clone();
    for_each_expr_mut(&mut clone, &mut |e| {
        visit_expr(e, &mut |x| {
            if let Expr::LocalTee { idx, .. } = x {
                out.push(*idx);
            }
        });
    });
}

fn expr_is_pure_and_mem_free_for_unroll(e: &Expr) -> bool {
    let mut ok = true;
    visit_expr(e, &mut |x| match x {
        Expr::Call { .. }
        | Expr::CallIndirect { .. }
        | Expr::CallC { .. }
        | Expr::MemoryGrow { .. }
        | Expr::LocalTee { .. } => ok = false,
        _ => {}
    });
    ok
}

fn op_is_straight_line_unrollable(op: &Op) -> bool {
    match op {
        Op::LocalSet { val, .. } => expr_is_pure_and_mem_free_for_unroll(val),
        Op::Store { ptr, val, .. } => {
            expr_is_pure_and_mem_free_for_unroll(ptr) && expr_is_pure_and_mem_free_for_unroll(val)
        }
        Op::Nop => true,
        _ => false,
    }
}

fn sorted_jump_targets(ops: &[Op]) -> Vec<LabelId> {
    let mut targets = Vec::new();
    for o in ops {
        cfg::push_targets(o, &mut targets);
    }
    targets.sort_unstable();
    targets
}

fn is_jumped_to_once(targets: &[LabelId], lbl: LabelId) -> bool {
    let first = targets.partition_point(|t| *t < lbl);
    targets.get(first) == Some(&lbl) && targets.get(first + 1) != Some(&lbl)
}

#[derive(Clone, Debug)]
enum UpperBound {
    Const(i32),
    Local(u32),
}

impl UpperBound {
    fn to_expr(&self) -> Expr {
        match *self {
            UpperBound::Const(v) => c_i32(v),
            UpperBound::Local(l) => Expr::LocalGet(l),
        }
    }
}

/// Parses a counted loop exit condition `JmpIf { cond, target }` into
/// `(iv_local, exclusive_upper_bound)` for `iv < bound` (exiting when `iv >= bound`).
/// Also handles `iv <= c` (exiting when `iv > c`) when `c < i32::MAX` by converting to `c + 1`.
fn parse_exit_cond(cond: &Expr) -> Option<(u32, UpperBound)> {
    // Unwrap `Eq(inner, 0)` / `Eq(Ne(inner, 0), 0)` wrappers emitted by frontends.
    match cond {
        Expr::Binary {
            op: BinaryOp::Eq,
            lhs,
            rhs,
            ty: Type::I32,
        } if matches!(
            **rhs,
            Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(0)
            }
        ) =>
        {
            return parse_continue_cond(lhs);
        }
        Expr::Binary {
            op: BinaryOp::Ge,
            lhs,
            rhs,
            ty: Type::I32,
        } => {
            if let Expr::LocalGet(iv) = **lhs {
                match **rhs {
                    Expr::Const {
                        ty: Type::I32,
                        val: ConstVal::I32(c),
                    } => return Some((iv, UpperBound::Const(c))),
                    Expr::LocalGet(l) if l != iv => return Some((iv, UpperBound::Local(l))),
                    _ => {}
                }
            }
        }
        Expr::Binary {
            op: BinaryOp::Gt,
            lhs,
            rhs,
            ty: Type::I32,
        } => {
            if let Expr::LocalGet(iv) = **lhs {
                if let Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(c),
                } = **rhs
                {
                    if let Some(c1) = c.checked_add(1) {
                        return Some((iv, UpperBound::Const(c1)));
                    }
                }
            }
        }
        _ => {}
    }
    None
}

fn parse_continue_cond(cond: &Expr) -> Option<(u32, UpperBound)> {
    match cond {
        Expr::Binary {
            op: BinaryOp::Ne,
            lhs,
            rhs,
            ty: Type::I32,
        } if matches!(
            **rhs,
            Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(0)
            }
        ) =>
        {
            parse_continue_cond(lhs)
        }
        Expr::Binary {
            op: BinaryOp::Lt,
            lhs,
            rhs,
            ty: Type::I32,
        } => {
            if let Expr::LocalGet(iv) = **lhs {
                match **rhs {
                    Expr::Const {
                        ty: Type::I32,
                        val: ConstVal::I32(c),
                    } => return Some((iv, UpperBound::Const(c))),
                    Expr::LocalGet(l) if l != iv => return Some((iv, UpperBound::Local(l))),
                    _ => {}
                }
            }
            None
        }
        Expr::Binary {
            op: BinaryOp::Le,
            lhs,
            rhs,
            ty: Type::I32,
        } => {
            if let Expr::LocalGet(iv) = **lhs {
                if let Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(c),
                } = **rhs
                {
                    if let Some(c1) = c.checked_add(1) {
                        return Some((iv, UpperBound::Const(c1)));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Parses `LocalSet { idx: iv, val: Binary(Add, LocalGet(iv), Const(I32(step)), I32) }`.
fn parse_iv_step(op: &Op, iv: u32) -> Option<i32> {
    let Op::LocalSet { idx, val } = op else {
        return None;
    };
    if *idx != iv {
        return None;
    }
    let Expr::Binary {
        op: BinaryOp::Add,
        lhs,
        rhs,
        ty: Type::I32,
    } = val
    else {
        return None;
    };
    match (&**lhs, &**rhs) {
        (
            Expr::LocalGet(l),
            Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(step),
            },
        )
        | (
            Expr::Const {
                ty: Type::I32,
                val: ConstVal::I32(step),
            },
            Expr::LocalGet(l),
        ) if *l == iv && *step > 0 => Some(*step),
        _ => None,
    }
}

/// Non-recursively replaces every `Expr::LocalGet(from)` inside `e` with `replacement`.
/// Does NOT traverse into the newly inserted `replacement` tree (avoids infinite recursion
/// if `replacement` itself mentions `from`).
fn subst_expr_local(e: &mut Expr, from: u32, replacement: &Expr) {
    if matches!(e, Expr::LocalGet(i) if *i == from) {
        *e = replacement.clone();
        return;
    }
    match e {
        Expr::Binary { lhs, rhs, .. }
        | Expr::SimdBinary { lhs, rhs, .. }
        | Expr::SimdShuffle { lhs, rhs, .. } => {
            subst_expr_local(lhs, from, replacement);
            subst_expr_local(rhs, from, replacement);
        }
        Expr::Unary { val, .. }
        | Expr::Convert { val, .. }
        | Expr::Bitcast { val, .. }
        | Expr::SimdUnary { val, .. }
        | Expr::SimdSplat { val, .. }
        | Expr::LocalTee { val, .. } => subst_expr_local(val, from, replacement),
        Expr::Select {
            cond,
            then_val,
            else_val,
        } => {
            subst_expr_local(cond, from, replacement);
            subst_expr_local(then_val, from, replacement);
            subst_expr_local(else_val, from, replacement);
        }
        Expr::Load { ptr, .. } | Expr::SimdLoadExt { ptr, .. } => {
            subst_expr_local(ptr, from, replacement);
        }
        Expr::MemoryGrow { delta } => subst_expr_local(delta, from, replacement),
        Expr::Call { args, .. } | Expr::CallC { args, .. } => {
            for a in args {
                subst_expr_local(a, from, replacement);
            }
        }
        Expr::CallIndirect { callee, args, .. } | Expr::CallCIndirect { callee, args, .. } => {
            subst_expr_local(callee, from, replacement);
            for a in args {
                subst_expr_local(a, from, replacement);
            }
        }
        Expr::SimdTernary { a, b, c, .. } => {
            subst_expr_local(a, from, replacement);
            subst_expr_local(b, from, replacement);
            subst_expr_local(c, from, replacement);
        }
        Expr::SimdShift { vec, shift, .. } => {
            subst_expr_local(vec, from, replacement);
            subst_expr_local(shift, from, replacement);
        }
        Expr::SimdExtractLane { vec, .. } => subst_expr_local(vec, from, replacement),
        Expr::SimdReplaceLane { vec, val, .. } => {
            subst_expr_local(vec, from, replacement);
            subst_expr_local(val, from, replacement);
        }
        Expr::SimdLoadLane { ptr, vec, .. } => {
            subst_expr_local(ptr, from, replacement);
            subst_expr_local(vec, from, replacement);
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
}

fn substitute_local(op: &mut Op, from: u32, replacement: &Expr) {
    for_each_expr_mut(op, &mut |e| {
        subst_expr_local(e, from, replacement);
    });
}

/// Unrolls small constant-trip-count single-block counted loops (1..=8 iterations).
pub(crate) fn unroll_small_loops(f: &mut Function) -> bool {
    if f.body.len() < 5 || !cfg::is_flat(&f.body) {
        return false;
    }
    const MAX_TRIPS: i64 = 8;
    const MAX_EXPANDED_OPS: usize = 64;

    let mut changed = false;
    let mut jump_targets = sorted_jump_targets(&f.body);
    let mut i = 0;
    while i + 3 < f.body.len() {
        let Op::Label {
            id: head_lbl,
            params,
        } = &f.body[i]
        else {
            i += 1;
            continue;
        };
        if !params.is_empty() {
            i += 1;
            continue;
        }
        let head_lbl = *head_lbl;

        // Require the loop head to be targeted ONLY by its own back-edge (entered by fallthrough).
        if !is_jumped_to_once(&jump_targets, head_lbl) {
            i += 1;
            continue;
        }

        // Find the exit guard immediately after the head label (allow 0..2 temp LocalSets computing cond).
        let Some((guard_idx, iv, UpperBound::Const(end_val), exit_lbl)) =
            find_header_guard(&f.body, i + 1)
        else {
            i += 1;
            continue;
        };

        // Find the latch `Jmp { target: head_lbl }` without crossing any other Label or jump.
        let mut latch_idx = None;
        for j in (guard_idx + 1)..f.body.len() {
            match &f.body[j] {
                Op::Jmp { target } if *target == head_lbl => {
                    latch_idx = Some(j);
                    break;
                }
                Op::Label { .. }
                | Op::Jmp { .. }
                | Op::JmpIf { .. }
                | Op::BrTable { .. }
                | Op::Return { .. }
                | Op::ReturnCall { .. }
                | Op::ReturnCallC { .. }
                | Op::ReturnCallCIndirect { .. } => break,
                _ => {}
            }
        }
        let Some(latch) = latch_idx else {
            i += 1;
            continue;
        };
        if latch <= guard_idx + 1 {
            i += 1;
            continue;
        }
        // Must be followed immediately by `Label { id: exit_lbl }`.
        let next_is_exit = matches!(
            f.body.get(latch + 1),
            Some(Op::Label { id, params }) if *id == exit_lbl && params.is_empty()
        );
        if !next_is_exit {
            i += 1;
            continue;
        }

        // Check step op right before latch.
        let step_idx = latch - 1;
        let Some(step) = parse_iv_step(&f.body[step_idx], iv) else {
            i += 1;
            continue;
        };

        // Look backwards from `i` in the preheader (same straight-line block) for `iv = Const(I32(start))`.
        let mut start_val = None;
        for p in (0..i).rev() {
            match &f.body[p] {
                Op::LocalSet {
                    idx,
                    val:
                        Expr::Const {
                            ty: Type::I32,
                            val: ConstVal::I32(v),
                        },
                } if *idx == iv => {
                    start_val = Some(*v);
                    break;
                }
                Op::Label { .. }
                | Op::Jmp { .. }
                | Op::JmpIf { .. }
                | Op::BrTable { .. }
                | Op::Return { .. }
                | Op::ReturnCall { .. }
                | Op::ReturnCallC { .. }
                | Op::ReturnCallCIndirect { .. } => break,
                o => {
                    let mut w = Vec::new();
                    op_writes_any(o, &mut w);
                    if w.contains(&iv) {
                        break;
                    }
                }
            }
        }
        let Some(start) = start_val else {
            i += 1;
            continue;
        };

        let diff = i64::from(end_val) - i64::from(start);
        if diff <= 0 {
            i += 1;
            continue;
        }
        let trips = (diff + i64::from(step) - 1) / i64::from(step);
        if trips < 1 || trips > MAX_TRIPS {
            i += 1;
            continue;
        }

        let body_slice = &f.body[(guard_idx + 1)..step_idx];
        if body_slice.is_empty() || body_slice.len() * (trips as usize) > MAX_EXPANDED_OPS {
            i += 1;
            continue;
        }
        let body_ok = body_slice.iter().all(|op| {
            if !op_is_straight_line_unrollable(op) {
                return false;
            }
            let mut w = Vec::new();
            op_writes_any(op, &mut w);
            !w.contains(&iv)
        });
        if !body_ok {
            i += 1;
            continue;
        }

        // Expand unrolled copies!
        let mut expanded = Vec::with_capacity(body_slice.len() * (trips as usize) + 1);
        for t in 0..trips {
            let cur_iv = (i64::from(start) + t * i64::from(step)) as i32;
            let repl = c_i32(cur_iv);
            for op in body_slice {
                let mut cloned = op.clone();
                substitute_local(&mut cloned, iv, &repl);
                expanded.push(cloned);
            }
        }
        let final_iv = (i64::from(start) + trips * i64::from(step)) as i32;
        expanded.push(Op::LocalSet {
            idx: iv,
            val: c_i32(final_iv),
        });

        let expanded_len = expanded.len();
        f.body.splice(i..=latch, expanded);
        jump_targets = sorted_jump_targets(&f.body);
        changed = true;
        i += expanded_len;
    }
    changed
}

/// Finds the exit guard `JmpIf` at `start` (or after 1..2 simple local copies of the compare).
fn find_header_guard(ops: &[Op], start: usize) -> Option<(usize, u32, UpperBound, LabelId)> {
    // Case 1: direct `JmpIf { cond, target }` at `start`.
    if let Some(Op::JmpIf { cond, target }) = ops.get(start) {
        if let Some((iv, ub)) = parse_exit_cond(cond) {
            return Some((start, iv, ub, *target));
        }
    }
    // Case 2: 1..2 temp `LocalSet` ops feeding `JmpIf`.
    // Inline them symbolically to check if they form a counted loop guard.
    for guard_idx in (start + 1)..=(start + 2).min(ops.len().saturating_sub(1)) {
        if let Op::JmpIf { cond, target } = &ops[guard_idx] {
            let mut inlined = cond.clone();
            let mut ok = true;
            for k in (start..guard_idx).rev() {
                let Op::LocalSet { idx, val } = &ops[k] else {
                    ok = false;
                    break;
                };
                if !expr_is_pure_and_mem_free_for_unroll(val) {
                    ok = false;
                    break;
                }
                subst_expr_local(&mut inlined, *idx, val);
            }
            if ok {
                if let Some((iv, ub)) = parse_exit_cond(&inlined) {
                    return Some((guard_idx, iv, ub, *target));
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 128-bit SIMD (Type::V128) Auto-Vectorizer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VecLaneSpec {
    mem_ty: MemType,
    scalar_ty: Type,
    shape: SimdLaneShape,
    elem_bytes: u64,
    lanes: u32,
}

impl VecLaneSpec {
    fn from_mem(m: MemType) -> Option<Self> {
        match m {
            MemType::F64 => Some(Self {
                mem_ty: MemType::F64,
                scalar_ty: Type::F64,
                shape: SimdLaneShape::F64x2,
                elem_bytes: 8,
                lanes: 2,
            }),
            MemType::F32 => Some(Self {
                mem_ty: MemType::F32,
                scalar_ty: Type::F32,
                shape: SimdLaneShape::F32x4,
                elem_bytes: 4,
                lanes: 4,
            }),
            MemType::I32 => Some(Self {
                mem_ty: MemType::I32,
                scalar_ty: Type::I32,
                shape: SimdLaneShape::I32x4,
                elem_bytes: 4,
                lanes: 4,
            }),
            _ => None,
        }
    }
}

/// Checks whether `expr` represents `(base_ptr_local) + elem_bytes * zext/sext(iv)`.
/// Returns `Some(base_ptr_local)` if matched.
fn match_contiguous_addr(expr: &Expr, iv: u32, elem_bytes: u64) -> Option<u32> {
    let Expr::Binary {
        op: BinaryOp::Add,
        lhs,
        rhs,
        ty: Type::Ptr,
    } = expr
    else {
        return None;
    };
    let (base, off_expr) = match (&**lhs, &**rhs) {
        (Expr::LocalGet(b), off) => (*b, off),
        (off, Expr::LocalGet(b)) => (*b, off),
        _ => return None,
    };
    if base == iv {
        return None;
    }
    if match_scaled_iv(off_expr, iv, elem_bytes) {
        Some(base)
    } else {
        None
    }
}

fn match_scaled_iv(expr: &Expr, iv: u32, elem_bytes: u64) -> bool {
    match expr {
        Expr::Convert {
            from: Type::U64 | Type::I64,
            to: Type::Ptr,
            val,
        } => match_scaled_iv(val, iv, elem_bytes),
        Expr::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
            ty: Type::U64 | Type::I64,
        } if elem_bytes.is_power_of_two() => {
            let shift = i64::from(elem_bytes.trailing_zeros());
            matches!(
                &**rhs,
                Expr::Const {
                    ty: Type::U64 | Type::I64,
                    val: ConstVal::I64(s),
                } if *s == shift
            ) && match_extended_iv(lhs, iv)
        }
        Expr::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
            ty: Type::U64 | Type::I64,
        } => {
            let eb = elem_bytes as i64;
            match (&**lhs, &**rhs) {
                (
                    e,
                    Expr::Const {
                        ty: Type::U64 | Type::I64,
                        val: ConstVal::I64(c),
                    },
                )
                | (
                    Expr::Const {
                        ty: Type::U64 | Type::I64,
                        val: ConstVal::I64(c),
                    },
                    e,
                ) if *c == eb => match_extended_iv(e, iv),
                _ => false,
            }
        }
        _ => false,
    }
}

fn match_extended_iv(expr: &Expr, iv: u32) -> bool {
    match expr {
        Expr::LocalGet(l) => *l == iv,
        Expr::Convert {
            from: Type::I32,
            to: Type::U32 | Type::I64 | Type::U64,
            val,
        } => match_extended_iv(val, iv),
        Expr::Convert {
            from: Type::U32,
            to: Type::U64 | Type::I64,
            val,
        } => match_extended_iv(val, iv),
        _ => false,
    }
}

fn build_elem_ptr(base_local: u32, iv_local: u32, elem_bytes: u64) -> Expr {
    let idx64 = conv(
        Type::U32,
        Type::U64,
        conv(Type::I32, Type::U32, Expr::LocalGet(iv_local)),
    );
    let byte_off = if elem_bytes.is_power_of_two() {
        bin(
            BinaryOp::Shl,
            idx64,
            c_u64(u64::from(elem_bytes.trailing_zeros())),
            Type::U64,
        )
    } else {
        bin(BinaryOp::Mul, idx64, c_u64(elem_bytes), Type::U64)
    };
    bin(
        BinaryOp::Add,
        Expr::LocalGet(base_local),
        conv(Type::U64, Type::Ptr, byte_off),
        Type::Ptr,
    )
}

fn map_simd_binop(op: BinaryOp, shape: SimdLaneShape) -> Option<SimdBinaryOp> {
    match op {
        BinaryOp::Add => Some(SimdBinaryOp::Add(shape)),
        BinaryOp::Sub => Some(SimdBinaryOp::Sub(shape)),
        BinaryOp::Mul if !matches!(shape, SimdLaneShape::I8x16) => Some(SimdBinaryOp::Mul(shape)),
        BinaryOp::Div if shape.is_float() => Some(SimdBinaryOp::Div(shape)),
        BinaryOp::Min if shape.is_float() => Some(SimdBinaryOp::MinF(shape)),
        BinaryOp::Max if shape.is_float() => Some(SimdBinaryOp::MaxF(shape)),
        BinaryOp::And if shape.is_int() => Some(SimdBinaryOp::V128And),
        BinaryOp::Or if shape.is_int() => Some(SimdBinaryOp::V128Or),
        BinaryOp::Xor if shape.is_int() => Some(SimdBinaryOp::V128Xor),
        _ => None,
    }
}

fn map_simd_unop(op: UnaryOp, shape: SimdLaneShape) -> Option<SimdUnaryOp> {
    match op {
        UnaryOp::Neg => Some(SimdUnaryOp::Neg(shape)),
        UnaryOp::Abs => Some(SimdUnaryOp::Abs(shape)),
        UnaryOp::Sqrt if shape.is_float() => Some(SimdUnaryOp::Sqrt(shape)),
        UnaryOp::Ceil if shape.is_float() => Some(SimdUnaryOp::Ceil(shape)),
        UnaryOp::Floor if shape.is_float() => Some(SimdUnaryOp::Floor(shape)),
        UnaryOp::Trunc if shape.is_float() => Some(SimdUnaryOp::Trunc(shape)),
        UnaryOp::Nearest if shape.is_float() => Some(SimdUnaryOp::Nearest(shape)),
        _ => None,
    }
}

struct VecBuildCtx<'a> {
    spec: VecLaneSpec,
    iv: u32,
    written_in_loop: &'a [u32],
    /// Loop-body scalar temp locals mapped to their V128 locals for the current unroll lane group.
    temp_v128_map: Vec<(u32, u32)>,
    /// Hoisted loop-invariant scalar expressions -> V128 splat local index.
    splats: Vec<(Expr, u32)>,
    /// All distinct read base pointer locals encountered.
    read_bases: Vec<u32>,
    /// Optional pointer induction variable map: `base_local -> running_ptr_local`.
    ptr_ivs: Vec<(u32, u32)>,
}

impl<'a> VecBuildCtx<'a> {
    fn can_vectorize_expr(&self, f: &Function, e: &Expr) -> bool {
        match e {
            Expr::Const { ty, .. } => *ty == self.spec.scalar_ty,
            Expr::LocalGet(l) => {
                if *l == self.iv {
                    return false;
                }
                if self.temp_v128_map.iter().any(|(s, _)| *s == *l) {
                    return true;
                }
                !self.written_in_loop.contains(l) && local_type(f, *l) == Some(self.spec.scalar_ty)
            }
            Expr::Load {
                ty, ptr, offset, ..
            } => {
                *ty == self.spec.mem_ty
                    && *offset == 0
                    && match_contiguous_addr(ptr, self.iv, self.spec.elem_bytes).is_some_and(|b| {
                        !self.written_in_loop.contains(&b) && local_type(f, b) == Some(Type::Ptr)
                    })
            }
            Expr::Binary { op, lhs, rhs, ty } => {
                *ty == self.spec.scalar_ty
                    && map_simd_binop(*op, self.spec.shape).is_some()
                    && self.can_vectorize_expr(f, lhs)
                    && self.can_vectorize_expr(f, rhs)
            }
            Expr::Unary { op, val, ty } => {
                *ty == self.spec.scalar_ty
                    && map_simd_unop(*op, self.spec.shape).is_some()
                    && self.can_vectorize_expr(f, val)
            }
            _ => false,
        }
    }

    fn lower_expr(&mut self, f: &mut Function, e: &Expr, byte_offset: u32) -> Expr {
        match e {
            Expr::Const { .. } => {
                let l = self.intern_splat(f, e.clone());
                Expr::LocalGet(l)
            }
            Expr::LocalGet(idx) => {
                if let Some(&(_, vl)) = self.temp_v128_map.iter().find(|(s, _)| *s == *idx) {
                    Expr::LocalGet(vl)
                } else {
                    let l = self.intern_splat(f, Expr::LocalGet(*idx));
                    Expr::LocalGet(l)
                }
            }
            Expr::Load { ptr, .. } => {
                let base = match_contiguous_addr(ptr, self.iv, self.spec.elem_bytes).unwrap();
                if !self.read_bases.contains(&base) {
                    self.read_bases.push(base);
                }
                let addr_expr = self.addr_for_base(f, base);
                Expr::Load {
                    ty: MemType::V128,
                    ptr: Box::new(addr_expr),
                    offset: byte_offset,
                    align: self.spec.elem_bytes as u32,
                }
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                let vl = self.lower_expr(f, lhs, byte_offset);
                let vr = self.lower_expr(f, rhs, byte_offset);
                let sop = map_simd_binop(*op, self.spec.shape).unwrap();
                Expr::SimdBinary {
                    op: sop,
                    lhs: Box::new(vl),
                    rhs: Box::new(vr),
                }
            }
            Expr::Unary { op, val, .. } => {
                let vv = self.lower_expr(f, val, byte_offset);
                let sop = map_simd_unop(*op, self.spec.shape).unwrap();
                Expr::SimdUnary {
                    op: sop,
                    val: Box::new(vv),
                }
            }
            _ => unreachable!("checked by can_vectorize_expr"),
        }
    }

    fn intern_splat(&mut self, f: &mut Function, scalar_expr: Expr) -> u32 {
        if let Some((_, l)) = self.splats.iter().find(|(e, _)| *e == scalar_expr) {
            return *l;
        }
        let l = add_local(f, Type::V128);
        self.splats.push((scalar_expr, l));
        l
    }

    fn intern_ptr_iv(&mut self, f: &mut Function, base: u32) -> u32 {
        if let Some((_, p)) = self.ptr_ivs.iter().find(|(b, _)| *b == base) {
            return *p;
        }
        let p = add_local(f, Type::Ptr);
        self.ptr_ivs.push((base, p));
        p
    }

    fn addr_for_base(&mut self, f: &mut Function, base: u32) -> Expr {
        let p = self.intern_ptr_iv(f, base);
        Expr::LocalGet(p)
    }
}

/// Checks if a local is read anywhere in `ops` outside the slice `start..end`.
fn local_read_outside(ops: &[Op], start: usize, end: usize, target: u32) -> bool {
    for (idx, op) in ops.iter().enumerate() {
        if idx >= start && idx < end {
            continue;
        }
        if op_reads_local(op, target) {
            return true;
        }
    }
    false
}

/// Auto-vectorizes eligible single-block counted elementwise loops into 128-bit
/// `Type::V128` loops (with runtime no-overlap guard, 2x unrolled vector main loop,
/// 1x vector cleanup step, and original scalar tail).
pub(crate) fn vectorize_loops(f: &mut Function) -> bool {
    if f.body.len() < 4 || !cfg::is_flat(&f.body) {
        return false;
    }

    let mut changed = false;
    let mut next_lbl = highest_label(&f.body) + 1;
    let mut jump_targets = sorted_jump_targets(&f.body);
    let mut i = 0;

    while i + 3 < f.body.len() {
        let Op::Label {
            id: head_lbl,
            params,
        } = &f.body[i]
        else {
            i += 1;
            continue;
        };
        if !params.is_empty() {
            i += 1;
            continue;
        }
        let head_lbl = *head_lbl;

        // Require single back-edge to `head_lbl` (entered via fallthrough from preheader).
        if !is_jumped_to_once(&jump_targets, head_lbl) {
            i += 1;
            continue;
        }

        let Some((guard_idx, iv, upper, exit_lbl)) = find_header_guard(&f.body, i + 1) else {
            i += 1;
            continue;
        };

        // Find single-block latch `Jmp { target: head_lbl }`.
        let mut latch_idx = None;
        for j in (guard_idx + 1)..f.body.len() {
            match &f.body[j] {
                Op::Jmp { target } if *target == head_lbl => {
                    latch_idx = Some(j);
                    break;
                }
                Op::Label { .. }
                | Op::Jmp { .. }
                | Op::JmpIf { .. }
                | Op::BrTable { .. }
                | Op::Return { .. }
                | Op::ReturnCall { .. }
                | Op::ReturnCallC { .. }
                | Op::ReturnCallCIndirect { .. } => break,
                _ => {}
            }
        }
        let Some(latch) = latch_idx else {
            i += 1;
            continue;
        };
        if latch <= guard_idx + 1 {
            i += 1;
            continue;
        }
        let step_idx = latch - 1;
        if parse_iv_step(&f.body[step_idx], iv) != Some(1) {
            i += 1;
            continue;
        }

        let body_start = guard_idx + 1;
        let body_slice = &f.body[body_start..step_idx];
        if body_slice.is_empty() || body_slice.len() > 16 {
            i += 1;
            continue;
        }

        // Collect all locals written in the loop body (excluding iv step).
        let mut written_in_loop = Vec::new();
        for op in body_slice {
            op_writes_any(op, &mut written_in_loop);
        }
        if written_in_loop.contains(&iv) {
            i += 1;
            continue;
        }
        if let UpperBound::Local(lim_l) = upper {
            if written_in_loop.contains(&lim_l) {
                i += 1;
                continue;
            }
        }

        // Match elementwise contiguous Store loop (1..=4 stores of uniform F64/F32/I32 type).
        let mut spec: Option<VecLaneSpec> = None;
        let mut store_bases: Vec<u32> = Vec::new();
        let mut valid = true;
        let mut temp_locals: Vec<u32> = Vec::new();

        for op in body_slice {
            match op {
                Op::Store {
                    ty, ptr, offset, ..
                } => {
                    let Some(s) = VecLaneSpec::from_mem(*ty) else {
                        valid = false;
                        break;
                    };
                    if let Some(prev) = spec {
                        if prev != s {
                            valid = false;
                            break;
                        }
                    } else {
                        spec = Some(s);
                    }
                    if *offset != 0 {
                        valid = false;
                        break;
                    }
                    let Some(dst_base) = match_contiguous_addr(ptr, iv, s.elem_bytes) else {
                        valid = false;
                        break;
                    };
                    if written_in_loop.contains(&dst_base)
                        || local_type(f, dst_base) != Some(Type::Ptr)
                    {
                        valid = false;
                        break;
                    }
                    if !store_bases.contains(&dst_base) {
                        store_bases.push(dst_base);
                    }
                }
                Op::LocalSet { idx, .. } => {
                    // Body-local scalar temp must not be live outside the loop and must be written once.
                    if temp_locals.contains(idx)
                        || local_read_outside(&f.body, body_start, step_idx, *idx)
                    {
                        valid = false;
                        break;
                    }
                    temp_locals.push(*idx);
                }
                _ => {
                    valid = false;
                    break;
                }
            }
        }

        let Some(spec) = spec else {
            i += 1;
            continue;
        };
        if !valid || store_bases.is_empty() || store_bases.len() > 4 {
            i += 1;
            continue;
        }

        // Verify all temp defs and store values are vectorizable under `spec`.
        let mut check_ctx = VecBuildCtx {
            spec,
            iv,
            written_in_loop: &written_in_loop,
            temp_v128_map: Vec::new(),
            splats: Vec::new(),
            read_bases: Vec::new(),
            ptr_ivs: Vec::new(),
        };
        for op in body_slice {
            match op {
                Op::LocalSet { idx, val } => {
                    if local_type(f, *idx) != Some(spec.scalar_ty)
                        || !check_ctx.can_vectorize_expr(f, val)
                    {
                        valid = false;
                        break;
                    }
                    check_ctx.temp_v128_map.push((*idx, 0));
                }
                Op::Store { val, .. } => {
                    if !check_ctx.can_vectorize_expr(f, val) {
                        valid = false;
                        break;
                    }
                }
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if !valid {
            i += 1;
            continue;
        }

        // Clone the body slice so we can mutate `f` to allocate locals.
        let body_ops: Vec<Op> = body_slice.to_vec();
        let mut build_ctx = VecBuildCtx {
            spec,
            iv,
            written_in_loop: &written_in_loop,
            temp_v128_map: Vec::new(),
            splats: Vec::new(),
            read_bases: Vec::new(),
            ptr_ivs: Vec::new(),
        };

        // Build 2x unrolled V128 body (chunk 0 at offset 0, chunk 1 at offset 16)
        // and 1x V128 body (at offset 0), using pointer induction variables for zero address recomputation.
        let mut unroll2_ops: Vec<Op> = Vec::new();
        for chunk in 0..2u32 {
            build_ctx.temp_v128_map.clear();
            let byte_off = chunk * 16;
            for op in &body_ops {
                match op {
                    Op::LocalSet { idx, val } => {
                        let vexpr = build_ctx.lower_expr(f, val, byte_off);
                        let vl = add_local(f, Type::V128);
                        build_ctx.temp_v128_map.push((*idx, vl));
                        unroll2_ops.push(Op::LocalSet {
                            idx: vl,
                            val: vexpr,
                        });
                    }
                    Op::Store { ptr, val, .. } => {
                        let base = match_contiguous_addr(ptr, iv, spec.elem_bytes).unwrap();
                        let dst_addr = build_ctx.addr_for_base(f, base);
                        let vexpr = build_ctx.lower_expr(f, val, byte_off);
                        unroll2_ops.push(Op::Store {
                            ty: MemType::V128,
                            ptr: dst_addr,
                            val: vexpr,
                            offset: byte_off,
                            align: spec.elem_bytes as u32,
                        });
                    }
                    _ => unreachable!(),
                }
            }
        }

        let mut single_vec_ops: Vec<Op> = Vec::new();
        build_ctx.temp_v128_map.clear();
        for op in &body_ops {
            match op {
                Op::LocalSet { idx, val } => {
                    let vexpr = build_ctx.lower_expr(f, val, 0);
                    let vl = add_local(f, Type::V128);
                    build_ctx.temp_v128_map.push((*idx, vl));
                    single_vec_ops.push(Op::LocalSet {
                        idx: vl,
                        val: vexpr,
                    });
                }
                Op::Store { ptr, val, .. } => {
                    let base = match_contiguous_addr(ptr, iv, spec.elem_bytes).unwrap();
                    let dst_addr = build_ctx.addr_for_base(f, base);
                    let vexpr = build_ctx.lower_expr(f, val, 0);
                    single_vec_ops.push(Op::Store {
                        ty: MemType::V128,
                        ptr: dst_addr,
                        val: vexpr,
                        offset: 0,
                        align: spec.elem_bytes as u32,
                    });
                }
                _ => unreachable!(),
            }
        }

        // Emit vector prologue before the original scalar loop `head_lbl`:
        //   1. Guard: `iv >= 0 && lim - iv >= lanes` (else jump to scalar `head_lbl`).
        //   2. Exact runtime no-overlap check between every distinct (dst_base, other_base) pair:
        //      `dst_start < other_end && other_start < dst_end` -> jump to scalar `head_lbl`.
        //   3. Hoisted SimdSplat locals.
        //   4. 2x-unrolled V128 loop (`while iv <= lim - 2*lanes`).
        //   5. 1x V128 step (`if iv <= lim - lanes`).
        //   6. Fall through to original scalar `head_lbl` for remaining `0..lanes-1` elements!
        let _ = exit_lbl;
        let vec2_head = next_lbl;
        let vec2_done = next_lbl + 1;
        let vec1_done = next_lbl + 2;
        next_lbl += 3;

        let lim_local = add_local(f, Type::I32);
        let lim_v2 = add_local(f, Type::I32);
        let lim_v1 = add_local(f, Type::I32);

        let mut pre: Vec<Op> = Vec::new();
        pre.push(Op::LocalSet {
            idx: lim_local,
            val: upper.to_expr(),
        });
        // Reject negative start index so `(u32)iv` conversions are strictly non-negative.
        pre.push(Op::JmpIf {
            cond: bin(BinaryOp::Lt, Expr::LocalGet(iv), c_i32(0), Type::I32),
            target: head_lbl,
        });
        // Require at least `lanes` elements: `lim - iv < lanes` -> scalar.
        // Check `lim < lanes` first to avoid signed underflow on `lim - lanes`.
        let lanes_i32 = spec.lanes as i32;
        pre.push(Op::JmpIf {
            cond: bin(
                BinaryOp::Lt,
                Expr::LocalGet(lim_local),
                c_i32(lanes_i32),
                Type::I32,
            ),
            target: head_lbl,
        });
        pre.push(Op::LocalSet {
            idx: lim_v1,
            val: bin(
                BinaryOp::Sub,
                Expr::LocalGet(lim_local),
                c_i32(lanes_i32),
                Type::I32,
            ),
        });
        pre.push(Op::JmpIf {
            cond: bin(
                BinaryOp::Gt,
                Expr::LocalGet(iv),
                Expr::LocalGet(lim_v1),
                Type::I32,
            ),
            target: head_lbl,
        });

        // Runtime alias checks between every distinct (dst_base, other_base) pair.
        let mut all_other_bases = build_ctx.read_bases.clone();
        for &db in &store_bases {
            if !all_other_bases.contains(&db) {
                all_other_bases.push(db);
            }
        }
        let mut checked_pairs: Vec<(u32, u32)> = Vec::new();
        for &dst_b in &store_bases {
            for &other_b in &all_other_bases {
                if dst_b == other_b {
                    continue;
                }
                let pair = if dst_b < other_b {
                    (dst_b, other_b)
                } else {
                    (other_b, dst_b)
                };
                if checked_pairs.contains(&pair) {
                    continue;
                }
                checked_pairs.push(pair);

                let d_start = conv(
                    Type::Ptr,
                    Type::U64,
                    build_elem_ptr(dst_b, iv, spec.elem_bytes),
                );
                let d_end = conv(
                    Type::Ptr,
                    Type::U64,
                    build_elem_ptr(dst_b, lim_local, spec.elem_bytes),
                );
                let o_start = conv(
                    Type::Ptr,
                    Type::U64,
                    build_elem_ptr(other_b, iv, spec.elem_bytes),
                );
                let o_end = conv(
                    Type::Ptr,
                    Type::U64,
                    build_elem_ptr(other_b, lim_local, spec.elem_bytes),
                );
                // Overlap iff `d_start < o_end && o_start < d_end`.
                let overlap = bin(
                    BinaryOp::And,
                    bin(BinaryOp::Lt, d_start, o_end, Type::U64),
                    bin(BinaryOp::Lt, o_start, d_end, Type::U64),
                    Type::I32,
                );
                pre.push(Op::JmpIf {
                    cond: overlap,
                    target: head_lbl,
                });
            }
        }

        // Materialize hoisted SimdSplat locals and initialize pointer induction variables.
        for (scalar_e, vlocal) in build_ctx.splats {
            pre.push(Op::LocalSet {
                idx: vlocal,
                val: Expr::SimdSplat {
                    shape: spec.shape,
                    val: Box::new(scalar_e),
                },
            });
        }
        for &(base, ptr_iv) in &build_ctx.ptr_ivs {
            pre.push(Op::LocalSet {
                idx: ptr_iv,
                val: build_elem_ptr(base, iv, spec.elem_bytes),
            });
        }

        // 2x unrolled V128 loop (`step = 2 * lanes`) when `lim >= 2 * lanes`.
        let step2 = lanes_i32 * 2;
        pre.push(Op::JmpIf {
            cond: bin(
                BinaryOp::Lt,
                Expr::LocalGet(lim_local),
                c_i32(step2),
                Type::I32,
            ),
            target: vec2_done,
        });
        pre.push(Op::LocalSet {
            idx: lim_v2,
            val: bin(
                BinaryOp::Sub,
                Expr::LocalGet(lim_local),
                c_i32(step2),
                Type::I32,
            ),
        });
        pre.push(Op::Label {
            id: vec2_head,
            params: vec![],
        });
        pre.push(Op::JmpIf {
            cond: bin(
                BinaryOp::Gt,
                Expr::LocalGet(iv),
                Expr::LocalGet(lim_v2),
                Type::I32,
            ),
            target: vec2_done,
        });
        pre.extend(unroll2_ops);
        for &(_, ptr_iv) in &build_ctx.ptr_ivs {
            pre.push(Op::LocalSet {
                idx: ptr_iv,
                val: bin(
                    BinaryOp::Add,
                    Expr::LocalGet(ptr_iv),
                    conv(Type::U64, Type::Ptr, c_u64(32)),
                    Type::Ptr,
                ),
            });
        }
        pre.push(Op::LocalSet {
            idx: iv,
            val: bin(BinaryOp::Add, Expr::LocalGet(iv), c_i32(step2), Type::I32),
        });
        pre.push(Op::Jmp { target: vec2_head });
        pre.push(Op::Label {
            id: vec2_done,
            params: vec![],
        });

        // 1x V128 cleanup step (`if iv <= lim - lanes`).
        pre.push(Op::JmpIf {
            cond: bin(
                BinaryOp::Gt,
                Expr::LocalGet(iv),
                Expr::LocalGet(lim_v1),
                Type::I32,
            ),
            target: vec1_done,
        });
        pre.extend(single_vec_ops);
        pre.push(Op::LocalSet {
            idx: iv,
            val: bin(
                BinaryOp::Add,
                Expr::LocalGet(iv),
                c_i32(lanes_i32),
                Type::I32,
            ),
        });
        pre.push(Op::Label {
            id: vec1_done,
            params: vec![],
        });

        let inserted = pre.len();
        f.body.splice(i..i, pre);
        jump_targets = sorted_jump_targets(&f.body);
        changed = true;
        // Skip past the inserted vector prologue AND the original scalar loop so we don't re-vectorize it!
        i = i + inserted + (latch - i) + 1;
    }

    changed
}
