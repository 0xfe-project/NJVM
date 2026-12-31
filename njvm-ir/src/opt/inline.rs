//! Inlining of small non-recursive functions on NJVM-IR modules.
//!
//! A call is replaced by the callee's body when the callee makes no local or
//! indirect calls of its own (so inlining can never recurse — external C
//! helper calls `Op::CallC` are permitted), returns at most one value, and fits
//! within [MAX_BODY] statements and [MAX_PARAMS] parameters.
//!
//! Callees with a leading per-call native stack frame (`__wcc_frame_<N>`) can
//! also be inlined: the callee's frame slice is appended to the caller's
//! `__wcc_frame_<M>` at a 16-byte-aligned offset and the callee's frame local
//! is initialized to `caller_frame + offset`.
//!
//! The callee's locals move to the end of the caller's local list, its labels
//! get ids above every label in the caller, and each `return` becomes a store
//! into the result local followed by a jump to a fresh join label after the
//! copied body. The callee itself stays defined: it may be exported, or its
//! address may be taken somewhere this pass does not look.

use alloc::boxed::Box;
use alloc::format;

use super::cfg;
use crate::collections::{vec, Vec};
use crate::computed_goto::{for_each_expr, for_each_expr_mut, visit_expr, visit_expr_mut};
use crate::expr::Expr;
use crate::module::{ExternGlobal, Function, Module};
use crate::op::{LabelId, Op};
use crate::types::{BinaryOp, ConstVal, Type};

const MAX_BODY: usize = 64;
const MAX_SINGLE_CALL_BODY: usize = 280;
const MAX_PARAMS: usize = 6;
const MAX_CALLER_BODY: usize = 4096;
const MAX_MERGED_FRAME: u32 = 1 << 16;

fn round16(n: u32) -> u32 {
    (n.saturating_add(15)) & !15
}

/// Inspects a function's leading `LocalSet { idx, val: ExternGlobalAddr(gid) }`
/// for a `__wcc_frame_<size>` reservation, returning `Some((local_idx, size))`.
fn detect_frame_binding(f: &Function, m: &Module) -> Option<(u32, u32)> {
    if let Some(Op::LocalSet {
        idx,
        val: Expr::ExternGlobalAddr(id),
    }) = f.body.first()
    {
        if let Some(g) = m.extern_globals.get(*id as usize) {
            if g.name == format!("__wcc_frame_{}", g.size) && g.size > 0 && g.size % 16 == 0 {
                return Some((*idx, g.size));
            }
        }
    }
    None
}

/// Finds or creates an `ExternGlobal` entry for `__wcc_frame_<size>`.
fn intern_frame_global(m: &mut Module, size: u32) -> u32 {
    let aligned = round16(size.max(16));
    let name = format!("__wcc_frame_{aligned}");
    if let Some(pos) = m.extern_globals.iter().position(|g| g.name == name) {
        return pos as u32;
    }
    let id = m.extern_globals.len() as u32;
    m.extern_globals.push(ExternGlobal {
        name,
        ty: Type::Ptr,
        mutable: true,
        size: aligned,
        align: 16,
    });
    id
}

#[derive(Clone)]
struct InlinableCallee {
    func: Function,
    /// Optional leading `__wcc_frame_<size>` binding: `(frame_local_idx, size_bytes)`.
    frame: Option<(u32, u32)>,
    zeroed: Vec<u32>,
}

/// Can this function be copied into its callers?
fn inlinable(f: &Function, m: &Module, max_body: usize) -> Option<InlinableCallee> {
    if f.body.len() > max_body || f.params.len() > MAX_PARAMS || f.results.len() > 1 {
        return None;
    }
    let frame = detect_frame_binding(f, m);
    // Reject non-canonical `__wcc_frame_*` bindings (e.g. odd size or mid-body).
    if frame.is_none() {
        if let Some(Op::LocalSet {
            val: Expr::ExternGlobalAddr(id),
            ..
        }) = f.body.first()
        {
            if let Some(g) = m.extern_globals.get(*id as usize) {
                if g.name.starts_with("__wcc_frame_") {
                    return None;
                }
            }
        }
    }
    let mut disallows_inline = false;
    for o in f.body.iter() {
        match o {
            Op::Label { params, .. } if !params.is_empty() => {
                disallows_inline = true;
                break;
            }
            Op::Call { .. }
            | Op::CallIndirect { .. }
            | Op::CallCIndirect { .. }
            | Op::ReturnCall { .. }
            | Op::ReturnCallC { .. }
            | Op::ReturnCallCIndirect { .. }
            | Op::Setjmp { .. }
            | Op::Longjmp { .. } => {
                disallows_inline = true;
                break;
            }
            _ => for_each_expr_mut(&mut o.clone(), &mut |e| {
                visit_expr_mut(e, &mut |x| {
                    if matches!(x, Expr::Call { .. } | Expr::CallIndirect { .. }) {
                        disallows_inline = true;
                    }
                })
            }),
        }
    }
    if disallows_inline {
        return None;
    }
    Some(InlinableCallee {
        func: f.clone(),
        frame,
        zeroed: locals_that_may_be_read_unwritten(f),
    })
}

fn highest_label(body: &[Op]) -> LabelId {
    let mut highest = 0;
    for o in body.iter() {
        if let Op::Label { id, .. } = o {
            highest = highest.max(*id);
        }
    }
    highest
}

fn retarget(o: &mut Op, map: &dyn Fn(LabelId) -> LabelId) {
    match o {
        Op::Label { id, .. } => *id = map(*id),
        Op::Jmp { target } => *target = map(*target),
        Op::JmpIf { target, .. } => *target = map(*target),
        Op::BrTable {
            targets, default, ..
        } => {
            for t in targets.iter_mut() {
                *t = map(*t);
            }
            *default = map(*default);
        }
        _ => {}
    }
    for_each_expr_mut(o, &mut |e| {
        visit_expr_mut(e, &mut |x| {
            if let Expr::LabelAddr(id) = x {
                *id = map(*id);
            }
        });
    });
}

/// Move a statement's locals up by `base`, so the callee's locals become the
/// caller's newest ones.
fn shift(o: &mut Op, base: u32) {
    for written in o.written_locals_mut().into_iter().flatten() {
        *written += base;
    }
    for_each_expr_mut(o, &mut |e| {
        visit_expr_mut(e, &mut |x| match x {
            Expr::LocalGet(i) => *i += base,
            Expr::LocalTee { idx, .. } => *idx += base,
            _ => {}
        })
    });
}

fn zero(ty: Type, pointer_bytes: u8) -> Expr {
    let val = match ty {
        Type::I8 | Type::U8 | Type::I16 | Type::U16 | Type::I32 | Type::U32 => ConstVal::I32(0),
        Type::Ptr if pointer_bytes == 4 => ConstVal::I32(0),
        Type::I64 | Type::U64 | Type::Ptr => ConstVal::I64(0),
        Type::F32 => ConstVal::F32(0),
        Type::F64 => ConstVal::F64(0),
        Type::V128 => ConstVal::V128([0; 16]),
    };
    Expr::Const { ty, val }
}

fn locals_that_may_be_read_unwritten(f: &Function) -> Vec<u32> {
    let first = f.params.len();
    let mut written = vec![false; first + f.locals.len()];
    let mut read_first = vec![false; written.len()];
    let mut reaches_everything = true;
    for o in f.body.iter() {
        for_each_expr(o, &mut |e| {
            visit_expr(e, &mut |x| {
                if let Expr::LocalGet(i) = x {
                    read_first[*i as usize] |= !written[*i as usize];
                }
            })
        });
        reaches_everything &= !matches!(
            o,
            Op::Label { .. } | Op::Jmp { .. } | Op::JmpIf { .. } | Op::BrTable { .. }
        ) && cfg::is_flat(core::slice::from_ref(o));
        if !reaches_everything {
            continue;
        }
        for i in o.written_locals().into_iter().flatten() {
            written[i as usize] = true;
        }
    }
    (first..written.len())
        .filter(|i| read_first[*i])
        .map(|i| i as u32)
        .collect()
}

/// Copy one callee body into `out`.
#[allow(clippy::too_many_arguments)]
fn expand(
    callee: &InlinableCallee,
    args: &[Expr],
    dest: Option<u32>,
    caller_frame: &mut Option<(u32, u32)>,
    locals: &mut Vec<Type>,
    next_label: &mut LabelId,
    pointer_bytes: u8,
    out: &mut Vec<Op>,
) {
    let base = locals.len() as u32;
    locals.extend(callee.func.params.iter().copied());
    locals.extend(callee.func.locals.iter().copied());

    // Parameters first: the argument expressions are the caller's, and they
    // cannot see the locals that are about to hold them.
    for (i, a) in args.iter().enumerate() {
        out.push(Op::LocalSet {
            idx: base + i as u32,
            val: a.clone(),
        });
    }

    for &local in callee.zeroed.iter() {
        let idx = base + local;
        out.push(Op::LocalSet {
            idx,
            val: zero(locals[idx as usize], pointer_bytes),
        });
    }

    // If callee uses a per-call stack frame, carve out a 16-byte-aligned slice
    // in the caller's frame and initialize the callee's frame local to it.
    let body_start = if let Some((callee_frame_local, callee_size)) = callee.frame {
        let (caller_frame_local, slice_off) = match caller_frame {
            Some((c_local, c_size)) => {
                let off = round16(*c_size);
                *c_size = off + round16(callee_size);
                (*c_local, off)
            }
            None => {
                let c_local = locals.len() as u32;
                locals.push(Type::Ptr);
                *caller_frame = Some((c_local, round16(callee_size)));
                (c_local, 0u32)
            }
        };
        let frame_expr = if slice_off == 0 {
            Expr::LocalGet(caller_frame_local)
        } else {
            Expr::Binary {
                op: BinaryOp::Add,
                lhs: Box::new(Expr::LocalGet(caller_frame_local)),
                rhs: Box::new(Expr::Convert {
                    from: Type::U64,
                    to: Type::Ptr,
                    val: Box::new(Expr::Const {
                        ty: Type::U64,
                        val: ConstVal::I64(i64::from(slice_off)),
                    }),
                }),
                ty: Type::Ptr,
            }
        };
        out.push(Op::LocalSet {
            idx: base + callee_frame_local,
            val: frame_expr,
        });
        1usize
    } else {
        0usize
    };

    let label_base = *next_label;
    let join = label_base + highest_label(&callee.func.body) + 1;
    *next_label = join + 1;
    let map = |l: LabelId| l + label_base;
    for o in callee.func.body.iter().skip(body_start) {
        let mut o = o.clone();
        if let Op::Return { vals } = &o {
            if let (Some(dst), Some(v)) = (dest, vals.first()) {
                let mut v = v.clone();
                visit_expr_mut(&mut v, &mut |x| match x {
                    Expr::LocalGet(i) => *i += base,
                    Expr::LocalTee { idx, .. } => *idx += base,
                    _ => {}
                });
                out.push(Op::LocalSet { idx: dst, val: v });
            }
            out.push(Op::Jmp { target: join });
            continue;
        }
        shift(&mut o, base);
        retarget(&mut o, &map);
        out.push(o);
    }
    out.push(Op::Label {
        id: join,
        params: vec![],
    });
}

/// Count direct call sites and address-taken / exported status for each function.
fn count_uses(m: &Module) -> (Vec<u32>, Vec<bool>) {
    let n = m.functions.len();
    let mut direct_calls = vec![0u32; n];
    let mut externally_ref = vec![false; n];
    for e in &m.exports {
        if e.kind == crate::module::ExportKind::Function && (e.index as usize) < n {
            externally_ref[e.index as usize] = true;
        }
    }
    if let Some(s) = m.start {
        if (s as usize) < n {
            externally_ref[s as usize] = true;
        }
    }
    for seg in &m.elements {
        for &fi in &seg.funcs {
            if (fi as usize) < n {
                externally_ref[fi as usize] = true;
            }
        }
    }
    for f in &m.functions {
        for o in &f.body {
            if let Op::Call { func_idx, .. } | Op::ReturnCall { func_idx, .. } = o {
                if (*func_idx as usize) < n {
                    direct_calls[*func_idx as usize] =
                        direct_calls[*func_idx as usize].saturating_add(1);
                }
            }
            for_each_expr_mut(&mut o.clone(), &mut |e| {
                visit_expr_mut(e, &mut |x| match x {
                    Expr::Call { func_idx, .. } => {
                        if (*func_idx as usize) < n {
                            direct_calls[*func_idx as usize] =
                                direct_calls[*func_idx as usize].saturating_add(1);
                        }
                    }
                    Expr::FuncAddr(func_idx) => {
                        if (*func_idx as usize) < n {
                            externally_ref[*func_idx as usize] = true;
                        }
                    }
                    _ => {}
                });
            });
        }
    }
    (direct_calls, externally_ref)
}

/// Inline every call to a small non-recursive function, once.
pub(crate) fn module(m: &mut Module) -> bool {
    let (direct_calls, externally_ref) = count_uses(m);
    let snapshot: Vec<Option<InlinableCallee>> = m
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| {
            if m.func_c_abi_sigs.iter().any(|&(fi, _)| fi as usize == i) {
                return None;
            }
            // Single-use private functions (e.g. direct function called only by its
            // entry wrapper) can inline up to MAX_SINGLE_CALL_BODY without code bloat.
            let budget = if direct_calls[i] <= 2 && !externally_ref[i] && m.functions.len() > 2 {
                MAX_SINGLE_CALL_BODY
            } else {
                MAX_BODY
            };
            inlinable(f, m, budget)
        })
        .collect();
    if snapshot.iter().all(|f| f.is_none()) {
        return false;
    }
    let mut changed = false;
    let pointer_bytes = m.target_layout.ptr_bytes;
    for caller in 0..m.functions.len() {
        let orig_frame = detect_frame_binding(&m.functions[caller], m);
        let mut caller_frame = orig_frame;
        let mut inlined = false;
        let mut locals: Vec<Type> = m.functions[caller]
            .params
            .iter()
            .chain(m.functions[caller].locals.iter())
            .copied()
            .collect();
        let mut next_label = highest_label(&m.functions[caller].body) + 1;
        let mut out: Vec<Op> = Vec::with_capacity(m.functions[caller].body.len());
        let caller_body = core::mem::take(&mut m.functions[caller].body);
        for op in caller_body {
            let can_grow = out.len() < MAX_CALLER_BODY;
            let expanded = if !can_grow {
                false
            } else {
                match &op {
                    Op::LocalSet {
                        idx,
                        val: Expr::Call { func_idx, args },
                    } => match snapshot.get(*func_idx as usize).and_then(|f| f.as_ref()) {
                        Some(callee)
                            if *func_idx as usize != caller
                                && callee.func.params.len() == args.len()
                                && callee.frame.map_or(true, |(_, cs)| {
                                    let cur = caller_frame.map_or(0, |(_, s)| round16(s));
                                    cur.saturating_add(round16(cs)) <= MAX_MERGED_FRAME
                                }) =>
                        {
                            expand(
                                callee,
                                args,
                                Some(*idx),
                                &mut caller_frame,
                                &mut locals,
                                &mut next_label,
                                pointer_bytes,
                                &mut out,
                            );
                            true
                        }
                        _ => false,
                    },
                    Op::Call { func_idx, args } => {
                        match snapshot.get(*func_idx as usize).and_then(|f| f.as_ref()) {
                            Some(callee)
                                if *func_idx as usize != caller
                                    && callee.func.params.len() == args.len()
                                    && callee.frame.map_or(true, |(_, cs)| {
                                        let cur = caller_frame.map_or(0, |(_, s)| round16(s));
                                        cur.saturating_add(round16(cs)) <= MAX_MERGED_FRAME
                                    }) =>
                            {
                                expand(
                                    callee,
                                    args,
                                    None,
                                    &mut caller_frame,
                                    &mut locals,
                                    &mut next_label,
                                    pointer_bytes,
                                    &mut out,
                                );
                                true
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                }
            };
            if expanded {
                inlined = true;
            } else {
                out.push(op);
            }
        }
        let params = m.functions[caller].params.len();
        if inlined {
            changed = true;
            // If the caller's frame grew or was newly created, update or prepend the leading binding.
            if let Some((frame_local, new_size)) = caller_frame {
                let changed_frame = match orig_frame {
                    Some((_, old_size)) => new_size != old_size,
                    None => true,
                };
                if changed_frame {
                    let gid = intern_frame_global(m, new_size);
                    let binding = Op::LocalSet {
                        idx: frame_local,
                        val: Expr::ExternGlobalAddr(gid),
                    };
                    if orig_frame.is_some() && !out.is_empty() {
                        out[0] = binding;
                    } else {
                        out.insert(0, binding);
                    }
                }
            }
            m.functions[caller].locals = locals.split_off(params);
        }
        m.functions[caller].body = out;
    }
    changed
}
