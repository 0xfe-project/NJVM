//! Inlining of small functions on NJVM-IR modules.
//!
//! Functions are visited callees first, and only the calls a function was
//! written with are expanded, so a call inside an expanded body stays a call
//! and recursion cannot make the pass run on.
//!
//! Callees with a leading per-call native stack frame (`__wcc_frame_<N>`) can
//! also be inlined: the callee's frame slice follows the caller's
//! `__wcc_frame_<M>` at a 16-byte-aligned offset and the callee's frame local
//! is initialized to `caller_frame + offset`. The calls expanded in a function
//! are never active together, so they all take the same slice.
//!
//! The callee itself stays defined: it may be exported, or its address may be
//! taken somewhere this pass does not look.

use alloc::boxed::Box;
use alloc::format;

use super::cfg;
use super::frame::frame_binding;
use crate::collections::{vec, Vec};
use crate::computed_goto::{for_each_expr, for_each_expr_mut, visit_expr, visit_expr_mut};
use crate::expr::Expr;
use crate::module::{ExternGlobal, Function, Module};
use crate::op::{LabelId, Op};
use crate::types::{BinaryOp, ConstVal, Type};

#[derive(Clone, Copy)]
pub(crate) struct Limits {
    body: usize,
    calling_body: usize,
}

impl Limits {
    pub(crate) const NO_LARGER_THAN_THE_CALL: Limits = Limits {
        body: 12,
        calling_body: 8,
    };
    pub(crate) const FASTER_THAN_THE_CALL: Limits = Limits {
        body: 64,
        calling_body: 40,
    };
}

const MAX_SINGLE_CALL_BODY: usize = 280;
const MAX_PARAMS: usize = 6;
const ALWAYS_IN_REGISTERS: usize = 4;
const MAX_CALLER_BODY: usize = 4096;
const MAX_MERGED_FRAME: u32 = 1 << 16;
const STACK_ALIGN: u32 = 16;

fn round16(n: u32) -> u32 {
    (n.saturating_add(15)) & !15
}

/// Finds or creates an `ExternGlobal` entry for `__wcc_frame_<size>`.
fn intern_frame_global(m: &mut Module, size: u32, align: u32) -> u32 {
    let aligned = round16(size.max(16));
    let name = format!("__wcc_frame_{aligned}");
    let is_same_frame =
        |g: &ExternGlobal| g.name == name && g.align.max(STACK_ALIGN) == align.max(STACK_ALIGN);
    if let Some(pos) = m.extern_globals.iter().position(is_same_frame) {
        return pos as u32;
    }
    let id = m.extern_globals.len() as u32;
    m.extern_globals.push(ExternGlobal {
        name,
        ty: Type::Ptr,
        mutable: true,
        size: aligned,
        align: align.max(STACK_ALIGN),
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

fn inlinable(
    f: &Function,
    m: &Module,
    limits: Limits,
    called_little: bool,
) -> Option<InlinableCallee> {
    let (max_body, max_calling_body) = if called_little {
        (MAX_SINGLE_CALL_BODY, MAX_SINGLE_CALL_BODY)
    } else {
        (limits.body, limits.calling_body)
    };
    if f.body.len() > max_body || f.params.len() > MAX_PARAMS || f.results.len() > 1 {
        return None;
    }
    let frame = frame_binding(f, &m.extern_globals)
        .filter(|frame| frame.align <= STACK_ALIGN)
        .map(|frame| (frame.local, frame.size));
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
    let mut calls = false;
    let mut repeats = false;
    let mut passed: Vec<LabelId> = Vec::new();
    let mut fixed_in_place = false;
    for o in f.body.iter() {
        fixed_in_place |= match o {
            Op::Label { params, .. } => !params.is_empty(),
            Op::Setjmp { .. }
            | Op::Longjmp { .. }
            | Op::Alloca { .. }
            | Op::StackSave { .. }
            | Op::StackRestore { .. } => true,
            _ => false,
        };
        let mut targets = Vec::new();
        cfg::push_targets(o, &mut targets);
        repeats |= targets.iter().any(|target| passed.contains(target));
        if let Op::Label { id, .. } = o {
            passed.push(*id);
        }
        calls |= o.is_return_call()
            || matches!(
                o,
                Op::Call { .. } | Op::CallIndirect { .. } | Op::CallCIndirect { .. }
            );
        for_each_expr(o, &mut |e| {
            visit_expr(e, &mut |x| {
                calls |= matches!(
                    x,
                    Expr::Call { .. } | Expr::CallIndirect { .. } | Expr::CallCIndirect { .. }
                );
            })
        });
    }
    let calls_too_much = f.body.len() > max_calling_body || (repeats && !called_little);
    if fixed_in_place || (calls && calls_too_much) {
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

#[derive(Clone, Copy)]
enum Destination {
    Local(u32),
    Nowhere,
    CallerResult,
}

fn finish_in_caller(leaving: Op, dst: Option<u32>) -> Option<Op> {
    match (leaving, dst) {
        (Op::Return { mut vals }, Some(idx)) => vals.pop().map(|val| Op::LocalSet { idx, val }),
        (Op::Return { mut vals }, None) => vals.pop().map(|val| Op::Drop { val }),
        (Op::ReturnCall { func_idx, args }, Some(idx)) => Some(Op::LocalSet {
            idx,
            val: Expr::Call { func_idx, args },
        }),
        (Op::ReturnCall { func_idx, args }, None) => Some(Op::Call { func_idx, args }),
        (Op::ReturnCallC { func_idx, args }, ret_local) => Some(Op::CallC {
            func_idx,
            sig_override: None,
            args,
            sret_dst: None,
            ret_local,
        }),
        (
            Op::ReturnCallCIndirect {
                sig_idx,
                callee,
                args,
            },
            ret_local,
        ) => Some(Op::CallCIndirect {
            sig_idx,
            callee,
            args,
            sret_dst: None,
            ret_local,
        }),
        (other, _) => Some(other),
    }
}

#[allow(clippy::too_many_arguments)]
fn expand(
    callee: &InlinableCallee,
    args: &[Expr],
    destination: Destination,
    caller_frame: &mut Option<(u32, u32)>,
    slice_off: u32,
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
        let (caller_frame_local, caller_size) = caller_frame.get_or_insert_with(|| {
            locals.push(Type::Ptr);
            (locals.len() as u32 - 1, 0)
        });
        let caller_frame_local = *caller_frame_local;
        *caller_size = (*caller_size).max(slice_off + round16(callee_size));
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
        shift(&mut o, base);
        retarget(&mut o, &map);
        match destination {
            Destination::Local(_) | Destination::Nowhere if o.leaves_function() => {
                let dst = match destination {
                    Destination::Local(dst) => Some(dst),
                    _ => None,
                };
                out.extend(finish_in_caller(o, dst));
                out.push(Op::Jmp { target: join });
            }
            _ => out.push(o),
        }
    }
    out.push(Op::Label {
        id: join,
        params: vec![],
    });
}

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
            for_each_expr(o, &mut |e| {
                visit_expr(e, &mut |x| match x {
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

fn callees_first(m: &Module) -> Vec<usize> {
    let callees: Vec<Vec<usize>> = m
        .functions
        .iter()
        .map(|f| {
            let mut called = Vec::new();
            for o in f.body.iter() {
                if let Op::Call { func_idx, .. } | Op::ReturnCall { func_idx, .. } = o {
                    called.push(*func_idx as usize);
                }
                for_each_expr(o, &mut |e| {
                    visit_expr(e, &mut |x| {
                        if let Expr::Call { func_idx, .. } = x {
                            called.push(*func_idx as usize);
                        }
                    })
                });
            }
            called
        })
        .collect();
    let mut order = Vec::with_capacity(callees.len());
    let mut visited = vec![false; callees.len()];
    for root in 0..callees.len() {
        if core::mem::replace(&mut visited[root], true) {
            continue;
        }
        let mut path = vec![(root, 0usize)];
        while let Some((f, next)) = path.last_mut() {
            let Some(&callee) = callees[*f].get(*next) else {
                order.push(*f);
                path.pop();
                continue;
            };
            *next += 1;
            if callee < visited.len() && !core::mem::replace(&mut visited[callee], true) {
                path.push((callee, 0));
            }
        }
    }
    order
}

fn call_site(o: &Op) -> Option<(usize, &[Expr], Destination)> {
    match o {
        Op::LocalSet {
            idx,
            val: Expr::Call { func_idx, args },
        } => Some((*func_idx as usize, args, Destination::Local(*idx))),
        Op::Call { func_idx, args }
        | Op::Drop {
            val: Expr::Call { func_idx, args },
        } => Some((*func_idx as usize, args, Destination::Nowhere)),
        Op::ReturnCall { func_idx, args } => {
            Some((*func_idx as usize, args, Destination::CallerResult))
        }
        Op::Return { vals } => match vals.as_slice() {
            [Expr::Call { func_idx, args }] => {
                Some((*func_idx as usize, args, Destination::CallerResult))
            }
            _ => None,
        },
        _ => None,
    }
}

fn tail_calls_fit(callee: &Function, caller: &Function) -> bool {
    callee.body.iter().all(|o| match o {
        Op::ReturnCall { args, .. }
        | Op::ReturnCallC { args, .. }
        | Op::ReturnCallCIndirect { args, .. } => {
            args.len() <= ALWAYS_IN_REGISTERS || callee.params.len() <= caller.params.len()
        }
        _ => true,
    })
}

fn expand_calls(m: &mut Module, caller: usize, candidates: &[Option<InlinableCallee>]) -> bool {
    let is_expanded = |o: &Op| {
        call_site(o).is_some_and(|(callee, args, destination)| {
            callee != caller
                && candidates
                    .get(callee)
                    .and_then(Option::as_ref)
                    .is_some_and(|candidate| {
                        candidate.func.params.len() == args.len()
                            && (!matches!(destination, Destination::CallerResult)
                                || tail_calls_fit(&candidate.func, &m.functions[caller]))
                    })
        })
    };
    if !m.functions[caller].body.iter().any(is_expanded) {
        return false;
    }
    let expanded_at: Vec<bool> = m.functions[caller].body.iter().map(is_expanded).collect();
    let binding = frame_binding(&m.functions[caller], &m.extern_globals);
    let frame_align = binding.as_ref().map_or(STACK_ALIGN, |frame| frame.align);
    let bound_frame = binding.map(|frame| (frame.local, frame.size));
    let mut frame = bound_frame;
    let slice_off = bound_frame.map_or(0, |(_, size)| round16(size));
    let f = &mut m.functions[caller];
    let params = f.params.len();
    let mut locals: Vec<Type> = f.params.iter().chain(f.locals.iter()).copied().collect();
    let mut next_label = highest_label(&f.body) + 1;
    let mut out: Vec<Op> = Vec::with_capacity(f.body.len());
    for (op, expanded) in core::mem::take(&mut f.body).into_iter().zip(expanded_at) {
        let site = call_site(&op).filter(|_| expanded && out.len() < MAX_CALLER_BODY);
        let callee = site.and_then(|(callee, ..)| candidates[callee].as_ref());
        let frame_fits = callee.is_some_and(|callee| {
            callee.frame.map_or(true, |(_, size)| {
                slice_off.saturating_add(round16(size)) <= MAX_MERGED_FRAME
            })
        });
        match (site, callee) {
            (Some((_, args, destination)), Some(callee)) if frame_fits => expand(
                callee,
                args,
                destination,
                &mut frame,
                slice_off,
                &mut locals,
                &mut next_label,
                m.target_layout.ptr_bytes,
                &mut out,
            ),
            _ => out.push(op),
        }
    }
    f.locals = locals.split_off(params);
    f.body = out;
    if let Some((local, size)) = frame.filter(|_| frame != bound_frame) {
        let binding = Op::LocalSet {
            idx: local,
            val: Expr::ExternGlobalAddr(intern_frame_global(m, size, frame_align)),
        };
        let body = &mut m.functions[caller].body;
        if bound_frame.is_some() {
            body[0] = binding;
        } else {
            body.insert(0, binding);
        }
    }
    true
}

pub(crate) fn module(m: &mut Module, limits: Limits) -> bool {
    let (direct_calls, externally_ref) = count_uses(m);
    let mut passes_aggregates = vec![false; m.functions.len()];
    for &(f, _) in m.func_c_abi_sigs.iter() {
        if let Some(passes) = passes_aggregates.get_mut(f as usize) {
            *passes = true;
        }
    }
    let candidate = |m: &Module, i: usize| {
        if passes_aggregates[i] || direct_calls[i] == 0 {
            return None;
        }
        let called_little = direct_calls[i] <= 2 && !externally_ref[i] && m.functions.len() > 2;
        inlinable(&m.functions[i], m, limits, called_little)
    };
    let mut candidates: Vec<Option<InlinableCallee>> =
        (0..m.functions.len()).map(|i| candidate(m, i)).collect();
    let mut changed = false;
    for caller in callees_first(m) {
        if expand_calls(m, caller, &candidates) {
            changed = true;
            candidates[caller] = candidate(m, caller);
        }
    }
    changed
}
