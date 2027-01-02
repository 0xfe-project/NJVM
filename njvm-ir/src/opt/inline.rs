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
//! are never active together, so they all take the same slice. A callee with
//! aggregates has one of its own, as slots shared by two types stay in memory.
//!
//! The callee itself stays defined: it may be exported, or its address may be
//! taken somewhere this pass does not look.

use alloc::boxed::Box;
use alloc::format;

use super::cfg;
use super::frame::{frame_binding, width};
use super::specialize::{is_worth_inlining, Specialized};
use crate::collections::{vec, Vec};
use crate::computed_goto::{for_each_expr, for_each_expr_mut, visit_expr, visit_expr_mut};
use crate::expr::Expr;
use crate::module::{
    AbiStructLayout, CallCSig, ExternFunc, ExternGlobal, Function, InlineHint, Module,
};
use crate::op::{LabelId, Op};
use crate::types::{AbiStructId, AbiType, BinaryOp, ConstVal, MemType, Type};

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
const MAX_CALLEE_FRAME: u32 = 1024;
const STACK_ALIGN: u32 = 16;
const MAX_COPIED_FIELDS: usize = 8;
const MAX_COPIED_BYTES: u32 = 64;
const MAX_SEPARATE_SLICES: u32 = 1024;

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
pub(super) struct InlinableCallee {
    pub(super) is_required: bool,
    aggregates: Option<AggregatePassing>,
    pub(super) func: Function,
    /// Optional leading `__wcc_frame_<size>` binding: `(frame_local_idx, size_bytes)`.
    frame: Option<(u32, u32)>,
    zeroed: Vec<u32>,
}

fn inlinable(
    f: &Function,
    m: &Module,
    limits: Limits,
    called_little: bool,
    is_required: bool,
) -> Option<InlinableCallee> {
    let (max_body, max_calling_body) = if is_required {
        (usize::MAX, usize::MAX)
    } else if called_little {
        (MAX_SINGLE_CALL_BODY, MAX_SINGLE_CALL_BODY)
    } else {
        (limits.body, limits.calling_body)
    };
    let has_many_params = f.params.len() > MAX_PARAMS && !is_required;
    if f.body.len() > max_body || has_many_params || f.results.len() > 1 {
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
    let calls_too_much =
        f.body.len() > max_calling_body || (repeats && !called_little && !is_required);
    if fixed_in_place || (calls && calls_too_much) {
        return None;
    }
    Some(InlinableCallee {
        aggregates: None,
        is_required,
        func: f.clone(),
        frame,
        zeroed: locals_that_may_be_read_unwritten(f),
    })
}

pub(super) fn highest_label(body: &[Op]) -> LabelId {
    let mut highest = 0;
    for o in body.iter() {
        if let Op::Label { id, .. } = o {
            highest = highest.max(*id);
        }
    }
    highest
}

pub(super) fn retarget(o: &mut Op, map: &dyn Fn(LabelId) -> LabelId) {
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
    renumber_locals(o, &|local| local + base);
}

pub(super) fn renumber_locals(o: &mut Op, renumbered: &dyn Fn(u32) -> u32) {
    for written in o.written_locals_mut().into_iter().flatten() {
        *written = renumbered(*written);
    }
    for_each_expr_mut(o, &mut |e| {
        visit_expr_mut(e, &mut |x| match x {
            Expr::LocalGet(i) => *i = renumbered(*i),
            Expr::LocalTee { idx, .. } => *idx = renumbered(*idx),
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

fn frame_address(frame: u32, offset: u32) -> Expr {
    if offset == 0 {
        return Expr::LocalGet(frame);
    }
    Expr::Binary {
        op: BinaryOp::Add,
        lhs: Box::new(Expr::LocalGet(frame)),
        rhs: Box::new(Expr::Convert {
            from: Type::U64,
            to: Type::Ptr,
            val: Box::new(Expr::Const {
                ty: Type::U64,
                val: ConstVal::I64(i64::from(offset)),
            }),
        }),
        ty: Type::Ptr,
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
        out.push(Op::LocalSet {
            idx: base + callee_frame_local,
            val: frame_address(caller_frame_local, slice_off),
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

struct AggregateCall<'a> {
    sig_idx: u32,
    callee: usize,
    args: &'a [Expr],
    sret_dst: Option<&'a Expr>,
    ret_local: Option<u32>,
}

impl<'a> AggregateCall<'a> {
    fn of(o: &'a Op) -> Option<Self> {
        match o {
            Op::CallCIndirect {
                sig_idx,
                callee: Expr::FuncAddr(callee),
                args,
                sret_dst,
                ret_local,
            } => Some(AggregateCall {
                sig_idx: *sig_idx,
                callee: *callee as usize,
                args,
                sret_dst: sret_dst.as_ref(),
                ret_local: *ret_local,
            }),
            _ => None,
        }
    }
}

#[derive(Clone)]
struct AggregateCopy {
    size: u32,
    fields: Option<Vec<(u32, MemType)>>,
}

impl AggregateCopy {
    fn of(m: &Module, id: AbiStructId) -> Option<Self> {
        let layout = m.abi_structs.get(id.0 as usize)?;
        let copy = AggregateCopy {
            size: layout.size,
            fields: fields_without_holes(layout),
        };
        let is_short = copy.fields.is_some() || (1..=MAX_COPIED_BYTES).contains(&copy.size);
        is_short.then_some(copy)
    }

    fn emit(&self, dest: &Expr, src: &Expr, out: &mut Vec<Op>) {
        let Some(fields) = &self.fields else {
            out.push(Op::MemoryCopy {
                dest: dest.clone(),
                src: src.clone(),
                len: Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(self.size as i32),
                },
            });
            return;
        };
        out.extend(fields.iter().map(|&(offset, ty)| Op::Store {
            ty,
            ptr: dest.clone(),
            val: Expr::Load {
                ty,
                ptr: Box::new(src.clone()),
                offset,
                align: 1,
            },
            offset,
            align: 1,
        }));
    }
}

fn fields_without_holes(layout: &AbiStructLayout) -> Option<Vec<(u32, MemType)>> {
    let mut fields = Vec::new();
    let mut end = 0u32;
    for field in layout.fields.iter() {
        let ty = memory_type(field.ty)?;
        let size = width(ty) as u32;
        if field.offset != end.next_multiple_of(size) {
            return None;
        }
        fields.push((field.offset, ty));
        end = field.offset + size;
    }
    let is_whole = end > 0 && end.next_multiple_of(layout.align.max(1)) == layout.size;
    (is_whole && fields.len() <= MAX_COPIED_FIELDS).then_some(fields)
}

fn memory_type(ty: AbiType) -> Option<MemType> {
    Some(match ty {
        AbiType::I8 => MemType::I8,
        AbiType::U8 => MemType::U8,
        AbiType::I16 => MemType::I16,
        AbiType::U16 => MemType::U16,
        AbiType::I32 | AbiType::U32 => MemType::I32,
        AbiType::I64 | AbiType::U64 => MemType::I64,
        AbiType::F32 => MemType::F32,
        AbiType::F64 => MemType::F64,
        AbiType::Ptr => MemType::Ptr,
        AbiType::V128 => MemType::V128,
        AbiType::Void | AbiType::Struct(_) => return None,
    })
}

#[derive(Clone)]
struct AggregatePassing {
    sig: CallCSig,
    result: Option<AggregateCopy>,
    params: Vec<Option<AggregateCopy>>,
}

impl AggregatePassing {
    fn of(m: &Module, f: &Function, sig: u32) -> Option<Self> {
        let sig = m.call_c_sigs.get(sig as usize)?;
        let copy = |ty: &AbiType| match ty {
            AbiType::Struct(id) => AggregateCopy::of(m, *id).map(Some),
            _ => Some(None),
        };
        let result = copy(&sig.ret)?;
        let params = sig.params.iter().map(copy).collect::<Option<Vec<_>>>()?;
        let hidden = result.is_some().then_some(Type::Ptr);
        let declared = sig
            .params
            .iter()
            .map(|ty| ty.to_ir_type().unwrap_or(Type::Ptr));
        let is_expected = hidden
            .into_iter()
            .chain(declared)
            .eq(f.params.iter().copied())
            && sig
                .ret
                .to_ir_type()
                .into_iter()
                .eq(f.results.iter().copied())
            && !f.body.iter().any(Op::is_return_call);
        is_expected.then(|| AggregatePassing {
            sig: sig.clone(),
            result,
            params,
        })
    }

    fn staged_bytes(&self) -> u32 {
        let copies = self.result.iter().chain(self.params.iter().flatten());
        copies.map(|copy| round16(copy.size)).sum()
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_aggregate_call(
    callee: &InlinableCallee,
    passing: &AggregatePassing,
    call: AggregateCall,
    caller_frame: &mut Option<(u32, u32)>,
    slice_off: u32,
    locals: &mut Vec<Type>,
    next_label: &mut LabelId,
    pointer_bytes: u8,
    out: &mut Vec<Op>,
) {
    let mut name = |ty: Type, val: &Expr| {
        locals.push(ty);
        let idx = locals.len() as u32 - 1;
        out.push(Op::LocalSet {
            idx,
            val: val.clone(),
        });
        Expr::LocalGet(idx)
    };
    let destination = call.sret_dst.map(|dst| name(Type::Ptr, dst));
    let hidden = usize::from(destination.is_some());
    let given: Vec<Expr> = callee.func.params[hidden..]
        .iter()
        .zip(call.args)
        .map(|(ty, arg)| name(*ty, arg))
        .collect();

    let callee_frame = callee.frame.map_or(0, |(_, size)| round16(size));
    let mut next_staged = slice_off + callee_frame;
    let (frame_local, frame_size) = caller_frame.get_or_insert_with(|| {
        locals.push(Type::Ptr);
        (locals.len() as u32 - 1, 0)
    });
    *frame_size = (*frame_size).max(next_staged + passing.staged_bytes());
    let frame_local = *frame_local;
    let mut stage = |copy: &AggregateCopy| {
        let address = frame_address(frame_local, next_staged);
        next_staged += round16(copy.size);
        address
    };
    let staged_result = passing.result.as_ref().map(&mut stage);
    let mut passed: Vec<Expr> = staged_result.iter().cloned().collect();
    for (given, copy) in given.into_iter().zip(&passing.params) {
        passed.push(match copy {
            Some(copy) => {
                let own = stage(copy);
                copy.emit(&own, &given, out);
                own
            }
            None => given,
        });
    }

    expand(
        callee,
        &passed,
        call.ret_local
            .map_or(Destination::Nowhere, Destination::Local),
        caller_frame,
        slice_off,
        locals,
        next_label,
        pointer_bytes,
        out,
    );
    if let (Some(copy), Some(destination), Some(staged)) =
        (&passing.result, destination, staged_result)
    {
        copy.emit(&destination, &staged, out);
    }
}

struct Slices {
    start: u32,
    end: u32,
    of_callee: Vec<(usize, u32)>,
}

impl InlinableCallee {
    pub(super) fn passes_aggregates(&self) -> bool {
        self.aggregates.is_some()
    }
}

impl Slices {
    fn from(start: u32) -> Self {
        Slices {
            start,
            end: start,
            of_callee: Vec::new(),
        }
    }

    fn offset_for(&mut self, callee: usize, bytes: u32) -> u32 {
        if let Some((_, offset)) = self.of_callee.iter().find(|(known, _)| *known == callee) {
            return *offset;
        }
        let end = self.end.saturating_add(bytes);
        if end - self.start > MAX_SEPARATE_SLICES {
            return self.start;
        }
        self.of_callee.push((callee, self.end));
        core::mem::replace(&mut self.end, end)
    }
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
            let mut called = AggregateCall::of(o).map(|call| call.callee);
            if let Some(calls) = called.and_then(|callee| direct_calls.get_mut(callee)) {
                *calls = calls.saturating_add(1);
            }
            for_each_expr(o, &mut |e| {
                visit_expr(e, &mut |x| match x {
                    Expr::FuncAddr(func_idx) if called == Some(*func_idx as usize) => {
                        called = None;
                    }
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
                called.extend(AggregateCall::of(o).map(|call| call.callee));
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
        if let Some(call) = AggregateCall::of(o) {
            let passing = candidates
                .get(call.callee)
                .and_then(Option::as_ref)
                .and_then(|candidate| candidate.aggregates.as_ref());
            return call.callee != caller
                && passing.is_some_and(|passing| {
                    m.call_c_sigs.get(call.sig_idx as usize) == Some(&passing.sig)
                });
        }
        call_site(o).is_some_and(|(callee, args, destination)| {
            callee != caller
                && candidates
                    .get(callee)
                    .and_then(Option::as_ref)
                    .is_some_and(|candidate| {
                        candidate.aggregates.is_none()
                            && candidate.func.params.len() == args.len()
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
    let mut slices = Slices::from(slice_off);
    let f = &mut m.functions[caller];
    let params = f.params.len();
    let mut locals: Vec<Type> = f.params.iter().chain(f.locals.iter()).copied().collect();
    let mut next_label = highest_label(&f.body) + 1;
    let mut out: Vec<Op> = Vec::with_capacity(f.body.len());
    for (op, expanded) in core::mem::take(&mut f.body).into_iter().zip(expanded_at) {
        let is_required = || {
            let callee = AggregateCall::of(&op)
                .map(|call| call.callee)
                .or_else(|| call_site(&op).map(|(callee, ..)| callee));
            callee
                .and_then(|callee| candidates[callee].as_ref())
                .is_some_and(|candidate| candidate.is_required)
        };
        let expanded = expanded && (out.len() < MAX_CALLER_BODY || is_required());
        if let Some(call) = AggregateCall::of(&op).filter(|_| expanded) {
            let callee = candidates[call.callee].as_ref();
            let passing = callee.and_then(|callee| callee.aggregates.as_ref());
            if let (Some(callee), Some(passing)) = (callee, passing) {
                let own_frame = callee.frame.map_or(0, |(_, size)| round16(size));
                let added = own_frame.saturating_add(passing.staged_bytes());
                let own_slice = slices.offset_for(call.callee, added);
                if added <= MAX_CALLEE_FRAME && own_slice.saturating_add(added) <= MAX_MERGED_FRAME
                {
                    expand_aggregate_call(
                        callee,
                        passing,
                        call,
                        &mut frame,
                        own_slice,
                        &mut locals,
                        &mut next_label,
                        m.target_layout.ptr_bytes,
                        &mut out,
                    );
                    continue;
                }
            }
        }
        let site = call_site(&op).filter(|_| expanded);
        let callee = site.and_then(|(callee, ..)| candidates[callee].as_ref());
        let frame_fits = callee.is_some_and(|callee| {
            callee.frame.map_or(true, |(_, size)| {
                size <= MAX_CALLEE_FRAME
                    && slice_off.saturating_add(round16(size)) <= MAX_MERGED_FRAME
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

pub(crate) type Simplify<'a> = &'a dyn Fn(&mut Function, &[ExternGlobal], &[ExternFunc]);

pub(crate) fn module(m: &mut Module, limits: Limits, simplify: Simplify) -> bool {
    let (direct_calls, externally_ref) = count_uses(m);
    let mut declared_sigs = vec![None; m.functions.len()];
    for &(f, sig) in m.func_c_abi_sigs.iter() {
        if let Some(declared) = declared_sigs.get_mut(f as usize) {
            *declared = Some(sig);
        }
    }
    let replaceable = m.functions_the_linker_may_replace();
    let mut hints = vec![None; m.functions.len()];
    for &(f, hint) in m.inline_hints.iter() {
        if let Some(known) = hints.get_mut(f as usize) {
            *known = Some(hint);
        }
    }
    let candidate = |m: &Module, i: usize| {
        if direct_calls[i] == 0 || replaceable[i] || hints[i] == Some(InlineHint::Never) {
            return None;
        }
        let f = &m.functions[i];
        let aggregates = match declared_sigs[i] {
            Some(sig) => Some(AggregatePassing::of(m, f, sig)?),
            None => None,
        };
        let called_little = direct_calls[i] <= 2 && !externally_ref[i] && m.functions.len() > 2;
        let is_required = hints[i] == Some(InlineHint::Always);
        let callee = inlinable(f, m, limits, called_little, is_required)?;
        Some(InlinableCallee {
            aggregates,
            ..callee
        })
    };
    let mut candidates: Vec<Option<InlinableCallee>> =
        (0..m.functions.len()).map(|i| candidate(m, i)).collect();
    let mut changed = false;
    let mut specialized = Specialized::new(m);
    for caller in callees_first(m) {
        for made in specialized.calls_in(m, caller, &candidates, simplify) {
            let f = &m.functions[made];
            let inlined = is_worth_inlining(f).then(|| inlinable(f, m, limits, false, true));
            candidates.push(inlined.flatten());
        }
        if expand_calls(m, caller, &candidates) {
            changed = true;
            if candidates[caller].is_some() {
                simplify(&mut m.functions[caller], &m.extern_globals, &m.extern_funcs);
            }
            candidates[caller] = candidate(m, caller);
        }
    }
    changed
}
