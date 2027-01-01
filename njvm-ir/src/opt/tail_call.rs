//! Tail-call recognition on flat NJVM-IR functions.
//!
//! Rewrites direct local calls in tail position into `Op::ReturnCall`,
//! including calls whose result is copied (optionally through a lossless
//! integer conversion produced by frame-slot promotion) and returned directly,
//! via a shared return block, or by falling through into a return label.
//! Functions with a live stack frame (`__wcc_frame_*`), structured control
//! flow, `setjmp`/indirect-goto, or incompatible C-ABI signatures are left
//! untouched.

use super::cfg;
use crate::collections::Vec;
use crate::computed_goto::{for_each_expr, visit_expr};
use crate::expr::Expr;
use crate::module::{ExternGlobal, Function, ImportKind, Module};
use crate::op::{LabelId, Op};
use crate::types::{AbiType, Type};

fn int_bits(ty: Type) -> Option<u8> {
    match ty {
        Type::I8 | Type::U8 => Some(8),
        Type::I16 | Type::U16 => Some(16),
        Type::I32 | Type::U32 => Some(32),
        Type::I64 | Type::U64 => Some(64),
        _ => None,
    }
}

/// Returns the source local if `e` is either `LocalGet(l)` or a lossless
/// integer conversion `Convert { from, to, LocalGet(l) }` where `from` and
/// `to` are at least as wide as `ret_ty`.
fn extract_local_view(e: &Expr, ret_ty: Type) -> Option<u32> {
    match e {
        Expr::LocalGet(idx) => Some(*idx),
        Expr::Convert { from, to, val } => {
            let Expr::LocalGet(idx) = val.as_ref() else {
                return None;
            };
            let want = int_bits(ret_ty)?;
            let from_bits = int_bits(*from)?;
            let to_bits = int_bits(*to)?;
            (from_bits >= want && to_bits >= want).then_some(*idx)
        }
        _ => None,
    }
}

fn has_live_frame(f: &Function, extern_globals: &[ExternGlobal]) -> bool {
    let mut found = false;
    for op in &f.body {
        for_each_expr(op, &mut |e| {
            visit_expr(e, &mut |x| {
                if let Expr::ExternGlobalAddr(gid) = x {
                    if extern_globals
                        .get(*gid as usize)
                        .is_some_and(|g| g.name.starts_with("__wcc_frame_"))
                    {
                        found = true;
                    }
                }
            });
        });
        if found {
            return true;
        }
    }
    false
}

fn has_c_abi_aggregates(m: &Module, defined_idx: u32) -> bool {
    m.func_c_abi_sigs
        .iter()
        .find(|&&(f, _)| f == defined_idx)
        .and_then(|&(_, sig)| m.call_c_sigs.get(sig as usize))
        .is_some_and(|sig| {
            sig.fixed_args.is_some()
                || sig
                    .params
                    .iter()
                    .chain([&sig.ret])
                    .any(|ty| matches!(ty, AbiType::Struct(_)))
        })
}

fn can_tail_call(m: &Module, imported_funcs: u32, caller_defined: u32, callee_idx: u32) -> bool {
    let Some(callee_defined) = callee_idx.checked_sub(imported_funcs) else {
        return false;
    };
    let Some(callee) = m.functions.get(callee_defined as usize) else {
        return false;
    };
    let caller = &m.functions[caller_defined as usize];
    if caller.results != callee.results {
        return false;
    }
    if has_c_abi_aggregates(m, caller_defined) || has_c_abi_aggregates(m, callee_defined) {
        return false;
    }
    if callee.params.contains(&Type::V128) {
        return false;
    }
    // Guarantee outgoing stack argument area <= caller's across SysV, Win64, and AAPCS64.
    if callee.params.len() > 4 && callee.params != caller.params {
        return false;
    }
    true
}

#[derive(Clone, Copy)]
enum RetBlock {
    Void,
    Local(u32),
}

fn collect_return_blocks(f: &Function) -> Vec<(LabelId, RetBlock)> {
    let mut out = Vec::new();
    let blocks = cfg::split(&f.body);
    for b in blocks {
        let Some(label) = b.label else {
            continue;
        };
        if b.end - b.start != 1 {
            continue;
        }
        if let Op::Return { vals } = &f.body[b.start] {
            match (f.results.as_slice(), vals.as_slice()) {
                ([], []) => out.push((label, RetBlock::Void)),
                ([ret_ty], [expr]) => {
                    if let Some(src) = extract_local_view(expr, *ret_ty) {
                        out.push((label, RetBlock::Local(src)));
                    }
                }
                _ => {}
            }
        }
    }
    out
}

fn lookup_ret_block(ret_blocks: &[(LabelId, RetBlock)], target: LabelId) -> Option<RetBlock> {
    ret_blocks
        .iter()
        .find(|(id, _)| *id == target)
        .map(|(_, kind)| *kind)
}

/// Advances past any parameterless fallthrough labels starting at `pos`.
/// Returns `(index, crossed_label)`.
fn next_non_label(body: &[Op], mut pos: usize) -> Option<(usize, bool)> {
    let mut crossed = false;
    while let Some(op) = body.get(pos) {
        if let Op::Label { params, .. } = op {
            if !params.is_empty() {
                return None;
            }
            crossed = true;
            pos += 1;
        } else {
            return Some((pos, crossed));
        }
    }
    None
}

fn returns_local(
    op: &Op,
    want_local: u32,
    ret_ty: Type,
    ret_blocks: &[(LabelId, RetBlock)],
) -> bool {
    match op {
        Op::Return { vals } if vals.len() == 1 => {
            extract_local_view(&vals[0], ret_ty) == Some(want_local)
        }
        Op::Jmp { target } => matches!(
            lookup_ret_block(ret_blocks, *target),
            Some(RetBlock::Local(r)) if r == want_local
        ),
        _ => false,
    }
}

fn returns_void(op: &Op, ret_blocks: &[(LabelId, RetBlock)]) -> bool {
    match op {
        Op::Return { vals } => vals.is_empty(),
        Op::Jmp { target } => matches!(lookup_ret_block(ret_blocks, *target), Some(RetBlock::Void)),
        _ => false,
    }
}

pub(crate) fn module(m: &mut Module) -> bool {
    if !m.gpu_kernels.is_empty() {
        return false;
    }
    let imported_funcs = m
        .imports
        .iter()
        .filter(|i| matches!(i.kind, ImportKind::Function(_)))
        .count() as u32;

    let mut changed = false;
    let func_count = m.functions.len();
    for caller_idx in 0..func_count {
        let eligible = {
            let f = &m.functions[caller_idx];
            cfg::is_flat(&f.body)
                && !f.body.iter().any(|o| {
                    matches!(
                        o,
                        Op::Setjmp { .. }
                            | Op::GotoIndirect { .. }
                            | Op::Alloca { .. }
                            | Op::StackSave { .. }
                            | Op::StackRestore { .. }
                    )
                })
                && !has_live_frame(f, &m.extern_globals)
        };
        if !eligible {
            continue;
        }

        let ret_blocks = collect_return_blocks(&m.functions[caller_idx]);
        let ret_ty = m.functions[caller_idx].results.first().copied();

        // Each entry is (start_index, ops_consumed) to replace with Op::ReturnCall.
        let mut rewrites: Vec<(usize, usize)> = Vec::new();
        {
            let body = &m.functions[caller_idx].body;
            let mut i = 0;
            while i < body.len() {
                match &body[i] {
                    Op::Return { vals } if vals.len() == 1 => {
                        if let Expr::Call { func_idx, .. } = &vals[0] {
                            if can_tail_call(m, imported_funcs, caller_idx as u32, *func_idx) {
                                rewrites.push((i, 1));
                                i += 1;
                                continue;
                            }
                        }
                    }
                    Op::LocalSet {
                        idx,
                        val: Expr::Call { func_idx, .. },
                    } => {
                        if let Some(rty) = ret_ty {
                            if can_tail_call(m, imported_funcs, caller_idx as u32, *func_idx) {
                                if let Some((next_idx, crossed)) = next_non_label(body, i + 1) {
                                    if returns_local(&body[next_idx], *idx, rty, &ret_blocks) {
                                        let consumed = if crossed { 1 } else { 2 };
                                        rewrites.push((i, consumed));
                                        i += consumed;
                                        continue;
                                    }
                                }
                                if let Some(Op::LocalSet { idx: dst, val }) = body.get(i + 1) {
                                    if extract_local_view(val, rty) == Some(*idx) {
                                        if let Some((after_idx, crossed)) =
                                            next_non_label(body, i + 2)
                                        {
                                            if returns_local(
                                                &body[after_idx],
                                                *dst,
                                                rty,
                                                &ret_blocks,
                                            ) {
                                                let consumed = if crossed { 2 } else { 3 };
                                                rewrites.push((i, consumed));
                                                i += consumed;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Op::Call { func_idx, .. } => {
                        if ret_ty.is_none()
                            && can_tail_call(m, imported_funcs, caller_idx as u32, *func_idx)
                        {
                            if let Some((next_idx, crossed)) = next_non_label(body, i + 1) {
                                if returns_void(&body[next_idx], &ret_blocks) {
                                    let consumed = if crossed { 1 } else { 2 };
                                    rewrites.push((i, consumed));
                                    i += consumed;
                                    continue;
                                }
                            }
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }

        if rewrites.is_empty() {
            continue;
        }

        changed = true;
        let body = &mut m.functions[caller_idx].body;
        let mut out = Vec::with_capacity(body.len());
        let mut rw_iter = rewrites.into_iter().peekable();
        let mut iter = core::mem::take(body).into_iter().enumerate();
        while let Some((i, op)) = iter.next() {
            if rw_iter.peek().is_some_and(|&(pos, _)| pos == i) {
                let (_, consumed) = rw_iter.next().unwrap();
                for _ in 1..consumed {
                    let _ = iter.next();
                }
                let tail_op = match op {
                    Op::Return { mut vals } => match vals.pop().unwrap() {
                        Expr::Call { func_idx, args } => Op::ReturnCall { func_idx, args },
                        _ => unreachable!(),
                    },
                    Op::LocalSet {
                        val: Expr::Call { func_idx, args },
                        ..
                    } => Op::ReturnCall { func_idx, args },
                    Op::Call { func_idx, args } => Op::ReturnCall { func_idx, args },
                    _ => unreachable!(),
                };
                out.push(tail_op);
            } else {
                out.push(op);
            }
        }
        *body = out;
        cfg::simplify(body);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collections::vec;
    use crate::module::ExternGlobal;
    use crate::opt::{optimize_module, Level};
    use crate::types::{BinaryOp, ConstVal};
    use alloc::boxed::Box;

    #[test]
    fn rewrites_tail_recursive_local_call() {
        let mut m = Module::new();
        let mut f = Function::new(vec![Type::U64, Type::U64], vec![Type::U64], vec![Type::U64]);
        f.body = vec![
            Op::JmpIf {
                cond: Expr::Binary {
                    op: BinaryOp::Eq,
                    lhs: Box::new(Expr::LocalGet(0)),
                    rhs: Box::new(Expr::Const {
                        ty: Type::U64,
                        val: ConstVal::I64(0),
                    }),
                    ty: Type::U64,
                },
                target: 1,
            },
            Op::LocalSet {
                idx: 2,
                val: Expr::Call {
                    func_idx: 0,
                    args: vec![
                        Expr::Binary {
                            op: BinaryOp::Sub,
                            lhs: Box::new(Expr::LocalGet(0)),
                            rhs: Box::new(Expr::Const {
                                ty: Type::U64,
                                val: ConstVal::I64(1),
                            }),
                            ty: Type::U64,
                        },
                        Expr::Binary {
                            op: BinaryOp::Add,
                            lhs: Box::new(Expr::LocalGet(1)),
                            rhs: Box::new(Expr::LocalGet(0)),
                            ty: Type::U64,
                        },
                    ],
                },
            },
            Op::Return {
                vals: vec![Expr::LocalGet(2)],
            },
            Op::Label {
                id: 1,
                params: vec![],
            },
            Op::Return {
                vals: vec![Expr::LocalGet(1)],
            },
        ];
        m.functions.push(f);
        assert!(optimize_module(&mut m, Level::O1));
        assert!(m.functions[0]
            .body
            .iter()
            .any(|o| matches!(o, Op::ReturnCall { func_idx: 0, .. })));
        crate::verify_module(&m).unwrap();
    }

    #[test]
    fn rewrites_tail_call_falling_through_into_shared_return_label() {
        let mut m = Module::new();
        let mut f = Function::new(
            vec![Type::U64, Type::U64],
            vec![Type::U64],
            vec![Type::U64, Type::I64],
        );
        f.body = vec![
            Op::JmpIf {
                cond: Expr::Binary {
                    op: BinaryOp::Eq,
                    lhs: Box::new(Expr::LocalGet(0)),
                    rhs: Box::new(Expr::Const {
                        ty: Type::U64,
                        val: ConstVal::I64(0),
                    }),
                    ty: Type::U64,
                },
                target: 1,
            },
            Op::Jmp { target: 2 },
            Op::Label {
                id: 1,
                params: vec![],
            },
            Op::LocalSet {
                idx: 3,
                val: Expr::Convert {
                    from: Type::U64,
                    to: Type::I64,
                    val: Box::new(Expr::LocalGet(1)),
                },
            },
            Op::Jmp { target: 3 },
            Op::Label {
                id: 2,
                params: vec![],
            },
            Op::LocalSet {
                idx: 2,
                val: Expr::Call {
                    func_idx: 0,
                    args: vec![
                        Expr::Binary {
                            op: BinaryOp::Sub,
                            lhs: Box::new(Expr::LocalGet(0)),
                            rhs: Box::new(Expr::Const {
                                ty: Type::U64,
                                val: ConstVal::I64(1),
                            }),
                            ty: Type::U64,
                        },
                        Expr::LocalGet(1),
                    ],
                },
            },
            Op::LocalSet {
                idx: 3,
                val: Expr::Convert {
                    from: Type::U64,
                    to: Type::I64,
                    val: Box::new(Expr::LocalGet(2)),
                },
            },
            Op::Jmp { target: 3 },
            Op::Label {
                id: 3,
                params: vec![],
            },
            Op::Return {
                vals: vec![Expr::Convert {
                    from: Type::I64,
                    to: Type::U64,
                    val: Box::new(Expr::LocalGet(3)),
                }],
            },
        ];
        m.functions.push(f);
        assert!(optimize_module(&mut m, Level::O2));
        assert!(m.functions[0]
            .body
            .iter()
            .any(|o| matches!(o, Op::ReturnCall { func_idx: 0, .. })));
        // Label 3 must survive because label 1 still jumps to it.
        assert!(m.functions[0]
            .body
            .iter()
            .any(|o| matches!(o, Op::Label { id: 3, .. })));
        crate::verify_module(&m).unwrap();
    }

    #[test]
    fn skips_tail_call_when_frame_is_live() {
        let mut m = Module::new();
        m.extern_globals.push(ExternGlobal {
            name: "__wcc_frame_16".into(),
            ty: Type::Ptr,
            mutable: true,
            size: 16,
            align: 16,
        });
        let mut f = Function::new(vec![Type::Ptr], vec![Type::U64], vec![Type::Ptr, Type::U64]);
        f.body = vec![
            Op::LocalSet {
                idx: 1,
                val: Expr::ExternGlobalAddr(0),
            },
            Op::LocalSet {
                idx: 2,
                val: Expr::Call {
                    func_idx: 0,
                    args: vec![Expr::LocalGet(1)],
                },
            },
            Op::Return {
                vals: vec![Expr::LocalGet(2)],
            },
        ];
        m.functions.push(f);
        optimize_module(&mut m, Level::O2);
        assert!(!m.functions[0]
            .body
            .iter()
            .any(|o| matches!(o, Op::ReturnCall { .. })));
    }
}
