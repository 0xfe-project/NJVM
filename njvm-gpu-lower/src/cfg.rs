//! CFG flattening, call-graph analysis, irreducibility detection, and barrier analysis.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use njvm_ir::{Expr, Function, GpuBarrierKind, GpuScope, LabelId, Module, Op, Type};

/// A flattened basic block inside one NJVM-IR function.
#[derive(Clone, Debug)]
pub struct BasicBlock {
    pub id: u32,
    /// Straight-line statements (no branches, no calls, no barriers).
    pub ops: Vec<FlatOp>,
    pub term: Terminator,
}

/// Straight-line operation inside a flattened basic block.
#[derive(Clone, Debug)]
pub enum FlatOp {
    Nop,
    Drop(Expr),
    LocalSet {
        idx: u32,
        val: Expr,
    },
    GlobalSet {
        idx: u32,
        val: Expr,
    },
    Store {
        ty: njvm_ir::MemType,
        ptr: Expr,
        val: Expr,
        offset: u32,
        align: u32,
    },
    VolatileLoad {
        ptr: Expr,
        ty: njvm_ir::MemType,
        dst: u32,
    },
    VolatileStore {
        ptr: Expr,
        ty: njvm_ir::MemType,
        val: Expr,
    },
    Atomic {
        op: njvm_ir::AtomicOp,
        width: u8,
        offset: u32,
        ptr: Option<Expr>,
        val: Option<Expr>,
        replacement: Option<Expr>,
        dest: Option<u32>,
    },
}

/// Block terminator.
#[derive(Clone, Debug)]
pub enum Terminator {
    Jump(u32),
    Branch {
        cond: Expr,
        then_bb: u32,
        else_bb: u32,
    },
    BrTable {
        index: Expr,
        targets: Vec<u32>,
        default: u32,
    },
    Call {
        func_idx: u32,
        args: Vec<Expr>,
        ret_local: Option<u32>,
        cont_bb: u32,
    },
    CallIndirect {
        callee: Expr,
        args: Vec<Expr>,
        ret_local: Option<u32>,
        cont_bb: u32,
    },
    Barrier {
        kind: GpuBarrierKind,
        scope: GpuScope,
        cont_bb: u32,
    },
    Return(Option<Expr>),
    Unreachable,
}

/// Flattened CFG of a single function.
#[derive(Clone, Debug)]
pub struct FlatFunction {
    pub func_idx: u32,
    pub params: Vec<Type>,
    pub results: Vec<Type>,
    /// All locals = params ++ original locals ++ synthetic temps.
    pub local_types: Vec<Type>,
    pub blocks: Vec<BasicBlock>,
    pub entry_bb: u32,
    pub is_irreducible: bool,
    pub has_barriers: bool,
    pub has_divergent_barriers: bool,
}

struct FlattenCtx<'a> {
    module: &'a Module,
    local_types: Vec<Type>,
    blocks: Vec<BasicBlock>,
    cur_bb: u32,
    cur_ops: Vec<FlatOp>,
    cur_terminated: bool,
    label_to_bb: HashMap<LabelId, u32>,
    has_barriers: bool,
}

impl<'a> FlattenCtx<'a> {
    fn new(module: &'a Module, func: &Function) -> Self {
        let mut local_types = Vec::with_capacity(func.params.len() + func.locals.len());
        local_types.extend_from_slice(&func.params);
        local_types.extend_from_slice(&func.locals);
        let mut ctx = Self {
            module,
            local_types,
            blocks: Vec::new(),
            cur_bb: 0,
            cur_ops: Vec::new(),
            cur_terminated: false,
            label_to_bb: HashMap::new(),
            has_barriers: false,
        };
        let entry = ctx.alloc_bb();
        ctx.cur_bb = entry;
        ctx
    }

    fn alloc_bb(&mut self) -> u32 {
        let id = self.blocks.len() as u32;
        self.blocks.push(BasicBlock {
            id,
            ops: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn alloc_temp(&mut self, ty: Type) -> u32 {
        let idx = self.local_types.len() as u32;
        self.local_types.push(ty);
        idx
    }

    fn bb_for_label(&mut self, label: LabelId) -> u32 {
        if let Some(&bb) = self.label_to_bb.get(&label) {
            return bb;
        }
        let bb = self.alloc_bb();
        self.label_to_bb.insert(label, bb);
        bb
    }

    fn finish_bb(&mut self, term: Terminator) {
        if !self.cur_terminated {
            let ops = std::mem::take(&mut self.cur_ops);
            let b = &mut self.blocks[self.cur_bb as usize];
            b.ops = ops;
            b.term = term;
            self.cur_terminated = true;
        }
    }

    fn switch_to_bb(&mut self, bb: u32) {
        self.cur_bb = bb;
        self.cur_ops.clear();
        self.cur_terminated = false;
    }

    fn infer_expr_type(&self, e: &Expr) -> Type {
        match e {
            Expr::Const { ty, .. } => *ty,
            Expr::Binary { op, ty, .. } => {
                use njvm_ir::BinaryOp::*;
                match op {
                    Eq | Ne | Lt | Le | Gt | Ge => Type::I32,
                    _ => *ty,
                }
            }
            Expr::Unary { ty, .. } => *ty,
            Expr::Convert { to, .. } | Expr::Bitcast { to, .. } => *to,
            Expr::Select { then_val, .. } => self.infer_expr_type(then_val),
            Expr::Load { ty, .. } => match ty {
                njvm_ir::MemType::I8 => Type::I8,
                njvm_ir::MemType::U8 => Type::U8,
                njvm_ir::MemType::I16 => Type::I16,
                njvm_ir::MemType::U16 => Type::U16,
                njvm_ir::MemType::I32 => Type::I32,
                njvm_ir::MemType::I64 => Type::I64,
                njvm_ir::MemType::F32 => Type::F32,
                njvm_ir::MemType::F64 => Type::F64,
                njvm_ir::MemType::Ptr => Type::Ptr,
                njvm_ir::MemType::V128 => Type::V128,
            },
            Expr::LocalGet(idx) | Expr::LocalTee { idx, .. } => self
                .local_types
                .get(*idx as usize)
                .copied()
                .unwrap_or(Type::I32),
            Expr::GlobalGet(idx) => self
                .module
                .globals
                .get(*idx as usize)
                .map(|g| g.ty.ty)
                .unwrap_or(Type::I32),
            Expr::MemorySize | Expr::MemoryGrow { .. } => Type::I32,
            Expr::Call { func_idx, .. } => {
                let imp = self.module.imported_functions();
                if *func_idx >= imp {
                    self.module
                        .functions
                        .get((*func_idx - imp) as usize)
                        .and_then(|f| f.results.first().copied())
                        .unwrap_or(Type::I32)
                } else {
                    Type::I32
                }
            }
            Expr::CallIndirect { type_idx, .. } => self
                .module
                .types
                .get(*type_idx as usize)
                .and_then(|t| t.results.first().copied())
                .unwrap_or(Type::I32),
            Expr::CallC {
                func_idx,
                sig_override,
                ..
            } => {
                let sig_idx = sig_override.or_else(|| {
                    self.module
                        .extern_funcs
                        .get(*func_idx as usize)
                        .map(|ef| ef.sig)
                });
                sig_idx
                    .and_then(|s| self.module.call_c_sigs.get(s as usize))
                    .map(|s| abi_to_ir_type(s.ret))
                    .unwrap_or(Type::I32)
            }
            Expr::CallCIndirect { sig_idx, .. } => self
                .module
                .call_c_sigs
                .get(*sig_idx as usize)
                .map(|s| abi_to_ir_type(s.ret))
                .unwrap_or(Type::I32),
            Expr::LabelAddr(_)
            | Expr::ExternGlobalAddr(_)
            | Expr::FuncAddr(_)
            | Expr::GpuSharedAddr(_) => Type::Ptr,
            Expr::GpuBuiltin(_) => Type::U32,
            _ => Type::I32,
        }
    }

    fn purify_expr(&mut self, e: &Expr) -> Expr {
        match e {
            Expr::Call { func_idx, args } => {
                let pure_args: Vec<Expr> = args.iter().map(|a| self.purify_expr(a)).collect();
                let ret_ty = self.infer_expr_type(e);
                let tmp = self.alloc_temp(ret_ty);
                let cont_bb = self.alloc_bb();
                self.finish_bb(Terminator::Call {
                    func_idx: *func_idx,
                    args: pure_args,
                    ret_local: Some(tmp),
                    cont_bb,
                });
                self.switch_to_bb(cont_bb);
                Expr::LocalGet(tmp)
            }
            Expr::CallIndirect { callee, args, .. } | Expr::CallCIndirect { callee, args, .. } => {
                let pure_callee = self.purify_expr(callee);
                let pure_args: Vec<Expr> = args.iter().map(|a| self.purify_expr(a)).collect();
                let ret_ty = self.infer_expr_type(e);
                let tmp = self.alloc_temp(ret_ty);
                let cont_bb = self.alloc_bb();
                self.finish_bb(Terminator::CallIndirect {
                    callee: pure_callee,
                    args: pure_args,
                    ret_local: Some(tmp),
                    cont_bb,
                });
                self.switch_to_bb(cont_bb);
                Expr::LocalGet(tmp)
            }
            Expr::LocalTee { idx, val } => {
                let pure_val = self.purify_expr(val);
                self.cur_ops.push(FlatOp::LocalSet {
                    idx: *idx,
                    val: pure_val,
                });
                Expr::LocalGet(*idx)
            }
            Expr::Binary { op, lhs, rhs, ty } => {
                let l = self.purify_expr(lhs);
                let r = self.purify_expr(rhs);
                Expr::Binary {
                    op: *op,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    ty: *ty,
                }
            }
            Expr::Unary { op, val, ty } => {
                let v = self.purify_expr(val);
                Expr::Unary {
                    op: *op,
                    val: Box::new(v),
                    ty: *ty,
                }
            }
            Expr::Convert { from, to, val } => {
                let v = self.purify_expr(val);
                Expr::Convert {
                    from: *from,
                    to: *to,
                    val: Box::new(v),
                }
            }
            Expr::Bitcast { from, to, val } => {
                let v = self.purify_expr(val);
                Expr::Bitcast {
                    from: *from,
                    to: *to,
                    val: Box::new(v),
                }
            }
            Expr::Select {
                cond,
                then_val,
                else_val,
            } => {
                let c = self.purify_expr(cond);
                let t = self.purify_expr(then_val);
                let f = self.purify_expr(else_val);
                Expr::Select {
                    cond: Box::new(c),
                    then_val: Box::new(t),
                    else_val: Box::new(f),
                }
            }
            Expr::Load {
                ty,
                ptr,
                offset,
                align,
            } => {
                let p = self.purify_expr(ptr);
                Expr::Load {
                    ty: *ty,
                    ptr: Box::new(p),
                    offset: *offset,
                    align: *align,
                }
            }
            other => other.clone(),
        }
    }

    fn flatten_ops(&mut self, ops: &[Op]) -> Result<(), String> {
        for op in ops {
            if self.cur_terminated {
                if let Op::Label { id, .. } = op {
                    let bb = self.bb_for_label(*id);
                    self.switch_to_bb(bb);
                }
                continue;
            }
            match op {
                Op::Nop | Op::Const { .. } => {}
                Op::Label { id, .. } => {
                    let bb = self.bb_for_label(*id);
                    self.finish_bb(Terminator::Jump(bb));
                    self.switch_to_bb(bb);
                }
                Op::Jmp { target } => {
                    let bb = self.bb_for_label(*target);
                    self.finish_bb(Terminator::Jump(bb));
                }
                Op::JmpIf { cond, target } => {
                    let c = self.purify_expr(cond);
                    let then_bb = self.bb_for_label(*target);
                    let else_bb = self.alloc_bb();
                    self.finish_bb(Terminator::Branch {
                        cond: c,
                        then_bb,
                        else_bb,
                    });
                    self.switch_to_bb(else_bb);
                }
                Op::BrTable {
                    index,
                    targets,
                    default,
                } => {
                    let idx = self.purify_expr(index);
                    let t_bbs: Vec<u32> = targets.iter().map(|t| self.bb_for_label(*t)).collect();
                    let def_bb = self.bb_for_label(*default);
                    self.finish_bb(Terminator::BrTable {
                        index: idx,
                        targets: t_bbs,
                        default: def_bb,
                    });
                }
                Op::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.purify_expr(cond);
                    let then_bb = self.alloc_bb();
                    let else_bb = self.alloc_bb();
                    let merge_bb = self.alloc_bb();
                    self.finish_bb(Terminator::Branch {
                        cond: c,
                        then_bb,
                        else_bb,
                    });
                    self.switch_to_bb(then_bb);
                    self.flatten_ops(then_body)?;
                    if !self.cur_terminated {
                        self.finish_bb(Terminator::Jump(merge_bb));
                    }
                    self.switch_to_bb(else_bb);
                    self.flatten_ops(else_body)?;
                    if !self.cur_terminated {
                        self.finish_bb(Terminator::Jump(merge_bb));
                    }
                    self.switch_to_bb(merge_bb);
                }
                Op::Block { body } => {
                    self.flatten_ops(body)?;
                }
                Op::Loop { body } => {
                    let hdr_bb = self.alloc_bb();
                    let exit_bb = self.alloc_bb();
                    self.finish_bb(Terminator::Jump(hdr_bb));
                    self.switch_to_bb(hdr_bb);
                    self.flatten_ops(body)?;
                    if !self.cur_terminated {
                        self.finish_bb(Terminator::Jump(hdr_bb));
                    }
                    self.switch_to_bb(exit_bb);
                }
                Op::Switch {
                    scrutinee,
                    cases,
                    default,
                } => {
                    let scr = self.purify_expr(scrutinee);
                    let scr_ty = self.infer_expr_type(&scr);
                    let tmp = self.alloc_temp(scr_ty);
                    self.cur_ops.push(FlatOp::LocalSet { idx: tmp, val: scr });
                    let merge_bb = self.alloc_bb();
                    let mut next_test = self.cur_bb;
                    let mut case_bbs = Vec::with_capacity(cases.len());
                    for (cv, _) in cases {
                        let body_bb = self.alloc_bb();
                        let miss_bb = self.alloc_bb();
                        let cond = Expr::Binary {
                            op: njvm_ir::BinaryOp::Eq,
                            lhs: Box::new(Expr::LocalGet(tmp)),
                            rhs: Box::new(Expr::Const {
                                ty: scr_ty,
                                val: *cv,
                            }),
                            ty: scr_ty,
                        };
                        self.cur_bb = next_test;
                        self.cur_terminated = false;
                        self.finish_bb(Terminator::Branch {
                            cond,
                            then_bb: body_bb,
                            else_bb: miss_bb,
                        });
                        case_bbs.push(body_bb);
                        next_test = miss_bb;
                    }
                    for (body_bb, (_, cbody)) in case_bbs.into_iter().zip(cases.iter()) {
                        self.switch_to_bb(body_bb);
                        self.flatten_ops(cbody)?;
                        if !self.cur_terminated {
                            self.finish_bb(Terminator::Jump(merge_bb));
                        }
                    }
                    self.switch_to_bb(next_test);
                    self.flatten_ops(default)?;
                    if !self.cur_terminated {
                        self.finish_bb(Terminator::Jump(merge_bb));
                    }
                    self.switch_to_bb(merge_bb);
                }
                Op::LocalSet { idx, val } => match val {
                    Expr::Call { func_idx, args } => {
                        let pure_args: Vec<Expr> =
                            args.iter().map(|a| self.purify_expr(a)).collect();
                        let cont_bb = self.alloc_bb();
                        self.finish_bb(Terminator::Call {
                            func_idx: *func_idx,
                            args: pure_args,
                            ret_local: Some(*idx),
                            cont_bb,
                        });
                        self.switch_to_bb(cont_bb);
                    }
                    Expr::CallIndirect { callee, args, .. }
                    | Expr::CallCIndirect { callee, args, .. } => {
                        let pure_callee = self.purify_expr(callee);
                        let pure_args: Vec<Expr> =
                            args.iter().map(|a| self.purify_expr(a)).collect();
                        let cont_bb = self.alloc_bb();
                        self.finish_bb(Terminator::CallIndirect {
                            callee: pure_callee,
                            args: pure_args,
                            ret_local: Some(*idx),
                            cont_bb,
                        });
                        self.switch_to_bb(cont_bb);
                    }
                    _ => {
                        let v = self.purify_expr(val);
                        self.cur_ops.push(FlatOp::LocalSet { idx: *idx, val: v });
                    }
                },
                Op::GlobalSet { idx, val } => {
                    let v = self.purify_expr(val);
                    self.cur_ops.push(FlatOp::GlobalSet { idx: *idx, val: v });
                }
                Op::Store {
                    ty,
                    ptr,
                    val,
                    offset,
                    align,
                } => {
                    let p = self.purify_expr(ptr);
                    let v = self.purify_expr(val);
                    self.cur_ops.push(FlatOp::Store {
                        ty: *ty,
                        ptr: p,
                        val: v,
                        offset: *offset,
                        align: *align,
                    });
                }
                Op::VolatileLoad { ptr, ty, dst } => {
                    let p = self.purify_expr(ptr);
                    self.cur_ops.push(FlatOp::VolatileLoad {
                        ptr: p,
                        ty: *ty,
                        dst: *dst,
                    });
                }
                Op::VolatileStore { ptr, ty, val } => {
                    let p = self.purify_expr(ptr);
                    let v = self.purify_expr(val);
                    self.cur_ops.push(FlatOp::VolatileStore {
                        ptr: p,
                        ty: *ty,
                        val: v,
                    });
                }
                Op::Atomic {
                    op,
                    width,
                    offset,
                    ptr,
                    val,
                    replacement,
                    dest,
                } => {
                    let p = ptr.as_ref().map(|e| self.purify_expr(e));
                    let v = val.as_ref().map(|e| self.purify_expr(e));
                    let r = replacement.as_ref().map(|e| self.purify_expr(e));
                    self.cur_ops.push(FlatOp::Atomic {
                        op: *op,
                        width: *width,
                        offset: *offset,
                        ptr: p,
                        val: v,
                        replacement: r,
                        dest: *dest,
                    });
                }
                Op::Call { func_idx, args } => {
                    let pure_args: Vec<Expr> = args.iter().map(|a| self.purify_expr(a)).collect();
                    let cont_bb = self.alloc_bb();
                    self.finish_bb(Terminator::Call {
                        func_idx: *func_idx,
                        args: pure_args,
                        ret_local: None,
                        cont_bb,
                    });
                    self.switch_to_bb(cont_bb);
                }
                Op::CallIndirect { callee, args, .. } => {
                    let pure_callee = self.purify_expr(callee);
                    let pure_args: Vec<Expr> = args.iter().map(|a| self.purify_expr(a)).collect();
                    let cont_bb = self.alloc_bb();
                    self.finish_bb(Terminator::CallIndirect {
                        callee: pure_callee,
                        args: pure_args,
                        ret_local: None,
                        cont_bb,
                    });
                    self.switch_to_bb(cont_bb);
                }
                Op::CallCIndirect {
                    callee,
                    args,
                    ret_local,
                    ..
                } => {
                    let pure_callee = self.purify_expr(callee);
                    let pure_args: Vec<Expr> = args.iter().map(|a| self.purify_expr(a)).collect();
                    let cont_bb = self.alloc_bb();
                    self.finish_bb(Terminator::CallIndirect {
                        callee: pure_callee,
                        args: pure_args,
                        ret_local: *ret_local,
                        cont_bb,
                    });
                    self.switch_to_bb(cont_bb);
                }
                Op::GpuBarrier { kind, scope } => {
                    self.has_barriers = true;
                    let cont_bb = self.alloc_bb();
                    self.finish_bb(Terminator::Barrier {
                        kind: *kind,
                        scope: *scope,
                        cont_bb,
                    });
                    self.switch_to_bb(cont_bb);
                }
                Op::Return { vals } => {
                    let ret = vals.first().map(|v| self.purify_expr(v));
                    self.finish_bb(Terminator::Return(ret));
                }
                Op::Drop { val } => {
                    let v = self.purify_expr(val);
                    self.cur_ops.push(FlatOp::Drop(v));
                }
                Op::Unreachable => {
                    self.finish_bb(Terminator::Unreachable);
                }
                Op::GotoIndirect { .. } => {
                    return Err("unsupported op in GPU kernel: GotoIndirect (computed goto)".into());
                }
                Op::Setjmp { .. } => {
                    return Err("unsupported op in GPU kernel: Setjmp".into());
                }
                Op::Longjmp { .. } => {
                    return Err("unsupported op in GPU kernel: Longjmp".into());
                }
                Op::TryTable { .. } => {
                    return Err("unsupported op in GPU kernel: TryTable".into());
                }
                Op::Throw { .. } => {
                    return Err("unsupported op in GPU kernel: Throw".into());
                }
                Op::Await { .. } => {
                    return Err("unsupported op in GPU kernel: Await".into());
                }
                Op::Yield { .. } => {
                    return Err("unsupported op in GPU kernel: Yield".into());
                }
                Op::TypeSwitch { .. } => {
                    return Err("unsupported op in GPU kernel: TypeSwitch".into());
                }
                Op::CallC { .. } => {
                    return Err("unsupported op in GPU kernel: CallC".into());
                }
                Op::SimdStoreLane { .. } => {
                    return Err("unsupported op in GPU kernel: SimdStoreLane".into());
                }
                Op::Alloca { .. } | Op::StackSave { .. } | Op::StackRestore { .. } => {
                    return Err(
                        "unsupported op in GPU kernel: dynamic stack allocation (alloca)".into(),
                    );
                }
                Op::MemoryCopy { .. } => {
                    return Err("unsupported op in GPU kernel: MemoryCopy".into());
                }
                Op::MemoryFill { .. } => {
                    return Err("unsupported op in GPU kernel: MemoryFill".into());
                }
                Op::MemoryInit { .. } => {
                    return Err("unsupported op in GPU kernel: MemoryInit".into());
                }
                Op::DataDrop { .. } => {
                    return Err("unsupported op in GPU kernel: DataDrop".into());
                }
                Op::ReturnCall { .. } | Op::ReturnCallC { .. } | Op::ReturnCallCIndirect { .. } => {
                    return Err("unsupported op in GPU kernel: tail call".into());
                }
                Op::OverflowArith { .. } => {
                    return Err("unsupported op in GPU kernel: OverflowArith".into());
                }
                Op::MemorySize => {
                    return Err("unsupported op in GPU kernel: MemorySize".into());
                }
                Op::MemoryGrow { .. } => {
                    return Err("unsupported op in GPU kernel: MemoryGrow".into());
                }
            }
        }
        Ok(())
    }
}

fn abi_to_ir_type(t: njvm_ir::AbiType) -> Type {
    match t {
        njvm_ir::AbiType::I8 => Type::I8,
        njvm_ir::AbiType::U8 => Type::U8,
        njvm_ir::AbiType::I16 => Type::I16,
        njvm_ir::AbiType::U16 => Type::U16,
        njvm_ir::AbiType::I32 | njvm_ir::AbiType::Void => Type::I32,
        njvm_ir::AbiType::U32 => Type::U32,
        njvm_ir::AbiType::I64 => Type::I64,
        njvm_ir::AbiType::U64 => Type::U64,
        njvm_ir::AbiType::F32 => Type::F32,
        njvm_ir::AbiType::F64 => Type::F64,
        njvm_ir::AbiType::Ptr | njvm_ir::AbiType::Struct(_) => Type::Ptr,
        njvm_ir::AbiType::V128 => Type::V128,
    }
}

/// Flatten an NJVM-IR function into a basic-block CFG and analyze irreducibility & barriers.
pub fn flatten_function(
    module: &Module,
    func_idx: u32,
    func: &Function,
) -> Result<FlatFunction, String> {
    let mut ctx = FlattenCtx::new(module, func);
    ctx.flatten_ops(&func.body)?;
    if !ctx.cur_terminated {
        ctx.finish_bb(Terminator::Return(None));
    }

    let is_irreducible = detect_irreducible_cfg(&ctx.blocks, 0);
    let has_divergent_barriers = detect_divergent_barriers(&ctx.blocks, 0);

    Ok(FlatFunction {
        func_idx,
        params: func.params.clone(),
        results: func.results.clone(),
        local_types: ctx.local_types,
        blocks: ctx.blocks,
        entry_bb: 0,
        is_irreducible,
        has_barriers: ctx.has_barriers,
        has_divergent_barriers,
    })
}

/// Return successor block IDs of a terminator.
pub fn succs(term: &Terminator) -> Vec<u32> {
    match term {
        Terminator::Jump(t) => vec![*t],
        Terminator::Branch {
            then_bb, else_bb, ..
        } => vec![*then_bb, *else_bb],
        Terminator::BrTable {
            targets, default, ..
        } => {
            let mut out = targets.clone();
            out.push(*default);
            out
        }
        Terminator::Call { cont_bb, .. }
        | Terminator::CallIndirect { cont_bb, .. }
        | Terminator::Barrier { cont_bb, .. } => vec![*cont_bb],
        Terminator::Return(_) | Terminator::Unreachable => vec![],
    }
}

/// Detect whether a CFG is irreducible by finding Tarjan SCCs and checking if any
/// strongly connected component has more than one entry block from outside the SCC.
pub fn detect_irreducible_cfg(blocks: &[BasicBlock], entry: u32) -> bool {
    let n = blocks.len();
    if n == 0 {
        return false;
    }
    let mut reachable = vec![false; n];
    let mut stack = vec![entry as usize];
    while let Some(u) = stack.pop() {
        if u >= n || reachable[u] {
            continue;
        }
        reachable[u] = true;
        for v in succs(&blocks[u].term) {
            stack.push(v as usize);
        }
    }

    let mut index = 0u32;
    let mut indices = vec![None; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut st = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn strongconnect(
        v: usize,
        blocks: &[BasicBlock],
        reachable: &[bool],
        index: &mut u32,
        indices: &mut [Option<u32>],
        lowlink: &mut [u32],
        on_stack: &mut [bool],
        st: &mut Vec<usize>,
        sccs: &mut Vec<Vec<usize>>,
    ) {
        indices[v] = Some(*index);
        lowlink[v] = *index;
        *index += 1;
        st.push(v);
        on_stack[v] = true;

        for w_u32 in succs(&blocks[v].term) {
            let w = w_u32 as usize;
            if w >= blocks.len() || !reachable[w] {
                continue;
            }
            if indices[w].is_none() {
                strongconnect(
                    w, blocks, reachable, index, indices, lowlink, on_stack, st, sccs,
                );
                lowlink[v] = lowlink[v].min(lowlink[w]);
            } else if on_stack[w] {
                lowlink[v] = lowlink[v].min(indices[w].unwrap());
            }
        }

        if lowlink[v] == indices[v].unwrap() {
            let mut comp = Vec::new();
            while let Some(w) = st.pop() {
                on_stack[w] = false;
                comp.push(w);
                if w == v {
                    break;
                }
            }
            sccs.push(comp);
        }
    }

    for v in 0..n {
        if reachable[v] && indices[v].is_none() {
            strongconnect(
                v,
                blocks,
                &reachable,
                &mut index,
                &mut indices,
                &mut lowlink,
                &mut on_stack,
                &mut st,
                &mut sccs,
            );
        }
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for u in 0..n {
        if !reachable[u] {
            continue;
        }
        for v in succs(&blocks[u].term) {
            let vi = v as usize;
            if vi < n {
                preds[vi].push(u);
            }
        }
    }

    for comp in &sccs {
        if comp.len() < 2 {
            continue;
        }
        let members: HashSet<usize> = comp.iter().copied().collect();
        let mut entries = 0usize;
        for &node in comp {
            let is_entry =
                node == entry as usize || preds[node].iter().any(|p| !members.contains(p));
            if is_entry {
                entries += 1;
            }
        }
        if entries > 1 {
            return true;
        }
    }
    false
}

/// Detect if any barrier block is not strictly post-dominated by all paths from entry.
fn detect_divergent_barriers(blocks: &[BasicBlock], entry: u32) -> bool {
    let n = blocks.len();
    let barrier_bbs: Vec<usize> = blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| matches!(b.term, Terminator::Barrier { .. }))
        .map(|(i, _)| i)
        .collect();
    if barrier_bbs.is_empty() {
        return false;
    }
    for &b_bb in &barrier_bbs {
        let mut vis = vec![false; n];
        let mut stack = vec![entry as usize];
        while let Some(u) = stack.pop() {
            if u == b_bb || u >= n || vis[u] {
                continue;
            }
            vis[u] = true;
            if matches!(
                blocks[u].term,
                Terminator::Return(_) | Terminator::Unreachable
            ) {
                return true;
            }
            for v in succs(&blocks[u].term) {
                stack.push(v as usize);
            }
        }
    }
    false
}

/// Call-graph analysis results for a single kernel entry point.
#[derive(Clone, Debug)]
pub struct KernelCallGraph {
    pub reachable_funcs: Vec<u32>,
    pub fn_table: BTreeMap<u32, u32>,
    pub recursive_funcs: HashSet<u32>,
    pub has_calls: bool,
    pub has_indirect_calls: bool,
    pub has_recursion: bool,
}

/// Analyze the call graph reachable from kernel_func_idx.
pub fn analyze_call_graph(module: &Module, kernel_func_idx: u32) -> KernelCallGraph {
    let imp = module.imported_functions();
    let mut visited = BTreeSet::new();
    let mut queue = vec![kernel_func_idx];
    let mut edges: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut addr_taken: BTreeSet<u32> = BTreeSet::new();
    let mut has_calls = false;
    let mut has_indirect_calls = false;
    let mut callers_of_indirect: Vec<u32> = Vec::new();

    // Do not eagerly seed addr_taken from module.elements: in heterogeneous
    // Wasm32 modules (e.g. WCC + embedded wasi-libc), element segments list
    // host/libc functions for table 0, which contain host-only ops (MemoryFill,
    // CallC, etc.) and are unreachable from GPU kernels. Reachable GPU
    // function-pointer targets are discovered from Expr::FuncAddr nodes below.
    let _ = &module.elements;

    while let Some(fid) = queue.pop() {
        if !visited.insert(fid) {
            continue;
        }
        let Some(func) = module.functions.get(fid as usize) else {
            continue;
        };
        let mut callees = Vec::new();
        scan_ops_for_calls(
            &func.body,
            imp,
            &mut callees,
            &mut addr_taken,
            &mut has_calls,
            &mut has_indirect_calls,
            &mut callers_of_indirect,
            fid,
        );
        for &c in &callees {
            if !visited.contains(&c) {
                queue.push(c);
            }
        }
        for &a in &addr_taken {
            if !visited.contains(&a) {
                queue.push(a);
            }
        }
        edges.insert(fid, callees);
    }

    for caller in callers_of_indirect {
        let e = edges.entry(caller).or_default();
        for &target in &addr_taken {
            e.push(target);
        }
    }

    let mut fn_table = BTreeMap::new();
    for (i, &fid) in addr_taken.iter().enumerate() {
        fn_table.insert(fid, (i + 1) as u32);
    }

    let mut recursive_funcs = HashSet::new();
    for &start in &visited {
        let mut seen = HashSet::new();
        let mut st: Vec<u32> = edges.get(&start).cloned().unwrap_or_default();
        while let Some(u) = st.pop() {
            if u == start {
                recursive_funcs.insert(start);
                break;
            }
            if seen.insert(u) {
                if let Some(nexts) = edges.get(&u) {
                    st.extend_from_slice(nexts);
                }
            }
        }
    }

    let mut reachable_funcs = vec![kernel_func_idx];
    for &fid in &visited {
        if fid != kernel_func_idx {
            reachable_funcs.push(fid);
        }
    }

    let has_recursion = !recursive_funcs.is_empty();
    KernelCallGraph {
        reachable_funcs,
        fn_table,
        recursive_funcs,
        has_calls,
        has_indirect_calls,
        has_recursion,
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_ops_for_calls(
    ops: &[Op],
    imp: u32,
    callees: &mut Vec<u32>,
    addr_taken: &mut BTreeSet<u32>,
    has_calls: &mut bool,
    has_indirect_calls: &mut bool,
    callers_of_indirect: &mut Vec<u32>,
    cur_fid: u32,
) {
    for op in ops {
        match op {
            Op::Call { func_idx, args } => {
                *has_calls = true;
                if *func_idx >= imp {
                    callees.push(*func_idx - imp);
                }
                for a in args {
                    scan_expr_for_calls(
                        a,
                        imp,
                        callees,
                        addr_taken,
                        has_calls,
                        has_indirect_calls,
                        callers_of_indirect,
                        cur_fid,
                    );
                }
            }
            Op::CallIndirect { callee, args, .. } | Op::CallCIndirect { callee, args, .. } => {
                *has_calls = true;
                *has_indirect_calls = true;
                callers_of_indirect.push(cur_fid);
                scan_expr_for_calls(
                    callee,
                    imp,
                    callees,
                    addr_taken,
                    has_calls,
                    has_indirect_calls,
                    callers_of_indirect,
                    cur_fid,
                );
                for a in args {
                    scan_expr_for_calls(
                        a,
                        imp,
                        callees,
                        addr_taken,
                        has_calls,
                        has_indirect_calls,
                        callers_of_indirect,
                        cur_fid,
                    );
                }
            }
            Op::Block { body } | Op::Loop { body } => {
                scan_ops_for_calls(
                    body,
                    imp,
                    callees,
                    addr_taken,
                    has_calls,
                    has_indirect_calls,
                    callers_of_indirect,
                    cur_fid,
                );
            }
            Op::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr_for_calls(
                    cond,
                    imp,
                    callees,
                    addr_taken,
                    has_calls,
                    has_indirect_calls,
                    callers_of_indirect,
                    cur_fid,
                );
                scan_ops_for_calls(
                    then_body,
                    imp,
                    callees,
                    addr_taken,
                    has_calls,
                    has_indirect_calls,
                    callers_of_indirect,
                    cur_fid,
                );
                scan_ops_for_calls(
                    else_body,
                    imp,
                    callees,
                    addr_taken,
                    has_calls,
                    has_indirect_calls,
                    callers_of_indirect,
                    cur_fid,
                );
            }
            Op::Switch {
                scrutinee,
                cases,
                default,
            } => {
                scan_expr_for_calls(
                    scrutinee,
                    imp,
                    callees,
                    addr_taken,
                    has_calls,
                    has_indirect_calls,
                    callers_of_indirect,
                    cur_fid,
                );
                for (_, b) in cases {
                    scan_ops_for_calls(
                        b,
                        imp,
                        callees,
                        addr_taken,
                        has_calls,
                        has_indirect_calls,
                        callers_of_indirect,
                        cur_fid,
                    );
                }
                scan_ops_for_calls(
                    default,
                    imp,
                    callees,
                    addr_taken,
                    has_calls,
                    has_indirect_calls,
                    callers_of_indirect,
                    cur_fid,
                );
            }
            _ => {
                njvm_ir::computed_goto::for_each_expr_mut(&mut op.clone(), &mut |e| {
                    scan_expr_for_calls(
                        e,
                        imp,
                        callees,
                        addr_taken,
                        has_calls,
                        has_indirect_calls,
                        callers_of_indirect,
                        cur_fid,
                    );
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_expr_for_calls(
    e: &Expr,
    imp: u32,
    callees: &mut Vec<u32>,
    addr_taken: &mut BTreeSet<u32>,
    has_calls: &mut bool,
    has_indirect_calls: &mut bool,
    callers_of_indirect: &mut Vec<u32>,
    cur_fid: u32,
) {
    match e {
        Expr::FuncAddr(idx) => {
            addr_taken.insert(*idx);
        }
        Expr::Call { func_idx, args } => {
            *has_calls = true;
            if *func_idx >= imp {
                callees.push(*func_idx - imp);
            }
            for a in args {
                scan_expr_for_calls(
                    a,
                    imp,
                    callees,
                    addr_taken,
                    has_calls,
                    has_indirect_calls,
                    callers_of_indirect,
                    cur_fid,
                );
            }
        }
        Expr::CallIndirect { callee, args, .. } | Expr::CallCIndirect { callee, args, .. } => {
            *has_calls = true;
            *has_indirect_calls = true;
            callers_of_indirect.push(cur_fid);
            scan_expr_for_calls(
                callee,
                imp,
                callees,
                addr_taken,
                has_calls,
                has_indirect_calls,
                callers_of_indirect,
                cur_fid,
            );
            for a in args {
                scan_expr_for_calls(
                    a,
                    imp,
                    callees,
                    addr_taken,
                    has_calls,
                    has_indirect_calls,
                    callers_of_indirect,
                    cur_fid,
                );
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            scan_expr_for_calls(
                lhs,
                imp,
                callees,
                addr_taken,
                has_calls,
                has_indirect_calls,
                callers_of_indirect,
                cur_fid,
            );
            scan_expr_for_calls(
                rhs,
                imp,
                callees,
                addr_taken,
                has_calls,
                has_indirect_calls,
                callers_of_indirect,
                cur_fid,
            );
        }
        Expr::Unary { val, .. }
        | Expr::Convert { val, .. }
        | Expr::Bitcast { val, .. }
        | Expr::LocalTee { val, .. } => {
            scan_expr_for_calls(
                val,
                imp,
                callees,
                addr_taken,
                has_calls,
                has_indirect_calls,
                callers_of_indirect,
                cur_fid,
            );
        }
        Expr::Load { ptr, .. } => {
            scan_expr_for_calls(
                ptr,
                imp,
                callees,
                addr_taken,
                has_calls,
                has_indirect_calls,
                callers_of_indirect,
                cur_fid,
            );
        }
        Expr::Select {
            cond,
            then_val,
            else_val,
        } => {
            scan_expr_for_calls(
                cond,
                imp,
                callees,
                addr_taken,
                has_calls,
                has_indirect_calls,
                callers_of_indirect,
                cur_fid,
            );
            scan_expr_for_calls(
                then_val,
                imp,
                callees,
                addr_taken,
                has_calls,
                has_indirect_calls,
                callers_of_indirect,
                cur_fid,
            );
            scan_expr_for_calls(
                else_val,
                imp,
                callees,
                addr_taken,
                has_calls,
                has_indirect_calls,
                callers_of_indirect,
                cur_fid,
            );
        }
        _ => {}
    }
}
