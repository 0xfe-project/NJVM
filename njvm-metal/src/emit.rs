//! Native Metal Shading Language (MSL 3.x) emitter from `GpuModule`.
//!
//! Maps `njvm-gpu-lower`'s structured GPU IR directly to MSL 3.x:
//! - 64-bit raw global pointers via Metal 3 `reinterpret_cast<device T*>(addr)`
//!   with 1:1 ABI layout symmetry to Vulkan `PhysicalStorageBuffer64` push constants.
//! - Workgroup shared memory (`threadgroup`), `threadgroup_barrier`, and `simdgroup_barrier`.
//! - Explicit private call stack (`uint64_t _call_stack[N]`) and arg regs (`uint64_t _arg_regs[M]`).
//! - Structured `while (true)` + `switch` state-machine control flow (zero `goto`, zero recursion).

use std::collections::HashSet;

use njvm_gpu_lower::{GpuExpr, GpuKernelFn, GpuMemWidth, GpuModule, GpuScalarType, GpuStmt};
use njvm_ir::{AtomicOp, BinaryOp, ConstVal, GpuBarrierKind, GpuBuiltin, GpuScope, UnaryOp};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalError {
    pub message: String,
}

impl std::fmt::Display for MetalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for MetalError {}

/// Emit native MSL 3.x source for `module.kernels[kernel_idx]`.
pub fn emit_kernel_msl(module: &GpuModule, kernel_idx: usize) -> Result<String, MetalError> {
    let kernel = module.kernels.get(kernel_idx).ok_or_else(|| MetalError {
        message: format!(
            "kernel index {kernel_idx} out of range (len {})",
            module.kernels.len()
        ),
    })?;
    let mut b = MslBuilder::new(module, kernel);
    b.emit()?;
    Ok(b.out)
}

struct FeatureFlags {
    builtins: HashSet<GpuBuiltin>,
    atomic_shared_vars: HashSet<u32>,
    uses_f64: bool,
}

impl FeatureFlags {
    fn scan(module: &GpuModule, k: &GpuKernelFn) -> Self {
        let mut f = Self {
            builtins: HashSet::new(),
            atomic_shared_vars: HashSet::new(),
            uses_f64: false,
        };
        for p in &k.params {
            if p.ty == GpuScalarType::F64 {
                f.uses_f64 = true;
            }
        }
        for &l in &k.locals {
            if l == GpuScalarType::F64 {
                f.uses_f64 = true;
            }
        }
        for sv in &module.shared_vars {
            if sv.elem_ty == GpuScalarType::F64 {
                f.uses_f64 = true;
            }
        }
        f.scan_stmts(&k.body);
        f
    }

    fn scan_stmts(&mut self, stmts: &[GpuStmt]) {
        for s in stmts {
            match s {
                GpuStmt::LocalSet { val, .. } => self.scan_expr(val),
                GpuStmt::CallStackStore { index, val } => {
                    self.scan_expr(index);
                    self.scan_expr(val);
                }
                GpuStmt::ArgRegStore { val, .. } => self.scan_expr(val),
                GpuStmt::GlobalStore {
                    addr, val, width, ..
                }
                | GpuStmt::GlobalVolatileStore {
                    addr, val, width, ..
                } => {
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    self.scan_expr(addr);
                    self.scan_expr(val);
                }
                GpuStmt::SharedStore {
                    byte_offset,
                    val,
                    width,
                    ..
                }
                | GpuStmt::SharedVolatileStore {
                    byte_offset,
                    val,
                    width,
                    ..
                } => {
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    self.scan_expr(byte_offset);
                    self.scan_expr(val);
                }
                GpuStmt::GlobalVolatileLoad { addr, width, .. } => {
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    self.scan_expr(addr);
                }
                GpuStmt::SharedVolatileLoad {
                    byte_offset, width, ..
                } => {
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    self.scan_expr(byte_offset);
                }
                GpuStmt::GlobalAtomic {
                    addr,
                    val,
                    replacement,
                    ..
                } => {
                    self.scan_expr(addr);
                    if let Some(v) = val {
                        self.scan_expr(v);
                    }
                    if let Some(r) = replacement {
                        self.scan_expr(r);
                    }
                }
                GpuStmt::SharedAtomic {
                    var_idx,
                    byte_offset,
                    val,
                    replacement,
                    ..
                } => {
                    self.atomic_shared_vars.insert(*var_idx);
                    self.scan_expr(byte_offset);
                    if let Some(v) = val {
                        self.scan_expr(v);
                    }
                    if let Some(r) = replacement {
                        self.scan_expr(r);
                    }
                }
                GpuStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.scan_expr(cond);
                    self.scan_stmts(then_body);
                    self.scan_stmts(else_body);
                }
                GpuStmt::Switch {
                    scrutinee,
                    cases,
                    default,
                } => {
                    self.scan_expr(scrutinee);
                    for (_, b) in cases {
                        self.scan_stmts(b);
                    }
                    self.scan_stmts(default);
                }
                GpuStmt::Loop { body, .. } => self.scan_stmts(body),
                GpuStmt::Nop
                | GpuStmt::Barrier { .. }
                | GpuStmt::Break
                | GpuStmt::Continue
                | GpuStmt::Return => {}
            }
        }
    }

    fn scan_expr(&mut self, e: &GpuExpr) {
        match e {
            GpuExpr::Const { ty, .. } => {
                if *ty == GpuScalarType::F64 {
                    self.uses_f64 = true;
                }
            }
            GpuExpr::Builtin(b) => {
                self.builtins.insert(*b);
            }
            GpuExpr::CallStackLoad { index } => self.scan_expr(index),
            GpuExpr::GlobalLoad { addr, width, .. } => {
                if *width == GpuMemWidth::F64 {
                    self.uses_f64 = true;
                }
                self.scan_expr(addr);
            }
            GpuExpr::SharedLoad {
                byte_offset, width, ..
            } => {
                if *width == GpuMemWidth::F64 {
                    self.uses_f64 = true;
                }
                self.scan_expr(byte_offset);
            }
            GpuExpr::Binary {
                lhs,
                rhs,
                op_ty,
                res_ty,
                ..
            } => {
                if *op_ty == GpuScalarType::F64 || *res_ty == GpuScalarType::F64 {
                    self.uses_f64 = true;
                }
                self.scan_expr(lhs);
                self.scan_expr(rhs);
            }
            GpuExpr::Unary { val, ty, .. } => {
                if *ty == GpuScalarType::F64 {
                    self.uses_f64 = true;
                }
                self.scan_expr(val);
            }
            GpuExpr::Convert { from, to, val } | GpuExpr::Bitcast { from, to, val } => {
                if *from == GpuScalarType::F64 || *to == GpuScalarType::F64 {
                    self.uses_f64 = true;
                }
                self.scan_expr(val);
            }
            GpuExpr::Select {
                cond,
                then_val,
                else_val,
                ty,
            } => {
                if *ty == GpuScalarType::F64 {
                    self.uses_f64 = true;
                }
                self.scan_expr(cond);
                self.scan_expr(then_val);
                self.scan_expr(else_val);
            }
            GpuExpr::BoolConst(_)
            | GpuExpr::LocalGet(_)
            | GpuExpr::ParamGet(_)
            | GpuExpr::ArgRegLoad(_) => {}
        }
    }
}

/// Extract a kernel parameter base index from an address expression (e.g. ParamGet(p) + off).
fn extract_param_base(expr: &GpuExpr) -> Option<(u32, Option<GpuExpr>)> {
    match expr {
        GpuExpr::ParamGet(p) => Some((*p, None)),
        GpuExpr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            op_ty: GpuScalarType::U64,
            res_ty: GpuScalarType::U64,
        } => {
            if let Some((p, sub_off)) = extract_param_base(lhs) {
                let new_off = match sub_off {
                    None => (**rhs).clone(),
                    Some(prev) => GpuExpr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(prev),
                        rhs: rhs.clone(),
                        op_ty: GpuScalarType::U64,
                        res_ty: GpuScalarType::U64,
                    },
                };
                return Some((p, Some(new_off)));
            }
            if let Some((p, sub_off)) = extract_param_base(rhs) {
                let new_off = match sub_off {
                    None => (**lhs).clone(),
                    Some(prev) => GpuExpr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(prev),
                        rhs: lhs.clone(),
                        op_ty: GpuScalarType::U64,
                        res_ty: GpuScalarType::U64,
                    },
                };
                return Some((p, Some(new_off)));
            }
            None
        }
        _ => None,
    }
}

/// Returns true if any Break targeting the enclosing loop appears inside a Switch.
fn loop_needs_brk_flag(stmts: &[GpuStmt], inside_switch: bool) -> bool {
    for s in stmts {
        match s {
            GpuStmt::Break if inside_switch => return true,
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if loop_needs_brk_flag(then_body, inside_switch)
                    || loop_needs_brk_flag(else_body, inside_switch)
                {
                    return true;
                }
            }
            GpuStmt::Switch { cases, default, .. } => {
                if cases.iter().any(|(_, b)| loop_needs_brk_flag(b, true))
                    || loop_needs_brk_flag(default, true)
                {
                    return true;
                }
            }
            GpuStmt::Loop { .. } => {}
            _ => {}
        }
    }
    false
}

/// Negate a boolean GpuExpr cleanly for native while (cond) emission.
fn negate_cond_expr(e: &GpuExpr) -> GpuExpr {
    match e {
        GpuExpr::BoolConst(b) => GpuExpr::BoolConst(!b),
        GpuExpr::Unary {
            op: UnaryOp::Not,
            val,
            ty: GpuScalarType::Bool,
        } => (**val).clone(),
        GpuExpr::Binary {
            op,
            lhs,
            rhs,
            op_ty,
            res_ty: GpuScalarType::Bool,
        } if !op_ty.is_float() => {
            let inv = match op {
                BinaryOp::Eq => Some(BinaryOp::Ne),
                BinaryOp::Ne => Some(BinaryOp::Eq),
                BinaryOp::Lt => Some(BinaryOp::Ge),
                BinaryOp::Le => Some(BinaryOp::Gt),
                BinaryOp::Gt => Some(BinaryOp::Le),
                BinaryOp::Ge => Some(BinaryOp::Lt),
                _ => None,
            };
            if let Some(inv_op) = inv {
                GpuExpr::Binary {
                    op: inv_op,
                    lhs: lhs.clone(),
                    rhs: rhs.clone(),
                    op_ty: *op_ty,
                    res_ty: GpuScalarType::Bool,
                }
            } else {
                GpuExpr::Unary {
                    op: UnaryOp::Not,
                    val: Box::new(e.clone()),
                    ty: GpuScalarType::Bool,
                }
            }
        }
        _ => GpuExpr::Unary {
            op: UnaryOp::Not,
            val: Box::new(e.clone()),
            ty: GpuScalarType::Bool,
        },
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamPtrKind {
    None,
    ReadOnly,
    ReadWrite,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ParamPtrInfo {
    kind: ParamPtrKind,
    /// If every load/store through this param uses the same width, emit a typed pointer
    /// (e.g. `device const float* __restrict _p0`) to enable native 32-bit indexed loads.
    uniform_width: Option<GpuMemWidth>,
}

fn mem_width_byte_size(w: GpuMemWidth) -> u64 {
    match w {
        GpuMemWidth::I8 | GpuMemWidth::U8 => 1,
        GpuMemWidth::I16 | GpuMemWidth::U16 => 2,
        GpuMemWidth::I32 | GpuMemWidth::F32 => 4,
        GpuMemWidth::I64 | GpuMemWidth::U64 | GpuMemWidth::F64 => 8,
    }
}

fn mem_width_msl_ty(w: GpuMemWidth) -> Option<&'static str> {
    match w {
        GpuMemWidth::I8 => Some("int8_t"),
        GpuMemWidth::U8 => Some("uint8_t"),
        GpuMemWidth::I16 => Some("int16_t"),
        GpuMemWidth::U16 => Some("uint16_t"),
        GpuMemWidth::I32 => Some("int32_t"),
        GpuMemWidth::I64 => Some("int64_t"),
        GpuMemWidth::U64 => Some("uint64_t"),
        GpuMemWidth::F32 => Some("float"),
        GpuMemWidth::F64 => None,
    }
}

fn const_u64_val(e: &GpuExpr) -> Option<u64> {
    match e {
        GpuExpr::Const {
            ty: GpuScalarType::U64,
            val: ConstVal::I64(v),
        } => Some(*v as u64),
        GpuExpr::Const {
            ty: GpuScalarType::I64,
            val: ConstVal::I64(v),
        } if *v >= 0 => Some(*v as u64),
        GpuExpr::Const {
            ty: GpuScalarType::U32,
            val: ConstVal::I32(v),
        } => Some((*v as u32) as u64),
        GpuExpr::Const {
            ty: GpuScalarType::I32,
            val: ConstVal::I32(v),
        } if *v >= 0 => Some(*v as u64),
        _ => None,
    }
}

/// If `byte_offset` is an exact multiple of `elem_bytes` (via constant, Mul, or Shl),
/// return the unscaled element-index expression (unwrapping U32->U64 zero-extensions so
/// Metal sees native 32-bit array indexing).
fn extract_scaled_index(byte_offset: &GpuExpr, elem_bytes: u64) -> Option<GpuExpr> {
    fn unwrap_u32_zext(e: &GpuExpr) -> GpuExpr {
        match e {
            GpuExpr::Convert {
                from: GpuScalarType::U32,
                to: GpuScalarType::U64,
                val,
            } => (**val).clone(),
            _ => e.clone(),
        }
    }

    if let GpuExpr::Convert {
        from: GpuScalarType::U32,
        to: GpuScalarType::U64,
        val,
    } = byte_offset
    {
        return extract_scaled_index(val, elem_bytes);
    }

    if elem_bytes == 1 {
        return Some(unwrap_u32_zext(byte_offset));
    }
    if let Some(c) = const_u64_val(byte_offset) {
        if c % elem_bytes == 0 {
            let q = c / elem_bytes;
            if q <= u32::MAX as u64 {
                return Some(GpuExpr::Const {
                    ty: GpuScalarType::U32,
                    val: ConstVal::I32(q as i32),
                });
            }
            return Some(GpuExpr::Const {
                ty: GpuScalarType::U64,
                val: ConstVal::I64(q as i64),
            });
        }
        return None;
    }
    match byte_offset {
        GpuExpr::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            if const_u64_val(rhs) == Some(elem_bytes) {
                return Some(unwrap_u32_zext(lhs));
            }
            if const_u64_val(lhs) == Some(elem_bytes) {
                return Some(unwrap_u32_zext(rhs));
            }
            None
        }
        GpuExpr::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
            ..
        } if elem_bytes.is_power_of_two() => {
            let shift = elem_bytes.trailing_zeros() as u64;
            if const_u64_val(rhs) == Some(shift) {
                return Some(unwrap_u32_zext(lhs));
            }
            None
        }
        _ => None,
    }
}

fn analyze_param_ptrs(k: &GpuKernelFn) -> Vec<ParamPtrInfo> {
    let mut loaded = vec![false; k.params.len()];
    let mut stored = vec![false; k.params.len()];
    let mut atomic = vec![false; k.params.len()];
    // None = untouched, Some(Some(w)) = uniform width w, Some(None) = mixed widths
    let mut widths: Vec<Option<Option<GpuMemWidth>>> = vec![None; k.params.len()];

    fn record_width(widths: &mut [Option<Option<GpuMemWidth>>], p: u32, w: GpuMemWidth) {
        if let Some(slot) = widths.get_mut(p as usize) {
            match *slot {
                None => *slot = Some(Some(w)),
                Some(Some(prev)) if prev == w => {}
                _ => *slot = Some(None),
            }
        }
    }

    fn scan_expr(e: &GpuExpr, loaded: &mut [bool], widths: &mut [Option<Option<GpuMemWidth>>]) {
        match e {
            GpuExpr::GlobalLoad { addr, width, .. } => {
                if let Some((p, _)) = extract_param_base(addr) {
                    if let Some(slot) = loaded.get_mut(p as usize) {
                        *slot = true;
                    }
                    record_width(widths, p, *width);
                }
                scan_expr(addr, loaded, widths);
            }
            GpuExpr::CallStackLoad { index } => scan_expr(index, loaded, widths),
            GpuExpr::SharedLoad { byte_offset, .. } => scan_expr(byte_offset, loaded, widths),
            GpuExpr::Binary { lhs, rhs, .. } => {
                scan_expr(lhs, loaded, widths);
                scan_expr(rhs, loaded, widths);
            }
            GpuExpr::Unary { val, .. }
            | GpuExpr::Convert { val, .. }
            | GpuExpr::Bitcast { val, .. } => scan_expr(val, loaded, widths),
            GpuExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                scan_expr(cond, loaded, widths);
                scan_expr(then_val, loaded, widths);
                scan_expr(else_val, loaded, widths);
            }
            _ => {}
        }
    }

    fn scan_stmts(
        stmts: &[GpuStmt],
        loaded: &mut [bool],
        stored: &mut [bool],
        atomic: &mut [bool],
        widths: &mut [Option<Option<GpuMemWidth>>],
    ) {
        for s in stmts {
            match s {
                GpuStmt::LocalSet { val, .. } | GpuStmt::ArgRegStore { val, .. } => {
                    scan_expr(val, loaded, widths);
                }
                GpuStmt::CallStackStore { index, val } => {
                    scan_expr(index, loaded, widths);
                    scan_expr(val, loaded, widths);
                }
                GpuStmt::GlobalStore {
                    addr, val, width, ..
                }
                | GpuStmt::GlobalVolatileStore {
                    addr, val, width, ..
                } => {
                    if let Some((p, _)) = extract_param_base(addr) {
                        if let Some(slot) = stored.get_mut(p as usize) {
                            *slot = true;
                        }
                        record_width(widths, p, *width);
                    }
                    scan_expr(addr, loaded, widths);
                    scan_expr(val, loaded, widths);
                }
                GpuStmt::SharedStore {
                    byte_offset, val, ..
                }
                | GpuStmt::SharedVolatileStore {
                    byte_offset, val, ..
                } => {
                    scan_expr(byte_offset, loaded, widths);
                    scan_expr(val, loaded, widths);
                }
                GpuStmt::GlobalVolatileLoad { addr, width, .. } => {
                    if let Some((p, _)) = extract_param_base(addr) {
                        if let Some(slot) = loaded.get_mut(p as usize) {
                            *slot = true;
                        }
                        record_width(widths, p, *width);
                    }
                    scan_expr(addr, loaded, widths);
                }
                GpuStmt::SharedVolatileLoad { byte_offset, .. } => {
                    scan_expr(byte_offset, loaded, widths);
                }
                GpuStmt::GlobalAtomic {
                    addr,
                    val,
                    replacement,
                    ..
                } => {
                    if let Some((p, _)) = extract_param_base(addr) {
                        if let Some(slot) = atomic.get_mut(p as usize) {
                            *slot = true;
                        }
                    }
                    scan_expr(addr, loaded, widths);
                    if let Some(v) = val {
                        scan_expr(v, loaded, widths);
                    }
                    if let Some(r) = replacement {
                        scan_expr(r, loaded, widths);
                    }
                }
                GpuStmt::SharedAtomic {
                    byte_offset,
                    val,
                    replacement,
                    ..
                } => {
                    scan_expr(byte_offset, loaded, widths);
                    if let Some(v) = val {
                        scan_expr(v, loaded, widths);
                    }
                    if let Some(r) = replacement {
                        scan_expr(r, loaded, widths);
                    }
                }
                GpuStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    scan_expr(cond, loaded, widths);
                    scan_stmts(then_body, loaded, stored, atomic, widths);
                    scan_stmts(else_body, loaded, stored, atomic, widths);
                }
                GpuStmt::Switch {
                    scrutinee,
                    cases,
                    default,
                } => {
                    scan_expr(scrutinee, loaded, widths);
                    for (_, b) in cases {
                        scan_stmts(b, loaded, stored, atomic, widths);
                    }
                    scan_stmts(default, loaded, stored, atomic, widths);
                }
                GpuStmt::Loop { body, .. } => scan_stmts(body, loaded, stored, atomic, widths),
                _ => {}
            }
        }
    }

    scan_stmts(&k.body, &mut loaded, &mut stored, &mut atomic, &mut widths);

    k.params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if p.ty != GpuScalarType::U64 || atomic[i] {
                ParamPtrInfo {
                    kind: ParamPtrKind::None,
                    uniform_width: None,
                }
            } else {
                let kind = if stored[i] {
                    ParamPtrKind::ReadWrite
                } else if loaded[i] {
                    ParamPtrKind::ReadOnly
                } else {
                    ParamPtrKind::None
                };
                let uniform_width = match widths[i] {
                    Some(Some(w)) if mem_width_msl_ty(w).is_some() => Some(w),
                    _ => None,
                };
                ParamPtrInfo {
                    kind,
                    uniform_width,
                }
            }
        })
        .collect()
}
#[derive(Clone, Copy)]
struct LoopFrame {
    id: u32,
    switch_depth_at_entry: usize,
    needs_brk: bool,
}

struct MslBuilder<'a> {
    module: &'a GpuModule,
    kernel: &'a GpuKernelFn,
    features: FeatureFlags,
    param_ptrs: Vec<ParamPtrInfo>,
    out: String,
    indent: usize,
    next_loop_id: u32,
    next_tmp_id: u32,
    switch_depth: usize,
    loop_stack: Vec<LoopFrame>,
}

impl<'a> MslBuilder<'a> {
    fn new(module: &'a GpuModule, kernel: &'a GpuKernelFn) -> Self {
        let features = FeatureFlags::scan(module, kernel);
        let param_ptrs = analyze_param_ptrs(kernel);
        Self {
            module,
            kernel,
            features,
            param_ptrs,
            out: String::with_capacity(4096),
            indent: 0,
            next_loop_id: 0,
            next_tmp_id: 0,
            switch_depth: 0,
            loop_stack: Vec::new(),
        }
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn msl_scalar_ty(ty: GpuScalarType) -> Result<&'static str, MetalError> {
        match ty {
            GpuScalarType::Bool => Ok("bool"),
            GpuScalarType::I32 => Ok("int32_t"),
            GpuScalarType::U32 => Ok("uint32_t"),
            GpuScalarType::I64 => Ok("int64_t"),
            GpuScalarType::U64 => Ok("uint64_t"),
            GpuScalarType::F32 => Ok("float"),
            GpuScalarType::F64 => Err(MetalError {
                message: "MSL 3.x does not support 64-bit floating point (f64)".into(),
            }),
        }
    }

    fn zero_init(ty: GpuScalarType) -> &'static str {
        match ty {
            GpuScalarType::Bool => "false",
            GpuScalarType::I32 => "0",
            GpuScalarType::U32 => "0u",
            GpuScalarType::I64 => "0LL",
            GpuScalarType::U64 => "0ULL",
            GpuScalarType::F32 => "0.0f",
            GpuScalarType::F64 => "0.0",
        }
    }

    fn emit(&mut self) -> Result<(), MetalError> {
        if self.features.uses_f64 {
            return Err(MetalError {
                message: "MSL 3.x does not support 64-bit floating point (f64)".into(),
            });
        }

        let [wx, wy, wz] = self.kernel.workgroup_size;
        self.line("// Generated by njvm-metal (native MSL 3.x, zero MoltenVK)");
        self.line(&format!("// njvm_workgroup_size: {wx} {wy} {wz}"));
        self.line("#include <metal_stdlib>");
        self.line("#include <metal_atomic>");
        self.line("using namespace metal;");
        self.out.push('\n');

        // Parameter struct (1:1 byte-offset layout with Vulkan push constants)
        if !self.kernel.params.is_empty() {
            self.line("struct NjvmParams {");
            self.indent += 1;
            let mut cur_off = 0u32;
            let mut pad_idx = 0u32;
            for (i, p) in self.kernel.params.iter().enumerate() {
                if p.offset > cur_off {
                    let pad = p.offset - cur_off;
                    self.line(&format!("uint8_t _pad{pad_idx}[{pad}];"));
                    pad_idx += 1;
                    cur_off = p.offset;
                }
                let ty = Self::msl_scalar_ty(p.ty)?;
                self.line(&format!("{ty} arg{i};"));
                cur_off += p.ty.byte_size();
            }
            self.indent -= 1;
            self.line("};");
            self.out.push('\n');
        }

        // Build kernel signature parameters
        let mut kparams: Vec<String> = Vec::new();
        if !self.kernel.params.is_empty() {
            kparams.push("constant NjvmParams& _njvm_params [[buffer(0)]]".into());
        }
        let need_gid = self.features.builtins.iter().any(|b| {
            matches!(
                b,
                GpuBuiltin::GlobalInvocationIdX
                    | GpuBuiltin::GlobalInvocationIdY
                    | GpuBuiltin::GlobalInvocationIdZ
            )
        });
        let need_lid = self.features.builtins.iter().any(|b| {
            matches!(
                b,
                GpuBuiltin::LocalInvocationIdX
                    | GpuBuiltin::LocalInvocationIdY
                    | GpuBuiltin::LocalInvocationIdZ
            )
        });
        let need_wid = self.features.builtins.iter().any(|b| {
            matches!(
                b,
                GpuBuiltin::WorkgroupIdX | GpuBuiltin::WorkgroupIdY | GpuBuiltin::WorkgroupIdZ
            )
        });
        let need_ng = self.features.builtins.iter().any(|b| {
            matches!(
                b,
                GpuBuiltin::NumWorkgroupsX
                    | GpuBuiltin::NumWorkgroupsY
                    | GpuBuiltin::NumWorkgroupsZ
            )
        });
        if need_gid {
            kparams.push("uint3 _njvm_gid [[thread_position_in_grid]]".into());
        }
        if need_lid {
            kparams.push("uint3 _njvm_lid [[thread_position_in_threadgroup]]".into());
        }
        if need_wid {
            kparams.push("uint3 _njvm_wid [[threadgroup_position_in_grid]]".into());
        }
        if need_ng {
            kparams.push("uint3 _njvm_ng [[threadgroups_per_grid]]".into());
        }
        if self.features.builtins.contains(&GpuBuiltin::SubgroupId) {
            kparams.push("uint32_t _njvm_sg_id [[simdgroup_index_in_threadgroup]]".into());
        }
        if self
            .features
            .builtins
            .contains(&GpuBuiltin::SubgroupLocalInvocationId)
        {
            kparams.push("uint32_t _njvm_sg_lid [[thread_index_in_simdgroup]]".into());
        }
        if self.features.builtins.contains(&GpuBuiltin::SubgroupSize) {
            kparams.push("uint32_t _njvm_sg_size [[threads_per_simdgroup]]".into());
        }

        self.line(&format!("kernel void {}(", self.kernel.name));
        self.indent += 1;
        for (i, kp) in kparams.iter().enumerate() {
            let comma = if i + 1 < kparams.len() { "," } else { "" };
            self.line(&format!("{kp}{comma}"));
        }
        self.indent -= 1;
        self.line(") {");
        self.indent += 1;

        // Workgroup-shared (threadgroup) variables
        for (i, sv) in self.module.shared_vars.iter().enumerate() {
            let idx = i as u32;
            if self.features.atomic_shared_vars.contains(&idx) {
                if sv.elem_ty.is_64() {
                    return Err(MetalError {
                        message: format!(
                            "shared variable '{}' uses 64-bit threadgroup atomics, unsupported in MSL",
                            sv.name
                        ),
                    });
                }
                self.line(&format!(
                    "threadgroup atomic_uint _sh_{i}[{}]; // {}",
                    sv.elem_count, sv.name
                ));
            } else {
                let ty = Self::msl_scalar_ty(sv.elem_ty)?;
                self.line(&format!(
                    "threadgroup {ty} _sh_{i}[{}]; // {}",
                    sv.elem_count, sv.name
                ));
            }
        }

        // Private call stack and argument register file
        if self.kernel.call_stack_slots > 0 {
            self.line(&format!(
                "uint64_t _call_stack[{}];",
                self.kernel.call_stack_slots
            ));
        }
        if self.kernel.arg_reg_slots > 0 {
            self.line(&format!(
                "uint64_t _arg_regs[{}];",
                self.kernel.arg_reg_slots
            ));
        }

        // Base device pointers with __restrict aliasing hints (hoisted out of loops)
        let mut emitted_ptrs = false;
        for i in 0..self.param_ptrs.len() {
            let info = self.param_ptrs[i];
            let elem_ty = info
                .uniform_width
                .and_then(mem_width_msl_ty)
                .unwrap_or("uint8_t");
            match info.kind {
                ParamPtrKind::ReadOnly => {
                    self.line(&format!(
                        "device const {elem_ty}* __restrict _p{i} = reinterpret_cast<device const {elem_ty}*>(_njvm_params.arg{i});"
                    ));
                    emitted_ptrs = true;
                }
                ParamPtrKind::ReadWrite => {
                    self.line(&format!(
                        "device {elem_ty}* __restrict _p{i} = reinterpret_cast<device {elem_ty}*>(_njvm_params.arg{i});"
                    ));
                    emitted_ptrs = true;
                }
                ParamPtrKind::None => {}
            }
        }
        if emitted_ptrs {
            self.out.push('\n');
        }

        // Private scalar locals
        for (i, &ty) in self.kernel.locals.iter().enumerate() {
            let mty = Self::msl_scalar_ty(ty)?;
            let z = Self::zero_init(ty);
            self.line(&format!("{mty} _l{i} = {z};"));
        }

        if !self.module.shared_vars.is_empty()
            || self.kernel.call_stack_slots > 0
            || self.kernel.arg_reg_slots > 0
            || !self.kernel.locals.is_empty()
        {
            self.out.push('\n');
        }

        // Kernel body
        self.emit_stmts(&self.kernel.body)?;

        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_stmts(&mut self, stmts: &[GpuStmt]) -> Result<(), MetalError> {
        for s in stmts {
            self.emit_stmt(s)?;
        }
        Ok(())
    }

    fn shared_index_expr(&self, var_idx: u32, byte_offset: &GpuExpr) -> Result<String, MetalError> {
        let sv = &self.module.shared_vars[var_idx as usize];
        let elem_bytes = sv.elem_ty.byte_size() as u64;
        if let Some(idx) = extract_scaled_index(byte_offset, elem_bytes) {
            let idx_s = self.emit_expr(&idx)?;
            if self.expr_scalar_ty(&idx) == Some(GpuScalarType::U32) {
                return Ok(idx_s);
            }
            return Ok(format!("static_cast<uint32_t>({idx_s})"));
        }
        let off = self.emit_expr(byte_offset)?;
        let shift = sv.elem_ty.byte_size().trailing_zeros();
        if shift == 0 {
            Ok(format!("static_cast<uint32_t>({off})"))
        } else {
            Ok(format!("(static_cast<uint32_t>({off}) >> {shift}u)"))
        }
    }

    fn cast_scalar_expr(
        expr: String,
        from: GpuScalarType,
        to: GpuScalarType,
    ) -> Result<String, MetalError> {
        if from == to {
            return Ok(expr);
        }
        let dst = Self::msl_scalar_ty(to)?;
        if from.byte_size() == to.byte_size()
            && from != GpuScalarType::Bool
            && to != GpuScalarType::Bool
        {
            Ok(format!("as_type<{dst}>({expr})"))
        } else {
            Ok(format!("static_cast<{dst}>({expr})"))
        }
    }

    fn expr_scalar_ty(&self, e: &GpuExpr) -> Option<GpuScalarType> {
        match e {
            GpuExpr::BoolConst(_) => Some(GpuScalarType::Bool),
            GpuExpr::Const { ty, .. } => Some(*ty),
            GpuExpr::LocalGet(i) => self.kernel.locals.get(*i as usize).copied(),
            GpuExpr::ParamGet(i) => self.kernel.params.get(*i as usize).map(|p| p.ty),
            GpuExpr::Builtin(_) => Some(GpuScalarType::U32),
            GpuExpr::CallStackLoad { .. } | GpuExpr::ArgRegLoad(_) => Some(GpuScalarType::U64),
            GpuExpr::GlobalLoad { width, .. } | GpuExpr::SharedLoad { width, .. } => {
                Some(width.scalar_type())
            }
            GpuExpr::Binary { res_ty, .. } => Some(*res_ty),
            GpuExpr::Unary { ty, .. } | GpuExpr::Select { ty, .. } => Some(*ty),
            GpuExpr::Convert { to, .. } | GpuExpr::Bitcast { to, .. } => Some(*to),
        }
    }

    fn emit_typed_global_ref(
        &self,
        addr: &GpuExpr,
        width: GpuMemWidth,
        is_load: bool,
    ) -> Result<Option<String>, MetalError> {
        let Some((p, off)) = extract_param_base(addr) else {
            return Ok(None);
        };
        let Some(&info) = self.param_ptrs.get(p as usize) else {
            return Ok(None);
        };
        let usable = match info.kind {
            ParamPtrKind::ReadOnly => is_load,
            ParamPtrKind::ReadWrite => true,
            ParamPtrKind::None => false,
        };
        if !usable || info.uniform_width != Some(width) {
            return Ok(None);
        }
        let elem_bytes = mem_width_byte_size(width);
        match off {
            None => Ok(Some(format!("_p{p}[0u]"))),
            Some(off_expr) => {
                if let Some(idx) = extract_scaled_index(&off_expr, elem_bytes) {
                    let idx_s = self.emit_expr(&idx)?;
                    Ok(Some(format!("_p{p}[{idx_s}]")))
                } else {
                    Ok(None)
                }
            }
        }
    }

    fn emit_global_addr(&self, addr: &GpuExpr, is_load: bool) -> Result<String, MetalError> {
        if let Some((p, off)) = extract_param_base(addr) {
            if let Some(&info) = self.param_ptrs.get(p as usize) {
                let usable = match info.kind {
                    ParamPtrKind::ReadOnly => is_load,
                    ParamPtrKind::ReadWrite => true,
                    ParamPtrKind::None => false,
                };
                if usable {
                    let byte_base = if info.uniform_width.is_some() {
                        if info.kind == ParamPtrKind::ReadOnly {
                            format!("reinterpret_cast<device const uint8_t*>(_p{p})")
                        } else {
                            format!("reinterpret_cast<device uint8_t*>(_p{p})")
                        }
                    } else {
                        format!("_p{p}")
                    };
                    return match off {
                        None => Ok(byte_base),
                        Some(off_expr) => {
                            let o = self.emit_expr(&off_expr)?;
                            Ok(format!("({byte_base} + ({o}))"))
                        }
                    };
                }
            }
        }
        self.emit_expr(addr)
    }

    fn emit_stmt(&mut self, stmt: &GpuStmt) -> Result<(), MetalError> {
        match stmt {
            GpuStmt::Nop => {}
            GpuStmt::LocalSet { idx, val } => {
                let v = self.emit_expr(val)?;
                let dst_ty = self.kernel.locals[*idx as usize];
                if self.expr_scalar_ty(val) == Some(dst_ty) {
                    self.line(&format!("_l{idx} = {v};"));
                } else {
                    let mty = Self::msl_scalar_ty(dst_ty)?;
                    self.line(&format!("_l{idx} = static_cast<{mty}>({v});"));
                }
            }
            GpuStmt::CallStackStore { index, val } => {
                let i = self.emit_expr(index)?;
                let v = self.emit_expr(val)?;
                self.line(&format!("_call_stack[{i}] = {v};"));
            }
            GpuStmt::ArgRegStore { slot, val } => {
                let v = self.emit_expr(val)?;
                self.line(&format!("_arg_regs[{slot}u] = {v};"));
            }
            GpuStmt::GlobalStore {
                addr, val, width, ..
            } => {
                let v = self.emit_expr(val)?;
                let (ptr_ty, cast_val) = match width {
                    GpuMemWidth::I8 => ("int8_t", format!("static_cast<int8_t>({v})")),
                    GpuMemWidth::U8 => ("uint8_t", format!("static_cast<uint8_t>({v})")),
                    GpuMemWidth::I16 => ("int16_t", format!("static_cast<int16_t>({v})")),
                    GpuMemWidth::U16 => ("uint16_t", format!("static_cast<uint16_t>({v})")),
                    GpuMemWidth::I32 => ("int32_t", format!("static_cast<int32_t>({v})")),
                    GpuMemWidth::I64 => ("int64_t", format!("static_cast<int64_t>({v})")),
                    GpuMemWidth::U64 => ("uint64_t", format!("static_cast<uint64_t>({v})")),
                    GpuMemWidth::F32 => ("float", v),
                    GpuMemWidth::F64 => {
                        return Err(MetalError {
                            message: "MSL 3.x does not support f64 global store".into(),
                        });
                    }
                };
                if let Some(tref) = self.emit_typed_global_ref(addr, *width, false)? {
                    self.line(&format!("{tref} = {cast_val};"));
                } else {
                    let a = self.emit_global_addr(addr, false)?;
                    self.line(&format!(
                        "*reinterpret_cast<device {ptr_ty}*>({a}) = {cast_val};"
                    ));
                }
            }
            GpuStmt::SharedStore {
                var_idx,
                byte_offset,
                val,
                width,
            } => {
                let idx_expr = self.shared_index_expr(*var_idx, byte_offset)?;
                let raw_v = self.emit_expr(val)?;
                let sv = &self.module.shared_vars[*var_idx as usize];
                let val_ty = width.scalar_type();
                if self.features.atomic_shared_vars.contains(var_idx) {
                    let u32_v = Self::cast_scalar_expr(raw_v, val_ty, GpuScalarType::U32)?;
                    self.line(&format!(
                        "atomic_store_explicit(&_sh_{var_idx}[{idx_expr}], {u32_v}, memory_order_relaxed);"
                    ));
                } else {
                    let cast_v = Self::cast_scalar_expr(raw_v, val_ty, sv.elem_ty)?;
                    self.line(&format!("_sh_{var_idx}[{idx_expr}] = {cast_v};"));
                }
            }
            GpuStmt::GlobalVolatileLoad {
                addr, width, dest, ..
            } => {
                let a = self.emit_global_addr(addr, true)?;
                let expr = match width {
                    GpuMemWidth::I8 => format!(
                        "static_cast<int32_t>(*reinterpret_cast<device const volatile int8_t*>({a}))"
                    ),
                    GpuMemWidth::U8 => format!(
                        "static_cast<uint32_t>(*reinterpret_cast<device const volatile uint8_t*>({a}))"
                    ),
                    GpuMemWidth::I16 => format!(
                        "static_cast<int32_t>(*reinterpret_cast<device const volatile int16_t*>({a}))"
                    ),
                    GpuMemWidth::U16 => format!(
                        "static_cast<uint32_t>(*reinterpret_cast<device const volatile uint16_t*>({a}))"
                    ),
                    GpuMemWidth::I32 => {
                        format!("(*reinterpret_cast<device const volatile int32_t*>({a}))")
                    }
                    GpuMemWidth::I64 => {
                        format!("(*reinterpret_cast<device const volatile int64_t*>({a}))")
                    }
                    GpuMemWidth::U64 => {
                        format!("(*reinterpret_cast<device const volatile uint64_t*>({a}))")
                    }
                    GpuMemWidth::F32 => {
                        format!("(*reinterpret_cast<device const volatile float*>({a}))")
                    }
                    GpuMemWidth::F64 => {
                        return Err(MetalError {
                            message: "MSL 3.x does not support f64 global volatile load".into(),
                        });
                    }
                };
                let dst_ty = self.kernel.locals[*dest as usize];
                let cast = Self::cast_scalar_expr(expr, width.scalar_type(), dst_ty)?;
                self.line(&format!("_l{dest} = {cast};"));
            }
            GpuStmt::SharedVolatileLoad {
                var_idx,
                byte_offset,
                dest,
                ..
            } => {
                let idx_expr = self.shared_index_expr(*var_idx, byte_offset)?;
                let sv = &self.module.shared_vars[*var_idx as usize];
                let dst_ty = self.kernel.locals[*dest as usize];
                let (load, from_ty) = if self.features.atomic_shared_vars.contains(var_idx) {
                    (
                        format!("atomic_load_explicit(&_sh_{var_idx}[{idx_expr}], memory_order_relaxed)"),
                        GpuScalarType::U32,
                    )
                } else {
                    let elem_msl = Self::msl_scalar_ty(sv.elem_ty)?;
                    (
                        format!("(*reinterpret_cast<threadgroup volatile {elem_msl}*>(&_sh_{var_idx}[{idx_expr}]))"),
                        sv.elem_ty,
                    )
                };
                let cast = Self::cast_scalar_expr(load, from_ty, dst_ty)?;
                self.line(&format!("_l{dest} = {cast};"));
            }
            GpuStmt::GlobalVolatileStore {
                addr, val, width, ..
            } => {
                let v = self.emit_expr(val)?;
                let (ptr_ty, cast_val) = match width {
                    GpuMemWidth::I8 => ("int8_t", format!("static_cast<int8_t>({v})")),
                    GpuMemWidth::U8 => ("uint8_t", format!("static_cast<uint8_t>({v})")),
                    GpuMemWidth::I16 => ("int16_t", format!("static_cast<int16_t>({v})")),
                    GpuMemWidth::U16 => ("uint16_t", format!("static_cast<uint16_t>({v})")),
                    GpuMemWidth::I32 => ("int32_t", format!("static_cast<int32_t>({v})")),
                    GpuMemWidth::I64 => ("int64_t", format!("static_cast<int64_t>({v})")),
                    GpuMemWidth::U64 => ("uint64_t", format!("static_cast<uint64_t>({v})")),
                    GpuMemWidth::F32 => ("float", v),
                    GpuMemWidth::F64 => {
                        return Err(MetalError {
                            message: "MSL 3.x does not support f64 global volatile store".into(),
                        });
                    }
                };
                let a = self.emit_global_addr(addr, false)?;
                self.line(&format!(
                    "*reinterpret_cast<device volatile {ptr_ty}*>({a}) = {cast_val};"
                ));
            }
            GpuStmt::SharedVolatileStore {
                var_idx,
                byte_offset,
                val,
                width,
            } => {
                let idx_expr = self.shared_index_expr(*var_idx, byte_offset)?;
                let raw_v = self.emit_expr(val)?;
                let sv = &self.module.shared_vars[*var_idx as usize];
                let val_ty = width.scalar_type();
                if self.features.atomic_shared_vars.contains(var_idx) {
                    let u32_v = Self::cast_scalar_expr(raw_v, val_ty, GpuScalarType::U32)?;
                    self.line(&format!(
                        "atomic_store_explicit(&_sh_{var_idx}[{idx_expr}], {u32_v}, memory_order_relaxed);"
                    ));
                } else {
                    let cast_v = Self::cast_scalar_expr(raw_v, val_ty, sv.elem_ty)?;
                    let elem_msl = Self::msl_scalar_ty(sv.elem_ty)?;
                    self.line(&format!(
                        "*reinterpret_cast<threadgroup volatile {elem_msl}*>(&_sh_{var_idx}[{idx_expr}]) = {cast_v};"
                    ));
                }
            }
            GpuStmt::GlobalAtomic {
                op,
                width,
                addr,
                val,
                replacement,
                dest,
            } => {
                if *width == 8 && !matches!(op, AtomicOp::Fence | AtomicOp::Wait | AtomicOp::Notify)
                {
                    return Err(MetalError {
                        message: format!(
                            "64-bit global atomic {op:?} is unsupported in MSL 3.x (atomic_ulong only supports min/max)"
                        ),
                    });
                }
                let a = self.emit_expr(addr)?;
                let ptr_expr = format!("reinterpret_cast<device atomic_uint*>({a})");
                self.emit_atomic_op(
                    *op,
                    "device",
                    "atomic_uint",
                    "uint32_t",
                    false,
                    &ptr_expr,
                    val.as_ref(),
                    replacement.as_ref(),
                    *dest,
                )?;
            }
            GpuStmt::SharedAtomic {
                op,
                var_idx,
                byte_offset,
                val,
                replacement,
                dest,
            } => {
                let idx_expr = self.shared_index_expr(*var_idx, byte_offset)?;
                let ptr_expr = format!("&_sh_{var_idx}[{idx_expr}]");
                self.emit_atomic_op(
                    *op,
                    "threadgroup",
                    "atomic_uint",
                    "uint32_t",
                    false,
                    &ptr_expr,
                    val.as_ref(),
                    replacement.as_ref(),
                    *dest,
                )?;
            }
            GpuStmt::Barrier { kind, scope } => {
                match (kind, scope) {
                    (GpuBarrierKind::Control, GpuScope::Subgroup)
                    | (GpuBarrierKind::Memory, GpuScope::Subgroup) => {
                        self.line("simdgroup_barrier(mem_flags::mem_threadgroup);");
                    }
                    (GpuBarrierKind::Control, GpuScope::Workgroup)
                    | (GpuBarrierKind::Memory, GpuScope::Workgroup) => {
                        self.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
                    }
                    (GpuBarrierKind::Control, GpuScope::Device)
                    | (GpuBarrierKind::Memory, GpuScope::Device) => {
                        self.line("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);");
                    }
                }
            }
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.emit_expr(cond)?;
                let cond_str = if c.starts_with('(') && c.ends_with(')') {
                    c.as_str()
                } else {
                    ""
                };
                if !cond_str.is_empty() {
                    self.line(&format!("if {cond_str} {{"));
                } else {
                    self.line(&format!("if ({c}) {{"));
                }
                self.indent += 1;
                self.emit_stmts(then_body)?;
                self.indent -= 1;
                if else_body.is_empty() {
                    self.line("}");
                } else {
                    self.line("} else {");
                    self.indent += 1;
                    self.emit_stmts(else_body)?;
                    self.indent -= 1;
                    self.line("}");
                }
            }
            GpuStmt::Switch {
                scrutinee,
                cases,
                default,
            } => {
                let scr = self.emit_expr(scrutinee)?;
                self.line(&format!("switch ({scr}) {{"));
                self.indent += 1;
                self.switch_depth += 1;
                let ends_term = |stmts: &[GpuStmt]| -> bool {
                    matches!(
                        stmts.last(),
                        Some(GpuStmt::Break | GpuStmt::Continue | GpuStmt::Return)
                    )
                };
                for (val, body) in cases {
                    self.line(&format!("case {val}u: {{"));
                    self.indent += 1;
                    self.emit_stmts(body)?;
                    if !ends_term(body) {
                        self.line("break;");
                    }
                    self.indent -= 1;
                    self.line("}");
                }
                self.line("default: {");
                self.indent += 1;
                self.emit_stmts(default)?;
                if !ends_term(default) {
                    self.line("break;");
                }
                self.indent -= 1;
                self.line("}");
                self.switch_depth -= 1;
                self.indent -= 1;
                self.line("}");
                // Propagate Break targeting an enclosing Loop out of nested switches.
                if let Some(&frame) = self.loop_stack.last() {
                    if frame.needs_brk && self.switch_depth >= frame.switch_depth_at_entry {
                        self.line(&format!("if (_brk_{}) {{ break; }}", frame.id));
                    }
                }
            }
            GpuStmt::Loop { body, .. } => {
                let lid = self.next_loop_id;
                self.next_loop_id += 1;
                let needs_brk = loop_needs_brk_flag(body, false);
                if needs_brk {
                    self.line(&format!("bool _brk_{lid} = false;"));
                }
                if let Some(GpuStmt::If {
                    cond,
                    then_body,
                    else_body,
                }) = body.first()
                {
                    if else_body.is_empty()
                        && then_body.len() == 1
                        && matches!(then_body[0], GpuStmt::Break)
                    {
                        let keep_cond = negate_cond_expr(cond);
                        let c = self.emit_expr(&keep_cond)?;
                        if c.starts_with('(') && c.ends_with(')') {
                            self.line(&format!("while {c} {{"));
                        } else {
                            self.line(&format!("while ({c}) {{"));
                        }
                        self.indent += 1;
                        self.loop_stack.push(LoopFrame {
                            id: lid,
                            switch_depth_at_entry: self.switch_depth,
                            needs_brk,
                        });
                        self.emit_stmts(&body[1..])?;
                        self.loop_stack.pop();
                        self.indent -= 1;
                        self.line("}");
                        return Ok(());
                    }
                }
                self.line("while (true) {");
                self.indent += 1;
                self.loop_stack.push(LoopFrame {
                    id: lid,
                    switch_depth_at_entry: self.switch_depth,
                    needs_brk,
                });
                self.emit_stmts(body)?;
                self.loop_stack.pop();
                self.indent -= 1;
                self.line("}");
            }
            GpuStmt::Break => {
                let frame = *self.loop_stack.last().ok_or_else(|| MetalError {
                    message: "Break outside Loop".into(),
                })?;
                if self.switch_depth > frame.switch_depth_at_entry {
                    self.line(&format!("_brk_{} = true; break;", frame.id));
                } else {
                    self.line("break;");
                }
            }
            GpuStmt::Continue => {
                if self.loop_stack.is_empty() {
                    return Err(MetalError {
                        message: "Continue outside Loop".into(),
                    });
                }
                self.line("continue;");
            }
            GpuStmt::Return => {
                self.line("return;");
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_atomic_op(
        &mut self,
        op: AtomicOp,
        addr_space: &str,
        atomic_ty: &str,
        val_ty: &str,
        is64: bool,
        ptr_expr: &str,
        val: Option<&GpuExpr>,
        replacement: Option<&GpuExpr>,
        dest: Option<u32>,
    ) -> Result<(), MetalError> {
        let tid = self.next_tmp_id;
        self.next_tmp_id += 1;
        self.line("{");
        self.indent += 1;
        self.line(&format!("{addr_space} {atomic_ty}* _ap{tid} = {ptr_expr};"));
        let mut has_res = false;
        match op {
            AtomicOp::Load => {
                self.line(&format!(
                    "{val_ty} _ar{tid} = atomic_load_explicit(_ap{tid}, memory_order_relaxed);"
                ));
                has_res = true;
            }
            AtomicOp::Store => {
                let v = self.emit_expr(val.unwrap())?;
                self.line(&format!(
                    "atomic_store_explicit(_ap{tid}, static_cast<{val_ty}>({v}), memory_order_relaxed);"
                ));
            }
            AtomicOp::Add
            | AtomicOp::Sub
            | AtomicOp::And
            | AtomicOp::Or
            | AtomicOp::Xor
            | AtomicOp::Xchg => {
                let v = self.emit_expr(val.unwrap())?;
                let fn_name = match op {
                    AtomicOp::Add => "atomic_fetch_add_explicit",
                    AtomicOp::Sub => "atomic_fetch_sub_explicit",
                    AtomicOp::And => "atomic_fetch_and_explicit",
                    AtomicOp::Or => "atomic_fetch_or_explicit",
                    AtomicOp::Xor => "atomic_fetch_xor_explicit",
                    AtomicOp::Xchg => "atomic_exchange_explicit",
                    _ => unreachable!(),
                };
                self.line(&format!(
                    "{val_ty} _ar{tid} = {fn_name}(_ap{tid}, static_cast<{val_ty}>({v}), memory_order_relaxed);"
                ));
                has_res = true;
            }
            AtomicOp::Cmpxchg => {
                let exp = self.emit_expr(val.unwrap())?;
                let des = self.emit_expr(replacement.unwrap())?;
                self.line(&format!(
                    "{val_ty} _exp{tid} = static_cast<{val_ty}>({exp});"
                ));
                self.line(&format!("{val_ty} _orig{tid} = _exp{tid};"));
                self.line(&format!(
                    "{val_ty} _des{tid} = static_cast<{val_ty}>({des});"
                ));
                self.line(&format!(
                    "while (!atomic_compare_exchange_weak_explicit(_ap{tid}, &_exp{tid}, _des{tid}, memory_order_relaxed, memory_order_relaxed)) {{ if (_exp{tid} != _orig{tid}) {{ break; }} }}"
                ));
                self.line(&format!("{val_ty} _ar{tid} = _exp{tid};"));
                has_res = true;
            }
            AtomicOp::Fence => {
                self.line(
                    "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);",
                );
            }
            AtomicOp::Wait | AtomicOp::Notify => {}
        }
        if let (Some(d), true) = (dest, has_res) {
            let dst_ty = self.kernel.locals[d as usize];
            let src_ty = if is64 {
                GpuScalarType::U64
            } else {
                GpuScalarType::U32
            };
            let cast = Self::cast_scalar_expr(format!("_ar{tid}"), src_ty, dst_ty)?;
            self.line(&format!("_l{d} = {cast};"));
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_expr(&self, expr: &GpuExpr) -> Result<String, MetalError> {
        match expr {
            GpuExpr::BoolConst(b) => Ok(if *b { "true" } else { "false" }.into()),
            GpuExpr::Const { ty, val } => Ok(match (ty, val) {
                (GpuScalarType::I32, ConstVal::I32(v)) => {
                    if *v == i32::MIN {
                        "int32_t(-2147483647 - 1)".into()
                    } else {
                        format!("int32_t({v})")
                    }
                }
                (GpuScalarType::U32, ConstVal::I32(v)) => format!("uint32_t({}u)", *v as u32),
                (GpuScalarType::I64, ConstVal::I64(v)) => {
                    if *v == i64::MIN {
                        "int64_t(-9223372036854775807LL - 1LL)".into()
                    } else {
                        format!("int64_t({v}LL)")
                    }
                }
                (GpuScalarType::U64, ConstVal::I64(v)) => format!("uint64_t({}ULL)", *v as u64),
                (GpuScalarType::I64, ConstVal::I32(v)) => format!("int64_t({}LL)", *v as i64),
                (GpuScalarType::U64, ConstVal::I32(v)) => {
                    format!("uint64_t({}ULL)", *v as u32 as u64)
                }
                (GpuScalarType::F32, ConstVal::F32(bits)) => {
                    format!("as_type<float>(uint32_t(0x{bits:08x}u))")
                }
                (GpuScalarType::F64, _) => {
                    return Err(MetalError {
                        message: "MSL 3.x does not support f64 constants".into(),
                    });
                }
                (GpuScalarType::Bool, ConstVal::I32(v)) => {
                    if *v != 0 { "true" } else { "false" }.into()
                }
                _ => "int32_t(0)".into(),
            }),
            GpuExpr::LocalGet(idx) => Ok(format!("_l{idx}")),
            GpuExpr::ParamGet(idx) => Ok(format!("_njvm_params.arg{idx}")),
            GpuExpr::Builtin(b) => {
                let [wx, wy, wz] = self.kernel.workgroup_size;
                Ok(match b {
                    GpuBuiltin::GlobalInvocationIdX => "_njvm_gid.x".into(),
                    GpuBuiltin::GlobalInvocationIdY => "_njvm_gid.y".into(),
                    GpuBuiltin::GlobalInvocationIdZ => "_njvm_gid.z".into(),
                    GpuBuiltin::LocalInvocationIdX => "_njvm_lid.x".into(),
                    GpuBuiltin::LocalInvocationIdY => "_njvm_lid.y".into(),
                    GpuBuiltin::LocalInvocationIdZ => "_njvm_lid.z".into(),
                    GpuBuiltin::WorkgroupIdX => "_njvm_wid.x".into(),
                    GpuBuiltin::WorkgroupIdY => "_njvm_wid.y".into(),
                    GpuBuiltin::WorkgroupIdZ => "_njvm_wid.z".into(),
                    GpuBuiltin::WorkgroupSizeX => format!("uint32_t({wx}u)"),
                    GpuBuiltin::WorkgroupSizeY => format!("uint32_t({wy}u)"),
                    GpuBuiltin::WorkgroupSizeZ => format!("uint32_t({wz}u)"),
                    GpuBuiltin::NumWorkgroupsX => "_njvm_ng.x".into(),
                    GpuBuiltin::NumWorkgroupsY => "_njvm_ng.y".into(),
                    GpuBuiltin::NumWorkgroupsZ => "_njvm_ng.z".into(),
                    GpuBuiltin::SubgroupId => "_njvm_sg_id".into(),
                    GpuBuiltin::SubgroupLocalInvocationId => "_njvm_sg_lid".into(),
                    GpuBuiltin::SubgroupSize => "_njvm_sg_size".into(),
                })
            }
            GpuExpr::CallStackLoad { index } => {
                let i = self.emit_expr(index)?;
                Ok(format!("_call_stack[{i}]"))
            }
            GpuExpr::ArgRegLoad(slot) => Ok(format!("_arg_regs[{slot}u]")),
            GpuExpr::GlobalLoad { addr, width, .. } => {
                if let Some(tref) = self.emit_typed_global_ref(addr, *width, true)? {
                    return Ok(match width {
                        GpuMemWidth::I8 | GpuMemWidth::I16 => {
                            format!("static_cast<int32_t>({tref})")
                        }
                        GpuMemWidth::U8 | GpuMemWidth::U16 => {
                            format!("static_cast<uint32_t>({tref})")
                        }
                        GpuMemWidth::I32
                        | GpuMemWidth::I64
                        | GpuMemWidth::U64
                        | GpuMemWidth::F32 => tref,
                        GpuMemWidth::F64 => {
                            return Err(MetalError {
                                message: "MSL 3.x does not support f64 global load".into(),
                            });
                        }
                    });
                }
                let a = self.emit_global_addr(addr, true)?;
                Ok(match width {
                    GpuMemWidth::I8 => format!(
                        "static_cast<int32_t>(*reinterpret_cast<device const int8_t*>({a}))"
                    ),
                    GpuMemWidth::U8 => format!(
                        "static_cast<uint32_t>(*reinterpret_cast<device const uint8_t*>({a}))"
                    ),
                    GpuMemWidth::I16 => format!(
                        "static_cast<int32_t>(*reinterpret_cast<device const int16_t*>({a}))"
                    ),
                    GpuMemWidth::U16 => format!(
                        "static_cast<uint32_t>(*reinterpret_cast<device const uint16_t*>({a}))"
                    ),
                    GpuMemWidth::I32 => format!("(*reinterpret_cast<device const int32_t*>({a}))"),
                    GpuMemWidth::I64 => format!("(*reinterpret_cast<device const int64_t*>({a}))"),
                    GpuMemWidth::U64 => format!("(*reinterpret_cast<device const uint64_t*>({a}))"),
                    GpuMemWidth::F32 => format!("(*reinterpret_cast<device const float*>({a}))"),
                    GpuMemWidth::F64 => {
                        return Err(MetalError {
                            message: "MSL 3.x does not support f64 global load".into(),
                        });
                    }
                })
            }
            GpuExpr::SharedLoad {
                var_idx,
                byte_offset,
                width,
            } => {
                let idx_expr = self.shared_index_expr(*var_idx, byte_offset)?;
                let sv = &self.module.shared_vars[*var_idx as usize];
                let want = width.scalar_type();
                if self.features.atomic_shared_vars.contains(var_idx) {
                    let load = format!(
                        "atomic_load_explicit(&_sh_{var_idx}[{idx_expr}], memory_order_relaxed)"
                    );
                    Self::cast_scalar_expr(load, GpuScalarType::U32, want)
                } else {
                    let load = format!("_sh_{var_idx}[{idx_expr}]");
                    Self::cast_scalar_expr(load, sv.elem_ty, want)
                }
            }
            GpuExpr::Binary {
                op,
                lhs,
                rhs,
                op_ty,
                res_ty,
            } => {
                let l = self.emit_expr(lhs)?;
                let r = self.emit_expr(rhs)?;
                let is_cmp = matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                );
                if is_cmp {
                    let op_s = match op {
                        BinaryOp::Eq => "==",
                        BinaryOp::Ne => "!=",
                        BinaryOp::Lt => "<",
                        BinaryOp::Le => "<=",
                        BinaryOp::Gt => ">",
                        BinaryOp::Ge => ">=",
                        _ => unreachable!(),
                    };
                    let cmp = format!("({l} {op_s} {r})");
                    if *res_ty == GpuScalarType::Bool {
                        return Ok(cmp);
                    }
                    return Ok(format!("({cmp} ? int32_t(1) : int32_t(0))"));
                }
                match op {
                    BinaryOp::Min => Ok(format!("min({l}, {r})")),
                    BinaryOp::Max => Ok(format!("max({l}, {r})")),
                    BinaryOp::Copysign => Ok(format!("copysign({l}, {r})")),
                    BinaryOp::Rem if op_ty.is_float() => Ok(format!("fmod({l}, {r})")),
                    BinaryOp::Rotl => {
                        let bits = if op_ty.is_64() { 64u32 } else { 32u32 };
                        let uty = if op_ty.is_64() {
                            "uint64_t"
                        } else {
                            "uint32_t"
                        };
                        let mty = Self::msl_scalar_ty(*op_ty)?;
                        let mask = bits - 1;
                        Ok(format!(
                            "static_cast<{mty}>((static_cast<{uty}>({l}) << (static_cast<{uty}>({r}) & {mask}u)) | (static_cast<{uty}>({l}) >> (({bits}u - (static_cast<{uty}>({r}) & {mask}u)) & {mask}u)))"
                        ))
                    }
                    BinaryOp::Rotr => {
                        let bits = if op_ty.is_64() { 64u32 } else { 32u32 };
                        let uty = if op_ty.is_64() {
                            "uint64_t"
                        } else {
                            "uint32_t"
                        };
                        let mty = Self::msl_scalar_ty(*op_ty)?;
                        let mask = bits - 1;
                        Ok(format!(
                            "static_cast<{mty}>((static_cast<{uty}>({l}) >> (static_cast<{uty}>({r}) & {mask}u)) | (static_cast<{uty}>({l}) << (({bits}u - (static_cast<{uty}>({r}) & {mask}u)) & {mask}u)))"
                        ))
                    }
                    _ => {
                        let op_s = match op {
                            BinaryOp::Add => "+",
                            BinaryOp::Sub => "-",
                            BinaryOp::Mul => "*",
                            BinaryOp::Div => "/",
                            BinaryOp::Rem => "%",
                            BinaryOp::And => "&",
                            BinaryOp::Or => "|",
                            BinaryOp::Xor => "^",
                            BinaryOp::Shl => "<<",
                            BinaryOp::Shr => ">>",
                            _ => {
                                return Err(MetalError {
                                    message: format!("unsupported binary op {op:?} on {op_ty:?}"),
                                });
                            }
                        };
                        // Signed integer Add/Sub/Mul wrap cleanly in two's complement via unsigned arithmetic.
                        if op_ty.is_signed_int()
                            && matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
                        {
                            let uty = if op_ty.is_64() {
                                "uint64_t"
                            } else {
                                "uint32_t"
                            };
                            let sty = Self::msl_scalar_ty(*op_ty)?;
                            return Ok(format!(
                                "as_type<{sty}>(as_type<{uty}>({l}) {op_s} as_type<{uty}>({r}))"
                            ));
                        }
                        Ok(format!("({l} {op_s} {r})"))
                    }
                }
            }
            GpuExpr::Unary { op, val, ty } => {
                let v = self.emit_expr(val)?;
                match op {
                    UnaryOp::Neg => {
                        if ty.is_signed_int() {
                            let uty = if ty.is_64() { "uint64_t" } else { "uint32_t" };
                            let sty = Self::msl_scalar_ty(*ty)?;
                            Ok(format!("as_type<{sty}>({uty}(0) - as_type<{uty}>({v}))"))
                        } else {
                            Ok(format!("(-({v}))"))
                        }
                    }
                    UnaryOp::Not => {
                        if *ty == GpuScalarType::Bool {
                            Ok(format!("(!({v}))"))
                        } else {
                            Ok(format!("(~({v}))"))
                        }
                    }
                    UnaryOp::Abs => {
                        if ty.is_float() {
                            Ok(format!("fabs({v})"))
                        } else {
                            Ok(format!("abs({v})"))
                        }
                    }
                    UnaryOp::Sqrt => Ok(format!("sqrt({v})")),
                    UnaryOp::Ceil => Ok(format!("ceil({v})")),
                    UnaryOp::Floor => Ok(format!("floor({v})")),
                    UnaryOp::Trunc => Ok(format!("trunc({v})")),
                    UnaryOp::Nearest => Ok(format!("rint({v})")),
                    UnaryOp::Clz => Ok(format!("clz({v})")),
                    UnaryOp::Ctz => Ok(format!("ctz({v})")),
                    UnaryOp::Popcnt => Ok(format!("popcount({v})")),
                }
            }
            GpuExpr::Convert { from, to, val } => {
                let v = self.emit_expr(val)?;
                if from == to {
                    return Ok(v);
                }
                let dst = Self::msl_scalar_ty(*to)?;
                Ok(format!("static_cast<{dst}>({v})"))
            }
            GpuExpr::Bitcast { from, to, val } => {
                let v = self.emit_expr(val)?;
                Self::cast_scalar_expr(v, *from, *to)
            }
            GpuExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                let c = self.emit_expr(cond)?;
                let t = self.emit_expr(then_val)?;
                let f = self.emit_expr(else_val)?;
                Ok(format!("(({c}) ? ({t}) : ({f}))"))
            }
        }
    }
}
