//! Core-profile WGSL compute shader emitter from GpuModule.
//!
//! Single linear storage-heap memory model (WGSL has no 64-bit physical
//! addressing / buffer_device_address):
//! - All device ("global") memory is one bound storage buffer,
//!   group(0) binding(0) _njvm_heap: array<u32> (or array<atomic<u32>> when the
//!   kernel contains a global atomic RMW/load/store), addressed by byte offset
//!   truncated to u32 (the host runtime places every logical allocation inside
//!   this single heap, so 32-bit offsets are sufficient for any realistic
//!   dispatch and match the "address truncation" strategy permitted by spec).
//! - Kernel scalar parameters are read from group(0) binding(1)
//!   _njvm_params: array<u32>, by GpuParam.offset (always 4-byte aligned; an 8
//!   byte (i64/u64) parameter occupies two consecutive u32 words, matching the
//!   little-endian njvm_gpu_desc_t push-constant-equivalent byte layout used
//!   by the SPIR-V / MSL backends).
//! - Workgroup-shared memory is 'var<workgroup>' arrays of u32 words (or
//!   atomic<u32> words for shared variables that receive atomic ops),
//!   addressed the same way as the heap.
//! - i64/u64 *data* values (not addresses) are soft-simulated as vec2<u32>
//!   (x = low 32 bits, y = high 32 bits). Only the operations needed to
//!   preserve call-stack / indirect-call-argument ABI correctness (zero/sign
//!   extension, truncation, bitcast, bitwise ops, 64-bit add/sub, equality)
//!   are implemented; 64-bit multiply/divide/remainder and signed 64-bit
//!   comparisons are not representable without a 32x32->64 intrinsic in core
//!   WGSL and return an explicit WgslError instead of silently-wrong output.
//! - f64 and 64-bit atomics have no WGSL core representation and always
//!   return an explicit WgslError (never emitted as illegal WGSL).
//! - Subgroup builtins (SubgroupId/SubgroupLocalInvocationId/SubgroupSize)
//!   have no portable builtin in WGSL core (only in the non-core "subgroups"
//!   extension) and return an explicit WgslError; WorkgroupSize{X,Y,Z} are
//!   compile-time constants and are folded to literals from the kernel's
//!   @workgroup_size instead.

use std::collections::HashSet;

use njvm_gpu_lower::{GpuExpr, GpuKernelFn, GpuMemWidth, GpuModule, GpuScalarType, GpuStmt};
use njvm_ir::{AtomicOp, BinaryOp, ConstVal, GpuBarrierKind, GpuBuiltin, GpuScope, UnaryOp};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WgslError {
    pub message: String,
}

impl std::fmt::Display for WgslError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for WgslError {}

fn err<T>(msg: impl Into<String>) -> Result<T, WgslError> {
    Err(WgslError {
        message: msg.into(),
    })
}

/// Emit core-profile WGSL compute shader source for module.kernels[kernel_idx].
pub fn emit_kernel_wgsl(module: &GpuModule, kernel_idx: usize) -> Result<String, WgslError> {
    let kernel = module.kernels.get(kernel_idx).ok_or_else(|| WgslError {
        message: format!(
            "kernel index {kernel_idx} out of range (len {})",
            module.kernels.len()
        ),
    })?;
    let mut b = WgslBuilder::new(module, kernel)?;
    b.emit()?;
    Ok(b.out)
}

struct FeatureFlags {
    builtins: HashSet<GpuBuiltin>,
    global_atomic_used: bool,
    atomic_shared_vars: HashSet<u32>,
    uses_f64: bool,
    uses_i64: bool,
}

impl FeatureFlags {
    fn scan(module: &GpuModule, k: &GpuKernelFn) -> Self {
        let mut f = Self {
            builtins: HashSet::new(),
            global_atomic_used: false,
            atomic_shared_vars: HashSet::new(),
            uses_f64: false,
            uses_i64: false,
        };
        for p in &k.params {
            if p.ty == GpuScalarType::F64 {
                f.uses_f64 = true;
            }
            if p.ty.is_64() && p.ty != GpuScalarType::F64 {
                f.uses_i64 = true;
            }
        }
        for &l in &k.locals {
            if l == GpuScalarType::F64 {
                f.uses_f64 = true;
            }
            if l.is_64() && l != GpuScalarType::F64 {
                f.uses_i64 = true;
            }
        }
        for sv in &module.shared_vars {
            if sv.elem_ty == GpuScalarType::F64 {
                f.uses_f64 = true;
            }
        }
        if k.call_stack_slots > 0 || k.arg_reg_slots > 0 {
            f.uses_i64 = true;
        }
        f.scan_stmts(&k.body);
        f
    }

    fn scan_stmts(&mut self, stmts: &[GpuStmt]) {
        for s in stmts {
            match s {
                GpuStmt::LocalSet { val, .. } | GpuStmt::ArgRegStore { val, .. } => {
                    self.scan_expr(val)
                }
                GpuStmt::CallStackStore { index, val } => {
                    self.scan_expr(index);
                    self.scan_expr(val);
                }
                GpuStmt::GlobalStore {
                    addr, val, width, ..
                } => {
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    if matches!(*width, GpuMemWidth::I64 | GpuMemWidth::U64) {
                        self.uses_i64 = true;
                    }
                    self.scan_expr(addr);
                    self.scan_expr(val);
                }
                GpuStmt::GlobalVolatileStore {
                    addr, val, width, ..
                } => {
                    self.global_atomic_used = true;
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    if matches!(*width, GpuMemWidth::I64 | GpuMemWidth::U64) {
                        self.uses_i64 = true;
                    }
                    self.scan_expr(addr);
                    self.scan_expr(val);
                }
                GpuStmt::SharedStore {
                    byte_offset,
                    val,
                    width,
                    ..
                } => {
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    if matches!(*width, GpuMemWidth::I64 | GpuMemWidth::U64) {
                        self.uses_i64 = true;
                    }
                    self.scan_expr(byte_offset);
                    self.scan_expr(val);
                }
                GpuStmt::SharedVolatileStore {
                    var_idx,
                    byte_offset,
                    val,
                    width,
                } => {
                    self.atomic_shared_vars.insert(*var_idx);
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    if matches!(*width, GpuMemWidth::I64 | GpuMemWidth::U64) {
                        self.uses_i64 = true;
                    }
                    self.scan_expr(byte_offset);
                    self.scan_expr(val);
                }
                GpuStmt::GlobalVolatileLoad { addr, width, .. } => {
                    self.global_atomic_used = true;
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    if matches!(*width, GpuMemWidth::I64 | GpuMemWidth::U64) {
                        self.uses_i64 = true;
                    }
                    self.scan_expr(addr);
                }
                GpuStmt::SharedVolatileLoad {
                    var_idx,
                    byte_offset,
                    width,
                    ..
                } => {
                    self.atomic_shared_vars.insert(*var_idx);
                    if *width == GpuMemWidth::F64 {
                        self.uses_f64 = true;
                    }
                    if matches!(*width, GpuMemWidth::I64 | GpuMemWidth::U64) {
                        self.uses_i64 = true;
                    }
                    self.scan_expr(byte_offset);
                }
                GpuStmt::GlobalAtomic {
                    addr,
                    val,
                    replacement,
                    ..
                } => {
                    self.global_atomic_used = true;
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
                if ty.is_64() && *ty != GpuScalarType::F64 {
                    self.uses_i64 = true;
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
                if matches!(*width, GpuMemWidth::I64 | GpuMemWidth::U64) {
                    self.uses_i64 = true;
                }
                self.scan_expr(addr);
            }
            GpuExpr::SharedLoad {
                byte_offset, width, ..
            } => {
                if *width == GpuMemWidth::F64 {
                    self.uses_f64 = true;
                }
                if matches!(*width, GpuMemWidth::I64 | GpuMemWidth::U64) {
                    self.uses_i64 = true;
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
                if op_ty.is_64() && *op_ty != GpuScalarType::F64 {
                    self.uses_i64 = true;
                }
                self.scan_expr(lhs);
                self.scan_expr(rhs);
            }
            GpuExpr::Unary { val, ty, .. } => {
                if *ty == GpuScalarType::F64 {
                    self.uses_f64 = true;
                }
                if ty.is_64() && *ty != GpuScalarType::F64 {
                    self.uses_i64 = true;
                }
                self.scan_expr(val);
            }
            GpuExpr::Convert { from, to, val } | GpuExpr::Bitcast { from, to, val } => {
                if *from == GpuScalarType::F64 || *to == GpuScalarType::F64 {
                    self.uses_f64 = true;
                }
                if (from.is_64() && *from != GpuScalarType::F64)
                    || (to.is_64() && *to != GpuScalarType::F64)
                {
                    self.uses_i64 = true;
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
                if ty.is_64() && *ty != GpuScalarType::F64 {
                    self.uses_i64 = true;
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

fn mem_width_bits(w: GpuMemWidth) -> u32 {
    match w {
        GpuMemWidth::I8 | GpuMemWidth::U8 => 8,
        GpuMemWidth::I16 | GpuMemWidth::U16 => 16,
        GpuMemWidth::I32 | GpuMemWidth::F32 => 32,
        GpuMemWidth::I64 | GpuMemWidth::U64 | GpuMemWidth::F64 => 64,
    }
}

fn mem_width_signed(w: GpuMemWidth) -> bool {
    matches!(
        w,
        GpuMemWidth::I8 | GpuMemWidth::I16 | GpuMemWidth::I32 | GpuMemWidth::I64
    )
}

#[derive(Clone, Copy)]
struct LoopFrame {
    id: u32,
    switch_depth_at_entry: usize,
    needs_brk: bool,
    needs_cont: bool,
}

/// True if a Break targeting the enclosing loop appears textually inside a Switch.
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

/// True if a Continue targeting the enclosing loop appears textually inside a Switch.
fn loop_needs_cont_flag(stmts: &[GpuStmt], inside_switch: bool) -> bool {
    for s in stmts {
        match s {
            GpuStmt::Continue if inside_switch => return true,
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if loop_needs_cont_flag(then_body, inside_switch)
                    || loop_needs_cont_flag(else_body, inside_switch)
                {
                    return true;
                }
            }
            GpuStmt::Switch { cases, default, .. } => {
                if cases.iter().any(|(_, b)| loop_needs_cont_flag(b, true))
                    || loop_needs_cont_flag(default, true)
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

/// Negate a boolean GpuExpr cleanly for 'loop { if (!cond) { break; } ...}' -> while-style emission.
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
        } if !op_ty.is_float() && !op_ty.is_64() => {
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

/// WGSL type name for a scalar GpuScalarType. i64/u64 are soft-simulated as vec2<u32>.
fn wgsl_scalar_ty(ty: GpuScalarType) -> Result<&'static str, WgslError> {
    match ty {
        GpuScalarType::Bool => Ok("bool"),
        GpuScalarType::I32 => Ok("i32"),
        GpuScalarType::U32 => Ok("u32"),
        GpuScalarType::F32 => Ok("f32"),
        GpuScalarType::I64 | GpuScalarType::U64 => Ok("vec2<u32>"),
        GpuScalarType::F64 => err("f64 has no representation in core WGSL"),
    }
}

fn zero_init(ty: GpuScalarType) -> Result<&'static str, WgslError> {
    match ty {
        GpuScalarType::Bool => Ok("false"),
        GpuScalarType::I32 => Ok("0i"),
        GpuScalarType::U32 => Ok("0u"),
        GpuScalarType::F32 => Ok("0.0f"),
        GpuScalarType::I64 | GpuScalarType::U64 => Ok("vec2<u32>(0u, 0u)"),
        GpuScalarType::F64 => err("f64 has no representation in core WGSL"),
    }
}

struct WgslBuilder<'a> {
    module: &'a GpuModule,
    kernel: &'a GpuKernelFn,
    features: FeatureFlags,
    out: String,
    indent: usize,
    next_loop_id: u32,
    next_tmp_id: u32,
    switch_depth: usize,
    loop_stack: Vec<LoopFrame>,
}

impl<'a> WgslBuilder<'a> {
    fn new(module: &'a GpuModule, kernel: &'a GpuKernelFn) -> Result<Self, WgslError> {
        let features = FeatureFlags::scan(module, kernel);
        if features.uses_f64 {
            return err("f64 is not representable in core WGSL (no f64 type)");
        }
        for b in &features.builtins {
            if matches!(
                b,
                GpuBuiltin::SubgroupId
                    | GpuBuiltin::SubgroupLocalInvocationId
                    | GpuBuiltin::SubgroupSize
            ) {
                return err(format!(
                    "{b:?} has no portable builtin in core WGSL (requires the non-core 'subgroups' extension)"
                ));
            }
        }
        Ok(Self {
            module,
            kernel,
            features,
            out: String::new(),
            indent: 0,
            next_loop_id: 0,
            next_tmp_id: 0,
            switch_depth: 0,
            loop_stack: Vec::new(),
        })
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn shared_words(sv: &njvm_gpu_lower::GpuSharedDecl) -> u32 {
        let bytes = sv.elem_count.saturating_mul(sv.elem_ty.byte_size());
        bytes.div_ceil(4).max(1)
    }

    fn emit(&mut self) -> Result<(), WgslError> {
        self.line("// Generated by njvm::wgsl -- do not edit by hand.");
        self.line(&format!(
            "// kernel: {} workgroup_size=({}, {}, {})",
            self.kernel.name,
            self.kernel.workgroup_size[0],
            self.kernel.workgroup_size[1],
            self.kernel.workgroup_size[2]
        ));
        self.out.push('\n');

        let heap_elem = if self.features.global_atomic_used {
            "atomic<u32>"
        } else {
            "u32"
        };
        self.line(&format!(
            "@group(0) @binding(0) var<storage, read_write> _njvm_heap: array<{heap_elem}>;"
        ));
        self.line("@group(0) @binding(1) var<storage, read> _njvm_params: array<u32>;");
        self.out.push('\n');

        for (i, sv) in self.module.shared_vars.iter().enumerate() {
            let words = Self::shared_words(sv);
            let elem = if self.features.atomic_shared_vars.contains(&(i as u32)) {
                "atomic<u32>"
            } else {
                "u32"
            };
            self.line(&format!(
                "var<workgroup> _sh_{i}: array<{elem}, {words}>; // {} ({:?} x {})",
                sv.name, sv.elem_ty, sv.elem_count
            ));
        }
        if !self.module.shared_vars.is_empty() {
            self.out.push('\n');
        }

        if self.features.uses_i64 {
            self.emit_i64_helpers();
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

        let [wx, wy, wz] = self.kernel.workgroup_size;
        self.line(&format!("@compute @workgroup_size({wx}, {wy}, {wz})"));
        self.line(&format!("fn {}(", self.kernel.name));
        self.indent += 1;
        let mut entry_params: Vec<String> = Vec::new();
        if need_gid {
            entry_params.push("@builtin(global_invocation_id) _njvm_gid: vec3<u32>".to_string());
        }
        if need_lid {
            entry_params.push("@builtin(local_invocation_id) _njvm_lid: vec3<u32>".to_string());
        }
        if need_wid {
            entry_params.push("@builtin(workgroup_id) _njvm_wid: vec3<u32>".to_string());
        }
        if need_ng {
            entry_params.push("@builtin(num_workgroups) _njvm_ng: vec3<u32>".to_string());
        }
        for (i, p) in entry_params.iter().enumerate() {
            let comma = if i + 1 < entry_params.len() { "," } else { "" };
            self.line(&format!("{p}{comma}"));
        }
        self.indent -= 1;
        self.line(") {");
        self.indent += 1;

        if self.kernel.call_stack_slots > 0 {
            self.line(&format!(
                "var _call_stack: array<vec2<u32>, {}>;",
                self.kernel.call_stack_slots
            ));
        }
        if self.kernel.arg_reg_slots > 0 {
            self.line(&format!(
                "var _arg_regs: array<vec2<u32>, {}>;",
                self.kernel.arg_reg_slots
            ));
        }
        for (i, &ty) in self.kernel.locals.iter().enumerate() {
            let wty = wgsl_scalar_ty(ty)?;
            let z = zero_init(ty)?;
            self.line(&format!("var _l{i}: {wty} = {z};"));
        }
        if self.kernel.call_stack_slots > 0
            || self.kernel.arg_reg_slots > 0
            || !self.kernel.locals.is_empty()
        {
            self.out.push('\n');
        }

        self.emit_stmts(&self.kernel.body.clone())?;

        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    fn emit_stmts(&mut self, stmts: &[GpuStmt]) -> Result<(), WgslError> {
        for s in stmts {
            self.emit_stmt(s)?;
        }
        Ok(())
    }

    fn emit_i64_helpers(&mut self) {
        self.line("fn _add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {");
        self.line("    let lo = a.x + b.x;");
        self.line("    let carry = select(0u, 1u, lo < a.x);");
        self.line("    return vec2<u32>(lo, a.y + b.y + carry);");
        self.line("}");
        self.line("fn _sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {");
        self.line("    let borrow = select(0u, 1u, a.x < b.x);");
        self.line("    return vec2<u32>(a.x - b.x, a.y - b.y - borrow);");
        self.line("}");
        self.line("fn _and64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x & b.x, a.y & b.y); }");
        self.line("fn _or64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x | b.x, a.y | b.y); }");
        self.line("fn _xor64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x ^ b.x, a.y ^ b.y); }");
        self.line("fn _not64(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(~(a.x), ~(a.y)); }");
        self.line(
            "fn _eq64(a: vec2<u32>, b: vec2<u32>) -> bool { return a.x == b.x && a.y == b.y; }",
        );
        self.line("fn _ne64(a: vec2<u32>, b: vec2<u32>) -> bool { return !(_eq64(a, b)); }");
        self.line("fn _shl64(a: vec2<u32>, n: u32) -> vec2<u32> {");
        self.line("    if (n == 0u) { return a; }");
        self.line(
            "    if (n < 32u) { return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n))); }",
        );
        self.line("    if (n < 64u) { return vec2<u32>(0u, a.x << (n - 32u)); }");
        self.line("    return vec2<u32>(0u, 0u);");
        self.line("}");
        self.line("fn _shr64(a: vec2<u32>, n: u32) -> vec2<u32> {");
        self.line("    if (n == 0u) { return a; }");
        self.line(
            "    if (n < 32u) { return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n); }",
        );
        self.line("    if (n < 64u) { return vec2<u32>(a.y >> (n - 32u), 0u); }");
        self.line("    return vec2<u32>(0u, 0u);");
        self.line("}");
        self.line("fn _ashr64(a: vec2<u32>, n: u32) -> vec2<u32> {");
        self.line("    let sign: u32 = select(0u, 0xFFFFFFFFu, (a.y & 0x80000000u) != 0u);");
        self.line("    if (n == 0u) { return a; }");
        self.line(
            "    if (n < 32u) { return vec2<u32>((a.x >> n) | (a.y << (32u - n)), bitcast<u32>(bitcast<i32>(a.y) >> n)); }",
        );
        self.line(
            "    if (n < 64u) { return vec2<u32>(bitcast<u32>(bitcast<i32>(a.y) >> (n - 32u)), sign); }",
        );
        self.line("    return vec2<u32>(sign, sign);");
        self.line("}");
        self.line("fn _zext64(v: u32) -> vec2<u32> { return vec2<u32>(v, 0u); }");
        self.line("fn _sext64(v: i32) -> vec2<u32> { return vec2<u32>(bitcast<u32>(v), select(0u, 0xFFFFFFFFu, v < 0i)); }");
        self.line("fn _trunc64(v: vec2<u32>) -> u32 { return v.x; }");
        self.out.push('\n');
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

    /// Truncate a (conceptually 64-bit) GPU address expression down to a u32 heap/shared byte
    /// offset. Address arithmetic in the lowered IR is limited to zero-extension and add, which
    /// are both exact modulo 2^32, so taking the low word of the fully-emulated 64-bit result is
    /// bit-identical to truncating a native 64-bit address -- this is the "address truncation"
    /// strategy (heap sizes used by this backend never approach 4 GiB).
    fn addr32(&mut self, e: &GpuExpr) -> Result<String, WgslError> {
        let ty = self.expr_scalar_ty(e);
        match ty {
            Some(GpuScalarType::U32) => self.emit_expr(e),
            Some(GpuScalarType::I32) => {
                let v = self.emit_expr(e)?;
                Ok(format!("bitcast<u32>({v})"))
            }
            Some(GpuScalarType::I64) | Some(GpuScalarType::U64) => self.addr32_64(e),
            _ => err(format!("address expression has non-integer type {ty:?}")),
        }
    }

    /// Evaluate a 64-bit-typed address subexpression down to its low 32 bits directly (rather
    /// than materializing a full vec2<u32> soft-64 value and then truncating), recursing through
    /// the operations that are exact modulo 2^32 -- add/sub/mul/bitwise/shift/negate/bitcast and
    /// the 32->64 extend that this backend's own lowered address arithmetic produces (see
    /// njvm-gpu-lower's divergent-barrier ring-buffer offset and pointer-offset helpers). This
    /// is what makes "address truncation" exact rather than merely approximate: truncating a
    /// 64-bit product/sum/etc. to 32 bits is bit-identical to performing the same operation
    /// directly on the low 32-bit halves (mod 2^32 arithmetic commutes with multiplication,
    /// addition, and bitwise ops; this backend's standing assumption that every heap/shared
    /// address's high word is always zero makes it exact for shift too).
    fn addr32_64(&mut self, e: &GpuExpr) -> Result<String, WgslError> {
        match e {
            GpuExpr::Const { ty, val } => match (ty, val) {
                (GpuScalarType::I64, ConstVal::I64(v)) | (GpuScalarType::U64, ConstVal::I64(v)) => {
                    Ok(format!("{}u", *v as u64 as u32))
                }
                (GpuScalarType::I64, ConstVal::I32(v)) | (GpuScalarType::U64, ConstVal::I32(v)) => {
                    Ok(format!("{}u", *v as u32))
                }
                _ => err(format!("unsupported 64-bit address constant {val:?}")),
            },
            GpuExpr::Convert { from, to, val } if to.is_64() && !from.is_64() => self.addr32(val),
            GpuExpr::Bitcast {
                from: GpuScalarType::I64,
                to: GpuScalarType::U64,
                val,
            }
            | GpuExpr::Bitcast {
                from: GpuScalarType::U64,
                to: GpuScalarType::I64,
                val,
            } => self.addr32_64(val),
            GpuExpr::Binary {
                op,
                lhs,
                rhs,
                op_ty,
                ..
            } if op_ty.is_64() => {
                let l = self.addr32_64_operand(lhs)?;
                let r = self.addr32_64_operand(rhs)?;
                match op {
                    BinaryOp::Add => Ok(format!("(({l}) + ({r}))")),
                    BinaryOp::Sub => Ok(format!("(({l}) - ({r}))")),
                    BinaryOp::Mul => Ok(format!("(({l}) * ({r}))")),
                    BinaryOp::And => Ok(format!("(({l}) & ({r}))")),
                    BinaryOp::Or => Ok(format!("(({l}) | ({r}))")),
                    BinaryOp::Xor => Ok(format!("(({l}) ^ ({r}))")),
                    BinaryOp::Shl => Ok(format!("(({l}) << (({r}) & 31u))")),
                    BinaryOp::Shr => Ok(format!("(({l}) >> (({r}) & 31u))")),
                    other => err(format!(
                        "unsupported 64-bit address binary op {other:?} (address truncation only supports add/sub/mul/bitwise/shift)"
                    )),
                }
            }
            GpuExpr::Unary { op, val, ty } if ty.is_64() => {
                let v = self.addr32_64(val)?;
                match op {
                    UnaryOp::Neg => Ok(format!("(0u - ({v}))")),
                    UnaryOp::Not => Ok(format!("(~({v}))")),
                    other => err(format!("unsupported 64-bit address unary op {other:?}")),
                }
            }
            GpuExpr::Select {
                cond,
                then_val,
                else_val,
                ty,
            } if ty.is_64() => {
                let c = self.emit_expr(cond)?;
                let t = self.addr32_64(then_val)?;
                let e2 = self.addr32_64(else_val)?;
                Ok(format!("select(({e2}), ({t}), ({c}))"))
            }
            _ => {
                let general = self.emit_expr(e)?;
                Ok(format!("({general}).x"))
            }
        }
    }

    /// Like addr32_64, but for an operand of a 64-bit binary op which may itself be 32-bit
    /// (e.g. a zero-extended index) -- dispatches on the operand's own type.
    fn addr32_64_operand(&mut self, e: &GpuExpr) -> Result<String, WgslError> {
        match self.expr_scalar_ty(e) {
            Some(GpuScalarType::I64) | Some(GpuScalarType::U64) => self.addr32_64(e),
            _ => self.addr32(e),
        }
    }

    fn word_read(&self, array: &str, atomic: bool, idx: &str) -> String {
        if atomic {
            format!("atomicLoad(&{array}[{idx}])")
        } else {
            format!("{array}[{idx}]")
        }
    }

    fn word_write_stmt(&self, array: &str, atomic: bool, idx: &str, val: &str) -> String {
        if atomic {
            format!("atomicStore(&{array}[{idx}], {val});")
        } else {
            format!("{array}[{idx}] = {val};")
        }
    }

    /// Load a scalar of `width` from word-addressable storage `array` at byte address `a32`.
    /// Returns a WGSL expression whose type is width.scalar_type().
    fn emit_mem_load(
        &mut self,
        array: &str,
        atomic: bool,
        a32: &str,
        width: GpuMemWidth,
    ) -> Result<String, WgslError> {
        if matches!(width, GpuMemWidth::F64) {
            return err("f64 is not representable in core WGSL");
        }
        let bits = mem_width_bits(width);
        if bits == 64 {
            let w0 = self.word_read(array, atomic, &format!("(({a32}) >> 2u)"));
            let w1 = self.word_read(array, atomic, &format!("((({a32}) >> 2u) + 1u)"));
            return Ok(format!("vec2<u32>({w0}, {w1})"));
        }
        let word = self.word_read(array, atomic, &format!("(({a32}) >> 2u)"));
        if bits == 32 {
            return Ok(match width {
                GpuMemWidth::I32 => format!("bitcast<i32>({word})"),
                GpuMemWidth::F32 => format!("bitcast<f32>({word})"),
                _ => word,
            });
        }
        let shift = format!("((({a32}) & 3u) * 8u)");
        let mask: u32 = if bits == 8 { 0xFFu32 } else { 0xFFFFu32 };
        let extracted = format!("(({word}) >> ({shift})) & {mask}u");
        if mem_width_signed(width) {
            let shiftamt = 32 - bits;
            Ok(format!(
                "(bitcast<i32>(({extracted}) << {shiftamt}u) >> {shiftamt}u)"
            ))
        } else {
            Ok(extracted)
        }
    }

    /// Store a scalar of `width` into word-addressable storage `array` at byte address `a32`.
    /// `val` must already be the WGSL text for a value of type width.scalar_type().
    fn emit_mem_store(
        &mut self,
        array: &str,
        atomic: bool,
        a32: &str,
        width: GpuMemWidth,
        val: &str,
    ) -> Result<Vec<String>, WgslError> {
        if matches!(width, GpuMemWidth::F64) {
            return err("f64 is not representable in core WGSL");
        }
        let bits = mem_width_bits(width);
        if bits == 64 {
            let idx0 = format!("(({a32}) >> 2u)");
            let idx1 = format!("((({a32}) >> 2u) + 1u)");
            return Ok(vec![
                self.word_write_stmt(array, atomic, &idx0, &format!("({val}).x")),
                self.word_write_stmt(array, atomic, &idx1, &format!("({val}).y")),
            ]);
        }
        let idx = format!("(({a32}) >> 2u)");
        if bits == 32 {
            let bits_text = match width {
                GpuMemWidth::I32 => format!("bitcast<u32>({val})"),
                GpuMemWidth::F32 => format!("bitcast<u32>({val})"),
                _ => val.to_string(),
            };
            return Ok(vec![self.word_write_stmt(array, atomic, &idx, &bits_text)]);
        }
        let shift = format!("((({a32}) & 3u) * 8u)");
        let mask: u32 = if bits == 8 { 0xFFu32 } else { 0xFFFFu32 };
        let val_bits = if mem_width_signed(width) {
            format!("(bitcast<u32>({val}) & {mask}u)")
        } else {
            format!("(({val}) & {mask}u)")
        };
        let old = self.word_read(array, atomic, &idx);
        let new_word =
            format!("(({old}) & (~({mask}u << ({shift})))) | (({val_bits}) << ({shift}))");
        Ok(vec![self.word_write_stmt(array, atomic, &idx, &new_word)])
    }

    fn global_array(&self) -> (String, bool) {
        ("_njvm_heap".to_string(), self.features.global_atomic_used)
    }

    fn shared_array(&self, var_idx: u32) -> (String, bool) {
        (
            format!("_sh_{var_idx}"),
            self.features.atomic_shared_vars.contains(&var_idx),
        )
    }

    fn cast_to(
        &mut self,
        text: String,
        from: GpuScalarType,
        to: GpuScalarType,
    ) -> Result<String, WgslError> {
        if from == to {
            return Ok(text);
        }
        match (from, to) {
            (GpuScalarType::I32, GpuScalarType::U32) => Ok(format!("bitcast<u32>({text})")),
            (GpuScalarType::U32, GpuScalarType::I32) => Ok(format!("bitcast<i32>({text})")),
            (GpuScalarType::I64, GpuScalarType::U64) | (GpuScalarType::U64, GpuScalarType::I64) => {
                Ok(text)
            }
            (GpuScalarType::U32, GpuScalarType::U64) => Ok(format!("_zext64({text})")),
            (GpuScalarType::U32, GpuScalarType::I64) => Ok(format!("_zext64({text})")),
            (GpuScalarType::I32, GpuScalarType::I64) => Ok(format!("_sext64({text})")),
            (GpuScalarType::I32, GpuScalarType::U64) => Ok(format!("_sext64({text})")),
            (GpuScalarType::I64, GpuScalarType::U32) | (GpuScalarType::U64, GpuScalarType::U32) => {
                Ok(format!("_trunc64({text})"))
            }
            (GpuScalarType::I64, GpuScalarType::I32) | (GpuScalarType::U64, GpuScalarType::I32) => {
                Ok(format!("bitcast<i32>(_trunc64({text}))"))
            }
            (GpuScalarType::I32 | GpuScalarType::U32, GpuScalarType::Bool) => {
                Ok(format!("(({text}) != {})", zero_init(from)?))
            }
            (GpuScalarType::I64 | GpuScalarType::U64, GpuScalarType::Bool) => {
                Ok(format!("_ne64({text}, vec2<u32>(0u, 0u))"))
            }
            (GpuScalarType::Bool, GpuScalarType::I32) => {
                Ok(format!("select(i32(0), i32(1), {text})"))
            }
            (GpuScalarType::Bool, GpuScalarType::U32) => Ok(format!("select(0u, 1u, {text})")),
            (GpuScalarType::Bool, GpuScalarType::I64 | GpuScalarType::U64) => Ok(format!(
                "select(vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), {text})"
            )),
            (GpuScalarType::F32, GpuScalarType::I32) => Ok(format!("i32({text})")),
            (GpuScalarType::F32, GpuScalarType::U32) => Ok(format!("u32({text})")),
            (GpuScalarType::I32, GpuScalarType::F32) => Ok(format!("f32({text})")),
            (GpuScalarType::U32, GpuScalarType::F32) => Ok(format!("f32({text})")),
            _ => err(format!("unsupported WGSL cast from {from:?} to {to:?}")),
        }
    }

    fn emit_stmt(&mut self, stmt: &GpuStmt) -> Result<(), WgslError> {
        match stmt {
            GpuStmt::Nop => {}
            GpuStmt::LocalSet { idx, val } => {
                let v = self.emit_expr(val)?;
                let dst_ty = self.kernel.locals[*idx as usize];
                let from_ty = self.expr_scalar_ty(val).unwrap_or(dst_ty);
                let v = self.cast_to(v, from_ty, dst_ty)?;
                self.line(&format!("_l{idx} = {v};"));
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
                let a32 = self.addr32(addr)?;
                let v = self.emit_expr(val)?;
                let (arr, atomic) = self.global_array();
                for line in self.emit_mem_store(&arr, atomic, &a32, *width, &v)? {
                    self.line(&line);
                }
            }
            GpuStmt::GlobalVolatileStore {
                addr, val, width, ..
            } => {
                let a32 = self.addr32(addr)?;
                let v = self.emit_expr(val)?;
                let (arr, _atomic) = self.global_array();
                // Volatile stores always go through atomic ops for coherency, regardless of
                // whether this kernel also has RMW atomics elsewhere.
                for line in self.emit_mem_store(&arr, true, &a32, *width, &v)? {
                    self.line(&line);
                }
            }
            GpuStmt::SharedStore {
                var_idx,
                byte_offset,
                val,
                width,
            } => {
                let a32 = self.addr32(byte_offset)?;
                let v = self.emit_expr(val)?;
                let (arr, atomic) = self.shared_array(*var_idx);
                for line in self.emit_mem_store(&arr, atomic, &a32, *width, &v)? {
                    self.line(&line);
                }
            }
            GpuStmt::SharedVolatileStore {
                var_idx,
                byte_offset,
                val,
                width,
            } => {
                let a32 = self.addr32(byte_offset)?;
                let v = self.emit_expr(val)?;
                let (arr, _atomic) = self.shared_array(*var_idx);
                for line in self.emit_mem_store(&arr, true, &a32, *width, &v)? {
                    self.line(&line);
                }
            }
            GpuStmt::GlobalVolatileLoad {
                addr, width, dest, ..
            } => {
                let a32 = self.addr32(addr)?;
                let (arr, _atomic) = self.global_array();
                let loaded = self.emit_mem_load(&arr, true, &a32, *width)?;
                let dst_ty = self.kernel.locals[*dest as usize];
                let casted = self.cast_to(loaded, width.scalar_type(), dst_ty)?;
                self.line(&format!("_l{dest} = {casted};"));
            }
            GpuStmt::SharedVolatileLoad {
                var_idx,
                byte_offset,
                width,
                dest,
            } => {
                let a32 = self.addr32(byte_offset)?;
                let (arr, _atomic) = self.shared_array(*var_idx);
                let loaded = self.emit_mem_load(&arr, true, &a32, *width)?;
                let dst_ty = self.kernel.locals[*dest as usize];
                let casted = self.cast_to(loaded, width.scalar_type(), dst_ty)?;
                self.line(&format!("_l{dest} = {casted};"));
            }
            GpuStmt::GlobalAtomic {
                op,
                width,
                addr,
                val,
                replacement,
                dest,
            } => {
                self.emit_atomic(
                    *op,
                    *width,
                    addr,
                    val.as_ref(),
                    replacement.as_ref(),
                    *dest,
                    true,
                    0,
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
                self.emit_atomic(
                    *op,
                    4,
                    byte_offset,
                    val.as_ref(),
                    replacement.as_ref(),
                    *dest,
                    false,
                    *var_idx,
                )?;
            }
            GpuStmt::Barrier { kind, scope } => match (kind, scope) {
                (GpuBarrierKind::Memory, GpuScope::Workgroup)
                | (GpuBarrierKind::Memory, GpuScope::Subgroup) => {
                    self.line("storageBarrier();");
                }
                (GpuBarrierKind::Memory, GpuScope::Device) => {
                    self.line("storageBarrier();");
                }
                (GpuBarrierKind::Control, _) => {
                    self.line("workgroupBarrier();");
                    self.line("storageBarrier();");
                }
            },
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.emit_expr(cond)?;
                self.line(&format!("if ({c}) {{"));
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
                for (val, body) in cases {
                    self.line(&format!("case {val}u: {{"));
                    self.indent += 1;
                    self.emit_stmts(body)?;
                    self.line("break;");
                    self.indent -= 1;
                    self.line("}");
                }
                self.line("default: {");
                self.indent += 1;
                self.emit_stmts(default)?;
                self.line("break;");
                self.indent -= 1;
                self.line("}");
                self.switch_depth -= 1;
                self.indent -= 1;
                self.line("}");
                if let Some(&frame) = self.loop_stack.last() {
                    if self.switch_depth >= frame.switch_depth_at_entry {
                        if frame.needs_brk {
                            self.line(&format!("if (_brk_{}) {{ break; }}", frame.id));
                        }
                        if frame.needs_cont {
                            self.line(&format!(
                                "if (_cont_{0}) {{ _cont_{0} = false; continue; }}",
                                frame.id
                            ));
                        }
                    }
                }
            }
            GpuStmt::Loop { body, .. } => {
                let lid = self.next_loop_id;
                self.next_loop_id += 1;
                let needs_brk = loop_needs_brk_flag(body, false);
                let needs_cont = loop_needs_cont_flag(body, false);
                if needs_brk {
                    self.line(&format!("var _brk_{lid}: bool = false;"));
                }
                if needs_cont {
                    self.line(&format!("var _cont_{lid}: bool = false;"));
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
                        self.line(&format!("while ({c}) {{"));
                        self.indent += 1;
                        self.loop_stack.push(LoopFrame {
                            id: lid,
                            switch_depth_at_entry: self.switch_depth,
                            needs_brk,
                            needs_cont,
                        });
                        self.emit_stmts(&body[1..])?;
                        self.loop_stack.pop();
                        self.indent -= 1;
                        self.line("}");
                        return Ok(());
                    }
                }
                self.line("loop {");
                self.indent += 1;
                self.loop_stack.push(LoopFrame {
                    id: lid,
                    switch_depth_at_entry: self.switch_depth,
                    needs_brk,
                    needs_cont,
                });
                self.emit_stmts(body)?;
                self.loop_stack.pop();
                self.indent -= 1;
                self.line("}");
            }
            GpuStmt::Break => {
                let frame = *self.loop_stack.last().ok_or_else(|| WgslError {
                    message: "Break outside Loop".into(),
                })?;
                if self.switch_depth > frame.switch_depth_at_entry {
                    self.line(&format!("_brk_{} = true; break;", frame.id));
                } else {
                    self.line("break;");
                }
            }
            GpuStmt::Continue => {
                let frame = *self.loop_stack.last().ok_or_else(|| WgslError {
                    message: "Continue outside Loop".into(),
                })?;
                if self.switch_depth > frame.switch_depth_at_entry {
                    self.line(&format!("_cont_{} = true; break;", frame.id));
                } else {
                    self.line("continue;");
                }
            }
            GpuStmt::Return => {
                self.line("return;");
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_atomic(
        &mut self,
        op: AtomicOp,
        width: u8,
        addr_or_offset: &GpuExpr,
        val: Option<&GpuExpr>,
        replacement: Option<&GpuExpr>,
        dest: Option<u32>,
        is_global: bool,
        shared_var_idx: u32,
    ) -> Result<(), WgslError> {
        if width != 4 {
            return err("64-bit atomics have no representation in core WGSL (only atomic<i32>/atomic<u32> exist)");
        }
        let a32 = self.addr32(addr_or_offset)?;
        let (arr, _atomic) = if is_global {
            self.global_array()
        } else {
            self.shared_array(shared_var_idx)
        };
        let idx = format!("(({a32}) >> 2u)");
        let ptr = format!("&{arr}[{idx}]");
        let tid = self.next_tmp_id;
        self.next_tmp_id += 1;
        let mut has_res = true;
        match op {
            AtomicOp::Load => {
                self.line(&format!("let _ar{tid} = atomicLoad({ptr});"));
            }
            AtomicOp::Store => {
                let v = self.emit_expr(val.unwrap())?;
                self.line(&format!("atomicStore({ptr}, {v});"));
                has_res = false;
            }
            AtomicOp::Add
            | AtomicOp::Sub
            | AtomicOp::And
            | AtomicOp::Or
            | AtomicOp::Xor
            | AtomicOp::Xchg => {
                let v = self.emit_expr(val.unwrap())?;
                let fn_name = match op {
                    AtomicOp::Add => "atomicAdd",
                    AtomicOp::Sub => "atomicSub",
                    AtomicOp::And => "atomicAnd",
                    AtomicOp::Or => "atomicOr",
                    AtomicOp::Xor => "atomicXor",
                    AtomicOp::Xchg => "atomicExchange",
                    _ => unreachable!(),
                };
                self.line(&format!("let _ar{tid} = {fn_name}({ptr}, {v});"));
            }
            AtomicOp::Cmpxchg => {
                let exp = self.emit_expr(val.unwrap())?;
                let des = self.emit_expr(replacement.unwrap())?;
                self.line(&format!("var _exp{tid}: u32 = {exp};"));
                self.line(&format!("let _orig{tid}: u32 = _exp{tid};"));
                self.line(&format!("let _des{tid}: u32 = {des};"));
                self.line("loop {");
                self.indent += 1;
                self.line(&format!(
                    "let _cas{tid} = atomicCompareExchangeWeak({ptr}, _exp{tid}, _des{tid});"
                ));
                self.line(&format!(
                    "if (_cas{tid}.exchanged) {{ _exp{tid} = _cas{tid}.old_value; break; }}"
                ));
                self.line(&format!("_exp{tid} = _cas{tid}.old_value;"));
                self.line(&format!("if (_exp{tid} != _orig{tid}) {{ break; }}"));
                self.indent -= 1;
                self.line("}");
                self.line(&format!("let _ar{tid} = _exp{tid};"));
            }
            AtomicOp::Fence => {
                self.line("workgroupBarrier();");
                self.line("storageBarrier();");
                has_res = false;
            }
            AtomicOp::Wait | AtomicOp::Notify => {
                has_res = false;
            }
        }
        if let (Some(d), true) = (dest, has_res) {
            let dst_ty = self.kernel.locals[d as usize];
            let casted = self.cast_to(format!("_ar{tid}"), GpuScalarType::U32, dst_ty)?;
            self.line(&format!("_l{d} = {casted};"));
        }
        Ok(())
    }

    fn emit_expr(&mut self, expr: &GpuExpr) -> Result<String, WgslError> {
        match expr {
            GpuExpr::BoolConst(b) => Ok(if *b { "true" } else { "false" }.into()),
            GpuExpr::Const { ty, val } => match (ty, val) {
                (GpuScalarType::I32, ConstVal::I32(v)) => {
                    if *v == i32::MIN {
                        Ok("i32(-2147483647 - 1)".into())
                    } else {
                        Ok(format!("i32({v})"))
                    }
                }
                (GpuScalarType::U32, ConstVal::I32(v)) => Ok(format!("{}u", *v as u32)),
                (GpuScalarType::F32, ConstVal::F32(bits)) => {
                    Ok(format!("bitcast<f32>({bits}u)"))
                }
                (GpuScalarType::I64, ConstVal::I64(v)) | (GpuScalarType::U64, ConstVal::I64(v)) => {
                    let bits = *v as u64;
                    Ok(format!("vec2<u32>({}u, {}u)", bits as u32, (bits >> 32) as u32))
                }
                (GpuScalarType::I64, ConstVal::I32(v)) | (GpuScalarType::U64, ConstVal::I32(v)) => {
                    let bits = *v as i64 as u64;
                    Ok(format!("vec2<u32>({}u, {}u)", bits as u32, (bits >> 32) as u32))
                }
                (GpuScalarType::F64, _) => err("f64 is not representable in core WGSL"),
                _ => err(format!("unsupported constant {val:?} of type {ty:?}")),
            },
            GpuExpr::LocalGet(i) => Ok(format!("_l{i}")),
            GpuExpr::ParamGet(p) => {
                let param = self.kernel.params.get(*p as usize).ok_or_else(|| WgslError {
                    message: format!("param index {p} out of range"),
                })?;
                let off = param.offset / 4;
                match param.ty {
                    GpuScalarType::I32 => Ok(format!("bitcast<i32>(_njvm_params[{off}u])")),
                    GpuScalarType::U32 => Ok(format!("_njvm_params[{off}u]")),
                    GpuScalarType::F32 => Ok(format!("bitcast<f32>(_njvm_params[{off}u])")),
                    GpuScalarType::I64 | GpuScalarType::U64 => Ok(format!(
                        "vec2<u32>(_njvm_params[{off}u], _njvm_params[{}u])",
                        off + 1
                    )),
                    other => err(format!("unsupported param type {other:?}")),
                }
            }
            GpuExpr::Builtin(b) => match b {
                GpuBuiltin::GlobalInvocationIdX => Ok("_njvm_gid.x".into()),
                GpuBuiltin::GlobalInvocationIdY => Ok("_njvm_gid.y".into()),
                GpuBuiltin::GlobalInvocationIdZ => Ok("_njvm_gid.z".into()),
                GpuBuiltin::LocalInvocationIdX => Ok("_njvm_lid.x".into()),
                GpuBuiltin::LocalInvocationIdY => Ok("_njvm_lid.y".into()),
                GpuBuiltin::LocalInvocationIdZ => Ok("_njvm_lid.z".into()),
                GpuBuiltin::WorkgroupIdX => Ok("_njvm_wid.x".into()),
                GpuBuiltin::WorkgroupIdY => Ok("_njvm_wid.y".into()),
                GpuBuiltin::WorkgroupIdZ => Ok("_njvm_wid.z".into()),
                GpuBuiltin::NumWorkgroupsX => Ok("_njvm_ng.x".into()),
                GpuBuiltin::NumWorkgroupsY => Ok("_njvm_ng.y".into()),
                GpuBuiltin::NumWorkgroupsZ => Ok("_njvm_ng.z".into()),
                GpuBuiltin::WorkgroupSizeX => Ok(format!("{}u", self.kernel.workgroup_size[0])),
                GpuBuiltin::WorkgroupSizeY => Ok(format!("{}u", self.kernel.workgroup_size[1])),
                GpuBuiltin::WorkgroupSizeZ => Ok(format!("{}u", self.kernel.workgroup_size[2])),
                GpuBuiltin::SubgroupId
                | GpuBuiltin::SubgroupLocalInvocationId
                | GpuBuiltin::SubgroupSize => err(format!(
                    "{b:?} has no portable builtin in core WGSL (requires the non-core 'subgroups' extension)"
                )),
            },
            GpuExpr::CallStackLoad { index } => {
                let i = self.emit_expr(index)?;
                Ok(format!("_call_stack[{i}]"))
            }
            GpuExpr::ArgRegLoad(slot) => Ok(format!("_arg_regs[{slot}u]")),
            GpuExpr::GlobalLoad { addr, width, .. } => {
                let a32 = self.addr32(addr)?;
                let (arr, atomic) = self.global_array();
                self.emit_mem_load(&arr, atomic, &a32, *width)
            }
            GpuExpr::SharedLoad {
                var_idx,
                byte_offset,
                width,
            } => {
                let a32 = self.addr32(byte_offset)?;
                let (arr, atomic) = self.shared_array(*var_idx);
                self.emit_mem_load(&arr, atomic, &a32, *width)
            }
            GpuExpr::Binary {
                op,
                lhs,
                rhs,
                op_ty,
                res_ty,
            } => self.emit_binary(*op, lhs, rhs, *op_ty, *res_ty),
            GpuExpr::Unary { op, val, ty } => self.emit_unary(*op, val, *ty),
            GpuExpr::Convert { from, to, val } => {
                let v = self.emit_expr(val)?;
                self.cast_to(v, *from, *to)
            }
            GpuExpr::Bitcast { from, to, val } => {
                let v = self.emit_expr(val)?;
                if from == to {
                    return Ok(v);
                }
                match (from, to) {
                    (GpuScalarType::I64, GpuScalarType::U64)
                    | (GpuScalarType::U64, GpuScalarType::I64) => Ok(v),
                    (GpuScalarType::I32 | GpuScalarType::U32 | GpuScalarType::F32, _)
                        if matches!(to, GpuScalarType::I32 | GpuScalarType::U32 | GpuScalarType::F32) =>
                    {
                        let to_ty = wgsl_scalar_ty(*to)?;
                        Ok(format!("bitcast<{to_ty}>({v})"))
                    }
                    _ => err(format!("unsupported WGSL bitcast from {from:?} to {to:?}")),
                }
            }
            GpuExpr::Select {
                cond,
                then_val,
                else_val,
                ty,
            } => {
                let c = self.emit_expr(cond)?;
                let t = self.emit_expr(then_val)?;
                let e = self.emit_expr(else_val)?;
                if *ty == GpuScalarType::Bool {
                    Ok(format!("(({c}) && ({t})) || (!({c}) && ({e}))"))
                } else {
                    Ok(format!("select(({e}), ({t}), ({c}))"))
                }
            }
        }
    }

    fn emit_binary(
        &mut self,
        op: BinaryOp,
        lhs: &GpuExpr,
        rhs: &GpuExpr,
        op_ty: GpuScalarType,
        res_ty: GpuScalarType,
    ) -> Result<String, WgslError> {
        if op_ty == GpuScalarType::Bool {
            let l = self.emit_expr(lhs)?;
            let r = self.emit_expr(rhs)?;
            let cond = match op {
                BinaryOp::And => format!("(({l}) && ({r}))"),
                BinaryOp::Or => format!("(({l}) || ({r}))"),
                BinaryOp::Xor | BinaryOp::Ne => format!("(({l}) != ({r}))"),
                BinaryOp::Eq => format!("(({l}) == ({r}))"),
                other => return err(format!("unsupported bool binary op {other:?}")),
            };
            return self.cast_to(cond, GpuScalarType::Bool, res_ty);
        }
        if op_ty.is_64() {
            let l = self.emit_expr(lhs)?;
            let r = self.emit_expr(rhs)?;
            return match op {
                BinaryOp::Add => Ok(format!("_add64({l}, {r})")),
                BinaryOp::Sub => Ok(format!("_sub64({l}, {r})")),
                BinaryOp::And => Ok(format!("_and64({l}, {r})")),
                BinaryOp::Or => Ok(format!("_or64({l}, {r})")),
                BinaryOp::Xor => Ok(format!("_xor64({l}, {r})")),
                BinaryOp::Shl => {
                    let n = self.addr32(rhs)?;
                    Ok(format!("_shl64({l}, {n})"))
                }
                BinaryOp::Shr => {
                    let n = self.addr32(rhs)?;
                    if op_ty == GpuScalarType::I64 {
                        Ok(format!("_ashr64({l}, {n})"))
                    } else {
                        Ok(format!("_shr64({l}, {n})"))
                    }
                }
                BinaryOp::Eq => self.cast_to(format!("_eq64({l}, {r})"), GpuScalarType::Bool, res_ty),
                BinaryOp::Ne => self.cast_to(format!("_ne64({l}, {r})"), GpuScalarType::Bool, res_ty),
                other => err(format!(
                    "64-bit binary op {other:?} has no core-WGSL representation (no 32x32->64 intrinsic; vec2<u32> soft-64 only supports add/sub/bitwise/shift/equality)"
                )),
            };
        }
        let l = self.emit_expr(lhs)?;
        let r = self.emit_expr(rhs)?;
        let is_float = op_ty.is_float();
        match op {
            BinaryOp::Add => Ok(format!("(({l}) + ({r}))")),
            BinaryOp::Sub => Ok(format!("(({l}) - ({r}))")),
            BinaryOp::Mul => Ok(format!("(({l}) * ({r}))")),
            BinaryOp::Div => Ok(format!("(({l}) / ({r}))")),
            BinaryOp::Rem => Ok(format!("(({l}) % ({r}))")),
            BinaryOp::And if !is_float => Ok(format!("(({l}) & ({r}))")),
            BinaryOp::Or if !is_float => Ok(format!("(({l}) | ({r}))")),
            BinaryOp::Xor if !is_float => Ok(format!("(({l}) ^ ({r}))")),
            BinaryOp::Shl if !is_float => Ok(format!("(({l}) << (bitcast<u32>({r}) & 31u))")),
            BinaryOp::Shr if !is_float => Ok(format!("(({l}) >> (bitcast<u32>({r}) & 31u))")),
            BinaryOp::Rotl if !is_float => {
                let uty = if op_ty == GpuScalarType::I32 {
                    "bitcast<u32>"
                } else {
                    ""
                };
                let l32 = if uty.is_empty() {
                    l.clone()
                } else {
                    format!("{uty}({l})")
                };
                let expr = format!(
                    "select((({l32}) << (n{{0}})) | (({l32}) >> (32u - (n{{0}}))), ({l32}), (n{{0}}) == 0u)"
                );
                let n = format!("(bitcast<u32>({r}) & 31u)");
                let expr = expr.replace("n{0}", &n);
                if op_ty == GpuScalarType::I32 {
                    Ok(format!("bitcast<i32>({expr})"))
                } else {
                    Ok(expr)
                }
            }
            BinaryOp::Rotr if !is_float => {
                let uty = if op_ty == GpuScalarType::I32 {
                    "bitcast<u32>"
                } else {
                    ""
                };
                let l32 = if uty.is_empty() {
                    l.clone()
                } else {
                    format!("{uty}({l})")
                };
                let n = format!("(bitcast<u32>({r}) & 31u)");
                let expr = format!(
                    "select((({l32}) >> ({n})) | (({l32}) << (32u - ({n}))), ({l32}), ({n}) == 0u)"
                );
                if op_ty == GpuScalarType::I32 {
                    Ok(format!("bitcast<i32>({expr})"))
                } else {
                    Ok(expr)
                }
            }
            BinaryOp::Lt => self.cast_to(format!("(({l}) < ({r}))"), GpuScalarType::Bool, res_ty),
            BinaryOp::Le => self.cast_to(format!("(({l}) <= ({r}))"), GpuScalarType::Bool, res_ty),
            BinaryOp::Gt => self.cast_to(format!("(({l}) > ({r}))"), GpuScalarType::Bool, res_ty),
            BinaryOp::Ge => self.cast_to(format!("(({l}) >= ({r}))"), GpuScalarType::Bool, res_ty),
            BinaryOp::Eq => self.cast_to(format!("(({l}) == ({r}))"), GpuScalarType::Bool, res_ty),
            BinaryOp::Ne => self.cast_to(format!("(({l}) != ({r}))"), GpuScalarType::Bool, res_ty),
            BinaryOp::Min => Ok(format!("min(({l}), ({r}))")),
            BinaryOp::Max => Ok(format!("max(({l}), ({r}))")),
            BinaryOp::Copysign if is_float => {
                Ok(format!("select(-abs({l}), abs({l}), ({r}) >= 0.0f)"))
            }
            other => err(format!(
                "unsupported binary op {other:?} on {op_ty:?} (res_ty {res_ty:?})"
            )),
        }
    }

    fn emit_unary(
        &mut self,
        op: UnaryOp,
        val: &GpuExpr,
        ty: GpuScalarType,
    ) -> Result<String, WgslError> {
        let v = self.emit_expr(val)?;
        if ty.is_64() {
            return match op {
                UnaryOp::Neg => Ok(format!("_sub64(vec2<u32>(0u, 0u), {v})")),
                UnaryOp::Not => Ok(format!("_not64({v})")),
                other => err(format!("unsupported 64-bit unary op {other:?}")),
            };
        }
        match op {
            UnaryOp::Neg => {
                if ty.is_float() {
                    Ok(format!("(-({v}))"))
                } else if ty == GpuScalarType::U32 {
                    Ok(format!("(0u - ({v}))"))
                } else {
                    Ok(format!("(-({v}))"))
                }
            }
            UnaryOp::Not => {
                if ty == GpuScalarType::Bool {
                    Ok(format!("(!({v}))"))
                } else {
                    Ok(format!("(~({v}))"))
                }
            }
            UnaryOp::Abs => Ok(format!("abs({v})")),
            UnaryOp::Sqrt => Ok(format!("sqrt({v})")),
            UnaryOp::Ceil => Ok(format!("ceil({v})")),
            UnaryOp::Floor => Ok(format!("floor({v})")),
            UnaryOp::Trunc => Ok(format!("trunc({v})")),
            UnaryOp::Nearest => Ok(format!("round({v})")),
            UnaryOp::Clz => Ok(format!("countLeadingZeros({v})")),
            UnaryOp::Ctz => Ok(format!("countTrailingZeros({v})")),
            UnaryOp::Popcnt => Ok(format!("countOneBits({v})")),
        }
    }
}
