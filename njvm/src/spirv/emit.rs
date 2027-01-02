//! SPIR-V 1.5 (Vulkan 1.2+, PhysicalStorageBuffer64) emitter from `GpuModule`.

use std::collections::{BTreeMap, HashMap, HashSet};

use njvm_gpu_lower::{GpuExpr, GpuKernelFn, GpuMemWidth, GpuModule, GpuScalarType, GpuStmt};
use njvm_ir::{AtomicOp, BinaryOp, ConstVal, GpuBarrierKind, GpuBuiltin, GpuScope, UnaryOp};

use super::spirv::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvError {
    pub message: String,
}

impl std::fmt::Display for SpirvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SpirvError {}

/// Emit a single SPIR-V 1.5 binary (little-endian bytes) for `module.kernels[kernel_idx]`.
pub fn emit_kernel_spirv(module: &GpuModule, kernel_idx: usize) -> Result<Vec<u8>, SpirvError> {
    let kernel = module.kernels.get(kernel_idx).ok_or_else(|| SpirvError {
        message: format!(
            "kernel index {kernel_idx} out of range (len {})",
            module.kernels.len()
        ),
    })?;
    let mut b = SpirvBuilder::new(module, kernel);
    b.emit()?;
    let words = b.finish();
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    Ok(bytes)
}

struct FeatureFlags {
    uses_f64: bool,
    uses_i8: bool,
    uses_i16: bool,
    uses_i64_atomics: bool,
    uses_subgroup: bool,
    builtins: HashSet<GpuBuiltin>,
}

impl FeatureFlags {
    fn scan(module: &GpuModule, k: &GpuKernelFn) -> Self {
        let mut f = Self {
            uses_f64: false,
            uses_i8: false,
            uses_i16: false,
            uses_i64_atomics: false,
            uses_subgroup: false,
            builtins: HashSet::new(),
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
                    self.note_width(*width);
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
                    self.note_width(*width);
                    self.scan_expr(byte_offset);
                    self.scan_expr(val);
                }
                GpuStmt::GlobalVolatileLoad { addr, width, .. } => {
                    self.note_width(*width);
                    self.scan_expr(addr);
                }
                GpuStmt::SharedVolatileLoad {
                    byte_offset, width, ..
                } => {
                    self.note_width(*width);
                    self.scan_expr(byte_offset);
                }
                GpuStmt::GlobalAtomic {
                    width,
                    addr,
                    val,
                    replacement,
                    ..
                } => {
                    if *width == 8 {
                        self.uses_i64_atomics = true;
                    }
                    self.scan_expr(addr);
                    if let Some(v) = val {
                        self.scan_expr(v);
                    }
                    if let Some(r) = replacement {
                        self.scan_expr(r);
                    }
                }
                GpuStmt::SharedAtomic {
                    byte_offset,
                    val,
                    replacement,
                    ..
                } => {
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

    fn note_width(&mut self, w: GpuMemWidth) {
        match w {
            GpuMemWidth::I8 | GpuMemWidth::U8 => self.uses_i8 = true,
            GpuMemWidth::I16 | GpuMemWidth::U16 => self.uses_i16 = true,
            GpuMemWidth::F64 => self.uses_f64 = true,
            _ => {}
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
                if matches!(
                    b,
                    GpuBuiltin::SubgroupId
                        | GpuBuiltin::SubgroupLocalInvocationId
                        | GpuBuiltin::SubgroupSize
                ) {
                    self.uses_subgroup = true;
                }
            }
            GpuExpr::CallStackLoad { index } => self.scan_expr(index),
            GpuExpr::GlobalLoad { addr, width, .. } => {
                self.note_width(*width);
                self.scan_expr(addr);
            }
            GpuExpr::SharedLoad {
                byte_offset, width, ..
            } => {
                self.note_width(*width);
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
fn extract_param_base(expr: &GpuExpr) -> Option<u32> {
    match expr {
        GpuExpr::ParamGet(p) => Some(*p),
        GpuExpr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            op_ty: GpuScalarType::U64,
            res_ty: GpuScalarType::U64,
        } => extract_param_base(lhs).or_else(|| extract_param_base(rhs)),
        _ => None,
    }
}

/// Determine which U64 kernel parameters are strictly read-only (never stored or atomically accessed).
fn analyze_ro_params(k: &GpuKernelFn) -> Vec<bool> {
    let mut loaded = vec![false; k.params.len()];
    let mut written = vec![false; k.params.len()];

    fn scan_expr(e: &GpuExpr, loaded: &mut [bool]) {
        match e {
            GpuExpr::GlobalLoad { addr, .. } => {
                if let Some(p) = extract_param_base(addr) {
                    if let Some(s) = loaded.get_mut(p as usize) {
                        *s = true;
                    }
                }
                scan_expr(addr, loaded);
            }
            GpuExpr::CallStackLoad { index } => scan_expr(index, loaded),
            GpuExpr::SharedLoad { byte_offset, .. } => scan_expr(byte_offset, loaded),
            GpuExpr::Binary { lhs, rhs, .. } => {
                scan_expr(lhs, loaded);
                scan_expr(rhs, loaded);
            }
            GpuExpr::Unary { val, .. }
            | GpuExpr::Convert { val, .. }
            | GpuExpr::Bitcast { val, .. } => scan_expr(val, loaded),
            GpuExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                scan_expr(cond, loaded);
                scan_expr(then_val, loaded);
                scan_expr(else_val, loaded);
            }
            _ => {}
        }
    }

    fn scan_stmts(stmts: &[GpuStmt], loaded: &mut [bool], written: &mut [bool]) {
        for s in stmts {
            match s {
                GpuStmt::LocalSet { val, .. } | GpuStmt::ArgRegStore { val, .. } => {
                    scan_expr(val, loaded);
                }
                GpuStmt::CallStackStore { index, val } => {
                    scan_expr(index, loaded);
                    scan_expr(val, loaded);
                }
                GpuStmt::GlobalStore { addr, val, .. }
                | GpuStmt::GlobalVolatileStore { addr, val, .. } => {
                    if let Some(p) = extract_param_base(addr) {
                        if let Some(w) = written.get_mut(p as usize) {
                            *w = true;
                        }
                    }
                    scan_expr(addr, loaded);
                    scan_expr(val, loaded);
                }
                GpuStmt::SharedStore {
                    byte_offset, val, ..
                }
                | GpuStmt::SharedVolatileStore {
                    byte_offset, val, ..
                } => {
                    scan_expr(byte_offset, loaded);
                    scan_expr(val, loaded);
                }
                GpuStmt::GlobalVolatileLoad { addr, .. } => {
                    if let Some(p) = extract_param_base(addr) {
                        if let Some(l) = loaded.get_mut(p as usize) {
                            *l = true;
                        }
                    }
                    scan_expr(addr, loaded);
                }
                GpuStmt::SharedVolatileLoad { byte_offset, .. } => {
                    scan_expr(byte_offset, loaded);
                }
                GpuStmt::GlobalAtomic {
                    addr,
                    val,
                    replacement,
                    ..
                } => {
                    if let Some(p) = extract_param_base(addr) {
                        if let Some(w) = written.get_mut(p as usize) {
                            *w = true;
                        }
                    }
                    scan_expr(addr, loaded);
                    if let Some(v) = val {
                        scan_expr(v, loaded);
                    }
                    if let Some(r) = replacement {
                        scan_expr(r, loaded);
                    }
                }
                GpuStmt::SharedAtomic {
                    byte_offset,
                    val,
                    replacement,
                    ..
                } => {
                    scan_expr(byte_offset, loaded);
                    if let Some(v) = val {
                        scan_expr(v, loaded);
                    }
                    if let Some(r) = replacement {
                        scan_expr(r, loaded);
                    }
                }
                GpuStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    scan_expr(cond, loaded);
                    scan_stmts(then_body, loaded, written);
                    scan_stmts(else_body, loaded, written);
                }
                GpuStmt::Switch {
                    scrutinee,
                    cases,
                    default,
                } => {
                    scan_expr(scrutinee, loaded);
                    for (_, b) in cases {
                        scan_stmts(b, loaded, written);
                    }
                    scan_stmts(default, loaded, written);
                }
                GpuStmt::Loop { body, .. } => scan_stmts(body, loaded, written),
                _ => {}
            }
        }
    }

    scan_stmts(&k.body, &mut loaded, &mut written);
    k.params
        .iter()
        .enumerate()
        .map(|(i, p)| p.ty == GpuScalarType::U64 && loaded[i] && !written[i])
        .collect()
}

struct SpirvBuilder<'a> {
    module: &'a GpuModule,
    kernel: &'a GpuKernelFn,
    features: FeatureFlags,
    next_id: u32,

    // Sections
    caps: Vec<u32>,
    ext_imports: Vec<u32>,
    mem_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    debug_names: Vec<u32>,
    annotations: Vec<u32>,
    types_consts_globals: Vec<u32>,
    func_vars: Vec<u32>,
    func_body: Vec<u32>,

    // Core IDs
    glsl_ext_id: u32,
    main_fn_id: u32,
    ty_void: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_u64: u32,
    ty_i64: u32,
    ty_f32: u32,
    ty_f64: Option<u32>,
    ty_u8: Option<u32>,
    ty_u16: Option<u32>,
    ty_uvec3: u32,
    ty_fn_void: u32,

    // Caches
    ptr_types: HashMap<(u32, u32), u32>, // (storage_class, pointee_ty) -> ptr_ty_id
    const_u32: HashMap<u32, u32>,
    const_i32: HashMap<i32, u32>,
    const_u64: HashMap<u64, u32>,
    const_i64: HashMap<i64, u32>,
    const_f32: HashMap<u32, u32>,
    const_f64: HashMap<u64, u32>,
    const_true: Option<u32>,
    const_false: Option<u32>,

    // PhysicalStorageBuffer wrapper structs: elem_ty_id -> (struct_ty, ptr_psb_struct, ptr_psb_elem)
    psb_wrappers: HashMap<u32, (u32, u32, u32)>,
    psb_ro_wrappers: HashMap<u32, (u32, u32, u32)>,
    ro_params: Vec<bool>,
    param_vals: Vec<u32>,
    builtin_vals: HashMap<GpuBuiltin, u32>,

    // Interface & variables
    interface_vars: Vec<u32>,
    builtin_vars: BTreeMap<u32, u32>, // spirv builtin_id -> var_id
    pc_var: Option<u32>,
    shared_vars: Vec<(u32, u32)>, // (var_id, elem_ty_id)
    local_vars: Vec<u32>,
    call_stack_var: Option<u32>,
    arg_reg_var: Option<u32>,

    // Control-flow state
    loop_stack: Vec<(u32, u32)>, // (merge_lbl, continue_lbl)
    terminated: bool,
}

impl<'a> SpirvBuilder<'a> {
    fn new(module: &'a GpuModule, kernel: &'a GpuKernelFn) -> Self {
        let features = FeatureFlags::scan(module, kernel);
        let ro_params = analyze_ro_params(kernel);
        Self {
            module,
            kernel,
            features,
            next_id: 1,
            caps: Vec::new(),
            ext_imports: Vec::new(),
            mem_model: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            debug_names: Vec::new(),
            annotations: Vec::new(),
            types_consts_globals: Vec::new(),
            func_vars: Vec::new(),
            func_body: Vec::new(),
            glsl_ext_id: 0,
            main_fn_id: 0,
            ty_void: 0,
            ty_bool: 0,
            ty_u32: 0,
            ty_i32: 0,
            ty_u64: 0,
            ty_i64: 0,
            ty_f32: 0,
            ty_f64: None,
            ty_u8: None,
            ty_u16: None,
            ty_uvec3: 0,
            ty_fn_void: 0,
            ptr_types: HashMap::new(),
            const_u32: HashMap::new(),
            const_i32: HashMap::new(),
            const_u64: HashMap::new(),
            const_i64: HashMap::new(),
            const_f32: HashMap::new(),
            const_f64: HashMap::new(),
            const_true: None,
            const_false: None,
            psb_wrappers: HashMap::new(),
            psb_ro_wrappers: HashMap::new(),
            ro_params,
            param_vals: Vec::new(),
            builtin_vals: HashMap::new(),
            interface_vars: Vec::new(),
            builtin_vars: BTreeMap::new(),
            pc_var: None,
            shared_vars: Vec::new(),
            local_vars: Vec::new(),
            call_stack_var: None,
            arg_reg_var: None,
            loop_stack: Vec::new(),
            terminated: false,
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn scalar_ty_id(&self, ty: GpuScalarType) -> u32 {
        match ty {
            GpuScalarType::Bool => self.ty_bool,
            GpuScalarType::I32 => self.ty_i32,
            GpuScalarType::U32 => self.ty_u32,
            GpuScalarType::I64 => self.ty_i64,
            GpuScalarType::U64 => self.ty_u64,
            GpuScalarType::F32 => self.ty_f32,
            GpuScalarType::F64 => self.ty_f64.expect("F64 capability not enabled"),
        }
    }

    fn ptr_type(&mut self, sc: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.ptr_types.get(&(sc, pointee)) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_POINTER,
            &[id, sc, pointee],
        );
        self.ptr_types.insert((sc, pointee), id);
        id
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.const_u32.get(&v) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[self.ty_u32, id, v],
        );
        self.const_u32.insert(v, id);
        id
    }

    fn const_i32(&mut self, v: i32) -> u32 {
        if let Some(&id) = self.const_i32.get(&v) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[self.ty_i32, id, v as u32],
        );
        self.const_i32.insert(v, id);
        id
    }

    fn const_u64(&mut self, v: u64) -> u32 {
        if let Some(&id) = self.const_u64.get(&v) {
            return id;
        }
        let id = self.alloc_id();
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[self.ty_u64, id, lo, hi],
        );
        self.const_u64.insert(v, id);
        id
    }

    fn const_i64(&mut self, v: i64) -> u32 {
        if let Some(&id) = self.const_i64.get(&v) {
            return id;
        }
        let id = self.alloc_id();
        let u = v as u64;
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[self.ty_i64, id, u as u32, (u >> 32) as u32],
        );
        self.const_i64.insert(v, id);
        id
    }

    fn const_f32(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.const_f32.get(&bits) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[self.ty_f32, id, bits],
        );
        self.const_f32.insert(bits, id);
        id
    }

    fn const_f64(&mut self, bits: u64) -> u32 {
        if let Some(&id) = self.const_f64.get(&bits) {
            return id;
        }
        let id = self.alloc_id();
        let ty = self.ty_f64.expect("F64 capability not enabled");
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[ty, id, bits as u32, (bits >> 32) as u32],
        );
        self.const_f64.insert(bits, id);
        id
    }

    fn const_bool(&mut self, b: bool) -> u32 {
        if b {
            if let Some(id) = self.const_true {
                return id;
            }
            let id = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                OP_CONSTANT_TRUE,
                &[self.ty_bool, id],
            );
            self.const_true = Some(id);
            id
        } else {
            if let Some(id) = self.const_false {
                return id;
            }
            let id = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                OP_CONSTANT_FALSE,
                &[self.ty_bool, id],
            );
            self.const_false = Some(id);
            id
        }
    }

    fn psb_wrapper(&mut self, elem_ty: u32) -> (u32, u32, u32) {
        if let Some(&v) = self.psb_wrappers.get(&elem_ty) {
            return v;
        }
        let st_ty = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_STRUCT,
            &[st_ty, elem_ty],
        );
        push_inst(&mut self.annotations, OP_DECORATE, &[st_ty, DEC_BLOCK]);
        push_inst(
            &mut self.annotations,
            OP_MEMBER_DECORATE,
            &[st_ty, 0, DEC_OFFSET, 0],
        );
        let ptr_st = self.ptr_type(SC_PHYSICAL_STORAGE_BUFFER, st_ty);
        let ptr_el = self.ptr_type(SC_PHYSICAL_STORAGE_BUFFER, elem_ty);
        let res = (st_ty, ptr_st, ptr_el);
        self.psb_wrappers.insert(elem_ty, res);
        res
    }

    fn psb_ro_wrapper(&mut self, elem_ty: u32) -> (u32, u32, u32) {
        if let Some(&v) = self.psb_ro_wrappers.get(&elem_ty) {
            return v;
        }
        let st_ty = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_STRUCT,
            &[st_ty, elem_ty],
        );
        push_inst(&mut self.annotations, OP_DECORATE, &[st_ty, DEC_BLOCK]);
        push_inst(
            &mut self.annotations,
            OP_MEMBER_DECORATE,
            &[st_ty, 0, DEC_OFFSET, 0],
        );
        push_inst(
            &mut self.annotations,
            OP_MEMBER_DECORATE,
            &[st_ty, 0, DEC_NON_WRITABLE],
        );
        let ptr_st = self.ptr_type(SC_PHYSICAL_STORAGE_BUFFER, st_ty);
        let ptr_el = self.ptr_type(SC_PHYSICAL_STORAGE_BUFFER, elem_ty);
        let res = (st_ty, ptr_st, ptr_el);
        self.psb_ro_wrappers.insert(elem_ty, res);
        res
    }

    fn emit(&mut self) -> Result<(), SpirvError> {
        // Capabilities
        push_inst(&mut self.caps, OP_CAPABILITY, &[CAP_SHADER]);
        push_inst(&mut self.caps, OP_CAPABILITY, &[CAP_INT64]);
        push_inst(
            &mut self.caps,
            OP_CAPABILITY,
            &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
        );
        if self.features.uses_f64 {
            push_inst(&mut self.caps, OP_CAPABILITY, &[CAP_FLOAT64]);
        }
        if self.features.uses_i8 {
            push_inst(&mut self.caps, OP_CAPABILITY, &[CAP_INT8]);
        }
        if self.features.uses_i16 {
            push_inst(&mut self.caps, OP_CAPABILITY, &[CAP_INT16]);
        }
        if self.features.uses_i64_atomics {
            push_inst(&mut self.caps, OP_CAPABILITY, &[CAP_INT64_ATOMICS]);
        }
        if self.features.uses_subgroup {
            push_inst(&mut self.caps, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
        }

        // GLSL.std.450
        self.glsl_ext_id = self.alloc_id();
        let mut ext_ops = vec![self.glsl_ext_id];
        ext_ops.extend_from_slice(&encode_string("GLSL.std.450"));
        push_inst(&mut self.ext_imports, OP_EXT_INST_IMPORT, &ext_ops);

        // Memory model
        push_inst(
            &mut self.mem_model,
            OP_MEMORY_MODEL,
            &[ADDR_PHYSICAL_STORAGE_BUFFER_64, MEM_GLSL450],
        );

        // Core types
        self.ty_void = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_VOID,
            &[self.ty_void],
        );
        self.ty_bool = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_BOOL,
            &[self.ty_bool],
        );
        self.ty_u32 = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_INT,
            &[self.ty_u32, 32, 0],
        );
        self.ty_i32 = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_INT,
            &[self.ty_i32, 32, 1],
        );
        self.ty_u64 = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_INT,
            &[self.ty_u64, 64, 0],
        );
        self.ty_i64 = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_INT,
            &[self.ty_i64, 64, 1],
        );
        self.ty_f32 = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_FLOAT,
            &[self.ty_f32, 32],
        );
        if self.features.uses_f64 {
            let id = self.alloc_id();
            push_inst(&mut self.types_consts_globals, OP_TYPE_FLOAT, &[id, 64]);
            self.ty_f64 = Some(id);
        }
        if self.features.uses_i8 {
            let id = self.alloc_id();
            push_inst(&mut self.types_consts_globals, OP_TYPE_INT, &[id, 8, 0]);
            self.ty_u8 = Some(id);
        }
        if self.features.uses_i16 {
            let id = self.alloc_id();
            push_inst(&mut self.types_consts_globals, OP_TYPE_INT, &[id, 16, 0]);
            self.ty_u16 = Some(id);
        }
        self.ty_uvec3 = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_VECTOR,
            &[self.ty_uvec3, self.ty_u32, 3],
        );
        self.ty_fn_void = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[self.ty_fn_void, self.ty_void],
        );

        // Push constant block for kernel parameters.
        // If total parameter size exceeds 128 bytes (Vulkan minimum maxPushConstantsSize),
        // push a single u64 PhysicalStorageBuffer64 pointer and load params from it.
        let param_total_size: u32 = self
            .kernel
            .params
            .iter()
            .map(|p| {
                let sz = match p.ty {
                    GpuScalarType::I64 | GpuScalarType::U64 | GpuScalarType::F64 => 8,
                    _ => 4,
                };
                p.offset + sz
            })
            .max()
            .unwrap_or(0);
        let use_bda_params = param_total_size > 128;

        if !self.kernel.params.is_empty() {
            let pc_struct = self.alloc_id();
            if use_bda_params {
                push_inst(
                    &mut self.types_consts_globals,
                    OP_TYPE_STRUCT,
                    &[pc_struct, self.ty_u64],
                );
                push_inst(&mut self.annotations, OP_DECORATE, &[pc_struct, DEC_BLOCK]);
                push_inst(
                    &mut self.annotations,
                    OP_MEMBER_DECORATE,
                    &[pc_struct, 0, DEC_OFFSET, 0],
                );
            } else {
                let mut members = vec![pc_struct];
                for p in &self.kernel.params {
                    members.push(self.scalar_ty_id(p.ty));
                }
                push_inst(&mut self.types_consts_globals, OP_TYPE_STRUCT, &members);
                push_inst(&mut self.annotations, OP_DECORATE, &[pc_struct, DEC_BLOCK]);
                for (i, p) in self.kernel.params.iter().enumerate() {
                    push_inst(
                        &mut self.annotations,
                        OP_MEMBER_DECORATE,
                        &[pc_struct, i as u32, DEC_OFFSET, p.offset],
                    );
                }
            }
            let ptr_pc = self.ptr_type(SC_PUSH_CONSTANT, pc_struct);
            let pc_var = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                OP_VARIABLE,
                &[ptr_pc, pc_var, SC_PUSH_CONSTANT],
            );
            self.pc_var = Some(pc_var);
            self.interface_vars.push(pc_var);
        }

        // Workgroup shared variables
        for sv in &self.module.shared_vars {
            let elem_ty = self.scalar_ty_id(sv.elem_ty);
            let len_c = self.const_u32(sv.elem_count);
            let arr_ty = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                OP_TYPE_ARRAY,
                &[arr_ty, elem_ty, len_c],
            );
            let ptr_wg = self.ptr_type(SC_WORKGROUP, arr_ty);
            let var_id = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                OP_VARIABLE,
                &[ptr_wg, var_id, SC_WORKGROUP],
            );
            self.shared_vars.push((var_id, elem_ty));
            self.interface_vars.push(var_id);
        }

        // Builtin Input variables
        let needed_builtins: Vec<GpuBuiltin> = self.features.builtins.iter().copied().collect();
        for b in needed_builtins {
            let (spv_bi, is_vec3) = match b {
                GpuBuiltin::GlobalInvocationIdX
                | GpuBuiltin::GlobalInvocationIdY
                | GpuBuiltin::GlobalInvocationIdZ => (BUILTIN_GLOBAL_INVOCATION_ID, true),
                GpuBuiltin::LocalInvocationIdX
                | GpuBuiltin::LocalInvocationIdY
                | GpuBuiltin::LocalInvocationIdZ => (BUILTIN_LOCAL_INVOCATION_ID, true),
                GpuBuiltin::WorkgroupIdX | GpuBuiltin::WorkgroupIdY | GpuBuiltin::WorkgroupIdZ => {
                    (BUILTIN_WORKGROUP_ID, true)
                }
                GpuBuiltin::NumWorkgroupsX
                | GpuBuiltin::NumWorkgroupsY
                | GpuBuiltin::NumWorkgroupsZ => (BUILTIN_NUM_WORKGROUPS, true),
                GpuBuiltin::SubgroupId => (BUILTIN_SUBGROUP_ID, false),
                GpuBuiltin::SubgroupLocalInvocationId => {
                    (BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, false)
                }
                GpuBuiltin::SubgroupSize => (BUILTIN_SUBGROUP_SIZE, false),
                GpuBuiltin::WorkgroupSizeX
                | GpuBuiltin::WorkgroupSizeY
                | GpuBuiltin::WorkgroupSizeZ => continue,
            };
            if !self.builtin_vars.contains_key(&spv_bi) {
                let val_ty = if is_vec3 { self.ty_uvec3 } else { self.ty_u32 };
                let ptr_in = self.ptr_type(SC_INPUT, val_ty);
                let var_id = self.alloc_id();
                push_inst(
                    &mut self.types_consts_globals,
                    OP_VARIABLE,
                    &[ptr_in, var_id, SC_INPUT],
                );
                push_inst(
                    &mut self.annotations,
                    OP_DECORATE,
                    &[var_id, DEC_BUILTIN, spv_bi],
                );
                self.builtin_vars.insert(spv_bi, var_id);
                self.interface_vars.push(var_id);
            }
        }

        // Main entry point function
        self.main_fn_id = self.alloc_id();

        // Allocate function-scope variables for locals, call_stack, arg_regs
        for &lty in &self.kernel.locals {
            let ty_id = self.scalar_ty_id(lty);
            let ptr_fn = self.ptr_type(SC_FUNCTION, ty_id);
            let var_id = self.alloc_id();
            push_inst(
                &mut self.func_vars,
                OP_VARIABLE,
                &[ptr_fn, var_id, SC_FUNCTION],
            );
            self.local_vars.push(var_id);
        }
        if self.kernel.call_stack_slots > 0 {
            let len_c = self.const_u32(self.kernel.call_stack_slots);
            let arr_ty = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                OP_TYPE_ARRAY,
                &[arr_ty, self.ty_u64, len_c],
            );
            let ptr_fn = self.ptr_type(SC_FUNCTION, arr_ty);
            let var_id = self.alloc_id();
            push_inst(
                &mut self.func_vars,
                OP_VARIABLE,
                &[ptr_fn, var_id, SC_FUNCTION],
            );
            self.call_stack_var = Some(var_id);
        }
        if self.kernel.arg_reg_slots > 0 {
            let len_c = self.const_u32(self.kernel.arg_reg_slots);
            let arr_ty = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                OP_TYPE_ARRAY,
                &[arr_ty, self.ty_u64, len_c],
            );
            let ptr_fn = self.ptr_type(SC_FUNCTION, arr_ty);
            let var_id = self.alloc_id();
            push_inst(
                &mut self.func_vars,
                OP_VARIABLE,
                &[ptr_fn, var_id, SC_FUNCTION],
            );
            self.arg_reg_var = Some(var_id);
        }

        // Preload push-constant parameters and GPU builtins in the entry block so loops reuse SSA values.
        if let Some(pc_var) = self.pc_var {
            if use_bda_params {
                let ptr_u64_pc = self.ptr_type(SC_PUSH_CONSTANT, self.ty_u64);
                let zero = self.const_u32(0);
                let base_ptr_pc = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_u64_pc, base_ptr_pc, pc_var, zero],
                );
                let base_addr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_LOAD,
                    &[self.ty_u64, base_addr, base_ptr_pc],
                );
                for i in 0..self.kernel.params.len() {
                    let p_ty = self.kernel.params[i].ty;
                    let p_off = self.kernel.params[i].offset;
                    let addr = if p_off == 0 {
                        base_addr
                    } else {
                        let off_c = self.const_u64(p_off as u64);
                        let a = self.alloc_id();
                        push_inst(
                            &mut self.func_body,
                            OP_I_ADD,
                            &[self.ty_u64, a, base_addr, off_c],
                        );
                        a
                    };
                    let (mem_ty, align) = match p_ty {
                        GpuScalarType::Bool => (self.ty_u32, 4u32),
                        GpuScalarType::I64 | GpuScalarType::U64 | GpuScalarType::F64 => {
                            (self.scalar_ty_id(p_ty), 8u32)
                        }
                        _ => (self.scalar_ty_id(p_ty), 4u32),
                    };
                    let (_, ptr_st, ptr_el) = self.psb_ro_wrapper(mem_ty);
                    let st_ptr = self.alloc_id();
                    push_inst(
                        &mut self.func_body,
                        OP_CONVERT_U_TO_PTR,
                        &[ptr_st, st_ptr, addr],
                    );
                    let el_ptr = self.alloc_id();
                    push_inst(
                        &mut self.func_body,
                        OP_ACCESS_CHAIN,
                        &[ptr_el, el_ptr, st_ptr, zero],
                    );
                    let raw = self.alloc_id();
                    push_inst(
                        &mut self.func_body,
                        OP_LOAD,
                        &[mem_ty, raw, el_ptr, MEM_ACCESS_ALIGNED, align],
                    );
                    let val = if p_ty == GpuScalarType::Bool {
                        let b = self.alloc_id();
                        push_inst(
                            &mut self.func_body,
                            OP_I_NOT_EQUAL,
                            &[self.ty_bool, b, raw, zero],
                        );
                        b
                    } else {
                        raw
                    };
                    self.param_vals.push(val);
                }
            } else {
                for i in 0..self.kernel.params.len() {
                    let p_ty = self.kernel.params[i].ty;
                    let ty_id = self.scalar_ty_id(p_ty);
                    let ptr_ty = self.ptr_type(SC_PUSH_CONSTANT, ty_id);
                    let member_idx = self.const_u32(i as u32);
                    let ptr = self.alloc_id();
                    push_inst(
                        &mut self.func_body,
                        OP_ACCESS_CHAIN,
                        &[ptr_ty, ptr, pc_var, member_idx],
                    );
                    let val = self.alloc_id();
                    push_inst(&mut self.func_body, OP_LOAD, &[ty_id, val, ptr]);
                    self.param_vals.push(val);
                }
            }
        }
        let mut loaded_vec3: HashMap<u32, u32> = HashMap::new();
        let mut bi_list: Vec<GpuBuiltin> = self.features.builtins.iter().copied().collect();
        bi_list.sort_by_key(|b| *b as u32);
        for b in bi_list {
            let (spv_bi, comp): (u32, Option<u32>) = match b {
                GpuBuiltin::GlobalInvocationIdX => (BUILTIN_GLOBAL_INVOCATION_ID, Some(0)),
                GpuBuiltin::GlobalInvocationIdY => (BUILTIN_GLOBAL_INVOCATION_ID, Some(1)),
                GpuBuiltin::GlobalInvocationIdZ => (BUILTIN_GLOBAL_INVOCATION_ID, Some(2)),
                GpuBuiltin::LocalInvocationIdX => (BUILTIN_LOCAL_INVOCATION_ID, Some(0)),
                GpuBuiltin::LocalInvocationIdY => (BUILTIN_LOCAL_INVOCATION_ID, Some(1)),
                GpuBuiltin::LocalInvocationIdZ => (BUILTIN_LOCAL_INVOCATION_ID, Some(2)),
                GpuBuiltin::WorkgroupIdX => (BUILTIN_WORKGROUP_ID, Some(0)),
                GpuBuiltin::WorkgroupIdY => (BUILTIN_WORKGROUP_ID, Some(1)),
                GpuBuiltin::WorkgroupIdZ => (BUILTIN_WORKGROUP_ID, Some(2)),
                GpuBuiltin::NumWorkgroupsX => (BUILTIN_NUM_WORKGROUPS, Some(0)),
                GpuBuiltin::NumWorkgroupsY => (BUILTIN_NUM_WORKGROUPS, Some(1)),
                GpuBuiltin::NumWorkgroupsZ => (BUILTIN_NUM_WORKGROUPS, Some(2)),
                GpuBuiltin::SubgroupId => (BUILTIN_SUBGROUP_ID, None),
                GpuBuiltin::SubgroupLocalInvocationId => {
                    (BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, None)
                }
                GpuBuiltin::SubgroupSize => (BUILTIN_SUBGROUP_SIZE, None),
                GpuBuiltin::WorkgroupSizeX
                | GpuBuiltin::WorkgroupSizeY
                | GpuBuiltin::WorkgroupSizeZ => continue,
            };
            let var = self.builtin_vars[&spv_bi];
            let val = if let Some(c) = comp {
                let vec_val = *loaded_vec3.entry(spv_bi).or_insert_with(|| {
                    let v = self.alloc_id();
                    push_inst(&mut self.func_body, OP_LOAD, &[self.ty_uvec3, v, var]);
                    v
                });
                let res = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_u32, res, vec_val, c],
                );
                res
            } else {
                let res = self.alloc_id();
                push_inst(&mut self.func_body, OP_LOAD, &[self.ty_u32, res, var]);
                res
            };
            self.builtin_vals.insert(b, val);
        }

        // Emit function body
        self.emit_stmts(&self.kernel.body)?;
        if !self.terminated {
            push_inst(&mut self.func_body, OP_RETURN, &[]);
        }

        // EntryPoint and ExecutionMode
        let mut ep_ops = vec![EXEC_MODEL_GL_COMPUTE, self.main_fn_id];
        ep_ops.extend_from_slice(&encode_string(&self.kernel.name));
        ep_ops.extend_from_slice(&self.interface_vars);
        push_inst(&mut self.entry_points, OP_ENTRY_POINT, &ep_ops);

        let [wx, wy, wz] = self.kernel.workgroup_size;
        push_inst(
            &mut self.exec_modes,
            OP_EXECUTION_MODE,
            &[self.main_fn_id, EXEC_MODE_LOCAL_SIZE, wx, wy, wz],
        );

        // Debug name for entry point
        let mut name_ops = vec![self.main_fn_id];
        name_ops.extend_from_slice(&encode_string(&self.kernel.name));
        push_inst(&mut self.debug_names, OP_NAME, &name_ops);

        Ok(())
    }

    fn emit_stmts(&mut self, stmts: &[GpuStmt]) -> Result<(), SpirvError> {
        for s in stmts {
            if self.terminated {
                break;
            }
            self.emit_stmt(s)?;
        }
        Ok(())
    }

    fn emit_stmt(&mut self, stmt: &GpuStmt) -> Result<(), SpirvError> {
        match stmt {
            GpuStmt::Nop => {}
            GpuStmt::LocalSet { idx, val } => {
                let var = self.local_vars[*idx as usize];
                let v = self.emit_expr(val)?;
                push_inst(&mut self.func_body, OP_STORE, &[var, v]);
            }
            GpuStmt::CallStackStore { index, val } => {
                let arr_var = self.call_stack_var.ok_or_else(|| SpirvError {
                    message: "CallStackStore without call_stack_slots".into(),
                })?;
                let idx_id = self.emit_expr(index)?;
                let val_id = self.emit_expr(val)?;
                let ptr_u64 = self.ptr_type(SC_FUNCTION, self.ty_u64);
                let elem_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_u64, elem_ptr, arr_var, idx_id],
                );
                push_inst(&mut self.func_body, OP_STORE, &[elem_ptr, val_id]);
            }
            GpuStmt::ArgRegStore { slot, val } => {
                let arr_var = self.arg_reg_var.ok_or_else(|| SpirvError {
                    message: "ArgRegStore without arg_reg_slots".into(),
                })?;
                let idx_id = self.const_u32(*slot);
                let val_id = self.emit_expr(val)?;
                let ptr_u64 = self.ptr_type(SC_FUNCTION, self.ty_u64);
                let elem_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_u64, elem_ptr, arr_var, idx_id],
                );
                push_inst(&mut self.func_body, OP_STORE, &[elem_ptr, val_id]);
            }
            GpuStmt::GlobalStore {
                addr,
                val,
                width,
                align,
            } => {
                let addr_id = self.emit_expr(addr)?;
                let mut val_id = self.emit_expr(val)?;
                let mem_ty = self.mem_width_ty(*width);
                val_id = self.narrow_for_store(val_id, *width);
                let (_, ptr_st, ptr_el) = self.psb_wrapper(mem_ty);
                let st_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_CONVERT_U_TO_PTR,
                    &[ptr_st, st_ptr, addr_id],
                );
                let zero = self.const_u32(0);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_el, el_ptr, st_ptr, zero],
                );
                let eff_align = (*align).max(width.byte_size());
                push_inst(
                    &mut self.func_body,
                    OP_STORE,
                    &[el_ptr, val_id, MEM_ACCESS_ALIGNED, eff_align],
                );
            }
            GpuStmt::SharedStore {
                var_idx,
                byte_offset,
                val,
                width,
            } => {
                let (wg_var, wg_elem_ty) = self.shared_vars[*var_idx as usize];
                let sv_decl = &self.module.shared_vars[*var_idx as usize];
                let off_u64 = self.emit_expr(byte_offset)?;
                let elem_idx = self.shared_elem_index(off_u64, sv_decl.elem_ty.byte_size());
                let ptr_wg_el = self.ptr_type(SC_WORKGROUP, wg_elem_ty);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_el, el_ptr, wg_var, elem_idx],
                );
                let mut val_id = self.emit_expr(val)?;
                let val_ty = width.scalar_type();
                if val_ty != sv_decl.elem_ty {
                    val_id = self.cast_scalar(val_id, val_ty, sv_decl.elem_ty);
                }
                push_inst(&mut self.func_body, OP_STORE, &[el_ptr, val_id]);
            }
            GpuStmt::GlobalVolatileLoad {
                addr,
                width,
                align,
                dest,
            } => {
                let addr_id = self.emit_expr(addr)?;
                let mem_ty = self.mem_width_ty(*width);
                let (_, ptr_st, ptr_el) = self.psb_wrapper(mem_ty);
                let st_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_CONVERT_U_TO_PTR,
                    &[ptr_st, st_ptr, addr_id],
                );
                let zero = self.const_u32(0);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_el, el_ptr, st_ptr, zero],
                );
                let raw = self.alloc_id();
                let eff_align = (*align).max(width.byte_size());
                push_inst(
                    &mut self.func_body,
                    OP_LOAD,
                    &[
                        mem_ty,
                        raw,
                        el_ptr,
                        MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED,
                        eff_align,
                    ],
                );
                let val_id = self.widen_after_load(raw, *width);
                let dst_var = self.local_vars[*dest as usize];
                let dst_ty = self.kernel.locals[*dest as usize];
                let v_ty = width.scalar_type();
                let stored = if v_ty != dst_ty {
                    self.cast_scalar(val_id, v_ty, dst_ty)
                } else {
                    val_id
                };
                push_inst(&mut self.func_body, OP_STORE, &[dst_var, stored]);
            }
            GpuStmt::SharedVolatileLoad {
                var_idx,
                byte_offset,
                width,
                dest,
            } => {
                let (wg_var, wg_elem_ty) = self.shared_vars[*var_idx as usize];
                let sv_decl = &self.module.shared_vars[*var_idx as usize];
                let off_u64 = self.emit_expr(byte_offset)?;
                let elem_idx = self.shared_elem_index(off_u64, sv_decl.elem_ty.byte_size());
                let ptr_wg_el = self.ptr_type(SC_WORKGROUP, wg_elem_ty);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_el, el_ptr, wg_var, elem_idx],
                );
                let raw = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_LOAD,
                    &[wg_elem_ty, raw, el_ptr, MEM_ACCESS_VOLATILE],
                );
                let want = width.scalar_type();
                let val_id = if sv_decl.elem_ty != want {
                    self.cast_scalar(raw, sv_decl.elem_ty, want)
                } else {
                    raw
                };
                let dst_var = self.local_vars[*dest as usize];
                let dst_ty = self.kernel.locals[*dest as usize];
                let stored = if want != dst_ty {
                    self.cast_scalar(val_id, want, dst_ty)
                } else {
                    val_id
                };
                push_inst(&mut self.func_body, OP_STORE, &[dst_var, stored]);
            }
            GpuStmt::GlobalVolatileStore {
                addr,
                val,
                width,
                align,
            } => {
                let addr_id = self.emit_expr(addr)?;
                let mut val_id = self.emit_expr(val)?;
                let mem_ty = self.mem_width_ty(*width);
                val_id = self.narrow_for_store(val_id, *width);
                let (_, ptr_st, ptr_el) = self.psb_wrapper(mem_ty);
                let st_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_CONVERT_U_TO_PTR,
                    &[ptr_st, st_ptr, addr_id],
                );
                let zero = self.const_u32(0);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_el, el_ptr, st_ptr, zero],
                );
                let eff_align = (*align).max(width.byte_size());
                push_inst(
                    &mut self.func_body,
                    OP_STORE,
                    &[
                        el_ptr,
                        val_id,
                        MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED,
                        eff_align,
                    ],
                );
            }
            GpuStmt::SharedVolatileStore {
                var_idx,
                byte_offset,
                val,
                width,
            } => {
                let (wg_var, wg_elem_ty) = self.shared_vars[*var_idx as usize];
                let sv_decl = &self.module.shared_vars[*var_idx as usize];
                let off_u64 = self.emit_expr(byte_offset)?;
                let elem_idx = self.shared_elem_index(off_u64, sv_decl.elem_ty.byte_size());
                let ptr_wg_el = self.ptr_type(SC_WORKGROUP, wg_elem_ty);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_el, el_ptr, wg_var, elem_idx],
                );
                let mut val_id = self.emit_expr(val)?;
                let val_ty = width.scalar_type();
                if val_ty != sv_decl.elem_ty {
                    val_id = self.cast_scalar(val_id, val_ty, sv_decl.elem_ty);
                }
                push_inst(
                    &mut self.func_body,
                    OP_STORE,
                    &[el_ptr, val_id, MEM_ACCESS_VOLATILE],
                );
            }
            GpuStmt::GlobalAtomic {
                op,
                width,
                addr,
                val,
                replacement,
                dest,
            } => {
                let is64 = *width == 8;
                let elem_ty = if is64 { self.ty_u64 } else { self.ty_u32 };
                let addr_id = self.emit_expr(addr)?;
                let (_, ptr_st, ptr_el) = self.psb_wrapper(elem_ty);
                let st_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_CONVERT_U_TO_PTR,
                    &[ptr_st, st_ptr, addr_id],
                );
                let zero = self.const_u32(0);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_el, el_ptr, st_ptr, zero],
                );
                let scope = self.const_u32(SCOPE_DEVICE);
                let sem = self.const_u32(SEM_NONE);
                self.emit_atomic_op(
                    *op,
                    elem_ty,
                    is64,
                    el_ptr,
                    scope,
                    sem,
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
                let (wg_var, wg_elem_ty) = self.shared_vars[*var_idx as usize];
                let sv_decl = &self.module.shared_vars[*var_idx as usize];
                let is64 = sv_decl.elem_ty.is_64();
                let off_u64 = self.emit_expr(byte_offset)?;
                let elem_idx = self.shared_elem_index(off_u64, sv_decl.elem_ty.byte_size());
                let ptr_wg_el = self.ptr_type(SC_WORKGROUP, wg_elem_ty);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_el, el_ptr, wg_var, elem_idx],
                );
                let scope = self.const_u32(SCOPE_WORKGROUP);
                let sem = self.const_u32(SEM_NONE);
                self.emit_atomic_op(
                    *op,
                    wg_elem_ty,
                    is64,
                    el_ptr,
                    scope,
                    sem,
                    val.as_ref(),
                    replacement.as_ref(),
                    *dest,
                )?;
            }
            GpuStmt::Barrier { kind, scope } => {
                let (exec_sc, mem_sc, sem) = match scope {
                    GpuScope::Workgroup => (
                        SCOPE_WORKGROUP,
                        SCOPE_WORKGROUP,
                        SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY | SEM_UNIFORM_MEMORY,
                    ),
                    GpuScope::Subgroup => (
                        SCOPE_SUBGROUP,
                        SCOPE_SUBGROUP,
                        SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY,
                    ),
                    GpuScope::Device => (
                        SCOPE_WORKGROUP,
                        SCOPE_DEVICE,
                        SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY | SEM_UNIFORM_MEMORY,
                    ),
                };
                let exec_c = self.const_u32(exec_sc);
                let mem_c = self.const_u32(mem_sc);
                let sem_c = self.const_u32(sem);
                match kind {
                    GpuBarrierKind::Control => {
                        push_inst(
                            &mut self.func_body,
                            OP_CONTROL_BARRIER,
                            &[exec_c, mem_c, sem_c],
                        );
                    }
                    GpuBarrierKind::Memory => {
                        push_inst(&mut self.func_body, OP_MEMORY_BARRIER, &[mem_c, sem_c]);
                    }
                }
            }
            GpuStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_id = self.emit_expr(cond)?;
                let merge_lbl = self.alloc_id();
                let then_lbl = self.alloc_id();
                let has_else = !else_body.is_empty();
                let else_lbl = if has_else { self.alloc_id() } else { merge_lbl };

                push_inst(
                    &mut self.func_body,
                    OP_SELECTION_MERGE,
                    &[merge_lbl, CONTROL_NONE],
                );
                push_inst(
                    &mut self.func_body,
                    OP_BRANCH_CONDITIONAL,
                    &[cond_id, then_lbl, else_lbl],
                );

                push_inst(&mut self.func_body, OP_LABEL, &[then_lbl]);
                self.terminated = false;
                self.emit_stmts(then_body)?;
                if !self.terminated {
                    push_inst(&mut self.func_body, OP_BRANCH, &[merge_lbl]);
                }

                if has_else {
                    push_inst(&mut self.func_body, OP_LABEL, &[else_lbl]);
                    self.terminated = false;
                    self.emit_stmts(else_body)?;
                    if !self.terminated {
                        push_inst(&mut self.func_body, OP_BRANCH, &[merge_lbl]);
                    }
                }

                push_inst(&mut self.func_body, OP_LABEL, &[merge_lbl]);
                self.terminated = false;
            }
            GpuStmt::Switch {
                scrutinee,
                cases,
                default,
            } => {
                let scr_id = self.emit_expr(scrutinee)?;
                let merge_lbl = self.alloc_id();
                let default_lbl = self.alloc_id();
                let case_lbls: Vec<u32> = cases.iter().map(|_| self.alloc_id()).collect();

                push_inst(
                    &mut self.func_body,
                    OP_SELECTION_MERGE,
                    &[merge_lbl, CONTROL_NONE],
                );
                let mut sw_ops = vec![scr_id, default_lbl];
                for ((val, _), &lbl) in cases.iter().zip(&case_lbls) {
                    sw_ops.push(*val);
                    sw_ops.push(lbl);
                }
                push_inst(&mut self.func_body, OP_SWITCH, &sw_ops);

                for ((_, body), &lbl) in cases.iter().zip(&case_lbls) {
                    push_inst(&mut self.func_body, OP_LABEL, &[lbl]);
                    self.terminated = false;
                    self.emit_stmts(body)?;
                    if !self.terminated {
                        push_inst(&mut self.func_body, OP_BRANCH, &[merge_lbl]);
                    }
                }

                push_inst(&mut self.func_body, OP_LABEL, &[default_lbl]);
                self.terminated = false;
                self.emit_stmts(default)?;
                if !self.terminated {
                    push_inst(&mut self.func_body, OP_BRANCH, &[merge_lbl]);
                }

                push_inst(&mut self.func_body, OP_LABEL, &[merge_lbl]);
                self.terminated = false;
            }
            GpuStmt::Loop { body, .. } => {
                let header_lbl = self.alloc_id();
                let body_lbl = self.alloc_id();
                let cont_lbl = self.alloc_id();
                let merge_lbl = self.alloc_id();

                push_inst(&mut self.func_body, OP_BRANCH, &[header_lbl]);
                push_inst(&mut self.func_body, OP_LABEL, &[header_lbl]);
                let head_exit = match body.first() {
                    Some(GpuStmt::If {
                        cond,
                        then_body,
                        else_body,
                    }) if else_body.is_empty()
                        && then_body.len() == 1
                        && matches!(then_body[0], GpuStmt::Break) =>
                    {
                        Some(cond)
                    }
                    _ => None,
                };
                let body_slice = if let Some(exit_cond) = head_exit {
                    let cond_id = self.emit_expr(exit_cond)?;
                    push_inst(
                        &mut self.func_body,
                        OP_LOOP_MERGE,
                        &[merge_lbl, cont_lbl, CONTROL_NONE],
                    );
                    push_inst(
                        &mut self.func_body,
                        OP_BRANCH_CONDITIONAL,
                        &[cond_id, merge_lbl, body_lbl],
                    );
                    &body[1..]
                } else {
                    push_inst(
                        &mut self.func_body,
                        OP_LOOP_MERGE,
                        &[merge_lbl, cont_lbl, CONTROL_NONE],
                    );
                    push_inst(&mut self.func_body, OP_BRANCH, &[body_lbl]);
                    body.as_slice()
                };

                push_inst(&mut self.func_body, OP_LABEL, &[body_lbl]);
                self.loop_stack.push((merge_lbl, cont_lbl));
                self.terminated = false;
                self.emit_stmts(body_slice)?;
                self.loop_stack.pop();
                if !self.terminated {
                    push_inst(&mut self.func_body, OP_BRANCH, &[cont_lbl]);
                }

                push_inst(&mut self.func_body, OP_LABEL, &[cont_lbl]);
                push_inst(&mut self.func_body, OP_BRANCH, &[header_lbl]);

                push_inst(&mut self.func_body, OP_LABEL, &[merge_lbl]);
                self.terminated = false;
            }
            GpuStmt::Break => {
                let (merge_lbl, _) = *self.loop_stack.last().ok_or_else(|| SpirvError {
                    message: "Break outside Loop".into(),
                })?;
                push_inst(&mut self.func_body, OP_BRANCH, &[merge_lbl]);
                self.terminated = true;
            }
            GpuStmt::Continue => {
                let (_, cont_lbl) = *self.loop_stack.last().ok_or_else(|| SpirvError {
                    message: "Continue outside Loop".into(),
                })?;
                push_inst(&mut self.func_body, OP_BRANCH, &[cont_lbl]);
                self.terminated = true;
            }
            GpuStmt::Return => {
                push_inst(&mut self.func_body, OP_RETURN, &[]);
                self.terminated = true;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_atomic_op(
        &mut self,
        op: AtomicOp,
        elem_ty: u32,
        is64: bool,
        ptr: u32,
        scope: u32,
        sem: u32,
        val: Option<&GpuExpr>,
        replacement: Option<&GpuExpr>,
        dest: Option<u32>,
    ) -> Result<(), SpirvError> {
        let res_id = match op {
            AtomicOp::Load => {
                let r = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ATOMIC_LOAD,
                    &[elem_ty, r, ptr, scope, sem],
                );
                Some(r)
            }
            AtomicOp::Store => {
                let v = self.emit_expr(val.unwrap())?;
                push_inst(&mut self.func_body, OP_ATOMIC_STORE, &[ptr, scope, sem, v]);
                None
            }
            AtomicOp::Add
            | AtomicOp::Sub
            | AtomicOp::And
            | AtomicOp::Or
            | AtomicOp::Xor
            | AtomicOp::Xchg => {
                let v = self.emit_expr(val.unwrap())?;
                let spv_op = match op {
                    AtomicOp::Add => OP_ATOMIC_I_ADD,
                    AtomicOp::Sub => OP_ATOMIC_I_SUB,
                    AtomicOp::And => OP_ATOMIC_AND,
                    AtomicOp::Or => OP_ATOMIC_OR,
                    AtomicOp::Xor => OP_ATOMIC_XOR,
                    AtomicOp::Xchg => OP_ATOMIC_EXCHANGE,
                    _ => unreachable!(),
                };
                let r = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    spv_op,
                    &[elem_ty, r, ptr, scope, sem, v],
                );
                Some(r)
            }
            AtomicOp::Cmpxchg => {
                let expected = self.emit_expr(val.unwrap())?;
                let desired = self.emit_expr(replacement.unwrap())?;
                let r = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[elem_ty, r, ptr, scope, sem, sem, desired, expected],
                );
                Some(r)
            }
            AtomicOp::Fence => {
                let fsem =
                    self.const_u32(SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY | SEM_UNIFORM_MEMORY);
                push_inst(&mut self.func_body, OP_MEMORY_BARRIER, &[scope, fsem]);
                None
            }
            _ => None,
        };
        if let (Some(d), Some(mut r)) = (dest, res_id) {
            let dst_ty = self.kernel.locals[d as usize];
            let src_ty = if is64 {
                GpuScalarType::U64
            } else {
                GpuScalarType::U32
            };
            if src_ty != dst_ty {
                r = self.cast_scalar(r, src_ty, dst_ty);
            }
            let var = self.local_vars[d as usize];
            push_inst(&mut self.func_body, OP_STORE, &[var, r]);
        }
        Ok(())
    }

    fn mem_width_ty(&self, w: GpuMemWidth) -> u32 {
        match w {
            GpuMemWidth::I8 | GpuMemWidth::U8 => self.ty_u8.expect("Int8 not enabled"),
            GpuMemWidth::I16 | GpuMemWidth::U16 => self.ty_u16.expect("Int16 not enabled"),
            GpuMemWidth::I32 => self.ty_i32,
            GpuMemWidth::I64 => self.ty_i64,
            GpuMemWidth::U64 => self.ty_u64,
            GpuMemWidth::F32 => self.ty_f32,
            GpuMemWidth::F64 => self.ty_f64.expect("Float64 not enabled"),
        }
    }

    fn narrow_for_store(&mut self, val: u32, w: GpuMemWidth) -> u32 {
        match w {
            GpuMemWidth::I8 | GpuMemWidth::U8 => {
                let ty = self.ty_u8.expect("Int8 not enabled");
                let res = self.alloc_id();
                push_inst(&mut self.func_body, OP_U_CONVERT, &[ty, res, val]);
                res
            }
            GpuMemWidth::I16 | GpuMemWidth::U16 => {
                let ty = self.ty_u16.expect("Int16 not enabled");
                let res = self.alloc_id();
                push_inst(&mut self.func_body, OP_U_CONVERT, &[ty, res, val]);
                res
            }
            _ => val,
        }
    }

    fn widen_after_load(&mut self, val: u32, w: GpuMemWidth) -> u32 {
        match w {
            GpuMemWidth::I8 | GpuMemWidth::I16 => {
                let res = self.alloc_id();
                push_inst(&mut self.func_body, OP_S_CONVERT, &[self.ty_i32, res, val]);
                res
            }
            GpuMemWidth::U8 | GpuMemWidth::U16 => {
                let res = self.alloc_id();
                push_inst(&mut self.func_body, OP_U_CONVERT, &[self.ty_u32, res, val]);
                res
            }
            _ => val,
        }
    }

    fn shared_elem_index(&mut self, off_u64: u32, elem_bytes: u32) -> u32 {
        let off_u32 = self.alloc_id();
        push_inst(
            &mut self.func_body,
            OP_U_CONVERT,
            &[self.ty_u32, off_u32, off_u64],
        );
        let shift = elem_bytes.trailing_zeros();
        if shift == 0 {
            off_u32
        } else {
            let sc = self.const_u32(shift);
            let idx = self.alloc_id();
            push_inst(
                &mut self.func_body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[self.ty_u32, idx, off_u32, sc],
            );
            idx
        }
    }

    fn cast_scalar(&mut self, val: u32, from: GpuScalarType, to: GpuScalarType) -> u32 {
        if from == to {
            return val;
        }
        let dst_ty = self.scalar_ty_id(to);
        let res = self.alloc_id();
        match (from, to) {
            (GpuScalarType::I32, GpuScalarType::U32)
            | (GpuScalarType::U32, GpuScalarType::I32)
            | (GpuScalarType::I64, GpuScalarType::U64)
            | (GpuScalarType::U64, GpuScalarType::I64)
            | (GpuScalarType::F32, GpuScalarType::U32)
            | (GpuScalarType::U32, GpuScalarType::F32)
            | (GpuScalarType::F32, GpuScalarType::I32)
            | (GpuScalarType::I32, GpuScalarType::F32)
            | (GpuScalarType::F64, GpuScalarType::U64)
            | (GpuScalarType::U64, GpuScalarType::F64)
            | (GpuScalarType::F64, GpuScalarType::I64)
            | (GpuScalarType::I64, GpuScalarType::F64) => {
                push_inst(&mut self.func_body, OP_BITCAST, &[dst_ty, res, val]);
            }
            (GpuScalarType::U32, GpuScalarType::U64) | (GpuScalarType::U64, GpuScalarType::U32) => {
                push_inst(&mut self.func_body, OP_U_CONVERT, &[dst_ty, res, val]);
            }
            (GpuScalarType::I32, GpuScalarType::I64) | (GpuScalarType::I64, GpuScalarType::I32) => {
                push_inst(&mut self.func_body, OP_S_CONVERT, &[dst_ty, res, val]);
            }
            (GpuScalarType::I32, GpuScalarType::U64) => {
                let tmp = self.alloc_id();
                push_inst(&mut self.func_body, OP_S_CONVERT, &[self.ty_i64, tmp, val]);
                push_inst(&mut self.func_body, OP_BITCAST, &[self.ty_u64, res, tmp]);
            }
            (GpuScalarType::U32, GpuScalarType::I64) => {
                let tmp = self.alloc_id();
                push_inst(&mut self.func_body, OP_U_CONVERT, &[self.ty_u64, tmp, val]);
                push_inst(&mut self.func_body, OP_BITCAST, &[self.ty_i64, res, tmp]);
            }
            (GpuScalarType::U64, GpuScalarType::I32) => {
                let tmp = self.alloc_id();
                push_inst(&mut self.func_body, OP_U_CONVERT, &[self.ty_u32, tmp, val]);
                push_inst(&mut self.func_body, OP_BITCAST, &[self.ty_i32, res, tmp]);
            }
            (GpuScalarType::I64, GpuScalarType::U32) => {
                let tmp = self.alloc_id();
                push_inst(&mut self.func_body, OP_S_CONVERT, &[self.ty_i32, tmp, val]);
                push_inst(&mut self.func_body, OP_BITCAST, &[self.ty_u32, res, tmp]);
            }
            _ => {
                push_inst(&mut self.func_body, OP_BITCAST, &[dst_ty, res, val]);
            }
        }
        res
    }

    fn emit_expr(&mut self, expr: &GpuExpr) -> Result<u32, SpirvError> {
        match expr {
            GpuExpr::BoolConst(b) => Ok(self.const_bool(*b)),
            GpuExpr::Const { ty, val } => Ok(match (ty, val) {
                (GpuScalarType::I32, ConstVal::I32(v)) => self.const_i32(*v),
                (GpuScalarType::U32, ConstVal::I32(v)) => self.const_u32(*v as u32),
                (GpuScalarType::I64, ConstVal::I64(v)) => self.const_i64(*v),
                (GpuScalarType::U64, ConstVal::I64(v)) => self.const_u64(*v as u64),
                (GpuScalarType::I64, ConstVal::I32(v)) => self.const_i64(*v as i64),
                (GpuScalarType::U64, ConstVal::I32(v)) => self.const_u64(*v as u32 as u64),
                (GpuScalarType::F32, ConstVal::F32(b)) => self.const_f32(*b),
                (GpuScalarType::F64, ConstVal::F64(b)) => self.const_f64(*b),
                (GpuScalarType::Bool, ConstVal::I32(v)) => self.const_bool(*v != 0),
                _ => self.const_i32(0),
            }),
            GpuExpr::LocalGet(idx) => {
                let var = self.local_vars[*idx as usize];
                let ty_id = self.scalar_ty_id(self.kernel.locals[*idx as usize]);
                let res = self.alloc_id();
                push_inst(&mut self.func_body, OP_LOAD, &[ty_id, res, var]);
                Ok(res)
            }
            GpuExpr::ParamGet(idx) => {
                self.param_vals
                    .get(*idx as usize)
                    .copied()
                    .ok_or_else(|| SpirvError {
                        message: "ParamGet with no kernel params".into(),
                    })
            }
            GpuExpr::Builtin(b) => {
                match b {
                    GpuBuiltin::WorkgroupSizeX => {
                        return Ok(self.const_u32(self.kernel.workgroup_size[0]))
                    }
                    GpuBuiltin::WorkgroupSizeY => {
                        return Ok(self.const_u32(self.kernel.workgroup_size[1]))
                    }
                    GpuBuiltin::WorkgroupSizeZ => {
                        return Ok(self.const_u32(self.kernel.workgroup_size[2]))
                    }
                    _ => {}
                }
                let (spv_bi, comp): (u32, Option<u32>) = match b {
                    GpuBuiltin::GlobalInvocationIdX => (BUILTIN_GLOBAL_INVOCATION_ID, Some(0)),
                    GpuBuiltin::GlobalInvocationIdY => (BUILTIN_GLOBAL_INVOCATION_ID, Some(1)),
                    GpuBuiltin::GlobalInvocationIdZ => (BUILTIN_GLOBAL_INVOCATION_ID, Some(2)),
                    GpuBuiltin::LocalInvocationIdX => (BUILTIN_LOCAL_INVOCATION_ID, Some(0)),
                    GpuBuiltin::LocalInvocationIdY => (BUILTIN_LOCAL_INVOCATION_ID, Some(1)),
                    GpuBuiltin::LocalInvocationIdZ => (BUILTIN_LOCAL_INVOCATION_ID, Some(2)),
                    GpuBuiltin::WorkgroupIdX => (BUILTIN_WORKGROUP_ID, Some(0)),
                    GpuBuiltin::WorkgroupIdY => (BUILTIN_WORKGROUP_ID, Some(1)),
                    GpuBuiltin::WorkgroupIdZ => (BUILTIN_WORKGROUP_ID, Some(2)),
                    GpuBuiltin::NumWorkgroupsX => (BUILTIN_NUM_WORKGROUPS, Some(0)),
                    GpuBuiltin::NumWorkgroupsY => (BUILTIN_NUM_WORKGROUPS, Some(1)),
                    GpuBuiltin::NumWorkgroupsZ => (BUILTIN_NUM_WORKGROUPS, Some(2)),
                    GpuBuiltin::SubgroupId => (BUILTIN_SUBGROUP_ID, None),
                    GpuBuiltin::SubgroupLocalInvocationId => {
                        (BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, None)
                    }
                    GpuBuiltin::SubgroupSize => (BUILTIN_SUBGROUP_SIZE, None),
                    _ => unreachable!(),
                };
                if let Some(&cached) = self.builtin_vals.get(b) {
                    return Ok(cached);
                }
                let var = self.builtin_vars[&spv_bi];
                if let Some(c) = comp {
                    let vec_val = self.alloc_id();
                    push_inst(&mut self.func_body, OP_LOAD, &[self.ty_uvec3, vec_val, var]);
                    let res = self.alloc_id();
                    push_inst(
                        &mut self.func_body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_u32, res, vec_val, c],
                    );
                    Ok(res)
                } else {
                    let res = self.alloc_id();
                    push_inst(&mut self.func_body, OP_LOAD, &[self.ty_u32, res, var]);
                    Ok(res)
                }
            }
            GpuExpr::CallStackLoad { index } => {
                let arr_var = self.call_stack_var.ok_or_else(|| SpirvError {
                    message: "CallStackLoad without call_stack_slots".into(),
                })?;
                let idx_id = self.emit_expr(index)?;
                let ptr_u64 = self.ptr_type(SC_FUNCTION, self.ty_u64);
                let elem_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_u64, elem_ptr, arr_var, idx_id],
                );
                let res = self.alloc_id();
                push_inst(&mut self.func_body, OP_LOAD, &[self.ty_u64, res, elem_ptr]);
                Ok(res)
            }
            GpuExpr::ArgRegLoad(slot) => {
                let arr_var = self.arg_reg_var.ok_or_else(|| SpirvError {
                    message: "ArgRegLoad without arg_reg_slots".into(),
                })?;
                let idx_id = self.const_u32(*slot);
                let ptr_u64 = self.ptr_type(SC_FUNCTION, self.ty_u64);
                let elem_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_u64, elem_ptr, arr_var, idx_id],
                );
                let res = self.alloc_id();
                push_inst(&mut self.func_body, OP_LOAD, &[self.ty_u64, res, elem_ptr]);
                Ok(res)
            }
            GpuExpr::GlobalLoad { addr, width, align } => {
                let addr_id = self.emit_expr(addr)?;
                let mem_ty = self.mem_width_ty(*width);
                let is_ro = extract_param_base(addr)
                    .and_then(|p| self.ro_params.get(p as usize).copied())
                    .unwrap_or(false);
                let (_, ptr_st, ptr_el) = if is_ro {
                    self.psb_ro_wrapper(mem_ty)
                } else {
                    self.psb_wrapper(mem_ty)
                };
                let st_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_CONVERT_U_TO_PTR,
                    &[ptr_st, st_ptr, addr_id],
                );
                let zero = self.const_u32(0);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_el, el_ptr, st_ptr, zero],
                );
                let raw = self.alloc_id();
                let eff_align = (*align).max(width.byte_size());
                push_inst(
                    &mut self.func_body,
                    OP_LOAD,
                    &[mem_ty, raw, el_ptr, MEM_ACCESS_ALIGNED, eff_align],
                );
                Ok(self.widen_after_load(raw, *width))
            }
            GpuExpr::SharedLoad {
                var_idx,
                byte_offset,
                width,
            } => {
                let (wg_var, wg_elem_ty) = self.shared_vars[*var_idx as usize];
                let sv_decl = &self.module.shared_vars[*var_idx as usize];
                let off_u64 = self.emit_expr(byte_offset)?;
                let elem_idx = self.shared_elem_index(off_u64, sv_decl.elem_ty.byte_size());
                let ptr_wg_el = self.ptr_type(SC_WORKGROUP, wg_elem_ty);
                let el_ptr = self.alloc_id();
                push_inst(
                    &mut self.func_body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_el, el_ptr, wg_var, elem_idx],
                );
                let raw = self.alloc_id();
                push_inst(&mut self.func_body, OP_LOAD, &[wg_elem_ty, raw, el_ptr]);
                let want = width.scalar_type();
                Ok(if sv_decl.elem_ty != want {
                    self.cast_scalar(raw, sv_decl.elem_ty, want)
                } else {
                    raw
                })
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
                    let spv_op = match (op, op_ty.is_float(), op_ty.is_signed_int()) {
                        (BinaryOp::Eq, true, _) => OP_F_ORD_EQUAL,
                        (BinaryOp::Ne, true, _) => OP_F_UNORD_NOT_EQUAL,
                        (BinaryOp::Lt, true, _) => OP_F_ORD_LESS_THAN,
                        (BinaryOp::Le, true, _) => OP_F_ORD_LESS_THAN_EQUAL,
                        (BinaryOp::Gt, true, _) => OP_F_ORD_GREATER_THAN,
                        (BinaryOp::Ge, true, _) => OP_F_ORD_GREATER_THAN_EQUAL,
                        (BinaryOp::Eq, false, _) => OP_I_EQUAL,
                        (BinaryOp::Ne, false, _) => OP_I_NOT_EQUAL,
                        (BinaryOp::Lt, false, true) => OP_S_LESS_THAN,
                        (BinaryOp::Le, false, true) => OP_S_LESS_THAN_EQUAL,
                        (BinaryOp::Gt, false, true) => OP_S_GREATER_THAN,
                        (BinaryOp::Ge, false, true) => OP_S_GREATER_THAN_EQUAL,
                        (BinaryOp::Lt, false, false) => OP_U_LESS_THAN,
                        (BinaryOp::Le, false, false) => OP_U_LESS_THAN_EQUAL,
                        (BinaryOp::Gt, false, false) => OP_U_GREATER_THAN,
                        (BinaryOp::Ge, false, false) => OP_U_GREATER_THAN_EQUAL,
                        _ => unreachable!(),
                    };
                    let cmp_b = self.alloc_id();
                    push_inst(&mut self.func_body, spv_op, &[self.ty_bool, cmp_b, l, r]);
                    if *res_ty == GpuScalarType::Bool {
                        return Ok(cmp_b);
                    }
                    let one = self.const_i32(1);
                    let zero = self.const_i32(0);
                    let sel = self.alloc_id();
                    push_inst(
                        &mut self.func_body,
                        OP_SELECT,
                        &[self.ty_i32, sel, cmp_b, one, zero],
                    );
                    return Ok(sel);
                }
                let ty_id = self.scalar_ty_id(*op_ty);
                let res = self.alloc_id();
                match op {
                    BinaryOp::Min | BinaryOp::Max => {
                        let glsl_op = match (op, op_ty.is_float(), op_ty.is_signed_int()) {
                            (BinaryOp::Min, true, _) => GLSL_FMIN,
                            (BinaryOp::Max, true, _) => GLSL_FMAX,
                            (BinaryOp::Min, false, true) => GLSL_SMIN,
                            (BinaryOp::Max, false, true) => GLSL_SMAX,
                            (BinaryOp::Min, false, false) => GLSL_UMIN,
                            (BinaryOp::Max, false, false) => GLSL_UMAX,
                            _ => unreachable!(),
                        };
                        push_inst(
                            &mut self.func_body,
                            OP_EXT_INST,
                            &[ty_id, res, self.glsl_ext_id, glsl_op, l, r],
                        );
                    }
                    _ => {
                        let spv_op = match (op, op_ty.is_float(), op_ty.is_signed_int()) {
                            (BinaryOp::Add, true, _) => OP_F_ADD,
                            (BinaryOp::Sub, true, _) => OP_F_SUB,
                            (BinaryOp::Mul, true, _) => OP_F_MUL,
                            (BinaryOp::Div, true, _) => OP_F_DIV,
                            (BinaryOp::Rem, true, _) => OP_F_REM,
                            (BinaryOp::Add, false, _) => OP_I_ADD,
                            (BinaryOp::Sub, false, _) => OP_I_SUB,
                            (BinaryOp::Mul, false, _) => OP_I_MUL,
                            (BinaryOp::Div, false, true) => OP_S_DIV,
                            (BinaryOp::Div, false, false) => OP_U_DIV,
                            (BinaryOp::Rem, false, true) => OP_S_REM,
                            (BinaryOp::Rem, false, false) => OP_U_MOD,
                            (BinaryOp::And, false, _) => OP_BITWISE_AND,
                            (BinaryOp::Or, false, _) => OP_BITWISE_OR,
                            (BinaryOp::Xor, false, _) => OP_BITWISE_XOR,
                            (BinaryOp::Shl, false, _) => OP_SHIFT_LEFT_LOGICAL,
                            (BinaryOp::Shr, false, true) => OP_SHIFT_RIGHT_ARITHMETIC,
                            (BinaryOp::Shr, false, false) => OP_SHIFT_RIGHT_LOGICAL,
                            _ => {
                                return Err(SpirvError {
                                    message: format!("unsupported binary op {op:?} on {op_ty:?}"),
                                });
                            }
                        };
                        push_inst(&mut self.func_body, spv_op, &[ty_id, res, l, r]);
                    }
                }
                Ok(res)
            }
            GpuExpr::Unary { op, val, ty } => {
                let v = self.emit_expr(val)?;
                let ty_id = self.scalar_ty_id(*ty);
                let res = self.alloc_id();
                match op {
                    UnaryOp::Neg => {
                        let spv_op = if ty.is_float() {
                            OP_F_NEGATE
                        } else {
                            OP_S_NEGATE
                        };
                        push_inst(&mut self.func_body, spv_op, &[ty_id, res, v]);
                    }
                    UnaryOp::Not => {
                        push_inst(&mut self.func_body, OP_NOT, &[ty_id, res, v]);
                    }
                    UnaryOp::Abs => {
                        let gop = if ty.is_float() { GLSL_FABS } else { GLSL_SABS };
                        push_inst(
                            &mut self.func_body,
                            OP_EXT_INST,
                            &[ty_id, res, self.glsl_ext_id, gop, v],
                        );
                    }
                    UnaryOp::Sqrt => {
                        push_inst(
                            &mut self.func_body,
                            OP_EXT_INST,
                            &[ty_id, res, self.glsl_ext_id, GLSL_SQRT, v],
                        );
                    }
                    UnaryOp::Ceil => {
                        push_inst(
                            &mut self.func_body,
                            OP_EXT_INST,
                            &[ty_id, res, self.glsl_ext_id, GLSL_CEIL, v],
                        );
                    }
                    UnaryOp::Floor => {
                        push_inst(
                            &mut self.func_body,
                            OP_EXT_INST,
                            &[ty_id, res, self.glsl_ext_id, GLSL_FLOOR, v],
                        );
                    }
                    UnaryOp::Trunc => {
                        push_inst(
                            &mut self.func_body,
                            OP_EXT_INST,
                            &[ty_id, res, self.glsl_ext_id, GLSL_TRUNC, v],
                        );
                    }
                    UnaryOp::Nearest => {
                        push_inst(
                            &mut self.func_body,
                            OP_EXT_INST,
                            &[ty_id, res, self.glsl_ext_id, GLSL_ROUND_EVEN, v],
                        );
                    }
                    UnaryOp::Popcnt => {
                        push_inst(&mut self.func_body, OP_BIT_COUNT, &[ty_id, res, v]);
                    }
                    _ => {
                        return Err(SpirvError {
                            message: format!("unsupported unary op {op:?}"),
                        });
                    }
                }
                Ok(res)
            }
            GpuExpr::Convert { from, to, val } => {
                let v = self.emit_expr(val)?;
                if from == to {
                    return Ok(v);
                }
                let dst_ty = self.scalar_ty_id(*to);
                let res = self.alloc_id();
                match (from, to) {
                    (GpuScalarType::F32, GpuScalarType::F64)
                    | (GpuScalarType::F64, GpuScalarType::F32) => {
                        push_inst(&mut self.func_body, OP_F_CONVERT, &[dst_ty, res, v]);
                    }
                    (
                        GpuScalarType::I32 | GpuScalarType::I64,
                        GpuScalarType::F32 | GpuScalarType::F64,
                    ) => {
                        push_inst(&mut self.func_body, OP_CONVERT_S_TO_F, &[dst_ty, res, v]);
                    }
                    (
                        GpuScalarType::U32 | GpuScalarType::U64,
                        GpuScalarType::F32 | GpuScalarType::F64,
                    ) => {
                        push_inst(&mut self.func_body, OP_CONVERT_U_TO_F, &[dst_ty, res, v]);
                    }
                    (
                        GpuScalarType::F32 | GpuScalarType::F64,
                        GpuScalarType::I32 | GpuScalarType::I64,
                    ) => {
                        push_inst(&mut self.func_body, OP_CONVERT_F_TO_S, &[dst_ty, res, v]);
                    }
                    (
                        GpuScalarType::F32 | GpuScalarType::F64,
                        GpuScalarType::U32 | GpuScalarType::U64,
                    ) => {
                        push_inst(&mut self.func_body, OP_CONVERT_F_TO_U, &[dst_ty, res, v]);
                    }
                    _ => {
                        return Ok(self.cast_scalar(v, *from, *to));
                    }
                }
                Ok(res)
            }
            GpuExpr::Bitcast { from, to, val } => {
                let v = self.emit_expr(val)?;
                Ok(self.cast_scalar(v, *from, *to))
            }
            GpuExpr::Select {
                cond,
                then_val,
                else_val,
                ty,
            } => {
                let c = self.emit_expr(cond)?;
                let t = self.emit_expr(then_val)?;
                let f = self.emit_expr(else_val)?;
                let ty_id = self.scalar_ty_id(*ty);
                let res = self.alloc_id();
                push_inst(&mut self.func_body, OP_SELECT, &[ty_id, res, c, t, f]);
                Ok(res)
            }
        }
    }

    fn finish(self) -> Vec<u32> {
        let entry_lbl = self.next_id;
        let bound = entry_lbl + 1;

        let mut words = Vec::with_capacity(256);
        // SPIR-V 1.5 Header
        words.push(SPIRV_MAGIC);
        words.push(SPIRV_VERSION_1_5);
        words.push(0); // generator
        words.push(bound);
        words.push(0); // schema

        words.extend_from_slice(&self.caps);
        words.extend_from_slice(&self.ext_imports);
        words.extend_from_slice(&self.mem_model);
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.debug_names);
        words.extend_from_slice(&self.annotations);
        words.extend_from_slice(&self.types_consts_globals);

        // Function definition
        push_inst(
            &mut words,
            OP_FUNCTION,
            &[
                self.ty_void,
                self.main_fn_id,
                FN_CONTROL_NONE,
                self.ty_fn_void,
            ],
        );
        push_inst(&mut words, OP_LABEL, &[entry_lbl]);
        words.extend_from_slice(&self.func_vars);
        words.extend_from_slice(&self.func_body);
        push_inst(&mut words, OP_FUNCTION_END, &[]);

        words
    }
}
