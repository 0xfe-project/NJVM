//! Encoder for NJVM Binary IR (`.nir`) v1 little-endian 32-bit word stream.

use std::collections::HashMap;

use njvm_ir::{
    AbiStructLayout, AbiType, CallCSig, Catch, ConstVal, DataLabelFixup, DataReloc,
    DataRelocTarget, DataSegment, DataSymbol, ElementSegment, Export, Expr, ExternFunc,
    ExternGlobal, Function, FunctionType, Global, GlobalType, GpuKernel, GpuSharedVar, Import,
    ImportKind, InitExpr, MemoryType, Module, Op, SegmentMode, TableType, Tag, TargetLayout,
};

use crate::wire::*;

pub(crate) struct StringTable {
    strings: Vec<String>,
    index: HashMap<String, u32>,
}

impl StringTable {
    pub(crate) fn new() -> Self {
        Self {
            strings: Vec::new(),
            index: HashMap::new(),
        }
    }

    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.index.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.to_owned());
        self.index.insert(s.to_owned(), id);
        id
    }

    pub(crate) fn encode(&self) -> Vec<u32> {
        let mut out = Vec::new();
        out.push(self.strings.len() as u32);
        for s in &self.strings {
            push_bytes_padded(&mut out, s.as_bytes());
        }
        out
    }
}

#[inline]
fn push_u64(out: &mut Vec<u32>, v: u64) {
    out.push(v as u32);
    out.push((v >> 32) as u32);
}

#[inline]
fn push_i64(out: &mut Vec<u32>, v: i64) {
    push_u64(out, v as u64);
}

#[inline]
fn push_opt_u32(out: &mut Vec<u32>, v: Option<u32>) {
    out.push(v.unwrap_or(NONE_U32));
}

#[inline]
fn push_bytes_padded(out: &mut Vec<u32>, bytes: &[u8]) {
    out.push(bytes.len() as u32);
    let mut chunks = bytes.chunks_exact(4);
    for c in &mut chunks {
        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        out.push(u32::from_le_bytes(tail));
    }
}

#[inline]
pub(crate) fn push_record(out: &mut Vec<u32>, opcode: u16, payload: &[u32]) {
    let total_short = 1 + payload.len();
    if total_short < LONG_RECORD_MARKER as usize {
        out.push(((total_short as u32) << 16) | (opcode as u32));
    } else {
        let total_long = 2 + payload.len();
        out.push((LONG_RECORD_MARKER << 16) | (opcode as u32));
        out.push(total_long as u32);
    }
    out.extend_from_slice(payload);
}

fn push_const_val(out: &mut Vec<u32>, val: ConstVal) {
    match val {
        ConstVal::I32(v) => {
            out.push(CONST_I32);
            out.push(v as u32);
        }
        ConstVal::I64(v) => {
            out.push(CONST_I64);
            push_i64(out, v);
        }
        ConstVal::F32(bits) => {
            out.push(CONST_F32);
            out.push(bits);
        }
        ConstVal::F64(bits) => {
            out.push(CONST_F64);
            push_u64(out, bits);
        }
        ConstVal::V128(bytes) => {
            out.push(CONST_V128);
            for c in bytes.chunks_exact(4) {
                out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
    }
}

fn push_init_expr(out: &mut Vec<u32>, init: InitExpr) {
    match init {
        InitExpr::Const(c) => {
            out.push(INIT_CONST);
            push_const_val(out, c);
        }
        InitExpr::GlobalGet(idx) => {
            out.push(INIT_GLOBAL_GET);
            out.push(idx);
        }
    }
}

fn push_segment_mode(out: &mut Vec<u32>, mode: SegmentMode) {
    match mode {
        SegmentMode::Passive => out.push(SEG_PASSIVE),
        SegmentMode::Active { index, offset } => {
            out.push(SEG_ACTIVE);
            out.push(index);
            push_init_expr(out, offset);
        }
    }
}

fn push_table_type(out: &mut Vec<u32>, t: TableType) {
    out.push(t.min);
    push_opt_u32(out, t.max);
}

fn push_memory_type(out: &mut Vec<u32>, m: MemoryType) {
    out.push(m.min);
    push_opt_u32(out, m.max);
    out.push(m.shared as u32);
}

fn push_global_type(out: &mut Vec<u32>, g: GlobalType) {
    out.push(encode_type(g.ty));
    out.push(g.mutable as u32);
}

fn push_tag(out: &mut Vec<u32>, tag: &Tag) {
    out.push(tag.params.len() as u32);
    for &ty in &tag.params {
        out.push(encode_type(ty));
    }
}

fn push_abi_type(out: &mut Vec<u32>, ty: AbiType) {
    out.push(encode_abi_type_tag(ty));
    if let AbiType::Struct(id) = ty {
        out.push(id.0);
    }
}

fn encode_target_layout(out: &mut Vec<u32>, tl: TargetLayout) {
    out.push(encode_target_kind(tl.target));
    let packed = (tl.ptr_bytes as u32)
        | ((tl.ptr_align as u32) << 8)
        | ((tl.long_bytes as u32) << 16)
        | (encode_endian(tl.endian) << 24);
    out.push(packed);
}

pub(crate) fn encode_module_meta(module: &Module, strtab: &mut StringTable) -> Vec<u32> {
    let mut out = Vec::new();
    encode_target_layout(&mut out, module.target_layout);
    push_opt_u32(&mut out, module.start);
    push_opt_u32(&mut out, module.stack_pointer);
    push_opt_u32(&mut out, module.tls_base);
    push_u64(&mut out, module.tls_bss_size);

    out.push(module.types.len() as u32);
    for FunctionType { params, results } in &module.types {
        out.push(params.len() as u32);
        for &t in params {
            out.push(encode_type(t));
        }
        out.push(results.len() as u32);
        for &t in results {
            out.push(encode_type(t));
        }
    }

    out.push(module.imports.len() as u32);
    for Import {
        module: m,
        name,
        kind,
    } in &module.imports
    {
        out.push(strtab.intern(m));
        out.push(strtab.intern(name));
        match kind {
            ImportKind::Function(idx) => {
                out.push(IMPORT_FUNCTION);
                out.push(*idx);
            }
            ImportKind::Table(t) => {
                out.push(IMPORT_TABLE);
                push_table_type(&mut out, *t);
            }
            ImportKind::Memory(m) => {
                out.push(IMPORT_MEMORY);
                push_memory_type(&mut out, *m);
            }
            ImportKind::Global(g) => {
                out.push(IMPORT_GLOBAL);
                push_global_type(&mut out, *g);
            }
            ImportKind::Tag(t) => {
                out.push(IMPORT_TAG);
                push_tag(&mut out, t);
            }
        }
    }

    out.push(module.tables.len() as u32);
    for &t in &module.tables {
        push_table_type(&mut out, t);
    }

    out.push(module.memories.len() as u32);
    for &m in &module.memories {
        push_memory_type(&mut out, m);
    }

    out.push(module.globals.len() as u32);
    for Global { ty, init } in &module.globals {
        push_global_type(&mut out, *ty);
        push_init_expr(&mut out, *init);
    }

    out.push(module.tags.len() as u32);
    for tag in &module.tags {
        push_tag(&mut out, tag);
    }

    out.push(module.exports.len() as u32);
    for Export { name, kind, index } in &module.exports {
        out.push(strtab.intern(name));
        out.push(encode_export_kind(*kind));
        out.push(*index);
    }

    out.push(module.elements.len() as u32);
    for ElementSegment { mode, funcs } in &module.elements {
        push_segment_mode(&mut out, *mode);
        out.push(funcs.len() as u32);
        out.extend_from_slice(funcs);
    }

    out.push(module.weak_exports.len() as u32);
    for name in &module.weak_exports {
        out.push(strtab.intern(name));
    }

    out.push(module.func_c_abi_sigs.len() as u32);
    for &(func_idx, sig_idx) in &module.func_c_abi_sigs {
        out.push(func_idx);
        out.push(sig_idx);
    }

    out.push(module.extern_tls_globals.len() as u32);
    out.extend_from_slice(&module.extern_tls_globals);

    if !module.inline_hints.is_empty() || !module.cold_functions.is_empty() {
        out.push(module.inline_hints.len() as u32);
        for &(func_idx, hint) in &module.inline_hints {
            out.push(func_idx);
            out.push(encode_inline_hint(hint));
        }
    }

    if !module.cold_functions.is_empty() {
        out.push(module.cold_functions.len() as u32);
        out.extend_from_slice(&module.cold_functions);
    }

    out
}

pub(crate) fn encode_gpu_meta(module: &Module, strtab: &mut StringTable) -> Vec<u32> {
    let mut out = Vec::new();
    out.push(module.gpu_kernels.len() as u32);
    for GpuKernel {
        func_idx,
        name,
        workgroup_size,
    } in &module.gpu_kernels
    {
        out.push(*func_idx);
        out.push(strtab.intern(name));
        out.push(workgroup_size[0]);
        out.push(workgroup_size[1]);
        out.push(workgroup_size[2]);
    }
    out.push(module.gpu_shared_vars.len() as u32);
    for GpuSharedVar {
        name,
        elem_ty,
        elem_count,
        align,
    } in &module.gpu_shared_vars
    {
        out.push(strtab.intern(name));
        out.push(encode_type(*elem_ty));
        out.push(*elem_count);
        out.push(*align);
    }
    out
}

pub(crate) fn encode_abi_info(module: &Module, strtab: &mut StringTable) -> Vec<u32> {
    let mut out = Vec::new();

    out.push(module.abi_structs.len() as u32);
    for AbiStructLayout {
        size,
        align,
        fields,
    } in &module.abi_structs
    {
        out.push(*size);
        out.push(*align);
        out.push(fields.len() as u32);
        for f in fields {
            out.push(f.offset);
            push_abi_type(&mut out, f.ty);
        }
    }

    out.push(module.call_c_sigs.len() as u32);
    for CallCSig {
        params,
        ret,
        fixed_args,
    } in &module.call_c_sigs
    {
        out.push(params.len() as u32);
        for &p in params {
            push_abi_type(&mut out, p);
        }
        push_abi_type(&mut out, *ret);
        push_opt_u32(&mut out, *fixed_args);
    }

    out.push(module.extern_funcs.len() as u32);
    for (
        index,
        ExternFunc {
            name,
            sig,
            noreturn,
        },
    ) in module.extern_funcs.iter().enumerate()
    {
        out.push(strtab.intern(name));
        out.push(*sig);
        let mut flags = 0u32;
        if *noreturn {
            flags |= EXTERN_FUNC_NORETURN;
        }
        if module.cold_extern_funcs.contains(&(index as u32)) {
            flags |= EXTERN_FUNC_COLD;
        }
        out.push(flags);
    }

    out.push(module.extern_globals.len() as u32);
    for ExternGlobal {
        name,
        ty,
        mutable,
        size,
        align,
    } in &module.extern_globals
    {
        out.push(strtab.intern(name));
        out.push(encode_type(*ty));
        out.push(*mutable as u32);
        out.push(*size);
        out.push(*align);
    }

    out
}

pub(crate) fn encode_data(module: &Module) -> Vec<u32> {
    let mut out = Vec::new();
    out.push(module.data.len() as u32);
    for DataSegment { mode, bytes } in &module.data {
        push_segment_mode(&mut out, *mode);
        push_bytes_padded(&mut out, bytes);
    }
    push_bytes_padded(&mut out, &module.tls_data);
    out
}

pub(crate) fn encode_data_meta(module: &Module, strtab: &mut StringTable) -> Vec<u32> {
    let mut out = Vec::new();

    out.push(module.data_label_fixups.len() as u32);
    for DataLabelFixup {
        segment,
        offset,
        function,
        label,
    } in &module.data_label_fixups
    {
        out.push(*segment);
        out.push(*offset);
        out.push(*function);
        out.push(*label);
    }

    out.push(module.data_relocs.len() as u32);
    for DataReloc {
        offset,
        target,
        addend,
    } in &module.data_relocs
    {
        push_u64(&mut out, *offset);
        match target {
            DataRelocTarget::DataOffset(off) => {
                out.push(RELOC_DATA_OFFSET);
                push_u64(&mut out, *off);
            }
            DataRelocTarget::BssOffset(off) => {
                out.push(RELOC_BSS_OFFSET);
                push_u64(&mut out, *off);
            }
            DataRelocTarget::LocalFunc(idx) => {
                out.push(RELOC_LOCAL_FUNC);
                out.push(*idx);
            }
            DataRelocTarget::ExternSymbol(name) => {
                out.push(RELOC_EXTERN_SYMBOL);
                out.push(strtab.intern(name));
            }
        }
        push_i64(&mut out, *addend);
    }

    out.push(module.data_symbols.len() as u32);
    for DataSymbol {
        name,
        offset,
        size,
        is_bss,
        is_tls,
        weak,
        is_local,
        align,
        bind_name,
    } in &module.data_symbols
    {
        out.push(strtab.intern(name));
        push_u64(&mut out, *offset);
        push_u64(&mut out, *size);
        let mut flags = 0u32;
        if *is_bss {
            flags |= DATA_SYM_IS_BSS;
        }
        if *is_tls {
            flags |= DATA_SYM_IS_TLS;
        }
        if *weak {
            flags |= DATA_SYM_WEAK;
        }
        if *is_local {
            flags |= DATA_SYM_IS_LOCAL;
        }
        out.push(flags);
        out.push(*align);
        let bind_id = bind_name.as_deref().map(|s| strtab.intern(s));
        push_opt_u32(&mut out, bind_id);
    }

    out
}

struct FuncExprStream {
    words: Vec<u32>,
    count: u32,
}

impl FuncExprStream {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            count: 0,
        }
    }

    fn emit_expr(&mut self, expr: &Expr) -> u32 {
        let mut p = Vec::new();
        let opcode = match expr {
            Expr::Const { ty, val } => {
                p.push(encode_type(*ty));
                push_const_val(&mut p, *val);
                EXPR_CONST
            }
            Expr::Binary { op, lhs, rhs, ty } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                p.push(encode_binary_op(*op));
                p.push(encode_type(*ty));
                p.push(l);
                p.push(r);
                EXPR_BINARY
            }
            Expr::Unary { op, val, ty } => {
                let v = self.emit_expr(val);
                p.push(encode_unary_op(*op));
                p.push(encode_type(*ty));
                p.push(v);
                EXPR_UNARY
            }
            Expr::Convert { from, to, val } => {
                let v = self.emit_expr(val);
                p.push(encode_type(*from));
                p.push(encode_type(*to));
                p.push(v);
                EXPR_CONVERT
            }
            Expr::Bitcast { from, to, val } => {
                let v = self.emit_expr(val);
                p.push(encode_type(*from));
                p.push(encode_type(*to));
                p.push(v);
                EXPR_BITCAST
            }
            Expr::Select {
                cond,
                then_val,
                else_val,
            } => {
                let c = self.emit_expr(cond);
                let t = self.emit_expr(then_val);
                let e = self.emit_expr(else_val);
                p.push(c);
                p.push(t);
                p.push(e);
                EXPR_SELECT
            }
            Expr::Load {
                ty,
                ptr,
                offset,
                align,
            } => {
                let ptr_id = self.emit_expr(ptr);
                p.push(encode_mem_type(*ty));
                p.push(ptr_id);
                p.push(*offset);
                p.push(*align);
                EXPR_LOAD
            }
            Expr::LocalGet(idx) => {
                p.push(*idx);
                EXPR_LOCAL_GET
            }
            Expr::GlobalGet(idx) => {
                p.push(*idx);
                EXPR_GLOBAL_GET
            }
            Expr::LocalTee { idx, val } => {
                let v = self.emit_expr(val);
                p.push(*idx);
                p.push(v);
                EXPR_LOCAL_TEE
            }
            Expr::MemorySize => EXPR_MEMORY_SIZE,
            Expr::MemoryGrow { delta } => {
                let d = self.emit_expr(delta);
                p.push(d);
                EXPR_MEMORY_GROW
            }
            Expr::Call { func_idx, args } => {
                let ids: Vec<u32> = args.iter().map(|a| self.emit_expr(a)).collect();
                p.push(*func_idx);
                p.push(ids.len() as u32);
                p.extend_from_slice(&ids);
                EXPR_CALL
            }
            Expr::CallIndirect {
                type_idx,
                table_idx,
                callee,
                args,
            } => {
                let c = self.emit_expr(callee);
                let ids: Vec<u32> = args.iter().map(|a| self.emit_expr(a)).collect();
                p.push(*type_idx);
                p.push(*table_idx);
                p.push(c);
                p.push(ids.len() as u32);
                p.extend_from_slice(&ids);
                EXPR_CALL_INDIRECT
            }
            Expr::LabelAddr(lbl) => {
                p.push(*lbl);
                EXPR_LABEL_ADDR
            }
            Expr::ExternGlobalAddr(idx) => {
                p.push(*idx);
                EXPR_EXTERN_GLOBAL_ADDR
            }
            Expr::FuncAddr(idx) => {
                p.push(*idx);
                EXPR_FUNC_ADDR
            }
            Expr::CallC {
                func_idx,
                sig_override,
                args,
            } => {
                let ids: Vec<u32> = args.iter().map(|a| self.emit_expr(a)).collect();
                p.push(*func_idx);
                push_opt_u32(&mut p, *sig_override);
                p.push(ids.len() as u32);
                p.extend_from_slice(&ids);
                EXPR_CALL_C
            }
            Expr::CallCIndirect {
                sig_idx,
                callee,
                args,
            } => {
                let c = self.emit_expr(callee);
                let ids: Vec<u32> = args.iter().map(|a| self.emit_expr(a)).collect();
                p.push(*sig_idx);
                p.push(c);
                p.push(ids.len() as u32);
                p.extend_from_slice(&ids);
                EXPR_CALL_C_INDIRECT
            }
            Expr::SimdUnary { op, val } => {
                let v = self.emit_expr(val);
                p.push(encode_simd_unary_op(*op));
                p.push(v);
                EXPR_SIMD_UNARY
            }
            Expr::SimdBinary { op, lhs, rhs } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                p.push(encode_simd_binary_op(*op));
                p.push(l);
                p.push(r);
                EXPR_SIMD_BINARY
            }
            Expr::SimdTernary { op, a, b, c } => {
                let ia = self.emit_expr(a);
                let ib = self.emit_expr(b);
                let ic = self.emit_expr(c);
                p.push(encode_simd_ternary_op(*op));
                p.push(ia);
                p.push(ib);
                p.push(ic);
                EXPR_SIMD_TERNARY
            }
            Expr::SimdShift { op, vec, shift } => {
                let iv = self.emit_expr(vec);
                let is = self.emit_expr(shift);
                p.push(encode_simd_shift_op(*op));
                p.push(iv);
                p.push(is);
                EXPR_SIMD_SHIFT
            }
            Expr::SimdSplat { shape, val } => {
                let v = self.emit_expr(val);
                p.push(encode_simd_lane_shape(*shape));
                p.push(v);
                EXPR_SIMD_SPLAT
            }
            Expr::SimdExtractLane {
                shape,
                signed,
                lane,
                vec,
            } => {
                let v = self.emit_expr(vec);
                let packed = encode_simd_lane_shape(*shape)
                    | ((*signed as u32) << 8)
                    | ((*lane as u32) << 16);
                p.push(packed);
                p.push(v);
                EXPR_SIMD_EXTRACT_LANE
            }
            Expr::SimdReplaceLane {
                shape,
                lane,
                vec,
                val,
            } => {
                let iv = self.emit_expr(vec);
                let ival = self.emit_expr(val);
                let packed = encode_simd_lane_shape(*shape) | ((*lane as u32) << 16);
                p.push(packed);
                p.push(iv);
                p.push(ival);
                EXPR_SIMD_REPLACE_LANE
            }
            Expr::SimdShuffle { lanes, lhs, rhs } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                for c in lanes.chunks_exact(4) {
                    p.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                p.push(l);
                p.push(r);
                EXPR_SIMD_SHUFFLE
            }
            Expr::SimdLoadExt {
                kind,
                ptr,
                offset,
                align,
            } => {
                let ptr_id = self.emit_expr(ptr);
                p.push(encode_simd_load_kind(*kind));
                p.push(ptr_id);
                p.push(*offset);
                p.push(*align);
                EXPR_SIMD_LOAD_EXT
            }
            Expr::SimdLoadLane {
                width_bits,
                lane,
                ptr,
                vec,
                offset,
                align,
            } => {
                let ptr_id = self.emit_expr(ptr);
                let vec_id = self.emit_expr(vec);
                let packed = (*width_bits as u32) | ((*lane as u32) << 8);
                p.push(packed);
                p.push(ptr_id);
                p.push(vec_id);
                p.push(*offset);
                p.push(*align);
                EXPR_SIMD_LOAD_LANE
            }
            Expr::GpuBuiltin(b) => {
                p.push(encode_gpu_builtin(*b));
                EXPR_GPU_BUILTIN
            }
            Expr::GpuSharedAddr(idx) => {
                p.push(*idx);
                EXPR_GPU_SHARED_ADDR
            }
        };
        let id = self.count;
        self.count += 1;
        push_record(&mut self.words, opcode, &p);
        id
    }
}

fn emit_ops(ops: &[Op], exprs: &mut FuncExprStream, out: &mut Vec<u32>) {
    for op in ops {
        emit_op(op, exprs, out);
    }
}

fn emit_op(op: &Op, exprs: &mut FuncExprStream, out: &mut Vec<u32>) {
    let mut p = Vec::new();
    let opcode = match op {
        Op::Nop => OP_NOP,
        Op::Unreachable => OP_UNREACHABLE,
        Op::Label { id, params } => {
            p.push(*id);
            p.push(params.len() as u32);
            for &t in params {
                p.push(encode_type(t));
            }
            OP_LABEL
        }
        Op::Jmp { target } => {
            p.push(*target);
            OP_JMP
        }
        Op::JmpIf { cond, target } => {
            p.push(exprs.emit_expr(cond));
            p.push(*target);
            OP_JMP_IF
        }
        Op::BrTable {
            index,
            targets,
            default,
        } => {
            p.push(exprs.emit_expr(index));
            p.push(*default);
            p.push(targets.len() as u32);
            p.extend_from_slice(targets);
            OP_BR_TABLE
        }
        Op::GotoIndirect { target } => {
            p.push(exprs.emit_expr(target));
            OP_GOTO_INDIRECT
        }
        Op::Store {
            ty,
            ptr,
            val,
            offset,
            align,
        } => {
            p.push(encode_mem_type(*ty));
            p.push(exprs.emit_expr(ptr));
            p.push(exprs.emit_expr(val));
            p.push(*offset);
            p.push(*align);
            OP_STORE
        }
        Op::VolatileLoad { ptr, ty, dst } => {
            p.push(encode_mem_type(*ty));
            p.push(exprs.emit_expr(ptr));
            p.push(*dst);
            OP_VOLATILE_LOAD
        }
        Op::VolatileStore { ptr, ty, val } => {
            p.push(encode_mem_type(*ty));
            p.push(exprs.emit_expr(ptr));
            p.push(exprs.emit_expr(val));
            OP_VOLATILE_STORE
        }
        Op::Alloca { size, align, dst } => {
            p.push(exprs.emit_expr(size));
            p.push(*align);
            p.push(*dst);
            OP_ALLOCA
        }
        Op::StackSave { dst } => {
            p.push(*dst);
            OP_STACK_SAVE
        }
        Op::StackRestore { ptr } => {
            p.push(exprs.emit_expr(ptr));
            OP_STACK_RESTORE
        }
        Op::SimdStoreLane {
            width_bits,
            lane,
            ptr,
            vec,
            offset,
            align,
        } => {
            p.push((*width_bits as u32) | ((*lane as u32) << 8));
            p.push(exprs.emit_expr(ptr));
            p.push(exprs.emit_expr(vec));
            p.push(*offset);
            p.push(*align);
            OP_SIMD_STORE_LANE
        }
        Op::Block { body } => {
            p.push(body.len() as u32);
            push_record(out, OP_BLOCK, &p);
            emit_ops(body, exprs, out);
            return;
        }
        Op::Loop { body } => {
            p.push(body.len() as u32);
            push_record(out, OP_LOOP, &p);
            emit_ops(body, exprs, out);
            return;
        }
        Op::If {
            cond,
            then_body,
            else_body,
        } => {
            p.push(exprs.emit_expr(cond));
            p.push(then_body.len() as u32);
            p.push(else_body.len() as u32);
            push_record(out, OP_IF, &p);
            emit_ops(then_body, exprs, out);
            emit_ops(else_body, exprs, out);
            return;
        }
        Op::Switch {
            scrutinee,
            cases,
            default,
        } => {
            p.push(exprs.emit_expr(scrutinee));
            p.push(cases.len() as u32);
            for (cv, body) in cases {
                push_const_val(&mut p, *cv);
                p.push(body.len() as u32);
            }
            p.push(default.len() as u32);
            push_record(out, OP_SWITCH, &p);
            for (_, body) in cases {
                emit_ops(body, exprs, out);
            }
            emit_ops(default, exprs, out);
            return;
        }
        Op::TypeSwitch { scrutinee, cases } => {
            p.push(exprs.emit_expr(scrutinee));
            p.push(cases.len() as u32);
            for (ty, body) in cases {
                p.push(encode_type(*ty));
                p.push(body.len() as u32);
            }
            push_record(out, OP_TYPE_SWITCH, &p);
            for (_, body) in cases {
                emit_ops(body, exprs, out);
            }
            return;
        }
        Op::TryTable { body, catches } => {
            p.push(body.len() as u32);
            p.push(catches.len() as u32);
            for Catch {
                tag,
                bind,
                body: cbody,
            } in catches
            {
                push_opt_u32(&mut p, *tag);
                p.push(bind.len() as u32);
                p.extend_from_slice(bind);
                p.push(cbody.len() as u32);
            }
            push_record(out, OP_TRY_TABLE, &p);
            emit_ops(body, exprs, out);
            for c in catches {
                emit_ops(&c.body, exprs, out);
            }
            return;
        }
        Op::Await { channel, fallback } => {
            p.push(exprs.emit_expr(channel));
            p.push(fallback.len() as u32);
            push_record(out, OP_AWAIT, &p);
            emit_ops(fallback, exprs, out);
            return;
        }
        Op::Return { vals } => {
            p.push(vals.len() as u32);
            for v in vals {
                p.push(exprs.emit_expr(v));
            }
            OP_RETURN
        }
        Op::Call { func_idx, args } => {
            p.push(*func_idx);
            p.push(args.len() as u32);
            for a in args {
                p.push(exprs.emit_expr(a));
            }
            OP_CALL
        }
        Op::CallIndirect {
            type_idx,
            table_idx,
            callee,
            args,
        } => {
            p.push(*type_idx);
            p.push(*table_idx);
            p.push(exprs.emit_expr(callee));
            p.push(args.len() as u32);
            for a in args {
                p.push(exprs.emit_expr(a));
            }
            OP_CALL_INDIRECT
        }
        Op::CallC {
            func_idx,
            sig_override,
            args,
            sret_dst,
            ret_local,
        } => {
            p.push(*func_idx);
            push_opt_u32(&mut p, *sig_override);
            let sret_id = sret_dst.as_ref().map(|e| exprs.emit_expr(e));
            push_opt_u32(&mut p, sret_id);
            push_opt_u32(&mut p, *ret_local);
            p.push(args.len() as u32);
            for a in args {
                p.push(exprs.emit_expr(a));
            }
            OP_CALL_C
        }
        Op::CallCIndirect {
            sig_idx,
            callee,
            args,
            sret_dst,
            ret_local,
        } => {
            p.push(*sig_idx);
            p.push(exprs.emit_expr(callee));
            let sret_id = sret_dst.as_ref().map(|e| exprs.emit_expr(e));
            push_opt_u32(&mut p, sret_id);
            push_opt_u32(&mut p, *ret_local);
            p.push(args.len() as u32);
            for a in args {
                p.push(exprs.emit_expr(a));
            }
            OP_CALL_C_INDIRECT
        }
        Op::ReturnCall { func_idx, args } | Op::ReturnCallC { func_idx, args } => {
            p.push(*func_idx);
            p.push(args.len() as u32);
            for a in args {
                p.push(exprs.emit_expr(a));
            }
            if matches!(op, Op::ReturnCall { .. }) {
                OP_RETURN_CALL
            } else {
                OP_RETURN_CALL_C
            }
        }
        Op::ReturnCallCIndirect {
            sig_idx,
            callee,
            args,
        } => {
            p.push(*sig_idx);
            p.push(exprs.emit_expr(callee));
            p.push(args.len() as u32);
            for a in args {
                p.push(exprs.emit_expr(a));
            }
            OP_RETURN_CALL_C_INDIRECT
        }
        Op::OverflowArith {
            op,
            ty,
            lhs,
            rhs,
            value,
            overflowed,
        } => {
            p.push(encode_overflow_op(*op));
            p.push(encode_type(*ty));
            p.push(exprs.emit_expr(lhs));
            p.push(exprs.emit_expr(rhs));
            p.push(*value);
            p.push(*overflowed);
            OP_OVERFLOW_ARITH
        }
        Op::Throw { tag_idx, args } => {
            p.push(*tag_idx);
            p.push(args.len() as u32);
            for a in args {
                p.push(exprs.emit_expr(a));
            }
            OP_THROW
        }
        Op::Setjmp { buf, dest } => {
            p.push(exprs.emit_expr(buf));
            p.push(*dest);
            OP_SETJMP
        }
        Op::Longjmp { buf, val } => {
            p.push(exprs.emit_expr(buf));
            p.push(exprs.emit_expr(val));
            OP_LONGJMP
        }
        Op::Yield { val } => {
            p.push(exprs.emit_expr(val));
            OP_YIELD
        }
        Op::LocalSet { idx, val } => {
            p.push(*idx);
            p.push(exprs.emit_expr(val));
            OP_LOCAL_SET
        }
        Op::GlobalSet { idx, val } => {
            p.push(*idx);
            p.push(exprs.emit_expr(val));
            OP_GLOBAL_SET
        }
        Op::MemoryCopy { dest, src, len } => {
            p.push(exprs.emit_expr(dest));
            p.push(exprs.emit_expr(src));
            p.push(exprs.emit_expr(len));
            OP_MEMORY_COPY
        }
        Op::MemoryFill { dest, val, len } => {
            p.push(exprs.emit_expr(dest));
            p.push(exprs.emit_expr(val));
            p.push(exprs.emit_expr(len));
            OP_MEMORY_FILL
        }
        Op::MemoryInit {
            data_idx,
            dest,
            src,
            len,
        } => {
            p.push(*data_idx);
            p.push(exprs.emit_expr(dest));
            p.push(exprs.emit_expr(src));
            p.push(exprs.emit_expr(len));
            OP_MEMORY_INIT
        }
        Op::DataDrop { data_idx } => {
            p.push(*data_idx);
            OP_DATA_DROP
        }
        Op::MemorySize => OP_MEMORY_SIZE,
        Op::MemoryGrow { delta } => {
            p.push(exprs.emit_expr(delta));
            OP_MEMORY_GROW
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
            p.push(encode_atomic_op(*op));
            p.push(*width as u32);
            p.push(*offset);
            let ptr_id = ptr.as_ref().map(|e| exprs.emit_expr(e));
            let val_id = val.as_ref().map(|e| exprs.emit_expr(e));
            let rep_id = replacement.as_ref().map(|e| exprs.emit_expr(e));
            push_opt_u32(&mut p, ptr_id);
            push_opt_u32(&mut p, val_id);
            push_opt_u32(&mut p, rep_id);
            push_opt_u32(&mut p, *dest);
            OP_ATOMIC
        }
        Op::Const { ty, val } => {
            p.push(encode_type(*ty));
            push_const_val(&mut p, *val);
            OP_CONST
        }
        Op::Drop { val } => {
            p.push(exprs.emit_expr(val));
            OP_DROP
        }
        Op::GpuBarrier { kind, scope } => {
            p.push(encode_gpu_barrier_kind(*kind));
            p.push(encode_gpu_scope(*scope));
            OP_GPU_BARRIER
        }
    };
    push_record(out, opcode, &p);
}

pub(crate) fn encode_function(func: &Function) -> Vec<u32> {
    let mut exprs = FuncExprStream::new();
    let mut ops_words = Vec::new();
    emit_ops(&func.body, &mut exprs, &mut ops_words);

    let mut out = Vec::with_capacity(
        4 + func.params.len()
            + func.results.len()
            + func.locals.len()
            + exprs.words.len()
            + ops_words.len(),
    );
    out.push(func.params.len() as u32);
    for &t in &func.params {
        out.push(encode_type(t));
    }
    out.push(func.results.len() as u32);
    for &t in &func.results {
        out.push(encode_type(t));
    }
    out.push(func.locals.len() as u32);
    for &t in &func.locals {
        out.push(encode_type(t));
    }
    out.push(exprs.count);
    out.extend_from_slice(&exprs.words);
    out.extend_from_slice(&ops_words);
    out
}

pub fn encode_module(module: &Module) -> Vec<u8> {
    encode_module_with_generator(module, GEN_NJVM_IO)
}

pub fn encode_module_with_generator(module: &Module, generator: u32) -> Vec<u8> {
    let mut strtab = StringTable::new();

    let sec_module_meta = encode_module_meta(module, &mut strtab);
    let sec_abi_info = encode_abi_info(module, &mut strtab);
    let sec_data = encode_data(module);
    let sec_data_meta = encode_data_meta(module, &mut strtab);

    let mut sec_func_index = Vec::with_capacity(1 + module.functions.len() * 2);
    sec_func_index.push(module.functions.len() as u32);
    let mut sec_func_bodies = Vec::new();
    for f in &module.functions {
        let off = sec_func_bodies.len() as u32;
        let body = encode_function(f);
        let len = body.len() as u32;
        sec_func_index.push(off);
        sec_func_index.push(len);
        sec_func_bodies.extend_from_slice(&body);
    }

    let sec_gpu_meta = if !module.gpu_kernels.is_empty() || !module.gpu_shared_vars.is_empty() {
        Some(encode_gpu_meta(module, &mut strtab))
    } else {
        None
    };

    let sec_strtab = strtab.encode();

    let mut sections: Vec<(u32, Vec<u32>)> = vec![
        (SEC_STRTAB, sec_strtab),
        (SEC_MODULE_META, sec_module_meta),
        (SEC_ABI_INFO, sec_abi_info),
        (SEC_DATA, sec_data),
        (SEC_DATA_META, sec_data_meta),
        (SEC_FUNC_INDEX, sec_func_index),
        (SEC_FUNC_BODIES, sec_func_bodies),
    ];
    if let Some(gpu_meta) = sec_gpu_meta {
        sections.push((SEC_GPU_META, gpu_meta));
    }

    let dir_words = sections.len() * SECTION_ENTRY_WORDS;
    let total_payload_words: usize = sections.iter().map(|(_, w)| w.len()).sum();
    let total_words = HEADER_WORDS + dir_words + total_payload_words;

    let mut words = Vec::with_capacity(total_words);
    words.push(NIR_MAGIC);
    words.push(FORMAT_VERSION);
    words.push(generator);
    words.push(0); // flags
    words.push(sections.len() as u32);

    let mut cursor = (HEADER_WORDS + dir_words) as u32;
    for (kind, data) in &sections {
        words.push(*kind);
        words.push(cursor);
        words.push(data.len() as u32);
        cursor += data.len() as u32;
    }

    for (_, data) in sections {
        words.extend_from_slice(&data);
    }

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}
