//! Fast multi-module `.nir` v1 linker/merger with reachability GC and
//! zero-AST-decode function body remapping.
//!
//! Combines multiple `.nir` v1 binary modules into a single `.nir` v1 module:
//! - Cross-module symbol resolution (strong overrides weak; first-wins tie-break).
//! - Per-module local data symbol disambiguation to avoid name collisions.
//! - Static data, BSS, TLS data, TLS BSS concatenation with alignment & relocation rebasing.
//! - Optional reachability GC from root symbols using linear word-stream scanning
//!   (dead functions are never decoded or copied).
//! - Zero-AST-decode word-stream index remapping for live `FUNC_BODIES`.

use std::collections::{HashMap, HashSet, VecDeque};

use njvm_ir::{
    AbiStructId, AbiStructLayout, AbiType, CallCSig, DataLabelFixup, DataReloc, DataRelocTarget,
    DataSegment, DataSymbol, ElementSegment, Export, ExportKind, Expr, ExternFunc, ExternGlobal,
    Function, FunctionType, Import, ImportKind, Module, Op, SegmentMode, TargetLayout,
};

use crate::decode::{
    bytes_to_words, decode_abi_info, decode_data, decode_data_meta, decode_function_words,
    decode_module_meta, decode_strtab, parse_header_words, section_slice,
};
use crate::encode::{
    encode_abi_info, encode_data, encode_data_meta, encode_function, encode_module_meta,
    push_record, StringTable,
};
use crate::wire::*;
use crate::{DecodeError, Error};

/// Options controlling multi-`.nir` merging.
#[derive(Clone, Debug, Default)]
pub struct MergeOptions {
    /// If `Some`, run reachability GC starting from these exported function/data symbol names.
    /// If `None`, keep all winning functions and data from all input modules.
    pub gc_roots: Option<Vec<String>>,
    /// Optional override for the merged module's `TargetLayout`.
    /// Defaults to the first input module's `target_layout`.
    pub target_layout: Option<TargetLayout>,
    /// Generator ID written into the merged `.nir` header (defaults to `GEN_NJVM_IO`).
    pub generator: Option<u32>,
}

/// Statistics produced by a merge operation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MergeStats {
    pub input_modules: usize,
    pub input_functions: usize,
    pub live_functions: usize,
    pub stripped_functions: usize,
    pub internalized_calls: usize,
    pub input_bytes: usize,
    pub output_bytes: usize,
}

/// Output of merging multiple `.nir` modules.
#[derive(Clone, Debug)]
pub struct MergeOutput {
    pub bytes: Vec<u8>,
    pub stats: MergeStats,
}

#[inline]
fn err(msg: impl Into<String>) -> Error {
    Error::Decode(DecodeError(msg.into()))
}

/// Parsed metadata + raw word slices of one input `.nir` module.
/// Function bodies remain untouched in `words` until needed.
struct ParsedInput {
    words: Vec<u32>,
    meta: Module,
    /// `(abs_word_start, word_len)` inside `self.words` for each function.
    func_slices: Vec<(usize, usize)>,
    /// Byte size of module's initialized data segment 0 (if any).
    data_len: u64,
    /// Byte size of module's non-TLS BSS (computed from `data_symbols`).
    bss_len: u64,
    /// Local data symbol names in this module (mapped to disambiguated name when >1 module).
    local_data_renames: HashMap<String, String>,
}

fn parse_input(bytes: &[u8], mod_idx: usize, rename_locals: bool) -> Result<ParsedInput, Error> {
    let words = bytes_to_words(bytes)?;
    let header = parse_header_words(&words)?;

    let strtab_sec = header
        .find_section(SEC_STRTAB)
        .ok_or_else(|| err("missing required STRTAB section"))?;
    let meta_sec = header
        .find_section(SEC_MODULE_META)
        .ok_or_else(|| err("missing required MODULE_META section"))?;
    let func_idx_sec = header
        .find_section(SEC_FUNC_INDEX)
        .ok_or_else(|| err("missing required FUNC_INDEX section"))?;
    let func_body_sec = header
        .find_section(SEC_FUNC_BODIES)
        .ok_or_else(|| err("missing required FUNC_BODIES section"))?;

    let strtab = decode_strtab(section_slice(&words, strtab_sec))?;
    let mut meta = Module::new();
    decode_module_meta(section_slice(&words, meta_sec), &strtab, &mut meta)?;
    if let Some(abi_sec) = header.find_section(SEC_ABI_INFO) {
        decode_abi_info(section_slice(&words, abi_sec), &strtab, &mut meta)?;
    }
    if let Some(data_sec) = header.find_section(SEC_DATA) {
        decode_data(section_slice(&words, data_sec), &mut meta)?;
    }
    if let Some(data_meta_sec) = header.find_section(SEC_DATA_META) {
        decode_data_meta(section_slice(&words, data_meta_sec), &strtab, &mut meta)?;
    }

    let idx_words = section_slice(&words, func_idx_sec);
    if idx_words.is_empty() {
        return Err(err("empty FUNC_INDEX section"));
    }
    let func_count = idx_words[0] as usize;
    if 1 + func_count * 2 > idx_words.len() {
        return Err(err("truncated FUNC_INDEX section"));
    }
    let body_base = func_body_sec.word_offset as usize;
    let body_len = func_body_sec.word_len as usize;
    let mut func_slices = Vec::with_capacity(func_count);
    for i in 0..func_count {
        let off = idx_words[1 + i * 2] as usize;
        let len = idx_words[1 + i * 2 + 1] as usize;
        let end = off
            .checked_add(len)
            .ok_or_else(|| err("function body offset overflow"))?;
        if end > body_len {
            return Err(err(format!(
                "function {i} body slice {off}..{end} out of bounds (len {body_len})"
            )));
        }
        func_slices.push((body_base + off, len));
    }

    let data_len = meta.data.first().map_or(0, |seg| seg.bytes.len() as u64);
    let mut bss_len = 0u64;
    let mut local_data_renames = HashMap::new();
    for sym in &meta.data_symbols {
        if sym.is_bss && !sym.is_tls {
            bss_len = bss_len.max(sym.offset.saturating_add(sym.size));
        }
        if rename_locals && sym.is_local {
            let renamed = format!("__njvm_m{mod_idx}_{}", sym.name);
            local_data_renames.insert(sym.name.clone(), renamed.clone());
            if let Some(bn) = &sym.bind_name {
                if bn != &sym.name {
                    local_data_renames
                        .entry(bn.clone())
                        .or_insert_with(|| format!("__njvm_m{mod_idx}_{bn}"));
                }
            }
        }
    }

    Ok(ParsedInput {
        words,
        meta,
        func_slices,
        data_len,
        bss_len,
        local_data_renames,
    })
}

/// Read the header of one self-delimiting record at `pos` inside `words`.
/// Returns `(opcode, payload_start, payload_len, next_pos)`.
#[inline]
fn read_record_span(words: &[u32], pos: usize) -> Result<(u16, usize, usize, usize), Error> {
    if pos >= words.len() {
        return Err(err("unexpected end of function word stream"));
    }
    let header = words[pos];
    let opcode = (header & 0xFFFF) as u16;
    let short_count = header >> 16;
    let (payload_start, payload_len) = if short_count == LONG_RECORD_MARKER {
        if pos + 1 >= words.len() {
            return Err(err("truncated long record header"));
        }
        let total = words[pos + 1] as usize;
        if total < 2 {
            return Err(err("invalid long record word_count < 2"));
        }
        (pos + 2, total - 2)
    } else {
        let total = short_count as usize;
        if total < 1 {
            return Err(err("invalid record word_count == 0"));
        }
        (pos + 1, total - 1)
    };
    let next_pos = payload_start
        .checked_add(payload_len)
        .ok_or_else(|| err("record length overflow"))?;
    if next_pos > words.len() {
        return Err(err("record extends past function body"));
    }
    Ok((opcode, payload_start, payload_len, next_pos))
}

/// Locate the start of the expr stream inside a raw function word slice.
/// Returns `(expr_count_pos, expr_count, exprs_start)`.
fn locate_func_streams(fn_words: &[u32]) -> Result<(usize, usize, usize), Error> {
    let mut pos = 0usize;
    for _ in 0..3 {
        if pos >= fn_words.len() {
            return Err(err("truncated function signature header"));
        }
        let cnt = fn_words[pos] as usize;
        pos = pos
            .checked_add(1 + cnt)
            .ok_or_else(|| err("function header overflow"))?;
    }
    if pos >= fn_words.len() {
        return Err(err("missing expr_bound in function body"));
    }
    let expr_count = fn_words[pos] as usize;
    Ok((pos, expr_count, pos + 1))
}

/// References discovered in a single linear scan of a function's raw word slice.
struct FuncRefs {
    local_funcs: Vec<u32>,
    extern_funcs: Vec<u32>,
    extern_globals: Vec<u32>,
}

fn scan_function_refs(fn_words: &[u32]) -> Result<FuncRefs, Error> {
    let mut refs = FuncRefs {
        local_funcs: Vec::new(),
        extern_funcs: Vec::new(),
        extern_globals: Vec::new(),
    };
    let (_, expr_count, mut pos) = locate_func_streams(fn_words)?;

    for _ in 0..expr_count {
        let (opcode, p_start, p_len, next) = read_record_span(fn_words, pos)?;
        if p_len >= 1 {
            match opcode {
                EXPR_CALL | EXPR_FUNC_ADDR => refs.local_funcs.push(fn_words[p_start]),
                EXPR_CALL_C => refs.extern_funcs.push(fn_words[p_start]),
                EXPR_EXTERN_GLOBAL_ADDR => refs.extern_globals.push(fn_words[p_start]),
                _ => {}
            }
        }
        pos = next;
    }

    while pos < fn_words.len() {
        let (opcode, p_start, p_len, next) = read_record_span(fn_words, pos)?;
        if p_len >= 1 {
            match opcode {
                OP_CALL | OP_RETURN_CALL => refs.local_funcs.push(fn_words[p_start]),
                OP_CALL_C | OP_RETURN_CALL_C => refs.extern_funcs.push(fn_words[p_start]),
                _ => {}
            }
        }
        pos = next;
    }

    Ok(refs)
}

#[derive(Clone, Copy, Debug)]
enum ExternFuncRemap {
    KeepExtern(u32),
    /// Resolved to an internal function in the merged module.
    /// `default_sig` is the merged `call_c_sigs` index of the `ExternFunc.sig`.
    Internalized {
        new_func_idx: u32,
        default_sig: u32,
    },
}

#[derive(Clone, Copy, Debug)]
enum ExternGlobalRemap {
    KeepGlobal(u32),
    /// Resolved to a defined function's address (rewrites EXPR_EXTERN_GLOBAL_ADDR -> EXPR_FUNC_ADDR).
    InternalizedFunc(u32),
}

struct FuncRemapCtx<'a> {
    func_map: &'a [u32],
    type_map: &'a [u32],
    table_offset: u32,
    global_offset: u32,
    tag_offset: u32,
    data_seg_offset: u32,
    sig_map: &'a [u32],
    ext_func_map: &'a [ExternFuncRemap],
    ext_global_map: &'a [ExternGlobalRemap],
}

/// Remap all index references in a raw function word slice without decoding to AST.
/// Falls back to AST decode/encode only in the rare case an `Expr::CallC` is internalized.
fn remap_function_words(
    fn_words: &[u32],
    ctx: &FuncRemapCtx<'_>,
) -> Result<(Vec<u32>, usize), Error> {
    let (expr_count_pos, expr_count, exprs_start) = locate_func_streams(fn_words)?;

    // Quick check: does any EXPR_CALL_C get internalized?
    let mut pos = exprs_start;
    let mut has_internalized_expr_call_c = false;
    for _ in 0..expr_count {
        let (opcode, p_start, p_len, next) = read_record_span(fn_words, pos)?;
        if opcode == EXPR_CALL_C && p_len >= 1 {
            let old_ef = fn_words[p_start] as usize;
            if matches!(
                ctx.ext_func_map.get(old_ef),
                Some(ExternFuncRemap::Internalized { .. })
            ) {
                has_internalized_expr_call_c = true;
                break;
            }
        }
        pos = next;
    }
    if has_internalized_expr_call_c {
        let mut func = decode_function_words(fn_words)?;
        let internalized = remap_function_ast(&mut func, ctx);
        return Ok((encode_function(&func), internalized));
    }

    // Fast path: copy header + expr stream, patch indices in place, and append any
    // synthetic EXPR_FUNC_ADDR records needed for internalized OP_CALL_C.
    let mut ops_start = exprs_start;
    for _ in 0..expr_count {
        let (_, _, _, next) = read_record_span(fn_words, ops_start)?;
        ops_start = next;
    }

    let mut out = Vec::with_capacity(fn_words.len() + 16);
    // Copy params/results/locals + expr_count + raw expr stream
    out.extend_from_slice(&fn_words[..ops_start]);

    // Patch expr stream indices in-place inside `out`
    let mut epos = exprs_start;
    for _ in 0..expr_count {
        let (opcode, p_start, p_len, next) = read_record_span(&out, epos)?;
        match opcode {
            EXPR_CALL | EXPR_FUNC_ADDR if p_len >= 1 => {
                let old = out[p_start] as usize;
                out[p_start] = ctx.func_map[old];
            }
            EXPR_CALL_INDIRECT if p_len >= 2 => {
                let old_ty = out[p_start] as usize;
                out[p_start] = ctx.type_map[old_ty];
                out[p_start + 1] = out[p_start + 1].wrapping_add(ctx.table_offset);
            }
            EXPR_GLOBAL_GET if p_len >= 1 => {
                out[p_start] = out[p_start].wrapping_add(ctx.global_offset);
            }
            EXPR_EXTERN_GLOBAL_ADDR if p_len >= 1 => {
                let old = out[p_start] as usize;
                match ctx.ext_global_map[old] {
                    ExternGlobalRemap::KeepGlobal(new_gi) => {
                        out[p_start] = new_gi;
                    }
                    ExternGlobalRemap::InternalizedFunc(new_fid) => {
                        // Both EXPR_EXTERN_GLOBAL_ADDR and EXPR_FUNC_ADDR have 1-word u32 payload.
                        let hdr = out[epos];
                        out[epos] = (hdr & 0xFFFF_0000) | (EXPR_FUNC_ADDR as u32);
                        out[p_start] = new_fid;
                    }
                }
            }
            EXPR_CALL_C if p_len >= 2 => {
                let old_ef = out[p_start] as usize;
                match ctx.ext_func_map[old_ef] {
                    ExternFuncRemap::KeepExtern(new_ef) => {
                        out[p_start] = new_ef;
                    }
                    ExternFuncRemap::Internalized { .. } => unreachable!(),
                }
                let sig_ov = out[p_start + 1];
                if sig_ov != NONE_U32 {
                    out[p_start + 1] = ctx.sig_map[sig_ov as usize];
                }
            }
            EXPR_CALL_C_INDIRECT if p_len >= 1 => {
                let old_sig = out[p_start] as usize;
                out[p_start] = ctx.sig_map[old_sig];
            }
            _ => {}
        }
        epos = next;
    }

    // Scan ops stream, appending synthetic EXPR_FUNC_ADDR records right after the expr stream
    // and writing patched op words into `ops_out`.
    let mut next_expr_id = expr_count as u32;
    let mut ops_out = Vec::with_capacity(fn_words.len() - ops_start);
    let mut opos = ops_start;
    let mut internalized_count = 0usize;

    while opos < fn_words.len() {
        let (opcode, p_start, p_len, next) = read_record_span(fn_words, opos)?;
        let rec_start_in_ops = ops_out.len();
        let header_words = p_start - opos;
        ops_out.extend_from_slice(&fn_words[opos..next]);
        let op_p = rec_start_in_ops + header_words;

        match opcode {
            OP_CALL | OP_RETURN_CALL if p_len >= 1 => {
                let old = ops_out[op_p] as usize;
                ops_out[op_p] = ctx.func_map[old];
            }
            OP_CALL_INDIRECT if p_len >= 2 => {
                let old_ty = ops_out[op_p] as usize;
                ops_out[op_p] = ctx.type_map[old_ty];
                ops_out[op_p + 1] = ops_out[op_p + 1].wrapping_add(ctx.table_offset);
            }
            OP_GLOBAL_SET if p_len >= 1 => {
                ops_out[op_p] = ops_out[op_p].wrapping_add(ctx.global_offset);
            }
            OP_THROW if p_len >= 1 => {
                ops_out[op_p] = ops_out[op_p].wrapping_add(ctx.tag_offset);
            }
            OP_TRY_TABLE if p_len >= 2 => {
                let cc = ops_out[op_p + 1] as usize;
                let mut cpos = op_p + 2;
                for _ in 0..cc {
                    if cpos + 2 > rec_start_in_ops + (next - opos) {
                        break;
                    }
                    if ops_out[cpos] != NONE_U32 {
                        ops_out[cpos] = ops_out[cpos].wrapping_add(ctx.tag_offset);
                    }
                    let bc = ops_out[cpos + 1] as usize;
                    cpos += 2 + bc + 1;
                }
            }
            OP_MEMORY_INIT | OP_DATA_DROP if p_len >= 1 => {
                ops_out[op_p] = ops_out[op_p].wrapping_add(ctx.data_seg_offset);
            }
            OP_CALL_C_INDIRECT | OP_RETURN_CALL_C_INDIRECT if p_len >= 1 => {
                let old_sig = ops_out[op_p] as usize;
                ops_out[op_p] = ctx.sig_map[old_sig];
            }
            OP_RETURN_CALL_C if p_len >= 2 => match ctx.ext_func_map[ops_out[op_p] as usize] {
                ExternFuncRemap::KeepExtern(new_ef) => ops_out[op_p] = new_ef,
                ExternFuncRemap::Internalized {
                    new_func_idx,
                    default_sig,
                } => {
                    let callee_expr_id = next_expr_id;
                    next_expr_id += 1;
                    push_record(&mut out, EXPR_FUNC_ADDR, &[new_func_idx]);
                    let args_with_count = &fn_words[p_start + 1..next];
                    let mut payload = vec![default_sig, callee_expr_id];
                    payload.extend_from_slice(args_with_count);
                    ops_out.truncate(rec_start_in_ops);
                    push_record(&mut ops_out, OP_RETURN_CALL_C_INDIRECT, &payload);
                    internalized_count += 1;
                }
            },
            OP_CALL_C if p_len >= 2 => {
                let old_ef = ops_out[op_p] as usize;
                let sig_ov = ops_out[op_p + 1];
                match ctx.ext_func_map[old_ef] {
                    ExternFuncRemap::KeepExtern(new_ef) => {
                        ops_out[op_p] = new_ef;
                        if sig_ov != NONE_U32 {
                            ops_out[op_p + 1] = ctx.sig_map[sig_ov as usize];
                        }
                    }
                    ExternFuncRemap::Internalized {
                        new_func_idx,
                        default_sig,
                    } => {
                        // Rewrite OP_CALL_C -> OP_CALL_C_INDIRECT with synthetic EXPR_FUNC_ADDR.
                        // Payload layout is identical length:
                        //   OP_CALL_C:          [func_idx, sig_override, sret, ret_local, argc, args...]
                        //   OP_CALL_C_INDIRECT: [sig_idx,  callee_expr,  sret, ret_local, argc, args...]
                        let resolved_sig = if sig_ov != NONE_U32 {
                            ctx.sig_map[sig_ov as usize]
                        } else {
                            default_sig
                        };
                        let callee_expr_id = next_expr_id;
                        next_expr_id += 1;
                        push_record(&mut out, EXPR_FUNC_ADDR, &[new_func_idx]);

                        // Patch opcode in header word (low 16 bits)
                        let hdr = ops_out[rec_start_in_ops];
                        ops_out[rec_start_in_ops] =
                            (hdr & 0xFFFF_0000) | (OP_CALL_C_INDIRECT as u32);
                        ops_out[op_p] = resolved_sig;
                        ops_out[op_p + 1] = callee_expr_id;
                        internalized_count += 1;
                    }
                }
            }
            _ => {}
        }
        opos = next;
    }

    out[expr_count_pos] = next_expr_id;
    out.extend_from_slice(&ops_out);
    Ok((out, internalized_count))
}

fn remap_expr_ast(e: &mut Expr, ctx: &FuncRemapCtx<'_>, internalized: &mut usize) {
    match e {
        Expr::Call { func_idx, args } => {
            *func_idx = ctx.func_map[*func_idx as usize];
            for a in args {
                remap_expr_ast(a, ctx, internalized);
            }
        }
        Expr::FuncAddr(idx) => {
            *idx = ctx.func_map[*idx as usize];
        }
        Expr::CallIndirect {
            type_idx,
            table_idx,
            callee,
            args,
        } => {
            *type_idx = ctx.type_map[*type_idx as usize];
            *table_idx = table_idx.wrapping_add(ctx.table_offset);
            remap_expr_ast(callee, ctx, internalized);
            for a in args {
                remap_expr_ast(a, ctx, internalized);
            }
        }
        Expr::GlobalGet(idx) => {
            *idx = idx.wrapping_add(ctx.global_offset);
        }
        Expr::ExternGlobalAddr(idx) => match ctx.ext_global_map[*idx as usize] {
            ExternGlobalRemap::KeepGlobal(new_gi) => *idx = new_gi,
            ExternGlobalRemap::InternalizedFunc(new_fid) => *e = Expr::FuncAddr(new_fid),
        },
        Expr::CallCIndirect {
            sig_idx,
            callee,
            args,
        } => {
            *sig_idx = ctx.sig_map[*sig_idx as usize];
            remap_expr_ast(callee, ctx, internalized);
            for a in args {
                remap_expr_ast(a, ctx, internalized);
            }
        }
        Expr::CallC {
            func_idx,
            sig_override,
            args,
        } => {
            for a in args.iter_mut() {
                remap_expr_ast(a, ctx, internalized);
            }
            match ctx.ext_func_map[*func_idx as usize] {
                ExternFuncRemap::KeepExtern(new_ef) => {
                    *func_idx = new_ef;
                    if let Some(ov) = sig_override {
                        *ov = ctx.sig_map[*ov as usize];
                    }
                }
                ExternFuncRemap::Internalized {
                    new_func_idx,
                    default_sig,
                } => {
                    let resolved_sig = sig_override
                        .map(|ov| ctx.sig_map[ov as usize])
                        .unwrap_or(default_sig);
                    let moved_args = std::mem::take(args);
                    *e = Expr::CallCIndirect {
                        sig_idx: resolved_sig,
                        callee: Box::new(Expr::FuncAddr(new_func_idx)),
                        args: moved_args,
                    };
                    *internalized += 1;
                }
            }
        }
        _ => {
            e.visit_operands_mut(&mut |child| remap_expr_ast(child, ctx, internalized));
        }
    }
}

fn remap_ops_ast(ops: &mut [Op], ctx: &FuncRemapCtx<'_>, internalized: &mut usize) {
    for op in ops {
        match op {
            Op::Call { func_idx, args } | Op::ReturnCall { func_idx, args } => {
                *func_idx = ctx.func_map[*func_idx as usize];
                for a in args {
                    remap_expr_ast(a, ctx, internalized);
                }
            }
            Op::CallIndirect {
                type_idx,
                table_idx,
                callee,
                args,
            } => {
                *type_idx = ctx.type_map[*type_idx as usize];
                *table_idx = table_idx.wrapping_add(ctx.table_offset);
                remap_expr_ast(callee, ctx, internalized);
                for a in args {
                    remap_expr_ast(a, ctx, internalized);
                }
            }
            Op::ReturnCallC { func_idx, args } => {
                for a in args.iter_mut() {
                    remap_expr_ast(a, ctx, internalized);
                }
                match ctx.ext_func_map[*func_idx as usize] {
                    ExternFuncRemap::KeepExtern(new_ef) => *func_idx = new_ef,
                    ExternFuncRemap::Internalized {
                        new_func_idx,
                        default_sig,
                    } => {
                        *op = Op::ReturnCallCIndirect {
                            sig_idx: default_sig,
                            callee: Expr::FuncAddr(new_func_idx),
                            args: std::mem::take(args),
                        };
                        *internalized += 1;
                    }
                }
            }
            Op::ReturnCallCIndirect {
                sig_idx,
                callee,
                args,
            } => {
                *sig_idx = ctx.sig_map[*sig_idx as usize];
                remap_expr_ast(callee, ctx, internalized);
                for a in args {
                    remap_expr_ast(a, ctx, internalized);
                }
            }
            Op::OverflowArith { lhs, rhs, .. } => {
                remap_expr_ast(lhs, ctx, internalized);
                remap_expr_ast(rhs, ctx, internalized);
            }
            Op::CallC {
                func_idx,
                sig_override,
                args,
                sret_dst,
                ret_local,
            } => {
                for a in args.iter_mut() {
                    remap_expr_ast(a, ctx, internalized);
                }
                if let Some(dst) = sret_dst.as_mut() {
                    remap_expr_ast(dst, ctx, internalized);
                }
                match ctx.ext_func_map[*func_idx as usize] {
                    ExternFuncRemap::KeepExtern(new_ef) => {
                        *func_idx = new_ef;
                        if let Some(ov) = sig_override {
                            *ov = ctx.sig_map[*ov as usize];
                        }
                    }
                    ExternFuncRemap::Internalized {
                        new_func_idx,
                        default_sig,
                    } => {
                        let resolved_sig = sig_override
                            .map(|ov| ctx.sig_map[ov as usize])
                            .unwrap_or(default_sig);
                        let moved_args = std::mem::take(args);
                        let moved_sret = sret_dst.take();
                        let moved_ret = *ret_local;
                        *op = Op::CallCIndirect {
                            sig_idx: resolved_sig,
                            callee: Expr::FuncAddr(new_func_idx),
                            args: moved_args,
                            sret_dst: moved_sret,
                            ret_local: moved_ret,
                        };
                        *internalized += 1;
                    }
                }
            }
            Op::CallCIndirect {
                sig_idx,
                callee,
                args,
                sret_dst,
                ..
            } => {
                *sig_idx = ctx.sig_map[*sig_idx as usize];
                remap_expr_ast(callee, ctx, internalized);
                for a in args {
                    remap_expr_ast(a, ctx, internalized);
                }
                if let Some(dst) = sret_dst.as_mut() {
                    remap_expr_ast(dst, ctx, internalized);
                }
            }
            Op::GlobalSet { idx, val } => {
                *idx = idx.wrapping_add(ctx.global_offset);
                remap_expr_ast(val, ctx, internalized);
            }
            Op::Throw { tag_idx, args } => {
                *tag_idx = tag_idx.wrapping_add(ctx.tag_offset);
                for a in args {
                    remap_expr_ast(a, ctx, internalized);
                }
            }
            Op::TryTable { body, catches } => {
                remap_ops_ast(body, ctx, internalized);
                for c in catches {
                    if let Some(t) = c.tag.as_mut() {
                        *t = t.wrapping_add(ctx.tag_offset);
                    }
                    remap_ops_ast(&mut c.body, ctx, internalized);
                }
            }
            Op::MemoryInit {
                data_idx,
                dest,
                src,
                len,
            } => {
                *data_idx = data_idx.wrapping_add(ctx.data_seg_offset);
                remap_expr_ast(dest, ctx, internalized);
                remap_expr_ast(src, ctx, internalized);
                remap_expr_ast(len, ctx, internalized);
            }
            Op::DataDrop { data_idx } => {
                *data_idx = data_idx.wrapping_add(ctx.data_seg_offset);
            }
            Op::Block { body } | Op::Loop { body } => remap_ops_ast(body, ctx, internalized),
            Op::If {
                cond,
                then_body,
                else_body,
            } => {
                remap_expr_ast(cond, ctx, internalized);
                remap_ops_ast(then_body, ctx, internalized);
                remap_ops_ast(else_body, ctx, internalized);
            }
            Op::Switch {
                scrutinee,
                cases,
                default,
            } => {
                remap_expr_ast(scrutinee, ctx, internalized);
                for (_, body) in cases {
                    remap_ops_ast(body, ctx, internalized);
                }
                remap_ops_ast(default, ctx, internalized);
            }
            Op::TypeSwitch { scrutinee, cases } => {
                remap_expr_ast(scrutinee, ctx, internalized);
                for (_, body) in cases {
                    remap_ops_ast(body, ctx, internalized);
                }
            }
            Op::Await { channel, fallback } => {
                remap_expr_ast(channel, ctx, internalized);
                remap_ops_ast(fallback, ctx, internalized);
            }
            _ => {
                njvm_ir::computed_goto::for_each_expr_mut(op, &mut |x| {
                    remap_expr_ast(x, ctx, internalized);
                });
            }
        }
    }
}

fn remap_function_ast(func: &mut Function, ctx: &FuncRemapCtx<'_>) -> usize {
    let mut internalized = 0usize;
    remap_ops_ast(&mut func.body, ctx, &mut internalized);
    internalized
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

#[inline]
fn align_up_usize(v: usize, align: usize) -> usize {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

fn remap_abi_type(ty: AbiType, struct_map: &[u32]) -> AbiType {
    match ty {
        AbiType::Struct(AbiStructId(id)) => AbiType::Struct(AbiStructId(struct_map[id as usize])),
        other => other,
    }
}

/// Merge multiple `.nir` v1 byte buffers into a single `.nir` v1 binary.
pub fn merge_nir_bytes(inputs: &[&[u8]], options: &MergeOptions) -> Result<MergeOutput, Error> {
    if inputs.is_empty() {
        return Err(err("merge_nir_bytes requires at least one input module"));
    }

    let input_bytes: usize = inputs.iter().map(|b| b.len()).sum();
    let rename_locals = inputs.len() > 1;
    let mut parsed = Vec::with_capacity(inputs.len());
    for (idx, bytes) in inputs.iter().enumerate() {
        parsed.push(parse_input(bytes, idx, rename_locals)?);
    }

    let target_layout = options
        .target_layout
        .unwrap_or(parsed[0].meta.target_layout);
    for (i, p) in parsed.iter().enumerate() {
        if p.meta.target_layout.ptr_bytes != target_layout.ptr_bytes
            || p.meta.target_layout.endian != target_layout.endian
        {
            return Err(err(format!(
                "incompatible target_layout in input module {i}: {:?} vs {:?}",
                p.meta.target_layout, target_layout
            )));
        }
    }

    let total_input_funcs: usize = parsed.iter().map(|p| p.func_slices.len()).sum();

    // ---- 1. Cross-module symbol resolution (functions + data) ----
    // Function export resolution: strong beats weak; first wins ties.
    let mut func_winners: HashMap<String, (usize, u32, bool)> = HashMap::new();
    let mut mod_weak_sets: Vec<HashSet<&str>> = Vec::with_capacity(parsed.len());
    for (m, p) in parsed.iter().enumerate() {
        let weak_set: HashSet<&str> = p.meta.weak_exports.iter().map(String::as_str).collect();
        for exp in &p.meta.exports {
            if exp.kind != ExportKind::Function {
                continue;
            }
            let is_weak = weak_set.contains(exp.name.as_str());
            match func_winners.get(&exp.name) {
                None => {
                    func_winners.insert(exp.name.clone(), (m, exp.index, is_weak));
                }
                Some(&(_, _, prev_weak)) if prev_weak && !is_weak => {
                    func_winners.insert(exp.name.clone(), (m, exp.index, false));
                }
                _ => {}
            }
        }
        mod_weak_sets.push(weak_set);
    }

    // Identify losing weak function definitions so any local references to them redirect to winner.
    let mut func_redirect: Vec<Vec<Option<(usize, u32)>>> = parsed
        .iter()
        .map(|p| vec![None; p.func_slices.len()])
        .collect();
    for (m, p) in parsed.iter().enumerate() {
        for exp in &p.meta.exports {
            if exp.kind != ExportKind::Function {
                continue;
            }
            if let Some(&(wm, wf, _)) = func_winners.get(&exp.name) {
                if (wm, wf) != (m, exp.index) {
                    func_redirect[m][exp.index as usize] = Some((wm, wf));
                }
            }
        }
    }

    // Non-local data symbol resolution: strong beats weak; first wins ties.
    let mut data_winners: HashMap<String, (usize, usize, bool)> = HashMap::new();
    for (m, p) in parsed.iter().enumerate() {
        for (si, sym) in p.meta.data_symbols.iter().enumerate() {
            if sym.is_local {
                continue;
            }
            match data_winners.get(&sym.name) {
                None => {
                    data_winners.insert(sym.name.clone(), (m, si, sym.weak));
                }
                Some(&(_, _, prev_weak)) if prev_weak && !sym.weak => {
                    data_winners.insert(sym.name.clone(), (m, si, false));
                }
                _ => {}
            }
        }
    }

    // ---- 2. Reachability GC ----
    let mut live_funcs: Vec<Vec<bool>> = parsed
        .iter()
        .map(|p| vec![false; p.func_slices.len()])
        .collect();
    let mut live_order: Vec<(usize, u32)> = Vec::new();
    let mut live_data_filter: Option<HashSet<(usize, usize)>> = None;

    if let Some(roots) = &options.gc_roots {
        let mut queue: VecDeque<(usize, u32)> = VecDeque::new();
        let mut live_data_syms: HashSet<(usize, usize)> = HashSet::new();
        let mut data_queue: VecDeque<(usize, usize)> = VecDeque::new();

        let enqueue_fn = |m: usize,
                          f: u32,
                          func_redirect: &[Vec<Option<(usize, u32)>>],
                          live_funcs: &mut [Vec<bool>],
                          live_order: &mut Vec<(usize, u32)>,
                          queue: &mut VecDeque<(usize, u32)>| {
            let (tm, tf) = func_redirect[m][f as usize].unwrap_or((m, f));
            if !live_funcs[tm][tf as usize] {
                live_funcs[tm][tf as usize] = true;
                live_order.push((tm, tf));
                queue.push_back((tm, tf));
            }
        };

        // Seed from explicit root names
        for root in roots {
            if let Some(&(wm, wf, _)) = func_winners.get(root) {
                enqueue_fn(
                    wm,
                    wf,
                    &func_redirect,
                    &mut live_funcs,
                    &mut live_order,
                    &mut queue,
                );
            }
            if let Some(&(dm, dsi, _)) = data_winners.get(root) {
                if live_data_syms.insert((dm, dsi)) {
                    data_queue.push_back((dm, dsi));
                }
            }
        }
        // Seed from module.start if present
        for (m, p) in parsed.iter().enumerate() {
            if let Some(s) = p.meta.start {
                enqueue_fn(
                    m,
                    s,
                    &func_redirect,
                    &mut live_funcs,
                    &mut live_order,
                    &mut queue,
                );
            }
        }

        // Index strictly local data symbols per module by name and bind_name for O(1) lookup during BFS
        let mut local_data_lookup: Vec<HashMap<&str, usize>> = Vec::with_capacity(parsed.len());
        for p in &parsed {
            let mut map = HashMap::new();
            for (si, sym) in p.meta.data_symbols.iter().enumerate() {
                if !sym.is_local {
                    continue;
                }
                map.insert(sym.name.as_str(), si);
                if let Some(bn) = &sym.bind_name {
                    map.insert(bn.as_str(), si);
                }
            }
            local_data_lookup.push(map);
        }

        // Alternating BFS over functions and data symbols
        while !queue.is_empty() || !data_queue.is_empty() {
            while let Some((m, f)) = queue.pop_front() {
                let (start, len) = parsed[m].func_slices[f as usize];
                let refs = scan_function_refs(&parsed[m].words[start..start + len])?;
                for lf in refs.local_funcs {
                    enqueue_fn(
                        m,
                        lf,
                        &func_redirect,
                        &mut live_funcs,
                        &mut live_order,
                        &mut queue,
                    );
                }
                for ef in refs.extern_funcs {
                    if let Some(ef_decl) = parsed[m].meta.extern_funcs.get(ef as usize) {
                        if let Some(&(wm, wf, _)) = func_winners.get(&ef_decl.name) {
                            enqueue_fn(
                                wm,
                                wf,
                                &func_redirect,
                                &mut live_funcs,
                                &mut live_order,
                                &mut queue,
                            );
                        }
                    }
                }
                for eg in refs.extern_globals {
                    if let Some(eg_decl) = parsed[m].meta.extern_globals.get(eg as usize) {
                        if let Some(&(wm, wf, _)) = func_winners.get(&eg_decl.name) {
                            enqueue_fn(
                                wm,
                                wf,
                                &func_redirect,
                                &mut live_funcs,
                                &mut live_order,
                                &mut queue,
                            );
                            continue;
                        }
                        if let Some(&si) = local_data_lookup[m].get(eg_decl.name.as_str()) {
                            let sym = &parsed[m].meta.data_symbols[si];
                            if sym.is_local {
                                if live_data_syms.insert((m, si)) {
                                    data_queue.push_back((m, si));
                                }
                                continue;
                            }
                        }
                        if let Some(&(dm, dsi, _)) = data_winners.get(&eg_decl.name) {
                            if live_data_syms.insert((dm, dsi)) {
                                data_queue.push_back((dm, dsi));
                            }
                        }
                    }
                }
            }

            while let Some((dm, dsi)) = data_queue.pop_front() {
                let sym = &parsed[dm].meta.data_symbols[dsi];
                if sym.is_bss || sym.is_tls {
                    continue;
                }
                let lo = sym.offset;
                let hi = sym.offset.saturating_add(sym.size);
                for rel in &parsed[dm].meta.data_relocs {
                    if rel.offset < lo || rel.offset >= hi {
                        continue;
                    }
                    match &rel.target {
                        DataRelocTarget::LocalFunc(lf) => {
                            enqueue_fn(
                                dm,
                                *lf,
                                &func_redirect,
                                &mut live_funcs,
                                &mut live_order,
                                &mut queue,
                            );
                        }
                        DataRelocTarget::ExternSymbol(name) => {
                            if let Some(&(wm, wf, _)) = func_winners.get(name) {
                                enqueue_fn(
                                    wm,
                                    wf,
                                    &func_redirect,
                                    &mut live_funcs,
                                    &mut live_order,
                                    &mut queue,
                                );
                            } else if let Some(&si) = local_data_lookup[dm].get(name.as_str()) {
                                if parsed[dm].meta.data_symbols[si].is_local
                                    && live_data_syms.insert((dm, si))
                                {
                                    data_queue.push_back((dm, si));
                                }
                            } else if let Some(&(tdm, tdsi, _)) = data_winners.get(name) {
                                if live_data_syms.insert((tdm, tdsi)) {
                                    data_queue.push_back((tdm, tdsi));
                                }
                            }
                        }
                        DataRelocTarget::DataOffset(off) => {
                            for (osi, osym) in parsed[dm].meta.data_symbols.iter().enumerate() {
                                if !osym.is_bss
                                    && !osym.is_tls
                                    && *off >= osym.offset
                                    && *off < osym.offset.saturating_add(osym.size)
                                    && live_data_syms.insert((dm, osi))
                                {
                                    data_queue.push_back((dm, osi));
                                }
                            }
                        }
                        DataRelocTarget::BssOffset(_) => {}
                    }
                }
            }
        }
        live_data_filter = Some(live_data_syms);
    } else {
        // No GC: keep every non-losing function in module order
        for (m, p) in parsed.iter().enumerate() {
            for f in 0..p.func_slices.len() {
                if func_redirect[m][f].is_none() {
                    live_funcs[m][f] = true;
                    live_order.push((m, f as u32));
                }
            }
        }
    }

    // Assign dense new function indices 0..live_order.len()
    let mut new_func_id: Vec<Vec<u32>> = parsed
        .iter()
        .map(|p| vec![NONE_U32; p.func_slices.len()])
        .collect();
    for (new_idx, &(m, f)) in live_order.iter().enumerate() {
        new_func_id[m][f as usize] = new_idx as u32;
    }
    // Fill redirects for losing weak functions so local refs point to winner's new_idx
    for (m, p) in parsed.iter().enumerate() {
        for f in 0..p.func_slices.len() {
            if let Some((wm, wf)) = func_redirect[m][f] {
                new_func_id[m][f] = new_func_id[wm][wf as usize];
            }
        }
    }

    // ---- 3. Build merged metadata tables (types, ABI structs, call_c_sigs, externs, data) ----
    let mut merged = Module::with_target_layout(target_layout);

    // 3a. Deduplicate types
    let mut type_intern: HashMap<FunctionType, u32> = HashMap::new();
    let mut type_maps: Vec<Vec<u32>> = Vec::with_capacity(parsed.len());
    for p in &parsed {
        let mut tm = Vec::with_capacity(p.meta.types.len());
        for ty in &p.meta.types {
            let id = if let Some(&existing) = type_intern.get(ty) {
                existing
            } else {
                let id = merged.types.len() as u32;
                merged.types.push(ty.clone());
                type_intern.insert(ty.clone(), id);
                id
            };
            tm.push(id);
        }
        type_maps.push(tm);
    }

    // 3b. Deduplicate abi_structs and call_c_sigs
    let mut struct_intern: HashMap<AbiStructLayout, u32> = HashMap::new();
    let mut sig_intern: HashMap<CallCSig, u32> = HashMap::new();
    let mut sig_maps: Vec<Vec<u32>> = Vec::with_capacity(parsed.len());
    for p in &parsed {
        let mut st_map = Vec::with_capacity(p.meta.abi_structs.len());
        for st in &p.meta.abi_structs {
            let remapped = AbiStructLayout {
                size: st.size,
                align: st.align,
                fields: st
                    .fields
                    .iter()
                    .map(|f| njvm_ir::AbiField {
                        offset: f.offset,
                        ty: remap_abi_type(f.ty, &st_map),
                    })
                    .collect(),
            };
            let id = if let Some(&existing) = struct_intern.get(&remapped) {
                existing
            } else {
                let id = merged.abi_structs.len() as u32;
                merged.abi_structs.push(remapped.clone());
                struct_intern.insert(remapped, id);
                id
            };
            st_map.push(id);
        }

        let mut sm = Vec::with_capacity(p.meta.call_c_sigs.len());
        for sig in &p.meta.call_c_sigs {
            let remapped = CallCSig {
                params: sig
                    .params
                    .iter()
                    .map(|&t| remap_abi_type(t, &st_map))
                    .collect(),
                ret: remap_abi_type(sig.ret, &st_map),
                fixed_args: sig.fixed_args,
            };
            let id = if let Some(&existing) = sig_intern.get(&remapped) {
                existing
            } else {
                let id = merged.call_c_sigs.len() as u32;
                merged.call_c_sigs.push(remapped.clone());
                sig_intern.insert(remapped, id);
                id
            };
            sm.push(id);
        }
        sig_maps.push(sm);
    }

    // 3c. Extern functions: internalize those defined by any live winner, deduplicate the rest
    let mut ext_func_intern: HashMap<String, u32> = HashMap::new();
    let mut ext_func_maps: Vec<Vec<ExternFuncRemap>> = Vec::with_capacity(parsed.len());
    for (m, p) in parsed.iter().enumerate() {
        let mut efm = Vec::with_capacity(p.meta.extern_funcs.len());
        for ef in &p.meta.extern_funcs {
            let mapped_sig = sig_maps[m][ef.sig as usize];
            if let Some(&(wm, wf, _)) = func_winners.get(&ef.name) {
                let new_fid = new_func_id[wm][wf as usize];
                if new_fid != NONE_U32 {
                    efm.push(ExternFuncRemap::Internalized {
                        new_func_idx: new_fid,
                        default_sig: mapped_sig,
                    });
                    continue;
                }
            }
            let new_ef = if let Some(&existing) = ext_func_intern.get(&ef.name) {
                existing
            } else {
                let id = merged.extern_funcs.len() as u32;
                merged.extern_funcs.push(ExternFunc {
                    name: ef.name.clone(),
                    sig: mapped_sig,
                });
                ext_func_intern.insert(ef.name.clone(), id);
                id
            };
            efm.push(ExternFuncRemap::KeepExtern(new_ef));
        }
        ext_func_maps.push(efm);
    }

    // 3d. Extern globals (internalize extern function pointers, disambiguate local data, track TLS)
    let mut ext_global_intern: HashMap<String, u32> = HashMap::new();
    let mut merged_ext_tls: HashSet<u32> = HashSet::new();
    let mut ext_global_maps: Vec<Vec<ExternGlobalRemap>> = Vec::with_capacity(parsed.len());
    for p in &parsed {
        let tls_set: HashSet<u32> = p.meta.extern_tls_globals.iter().copied().collect();
        let mut egm = Vec::with_capacity(p.meta.extern_globals.len());
        for (gi, eg) in p.meta.extern_globals.iter().enumerate() {
            if !tls_set.contains(&(gi as u32)) && !p.local_data_renames.contains_key(&eg.name) {
                if let Some(&(wm, wf, _)) = func_winners.get(&eg.name) {
                    let new_fid = new_func_id[wm][wf as usize];
                    if new_fid != NONE_U32 {
                        egm.push(ExternGlobalRemap::InternalizedFunc(new_fid));
                        continue;
                    }
                }
            }
            let resolved_name = p
                .local_data_renames
                .get(&eg.name)
                .cloned()
                .unwrap_or_else(|| eg.name.clone());
            let new_gi = if let Some(&existing) = ext_global_intern.get(&resolved_name) {
                existing
            } else {
                let id = merged.extern_globals.len() as u32;
                merged.extern_globals.push(ExternGlobal {
                    name: resolved_name.clone(),
                    ty: eg.ty,
                    mutable: eg.mutable,
                    size: eg.size,
                    align: eg.align,
                });
                ext_global_intern.insert(resolved_name, id);
                id
            };
            if tls_set.contains(&(gi as u32)) {
                merged_ext_tls.insert(new_gi);
            }
            egm.push(ExternGlobalRemap::KeepGlobal(new_gi));
        }
        ext_global_maps.push(egm);
    }
    merged.extern_tls_globals = merged_ext_tls.into_iter().collect();
    merged.extern_tls_globals.sort_unstable();

    // 3e. Tables, globals, tags, imports, memories
    let mut table_offsets = Vec::with_capacity(parsed.len());
    let mut global_offsets = Vec::with_capacity(parsed.len());
    let mut tag_offsets = Vec::with_capacity(parsed.len());
    let mut data_seg_offsets = Vec::with_capacity(parsed.len());
    for (m, p) in parsed.iter().enumerate() {
        table_offsets.push(merged.tables.len() as u32);
        global_offsets.push(merged.globals.len() as u32);
        tag_offsets.push(merged.tags.len() as u32);
        data_seg_offsets.push(merged.data.len() as u32);

        merged.tables.extend(p.meta.tables.iter().copied());
        merged.globals.extend(p.meta.globals.iter().copied());
        merged.tags.extend(p.meta.tags.iter().cloned());
        for imp in &p.meta.imports {
            let kind = match &imp.kind {
                ImportKind::Function(ti) => ImportKind::Function(type_maps[m][*ti as usize]),
                other => other.clone(),
            };
            merged.imports.push(Import {
                module: imp.module.clone(),
                name: imp.name.clone(),
                kind,
            });
        }
        if merged.memories.is_empty() && !p.meta.memories.is_empty() {
            merged.memories.extend(p.meta.memories.iter().copied());
        }
        if merged.stack_pointer.is_none() {
            merged.stack_pointer = p.meta.stack_pointer.map(|g| g + global_offsets[m]);
        }
        if merged.tls_base.is_none() {
            merged.tls_base = p.meta.tls_base.map(|g| g + global_offsets[m]);
        }
        if merged.start.is_none() {
            if let Some(s) = p.meta.start {
                let nf = new_func_id[m][s as usize];
                if nf != NONE_U32 {
                    merged.start = Some(nf);
                }
            }
        }
    }

    // 3f. Concatenate data, BSS, TLS data, TLS BSS & rebase data_symbols + data_relocs
    let mut merged_data_bytes: Vec<u8> = Vec::new();
    let mut data_bases: Vec<u64> = Vec::with_capacity(parsed.len());
    let mut bss_bases: Vec<u64> = Vec::with_capacity(parsed.len());
    let mut tdata_bases: Vec<u64> = Vec::with_capacity(parsed.len());
    let mut tbss_bases: Vec<u64> = Vec::with_capacity(parsed.len());
    let mut bss_cursor = 0u64;
    let mut tbss_cursor = 0u64;
    let mut first_data_mode: Option<SegmentMode> = None;

    for p in &parsed {
        let dbase = align_up_usize(merged_data_bytes.len(), 16);
        if p.data_len > 0 {
            merged_data_bytes.resize(dbase, 0);
            if let Some(seg0) = p.meta.data.first() {
                if first_data_mode.is_none() {
                    first_data_mode = Some(seg0.mode);
                }
                merged_data_bytes.extend_from_slice(&seg0.bytes);
            }
        }
        data_bases.push(dbase as u64);

        let bbase = align_up_u64(bss_cursor, 16);
        bss_bases.push(bbase);
        bss_cursor = bbase + p.bss_len;

        let tdbase = align_up_usize(merged.tls_data.len(), 16);
        if !p.meta.tls_data.is_empty() {
            merged.tls_data.resize(tdbase, 0);
            merged.tls_data.extend_from_slice(&p.meta.tls_data);
        }
        tdata_bases.push(tdbase as u64);

        let tbbase = align_up_u64(tbss_cursor, 16);
        tbss_bases.push(tbbase);
        tbss_cursor = tbbase + p.meta.tls_bss_size;
    }
    merged.tls_bss_size = tbss_cursor;
    if !merged_data_bytes.is_empty() {
        merged.data.push(DataSegment {
            mode: first_data_mode.unwrap_or(SegmentMode::Passive),
            bytes: merged_data_bytes,
        });
    }
    // Append any extra passive/secondary data segments beyond index 0
    for p in &parsed {
        for seg in p.meta.data.iter().skip(1) {
            merged.data.push(seg.clone());
        }
    }

    // Rebase data_symbols (keeping live winning non-local + live local with disambiguated names)
    for (m, p) in parsed.iter().enumerate() {
        let mut live_data_ranges: Vec<(u64, u64)> = Vec::new();
        for (si, sym) in p.meta.data_symbols.iter().enumerate() {
            if let Some(ref live_set) = live_data_filter {
                if !live_set.contains(&(m, si)) {
                    continue;
                }
            }
            if !sym.is_local {
                if let Some(&(wm, wsi, _)) = data_winners.get(&sym.name) {
                    if (wm, wsi) != (m, si) {
                        continue;
                    }
                }
            }
            if !sym.is_bss && !sym.is_tls && sym.size > 0 {
                live_data_ranges.push((sym.offset, sym.offset.saturating_add(sym.size)));
            }
            let base = match (sym.is_tls, sym.is_bss) {
                (false, false) => data_bases[m],
                (false, true) => bss_bases[m],
                (true, false) => tdata_bases[m],
                (true, true) => tbss_bases[m],
            };
            let name = if sym.is_local {
                p.local_data_renames
                    .get(&sym.name)
                    .cloned()
                    .unwrap_or_else(|| sym.name.clone())
            } else {
                sym.name.clone()
            };
            let bind_name = sym.bind_name.as_ref().map(|bn| {
                if sym.is_local {
                    p.local_data_renames
                        .get(bn)
                        .cloned()
                        .unwrap_or_else(|| bn.clone())
                } else {
                    bn.clone()
                }
            });
            merged.data_symbols.push(DataSymbol {
                name,
                offset: sym.offset + base,
                size: sym.size,
                is_bss: sym.is_bss,
                is_tls: sym.is_tls,
                weak: sym.weak,
                is_local: sym.is_local,
                align: sym.align,
                bind_name,
            });
        }

        live_data_ranges.sort_unstable_by_key(|r| r.0);
        // Rebase data_relocs (skip relocations belonging to GC-stripped data objects)
        for rel in &p.meta.data_relocs {
            if live_data_filter.is_some() {
                let idx = live_data_ranges.partition_point(|r| r.0 <= rel.offset);
                let in_live = idx > 0 && rel.offset < live_data_ranges[idx - 1].1;
                if !in_live {
                    continue;
                }
            }
            let target = match &rel.target {
                DataRelocTarget::DataOffset(off) => {
                    DataRelocTarget::DataOffset(off + data_bases[m])
                }
                DataRelocTarget::BssOffset(off) => DataRelocTarget::BssOffset(off + bss_bases[m]),
                DataRelocTarget::LocalFunc(lf) => {
                    let nf = new_func_id[m][*lf as usize];
                    if nf == NONE_U32 {
                        continue;
                    }
                    DataRelocTarget::LocalFunc(nf)
                }
                DataRelocTarget::ExternSymbol(name) => {
                    if let Some(&(wm, wf, _)) = func_winners.get(name) {
                        let nf = new_func_id[wm][wf as usize];
                        if nf != NONE_U32 {
                            DataRelocTarget::LocalFunc(nf)
                        } else {
                            continue;
                        }
                    } else if let Some(renamed) = p.local_data_renames.get(name) {
                        DataRelocTarget::ExternSymbol(renamed.clone())
                    } else {
                        DataRelocTarget::ExternSymbol(name.clone())
                    }
                }
            };
            merged.data_relocs.push(DataReloc {
                offset: rel.offset + data_bases[m],
                target,
                addend: rel.addend,
            });
        }

        // Rebase data_label_fixups
        for fix in &p.meta.data_label_fixups {
            let nf = new_func_id[m][fix.function as usize];
            if nf == NONE_U32 {
                continue;
            }
            merged.data_label_fixups.push(DataLabelFixup {
                segment: fix.segment,
                offset: fix.offset + data_bases[m] as u32,
                function: nf,
                label: fix.label,
            });
        }
    }

    // 3g. Exports, weak_exports, func_c_abi_sigs, elements
    let mut exported_func_names: HashSet<String> = HashSet::new();
    for (m, p) in parsed.iter().enumerate() {
        for exp in &p.meta.exports {
            match exp.kind {
                ExportKind::Function => {
                    if let Some(&(wm, wf, is_weak)) = func_winners.get(&exp.name) {
                        if (wm, wf) == (m, exp.index) {
                            let nf = new_func_id[m][exp.index as usize];
                            if nf != NONE_U32 && exported_func_names.insert(exp.name.clone()) {
                                merged.exports.push(Export {
                                    name: exp.name.clone(),
                                    kind: ExportKind::Function,
                                    index: nf,
                                });
                                if is_weak {
                                    merged.weak_exports.push(exp.name.clone());
                                }
                            }
                        }
                    }
                }
                ExportKind::Table => merged.exports.push(Export {
                    name: exp.name.clone(),
                    kind: ExportKind::Table,
                    index: exp.index + table_offsets[m],
                }),
                ExportKind::Memory => merged.exports.push(exp.clone()),
                ExportKind::Global => merged.exports.push(Export {
                    name: exp.name.clone(),
                    kind: ExportKind::Global,
                    index: exp.index + global_offsets[m],
                }),
                ExportKind::Tag => merged.exports.push(Export {
                    name: exp.name.clone(),
                    kind: ExportKind::Tag,
                    index: exp.index + tag_offsets[m],
                }),
            }
        }

        for &(fi, si) in &p.meta.func_c_abi_sigs {
            if live_funcs[m][fi as usize] {
                let nf = new_func_id[m][fi as usize];
                merged.func_c_abi_sigs.push((nf, sig_maps[m][si as usize]));
            }
        }

        for elem in &p.meta.elements {
            let funcs: Vec<u32> = elem
                .funcs
                .iter()
                .filter_map(|&fi| {
                    let nf = new_func_id[m][fi as usize];
                    (nf != NONE_U32).then_some(nf)
                })
                .collect();
            if !funcs.is_empty() {
                merged.elements.push(ElementSegment {
                    mode: elem.mode,
                    funcs,
                });
            }
        }
    }

    // ---- 4. Zero-AST-decode remap of live FUNC_BODIES ----
    let mut sec_func_index = Vec::with_capacity(1 + live_order.len() * 2);
    sec_func_index.push(live_order.len() as u32);
    let mut sec_func_bodies = Vec::new();
    let mut total_internalized = 0usize;

    for &(m, f) in &live_order {
        let ctx = FuncRemapCtx {
            func_map: &new_func_id[m],
            type_map: &type_maps[m],
            table_offset: table_offsets[m],
            global_offset: global_offsets[m],
            tag_offset: tag_offsets[m],
            data_seg_offset: data_seg_offsets[m],
            sig_map: &sig_maps[m],
            ext_func_map: &ext_func_maps[m],
            ext_global_map: &ext_global_maps[m],
        };
        let (start, len) = parsed[m].func_slices[f as usize];
        let (remapped, intern_cnt) =
            remap_function_words(&parsed[m].words[start..start + len], &ctx)?;
        total_internalized += intern_cnt;
        let off = sec_func_bodies.len() as u32;
        let rlen = remapped.len() as u32;
        sec_func_index.push(off);
        sec_func_index.push(rlen);
        sec_func_bodies.extend_from_slice(&remapped);
    }

    // ---- 5. Assemble final .nir v1 binary ----
    let mut strtab = StringTable::new();
    let sec_module_meta = encode_module_meta(&merged, &mut strtab);
    let sec_abi_info = encode_abi_info(&merged, &mut strtab);
    let sec_data = encode_data(&merged);
    let sec_data_meta = encode_data_meta(&merged, &mut strtab);
    let sec_strtab = strtab.encode();

    let sections: [(u32, Vec<u32>); 7] = [
        (SEC_STRTAB, sec_strtab),
        (SEC_MODULE_META, sec_module_meta),
        (SEC_ABI_INFO, sec_abi_info),
        (SEC_DATA, sec_data),
        (SEC_DATA_META, sec_data_meta),
        (SEC_FUNC_INDEX, sec_func_index),
        (SEC_FUNC_BODIES, sec_func_bodies),
    ];

    let dir_words = sections.len() * SECTION_ENTRY_WORDS;
    let total_payload_words: usize = sections.iter().map(|(_, w)| w.len()).sum();
    let total_words = HEADER_WORDS + dir_words + total_payload_words;
    let mut out_words = Vec::with_capacity(total_words);
    out_words.push(NIR_MAGIC);
    out_words.push(FORMAT_VERSION);
    out_words.push(options.generator.unwrap_or(GEN_NJVM_IO));
    out_words.push(0);
    out_words.push(sections.len() as u32);

    let mut cursor = (HEADER_WORDS + dir_words) as u32;
    for (kind, data) in &sections {
        out_words.push(*kind);
        out_words.push(cursor);
        out_words.push(data.len() as u32);
        cursor += data.len() as u32;
    }
    for (_, data) in sections {
        out_words.extend_from_slice(&data);
    }

    let mut bytes = Vec::with_capacity(out_words.len() * 4);
    for w in out_words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }

    let live_count = live_order.len();
    let stats = MergeStats {
        input_modules: inputs.len(),
        input_functions: total_input_funcs,
        live_functions: live_count,
        stripped_functions: total_input_funcs.saturating_sub(live_count),
        internalized_calls: total_internalized,
        input_bytes,
        output_bytes: bytes.len(),
    };
    Ok(MergeOutput { bytes, stats })
}
