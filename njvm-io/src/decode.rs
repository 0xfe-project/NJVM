//! Decoder for NJVM Binary IR (`.nir`) v1 little-endian 32-bit word stream.

use njvm_ir::{
    AbiField, AbiStructId, AbiStructLayout, AbiType, CallCSig, Catch, ConstVal, DataLabelFixup,
    DataReloc, DataRelocTarget, DataSegment, DataSymbol, ElementSegment, Export, Expr, ExternFunc,
    ExternGlobal, Function, FunctionType, Global, GlobalType, GpuKernel, GpuSharedVar, Import,
    ImportKind, InitExpr, MemoryType, Module, Op, SegmentMode, TableType, Tag, TargetLayout, Type,
};

use crate::wire::*;
use crate::{DecodeError, Error};

/// Parsed header and section directory of a `.nir` binary.
///
/// Enables O(1) inspection and lazy / parallel per-function decoding via
/// [`decode_function`].
#[derive(Clone, Debug)]
pub struct ModuleHeader {
    pub version: u32,
    pub generator: u32,
    pub flags: u32,
    pub sections: Vec<SectionEntry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionEntry {
    pub kind: u32,
    pub word_offset: u32,
    pub word_len: u32,
}

impl ModuleHeader {
    pub fn find_section(&self, kind: u32) -> Option<SectionEntry> {
        self.sections.iter().copied().find(|s| s.kind == kind)
    }
}

struct WordReader<'a> {
    words: &'a [u32],
    pos: usize,
}

impl<'a> WordReader<'a> {
    fn new(words: &'a [u32]) -> Self {
        Self { words, pos: 0 }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.pos >= self.words.len()
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, Error> {
        if self.pos >= self.words.len() {
            return Err(err("unexpected end of word stream"));
        }
        let w = self.words[self.pos];
        self.pos += 1;
        Ok(w)
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, Error> {
        let lo = self.read_u32()? as u64;
        let hi = self.read_u32()? as u64;
        Ok(lo | (hi << 32))
    }

    #[inline]
    fn read_i64(&mut self) -> Result<i64, Error> {
        Ok(self.read_u64()? as i64)
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, Error> {
        match self.read_u32()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(err(format!("invalid bool word: {v}"))),
        }
    }

    #[inline]
    fn read_opt_u32(&mut self) -> Result<Option<u32>, Error> {
        let v = self.read_u32()?;
        Ok(if v == NONE_U32 { None } else { Some(v) })
    }

    fn read_slice(&mut self, n: usize) -> Result<&'a [u32], Error> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| err("word length overflow"))?;
        if end > self.words.len() {
            return Err(err("unexpected end of word stream"));
        }
        let s = &self.words[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_bytes_padded(&mut self) -> Result<Vec<u8>, Error> {
        let byte_len = self.read_u32()? as usize;
        let word_len = byte_len.div_ceil(4);
        let words = self.read_slice(word_len)?;
        let mut out = Vec::with_capacity(byte_len);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.truncate(byte_len);
        Ok(out)
    }

    fn read_record(&mut self) -> Result<(u16, &'a [u32]), Error> {
        let header = self.read_u32()?;
        let opcode = (header & 0xFFFF) as u16;
        let short_count = header >> 16;
        let payload_words = if short_count == LONG_RECORD_MARKER {
            let total = self.read_u32()? as usize;
            if total < 2 {
                return Err(err("invalid long record word_count < 2"));
            }
            total - 2
        } else {
            let total = short_count as usize;
            if total < 1 {
                return Err(err("invalid record word_count == 0"));
            }
            total - 1
        };
        let payload = self.read_slice(payload_words)?;
        Ok((opcode, payload))
    }
}

#[inline]
fn err(msg: impl Into<String>) -> Error {
    Error::Decode(DecodeError(msg.into()))
}

pub(crate) fn bytes_to_words(bytes: &[u8]) -> Result<Vec<u32>, Error> {
    if bytes.len() < HEADER_WORDS * 4 {
        return Err(err(format!(
            "file too short: {} bytes (need at least {})",
            bytes.len(),
            HEADER_WORDS * 4
        )));
    }
    if bytes.len() % 4 != 0 {
        return Err(err(format!(
            "unaligned .nir stream: {} bytes (must be a multiple of 4)",
            bytes.len()
        )));
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(words)
}

pub(crate) fn parse_header_words(words: &[u32]) -> Result<ModuleHeader, Error> {
    if words.len() < HEADER_WORDS {
        return Err(err("truncated .nir header"));
    }
    let magic = words[0];
    if magic != NIR_MAGIC {
        return Err(err(format!(
            "invalid .nir magic: 0x{magic:08x} (expected 0x{NIR_MAGIC:08x})"
        )));
    }
    let version = words[1];
    let major = (version >> 16) as u16;
    if major != NIR_VERSION_MAJOR {
        return Err(Error::UnsupportedVersion {
            found: version,
            expected: FORMAT_VERSION,
        });
    }
    let generator = words[2];
    let flags = words[3];
    let section_count = words[4] as usize;

    let dir_words = section_count
        .checked_mul(SECTION_ENTRY_WORDS)
        .ok_or_else(|| err("section_count overflow"))?;
    let dir_end = HEADER_WORDS
        .checked_add(dir_words)
        .ok_or_else(|| err("section directory overflow"))?;
    if dir_end > words.len() {
        return Err(err("truncated section directory"));
    }

    let mut sections = Vec::with_capacity(section_count);
    for i in 0..section_count {
        let base = HEADER_WORDS + i * SECTION_ENTRY_WORDS;
        let kind = words[base];
        let word_offset = words[base + 1];
        let word_len = words[base + 2];
        let end = (word_offset as usize)
            .checked_add(word_len as usize)
            .ok_or_else(|| err("section offset overflow"))?;
        if end > words.len() {
            return Err(err(format!(
                "section {kind} out of bounds: {word_offset}..{end} > {}",
                words.len()
            )));
        }
        sections.push(SectionEntry {
            kind,
            word_offset,
            word_len,
        });
    }

    Ok(ModuleHeader {
        version,
        generator,
        flags,
        sections,
    })
}

/// Parse only the 5-word header and section directory of a `.nir` binary.
pub fn decode_module_header(bytes: &[u8]) -> Result<ModuleHeader, Error> {
    let words = bytes_to_words(bytes)?;
    parse_header_words(&words)
}

pub(crate) fn section_slice<'a>(words: &'a [u32], entry: SectionEntry) -> &'a [u32] {
    let start = entry.word_offset as usize;
    let end = start + entry.word_len as usize;
    &words[start..end]
}

pub(crate) fn decode_strtab(words: &[u32]) -> Result<Vec<String>, Error> {
    let mut r = WordReader::new(words);
    let count = r.read_u32()? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let bytes = r.read_bytes_padded()?;
        let s =
            String::from_utf8(bytes).map_err(|e| err(format!("invalid utf8 in STRTAB: {e}")))?;
        out.push(s);
    }
    Ok(out)
}

fn get_str<'a>(strtab: &'a [String], id: u32) -> Result<&'a str, Error> {
    strtab.get(id as usize).map(String::as_str).ok_or_else(|| {
        err(format!(
            "string id {id} out of bounds (len {})",
            strtab.len()
        ))
    })
}

fn read_type(r: &mut WordReader<'_>) -> Result<Type, Error> {
    let w = r.read_u32()?;
    decode_type(w).ok_or_else(|| err(format!("invalid Type discriminant: {w}")))
}

fn read_mem_type(r: &mut WordReader<'_>) -> Result<njvm_ir::MemType, Error> {
    let w = r.read_u32()?;
    decode_mem_type(w).ok_or_else(|| err(format!("invalid MemType discriminant: {w}")))
}

fn read_const_val(r: &mut WordReader<'_>) -> Result<ConstVal, Error> {
    match r.read_u32()? {
        CONST_I32 => Ok(ConstVal::I32(r.read_u32()? as i32)),
        CONST_I64 => Ok(ConstVal::I64(r.read_i64()?)),
        CONST_F32 => Ok(ConstVal::F32(r.read_u32()?)),
        CONST_F64 => Ok(ConstVal::F64(r.read_u64()?)),
        CONST_V128 => {
            let mut b = [0u8; 16];
            for i in 0..4 {
                let le = r.read_u32()?.to_le_bytes();
                b[i * 4..(i + 1) * 4].copy_from_slice(&le);
            }
            Ok(ConstVal::V128(b))
        }
        tag => Err(err(format!("invalid ConstVal tag: {tag}"))),
    }
}

fn read_init_expr(r: &mut WordReader<'_>) -> Result<InitExpr, Error> {
    match r.read_u32()? {
        INIT_CONST => Ok(InitExpr::Const(read_const_val(r)?)),
        INIT_GLOBAL_GET => Ok(InitExpr::GlobalGet(r.read_u32()?)),
        tag => Err(err(format!("invalid InitExpr tag: {tag}"))),
    }
}

fn read_segment_mode(r: &mut WordReader<'_>) -> Result<SegmentMode, Error> {
    match r.read_u32()? {
        SEG_PASSIVE => Ok(SegmentMode::Passive),
        SEG_ACTIVE => {
            let index = r.read_u32()?;
            let offset = read_init_expr(r)?;
            Ok(SegmentMode::Active { index, offset })
        }
        tag => Err(err(format!("invalid SegmentMode tag: {tag}"))),
    }
}

fn read_table_type(r: &mut WordReader<'_>) -> Result<TableType, Error> {
    let min = r.read_u32()?;
    let max = r.read_opt_u32()?;
    Ok(TableType { min, max })
}

fn read_memory_type(r: &mut WordReader<'_>) -> Result<MemoryType, Error> {
    let min = r.read_u32()?;
    let max = r.read_opt_u32()?;
    let shared = r.read_bool()?;
    Ok(MemoryType { min, max, shared })
}

fn read_global_type(r: &mut WordReader<'_>) -> Result<GlobalType, Error> {
    let ty = read_type(r)?;
    let mutable = r.read_bool()?;
    Ok(GlobalType { ty, mutable })
}

fn read_tag(r: &mut WordReader<'_>) -> Result<Tag, Error> {
    let n = r.read_u32()? as usize;
    let mut params = Vec::with_capacity(n);
    for _ in 0..n {
        params.push(read_type(r)?);
    }
    Ok(Tag { params })
}

fn read_abi_type(r: &mut WordReader<'_>) -> Result<AbiType, Error> {
    match r.read_u32()? {
        0 => Ok(AbiType::Void),
        1 => Ok(AbiType::I8),
        2 => Ok(AbiType::U8),
        3 => Ok(AbiType::I16),
        4 => Ok(AbiType::U16),
        5 => Ok(AbiType::I32),
        6 => Ok(AbiType::U32),
        7 => Ok(AbiType::I64),
        8 => Ok(AbiType::U64),
        9 => Ok(AbiType::F32),
        10 => Ok(AbiType::F64),
        11 => Ok(AbiType::Ptr),
        12 => Ok(AbiType::V128),
        13 => Ok(AbiType::Struct(AbiStructId(r.read_u32()?))),
        tag => Err(err(format!("invalid AbiType tag: {tag}"))),
    }
}

pub(crate) fn decode_module_meta(
    words: &[u32],
    strtab: &[String],
    module: &mut Module,
) -> Result<(), Error> {
    let mut r = WordReader::new(words);
    let tk_word = r.read_u32()?;
    let target =
        decode_target_kind(tk_word).ok_or_else(|| err(format!("invalid TargetKind: {tk_word}")))?;
    let packed = r.read_u32()?;
    let ptr_bytes = (packed & 0xFF) as u8;
    let ptr_align = ((packed >> 8) & 0xFF) as u8;
    let long_bytes = ((packed >> 16) & 0xFF) as u8;
    let endian = decode_endian((packed >> 24) & 0xFF)
        .ok_or_else(|| err("invalid Endian in TargetLayout"))?;
    module.target_layout = TargetLayout {
        target,
        ptr_bytes,
        ptr_align,
        long_bytes,
        endian,
    };

    module.start = r.read_opt_u32()?;
    module.stack_pointer = r.read_opt_u32()?;
    module.tls_base = r.read_opt_u32()?;
    module.tls_bss_size = r.read_u64()?;

    let n = r.read_u32()? as usize;
    module.types = Vec::with_capacity(n);
    for _ in 0..n {
        let pc = r.read_u32()? as usize;
        let mut params = Vec::with_capacity(pc);
        for _ in 0..pc {
            params.push(read_type(&mut r)?);
        }
        let rc = r.read_u32()? as usize;
        let mut results = Vec::with_capacity(rc);
        for _ in 0..rc {
            results.push(read_type(&mut r)?);
        }
        module.types.push(FunctionType { params, results });
    }

    let n = r.read_u32()? as usize;
    module.imports = Vec::with_capacity(n);
    for _ in 0..n {
        let mod_name = get_str(strtab, r.read_u32()?)?.to_owned();
        let name = get_str(strtab, r.read_u32()?)?.to_owned();
        let kind = match r.read_u32()? {
            IMPORT_FUNCTION => ImportKind::Function(r.read_u32()?),
            IMPORT_TABLE => ImportKind::Table(read_table_type(&mut r)?),
            IMPORT_MEMORY => ImportKind::Memory(read_memory_type(&mut r)?),
            IMPORT_GLOBAL => ImportKind::Global(read_global_type(&mut r)?),
            IMPORT_TAG => ImportKind::Tag(read_tag(&mut r)?),
            tag => return Err(err(format!("invalid ImportKind tag: {tag}"))),
        };
        module.imports.push(Import {
            module: mod_name,
            name,
            kind,
        });
    }

    let n = r.read_u32()? as usize;
    module.tables = Vec::with_capacity(n);
    for _ in 0..n {
        module.tables.push(read_table_type(&mut r)?);
    }

    let n = r.read_u32()? as usize;
    module.memories = Vec::with_capacity(n);
    for _ in 0..n {
        module.memories.push(read_memory_type(&mut r)?);
    }

    let n = r.read_u32()? as usize;
    module.globals = Vec::with_capacity(n);
    for _ in 0..n {
        let ty = read_global_type(&mut r)?;
        let init = read_init_expr(&mut r)?;
        module.globals.push(Global { ty, init });
    }

    let n = r.read_u32()? as usize;
    module.tags = Vec::with_capacity(n);
    for _ in 0..n {
        module.tags.push(read_tag(&mut r)?);
    }

    let n = r.read_u32()? as usize;
    module.exports = Vec::with_capacity(n);
    for _ in 0..n {
        let name = get_str(strtab, r.read_u32()?)?.to_owned();
        let kw = r.read_u32()?;
        let kind =
            decode_export_kind(kw).ok_or_else(|| err(format!("invalid ExportKind: {kw}")))?;
        let index = r.read_u32()?;
        module.exports.push(Export { name, kind, index });
    }

    let n = r.read_u32()? as usize;
    module.elements = Vec::with_capacity(n);
    for _ in 0..n {
        let mode = read_segment_mode(&mut r)?;
        let fc = r.read_u32()? as usize;
        let funcs = r.read_slice(fc)?.to_vec();
        module.elements.push(ElementSegment { mode, funcs });
    }

    let n = r.read_u32()? as usize;
    module.weak_exports = Vec::with_capacity(n);
    for _ in 0..n {
        module
            .weak_exports
            .push(get_str(strtab, r.read_u32()?)?.to_owned());
    }

    let n = r.read_u32()? as usize;
    module.func_c_abi_sigs = Vec::with_capacity(n);
    for _ in 0..n {
        let fi = r.read_u32()?;
        let si = r.read_u32()?;
        module.func_c_abi_sigs.push((fi, si));
    }

    let n = r.read_u32()? as usize;
    module.extern_tls_globals = r.read_slice(n)?.to_vec();

    if r.is_empty() {
        return Ok(());
    }
    let n = r.read_u32()? as usize;
    for _ in 0..n {
        let func_idx = r.read_u32()?;
        let word = r.read_u32()?;
        let hint =
            decode_inline_hint(word).ok_or_else(|| err(format!("invalid InlineHint: {word}")))?;
        module.inline_hints.push((func_idx, hint));
    }

    if r.is_empty() {
        return Ok(());
    }
    let n = r.read_u32()? as usize;
    module.cold_functions = r.read_slice(n)?.to_vec();

    Ok(())
}

pub(crate) fn decode_gpu_meta(
    words: &[u32],
    strtab: &[String],
    module: &mut Module,
) -> Result<(), Error> {
    let mut r = WordReader::new(words);
    let kn = r.read_u32()? as usize;
    module.gpu_kernels = Vec::with_capacity(kn);
    for _ in 0..kn {
        let func_idx = r.read_u32()?;
        let name = get_str(strtab, r.read_u32()?)?.to_owned();
        let x = r.read_u32()?;
        let y = r.read_u32()?;
        let z = r.read_u32()?;
        module.gpu_kernels.push(GpuKernel {
            func_idx,
            name,
            workgroup_size: [x, y, z],
        });
    }
    let sn = r.read_u32()? as usize;
    module.gpu_shared_vars = Vec::with_capacity(sn);
    for _ in 0..sn {
        let name = get_str(strtab, r.read_u32()?)?.to_owned();
        let elem_ty = read_type(&mut r)?;
        let elem_count = r.read_u32()?;
        let align = r.read_u32()?;
        module.gpu_shared_vars.push(GpuSharedVar {
            name,
            elem_ty,
            elem_count,
            align,
        });
    }
    Ok(())
}

pub(crate) fn decode_abi_info(
    words: &[u32],
    strtab: &[String],
    module: &mut Module,
) -> Result<(), Error> {
    let mut r = WordReader::new(words);

    let n = r.read_u32()? as usize;
    module.abi_structs = Vec::with_capacity(n);
    for _ in 0..n {
        let size = r.read_u32()?;
        let align = r.read_u32()?;
        let fc = r.read_u32()? as usize;
        let mut fields = Vec::with_capacity(fc);
        for _ in 0..fc {
            let offset = r.read_u32()?;
            let ty = read_abi_type(&mut r)?;
            fields.push(AbiField { offset, ty });
        }
        module.abi_structs.push(AbiStructLayout {
            size,
            align,
            fields,
        });
    }

    let n = r.read_u32()? as usize;
    module.call_c_sigs = Vec::with_capacity(n);
    for _ in 0..n {
        let pc = r.read_u32()? as usize;
        let mut params = Vec::with_capacity(pc);
        for _ in 0..pc {
            params.push(read_abi_type(&mut r)?);
        }
        let ret = read_abi_type(&mut r)?;
        let fixed_args = r.read_opt_u32()?;
        module.call_c_sigs.push(CallCSig {
            params,
            ret,
            fixed_args,
        });
    }

    let n = r.read_u32()? as usize;
    module.extern_funcs = Vec::with_capacity(n);
    for index in 0..n {
        let name = get_str(strtab, r.read_u32()?)?.to_owned();
        let sig = r.read_u32()?;
        let flags = r.read_u32()?;
        if flags & EXTERN_FUNC_COLD != 0 {
            module.cold_extern_funcs.push(index as u32);
        }
        module.extern_funcs.push(ExternFunc {
            name,
            sig,
            noreturn: (flags & EXTERN_FUNC_NORETURN) != 0,
        });
    }

    let n = r.read_u32()? as usize;
    module.extern_globals = Vec::with_capacity(n);
    for _ in 0..n {
        let name = get_str(strtab, r.read_u32()?)?.to_owned();
        let ty = read_type(&mut r)?;
        let mutable = r.read_bool()?;
        let size = r.read_u32()?;
        let align = r.read_u32()?;
        module.extern_globals.push(ExternGlobal {
            name,
            ty,
            mutable,
            size,
            align,
        });
    }

    Ok(())
}

pub(crate) fn decode_data(words: &[u32], module: &mut Module) -> Result<(), Error> {
    let mut r = WordReader::new(words);
    let n = r.read_u32()? as usize;
    module.data = Vec::with_capacity(n);
    for _ in 0..n {
        let mode = read_segment_mode(&mut r)?;
        let bytes = r.read_bytes_padded()?;
        module.data.push(DataSegment { mode, bytes });
    }
    module.tls_data = r.read_bytes_padded()?;
    Ok(())
}

pub(crate) fn decode_data_meta(
    words: &[u32],
    strtab: &[String],
    module: &mut Module,
) -> Result<(), Error> {
    let mut r = WordReader::new(words);

    let n = r.read_u32()? as usize;
    module.data_label_fixups = Vec::with_capacity(n);
    for _ in 0..n {
        let segment = r.read_u32()?;
        let offset = r.read_u32()?;
        let function = r.read_u32()?;
        let label = r.read_u32()?;
        module.data_label_fixups.push(DataLabelFixup {
            segment,
            offset,
            function,
            label,
        });
    }

    let n = r.read_u32()? as usize;
    module.data_relocs = Vec::with_capacity(n);
    for _ in 0..n {
        let offset = r.read_u64()?;
        let target = match r.read_u32()? {
            RELOC_DATA_OFFSET => DataRelocTarget::DataOffset(r.read_u64()?),
            RELOC_BSS_OFFSET => DataRelocTarget::BssOffset(r.read_u64()?),
            RELOC_LOCAL_FUNC => DataRelocTarget::LocalFunc(r.read_u32()?),
            RELOC_EXTERN_SYMBOL => {
                DataRelocTarget::ExternSymbol(get_str(strtab, r.read_u32()?)?.to_owned())
            }
            tag => return Err(err(format!("invalid DataRelocTarget tag: {tag}"))),
        };
        let addend = r.read_i64()?;
        module.data_relocs.push(DataReloc {
            offset,
            target,
            addend,
        });
    }

    let n = r.read_u32()? as usize;
    module.data_symbols = Vec::with_capacity(n);
    for _ in 0..n {
        let name = get_str(strtab, r.read_u32()?)?.to_owned();
        let offset = r.read_u64()?;
        let size = r.read_u64()?;
        let flags = r.read_u32()?;
        let align = r.read_u32()?;
        let bind_name = match r.read_opt_u32()? {
            Some(id) => Some(get_str(strtab, id)?.to_owned()),
            None => None,
        };
        module.data_symbols.push(DataSymbol {
            name,
            offset,
            size,
            is_bss: (flags & DATA_SYM_IS_BSS) != 0,
            is_tls: (flags & DATA_SYM_IS_TLS) != 0,
            weak: (flags & DATA_SYM_WEAK) != 0,
            is_local: (flags & DATA_SYM_IS_LOCAL) != 0,
            align,
            bind_name,
        });
    }

    Ok(())
}

fn read_args(r: &mut WordReader<'_>, table: &mut [Option<Expr>]) -> Result<Vec<Expr>, Error> {
    let count = r.read_u32()? as usize;
    (0..count)
        .map(|_| {
            let id = r.read_u32()?;
            take_expr(table, id)
        })
        .collect()
}

fn take_expr(table: &mut [Option<Expr>], id: u32) -> Result<Expr, Error> {
    let bound = table.len();
    let slot = table
        .get_mut(id as usize)
        .ok_or_else(|| err(format!("expr id {id} out of bounds (bound {bound})")))?;
    slot.take().ok_or_else(|| {
        err(format!(
            "expr id {id} referenced more than once or before definition"
        ))
    })
}

fn decode_expr_record(
    opcode: u16,
    payload: &[u32],
    table: &mut [Option<Expr>],
) -> Result<Expr, Error> {
    let mut r = WordReader::new(payload);
    let expr = match opcode {
        EXPR_CONST => {
            let ty = read_type(&mut r)?;
            let val = read_const_val(&mut r)?;
            Expr::Const { ty, val }
        }
        EXPR_BINARY => {
            let op_w = r.read_u32()?;
            let op =
                decode_binary_op(op_w).ok_or_else(|| err(format!("invalid BinaryOp: {op_w}")))?;
            let ty = read_type(&mut r)?;
            let l = r.read_u32()?;
            let rhs_id = r.read_u32()?;
            let lhs = Box::new(take_expr(table, l)?);
            let rhs = Box::new(take_expr(table, rhs_id)?);
            Expr::Binary { op, lhs, rhs, ty }
        }
        EXPR_UNARY => {
            let op_w = r.read_u32()?;
            let op =
                decode_unary_op(op_w).ok_or_else(|| err(format!("invalid UnaryOp: {op_w}")))?;
            let ty = read_type(&mut r)?;
            let v = r.read_u32()?;
            let val = Box::new(take_expr(table, v)?);
            Expr::Unary { op, val, ty }
        }
        EXPR_CONVERT => {
            let from = read_type(&mut r)?;
            let to = read_type(&mut r)?;
            let v = r.read_u32()?;
            let val = Box::new(take_expr(table, v)?);
            Expr::Convert { from, to, val }
        }
        EXPR_BITCAST => {
            let from = read_type(&mut r)?;
            let to = read_type(&mut r)?;
            let v = r.read_u32()?;
            let val = Box::new(take_expr(table, v)?);
            Expr::Bitcast { from, to, val }
        }
        EXPR_SELECT => {
            let c = r.read_u32()?;
            let t = r.read_u32()?;
            let e = r.read_u32()?;
            Expr::Select {
                cond: Box::new(take_expr(table, c)?),
                then_val: Box::new(take_expr(table, t)?),
                else_val: Box::new(take_expr(table, e)?),
            }
        }
        EXPR_LOAD => {
            let ty = read_mem_type(&mut r)?;
            let p = r.read_u32()?;
            let offset = r.read_u32()?;
            let align = r.read_u32()?;
            Expr::Load {
                ty,
                ptr: Box::new(take_expr(table, p)?),
                offset,
                align,
            }
        }
        EXPR_LOCAL_GET => Expr::LocalGet(r.read_u32()?),
        EXPR_GLOBAL_GET => Expr::GlobalGet(r.read_u32()?),
        EXPR_LOCAL_TEE => {
            let idx = r.read_u32()?;
            let v = r.read_u32()?;
            Expr::LocalTee {
                idx,
                val: Box::new(take_expr(table, v)?),
            }
        }
        EXPR_MEMORY_SIZE => Expr::MemorySize,
        EXPR_MEMORY_GROW => {
            let d = r.read_u32()?;
            Expr::MemoryGrow {
                delta: Box::new(take_expr(table, d)?),
            }
        }
        EXPR_CALL => {
            let func_idx = r.read_u32()?;
            let ac = r.read_u32()? as usize;
            let mut args = Vec::with_capacity(ac);
            for _ in 0..ac {
                let id = r.read_u32()?;
                args.push(take_expr(table, id)?);
            }
            Expr::Call { func_idx, args }
        }
        EXPR_CALL_INDIRECT => {
            let type_idx = r.read_u32()?;
            let table_idx = r.read_u32()?;
            let c = r.read_u32()?;
            let ac = r.read_u32()? as usize;
            let callee = Box::new(take_expr(table, c)?);
            let mut args = Vec::with_capacity(ac);
            for _ in 0..ac {
                let id = r.read_u32()?;
                args.push(take_expr(table, id)?);
            }
            Expr::CallIndirect {
                type_idx,
                table_idx,
                callee,
                args,
            }
        }
        EXPR_LABEL_ADDR => Expr::LabelAddr(r.read_u32()?),
        EXPR_EXTERN_GLOBAL_ADDR => Expr::ExternGlobalAddr(r.read_u32()?),
        EXPR_FUNC_ADDR => Expr::FuncAddr(r.read_u32()?),
        EXPR_CALL_C => {
            let func_idx = r.read_u32()?;
            let sig_override = r.read_opt_u32()?;
            let ac = r.read_u32()? as usize;
            let mut args = Vec::with_capacity(ac);
            for _ in 0..ac {
                let id = r.read_u32()?;
                args.push(take_expr(table, id)?);
            }
            Expr::CallC {
                func_idx,
                sig_override,
                args,
            }
        }
        EXPR_CALL_C_INDIRECT => {
            let sig_idx = r.read_u32()?;
            let c = r.read_u32()?;
            let ac = r.read_u32()? as usize;
            let callee = Box::new(take_expr(table, c)?);
            let mut args = Vec::with_capacity(ac);
            for _ in 0..ac {
                let id = r.read_u32()?;
                args.push(take_expr(table, id)?);
            }
            Expr::CallCIndirect {
                sig_idx,
                callee,
                args,
            }
        }
        EXPR_SIMD_UNARY => {
            let w = r.read_u32()?;
            let op = decode_simd_unary_op(w)
                .ok_or_else(|| err(format!("invalid SimdUnaryOp: 0x{w:x}")))?;
            let v = r.read_u32()?;
            Expr::SimdUnary {
                op,
                val: Box::new(take_expr(table, v)?),
            }
        }
        EXPR_SIMD_BINARY => {
            let w = r.read_u32()?;
            let op = decode_simd_binary_op(w)
                .ok_or_else(|| err(format!("invalid SimdBinaryOp: 0x{w:x}")))?;
            let l = r.read_u32()?;
            let rhs_id = r.read_u32()?;
            Expr::SimdBinary {
                op,
                lhs: Box::new(take_expr(table, l)?),
                rhs: Box::new(take_expr(table, rhs_id)?),
            }
        }
        EXPR_SIMD_TERNARY => {
            let w = r.read_u32()?;
            let op = decode_simd_ternary_op(w)
                .ok_or_else(|| err(format!("invalid SimdTernaryOp: {w}")))?;
            let a = r.read_u32()?;
            let b = r.read_u32()?;
            let c = r.read_u32()?;
            Expr::SimdTernary {
                op,
                a: Box::new(take_expr(table, a)?),
                b: Box::new(take_expr(table, b)?),
                c: Box::new(take_expr(table, c)?),
            }
        }
        EXPR_SIMD_SHIFT => {
            let w = r.read_u32()?;
            let op = decode_simd_shift_op(w)
                .ok_or_else(|| err(format!("invalid SimdShiftOp: 0x{w:x}")))?;
            let vec_id = r.read_u32()?;
            let shift_id = r.read_u32()?;
            Expr::SimdShift {
                op,
                vec: Box::new(take_expr(table, vec_id)?),
                shift: Box::new(take_expr(table, shift_id)?),
            }
        }
        EXPR_SIMD_SPLAT => {
            let sw = r.read_u32()?;
            let shape = decode_simd_lane_shape(sw)
                .ok_or_else(|| err(format!("invalid SimdLaneShape: {sw}")))?;
            let v = r.read_u32()?;
            Expr::SimdSplat {
                shape,
                val: Box::new(take_expr(table, v)?),
            }
        }
        EXPR_SIMD_EXTRACT_LANE => {
            let packed = r.read_u32()?;
            let shape = decode_simd_lane_shape(packed & 0xFF)
                .ok_or_else(|| err("invalid SimdLaneShape in SimdExtractLane"))?;
            let signed = ((packed >> 8) & 0xFF) != 0;
            let lane = ((packed >> 16) & 0xFF) as u8;
            let v = r.read_u32()?;
            Expr::SimdExtractLane {
                shape,
                signed,
                lane,
                vec: Box::new(take_expr(table, v)?),
            }
        }
        EXPR_SIMD_REPLACE_LANE => {
            let packed = r.read_u32()?;
            let shape = decode_simd_lane_shape(packed & 0xFF)
                .ok_or_else(|| err("invalid SimdLaneShape in SimdReplaceLane"))?;
            let lane = ((packed >> 16) & 0xFF) as u8;
            let vec_id = r.read_u32()?;
            let val_id = r.read_u32()?;
            Expr::SimdReplaceLane {
                shape,
                lane,
                vec: Box::new(take_expr(table, vec_id)?),
                val: Box::new(take_expr(table, val_id)?),
            }
        }
        EXPR_SIMD_SHUFFLE => {
            let mut lanes = [0u8; 16];
            for i in 0..4 {
                let le = r.read_u32()?.to_le_bytes();
                lanes[i * 4..(i + 1) * 4].copy_from_slice(&le);
            }
            let l = r.read_u32()?;
            let rhs_id = r.read_u32()?;
            Expr::SimdShuffle {
                lanes,
                lhs: Box::new(take_expr(table, l)?),
                rhs: Box::new(take_expr(table, rhs_id)?),
            }
        }
        EXPR_SIMD_LOAD_EXT => {
            let kw = r.read_u32()?;
            let kind = decode_simd_load_kind(kw)
                .ok_or_else(|| err(format!("invalid SimdLoadKind: {kw}")))?;
            let p = r.read_u32()?;
            let offset = r.read_u32()?;
            let align = r.read_u32()?;
            Expr::SimdLoadExt {
                kind,
                ptr: Box::new(take_expr(table, p)?),
                offset,
                align,
            }
        }
        EXPR_SIMD_LOAD_LANE => {
            let packed = r.read_u32()?;
            let width_bits = (packed & 0xFF) as u8;
            let lane = ((packed >> 8) & 0xFF) as u8;
            let p = r.read_u32()?;
            let v = r.read_u32()?;
            let offset = r.read_u32()?;
            let align = r.read_u32()?;
            Expr::SimdLoadLane {
                width_bits,
                lane,
                ptr: Box::new(take_expr(table, p)?),
                vec: Box::new(take_expr(table, v)?),
                offset,
                align,
            }
        }
        EXPR_GPU_BUILTIN => {
            let bw = r.read_u32()?;
            let b =
                decode_gpu_builtin(bw).ok_or_else(|| err(format!("invalid GpuBuiltin: {bw}")))?;
            Expr::GpuBuiltin(b)
        }
        EXPR_GPU_SHARED_ADDR => Expr::GpuSharedAddr(r.read_u32()?),
        other => return Err(err(format!("unknown expr opcode: 0x{other:04x}"))),
    };
    Ok(expr)
}

fn decode_op_list(
    r: &mut WordReader<'_>,
    count: usize,
    exprs: &mut [Option<Expr>],
) -> Result<Vec<Op>, Error> {
    let mut ops = Vec::with_capacity(count);
    for _ in 0..count {
        ops.push(decode_one_op(r, exprs)?);
    }
    Ok(ops)
}

fn decode_one_op(r: &mut WordReader<'_>, exprs: &mut [Option<Expr>]) -> Result<Op, Error> {
    let (opcode, payload) = r.read_record()?;
    let mut pr = WordReader::new(payload);
    let op = match opcode {
        OP_NOP => Op::Nop,
        OP_UNREACHABLE => Op::Unreachable,
        OP_LABEL => {
            let id = pr.read_u32()?;
            let pc = pr.read_u32()? as usize;
            let mut params = Vec::with_capacity(pc);
            for _ in 0..pc {
                params.push(read_type(&mut pr)?);
            }
            Op::Label { id, params }
        }
        OP_JMP => Op::Jmp {
            target: pr.read_u32()?,
        },
        OP_JMP_IF => {
            let c = pr.read_u32()?;
            let target = pr.read_u32()?;
            Op::JmpIf {
                cond: take_expr(exprs, c)?,
                target,
            }
        }
        OP_BR_TABLE => {
            let idx = pr.read_u32()?;
            let default = pr.read_u32()?;
            let tc = pr.read_u32()? as usize;
            let targets = pr.read_slice(tc)?.to_vec();
            Op::BrTable {
                index: take_expr(exprs, idx)?,
                targets,
                default,
            }
        }
        OP_GOTO_INDIRECT => {
            let t = pr.read_u32()?;
            Op::GotoIndirect {
                target: take_expr(exprs, t)?,
            }
        }
        OP_STORE => {
            let ty = read_mem_type(&mut pr)?;
            let p = pr.read_u32()?;
            let v = pr.read_u32()?;
            let offset = pr.read_u32()?;
            let align = pr.read_u32()?;
            Op::Store {
                ty,
                ptr: take_expr(exprs, p)?,
                val: take_expr(exprs, v)?,
                offset,
                align,
            }
        }
        OP_SIMD_STORE_LANE => {
            let packed = pr.read_u32()?;
            let width_bits = (packed & 0xFF) as u8;
            let lane = ((packed >> 8) & 0xFF) as u8;
            let p = pr.read_u32()?;
            let v = pr.read_u32()?;
            let offset = pr.read_u32()?;
            let align = pr.read_u32()?;
            Op::SimdStoreLane {
                width_bits,
                lane,
                ptr: take_expr(exprs, p)?,
                vec: take_expr(exprs, v)?,
                offset,
                align,
            }
        }
        OP_BLOCK => {
            let n = pr.read_u32()? as usize;
            let body = decode_op_list(r, n, exprs)?;
            Op::Block { body }
        }
        OP_LOOP => {
            let n = pr.read_u32()? as usize;
            let body = decode_op_list(r, n, exprs)?;
            Op::Loop { body }
        }
        OP_IF => {
            let c = pr.read_u32()?;
            let tn = pr.read_u32()? as usize;
            let en = pr.read_u32()? as usize;
            let cond = take_expr(exprs, c)?;
            let then_body = decode_op_list(r, tn, exprs)?;
            let else_body = decode_op_list(r, en, exprs)?;
            Op::If {
                cond,
                then_body,
                else_body,
            }
        }
        OP_SWITCH => {
            let s = pr.read_u32()?;
            let cc = pr.read_u32()? as usize;
            let mut case_meta = Vec::with_capacity(cc);
            for _ in 0..cc {
                let cv = read_const_val(&mut pr)?;
                let len = pr.read_u32()? as usize;
                case_meta.push((cv, len));
            }
            let def_len = pr.read_u32()? as usize;
            let scrutinee = take_expr(exprs, s)?;
            let mut cases = Vec::with_capacity(cc);
            for (cv, len) in case_meta {
                cases.push((cv, decode_op_list(r, len, exprs)?));
            }
            let default = decode_op_list(r, def_len, exprs)?;
            Op::Switch {
                scrutinee,
                cases,
                default,
            }
        }
        OP_TYPE_SWITCH => {
            let s = pr.read_u32()?;
            let cc = pr.read_u32()? as usize;
            let mut case_meta = Vec::with_capacity(cc);
            for _ in 0..cc {
                let ty = read_type(&mut pr)?;
                let len = pr.read_u32()? as usize;
                case_meta.push((ty, len));
            }
            let scrutinee = take_expr(exprs, s)?;
            let mut cases = Vec::with_capacity(cc);
            for (ty, len) in case_meta {
                cases.push((ty, decode_op_list(r, len, exprs)?));
            }
            Op::TypeSwitch { scrutinee, cases }
        }
        OP_TRY_TABLE => {
            let body_len = pr.read_u32()? as usize;
            let cc = pr.read_u32()? as usize;
            let mut catch_meta = Vec::with_capacity(cc);
            for _ in 0..cc {
                let tag = pr.read_opt_u32()?;
                let bc = pr.read_u32()? as usize;
                let bind = pr.read_slice(bc)?.to_vec();
                let cbody_len = pr.read_u32()? as usize;
                catch_meta.push((tag, bind, cbody_len));
            }
            let body = decode_op_list(r, body_len, exprs)?;
            let mut catches = Vec::with_capacity(cc);
            for (tag, bind, cbody_len) in catch_meta {
                let cbody = decode_op_list(r, cbody_len, exprs)?;
                catches.push(Catch {
                    tag,
                    bind,
                    body: cbody,
                });
            }
            Op::TryTable { body, catches }
        }
        OP_AWAIT => {
            let ch = pr.read_u32()?;
            let fl = pr.read_u32()? as usize;
            let channel = take_expr(exprs, ch)?;
            let fallback = decode_op_list(r, fl, exprs)?;
            Op::Await { channel, fallback }
        }
        OP_RETURN => {
            let vc = pr.read_u32()? as usize;
            let mut vals = Vec::with_capacity(vc);
            for _ in 0..vc {
                let id = pr.read_u32()?;
                vals.push(take_expr(exprs, id)?);
            }
            Op::Return { vals }
        }
        OP_CALL => {
            let func_idx = pr.read_u32()?;
            let ac = pr.read_u32()? as usize;
            let mut args = Vec::with_capacity(ac);
            for _ in 0..ac {
                let id = pr.read_u32()?;
                args.push(take_expr(exprs, id)?);
            }
            Op::Call { func_idx, args }
        }
        OP_CALL_INDIRECT => {
            let type_idx = pr.read_u32()?;
            let table_idx = pr.read_u32()?;
            let c = pr.read_u32()?;
            let ac = pr.read_u32()? as usize;
            let callee = take_expr(exprs, c)?;
            let mut args = Vec::with_capacity(ac);
            for _ in 0..ac {
                let id = pr.read_u32()?;
                args.push(take_expr(exprs, id)?);
            }
            Op::CallIndirect {
                type_idx,
                table_idx,
                callee,
                args,
            }
        }
        OP_CALL_C => {
            let func_idx = pr.read_u32()?;
            let sig_override = pr.read_opt_u32()?;
            let sret_dst = match pr.read_opt_u32()? {
                Some(id) => Some(take_expr(exprs, id)?),
                None => None,
            };
            let ret_local = pr.read_opt_u32()?;
            let ac = pr.read_u32()? as usize;
            let mut args = Vec::with_capacity(ac);
            for _ in 0..ac {
                let id = pr.read_u32()?;
                args.push(take_expr(exprs, id)?);
            }
            Op::CallC {
                func_idx,
                sig_override,
                args,
                sret_dst,
                ret_local,
            }
        }
        OP_CALL_C_INDIRECT => {
            let sig_idx = pr.read_u32()?;
            let c = pr.read_u32()?;
            let sret_dst = match pr.read_opt_u32()? {
                Some(id) => Some(take_expr(exprs, id)?),
                None => None,
            };
            let ret_local = pr.read_opt_u32()?;
            let ac = pr.read_u32()? as usize;
            let callee = take_expr(exprs, c)?;
            let mut args = Vec::with_capacity(ac);
            for _ in 0..ac {
                let id = pr.read_u32()?;
                args.push(take_expr(exprs, id)?);
            }
            Op::CallCIndirect {
                sig_idx,
                callee,
                args,
                sret_dst,
                ret_local,
            }
        }
        OP_RETURN_CALL | OP_RETURN_CALL_C => {
            let func_idx = pr.read_u32()?;
            let args = read_args(&mut pr, exprs)?;
            if opcode == OP_RETURN_CALL {
                Op::ReturnCall { func_idx, args }
            } else {
                Op::ReturnCallC { func_idx, args }
            }
        }
        OP_RETURN_CALL_C_INDIRECT => {
            let sig_idx = pr.read_u32()?;
            let c = pr.read_u32()?;
            let callee = take_expr(exprs, c)?;
            let args = read_args(&mut pr, exprs)?;
            Op::ReturnCallCIndirect {
                sig_idx,
                callee,
                args,
            }
        }
        OP_OVERFLOW_ARITH => {
            let ow = pr.read_u32()?;
            let op =
                decode_overflow_op(ow).ok_or_else(|| err(format!("invalid OverflowOp: {ow}")))?;
            let tw = pr.read_u32()?;
            let ty = decode_type(tw).ok_or_else(|| err(format!("invalid Type: {tw}")))?;
            let l = pr.read_u32()?;
            let r = pr.read_u32()?;
            let lhs = take_expr(exprs, l)?;
            let rhs = take_expr(exprs, r)?;
            Op::OverflowArith {
                op,
                ty,
                lhs,
                rhs,
                value: pr.read_u32()?,
                overflowed: pr.read_u32()?,
            }
        }
        OP_THROW => {
            let tag_idx = pr.read_u32()?;
            let ac = pr.read_u32()? as usize;
            let mut args = Vec::with_capacity(ac);
            for _ in 0..ac {
                let id = pr.read_u32()?;
                args.push(take_expr(exprs, id)?);
            }
            Op::Throw { tag_idx, args }
        }
        OP_SETJMP => {
            let b = pr.read_u32()?;
            let dest = pr.read_u32()?;
            Op::Setjmp {
                buf: take_expr(exprs, b)?,
                dest,
            }
        }
        OP_LONGJMP => {
            let b = pr.read_u32()?;
            let v = pr.read_u32()?;
            Op::Longjmp {
                buf: take_expr(exprs, b)?,
                val: take_expr(exprs, v)?,
            }
        }
        OP_YIELD => {
            let v = pr.read_u32()?;
            Op::Yield {
                val: take_expr(exprs, v)?,
            }
        }
        OP_LOCAL_SET => {
            let idx = pr.read_u32()?;
            let v = pr.read_u32()?;
            Op::LocalSet {
                idx,
                val: take_expr(exprs, v)?,
            }
        }
        OP_GLOBAL_SET => {
            let idx = pr.read_u32()?;
            let v = pr.read_u32()?;
            Op::GlobalSet {
                idx,
                val: take_expr(exprs, v)?,
            }
        }
        OP_MEMORY_COPY => {
            let d = pr.read_u32()?;
            let s = pr.read_u32()?;
            let l = pr.read_u32()?;
            Op::MemoryCopy {
                dest: take_expr(exprs, d)?,
                src: take_expr(exprs, s)?,
                len: take_expr(exprs, l)?,
            }
        }
        OP_MEMORY_FILL => {
            let d = pr.read_u32()?;
            let v = pr.read_u32()?;
            let l = pr.read_u32()?;
            Op::MemoryFill {
                dest: take_expr(exprs, d)?,
                val: take_expr(exprs, v)?,
                len: take_expr(exprs, l)?,
            }
        }
        OP_MEMORY_INIT => {
            let data_idx = pr.read_u32()?;
            let d = pr.read_u32()?;
            let s = pr.read_u32()?;
            let l = pr.read_u32()?;
            Op::MemoryInit {
                data_idx,
                dest: take_expr(exprs, d)?,
                src: take_expr(exprs, s)?,
                len: take_expr(exprs, l)?,
            }
        }
        OP_DATA_DROP => Op::DataDrop {
            data_idx: pr.read_u32()?,
        },
        OP_MEMORY_SIZE => Op::MemorySize,
        OP_MEMORY_GROW => {
            let d = pr.read_u32()?;
            Op::MemoryGrow {
                delta: take_expr(exprs, d)?,
            }
        }
        OP_ATOMIC => {
            let ow = pr.read_u32()?;
            let op = decode_atomic_op(ow).ok_or_else(|| err(format!("invalid AtomicOp: {ow}")))?;
            let width = pr.read_u32()? as u8;
            let offset = pr.read_u32()?;
            let ptr = match pr.read_opt_u32()? {
                Some(id) => Some(take_expr(exprs, id)?),
                None => None,
            };
            let val = match pr.read_opt_u32()? {
                Some(id) => Some(take_expr(exprs, id)?),
                None => None,
            };
            let replacement = match pr.read_opt_u32()? {
                Some(id) => Some(take_expr(exprs, id)?),
                None => None,
            };
            let dest = pr.read_opt_u32()?;
            Op::Atomic {
                op,
                width,
                offset,
                ptr,
                val,
                replacement,
                dest,
            }
        }
        OP_CONST => {
            let ty = read_type(&mut pr)?;
            let val = read_const_val(&mut pr)?;
            Op::Const { ty, val }
        }
        OP_DROP => {
            let v = pr.read_u32()?;
            Op::Drop {
                val: take_expr(exprs, v)?,
            }
        }
        OP_VOLATILE_LOAD => {
            let ty = read_mem_type(&mut pr)?;
            let ptr_id = pr.read_u32()?;
            let dst = pr.read_u32()?;
            Op::VolatileLoad {
                ptr: take_expr(exprs, ptr_id)?,
                ty,
                dst,
            }
        }
        OP_VOLATILE_STORE => {
            let ty = read_mem_type(&mut pr)?;
            let ptr_id = pr.read_u32()?;
            let val_id = pr.read_u32()?;
            Op::VolatileStore {
                ptr: take_expr(exprs, ptr_id)?,
                ty,
                val: take_expr(exprs, val_id)?,
            }
        }
        OP_ALLOCA => {
            let size_id = pr.read_u32()?;
            let align = pr.read_u32()?;
            let dst = pr.read_u32()?;
            Op::Alloca {
                size: take_expr(exprs, size_id)?,
                align,
                dst,
            }
        }
        OP_STACK_SAVE => {
            let dst = pr.read_u32()?;
            Op::StackSave { dst }
        }
        OP_STACK_RESTORE => {
            let ptr_id = pr.read_u32()?;
            Op::StackRestore {
                ptr: take_expr(exprs, ptr_id)?,
            }
        }
        OP_GPU_BARRIER => {
            let kw = pr.read_u32()?;
            let kind = decode_gpu_barrier_kind(kw)
                .ok_or_else(|| err(format!("invalid GpuBarrierKind: {kw}")))?;
            let sw = pr.read_u32()?;
            let scope =
                decode_gpu_scope(sw).ok_or_else(|| err(format!("invalid GpuScope: {sw}")))?;
            Op::GpuBarrier { kind, scope }
        }
        other => return Err(err(format!("unknown op opcode: 0x{other:04x}"))),
    };
    Ok(op)
}

pub(crate) fn decode_function_words(words: &[u32]) -> Result<Function, Error> {
    let mut r = WordReader::new(words);
    let pc = r.read_u32()? as usize;
    let mut params = Vec::with_capacity(pc);
    for _ in 0..pc {
        params.push(read_type(&mut r)?);
    }
    let rc = r.read_u32()? as usize;
    let mut results = Vec::with_capacity(rc);
    for _ in 0..rc {
        results.push(read_type(&mut r)?);
    }
    let lc = r.read_u32()? as usize;
    let mut locals = Vec::with_capacity(lc);
    for _ in 0..lc {
        locals.push(read_type(&mut r)?);
    }

    let expr_bound = r.read_u32()? as usize;
    let mut exprs: Vec<Option<Expr>> = Vec::with_capacity(expr_bound);
    for _ in 0..expr_bound {
        let (opcode, payload) = r.read_record()?;
        let expr = decode_expr_record(opcode, payload, &mut exprs)?;
        exprs.push(Some(expr));
    }

    let mut body = Vec::new();
    while !r.is_empty() {
        body.push(decode_one_op(&mut r, &mut exprs)?);
    }

    Ok(Function {
        params,
        results,
        locals,
        body,
    })
}

/// Decode a single function by index directly from a `.nir` byte buffer.
///
/// Uses `FUNC_INDEX` to jump directly to the target function's word slice
/// without decoding other functions.
pub fn decode_function(bytes: &[u8], func_idx: usize) -> Result<Function, Error> {
    let words = bytes_to_words(bytes)?;
    let header = parse_header_words(&words)?;
    let idx_sec = header
        .find_section(SEC_FUNC_INDEX)
        .ok_or_else(|| err("missing FUNC_INDEX section"))?;
    let body_sec = header
        .find_section(SEC_FUNC_BODIES)
        .ok_or_else(|| err("missing FUNC_BODIES section"))?;

    let mut ir = WordReader::new(section_slice(&words, idx_sec));
    let count = ir.read_u32()? as usize;
    if func_idx >= count {
        return Err(err(format!(
            "function index {func_idx} out of bounds (count {count})"
        )));
    }
    let idx_words = section_slice(&words, idx_sec);
    let entry_base = 1 + func_idx * 2;
    if entry_base + 2 > idx_words.len() {
        return Err(err("truncated FUNC_INDEX section"));
    }
    let off = idx_words[entry_base] as usize;
    let len = idx_words[entry_base + 1] as usize;
    let bodies = section_slice(&words, body_sec);
    let end = off
        .checked_add(len)
        .ok_or_else(|| err("function body offset overflow"))?;
    if end > bodies.len() {
        return Err(err("function body slice out of bounds"));
    }
    decode_function_words(&bodies[off..end])
}

/// Decode a complete `Module` from `.nir` bytes without running the verifier.
pub fn decode_module_raw(bytes: &[u8]) -> Result<Module, Error> {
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
    let mut module = Module::new();

    decode_module_meta(section_slice(&words, meta_sec), &strtab, &mut module)?;

    if let Some(abi_sec) = header.find_section(SEC_ABI_INFO) {
        decode_abi_info(section_slice(&words, abi_sec), &strtab, &mut module)?;
    }
    if let Some(data_sec) = header.find_section(SEC_DATA) {
        decode_data(section_slice(&words, data_sec), &mut module)?;
    }
    if let Some(data_meta_sec) = header.find_section(SEC_DATA_META) {
        decode_data_meta(section_slice(&words, data_meta_sec), &strtab, &mut module)?;
    }
    if let Some(gpu_meta_sec) = header.find_section(SEC_GPU_META) {
        decode_gpu_meta(section_slice(&words, gpu_meta_sec), &strtab, &mut module)?;
    }

    let idx_words = section_slice(&words, func_idx_sec);
    let body_words = section_slice(&words, func_body_sec);
    let mut ir = WordReader::new(idx_words);
    let func_count = ir.read_u32()? as usize;
    let mut functions = Vec::with_capacity(func_count);
    for _ in 0..func_count {
        let off = ir.read_u32()? as usize;
        let len = ir.read_u32()? as usize;
        let end = off
            .checked_add(len)
            .ok_or_else(|| err("function body offset overflow"))?;
        if end > body_words.len() {
            return Err(err(format!(
                "function body slice {off}..{end} out of bounds (len {})",
                body_words.len()
            )));
        }
        functions.push(decode_function_words(&body_words[off..end])?);
    }
    module.functions = functions;

    Ok(module)
}
