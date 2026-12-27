//! Windows PE/COFF 64-bit relocatable object (.obj) writer.
//! Supports x86_64 (AMD64) and AArch64 (ARM64) for Windows targets.

use alloc::{collections::BTreeMap, format, vec, vec::Vec};
use codegen_core::*;

use crate::Result;

// COFF Machine types
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_FILE_MACHINE_ARM64: u16 = 0xAA64;

// Section characteristics
const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
const IMAGE_SCN_CNT_UNINITIALIZED_DATA: u32 = 0x0000_0080;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
const IMAGE_SCN_LNK_NRELOC_OVFL: u32 = 0x0100_0000;

// Symbol types & storage classes
const IMAGE_SYM_TYPE_NULL: u16 = 0x0000;
const IMAGE_SYM_DTYPE_FUNCTION: u16 = 0x0020;
const IMAGE_SYM_CLASS_EXTERNAL: u8 = 2;
const IMAGE_SYM_CLASS_STATIC: u8 = 3;
const IMAGE_SYM_CLASS_WEAK_EXTERNAL: u8 = 105;

// AMD64 relocation types
const IMAGE_REL_AMD64_ADDR64: u16 = 0x0001;
const IMAGE_REL_AMD64_REL32: u16 = 0x0004;

// ARM64 relocation types
const IMAGE_REL_ARM64_ADDR64: u16 = 0x000E;
const IMAGE_REL_ARM64_BRANCH26: u16 = 0x0003;
const IMAGE_REL_ARM64_PAGEBASE_REL21: u16 = 0x0004;
const IMAGE_REL_ARM64_PAGEOFFSET_12A: u16 = 0x0006;
const IMAGE_REL_ARM64_PAGEOFFSET_12L: u16 = 0x0007;

const COFF_HEADER_SIZE: usize = 20;
const COFF_SECTION_HEADER_SIZE: usize = 40;
const COFF_RELOC_SIZE: usize = 10;
const COFF_SYMBOL_SIZE: usize = 18;

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        v
    } else {
        v.next_multiple_of(align)
    }
}

fn coff_align_flag(align: u32) -> Result<u32> {
    if !align.is_power_of_two() || align > 8192 {
        return Err("invalid COFF section alignment");
    }
    let pow2 = align.trailing_zeros(); // 0..=13
    Ok((pow2 + 1) << 20)
}

fn coff_section_name(kind: SectionKind) -> &'static str {
    match kind {
        SectionKind::Text => ".text",
        SectionKind::Rodata => ".rdata",
        SectionKind::Data => ".data",
        SectionKind::Bss => ".bss",
        SectionKind::TlsData | SectionKind::TlsBss => ".tls$",
    }
}

fn encode_section_name(name: &str, strtab: &mut Vec<u8>) -> Result<[u8; 8]> {
    let bytes = name.as_bytes();
    if bytes.contains(&0) {
        return Err("embedded NUL in COFF section name");
    }
    let mut out = [0u8; 8];
    if bytes.len() <= 8 {
        out[..bytes.len()].copy_from_slice(bytes);
    } else {
        let offset = strtab.len();
        strtab.extend_from_slice(bytes);
        strtab.push(0);
        let s = format!("/{offset}");
        if s.len() > 8 {
            return Err("COFF long section name offset overflow");
        }
        out[..s.len()].copy_from_slice(s.as_bytes());
    }
    Ok(out)
}

fn encode_symbol_name(name: &str, strtab: &mut Vec<u8>) -> Result<[u8; 8]> {
    let bytes = name.as_bytes();
    if bytes.contains(&0) {
        return Err("embedded NUL in COFF symbol name");
    }
    let mut out = [0u8; 8];
    if bytes.len() <= 8 {
        out[..bytes.len()].copy_from_slice(bytes);
    } else {
        let offset = u32::try_from(strtab.len()).map_err(|_| "COFF string table overflow")?;
        strtab.extend_from_slice(bytes);
        strtab.push(0);
        out[4..8].copy_from_slice(&offset.to_le_bytes());
    }
    Ok(out)
}

struct CoffSection {
    name: [u8; 8],
    characteristics: u32,
    is_bss: bool,
    size: u32,
    data: Vec<u8>,
    relocs: Vec<(u32, u32, u16)>,
    sec_sym_index: u32,
}

struct CoffSymbol {
    name: [u8; 8],
    value: u32,
    section_number: i16,
    sym_type: u16,
    storage_class: u8,
    num_aux: u8,
    aux: Vec<[u8; COFF_SYMBOL_SIZE]>,
}

/// Serialize a `codegen_core::CompiledArtifact` as 64-bit little-endian PE/COFF
/// relocatable object bytes (`.obj`) for `link.exe` / `lld-link` / `mold`.
pub fn emit_artifact_coff(artifact: &CompiledArtifact) -> Result<Vec<u8>> {
    validate_artifact_sections(artifact).map_err(|_| "invalid compiled artifact")?;
    emit_coff(&artifact.object)
}

/// Serialize a Windows `CompiledObject` as 64-bit little-endian PE/COFF `.obj`.
pub fn emit_coff(obj: &CompiledObject) -> Result<Vec<u8>> {
    let t = obj.target;
    let machine = match (t.os, t.arch, t.abi) {
        (TargetOs::Windows, TargetArch::X86_64, TargetAbi::Win64) => IMAGE_FILE_MACHINE_AMD64,
        (TargetOs::Windows, TargetArch::AArch64, TargetAbi::Aapcs64Windows) => {
            IMAGE_FILE_MACHINE_ARM64
        }
        _ => return Err("unsupported COFF target"),
    };
    if t.use_guard_pages || !obj.trap_sites.is_empty() {
        return Err("guard pages require runtime trap handling");
    }

    // COFF string table starts with a 4-byte total-size field (filled at the end).
    let mut strtab: Vec<u8> = vec![0; 4];
    let mut symbols: Vec<CoffSymbol> = Vec::new();
    let mut total_sym_slots: u32 = 0;

    let mut push_sym = |sym: CoffSymbol| -> Result<u32> {
        let idx = total_sym_slots;
        let slots = 1u32
            .checked_add(sym.num_aux as u32)
            .ok_or("COFF symbol table overflow")?;
        total_sym_slots = total_sym_slots
            .checked_add(slots)
            .ok_or("COFF symbol table overflow")?;
        symbols.push(sym);
        Ok(idx)
    };

    // Build sections + one STATIC section symbol per section.
    let mut sections: Vec<CoffSection> = Vec::with_capacity(obj.sections.len());
    let mut sec_map: BTreeMap<u32, usize> = BTreeMap::new();

    for s in &obj.sections {
        if s.kind == SectionKind::Bss && !s.bytes.is_empty() {
            return Err("initialized BSS");
        }
        let align_flag = coff_align_flag(s.align)?;
        let base_chars = match s.kind {
            SectionKind::Text => IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
            SectionKind::Rodata => IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
            SectionKind::Data => {
                IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE
            }
            SectionKind::Bss | SectionKind::TlsBss => {
                IMAGE_SCN_CNT_UNINITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE
            }
            SectionKind::TlsData => {
                IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE
            }
        };
        let cname = coff_section_name(s.kind);
        let name_field = encode_section_name(cname, &mut strtab)?;
        let size = if s.kind == SectionKind::Bss {
            u32::try_from(s.bss_size).map_err(|_| "COFF BSS size overflow")?
        } else {
            u32::try_from(s.bytes.len()).map_err(|_| "COFF section size overflow")?
        };

        let sec_idx = sections.len();
        if sec_idx >= i16::MAX as usize {
            return Err("too many COFF sections");
        }
        let sec_num = (sec_idx + 1) as i16;

        let mut aux = [0u8; COFF_SYMBOL_SIZE];
        aux[0..4].copy_from_slice(&size.to_le_bytes());
        let sec_sym_name = encode_symbol_name(cname, &mut strtab)?;
        let sec_sym_index = push_sym(CoffSymbol {
            name: sec_sym_name,
            value: 0,
            section_number: sec_num,
            sym_type: IMAGE_SYM_TYPE_NULL,
            storage_class: IMAGE_SYM_CLASS_STATIC,
            num_aux: 1,
            aux: vec![aux],
        })?;

        sections.push(CoffSection {
            name: name_field,
            characteristics: base_chars | align_flag,
            is_bss: s.kind == SectionKind::Bss,
            size,
            data: s.bytes.clone(),
            relocs: Vec::new(),
            sec_sym_index,
        });
        if sec_map.insert(s.id.0, sec_idx).is_some() {
            return Err("duplicate section ID");
        }
    }

    // Defined symbols.
    let mut def_map: BTreeMap<u32, u32> = BTreeMap::new();
    for s in &obj.symbols {
        let &sec_i = sec_map.get(&s.section.0).ok_or("unknown section")?;
        if s.offset
            .checked_add(s.size)
            .is_none_or(|end| end > sections[sec_i].size as u64)
        {
            return Err("symbol outside section");
        }
        let val = u32::try_from(s.offset).map_err(|_| "COFF symbol offset overflow")?;
        let sym_type = if s.kind == SymbolKind::Function {
            IMAGE_SYM_DTYPE_FUNCTION
        } else {
            IMAGE_SYM_TYPE_NULL
        };
        let storage_class = match s.linkage {
            SymbolLinkage::Local => IMAGE_SYM_CLASS_STATIC,
            SymbolLinkage::Global => IMAGE_SYM_CLASS_EXTERNAL,
            SymbolLinkage::Weak => IMAGE_SYM_CLASS_WEAK_EXTERNAL,
        };
        let name = encode_symbol_name(&s.name, &mut strtab)?;
        let sym_idx = if storage_class == IMAGE_SYM_CLASS_WEAK_EXTERNAL {
            let default_name =
                encode_symbol_name(&format!(".weak.{}.default", s.name), &mut strtab)?;
            let default_idx = push_sym(CoffSymbol {
                name: default_name,
                value: val,
                section_number: (sec_i + 1) as i16,
                sym_type,
                storage_class: IMAGE_SYM_CLASS_EXTERNAL,
                num_aux: 0,
                aux: Vec::new(),
            })?;
            let mut aux = [0u8; COFF_SYMBOL_SIZE];
            aux[0..4].copy_from_slice(&default_idx.to_le_bytes());
            aux[4..8].copy_from_slice(&2u32.to_le_bytes()); // IMAGE_WEAK_EXTERN_SEARCH_LIBRARY
            push_sym(CoffSymbol {
                name,
                value: 0,
                section_number: 0,
                sym_type,
                storage_class: IMAGE_SYM_CLASS_WEAK_EXTERNAL,
                num_aux: 1,
                aux: vec![aux],
            })?
        } else {
            push_sym(CoffSymbol {
                name,
                value: val,
                section_number: (sec_i + 1) as i16,
                sym_type,
                storage_class,
                num_aux: 0,
                aux: Vec::new(),
            })?
        };
        if def_map.insert(s.id.0, sym_idx).is_some() {
            return Err("duplicate symbol ID");
        }
    }

    // External (undefined) symbols.
    let mut ext_map: BTreeMap<u32, u32> = BTreeMap::new();
    for s in &obj.extern_symbols {
        let sym_type = if s.kind == ExternSymbolKind::Data {
            IMAGE_SYM_TYPE_NULL
        } else {
            IMAGE_SYM_DTYPE_FUNCTION
        };
        let name = encode_symbol_name(&s.name, &mut strtab)?;
        let sym_idx = push_sym(CoffSymbol {
            name,
            value: 0,
            section_number: 0,
            sym_type,
            storage_class: IMAGE_SYM_CLASS_EXTERNAL,
            num_aux: 0,
            aux: Vec::new(),
        })?;
        if ext_map.insert(s.id.0, sym_idx).is_some() {
            return Err("duplicate external ID");
        }
    }

    // Relocations (COFF uses in-section implicit addends).
    for r in &obj.relocations {
        let &sec_i = sec_map.get(&r.section.0).ok_or("unknown section")?;
        if sections[sec_i].is_bss {
            return Err("relocation in BSS section");
        }
        let width = if r.kind == RelocKind::Abs64 { 8 } else { 4 };
        let start = usize::try_from(r.offset).map_err(|_| "invalid relocation offset")?;
        if start
            .checked_add(width)
            .is_none_or(|end| end > sections[sec_i].data.len())
        {
            return Err("relocation outside section");
        }
        let vaddr = u32::try_from(r.offset).map_err(|_| "COFF relocation offset overflow")?;

        let (sym_idx, extra_offset) = match r.target {
            RelocTarget::LocalSymbol(id) => (*def_map.get(&id.0).ok_or("unknown symbol")?, 0u64),
            RelocTarget::ExternSymbol(id) => {
                (*ext_map.get(&id.0).ok_or("unknown external")?, 0u64)
            }
            RelocTarget::SectionOffset {
                section: id,
                offset,
            } => {
                let &tsec_i = sec_map.get(&id.0).ok_or("unknown section")?;
                (sections[tsec_i].sec_sym_index, offset)
            }
        };

        let total_addend = i128::from(extra_offset) + i128::from(r.addend);

        let rtype = match (t.arch, r.kind) {
            (TargetArch::X86_64, RelocKind::Abs64) => {
                let add = i64::try_from(total_addend).map_err(|_| "COFF addend overflow")? as u64;
                sections[sec_i].data[start..start + 8].copy_from_slice(&add.to_le_bytes());
                IMAGE_REL_AMD64_ADDR64
            }
            (
                TargetArch::X86_64,
                RelocKind::X64CallRel32 | RelocKind::X64PcRel32 | RelocKind::X64GotPcRel32,
            ) => {
                let disp = i32::try_from(total_addend + 4)
                    .map_err(|_| "COFF REL32 addend overflow")?;
                sections[sec_i].data[start..start + 4].copy_from_slice(&disp.to_le_bytes());
                IMAGE_REL_AMD64_REL32
            }
            (TargetArch::AArch64, RelocKind::Abs64) => {
                let add = i64::try_from(total_addend).map_err(|_| "COFF addend overflow")? as u64;
                sections[sec_i].data[start..start + 8].copy_from_slice(&add.to_le_bytes());
                IMAGE_REL_ARM64_ADDR64
            }
            (TargetArch::AArch64, RelocKind::Arm64Call26) => {
                let top = sections[sec_i].data[start + 3] >> 2;
                if top != 0b100101 && top != 0b000101 {
                    return Err("expected B or BL at branch relocation");
                }
                if total_addend != 0 {
                    return Err("COFF ARM64 branch relocation does not support non-zero addend");
                }
                IMAGE_REL_ARM64_BRANCH26
            }
            (TargetArch::AArch64, RelocKind::Arm64AdrpPage21 | RelocKind::Arm64GotAdrpPage21) => {
                if total_addend != 0 {
                    return Err("COFF ARM64 PAGEBASE_REL21 does not support non-zero addend");
                }
                IMAGE_REL_ARM64_PAGEBASE_REL21
            }
            (TargetArch::AArch64, RelocKind::Arm64AddPageOff12) => {
                if total_addend != 0 {
                    return Err("COFF ARM64 PAGEOFFSET_12A does not support non-zero addend");
                }
                IMAGE_REL_ARM64_PAGEOFFSET_12A
            }
            (TargetArch::AArch64, RelocKind::Arm64LdStPageOff12 { shift }) => {
                if shift > 4 {
                    return Err("invalid load/store shift");
                }
                if total_addend != 0 {
                    return Err("COFF ARM64 PAGEOFFSET_12L does not support non-zero addend");
                }
                IMAGE_REL_ARM64_PAGEOFFSET_12L
            }
            (TargetArch::AArch64, RelocKind::Arm64GotLdPageOff12) => {
                if total_addend != 0 {
                    return Err("COFF ARM64 PAGEOFFSET_12L does not support non-zero addend");
                }
                IMAGE_REL_ARM64_PAGEOFFSET_12L
            }
            _ => return Err("relocation incompatible with target"),
        };
        sections[sec_i].relocs.push((vaddr, sym_idx, rtype));
    }

    // Update section aux symbol relocation counts.
    for sec in &sections {
        let mut slot = 0u32;
        for sym in &mut symbols {
            if slot == sec.sec_sym_index {
                let nrel = u16::try_from(sec.relocs.len()).unwrap_or(u16::MAX);
                sym.aux[0][4..6].copy_from_slice(&nrel.to_le_bytes());
                break;
            }
            slot += 1 + sym.num_aux as u32;
        }
    }

    // Compute file layout.
    let mut cursor = COFF_HEADER_SIZE + sections.len() * COFF_SECTION_HEADER_SIZE;
    let mut raw_ptrs: Vec<u32> = Vec::with_capacity(sections.len());
    let mut reloc_ptrs: Vec<u32> = Vec::with_capacity(sections.len());
    let mut has_ovfl: Vec<bool> = Vec::with_capacity(sections.len());

    for sec in &sections {
        if sec.is_bss || sec.data.is_empty() {
            raw_ptrs.push(0);
        } else {
            cursor = align_up(cursor, 4);
            raw_ptrs.push(u32::try_from(cursor).map_err(|_| "COFF raw data offset overflow")?);
            cursor += sec.data.len();
        }
        if sec.relocs.is_empty() {
            reloc_ptrs.push(0);
            has_ovfl.push(false);
        } else {
            cursor = align_up(cursor, 4);
            reloc_ptrs.push(u32::try_from(cursor).map_err(|_| "COFF reloc offset overflow")?);
            let ovfl = sec.relocs.len() >= 0xFFFF;
            has_ovfl.push(ovfl);
            let count = sec.relocs.len() + usize::from(ovfl);
            cursor += count * COFF_RELOC_SIZE;
        }
    }

    let ptr_to_symtab = if total_sym_slots == 0 {
        0u32
    } else {
        u32::try_from(cursor).map_err(|_| "COFF symtab offset overflow")?
    };
    let symtab_bytes = total_sym_slots as usize * COFF_SYMBOL_SIZE;
    let strtab_size = u32::try_from(strtab.len()).map_err(|_| "COFF string table overflow")?;
    strtab[0..4].copy_from_slice(&strtab_size.to_le_bytes());

    let mut out = Vec::with_capacity(cursor + symtab_bytes + strtab.len());

    // 1. COFF File Header (20 bytes)
    out.extend_from_slice(&machine.to_le_bytes());
    out.extend_from_slice(&(sections.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&ptr_to_symtab.to_le_bytes());
    out.extend_from_slice(&total_sym_slots.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    // 2. Section Headers (40 bytes each)
    for (i, sec) in sections.iter().enumerate() {
        let mut chars = sec.characteristics;
        let nrelocs = if has_ovfl[i] {
            chars |= IMAGE_SCN_LNK_NRELOC_OVFL;
            0xFFFFu16
        } else {
            sec.relocs.len() as u16
        };
        out.extend_from_slice(&sec.name);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&sec.size.to_le_bytes());
        out.extend_from_slice(&raw_ptrs[i].to_le_bytes());
        out.extend_from_slice(&reloc_ptrs[i].to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&nrelocs.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&chars.to_le_bytes());
    }

    // 3. Section raw data and relocations
    for (i, sec) in sections.iter().enumerate() {
        if raw_ptrs[i] != 0 {
            out.resize(raw_ptrs[i] as usize, 0);
            out.extend_from_slice(&sec.data);
        }
        if reloc_ptrs[i] != 0 {
            out.resize(reloc_ptrs[i] as usize, 0);
            if has_ovfl[i] {
                let total = (sec.relocs.len() + 1) as u32;
                out.extend_from_slice(&total.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
            }
            for &(vaddr, sym_idx, rtype) in &sec.relocs {
                out.extend_from_slice(&vaddr.to_le_bytes());
                out.extend_from_slice(&sym_idx.to_le_bytes());
                out.extend_from_slice(&rtype.to_le_bytes());
            }
        }
    }

    // 4. Symbol table
    if ptr_to_symtab != 0 {
        out.resize(ptr_to_symtab as usize, 0);
        for sym in &symbols {
            out.extend_from_slice(&sym.name);
            out.extend_from_slice(&sym.value.to_le_bytes());
            out.extend_from_slice(&sym.section_number.to_le_bytes());
            out.extend_from_slice(&sym.sym_type.to_le_bytes());
            out.push(sym.storage_class);
            out.push(sym.num_aux);
            for aux in &sym.aux {
                out.extend_from_slice(aux);
            }
        }
    }

    // 5. String table
    out.extend_from_slice(&strtab);

    Ok(out)
}
