//! Apple Mach-O 64-bit relocatable object (MH_OBJECT) writer.
//! Supports x86_64 and AArch64 for macOS (Darwin) and iOS targets.

use alloc::{
    collections::{BTreeMap, BTreeSet},
    format,
    string::String,
    vec,
    vec::Vec,
};
use codegen_core::*;

use crate::Result;

// Mach-O 64-bit header constants
const MH_MAGIC_64: u32 = 0xFEED_FACF;
const CPU_ARCH_ABI64: u32 = 0x0100_0000;
const CPU_TYPE_X86_64: u32 = 7 | CPU_ARCH_ABI64;
const CPU_TYPE_ARM64: u32 = 12 | CPU_ARCH_ABI64;
const CPU_SUBTYPE_X86_64_ALL: u32 = 3;
const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
const MH_OBJECT: u32 = 1;
const MH_SUBSECTIONS_VIA_SYMBOLS: u32 = 0x2000;

// Load commands
const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x02;
const LC_DYSYMTAB: u32 = 0x0B;
const LC_BUILD_VERSION: u32 = 0x32;

// Platform IDs for LC_BUILD_VERSION
const PLATFORM_MACOS: u32 = 1;
const PLATFORM_IOS: u32 = 2;

// Section types & attributes
const S_REGULAR: u32 = 0x0;
const S_ZEROFILL: u32 = 0x1;
const S_THREAD_LOCAL_VARIABLES: u32 = 0x13;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

// Symbol table (nlist_64) constants
const N_UNDF: u8 = 0x0;
const N_SECT: u8 = 0xE;
const N_EXT: u8 = 0x1;
const N_WEAK_DEF: u16 = 0x0080;
const N_ALT_ENTRY: u16 = 0x0200;

// x86_64 Mach-O relocation types
const X86_64_RELOC_UNSIGNED: u8 = 0;
const X86_64_RELOC_SIGNED: u8 = 1;
const X86_64_RELOC_BRANCH: u8 = 2;
const X86_64_RELOC_GOT_LOAD: u8 = 3;

// ARM64 Mach-O relocation types
const ARM64_RELOC_UNSIGNED: u8 = 0;
const ARM64_RELOC_BRANCH26: u8 = 2;
const ARM64_RELOC_PAGE21: u8 = 3;
const ARM64_RELOC_PAGEOFF12: u8 = 4;
const ARM64_RELOC_GOT_LOAD_PAGE21: u8 = 5;
const ARM64_RELOC_GOT_LOAD_PAGEOFF12: u8 = 6;
const ARM64_RELOC_TLVP_LOAD_PAGE21: u8 = 8;
const ARM64_RELOC_TLVP_LOAD_PAGEOFF12: u8 = 9;
const ARM64_RELOC_ADDEND: u8 = 10;

const MACH_HEADER_64_SIZE: usize = 32;
const SEGMENT_COMMAND_64_SIZE: usize = 72;
const SECTION_64_SIZE: usize = 80;
const BUILD_VERSION_CMD_SIZE: usize = 24;
const SYMTAB_CMD_SIZE: usize = 24;
const DYSYMTAB_CMD_SIZE: usize = 80;
const RELOC_ENTRY_SIZE: usize = 8;
const NLIST_64_SIZE: usize = 16;

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        v
    } else {
        v.next_multiple_of(align)
    }
}

fn log2_align(align: u32) -> Result<u32> {
    if !align.is_power_of_two() {
        return Err("invalid section alignment");
    }
    Ok(align.trailing_zeros())
}

fn fixed16(s: &str) -> Result<[u8; 16]> {
    let b = s.as_bytes();
    if b.len() > 16 || b.contains(&0) {
        return Err("invalid Mach-O section/segment name");
    }
    let mut out = [0u8; 16];
    out[..b.len()].copy_from_slice(b);
    Ok(out)
}

fn macho_sect_names(kind: SectionKind) -> (&'static str, &'static str, u32) {
    match kind {
        SectionKind::Text => (
            "__TEXT",
            "__text",
            S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
        ),
        SectionKind::Rodata => ("__TEXT", "__const", S_REGULAR),
        SectionKind::Data => ("__DATA", "__data", S_REGULAR),
        SectionKind::Bss => ("__DATA", "__bss", S_ZEROFILL),
        SectionKind::TlsData => ("__DATA", "__thread_data", 0x11),
        SectionKind::TlsBss => ("__DATA", "__thread_bss", 0x12),
    }
}

fn prefix_symbol(name: &str, prefix: SymbolPrefix) -> Result<String> {
    if name.as_bytes().contains(&0) {
        return Err("embedded NUL in Mach-O symbol name");
    }
    Ok(match prefix {
        SymbolPrefix::Underscore => format!("_{name}"),
        SymbolPrefix::None => String::from(name),
    })
}

struct MachoSection {
    segname: [u8; 16],
    sectname: [u8; 16],
    flags: u32,
    align_pow2: u32,
    align_bytes: usize,
    is_bss: bool,
    addr: u64,
    size: u64,
    file_offset: u32,
    data: Vec<u8>,
    relocs: Vec<(i32, u32)>,
}

const THREAD_LOCAL_DESCRIPTOR_SIZE: u64 = 24;

struct ThreadLocalDescriptors<'o> {
    section: usize,
    symbols: Vec<&'o SymbolDef>,
    position: BTreeMap<u32, u64>,
}

impl<'o> ThreadLocalDescriptors<'o> {
    fn of(obj: &'o CompiledObject) -> Self {
        let is_thread_local = |s: &&SymbolDef| s.kind == SymbolKind::TlsData;
        let symbols: Vec<_> = obj.symbols.iter().filter(is_thread_local).collect();
        Self {
            section: 0,
            position: symbols.iter().map(|s| s.id.0).zip(0..).collect(),
            symbols,
        }
    }

    fn place(&self, s: &SymbolDef, sec_i: usize, sections: &[MachoSection]) -> (u8, u64) {
        match self.position.get(&s.id.0) {
            Some(i) => {
                let offset = i * THREAD_LOCAL_DESCRIPTOR_SIZE;
                (
                    (self.section + 1) as u8,
                    sections[self.section].addr + offset,
                )
            }
            None => ((sec_i + 1) as u8, sections[sec_i].addr + s.offset),
        }
    }
}

/// The linker moves and drops data one object at a time, from each symbol that
/// is not an alternate entry up to the next one.
struct DataObjects {
    starts: BTreeMap<(u32, u64), SymbolId>,
    entries_within: BTreeSet<u32>,
}

impl DataObjects {
    fn of(obj: &CompiledObject) -> Self {
        let is_data = |s: &&SymbolDef| s.kind == SymbolKind::Data;
        let mut symbols: Vec<_> = obj.symbols.iter().filter(is_data).collect();
        symbols.sort_by_key(|s| (s.section.0, s.offset));
        let mut starts = BTreeMap::new();
        let mut entries_within = BTreeSet::new();
        let mut reached = (0, 0);
        for same_place in symbols.chunk_by(|a, b| (a.section, a.offset) == (b.section, b.offset)) {
            let place = (same_place[0].section.0, same_place[0].offset);
            if place < reached {
                entries_within.extend(same_place.iter().map(|s| s.id.0));
            } else {
                starts.insert(place, same_place[0].id);
            }
            let ends = same_place
                .iter()
                .map(|s| (place.0, s.offset.saturating_add(s.size)));
            reached = ends.fold(reached, Ord::max);
        }
        Self {
            starts,
            entries_within,
        }
    }

    fn description(&self, s: &SymbolDef) -> u16 {
        if self.entries_within.contains(&s.id.0) {
            N_ALT_ENTRY
        } else {
            0
        }
    }

    fn holding(&self, section: SectionId, offset: u64) -> Option<(SymbolId, u64)> {
        let (&(holder, start), &symbol) = self.starts.range(..=(section.0, offset)).next_back()?;
        (holder == section.0).then_some((symbol, offset - start))
    }
}

struct MachoSym {
    strx: u32,
    n_type: u8,
    n_sect: u8,
    n_desc: u16,
    n_value: u64,
}

fn encode_reloc_word(symbolnum: u32, pcrel: bool, length: u8, extern_flag: bool, rtype: u8) -> u32 {
    (symbolnum & 0x00FF_FFFF)
        | ((pcrel as u32) << 24)
        | (((length as u32) & 0x3) << 25)
        | ((extern_flag as u32) << 27)
        | (((rtype as u32) & 0xF) << 28)
}

fn add_string(strtab: &mut Vec<u8>, s: &str) -> Result<u32> {
    if s.as_bytes().contains(&0) {
        return Err("embedded NUL in Mach-O string table");
    }
    let idx = u32::try_from(strtab.len()).map_err(|_| "Mach-O string table overflow")?;
    strtab.extend_from_slice(s.as_bytes());
    strtab.push(0);
    Ok(idx)
}

/// Serialize a `codegen_core::CompiledArtifact` as 64-bit little-endian Mach-O
/// relocatable object bytes (`MH_OBJECT`) for Apple `ld64` / `lld` / `mold`.
pub fn emit_artifact_macho(artifact: &CompiledArtifact) -> Result<Vec<u8>> {
    validate_artifact_sections(artifact).map_err(|_| "invalid compiled artifact")?;
    emit_macho(&artifact.object)
}

/// Serialize a Darwin/iOS `CompiledObject` as 64-bit little-endian Mach-O `MH_OBJECT`.
pub fn emit_macho(obj: &CompiledObject) -> Result<Vec<u8>> {
    let t = obj.target;
    let (cputype, cpusubtype) = match (t.os, t.arch, t.abi) {
        (TargetOs::Darwin, TargetArch::X86_64, TargetAbi::SysV) => {
            (CPU_TYPE_X86_64, CPU_SUBTYPE_X86_64_ALL)
        }
        (TargetOs::Darwin | TargetOs::Ios, TargetArch::AArch64, TargetAbi::Aapcs64Darwin) => {
            (CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64_ALL)
        }
        _ => return Err("unsupported Mach-O target"),
    };
    if t.use_guard_pages || !obj.trap_sites.is_empty() {
        return Err("guard pages require runtime trap handling");
    }

    // Build sections in input order and assign sequential VM addresses.
    let mut sections: Vec<MachoSection> = Vec::with_capacity(obj.sections.len());
    let mut sec_map: BTreeMap<u32, usize> = BTreeMap::new();
    let mut vm_cursor: u64 = 0;

    for s in &obj.sections {
        let align_pow2 = log2_align(s.align)?;
        let align_bytes = s.align as usize;
        let is_bss = matches!(s.kind, SectionKind::Bss | SectionKind::TlsBss);
        if is_bss && !s.bytes.is_empty() {
            return Err("initialized BSS");
        }
        let (seg, sect, flags) = macho_sect_names(s.kind);
        let size = if is_bss {
            s.bss_size
        } else {
            s.bytes.len() as u64
        };
        let aligned_vm = if align_bytes > 1 {
            vm_cursor.next_multiple_of(align_bytes as u64)
        } else {
            vm_cursor
        };
        let idx = sections.len();
        if idx >= 255 {
            return Err("too many Mach-O sections");
        }
        sections.push(MachoSection {
            segname: fixed16(seg)?,
            sectname: fixed16(sect)?,
            flags,
            align_pow2,
            align_bytes,
            is_bss,
            addr: aligned_vm,
            size,
            file_offset: 0,
            data: s.bytes.clone(),
            relocs: Vec::new(),
        });
        if sec_map.insert(s.id.0, idx).is_some() {
            return Err("duplicate section ID");
        }
        vm_cursor = aligned_vm
            .checked_add(size)
            .ok_or("Mach-O VM address overflow")?;
    }

    let data_objects = DataObjects::of(obj);
    let mut descriptors = ThreadLocalDescriptors::of(obj);
    if !descriptors.symbols.is_empty() {
        if sections.len() >= 255 {
            return Err("too many Mach-O sections");
        }
        let addr = vm_cursor.next_multiple_of(8);
        let size = descriptors.symbols.len() as u64 * THREAD_LOCAL_DESCRIPTOR_SIZE;
        descriptors.section = sections.len();
        sections.push(MachoSection {
            segname: fixed16("__DATA")?,
            sectname: fixed16("__thread_vars")?,
            flags: S_THREAD_LOCAL_VARIABLES,
            align_pow2: 3,
            align_bytes: 8,
            is_bss: false,
            addr,
            size,
            file_offset: 0,
            data: vec![0; size as usize],
            relocs: Vec::new(),
        });
        vm_cursor = addr + size;
    }

    // String table starts with a leading NUL byte.
    let mut strtab: Vec<u8> = vec![0];
    let mut syms: Vec<MachoSym> = Vec::new();
    let mut local_sym_idx: BTreeMap<u32, u32> = BTreeMap::new();
    let mut extern_sym_idx: BTreeMap<u32, u32> = BTreeMap::new();

    // Mach-O LC_DYSYMTAB ordering:
    // 1) local defined symbols
    // 2) external defined symbols
    // 3) undefined external symbols
    let ilocalsym: u32 = 0;
    for s in obj
        .symbols
        .iter()
        .filter(|s| s.linkage == SymbolLinkage::Local)
    {
        let &sec_i = sec_map.get(&s.section.0).ok_or("unknown section")?;
        if s.offset
            .checked_add(s.size)
            .is_none_or(|end| end > sections[sec_i].size)
        {
            return Err("symbol outside section");
        }
        let prefixed = prefix_symbol(&s.name, t.symbol_prefix)?;
        let strx = add_string(&mut strtab, &prefixed)?;
        let sym_i = u32::try_from(syms.len()).map_err(|_| "too many symbols")?;
        let (n_sect, n_value) = descriptors.place(s, sec_i, &sections);
        syms.push(MachoSym {
            strx,
            n_type: N_SECT,
            n_sect,
            n_desc: data_objects.description(s),
            n_value,
        });
        if local_sym_idx.insert(s.id.0, sym_i).is_some() {
            return Err("duplicate symbol ID");
        }
    }
    let mut initial_values: BTreeMap<(u32, u64), u32> = BTreeMap::new();
    for s in &descriptors.symbols {
        initial_values.insert((s.section.0, 0), 0);
        initial_values.insert((s.section.0, s.offset), 0);
    }
    for (&(section, offset), symbol) in &mut initial_values {
        let &sec_i = sec_map.get(&section).ok_or("unknown section")?;
        *symbol = u32::try_from(syms.len()).map_err(|_| "too many symbols")?;
        let name = format!("__thread_initial_value_{sec_i}_{offset}");
        syms.push(MachoSym {
            strx: add_string(&mut strtab, &name)?,
            n_type: N_SECT,
            n_sect: (sec_i + 1) as u8,
            n_desc: if offset == 0 { 0 } else { N_ALT_ENTRY },
            n_value: sections[sec_i].addr + offset,
        });
    }
    let nlocalsym = syms.len() as u32;

    let iextdefsym = syms.len() as u32;
    for s in obj
        .symbols
        .iter()
        .filter(|s| s.linkage != SymbolLinkage::Local)
    {
        let &sec_i = sec_map.get(&s.section.0).ok_or("unknown section")?;
        if s.offset
            .checked_add(s.size)
            .is_none_or(|end| end > sections[sec_i].size)
        {
            return Err("symbol outside section");
        }
        let prefixed = prefix_symbol(&s.name, t.symbol_prefix)?;
        let strx = add_string(&mut strtab, &prefixed)?;
        let sym_i = u32::try_from(syms.len()).map_err(|_| "too many symbols")?;
        let (n_sect, n_value) = descriptors.place(s, sec_i, &sections);
        let weak = if s.linkage == SymbolLinkage::Weak {
            N_WEAK_DEF
        } else {
            0
        };
        let n_desc = weak | data_objects.description(s);
        syms.push(MachoSym {
            strx,
            n_type: N_SECT | N_EXT,
            n_sect,
            n_desc,
            n_value,
        });
        if local_sym_idx.insert(s.id.0, sym_i).is_some() {
            return Err("duplicate symbol ID");
        }
    }
    let nextdefsym = syms.len() as u32 - iextdefsym;

    let iundefsym = syms.len() as u32;
    for s in &obj.extern_symbols {
        let prefixed = prefix_symbol(&s.name, t.symbol_prefix)?;
        let strx = add_string(&mut strtab, &prefixed)?;
        let sym_i = u32::try_from(syms.len()).map_err(|_| "too many symbols")?;
        syms.push(MachoSym {
            strx,
            n_type: N_UNDF | N_EXT,
            n_sect: 0,
            n_desc: 0,
            n_value: 0,
        });
        if extern_sym_idx.insert(s.id.0, sym_i).is_some() {
            return Err("duplicate external ID");
        }
    }
    if !descriptors.symbols.is_empty() {
        let thunk = u32::try_from(syms.len()).map_err(|_| "too many symbols")?;
        syms.push(MachoSym {
            strx: add_string(&mut strtab, "__tlv_bootstrap")?,
            n_type: N_UNDF | N_EXT,
            n_sect: 0,
            n_desc: 0,
            n_value: 0,
        });
        let vars = &mut sections[descriptors.section];
        for (i, s) in descriptors.symbols.iter().enumerate() {
            let start = i * THREAD_LOCAL_DESCRIPTOR_SIZE as usize;
            for (at, symbol) in [
                (start, thunk),
                (start + 16, initial_values[&(s.section.0, s.offset)]),
            ] {
                let r_addr = i32::try_from(at).map_err(|_| "Mach-O relocation offset overflow")?;
                let word = encode_reloc_word(symbol, false, 3, true, ARM64_RELOC_UNSIGNED);
                vars.relocs.push((r_addr, word));
            }
        }
    }
    let nundefsym = syms.len() as u32 - iundefsym;

    // Encode relocations and implicit in-section addends.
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
        let r_addr = i32::try_from(r.offset).map_err(|_| "Mach-O relocation offset overflow")?;

        let (is_extern, target_num, target_sec_addr, extra_offset) = match r.target {
            RelocTarget::LocalSymbol(id) => {
                let &sym_i = local_sym_idx.get(&id.0).ok_or("unknown symbol")?;
                (true, sym_i, 0u64, 0u64)
            }
            RelocTarget::ExternSymbol(id) => {
                let &sym_i = extern_sym_idx.get(&id.0).ok_or("unknown external")?;
                (true, sym_i, 0u64, 0u64)
            }
            RelocTarget::SectionOffset {
                section: id,
                offset,
            } => match data_objects.holding(id, offset) {
                Some((symbol, offset_within)) => (true, local_sym_idx[&symbol.0], 0, offset_within),
                None => {
                    let &tsec_i = sec_map.get(&id.0).ok_or("unknown section")?;
                    // Non-extern Mach-O reloc stores 1-based target section ordinal.
                    (false, (tsec_i + 1) as u32, sections[tsec_i].addr, offset)
                }
            },
        };

        let total_addend = i128::from(extra_offset) + i128::from(r.addend);
        let site_vm = sections[sec_i].addr + r.offset;

        match (t.arch, r.kind) {
            (TargetArch::X86_64, RelocKind::Abs64) => {
                let val = if is_extern {
                    i64::try_from(total_addend).map_err(|_| "Mach-O addend overflow")? as u64
                } else {
                    let v = i128::from(target_sec_addr) + total_addend;
                    u64::try_from(v).map_err(|_| "Mach-O section relocation overflow")?
                };
                sections[sec_i].data[start..start + 8].copy_from_slice(&val.to_le_bytes());
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, false, 3, is_extern, X86_64_RELOC_UNSIGNED),
                ));
            }
            (TargetArch::X86_64, RelocKind::X64CallRel32) => {
                // Mach-O x86_64 PC-relative relocs implicitly subtract 4 (instruction end).
                // Our CompiledObject uses ELF-style addend (typically -4), so add +4 back.
                let disp = if is_extern {
                    i32::try_from(total_addend + 4).map_err(|_| "Mach-O branch addend overflow")?
                } else {
                    let v = i128::from(target_sec_addr) + total_addend - i128::from(site_vm);
                    i32::try_from(v).map_err(|_| "Mach-O local branch displacement overflow")?
                };
                sections[sec_i].data[start..start + 4].copy_from_slice(&disp.to_le_bytes());
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, true, 2, is_extern, X86_64_RELOC_BRANCH),
                ));
            }
            (TargetArch::X86_64, RelocKind::X64PcRel32) => {
                let disp = if is_extern {
                    i32::try_from(total_addend + 4).map_err(|_| "Mach-O signed addend overflow")?
                } else {
                    let v = i128::from(target_sec_addr) + total_addend - i128::from(site_vm);
                    i32::try_from(v).map_err(|_| "Mach-O local pcrel displacement overflow")?
                };
                sections[sec_i].data[start..start + 4].copy_from_slice(&disp.to_le_bytes());
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, true, 2, is_extern, X86_64_RELOC_SIGNED),
                ));
            }
            (TargetArch::X86_64, RelocKind::X64GotPcRel32) => {
                if !is_extern {
                    return Err("GOT relocation requires a symbol target");
                }
                let disp =
                    i32::try_from(total_addend + 4).map_err(|_| "Mach-O GOT addend overflow")?;
                sections[sec_i].data[start..start + 4].copy_from_slice(&disp.to_le_bytes());
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, true, 2, true, X86_64_RELOC_GOT_LOAD),
                ));
            }
            (TargetArch::AArch64, RelocKind::Abs64) => {
                let val = if is_extern {
                    i64::try_from(total_addend).map_err(|_| "Mach-O addend overflow")? as u64
                } else {
                    let v = i128::from(target_sec_addr) + total_addend;
                    u64::try_from(v).map_err(|_| "Mach-O section relocation overflow")?
                };
                sections[sec_i].data[start..start + 8].copy_from_slice(&val.to_le_bytes());
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, false, 3, is_extern, ARM64_RELOC_UNSIGNED),
                ));
            }
            (TargetArch::AArch64, RelocKind::Arm64Call26) => {
                let top = sections[sec_i].data[start + 3] >> 2;
                if top != 0b100101 && top != 0b000101 {
                    return Err("expected B or BL at branch relocation");
                }
                if total_addend != 0 {
                    let add24 = encode_arm64_addend(total_addend)?;
                    sections[sec_i].relocs.push((
                        r_addr,
                        encode_reloc_word(add24, false, 2, false, ARM64_RELOC_ADDEND),
                    ));
                }
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, true, 2, is_extern, ARM64_RELOC_BRANCH26),
                ));
            }
            (TargetArch::AArch64, RelocKind::Arm64AdrpPage21) => {
                if total_addend != 0 {
                    let add24 = encode_arm64_addend(total_addend)?;
                    sections[sec_i].relocs.push((
                        r_addr,
                        encode_reloc_word(add24, false, 2, false, ARM64_RELOC_ADDEND),
                    ));
                }
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, true, 2, is_extern, ARM64_RELOC_PAGE21),
                ));
            }
            (TargetArch::AArch64, RelocKind::Arm64AddPageOff12)
            | (TargetArch::AArch64, RelocKind::Arm64LdStPageOff12 { .. }) => {
                if let RelocKind::Arm64LdStPageOff12 { shift } = r.kind {
                    if shift > 4 {
                        return Err("invalid load/store shift");
                    }
                }
                if total_addend != 0 {
                    let add24 = encode_arm64_addend(total_addend)?;
                    sections[sec_i].relocs.push((
                        r_addr,
                        encode_reloc_word(add24, false, 2, false, ARM64_RELOC_ADDEND),
                    ));
                }
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, false, 2, is_extern, ARM64_RELOC_PAGEOFF12),
                ));
            }
            (TargetArch::AArch64, RelocKind::Arm64GotAdrpPage21) => {
                if !is_extern || total_addend != 0 {
                    return Err("ARM64 GOT relocation requires symbol with zero addend");
                }
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, true, 2, true, ARM64_RELOC_GOT_LOAD_PAGE21),
                ));
            }
            (TargetArch::AArch64, RelocKind::Arm64GotLdPageOff12) => {
                if !is_extern || total_addend != 0 {
                    return Err("ARM64 GOT relocation requires symbol with zero addend");
                }
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, false, 2, true, ARM64_RELOC_GOT_LOAD_PAGEOFF12),
                ));
            }
            (TargetArch::AArch64, RelocKind::Arm64TlvpAdrpPage21)
            | (TargetArch::AArch64, RelocKind::Arm64TlvpLdPageOff12) => {
                if !is_extern || total_addend != 0 {
                    return Err("ARM64 TLV relocation requires symbol with zero addend");
                }
                let is_page = r.kind == RelocKind::Arm64TlvpAdrpPage21;
                let kind = if is_page {
                    ARM64_RELOC_TLVP_LOAD_PAGE21
                } else {
                    ARM64_RELOC_TLVP_LOAD_PAGEOFF12
                };
                sections[sec_i].relocs.push((
                    r_addr,
                    encode_reloc_word(target_num, is_page, 2, true, kind),
                ));
            }
            _ => return Err("relocation incompatible with target"),
        }
    }

    // Compute file layout.
    let seg_cmd_size = SEGMENT_COMMAND_64_SIZE + sections.len() * SECTION_64_SIZE;
    let sizeofcmds = seg_cmd_size + BUILD_VERSION_CMD_SIZE + SYMTAB_CMD_SIZE + DYSYMTAB_CMD_SIZE;
    let ncmds: u32 = 4;

    let max_align = sections
        .iter()
        .filter(|s| !s.is_bss)
        .map(|s| s.align_bytes)
        .max()
        .unwrap_or(1);
    let mut file_cursor = align_up(MACH_HEADER_64_SIZE + sizeofcmds, max_align);
    let fileoff_start = file_cursor;
    for sec in &mut sections {
        if !sec.is_bss {
            let off = fileoff_start + (sec.addr as usize);
            sec.file_offset = u32::try_from(off).map_err(|_| "Mach-O file offset overflow")?;
            file_cursor = off + sec.data.len();
        }
    }
    let seg_filesize = (file_cursor - fileoff_start) as u64;

    // Relocations come after section data (4-byte aligned).
    file_cursor = align_up(file_cursor, 4);
    let mut reloc_offsets: Vec<u32> = Vec::with_capacity(sections.len());
    for sec in &sections {
        if sec.relocs.is_empty() {
            reloc_offsets.push(0);
        } else {
            let off = u32::try_from(file_cursor).map_err(|_| "Mach-O reloc offset overflow")?;
            reloc_offsets.push(off);
            file_cursor += sec.relocs.len() * RELOC_ENTRY_SIZE;
        }
    }

    // Symbol table (8-byte aligned) followed by string table.
    file_cursor = align_up(file_cursor, 8);
    let symoff = u32::try_from(file_cursor).map_err(|_| "Mach-O symtab offset overflow")?;
    file_cursor += syms.len() * NLIST_64_SIZE;
    let stroff = u32::try_from(file_cursor).map_err(|_| "Mach-O strtab offset overflow")?;
    let strsize = u32::try_from(strtab.len()).map_err(|_| "Mach-O strtab size overflow")?;
    file_cursor += strtab.len();

    let mut out = Vec::with_capacity(file_cursor);

    // 1. mach_header_64 (32 bytes)
    out.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
    out.extend_from_slice(&cputype.to_le_bytes());
    out.extend_from_slice(&cpusubtype.to_le_bytes());
    out.extend_from_slice(&MH_OBJECT.to_le_bytes());
    out.extend_from_slice(&ncmds.to_le_bytes());
    out.extend_from_slice(&(sizeofcmds as u32).to_le_bytes());
    out.extend_from_slice(&MH_SUBSECTIONS_VIA_SYMBOLS.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved

    // 2. LC_SEGMENT_64 (anonymous segment for MH_OBJECT)
    out.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
    out.extend_from_slice(&(seg_cmd_size as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 16]); // segname = ""
    out.extend_from_slice(&0u64.to_le_bytes()); // vmaddr
    out.extend_from_slice(&vm_cursor.to_le_bytes()); // vmsize
    out.extend_from_slice(&(fileoff_start as u64).to_le_bytes()); // fileoff
    out.extend_from_slice(&seg_filesize.to_le_bytes()); // filesize
    out.extend_from_slice(&7u32.to_le_bytes()); // maxprot = RWX
    out.extend_from_slice(&7u32.to_le_bytes()); // initprot = RWX
    out.extend_from_slice(&(sections.len() as u32).to_le_bytes()); // nsects
    out.extend_from_slice(&0u32.to_le_bytes()); // flags

    for (sec, &reloff) in sections.iter().zip(&reloc_offsets) {
        out.extend_from_slice(&sec.sectname);
        out.extend_from_slice(&sec.segname);
        out.extend_from_slice(&sec.addr.to_le_bytes());
        out.extend_from_slice(&sec.size.to_le_bytes());
        out.extend_from_slice(&sec.file_offset.to_le_bytes());
        out.extend_from_slice(&sec.align_pow2.to_le_bytes());
        out.extend_from_slice(&reloff.to_le_bytes());
        out.extend_from_slice(&(sec.relocs.len() as u32).to_le_bytes());
        out.extend_from_slice(&sec.flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved1
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved2
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved3
    }

    // 3. LC_BUILD_VERSION (24 bytes)
    let (platform, minos, sdk): (u32, u32, u32) = match t.os {
        TargetOs::Ios => (PLATFORM_IOS, 15 << 16, 15 << 16),
        _ => (PLATFORM_MACOS, 12 << 16, 12 << 16),
    };
    out.extend_from_slice(&LC_BUILD_VERSION.to_le_bytes());
    out.extend_from_slice(&(BUILD_VERSION_CMD_SIZE as u32).to_le_bytes());
    out.extend_from_slice(&platform.to_le_bytes());
    out.extend_from_slice(&minos.to_le_bytes());
    out.extend_from_slice(&sdk.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // ntools

    // 4. LC_SYMTAB (24 bytes)
    out.extend_from_slice(&LC_SYMTAB.to_le_bytes());
    out.extend_from_slice(&(SYMTAB_CMD_SIZE as u32).to_le_bytes());
    out.extend_from_slice(&symoff.to_le_bytes());
    out.extend_from_slice(&(syms.len() as u32).to_le_bytes());
    out.extend_from_slice(&stroff.to_le_bytes());
    out.extend_from_slice(&strsize.to_le_bytes());

    // 5. LC_DYSYMTAB (80 bytes)
    out.extend_from_slice(&LC_DYSYMTAB.to_le_bytes());
    out.extend_from_slice(&(DYSYMTAB_CMD_SIZE as u32).to_le_bytes());
    out.extend_from_slice(&ilocalsym.to_le_bytes());
    out.extend_from_slice(&nlocalsym.to_le_bytes());
    out.extend_from_slice(&iextdefsym.to_le_bytes());
    out.extend_from_slice(&nextdefsym.to_le_bytes());
    out.extend_from_slice(&iundefsym.to_le_bytes());
    out.extend_from_slice(&nundefsym.to_le_bytes());
    out.resize(out.len() + 12 * 4, 0); // remaining 12 u32 fields = 0

    // 6. Section payloads
    for sec in &sections {
        if !sec.is_bss {
            out.resize(sec.file_offset as usize, 0);
            out.extend_from_slice(&sec.data);
        }
    }

    // 7. Relocations (Mach-O ld64 expects ARM64_RELOC_ADDEND immediately before its paired reloc;
    // since we pushed ADDEND then paired reloc in forward order, write them in reverse or forward?
    // Mach-O reloc arrays are read in forward order by ld64/lld/mold: ADDEND precedes target reloc.)
    for (sec, &reloff) in sections.iter().zip(&reloc_offsets) {
        if !sec.relocs.is_empty() {
            out.resize(reloff as usize, 0);
            for &(r_addr, r_word) in &sec.relocs {
                out.extend_from_slice(&r_addr.to_le_bytes());
                out.extend_from_slice(&r_word.to_le_bytes());
            }
        }
    }

    // 8. Symbol table (nlist_64)
    out.resize(symoff as usize, 0);
    for sym in &syms {
        out.extend_from_slice(&sym.strx.to_le_bytes());
        out.push(sym.n_type);
        out.push(sym.n_sect);
        out.extend_from_slice(&sym.n_desc.to_le_bytes());
        out.extend_from_slice(&sym.n_value.to_le_bytes());
    }

    // 9. String table
    out.resize(stroff as usize, 0);
    out.extend_from_slice(&strtab);

    Ok(out)
}

fn encode_arm64_addend(addend: i128) -> Result<u32> {
    if !(-(1 << 23)..(1 << 23)).contains(&addend) {
        return Err("Mach-O ARM64 addend out of 24-bit signed range");
    }
    Ok((addend as i32 as u32) & 0x00FF_FFFF)
}
