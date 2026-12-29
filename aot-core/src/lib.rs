//! Multi-format relocatable object writer (ELF64, Mach-O 64, PE/COFF 64).
//! Target selection is independent of the host.
#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;
use alloc::{collections::BTreeMap, format, vec, vec::Vec};
use codegen_core::*;

mod coff;
mod macho;

pub use coff::{emit_artifact_coff, emit_coff};
pub use macho::{emit_artifact_macho, emit_macho};

pub(crate) type Result<T> = core::result::Result<T, &'static str>;

/// Object file format selected by target OS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectFormat {
    Elf,
    MachO,
    Coff,
}

/// Determine the native object format for a `TargetSpec`.
pub fn format_for_target(target: TargetSpec) -> Result<ObjectFormat> {
    match target.os {
        TargetOs::Linux => Ok(ObjectFormat::Elf),
        TargetOs::Darwin | TargetOs::Ios => Ok(ObjectFormat::MachO),
        TargetOs::Windows => Ok(ObjectFormat::Coff),
        _ => Err("unsupported object target OS"),
    }
}

/// Serialize a `codegen_core::CompiledObject` into its target-native relocatable object format
/// (ELF64 for Linux, Mach-O 64 for Darwin/iOS, PE/COFF 64 for Windows).
pub fn emit_object(obj: &CompiledObject) -> Result<Vec<u8>> {
    match format_for_target(obj.target)? {
        ObjectFormat::Elf => emit_elf(obj),
        ObjectFormat::MachO => emit_macho(obj),
        ObjectFormat::Coff => emit_coff(obj),
    }
}

/// Serialize a `codegen_core::CompiledArtifact` into its target-native relocatable object format
/// after validating artifact section invariants.
pub fn emit_artifact_object(artifact: &CompiledArtifact) -> Result<Vec<u8>> {
    validate_artifact_sections(artifact).map_err(|_| "invalid compiled artifact")?;
    emit_object(&artifact.object)
}
const HEADER: usize = 64;
const SYM_SIZE: usize = 24;
const RELA_SIZE: u64 = 24;

#[derive(Default)]
struct Section {
    name: u32,
    ty: u32,
    flags: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
}

impl Section {
    fn write(&self, out: &mut Vec<u8>) {
        out.extend(self.name.to_le_bytes());
        out.extend(self.ty.to_le_bytes());
        out.extend(self.flags.to_le_bytes());
        out.extend(0u64.to_le_bytes()); // sh_addr
        out.extend(self.offset.to_le_bytes());
        out.extend(self.size.to_le_bytes());
        out.extend(self.link.to_le_bytes());
        out.extend(self.info.to_le_bytes());
        out.extend(self.align.to_le_bytes());
        out.extend(self.entsize.to_le_bytes());
    }
}

fn pad(out: &mut Vec<u8>, align: usize) {
    out.resize(out.len().next_multiple_of(align), 0);
}

const SHN_LORESERVE: u32 = 0xff00;
const SHN_XINDEX: u16 = 0xffff;

struct Elf {
    out: Vec<u8>,
    sections: Vec<Section>,
    strings: Vec<u8>,
    symbols: Vec<u8>,
    sym_shndx: Vec<u32>,
    has_xindex: bool,
}
impl Elf {
    fn string(&mut self, name: &str) -> Result<u32> {
        if name.is_empty() {
            return Ok(0);
        }
        if name.as_bytes().contains(&0) {
            return Err("embedded NUL in ELF name");
        }
        let index = self.strings.len();
        self.strings.extend(name.as_bytes());
        self.strings.push(0);
        u32::try_from(index).map_err(|_| "ELF string table overflow")
    }
    fn section(&mut self, name: &str, mut header: Section, data: &[u8]) -> Result<u32> {
        let index = u32::try_from(self.sections.len()).map_err(|_| "ELF section count overflow")?;
        header.name = self.string(name)?;
        if header.ty != 8 {
            // SHT_NOBITS consumes no file space
            pad(&mut self.out, header.align as usize);
            header.size = data.len() as u64;
            self.out.extend(data);
            header.offset = (self.out.len() - data.len()) as u64;
        } else {
            header.offset = (self.out.len() as u64).next_multiple_of(header.align);
        }
        self.sections.push(header);
        Ok(index)
    }
    fn symbol(&mut self, name: &str, info: u8, section: u32, value: u64, size: u64) -> Result<u32> {
        let index = u32::try_from(self.symbols.len() / SYM_SIZE).map_err(|_| "too many symbols")?;
        let name = self.string(name)?;
        let shndx = if section >= SHN_LORESERVE {
            self.has_xindex = true;
            SHN_XINDEX
        } else {
            section as u16
        };
        self.symbols.extend(name.to_le_bytes());
        self.symbols.extend([info, 0]);
        self.symbols.extend(shndx.to_le_bytes());
        self.symbols.extend(value.to_le_bytes());
        self.symbols.extend(size.to_le_bytes());
        self.sym_shndx.push(section);
        Ok(index)
    }
    fn finish(mut self, machine: u16, symtab: u32) -> Result<Vec<u8>> {
        if self.has_xindex {
            let mut shndx_bytes = Vec::with_capacity(self.sym_shndx.len() * 4);
            for &idx in &self.sym_shndx {
                shndx_bytes.extend(idx.to_le_bytes());
            }
            self.section(
                ".symtab_shndx",
                Section {
                    ty: 18, // SHT_SYMTAB_SHNDX
                    link: symtab,
                    align: 4,
                    entsize: 4,
                    ..Default::default()
                },
                &shndx_bytes,
            )?;
        }
        // One SHT_STRTAB serves both symbol names and section names.
        let name = self.string(".strtab")?;
        self.sections[symtab as usize].link = self.sections.len() as u32;
        let strings = core::mem::take(&mut self.strings);
        let strtab = self.section(
            "",
            Section {
                ty: 3,
                align: 1,
                ..Default::default()
            },
            &strings,
        )?;
        self.sections[strtab as usize].name = name;
        pad(&mut self.out, 8);
        let shoff = self.out.len() as u64;
        let shnum_total = self.sections.len() as u32;
        let (e_shnum, e_shstrndx) = if shnum_total >= SHN_LORESERVE {
            self.sections[0].size = u64::from(shnum_total);
            self.sections[0].link = strtab;
            (0u16, SHN_XINDEX)
        } else if strtab >= SHN_LORESERVE {
            self.sections[0].link = strtab;
            (shnum_total as u16, SHN_XINDEX)
        } else {
            (shnum_total as u16, strtab as u16)
        };
        let h = &mut self.out[..HEADER];
        h[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        h[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        h[18..20].copy_from_slice(&machine.to_le_bytes());
        h[20..24].copy_from_slice(&1u32.to_le_bytes());
        h[40..48].copy_from_slice(&shoff.to_le_bytes());
        h[52..54].copy_from_slice(&(HEADER as u16).to_le_bytes());
        h[58..60].copy_from_slice(&64u16.to_le_bytes());
        h[60..62].copy_from_slice(&e_shnum.to_le_bytes());
        h[62..64].copy_from_slice(&e_shstrndx.to_le_bytes());
        for section in self.sections {
            section.write(&mut self.out)
        }
        Ok(self.out)
    }
}

fn reloc_type(arch: TargetArch, kind: RelocKind, site: &[u8]) -> Result<u32> {
    use RelocKind::*;
    use TargetArch::*;
    Ok(match (arch, kind) {
        (X86_64, Abs64) => 1,
        (X86_64, X64CallRel32) => 4, // PLT32
        (X86_64, X64PcRel32) => 2,
        (X86_64, X64GotPcRel32) => 42, // REX_GOTPCRELX
        (X86_64, X64GotTpOff32) => 22, // R_X86_64_GOTTPOFF
        (X86_64, X64TpOff32) => 23,    // R_X86_64_TPOFF32
        (AArch64, Abs64) => 257,
        (AArch64, Arm64Call26) => match site[3] >> 2 {
            0b100101 => 283, // BL: CALL26
            0b000101 => 282, // B: JUMP26
            _ => return Err("expected B or BL at branch relocation"),
        },
        (AArch64, Arm64AdrpPage21) => 275,
        (AArch64, Arm64AddPageOff12) => 277,
        (AArch64, Arm64LdStPageOff12 { shift }) => *[278, 284, 285, 286, 299]
            .get(shift as usize)
            .ok_or("invalid load/store shift")?,
        (AArch64, Arm64GotAdrpPage21) => 311,
        (AArch64, Arm64GotLdPageOff12) => 312,
        (AArch64, Arm64TlsIeAdrpPage21) => 541, // R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21
        (AArch64, Arm64TlsIeLdPageOff12) => 542, // R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC
        _ => return Err("relocation incompatible with target"),
    })
}

/// Serialize a `codegen_core::CompiledArtifact` as little-endian ELF64 bytes
/// for `ld` or `lld`.
pub fn emit_artifact_elf(artifact: &CompiledArtifact) -> Result<Vec<u8>> {
    validate_artifact_sections(artifact).map_err(|_| "invalid compiled artifact")?;
    emit_elf(&artifact.object)
}

/// Serialize a Linux CompiledObject as little-endian ELF64 bytes for ld or lld.
/// IDs need not be dense. External references remain undefined until link time.
pub fn emit_elf(obj: &CompiledObject) -> Result<Vec<u8>> {
    let t = obj.target;
    let machine = match (t.os, t.arch, t.abi) {
        (TargetOs::Linux, TargetArch::X86_64, TargetAbi::SysV) => 62,
        (TargetOs::Linux, TargetArch::AArch64, TargetAbi::Aapcs64Linux) => 183,
        _ => return Err("unsupported ELF target"),
    };
    if t.use_guard_pages || !obj.trap_sites.is_empty() {
        return Err("guard pages require runtime trap handling");
    }
    let mut elf = Elf {
        out: vec![0; HEADER],
        sections: vec![Section::default()],
        strings: vec![0],
        symbols: vec![0; SYM_SIZE],
        sym_shndx: vec![0],
        has_xindex: false,
    };
    let mut sections = BTreeMap::new();
    for s in &obj.sections {
        if !s.align.is_power_of_two() {
            return Err("invalid section alignment");
        }
        let (ty, flags) = match s.kind {
            SectionKind::Text => (1, 6),
            SectionKind::Rodata => (1, 2),
            SectionKind::Data => (1, 3),
            SectionKind::Bss => {
                if !s.bytes.is_empty() {
                    return Err("initialized BSS");
                }
                (8, 3)
            }
            SectionKind::TlsData => (1, 0x403), // SHT_PROGBITS, SHF_WRITE | SHF_ALLOC | SHF_TLS
            SectionKind::TlsBss => {
                if !s.bytes.is_empty() {
                    return Err("initialized TBSS");
                }
                (8, 0x403) // SHT_NOBITS, SHF_WRITE | SHF_ALLOC | SHF_TLS
            }
        };
        let idx = elf.section(
            &s.name,
            Section {
                ty,
                flags,
                align: s.align.into(),
                size: s.bss_size,
                ..Default::default()
            },
            &s.bytes,
        )?;
        let symbol = elf.symbol("", 3, idx, 0, 0)?; // STT_SECTION
        if sections.insert(s.id.0, (idx, symbol, s)).is_some() {
            return Err("duplicate section ID");
        }
    }
    elf.section(
        ".note.GNU-stack",
        Section {
            ty: 1,
            align: 1,
            ..Default::default()
        },
        &[],
    )?;
    let section = |id: SectionId| sections.get(&id.0).copied().ok_or("unknown section");
    let mut defs = BTreeMap::new();
    let mut imports = BTreeMap::new();
    // ELF sh_info is the index of the first non-local symbol.
    let mut first_global = 1 + sections.len() as u32;
    for local in [true, false] {
        for s in obj
            .symbols
            .iter()
            .filter(|s| (s.linkage == SymbolLinkage::Local) == local)
        {
            let (idx, _, _) = section(s.section)?;
            if s.offset
                .checked_add(s.size)
                .is_none_or(|end| end > elf.sections[idx as usize].size)
            {
                return Err("symbol outside section");
            }
            let bind = match s.linkage {
                SymbolLinkage::Local => {
                    first_global += 1;
                    0
                }
                SymbolLinkage::Global => 1,
                SymbolLinkage::Weak => 2,
            };
            let ty = match s.kind {
                SymbolKind::Function => 2,                     // STT_FUNC
                SymbolKind::TlsData => 6,                      // STT_TLS
                SymbolKind::Data | SymbolKind::ConstPool => 1, // STT_OBJECT
            };
            let sym = elf.symbol(&s.name, bind << 4 | ty, idx, s.offset, s.size)?;
            if defs.insert(s.id.0, sym).is_some() {
                return Err("duplicate symbol ID");
            }
        }
    }
    for s in &obj.extern_symbols {
        let info = match s.kind {
            ExternSymbolKind::Data => 0x11,    // STB_GLOBAL | STT_OBJECT
            ExternSymbolKind::TlsData => 0x16, // STB_GLOBAL | STT_TLS
            ExternSymbolKind::Function | ExternSymbolKind::RuntimeHelper(_) => 0x12, // STB_GLOBAL | STT_FUNC
        };
        let sym = elf.symbol(&s.name, info, 0, 0, 0)?;
        if imports.insert(s.id.0, sym).is_some() {
            return Err("duplicate external ID");
        }
    }
    let symbols = core::mem::take(&mut elf.symbols);
    let symtab = elf.section(
        ".symtab",
        Section {
            ty: 2,
            align: 8,
            info: first_global,
            entsize: SYM_SIZE as u64,
            ..Default::default()
        },
        &symbols,
    )?;
    let mut groups = BTreeMap::new();
    for r in &obj.relocations {
        let (idx, _, s) = section(r.section)?;
        let width = if r.kind == RelocKind::Abs64 { 8 } else { 4 };
        let start = usize::try_from(r.offset).map_err(|_| "invalid relocation offset")?;
        let site = s
            .bytes
            .get(start..)
            .and_then(|b| b.get(..width))
            .ok_or("relocation outside section")?;
        let ty = reloc_type(t.arch, r.kind, site)?;
        let (sym, extra) = match r.target {
            RelocTarget::LocalSymbol(id) => (*defs.get(&id.0).ok_or("unknown symbol")?, 0),
            RelocTarget::ExternSymbol(id) => (*imports.get(&id.0).ok_or("unknown external")?, 0),
            RelocTarget::SectionOffset {
                section: id,
                offset,
            } => (section(id)?.1, offset),
        };
        let addend = i64::try_from(i128::from(extra) + i128::from(r.addend))
            .map_err(|_| "RELA addend overflow")?;
        let (_, data) = groups
            .entry(idx)
            .or_insert_with(|| (&s.name, Vec::<u8>::new()));
        data.extend(r.offset.to_le_bytes());
        data.extend(ty.to_le_bytes());
        data.extend(sym.to_le_bytes());
        data.extend(addend.to_le_bytes());
    }
    for (idx, (name, data)) in groups {
        elf.section(
            &format!(".rela{name}"),
            Section {
                ty: 4,
                flags: 0x40,
                link: symtab,
                info: idx,
                align: 8,
                entsize: RELA_SIZE,
                ..Default::default()
            },
            &data,
        )?;
    }
    elf.finish(machine, symtab)
}

#[cfg(test)]
mod tests {
    use super::*;
    use RelocKind::*;
    use TargetArch::*;
    #[test]
    fn instruction_relocations() {
        for (kind, expected) in [(X64CallRel32, 4), (X64PcRel32, 2), (X64GotPcRel32, 42)] {
            assert_eq!(reloc_type(X86_64, kind, &[0; 4]), Ok(expected));
        }
        for (kind, expected) in [
            (Arm64AdrpPage21, 275),
            (Arm64AddPageOff12, 277),
            (Arm64GotAdrpPage21, 311),
            (Arm64GotLdPageOff12, 312),
        ] {
            assert_eq!(reloc_type(AArch64, kind, &[0; 4]), Ok(expected));
        }
        for (shift, expected) in (0..5).zip([278, 284, 285, 286, 299]) {
            assert_eq!(
                reloc_type(AArch64, Arm64LdStPageOff12 { shift }, &[0; 4]),
                Ok(expected)
            );
        }
        assert!(reloc_type(AArch64, Arm64LdStPageOff12 { shift: 5 }, &[0; 4]).is_err());
        for (op, expected) in [(0x94, 283), (0x14, 282)] {
            assert_eq!(
                reloc_type(AArch64, Arm64Call26, &[0, 0, 0, op]),
                Ok(expected)
            );
        }
    }

    #[test]
    fn emits_multiple_function_and_data_sections() {
        let obj = CompiledObject {
            target: TargetSpec::linux_x86_64_native(),
            sections: vec![
                SectionData {
                    id: SectionId(0),
                    kind: SectionKind::Text,
                    name: ".text.live_fn".into(),
                    align: 16,
                    bytes: vec![0xC3],
                    bss_size: 0,
                },
                SectionData {
                    id: SectionId(1),
                    kind: SectionKind::Text,
                    name: ".text.dead_fn".into(),
                    align: 16,
                    bytes: vec![0xC3],
                    bss_size: 0,
                },
                SectionData {
                    id: SectionId(2),
                    kind: SectionKind::Data,
                    name: ".data.dead_obj".into(),
                    align: 8,
                    bytes: vec![1, 2, 3, 4, 5, 6, 7, 8],
                    bss_size: 0,
                },
            ],
            symbols: vec![
                SymbolDef {
                    id: SymbolId(0),
                    name: "live_fn".into(),
                    section: SectionId(0),
                    offset: 0,
                    size: 1,
                    linkage: SymbolLinkage::Global,
                    kind: SymbolKind::Function,
                },
                SymbolDef {
                    id: SymbolId(1),
                    name: "dead_fn".into(),
                    section: SectionId(1),
                    offset: 0,
                    size: 1,
                    linkage: SymbolLinkage::Global,
                    kind: SymbolKind::Function,
                },
                SymbolDef {
                    id: SymbolId(2),
                    name: "dead_obj".into(),
                    section: SectionId(2),
                    offset: 0,
                    size: 8,
                    linkage: SymbolLinkage::Global,
                    kind: SymbolKind::Data,
                },
            ],
            extern_symbols: vec![],
            relocations: vec![],
            trap_sites: vec![],
        };
        let elf = emit_elf(&obj).expect("emit_elf");
        assert_eq!(&elf[..4], b"\x7fELF");
        assert!(elf
            .windows(b".text.live_fn".len())
            .any(|w| w == b".text.live_fn"));
        assert!(elf
            .windows(b".text.dead_fn".len())
            .any(|w| w == b".text.dead_fn"));
        assert!(elf
            .windows(b".data.dead_obj".len())
            .any(|w| w == b".data.dead_obj"));
    }
}
