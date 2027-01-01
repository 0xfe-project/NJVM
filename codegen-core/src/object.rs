//! Compiled object output: raw sections, symbols, and abstract relocations (T0 §3.3-3.4).

use crate::collections;
use crate::target::TargetSpec;
use tracked_alloc::string::String;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SectionId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SymbolId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ExternSymbolId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SectionKind {
    /// Executable code section: ELF .text / Mach-O __TEXT,__text
    Text,
    /// Read-only constant section: ELF .rodata / Mach-O __TEXT,__const
    Rodata,
    /// Writable initialized data section: ELF .data / Mach-O __DATA,__data
    Data,
    /// Zero-initialized data section: ELF .bss / Mach-O __DATA,__bss
    Bss,
    /// Thread-local initialized data section: ELF .tdata
    TlsData,
    /// Thread-local zero-initialized data section: ELF .tbss
    TlsBss,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SectionData {
    pub id: SectionId,
    pub kind: SectionKind,
    /// Logical section name (e.g. ".text", ".rodata", ".data", ".bss").
    pub name: String,
    /// Power-of-two byte alignment (>= 1; Text >= 16, V128 Rodata >= 16).
    pub align: u32,
    /// Raw section bytes (empty when kind == SectionKind::Bss).
    pub bytes: collections::Vec<u8>,
    /// Size in bytes when kind == SectionKind::Bss.
    pub bss_size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SymbolLinkage {
    Local,
    Global,
    Weak,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SymbolKind {
    Function,
    Data,
    TlsData,
    ConstPool,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SymbolDef {
    pub id: SymbolId,
    /// Logical unprefixed symbol name (e.g. "main", "foo").
    pub name: String,
    pub section: SectionId,
    pub offset: u64,
    pub size: u64,
    pub linkage: SymbolLinkage,
    pub kind: SymbolKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RuntimeHelperKind {
    RaiseTrap,
    BoundsTrap,
    RuntimeCallEntry,
    PreservedEntry,
    MemoryFillEntry,
    MemoryCopyEntry,
    Memset,
    Memmove,
}

impl RuntimeHelperKind {
    pub const fn symbol_name(self) -> &'static str {
        match self {
            Self::RaiseTrap => "__codegen_raise_trap",
            Self::BoundsTrap => "__codegen_bounds_trap",
            Self::RuntimeCallEntry => "__codegen_runtime_call_entry",
            Self::PreservedEntry => "__codegen_preserved_entry",
            Self::MemoryFillEntry => "__codegen_memory_fill_entry",
            Self::MemoryCopyEntry => "__codegen_memory_copy_entry",
            Self::Memset => "memset",
            Self::Memmove => "memmove",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ExternSymbolKind {
    Function,
    Data,
    TlsData,
    RuntimeHelper(RuntimeHelperKind),
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExternSymbol {
    pub id: ExternSymbolId,
    /// Logical unprefixed external symbol name (e.g. "printf", "memset", "__aot_trap").
    pub name: String,
    pub kind: ExternSymbolKind,
}

/// Populated only in Wasm JIT guard-page mode; empty for AOT / Native64 / Apple targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TrapSite {
    pub section: SectionId,
    pub faulting_offset: u64,
    pub handler_offset: u64,
    pub trap_code: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RelocTarget {
    LocalSymbol(SymbolId),
    ExternSymbol(ExternSymbolId),
    SectionOffset { section: SectionId, offset: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RelocKind {
    /// 64-bit absolute address write (.data / jump tables / function pointer tables).
    Abs64,
    /// x86_64 32-bit PC-relative direct call/jump (addend usually -4).
    X64CallRel32,
    /// x86_64 32-bit RIP-relative local data/const-pool addressing (addend usually -4).
    X64PcRel32,
    /// x86_64 32-bit RIP-relative GOT slot load for ExternGlobal / PIC extern symbols.
    X64GotPcRel32,
    /// x86_64 32-bit RIP-relative Initial-Exec TLS GOT offset (R_X86_64_GOTTPOFF, addend -4).
    X64GotTpOff32,
    /// x86_64 32-bit Local-Exec TLS TP-relative immediate offset (R_X86_64_TPOFF32).
    X64TpOff32,
    /// ARM64 26-bit PC-relative branch call/jump (BL / B, range +-128 MiB).
    Arm64Call26,
    /// ARM64 ADRP: 21-bit PC-relative page address (local symbol/section).
    Arm64AdrpPage21,
    /// ARM64 ADD: 12-bit page offset (local symbol/section).
    Arm64AddPageOff12,
    /// ARM64 scaled LDR/STR: 12-bit page offset; shift in {0, 1, 2, 3, 4}.
    Arm64LdStPageOff12 {
        shift: u8,
    },
    /// ARM64 ADRP: 21-bit PC-relative GOT page address (extern symbol / ExternGlobal).
    Arm64GotAdrpPage21,
    /// ARM64 LDR Xd, [Xn, #off]: 12-bit scaled GOT page offset (8-byte extern symbol address).
    Arm64GotLdPageOff12,
    /// ARM64 ADRP: 21-bit PC-relative Initial-Exec TLS GOT page (R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21).
    Arm64TlsIeAdrpPage21,
    /// ARM64 LDR Xd, [Xn, #off]: 12-bit scaled Initial-Exec TLS GOT page offset (R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC).
    Arm64TlsIeLdPageOff12,
    Arm64TlvpAdrpPage21,
    Arm64TlvpLdPageOff12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Relocation {
    pub section: SectionId,
    /// Byte offset inside the target section to patch.
    pub offset: u64,
    pub kind: RelocKind,
    pub target: RelocTarget,
    /// Explicit signed addend.
    pub addend: i64,
}

/// Frontend origin recorded in `ArtifactMetadata`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ArtifactFrontend {
    NjvmNative,
    Wasm,
}

/// Per-function metadata attached to a `CompiledArtifact`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FunctionMetadata {
    pub func_index: u32,
    pub symbol: SymbolId,
    pub name: String,
    pub text_offset: u64,
    pub text_size: u64,
    pub frame_bytes: u32,
    pub exported: bool,
    /// Offset of the internal (callee-direct) entry point relative to text_offset.
    #[serde(default)]
    pub internal_entry_offset: u64,
    /// Number of frame prefix slots (used by Wasm local-call dispatch metadata).
    #[serde(default)]
    pub frame_prefix_slots: u32,
    /// Offset of the body-local error handler relative to text_offset (for Wasm guard-page trap recovery).
    #[serde(default)]
    pub body_local_error_offset: u64,
}

/// Compiler metadata attached to every `CompiledArtifact`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactMetadata {
    pub frontend: ArtifactFrontend,
    pub optimization_level: crate::optimization::OptimizationLevel,
    pub functions: collections::Vec<FunctionMetadata>,
}

/// Unified compiled artifact produced by `codegen-core` and consumed by
/// `jit-core` (memory, symbol resolution, relocations, permissions, lifecycle)
/// and `aot-core` (ELF object serialization and native linking).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompiledArtifact {
    pub object: CompiledObject,
    pub metadata: ArtifactMetadata,
}

impl CompiledArtifact {
    pub fn target(&self) -> TargetSpec {
        self.object.target
    }

    pub fn sections(&self) -> &[SectionData] {
        &self.object.sections
    }

    pub fn symbols(&self) -> &[SymbolDef] {
        &self.object.symbols
    }

    pub fn extern_symbols(&self) -> &[ExternSymbol] {
        &self.object.extern_symbols
    }

    pub fn relocations(&self) -> &[Relocation] {
        &self.object.relocations
    }

    pub fn trap_sites(&self) -> &[TrapSite] {
        &self.object.trap_sites
    }

    pub fn find_symbol(&self, name: &str) -> Option<&SymbolDef> {
        self.object.symbols.iter().find(|s| s.name.as_str() == name)
    }

    /// Attach a static initialized data section (e.g. WCC `__wcc_data`) and
    /// rewrite any external symbol relocations naming `bind_extern_name` to
    /// point at that section's offset 0.
    pub fn attach_data_section(
        &mut self,
        name: &str,
        align: u32,
        bytes: collections::Vec<u8>,
        bind_extern_name: Option<&str>,
    ) -> SectionId {
        let bindings = bind_extern_name.map(|s| (s, 0u64));
        self.attach_section(
            name,
            SectionKind::Data,
            align,
            bytes,
            0,
            bindings.as_slice(),
        )
    }

    /// Attach a static section (`Rodata`, `Data`, or `Bss`) and bind one or
    /// more external symbol names to offsets within that section.
    ///
    /// Relocations referencing bound external symbols are rewritten from GOT
    /// indirections to direct PC-relative local addressing (`LEA [rip+disp32]`
    /// on x86_64, `ADRP + ADD` on AArch64) so PIE, non-PIE, `ld.bfd`, `lld`,
    /// `mold`, `ld64`, and `jit-core` all resolve them without a GOT slot.
    pub fn attach_section(
        &mut self,
        name: &str,
        kind: SectionKind,
        align: u32,
        bytes: collections::Vec<u8>,
        bss_size: u64,
        bindings: &[(&str, u64)],
    ) -> SectionId {
        let next_id = self
            .object
            .sections
            .iter()
            .map(|s| s.id.0)
            .max()
            .map_or(0, |m| m + 1);
        let section = SectionId(next_id);
        let is_nobits = matches!(kind, SectionKind::Bss | SectionKind::TlsBss);
        let section_len = if is_nobits {
            bss_size
        } else {
            bytes.len() as u64
        };
        self.object.sections.push(SectionData {
            id: section,
            kind,
            name: String::from(name),
            align: align.max(1).next_power_of_two(),
            bytes: if is_nobits {
                collections::Vec::new()
            } else {
                bytes
            },
            bss_size: if is_nobits { bss_size } else { 0 },
        });

        let is_tls_sec = matches!(kind, SectionKind::TlsData | SectionKind::TlsBss);
        let use_local_sym = is_tls_sec
            || matches!(
                self.object.target.os,
                crate::target::TargetOs::Darwin | crate::target::TargetOs::Ios
            );

        for &(ext_name, offset) in bindings {
            let Some(i) = self
                .object
                .extern_symbols
                .iter()
                .position(|s| s.name.as_str() == ext_name)
            else {
                continue;
            };
            let ext_id = self.object.extern_symbols.remove(i).id;
            let new_target = if use_local_sym {
                let sym_id = SymbolId(
                    self.object
                        .symbols
                        .iter()
                        .map(|s| s.id.0)
                        .max()
                        .map_or(0, |m| m + 1),
                );
                self.object.symbols.push(SymbolDef {
                    id: sym_id,
                    name: String::from(ext_name),
                    section,
                    offset,
                    size: section_len.saturating_sub(offset),
                    linkage: SymbolLinkage::Local,
                    kind: if is_tls_sec {
                        SymbolKind::TlsData
                    } else {
                        SymbolKind::Data
                    },
                });
                RelocTarget::LocalSymbol(sym_id)
            } else {
                RelocTarget::SectionOffset { section, offset }
            };

            for r in &mut self.object.relocations {
                if r.target != RelocTarget::ExternSymbol(ext_id) {
                    continue;
                }
                r.target = new_target;
                // Relax GOT-slot loads into direct PC-relative address loads for
                // module-local static sections (compatible with ld.bfd/lld/mold/ld64
                // in both -pie and -no-pie, and avoids unnecessary GOT slots).
                match r.kind {
                    RelocKind::X64GotPcRel32 => {
                        if let Some(sec) =
                            self.object.sections.iter_mut().find(|s| s.id == r.section)
                        {
                            let off = r.offset as usize;
                            // REX.W (0x48/0x4C) + MOV (0x8B) + ModRM (0x05 | reg<<3) + disp32
                            if off >= 2 && sec.bytes.get(off - 2) == Some(&0x8B) {
                                sec.bytes[off - 2] = 0x8D; // MOV -> LEA
                                r.kind = RelocKind::X64PcRel32;
                            }
                        }
                    }
                    RelocKind::X64GotTpOff32 => {
                        // Keep Initial-Exec GOTTPOFF relocation (PIE-safe against local STT_TLS symbol;
                        // lld/ld.bfd automatically relax IE->LE when linking executables).
                    }
                    RelocKind::Arm64GotAdrpPage21 => {
                        r.kind = RelocKind::Arm64AdrpPage21;
                    }
                    RelocKind::Arm64GotLdPageOff12 => {
                        if let Some(sec) =
                            self.object.sections.iter_mut().find(|s| s.id == r.section)
                        {
                            let off = r.offset as usize;
                            if let Some(slot) = sec.bytes.get_mut(off..off + 4) {
                                let inst = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
                                // LDR Xt, [Xn, #imm] (0xF940_0000) -> ADD Xt, Xn, #imm (0x9100_0000)
                                if (inst & 0xFFC0_0000) == 0xF940_0000 {
                                    let add_inst = 0x9100_0000 | (inst & 0x0000_03FF);
                                    slot.copy_from_slice(&add_inst.to_le_bytes());
                                    r.kind = RelocKind::Arm64AddPageOff12;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        section
    }

    /// Attach many static sections at once and rewrite all matching external symbol
    /// relocations in a single O(S + R) pass instead of O(S * R).
    pub fn attach_sections_batch(
        &mut self,
        inputs: collections::Vec<crate::compile::StaticDataInput>,
    ) {
        use tracked_alloc::collections::BTreeMap;
        if inputs.is_empty() {
            return;
        }
        let mut next_sec_id = self
            .object
            .sections
            .iter()
            .map(|s| s.id.0)
            .max()
            .map_or(0, |m| m + 1);
        let mut next_sym_id = self
            .object
            .symbols
            .iter()
            .map(|s| s.id.0)
            .max()
            .map_or(0, |m| m + 1);

        let is_darwin = matches!(
            self.object.target.os,
            crate::target::TargetOs::Darwin | crate::target::TargetOs::Ios
        );

        // Map extern_symbol name -> ExternSymbolId for O(log E) lookup.
        let mut ext_by_name: BTreeMap<String, ExternSymbolId> = BTreeMap::new();
        for ext in &self.object.extern_symbols {
            ext_by_name.entry(ext.name.clone()).or_insert(ext.id);
        }

        // Map ExternSymbolId -> RelocTarget for all bound symbols.
        let mut rewrite_map: BTreeMap<u32, RelocTarget> = BTreeMap::new();

        for input in inputs {
            let section = SectionId(next_sec_id);
            next_sec_id += 1;
            let is_nobits = matches!(input.kind, SectionKind::Bss | SectionKind::TlsBss);
            let section_len = if is_nobits {
                input.bss_size
            } else {
                input.bytes.len() as u64
            };
            self.object.sections.push(SectionData {
                id: section,
                kind: input.kind,
                name: input.section_name,
                align: input.align.max(1).next_power_of_two(),
                bytes: if is_nobits {
                    collections::Vec::new()
                } else {
                    input.bytes
                },
                bss_size: if is_nobits { input.bss_size } else { 0 },
            });

            let is_tls_sec = matches!(input.kind, SectionKind::TlsData | SectionKind::TlsBss);
            let use_local_sym = is_tls_sec || is_darwin;

            let mut object_starts: collections::Vec<u64> = collections::Vec::new();
            object_starts.extend(input.symbol_bindings.iter().map(|&(_, offset)| offset));
            object_starts.sort_unstable();
            let object_end = |offset: u64| {
                let next = object_starts.partition_point(|&start| start <= offset);
                object_starts.get(next).copied().unwrap_or(section_len)
            };

            let mut all_bindings: collections::Vec<(String, u64, u64)> = collections::Vec::new();
            if let Some(sym) = input.bind_extern_symbol {
                all_bindings.push((sym, 0, section_len));
            }
            for (sym, offset) in input.symbol_bindings {
                all_bindings.push((sym, offset, object_end(offset)));
            }

            for (ext_name, offset, end) in all_bindings {
                let Some(ext_id) = ext_by_name.remove(&ext_name) else {
                    continue;
                };
                let new_target = if use_local_sym {
                    let sym_id = SymbolId(next_sym_id);
                    next_sym_id += 1;
                    self.object.symbols.push(SymbolDef {
                        id: sym_id,
                        name: ext_name,
                        section,
                        offset,
                        size: end.saturating_sub(offset),
                        linkage: SymbolLinkage::Local,
                        kind: if is_tls_sec {
                            SymbolKind::TlsData
                        } else {
                            SymbolKind::Data
                        },
                    });
                    RelocTarget::LocalSymbol(sym_id)
                } else {
                    RelocTarget::SectionOffset { section, offset }
                };
                rewrite_map.insert(ext_id.0, new_target);
            }
        }

        if rewrite_map.is_empty() {
            return;
        }

        self.object
            .extern_symbols
            .retain(|s| !rewrite_map.contains_key(&s.id.0));

        // Build section_id -> index map for O(1) patching of MOV->LEA / LDR->ADD.
        let mut sec_idx_map: BTreeMap<u32, usize> = BTreeMap::new();
        for (idx, s) in self.object.sections.iter().enumerate() {
            sec_idx_map.insert(s.id.0, idx);
        }

        for r in &mut self.object.relocations {
            let RelocTarget::ExternSymbol(ext_id) = r.target else {
                continue;
            };
            let Some(&new_target) = rewrite_map.get(&ext_id.0) else {
                continue;
            };
            r.target = new_target;
            match r.kind {
                RelocKind::X64GotPcRel32 => {
                    if let Some(&sidx) = sec_idx_map.get(&r.section.0) {
                        let sec = &mut self.object.sections[sidx];
                        let off = r.offset as usize;
                        if off >= 2 && sec.bytes.get(off - 2) == Some(&0x8B) {
                            sec.bytes[off - 2] = 0x8D; // MOV -> LEA
                            r.kind = RelocKind::X64PcRel32;
                        }
                    }
                }
                RelocKind::X64GotTpOff32 => {}
                RelocKind::Arm64GotAdrpPage21 => {
                    r.kind = RelocKind::Arm64AdrpPage21;
                }
                RelocKind::Arm64GotLdPageOff12 => {
                    if let Some(&sidx) = sec_idx_map.get(&r.section.0) {
                        let sec = &mut self.object.sections[sidx];
                        let off = r.offset as usize;
                        if let Some(slot) = sec.bytes.get_mut(off..off + 4) {
                            let inst = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
                            if (inst & 0xFFC0_0000) == 0xF940_0000 {
                                let add_inst = 0x9100_0000 | (inst & 0x0000_03FF);
                                slot.copy_from_slice(&add_inst.to_le_bytes());
                                r.kind = RelocKind::Arm64AddPageOff12;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Intern an external symbol by name (reusing an existing one if present).
    pub fn intern_extern_symbol(&mut self, name: &str, kind: ExternSymbolKind) -> ExternSymbolId {
        if let Some(existing) = self
            .object
            .extern_symbols
            .iter()
            .find(|s| s.name.as_str() == name)
        {
            return existing.id;
        }
        let next_id = self
            .object
            .extern_symbols
            .iter()
            .map(|s| s.id.0)
            .max()
            .map_or(0, |m| m + 1);
        let id = ExternSymbolId(next_id);
        self.object.extern_symbols.push(ExternSymbol {
            id,
            name: String::from(name),
            kind,
        });
        id
    }

    /// Append a 64-bit absolute relocation inside a data section.
    pub fn add_data_reloc(
        &mut self,
        section: SectionId,
        offset: u64,
        target: RelocTarget,
        addend: i64,
    ) {
        self.object.relocations.push(Relocation {
            section,
            offset,
            kind: RelocKind::Abs64,
            target,
            addend,
        });
    }

    /// Define a symbol inside a static data/BSS section.
    pub fn define_data_symbol(
        &mut self,
        name: &str,
        section: SectionId,
        offset: u64,
        size: u64,
        linkage: SymbolLinkage,
    ) -> SymbolId {
        let next_id = self
            .object
            .symbols
            .iter()
            .map(|s| s.id.0)
            .max()
            .map_or(0, |m| m + 1);
        let id = SymbolId(next_id);
        self.object.symbols.push(SymbolDef {
            id,
            name: String::from(name),
            section,
            offset,
            size,
            linkage,
            kind: SymbolKind::Data,
        });
        id
    }

    /// Define a thread-local (`STT_TLS`) symbol inside an existing `.tdata`/`.tbss` section.
    pub fn define_tls_symbol(
        &mut self,
        name: &str,
        section: SectionId,
        offset: u64,
        size: u64,
        linkage: SymbolLinkage,
    ) -> SymbolId {
        let next_id = self
            .object
            .symbols
            .iter()
            .map(|s| s.id.0)
            .max()
            .map_or(0, |m| m + 1);
        let id = SymbolId(next_id);
        self.object.symbols.push(SymbolDef {
            id,
            name: String::from(name),
            section,
            offset,
            size,
            linkage,
            kind: SymbolKind::TlsData,
        });
        id
    }

    /// Mark any defined symbol with `name` as weak linkage.
    pub fn set_symbol_weak(&mut self, name: &str) {
        for sym in &mut self.object.symbols {
            if sym.name.as_str() == name && sym.linkage == SymbolLinkage::Global {
                sym.linkage = SymbolLinkage::Weak;
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompiledObject {
    pub target: TargetSpec,
    pub sections: collections::Vec<SectionData>,
    pub symbols: collections::Vec<SymbolDef>,
    pub extern_symbols: collections::Vec<ExternSymbol>,
    pub relocations: collections::Vec<Relocation>,
    pub trap_sites: collections::Vec<TrapSite>,
}
