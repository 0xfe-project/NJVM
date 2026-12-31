use aot_core::{emit_coff, emit_macho, emit_object, format_for_target, ObjectFormat};
use codegen_core::*;
use std::process::Command;

fn make_sample_x64(target: TargetSpec) -> CompiledObject {
    // .text: call ext_fn (E8 00 00 00 00) ; lea rax, [rip+disp] (48 8D 05 00 00 00 00) ; ret (C3)
    let text_bytes = vec![
        0xE8, 0x00, 0x00, 0x00, 0x00, // offset 0..5, reloc at 1
        0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00, // offset 5..12, reloc at 8
        0x48, 0x8B, 0x05, 0x00, 0x00, 0x00, 0x00, // offset 12..19, GOT reloc at 15
        0xC3,
    ];
    let data_bytes = vec![0u8; 16]; // 8 bytes abs64 ptr + 8 bytes payload
    let rodata_bytes = b"hello\0\0\0".to_vec();
    CompiledObject {
        target,
        sections: vec![
            SectionData {
                id: SectionId(1),
                kind: SectionKind::Text,
                name: ".text".into(),
                align: 16,
                bytes: text_bytes,
                bss_size: 0,
            },
            SectionData {
                id: SectionId(2),
                kind: SectionKind::Rodata,
                name: ".rodata".into(),
                align: 8,
                bytes: rodata_bytes,
                bss_size: 0,
            },
            SectionData {
                id: SectionId(3),
                kind: SectionKind::Data,
                name: ".data".into(),
                align: 8,
                bytes: data_bytes,
                bss_size: 0,
            },
            SectionData {
                id: SectionId(4),
                kind: SectionKind::Bss,
                name: ".bss".into(),
                align: 8,
                bytes: Vec::new(),
                bss_size: 64,
            },
        ],
        symbols: vec![
            SymbolDef {
                id: SymbolId(1),
                name: "aot_main".into(),
                section: SectionId(1),
                offset: 0,
                size: 20,
                linkage: SymbolLinkage::Global,
                kind: SymbolKind::Function,
            },
            SymbolDef {
                id: SymbolId(2),
                name: "local_helper_very_long_name".into(),
                section: SectionId(1),
                offset: 19,
                size: 1,
                linkage: SymbolLinkage::Local,
                kind: SymbolKind::Function,
            },
            SymbolDef {
                id: SymbolId(3),
                name: "weak_sym".into(),
                section: SectionId(3),
                offset: 8,
                size: 8,
                linkage: SymbolLinkage::Weak,
                kind: SymbolKind::Data,
            },
        ],
        extern_symbols: vec![
            ExternSymbol {
                id: ExternSymbolId(1),
                name: "puts".into(),
                kind: ExternSymbolKind::Function,
            },
            ExternSymbol {
                id: ExternSymbolId(2),
                name: "ext_global_var".into(),
                kind: ExternSymbolKind::Data,
            },
        ],
        relocations: vec![
            Relocation {
                section: SectionId(1),
                offset: 1,
                kind: RelocKind::X64CallRel32,
                target: RelocTarget::ExternSymbol(ExternSymbolId(1)),
                addend: -4,
            },
            Relocation {
                section: SectionId(1),
                offset: 8,
                kind: RelocKind::X64PcRel32,
                target: RelocTarget::SectionOffset {
                    section: SectionId(2),
                    offset: 0,
                },
                addend: -4,
            },
            Relocation {
                section: SectionId(1),
                offset: 15,
                kind: RelocKind::X64GotPcRel32,
                target: RelocTarget::ExternSymbol(ExternSymbolId(2)),
                addend: -4,
            },
            Relocation {
                section: SectionId(3),
                offset: 0,
                kind: RelocKind::Abs64,
                target: RelocTarget::LocalSymbol(SymbolId(1)),
                addend: 0,
            },
        ],
        trap_sites: Vec::new(),
    }
}

fn make_sample_arm64(target: TargetSpec, with_addend: bool) -> CompiledObject {
    // BL #0 (0x94000000), ADRP x0, #0 (0x90000000), ADD x0, x0, #0 (0x91000000), RET (0xD65F03C0)
    let mut text = Vec::new();
    text.extend_from_slice(&0x9400_0000u32.to_le_bytes());
    text.extend_from_slice(&0x9000_0000u32.to_le_bytes());
    text.extend_from_slice(&0x9100_0000u32.to_le_bytes());
    text.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
    CompiledObject {
        target,
        sections: vec![
            SectionData {
                id: SectionId(1),
                kind: SectionKind::Text,
                name: ".text".into(),
                align: 4,
                bytes: text,
                bss_size: 0,
            },
            SectionData {
                id: SectionId(2),
                kind: SectionKind::Data,
                name: ".data".into(),
                align: 8,
                bytes: vec![0u8; 16],
                bss_size: 0,
            },
        ],
        symbols: vec![SymbolDef {
            id: SymbolId(1),
            name: "arm_entry".into(),
            section: SectionId(1),
            offset: 0,
            size: 16,
            linkage: SymbolLinkage::Global,
            kind: SymbolKind::Function,
        }],
        extern_symbols: vec![ExternSymbol {
            id: ExternSymbolId(1),
            name: "ext_arm_fn".into(),
            kind: ExternSymbolKind::Function,
        }],
        relocations: vec![
            Relocation {
                section: SectionId(1),
                offset: 0,
                kind: RelocKind::Arm64Call26,
                target: RelocTarget::ExternSymbol(ExternSymbolId(1)),
                addend: 0,
            },
            Relocation {
                section: SectionId(1),
                offset: 4,
                kind: RelocKind::Arm64AdrpPage21,
                target: RelocTarget::SectionOffset {
                    section: SectionId(2),
                    offset: if with_addend { 8 } else { 0 },
                },
                addend: 0,
            },
            Relocation {
                section: SectionId(1),
                offset: 8,
                kind: RelocKind::Arm64AddPageOff12,
                target: RelocTarget::SectionOffset {
                    section: SectionId(2),
                    offset: if with_addend { 8 } else { 0 },
                },
                addend: 0,
            },
            Relocation {
                section: SectionId(2),
                offset: 0,
                kind: RelocKind::Abs64,
                target: RelocTarget::LocalSymbol(SymbolId(1)),
                addend: 0,
            },
        ],
        trap_sites: Vec::new(),
    }
}

fn verify_with_llvm_readobj(bytes: &[u8], tag: &str, expected_substrings: &[&str]) {
    let path = std::env::temp_dir().join(format!("aot-core-test-{}-{}.o", tag, std::process::id()));
    std::fs::write(&path, bytes).expect("write temp object");
    let out = Command::new("llvm-readobj")
        .args(["--file-headers", "--sections", "--symbols", "--relocations"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let Ok(out) = out else {
        return; // llvm-readobj not installed in environment
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "llvm-readobj failed for {tag}:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    for needle in expected_substrings {
        assert!(
            stdout.contains(needle),
            "llvm-readobj output for {tag} missing {needle:?}:\n{stdout}"
        );
    }
}

#[test]
fn macho_x86_64_and_arm64_valid() {
    let x64 = make_sample_x64(TargetSpec::darwin_x86_64_aot());
    assert_eq!(format_for_target(x64.target), Ok(ObjectFormat::MachO));
    let x64_bytes = emit_object(&x64).expect("emit darwin x86_64 Mach-O");
    assert_eq!(&x64_bytes[..4], &0xFEED_FACFu32.to_le_bytes());
    verify_with_llvm_readobj(
        &x64_bytes,
        "macho-x64",
        &[
            "Mach-O 64-bit x86-64",
            "__text",
            "__const",
            "__data",
            "__bss",
            "_aot_main",
            "_puts",
            "X86_64_RELOC_BRANCH",
            "X86_64_RELOC_SIGNED",
            "X86_64_RELOC_GOT_LOAD",
            "X86_64_RELOC_UNSIGNED",
        ],
    );

    let arm64 = make_sample_arm64(TargetSpec::darwin_arm64_aot(), true);
    let arm64_bytes = emit_macho(&arm64).expect("emit darwin arm64 Mach-O");
    assert_eq!(&arm64_bytes[..4], &0xFEED_FACFu32.to_le_bytes());
    verify_with_llvm_readobj(
        &arm64_bytes,
        "macho-arm64",
        &[
            "Mach-O arm64",
            "__text",
            "__data",
            "_arm_entry",
            "_ext_arm_fn",
            "ARM64_RELOC_BRANCH26",
            "ARM64_RELOC_PAGE21",
            "ARM64_RELOC_PAGEOFF12",
            "ARM64_RELOC_ADDEND",
            "ARM64_RELOC_UNSIGNED",
        ],
    );

    let ios = make_sample_arm64(TargetSpec::ios_arm64_aot(), false);
    let ios_bytes = emit_object(&ios).expect("emit ios arm64 Mach-O");
    assert_eq!(&ios_bytes[..4], &0xFEED_FACFu32.to_le_bytes());
    verify_with_llvm_readobj(
        &ios_bytes,
        "macho-ios-arm64",
        &["Mach-O arm64", "_arm_entry"],
    );
}

#[test]
fn macho_data_section_is_not_split_at_its_symbols() {
    const N_ALT_ENTRY: u16 = 0x0200;
    let mut object = make_sample_arm64(TargetSpec::darwin_arm64_aot(), true);
    let linkages = [
        SymbolLinkage::Local,
        SymbolLinkage::Global,
        SymbolLinkage::Weak,
    ];
    for (i, linkage) in linkages.into_iter().enumerate() {
        for offset in [0, 8] {
            object.symbols.push(SymbolDef {
                id: SymbolId(10 + 2 * i as u32 + u32::from(offset == 8)),
                name: format!("data_{i}_{offset}"),
                section: SectionId(2),
                offset,
                size: 8,
                linkage,
                kind: SymbolKind::Data,
            });
        }
    }
    let bytes = emit_macho(&object).unwrap();
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let segment_size = word(32 + 4);
    let symtab = 32 + segment_size + word(32 + segment_size + 4);
    let (symbols, count, strings) = (word(symtab + 8), word(symtab + 12), word(symtab + 16));
    let mut seen = 0;
    for symbol in (0..count).map(|i| symbols + 16 * i) {
        let name = bytes[strings + word(symbol)..]
            .split(|b| *b == 0)
            .next()
            .unwrap();
        let name = std::str::from_utf8(name).unwrap();
        if name.starts_with("_data_") {
            let description = u16::from_le_bytes(bytes[symbol + 6..symbol + 8].try_into().unwrap());
            assert_eq!(
                description & N_ALT_ENTRY != 0,
                name.ends_with("_8"),
                "{name}"
            );
            seen += 1;
        }
    }
    assert_eq!(seen, 6);
}

#[test]
fn coff_x86_64_and_arm64_valid() {
    let x64 = make_sample_x64(TargetSpec::windows_x86_64_aot());
    assert_eq!(format_for_target(x64.target), Ok(ObjectFormat::Coff));
    let x64_bytes = emit_object(&x64).expect("emit windows x86_64 COFF");
    assert_eq!(&x64_bytes[..2], &0x8664u16.to_le_bytes());
    verify_with_llvm_readobj(
        &x64_bytes,
        "coff-x64",
        &[
            "COFF-x86-64",
            ".text",
            ".rdata",
            ".data",
            ".bss",
            "aot_main",
            "local_helper_very_long_name",
            "puts",
            "IMAGE_REL_AMD64_REL32",
            "IMAGE_REL_AMD64_ADDR64",
        ],
    );

    let arm64 = make_sample_arm64(TargetSpec::windows_arm64_aot(), false);
    let arm64_bytes = emit_coff(&arm64).expect("emit windows arm64 COFF");
    assert_eq!(&arm64_bytes[..2], &0xAA64u16.to_le_bytes());
    verify_with_llvm_readobj(
        &arm64_bytes,
        "coff-arm64",
        &[
            "COFF-ARM64",
            ".text",
            ".data",
            "arm_entry",
            "ext_arm_fn",
            "IMAGE_REL_ARM64_BRANCH26",
            "IMAGE_REL_ARM64_PAGEBASE_REL21",
            "IMAGE_REL_ARM64_PAGEOFFSET_12A",
            "IMAGE_REL_ARM64_ADDR64",
        ],
    );
}

#[test]
fn rejects_mismatched_targets_and_guard_pages() {
    let linux_x64 = make_sample_x64(TargetSpec::linux_x86_64_native());
    assert!(emit_macho(&linux_x64).is_err());
    assert!(emit_coff(&linux_x64).is_err());

    let mut darwin_gp = make_sample_x64(TargetSpec::darwin_x86_64_aot());
    darwin_gp.target.use_guard_pages = true;
    assert!(emit_macho(&darwin_gp).is_err());

    let mut win_gp = make_sample_x64(TargetSpec::windows_x86_64_aot());
    win_gp.target.use_guard_pages = true;
    assert!(emit_coff(&win_gp).is_err());
}
