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

fn data_symbol(
    id: u32,
    name: &str,
    section: u32,
    offset: u64,
    size: u64,
    linkage: SymbolLinkage,
) -> SymbolDef {
    SymbolDef {
        id: SymbolId(id),
        name: name.into(),
        section: SectionId(section),
        offset,
        size,
        linkage,
        kind: SymbolKind::Data,
    }
}

fn names_of_alternate_entries(macho: &[u8]) -> Vec<String> {
    const N_ALT_ENTRY: u16 = 0x0200;
    let word = |at: usize| u32::from_le_bytes(macho[at..at + 4].try_into().unwrap()) as usize;
    let segment_size = word(32 + 4);
    let symtab = 32 + segment_size + word(32 + segment_size + 4);
    let (symbols, count, strings) = (word(symtab + 8), word(symtab + 12), word(symtab + 16));
    let is_alternate = |at: &usize| {
        u16::from_le_bytes(macho[at + 6..at + 8].try_into().unwrap()) & N_ALT_ENTRY != 0
    };
    let name = |at: usize| {
        let bytes = macho[strings + word(at)..].split(|b| *b == 0).next();
        String::from_utf8(bytes.unwrap().to_vec()).unwrap()
    };
    let mut names: Vec<_> = (0..count)
        .map(|i| symbols + 16 * i)
        .filter(is_alternate)
        .map(name)
        .collect();
    names.sort();
    names
}

#[test]
fn macho_data_is_split_between_objects_and_not_within_one() {
    for linkage in [
        SymbolLinkage::Local,
        SymbolLinkage::Global,
        SymbolLinkage::Weak,
    ] {
        let mut object = make_sample_arm64(TargetSpec::darwin_arm64_aot(), true);
        object.symbols.extend([
            data_symbol(10, "first", 2, 0, 8, linkage),
            data_symbol(11, "second", 2, 8, 8, linkage),
            data_symbol(12, "second_alias", 2, 8, 8, linkage),
            data_symbol(13, "within_second", 2, 12, 4, linkage),
        ]);
        let alternates = |object: &_| names_of_alternate_entries(&emit_macho(object).unwrap());
        assert_eq!(alternates(&object), ["_within_second"]);

        let whole = data_symbol(14, "whole", 2, 0, 16, SymbolLinkage::Local);
        object.symbols.push(whole);
        assert_eq!(
            alternates(&object),
            ["_second", "_second_alias", "_within_second"]
        );
    }
}

fn data_only_object(
    target: TargetSpec,
    sections: Vec<SectionData>,
    symbols: Vec<SymbolDef>,
    pointers: &[(u64, u64, i64)],
) -> CompiledObject {
    let relocations = pointers.iter().map(|&(at, object, addend)| Relocation {
        section: SectionId(1),
        offset: at,
        kind: RelocKind::Abs64,
        target: RelocTarget::SectionOffset {
            section: SectionId(1),
            offset: object,
        },
        addend,
    });
    CompiledObject {
        target,
        sections: sections.into_iter().collect(),
        symbols: symbols.into_iter().collect(),
        extern_symbols: Default::default(),
        relocations: relocations.collect(),
        trap_sites: Default::default(),
    }
}

fn host_target() -> Option<TargetSpec> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Some(TargetSpec::darwin_arm64_aot()),
        ("linux", "x86_64") => Some(TargetSpec::linux_x86_64_native()),
        ("linux", "aarch64") => Some(TargetSpec::linux_arm64_native()),
        _ => None,
    }
}

fn link_with_driver(name: &str, object: &CompiledObject, driver: &str, flags: &[&str]) -> Vec<u8> {
    let directory = std::env::temp_dir().join(format!("aot-{name}-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = |file: &str| directory.join(file);
    std::fs::write(path("data.o"), emit_object(object).unwrap()).unwrap();
    std::fs::write(path("driver.c"), driver).unwrap();
    let linked = Command::new("cc")
        .args([path("driver.c"), path("data.o")])
        .arg("-o")
        .arg(path("check"))
        .args(flags)
        .status()
        .unwrap();
    assert!(linked.success());
    let status = Command::new(path("check")).status().unwrap();
    assert_eq!(status.code(), Some(0), "{name}");
    let executable = std::fs::read(path("check")).unwrap();
    std::fs::remove_dir_all(directory).unwrap();
    executable
}

#[test]
fn macho_linker_drops_unused_objects_of_a_shared_data_section() {
    let Some(target) = host_target().filter(|t| t.os == TargetOs::Darwin) else {
        return;
    };
    const UNUSED: &[u8] = b"an object that nothing refers to";
    let mut bytes = vec![0u8; 24];
    bytes.extend(UNUSED);
    bytes.resize(64, 0);
    bytes.extend([1u32, 2, 3, 4].map(u32::to_le_bytes).concat());
    bytes.extend(7u32.to_le_bytes());
    let section = SectionData {
        id: SectionId(1),
        kind: SectionKind::Data,
        name: ".data".into(),
        align: 64,
        bytes: bytes.into_iter().collect(),
        bss_size: 0,
    };
    let global = SymbolLinkage::Global;
    let symbols = vec![
        data_symbol(1, "pointers", 1, 0, 24, global),
        data_symbol(2, "unused", 1, 24, UNUSED.len() as u64, global),
        data_symbol(3, "numbers", 1, 64, 16, SymbolLinkage::Local),
        data_symbol(4, "numbers_middle", 1, 72, 8, global),
        data_symbol(5, "unused_neighbour", 1, 80, 4, global),
    ];
    let one_past_the_end = (16, 64, 16);
    let object = data_only_object(
        target,
        vec![section],
        symbols,
        &[(0, 64, 0), (8, 64, 4), one_past_the_end],
    );
    let driver = "extern int *pointers[3], numbers_middle[2];
        int main(void) {
            int *numbers = pointers[0];
            return (long)numbers % 64 || pointers[1] != numbers + 1 || *pointers[1] != 2
                || pointers[2] != numbers + 4 || numbers_middle != numbers + 2
                || numbers[3] != 4;
        }";
    let executable = link_with_driver("dead-data", &object, driver, &["-Wl,-dead_strip"]);
    assert!(!executable.windows(UNUSED.len()).any(|w| w == UNUSED));
}

#[test]
fn data_is_aligned_as_its_section_asks() {
    let kinds = [SectionKind::Rodata, SectionKind::Data, SectionKind::Bss];
    let aligned_sections = |align: u32| {
        let mut sections = Vec::new();
        for (id, (kind, align)) in (1..).zip(kinds.iter().flat_map(|k| [(*k, 1), (*k, align)])) {
            let is_bss = kind == SectionKind::Bss;
            sections.push(SectionData {
                id: SectionId(id),
                kind,
                name: format!(".{kind:?}.{id}").to_lowercase().as_str().into(),
                align,
                bytes: if is_bss { vec![] } else { vec![1u8; 3] },
                bss_size: if is_bss { 3 } else { 0 },
            });
        }
        sections
    };
    for align in [16, 32, 64, 4096] {
        let symbols: Vec<_> = (1..=6)
            .map(|id| data_symbol(id, &format!("object_{id}"), id, 0, 3, SymbolLinkage::Global))
            .collect();
        let object =
            |target| data_only_object(target, aligned_sections(align), symbols.clone(), &[]);
        if let Some(target) = host_target() {
            let driver = format!(
                "extern char object_2[], object_4[], object_6[];
                 int main(void) {{ return ((long)object_2 | (long)object_4 | (long)object_6) % {align} != 0; }}"
            );
            link_with_driver(&format!("align-{align}"), &object(target), &driver, &[]);
        }
        let coff = emit_coff(&object(TargetSpec::windows_x86_64_aot())).unwrap();
        for aligned in [1, 3, 5] {
            let at = 20 + 40 * aligned + 36;
            let characteristics = u32::from_le_bytes(coff[at..at + 4].try_into().unwrap());
            assert_eq!(1 << ((characteristics >> 20 & 0xf) - 1), align);
        }
    }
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

#[test]
fn macho_bindings_of_one_section_are_objects_of_their_own() {
    let bound = ["whole", "first", "second"];
    let alternates = |referenced: &[&str]| {
        let mut object = make_sample_arm64(TargetSpec::darwin_arm64_aot(), false);
        for (id, name) in (10..).zip(bound).filter(|(_, n)| referenced.contains(n)) {
            object.extern_symbols.push(ExternSymbol {
                id: ExternSymbolId(id),
                name: name.into(),
                kind: ExternSymbolKind::Data,
            });
        }
        let mut artifact = CompiledArtifact {
            object,
            metadata: ArtifactMetadata {
                frontend: ArtifactFrontend::NjvmNative,
                optimization_level: OptimizationLevel::O2,
                functions: Default::default(),
            },
        };
        let bytes = [0u8; 32].into_iter().collect();
        let mut input = StaticDataInput::data(".data", 8, bytes, Some("whole".into()));
        input
            .symbol_bindings
            .extend([("second".into(), 16), ("first".into(), 0)]);
        artifact.attach_sections_batch([input].into_iter().collect());
        names_of_alternate_entries(&emit_macho(&artifact.object).unwrap())
    };
    assert!(alternates(&["first", "second"]).is_empty());
    assert_eq!(alternates(&bound), ["_second"]);
}
