use std::ffi::CString;
mod image;
mod link;

fn os_str_bytes(s: &std::ffi::OsStr) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        s.as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        s.to_string_lossy().into_owned().into_bytes()
    }
}

pub fn run() -> Result<i32, String> {
    let mut raw_args: Vec<_> = std::env::args_os().skip(1).collect();
    let mut allow_cross_os = std::env::var("NJVM_CROSS_OS")
        .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
        .unwrap_or(false);
    if raw_args.first().and_then(|s| s.to_str()) == Some("--portable") {
        allow_cross_os = true;
        raw_args.remove(0);
    }
    let args = raw_args;
    let path = args
        .first()
        .ok_or("usage: njvm-jit [--portable] <trusted.njvm> [args...]")?;
    let bytes = std::fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
    let mut m = njvm_io::decode_module(&bytes).map_err(|e| e.to_string())?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let (target, layout) = (
        codegen_core::TargetSpec::linux_x86_64_native(),
        njvm_ir::TargetLayout::linux_x86_64(),
    );
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    let (target, layout) = (
        codegen_core::TargetSpec::linux_arm64_native(),
        njvm_ir::TargetLayout::linux_arm64(),
    );
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let (target, layout) = (
        codegen_core::TargetSpec::windows_x86_64_aot(),
        njvm_ir::TargetLayout::windows_x86_64(),
    );
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    let (target, layout) = (
        codegen_core::TargetSpec::windows_arm64_aot(),
        njvm_ir::TargetLayout::windows_arm64(),
    );
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    let (target, layout) = (
        codegen_core::TargetSpec::darwin_x86_64_aot(),
        njvm_ir::TargetLayout::darwin_x86_64(),
    );
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let (target, layout) = (
        codegen_core::TargetSpec::darwin_arm64_aot(),
        njvm_ir::TargetLayout::darwin_arm64(),
    );
    if m.target_layout != layout && m.target_layout != njvm_ir::TargetLayout::portable64() {
        if allow_cross_os && !m.target_layout.is_wasm32() {
            m.target_layout = njvm_ir::TargetLayout::portable64();
        } else {
            return Err(format!(
                "expected host layout {layout:?} or Portable64, got {:?} (pass --portable or NJVM_CROSS_OS=1 to run cross-OS Native64 .nir)",
                m.target_layout
            ));
        }
    }
    if !m.imports.is_empty() || m.start.is_some() {
        return Err("unsupported imports or start function".into());
    }
    let main = m
        .exports
        .iter()
        .find(|x| x.name == "main" && x.kind == njvm_ir::ExportKind::Function)
        .ok_or("missing exported main")?
        .index as usize;
    let f = m.functions.get(main).ok_or("invalid main index")?;
    use njvm_ir::Type::{Ptr, I32};
    let argv_main = match (&f.params[..], &f.results[..]) {
        ([], [I32]) => false,
        ([I32, Ptr], [I32]) => true,
        _ => return Err("expected int main(void) or int main(int, char **)".into()),
    };
    let is_linkable = m.globals.is_empty()
        && (!m.data_symbols.is_empty()
            || !m.data_relocs.is_empty()
            || !m.tls_data.is_empty()
            || m.tls_bss_size > 0
            || m.data
                .iter()
                .any(|d| d.mode == njvm_ir::SegmentMode::Passive));
    let level = match std::env::var("NJVM_OPT_LEVEL").unwrap_or_default().trim() {
        "1" => njvm::OptimizationLevel::O1,
        "2" => njvm::OptimizationLevel::O2,
        "3" => njvm::OptimizationLevel::O3,
        _ => njvm::OptimizationLevel::O0,
    };
    let (_image, artifact) = if is_linkable {
        let (sections, sec_tags, _data_bytes, data_relocs, data_symbols, weak_exports) =
            prepare_linkable_sections(&mut m);
        let num_attached = sections.len();
        let mut art = njvm::compile_artifact_with_options(target, &m, level, sections, false)
            .map_err(|e| format!("{e:?}"))?;
        attach_linkable_relocs(
            &mut art,
            &m,
            num_attached,
            sec_tags,
            data_relocs,
            data_symbols,
            weak_exports,
        )?;
        (None, art)
    } else {
        m = njvm_ir::lower_module(&m).map_err(|e| format!("{e:?}"))?;
        njvm_ir::verify_module(&m).map_err(|e| format!("{e:?}"))?;
        let img = image::prepare(&mut m)?;
        let art = njvm::compile_artifact(target, &m, level, None).map_err(|e| format!("{e:?}"))?;
        (img, art)
    };
    let host =
        jit_core::dlsym::HostProcess::open().ok_or("failed to open host process symbol table")?;
    let loaded = link::load(&artifact, &host)?;
    let main_sym = artifact
        .symbols()
        .get(main)
        .ok_or("missing main symbol in compiled artifact")?;
    // The module has the same privileges as a native executable. Keep its image,
    // loaded artifact and writable argv storage live until main returns.
    if argv_main {
        let mut storage: Vec<_> = args
            .iter()
            .map(|s| CString::new(os_str_bytes(s)).unwrap().into_bytes_with_nul())
            .collect();
        let mut argv: Vec<_> = storage.iter_mut().map(|s| s.as_mut_ptr()).collect();
        argv.push(std::ptr::null_mut());
        let entry: unsafe extern "C" fn(i32, *mut *mut u8) -> i32 = unsafe {
            loaded
                .fn_ptr_by_def(main_sym)
                .ok_or("failed to resolve main entry in loaded artifact")?
        };
        Ok(unsafe { entry(args.len() as i32, argv.as_mut_ptr()) })
    } else {
        let entry: unsafe extern "C" fn() -> i32 = unsafe {
            loaded
                .fn_ptr_by_def(main_sym)
                .ok_or("failed to resolve main entry in loaded artifact")?
        };
        Ok(unsafe { entry() })
    }
}

fn prepare_linkable_sections(
    m: &mut njvm_ir::Module,
) -> (
    Vec<codegen_core::StaticDataInput>,
    Vec<SecTag>,
    Vec<u8>,
    Vec<njvm_ir::DataReloc>,
    Vec<njvm_ir::DataSymbol>,
    Vec<String>,
) {
    let data_bytes = if !m.data.is_empty() {
        m.data.remove(0).bytes
    } else {
        Vec::new()
    };
    m.data.clear();
    let data_relocs = std::mem::take(&mut m.data_relocs);
    let data_symbols = std::mem::take(&mut m.data_symbols);
    let weak_exports = std::mem::take(&mut m.weak_exports);
    let tls_data = std::mem::take(&mut m.tls_data);
    let tls_bss_size = std::mem::take(&mut m.tls_bss_size);

    let mut sections: Vec<codegen_core::StaticDataInput> = Vec::new();
    let mut sec_tags: Vec<SecTag> = Vec::new();
    let mut local_tls_data_binds: Vec<(String, u64)> = Vec::new();
    let mut local_tls_bss_binds: Vec<(String, u64)> = Vec::new();

    for (i, ds) in data_symbols.iter().enumerate() {
        if ds.is_tls {
            if let Some(ref bn) = ds.bind_name {
                if ds.is_bss {
                    local_tls_bss_binds.push((bn.clone(), ds.offset));
                } else {
                    local_tls_data_binds.push((bn.clone(), ds.offset));
                }
            }
            if ds.name != ds.bind_name.as_deref().unwrap_or("") {
                if ds.is_bss {
                    local_tls_bss_binds.push((ds.name.clone(), ds.offset));
                } else {
                    local_tls_data_binds.push((ds.name.clone(), ds.offset));
                }
            }
            continue;
        }
        let align = ds.align.max(1).next_power_of_two();
        let bname = ds.bind_name.as_deref().unwrap_or(&ds.name);
        let bind_opt = Some(bname.to_string());
        let sec = if ds.is_bss {
            codegen_core::StaticDataInput::bss(
                format!(".bss.{bname}"),
                align,
                ds.size.max(1),
                bind_opt,
            )
        } else {
            let start = ds.offset as usize;
            let end = start.saturating_add(ds.size as usize).min(data_bytes.len());
            let slice = data_bytes.get(start..end).unwrap_or(&[]).to_vec();
            codegen_core::StaticDataInput::data(format!(".data.{bname}"), align, slice, bind_opt)
        };
        let mut sec = sec;
        if ds.name != bname {
            sec = sec.with_symbol(ds.name.clone(), 0);
        }
        sections.push(sec);
        sec_tags.push(SecTag::SplitObj(i));
    }

    if !tls_data.is_empty() {
        let mut sec =
            codegen_core::StaticDataInput::tls_data(".tdata".to_string(), 16, tls_data, None);
        for (bn, off) in local_tls_data_binds {
            sec = sec.with_symbol(bn, off);
        }
        sections.push(sec);
        sec_tags.push(SecTag::TlsData);
    }
    if tls_bss_size > 0 {
        let mut sec =
            codegen_core::StaticDataInput::tls_bss(".tbss".to_string(), 16, tls_bss_size, None);
        for (bn, off) in local_tls_bss_binds {
            sec = sec.with_symbol(bn, off);
        }
        sections.push(sec);
        sec_tags.push(SecTag::TlsBss);
    }

    (
        sections,
        sec_tags,
        data_bytes,
        data_relocs,
        data_symbols,
        weak_exports,
    )
}

enum SecTag {
    SplitObj(usize),
    TlsData,
    TlsBss,
}

fn attach_linkable_relocs(
    artifact: &mut codegen_core::CompiledArtifact,
    m: &njvm_ir::Module,
    num_attached: usize,
    sec_tags: Vec<SecTag>,
    data_relocs: Vec<njvm_ir::DataReloc>,
    data_symbols: Vec<njvm_ir::DataSymbol>,
    weak_exports: Vec<String>,
) -> Result<(), String> {
    use codegen_core::{ExternSymbolKind, RelocTarget, SectionId, SymbolLinkage};
    use njvm_ir::DataRelocTarget;
    use std::collections::{HashMap, HashSet};

    let attached_start = artifact.object.sections.len() - num_attached;
    let mut ds_to_sec: HashMap<usize, SectionId> = HashMap::new();
    let mut sym_to_sec: HashMap<String, SectionId> = HashMap::new();
    let mut data_ranges: Vec<(u64, u64, SectionId)> = Vec::new();
    let mut bss_ranges: Vec<(u64, u64, SectionId)> = Vec::new();
    let mut tdata_sec: Option<SectionId> = None;
    let mut tbss_sec: Option<SectionId> = None;

    for (k, tag) in sec_tags.into_iter().enumerate() {
        let sid = artifact.object.sections[attached_start + k].id;
        match tag {
            SecTag::SplitObj(ds_idx) => {
                ds_to_sec.insert(ds_idx, sid);
                let ds = &data_symbols[ds_idx];
                sym_to_sec.insert(ds.name.clone(), sid);
                if let Some(ref bn) = ds.bind_name {
                    sym_to_sec.insert(bn.clone(), sid);
                }
                if ds.size > 0 {
                    if ds.is_bss {
                        bss_ranges.push((ds.offset, ds.offset + ds.size, sid));
                    } else {
                        data_ranges.push((ds.offset, ds.offset + ds.size, sid));
                    }
                }
            }
            SecTag::TlsData => tdata_sec = Some(sid),
            SecTag::TlsBss => tbss_sec = Some(sid),
        }
    }
    data_ranges.sort_unstable_by_key(|r| r.0);
    bss_ranges.sort_unstable_by_key(|r| r.0);

    let find_range = |ranges: &[(u64, u64, SectionId)], off: u64| -> Option<(SectionId, u64)> {
        let idx = ranges.partition_point(|r| r.0 <= off);
        if idx == 0 {
            return None;
        }
        let (start, end, sid) = ranges[idx - 1];
        if off >= start && off < end {
            Some((sid, off - start))
        } else {
            None
        }
    };

    let mut func_by_export: HashMap<String, u32> = HashMap::new();
    for exp in &m.exports {
        if exp.kind == njvm_ir::ExportKind::Function {
            func_by_export.insert(exp.name.clone(), exp.index);
        }
    }

    for rel in data_relocs {
        let Some((owner_sec, owner_off)) = find_range(&data_ranges, rel.offset) else {
            continue;
        };
        let target = match rel.target {
            DataRelocTarget::DataOffset(off) => {
                if let Some((tsec, toff)) = find_range(&data_ranges, off) {
                    RelocTarget::SectionOffset {
                        section: tsec,
                        offset: toff,
                    }
                } else {
                    continue;
                }
            }
            DataRelocTarget::BssOffset(off) => {
                if let Some((tsec, toff)) = find_range(&bss_ranges, off) {
                    RelocTarget::SectionOffset {
                        section: tsec,
                        offset: toff,
                    }
                } else {
                    continue;
                }
            }
            DataRelocTarget::LocalFunc(fidx) => {
                if let Some(meta) = artifact.metadata.functions.get(fidx as usize) {
                    RelocTarget::LocalSymbol(meta.symbol)
                } else {
                    continue;
                }
            }
            DataRelocTarget::ExternSymbol(name) => {
                if let Some(&tsec) = sym_to_sec.get(&name) {
                    RelocTarget::SectionOffset {
                        section: tsec,
                        offset: 0,
                    }
                } else if let Some(&fidx) = func_by_export.get(&name) {
                    let sym_id = artifact.metadata.functions[fidx as usize].symbol;
                    RelocTarget::LocalSymbol(sym_id)
                } else {
                    let ext_id = artifact.intern_extern_symbol(&name, ExternSymbolKind::Data);
                    RelocTarget::ExternSymbol(ext_id)
                }
            }
        };
        artifact.add_data_reloc(owner_sec, owner_off, target, rel.addend);
    }

    let mut defined_globals: HashSet<String> = HashSet::new();
    for (ds_idx, ds) in data_symbols.iter().enumerate() {
        if ds.is_local {
            continue;
        }
        if !defined_globals.insert(ds.name.clone()) {
            continue;
        }
        let linkage = if ds.weak {
            SymbolLinkage::Weak
        } else {
            SymbolLinkage::Global
        };
        if ds.is_tls {
            let sec = if ds.is_bss {
                tbss_sec.ok_or("TBSS TLS symbol without .tbss section")?
            } else {
                tdata_sec.ok_or("TDATA TLS symbol without .tdata section")?
            };
            artifact.define_tls_symbol(&ds.name, sec, ds.offset, ds.size, linkage);
        } else if let Some(&sid) = ds_to_sec.get(&ds_idx) {
            artifact.define_data_symbol(&ds.name, sid, 0, ds.size, linkage);
        }
    }

    for w in &weak_exports {
        artifact.set_symbol_weak(w);
    }
    Ok(())
}
