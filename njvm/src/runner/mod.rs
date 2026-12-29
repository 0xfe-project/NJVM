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
    m = njvm_ir::lower_module(&m).map_err(|e| format!("{e:?}"))?;
    njvm_ir::verify_module(&m).map_err(|e| format!("{e:?}"))?;
    let _image = image::prepare(&mut m)?;
    let level = match std::env::var("NJVM_OPT_LEVEL").unwrap_or_default().trim() {
        "1" => njvm::OptimizationLevel::O1,
        "2" => njvm::OptimizationLevel::O2,
        "3" => njvm::OptimizationLevel::O3,
        _ => njvm::OptimizationLevel::O0,
    };
    let artifact = njvm::compile_artifact(target, &m, level, None).map_err(|e| format!("{e:?}"))?;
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
