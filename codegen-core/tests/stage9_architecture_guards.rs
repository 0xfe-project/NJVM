//! Stage 9 automated architecture guards:
//! 1. Shared core crates (`codegen-core`, `jit-core`, `aot-core`) must never reverse-depend
//!    on frontend crates (`wnjr-core`, `wnjr-cli`, `wnjr-wasi`, `njvm`, `wcc-aot`, `njvm-cli`).
//! 2. Deleted duplicate backend trees (`wnjr-core/src/vm/jit/{middle,machine,arch}/*` except thin
//!    host bridge / re-export shims) and the standalone legacy native emitter
//!    (`codegen-core/src/native/{emit,cfg,arithmetic,registers}.rs`) must stay deleted.
//! 3. Production compilation paths (`njvm`, `wcc-aot`, `wnjr-core`) must route through the
//!    unified `codegen-core` pipeline with no bypass or legacy fallback.

use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn read_to_string(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

#[test]
fn shared_core_crates_do_not_reverse_depend_on_frontends() {
    let root = workspace_root();
    let shared_cores = ["codegen-core", "jit-core", "aot-core"];
    let forbidden_frontends = [
        "wnjr-core",
        "wnjr-cli",
        "wnjr-wasi",
        "wnjr-tests",
        "njvm\"",
        "njvm =",
        "njvm-cli",
        "njvm-link",
        "njvm-e2e",
        "wcc-aot",
        "wasm-encoder",
    ];

    for core_crate in shared_cores {
        let manifest = read_to_string(&root.join(core_crate).join("Cargo.toml"));
        for forbidden in forbidden_frontends {
            assert!(
                !manifest.contains(forbidden),
                "shared core crate `{core_crate}` must not reverse-depend on frontend token `{forbidden}`"
            );
        }
    }
}

#[test]
fn duplicate_backends_and_legacy_native_emitter_are_deleted() {
    let root = workspace_root();

    // Standalone legacy native emitter files must not exist.
    for deleted in [
        "codegen-core/src/native/emit.rs",
        "codegen-core/src/native/cfg.rs",
        "codegen-core/src/native/arithmetic.rs",
        "codegen-core/src/native/registers.rs",
    ] {
        assert!(
            !root.join(deleted).exists(),
            "legacy native emitter file must be deleted: {deleted}"
        );
    }

    // NJVM repository must not contain any wnjr-* crates or the removed njvm-link crate.
    for forbidden_dir in [
        "wnjr-core",
        "wnjr-cli",
        "wnjr-wasi",
        "wnjr-tests",
        "njvm-link",
    ] {
        assert!(
            !root.join(forbidden_dir).exists(),
            "NJVM workspace must not contain removed/foreign crate directory: {forbidden_dir}"
        );
    }

    // njvm-io must remain a pure .nir codec/merge/dump crate with no backend dependencies.
    let io_manifest = read_to_string(&root.join("njvm-io").join("Cargo.toml"));
    for forbidden_backend in ["njvm-link", "njvm-metal", "njvm-spirv", "wasm-encoder"] {
        assert!(
            !io_manifest.contains(forbidden_backend),
            "njvm-io must not depend on backend crate `{forbidden_backend}`"
        );
    }
}

#[test]
fn production_paths_have_no_legacy_fallback_or_bypass() {
    let root = workspace_root();

    // codegen-core/src/native/mod.rs must not expose legacy compile_block / compile_module*
    let native_mod = read_to_string(&root.join("codegen-core/src/native/mod.rs"));
    for forbidden in [
        "pub fn compile_block",
        "pub fn compile_module",
        "compile_module_with_optimization",
        "mod emit;",
        "mod cfg;",
        "mod arithmetic;",
        "mod registers;",
    ] {
        assert!(
            !native_mod.contains(forbidden),
            "codegen-core/src/native/mod.rs still contains legacy symbol `{forbidden}`"
        );
    }

    // njvm/src/lib.rs must route compilation through codegen_core::compile_artifact.
    let njvm_lib = read_to_string(&root.join("njvm/src/lib.rs"));
    assert!(
        njvm_lib.contains("codegen_core::compile_artifact"),
        "njvm/src/lib.rs must use unified codegen_core::compile_artifact"
    );
    assert!(
        !njvm_lib.contains("native::compile_module"),
        "njvm/src/lib.rs must not reference legacy native::compile_module"
    );

    // NJVM repo owns backend crates only; wcc-aot lives in WCC and wnjr-core lives in WNJR.
}

#[test]
fn naga_is_a_dev_dependency_only_never_a_production_dependency() {
    // naga (used by njvm/tests/wgsl_val.rs to statically validate njvm::wgsl's generated
    // WGSL and lower it to SPIR-V for spirv-val) must never leak into any production
    // dependency graph: codegen-core, aot-core, jit-core, and njvm-io must not depend on it
    // at all, and njvm must depend on it only under [dev-dependencies].
    let root = workspace_root();

    for crate_name in ["codegen-core", "aot-core", "jit-core", "njvm-io"] {
        let manifest = read_to_string(&root.join(crate_name).join("Cargo.toml"));
        assert!(
            !manifest.contains("naga"),
            "crate {crate_name} must not depend on naga in any capacity"
        );
    }

    let njvm_manifest = read_to_string(&root.join("njvm").join("Cargo.toml"));
    let dev_deps_start = njvm_manifest
        .find("[dev-dependencies]")
        .expect("njvm/Cargo.toml must have a [dev-dependencies] section");
    let (before_dev_deps, from_dev_deps) = njvm_manifest.split_at(dev_deps_start);
    assert!(
        !before_dev_deps.contains("naga"),
        "njvm/Cargo.toml must not reference naga before its [dev-dependencies] section"
    );
    // Find the end of the [dev-dependencies] table (the next top-level [section] header).
    let dev_deps_body_end = from_dev_deps[1..]
        .find("\n[")
        .map(|i| i + 1)
        .unwrap_or(from_dev_deps.len());
    let dev_deps_body = &from_dev_deps[..dev_deps_body_end];
    assert!(
        dev_deps_body.contains("naga"),
        "njvm/Cargo.toml must declare naga inside [dev-dependencies]"
    );
    let after_dev_deps = &from_dev_deps[dev_deps_body_end..];
    assert!(
        !after_dev_deps.contains("naga"),
        "njvm/Cargo.toml must not reference naga again outside [dev-dependencies]"
    );

    // njvm/src/** (production source) must never import naga directly.
    for entry in walk_rs_files(&root.join("njvm/src")) {
        let text = read_to_string(&entry);
        assert!(
            !text.contains("naga"),
            "production source file {} must not reference naga",
            entry.display()
        );
    }
}

fn walk_rs_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk_rs_files(&path));
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    out
}
