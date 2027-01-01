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
