<div align="center">
  <h1>NJVM</h1>

  <p><strong>Unified SSA Compiler Backend, NJVM-IR Interchange, JIT Core, and AOT Core
  for x86_64, ARM64, and RISC-V 64.
  </strong></p>

  <p>
    <img alt="no_std" src="https://img.shields.io/badge/no__std-alloc%20only-2ea44f">
    <img alt="native backends" src="https://img.shields.io/badge/native%20backends-3-f97316">
    <img alt="regalloc2" src="https://img.shields.io/badge/regalloc2-Fastalloc%20%2F%20Ion-654ff0">
    <img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  </p>

  <p>
    <a href="#architecture">Architecture</a> |
    <a href="#crates">Crates</a> |
    <a href="#building">Building</a> |
    <a href="docs/OPTIMIZATION_PIPELINE.md">Optimization pipeline</a> |
    <a href="docs/ARCHITECTURE_SPEC_V2.md">IR Spec v2</a>
  </p>
</div>

> **NJVM** is the shared compiler backend and IR layer powering [WNJR](https://github.com/0xfe-project/WNJR) (WebAssembly 3.0 runtime) and [WCC](https://github.com/0xfe-project/WCC) (C compiler).

## Architecture

All frontends compile into a single 10-stage pipeline with zero duplicate backends:

```text
NJVM-IR / Wasm
  -> Common SSA IR
  -> Shared Optimizer (O0 / O1 / O2 / O3: CFG simplify, const-fold, copy-prop, CSE, LICM, dead block-param elim)
  -> Machine IR + Peepholes
  -> regalloc2 (Fastalloc / Ion)
  -> Arch Backend (x86_64 / ARM64 / RV64GC)
  -> CompiledArtifact
       ├── jit-core  (executable memory, relocations, disk cache)
       └── aot-core  (relocatable ELF object emission)
```

### Highlights

1. **Unified SSA + MachineIR** — `codegen-core` serves both Native64 (C / NJVM-IR) and WebAssembly 3.0 frontends through one shared optimizer, MachineIR, register allocator, and architecture emitter.
2. **Whole-function register allocation** — `regalloc2` (`Fastalloc` / `Ion`) with direct virtual register lowering and post-regalloc x86_64/ARM64/RV64GC emission.
3. **JIT and AOT from one artifact** — `CompiledArtifact` decouples compilation from execution: `jit-core` maps and relocates code in memory, while `aot-core` emits standard ELF `.o` objects.
4. **Wasm32 interchange & lowering** — `njvm-ir`, `njvm-io`, and `njvm-link` provide typed NJVM-IR v2, MessagePack serialization, computed-goto / setjmp lowering, type erasure, stackification, and Wasm binary encoding (also buildable for `wasm32-wasip1`).

## Crates

| Crate | Role |
| --- | --- |
| `codegen-core` | Common SSA IR, shared optimizer (`O0`–`O3`), MachineIR, peepholes, `regalloc2` integration, x86_64 / ARM64 / RV64GC backends, `compile_artifact` |
| `jit-core` | Executable memory allocation, relocation patching, loaded JIT artifacts, and disk cache primitives |
| `aot-core` | Relocatable ELF `.o` object emission from `CompiledArtifact` |
| `njvm-ir` | NJVM-IR v2 data structures, builder, verifier, `computed_goto` and `setjmp` lowering |
| `njvm` | Native64 NJVM compilation driver and `njvm-jit` CLI binary |
| `njvm-link` | NJVM-IR to WebAssembly lowering passes (type erasure, stackify, Wasm encoder) |
| `njvm-io` | MessagePack codec for `.mp` modules and `njvm` (`.mp -> .wasm`) CLI |
| `tools/tracked-alloc` | Allocation tracking primitives (`njvm-tracked-alloc`) shared across NJVM and WNJR |
| `tools/memprof-report` | Memory profile report generator |
| `tools/foldsim` | Instruction folding simulator |

## Building

```bash
# Build all crates in the workspace
cargo build --release

# Build the Native64 JIT CLI (runs .mp modules directly on host x86_64/ARM64)
cargo build --release -p njvm --features jit --bin njvm-jit
./target/release/njvm-jit -O2 program.mp

# Lower an NJVM-IR .mp module to WebAssembly (.wasm)
cargo run --release -p njvm-io --bin njvm -- program.mp program.wasm
```

## Ecosystem

- **[WNJR](https://github.com/0xfe-project/WNJR)** — `no_std` WebAssembly 3.0 JIT/AOT runtime built on NJVM's `codegen-core`, `jit-core`, and `aot-core`.
- **[WCC](https://github.com/0xfe-project/WCC)** — Self-hosting C compiler (`wcc`, `wcc-libc`, `wcc-aot`, `aot_rt`) targeting NJVM-IR, Native ELF AOT, and WebAssembly.

## Validation

```bash
cargo build --workspace
cargo test --workspace
```

## License

Apache-2.0. The full text is in [LICENSE](LICENSE).
