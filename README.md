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
    <a href="#benchmarks">Benchmarks</a> |
    <a href="#architecture">Architecture</a> |
    <a href="#crates">Crates</a> |
    <a href="#building">Building</a> |
    <a href="docs/OPTIMIZATION_PIPELINE.md">Optimization pipeline</a> |
    <a href="docs/ARCHITECTURE_SPEC_V2.md">IR Spec v2</a>
  </p>
</div>

> **NJVM** is the shared compiler backend and IR layer powering [WNJR](https://github.com/0xfe-project/WNJR) (WebAssembly 3.0 runtime) and [WCC](https://github.com/0xfe-project/WCC) (C compiler).

## Benchmarks

Same-workload comparison across **NJVM** (via [WCC](https://github.com/0xfe-project/WCC) + embedded `mold` linker), **LLVM** (`clang -O1`), and **Go** (`go build`) on five identical programs (4 compute kernels + 1 2,200-LOC multi-function compilation scale test), all verified to produce identical checksums.

- **Execution speed**: NJVM `-O2` runs at **0.88x–1.12x** of Clang `-O1` on `matmul`, `pi`, `nqueens`, and `compile_scale` (and faster than Go on `matmul`, `pi`, and `compile_scale`).
- **Compile + link time**: **3.5x–6.3x faster** than Clang `-O1` and **2.2x–7.5x faster** than Go (with warm libc / Go stdlib caches and uncached user source).
- **Binary size**: **12–46 KB** dynamically linked ELF binaries (**18% smaller** than Clang on small kernels, **54x–190x smaller** than Go).

> Note: NJVM's `-O1` allocates registers with `Ion` and does no LICM (its numbers below were measured when it still used `Fastalloc`); NJVM's `-O2` adds LICM + addressing-mode folding while keeping compile time nearly identical (~30 ms). Full `-O1` and `-O2` numbers for both NJVM and Clang are included in the table below.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench/runtime-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/bench/runtime-light.svg">
    <img alt="Execution Time: NJVM vs LLVM -O1 vs Go" src="docs/bench/runtime-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench/compile-time-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/bench/compile-time-light.svg">
    <img alt="Compile + Link Time: NJVM vs LLVM -O1 vs Go" src="docs/bench/compile-time-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench/binary-size-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/bench/binary-size-light.svg">
    <img alt="Binary Size: NJVM vs LLVM -O1 vs Go" src="docs/bench/binary-size-light.svg" width="100%">
  </picture>
</p>

<details>
<summary>Full benchmark data (including NJVM -O1/-O2, Clang -O1/-O2, Go, stripped sizes &amp; reproduction steps)</summary>

**Environment**: Intel Core i5-12600KF, Linux x86_64 (WSL2 6.6.87), `clang 23.1.5`, `go1.27.4`, NJVM `2bdf247`. Median of 5 runs.

#### Execution Time (ms, lower is better)

| Benchmark | NJVM `-O1` | NJVM `-O2` | Clang `-O1` | Clang `-O2` | Go |
| --- | ---: | ---: | ---: | ---: | ---: |
| `matmul` (512×512 f64) | 820.9 | **278.0** | 264.4 | 291.3 | 286.5 |
| `pi` (24000² lattice) | 1526.9 | **195.3** | 214.0 | 161.4 | 234.5 |
| `mergesort` (1M i32) | 277.3 | **124.8** | 62.8 | 62.7 | 97.6 |
| `nqueens` (N=14) | 323.4 | **165.0** | 147.6 | 147.2 | 158.2 |
| `compile_scale` (100 fns) | 66.6 | **25.8** | 29.3 | 29.2 | 25.6 |

#### Compile + Link Time (ms, warm libc / Go stdlib cache, lower is better)

| Benchmark | NJVM `-O1` | NJVM `-O2` | Clang `-O1` | Clang `-O2` | Go |
| --- | ---: | ---: | ---: | ---: | ---: |
| `matmul` | **30.4** | **31.2** | 195.3 | 140.7 | 166.5 |
| `pi` | **31.6** | **32.1** | 175.3 | 88.0 | 149.7 |
| `mergesort` | **31.5** | **30.9** | 127.8 | 160.3 | 230.7 |
| `nqueens` | **32.8** | **27.6** | 110.1 | 172.5 | 175.9 |
| `compile_scale` (~2.2k LOC) | **79.5** | **78.1** | 335.8 | 445.4 | 174.4 |

#### Binary Size (KB, default / `strip`, lower is better)

| Benchmark | NJVM `-O2` | Clang `-O1` | Go |
| --- | ---: | ---: | ---: |
| `matmul` | **13.1 KB** (9.9 KB) | 15.7 KB (14.1 KB) | 2369 KB (1488 KB) |
| `pi` | **12.3 KB** (9.2 KB) | 15.6 KB (14.1 KB) | 2368 KB (1488 KB) |
| `mergesort` | **13.6 KB** (10.4 KB) | 15.8 KB (14.2 KB) | 2366 KB (1488 KB) |
| `nqueens` | **12.5 KB** (9.4 KB) | 15.7 KB (14.1 KB) | 2368 KB (1488 KB) |
| `compile_scale` | 45.0 KB (41.8 KB) | **35.6 KB** (34.1 KB) | 2430 KB (1528 KB) |

#### Reproduce

```bash
# Run all 5 benchmarks (C + Go), verify checksums, and regenerate SVG charts
node benches/vs_llvm_go/run.mjs
node benches/vs_llvm_go/gen-charts.mjs
```

</details>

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
       └── aot-core  (relocatable ELF / Mach-O / COFF object emission)
```

### Highlights

1. **Unified SSA + MachineIR** — `codegen-core` serves both Native64 (C / NJVM-IR) and WebAssembly 3.0 frontends through one shared optimizer, MachineIR, register allocator, and architecture emitter.
2. **Whole-function register allocation** — `regalloc2` (`Fastalloc` / `Ion`) with direct virtual register lowering and post-regalloc x86_64/ARM64/RV64GC emission.
3. **JIT and AOT from one artifact** — `CompiledArtifact` decouples compilation from execution: `jit-core` maps and relocates code in memory, while `aot-core` emits standard ELF `.o` objects.
4. **Binary IR interchange & Wasm32 lowering** — `njvm-ir`, `njvm-io`, and `njvm-link` provide typed NJVM-IR v2, SPIR-V-style 32-bit word stream binary serialization (`.nir`, zero `serde` dependencies), computed-goto / setjmp lowering, type erasure, stackification, and Wasm binary encoding (also buildable for `wasm32-wasip1`).

## Crates

| Crate | Role |
| --- | --- |
| `codegen-core` | Common SSA IR, shared optimizer (`O0`–`O3`), MachineIR, peepholes, `regalloc2` integration, x86_64 / ARM64 / RV64GC backends, `compile_artifact` |
| `jit-core` | Executable memory allocation, relocation patching, loaded JIT artifacts, and disk cache primitives |
| `aot-core` | Relocatable ELF `.o` object emission from `CompiledArtifact` |
| `njvm-ir` | NJVM-IR v2 data structures, builder, verifier, `computed_goto` and `setjmp` lowering |
| `njvm` | Native64 NJVM compilation driver and `njvm-jit` CLI binary |
| `njvm-link` | NJVM-IR to WebAssembly lowering passes (type erasure, stackify, Wasm encoder) |
| `njvm-io` | SPIR-V-style 32-bit word stream codec for `.nir` modules and `njvm` (`.nir -> .wasm`) CLI |
| `tools/tracked-alloc` | Allocation tracking primitives (`njvm-tracked-alloc`) shared across NJVM and WNJR |
| `tools/memprof-report` | Memory profile report generator |
| `tools/foldsim` | Instruction folding simulator |

## Building

```bash
# Build all crates in the workspace
cargo build --release

# Build the Native64 JIT CLI (runs .nir modules directly on host x86_64/ARM64)
cargo build --release -p njvm --features jit --bin njvm-jit
./target/release/njvm-jit program.nir -O2

# Lower an NJVM-IR .nir module to WebAssembly (.wasm)
cargo run --release -p njvm-io --bin njvm -- program.nir program.wasm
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
