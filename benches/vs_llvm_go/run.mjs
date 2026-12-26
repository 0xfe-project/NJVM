#!/usr/bin/env node
// Reproducible benchmark runner: NJVM (-O1 / -O2 via WCC+mold) vs LLVM (clang -O1 / -O2) vs Go.
// Measures:
//   1. Runtime (ms, median of 5 runs)
//   2. Compile + link time (ms, median of 5 runs, warm libc / Go stdlib cache, uncached user code)
//   3. Binary size (bytes, both unstripped and stripped)

import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, statSync, writeFileSync, copyFileSync, mkdirSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const WCC = process.env.WCC_BIN || "/home/lemonhx/WCC/wcc/wcc";
const CLANG = process.env.CLANG_BIN || "clang";
const GO = process.env.GO_BIN || "go";
const RUNS = Number(process.env.BENCH_RUNS || 5);
const COMPILE_RUNS = Number(process.env.COMPILE_RUNS || 5);

const BENCHES = ["matmul", "pi", "mergesort", "nqueens", "compile_scale"];

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function runTimed(cmd, args, opts = {}) {
  const t0 = process.hrtime.bigint();
  const r = spawnSync(cmd, args, { encoding: "utf8", ...opts });
  const t1 = process.hrtime.bigint();
  if (r.status !== 0) {
    throw new Error(`Command failed: ${cmd} ${args.join(" ")}\n${r.stderr}`);
  }
  return { ms: Number(t1 - t0) / 1e6, stdout: r.stdout.trim() };
}

function getSize(path) {
  return statSync(path).size;
}

function strippedSize(path, workDir) {
  const tmp = join(workDir, "stripped_tmp");
  copyFileSync(path, tmp);
  const r = spawnSync("strip", [tmp]);
  if (r.status !== 0) return getSize(path);
  const sz = getSize(tmp);
  rmSync(tmp, { force: true });
  return sz;
}

const work = mkdtempSync(join(tmpdir(), "njvm-bench-"));
try {
  // Warm up WCC libc cache and Go stdlib cache once before timing compilation.
  const warmC = join(__dirname, "c", "pi.c");
  const warmBin = join(work, "warm_wcc");
  runTimed(WCC, ["--target=native", warmC, "-o", warmBin], {
    env: { ...process.env, NJVM_OPT_LEVEL: "1" },
  });
  runTimed(GO, ["build", "-o", join(work, "warm_go"), "./pi"], {
    cwd: join(__dirname, "go"),
  });

  const envInfo = {
    cpu: (execFileSync("lscpu", { encoding: "utf8" }).match(/Model name:\s*(.+)/)?.[1] || "unknown").trim(),
    os: execFileSync("uname", ["-srm"], { encoding: "utf8" }).trim(),
    clang: execFileSync(CLANG, ["--version"], { encoding: "utf8" }).split("\n")[0].trim(),
    go: execFileSync(GO, ["version"], { encoding: "utf8" }).trim(),
    njvmCommit: execFileSync("git", ["-C", resolve(__dirname, "../.."), "rev-parse", "--short", "HEAD"], { encoding: "utf8" }).trim(),
    runs: RUNS,
    compileRuns: COMPILE_RUNS,
  };

  const results = {};

  for (const name of BENCHES) {
    const cSrc = join(__dirname, "c", `${name}.c`);
    const goCwd = join(__dirname, "go");
    const goMainSrc = readFileSync(join(goCwd, name, "main.go"), "utf8");

    const configs = [
      {
        id: "njvm_o1",
        compile: (out) =>
          runTimed(WCC, ["--target=native", cSrc, "-o", out], {
            env: { ...process.env, NJVM_OPT_LEVEL: "1" },
          }),
      },
      {
        id: "njvm_o2",
        compile: (out) =>
          runTimed(WCC, ["--target=native", cSrc, "-o", out], {
            env: { ...process.env, NJVM_OPT_LEVEL: "2" },
          }),
      },
      {
        id: "llvm_o1",
        compile: (out) => runTimed(CLANG, ["-O1", cSrc, "-o", out]),
      },
      {
        id: "llvm_o2",
        compile: (out) => runTimed(CLANG, ["-O2", cSrc, "-o", out]),
      },
      {
        id: "go",
        compileFresh: (out, iter) => {
          // Unique comment forces Go to recompile main package while reusing cached stdlib.
          const tmpPkgDir = join(work, `go_pkg_${name}_${iter}`);
          mkdirSync(tmpPkgDir, { recursive: true });
          const tmpFile = join(tmpPkgDir, "main.go");
          writeFileSync(tmpFile, goMainSrc + `// bench-iter-${iter}\n`);
          const res = runTimed(GO, ["build", "-o", out, tmpFile], { cwd: goCwd });
          rmSync(tmpPkgDir, { recursive: true, force: true });
          return res;
        },
      },
    ];

    results[name] = {};
    let expectedChecksum = null;

    for (const cfg of configs) {
      const binPath = join(work, `${name}_${cfg.id}`);

      // Measure compile+link time (median of COMPILE_RUNS)
      const compileTimes = [];
      for (let i = 0; i < COMPILE_RUNS; i++) {
        rmSync(binPath, { force: true });
        const cRes = cfg.compileFresh ? cfg.compileFresh(binPath, i) : cfg.compile(binPath);
        compileTimes.push(cRes.ms);
      }

      // Binary size
      const sizeBytes = getSize(binPath);
      const sizeStrippedBytes = strippedSize(binPath, work);

      // Warmup 1 run + verify checksum
      const warmRun = runTimed(binPath, []);
      if (expectedChecksum === null) {
        expectedChecksum = warmRun.stdout;
      } else if (warmRun.stdout !== expectedChecksum) {
        throw new Error(
          `Checksum mismatch on ${name} (${cfg.id}): expected "${expectedChecksum}", got "${warmRun.stdout}"`
        );
      }

      // Measure runtime (median of RUNS)
      const runTimes = [];
      for (let i = 0; i < RUNS; i++) {
        const r = runTimed(binPath, []);
        if (r.stdout !== expectedChecksum) {
          throw new Error(`Checksum drift on ${name} (${cfg.id})`);
        }
        runTimes.push(r.ms);
      }

      results[name][cfg.id] = {
        checksum: expectedChecksum,
        runtimeMs: Number(median(runTimes).toFixed(2)),
        compileMs: Number(median(compileTimes).toFixed(2)),
        sizeBytes,
        sizeStrippedBytes,
      };
    }
  }

  const report = { env: envInfo, benches: BENCHES, results };
  writeFileSync(join(__dirname, "results.json"), JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify(report, null, 2));
} finally {
  rmSync(work, { recursive: true, force: true });
}
