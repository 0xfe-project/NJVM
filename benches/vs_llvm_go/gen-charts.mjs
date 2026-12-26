#!/usr/bin/env node
// Generates 3 pairs (light + dark) of clean vector SVG charts from results.json:
//   - runtime-{light,dark}.svg
//   - compile-time-{light,dark}.svg
//   - binary-size-{light,dark}.svg

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const report = JSON.parse(readFileSync(join(__dirname, "results.json"), "utf8"));
const outDir = resolve(__dirname, "../../docs/bench");
mkdirSync(outDir, { recursive: true });

const THEMES = {
  light: {
    bg: "#ffffff",
    border: "#e5e7eb",
    title: "#111827",
    subtitle: "#6b7280",
    axis: "#d1d5db",
    grid: "#f3f4f6",
    label: "#374151",
    value: "#1f2937",
    legend: "#374151",
    series: {
      njvm_o2: "#f97316",
      llvm_o1: "#3b82f6",
      go: "#06b6d4",
    },
  },
  dark: {
    bg: "#0d1117",
    border: "#30363d",
    title: "#f0f6fc",
    subtitle: "#8b949e",
    axis: "#30363d",
    grid: "#21262d",
    label: "#c9d1d9",
    value: "#e6edf3",
    legend: "#c9d1d9",
    series: {
      njvm_o2: "#fb923c",
      llvm_o1: "#60a5fa",
      go: "#22d3ee",
    },
  },
};

const SERIES = [
  { id: "njvm_o2", label: "NJVM -O2 (WCC + mold)" },
  { id: "llvm_o1", label: "LLVM -O1 (Clang 23)" },
  { id: "go", label: "Go (go1.27)" },
];

const BENCH_LABELS = {
  matmul: "matmul",
  pi: "pi",
  mergesort: "mergesort",
  nqueens: "nqueens",
  compile_scale: "compile_scale",
};

function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function niceMax(val) {
  if (val <= 0) return 10;
  const exp = Math.pow(10, Math.floor(Math.log10(val)));
  const frac = val / exp;
  let nice = 1;
  if (frac <= 1.2) nice = 1.2;
  else if (frac <= 1.5) nice = 1.5;
  else if (frac <= 2) nice = 2;
  else if (frac <= 2.5) nice = 2.5;
  else if (frac <= 3) nice = 3;
  else if (frac <= 4) nice = 4;
  else if (frac <= 5) nice = 5;
  else if (frac <= 6) nice = 6;
  else if (frac <= 8) nice = 8;
  else nice = 10;
  return nice * exp;
}

function renderGroupedBarChart({ themeName, title, subtitle, unit, logScale, getValue, formatValue }) {
  const t = THEMES[themeName];
  const W = 820;
  const H = 370;
  const padL = 68;
  const padR = 24;
  const padT = 82;
  const padB = 52;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const benches = report.benches;
  const allVals = [];
  for (const b of benches) {
    for (const s of SERIES) {
      allVals.push(getValue(report.results[b][s.id]));
    }
  }

  let yToPx;
  let ticks = [];
  if (logScale) {
    const minLog = 0; // 1 KB = 10^0
    const maxVal = Math.max(...allVals);
    const maxLog = Math.ceil(Math.log10(maxVal * 1.6));
    yToPx = (v) => {
      const lv = Math.max(minLog, Math.log10(Math.max(v, 1)));
      return padT + plotH * (1 - (lv - minLog) / (maxLog - minLog));
    };
    for (let e = minLog; e <= maxLog; e++) {
      const v = Math.pow(10, e);
      ticks.push({ v, label: v >= 1000 ? `${v / 1000} MB` : `${v} KB` });
    }
  } else {
    const yMax = niceMax(Math.max(...allVals) * 1.15);
    yToPx = (v) => padT + plotH * (1 - v / yMax);
    const nTicks = 5;
    for (let i = 0; i <= nTicks; i++) {
      const v = (yMax * i) / nTicks;
      ticks.push({ v, label: Math.round(v).toString() });
    }
  }

  const lines = [];
  lines.push(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}">`);
  lines.push(`  <style>
    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
    .title { font-size: 16px; font-weight: 700; fill: ${t.title}; }
    .subtitle { font-size: 11.5px; fill: ${t.subtitle}; }
    .axis-label { font-size: 11px; fill: ${t.subtitle}; }
    .cat-label { font-size: 12px; font-weight: 600; fill: ${t.label}; }
    .bar-val { font-size: 10.5px; font-weight: 600; fill: ${t.value}; }
    .legend { font-size: 11.5px; fill: ${t.legend}; }
  </style>`);

  // Card background
  lines.push(`  <rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" rx="10" fill="${t.bg}" stroke="${t.border}"/>`);

  // Title & subtitle
  lines.push(`  <text x="24" y="30" class="title">${esc(title)}</text>`);
  lines.push(`  <text x="24" y="48" class="subtitle">${esc(subtitle)}</text>`);

  // Legend (top-right)
  let lx = W - 24;
  for (let i = SERIES.length - 1; i >= 0; i--) {
    const s = SERIES[i];
    const textW = s.label.length * 6.5 + 18;
    lx -= textW;
    lines.push(`  <rect x="${lx.toFixed(1)}" y="60" width="10" height="10" rx="2.5" fill="${t.series[s.id]}"/>`);
    lines.push(`  <text x="${(lx + 15).toFixed(1)}" y="69" class="legend">${esc(s.label)}</text>`);
    lx -= 14;
  }

  // Horizontal gridlines & Y ticks
  for (const tk of ticks) {
    const y = yToPx(tk.v);
    lines.push(`  <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${tk.v === 0 ? t.axis : t.grid}" stroke-width="1"/>`);
    lines.push(`  <text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" class="axis-label">${esc(tk.label)}</text>`);
  }
  // Y unit label
  if (unit) {
    lines.push(`  <text x="16" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 16 ${(padT + plotH / 2).toFixed(1)})" class="axis-label">${esc(unit)}</text>`);
  }

  // Bars
  const groupW = plotW / benches.length;
  const innerW = groupW * 0.72;
  const barGap = 5;
  const barW = (innerW - barGap * (SERIES.length - 1)) / SERIES.length;
  const baseY = padT + plotH;

  benches.forEach((b, bi) => {
    const gx = padL + bi * groupW + (groupW - innerW) / 2;
    SERIES.forEach((s, si) => {
      const val = getValue(report.results[b][s.id]);
      const bx = gx + si * (barW + barGap);
      const y = yToPx(val);
      const bh = Math.max(2, baseY - y);
      lines.push(`  <rect x="${bx.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${t.series[s.id]}"/>`);
      lines.push(`  <text x="${(bx + barW / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle" class="bar-val">${esc(formatValue(val))}</text>`);
    });
    const cx = padL + bi * groupW + groupW / 2;
    lines.push(`  <text x="${cx.toFixed(1)}" y="${(baseY + 22).toFixed(1)}" text-anchor="middle" class="cat-label">${esc(BENCH_LABELS[b] || b)}</text>`);
  });

  // Baseline axis
  lines.push(`  <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="${t.axis}" stroke-width="1.2"/>`);

  // Footer note
  lines.push(`  <text x="24" y="${H - 12}" class="axis-label">${esc(report.env.cpu)} · Linux x86_64 · median of ${report.env.runs} runs · lower is better</text>`);
  lines.push(`</svg>`);
  return lines.join("\n") + "\n";
}

for (const themeName of ["light", "dark"]) {
  // 1. Runtime
  writeFileSync(
    join(outDir, `runtime-${themeName}.svg`),
    renderGroupedBarChart({
      themeName,
      title: "Execution Time — NJVM vs LLVM -O1 vs Go",
      subtitle: "Wall-clock execution time (ms, lower is better) · identical verified checksums across C and Go",
      unit: "Time (ms)",
      logScale: false,
      getValue: (r) => r.runtimeMs,
      formatValue: (v) => (v >= 100 ? Math.round(v) : v.toFixed(1)),
    })
  );

  // 2. Compile + link time
  writeFileSync(
    join(outDir, `compile-time-${themeName}.svg`),
    renderGroupedBarChart({
      themeName,
      title: "Compile + Link Time — NJVM vs LLVM -O1 vs Go",
      subtitle: "End-to-end build time (ms, lower is better) · warm libc / Go stdlib cache, uncached user source",
      unit: "Time (ms)",
      logScale: false,
      getValue: (r) => r.compileMs,
      formatValue: (v) => Math.round(v),
    })
  );

  // 3. Binary size (log scale, KB, unstripped default output)
  writeFileSync(
    join(outDir, `binary-size-${themeName}.svg`),
    renderGroupedBarChart({
      themeName,
      title: "Binary Size (Log Scale) — NJVM vs LLVM -O1 vs Go",
      subtitle: "Default ELF x86_64 executable size in KB (log10 scale, lower is better)",
      unit: "Size (log10 KB)",
      logScale: true,
      getValue: (r) => r.sizeBytes / 1024,
      formatValue: (kb) => (kb >= 1000 ? `${(kb / 1024).toFixed(1)}M` : `${kb.toFixed(0)}K`),
    })
  );
}

console.log("Generated 6 SVGs in", outDir);
