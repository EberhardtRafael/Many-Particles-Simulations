// Ensemble measurements for the charts and the particle styling, computed in
// the worker a few times per second.
//
// Temperature is a property of the ensemble, never of one particle: for each
// species, kT = ⟨½·m·|v − u|²⟩ (2D: two degrees of freedom, so ⟨KE⟩ = kT),
// where u is the local flow velocity (mass-weighted mean velocity of a coarse
// region), so a clump drifting as a whole is not counted as heat.

import {
  CLASSICAL_TYPES,
  ELECTRON_COLOR,
  KIND,
  LEVEL_COLORS,
  PROTON_COLOR,
  WORLD_HEIGHT,
  WORLD_WIDTH,
  hexToRgb,
  levelRadius,
  toEV,
} from "./physics";

const FLOW_COLS = 8;
const FLOW_ROWS = 6;
const ENERGY_BINS = 40;
const PAIR_BINS = 40;
const PHASE_SAMPLES = 1200;

export const SPECIES = {
  classical: [
    { key: "positive", kind: KIND.POSITIVE, ...pick(CLASSICAL_TYPES.positive) },
    { key: "negative", kind: KIND.NEGATIVE, ...pick(CLASSICAL_TYPES.negative) },
    { key: "neutral", kind: KIND.NEUTRAL, ...pick(CLASSICAL_TYPES.neutral) },
  ],
  atomic: [
    { key: "atoms", kind: KIND.ATOM, label: "Atoms", color: LEVEL_COLORS[1] },
    { key: "protons", kind: KIND.POSITIVE, label: "Protons", color: PROTON_COLOR },
    { key: "electrons", kind: KIND.NEGATIVE, label: "Electrons", color: ELECTRON_COLOR },
  ],
};

function pick({ label, color }) {
  return { label, color };
}

const RGB = {
  [KIND.POSITIVE]: hexToRgb(PROTON_COLOR),
  [KIND.NEGATIVE]: hexToRgb(ELECTRON_COLOR),
  [KIND.NEUTRAL]: hexToRgb(CLASSICAL_TYPES.neutral.color),
};
const LEVEL_RGB = LEVEL_COLORS.map((c) => (c ? hexToRgb(c) : [1, 1, 1]));

// Per-particle drawing style: (radius, r, g, b) and fill.
export function particleStyle(engine, mode, style, fill) {
  const { n, kind, level, radius } = engine;
  for (let i = 0; i < n; i++) {
    const k = kind[i];
    let r;
    let rgb;
    let f = 1;
    if (k === KIND.HIDDEN) {
      style[4 * i] = 0;
      continue;
    } else if (k === KIND.ATOM) {
      r = Math.max(0.9, levelRadius(level[i]));
      rgb = LEVEL_RGB[level[i]];
      f = level[i] > 1 ? 0.3 : 1;
    } else if (mode === "atomic" || k !== KIND.NEUTRAL) {
      r = k === KIND.NEGATIVE ? 0.7 : 1;
      rgb = RGB[k];
    } else {
      r = Math.max(0.6, radius[i]);
      rgb = RGB[k];
    }
    style[4 * i] = r;
    style[4 * i + 1] = rgb[0];
    style[4 * i + 2] = rgb[1];
    style[4 * i + 3] = rgb[2];
    fill[i] = f;
  }
}

function localFlow(engine) {
  const { n, x, y, vx, vy, mass, kind } = engine;
  const cells = FLOW_COLS * FLOW_ROWS;
  const m = new Float64Array(cells);
  const px = new Float64Array(cells);
  const py = new Float64Array(cells);
  const cellOf = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) continue;
    const cx = Math.min(FLOW_COLS - 1, Math.max(0, Math.floor((x[i] / WORLD_WIDTH) * FLOW_COLS)));
    const cy = Math.min(FLOW_ROWS - 1, Math.max(0, Math.floor((y[i] / WORLD_HEIGHT) * FLOW_ROWS)));
    const c = cy * FLOW_COLS + cx;
    cellOf[i] = c;
    m[c] += mass[i];
    px[c] += mass[i] * vx[i];
    py[c] += mass[i] * vy[i];
  }
  for (let c = 0; c < cells; c++) {
    if (m[c] > 0) {
      px[c] /= m[c];
      py[c] /= m[c];
    }
  }
  return { cellOf, ux: px, uy: py };
}

function histogram(values, count, max, bins) {
  const counts = new Float32Array(bins);
  for (let k = 0; k < count; k++) {
    const b = Math.floor((values[k] / max) * bins);
    if (b >= 0 && b < bins) counts[b]++;
  }
  return counts;
}

// Bound electron–proton pairs (classical model): pair each negative charge
// with its nearest positive one and keep pairs with negative energy.
function boundPairs(engine) {
  const { n, x, y, vx, vy, mass, charge, kind, softening, electric } = engine;
  const cell = Math.max(4 * softening, 12);
  const cols = Math.ceil(WORLD_WIDTH / cell);
  const grid = new Map();
  for (let i = 0; i < n; i++) {
    if (kind[i] !== KIND.POSITIVE) continue;
    const key = Math.floor(y[i] / cell) * cols + Math.floor(x[i] / cell);
    if (!grid.has(key)) grid.set(key, []);
    grid.get(key).push(i);
  }
  const deepest = -electric / softening; // softened potential at r = 0
  const energies = [];
  let tightest = Infinity;
  let strongest = 0;
  for (let e = 0; e < n; e++) {
    if (kind[e] !== KIND.NEGATIVE) continue;
    const cx = Math.floor(x[e] / cell);
    const cy = Math.floor(y[e] / cell);
    let best = -1;
    let bestD = Infinity;
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        for (const p of grid.get((cy + oy) * cols + cx + ox) || []) {
          const d = (x[p] - x[e]) ** 2 + (y[p] - y[e]) ** 2;
          if (d < bestD) {
            bestD = d;
            best = p;
          }
        }
      }
    }
    if (best < 0) continue;
    const mu = (mass[e] * mass[best]) / (mass[e] + mass[best]);
    const u2 = (vx[best] - vx[e]) ** 2 + (vy[best] - vy[e]) ** 2;
    const E = 0.5 * mu * u2 + (electric * charge[e] * charge[best]) / Math.sqrt(bestD + softening ** 2);
    if (E >= 0) continue;
    energies.push(E);
    tightest = Math.min(tightest, Math.sqrt(bestD));
    strongest = Math.min(strongest, E);
  }
  const counts = new Float32Array(PAIR_BINS);
  for (const E of energies) {
    const b = Math.floor((E / deepest) * PAIR_BINS);
    counts[Math.min(PAIR_BINS - 1, Math.max(0, b))]++;
  }
  return {
    minEV: toEV(deepest),
    counts,
    bound: energies.length,
    tightest: Number.isFinite(tightest) ? tightest : null,
    strongestEV: energies.length ? toEV(strongest) : null,
  };
}

export function measure(engine, mode, nmax) {
  const { n, x, vx, vy, mass, kind, level } = engine;
  const { cellOf, ux, uy } = localFlow(engine);
  const species = SPECIES[mode];
  const out = { species: {}, transfer: [] };
  const values = new Float64Array(n);

  let totalKinetic = 0;
  let totalCount = 0;
  for (const s of species) {
    let count = 0;
    let sum = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] !== s.kind) continue;
      const c = cellOf[i];
      const dvx = vx[i] - ux[c];
      const dvy = vy[i] - uy[c];
      const ke = 0.5 * mass[i] * (dvx * dvx + dvy * dvy);
      values[count++] = toEV(ke);
      sum += ke;
    }
    if (!count) continue;
    const kT = toEV(sum / count);
    totalKinetic += sum;
    totalCount += count;
    const max = Math.max(6 * kT, 1e-6);
    const counts = histogram(values, count, max, ENERGY_BINS);

    // Phase-space sample (x, vₓ).
    const stride = Math.max(1, Math.ceil(count / PHASE_SAMPLES));
    const samples = Math.ceil(count / stride);
    const px = new Float32Array(samples);
    const pv = new Float32Array(samples);
    let seen = 0;
    let k = 0;
    for (let i = 0; i < n && k < samples; i++) {
      if (kind[i] !== s.kind) continue;
      if (seen++ % stride === 0) {
        px[k] = x[i];
        pv[k] = vx[i];
        k++;
      }
    }
    out.species[s.key] = { count, kT, max, counts, px, pv };
    out.transfer.push(counts.buffer, px.buffer, pv.buffer);
  }
  out.kT = totalCount ? toEV(totalKinetic / totalCount) : 0;

  if (mode === "atomic") {
    const levels = new Array(nmax + 1).fill(0);
    let ions = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.ATOM) levels[level[i]]++;
      else if (kind[i] === KIND.POSITIVE) ions++;
    }
    out.levels = levels;
    out.ions = ions;
  } else if (engine.electric !== 0) {
    out.pairs = boundPairs(engine);
    out.transfer.push(out.pairs.counts.buffer);
  }
  out.spectrum = Float32Array.from(engine.spectrum);
  out.transfer.push(out.spectrum.buffer);
  return out;
}
