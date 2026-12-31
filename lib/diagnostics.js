// Ensemble measurements for the charts and the particle styling, computed in
// the worker a few times per second.
//
// Temperature is a property of the ensemble, never of one particle: for each
// species, kT = (2/f)·⟨½·m·|v − u|²⟩ with f degrees of freedom (2 in a flat
// world, so ⟨KE⟩ = kT; 3 in 3D, so ⟨KE⟩ = (3/2)·kT), where u is the local flow
// velocity (mass-weighted mean velocity of a coarse region), so a clump
// drifting as a whole (or a plasma drifting across fields, E × B) is not
// counted as heat. Each particle is measured against the flow of the OTHER
// particles in its region (counting itself would make a lone particle read
// zero, and bias small regions low); a region with too few others falls back
// to the other particles of the whole box, and a box with too few to the
// box's own frame (u = 0). The others' mean velocity jitters too, by
// kT/M for a total mass M of others, so ⟨½·m·|v − u|²⟩ = (f/2)·kT·(1 + m/M):
// each particle's energy is divided by (1 + m/M), which makes the reading
// exact in equilibrium. This is a kinetic temperature: a true temperature
// only in equilibrium, when the energies follow Maxwell–Boltzmann.

import { STAGE, drawnRadius } from "./stellar";
import { temperatureOfU } from "./sph";
import { inView, rotation } from "./view";
import {
  CLASSICAL_TYPES,
  ELECTRON_COLOR,
  KIND,
  LEVEL_COLORS,
  PC_PER_PX,
  GALAXY_MASS_UNIT,
  KMS_PER_PX_FRAME,
  KPC_PER_PX,
  nfwEnclosedMass,
  PROTON_COLOR,
  WORLD_HEIGHT,
  WORLD_WIDTH,
  hexToRgb,
  levelRadius,
  toEV,
} from "./physics";

const FLOW_COLS = 8;
const FLOW_ROWS = 6;
// Fewest other particles a region (or the box) needs to define a flow.
const FLOW_MIN_OTHERS = 8;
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

// Star colour by surface temperature (approximate blackbody colours):
// cool red → orange → Sun-like yellow-white → white → hot blue.
const TEMP_STOPS = [
  [2500, [1, 0.35, 0.2]],
  [3500, [1, 0.55, 0.3]],
  [5000, [1, 0.8, 0.5]],
  [6000, [1, 0.95, 0.85]],
  [8000, [0.95, 0.95, 1]],
  [15000, [0.7, 0.8, 1]],
  [30000, [0.55, 0.65, 1]],
];
export function temperatureColor(T) {
  if (T <= TEMP_STOPS[0][0]) return TEMP_STOPS[0][1];
  for (let k = 1; k < TEMP_STOPS.length; k++) {
    const [t1, c1] = TEMP_STOPS[k];
    if (T <= t1) {
      const [t0, c0] = TEMP_STOPS[k - 1];
      const f = Math.log(T / t0) / Math.log(t1 / t0);
      return c0.map((c, j) => c + f * (c1[j] - c));
    }
  }
  return TEMP_STOPS[TEMP_STOPS.length - 1][1];
}
// Remnants: white dwarfs bright blue, neutron stars grey; black holes are
// drawn as a dark point with a faint grey rim (fill 0: transparent inside).
const WHITE_DWARF_RGB = [0.55, 0.75, 1];
const NEUTRON_STAR_RGB = [0.62, 0.62, 0.66];
const BLACK_HOLE_RIM_RGB = [0.42, 0.42, 0.46];

// Per-particle drawing style: (radius, r, g, b) and fill.
// starScale multiplies how big stars are drawn (display only, never the
// collision size).
export function particleStyle(engine, mode, style, fill, stellar, starScale = 1, galaxy = null) {
  const { n, kind, level, radius } = engine;
  if (mode === "galaxy") {
    galaxyStyle(engine, style, fill, starScale, galaxy);
    return;
  }
  if (mode === "tidal") {
    tidalStyle(engine, style, fill, starScale, galaxy || {});
    return;
  }
  if (mode === "gravity") {
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) {
        style[4 * i] = 0;
        continue;
      }
      // Living stars coloured by surface temperature, drawn by mass (heavy
      // stars stand out, so mass segregation is visible), giants bigger;
      // remnants small and in their own colours.
      const stage = stellar.stage[i];
      const rgb =
        stage === STAGE.WD
          ? WHITE_DWARF_RGB
          : stage === STAGE.NS
            ? NEUTRON_STAR_RGB
            : stage === STAGE.BH
              ? BLACK_HOLE_RIM_RGB
              : temperatureColor(stellar.temp[i]);
      style[4 * i] = Math.max(drawnRadius(stage, engine.mass[i], starScale), radius[i]);
      style[4 * i + 1] = rgb[0];
      style[4 * i + 2] = rgb[1];
      style[4 * i + 3] = rgb[2];
      fill[i] = stage === STAGE.BH ? 0 : 1;
    }
    return;
  }
  for (let i = 0; i < n; i++) {
    const k = kind[i];
    let r;
    let rgb;
    let f = 1;
    if (k === KIND.HIDDEN) {
      style[4 * i] = 0;
      continue;
    } else if (k === KIND.ATOM) {
      // Ground state: a small solid dot. Excited: a soft glow the size of
      // the orbit (no rim), fainter the higher the level, so a gas of big
      // excited atoms reads as a haze rather than a pile of bubbles.
      const m = level[i];
      // The low excited levels' orbits are only a few px, so their glow
      // is at least 2.5·m px wide and brighter: an atom that has just
      // absorbed stands out from the ground-state dots.
      r = m > 1 ? Math.max(levelRadius(m), 2.5 * m) : Math.max(0.9, levelRadius(m));
      rgb = LEVEL_RGB[m];
      f = m === 2 ? -1.2 : m === 3 ? -0.45 : m > 1 ? -0.9 / m : 1;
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

// Coarse regions: an 8 × 6 grid over a flat box, 4 × 4 × 4 in a 3D box.
// Returns flowOf(i, out), which writes into out the flow velocity particle i
// is measured against (see the header) and returns the factor 1 + m/M that
// its kinetic energy is divided by.
function localFlow(engine) {
  const { n, x, y, z, vx, vy, vz, mass, kind } = engine;
  const width = engine.width || WORLD_WIDTH;
  const height = engine.height || WORLD_HEIGHT;
  const depth = engine.depth || 0;
  const [nx, ny, nz] = depth > 0 ? [4, 4, 4] : [FLOW_COLS, FLOW_ROWS, 1];
  const cells = nx * ny * nz;
  const m = new Float64Array(cells);
  const px = new Float64Array(cells);
  const py = new Float64Array(cells);
  const pz = new Float64Array(cells);
  const count = new Int32Array(cells);
  const cellOf = new Int32Array(n);
  let boxM = 0;
  let boxX = 0;
  let boxY = 0;
  let boxZ = 0;
  let boxCount = 0;
  const bin = (v, size, k) => Math.min(k - 1, Math.max(0, Math.floor((v / size) * k)));
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) continue;
    const c =
      (depth > 0 ? bin(z[i], depth, nz) * nx * ny : 0) +
      bin(y[i], height, ny) * nx +
      bin(x[i], width, nx);
    cellOf[i] = c;
    const vzi = vz ? vz[i] : 0;
    m[c] += mass[i];
    px[c] += mass[i] * vx[i];
    py[c] += mass[i] * vy[i];
    pz[c] += mass[i] * vzi;
    count[c]++;
    boxM += mass[i];
    boxX += mass[i] * vx[i];
    boxY += mass[i] * vy[i];
    boxZ += mass[i] * vzi;
    boxCount++;
  }
  const flowOf = (i, out) => {
    const mi = mass[i];
    const pxi = mi * vx[i];
    const pyi = mi * vy[i];
    const pzi = vz ? mi * vz[i] : 0;
    const c = cellOf[i];
    if (count[c] - 1 >= FLOW_MIN_OTHERS && m[c] - mi > 0) {
      const rest = m[c] - mi;
      out[0] = (px[c] - pxi) / rest;
      out[1] = (py[c] - pyi) / rest;
      out[2] = (pz[c] - pzi) / rest;
      return 1 + mi / rest;
    } else if (boxCount - 1 >= FLOW_MIN_OTHERS && boxM - mi > 0) {
      const rest = boxM - mi;
      out[0] = (boxX - pxi) / rest;
      out[1] = (boxY - pyi) / rest;
      out[2] = (boxZ - pzi) / rest;
      return 1 + mi / rest;
    }
    out[0] = out[1] = out[2] = 0;
    return 1;
  };
  return flowOf;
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
  // Flat worlds have no z (zeros stand in).
  const z = engine.z || new Float64Array(n);
  const vz = engine.vz || new Float64Array(n);
  const cell = Math.max(4 * softening, 12);
  const cols = Math.ceil((engine.width || WORLD_WIDTH) / cell);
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
          const d = (x[p] - x[e]) ** 2 + (y[p] - y[e]) ** 2 + (z[p] - z[e]) ** 2;
          if (d < bestD) {
            bestD = d;
            best = p;
          }
        }
      }
    }
    if (best < 0) continue;
    const mu = (mass[e] * mass[best]) / (mass[e] + mass[best]);
    const u2 = (vx[best] - vx[e]) ** 2 + (vy[best] - vy[e]) ** 2 + (vz[best] - vz[e]) ** 2;
    const E =
      0.5 * mu * u2 + (electric * charge[e] * charge[best]) / Math.sqrt(bestD + softening ** 2);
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

// Saha's equation for the ionized fraction x of hydrogen with levels
// 1…nmax, at temperature kT (in Ry) and the box's mean nucleus density:
// x²/(1 − x) = (g_e·g_p/Z)·(μkT/(2πħ²))^(d/2) / n, with Z = Σ 2m²·e^(−E_m/kT)
// (energies below the continuum), g_e = 2 (spin) and g_p = 1, d = 3 in a box
// and 2 in a flat one, where the charges move in a plane. null when it
// doesn't apply.
function sahaFraction(engine, nmax, kT, dims) {
  const s = engine.saha;
  if (!s || !(kT > 0)) return null;
  const { n, kind } = engine;
  let nuclei = 0;
  for (let i = 0; i < n; i++) if (kind[i] === KIND.ATOM || kind[i] === KIND.POSITIVE) nuclei++;
  if (!nuclei) return null;
  let Z = 0;
  for (let m = 1; m <= nmax; m++) Z += 2 * m * m * Math.exp(1 / (m * m * kT));
  const thermal = Math.pow((s.mu * kT) / (2 * Math.PI * s.hbar * s.hbar), dims / 2);
  const r = ((2 / Z) * thermal) / (nuclei / s.space);
  if (!Number.isFinite(r)) return null;
  return r > 1e6 ? 1 : (-r + Math.sqrt(r * r + 4 * r)) / 2;
}

export function measure(engine, mode, nmax) {
  const { n, x, vx, vy, vz, mass, kind, level } = engine;
  const flowOf = localFlow(engine);
  const u = [0, 0, 0];
  const species = SPECIES[mode];
  const dims = vz ? 3 : 2;
  const out = { species: {}, transfer: [], dims, width: engine.width || WORLD_WIDTH };
  const values = new Float64Array(n);

  let totalKinetic = 0;
  let totalCount = 0;
  for (const s of species) {
    let count = 0;
    let sum = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] !== s.kind) continue;
      const jitter = flowOf(i, u);
      const dvx = vx[i] - u[0];
      const dvy = vy[i] - u[1];
      const dvz = vz ? vz[i] - u[2] : 0;
      const ke = (0.5 * mass[i] * (dvx * dvx + dvy * dvy + dvz * dvz)) / jitter;
      values[count++] = toEV(ke);
      sum += ke;
    }
    if (!count) continue;
    const kT = toEV(((2 / dims) * sum) / count);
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
  out.kT = totalCount ? toEV(((2 / dims) * totalKinetic) / totalCount) : 0;

  if (mode === "atomic") {
    const levels = new Array(nmax + 1).fill(0);
    let ions = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.ATOM) levels[level[i]]++;
      else if (kind[i] === KIND.POSITIVE) ions++;
    }
    out.levels = levels;
    out.ions = ions;
    if (engine.beamOn) {
      const sp = engine.spectrometer;
      out.spectrometer = {
        incident: Float32Array.from(sp.incident),
        transmitted: Float32Array.from(sp.transmitted),
        minEV: sp.minEV,
        maxEV: sp.maxEV,
      };
      out.transfer.push(out.spectrometer.incident.buffer, out.spectrometer.transmitted.buffer);
    }
    out.saha = sahaFraction(
      engine,
      nmax,
      totalCount ? ((2 / dims) * totalKinetic) / totalCount : 0,
      dims,
    );
    // Line shifts from the fields (Stark and Zeeman), while fields are on.
    if (engine.fieldsOn && engine.shiftRangeEV > 0) {
      out.shifts = Float32Array.from(engine.lineShifts);
      out.shiftRangeEV = engine.shiftRangeEV;
      out.transfer.push(out.shifts.buffer);
    }
  } else if (engine.electric !== 0) {
    out.pairs = boundPairs(engine);
    out.transfer.push(out.pairs.counts.buffer);
  }
  out.spectrum = Float32Array.from(engine.spectrum);
  out.spectrumPending = engine.spectrumPending ? engine.spectrumPending() : 0;
  out.transfer.push(out.spectrum.buffer);
  return out;
}

// ---------------------------------------------------------------- stars

const PROFILE_BINS = 24;
const PROFILE_MIN = 1; // px
const PROFILE_MAX = 1000; // px

// Cluster structure, measured around the centre of mass:
// - Lagrangian radii (radii holding 10%, 50%, 90% of the mass);
// - virial ratio Q = 2K/|W| (≈ 1 once the system has relaxed);
// - surface density profile Σ(r);
// - radial phase space (r, v_r);
// - mass segregation: mean stellar mass inside r10 vs overall.
const HR_SAMPLES = 2500;

export function measureGravity(engine, totalMassAtStart, stellar, view) {
  const R = rotation(view);
  const { n, x, y, vx, vy, mass, kind } = engine;
  // 3D clusters have z; flat ones are treated as z = 0.
  const is3d = !!engine.z;
  const z = engine.z || new Float64Array(n);
  const vz = engine.vz || new Float64Array(n);
  let M = 0;
  let cx = 0;
  let cy = 0;
  let cz = 0;
  let cvx = 0;
  let cvy = 0;
  let cvz = 0;
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) continue;
    M += mass[i];
    cx += mass[i] * x[i];
    cy += mass[i] * y[i];
    cz += mass[i] * z[i];
    cvx += mass[i] * vx[i];
    cvy += mass[i] * vy[i];
    cvz += mass[i] * vz[i];
    count++;
  }
  cx /= M;
  cy /= M;
  cz /= M;
  cvx /= M;
  cvy /= M;
  cvz /= M;

  const ids = new Int32Array(count);
  const r = new Float64Array(n);
  const vr = new Float64Array(n);
  let kinetic = 0;
  let outside = 0;
  let k = 0;
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) continue;
    const dx = x[i] - cx;
    const dy = y[i] - cy;
    const dz = z[i] - cz;
    const ux = vx[i] - cvx;
    const uy = vy[i] - cvy;
    const uz = vz[i] - cvz;
    r[i] = Math.hypot(dx, dy, dz);
    vr[i] = r[i] > 0 ? (dx * ux + dy * uy + dz * uz) / r[i] : 0;
    kinetic += 0.5 * mass[i] * (ux * ux + uy * uy + uz * uz);
    if (!inView(view, R, x[i], y[i], z[i])) outside++;
    ids[k++] = i;
  }
  ids.sort((a, b) => r[a] - r[b]);

  const lagrange = [0.1, 0.5, 0.9].map(() => 0);
  const fractions = [0.1, 0.5, 0.9];
  let enclosed = 0;
  let f = 0;
  let coreMass = 0;
  let coreCount = 0;
  for (let a = 0; a < count && f < 3; a++) {
    const i = ids[a];
    enclosed += mass[i];
    if (f === 0) {
      coreMass += mass[i];
      coreCount++;
    }
    while (f < 3 && enclosed >= fractions[f] * M) lagrange[f++] = r[i] * PC_PER_PX;
  }

  // Density on logarithmic radial bins: surface density Σ (M☉/pc²) on
  // annuli for a flat cluster, volume density ρ (M☉/pc³) on shells in 3D.
  const profile = new Float32Array(PROFILE_BINS);
  const logMin = Math.log10(PROFILE_MIN);
  const logStep = (Math.log10(PROFILE_MAX) - logMin) / PROFILE_BINS;
  for (let a = 0; a < count; a++) {
    const i = ids[a];
    const b = Math.floor((Math.log10(Math.max(r[i], PROFILE_MIN)) - logMin) / logStep);
    if (b >= 0 && b < PROFILE_BINS) profile[b] += mass[i];
  }
  for (let b = 0; b < PROFILE_BINS; b++) {
    const r0 = 10 ** (logMin + b * logStep) * PC_PER_PX;
    const r1 = 10 ** (logMin + (b + 1) * logStep) * PC_PER_PX;
    profile[b] /= is3d ? (4 / 3) * Math.PI * (r1 ** 3 - r0 ** 3) : Math.PI * (r1 * r1 - r0 * r0);
  }

  // Phase-space sample (r in pc, v_r in px/frame), with masses for colour.
  const stride = Math.max(1, Math.ceil(count / PHASE_SAMPLES));
  const samples = Math.ceil(count / stride);
  const pr = new Float32Array(samples);
  const pv = new Float32Array(samples);
  const pm = new Float32Array(samples);
  const pt = new Float32Array(samples);
  for (let a = 0, s = 0; a < count && s < samples; a += stride, s++) {
    const i = ids[a];
    pr[s] = r[i] * PC_PER_PX;
    pv[s] = vr[i];
    pm[s] = mass[i];
    pt[s] = stellar.stage[i] >= STAGE.NS ? 0 : stellar.temp[i];
  }

  // HR diagram sample (log T, log L) and population counts. Neutron stars
  // have no place on it (and are counted separately).
  const stageCounts = [0, 0, 0, 0, 0];
  const hrStride = Math.max(1, Math.ceil(count / HR_SAMPLES));
  const hrT = [];
  const hrL = [];
  const hrStage = [];
  for (let a = 0; a < count; a++) {
    const i = ids[a];
    const st = stellar.stage[i];
    stageCounts[st]++;
    if (st >= STAGE.NS || a % hrStride !== 0) continue;
    hrT.push(Math.log10(stellar.temp[i]));
    hrL.push(Math.log10(Math.max(stellar.lum[i], 1e-6)));
    hrStage.push(st);
  }
  const hr = {
    logT: Float32Array.from(hrT),
    logL: Float32Array.from(hrL),
    stage: Int8Array.from(hrStage),
  };

  const W = engine.energy().potential;
  return {
    hr,
    stageCounts,
    stellarAge: stellar.age,
    stars: count,
    outside,
    lagrange,
    virial: W !== 0 ? (2 * kinetic) / Math.abs(W) : 0,
    meanMass: M / count,
    coreMeanMass: coreCount ? coreMass / coreCount : 0,
    is3d,
    profile: {
      values: profile,
      minPc: PROFILE_MIN * PC_PER_PX,
      maxPc: PROFILE_MAX * PC_PER_PX,
      volume: is3d,
    },
    phase: { r: pr, v: pv, m: pm, t: pt },
    totalMassAtStart,
    transfer: [
      profile.buffer,
      pr.buffer,
      pv.buffer,
      pm.buffer,
      hr.logT.buffer,
      hr.logL.buffer,
      hr.stage.buffer,
      pt.buffer,
    ],
  };
}

// ---------------------------------------------------------------- galaxy

const APPROACHING_RGB = [0.3, 0.55, 1];
const RECEDING_RGB = [1, 0.3, 0.25];
// Velocity map colour scale: ±250 km/s ≈ ±2.56 px/frame.
const VELOCITY_SCALE = 2.56;

// Galaxy particles: warm star light, or (velocity map) coloured by the speed
// along the line of sight, as radio and optical velocity maps show it:
// blue = coming towards you, red = moving away.
// Gas is drawn as soft glows that add up where it is dense (clouds, arms),
// sized by the region each gas particle stands for, coloured by its state:
// cold gas blue-grey (as hydrogen maps show it), warm pale orange, hot faint
// violet, and pink where young stars light it up (HII regions).
const COLD_GAS_RGB = [0.45, 0.6, 0.85];
const WARM_GAS_RGB = [1, 0.7, 0.45];
const HOT_GAS_RGB = [0.7, 0.6, 1];
const LIT_GAS_RGB = [1, 0.35, 0.6];
const GAS_GLOW = -0.16; // strength of one gas particle's glow

function gasColor(T) {
  if (T < 5e4) return COLD_GAS_RGB;
  if (T < 5e5) return WARM_GAS_RGB;
  return HOT_GAS_RGB;
}

// Colour of a stellar population by age (Myr): young ones are blue-white
// (their massive stars still shine), then white, yellow, and orange-red as
// only the small, long-lived stars remain.
const AGE_STOPS = [
  [10, [0.65, 0.8, 1]],
  [100, [0.9, 0.93, 1]],
  [1000, [1, 0.93, 0.78]],
  [5000, [1, 0.8, 0.55]],
  [12000, [1, 0.6, 0.4]],
];
function populationColor(age) {
  if (age <= AGE_STOPS[0][0]) return AGE_STOPS[0][1];
  for (let k = 1; k < AGE_STOPS.length; k++) {
    const [a1, c1] = AGE_STOPS[k];
    if (age <= a1) {
      const [a0, c0] = AGE_STOPS[k - 1];
      const f = Math.log(age / a0) / Math.log(a1 / a0);
      return c0.map((c, j) => c + f * (c1[j] - c));
    }
  }
  return AGE_STOPS[AGE_STOPS.length - 1][1];
}

function galaxyStyle(engine, style, fill, scale, { velocityMap, R }) {
  const { n, kind, vx, vy, vz } = engine;
  const hydro = engine.hydro;
  const birth = engine.birth;
  const clock = engine.time;
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) {
      style[4 * i] = 0;
      continue;
    }
    const isGas = kind[i] === KIND.GAS;
    if (kind[i] === KIND.BLACK_HOLE) {
      // A glow that grows with the black hole's luminosity (dim when quiet).
      const L = engine.blackHole?.luminosity || 0;
      const bright = Math.min(1, Math.max(0, Math.log10(L + 1) - 8) / 5);
      style[4 * i] = (1.5 + 6 * bright) * scale;
      style[4 * i + 1] = 0.5 + 0.5 * bright;
      style[4 * i + 2] = 0.45 + 0.45 * bright;
      style[4 * i + 3] = 0.5 + 0.3 * bright;
      fill[i] = 0.15 + 0.5 * bright;
      continue;
    }
    let rgb;
    let size;
    let f;
    if (isGas) {
      rgb = hydro.litUntil[i] > clock ? LIT_GAS_RGB : gasColor(temperatureOfU(hydro.u[i]));
      size = Math.min(14, Math.max(2.5, 1.2 * hydro.h[i]));
      f = GAS_GLOW;
    } else {
      const age = birth ? clock - birth[i] : 3000;
      rgb = populationColor(Math.max(1, age));
      // Young populations are brighter (bigger); old ones dimmer.
      size = age < 100 ? 1.1 : age < 3000 ? 0.85 : 0.7;
      f = 1;
    }
    if (velocityMap) {
      // Rotated z points at the camera: positive = approaching.
      const vlos = R[6] * vx[i] + R[7] * vy[i] + R[8] * vz[i];
      const t = Math.max(-1, Math.min(1, vlos / VELOCITY_SCALE));
      const end = t > 0 ? APPROACHING_RGB : RECEDING_RGB;
      const a = Math.abs(t);
      rgb = [0, 1, 2].map((k) => 0.85 + (end[k] - 0.85) * a);
    }
    style[4 * i] = size * scale;
    style[4 * i + 1] = rgb[0];
    style[4 * i + 2] = rgb[1];
    style[4 * i + 3] = rgb[2];
    fill[i] = f;
  }
}

// Tidal tails: stars coloured by age, like the Galaxy tab (old spheroids
// red-gold, discs whiter, newborn stars blue), or by the galaxy they started
// in (`originColors`: who ends up where); gas as soft glows; each galaxy's
// centre a soft glow.
export const TIDAL_RGB = [
  // first galaxy (blue): inner, outer
  [
    [0.85, 0.9, 1],
    [0.5, 0.68, 1],
  ],
  // second galaxy (gold to orange)
  [
    [1, 0.88, 0.55],
    [1, 0.55, 0.38],
  ],
];
function tidalStyle(engine, style, fill, scale, { originColors }) {
  const { n, kind, home, start, birth, hydro } = engine;
  const clock = engine.time;
  for (let i = 0; i < n; i++) {
    const [inner, outer] = TIDAL_RGB[home[i]] || TIDAL_RGB[0];
    if (kind[i] === KIND.BLACK_HOLE) {
      const big = engine.galaxies[home[i]].disc >= 100;
      const rgb = originColors ? inner : [1, 0.9, 0.75];
      style[4 * i] = (big ? 16 : 10) * scale;
      style[4 * i + 1] = rgb[0];
      style[4 * i + 2] = rgb[1];
      style[4 * i + 3] = rgb[2];
      fill[i] = -0.9;
      continue;
    }
    let rgb;
    let size = 0.8;
    let f = 1;
    if (kind[i] === KIND.GAS) {
      rgb = hydro.litUntil[i] > clock ? LIT_GAS_RGB : gasColor(temperatureOfU(hydro.u[i]));
      if (originColors) rgb = TIDAL_RGB[home[i]][1];
      size = Math.min(10, Math.max(2, 1.2 * hydro.h[i]));
      f = GAS_GLOW;
    } else if (originColors) {
      const t = Math.min(1, Math.max(0, (start[i] - 0.15) / 0.6));
      rgb = inner.map((c, k) => c + t * (outer[k] - c));
    } else {
      const age = clock - birth[i];
      rgb = populationColor(Math.max(1, age));
      if (age < 100) size = 1.1;
    }
    style[4 * i] = size * scale;
    style[4 * i + 1] = rgb[0];
    style[4 * i + 2] = rgb[1];
    style[4 * i + 3] = rgb[2];
    fill[i] = f;
  }
}

const CURVE_BINS = 24;
const CURVE_MAX_KPC = 30;

// Rotation curve and mass budget, measured around the centre of mass:
// - measured: mean speed around the centre (in the disc plane) per ring,
//   from stars and cold gas;
// - visible: what the visible mass alone could hold, √(G·M_visible(<r)/r)
//   (spherical approximation);
// - dark matter: √(G·M_halo(<r)/r) for the halo;
// - with both: √(visible² + dark²).
export function measureGalaxy(engine, run, view) {
  const { n, x, y, z, vx, vy, mass, kind } = engine;
  const G = run.G;
  const halo = engine.haloEnabled ? run.halo : null;
  let M = 0;
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) continue;
    M += mass[i];
    cx += mass[i] * x[i];
    cy += mass[i] * y[i];
    cz += mass[i] * z[i];
  }
  cx /= M;
  cy /= M;
  cz /= M;
  const binPx = CURVE_MAX_KPC / KPC_PER_PX / CURVE_BINS;
  const vSum = new Float64Array(CURVE_BINS);
  const vCount = new Float64Array(CURVE_BINS);
  const shellMass = new Float64Array(CURVE_BINS);
  let gasMass = 0;
  let starMass = 0;
  const R = rotation(view);
  let outside = 0;
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) continue;
    const dx = x[i] - cx;
    const dy = y[i] - cy;
    const dz = z[i] - cz;
    const rPlane = Math.hypot(dx, dy);
    const r = Math.hypot(dx, dy, dz);
    const bPlane = Math.floor(rPlane / binPx);
    // Rotation is measured from stars and cold gas, as astronomers do; hot
    // gas is held up by its pressure, not by rotation.
    const tracer = kind[i] !== KIND.GAS || temperatureOfU(engine.hydro.u[i]) < 3e4;
    if (tracer && bPlane < CURVE_BINS && rPlane > 0) {
      vSum[bPlane] += (dx * vy[i] - dy * vx[i]) / rPlane;
      vCount[bPlane]++;
    }
    const b = Math.floor(r / binPx);
    if (b < CURVE_BINS) {
      shellMass[b] += mass[i];
      if (kind[i] === KIND.GAS) gasMass += mass[i];
      else if (kind[i] !== KIND.BLACK_HOLE) starMass += mass[i];
    }
    if (!inView(view, R, x[i], y[i], z[i])) outside++;
  }
  const kms = (v) => v * KMS_PER_PX_FRAME;
  const radius = [];
  const measured = [];
  const visible = [];
  const dark = [];
  const total = [];
  let enclosed = 0;
  for (let b = 0; b < CURVE_BINS; b++) {
    enclosed += shellMass[b];
    const rOuter = (b + 1) * binPx;
    const rMid = (b + 0.5) * binPx;
    radius.push(rMid * KPC_PER_PX);
    measured.push(vCount[b] >= 5 ? kms(vSum[b] / vCount[b]) : null);
    const vVis = Math.sqrt((G * enclosed) / rOuter);
    const vDark = halo ? Math.sqrt((G * nfwEnclosedMass(rOuter, halo)) / rOuter) : 0;
    visible.push(kms(vVis));
    dark.push(halo ? kms(vDark) : null);
    total.push(kms(Math.hypot(vVis, vDark)));
  }
  const within = CURVE_MAX_KPC / KPC_PER_PX;
  return {
    curve: { radius, measured, visible, dark, total },
    budget: {
      radiusKpc: CURVE_MAX_KPC,
      visible: enclosed * GALAXY_MASS_UNIT,
      stars: starMass * GALAXY_MASS_UNIT,
      gas: gasMass * GALAXY_MASS_UNIT,
      dark: halo ? nfwEnclosedMass(within, halo) * GALAXY_MASS_UNIT : 0,
    },
    darkMatter: !!halo,
    builtWithDarkMatter: !!run.halo,
    particles: n,
    outside,
    transfer: [],
  };
}
