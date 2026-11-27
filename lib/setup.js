// Initial conditions for both models.

import {
  A0,
  CLASSICAL_TYPES,
  KIND,
  MAX_LEVEL,
  REAL_MASS_RATIO,
  WORLD_HEIGHT,
  WORLD_WIDTH,
  fromEV,
  levelRadius,
} from "./physics";

export const classicalTypes = (settings) =>
  settings.useCharge
    ? Object.keys(settings.chargeTypes).filter((t) => settings.chargeTypes[t])
    : ["neutral"];

function emptyState(n) {
  return {
    n,
    x: new Float64Array(n),
    y: new Float64Array(n),
    vx: new Float64Array(n),
    vy: new Float64Array(n),
    mass: new Float64Array(n),
    charge: new Float64Array(n),
    radius: new Float64Array(n),
    kind: new Int8Array(n),
    level: new Int8Array(n),
  };
}

// Random non-overlapping positions (best effort when crowded), using a grid.
function placer(spacing, width, height, margin) {
  const cell = spacing;
  const cols = Math.ceil(width / cell);
  const grid = new Map();
  const xs = [];
  const ys = [];
  return () => {
    let px, py;
    for (let attempt = 0; attempt < 30; attempt++) {
      px = margin + Math.random() * (width - 2 * margin);
      py = margin + Math.random() * (height - 2 * margin);
      const cx = Math.floor(px / cell);
      const cy = Math.floor(py / cell);
      let free = true;
      for (let oy = -1; oy <= 1 && free; oy++) {
        for (let ox = -1; ox <= 1 && free; ox++) {
          for (const j of grid.get((cy + oy) * cols + cx + ox) || []) {
            if ((xs[j] - px) ** 2 + (ys[j] - py) ** 2 < spacing * spacing) {
              free = false;
              break;
            }
          }
        }
      }
      if (free) break;
    }
    const key = Math.floor(py / cell) * cols + Math.floor(px / cell);
    if (!grid.has(key)) grid.set(key, []);
    grid.get(key).push(xs.length);
    xs.push(px);
    ys.push(py);
    return [px, py];
  };
}

// Box–Muller normal deviate.
function gaussian() {
  let u = 0;
  while (u === 0) u = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
}

// Maxwell–Boltzmann velocities at temperature kT (Ry), then remove the net
// momentum so the box as a whole stays at rest.
function thermalize(state, kT) {
  let px = 0;
  let py = 0;
  let m = 0;
  for (let i = 0; i < state.n; i++) {
    if (state.kind[i] === KIND.HIDDEN) continue;
    const s = Math.sqrt(kT / state.mass[i]);
    state.vx[i] = s * gaussian();
    state.vy[i] = s * gaussian();
    px += state.mass[i] * state.vx[i];
    py += state.mass[i] * state.vy[i];
    m += state.mass[i];
  }
  if (m === 0 || state.n < 2) return;
  for (let i = 0; i < state.n; i++) {
    if (state.kind[i] === KIND.HIDDEN) continue;
    state.vx[i] -= px / m;
    state.vy[i] -= py / m;
  }
}

// Classical model. Charges are point particles whose Coulomb force is
// smoothed inside the particle size (softening); neutral particles are hard
// disks of that radius and collide with everything. (Hard contacts between
// attracting charges would be a numerical trap: pairs pressed together
// bounce endlessly and the integrator gains energy.)
// Masses are given in electron masses.
export function createClassical(settings) {
  const n = settings.numberOfParticles;
  const r = settings.particleRadius;
  const types = classicalTypes(settings);
  const state = emptyState(n);
  const place = placer(2 * r, WORLD_WIDTH, WORLD_HEIGHT, r);
  // (Charges are placed at least one particle size apart too.)
  for (let i = 0; i < n; i++) {
    const key = types[Math.floor(Math.random() * types.length)];
    const type = CLASSICAL_TYPES[key];
    [state.x[i], state.y[i]] = place();
    state.mass[i] = settings.masses[key] / REAL_MASS_RATIO;
    state.charge[i] = type.charge;
    state.radius[i] = type.charge === 0 ? r : 0;
    state.kind[i] = type.kind;
  }
  thermalize(state, fromEV(settings.temperature));
  return state;
}

// Highest Bohr level that fits at this density: an orbit larger than about
// half the distance between nuclei would overlap its neighbours, so those
// levels merge into the continuum ("pressure ionization").
export function maxLevelFor(numberOfNuclei) {
  const spacing = Math.sqrt((WORLD_WIDTH * WORLD_HEIGHT) / numberOfNuclei);
  return Math.max(2, Math.min(MAX_LEVEL, Math.floor(Math.sqrt(spacing / (2 * A0)))));
}

// Semi-classical model: N hydrogen nuclei, each with one electron, either
// bound in an atom (level n) or free. Every nucleus owns two slots so the
// particle count never changes: when an atom forms, one electron slot is
// hidden; when it ionizes, a hidden slot becomes the free electron.
export function createAtomic(settings) {
  const nuclei = settings.numberOfNuclei;
  const me = 1 / settings.massRatio;
  const state = emptyState(2 * nuclei);
  const plasma = settings.start === "plasma";
  const place = placer(plasma ? 0 : 2 * levelRadius(1), WORLD_WIDTH, WORLD_HEIGHT, 1);
  for (let k = 0; k < nuclei; k++) {
    const p = 2 * k;
    const e = 2 * k + 1;
    [state.x[p], state.y[p]] = place();
    if (plasma) {
      [state.x[e], state.y[e]] = place();
      state.kind[p] = KIND.POSITIVE;
      state.mass[p] = 1;
      state.charge[p] = 1;
      state.kind[e] = KIND.NEGATIVE;
      state.mass[e] = me;
      state.charge[e] = -1;
    } else {
      state.kind[p] = KIND.ATOM;
      state.level[p] = 1;
      state.mass[p] = 1 + me;
      state.radius[p] = levelRadius(1);
      state.kind[e] = KIND.HIDDEN;
      state.mass[e] = me;
    }
  }
  thermalize(state, fromEV(settings.temperature));
  return state;
}
