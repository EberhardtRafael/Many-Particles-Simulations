// Initial conditions for both models.

import {
  G_GALAXY,
  KPC_PER_PX,
  nfwEnclosedMass,
  A0,
  CROSSING_FRAMES,
  G_PX_MSUN_MYR,
  CLASSICAL_TYPES,
  KIND,
  MAX_LEVEL,
  REAL_MASS_RATIO,
  WORLD_HEIGHT,
  WORLD_WIDTH,
  fromEV,
  levelRadius,
  starRadius,
} from "./physics";

export const classicalTypes = (settings) =>
  Object.keys(settings.chargeTypes).filter((t) => settings.chargeTypes[t]);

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

// ---------------------------------------------------------------- stars

const CLUSTER_RADIUS = 220; // px
export const STAR_SOFTENING = 1; // px

// Salpeter initial mass function dN/dm ∝ m^-2.35 between 0.2 and 40 M☉
// (high enough that the heaviest stars end as black holes).
function salpeterMass() {
  const a = 1 - 2.35;
  const lo = 0.2 ** a;
  const hi = 40 ** a;
  return (lo + Math.random() * (hi - lo)) ** (1 / a);
}

// Plummer sphere of scale b, cut at 6b. Seen flat (2D) the radius is drawn
// from the projected profile M(<R) = R² / (R² + b²); in 3D from the real one,
// M(<r) = r³ / (r² + b²)^(3/2).
function plummerRadius(b, is3d) {
  for (;;) {
    const u = Math.random();
    const r = is3d ? b / Math.sqrt(u ** (-2 / 3) - 1) : b * Math.sqrt(u / (1 - u));
    if (r < 6 * b) return r;
  }
}

// Random direction scaled to r: in the plane (2D) or on the sphere (3D).
function randomOffset(r, is3d) {
  if (!is3d) {
    const t = 2 * Math.PI * Math.random();
    return [r * Math.cos(t), r * Math.sin(t), 0];
  }
  const cosT = 2 * Math.random() - 1;
  const sinT = Math.sqrt(1 - cosT * cosT);
  const p = 2 * Math.PI * Math.random();
  return [r * sinT * Math.cos(p), r * sinT * Math.sin(p), r * cosT];
}

// Uniform disc (2D) or uniform ball (3D) of radius R.
const uniformRadius = (R, is3d) =>
  is3d ? R * Math.cbrt(Math.random()) : R * Math.sqrt(Math.random());

// Gravitational potential energy (softened), O(N²), once at setup.
function potentialEnergy(state, G, eps2) {
  const { n, x, y, mass } = state;
  const z = state.z;
  let w = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = x[i] - x[j];
      const dy = y[i] - y[j];
      const dz = z ? z[i] - z[j] : 0;
      w -= (G * mass[i] * mass[j]) / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
    }
  }
  return w;
}

// Stars: positions from the chosen structure (a disc in 2D, a ball in 3D),
// a velocity "shape" (random dispersion plus optional rotation about the
// axis facing the viewer), then one global scale so the virial ratio
// Q = 2K/|W| matches the setting. G is chosen so the crossing time is about
// CROSSING_FRAMES frames; the frame duration in Myr follows from G.
export function createGravity(settings) {
  const n = settings.numberOfStars;
  const is3d = settings.space === "3d";
  const state = emptyState(n);
  if (is3d) {
    state.z = new Float64Array(n);
    state.vz = new Float64Array(n);
  }
  const zs = state.z || new Float64Array(n);
  const vzs = state.vz || new Float64Array(n);
  const cx = WORLD_WIDTH / 2;
  const cy = WORLD_HEIGHT / 2;
  const R = CLUSTER_RADIUS;
  let totalMass = 0;
  for (let i = 0; i < n; i++) {
    state.mass[i] = settings.masses === "salpeter" ? salpeterMass() : 1;
    state.radius[i] = starRadius(state.mass[i], settings.starSize);
    state.kind[i] = KIND.NEUTRAL;
    totalMass += state.mass[i];
  }
  const G = R ** 3 / (totalMass * CROSSING_FRAMES ** 2);

  const place = (i, [dx, dy, dz]) => {
    state.x[i] = dx;
    state.y[i] = dy;
    zs[i] = dz;
  };
  const dispersion = new Float64Array(n); // relative random speed per star
  if (settings.structure === "clumps") {
    const clumps = 7;
    const centers = Array.from({ length: clumps }, () =>
      randomOffset(uniformRadius(R, is3d), is3d),
    );
    const b = R / 10;
    for (let i = 0; i < n; i++) {
      const c = centers[i % clumps];
      const r = plummerRadius(b, is3d);
      const o = randomOffset(r, is3d);
      place(i, [c[0] + o[0], c[1] + o[1], c[2] + o[2]]);
      // Each clump starts in its own equilibrium (Plummer σ² ∝ 1/√(r²+b²));
      // the clumps themselves start at rest and fall together.
      dispersion[i] = Math.sqrt(1 / Math.sqrt(r * r + b * b));
    }
  } else if (settings.structure === "plummer") {
    const b = R / 3;
    for (let i = 0; i < n; i++) {
      const r = plummerRadius(b, is3d);
      place(i, randomOffset(r, is3d));
      dispersion[i] = Math.sqrt(1 / Math.sqrt(r * r + b * b));
    }
  } else {
    for (let i = 0; i < n; i++) {
      place(i, randomOffset(uniformRadius(R, is3d), is3d));
      dispersion[i] = 1;
    }
  }

  // Rotation about the axis facing the viewer: a fraction of the circular
  // speed v_c² = G·M(<r)/r, along the direction of rotation in the plane.
  const dist = (i) => Math.hypot(state.x[i], state.y[i], zs[i]);
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => dist(a) - dist(b));
  let enclosed = 0;
  const rotX = new Float64Array(n);
  const rotY = new Float64Array(n);
  for (const i of order) {
    enclosed += state.mass[i];
    const r = dist(i) || 1e-9;
    const rPlane = Math.hypot(state.x[i], state.y[i]) || 1e-9;
    const vc = Math.sqrt((G * enclosed) / Math.sqrt(r * r + STAR_SOFTENING ** 2));
    const v = settings.spin * vc;
    rotX[i] = (-v * state.y[i]) / rPlane;
    rotY[i] = (v * state.x[i]) / rPlane;
  }

  let kRandom = 0;
  let kRotation = 0;
  for (let i = 0; i < n; i++) {
    const s = dispersion[i];
    state.vx[i] = s * gaussian();
    state.vy[i] = s * gaussian();
    vzs[i] = is3d ? s * gaussian() : 0;
    kRandom += 0.5 * state.mass[i] * (state.vx[i] ** 2 + state.vy[i] ** 2 + vzs[i] ** 2);
    kRotation += 0.5 * state.mass[i] * (rotX[i] ** 2 + rotY[i] ** 2);
  }

  for (let i = 0; i < n; i++) {
    state.x[i] += cx;
    state.y[i] += cy;
  }
  const W = potentialEnergy(state, G, STAR_SOFTENING ** 2);
  const target = (settings.virial * Math.abs(W)) / 2;
  // Rotation takes what it can of the kinetic budget; random motion the rest.
  const rotScale = kRotation > target ? Math.sqrt(target / kRotation) : 1;
  const randomTarget = Math.max(0, target - kRotation * rotScale ** 2);
  const randScale = kRandom > 0 ? Math.sqrt(randomTarget / kRandom) : 0;
  let px = 0;
  let py = 0;
  let pz = 0;
  for (let i = 0; i < n; i++) {
    state.vx[i] = randScale * state.vx[i] + rotScale * rotX[i];
    state.vy[i] = randScale * state.vy[i] + rotScale * rotY[i];
    vzs[i] *= randScale;
    px += state.mass[i] * state.vx[i];
    py += state.mass[i] * state.vy[i];
    pz += state.mass[i] * vzs[i];
  }
  for (let i = 0; i < n; i++) {
    state.vx[i] -= px / totalMass;
    state.vy[i] -= py / totalMass;
    vzs[i] -= pz / totalMass;
  }

  const frameMyr = Math.sqrt(G / G_PX_MSUN_MYR);
  return { state, G, frameMyr, totalMass };
}

// ---------------------------------------------------------------- galaxy

export const GALAXY_SOFTENING = 1.5; // px (0.15 kpc)
const DISC_SCALE = 3 / KPC_PER_PX; // exponential scale length 3 kpc
const DISC_HEIGHT = 0.3 / KPC_PER_PX; // scale height 0.3 kpc
// A Milky-Way-like dark matter halo: 10¹² M☉, scale radius 20 kpc.
export const GALAXY_HALO = { mass: 1000, rs: 20 / KPC_PER_PX, c: 10 };

// Circular speed at radius R from the mass inside it (spherical approx.).
const circularSpeed = (G, mass, R) => Math.sqrt((G * mass) / Math.max(R, GALAXY_SOFTENING));

// Gas temperatures as thermal energy per mass (see sph.js): 10⁴ K disc gas,
// 10⁶ K hot halo gas.
const U_1E4K = 0.0217;

// A rotating disc galaxy: star particles (each a population of stars) in an
// exponential disc, Σ ∝ e^(−R/Rd), moving at the circular speed set by the
// visible mass plus, if present, the dark matter halo, with a little random
// motion. Without dark matter the disc is set up spinning only as fast as
// its own mass can hold.
// Gas (settings.gas):
//   "disc": 40% of the particles are cool (10⁴ K) gas holding 20% of the
//     disc mass, in a thinner, wider disc with less random motion;
//   "cloud": a forming galaxy: all particles are hot (10⁶ K) gas in a slowly
//     rotating cloud 25 kpc across, which cools, settles and makes stars.
export function createGalaxy(settings) {
  const n = settings.numberOfParticles;
  const discMass = settings.discMass * 10; // settings in 10¹⁰ M☉; units 10⁹ M☉
  const halo = settings.darkMatter ? { ...GALAXY_HALO } : null;
  const gasMode = settings.gas || "none";
  // Central black hole (settings.blackHole): a seed of 10⁶ M☉ or 10⁸ M☉,
  // at rest in the centre, as one extra particle after the n others.
  const bhMass = { seed: 0.001, massive: 0.1 }[settings.blackHole] || 0;
  const total = n + (bhMass > 0 ? 1 : 0);
  const state = emptyState(total);
  state.z = new Float64Array(total);
  state.vz = new Float64Array(total);
  state.u = new Float64Array(total);
  const cx = WORLD_WIDTH / 2;
  const cy = WORLD_HEIGHT / 2;
  const R = new Float64Array(n); // cylindrical radius
  const phi = new Float64Array(n);
  const isGas = (i) => state.kind[i] === KIND.GAS;

  const gasCount = gasMode === "disc" ? Math.round(0.4 * n) : gasMode === "cloud" ? n : 0;
  const gasMass = gasMode === "disc" ? 0.2 * discMass : gasMode === "cloud" ? discMass : 0;
  for (let i = 0; i < n; i++) {
    const gasParticle = i < gasCount;
    state.kind[i] = gasParticle ? KIND.GAS : KIND.NEUTRAL;
    state.mass[i] = gasParticle ? gasMass / gasCount : (discMass - gasMass) / (n - gasCount);
    if (gasMode === "cloud") {
      // Uniform ball of radius 25 kpc.
      const r = (25 / KPC_PER_PX) * Math.cbrt(Math.random());
      const cosT = 2 * Math.random() - 1;
      const sinT = Math.sqrt(1 - cosT * cosT);
      phi[i] = 2 * Math.PI * Math.random();
      R[i] = r * sinT;
      state.z[i] = r * cosT;
      state.u[i] = 100 * U_1E4K; // 10⁶ K
    } else {
      const scale = gasParticle ? 1.5 * DISC_SCALE : DISC_SCALE;
      // R·e^(−R/Rd) (a ring of an exponential disc) is a Gamma(2) deviate.
      do {
        R[i] = -scale * Math.log(Math.random() * Math.random() || 1e-12);
      } while (R[i] > 8 * DISC_SCALE);
      phi[i] = 2 * Math.PI * Math.random();
      state.z[i] = (gasParticle ? 0.5 : 1) * DISC_HEIGHT * gaussian();
      if (gasParticle) state.u[i] = U_1E4K;
    }
    state.x[i] = R[i] * Math.cos(phi[i]);
    state.y[i] = R[i] * Math.sin(phi[i]);
  }
  const radiusOf = (i) => (gasMode === "cloud" ? Math.hypot(R[i], state.z[i]) : R[i]);
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => radiusOf(a) - radiusOf(b));
  let enclosed = 0;
  let px = 0;
  let py = 0;
  let pz = 0;
  for (const i of order) {
    enclosed += state.mass[i];
    const r = radiusOf(i);
    const total = enclosed + (halo ? nfwEnclosedMass(r, halo) : 0);
    const vc = circularSpeed(G_GALAXY, total, r);
    let vphi;
    let sigma;
    if (gasMode === "cloud") {
      // Slow rotation (it spins up as it contracts); pressure holds the rest.
      vphi = 0.35 * vc * (R[i] / Math.max(r, 1e-9));
      sigma = 0;
    } else {
      sigma = (isGas(i) ? 0.04 : 0.12) * vc;
      vphi = vc + sigma * gaussian() * 0.5;
    }
    const vr = sigma * gaussian();
    state.vx[i] = -vphi * Math.sin(phi[i]) + vr * Math.cos(phi[i]);
    state.vy[i] = vphi * Math.cos(phi[i]) + vr * Math.sin(phi[i]);
    state.vz[i] = 0.4 * sigma * gaussian();
    px += state.mass[i] * state.vx[i];
    py += state.mass[i] * state.vy[i];
    pz += state.mass[i] * state.vz[i];
  }
  for (let i = 0; i < n; i++) {
    state.vx[i] -= px / discMass;
    state.vy[i] -= py / discMass;
    state.vz[i] -= pz / discMass;
    state.x[i] += cx;
    state.y[i] += cy;
  }
  if (bhMass > 0) {
    state.kind[n] = KIND.BLACK_HOLE;
    state.mass[n] = bhMass;
    state.x[n] = cx;
    state.y[n] = cy;
  }
  // Orbital period at 8 kpc (the Sun's distance), to express time in turns.
  const R8 = 8 / KPC_PER_PX;
  let inside8 = 0;
  for (let i = 0; i < n; i++) if (R[i] < R8) inside8 += state.mass[i];
  const v8 = circularSpeed(G_GALAXY, inside8 + (halo ? nfwEnclosedMass(R8, halo) : 0), R8);
  return {
    state,
    G: G_GALAXY,
    halo,
    gas: gasCount > 0,
    agn: bhMass > 0 && gasCount > 0,
    frameMyr: 1,
    totalMass: discMass,
    period: (2 * Math.PI * R8) / v8,
  };
}
