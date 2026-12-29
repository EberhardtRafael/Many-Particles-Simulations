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
  WALL_CLEARANCE,
} from "./physics";

export const classicalTypes = (settings) =>
  Object.keys(settings.chargeTypes).filter((t) => settings.chargeTypes[t]);

function emptyState(n, is3d = false) {
  return {
    n,
    x: new Float64Array(n),
    y: new Float64Array(n),
    vx: new Float64Array(n),
    vy: new Float64Array(n),
    ...(is3d ? { z: new Float64Array(n), vz: new Float64Array(n) } : {}),
    mass: new Float64Array(n),
    charge: new Float64Array(n),
    radius: new Float64Array(n),
    kind: new Int8Array(n),
    level: new Int8Array(n),
  };
}

// The box of the atom tabs. Flat: the 800 × 600 px frame. 3D: a cube with
// the same mean spacing between particles (count = particles, or nuclei for
// the Bohr tab), so densities, collision rates and the levels that fit
// (maxLevelFor) match the flat box: side = spacing · count^(1/3).
// scale (Classical particles' Box size) stretches every side by that factor,
// so the same particles get scale² (flat) or scale³ (3D) times the room.
export function atomBox(space, count, scale = 1) {
  if (space !== "3d") return { width: WORLD_WIDTH * scale, height: WORLD_HEIGHT * scale, depth: 0 };
  const spacing = Math.sqrt((WORLD_WIDTH * WORLD_HEIGHT) / Math.max(1, count));
  const side = spacing * Math.cbrt(Math.max(1, count)) * scale;
  return { width: side, height: side, depth: side };
}

// Random non-overlapping positions in a box (best effort when crowded),
// using a grid. depth = 0 places them in the plane z = 0.
function placer(spacing, { width, height, depth }, margin) {
  const cell = Math.max(spacing, 1e-6);
  const key = (px, py, pz) =>
    `${Math.floor(px / cell)},${Math.floor(py / cell)},${Math.floor(pz / cell)}`;
  const grid = new Map();
  const pos = [];
  return () => {
    let px, py, pz;
    for (let attempt = 0; attempt < 30; attempt++) {
      px = margin + Math.random() * (width - 2 * margin);
      py = margin + Math.random() * (height - 2 * margin);
      pz = depth > 0 ? margin + Math.random() * (depth - 2 * margin) : 0;
      if (spacing <= 0) break;
      const cx = Math.floor(px / cell);
      const cy = Math.floor(py / cell);
      const cz = Math.floor(pz / cell);
      let free = true;
      for (let oz = -1; oz <= 1 && free; oz++) {
        for (let oy = -1; oy <= 1 && free; oy++) {
          for (let ox = -1; ox <= 1 && free; ox++) {
            for (const j of grid.get(`${cx + ox},${cy + oy},${cz + oz}`) || []) {
              const [qx, qy, qz] = pos[j];
              if ((qx - px) ** 2 + (qy - py) ** 2 + (qz - pz) ** 2 < spacing * spacing) {
                free = false;
                break;
              }
            }
          }
        }
      }
      if (free) break;
    }
    const k = key(px, py, pz);
    if (!grid.has(k)) grid.set(k, []);
    grid.get(k).push(pos.length);
    pos.push([px, py, pz]);
    return [px, py, pz];
  };
}

// Box–Muller normal deviate.
function gaussian() {
  let u = 0;
  while (u === 0) u = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
}

// Maxwell–Boltzmann velocities at temperature kT (Ry), in 2 or 3
// dimensions, then remove the net momentum so the box as a whole stays at
// rest.
function thermalize(state, kT) {
  let px = 0;
  let py = 0;
  let pz = 0;
  let m = 0;
  for (let i = 0; i < state.n; i++) {
    if (state.kind[i] === KIND.HIDDEN) continue;
    const s = Math.sqrt(kT / state.mass[i]);
    state.vx[i] = s * gaussian();
    state.vy[i] = s * gaussian();
    px += state.mass[i] * state.vx[i];
    py += state.mass[i] * state.vy[i];
    if (state.vz) {
      state.vz[i] = s * gaussian();
      pz += state.mass[i] * state.vz[i];
    }
    m += state.mass[i];
  }
  if (m === 0 || state.n < 2) return;
  for (let i = 0; i < state.n; i++) {
    if (state.kind[i] === KIND.HIDDEN) continue;
    state.vx[i] -= px / m;
    state.vy[i] -= py / m;
    if (state.vz) state.vz[i] -= pz / m;
  }
}

// Classical model. Charges are point particles whose Coulomb force is
// smoothed inside the particle size (softening); neutral particles are hard
// disks (spheres in 3D) of that radius and collide with everything. (Hard contacts between
// attracting charges would be a numerical trap: pairs pressed together
// bounce endlessly and the integrator gains energy.)
// Masses are given in electron masses.
export function createClassical(settings) {
  const n = settings.numberOfParticles;
  const r = settings.particleRadius;
  const types = classicalTypes(settings);
  const box = atomBox(settings.space, n, Number(settings.boxScale) || 1);
  const state = emptyState(n, box.depth > 0);
  const place = placer(2 * r, box, r + WALL_CLEARANCE);
  // (Charges are placed at least one particle size apart too.)
  for (let i = 0; i < n; i++) {
    const key = types[Math.floor(Math.random() * types.length)];
    const type = CLASSICAL_TYPES[key];
    const [px, py, pz] = place();
    state.x[i] = px;
    state.y[i] = py;
    if (state.z) state.z[i] = pz;
    state.mass[i] = settings.masses[key] / REAL_MASS_RATIO;
    state.charge[i] = type.charge;
    state.radius[i] = type.charge === 0 ? r : 0;
    state.kind[i] = type.kind;
  }
  thermalize(state, fromEV(settings.temperature));
  return { state, box };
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
  const box = atomBox(settings.space, nuclei);
  const state = emptyState(2 * nuclei, box.depth > 0);
  const plasma = settings.start === "plasma";
  const place = placer(plasma ? 0 : 2 * levelRadius(1), box, levelRadius(1) + WALL_CLEARANCE);
  const put = (i) => {
    const [px, py, pz] = place();
    state.x[i] = px;
    state.y[i] = py;
    if (state.z) state.z[i] = pz;
  };
  for (let k = 0; k < nuclei; k++) {
    const p = 2 * k;
    const e = 2 * k + 1;
    put(p);
    if (plasma) {
      put(e);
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
  return { state, box };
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

// Gas temperatures as thermal energy per mass (see sph.js): 10⁴ K disc gas,
// 10⁶ K hot halo gas.
const U_1E4K = 0.0217;
const BULGE_SCALE = 0.7 / KPC_PER_PX; // Hernquist scale radius
const STELLAR_HALO = [2 / KPC_PER_PX, 40 / KPC_PER_PX]; // radial range

// Galaxy types for the Galaxy tab. Arms and bars are not drawn in: they grow
// by themselves (the disc's own gravity amplifies small ripples) when the
// disc is cold enough (Toomre Q near 1) and heavy enough compared with the
// dark matter where it lies; a hot disc (high Q) stays smooth.
// - bulge: share of the stars in the round, old bulge; bulgeScale its size;
// - Q: Toomre's stability number for the disc (random motions vs gravity);
// - halo: changes to the dark matter halo (a barred galaxy's centre is
//   dominated by the disc, so its halo is less concentrated);
// - discAge: ages of the disc stars (Myr).
export const GALAXY_SHAPES = {
  disc: {
    label: "Calm disc (like the Milky Way, Sb)",
    hint: "A warm, stable disc with a small bulge: it keeps its smooth shape, so you can study its rotation and dark matter.",
    bulge: 0.15,
    Q: 1.5,
    discAge: [0, 8000],
  },
  spiral: {
    label: "Spiral (Sc): a cold disc that grows arms",
    hint: "A cold, heavy disc: its own gravity amplifies small ripples into spiral arms that wind, fade and re-form (patchy, many-armed spirals). Arms show best in the gas and the young stars it forms there; they need 8,000 particles or more.",
    bulge: 0.1,
    Q: 1.2,
    // The disc weighs more against the halo than in the calm disc (so its
    // ripples grow into arms), but less than in the barred one; the bulge
    // keeps a bar from forming.
    halo: { rs: 30 / KPC_PER_PX, c: 6 },
    discAge: [0, 3000],
  },
  barred: {
    label: "Barred spiral (SBb): the disc grows a bar",
    hint: "A cold disc that dominates its centre (the halo there is lighter): within one or two turns its own gravity bends its middle into a rotating bar (about as long as the Milky Way’s, a few kpc). Needs 8,000 particles or more.",
    bulge: 0.04,
    Q: 1.0,
    halo: { rs: 40 / KPC_PER_PX, c: 5 },
    discAge: [0, 8000],
  },
  lenticular: {
    label: "Lenticular (S0): big bulge, hot disc, no arms",
    hint: "A disc whose stars move about too much for arms to grow, around a big bulge; old stars and usually no gas.",
    bulge: 0.45,
    Q: 2.5,
    discAge: [3000, 10000],
  },
  elliptical: {
    label: "Elliptical (E): old stars, no disc",
    hint: "A round cloud of old stars on orbits tilted every which way, held up by their random motions rather than by rotation.",
    bulge: 0.95,
    bulgeScale: 3 / KPC_PER_PX,
    discAge: [8000, 12000],
  },
};

// Random point on a sphere of radius r.
function onSphere(r) {
  const cosT = 2 * Math.random() - 1;
  const sinT = Math.sqrt(1 - cosT * cosT);
  const p = 2 * Math.PI * Math.random();
  return [r * sinT * Math.cos(p), r * sinT * Math.sin(p), r * cosT];
}

// A disc galaxy in balance, made of equal-mass particles (each a population
// of stars, or a cloud of gas):
// - an old bulge (Hernquist sphere, 15% of the stars, 10–12 Gyr old) and a
//   faint stellar halo (5%, 10–12 Gyr, ρ ∝ r^-3.5): the round, old parts;
// - a disc of stars of all ages (0–8 Gyr), exponential (Σ ∝ e^(−R/Rd));
// - gas (settings.gas): "disc" = 20% of the visible mass as cool 10⁴ K gas in
//   a thinner, wider disc; "cloud" = a forming galaxy, all of it hot 10⁶ K
//   gas in a slowly rotating cloud (no stars yet);
// - optionally a central black hole; with gas and none, a spare slot where a
//   seed can form later (see agn.js).
// Speeds come from the actual gravity of all of it plus the dark matter halo
// (summed once here): the disc rotates at its true circular speed, with
// random motions set by the Toomre stability criterion (Q, by type) and the
// matching lag behind circular speed; bulge and halo are held up by random
// motions alone.
export function createGalaxy(settings) {
  const n = settings.numberOfParticles;
  const visible = settings.discMass * 10; // settings in 10¹⁰ M☉; units 10⁹ M☉
  const shape = GALAXY_SHAPES[settings.type] || GALAXY_SHAPES.disc;
  const halo = settings.darkMatter ? { ...GALAXY_HALO, ...shape.halo } : null;
  const bulgeScale = shape.bulgeScale || BULGE_SCALE;
  const gasMode = settings.gas || "none";
  const bhMass = { seed: 0.001, massive: 0.1 }[settings.blackHole] || 0;
  const cloud = gasMode === "cloud";
  const m = visible / n;
  const gasCount = cloud ? n : gasMode === "disc" ? Math.round(0.2 * n) : 0;
  const starCount = n - gasCount;
  const bulgeCount = cloud ? 0 : Math.round(shape.bulge * starCount);
  const haloCount = cloud ? 0 : Math.round(0.05 * starCount);
  const extra = bhMass > 0 || gasCount > 0 ? 1 : 0;
  const total = n + extra;
  const state = emptyState(total);
  state.z = new Float64Array(total);
  state.vz = new Float64Array(total);
  state.u = new Float64Array(total);
  state.birth = new Float64Array(total).fill(-Infinity);
  const role = new Int8Array(n); // 0 disc star, 1 bulge, 2 halo, 3 gas
  const cx = WORLD_WIDTH / 2;
  const cy = WORLD_HEIGHT / 2;

  for (let i = 0; i < n; i++) {
    state.mass[i] = m;
    let p;
    if (i < gasCount) {
      role[i] = 3;
      state.kind[i] = KIND.GAS;
      if (cloud) {
        p = onSphere((25 / KPC_PER_PX) * Math.cbrt(Math.random()));
        state.u[i] = 100 * U_1E4K;
      } else {
        let R;
        do R = -1.5 * DISC_SCALE * Math.log(Math.random() * Math.random() || 1e-12);
        while (R > 8 * DISC_SCALE);
        const t = 2 * Math.PI * Math.random();
        p = [R * Math.cos(t), R * Math.sin(t), 0.5 * DISC_HEIGHT * gaussian()];
        state.u[i] = U_1E4K;
      }
    } else {
      state.kind[i] = KIND.NEUTRAL;
      const k = i - gasCount;
      if (k < bulgeCount) {
        role[i] = 1;
        let r;
        do {
          const q = Math.sqrt(Math.random());
          r = (bulgeScale * q) / (1 - q);
        } while (r > 15 * bulgeScale);
        p = onSphere(r);
        state.birth[i] = -(10000 + 2000 * Math.random());
      } else if (k < bulgeCount + haloCount) {
        role[i] = 2;
        const [a, b] = STELLAR_HALO;
        const r = (a ** -0.5 - Math.random() * (a ** -0.5 - b ** -0.5)) ** -2;
        p = onSphere(r);
        state.birth[i] = -(10000 + 2000 * Math.random());
      } else {
        role[i] = 0;
        let R;
        do R = -DISC_SCALE * Math.log(Math.random() * Math.random() || 1e-12);
        while (R > 8 * DISC_SCALE);
        const t = 2 * Math.PI * Math.random();
        p = [R * Math.cos(t), R * Math.sin(t), DISC_HEIGHT * gaussian()];
        const [lo, hi] = shape.discAge;
        state.birth[i] = -(lo + (hi - lo) * Math.random());
      }
    }
    [state.x[i], state.y[i], state.z[i]] = p;
  }
  if (bhMass > 0) {
    state.kind[n] = KIND.BLACK_HOLE;
    state.mass[n] = bhMass;
  } else if (extra) {
    state.kind[n] = KIND.HIDDEN; // a seed may form here later
  }

  // Gravity at every particle (positions still centred on the origin).
  const eps2 = GALAXY_SOFTENING ** 2;
  const ax = new Float64Array(total);
  const ay = new Float64Array(total);
  const az = new Float64Array(total);
  for (let i = 0; i < total; i++) {
    if (state.mass[i] === 0) continue;
    for (let j = i + 1; j < total; j++) {
      if (state.mass[j] === 0) continue;
      const dx = state.x[j] - state.x[i];
      const dy = state.y[j] - state.y[i];
      const dz = state.z[j] - state.z[i];
      const inv = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
      const f = G_GALAXY * inv * inv * inv;
      ax[i] += f * state.mass[j] * dx;
      ay[i] += f * state.mass[j] * dy;
      az[i] += f * state.mass[j] * dz;
      ax[j] -= f * state.mass[i] * dx;
      ay[j] -= f * state.mass[i] * dy;
      az[j] -= f * state.mass[i] * dz;
    }
    if (halo) {
      const r = Math.hypot(state.x[i], state.y[i], state.z[i]);
      const rs = Math.sqrt(r * r + eps2);
      const g = (-G_GALAXY * nfwEnclosedMass(rs, halo)) / (rs * rs * rs);
      ax[i] += g * state.x[i];
      ay[i] += g * state.y[i];
      az[i] += g * state.z[i];
    }
  }

  const discStars = starCount - bulgeCount - haloCount;
  const sigma0 = discStars * m; // disc mass, for its surface density
  let px = 0;
  let py = 0;
  let pz = 0;
  let v8sum = 0;
  let v8count = 0;
  for (let i = 0; i < n; i++) {
    const X = state.x[i];
    const Y = state.y[i];
    const Z = state.z[i];
    const R = Math.hypot(X, Y) || 1e-9;
    const r = Math.hypot(X, Y, Z) || 1e-9;
    // Inward pull in the disc plane, and towards the centre.
    const aR = -(ax[i] * X + ay[i] * Y) / R;
    const ar = -(ax[i] * X + ay[i] * Y + az[i] * Z) / r;
    const vc = Math.sqrt(Math.max(0, R * aR));
    let vphi = 0;
    let sR = 0;
    let sPhi = 0;
    let sZ = 0;
    if (role[i] === 0 || (role[i] === 3 && !cloud)) {
      if (Math.abs(R - 80) < 10) {
        v8sum += vc;
        v8count++;
      }
      if (role[i] === 3) {
        sR = sPhi = sZ = 0.04 * vc;
        vphi = vc;
      } else {
        const sigma = (sigma0 / (2 * Math.PI * DISC_SCALE ** 2)) * Math.exp(-R / DISC_SCALE);
        const kappa = (Math.SQRT2 * Math.max(vc, 1e-6)) / Math.max(R, GALAXY_SOFTENING);
        sR = Math.min(0.5 * vc, Math.max(0.05 * vc, (shape.Q * 3.36 * G_GALAXY * sigma) / kappa));
        sPhi = 0.7 * sR;
        sZ = 0.5 * sR;
        vphi = Math.sqrt(Math.max(0.25 * vc * vc, vc * vc - sR * sR * (R / DISC_SCALE)));
      }
    } else if (role[i] === 3) {
      // Forming galaxy: slow rotation; its pressure holds up the rest.
      vphi = 0.35 * Math.sqrt(Math.max(0, r * ar)) * (R / r);
    } else {
      sR = sPhi = sZ = Math.sqrt(Math.max(0, r * ar) / 3);
    }
    const ex = [X / R, Y / R]; // radial direction in the plane
    const vr = sR * gaussian();
    const vt = vphi + sPhi * gaussian();
    state.vx[i] = vr * ex[0] - vt * ex[1];
    state.vy[i] = vr * ex[1] + vt * ex[0];
    state.vz[i] = sZ * gaussian();
    if (role[i] === 1 || role[i] === 2) {
      // Isotropic: random direction for the radial part too.
      state.vx[i] = sR * gaussian();
      state.vy[i] = sR * gaussian();
    }
    px += m * state.vx[i];
    py += m * state.vy[i];
    pz += m * state.vz[i];
  }
  for (let i = 0; i < total; i++) {
    if (i < n) {
      state.vx[i] -= px / visible;
      state.vy[i] -= py / visible;
      state.vz[i] -= pz / visible;
    }
    state.x[i] += cx;
    state.y[i] += cy;
  }
  const v8 = v8count ? v8sum / v8count : 2;
  return {
    state,
    G: G_GALAXY,
    halo,
    gas: gasCount > 0,
    agn: gasCount > 0,
    frameMyr: 1,
    totalMass: visible,
    period: (2 * Math.PI * (8 / KPC_PER_PX)) / v8,
  };
}
