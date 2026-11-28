// Planetary rings: a moon made of grains (a "rubble pile" held together only
// by its own gravity, as many small moons are) orbits a planet. Inside the
// Roche limit the planet's tide beats the moon's gravity: grains spill out
// through its L1 and L2 points and spread into a ring. Outside it, grains
// that collide gently stay together (their Hill sphere, where their own
// gravity wins over the tide, is bigger than they are), so a ring spreading
// past the Roche limit clumps back into moonlets.
// References: Roche (1849); Ohtsuki (1993) for when colliding grains stick;
// Salmon et al. (2010) and Crida & Charnoz (2012) for rings spreading and
// giving birth to moons at the Roche limit; Hyodo, Charnoz et al. (2017)
// for moons torn into rings.
//
// Model: grains are hard spheres with gravity (all pairs) and inelastic
// collisions (restitution e); the planet is a fixed point mass with a solid
// surface that absorbs grains. Nothing about the Roche limit is put in by
// hand: it comes out of gravity and collisions.
//
// Units: 1 px = planet radius / 50; one orbit skimming the planet's surface
// takes 150 frames; G = 1.

import { KIND, WORLD_HEIGHT, WORLD_WIDTH } from "./physics";

export const PLANET_RADIUS = 50; // px
const SURFACE_PERIOD = 150; // frames for one orbit at the planet's surface
const OMEGA0 = (2 * Math.PI) / SURFACE_PERIOD;
export const PLANET_GM = OMEGA0 * OMEGA0 * PLANET_RADIUS ** 3; // G = 1
const G_SI = 6.674e-11;

// Planets: mean density (g/cm³), radius (km), colour.
export const PLANETS = {
  saturn: {
    label: "Saturn (0.69 g/cm³)",
    density: 0.687,
    radiusKm: 58232,
    rgb: [0.85, 0.76, 0.55],
  },
  uranus: { label: "Uranus (1.27 g/cm³)", density: 1.27, radiusKm: 25362, rgb: [0.6, 0.85, 0.9] },
  earth: { label: "Earth (5.51 g/cm³)", density: 5.51, radiusKm: 6371, rgb: [0.3, 0.5, 0.95] },
  mars: { label: "Mars (3.93 g/cm³)", density: 3.93, radiusKm: 3390, rgb: [0.85, 0.45, 0.3] },
};

// Moon material: bulk density of the rubble pile (g/cm³) and grain colour.
export const MOONS = {
  ice: { label: "Ice (0.93 g/cm³), like Saturn's ring moons", density: 0.93, rgb: [0.88, 0.92, 1] },
  porous: { label: "Porous rock (1.9 g/cm³), like Phobos", density: 1.9, rgb: [0.72, 0.66, 0.6] },
  rock: { label: "Solid rock (3.3 g/cm³), like our Moon", density: 3.3, rgb: [0.8, 0.76, 0.7] },
  comet: { label: "Fluffy comet ice and dust (0.5 g/cm³)", density: 0.5, rgb: [0.75, 0.82, 0.9] },
};

export const SCENARIOS = {
  inside: {
    label: "A moon inside the Roche limit",
    hint: "The planet's tide stretches the moon along the line to the planet until grains pour out of its two Lagrange points (L1 towards the planet, L2 away from it); within a few orbits the moon is a ring.",
    distance: 0.8,
  },
  outside: {
    label: "A moon outside the Roche limit",
    hint: "Here the moon's own gravity wins: it is stretched a little (into an egg pointing at the planet) but holds together.",
    distance: 1.4,
  },
  edge: {
    label: "A moon right at the Roche limit",
    hint: "On the edge: watch whether it sheds its loose surface grains through L1 and L2 or tears apart. Real moons there are also held by their material strength, which this rubble pile lacks.",
    distance: 1.0,
  },
  phobos: {
    label: "A moon spiralling inwards, like Phobos",
    hint: "The tide this moon raises on its planet drags it slowly inwards (Phobos sinks towards Mars by about 2 m per century and will cross its Roche limit in 30–50 million years). Here, sped up enormously, it creeps in past the red (fluid) Roche limit and is torn into a ring before it reaches the orange (rigid) one.",
    distance: 1.25,
    suggest: { planet: "mars", moon: "porous", decay: "fast" },
  },
  debris: {
    label: "A moon in a field of debris",
    hint: "Loose grains on orbits crossing the moon's. The moon sweeps some up (it grows), flings others away, and a few end up sharing its orbit, trapped around its L4 and L5 points (like Saturn's co-orbital moonlets).",
    distance: 1.5,
  },
  comet: {
    label: "A comet torn apart on a close pass",
    hint: "A fluffy comet already captured by the planet, on a long, eccentric orbit, like Shoemaker–Levy 9 around Jupiter: at its close pass (1992) the tide stretched it into a chain that clumped again into 21 fragments, which came back two years later and crashed into Jupiter. Here the fragments keep returning, spreading along the orbit, some hitting the planet. The slider sets its closest approach.",
    // Shoemaker–Levy 9 passed at about 0.4 of its (fluid) Roche limit.
    distance: 0.42,
    suggest: { moon: "comet" },
  },
  ring: {
    label: "A ring straddling the Roche limit",
    hint: "A dense ring from well inside to well outside the Roche limit. Inside it stays a ring; outside, colliding grains stick and gather into moonlets: how moons are thought to be born at the edge of Saturn's rings.",
    distance: 1.0,
  },
};

// Roche limits, in px. Fluid (Roche 1849): d = 2.44·R·(ρ_planet/ρ_moon)^⅓,
// for a body that flows into an elongated shape. Rigid (a tidally locked
// sphere that can't change shape): its surface grains lift off where its
// Hill sphere shrinks to its own size, d = (3·ρ_planet/ρ_moon)^⅓·R ≈
// 1.44·R·(ρ_planet/ρ_moon)^⅓. Rubble piles break in between, closer to
// the rigid limit the more their grains jam (Holsapple & Michel 2006).
export const rocheLimit = (planet, moon) =>
  2.44 * PLANET_RADIUS * Math.cbrt(planet.density / moon.density);
export const rigidRocheLimit = (planet, moon) =>
  Math.cbrt(3) * PLANET_RADIUS * Math.cbrt(planet.density / moon.density);

// Grain mass for a grain of radius r (px) of bulk density ρ_moon: the
// planet's mass scaled by density and volume (a moon's packing is part of
// its bulk density, so grains are solid at that density: a toy choice).
const grainMass = (planet, moon, r) =>
  PLANET_GM * (moon.density / planet.density) * (r / PLANET_RADIUS) ** 3;

function gaussian() {
  return Math.sqrt(-2 * Math.log(Math.random() || 1e-12)) * Math.cos(2 * Math.PI * Math.random());
}

export function createRings(settings) {
  const planet = PLANETS[settings.planet] || PLANETS.saturn;
  const moon = MOONS[settings.moon] || MOONS.ice;
  const scenario = SCENARIOS[settings.scenario] || SCENARIOS.inside;
  const roche = rocheLimit(planet, moon);
  const N = Math.max(10, settings.numberOfParticles);
  const cx = WORLD_WIDTH / 2;
  const cy = WORLD_HEIGHT / 2;
  const state = {
    n: N,
    x: new Float64Array(N),
    y: new Float64Array(N),
    z: new Float64Array(N),
    vx: new Float64Array(N),
    vy: new Float64Array(N),
    vz: new Float64Array(N),
    mass: new Float64Array(N),
    charge: new Float64Array(N),
    radius: new Float64Array(N),
    kind: new Int8Array(N).fill(KIND.NEUTRAL),
    level: new Int8Array(N),
  };
  let r; // grain radius
  if (settings.scenario === "ring") {
    // A ring from 0.7 to 1.5 Roche limits. Optical depth 0.1 (a tenth of
    // the area covered by grains): enough collisions for grains to clump,
    // while the ring stays light (~1% of the planet's mass; bigger grains
    // would make it so heavy that its own gravity throws it about).
    const r0 = 0.7 * roche;
    const r1 = 1.5 * roche;
    r = Math.sqrt((0.1 * (r1 * r1 - r0 * r0)) / N);
    for (let i = 0; i < N; i++) {
      const R = Math.sqrt(r0 * r0 + Math.random() * (r1 * r1 - r0 * r0));
      const t = 2 * Math.PI * Math.random();
      const v = Math.sqrt(PLANET_GM / R);
      state.x[i] = cx + R * Math.cos(t);
      state.y[i] = cy + R * Math.sin(t);
      state.z[i] = 0.5 * r * gaussian();
      // Slightly stirred: random speeds of about a grain's escape speed.
      const sigma = 0.3 * Math.sqrt((2 * grainMass(planet, moon, r)) / r);
      state.vx[i] = -v * Math.sin(t) + sigma * gaussian();
      state.vy[i] = v * Math.cos(t) + sigma * gaussian();
      state.vz[i] = 0.5 * sigma * gaussian();
    }
  } else {
    // A ball of grains on a jittered cubic lattice. Its radius, 0.12 planet
    // radii, is exaggerated so the grains can be seen; much bigger, and its
    // near and far sides would start on very different orbits.
    const debris = settings.scenario === "debris";
    const ballN = debris ? Math.round(0.4 * N) : N;
    const moonRadius = 0.12 * PLANET_RADIUS;
    const spacing = moonRadius * Math.cbrt((4 * Math.PI) / (3 * ballN));
    r = 0.45 * spacing;
    const pts = [];
    const k = Math.ceil(moonRadius / spacing) + 1;
    for (let a = -k; a <= k; a++)
      for (let b = -k; b <= k; b++)
        for (let c = -k; c <= k; c++) {
          const p = [a * spacing, b * spacing, c * spacing];
          pts.push([Math.hypot(...p), p]);
        }
    pts.sort((u, v) => u[0] - v[0]);
    const ball = (i) => pts[i][1].map((c) => c + 0.04 * spacing * gaussian());
    const dist = (settings.distance || scenario.distance) * roche;
    if (settings.scenario === "comet") {
      // A captured comet on an eccentric orbit (farthest point 3 Roche
      // limits out, closest approach q, kept above the planet's surface),
      // starting on its way in at 1.8 Roche limits, still the loose pile
      // comets are (given long, it would settle into a tighter, sturdier
      // one); not spinning. Orbit: r = p / (1 + e·cos f), closest at f = 0.
      const q = Math.max(1.25 * PLANET_RADIUS, dist);
      const Q = Math.max(3 * roche, 2 * q);
      const e = (Q - q) / (Q + q);
      const p = q * (1 + e);
      const r0 = Math.min(Q, Math.max(1.8 * roche, 1.5 * q));
      const f = -Math.acos(Math.max(-1, Math.min(1, (p / r0 - 1) / e)));
      const s = Math.sqrt(PLANET_GM / p);
      const vr = s * e * Math.sin(f);
      const vt = s * (1 + e * Math.cos(f));
      const er = [Math.cos(f), Math.sin(f)];
      const et = [-Math.sin(f), Math.cos(f)];
      for (let i = 0; i < N; i++) {
        const [px, py, pz] = ball(i);
        state.x[i] = cx + r0 * er[0] + px;
        state.y[i] = cy + r0 * er[1] + py;
        state.z[i] = pz;
        state.vx[i] = vr * er[0] + vt * et[0];
        state.vy[i] = vr * er[1] + vt * et[1];
        state.vz[i] = 0;
      }
    } else {
      // A moon rotating with its orbit (tidally locked, as close moons are).
      const omega = Math.sqrt(PLANET_GM / (dist * dist * dist));
      for (let i = 0; i < ballN; i++) {
        const [px, py, pz] = ball(i);
        const X = dist + px;
        state.x[i] = cx + X;
        state.y[i] = cy + py;
        state.z[i] = pz;
        // Rigid rotation at the orbital rate about the planet's axis.
        state.vx[i] = -omega * py;
        state.vy[i] = omega * X;
        state.vz[i] = 0;
      }
      // Debris: loose grains on slightly eccentric, slightly tilted orbits
      // in a band from 0.88 to 1.15 times the moon's distance (kept clear
      // of the moon itself at the start).
      for (let i = ballN; i < N; i++) {
        let R;
        let t;
        do {
          R = dist * (0.88 + 0.27 * Math.random());
          t = 2 * Math.PI * Math.random();
        } while (Math.hypot(R * Math.cos(t) - dist, R * Math.sin(t)) < 3 * moonRadius);
        const e = 0.05 * Math.random();
        const v = Math.sqrt(PLANET_GM / R) * (1 + e * gaussian());
        const inc = 0.02 * gaussian();
        state.x[i] = cx + R * Math.cos(t);
        state.y[i] = cy + R * Math.sin(t);
        state.z[i] = 0;
        state.vx[i] = -v * Math.sin(t);
        state.vy[i] = v * Math.cos(t);
        state.vz[i] = v * inc;
      }
    }
  }
  const m = grainMass(planet, moon, r);
  for (let i = 0; i < N; i++) {
    state.mass[i] = m;
    state.radius[i] = r;
  }
  // Real duration of one frame: an orbit at the surface takes
  // √(3π / (G·ρ)), whatever the planet's size.
  const surfacePeriodS = Math.sqrt((3 * Math.PI) / (G_SI * planet.density * 1000));
  return {
    state,
    grainRadius: r,
    roche,
    rocheRigid: rigidRocheLimit(planet, moon),
    planet: { ...planet, mass: PLANET_GM, radius: PLANET_RADIUS, cx, cy, cz: 0 },
    moon,
    frameSeconds: surfacePeriodS / SURFACE_PERIOD,
    // Frames per orbit at the Roche limit.
    rochePeriod: SURFACE_PERIOD * (roche / PLANET_RADIUS) ** 1.5,
  };
}

// Clumps: grains touching (within 10% of contact) are linked; linked groups
// are bodies (the moon, moonlets), single grains or small groups are ring.
// Uses a hashed 3D grid; returns each grain's clump id and the clumps.
export const MOONLET_MIN = 8; // grains

export function findClumps(engine, grainRadius) {
  const { n, x, y, z, kind } = engine;
  const link = 2.2 * grainRadius;
  const cell = link;
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (i) => {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  const grid = new Map();
  const key = (a, b, c) => `${a},${b},${c}`;
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) continue;
    const k = key(Math.floor(x[i] / cell), Math.floor(y[i] / cell), Math.floor(z[i] / cell));
    let list = grid.get(k);
    if (!list) grid.set(k, (list = []));
    list.push(i);
  }
  const link2 = link * link;
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) continue;
    const a = Math.floor(x[i] / cell);
    const b = Math.floor(y[i] / cell);
    const c = Math.floor(z[i] / cell);
    for (let da = -1; da <= 1; da++)
      for (let db = -1; db <= 1; db++)
        for (let dc = -1; dc <= 1; dc++) {
          const list = grid.get(key(a + da, b + db, c + dc));
          if (!list) continue;
          for (const j of list) {
            if (j <= i) continue;
            const dx = x[i] - x[j];
            const dy = y[i] - y[j];
            const dz = z[i] - z[j];
            if (dx * dx + dy * dy + dz * dz > link2) continue;
            const ri = find(i);
            const rj = find(j);
            if (ri !== rj) parent[ri] = rj;
          }
        }
  }
  const id = new Int32Array(n).fill(-1);
  const sizes = new Map();
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) continue;
    const root = find(i);
    id[i] = root;
    sizes.set(root, (sizes.get(root) || 0) + 1);
  }
  return { id, sizes };
}

// The state of the system: share of grains in the biggest body, in other
// moonlets and loose in the ring (or on the planet); the ring's radial
// profile; and the biggest body's position, velocity and mass (for its
// Lagrange points).
export function measureRings(engine, run) {
  const { n, x, y, z, vx, vy, vz, mass, kind } = engine;
  const { id, sizes } = findClumps(engine, run.grainRadius);
  let biggest = -1;
  let biggestSize = 0;
  for (const [root, size] of sizes) {
    if (size > biggestSize) {
      biggestSize = size;
      biggest = root;
    }
  }
  let inMoonlets = 0;
  let loose = 0;
  let escaped = 0;
  let absorbed = 0;
  const BINS = 40;
  const rMax = 2.5 * run.roche;
  const profile = new Float64Array(BINS);
  const body = { m: 0, x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0 };
  const { cx, cy } = run.planet;
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) {
      absorbed++;
      continue;
    }
    const size = sizes.get(id[i]);
    if (id[i] === biggest && size >= MOONLET_MIN) {
      body.m += mass[i];
      body.x += mass[i] * x[i];
      body.y += mass[i] * y[i];
      body.z += mass[i] * z[i];
      body.vx += mass[i] * vx[i];
      body.vy += mass[i] * vy[i];
      body.vz += mass[i] * vz[i];
    } else if (size >= MOONLET_MIN) inMoonlets++;
    else {
      // Loose: in the ring, or escaping (faster than escape speed).
      const r = Math.hypot(x[i] - cx, y[i] - cy, z[i] - run.planet.cz);
      const v2 = vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i];
      if (0.5 * v2 > run.planet.mass / r) escaped++;
      else loose++;
    }
    const R = Math.hypot(x[i] - cx, y[i] - cy);
    const b = Math.floor((R / rMax) * BINS);
    if (b >= 0 && b < BINS) profile[b]++;
  }
  // Grains per unit area in each ring, scaled to its peak.
  let peak = 0;
  for (let b = 0; b < BINS; b++) {
    const r0 = (b / BINS) * rMax;
    const r1 = ((b + 1) / BINS) * rMax;
    profile[b] /= Math.PI * (r1 * r1 - r0 * r0);
    peak = Math.max(peak, profile[b]);
  }
  if (peak > 0) for (let b = 0; b < BINS; b++) profile[b] /= peak;
  if (body.m > 0) for (const k of ["x", "y", "z", "vx", "vy", "vz"]) body[k] /= body.m;
  // Moonlets other than the biggest body.
  const moonlets = Math.max(
    0,
    [...sizes.values()].filter((s) => s >= MOONLET_MIN).length -
      (biggestSize >= MOONLET_MIN ? 1 : 0),
  );
  return {
    clumpId: id,
    clumpSizes: sizes,
    biggest: biggestSize >= MOONLET_MIN ? biggest : -1,
    shares: {
      biggest: biggestSize >= MOONLET_MIN ? biggestSize / n : 0,
      moonlets: inMoonlets / n,
      ring: loose / n,
      escaped: escaped / n,
      planet: absorbed / n,
    },
    moonlets,
    profile: Array.from(profile),
    profileMax: rMax / PLANET_RADIUS, // in planet radii
    body: body.m > 0 ? body : null,
  };
}

// The five Lagrange points of the planet and a body of mass m at the body's
// position (in its orbital plane): L1, L2 on either side of it on the line
// to the planet (at the edge of its Hill sphere), L3 opposite, and L4, L5
// 60° ahead and behind. L1–L3 are unstable balance points; L4 and L5 are
// stable (where Jupiter's Trojans and Saturn's co-orbital moons sit).
export function lagrangePoints(body, planet) {
  const px = body.x - planet.cx;
  const py = body.y - planet.cy;
  const pz = body.z - planet.cz;
  const a = Math.hypot(px, py, pz);
  if (a === 0) return [];
  const e = [px / a, py / a, pz / a];
  // Orbit normal and the direction of motion.
  const h = [py * body.vz - pz * body.vy, pz * body.vx - px * body.vz, px * body.vy - py * body.vx];
  const hl = Math.hypot(...h) || 1;
  const nrm = h.map((c) => c / hl);
  const t = [
    nrm[1] * e[2] - nrm[2] * e[1],
    nrm[2] * e[0] - nrm[0] * e[2],
    nrm[0] * e[1] - nrm[1] * e[0],
  ];
  const mu = body.m / (planet.mass + body.m);
  const hill = Math.cbrt(mu / 3);
  const at = (f, g) => [
    planet.cx + a * (f * e[0] + g * t[0]),
    planet.cy + a * (f * e[1] + g * t[1]),
    planet.cz + a * (f * e[2] + g * t[2]),
  ];
  return [
    at(1 - hill, 0),
    at(1 + hill, 0),
    at(-(1 + (5 * mu) / 12), 0),
    at(0.5, Math.sqrt(3) / 2),
    at(0.5, -Math.sqrt(3) / 2),
  ];
}
