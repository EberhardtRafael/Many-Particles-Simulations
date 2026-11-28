// Toy galaxy encounters: tidal tails, bridges and rings, the way Alar and
// Juri Toomre first explained them in 1972 (a "restricted" N-body model),
// with the extended dark matter halos of modern galaxy models.
//
// - Each galaxy is one moving body: a compact visible part (bulge and disc
//   mass, a Plummer sphere, Φ = −G·M / √(r² + a²)) inside an extended dark
//   matter halo (the NFW profile of the Galaxy tab: 10¹² M☉ for a big
//   galaxy, out to ~200 kpc). Its rotation curve stays flat at ~200 km/s.
// - The galaxies pull on each other with the average of "A in B's field" and
//   "B in A's field", so the pull weakens as the halos overlap, momentum is
//   conserved and the energy is exact.
// - Its disc is made of tracer stars: massless particles that feel the pull
//   of every galaxy but not of each other. They start on exact circular
//   orbits. Tails, bridges and rings are what tides make of these orbits.
// - Orbits: the galaxies fall together from rest 150 kpc apart (about where
//   real pairs turn around from the cosmic expansion), aimed to pass at the
//   chosen closest approach.
// - Halo friction (optional, a toy version of dynamical friction): while the
//   inner halos overlap, the galaxies' relative motion is damped, as real
//   halos soak up orbital energy, so the galaxies fall back together and
//   merge. Momentum is conserved and the energy taken out is booked, so the
//   energy check still measures the integrator alone.
// Units as in the Galaxy tab: 1 px = 0.1 kpc, mass 10⁹ M☉, frame = 1 Myr.

import { U_PER_1E4K, createSPH } from "./sph";
import {
  G_GALAXY,
  KIND,
  WORLD_HEIGHT,
  WORLD_WIDTH,
  nfwEnclosedMass,
  nfwPotential,
} from "./physics";

const DT = 0.4; // Myr per step (≥ 60 steps per orbit of the innermost stars)
const FRICTION = 0.01; // relative-velocity damping per Myr at full overlap
const FALL_FROM = 1500; // px: the galaxies start falling from rest this far apart
const START_APART = 500; // px: ...and the run starts when they are this close
const HALO_SOFTENING = 1.5; // px, keeps the cusp of the halo finite
// Disc gas cools back to ~10⁴ K within a Myr or less (as real disc gas does);
// only diffuse gas thrown out into tails stays hot for tens of Myr.
const GAS_COOLING_TIME = 30;
const GAS_SOFTENING = 1.5; // px

// Galaxy models (10⁹ M☉, px): visible mass in a Plummer core, disc radius,
// and the dark matter halo (NFW: mass, scale radius, concentration). The
// small one has 30% of the mass, its halo scaled so its density matches.
const BIG = { mass: 50, core: 15, disc: 110, halo: { mass: 1000, rs: 200, c: 10 } };
const SMALL = { mass: 15, core: 8, disc: 60, halo: { mass: 300, rs: 134, c: 10 } };
// A galaxy's whole mass, as one body pulling the other galaxy (`body` when
// the smooth part has been lightened because its disc stars carry mass).
const totalMass = (g) => g.body ?? g.mass + g.halo.mass;

// Pull of a galaxy at squared distance r2, as acceleration per unit
// distance (multiply by the offset vector), and its potential.
function pull(g, r2) {
  const p = (G_GALAXY * g.mass) / (r2 + g.core * g.core) ** 1.5;
  const s2 = r2 + HALO_SOFTENING ** 2;
  const s = Math.sqrt(s2);
  return p + (G_GALAXY * nfwEnclosedMass(s, g.halo)) / (s2 * s);
}
function potential(g, r2) {
  return (
    (-G_GALAXY * g.mass) / Math.sqrt(r2 + g.core * g.core) +
    nfwPotential(Math.sqrt(r2 + HALO_SOFTENING ** 2), g.halo, G_GALAXY)
  );
}
// The pair's mutual potential energy at distance d.
const pairEnergy = (a, b, d2) =>
  0.5 * (totalMass(a) * potential(b, d2) + totalMass(b) * potential(a, d2));

// The encounter is set by independent choices: each galaxy's type, the
// second galaxy's size, which way each disc turns relative to the orbit, and
// the path (a passing orbit, or straight through the first galaxy's centre).
export const SIZES = {
  equal: { label: "The same size", model: BIG },
  small: { label: "A small companion (30% of the mass)", model: SMALL },
};
export const SPINS = {
  with: { label: "With the orbit (prograde)" },
  against: { label: "Against the orbit (retrograde)" },
};
export const PATHS = {
  pass: {
    label: "A close pass",
    hint: "The galaxies fall together from far away and swing past each other at the closest approach below.",
  },
  headOn: {
    label: "Straight through the first galaxy's centre",
    hint: "The second galaxy drops through the middle of the first one's disc. The sudden pull makes every orbit contract and spring back together, sending a ring of stars racing outwards (like the Cartwheel galaxy).",
  },
};
// Disc orientations: tilt (degrees) of each disc's spin from the orbit's
// spin, and the azimuth of the tilt (so the two discs aren't aligned).
// Turning against the orbit flips the tilt (180° − tilt).
const ORIENTATION = {
  pass: [
    { tilt: 25, azimuth: 0 },
    { tilt: 45, azimuth: 160 },
  ],
  headOn: [
    { tilt: 0, azimuth: 0 },
    { tilt: 30, azimuth: 0 },
  ],
};

const rad = (deg) => (deg * Math.PI) / 180;

// Circular speed in a galaxy at radius R.
const circularSpeed = (g, R) => R * Math.sqrt(pull(g, R * R));

// Spin axis rotation: disc-frame vector → world (tilt about x, then azimuth about z).
function orient(tilt, azimuth, [x, y, z]) {
  const ct = Math.cos(rad(tilt));
  const st = Math.sin(rad(tilt));
  const y1 = ct * y - st * z;
  const z1 = st * y + ct * z;
  const ca = Math.cos(rad(azimuth));
  const sa = Math.sin(rad(azimuth));
  return [ca * x - sa * y1, sa * x + ca * y1, z1];
}

function gaussian() {
  return Math.sqrt(-2 * Math.log(Math.random() || 1e-12)) * Math.cos(2 * Math.PI * Math.random());
}

// Galaxy types along Hubble's sequence, as a mix of three parts:
// - a spheroid of old stars on orbits tilted every which way (no overall
//   spin): the bulge (size `bulge`, as a fraction of the disc radius), or
//   the whole galaxy for an elliptical; `flat` squeezes the orbits towards
//   one plane (0 round … 0.5 flat);
// - a disc of stars on circular orbits, `thick` px thick, of ages up to
//   `discAge` Myr; `young` > 1 skews them younger (bluer discs);
// - a disc of cool gas (share `gas` of the visible mass), a little wider
//   than the stars, as in real discs.
// Irregulars are lumpy (`clumpy`: share of stars in big clumps), puffy and
// slowly turning (`stir`: random speeds, as a fraction of circular speed).
export const GALAXY_TYPES = {
  E: { label: "Elliptical (E)", spheroid: 1, bulge: 0.22, flat: 0.4, gas: 0, short: "E" },
  S0: {
    label: "Lenticular (S0): big bulge, disc, no gas",
    spheroid: 0.45,
    bulge: 0.14,
    flat: 0.15,
    thick: 1.5,
    gas: 0,
    discAge: [4000, 10000],
    short: "S0",
  },
  Sa: {
    label: "Sa: big bulge, little gas",
    spheroid: 0.35,
    bulge: 0.12,
    flat: 0.15,
    thick: 0.8,
    gas: 0.05,
    discAge: [0, 10000],
    short: "Sa",
  },
  Sb: {
    label: "Sb: a calm disc galaxy",
    spheroid: 0.18,
    bulge: 0.09,
    flat: 0.2,
    thick: 0.6,
    gas: 0.12,
    discAge: [0, 9000],
    young: 1.5,
    short: "Sb",
  },
  Sc: {
    label: "Sc: small bulge, gas-rich",
    spheroid: 0.07,
    bulge: 0.06,
    flat: 0.2,
    thick: 0.6,
    gas: 0.25,
    discAge: [0, 6000],
    young: 2.5,
    short: "Sc",
  },
  Irr: {
    label: "Irregular: lumpy, gas-rich",
    spheroid: 0,
    thick: 4,
    gas: 0.3,
    discAge: [0, 3000],
    young: 2,
    clumpy: 0.75,
    stir: 0.25,
    short: "Irr",
  },
};
const SPHEROID_AGE = [9000, 12500]; // Myr: spheroids are old

// Hernquist-profile radius (scale a), truncated at rMax.
function hernquistRadius(a, rMax) {
  for (;;) {
    const q = Math.sqrt(Math.random());
    const r = (a * q) / (1 - q);
    if (r < rMax) return r;
  }
}

// Unit vector, random direction; flattened (towards ±z) by `flat`.
function orbitNormal(flat) {
  const s = 1 - flat;
  for (;;) {
    const v = [gaussian() * s, gaussian() * s, gaussian()];
    const l = Math.hypot(...v);
    if (l > 1e-6) return v.map((c) => c / l);
  }
}

// Initial conditions: galaxies (centre, velocity), their tracer stars and gas.
export function createEncounter(settings) {
  const path = PATHS[settings.path] ? settings.path : "pass";
  const types = [settings.firstType, settings.secondType].map(
    (t) => GALAXY_TYPES[t] || GALAXY_TYPES.Sb,
  );
  const models = [BIG, (SIZES[settings.secondSize] || SIZES.equal).model];
  const spins = [settings.firstSpin, settings.secondSpin];
  const specs = models.map((model, k) => {
    const { tilt, azimuth } = ORIENTATION[path][k];
    return {
      ...model,
      tilt: spins[k] === "against" ? 180 - tilt : tilt,
      azimuth,
      type: types[k],
    };
  });
  const [A, B] = specs;
  const M = totalMass(A) + totalMass(B);
  const mu = (totalMass(A) * totalMass(B)) / M;
  // Relative motion as one body of the reduced mass in the pair potential:
  // speed at distance d for galaxies that fell from rest at FALL_FROM.
  const phi = (d) => pairEnergy(A, B, d * d) / mu;
  const speedAt = (d) => Math.sqrt(Math.max(0, 2 * (phi(FALL_FROM) - phi(d))));
  let rel; // B − A: position and velocity
  if (path === "headOn") {
    // Dropped from 35 kpc above the disc, slightly off-centre.
    const p = [12, 0, 350];
    rel = { p, v: [0, 0, -speedAt(Math.hypot(...p))] };
  } else {
    // Closest approach q: angular momentum h = q·v(q); at START_APART the
    // speed splits into the sideways part h/d and the infall.
    const q = settings.pericentre / 0.1;
    const d = Math.max(START_APART, 2.2 * q);
    const h = q * speedAt(q);
    const v = speedAt(d);
    const vt = h / d;
    const vr = -Math.sqrt(Math.max(0, v * v - vt * vt));
    // Place B so the orbit is centred in the frame around its pericentre.
    const f = -Math.PI / 2;
    const er = [Math.cos(f), Math.sin(f)];
    const et = [-Math.sin(f), Math.cos(f)];
    rel = {
      p: [d * er[0], d * er[1], 0],
      v: [vr * er[0] + vt * et[0], vr * er[1] + vt * et[1], 0],
    };
  }
  const wA = totalMass(A) / M;
  const wB = totalMass(B) / M;
  const centres = [
    { p: rel.p.map((c) => -wB * c), v: rel.v.map((c) => -wB * c) },
    { p: rel.p.map((c) => wA * c), v: rel.v.map((c) => wA * c) },
  ];

  // Tracers shared out by size (area), so both galaxies look equally dense.
  // Self-gravitating discs: at most 10,000 stars (every one pulls on every other).
  const total = Math.max(
    2,
    settings.selfGravity ? Math.min(10000, settings.numberOfParticles) : settings.numberOfParticles,
  );
  const counts = [Math.round((total * A.disc ** 2) / (A.disc ** 2 + B.disc ** 2))];
  counts.push(total - counts[0]);
  const n = total + 2;
  const state = {
    x: new Float64Array(n),
    y: new Float64Array(n),
    z: new Float64Array(n),
    vx: new Float64Array(n),
    vy: new Float64Array(n),
    vz: new Float64Array(n),
    mass: new Float64Array(n),
    kind: new Int8Array(n).fill(KIND.NEUTRAL),
    u: new Float64Array(n),
    birth: new Float64Array(n).fill(-Infinity),
    home: new Int8Array(n), // galaxy each tracer started in
    start: new Float32Array(n), // its starting radius / disc radius
  };
  const cx = WORLD_WIDTH / 2;
  const cy = WORLD_HEIGHT / 2;
  let gasTotal = 0;
  let i = 0;
  // Optional (settings.selfGravity): disc stars carry the disc's mass and
  // pull on each other (and on the gas), so arms and bars can grow. The
  // smooth central body then keeps only the bulge's share of the visible
  // mass (the dark halo is unchanged); the disc is exponential, as real
  // ones are, and starts in balance with its own gravity.
  const selfGravity = !!settings.selfGravity;
  const pullModels = [];
  specs.forEach((g, k) => {
    const c = centres[k];
    const type = g.type;
    const hasDisc = type.spheroid < 1;
    const live = selfGravity && hasDisc;
    // The smooth part of the galaxy that pulls the stars.
    const smooth = live ? { ...g, mass: g.mass * Math.max(type.spheroid, 0.05) } : g;
    pullModels.push(smooth);
    const discMass = live ? g.mass * Math.max(0, 1 - type.spheroid - type.gas) : 0;
    const scale = 0.28 * g.disc; // exponential scale length (~3 kpc)
    // Disc mass inside radius r, for the speeds of spheroid stars.
    const discInside = (r) => discMass * (1 - (1 + r / scale) * Math.exp(-r / scale));
    const speedAt = (r) =>
      Math.sqrt(r * r * pull(smooth, r * r) + (G_GALAXY * discInside(r)) / Math.max(r, 1));
    const pending = []; // disc stars and gas, placed once their gravity is known
    const placeAt = (at, p, u) => {
      [p, u] = [orient(g.tilt, g.azimuth, p), orient(g.tilt, g.azimuth, u)];
      state.x[at] = cx + c.p[0] + p[0];
      state.y[at] = cy + c.p[1] + p[1];
      state.z[at] = c.p[2] + p[2];
      state.vx[at] = c.v[0] + u[0];
      state.vy[at] = c.v[1] + u[1];
      state.vz[at] = c.v[2] + u[2];
      state.home[at] = k;
    };
    const place = (p, u) => placeAt(i, p, u);
    // Gas: enough particles for the gas physics to see its neighbours (at
    // least ~300), standing for its share of the visible mass.
    const gasN =
      type.gas > 0
        ? Math.max(Math.min(300, counts[k]), Math.round(counts[k] * Math.min(0.3, 1.2 * type.gas)))
        : 0;
    const starN = counts[k] - gasN;
    const spheroidN = Math.round(starN * type.spheroid);
    // Irregulars: a handful of big star-forming clumps.
    const clumps = Array.from({ length: 6 }, () => ({
      R: g.disc * (0.1 + 0.75 * Math.random()),
      t: 2 * Math.PI * Math.random(),
      size: 0.05 + 0.1 * Math.random(),
    }));
    const discPoint = (rMax, inClump) => {
      if (inClump) {
        const cl = clumps[Math.floor(Math.random() * clumps.length)];
        const X = cl.R * Math.cos(cl.t) + cl.size * g.disc * gaussian();
        const Y = cl.R * Math.sin(cl.t) + cl.size * g.disc * gaussian();
        return [Math.hypot(X, Y), Math.atan2(Y, X)];
      }
      return [rMax * Math.sqrt(0.04 + 0.96 * Math.random()), 2 * Math.PI * Math.random()];
    };
    for (let s = 0; s < counts[k]; s++, i++) {
      if (s < spheroidN) {
        // Spheroid: a big, round Hernquist cloud for an elliptical, a small
        // bulge for a disc galaxy; each star on its own tilted orbit, half
        // turning one way and half the other.
        const elliptical = type.spheroid >= 1;
        const r = hernquistRadius(type.bulge * g.disc, (elliptical ? 1.3 : 0.6) * g.disc);
        const nrm = orbitNormal(type.flat);
        const e1 = Math.abs(nrm[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
        const a = [
          nrm[1] * e1[2] - nrm[2] * e1[1],
          nrm[2] * e1[0] - nrm[0] * e1[2],
          nrm[0] * e1[1] - nrm[1] * e1[0],
        ];
        const la = Math.hypot(...a);
        const u1 = a.map((v) => v / la);
        const u2 = [
          nrm[1] * u1[2] - nrm[2] * u1[1],
          nrm[2] * u1[0] - nrm[0] * u1[2],
          nrm[0] * u1[1] - nrm[1] * u1[0],
        ];
        const t = 2 * Math.PI * Math.random();
        // Somewhat eccentric orbits: a bit slower than circular.
        const v = speedAt(r) * (0.6 + 0.4 * Math.random()) * (Math.random() < 0.5 ? 1 : -1);
        place(
          [0, 1, 2].map((j) => r * (Math.cos(t) * u1[j] + Math.sin(t) * u2[j])),
          [0, 1, 2].map((j) => v * (-Math.sin(t) * u1[j] + Math.cos(t) * u2[j])),
        );
        state.start[i] = r / g.disc;
        state.birth[i] = -(SPHEROID_AGE[0] + (SPHEROID_AGE[1] - SPHEROID_AGE[0]) * Math.random());
        continue;
      }
      // Disc star or gas: circular orbit in the disc plane. Gas reaches out
      // to 1.3 disc radii and sits in a thinner layer.
      const isGas = s >= starN;
      let [R, t] = discPoint(
        isGas ? 1.3 * g.disc : g.disc,
        !isGas && Math.random() < (type.clumpy || 0),
      );
      if (live) {
        if (!isGas && !type.clumpy) {
          // Exponential disc, Σ ∝ e^(−R/Rd), out to 1.2 disc radii.
          do R = -scale * Math.log(Math.random() * Math.random() || 1e-12);
          while (R > 1.2 * g.disc || R < 0.5);
        }
        // Stars about 0.3 kpc thick, gas thinner.
        const zz = (isGas ? 1 : 2) * gaussian() * Math.max(1, (type.thick || 0.6) / 0.6);
        state.mass[i] = isGas ? (type.gas * g.mass) / gasN : discMass / (starN - spheroidN);
        pending.push({ i, R, t, z: zz, isGas });
        state.start[i] = R / g.disc;
        if (isGas) {
          state.kind[i] = KIND.GAS;
          state.u[i] = U_PER_1E4K;
          gasTotal++;
        } else {
          const [lo, hi] = type.discAge;
          state.birth[i] = -(lo + (hi - lo) * Math.random() ** (type.young || 1));
        }
        continue;
      }
      const vc = circularSpeed(g, R);
      // Puffy, stirred-up discs (irregulars) turn more slowly: their random
      // motions hold them up in part.
      const stir = type.stir || 0;
      const v = vc * (1 - stir);
      const sv = stir * vc;
      place(
        [R * Math.cos(t), R * Math.sin(t), (isGas ? 0.5 : 1) * (type.thick || 0.6) * gaussian()],
        [
          -v * Math.sin(t) + sv * gaussian(),
          v * Math.cos(t) + sv * gaussian(),
          0.5 * sv * gaussian(),
        ],
      );
      state.start[i] = R / g.disc;
      if (isGas) {
        state.kind[i] = KIND.GAS;
        state.mass[i] = (type.gas * g.mass) / gasN;
        state.u[i] = U_PER_1E4K;
        gasTotal++;
      } else {
        const [lo, hi] = type.discAge;
        state.birth[i] = -(lo + (hi - lo) * Math.random() ** (type.young || 1));
      }
    }
    if (!pending.length) return;
    // Self-gravitating disc: the pull of the disc itself (direct sum, in the
    // disc's own frame) plus the smooth bulge and halo sets each speed. Stars
    // get random motions from Toomre's criterion (Q ≈ 1.2: stable, but ready
    // to grow arms) and lag a little behind circular speed; gas is cold.
    const P = pending.length;
    const px = new Float64Array(P);
    const py = new Float64Array(P);
    const pz = new Float64Array(P);
    const pm = new Float64Array(P);
    const aR = new Float64Array(P);
    pending.forEach((q, a) => {
      px[a] = q.R * Math.cos(q.t);
      py[a] = q.R * Math.sin(q.t);
      pz[a] = q.z;
      pm[a] = state.mass[q.i];
    });
    const eps2 = GAS_SOFTENING * GAS_SOFTENING;
    for (let a = 0; a < P; a++) {
      let fx = 0;
      let fy = 0;
      for (let b = 0; b < P; b++) {
        if (b === a) continue;
        const dx = px[b] - px[a];
        const dy = py[b] - py[a];
        const dz = pz[b] - pz[a];
        const r2 = dx * dx + dy * dy + dz * dz + eps2;
        const f = (G_GALAXY * pm[b]) / (r2 * Math.sqrt(r2));
        fx += f * dx;
        fy += f * dy;
      }
      const R = Math.hypot(px[a], py[a]) || 1e-9;
      aR[a] = -(fx * px[a] + fy * py[a]) / R + R * pull(smooth, R * R);
    }
    pending.forEach((q, a) => {
      const vc = Math.sqrt(Math.max(0, q.R * aR[a]));
      let sR = 0.03 * vc;
      let vphi = vc;
      if (!q.isGas) {
        const sigma = (discMass / (2 * Math.PI * scale * scale)) * Math.exp(-q.R / scale);
        const kappa = (Math.SQRT2 * Math.max(vc, 1e-6)) / Math.max(q.R, 3);
        sR = Math.min(0.35 * vc, Math.max(0.03 * vc, (1.2 * 3.36 * G_GALAXY * sigma) / kappa));
        vphi = Math.sqrt(Math.max(0.3 * vc * vc, vc * vc - sR * sR * (q.R / scale)));
      }
      const vr = sR * gaussian();
      const vt = vphi + 0.7 * sR * gaussian();
      const ct = Math.cos(q.t);
      const st = Math.sin(q.t);
      placeAt(
        q.i,
        [px[a], py[a], pz[a]],
        [vr * ct - vt * st, vr * st + vt * ct, 0.5 * sR * gaussian()],
      );
    });
  });
  // The two galaxies themselves, last.
  specs.forEach((g, k) => {
    const j = total + k;
    state.kind[j] = KIND.BLACK_HOLE; // drawn as the galaxy's glowing centre
    state.mass[j] = totalMass(g);
    state.x[j] = cx + centres[k].p[0];
    state.y[j] = cy + centres[k].p[1];
    state.z[j] = centres[k].p[2];
    state.vx[j] = centres[k].v[0];
    state.vy[j] = centres[k].v[1];
    state.vz[j] = centres[k].v[2];
    state.home[j] = k;
  });
  return {
    state,
    stars: total,
    gas: gasTotal > 0,
    galaxies: specs.map((g, k) => ({
      mass: pullModels[k].mass,
      body: totalMass(g),
      core: g.core,
      disc: g.disc,
      halo: g.halo,
      type: g.type.short,
    })),
    selfGravity,
    friction: settings.friction !== false,
  };
}

// Engine-like object for the worker: same fields and methods it uses for
// the other tabs (positions, advance, energy...).
export function createTidalEngine({
  state,
  stars,
  galaxies,
  friction,
  gas,
  createForceSolver = null,
}) {
  const n = state.x.length;
  const x = Float64Array.from(state.x);
  const y = Float64Array.from(state.y);
  const z = Float64Array.from(state.z);
  const vx = Float64Array.from(state.vx);
  const vy = Float64Array.from(state.vy);
  const vz = Float64Array.from(state.vz);
  const mass = Float64Array.from(state.mass);
  const kind = Int8Array.from(state.kind);
  const { home, start } = state;
  const birth = Float64Array.from(state.birth);
  const G = galaxies.length;
  const ax = new Float64Array(n);
  const ay = new Float64Array(n);
  const az = new Float64Array(n);
  let time = 0;
  let frictionLost = 0; // orbital energy taken by halo friction
  // Gas: pressure, shocks, cooling, star formation and supernovae (the
  // Galaxy tab's gas physics); it feels the galaxies but no gravity of its
  // own, so stars form where collisions squeeze it.
  const hydro = gas
    ? createSPH({
        n,
        x,
        y,
        z,
        vx,
        vy,
        vz,
        ax,
        ay,
        az,
        mass,
        kind,
        u: state.u,
        G: G_GALAXY,
        birth,
        coolingTime: GAS_COOLING_TIME,
        sfEfficiency: 0.02,
        requireContraction: false,
      })
    : null;

  // Accelerations: every star from every galaxy; each galaxy from the other
  // with the symmetric pair force (see pairEnergy).
  function forces() {
    for (let i = 0; i < n; i++) {
      let fx = 0;
      let fy = 0;
      let fz = 0;
      const self = i >= stars ? i - stars : -1;
      for (let k = 0; k < G; k++) {
        if (k === self) continue;
        const j = stars + k;
        const dx = x[j] - x[i];
        const dy = y[j] - y[i];
        const dz = z[j] - z[i];
        const r2 = dx * dx + dy * dy + dz * dz;
        const f =
          self < 0
            ? pull(galaxies[k], r2)
            : 0.5 * (pull(galaxies[k], r2) + (mass[j] / mass[i]) * pull(galaxies[self], r2));
        fx += f * dx;
        fy += f * dy;
        fz += f * dz;
      }
      ax[i] = fx;
      ay[i] = fy;
      az[i] = fz;
    }
    if (m) gasGravity();
    hydro?.addForces();
  }

  // The gas's own gravity (direct sum, softened) among all the gas the
  // galaxies started with, including what has turned into stars since (they
  // keep its mass): holds the gas discs thin, lets the gas clump, and lets
  // tides raise bars and arms in it that drain its spin, so it can flow to
  // the centres. On the GPU when there is one (same solver as the other
  // tabs), otherwise a CPU loop over packed arrays.
  // (With self-gravitating discs, the disc stars join in: every tracer that
  // carries mass.)
  const gasIdx = [];
  for (let i = 0; i < stars; i++) if (state.mass[i] > 0) gasIdx.push(i);
  const m = gasIdx.length;
  const gx = new Float64Array(m);
  const gy = new Float64Array(m);
  const gz = new Float64Array(m);
  const gm = new Float64Array(m);
  const gfx = new Float64Array(m);
  const gfy = new Float64Array(m);
  const gfz = new Float64Array(m);
  const noCharge = new Float64Array(m);
  const eps2 = GAS_SOFTENING * GAS_SOFTENING;
  const solver =
    m >= 64 && createForceSolver
      ? createForceSolver({ n: m, gravity: G_GALAXY, electric: 0, softening2: eps2 })
      : null;
  function gasGravity() {
    for (let p = 0; p < m; p++) {
      const i = gasIdx[p];
      gx[p] = x[i];
      gy[p] = y[i];
      gz[p] = z[i];
      gm[p] = mass[i];
    }
    if (solver) {
      solver.compute(gx, gy, noCharge, gm, gfx, gfy, gz, gfz);
      for (let p = 0; p < m; p++) {
        gfx[p] /= gm[p];
        gfy[p] /= gm[p];
        gfz[p] /= gm[p];
      }
    } else {
      gfx.fill(0);
      gfy.fill(0);
      gfz.fill(0);
      for (let p = 0; p < m; p++) {
        const xi = gx[p];
        const yi = gy[p];
        const zi = gz[p];
        const mi = gm[p];
        let fx = 0;
        let fy = 0;
        let fz = 0;
        for (let q = p + 1; q < m; q++) {
          const dx = gx[q] - xi;
          const dy = gy[q] - yi;
          const dz = gz[q] - zi;
          const r2 = dx * dx + dy * dy + dz * dz + eps2;
          const f = G_GALAXY / (r2 * Math.sqrt(r2));
          const fq = f * gm[q];
          const fp = f * mi;
          fx += fq * dx;
          fy += fq * dy;
          fz += fq * dz;
          gfx[q] -= fp * dx;
          gfy[q] -= fp * dy;
          gfz[q] -= fp * dz;
        }
        gfx[p] += fx;
        gfy[p] += fy;
        gfz[p] += fz;
      }
    }
    for (let p = 0; p < m; p++) {
      const i = gasIdx[p];
      ax[i] += gfx[p];
      ay[i] += gfy[p];
      az[i] += gfz[p];
    }
  }

  // Halo friction on the pair's relative velocity (half a step, so the
  // kick–drift–kick stays symmetric): damps by e^(−γ·dt), γ falling off as
  // the halos separate. Momentum is conserved; the lost energy is booked.
  function haloFriction(dt) {
    if (!friction || G < 2) return;
    const a = stars;
    const b = stars + 1;
    const d2 = (x[b] - x[a]) ** 2 + (y[b] - y[a]) ** 2 + (z[b] - z[a]) ** 2;
    const reach2 = (0.6 * (galaxies[0].disc + galaxies[1].disc)) ** 2;
    const gamma = FRICTION * Math.exp(-d2 / reach2);
    const keep = Math.exp(-gamma * dt);
    const mt = mass[a] + mass[b];
    const mu = (mass[a] * mass[b]) / mt;
    const rel = [vx[b] - vx[a], vy[b] - vy[a], vz[b] - vz[a]];
    const cm = [
      (mass[a] * vx[a] + mass[b] * vx[b]) / mt,
      (mass[a] * vy[a] + mass[b] * vy[b]) / mt,
      (mass[a] * vz[a] + mass[b] * vz[b]) / mt,
    ];
    const v2 = rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2;
    frictionLost += 0.5 * mu * v2 * (1 - keep * keep);
    vx[a] = cm[0] - (mass[b] / mt) * keep * rel[0];
    vy[a] = cm[1] - (mass[b] / mt) * keep * rel[1];
    vz[a] = cm[2] - (mass[b] / mt) * keep * rel[2];
    vx[b] = cm[0] + (mass[a] / mt) * keep * rel[0];
    vy[b] = cm[1] + (mass[a] / mt) * keep * rel[1];
    vz[b] = cm[2] + (mass[a] / mt) * keep * rel[2];
  }

  function kick(h) {
    for (let i = 0; i < n; i++) {
      vx[i] += ax[i] * h;
      vy[i] += ay[i] * h;
      vz[i] += az[i] * h;
    }
    hydro?.kick(h);
  }

  forces();

  // Advance `frames` frames, within `budgetMs` of wall time; returns the
  // simulated frames actually advanced (less when the budget ran out).
  function advance(frames, budgetMs = Infinity) {
    const t0 = performance.now();
    let done = 0;
    while (done < frames - 1e-9) {
      if (done > 0 && performance.now() - t0 > budgetMs) break;
      // Steps of at most DT, shorter where hot gas needs it (Courant).
      const limit = hydro ? Math.max(0.02, hydro.timestep()) : DT;
      const h = Math.min(DT, limit, frames - done);
      haloFriction(h / 2);
      kick(h / 2);
      for (let i = 0; i < n; i++) {
        x[i] += vx[i] * h;
        y[i] += vy[i] * h;
        z[i] += vz[i] * h;
      }
      forces();
      kick(h / 2);
      haloFriction(h / 2);
      hydro?.cool(h);
      done += h;
    }
    time += done;
    return { advanced: done };
  }

  function energy() {
    let kinetic = 0;
    for (let k = 0; k < G; k++) {
      const j = stars + k;
      kinetic += 0.5 * mass[j] * (vx[j] ** 2 + vy[j] ** 2 + vz[j] ** 2);
    }
    let pot = 0;
    for (let k = 0; k < G; k++) {
      for (let l = k + 1; l < G; l++) {
        const a = stars + k;
        const b = stars + l;
        const d2 = (x[b] - x[a]) ** 2 + (y[b] - y[a]) ** 2 + (z[b] - z[a]) ** 2;
        pot += pairEnergy(galaxies[k], galaxies[l], d2);
      }
    }
    return {
      kinetic,
      potential: pot,
      total: kinetic + pot,
      radiated: frictionLost,
      ejected: 0,
      haloSwitch: 0,
      heat: 0,
    };
  }

  // Where the stars are: distance between the galaxies, and the share of
  // stars pulled out into tails and bridges (farther than 1.5 disc radii
  // from every galaxy centre) or captured (bound more tightly to the other
  // galaxy than to their own; only while the two are still apart).
  function measure() {
    const a = stars;
    const b = stars + 1;
    const separation = Math.hypot(x[b] - x[a], y[b] - y[a], z[b] - z[a]);
    let tails = 0;
    let captured = 0;
    const apart = separation > galaxies[0].disc + galaxies[1].disc;
    for (let i = 0; i < stars; i++) {
      let far = true;
      let best = -1;
      let bestE = 0;
      for (let k = 0; k < G; k++) {
        const j = stars + k;
        const r2 = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 + (z[i] - z[j]) ** 2;
        const inside = r2 < (1.5 * galaxies[k].disc) ** 2;
        if (inside) far = false;
        const e =
          0.5 * ((vx[i] - vx[j]) ** 2 + (vy[i] - vy[j]) ** 2 + (vz[i] - vz[j]) ** 2) +
          potential(galaxies[k], r2);
        if (r2 < galaxies[k].disc ** 2 && e < bestE) {
          bestE = e;
          best = k;
        }
      }
      if (far) tails++;
      else if (apart && best >= 0 && best !== home[i]) captured++;
    }
    return {
      separation: separation * 0.1, // kpc
      tails: tails / stars,
      captured: captured / stars,
      stars,
      formed: hydro ? hydro.formedMass : 0,
    };
  }

  return {
    n,
    x,
    y,
    z,
    vx,
    vy,
    vz,
    mass,
    kind,
    home,
    start,
    birth,
    hydro,
    stars,
    galaxies,
    events: {},
    haloEnabled: true,
    setHaloEnabled() {},
    advance,
    energy,
    measure,
    dispose() {
      solver?.dispose();
    },
    usesGpu: !!solver,
    get time() {
      return time;
    },
  };
}
