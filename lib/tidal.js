// Toy galaxy encounters: tidal tails, bridges and rings, the way Alar and
// Juri Toomre first explained them in 1972 (a "restricted" N-body model).
//
// - Each galaxy is one moving body: its dark matter halo and bulge, a
//   Plummer sphere of mass M and core radius a, Φ = −G·M / √(r² + a²).
//   The galaxies pull on each other as two such spheres.
// - Its disc is made of tracer stars: massless particles that feel the pull
//   of every galaxy but not of each other. They start on exact circular
//   orbits. Tails, bridges and rings are what tides make of these orbits.
// - Halo friction (optional, a toy version of dynamical friction): while the
//   halos overlap, the galaxies' relative motion is damped, as real halos
//   soak up orbital energy, so the galaxies fall back together and merge.
//   Momentum is conserved and the energy taken out is booked, so the energy
//   check still measures the integrator alone.
// Units as in the Galaxy tab: 1 px = 0.1 kpc, mass 10⁹ M☉, frame = 1 Myr.

import { G_GALAXY, KIND, WORLD_HEIGHT, WORLD_WIDTH } from "./physics";

const DT = 0.5; // Myr per step (≥ 100 steps per orbit of the innermost stars)
const FRICTION = 0.005; // relative-velocity damping per Myr at full overlap
// (tuned so equal galaxies swing apart after the first pass, fall back and
// merge about a billion years later)

// Galaxy models: mass (10⁹ M☉), core radius and disc radius (px).
const BIG = { mass: 100, core: 30, disc: 110 };
const SMALL = { mass: 30, core: 15, disc: 60 };

// Disc orientation: tilt (degrees) of its spin from the orbit's spin, and
// the azimuth of that tilt. Tilt < 90°: the disc turns the same way as the
// orbit (prograde); > 90°: against it (retrograde).
export const ENCOUNTERS = {
  antennae: {
    label: "Two equal spirals, both prograde",
    hint: "Two discs turning the same way as their orbit: each grows a long tail on its far side and a bridge towards the other, and with halo friction they fall back and merge (like the Antennae galaxies).",
    galaxies: [
      { ...BIG, tilt: 25, azimuth: 0 },
      { ...BIG, tilt: 60, azimuth: 90 },
    ],
    orbit: "parabolic",
  },
  opposite: {
    label: "Prograde against retrograde",
    hint: "The same encounter, but the second disc turns against the orbit. Only the prograde disc is torn into a tail: its stars move along with the passing galaxy and feel its pull for longer. Toomre's key result.",
    galaxies: [
      { ...BIG, tilt: 20, azimuth: 0 },
      { ...BIG, tilt: 160, azimuth: 0 },
    ],
    orbit: "parabolic",
  },
  companion: {
    label: "A small companion passing by",
    hint: "A companion of a third of the mass sweeps past a big disc: one long arm curls out behind, another reaches towards the companion as a bridge (like the Whirlpool galaxy and its companion).",
    galaxies: [
      { ...BIG, tilt: 15, azimuth: 0 },
      { ...SMALL, tilt: 40, azimuth: 45 },
    ],
    orbit: "parabolic",
  },
  ring: {
    label: "Bullseye: a companion through the centre",
    hint: "A small galaxy drops straight through the middle of a disc. Its sudden pull makes every orbit contract and spring back together, sending a ring of stars racing outwards (like the Cartwheel galaxy).",
    galaxies: [
      { ...BIG, tilt: 0, azimuth: 0 },
      { ...SMALL, tilt: 30, azimuth: 0 },
    ],
    orbit: "headOn",
  },
};

const rad = (deg) => (deg * Math.PI) / 180;

// Circular speed around a Plummer sphere at radius R.
const circularSpeed = (g, R) =>
  Math.sqrt((G_GALAXY * g.mass * R * R) / (R * R + g.core * g.core) ** 1.5);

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

// Initial conditions: galaxies (centre, velocity) and their tracer stars.
export function createEncounter(settings) {
  const preset = ENCOUNTERS[settings.encounter] || ENCOUNTERS.antennae;
  const specs = preset.galaxies;
  const [A, B] = specs;
  const M = A.mass + B.mass;
  const GM = G_GALAXY * M;
  let rel; // B − A: position and velocity
  if (preset.orbit === "headOn") {
    // Dropped from 35 kpc above the disc, slightly off-centre, at the speed
    // of a fall from far away.
    const d = 350;
    const v = Math.sqrt((2 * GM) / Math.sqrt(d * d + A.core ** 2 + B.core ** 2));
    rel = { p: [12, 0, d], v: [0, 0, -v] };
  } else {
    // Parabolic orbit (just unbound, as galaxies falling together from far
    // away) with closest approach q, starting 50 kpc apart.
    const q = settings.pericentre / 0.1;
    const d = Math.max(500, 2.2 * q);
    const f = -Math.acos(Math.min(1, (2 * q) / d - 1));
    const h = Math.sqrt(2 * GM * q);
    const vTotal = Math.sqrt((2 * GM) / d);
    const vt = h / d;
    const vr = -Math.sqrt(Math.max(0, vTotal * vTotal - vt * vt));
    const er = [Math.cos(f), Math.sin(f)];
    const et = [-Math.sin(f), Math.cos(f)];
    rel = {
      p: [d * er[0], d * er[1], 0],
      v: [vr * er[0] + vt * et[0], vr * er[1] + vt * et[1], 0],
    };
  }
  const centres = [
    { p: rel.p.map((c) => (-B.mass / M) * c), v: rel.v.map((c) => (-B.mass / M) * c) },
    { p: rel.p.map((c) => (A.mass / M) * c), v: rel.v.map((c) => (A.mass / M) * c) },
  ];

  // Stars shared out by disc area, so both discs look equally dense.
  const total = Math.max(2, settings.numberOfParticles);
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
    home: new Int8Array(n), // galaxy each star started in
    start: new Float32Array(n), // its starting radius / disc radius
  };
  const cx = WORLD_WIDTH / 2;
  const cy = WORLD_HEIGHT / 2;
  let i = 0;
  specs.forEach((g, k) => {
    const c = centres[k];
    for (let s = 0; s < counts[k]; s++, i++) {
      // Even surface density from 10% to 100% of the disc radius (the classic
      // rings of test stars), a thin disc, exactly circular orbits.
      const R = g.disc * Math.sqrt(0.01 + 0.99 * Math.random());
      const t = 2 * Math.PI * Math.random();
      const v = circularSpeed(g, R);
      const p = orient(g.tilt, g.azimuth, [R * Math.cos(t), R * Math.sin(t), 0.6 * gaussian()]);
      const u = orient(g.tilt, g.azimuth, [-v * Math.sin(t), v * Math.cos(t), 0]);
      state.x[i] = cx + c.p[0] + p[0];
      state.y[i] = cy + c.p[1] + p[1];
      state.z[i] = c.p[2] + p[2];
      state.vx[i] = c.v[0] + u[0];
      state.vy[i] = c.v[1] + u[1];
      state.vz[i] = c.v[2] + u[2];
      state.home[i] = k;
      state.start[i] = R / g.disc;
    }
  });
  // The two galaxies themselves, last.
  specs.forEach((g, k) => {
    const j = total + k;
    state.kind[j] = KIND.BLACK_HOLE; // drawn as the galaxy's glowing centre
    state.mass[j] = g.mass;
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
    galaxies: specs.map((g) => ({ mass: g.mass, core: g.core, disc: g.disc })),
    friction: settings.friction !== false,
  };
}

// Engine-like object for the worker: same fields and methods it uses for
// the other tabs (positions, advance, energy...).
export function createTidalEngine({ state, stars, galaxies, friction }) {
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
  const G = galaxies.length;
  const core2 = galaxies.map((g) => g.core * g.core);
  const ax = new Float64Array(n);
  const ay = new Float64Array(n);
  const az = new Float64Array(n);
  let time = 0;
  let frictionLost = 0; // orbital energy taken by halo friction

  // Accelerations: every particle from every galaxy (the galaxies on each
  // other as two Plummer spheres, softened by both core radii).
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
        const s2 = dx * dx + dy * dy + dz * dz + core2[k] + (self >= 0 ? core2[self] : 0);
        const f = (G_GALAXY * mass[j]) / (s2 * Math.sqrt(s2));
        fx += f * dx;
        fy += f * dy;
        fz += f * dz;
      }
      ax[i] = fx;
      ay[i] = fy;
      az[i] = fz;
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
  }

  forces();

  // Advance `frames` frames, within `budgetMs` of wall time; returns the
  // simulated frames actually advanced (less when the budget ran out).
  function advance(frames, budgetMs = Infinity) {
    const t0 = performance.now();
    const steps = Math.max(1, Math.round(frames / DT));
    const h = frames / steps;
    let done = 0;
    for (; done < steps; done++) {
      if (done > 0 && performance.now() - t0 > budgetMs) break;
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
    }
    time += done * h;
    return { advanced: done * h };
  }

  function energy() {
    let kinetic = 0;
    for (let k = 0; k < G; k++) {
      const j = stars + k;
      kinetic += 0.5 * mass[j] * (vx[j] ** 2 + vy[j] ** 2 + vz[j] ** 2);
    }
    let potential = 0;
    for (let k = 0; k < G; k++) {
      for (let l = k + 1; l < G; l++) {
        const a = stars + k;
        const b = stars + l;
        const s2 = (x[b] - x[a]) ** 2 + (y[b] - y[a]) ** 2 + (z[b] - z[a]) ** 2;
        potential -= (G_GALAXY * mass[a] * mass[b]) / Math.sqrt(s2 + core2[k] + core2[l]);
      }
    }
    return {
      kinetic,
      potential,
      total: kinetic + potential,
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
          0.5 * ((vx[i] - vx[j]) ** 2 + (vy[i] - vy[j]) ** 2 + (vz[i] - vz[j]) ** 2) -
          (G_GALAXY * mass[j]) / Math.sqrt(r2 + core2[k]);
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
    stars,
    galaxies,
    events: {},
    usesGpu: false,
    haloEnabled: true,
    setHaloEnabled() {},
    advance,
    energy,
    measure,
    dispose() {},
    get time() {
      return time;
    },
  };
}
