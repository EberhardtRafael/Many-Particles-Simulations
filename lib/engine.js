// 2D particle engine shared by the classical and the semi-classical model.
//
// Integration: velocity Verlet (kick-drift-kick), symplectic and
// time-reversible, with multiple time stepping (impulse r-RESPA): long-range
// forces are applied as kicks, recomputed as often as the standard N-body
// criterion h = η·sqrt(ε/|a|) asks for; contacts are handled inside the drift.
// When the criterion would need more than MAX_FORCE_STEPS per frame, or the
// frame's time budget runs out, the frame advances less simulated time
// instead of losing accuracy ("slow motion"), which is reported to the UI.
//
// Forces: Newtonian gravity plus Coulomb, inverse-square with Plummer
// softening ε. Per pair C = ke·qi·qj − G·mi·mj:
//   F_i = C (r_i − r_j) / (r² + ε²)^(3/2),   U = C / sqrt(r² + ε²)
// The O(N²) sum runs on the GPU when available (gpuForces.js).
//
// Contacts: exact elastic hard-disk collisions with continuous collision
// detection (each pair's time of contact inside the substep is solved
// exactly, so nothing tunnels), found with a uniform grid; large particles
// search a wider ring of cells.
//
// Semi-classical model (`atomic`): atoms are single particles carrying a
// Bohr level n (L = nħ, E_n = −Ry/n², r_n = n²·a0).
// - At each contact with an atom, the atom's level and the pair's relative
//   kinetic energy are redrawn from the pair's microcanonical distribution:
//   P(m) ∝ g_m · σ_m · sqrt(K_m), with degeneracy g_m = 2m², contact size σ_m
//   and K_m the relative kinetic energy left after the jump. That
//   satisfies detailed balance, so level populations relax to Boltzmann.
//   Energy and momentum are conserved exactly.
// - Ionization: same rule, with the continuum as one extra final state.
// - Recombination: a free electron–proton pair whose energy has fallen
//   below the highest level becomes an atom in the highest level it can
//   reach; the leftover energy goes to the nearest third particle
//   (three-body recombination).
// - Radiation: excited atoms decay with hydrogen's spontaneous emission
//   rates; the photon energy is removed and recorded in the spectrum.
// Stars (`stars`): no walls, and touching stars merge into one (mass and
// momentum conserved). The relative kinetic energy becomes heat inside the
// merged star and the pair's mutual binding becomes its internal binding;
// both are booked exactly in the internal energy.
// Classical model: radiation is Larmor's formula P = (2/3)·ke·q²·a²/c³,
// removed from each charge's kinetic energy, recorded at its frequency ħω.
// Every change in internal energy, every potential energy change from
// charges appearing or vanishing, and every radiated photon is accounted,
// so (kinetic + potential + internal + radiated) is conserved up to
// integration error.

import { createSPH } from "./sph";
import { createAGN } from "./agn";
import {
  A0,
  KIND,
  emissionRates,
  nfwEnclosedMass,
  nfwPotential,
  starRadius,
  hbar,
  levelDegeneracy,
  levelEnergy,
  levelRadius,
  lightSpeed,
  REAL_MASS_RATIO,
  SPECTRUM_BINS,
  SPECTRUM_MAX_EV,
  toEV,
} from "./physics";

const MAX_FORCE_STEPS = 64;
const MAX_SUBSTEPS = 16;
// Below this many particles the CPU is faster than a GPU round-trip.
const GPU_MIN_PARTICLES = 384;
const FORCE_STEP_TRAVEL = 0.5; // in softening lengths

export function createEngine({
  state, // { n, x, y, vx, vy, mass, charge, radius, kind, level } (copied)
  gravity,
  electric,
  softening,
  width,
  height,
  accuracy = 0.03, // η²
  createForceSolver,
  radiation = 0, // speed-up factor (c_real / c)³, 0 = off
  atomic = null, // { nmax, me } for the semi-classical model
  stars = null, // { radiusScale, onMerge(i, j, mi, mj) } for the gravity tab
  walls = !stars, // charges stay in a box; stars and galaxies fly free
  // Fixed dark matter halo (galaxy tab): { mass, rs, c, cx, cy, cz, enabled }.
  halo = null,
  // How far (in softening lengths) a particle may move per force step. Tight
  // for close encounters (charges, star clusters); smooth galaxies can use
  // much more, leaving the acceleration criterion in charge.
  forceStepTravel = FORCE_STEP_TRAVEL,
  // Gas (galaxy tab): SPH pressure, cooling, star formation and feedback for
  // particles of kind GAS; their thermal energies come in state.u.
  gas = false,
  onStarFormed = null,
  // Central supermassive black hole (galaxy tab): accretion and feedback.
  agn = false,
  // Fixed planet (rings tab): { mass, radius, cx, cy, cz }. It pulls like a
  // point mass and absorbs whatever touches its surface.
  planet = null,
  // Inelastic contacts (rings tab): touching particles bounce, keeping this
  // fraction of their approach speed (coefficient of restitution); the rest
  // becomes heat. Without it, contacts are elastic (charges) or mergers.
  restitution = null,
  random = Math.random,
}) {
  const { n } = state;
  const x = Float64Array.from(state.x);
  const y = Float64Array.from(state.y);
  const vx = Float64Array.from(state.vx);
  const vy = Float64Array.from(state.vy);
  // Third dimension: real only when the state has z (3D star clusters);
  // flat worlds keep z = 0 everywhere, so the same code serves both.
  const is3d = !!state.z;
  const z = is3d ? Float64Array.from(state.z) : new Float64Array(n);
  const vz = is3d ? Float64Array.from(state.vz) : new Float64Array(n);
  const mass = Float64Array.from(state.mass);
  const charge = Float64Array.from(state.charge);
  const radius = Float64Array.from(state.radius);
  const kind = Int8Array.from(state.kind);
  const level = Int8Array.from(state.level);
  const invMass = mass.map((m) => (m > 0 ? 1 / m : 0));
  const ax = new Float64Array(n);
  const ay = new Float64Array(n);
  const az = new Float64Array(n);
  // Birth times (Myr) of star particles (galaxy tab), for ages and colours.
  const birth = state.birth ? Float64Array.from(state.birth) : null;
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
        G: gravity,
        birth,
      })
    : null;
  const eps2 = softening * softening;

  let potentialEnergy = 0;
  let internalEnergy = 0;
  let radiated = 0;
  let heat = 0; // collision heat (relative kinetic energy of merged pairs)
  let ejected = 0; // energy carried away by mass that left the system
  // Energy added or removed by switching the dark matter halo on or off
  // (an outside intervention, booked so the energy check stays meaningful).
  let haloSwitch = 0;
  let time = 0;
  const spectrum = new Float64Array(SPECTRUM_BINS + 1); // last bin = overflow
  const events = {
    excitation: 0,
    deexcitation: 0,
    ionization: 0,
    recombination: 0,
    emission: 0,
    merger: 0,
  };

  // Hidden electron slots, reused on ionization.
  const freeSlots = [];
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) freeSlots.push(i);
    if (kind[i] === KIND.ATOM) internalEnergy += levelEnergy(level[i]);
  }

  const nmax = atomic?.nmax ?? 0;
  const me = atomic ? atomic.me : 1 / REAL_MASS_RATIO;
  const rates = atomic && radiation > 0 ? emissionRates(me, radiation) : null;
  const decayTotal = rates ? rates.map((row) => row.reduce((s, v) => s + v, 0)) : null;
  // Classical radiation uses the real electron's ħ and c (scaled by the
  // speed-up), so frequencies can be compared with Bohr's lines.
  const cLight = radiation > 0 ? lightSpeed(1 / REAL_MASS_RATIO) / Math.cbrt(radiation) : 0;
  const hbarClassical = hbar(1 / REAL_MASS_RATIO);

  const hasForces = gravity !== 0 || electric !== 0 || !!halo || !!planet;
  const solver =
    hasForces && createForceSolver && n >= GPU_MIN_PARTICLES
      ? createForceSolver({ n, gravity, electric, softening2: eps2 })
      : null;
  const forceList = new Int32Array(n);

  // Contact geometry.
  let radiusSum = 0;
  let radiusCount = 0;
  for (let i = 0; i < n; i++) {
    if (radius[i] > 0) {
      radiusSum += radius[i];
      radiusCount++;
    }
  }
  const meanRadius = radiusCount ? radiusSum / radiusCount : 0;
  const typicalRadius = atomic ? A0 : Math.max(meanRadius, softening, 0.25);
  // Grains move at most one radius per substep (smaller contact cells,
  // fewer pairs to check in a packed pile); others two.
  const travelPerSubstep = (restitution !== null ? 1 : 2) * typicalRadius;
  let visible = 0;
  for (let i = 0; i < n; i++) if (kind[i] !== KIND.HIDDEN) visible++;
  // Grains (inelastic contacts) pack tightly: cells just big enough for a
  // contact within one substep.
  const cellSize =
    restitution !== null
      ? 2 * (typicalRadius + travelPerSubstep)
      : Math.max(
          2 * (typicalRadius + travelPerSubstep),
          0.8 * Math.sqrt((width * height) / Math.max(1, visible)),
        );
  const cols = Math.max(1, Math.ceil(width / cellSize));
  const rows = Math.max(1, Math.ceil(height / cellSize));
  const cellStart = new Int32Array(cols * rows + 1);
  const cellFill = new Int32Array(cols * rows);
  const cellItems = new Int32Array(n);
  const cellOf = new Int32Array(n);
  const reach = new Float64Array(n);
  let gridCount = 0;

  function setMass(i, m) {
    mass[i] = m;
    invMass[i] = m > 0 ? 1 / m : 0;
  }

  // ---------------------------------------------------------------- forces

  function computeForces() {
    if (!hasForces) return;
    computeParticleForces();
    if (halo?.enabled) addHaloForces();
    if (planet) addPlanetForces();
    hydro?.addForces();
  }

  // The planet's pull, −G·M/r² towards its centre, and its potential energy.
  function addPlanetForces() {
    let pe = 0;
    const GM = gravity * planet.mass;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN || mass[i] === 0) continue;
      const dx = x[i] - planet.cx;
      const dy = y[i] - planet.cy;
      const dz = z[i] - planet.cz;
      const r = Math.max(Math.hypot(dx, dy, dz), planet.radius);
      const s = -GM / (r * r * r);
      ax[i] += s * dx;
      ay[i] += s * dy;
      az[i] += s * dz;
      pe -= (GM * mass[i]) / r;
    }
    potentialEnergy += pe;
  }

  // Particles touching the planet's surface are absorbed. Their kinetic and
  // potential energy leave with them (booked as ejected, like mass lost).
  let absorbedMass = 0;
  function absorbOnPlanet() {
    const GM = gravity * planet.mass;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      const r = Math.hypot(x[i] - planet.cx, y[i] - planet.cy, z[i] - planet.cz);
      if (r > planet.radius + radius[i]) continue;
      const m = mass[i];
      ejected +=
        0.5 * m * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]) -
        (GM * m) / Math.max(r, planet.radius) +
        m * gravityPotentialAt(x[i], y[i], z[i], i, -1);
      absorbedMass += m;
      kind[i] = KIND.HIDDEN;
      setMass(i, 0);
      radius[i] = 0;
      events.absorbed = (events.absorbed || 0) + 1;
    }
  }

  // The halo's pull on every particle: −G·M(<r)/r² towards its centre (with
  // the same softening as the particles), and its potential energy.
  function haloPotentialEnergy() {
    let pe = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN || mass[i] === 0) continue;
      const r = Math.hypot(x[i] - halo.cx, y[i] - halo.cy, z[i] - halo.cz);
      pe += mass[i] * nfwPotential(r, halo, gravity);
    }
    return pe;
  }

  function addHaloForces() {
    let pe = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN || mass[i] === 0) continue;
      const dx = x[i] - halo.cx;
      const dy = y[i] - halo.cy;
      const dz = z[i] - halo.cz;
      const r = Math.hypot(dx, dy, dz);
      const rs = Math.sqrt(r * r + eps2);
      const s = (-gravity * nfwEnclosedMass(rs, halo)) / (rs * rs * rs);
      ax[i] += s * dx;
      ay[i] += s * dy;
      az[i] += s * dz;
      pe += mass[i] * nfwPotential(r, halo, gravity);
    }
    potentialEnergy += pe;
  }

  // An outside push on particle i (rings tab: tidal decay, the nudge
  // button): its velocity changes by dv; the kinetic energy that adds or
  // removes is booked with the other outside interventions (haloSwitch), so
  // the energy check still measures only the integrator. Call between
  // advance() calls, when velocities are in step with positions.
  function nudge(i, dvx, dvy, dvz) {
    if (kind[i] === KIND.HIDDEN) return;
    const before = vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i];
    vx[i] += dvx;
    vy[i] += dvy;
    vz[i] += dvz;
    const after = vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i];
    haloSwitch -= 0.5 * mass[i] * (after - before);
  }

  function setHaloEnabled(on) {
    if (!halo || halo.enabled === on) return;
    const pe = haloPotentialEnergy();
    haloSwitch += on ? -pe : pe;
    halo.enabled = on;
    computeForces();
  }

  function computeParticleForces() {
    if (solver) {
      potentialEnergy = solver.compute(x, y, charge, mass, ax, ay, is3d ? z : null, az);
      for (let i = 0; i < n; i++) {
        ax[i] *= invMass[i];
        ay[i] *= invMass[i];
        az[i] *= invMass[i];
      }
      return;
    }
    let count = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      if (gravity !== 0 || charge[i] !== 0) forceList[count++] = i;
    }
    ax.fill(0);
    ay.fill(0);
    az.fill(0);
    let pe = 0;
    for (let a = 0; a < count; a++) {
      const i = forceList[a];
      const qi = electric * charge[i];
      const mi = gravity * mass[i];
      let fxi = 0;
      let fyi = 0;
      let fzi = 0;
      for (let b = a + 1; b < count; b++) {
        const j = forceList[b];
        const c = qi * charge[j] - mi * mass[j];
        if (c === 0) continue;
        const dx = x[i] - x[j];
        const dy = y[i] - y[j];
        const dz = z[i] - z[j];
        const invR = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
        const s = c * invR * invR * invR;
        fxi += s * dx;
        fyi += s * dy;
        fzi += s * dz;
        ax[j] -= s * dx;
        ay[j] -= s * dy;
        az[j] -= s * dz;
        pe += c * invR;
      }
      ax[i] += fxi;
      ay[i] += fyi;
      az[i] += fzi;
    }
    for (let a = 0; a < count; a++) {
      const i = forceList[a];
      ax[i] *= invMass[i];
      ay[i] *= invMass[i];
      az[i] *= invMass[i];
    }
    potentialEnergy = pe;
  }

  // Electric potential at (px, py) from every charge except two.
  function potentialAt(px, py, skipA, skipB) {
    let phi = 0;
    for (let k = 0; k < n; k++) {
      if (charge[k] === 0 || k === skipA || k === skipB) continue;
      const dx = px - x[k];
      const dy = py - y[k];
      phi += charge[k] / Math.sqrt(dx * dx + dy * dy + eps2);
    }
    return electric * phi;
  }

  // Gravitational potential at (px, py, pz) from every mass except two.
  function gravityPotentialAt(px, py, pz, skipA, skipB) {
    let phi = 0;
    for (let k = 0; k < n; k++) {
      if (mass[k] === 0 || kind[k] === KIND.HIDDEN || k === skipA || k === skipB) continue;
      const dx = px - x[k];
      const dy = py - y[k];
      const dz = pz - z[k];
      phi -= mass[k] / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
    }
    return gravity * phi;
  }

  // Merge star j into star i at their contact instant. Mass, momentum and
  // the centre of mass are conserved; the mechanical energy that disappears
  // (relative kinetic energy, plus the pair's mutual binding, plus the tiny
  // change in the potential of the others) becomes internal energy.
  //
  // Inside a leapfrog step velocities are half-step values; the true
  // relative velocity at the contact instant t (time into the force step of
  // length h) is u + (a_j − a_i)·(t − h/2). Booking the half-step value
  // instead would create or destroy energy at every merger.
  function mergeStars(i, j, contactTime) {
    const mi = mass[i];
    const mj = mass[j];
    const lag = contactTime - forceStepLength / 2;
    const ux = vx[j] - vx[i] + (ax[j] - ax[i]) * lag;
    const uy = vy[j] - vy[i] + (ay[j] - ay[i]) * lag;
    const uz = vz[j] - vz[i] + (az[j] - az[i]) * lag;
    const relativeKinetic =
      (0.5 * mass[i] * mass[j] * (ux * ux + uy * uy + uz * uz)) / (mass[i] + mass[j]);
    const M = mass[i] + mass[j];
    const X = (mass[i] * x[i] + mass[j] * x[j]) / M;
    const Y = (mass[i] * y[i] + mass[j] * y[j]) / M;
    const Z = (mass[i] * z[i] + mass[j] * z[j]) / M;
    const VX = (mass[i] * vx[i] + mass[j] * vx[j]) / M;
    const VY = (mass[i] * vy[i] + mass[j] * vy[j]) / M;
    const VZ = (mass[i] * vz[i] + mass[j] * vz[j]) / M;
    const dx = x[i] - x[j];
    const dy = y[i] - y[j];
    const dz = z[i] - z[j];
    const before =
      relativeKinetic -
      (gravity * mass[i] * mass[j]) / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2) +
      mass[i] * gravityPotentialAt(x[i], y[i], z[i], i, j) +
      mass[j] * gravityPotentialAt(x[j], y[j], z[j], i, j);
    const after = M * gravityPotentialAt(X, Y, Z, i, j);
    internalEnergy += before - after;
    heat += relativeKinetic;

    x[i] = X;
    y[i] = Y;
    z[i] = Z;
    vx[i] = VX;
    vy[i] = VY;
    vz[i] = VZ;
    // Momentum-weighted acceleration until the next force evaluation (used
    // if this star merges again within the same step).
    ax[i] = (mass[i] * ax[i] + mass[j] * ax[j]) / M;
    ay[i] = (mass[i] * ay[i] + mass[j] * ay[j]) / M;
    az[i] = (mass[i] * az[i] + mass[j] * az[j]) / M;
    setMass(i, M);
    if (stars) radius[i] = starRadius(M, stars.radiusScale);

    kind[j] = KIND.HIDDEN;
    setMass(j, 0);
    radius[j] = 0;
    vx[j] = vy[j] = vz[j] = ax[j] = ay[j] = az[j] = 0;
    events.merger++;
    stars?.onMerge?.(i, j, mi, mj);
  }

  // Star i sheds mass (stellar wind, planetary nebula, supernova) down to
  // newMass. The lost mass leaves with the star's velocity and position, so
  // it carries ½·Δm·v² of kinetic and Δm·φ of potential energy; both are
  // booked as ejected, keeping the energy check exact.
  function loseMass(i, newMass) {
    const dm = mass[i] - newMass;
    if (dm <= 0) return;
    const phi = gravityPotentialAt(x[i], y[i], z[i], i, -1);
    ejected += 0.5 * dm * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]) + dm * phi;
    potentialEnergy -= dm * phi;
    // Same acceleration (gravity doesn't depend on the mass that feels it).
    setMass(i, newMass);
  }

  function kick(dt) {
    for (let i = 0; i < n; i++) {
      vx[i] += ax[i] * dt;
      vy[i] += ay[i] * dt;
      vz[i] += az[i] * dt;
    }
    hydro?.kick(dt);
  }

  function recordPhoton(energyRy, amount) {
    const bin = Math.floor((toEV(energyRy) / SPECTRUM_MAX_EV) * SPECTRUM_BINS);
    spectrum[Math.min(SPECTRUM_BINS, Math.max(0, bin))] += toEV(amount);
  }

  // Larmor radiation of accelerated charges (classical model).
  function radiateLarmor(dt) {
    const k = ((2 / 3) * electric) / (cLight * cLight * cLight);
    for (let i = 0; i < n; i++) {
      if (charge[i] === 0) continue;
      const a2 = ax[i] * ax[i] + ay[i] * ay[i];
      const v2 = vx[i] * vx[i] + vy[i] * vy[i];
      if (a2 === 0 || v2 === 0) continue;
      const kinetic = 0.5 * mass[i] * v2;
      const lost = Math.min(kinetic, k * charge[i] * charge[i] * a2 * dt);
      const s = Math.sqrt(1 - lost / kinetic);
      vx[i] *= s;
      vy[i] *= s;
      radiated += lost;
      // Instantaneous angular frequency of the motion, ω = |a × v| / v².
      const omega = Math.abs(ax[i] * vy[i] - ay[i] * vx[i]) / v2;
      recordPhoton(hbarClassical * omega, lost);
    }
  }

  // ---------------------------------------------------------------- atoms

  // Give the pair (a, b) relative kinetic energy K, keeping the centre of
  // mass velocity (so momentum is conserved) and the relative direction.
  function setRelativeEnergy(a, b, K) {
    const M = mass[a] + mass[b];
    const mu = (mass[a] * mass[b]) / M;
    const cx = (mass[a] * vx[a] + mass[b] * vx[b]) / M;
    const cy = (mass[a] * vy[a] + mass[b] * vy[b]) / M;
    let ux = vx[b] - vx[a];
    let uy = vy[b] - vy[a];
    const u = Math.hypot(ux, uy);
    const speed = Math.sqrt((2 * Math.max(0, K)) / mu);
    if (u > 0) {
      ux *= speed / u;
      uy *= speed / u;
    } else {
      const t = 2 * Math.PI * random();
      ux = speed * Math.cos(t);
      uy = speed * Math.sin(t);
    }
    vx[a] = cx - (mass[b] / M) * ux;
    vy[a] = cy - (mass[b] / M) * uy;
    vx[b] = cx + (mass[a] / M) * ux;
    vy[b] = cy + (mass[a] / M) * uy;
  }

  function relativeEnergy(a, b) {
    const mu = (mass[a] * mass[b]) / (mass[a] + mass[b]);
    const ux = vx[b] - vx[a];
    const uy = vy[b] - vy[a];
    return 0.5 * mu * (ux * ux + uy * uy);
  }

  function setLevel(a, m) {
    internalEnergy += levelEnergy(m) - levelEnergy(level[a]);
    level[a] = m;
    radius[a] = levelRadius(m);
  }

  const weights = new Float64Array(8);

  // Inelastic contact between an atom and another particle. Returns the
  // index of a newly freed electron (to be moved with the pair) or -1.
  function atomContact(i, j) {
    let a = i;
    let q = j;
    if (kind[i] !== KIND.ATOM || (kind[j] === KIND.ATOM && random() < 0.5)) {
      a = j;
      q = i;
    }
    const K = relativeEnergy(a, q);
    const n0 = level[a];
    const available = K + levelEnergy(n0);
    let total = 0;
    for (let m = 1; m <= nmax; m++) {
      const Km = available - levelEnergy(m);
      weights[m] = Km > 0 ? levelDegeneracy(m) * (levelRadius(m) + radius[q]) * Math.sqrt(Km) : 0;
      total += weights[m];
    }
    // The continuum, treated as one extra state just above the top level.
    let ion = null;
    let ionWeight = 0;
    if (available > 0 && freeSlots.length) {
      ion = planIonization(a);
      ion.K = available - ion.externalEnergy;
      if (ion.K > 0) {
        const nc = nmax + 1;
        ionWeight = levelDegeneracy(nc) * (levelRadius(nc) + radius[q]) * Math.sqrt(ion.K);
      }
    }
    total += ionWeight;
    if (total === 0) return -1;
    let pick = random() * total;
    if (pick < ionWeight) return ionize(a, q, ion);
    pick -= ionWeight;
    let m = 1;
    while (m < nmax && pick >= weights[m]) pick -= weights[m++];
    if (m === n0) return -1; // elastic
    setRelativeEnergy(a, q, available - levelEnergy(m));
    events[m > n0 ? "excitation" : "deexcitation"]++;
    setLevel(a, m);
    return -1;
  }

  // Where the electron and proton of atom a would appear if it ionized, in a
  // random direction, with zero pair energy (just unbound). They start at
  // the edge of the binding range (ke/|E_nmax|, the widest pair the top
  // level can hold) rather than at the orbit radius: the energy ledger is the
  // same, but the electron leaves with a modest speed in a weak field instead
  // of a huge one that the current timestep was not chosen for.
  // externalEnergy is the potential energy the two new charges would have
  // with every other charge.
  function planIonization(a) {
    const M = mass[a];
    const e = freeSlots[freeSlots.length - 1];
    const mElectron = mass[e];
    const d = releaseDistance;
    const t = 2 * Math.PI * random();
    const dx = Math.cos(t);
    const dy = Math.sin(t);
    const px = x[a] - (mElectron / M) * d * dx;
    const py = y[a] - (mElectron / M) * d * dy;
    const ex = x[a] + ((M - mElectron) / M) * d * dx;
    const ey = y[a] + ((M - mElectron) / M) * d * dy;
    const externalEnergy = potentialAt(px, py, a, -1) - potentialAt(ex, ey, a, -1);
    return { d, px, py, ex, ey, externalEnergy, K: 0 };
  }

  function ionize(a, q, plan) {
    setRelativeEnergy(a, q, plan.K);
    const e = freeSlots.pop();
    const M = mass[a];
    const mElectron = mass[e];
    const mProton = M - mElectron;
    const mu = (mElectron * mProton) / M;
    // Relative speed for zero pair energy: ½μu² = ke / sqrt(d² + ε²).
    const u = Math.sqrt((2 * electric) / (mu * Math.sqrt(plan.d * plan.d + eps2)));
    const t = 2 * Math.PI * random();
    const ux = u * Math.cos(t);
    const uy = u * Math.sin(t);
    const cvx = vx[a];
    const cvy = vy[a];
    internalEnergy -= levelEnergy(level[a]);

    kind[a] = KIND.POSITIVE;
    level[a] = 0;
    charge[a] = 1;
    radius[a] = 0;
    setMass(a, mProton);
    x[a] = plan.px;
    y[a] = plan.py;
    vx[a] = cvx - (mElectron / M) * ux;
    vy[a] = cvy - (mElectron / M) * uy;

    kind[e] = KIND.NEGATIVE;
    charge[e] = -1;
    radius[e] = 0;
    setMass(e, mElectron);
    x[e] = plan.ex;
    y[e] = plan.ey;
    vx[e] = cvx + (mProton / M) * ux;
    vy[e] = cvy + (mProton / M) * uy;
    ax[e] = ay[e] = 0;
    events.ionization++;
    return e;
  }

  // Coarse grid for recombination: cell = largest separation of a pair
  // bound below the top level, ke / |E_nmax|.
  const releaseDistance = atomic ? electric / -levelEnergy(nmax || 1) : 0;
  const captureCell = atomic ? Math.max(4, releaseDistance * 1.05) : 1;
  const capCols = Math.max(1, Math.ceil(width / captureCell));
  const capRows = Math.max(1, Math.ceil(height / captureCell));
  const capStart = new Int32Array(capCols * capRows + 1);
  const capFill = new Int32Array(capCols * capRows);
  const capItems = new Int32Array(n);
  const capOf = new Int32Array(n);

  function buildCaptureGrid() {
    capStart.fill(0);
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) {
        capOf[i] = -1;
        continue;
      }
      const cx = Math.min(capCols - 1, Math.max(0, (x[i] / captureCell) | 0));
      const cy = Math.min(capRows - 1, Math.max(0, (y[i] / captureCell) | 0));
      capOf[i] = cy * capCols + cx;
      capStart[capOf[i] + 1]++;
    }
    for (let c = 0; c < capCols * capRows; c++) capStart[c + 1] += capStart[c];
    capFill.set(capStart.subarray(0, capCols * capRows));
    for (let i = 0; i < n; i++) if (capOf[i] >= 0) capItems[capFill[capOf[i]]++] = i;
  }

  function nearestOther(i, skip) {
    const c = capOf[i];
    const cx = c % capCols;
    const cy = (c / capCols) | 0;
    let best = -1;
    let bestD = Infinity;
    for (let oy = -1; oy <= 1; oy++) {
      const yy = cy + oy;
      if (yy < 0 || yy >= capRows) continue;
      for (let ox = -1; ox <= 1; ox++) {
        const xx = cx + ox;
        if (xx < 0 || xx >= capCols) continue;
        const nc = yy * capCols + xx;
        for (let k = capStart[nc]; k < capStart[nc + 1]; k++) {
          const j = capItems[k];
          if (j === i || j === skip || kind[j] === KIND.HIDDEN) continue;
          const d = (x[j] - x[i]) ** 2 + (y[j] - y[i]) ** 2;
          if (d < bestD) {
            bestD = d;
            best = j;
          }
        }
      }
    }
    if (best >= 0) return best;
    for (let tries = 0; tries < 20; tries++) {
      const j = Math.floor(random() * n);
      if (j !== i && j !== skip && kind[j] !== KIND.HIDDEN) return j;
    }
    return -1;
  }

  function recombine() {
    buildCaptureGrid();
    const threshold = levelEnergy(nmax);
    for (let e = 0; e < n; e++) {
      if (kind[e] !== KIND.NEGATIVE) continue;
      const c = capOf[e];
      const cx = c % capCols;
      const cy = (c / capCols) | 0;
      let best = -1;
      let bestE = threshold;
      for (let oy = -1; oy <= 1; oy++) {
        const yy = cy + oy;
        if (yy < 0 || yy >= capRows) continue;
        for (let ox = -1; ox <= 1; ox++) {
          const xx = cx + ox;
          if (xx < 0 || xx >= capCols) continue;
          const nc = yy * capCols + xx;
          for (let k = capStart[nc]; k < capStart[nc + 1]; k++) {
            const p = capItems[k];
            if (kind[p] !== KIND.POSITIVE) continue;
            const dx = x[p] - x[e];
            const dy = y[p] - y[e];
            const E =
              relativeEnergy(e, p) +
              (electric * charge[e] * charge[p]) / Math.sqrt(dx * dx + dy * dy + eps2);
            if (E <= bestE) {
              bestE = E;
              best = p;
            }
          }
        }
      }
      if (best >= 0) capture(e, best, bestE);
    }
  }

  function capture(e, p, pairEnergy) {
    // Highest level at or below the pair's energy (a softening ε ≥ 2·a0
    // keeps every pair energy ≥ −ke/ε ≥ E_1, so there is always one).
    let m = nmax;
    while (m > 1 && levelEnergy(m) > pairEnergy) m--;
    const external = potentialAt(x[p], y[p], e, p) - potentialAt(x[e], y[e], e, p);
    const released = pairEnergy + external - levelEnergy(m);
    const third = nearestOther(p, e);
    if (third < 0) return;

    const M = mass[p] + mass[e];
    const cvx = (mass[p] * vx[p] + mass[e] * vx[e]) / M;
    const cvy = (mass[p] * vy[p] + mass[e] * vy[e]) / M;
    // Check the third body can absorb (or supply) the energy difference.
    const mu3 = (M * mass[third]) / (M + mass[third]);
    const K3 = 0.5 * mu3 * ((vx[third] - cvx) ** 2 + (vy[third] - cvy) ** 2);
    if (K3 + released < 0) return;

    x[p] = (mass[p] * x[p] + mass[e] * x[e]) / M;
    y[p] = (mass[p] * y[p] + mass[e] * y[e]) / M;
    vx[p] = cvx;
    vy[p] = cvy;
    kind[p] = KIND.ATOM;
    charge[p] = 0;
    setMass(p, M);
    level[p] = m;
    radius[p] = levelRadius(m);
    internalEnergy += levelEnergy(m);
    ax[p] = ay[p] = 0;

    kind[e] = KIND.HIDDEN;
    charge[e] = 0;
    vx[e] = vy[e] = ax[e] = ay[e] = 0;
    freeSlots.push(e);

    setRelativeEnergy(p, third, K3 + released);
    events.recombination++;
  }

  function spontaneousEmission(dt) {
    for (let a = 0; a < n; a++) {
      if (kind[a] !== KIND.ATOM || level[a] < 2) continue;
      const nl = level[a];
      if (random() >= 1 - Math.exp(-decayTotal[nl] * dt)) continue;
      let pick = random() * decayTotal[nl];
      let m = 1;
      while (m < nl - 1 && pick >= rates[nl][m]) pick -= rates[nl][m++];
      const photon = levelEnergy(nl) - levelEnergy(m);
      radiated += photon;
      recordPhoton(photon, photon);
      setLevel(a, m);
      events.emission++;
    }
  }

  // ---------------------------------------------------------------- contacts

  function bounceOffWalls() {
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      const r = radius[i];
      const hiX = width - r;
      const hiY = height - r;
      if (x[i] < r) {
        x[i] = Math.min(hiX, 2 * r - x[i]);
        vx[i] = Math.abs(vx[i]);
      } else if (x[i] > hiX) {
        x[i] = Math.max(r, 2 * hiX - x[i]);
        vx[i] = -Math.abs(vx[i]);
      }
      if (y[i] < r) {
        y[i] = Math.min(hiY, 2 * r - y[i]);
        vy[i] = Math.abs(vy[i]);
      } else if (y[i] > hiY) {
        y[i] = Math.max(r, 2 * hiY - y[i]);
        vy[i] = -Math.abs(vy[i]);
      }
    }
  }

  function buildGrid(h) {
    cellStart.fill(0);
    gridCount = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) {
        cellOf[i] = -1;
        continue;
      }
      reach[i] = radius[i] + Math.hypot(vx[i], vy[i], vz[i]) * h;
      const cx = Math.min(cols - 1, Math.max(0, (x[i] / cellSize) | 0));
      const cy = Math.min(rows - 1, Math.max(0, (y[i] / cellSize) | 0));
      cellOf[i] = cy * cols + cx;
      cellStart[cellOf[i] + 1]++;
      gridCount++;
    }
    for (let c = 0; c < cols * rows; c++) cellStart[c + 1] += cellStart[c];
    cellFill.set(cellStart.subarray(0, cols * rows));
    for (let i = 0; i < n; i++) if (cellOf[i] >= 0) cellItems[cellFill[cellOf[i]]++] = i;
  }

  function move(i, dt) {
    x[i] += vx[i] * dt;
    y[i] += vy[i] * dt;
    z[i] += vz[i] * dt;
  }

  // Exact contact: find when the pair touched during the last h (straight
  // lines within the substep), rewind both to that instant, collide, then
  // replay the remaining time with the new velocities.
  function resolvePair(i, j, h) {
    const contact = radius[i] + radius[j];
    if (contact <= 0) return;
    if (atomic && kind[i] !== KIND.ATOM && kind[j] !== KIND.ATOM) return;
    const ux = vx[j] - vx[i];
    const uy = vy[j] - vy[i];
    const uz = vz[j] - vz[i];
    const d0x = x[j] - x[i] - ux * h;
    const d0y = y[j] - y[i] - uy * h;
    const d0z = z[j] - z[i] - uz * h;
    const b = d0x * ux + d0y * uy + d0z * uz;
    if (b >= 0) return; // not approaching
    const c0 = d0x * d0x + d0y * d0y + d0z * d0z - contact * contact;
    let t = 0;
    if (c0 > 0) {
      const a = ux * ux + uy * uy + uz * uz;
      const disc = b * b - a * c0;
      if (disc < 0) return;
      t = (-b - Math.sqrt(disc)) / a;
      if (t > h) return;
    }
    const tau = h - t;
    move(i, -tau);
    move(j, -tau);
    if (stars) {
      mergeStars(i, j, driftClock + h - tau);
      move(i, tau);
      return;
    }

    let freed = -1;
    if (atomic) freed = atomContact(i, j);

    let nx = x[j] - x[i];
    let ny = y[j] - y[i];
    let nz = restitution !== null ? z[j] - z[i] : 0;
    const d = Math.hypot(nx, ny, nz) || 1e-12;
    nx /= d;
    ny /= d;
    nz /= d;
    const vn = (vx[j] - vx[i]) * nx + (vy[j] - vy[i]) * ny + (vz[j] - vz[i]) * nz;
    // (No bounce if the atom just ionized into two point charges.)
    if (vn < 0 && radius[i] + radius[j] > 0) {
      const wi = invMass[i];
      const wj = invMass[j];
      // Elastic (e = 1) for charges; grains keep a fraction e of the
      // approach speed, and the lost energy, ½·μ·vn²·(1 − e²), is heat.
      const e = restitution ?? 1;
      const impulse = (-(1 + e) * vn) / (wi + wj);
      if (e < 1) {
        const loss = (0.5 * vn * vn * (1 - e * e)) / (wi + wj);
        heat += loss;
        internalEnergy += loss;
      }
      vx[i] -= impulse * wi * nx;
      vy[i] -= impulse * wi * ny;
      vz[i] -= impulse * wi * nz;
      vx[j] += impulse * wj * nx;
      vy[j] += impulse * wj * ny;
      vz[j] += impulse * wj * nz;
    }
    move(i, tau);
    move(j, tau);
    if (freed >= 0) move(freed, tau);
  }

  function visitPairs(i, ring, h, smallOnly) {
    const c = cellOf[i];
    const cx = c % cols;
    const cy = (c / cols) | 0;
    for (let oy = -ring; oy <= ring; oy++) {
      const yy = cy + oy;
      if (yy < 0 || yy >= rows) continue;
      for (let ox = -ring; ox <= ring; ox++) {
        const xx = cx + ox;
        if (xx < 0 || xx >= cols) continue;
        const nc = yy * cols + xx;
        for (let k = cellStart[nc]; k < cellStart[nc + 1]; k++) {
          const j = cellItems[k];
          if (j === i || kind[j] === KIND.HIDDEN) continue;
          const jSmall = reach[j] <= cellSize / 2;
          // Each pair once: small–small from the lower index, any pair with
          // a large particle from the large one (lower index if both large).
          if (smallOnly ? !jSmall || j < i : !jSmall && j < i) continue;
          resolvePair(i, j, h);
          if (kind[i] === KIND.HIDDEN) return;
          // A merger can grow particle i beyond the ring searched so far;
          // remaining contacts are picked up in the next substep.
        }
      }
    }
  }

  // Grains (all the same size, packed in 3D): a hashed 3D grid, so a grain
  // only checks the grains in the 27 cells around it, not every grain
  // stacked above and below it. Cells are at least twice a grain's reach
  // within a substep (cellSize), so touching pairs are always neighbours.
  const G_TABLE = 1 << 16;
  const gHead = new Int32Array(G_TABLE);
  const gNext = new Int32Array(n);
  const gStamp = new Int32Array(G_TABLE);
  const gCell = new Int32Array(3 * n);
  let gQuery = 0;
  const gKey = (a, b, c) => (((a * 73856093) ^ (b * 19349663) ^ (c * 83492791)) >>> 0) % G_TABLE;

  function resolveGrainContacts(h) {
    gHead.fill(-1);
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      const a = Math.floor(x[i] / cellSize);
      const b = Math.floor(y[i] / cellSize);
      const c = Math.floor(z[i] / cellSize);
      gCell[3 * i] = a;
      gCell[3 * i + 1] = b;
      gCell[3 * i + 2] = c;
      const k = gKey(a, b, c);
      gNext[i] = gHead[k];
      gHead[k] = i;
    }
    const far2 = 4 * cellSize * cellSize;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      const a = gCell[3 * i];
      const b = gCell[3 * i + 1];
      const c = gCell[3 * i + 2];
      gQuery++;
      for (let da = -1; da <= 1; da++)
        for (let db = -1; db <= 1; db++)
          for (let dc = -1; dc <= 1; dc++) {
            const k = gKey(a + da, b + db, c + dc);
            if (gStamp[k] === gQuery) continue; // bucket already visited
            gStamp[k] = gQuery;
            for (let j = gHead[k]; j >= 0; j = gNext[j]) {
              if (j <= i || kind[j] === KIND.HIDDEN) continue;
              const dx = x[j] - x[i];
              const dy = y[j] - y[i];
              const dz = z[j] - z[i];
              if (dx * dx + dy * dy + dz * dz > far2) continue;
              resolvePair(i, j, h);
            }
          }
    }
  }

  function resolveContacts(h) {
    if (restitution !== null) {
      resolveGrainContacts(h);
      return;
    }
    buildGrid(h);
    let maxReach = 0;
    for (let i = 0; i < n; i++) if (cellOf[i] >= 0) maxReach = Math.max(maxReach, reach[i]);
    for (let i = 0; i < n; i++) {
      if (cellOf[i] < 0 || kind[i] === KIND.HIDDEN) continue;
      if (reach[i] <= cellSize / 2) visitPairs(i, 1, h, true);
      else visitPairs(i, Math.ceil((reach[i] + maxReach) / cellSize), h, false);
    }
  }

  function maxSpeed() {
    let v2 = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      v2 = Math.max(v2, vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    }
    return Math.sqrt(v2);
  }

  // Time since the start of the current force step, at the start of the
  // current drift substep (for synchronizing velocities at contacts).
  let driftClock = 0;
  let forceStepLength = 0;

  function drift(dt) {
    const substeps = Math.min(
      MAX_SUBSTEPS,
      Math.max(1, Math.ceil((maxSpeed() * dt) / travelPerSubstep)),
    );
    const h = dt / substeps;
    forceStepLength = dt;
    for (let s = 0; s < substeps; s++) {
      driftClock = s * h;
      for (let i = 0; i < n; i++) if (kind[i] !== KIND.HIDDEN) move(i, h);
      resolveContacts(h);
      if (walls) bounceOffWalls();
      if (planet) absorbOnPlanet();
    }
    return substeps;
  }

  // ---------------------------------------------------------------- stepping

  // Largest safe force step for the current state: the N-body criterion
  // h = η·sqrt(ε/|a|) plus a travel limit, so a fast particle can't cross a
  // softened core in a single step.
  function stepSize(limit) {
    let h = limit;
    if (!hasForces) return h;
    let maxAccel = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      maxAccel = Math.max(maxAccel, ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i]);
    }
    maxAccel = Math.sqrt(maxAccel);
    if (maxAccel > 0) h = Math.min(h, Math.sqrt((accuracy * softening) / maxAccel));
    const v = maxSpeed();
    if (v > 0) h = Math.min(h, (forceStepTravel * softening) / v);
    if (hydro) h = Math.min(h, hydro.timestep());
    return h;
  }

  // Advance up to dt (frames). The step size is re-evaluated before every
  // force step, so a particle that speeds up during the frame (falling into
  // a dense core) gets smaller steps right away. Stops early, after a whole
  // step, at MAX_FORCE_STEPS or when budgetMs of wall time is used. Returns
  // the simulated time actually advanced.
  function advance(dt = 1, budgetMs = Infinity) {
    const started = performance.now();
    let advanced = 0;
    let steps = 0;
    let substeps = 0;
    while (advanced < dt * (1 - 1e-9) && steps < MAX_FORCE_STEPS) {
      if (steps > 0 && performance.now() - started > budgetMs) break;
      const remaining = dt - advanced;
      // Split what's left of the frame evenly (no tiny leftover step).
      const h = remaining / Math.ceil(remaining / stepSize(remaining) - 1e-9);
      kick(0.5 * h);
      substeps += drift(h);
      if (atomic) {
        recombine();
        if (rates) spontaneousEmission(h);
      }
      hydro?.cool(h, onStarFormed);
      blackHole?.step(h);
      computeForces();
      kick(0.5 * h);
      if (cLight > 0 && !atomic) radiateLarmor(h);
      advanced += h;
      steps++;
    }
    time += advanced;
    return { forceSteps: steps, substeps, advanced };
  }

  function energy() {
    let kinetic = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      kinetic += 0.5 * mass[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    }
    return {
      kinetic,
      potential: potentialEnergy,
      internal: internalEnergy,
      heat,
      ejected,
      haloSwitch,
      // Gas: energy radiated by cooling or locked into new stars, minus the
      // energy supernovae injected.
      radiated: radiated + (hydro ? hydro.radiated - hydro.injected : 0),
      thermal: hydro ? hydro.thermal() : 0,
      total: kinetic + potentialEnergy + internalEnergy + (hydro ? hydro.thermal() : 0),
    };
  }

  // A gas particle swallowed by the black hole: its thermal energy is booked
  // by the gas (as lost), its kinetic and binding energy by the merger (as
  // the black hole's internal energy), at the end of the drift.
  function swallow(bh, j) {
    hydro.swallow(j);
    mergeStars(bh, j, forceStepLength);
  }
  // A black hole seed of mass m forms out of star particle `star` (same
  // place and velocity) in an unused slot. Splitting one particle into two
  // at the same spot adds their mutual (softened) binding, −G·m·(M−m)/ε,
  // which is booked so the energy check stays exact.
  function seedBlackHole(slot, star, m) {
    const M = mass[star];
    const binding = (-gravity * m * (M - m)) / softening;
    potentialEnergy += binding;
    internalEnergy -= binding;
    kind[slot] = KIND.BLACK_HOLE;
    setMass(slot, m);
    setMass(star, M - m);
    x[slot] = x[star];
    y[slot] = y[star];
    z[slot] = z[star];
    vx[slot] = vx[star];
    vy[slot] = vy[star];
    vz[slot] = vz[star];
    ax[slot] = ax[star];
    ay[slot] = ay[star];
    az[slot] = az[star];
    radius[slot] = 0;
    events.seed = (events.seed || 0) + 1;
  }
  // Move mass dm from gas particle j into black hole b (gradual accretion).
  // Momentum is conserved (the black hole takes the parcel's velocity into
  // its own); the kinetic and potential energy that disappear, and the
  // parcel's heat, are booked so the energy check stays exact.
  function transferMass(j, b, dm) {
    if (dm >= mass[j]) {
      swallow(b, j);
      return;
    }
    const M = mass[b];
    const mj = mass[j];
    // Potentials from everything except j and b (particles and halo).
    let phiB = gravityPotentialAt(x[b], y[b], z[b], b, j);
    let phiJ = gravityPotentialAt(x[j], y[j], z[j], b, j);
    if (halo?.enabled) {
      phiB += nfwPotential(
        Math.hypot(x[b] - halo.cx, y[b] - halo.cy, z[b] - halo.cz),
        halo,
        gravity,
      );
      phiJ += nfwPotential(
        Math.hypot(x[j] - halo.cx, y[j] - halo.cy, z[j] - halo.cz),
        halo,
        gravity,
      );
    }
    const d = Math.sqrt((x[b] - x[j]) ** 2 + (y[b] - y[j]) ** 2 + (z[b] - z[j]) ** 2 + eps2);
    const dPE = dm * (phiB - phiJ) - (gravity / d) * ((mj - dm) * (M + dm) - mj * M);
    const vxN = (M * vx[b] + dm * vx[j]) / (M + dm);
    const vyN = (M * vy[b] + dm * vy[j]) / (M + dm);
    const vzN = (M * vz[b] + dm * vz[j]) / (M + dm);
    const dKE =
      0.5 * (M + dm) * (vxN * vxN + vyN * vyN + vzN * vzN) -
      0.5 * M * (vx[b] * vx[b] + vy[b] * vy[b] + vz[b] * vz[b]) -
      0.5 * dm * (vx[j] * vx[j] + vy[j] * vy[j] + vz[j] * vz[j]);
    potentialEnergy += dPE;
    internalEnergy -= dPE + dKE;
    hydro.drain(j, dm);
    vx[b] = vxN;
    vy[b] = vyN;
    vz[b] = vzN;
    setMass(b, M + dm);
    setMass(j, mj - dm);
  }
  const blackHole = agn
    ? createAGN({
        n,
        x,
        y,
        z,
        vx,
        vy,
        vz,
        mass,
        kind,
        hydro,
        gravity,
        transferMass,
        seedBlackHole,
      })
    : null;

  computeForces();

  return {
    advance,
    energy,
    n,
    x,
    y,
    vx,
    vy,
    // 3D only (null when flat):
    z: is3d ? z : null,
    vz: is3d ? vz : null,
    mass,
    charge,
    radius,
    kind,
    level,
    spectrum,
    events,
    softening,
    electric,
    gravity,
    loseMass,
    setHaloEnabled,
    hydro,
    blackHole,
    birth,
    get haloEnabled() {
      return !!halo?.enabled;
    },
    usesGpu: !!solver,
    dispose: () => solver?.dispose(),
    nudge,
    get absorbedMass() {
      return absorbedMass;
    },
    get time() {
      return time;
    },
  };
}
