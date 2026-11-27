// Toy active galactic nucleus: the central supermassive black hole of the
// Galaxy tab feeds on gas and pushes back on it. Simple recipes, as real
// galaxy simulations use (they can't resolve the black hole's surroundings
// either):
//
// - Accretion: the Bondi rate for gas of density ρ and sound speed c around a
//   black hole of mass M, Ṁ = α·4π·G²·M²·ρ / (c² + v²)^(3/2) (α = 100, the
//   usual boost for unresolved dense gas), capped at the Eddington rate,
//   where the black hole's own radiation would push infalling gas away.
//   The mass is drained gradually from the nearest gas within 1 kpc (mass
//   and momentum conserved, energy booked).
// - Luminosity: L = ε·Ṁ·c², with ε = 10% of the swallowed mass-energy.
// - Feedback: 0.5% of L heats the gas within 1 kpc (up to 3×10⁷ K), which
//   can blow it out and shut down star formation nearby.
// Units: galaxy units (px = 0.1 kpc, mass 10⁹ M☉, frame = 1 Myr).

import { KIND } from "./physics";

// The gas around the black hole is sampled from its nearest few gas
// particles (within 3 kpc); it can swallow those within 1 kpc. Our gas
// particles weigh ~10⁷ M☉ each, so the black hole's real surroundings
// (light-years across) are far below what the simulation resolves.
const SAMPLE = 16;
const SAMPLE_RADIUS = 30; // px (3 kpc)
const CAPTURE_RADIUS = 10; // px (1 kpc)
const FEEDBACK_RADIUS = 10; // px (1 kpc)
const BONDI_BOOST = 100;
const EFFICIENCY = 0.1;
// Real AGN couple ~5% of their light into gas spread over far more mass
// than our few coarse particles; 0.5% (and the temperature cap in sph.js)
// keeps the heated gas within what the toy gas can handle.
const FEEDBACK_FRACTION = 0.005;
export const LIGHT_SPEED = 3068; // c in px per frame (0.1 kpc / Myr)
// Eddington accretion rate per unit black hole mass: 22 M☉/yr per 10⁹ M☉
// = 0.022 mass units per frame per mass unit.
const EDDINGTON_RATE = 0.022;
// Power unit (10⁹ M☉ · (px/frame)² per frame) in watts, and the Sun's.
export const WATTS_PER_POWER_UNIT = 6.0e35;
export const SOLAR_LUMINOSITY_W = 3.828e26;

// Seeding (when the galaxy starts without one): real seeds formed in the
// early universe, far below what we resolve, e.g. from runaway collisions of
// massive stars in dense young star clusters. Like research simulations, we
// use a rule: when more than 2×10⁸ M☉ of young stars (< 20 Myr) crowd within
// 1 kpc of the galaxy's centre (a dense nuclear starburst), a 10⁶ M☉ seed
// forms in the young star particle nearest the centre.
const SEED_MASS = 0.001; // 10⁶ M☉
const SEED_YOUNG_MASS = 0.2; // 2×10⁸ M☉
const SEED_RADIUS = 10; // px (1 kpc)
const SEED_AGE = 20; // Myr

export function createAGN({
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
}) {
  let rate = 0; // Ṁ, mass units per frame
  let luminosity = 0; // power units
  let swallowedMass = 0;

  function blackHole() {
    let best = -1;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.BLACK_HOLE && (best < 0 || mass[i] > mass[best])) best = i;
    }
    return best;
  }

  function trySeed() {
    let M = 0;
    let cx = 0;
    let cy = 0;
    let cz = 0;
    let slot = -1;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) {
        if (mass[i] === 0) slot = i;
        continue;
      }
      M += mass[i];
      cx += mass[i] * x[i];
      cy += mass[i] * y[i];
      cz += mass[i] * z[i];
    }
    if (slot < 0 || M === 0) return;
    cx /= M;
    cy /= M;
    cz /= M;
    let young = 0;
    let nearest = -1;
    let nearestR = Infinity;
    for (let i = 0; i < n; i++) {
      if (kind[i] !== KIND.NEUTRAL || hydro.clock - hydro.birth[i] > SEED_AGE) continue;
      const r = Math.hypot(x[i] - cx, y[i] - cy, z[i] - cz);
      if (r > SEED_RADIUS) continue;
      young += mass[i];
      if (r < nearestR && mass[i] > SEED_MASS) {
        nearestR = r;
        nearest = i;
      }
    }
    if (young >= SEED_YOUNG_MASS && nearest >= 0) seedBlackHole(slot, nearest, SEED_MASS);
  }

  function step(dt) {
    if (!hydro) return;
    let bh = blackHole();
    if (bh < 0) {
      trySeed();
      bh = blackHole();
    }
    if (bh < 0) {
      rate = 0;
      luminosity = 0;
      return;
    }
    const M = mass[bh];
    // Gas around the black hole: mean density, sound speed and speed of its
    // nearest gas particles.
    let near = [];
    for (let i = 0; i < n; i++) {
      if (kind[i] !== KIND.GAS) continue;
      const r = Math.hypot(x[i] - x[bh], y[i] - y[bh], z[i] - z[bh]);
      if (r <= SAMPLE_RADIUS) near.push([r, i]);
    }
    near.sort((a, b) => a[0] - b[0]);
    near = near.slice(0, SAMPLE);
    let rho = 0;
    let c2 = 0;
    let v2 = 0;
    for (const [, i] of near) {
      rho += hydro.rho[i];
      c2 += hydro.sound[i] ** 2;
      v2 += (vx[i] - vx[bh]) ** 2 + (vy[i] - vy[bh]) ** 2 + (vz[i] - vz[bh]) ** 2;
    }
    if (near.length) {
      rho /= near.length;
      c2 /= near.length;
      v2 /= near.length;
      const bondi = (BONDI_BOOST * 4 * Math.PI * gravity ** 2 * M * M * rho) / (c2 + v2) ** 1.5;
      rate = Math.min(bondi, EDDINGTON_RATE * M);
    } else {
      rate = 0;
    }
    luminosity = EFFICIENCY * rate * LIGHT_SPEED ** 2;

    // Drain the accreted mass from the gas within reach, nearest first (a
    // particle drained completely is swallowed).
    let owed = rate * dt;
    for (const [r, i] of near) {
      if (r > CAPTURE_RADIUS || owed <= 0) break;
      const dm = Math.min(owed, mass[i]);
      owed -= dm;
      swallowedMass += dm;
      transferMass(i, bh, dm);
    }

    // Feedback: heat the gas within 1 kpc, shared by mass.
    const energy = FEEDBACK_FRACTION * luminosity * dt;
    if (energy <= 0) return;
    const around = [];
    let aroundMass = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] !== KIND.GAS) continue;
      const r = Math.hypot(x[i] - x[bh], y[i] - y[bh], z[i] - z[bh]);
      if (r > FEEDBACK_RADIUS) continue;
      around.push(i);
      aroundMass += mass[i];
    }
    for (const i of around) hydro.heat(i, (energy * mass[i]) / aroundMass);
  }

  return {
    step,
    get index() {
      return blackHole();
    },
    // Accretion rate in M☉ per year, and as a fraction of Eddington.
    get rate() {
      return rate * 1000;
    },
    get eddingtonRatio() {
      const bh = blackHole();
      return bh < 0 ? 0 : rate / (EDDINGTON_RATE * mass[bh]);
    },
    // Luminosity in solar luminosities.
    get luminosity() {
      return (luminosity * WATTS_PER_POWER_UNIT) / SOLAR_LUMINOSITY_W;
    },
    get mass() {
      const bh = blackHole();
      return bh < 0 ? 0 : mass[bh] * 1e9;
    },
    get swallowedMass() {
      return swallowedMass * 1e9;
    },
  };
}
