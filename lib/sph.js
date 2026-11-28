// Toy gas physics for the Galaxy tab: smoothed particle hydrodynamics (SPH).
//
// Gas particles carry a thermal energy per unit mass u and feel pressure from
// their neighbours (within 2h, h adapted so each sees ~40 neighbours):
//   ρ_i = Σ m_j W(r_ij, h_i),   P = (γ−1)·ρ·u,   γ = 5/3
//   a_i = −Σ m_j (P_i/ρ_i² + P_j/ρ_j² + Π_ij) ∇W(r_ij, h_i)
//   du_i/dt = ½ Σ m_j (P_i/ρ_i² + P_j/ρ_j² + Π_ij) v_ij·∇W(r_ij, h_i)
// with the cubic-spline kernel and Monaghan artificial viscosity Π (so shocks
// turn motion into heat). Each particle gathers over its own neighbours
// (simple and robust with very different h); momentum and energy are then
// conserved only approximately, which the energy check shows.
//
// Then three recipes, as in real (much bigger) galaxy simulations:
// - Cooling: gas radiates heat away, relaxing towards 10⁴ K on a time that
//   is shorter where the gas is denser. This is what lets gas, unlike stars,
//   sink into a thin disc.
// - Star formation: cold, dense, contracting gas turns into star particles at
//   a few per cent per free-fall time.
// - Supernova feedback: each new star particle heats its neighbouring gas
//   (10⁵¹ erg per ~100 M☉ formed, 10% of it coupled), spread over the
//   3–40 Myr in which its massive stars explode; gas around stars younger
//   than 10 Myr is marked as lit up (an HII region, drawn pink).
// Every energy change is booked: `radiated` (cooled away, or locked into new
// stars) and `injected` (supernovae).

import { KIND } from "./physics";

const GAMMA = 5 / 3;
const NEIGHBOURS = 32;
const H_MIN = 0.3; // px
const H_MAX = 40; // px
const ALPHA = 1;
const BETA = 2;
// u for 10⁴ K gas (μ = 0.6) in (px/frame)²: (14.4 km/s / 97.78 km/s)².
export const U_PER_1E4K = 0.0217;
const U_FLOOR = U_PER_1E4K;
const COOLING_TIME = 3000; // frames (Myr) at the reference density
const COOLING_DENSITY = 1e-7; // 10⁹ M☉ / px³ (a diffuse halo)
// Star formation threshold: density (10⁹ M☉ / px³) and "cold" (< 3×10⁴ K),
// set for the coarse gas this toy resolves (each particle ~10⁷ M☉).
const SF_DENSITY = 5e-6;
const SF_TEMPERATURE_U = 3 * U_PER_1E4K;
const SF_EFFICIENCY = 0.01; // per free-fall time
const FEEDBACK_PER_MASS = 5; // energy units per mass unit formed (10% of SNe)
// Feedback never heats gas above 3×10⁷ K: hotter gas would need far smaller
// time steps than this toy can afford.
const U_MAX_FEEDBACK = 3000 * U_PER_1E4K;

export const temperatureOfU = (u) => (u / U_PER_1E4K) * 1e4;

// Cubic spline (M4) kernel in 3D, support 2h.
function kernel(r, h) {
  const q = r / h;
  const s = 1 / (Math.PI * h * h * h);
  if (q < 1) return s * (1 - 1.5 * q * q + 0.75 * q * q * q);
  if (q < 2) return s * 0.25 * (2 - q) ** 3;
  return 0;
}
// dW/dr (≤ 0).
function kernelDerivative(r, h) {
  const q = r / h;
  const s = 1 / (Math.PI * h * h * h * h);
  if (q < 1) return s * (-3 * q + 2.25 * q * q);
  if (q < 2) return s * -0.75 * (2 - q) ** 2;
  return 0;
}

export function createSPH({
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
  u: u0,
  G,
  birth: birth0 = null,
  clock0 = 0,
  // Cooling time at the reference density (Myr). Thin discs of cool gas
  // (the Tidal tails tab) radiate within a few Myr: shorter there.
  coolingTime = COOLING_TIME,
  // Star formation per free-fall time, and whether the gas must also be
  // contracting (coarse, thin discs rarely show it clearly).
  sfEfficiency = SF_EFFICIENCY,
  requireContraction = true,
}) {
  const u = Float64Array.from(u0 || new Float64Array(n));
  const du = new Float64Array(n);
  const rho = new Float64Array(n);
  const h = new Float64Array(n).fill(5);
  const pressureTerm = new Float64Array(n); // P/ρ²
  const sound = new Float64Array(n);
  // Birth time (Myr) of every star particle, shared with the drawing (ages,
  // colours); new stars get the current clock.
  const birth = birth0 || new Float64Array(n).fill(-Infinity);
  // Young stars' supernovae: energy still to release (3–40 Myr after birth),
  // and the time of each one's visible flash.
  const snLeft = new Float64Array(n);
  const snTotal = new Float64Array(n);
  const flashAt = new Float64Array(n).fill(Infinity);
  // Gas lit up by young stars (an HII region) until this time.
  const litUntil = new Float64Array(n).fill(-Infinity);
  let young = []; // star particles younger than 40 Myr
  const flashes = []; // star particles whose supernova flash is due
  let radiated = 0;
  let injected = 0;
  let formedMass = 0;
  let clock = clock0;

  // Hashed 3D grid with linked lists (cell ≈ 2h of a typical particle).
  const TABLE = 1 << 15;
  const head = new Int32Array(TABLE);
  const next = new Int32Array(n);
  const gas = new Int32Array(n);
  let gasCount = 0;
  let cell = 10;
  const key = (cx, cy, cz) => (((cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)) >>> 0) % TABLE;

  function buildGrid() {
    gasCount = 0;
    for (let i = 0; i < n; i++) if (kind[i] === KIND.GAS) gas[gasCount++] = i;
    if (!gasCount) return;
    const hs = Array.from(gas.subarray(0, gasCount), (i) => h[i]).sort((a, b) => a - b);
    cell = Math.max(1, 2 * hs[Math.floor(hs.length / 2)]);
    head.fill(-1);
    for (let k = 0; k < gasCount; k++) {
      const i = gas[k];
      const b = key(Math.floor(x[i] / cell), Math.floor(y[i] / cell), Math.floor(z[i] / cell));
      next[i] = head[b];
      head[b] = i;
    }
  }

  // Call fn(j, dx, dy, dz, r) once for every gas particle j within `radius`
  // of i. Hash collisions can map two cells to one bucket: each bucket is
  // visited only once, and the distance test drops particles from far cells.
  const stamp = new Int32Array(TABLE);
  let query = 0;
  function neighbours(i, radius, fn) {
    // Very large h only happens in sparse gas, where 2 cells suffice.
    const reach = Math.min(2, Math.ceil(radius / cell));
    const cx = Math.floor(x[i] / cell);
    const cy = Math.floor(y[i] / cell);
    const cz = Math.floor(z[i] / cell);
    const r2max = radius * radius;
    query++;
    for (let ox = -reach; ox <= reach; ox++) {
      for (let oy = -reach; oy <= reach; oy++) {
        for (let oz = -reach; oz <= reach; oz++) {
          const b = key(cx + ox, cy + oy, cz + oz);
          if (stamp[b] === query) continue;
          stamp[b] = query;
          for (let j = head[b]; j >= 0; j = next[j]) {
            const dx = x[i] - x[j];
            const dy = y[i] - y[j];
            const dz = z[i] - z[j];
            const r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < r2max) fn(j, dx, dy, dz, Math.sqrt(r2));
          }
        }
      }
    }
  }

  // Neighbour lists from the density pass, reused by the force pass (one
  // grid search per step instead of two).
  let list = new Int32Array(1 << 16);
  const listStart = new Int32Array(n + 1);

  function densities() {
    let used = 0;
    for (let k = 0; k < gasCount; k++) {
      const i = gas[k];
      const hi = h[i];
      let d = 0;
      listStart[k] = used;
      neighbours(i, 2 * hi, (j, dx, dy, dz, r) => {
        d += mass[j] * kernel(r, hi);
        if (used >= list.length) {
          const bigger = new Int32Array(list.length * 2);
          bigger.set(list);
          list = bigger;
        }
        list[used++] = j;
      });
      rho[i] = Math.max(d, 1e-12);
      const P = (GAMMA - 1) * rho[i] * u[i];
      pressureTerm[i] = P / (rho[i] * rho[i]);
      sound[i] = Math.sqrt(GAMMA * (GAMMA - 1) * u[i]);
    }
    listStart[gasCount] = used;
  }

  // Pressure and viscosity: added to the accelerations; du/dt stored. Then
  // each h is adapted towards ~NEIGHBOURS neighbours for the next step.
  function addForces() {
    buildGrid();
    if (!gasCount) return;
    densities();
    for (let k = 0; k < gasCount; k++) {
      const i = gas[k];
      const hi = h[i];
      let fx = 0;
      let fy = 0;
      let fz = 0;
      let dudt = 0;
      for (let a = listStart[k]; a < listStart[k + 1]; a++) {
        const j = list[a];
        if (j === i) continue;
        const dx = x[i] - x[j];
        const dy = y[i] - y[j];
        const dz = z[i] - z[j];
        const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (r === 0) continue;
        const dvx = vx[i] - vx[j];
        const dvy = vy[i] - vy[j];
        const dvz = vz[i] - vz[j];
        const vr = dvx * dx + dvy * dy + dvz * dz;
        let visc = 0;
        if (vr < 0) {
          const mu = (hi * vr) / (r * r + 0.01 * hi * hi);
          const c = 0.5 * (sound[i] + sound[j]);
          visc = (-ALPHA * c * mu + BETA * mu * mu) / (0.5 * (rho[i] + rho[j]));
        }
        // ∇_i W = dW/dr · (r_i − r_j)/r; f includes the 1/r.
        const f = ((pressureTerm[i] + pressureTerm[j] + visc) * kernelDerivative(r, hi)) / r;
        fx -= mass[j] * f * dx;
        fy -= mass[j] * f * dy;
        fz -= mass[j] * f * dz;
        dudt += 0.5 * mass[j] * f * vr;
      }
      ax[i] += fx;
      ay[i] += fy;
      az[i] += fz;
      du[i] = dudt;
      const count = listStart[k + 1] - listStart[k];
      const target = hi * Math.cbrt(NEIGHBOURS / Math.max(1, count));
      h[i] = Math.min(H_MAX, Math.max(H_MIN, 0.7 * hi + 0.3 * target));
    }
  }

  function kick(dt) {
    for (let k = 0; k < gasCount; k++) {
      const i = gas[k];
      u[i] = Math.max(1e-6, u[i] + du[i] * dt);
    }
  }

  // Largest safe step: the Courant condition for sound and shocks.
  function timestep() {
    let dt = Infinity;
    for (let k = 0; k < gasCount; k++) {
      const i = gas[k];
      const v = Math.hypot(vx[i], vy[i], vz[i]);
      dt = Math.min(dt, (0.3 * h[i]) / (sound[i] + 0.2 * v + 1e-9));
    }
    return dt;
  }

  // Cooling, then star formation and feedback, over dt.
  function cool(dt, onStarFormed) {
    clock += dt;
    youngStars(dt);
    for (let k = 0; k < gasCount; k++) {
      const i = gas[k];
      if (kind[i] !== KIND.GAS || u[i] <= U_FLOOR) continue;
      const tCool = (coolingTime * COOLING_DENSITY) / Math.max(rho[i], 1e-12);
      const uNew = U_FLOOR + (u[i] - U_FLOOR) * Math.exp(-dt / tCool);
      radiated += mass[i] * (u[i] - uNew);
      u[i] = uNew;
    }
    for (let k = 0; k < gasCount; k++) {
      const i = gas[k];
      if (kind[i] !== KIND.GAS || rho[i] < SF_DENSITY || u[i] > SF_TEMPERATURE_U) continue;
      // Contracting? (negative velocity divergence, roughly)
      let div = 0;
      if (requireContraction)
        neighbours(i, 2 * h[i], (j, dx, dy, dz, r) => {
          if (r > 0)
            div -=
              ((mass[j] / rho[j]) *
                ((vx[i] - vx[j]) * dx + (vy[i] - vy[j]) * dy + (vz[i] - vz[j]) * dz) *
                kernelDerivative(r, h[i])) /
              r;
        });
      if (div > 0) continue;
      const tFF = Math.sqrt((3 * Math.PI) / (32 * G * rho[i]));
      if (Math.random() >= 1 - Math.exp((-sfEfficiency * dt) / tFF)) continue;
      // A star particle is born: its thermal energy is locked away.
      radiated += mass[i] * u[i];
      u[i] = 0;
      kind[i] = KIND.NEUTRAL;
      birth[i] = clock;
      formedMass += mass[i];
      // Its supernovae will heat the gas around it over 3–40 Myr.
      snTotal[i] = snLeft[i] = FEEDBACK_PER_MASS * mass[i];
      flashAt[i] = clock + 3 + 37 * Math.random();
      young.push(i);
      onStarFormed?.(i);
    }
  }

  // Young stars: light up the gas around them (first 10 Myr), and release
  // their supernova energy into it from 3 to 40 Myr after birth.
  function youngStars(dt) {
    young = young.filter((i) => kind[i] !== KIND.HIDDEN && clock - birth[i] < 40);
    for (const i of young) {
      const age = clock - birth[i];
      const radius = 2 * Math.max(h[i], 2);
      if (age < 10) {
        neighbours(i, radius, (j) => {
          if (kind[j] === KIND.GAS) litUntil[j] = clock + 1;
        });
      }
      if (flashAt[i] <= clock) {
        flashAt[i] = Infinity;
        flashes.push(i);
      }
      if (age < 3 || snLeft[i] <= 0) continue;
      const e = Math.min(snLeft[i], (snTotal[i] * dt) / 37);
      snLeft[i] -= e;
      let around = 0;
      neighbours(i, radius, (j) => {
        if (kind[j] === KIND.GAS) around += mass[j];
      });
      if (around <= 0) continue; // no gas left nearby: the energy escapes
      neighbours(i, radius, (j) => {
        if (kind[j] !== KIND.GAS) return;
        const add = Math.max(0, Math.min((e * mass[j]) / around / mass[j], U_MAX_FEEDBACK - u[j]));
        u[j] += add;
        injected += add * mass[j];
      });
    }
  }

  function thermal() {
    let e = 0;
    for (let i = 0; i < n; i++) if (kind[i] === KIND.GAS) e += mass[i] * u[i];
    return e;
  }

  return {
    u,
    h,
    rho,
    birth,
    litUntil,
    // Supernova flashes due since the last call (star particle indices).
    takeFlashes() {
      return flashes.splice(0, flashes.length);
    },
    addForces,
    kick,
    timestep,
    cool,
    thermal,
    get radiated() {
      return radiated;
    },
    get injected() {
      return injected;
    },
    get formedMass() {
      return formedMass;
    },
    get clock() {
      return clock;
    },
    // Remove a gas particle (swallowed by a black hole): returns its
    // thermal energy, which the caller books.
    // Mass dm of gas particle i accreted by a black hole: its heat goes too.
    drain(i, dm) {
      radiated += dm * u[i];
    },
    // Gas swallowed by a black hole: its heat is gone with it.
    swallow(i) {
      radiated += mass[i] * u[i];
      u[i] = 0;
    },
    // Feedback from outside (the black hole): add energy de to particle i,
    // up to the feedback temperature cap; only what is added is booked.
    heat(i, de) {
      const add = Math.max(0, Math.min(de / mass[i], U_MAX_FEEDBACK - u[i]));
      u[i] += add;
      injected += add * mass[i];
    },
    sound,
  };
}
