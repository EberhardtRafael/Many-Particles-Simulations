// 2D particle engine: charged hard disks in a box.
//
// Integration: velocity Verlet (kick-drift-kick leapfrog). It is symplectic
// and time-reversible, so total energy oscillates around its true value
// instead of drifting, and it needs only one force evaluation per step
// (RK4 needs four and still drifts over long runs).
//
// Forces: Newtonian gravity (always attractive) plus Coulomb (like charges
// repel), both inverse-square, with Plummer softening so close approaches stay
// finite. Computed once per pair using Newton's third law; when there is no
// gravity, only charged particles enter the O(N^2) loop.
//
// Collisions: impulse-based hard-disk collisions (momentum conserving, with an
// adjustable coefficient of restitution), found with a uniform spatial grid,
// so each step is O(N) instead of O(N^2).
//
// Stability: every frame is split into substeps so no particle moves more
// than a fraction of its radius per substep, which prevents tunnelling.

const MAX_SUBSTEPS = 32;
const MAX_TRAVEL_PER_SUBSTEP = 0.5; // in particle radii
const FORCE_STEP_TRAVEL = 1; // in particle radii

export function createEngine({
  particles,
  radius,
  gravity, // G in simulation units
  electric, // Coulomb constant ke in simulation units
  restitution,
  width,
  height,
}) {
  const n = particles.length;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  const vx = new Float64Array(n);
  const vy = new Float64Array(n);
  const ax = new Float64Array(n);
  const ay = new Float64Array(n);
  const invMass = new Float64Array(n);
  const mass = new Float64Array(n);
  const charge = new Float64Array(n);

  particles.forEach((p, i) => {
    x[i] = p.x;
    y[i] = p.y;
    vx[i] = p.vx;
    vy[i] = p.vy;
    mass[i] = p.mass;
    invMass[i] = 1 / p.mass;
    charge[i] = p.charge;
  });

  const all = Int32Array.from({ length: n }, (_, i) => i);
  const charged = Int32Array.from(
    particles.map((p, i) => (p.charge !== 0 ? i : -1)).filter((i) => i >= 0)
  );

  // Draw batches: one path + fill per color instead of one per particle.
  const colorGroups = new Map();
  particles.forEach((p, i) => {
    if (!colorGroups.has(p.color)) colorGroups.set(p.color, []);
    colorGroups.get(p.color).push(i);
  });

  const minDist = 2 * radius;
  const minDist2 = minDist * minDist;
  const softening2 = radius * radius;
  const lo = radius;
  const hiX = width - radius;
  const hiY = height - radius;

  // Spatial grid (cell size = one diameter, so contacts are in adjacent cells).
  const cellSize = minDist;
  const cols = Math.max(1, Math.ceil(width / cellSize));
  const rows = Math.max(1, Math.ceil(height / cellSize));
  const cellStart = new Int32Array(cols * rows + 1);
  const cellItems = new Int32Array(n);
  const cellOf = new Int32Array(n);

  let potentialEnergy = 0;
  const hasForces = gravity !== 0 || (electric !== 0 && charged.length > 1);
  let time = 0;

  // Pairwise force with C = ke qi qj - G mi mj (C > 0 repels, C < 0 attracts):
  //   F_i = C (r_i - r_j) / (r^2 + eps^2)^(3/2),   U = C / sqrt(r^2 + eps^2)
  function computeForces() {
    ax.fill(0);
    ay.fill(0);
    let pe = 0;
    const list = gravity !== 0 ? all : electric !== 0 ? charged : null;
    if (list) {
      for (let a = 0; a < list.length; a++) {
        const i = list[a];
        const qi = electric * charge[i];
        const mi = gravity * mass[i];
        let fxi = 0;
        let fyi = 0;
        for (let b = a + 1; b < list.length; b++) {
          const j = list[b];
          const c = qi * charge[j] - mi * mass[j];
          if (c === 0) continue;
          const dx = x[i] - x[j];
          const dy = y[i] - y[j];
          const r2 = dx * dx + dy * dy + softening2;
          const invR = 1 / Math.sqrt(r2);
          const s = c * invR * invR * invR;
          const fx = s * dx;
          const fy = s * dy;
          fxi += fx;
          fyi += fy;
          ax[j] -= fx;
          ay[j] -= fy;
          pe += c * invR;
        }
        ax[i] += fxi;
        ay[i] += fyi;
      }
      for (let a = 0; a < list.length; a++) {
        const i = list[a];
        ax[i] *= invMass[i];
        ay[i] *= invMass[i];
      }
    }
    potentialEnergy = pe;
  }

  function bounceOffWalls() {
    for (let i = 0; i < n; i++) {
      if (x[i] < lo) {
        x[i] = Math.min(hiX, 2 * lo - x[i]);
        vx[i] = Math.abs(vx[i]);
      } else if (x[i] > hiX) {
        x[i] = Math.max(lo, 2 * hiX - x[i]);
        vx[i] = -Math.abs(vx[i]);
      }
      if (y[i] < lo) {
        y[i] = Math.min(hiY, 2 * lo - y[i]);
        vy[i] = Math.abs(vy[i]);
      } else if (y[i] > hiY) {
        y[i] = Math.max(lo, 2 * hiY - y[i]);
        vy[i] = -Math.abs(vy[i]);
      }
    }
  }

  function buildGrid() {
    cellStart.fill(0);
    for (let i = 0; i < n; i++) {
      const cx = Math.min(cols - 1, Math.max(0, (x[i] / cellSize) | 0));
      const cy = Math.min(rows - 1, Math.max(0, (y[i] / cellSize) | 0));
      const c = cy * cols + cx;
      cellOf[i] = c;
      cellStart[c + 1]++;
    }
    for (let c = 0; c < cols * rows; c++) cellStart[c + 1] += cellStart[c];
    const fill = cellStart.slice(0, cols * rows);
    for (let i = 0; i < n; i++) cellItems[fill[cellOf[i]]++] = i;
  }

  // Exact elastic/inelastic contact: if the pair overlaps and is approaching,
  // rewind both to the instant they touched (linear motion within the
  // substep), apply the impulse there, then replay the rewound time with the
  // new velocities. Unlike pushing overlaps apart, this is time-reversible and
  // conserves energy, which matters when gravity pulls particles together.
  function resolvePair(i, j, maxRewind) {
    const dx = x[j] - x[i];
    const dy = y[j] - y[i];
    const d2 = dx * dx + dy * dy;
    if (d2 >= minDist2) return;
    const ux = vx[j] - vx[i];
    const uy = vy[j] - vy[i];
    const du = dx * ux + dy * uy;
    if (du >= 0) return; // already separating
    const u2 = ux * ux + uy * uy;
    // Solve |d - u t| = minDist for the positive root t (time since contact).
    const disc = du * du - u2 * (d2 - minDist2);
    const tau = Math.min(maxRewind, (du + Math.sqrt(Math.max(0, disc))) / u2);

    // Rewind to contact.
    x[i] -= vx[i] * tau;
    y[i] -= vy[i] * tau;
    x[j] -= vx[j] * tau;
    y[j] -= vy[j] * tau;

    let nx = x[j] - x[i];
    let ny = y[j] - y[i];
    const d = Math.hypot(nx, ny) || 1e-9;
    nx /= d;
    ny /= d;
    const vn = ux * nx + uy * ny;
    if (vn < 0) {
      const wi = invMass[i];
      const wj = invMass[j];
      const impulse = (-(1 + restitution) * vn) / (wi + wj);
      vx[i] -= impulse * wi * nx;
      vy[i] -= impulse * wi * ny;
      vx[j] += impulse * wj * nx;
      vy[j] += impulse * wj * ny;
    }

    // Replay the rewound time with the post-collision velocities.
    x[i] += vx[i] * tau;
    y[i] += vy[i] * tau;
    x[j] += vx[j] * tau;
    y[j] += vy[j] * tau;
  }

  function resolveCollisions(h) {
    buildGrid();
    for (let i = 0; i < n; i++) {
      const c = cellOf[i];
      const cx = c % cols;
      const cy = (c / cols) | 0;
      for (let oy = -1; oy <= 1; oy++) {
        const ny = cy + oy;
        if (ny < 0 || ny >= rows) continue;
        for (let ox = -1; ox <= 1; ox++) {
          const nx = cx + ox;
          if (nx < 0 || nx >= cols) continue;
          const nc = ny * cols + nx;
          for (let k = cellStart[nc]; k < cellStart[nc + 1]; k++) {
            const j = cellItems[k];
            if (j > i) resolvePair(i, j, h);
          }
        }
      }
    }
  }

  function kick(dt) {
    for (let i = 0; i < n; i++) {
      vx[i] += ax[i] * dt;
      vy[i] += ay[i] * dt;
    }
  }

  function maxSpeed() {
    let v2 = 0;
    for (let i = 0; i < n; i++) v2 = Math.max(v2, vx[i] * vx[i] + vy[i] * vy[i]);
    return Math.sqrt(v2);
  }

  // Free flight + contacts over dt, split so nobody moves more than a fraction
  // of a radius per substep (no tunnelling through other particles or walls).
  function drift(dt) {
    const travel = maxSpeed() * dt;
    const substeps = Math.min(
      MAX_SUBSTEPS,
      Math.max(1, Math.ceil(travel / (MAX_TRAVEL_PER_SUBSTEP * radius)))
    );
    const h = dt / substeps;
    for (let s = 0; s < substeps; s++) {
      for (let i = 0; i < n; i++) {
        x[i] += vx[i] * h;
        y[i] += vy[i] * h;
      }
      resolveCollisions(h);
      bounceOffWalls();
    }
    return substeps;
  }

  // Advance one frame (dt simulation time units).
  //
  // Multiple time stepping (impulse r-RESPA): the expensive long-range Coulomb
  // force is applied as velocity-Verlet kicks, recomputed only as often as the
  // accelerations require; the cheap drift + collision handling is substepped
  // by velocity inside each force step.
  function advance(dt = 1) {
    let maxAccel = 0;
    for (let i = 0; i < n; i++) maxAccel = Math.max(maxAccel, Math.hypot(ax[i], ay[i]));
    // Keep the velocity change per force step small relative to a radius.
    // Recompute forces often enough that, per force step, the velocity change
    // and the distance travelled stay small relative to a radius.
    const forceSteps = !hasForces
      ? 1
      : Math.min(
          MAX_SUBSTEPS,
          Math.max(
            1,
            Math.ceil(Math.sqrt((maxAccel * dt * dt) / (0.1 * radius))),
            Math.ceil((maxSpeed() * dt) / (FORCE_STEP_TRAVEL * radius))
          )
        );
    const h = dt / forceSteps;
    let substeps = 0;
    for (let s = 0; s < forceSteps; s++) {
      kick(0.5 * h);
      substeps += drift(h);
      computeForces();
      kick(0.5 * h);
    }
    time += dt;
    return { forceSteps, substeps };
  }

  function energy() {
    let ke = 0;
    for (let i = 0; i < n; i++) {
      ke += 0.5 * mass[i] * (vx[i] * vx[i] + vy[i] * vy[i]);
    }
    return { kinetic: ke, potential: potentialEnergy, total: ke + potentialEnergy };
  }

  function draw(ctx) {
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, width, height);
    for (const [color, indices] of colorGroups) {
      ctx.fillStyle = color;
      ctx.beginPath();
      for (const i of indices) {
        ctx.moveTo(x[i] + radius, y[i]);
        ctx.arc(x[i], y[i], radius, 0, 2 * Math.PI);
      }
      ctx.fill();
    }
  }

  computeForces();

  return {
    advance,
    draw,
    energy,
    get time() {
      return time;
    },
  };
}
