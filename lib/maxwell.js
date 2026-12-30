// Maxwell's equations on a grid, for the Classical particles tab: the light
// the charges emit spreads through the box, reflects off its walls, and
// pushes on the other charges (and back on its source, which is the
// radiation reaction).
//
// Units are the atom tabs' (px, frame, e, Ry), with ke = 1/(4π·ε0) = 1:
//   ∂B/∂t = −∇×E
//   ∂E/∂t = c²·∇×B − 4π·ke·J
// solved on a Yee grid (Yee 1966): E on the edges of cubic cells, B on
// their faces, leapfrogged half a step apart. On that grid Gauss's law and
// ∇·B = 0 hold exactly from step to step, and the field energy
//   W = (ε0/2)·Σ (E² + c²·B_before·B_after)·ΔV
// changes only by the work of the currents (exact identity of the scheme).
//
// Charges are laid on the grid as quadratic-spline clouds, their currents
// with the charge-conserving method of Esirkepov (2001), then smoothed by
// two (1,2,1)/4 filter passes. Each charge feels the grid's fields through
// the same smoothing, averaged to the grid nodes, so two charges push each
// other equally and oppositely, and a charge at rest feels nothing from
// its own cloud. To the grid each charge is a smooth cloud about 1.6 cells
// wide (Gaussian of that standard deviation, to 1–2%): its static field is
// Coulomb's law only beyond a few cells. The engine therefore adds, for
// each pair, Coulomb's law minus that cloud law, computed directly
// (an Ewald-style split, as in particle–particle particle–mesh codes):
// near charges feel exact softened Coulomb, distant ones the grid's field,
// which includes retardation, magnetism and light.
// A cloud radiates like a point charge only for wavelengths well above its
// size: about 90% of Larmor's power at 22 cells per wavelength, less for
// shorter waves.
//
// Walls: the grid reaches `pad` cells beyond the particles' box. That layer
// conducts electricity, more and more deeply in (conductivity ∝ depth²), and
// ends in perfect metal. A conductor screens static fields and absorbs light
// by Ohm's law; how strongly is the `absorption` setting (0: the layer is
// transparent and light reflects off the metal behind it, 1: nearly black,
// below 1% of short waves come back). Waves much longer than the layer is
// thick reflect more, as off any thin coating on metal.
// The conductor is at the walls' temperature: its decay is applied exactly
// (E falls as exp(−σ·t/ε0)) together with Johnson–Nyquist noise of the
// size the fluctuation–dissipation theorem fixes, so in equilibrium the
// walls emit as much as they absorb and every mode of the field holds kT.
// That is the classical Rayleigh–Jeans law, and it puts most of the energy
// in the shortest waves the grid can carry: the ultraviolet catastrophe,
// which only quantum physics (Planck) cures. The energy the walls give or
// take is returned (wallHeat) for the engine's ledger.

const FOUR_PI = 4 * Math.PI;
const PASSES = 2;
// The cloud each charge is to the grid: standard deviation, in cells, of the
// Gaussian whose field law matches the grid's static field (fitted: the
// grid's pair force then differs from the Gaussian law by 0.8% of the
// Coulomb force on average, at most 1.4%, at every distance).
export const CLOUD_WIDTH = 1.56;
// Wall layer thickness, in cells.
const PAD = 6;
// Empty cells between the box's walls (which push the particles) and the
// absorbing layer: a charge bouncing off a wall then stays out of the
// conductor, which would otherwise drag on it through its induced currents.
const GAP = 3;
// Binomial kernel of PASSES passes, centred.
const FILTER = (() => {
  let k = [1];
  for (let p = 0; p < PASSES; p++) {
    const next = new Array(k.length + 2).fill(0);
    for (let i = 0; i < k.length; i++) {
      next[i] += k[i] / 4;
      next[i + 1] += k[i] / 2;
      next[i + 2] += k[i] / 4;
    }
    k = next;
  }
  return Float64Array.from(k);
})();
const HALF = PASSES; // filter half-width

// Grid for a box [0, width] × [0, height] × [0, depth] (depth > 0), or a
// flat world (depth = 0) placed in the middle of a slab `slab` px deep.
export function createMaxwell({
  width,
  height,
  depth,
  slab = 0,
  cell,
  c,
  absorption = 1,
  kT = 0,
  gap = GAP,
  random = Math.random,
}) {
  const flat = !(depth > 0);
  const D = flat ? slab : depth;
  const ins = [width, height, D].map((l) => Math.max(4, Math.ceil(l / cell)) + 2 * gap);
  const nx = ins[0] + 2 * PAD,
    ny = ins[1] + 2 * PAD,
    nz = ins[2] + 2 * PAD;
  // Node (0,0,0) position; the box is centred in the interior.
  const ox = -PAD * cell - (ins[0] * cell - width) / 2;
  const oy = -PAD * cell - (ins[1] * cell - height) / 2;
  const oz = (flat ? -D / 2 : 0) - PAD * cell - (ins[2] * cell - D) / 2;
  const sy = nx + 1,
    sz = (nx + 1) * (ny + 1);
  const size = sz * (nz + 1);
  const f32 = () => new Float32Array(size);
  const Ex = f32(),
    Ey = f32(),
    Ez = f32();
  const Bx = f32(),
    By = f32(),
    Bz = f32();
  const Ox = f32(),
    Oy = f32(),
    Oz = f32(); // B half a step earlier
  const Jx = f32(),
    Jy = f32(),
    Jz = f32();
  const Px = f32(),
    Py = f32(),
    Pz = f32(); // E at the start of the step
  const line = new Float32Array(Math.max(nx, ny, nz) + 1);
  const dV = cell * cell * cell;
  const eps0 = 1 / FOUR_PI;
  // Grid step: the Courant limit, rounded so a whole number fits in a frame.
  let dt = 0;
  let perFrame = 0;
  function setTiming() {
    const limit = (0.99 * cell) / (c * Math.sqrt(3));
    perFrame = Math.ceil(1 / limit - 1e-9);
    dt = 1 / perFrame;
  }
  setTiming();

  // ----------------------------------------------------------------- walls
  // Conducting E edges, one list per component: index and depth share
  // (depth/PAD)², then the per-step decay and noise size.
  const cond = [0, 1, 2].map(() => ({ index: null, share: null, decay: null, noise: null }));
  {
    const lists = [0, 1, 2].map(() => ({ idx: [], share: [] }));
    const depthAt = (x, y, z) =>
      Math.min(
        PAD,
        Math.max(PAD - x, x - (nx - PAD), PAD - y, y - (ny - PAD), PAD - z, z - (nz - PAD), 0),
      );
    const add = (a, m, d) => {
      if (d > 0) (lists[a].idx.push(m), lists[a].share.push((d / PAD) ** 2));
    };
    for (let k = 0; k <= nz; k++)
      for (let j = 0; j <= ny; j++)
        for (let i = 0; i <= nx; i++) {
          const m = i + sy * j + sz * k;
          // Ex lives on (i + ½, j, k), and so on; tangential E on the outer
          // metal stays 0, so those edges are left out.
          if (i < nx && j > 0 && j < ny && k > 0 && k < nz) add(0, m, depthAt(i + 0.5, j, k));
          if (j < ny && i > 0 && i < nx && k > 0 && k < nz) add(1, m, depthAt(i, j + 0.5, k));
          if (k < nz && i > 0 && i < nx && j > 0 && j < ny) add(2, m, depthAt(i, j, k + 0.5));
        }
    for (let a = 0; a < 3; a++) {
      cond[a].index = Int32Array.from(lists[a].idx);
      cond[a].share = Float32Array.from(lists[a].share);
      cond[a].decay = new Float32Array(lists[a].idx.length);
      cond[a].noise = new Float32Array(lists[a].idx.length);
    }
  }
  // σ_max = 2·absorption·ε0·c/cell: at absorption 1 a 6-cell layer returns
  // under 1% of a short pulse's energy (measured).
  function setWalls() {
    const sigmaMax = 2 * absorption * eps0 * (c / cell);
    const amp = Math.sqrt(Math.max(kT, 0) / (eps0 * dV));
    for (const list of cond)
      for (let e = 0; e < list.index.length; e++) {
        const decay = Math.exp((-sigmaMax * list.share[e] * dt) / eps0);
        list.decay[e] = decay;
        list.noise[e] = amp * Math.sqrt(Math.max(0, 1 - decay * decay));
      }
  }
  setWalls();

  // Normal random numbers for the walls' noise: a table of true Gaussian
  // samples, picked by a fast integer generator (xorshift). Only the noise's
  // variance matters for the equilibrium, and the table has it exactly.
  const NORMALS = new Float32Array(1 << 16);
  for (let i = 0; i < NORMALS.length; i += 2) {
    const u = 1 - random(),
      v = random();
    const r = Math.sqrt(-2 * Math.log(u));
    NORMALS[i] = r * Math.cos(2 * Math.PI * v);
    NORMALS[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  let seed = (random() * 4294967295) >>> 0 || 1;

  // -------------------------------------------------------------- deposit
  // Box (in node indices) holding this step's currents, for the filter.
  let lo = [0, 0, 0],
    hi = [-1, -1, -1];
  const touch = (i0, j0, k0, i1, j1, k1) => {
    if (hi[0] < lo[0]) {
      lo = [i0, j0, k0];
      hi = [i1, j1, k1];
      return;
    }
    if (i0 < lo[0]) lo[0] = i0;
    if (j0 < lo[1]) lo[1] = j0;
    if (k0 < lo[2]) lo[2] = k0;
    if (i1 > hi[0]) hi[0] = i1;
    if (j1 > hi[1]) hi[1] = j1;
    if (k1 > hi[2]) hi[2] = k1;
  };
  const W = 6;
  const S0 = [new Float64Array(W), new Float64Array(W), new Float64Array(W)];
  const DS = [new Float64Array(W), new Float64Array(W), new Float64Array(W)];
  // Quadratic spline weights of a point at u (cells) on nodes base, base+1, …
  function spline(out, u, base, add) {
    const n0 = Math.round(u);
    const d = u - n0;
    const o = n0 - base;
    const a = 0.5 * (0.5 - d) * (0.5 - d);
    const b = 0.75 - d * d;
    const e = 0.5 * (0.5 + d) * (0.5 + d);
    if (add) {
      out[o - 1] += a;
      out[o] += b;
      out[o + 1] += e;
    } else {
      out[o - 1] = a;
      out[o] = b;
      out[o + 1] = e;
    }
  }
  const T = new Float64Array(W * W);
  // The current of charge q moving straight from (x0,y0,z0) to (x1,y1,z1)
  // during this grid step (several pieces may make up one step; each must be
  // shorter than a cell). Positions in px.
  function deposit(q, x0, y0, z0, x1, y1, z1) {
    const u0 = (x0 - ox) / cell,
      v0 = (y0 - oy) / cell,
      w0 = (z0 - oz) / cell;
    const u1 = (x1 - ox) / cell,
      v1 = (y1 - oy) / cell,
      w1 = (z1 - oz) / cell;
    const bi = Math.floor(Math.min(u0, u1)) - 1;
    const bj = Math.floor(Math.min(v0, v1)) - 1;
    const bk = Math.floor(Math.min(w0, w1)) - 1;
    const p0 = [u0, v0, w0],
      p1 = [u1, v1, w1],
      base = [bi, bj, bk];
    for (let a = 0; a < 3; a++) {
      S0[a].fill(0);
      DS[a].fill(0);
      spline(S0[a], p0[a], base[a], false);
      spline(DS[a], p1[a], base[a], true);
      for (let n = 0; n < W; n++) DS[a][n] -= S0[a][n];
      // DS now holds S1 − S0 (spline() added S1 onto zeros, then S0 removed)
    }
    touch(bi, bj, bk, bi + W - 1, bj + W - 1, bk + W - 1);
    const scale = q / (cell * cell * dt);
    const J = [Jx, Jy, Jz];
    const st = [1, sy, sz];
    for (let a = 0; a < 3; a++) {
      const b = (a + 1) % 3,
        g = (a + 2) % 3;
      const Sb = S0[b],
        Db = DS[b],
        Sg = S0[g],
        Dg = DS[g],
        Da = DS[a];
      for (let nb = 0; nb < W; nb++)
        for (let ng = 0; ng < W; ng++)
          T[nb * W + ng] =
            Sb[nb] * Sg[ng] + 0.5 * Db[nb] * Sg[ng] + 0.5 * Sb[nb] * Dg[ng] + (Db[nb] * Dg[ng]) / 3;
      const Ja = J[a];
      for (let nb = 0; nb < W; nb++)
        for (let ng = 0; ng < W; ng++) {
          const t = T[nb * W + ng];
          if (t === 0) continue;
          const mb = (base[b] + nb) * st[b] + (base[g] + ng) * st[g];
          let run = 0;
          for (let na = 0; na < W - 1; na++) {
            run -= Da[na] * t;
            if (run !== 0) Ja[mb + (base[a] + na) * st[a]] += scale * run;
          }
        }
    }
  }

  // ------------------------------------------------------------- filtering
  // One (1,2,1)/4 pass along one axis of f, inside the node box [l, h].
  function pass(f, axis, l, h) {
    const st = axis === 0 ? 1 : axis === 1 ? sy : sz;
    const lim = axis === 0 ? nx : axis === 1 ? ny : nz;
    const a0 = Math.max(0, l[axis]),
      a1 = Math.min(lim, h[axis]);
    const b = (axis + 1) % 3,
      g = (axis + 2) % 3;
    const sb = b === 0 ? 1 : b === 1 ? sy : sz;
    const sg = g === 0 ? 1 : g === 1 ? sy : sz;
    const limB = b === 0 ? nx : b === 1 ? ny : nz;
    const limG = g === 0 ? nx : g === 1 ? ny : nz;
    for (let ig = Math.max(0, l[g]); ig <= Math.min(limG, h[g]); ig++)
      for (let ib = Math.max(0, l[b]); ib <= Math.min(limB, h[b]); ib++) {
        const m0 = ib * sb + ig * sg;
        for (let ia = a0; ia <= a1; ia++) line[ia] = f[m0 + ia * st];
        for (let ia = a0; ia <= a1; ia++) {
          const left = ia > a0 ? line[ia - 1] : 0;
          const right = ia < a1 ? line[ia + 1] : 0;
          f[m0 + ia * st] = 0.25 * left + 0.5 * line[ia] + 0.25 * right;
        }
      }
  }

  // ------------------------------------------------------------------ step
  let wallHeat = 0; // energy the walls gave the field (negative: absorbed)
  let chargeWork = 0; // energy the charges' currents gave the field
  function step() {
    // Smooth this step's currents (the box grows by one node per pass).
    const hasJ = hi[0] >= lo[0];
    const l = [lo[0] - PASSES, lo[1] - PASSES, lo[2] - PASSES];
    const h = [hi[0] + PASSES, hi[1] + PASSES, hi[2] + PASSES];
    if (hasJ) {
      for (let p = 0; p < PASSES; p++)
        for (let axis = 0; axis < 3; axis++) {
          pass(Jx, axis, l, h);
          pass(Jy, axis, l, h);
          pass(Jz, axis, l, h);
        }
    }
    Px.set(Ex);
    Py.set(Ey);
    Pz.set(Ez);
    const k2 = (c * c * dt) / cell;
    const src = FOUR_PI * dt;
    // All three components in one pass over the interior nodes, then the
    // few edges on the low faces that the pass leaves out (Ex at i = 0 and
    // so on, inside the wall layer). Tangential E on the outer metal stays 0.
    for (let k = 1; k < nz; k++)
      for (let j = 1; j < ny; j++) {
        let m = 1 + sy * j + sz * k;
        for (let i = 1; i < nx; i++, m++) {
          Ex[m] += k2 * (Bz[m] - Bz[m - sy] - By[m] + By[m - sz]) - src * Jx[m];
          Ey[m] += k2 * (Bx[m] - Bx[m - sz] - Bz[m] + Bz[m - 1]) - src * Jy[m];
          Ez[m] += k2 * (By[m] - By[m - 1] - Bx[m] + Bx[m - sy]) - src * Jz[m];
        }
      }
    for (let k = 1; k < nz; k++)
      for (let j = 1; j < ny; j++) {
        const m = sy * j + sz * k;
        Ex[m] += k2 * (Bz[m] - Bz[m - sy] - By[m] + By[m - sz]) - src * Jx[m];
      }
    for (let k = 1; k < nz; k++)
      for (let i = 1; i < nx; i++) {
        const m = i + sz * k;
        Ey[m] += k2 * (Bx[m] - Bx[m - sz] - Bz[m] + Bz[m - 1]) - src * Jy[m];
      }
    for (let j = 1; j < ny; j++)
      for (let i = 1; i < nx; i++) {
        const m = i + sy * j;
        Ez[m] += k2 * (By[m] - By[m - 1] - Bx[m] + Bx[m - sy]) - src * Jz[m];
      }
    // Conduction and thermal noise; their work is heat from the walls.
    {
      const noisy = kT > 0;
      let heat = 0;
      let r = seed;
      for (let a = 0; a < 3; a++) {
        const Ea = a === 0 ? Ex : a === 1 ? Ey : Ez;
        const Pa = a === 0 ? Px : a === 1 ? Py : Pz;
        const { index, decay, noise } = cond[a];
        for (let e = 0; e < index.length; e++) {
          const m = index[e];
          const before = Ea[m];
          let after = decay[e] * before;
          if (noisy) {
            r ^= r << 13;
            r ^= r >>> 17;
            r ^= r << 5;
            after += noise[e] * NORMALS[r & 0xffff];
          }
          Ea[m] = after;
          heat += (after - before) * (Pa[m] + after);
        }
      }
      seed = r;
      wallHeat += 0.5 * eps0 * dV * heat;
    }
    // Work of the charges' currents, with the step-averaged field.
    if (hasJ) {
      let w = 0;
      for (let k = Math.max(0, l[2]); k <= Math.min(nz, h[2]); k++)
        for (let j = Math.max(0, l[1]); j <= Math.min(ny, h[1]); j++) {
          let m = Math.max(0, l[0]) + sy * j + sz * k;
          for (let i = Math.max(0, l[0]); i <= Math.min(nx, h[0]); i++, m++) {
            w += Jx[m] * (Px[m] + Ex[m]) + Jy[m] * (Py[m] + Ey[m]) + Jz[m] * (Pz[m] + Ez[m]);
            Jx[m] = 0;
            Jy[m] = 0;
            Jz[m] = 0;
          }
        }
      chargeWork -= 0.5 * dV * dt * w;
      lo = [0, 0, 0];
      hi = [-1, -1, -1];
    }
    Ox.set(Bx);
    Oy.set(By);
    Oz.set(Bz);
    // B in one pass; the normal B on the outer metal faces never changes.
    const d = dt / cell;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++) {
        let m = sy * j + sz * k;
        for (let i = 0; i < nx; i++, m++) {
          Bx[m] -= d * (Ez[m + sy] - Ez[m] - Ey[m + sz] + Ey[m]);
          By[m] -= d * (Ex[m + sz] - Ex[m] - Ez[m + 1] + Ez[m]);
          Bz[m] -= d * (Ey[m + 1] - Ey[m] - Ex[m + sy] + Ex[m]);
        }
      }
  }

  // Every charge's motion over one grid step, laid on the grid as one
  // straight segment each (Esirkepov's deposit uses only the endpoints, so
  // charge is conserved exactly whatever the path was). Long segments are
  // cut into pieces under a cell. q[i] = 0 skips a particle.
  function depositAll(count, q, x0, y0, z0, x1, y1, z1) {
    for (let i = 0; i < count; i++) {
      if (!q[i]) continue;
      const az = z0 ? z0[i] : 0,
        bz = z1 ? z1[i] : 0;
      const pieces = Math.max(
        1,
        Math.ceil(
          Math.max(Math.abs(x1[i] - x0[i]), Math.abs(y1[i] - y0[i]), Math.abs(bz - az)) / cell,
        ),
      );
      for (let p = 0; p < pieces; p++) {
        const s0 = p / pieces,
          s1 = (p + 1) / pieces;
        deposit(
          q[i],
          x0[i] + (x1[i] - x0[i]) * s0,
          y0[i] + (y1[i] - y0[i]) * s0,
          az + (bz - az) * s0,
          x0[i] + (x1[i] - x0[i]) * s1,
          y0[i] + (y1[i] - y0[i]) * s1,
          az + (bz - az) * s1,
        );
      }
    }
  }
  // The fields every charge feels: out[6i … 6i + 5] = Ex, Ey, Ez, Bx, By, Bz
  // (zeros where q[i] = 0).
  const one = new Float64Array(6);
  function gatherAll(count, q, xs, ys, zs, out) {
    for (let i = 0; i < count; i++) {
      if (!q[i]) {
        out.fill(0, 6 * i, 6 * i + 6);
        continue;
      }
      fieldAt(xs[i], ys[i], zs ? zs[i] : 0, one);
      out.set(one, 6 * i);
    }
  }

  // --------------------------------------------------------------- gather
  // The fields a charge at (x, y, z) feels, smoothed as its cloud is:
  // writes [Ex, Ey, Ez, Bx, By, Bz] (B at the same time as E). One stencil
  // per axis combines the spline, the filter and the averaging to nodes.
  //
  // E is read exactly as the mirror image of how the charge is spread: along
  // its own axis each E component is weighted by the slope of the charge's
  // spline (a linear spline on the edges), across it by the spline itself.
  // The force is then exactly minus the slope of the grid's energy, so it
  // does no unbooked work. The price is a tiny force of a charge on itself
  // that depends on where it sits in a cell: at most 0.12% of the Coulomb
  // force at one cell (a ripple of about 1 meV), and it is conservative too.
  // B does no work, so it keeps the plain node average (no self-force).
  const SPAN = 3 + 2 * HALF; // node kernel length
  const nodeK = [new Float64Array(SPAN), new Float64Array(SPAN), new Float64Array(SPAN)];
  const edgeK = [
    new Float64Array(SPAN + 1),
    new Float64Array(SPAN + 1),
    new Float64Array(SPAN + 1),
  ];
  const slopeK = [
    new Float64Array(SPAN + 1),
    new Float64Array(SPAN + 1),
    new Float64Array(SPAN + 1),
  ];
  const nodeLo = [0, 0, 0];
  const sp = new Float64Array(3);
  function kernels(x, y, z) {
    const p = [(x - ox) / cell, (y - oy) / cell, (z - oz) / cell];
    for (let a = 0; a < 3; a++) {
      const n0 = Math.round(p[a]);
      const base = n0 - 1;
      spline(sp, p[a], base, false);
      // node kernel = spline ∗ filter, on nodes base − HALF … base + 2 + HALF
      const K = nodeK[a];
      K.fill(0);
      for (let s = 0; s < 3; s++)
        for (let f = 0; f < FILTER.length; f++) K[s + f] += sp[s] * FILTER[f];
      nodeLo[a] = base - HALF;
      // edge kernel: an edge e (between nodes e and e+1) feeds nodes e and
      // e+1 by half each; edges from nodeLo − 1 to nodeLo + SPAN − 1.
      const Ek = edgeK[a];
      for (let e = 0; e <= SPAN; e++)
        Ek[e] = 0.5 * ((e > 0 ? K[e - 1] : 0) + (e < SPAN ? K[e] : 0));
      // slope kernel: linear spline on the edges n0 − 1 (centre n0 − ½) and
      // n0 (centre n0 + ½), then filtered; same edge indexing as Ek.
      const t = p[a] - n0 + 0.5;
      const Sk = slopeK[a];
      Sk.fill(0);
      for (let f = 0; f < FILTER.length; f++) {
        Sk[1 + f] += (1 - t) * FILTER[f];
        Sk[2 + f] += t * FILTER[f];
      }
    }
  }
  // Sum of f weighted by kernels ka (axis x), kb (y), kc (z) starting at
  // node offsets la, lb, lc.
  function weighted(f, ka, la, na, kb, lb, nb, kc, lc, nc) {
    let s = 0;
    for (let k = 0; k < nc; k++) {
      const wk = kc[k];
      if (wk === 0) continue;
      for (let j = 0; j < nb; j++) {
        const wj = wk * kb[j];
        if (wj === 0) continue;
        let m = la + sy * (lb + j) + sz * (lc + k);
        let row = 0;
        for (let i = 0; i < na; i++, m++) row += ka[i] * f[m];
        s += wj * row;
      }
    }
    return s;
  }
  function weighted2(f, g, ka, la, na, kb, lb, nb, kc, lc, nc) {
    let s = 0;
    for (let k = 0; k < nc; k++) {
      const wk = kc[k];
      if (wk === 0) continue;
      for (let j = 0; j < nb; j++) {
        const wj = wk * kb[j];
        if (wj === 0) continue;
        let m = la + sy * (lb + j) + sz * (lc + k);
        let row = 0;
        for (let i = 0; i < na; i++, m++) row += ka[i] * (f[m] + g[m]);
        s += 0.5 * wj * row;
      }
    }
    return s;
  }
  function fieldAt(x, y, z, out) {
    kernels(x, y, z);
    const [Kx, Ky, Kz] = nodeK,
      [Gx, Gy, Gz] = edgeK,
      [Sx, Sy, Sz] = slopeK;
    const [lx, ly, lz] = nodeLo;
    // E_a: slope kernel along a (edges from node lo − 1), node kernels across.
    out[0] = weighted(Ex, Sx, lx - 1, SPAN + 1, Ky, ly, SPAN, Kz, lz, SPAN);
    out[1] = weighted(Ey, Kx, lx, SPAN, Sy, ly - 1, SPAN + 1, Kz, lz, SPAN);
    out[2] = weighted(Ez, Kx, lx, SPAN, Ky, ly, SPAN, Sz, lz - 1, SPAN + 1);
    // B_a: node kernel along a, face (edge-like) kernels across.
    out[3] = weighted2(Bx, Ox, Kx, lx, SPAN, Gy, ly - 1, SPAN + 1, Gz, lz - 1, SPAN + 1);
    out[4] = weighted2(By, Oy, Gx, lx - 1, SPAN + 1, Ky, ly, SPAN, Gz, lz - 1, SPAN + 1);
    out[5] = weighted2(Bz, Oz, Gx, lx - 1, SPAN + 1, Gy, ly - 1, SPAN + 1, Kz, lz, SPAN);
    return out;
  }

  // ------------------------------------------------------- starting field
  // The static field of charges at rest (Poisson's equation, conjugate
  // gradients, φ = 0 on the outer metal; no light, no currents). Used when
  // the grid is switched on: what was in the box before is replaced.
  function solveStatic(count, q, xs, ys, zs) {
    const rho = new Float64Array(size);
    const wx = new Float64Array(3),
      wy = new Float64Array(3),
      wz = new Float64Array(3);
    for (let n = 0; n < count; n++) {
      if (!q[n]) continue;
      const u = (xs[n] - ox) / cell,
        v = (ys[n] - oy) / cell,
        w = ((zs ? zs[n] : 0) - oz) / cell;
      const i0 = Math.round(u) - 1,
        j0 = Math.round(v) - 1,
        k0 = Math.round(w) - 1;
      spline(wx, u, i0, false);
      spline(wy, v, j0, false);
      spline(wz, w, k0, false);
      for (let c3 = 0; c3 < 3; c3++)
        for (let b = 0; b < 3; b++)
          for (let a = 0; a < 3; a++)
            rho[i0 + a + sy * (j0 + b) + sz * (k0 + c3)] += (q[n] * wx[a] * wy[b] * wz[c3]) / dV;
    }
    // smooth rho like the currents (the filter on nodes)
    {
      const line64 = new Float64Array(Math.max(nx, ny, nz) + 1);
      for (let p = 0; p < PASSES; p++)
        for (let axis = 0; axis < 3; axis++) {
          const st = axis === 0 ? 1 : axis === 1 ? sy : sz;
          const lim = axis === 0 ? nx : axis === 1 ? ny : nz;
          const b = (axis + 1) % 3,
            g = (axis + 2) % 3;
          const sb = b === 0 ? 1 : b === 1 ? sy : sz;
          const sg = g === 0 ? 1 : g === 1 ? sy : sz;
          const limB = b === 0 ? nx : b === 1 ? ny : nz;
          const limG = g === 0 ? nx : g === 1 ? ny : nz;
          for (let ig = 0; ig <= limG; ig++)
            for (let ib = 0; ib <= limB; ib++) {
              const m0 = ib * sb + ig * sg;
              for (let ia = 0; ia <= lim; ia++) line64[ia] = rho[m0 + ia * st];
              for (let ia = 0; ia <= lim; ia++) {
                const left = ia > 0 ? line64[ia - 1] : 0;
                const right = ia < lim ? line64[ia + 1] : 0;
                rho[m0 + ia * st] = 0.25 * left + 0.5 * line64[ia] + 0.25 * right;
              }
            }
        }
    }
    const phi = new Float64Array(size),
      r = new Float64Array(size),
      pp = new Float64Array(size),
      Ap = new Float64Array(size);
    const c2 = 1 / (cell * cell);
    // φ = 0 on the whole absorbing layer: the walls' conductor has already
    // screened the static field, as it does once its brief charging current
    // has settled (so switching the grid on costs no burst of wall heat).
    const lo = PAD + 1;
    let rr = 0;
    for (let k = lo; k < nz - PAD; k++)
      for (let j = lo; j < ny - PAD; j++) {
        let m = lo + sy * j + sz * k;
        for (let i = lo; i < nx - PAD; i++, m++) {
          r[m] = FOUR_PI * rho[m];
          pp[m] = r[m];
          rr += r[m] * r[m];
        }
      }
    const stop = 1e-24 * rr;
    for (let it = 0; it < 4000 && rr > stop && rr > 0; it++) {
      let pAp = 0;
      for (let k = lo; k < nz - PAD; k++)
        for (let j = lo; j < ny - PAD; j++) {
          let m = lo + sy * j + sz * k;
          for (let i = lo; i < nx - PAD; i++, m++) {
            const v =
              c2 *
              (6 * pp[m] -
                pp[m - 1] -
                pp[m + 1] -
                pp[m - sy] -
                pp[m + sy] -
                pp[m - sz] -
                pp[m + sz]);
            Ap[m] = v;
            pAp += pp[m] * v;
          }
        }
      const alpha = rr / pAp;
      let next = 0;
      for (let m = 0; m < size; m++) {
        phi[m] += alpha * pp[m];
        r[m] -= alpha * Ap[m];
        next += r[m] * r[m];
      }
      const beta = next / rr;
      rr = next;
      for (let m = 0; m < size; m++) pp[m] = r[m] + beta * pp[m];
    }
    Ex.fill(0);
    Ey.fill(0);
    Ez.fill(0);
    Bx.fill(0);
    By.fill(0);
    Bz.fill(0);
    Ox.fill(0);
    Oy.fill(0);
    Oz.fill(0);
    for (let k = 1; k < nz; k++)
      for (let j = 1; j < ny; j++) {
        let m = sy * j + sz * k;
        for (let i = 0; i < nx; i++, m++) Ex[m] = (phi[m] - phi[m + 1]) / cell;
      }
    for (let k = 1; k < nz; k++)
      for (let j = 0; j < ny; j++) {
        let m = 1 + sy * j + sz * k;
        for (let i = 1; i < nx; i++, m++) Ey[m] = (phi[m] - phi[m + sy]) / cell;
      }
    for (let k = 0; k < nz; k++)
      for (let j = 1; j < ny; j++) {
        let m = 1 + sy * j + sz * k;
        for (let i = 1; i < nx; i++, m++) Ez[m] = (phi[m] - phi[m + sz]) / cell;
      }
  }

  // Field energy (time-centred), in Ry.
  function energy() {
    let e2 = 0,
      b2 = 0;
    for (let m = 0; m < size; m++) {
      e2 += Ex[m] * Ex[m] + Ey[m] * Ey[m] + Ez[m] * Ez[m];
      b2 += Bx[m] * Ox[m] + By[m] * Oy[m] + Bz[m] * Oz[m];
    }
    return 0.5 * eps0 * dV * (e2 + c * c * b2);
  }

  // A new speed of light. Light already in the box keeps going (B is scaled
  // by c_old/c_new so waves keep E = c·B and their energy); the grid's step
  // changes with it. Returns the change in field energy (to book).
  function setLightSpeed(next) {
    const before = energy();
    const f = c / next;
    for (const B of [Bx, By, Bz, Ox, Oy, Oz]) for (let m = 0; m < size; m++) B[m] *= f;
    c = next;
    setTiming();
    setWalls();
    return energy() - before;
  }

  // Light for drawing: per cell of the particles' box, the light's energy
  // density, from B alone (a wave carries as much energy in B as in E, and
  // charges at rest make no B, so their static fields don't light up), and
  // its frequency squared from how fast B changes. Arrays of size
  // cells[0]·cells[1]·cells[2], x fastest.
  const cells = ins;
  function light(density, omega2) {
    const inv = 1 / dt;
    let o = 0;
    for (let k = PAD; k < PAD + ins[2]; k++)
      for (let j = PAD; j < PAD + ins[1]; j++)
        for (let i = PAD; i < PAD + ins[0]; i++, o++) {
          const m = i + sy * j + sz * k;
          // B at the cell centre: average the two faces of each component
          const bx = 0.25 * (Bx[m] + Bx[m + 1] + Ox[m] + Ox[m + 1]);
          const by = 0.25 * (By[m] + By[m + sy] + Oy[m] + Oy[m + sy]);
          const bz = 0.25 * (Bz[m] + Bz[m + sz] + Oz[m] + Oz[m + sz]);
          const dx = 0.5 * (Bx[m] + Bx[m + 1] - Ox[m] - Ox[m + 1]) * inv;
          const dy = 0.5 * (By[m] + By[m + sy] - Oy[m] - Oy[m + sy]) * inv;
          const dz = 0.5 * (Bz[m] + Bz[m + sz] - Oz[m] - Oz[m + sz]) * inv;
          const b2 = bx * bx + by * by + bz * bz;
          density[o] = eps0 * c * c * b2;
          omega2[o] = b2 > 0 ? (dx * dx + dy * dy + dz * dz) / b2 : 0;
        }
  }

  // Same interface as maxwellGpu.js: reading in two halves (one here).
  let pendingRead = null;
  return {
    gpu: false,
    depositAll,
    gatherAll,
    gatherBegin(count, q, xs, ys, zs) {
      pendingRead = [count, xs, ys, zs];
    },
    gatherEnd(q, out) {
      const [count, xs, ys, zs] = pendingRead;
      gatherAll(count, q, xs, ys, zs, out);
    },
    fields: () => [Ex, Ey, Ez],
    dispose() {},
    get dt() {
      return dt;
    },
    get perFrame() {
      return perFrame;
    },
    get c() {
      return c;
    },
    get wallHeat() {
      return wallHeat;
    },
    get chargeWork() {
      return chargeWork;
    },
    cell,
    cells,
    origin: [ox + PAD * cell, oy + PAD * cell, oz + PAD * cell],
    nodeOrigin: [ox, oy, oz], // world position of node (0, 0, 0)
    size,
    deposit,
    step,
    fieldAt,
    solveStatic,
    energy,
    setLightSpeed,
    setAbsorption(a) {
      absorption = a;
      setWalls();
    },
    setTemperature(t) {
      kT = t;
      setWalls();
    },
    light,
  };
}

// Self energy of one unit charge's cloud on a grid of this cell size (the
// part of the field energy that doesn't depend on where the charges are):
// a Gaussian cloud of standard deviation s has (ke·q²/2)·sqrt(2/π)/s.
export const selfEnergy = (cell) => Math.sqrt(2 / Math.PI) / (2 * CLOUD_WIDTH * cell);

// The cloud part of the pair law, which the direct sum subtracts: for two
// clouds of combined standard deviation s = √2·σ… here s = CLOUD_WIDTH·cell
// is fitted to the grid directly. Force factor g(r)/r³ (multiply by C·d)
// and potential erf(r/(√2 s))/r, with series below r = s/2.
const SQRT2PI = Math.sqrt(2 / Math.PI);
export function erf(x) {
  // Numerical Recipes erfc, fractional error below 1.2e-7.
  const zz = Math.abs(x);
  const t = 1 / (1 + 0.5 * zz);
  const y =
    1 -
    t *
      Math.exp(
        -zz * zz -
          1.26551223 +
          t *
            (1.00002368 +
              t *
                (0.37409196 +
                  t *
                    (0.09678418 +
                      t *
                        (-0.18628806 +
                          t *
                            (0.27886807 +
                              t *
                                (-1.13520398 +
                                  t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
      );
  return x >= 0 ? y : -y;
}
export function cloudForce(r, s) {
  const u = r / s;
  if (u < 0.5) {
    const u2 = u * u;
    return (SQRT2PI / (s * s * s)) * (1 / 3 - u2 / 10 + (u2 * u2) / 56 - (u2 * u2 * u2) / 432);
  }
  return (erf(u / Math.SQRT2) - SQRT2PI * u * Math.exp(-0.5 * u * u)) / (r * r * r);
}
export function cloudPotential(r, s) {
  const u = r / s;
  if (u < 0.5) {
    const u2 = u * u;
    return (SQRT2PI / s) * (1 - u2 / 6 + (u2 * u2) / 40 - (u2 * u2 * u2) / 336);
  }
  return erf(u / Math.SQRT2) / r;
}
