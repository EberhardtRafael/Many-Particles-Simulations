// Runs the whole simulation off the main thread: physics (with GPU forces
// when available), rendering into an OffscreenCanvas, and the ensemble
// measurements for the charts. The page only sends commands and receives
// stats a few times per second, so the UI never stutters.

import { createEngine } from "./engine";
import { createEncounter, createTidalEngine } from "./tidal";
import { MOONLET_MIN, createRings, lagrangePoints, measureRings } from "./rings";
import { gpuForceSolverFactory } from "./gpuForces";
import { createRenderer } from "./renderer";
import { panView, rotateView, rotation, zoomView } from "./view";
import { EVOLUTION_LEVELS, createStellar } from "./stellar";
import { measure, measureGalaxy, measureGravity, particleStyle } from "./diagnostics";
import {
  A0,
  ACCURACY_LEVELS,
  ELECTRIC_TO_GRAVITY,
  KE,
  CROSSING_FRAMES,
  KIND,
  RADIATION_LEVELS,
  WORLD_HEIGHT,
  WORLD_WIDTH,
  toEV,
} from "./physics";
import {
  GALAXY_SOFTENING,
  STAR_SOFTENING,
  createAtomic,
  createClassical,
  createGalaxy,
  createGravity,
  maxLevelFor,
} from "./setup";

const STATS_INTERVAL_MS = 250;
// Physics time per frame. Beyond it the frame advances less simulated time
// (reported as slow motion), so the display stays smooth (~30 FPS or more).
const MAX_PHYSICS_MS = 30;
const ATOMIC_SOFTENING = 6 * A0;

let renderer = null;
let forceSolverFactory = null;
let engine = null;
let stellar = null; // star evolution (gravity tab)
// Small clusters are drawn bigger so a handful of stars is still visible:
// √(1000/N), from 16x for a few stars down to 1x from 1,000 stars up.
let starBoost = 1;
let run = null; // { mode, settings, initial, nmax }
let running = false;
let playback = { fps: 60, speed: 1 };
let style = new Float32Array(0);
let fill = new Float32Array(0);

// Death effects (gravity tab), drawn as extra points after the particles:
// an expanding, fading shell around the star that died, following it.
const MAX_EFFECTS = 128;
const EFFECTS = {
  // Planetary nebula: a slow teal shell.
  nebula: { frames: 160, r0: 1.5, r1: 14, fill: () => 0.12 },
  // Supernova: a fast, bright shell with a flash at the start.
  supernova: { frames: 110, r0: 2, r1: 32, fill: (p) => 0.5 * (1 - p) ** 3 },
  // Galaxy: a young population's supernovae, a brief bright glow.
  flash: { frames: 40, r0: 2, r1: 10, fill: (p) => -1.8 * (1 - p) ** 2 },
};
let effects = []; // { i, kind, age, x, y }
const fxX = new Float64Array(MAX_EFFECTS + 32); // effects, then jets
const fxZ = new Float64Array(MAX_EFFECTS + 32);
const fxY = new Float64Array(MAX_EFFECTS + 32);

function addEffect(i, kind) {
  if (effects.length >= MAX_EFFECTS) effects.shift();
  effects.push({ i, kind, age: 0, x: engine.x[i], y: engine.y[i], z: engine.z ? engine.z[i] : 0 });
}

function effectColor(kind, p) {
  if (kind === "flash") return [1, 0.95 - 0.2 * p, 0.85 - 0.3 * p];
  if (kind === "nebula") {
    const k = (1 - p) ** 1.2;
    return [0.25 * k, 0.85 * k, 0.7 * k];
  }
  const k = (1 - p) ** 1.5;
  return [k, (0.95 - 0.45 * p) * k, (0.75 - 0.45 * p) * k];
}

// Append the effects' styles after the n particles.
function styleEffects(n, scale) {
  const grow = Math.sqrt(scale);
  effects.forEach((e, k) => {
    const fx = EFFECTS[e.kind];
    const p = Math.min(1, e.age / fx.frames);
    if (engine.kind[e.i] !== KIND.HIDDEN) {
      e.x = engine.x[e.i];
      e.y = engine.y[e.i];
      if (engine.z) e.z = engine.z[e.i];
    }
    fxZ[k] = e.z;
    fxX[k] = e.x;
    fxY[k] = e.y;
    const [r, g, b] = effectColor(e.kind, p);
    const j = n + k;
    style[4 * j] = (fx.r0 + (fx.r1 - fx.r0) * Math.sqrt(p)) * grow;
    style[4 * j + 1] = r;
    style[4 * j + 2] = g;
    style[4 * j + 3] = b;
    fill[j] = fx.fill(p);
  });
}

let frames = 0;
let initialEnergy = 0;
let energyScale = 0;
let lastFrameAt = 0;
let lastStatsAt = 0;
let fpsWindowStart = 0;
let fpsWindowFrames = 0;
let actualFps = 0;
let physicsMs = 0;
let requestedTime = 0;
let advancedTime = 0;
let simTime = 0; // frames of simulated time since the start
let history = []; // gravity tab: structure over time
const MAX_HISTORY = 400;

const nextFrame =
  typeof self.requestAnimationFrame === "function"
    ? (cb) => self.requestAnimationFrame(cb)
    : (cb) => setTimeout(() => cb(performance.now()), 1000 / 60);

function draw() {
  if (!engine) {
    renderer.draw(0, null, null, null, null, null);
    return;
  }
  const scale = (playback.starScale || 1) * starBoost;
  if (run.mode === "rings") {
    const extras = styleRings();
    renderer.draw(engine.n, engine.x, engine.y, engine.z, style, fill, {
      count: extras,
      x: fxX,
      y: fxY,
      z: fxZ,
    });
    return;
  }
  particleStyle(engine, run.mode, style, fill, stellar, scale, {
    velocityMap: !!playback.velocityMap,
    originColors: !!playback.originColors,
    R: rotation(renderer.view),
  });
  if (effects.length) styleEffects(engine.n, scale);
  const jets = run.mode === "galaxy" ? styleJets(engine.n + effects.length, effects.length) : 0;
  renderer.draw(engine.n, engine.x, engine.y, engine.z, style, fill, {
    count: effects.length + jets,
    x: fxX,
    y: fxY,
    z: fxZ,
  });
}

function stepFrame() {
  const t0 = performance.now();
  const { advanced } = engine.advance(playback.speed, MAX_PHYSICS_MS);
  physicsMs = performance.now() - t0;
  requestedTime += playback.speed;
  advancedTime += advanced;
  simTime += advanced;
  if (run.mode === "rings") tidalDecay(advanced);
  if (run.mode === "galaxy" || run.mode === "tidal") {
    // Galaxy: draw the supernova flashes that came due during this frame.
    for (const i of engine.hydro?.takeFlashes() || []) addEffect(i, "flash");
  }
  if (stellar) {
    stellar.setDrawScale((playback.starScale || 1) * starBoost);
    stellar.update(advanced * run.frameMyr);
  }
  for (const e of effects) e.age++;
  effects = effects.filter((e) => e.age < EFFECTS[e.kind].frames);
  frames++;
  draw();
}

function conservedEnergy() {
  const e = engine.energy();
  return { ...e, conserved: e.total + e.radiated + e.ejected + e.haloSwitch };
}

function postStats() {
  if (!engine) {
    self.postMessage({ type: "stats", frames: 0, fps: 0, physicsMs: 0, energyError: null });
    return;
  }
  const e = conservedEnergy();
  // Relative to the system's kinetic energy scale (the largest kinetic
  // energy seen so far, or the initial mechanical energy if larger).
  energyScale = Math.max(energyScale, e.kinetic);
  const energyError =
    energyScale > 0 ? (Math.abs(e.conserved - initialEnergy) / energyScale) * 100 : null;
  const charts =
    run.mode === "rings"
      ? ringsCharts()
      : run.mode === "tidal"
        ? tidalCharts()
        : run.mode === "gravity"
          ? gravityCharts()
          : run.mode === "galaxy"
            ? galaxyCharts()
            : measure(engine, run.mode, run.nmax);
  const { transfer, ...chartData } = charts;
  self.postMessage(
    {
      type: "stats",
      frames,
      fps: running ? actualFps : 0,
      physicsMs,
      energyError,
      simSpeed: requestedTime > 0 ? advancedTime / requestedTime : 1,
      radiatedEV: toEV(e.radiated),
      simTime,
      frameMyr: run.frameMyr || 0,
      frameSeconds: run.frameSeconds || 0,
      rochePeriod: run.rochePeriod || 0,
      period: run.period || 0,
      darkMatter: engine.haloEnabled,
      heatFraction: run.mode === "gravity" ? e.heat / Math.abs(initialEnergy || 1) : 0,
      events: { ...engine.events },
      charts: chartData,
    },
    transfer,
  );
  requestedTime = advancedTime = 0;
}

// Galaxy: rotation curve and masses, plus the star formation rate over time
// (from the mass turned into stars between two samples).
let lastFormed = 0;
let lastFormedTime = 0;
function galaxyCharts() {
  const g = measureGalaxy(engine, run, renderer.view);
  if (engine.hydro) {
    const t = simTime;
    const formed = engine.hydro.formedMass;
    if (t > lastFormedTime) {
      // 10⁹ M☉ per Myr = 1000 M☉ per year.
      const sfr = ((formed - lastFormed) / (t - lastFormedTime)) * 1000;
      const bh = engine.blackHole;
      history.push({
        t: t / 1000,
        sfr,
        gas: g.budget.gas / 1e9,
        stars: g.budget.stars / 1e9,
        // Black hole: luminosity (L☉) and mass (M☉).
        L: bh ? bh.luminosity : 0,
        M: bh ? bh.mass : 0,
      });
      if (history.length > MAX_HISTORY) {
        history = history.filter((_, k) => k % 2 === 0 || k === history.length - 1);
      }
      lastFormed = formed;
      lastFormedTime = t;
    }
  }
  const bh = engine.blackHole;
  return {
    ...g,
    history,
    // Only once a black hole exists (with gas, one may form later).
    blackHole:
      bh && bh.mass > 0
        ? {
            mass: bh.mass,
            rate: bh.rate,
            eddington: bh.eddingtonRatio,
            luminosity: bh.luminosity,
            swallowed: bh.swallowedMass,
          }
        : null,
  };
}

// Jets: while the black hole accretes above 1% of Eddington, two thin
// bluish jets along the disc's axis, longer when brighter (drawing only).
const JET_POINTS = 24;
function styleJets(n, offset) {
  const bh = engine.blackHole;
  if (!bh || bh.eddingtonRatio < 0.01) return 0;
  const i = bh.index;
  const length = 30 + 60 * Math.min(1, Math.log10(bh.eddingtonRatio * 100) / 2);
  for (let k = 0; k < JET_POINTS; k++) {
    const side = k < JET_POINTS / 2 ? 1 : -1;
    const f = ((k % (JET_POINTS / 2)) + 1) / (JET_POINTS / 2);
    fxX[offset + k] = engine.x[i];
    fxY[offset + k] = engine.y[i];
    fxZ[offset + k] = engine.z[i] + side * f * length;
    const j = n + k;
    const fade = 1 - 0.8 * f;
    style[4 * j] = 1.2;
    style[4 * j + 1] = 0.6 * fade;
    style[4 * j + 2] = 0.8 * fade;
    style[4 * j + 3] = 1 * fade;
    fill[j] = 0.8;
  }
  return JET_POINTS;
}

// Tidal tails: distance between the galaxies and the share of stars in
// tails and bridges, over time (Gyr).
function tidalCharts() {
  const m = engine.measure();
  const t = simTime / 1000;
  if (!history.length || t > history[history.length - 1].t + 0.004) {
    // Star formation rate since the last sample: 10⁹ M☉ per Myr = 1000 M☉/yr.
    const sfr =
      simTime > lastFormedTime ? ((m.formed - lastFormed) / (simTime - lastFormedTime)) * 1000 : 0;
    lastFormed = m.formed;
    lastFormedTime = simTime;
    history.push({
      t,
      separation: m.separation,
      tails: 100 * m.tails,
      captured: 100 * m.captured,
      sfr,
    });
    if (history.length > MAX_HISTORY)
      history = history.filter((_, k) => k % 2 === 0 || k === history.length - 1);
  }
  return { ...m, gas: !!engine.hydro, history };
}

// ---- Rings tab: grains coloured by what they belong to (the biggest body,
// other moonlets, or loose in the ring), hidden when behind the planet;
// then the planet itself, the Roche limit and the biggest body's Lagrange
// points as extra points.
let ringState = null; // latest measureRings result
const ROCHE_DOTS = 96;
const MOONLET_RGB = [1, 0.8, 0.45];
const LAGRANGE_RGB = [
  [1, 0.35, 0.3],
  [1, 0.35, 0.3],
  [1, 0.35, 0.3],
  [0.4, 1, 0.5],
  [0.4, 1, 0.5],
];
function styleRings() {
  const { n, x, y, z, kind } = engine;
  const R = rotation(renderer.view);
  const { cx, cy, cz, radius: Rp, rgb: planetRgb } = run.planet;
  const base = run.moon.rgb;
  const ids = ringState?.clumpId;
  const sizes = ringState?.clumpSizes;
  const drawn = Math.max(run.grainRadius, 0.6) * (playback.starScale || 1);
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) {
      style[4 * i] = 0;
      continue;
    }
    // Behind the planet (seen from the camera)? Then it is hidden.
    const dx = x[i] - cx;
    const dy = y[i] - cy;
    const dz = z[i] - cz;
    const depth = R[6] * dx + R[7] * dy + R[8] * dz;
    if (depth < 0 && dx * dx + dy * dy + dz * dz - depth * depth < Rp * Rp) {
      style[4 * i] = 0;
      continue;
    }
    let rgb = base;
    let k = 0.75; // loose ring grains, a little dimmer
    if (ids && ids[i] >= 0 && sizes.get(ids[i]) >= MOONLET_MIN) {
      // In a body: the biggest keeps the moon's colour, others are gold.
      k = 1;
      if (ids[i] !== ringState.biggest) rgb = MOONLET_RGB;
    }
    style[4 * i] = drawn;
    style[4 * i + 1] = rgb[0] * k;
    style[4 * i + 2] = rgb[1] * k;
    style[4 * i + 3] = rgb[2] * k;
    fill[i] = 1;
  }
  // Extras: the planet, the Roche limit circle, Lagrange points.
  let k = 0;
  const put = (px, py, pz, size, rgb, f) => {
    fxX[k] = px;
    fxY[k] = py;
    fxZ[k] = pz;
    const j = n + k;
    style[4 * j] = size;
    style[4 * j + 1] = rgb[0];
    style[4 * j + 2] = rgb[1];
    style[4 * j + 3] = rgb[2];
    fill[j] = f;
    k++;
  };
  put(cx, cy, cz, Rp, planetRgb, -20);
  // The two Roche limits: fluid (outer, red) and rigid (inner, orange).
  for (const [radius, dots, rgb] of [
    [run.roche, ROCHE_DOTS, [0.9, 0.45, 0.45]],
    [run.rocheRigid, ROCHE_DOTS / 2, [0.85, 0.65, 0.35]],
  ]) {
    for (let d = 0; d < dots; d++) {
      const t = (2 * Math.PI * d) / dots;
      const px = cx + radius * Math.cos(t);
      const py = cy + radius * Math.sin(t);
      // Dashes behind the planet are hidden too.
      const ddx = px - cx;
      const ddy = py - cy;
      const depth = R[6] * ddx + R[7] * ddy;
      const hidden = depth < 0 && ddx * ddx + ddy * ddy - depth * depth < Rp * Rp;
      put(px, py, cz, hidden ? 0 : 0.7, rgb, 1);
    }
  }
  if (ringState?.body && ringState.shares.biggest > 0.02) {
    lagrangePoints(ringState.body, run.planet).forEach(([px, py, pz], l) =>
      put(px, py, pz, 2.2, LAGRANGE_RGB[l], 1),
    );
  }
  return k;
}

// Tidal decay (rings tab): the tide a moon raises on the planet lags behind
// and pulls it back, so it spirals inwards (Phobos at Mars). The drag grows
// with the body's mass and as it gets closer: each body (a clump of at
// least MOONLET_MIN grains) loses this fraction of its sideways speed per
// frame. Loose ring grains are far too small to feel it. (The real torque
// steepens as 1/a⁶, but over millions of years, so a moon spends thousands
// of orbits at each distance; sped up this much, a steep law would plunge
// it into the planet faster than it can break. So here it grows only as
// 1/a² outside the Roche limit and stays constant inside it.)
const DECAY_RATE = { off: 0, slow: 0.5e-4, fast: 2e-4 };
function tidalDecay(frames) {
  const K = DECAY_RATE[run.settings.decay] || 0;
  if (!K || !ringState || frames <= 0) return;
  const { clumpId, clumpSizes } = ringState;
  const { n, x, y, z, vx, vy, vz } = engine;
  const { cx, cy, cz } = run.planet;
  for (let i = 0; i < n; i++) {
    const id = clumpId[i];
    if (id < 0) continue;
    const size = clumpSizes.get(id);
    if (!size || size < MOONLET_MIN) continue;
    const dx = x[i] - cx;
    const dy = y[i] - cy;
    const dz = z[i] - cz;
    const r = Math.hypot(dx, dy, dz) || 1;
    const vr = (vx[i] * dx + vy[i] * dy + vz[i] * dz) / r;
    const tx = vx[i] - (vr * dx) / r;
    const ty = vy[i] - (vr * dy) / r;
    const tz = vz[i] - (vr * dz) / r;
    const k = Math.min(0.01, K * (size / n) * Math.min(1, (run.roche / r) ** 2) * frames);
    engine.nudge(i, -k * tx, -k * ty, -k * tz);
  }
}

// The "Nudge inward" button: the biggest body loses 8% of its sideways
// speed, so its orbit turns eccentric and dips closer to the planet.
function nudgeBiggest() {
  ringState = measureRings(engine, run);
  const { clumpId, biggest } = ringState;
  if (biggest < 0) return;
  const { n, x, y, z, vx, vy, vz } = engine;
  const { cx, cy, cz } = run.planet;
  for (let i = 0; i < n; i++) {
    if (clumpId[i] !== biggest) continue;
    const dx = x[i] - cx;
    const dy = y[i] - cy;
    const dz = z[i] - cz;
    const r = Math.hypot(dx, dy, dz) || 1;
    const vr = (vx[i] * dx + vy[i] * dy + vz[i] * dz) / r;
    engine.nudge(
      i,
      -0.08 * (vx[i] - (vr * dx) / r),
      -0.08 * (vy[i] - (vr * dy) / r),
      -0.08 * (vz[i] - (vr * dz) / r),
    );
  }
}

// Rings tab charts: where the grains are over time (in orbits at the
// Roche limit) and the ring's radial profile.
function ringsCharts() {
  ringState = measureRings(engine, run);
  const t = simTime / run.rochePeriod;
  if (!history.length || t > history[history.length - 1].t + 0.02) {
    const s = ringState.shares;
    history.push({
      t,
      biggest: 100 * s.biggest,
      moonlets: 100 * s.moonlets,
      ring: 100 * s.ring,
      escaped: 100 * s.escaped,
      planet: 100 * s.planet,
    });
    if (history.length > MAX_HISTORY)
      history = history.filter((_, k) => k % 2 === 0 || k === history.length - 1);
  }
  return {
    shares: ringState.shares,
    moonlets: ringState.moonlets,
    profile: ringState.profile,
    profileMax: ringState.profileMax,
    roche: run.roche / run.planet.radius,
    rocheRigid: run.rocheRigid / run.planet.radius,
    lagrange: !!ringState.body && ringState.shares.biggest > 0.02,
    history,
  };
}

function gravityCharts() {
  const g = measureGravity(engine, run.totalMass, stellar, renderer.view);
  const t = simTime / CROSSING_FRAMES;
  if (!history.length || t > history[history.length - 1].t) {
    history.push({ t, r10: g.lagrange[0], r50: g.lagrange[1], r90: g.lagrange[2], q: g.virial });
    // Keep the history bounded by dropping every other old sample.
    if (history.length > MAX_HISTORY)
      history = history.filter((_, k) => k % 2 === 0 || k === history.length - 1);
  }
  return { ...g, history };
}

function loop(now) {
  nextFrame(loop);
  if (!running && previewKey && engine && renderer.view.persp > 0) {
    renderer.view.yaw += 0.004; // slowly turn the 3D preview
    draw();
  }
  if (!running || !engine) return;
  const interval = 1000 / playback.fps;
  const elapsed = now - lastFrameAt;
  // 1 ms tolerance so 60 fps on a 60 Hz screen doesn't skip frames.
  if (elapsed < interval - 1) return;
  lastFrameAt = elapsed > 4 * interval ? now : now - (elapsed % interval);

  stepFrame();

  fpsWindowFrames++;
  if (now - fpsWindowStart >= 1000) {
    actualFps = Math.round((fpsWindowFrames * 1000) / (now - fpsWindowStart));
    fpsWindowStart = now;
    fpsWindowFrames = 0;
  }
  if (now - lastStatsAt >= STATS_INTERVAL_MS) {
    lastStatsAt = now;
    postStats();
  }
}

function engineOptions(run) {
  const { mode, settings, nmax, G } = run;
  const common = {
    width: WORLD_WIDTH,
    height: WORLD_HEIGHT,
    accuracy: (ACCURACY_LEVELS[settings.accuracy] || ACCURACY_LEVELS.balanced).eta2,
    radiation: (RADIATION_LEVELS[settings.radiation] || RADIATION_LEVELS.off).speedUp,
    createForceSolver: forceSolverFactory,
  };
  if (mode === "atomic") {
    // Coulomb between free charges is softened inside ATOMIC_SOFTENING:
    // that is atom-sized territory where the Bohr levels (and the capture
    // rule) take over, and it keeps every classical e–p pair energy above the
    // ground state (−ke/ε > −Ry). Gravity (10^36 times weaker) is left out.
    return {
      ...common,
      electric: KE,
      gravity: 0,
      softening: ATOMIC_SOFTENING,
      atomic: { nmax, me: 1 / settings.massRatio },
    };
  }
  if (mode === "rings") {
    // Grains: gravity between all of them (softened only within a grain's
    // radius) plus the planet's, and inelastic collisions.
    return {
      ...common,
      radiation: 0,
      electric: 0,
      gravity: 1,
      softening: run.grainRadius,
      planet: run.planet,
      restitution: settings.restitution ?? 0.5,
      walls: false,
      // The planet's pull is smooth: force steps can be longer than a
      // grain (collisions are still caught exactly in the drift substeps).
      forceStepTravel: 2,
    };
  }
  if (mode === "galaxy") {
    // No contacts: each particle is a whole population of stars.
    return {
      ...common,
      radiation: 0,
      electric: 0,
      gravity: G,
      softening: GALAXY_SOFTENING,
      walls: false,
      forceStepTravel: 4,
      gas: run.gas,
      agn: run.agn,
      halo: run.halo
        ? { ...run.halo, cx: WORLD_WIDTH / 2, cy: WORLD_HEIGHT / 2, cz: 0, enabled: true }
        : null,
    };
  }
  if (mode === "gravity") {
    // Plummer softening keeps close encounters finite: no singular point
    // masses (and no relativity, so no black holes).
    return {
      ...common,
      radiation: 0,
      electric: 0,
      gravity: G,
      softening: STAR_SOFTENING,
      stars: {
        radiusScale: settings.starSize,
        onMerge: (i, j, mi, mj) => stellar?.merge(i, j, mi, mj),
      },
    };
  }
  // Charges, plus gravity at its real (negligible) strength.
  return {
    ...common,
    electric: KE,
    gravity: KE / ELECTRIC_TO_GRAVITY,
    softening: Math.max(settings.particleRadius, 0.1),
  };
}

const MIN_ZOOM = 0.25;
const MAX_ZOOM = 20;
const CAMERA_DISTANCE = 1500; // world px, for the 3D perspective

function postView() {
  self.postMessage({ type: "view", zoom: renderer.view.zoom });
}

// Centre the view (keeping the zoom and rotation) on the centre of mass for
// stars, or on the middle of the box.
function centerView() {
  const v = renderer.view;
  v.cx = WORLD_WIDTH / 2;
  v.cy = WORLD_HEIGHT / 2;
  v.cz = 0;
  if (engine && (run.mode === "gravity" || run.mode === "tidal")) {
    let m = 0;
    let mx = 0;
    let my = 0;
    let mz = 0;
    for (let i = 0; i < engine.n; i++) {
      if (engine.kind[i] === KIND.HIDDEN) continue;
      m += engine.mass[i];
      mx += engine.mass[i] * engine.x[i];
      my += engine.mass[i] * engine.y[i];
      if (engine.z) mz += engine.mass[i] * engine.z[i];
    }
    if (m > 0) {
      v.cx = mx / m;
      v.cy = my / m;
      v.cz = mz / m;
    }
  }
}

// Back to the starting view: centred, zoom 1, and in 3D a slightly tilted
// perspective camera.
function resetView() {
  const v = renderer.view;
  v.zoom = 1;
  v.trueSizes = run?.mode !== "gravity";
  const is3d = !!engine?.z;
  v.yaw = 0;
  // Galaxies start tilted (~57°) so both the disc and its rotation show;
  // arms and bars are seen best nearly face-on.
  const faceOn = run?.mode === "galaxy" && ["spiral", "barred"].includes(run.settings.type);
  v.pitch = !is3d
    ? 0
    : faceOn
      ? 0.3
      : run?.mode === "galaxy"
        ? 1.0
        : run?.mode === "tidal"
          ? 0.5
          : 0.35;
  if (run?.mode === "rings") {
    v.pitch = 1.1; // tilted, like a view of Saturn from Earth
    // Comets come in from far away: start wide enough to see them.
    v.zoom = run.settings.scenario === "comet" ? 1.1 : 1.7;
  }
  // Encounters spread wide: start zoomed out so the tails fit.
  if (run?.mode === "tidal") v.zoom = 0.7;
  v.persp = is3d ? CAMERA_DISTANCE : 0;
  centerView();
  postView();
}

let previewKey = null; // settings of the run being previewed (not running)
const runKey = (mode, settings) => JSON.stringify([mode, settings]);

function prepareRun(mode, settings) {
  if (mode === "galaxy") {
    const g = createGalaxy(settings);
    run = {
      mode,
      settings,
      initial: g.state,
      G: g.G,
      halo: g.halo,
      gas: g.gas,
      agn: g.agn,
      frameMyr: g.frameMyr,
      totalMass: g.totalMass,
      period: g.period,
      nmax: 0,
    };
  } else if (mode === "rings") {
    const rg = createRings(settings);
    run = {
      mode,
      settings,
      initial: rg.state,
      grainRadius: rg.grainRadius,
      roche: rg.roche,
      rocheRigid: rg.rocheRigid,
      planet: rg.planet,
      moon: rg.moon,
      frameSeconds: rg.frameSeconds,
      rochePeriod: rg.rochePeriod,
      frameMyr: 0,
      nmax: 0,
    };
  } else if (mode === "tidal") {
    run = { mode, settings, encounter: createEncounter(settings), frameMyr: 1, nmax: 0 };
  } else if (mode === "gravity") {
    const { state, G, frameMyr, totalMass } = createGravity(settings);
    run = { mode, settings, initial: state, G, frameMyr, totalMass, nmax: 0 };
  } else {
    const nmax = mode === "atomic" ? maxLevelFor(settings.numberOfNuclei) : 0;
    const initial = mode === "atomic" ? createAtomic(settings) : createClassical(settings);
    run = { mode, settings, initial, nmax };
  }
}

// Build the engine for `run` from its initial state; start it running, or
// just draw it (preview).
function launch(startRunning = true) {
  engine?.dispose();
  stellar = null;
  engine =
    run.mode === "tidal"
      ? createTidalEngine({ ...run.encounter, createForceSolver: forceSolverFactory })
      : createEngine({ state: run.initial, ...engineOptions(run) });
  resetView();
  if (run.mode === "gravity") {
    starBoost = Math.min(16, Math.max(1, Math.sqrt(1000 / engine.n)));
    stellar = createStellar({
      n: engine.n,
      mass: engine.mass,
      kind: engine.kind,
      hiddenKind: KIND.HIDDEN,
      speedUp: (EVOLUTION_LEVELS[run.settings.evolution] || EVOLUTION_LEVELS.x1000).speedUp,
      radiusScale: run.settings.starSize,
      radius: engine.radius,
      loseMass: engine.loseMass,
      onDeath: addEffect,
    });
    stellar.setDrawScale((playback.starScale || 1) * starBoost);
    stellar.update(0);
  }
  style = new Float32Array((engine.n + MAX_EFFECTS + 32) * 4);
  fill = new Float32Array(engine.n + MAX_EFFECTS + 32);
  effects = [];
  frames = 0;
  physicsMs = 0;
  actualFps = 0;
  requestedTime = advancedTime = 0;
  simTime = 0;
  history = [];
  ringState = run.mode === "rings" ? measureRings(engine, run) : null;
  lastFormed = 0;
  lastFormedTime = 0;
  const e = conservedEnergy();
  initialEnergy = e.conserved;
  energyScale = Math.max(e.kinetic, Math.abs(e.kinetic + e.potential));
  const now = performance.now();
  lastFrameAt = lastStatsAt = fpsWindowStart = now;
  fpsWindowFrames = 0;
  running = startRunning;
  draw();
  if (!startRunning) return;
  self.postMessage({ type: "started", gpu: engine.usesGpu, nmax: run.nmax });
  postStats();
}

self.onmessage = ({ data }) => {
  switch (data.type) {
    case "init": {
      const { canvas, dpr } = data;
      const created = createRenderer(canvas, { width: WORLD_WIDTH, height: WORLD_HEIGHT, dpr });
      renderer = created.renderer;
      forceSolverFactory = gpuForceSolverFactory(created.gl);
      draw();
      self.postMessage({
        type: "ready",
        renderer: renderer.kind,
        gpuForces: !!forceSolverFactory,
      });
      nextFrame(loop);
      break;
    }
    case "preview": {
      // Build the initial conditions and show them without running, so the
      // frame isn't empty before Start (3D previews slowly turn).
      if (running) break;
      playback = data.playback || playback;
      prepareRun(data.mode, data.settings);
      launch(false);
      previewKey = runKey(data.mode, data.settings);
      break;
    }
    case "start": {
      const { mode, settings } = data;
      playback = data.playback;
      if (engine && previewKey === runKey(mode, settings)) {
        // Start exactly what the preview shows (from its initial state).
        launch(true);
      } else {
        prepareRun(mode, settings);
        launch(true);
      }
      previewKey = null;
      break;
    }
    case "restart":
      if (run) launch();
      break;
    case "pause":
      running = false;
      postStats();
      break;
    case "resume":
      running = true;
      lastFrameAt = fpsWindowStart = performance.now();
      fpsWindowFrames = 0;
      break;
    case "step":
      if (engine && !running) {
        stepFrame();
        postStats();
      }
      break;
    case "playback":
      playback = data.playback;
      if (!running) draw();
      break;
    case "nudge":
      if (engine && run?.mode === "rings") {
        nudgeBiggest();
        if (!running) draw();
        postStats();
      }
      break;
    case "halo":
      // Switch the dark matter halo on or off during a run.
      engine?.setHaloEnabled(data.enabled);
      if (engine) {
        if (!running) draw();
        postStats();
      }
      break;
    case "pan":
      // In 3D a plain drag rotates the camera; panning needs `rotate: false`.
      if (data.rotate && renderer.view.persp > 0) rotateView(renderer.view, data.dx, data.dy);
      else panView(renderer.view, data.dx, data.dy);
      if (!running) draw();
      break;
    case "zoom":
      zoomView(
        renderer.view,
        data.factor,
        data.center ? renderer.view.w / 2 : data.sx,
        data.center ? renderer.view.h / 2 : data.sy,
        MIN_ZOOM,
        MAX_ZOOM,
      );
      postView();
      if (!running) draw();
      break;
    case "resetZoom":
      resetView();
      if (!running) draw();
      break;
    case "resize":
      renderer.resize(data.pixelWidth, data.pixelHeight, data.viewWidth, data.viewHeight);
      draw();
      break;
    case "center":
      centerView();
      if (!running) draw();
      break;
    case "reset":
      running = false;
      previewKey = null;
      engine?.dispose();
      engine = null;
      stellar = null;
      run = null;
      frames = 0;
      draw();
      postStats();
      break;
  }
};
