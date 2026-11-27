// Runs the whole simulation off the main thread: physics (with GPU forces
// when available), rendering into an OffscreenCanvas, and the ensemble
// measurements for the charts. The page only sends commands and receives
// stats a few times per second, so the UI never stutters.

import { createEngine } from "./engine";
import { gpuForceSolverFactory } from "./gpuForces";
import { createRenderer } from "./renderer";
import { measure, particleStyle } from "./diagnostics";
import {
  A0,
  ACCURACY_LEVELS,
  ELECTRIC_TO_GRAVITY,
  KE,
  RADIATION_LEVELS,
  WORLD_HEIGHT,
  WORLD_WIDTH,
  toEV,
} from "./physics";
import { createAtomic, createClassical, maxLevelFor } from "./setup";

const STATS_INTERVAL_MS = 250;
// Physics time per frame. Beyond it the frame advances less simulated time
// (reported as slow motion), so the display stays smooth (~30 FPS or more).
const MAX_PHYSICS_MS = 30;
const GRAVITY_UNIT = 1; // gravity-only mode, per proton mass
const ATOMIC_SOFTENING = 6 * A0;

let renderer = null;
let forceSolverFactory = null;
let engine = null;
let run = null; // { mode, settings, initial, nmax }
let running = false;
let playback = { fps: 60, speed: 1 };
let style = new Float32Array(0);
let fill = new Float32Array(0);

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

const nextFrame =
  typeof self.requestAnimationFrame === "function"
    ? (cb) => self.requestAnimationFrame(cb)
    : (cb) => setTimeout(() => cb(performance.now()), 1000 / 60);

function draw() {
  if (!engine) {
    renderer.draw(0);
    return;
  }
  particleStyle(engine, run.mode, style, fill);
  renderer.draw(engine.n, engine.x, engine.y, style, fill);
}

function stepFrame() {
  const t0 = performance.now();
  const { advanced } = engine.advance(playback.speed, MAX_PHYSICS_MS);
  physicsMs = performance.now() - t0;
  requestedTime += playback.speed;
  advancedTime += advanced;
  frames++;
  draw();
}

function conservedEnergy() {
  const e = engine.energy();
  return { ...e, conserved: e.total + e.radiated };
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
  const charts = measure(engine, run.mode, run.nmax);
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
      events: { ...engine.events },
      charts: chartData,
    },
    transfer
  );
  requestedTime = advancedTime = 0;
}

function loop(now) {
  nextFrame(loop);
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

function engineOptions({ mode, settings, nmax }) {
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
  const forces = settings.useCharge
    ? { electric: KE, gravity: KE / ELECTRIC_TO_GRAVITY }
    : { electric: 0, gravity: settings.forceStrength * GRAVITY_UNIT };
  return { ...common, ...forces, softening: Math.max(settings.particleRadius, 0.1) };
}

function launch() {
  engine?.dispose();
  engine = createEngine({ state: run.initial, ...engineOptions(run) });
  style = new Float32Array(engine.n * 4);
  fill = new Float32Array(engine.n);
  frames = 0;
  physicsMs = 0;
  actualFps = 0;
  requestedTime = advancedTime = 0;
  const e = conservedEnergy();
  initialEnergy = e.conserved;
  energyScale = Math.max(e.kinetic, Math.abs(e.kinetic + e.potential));
  const now = performance.now();
  lastFrameAt = lastStatsAt = fpsWindowStart = now;
  fpsWindowFrames = 0;
  running = true;
  draw();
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
    case "start": {
      const { mode, settings } = data;
      playback = data.playback;
      const nmax = mode === "atomic" ? maxLevelFor(settings.numberOfNuclei) : 0;
      const initial = mode === "atomic" ? createAtomic(settings) : createClassical(settings);
      run = { mode, settings, initial, nmax };
      launch();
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
      break;
    case "reset":
      running = false;
      engine?.dispose();
      engine = null;
      run = null;
      frames = 0;
      draw();
      postStats();
      break;
  }
};
