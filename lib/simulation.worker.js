// Runs the whole simulation off the main thread: physics (with GPU forces
// when available) and rendering into an OffscreenCanvas. The page only sends
// commands and receives a few stats per second, so the UI never stutters.

import { createEngine } from "./engine";
import { gpuForceSolverFactory } from "./gpuForces";
import { createRenderer } from "./renderer";
import {
  ACCURACY_LEVELS,
  createParticles,
  forceConstants,
  WORLD_WIDTH,
  WORLD_HEIGHT,
} from "./particles";

const STATS_INTERVAL_MS = 250;

let renderer = null;
let forceSolverFactory = null;
let engine = null;
let initial = null; // initial particles of the current run, for "Restart"
let runSettings = null;
let running = false;
let playback = { fps: 60, speed: 1 };

let frames = 0;
let initialEnergy = 0;
let energyScale = 0;
let lastFrameAt = 0;
let lastStatsAt = 0;
let fpsWindowStart = 0;
let fpsWindowFrames = 0;
let actualFps = 0;
let physicsMs = 0;

const nextFrame =
  typeof self.requestAnimationFrame === "function"
    ? (cb) => self.requestAnimationFrame(cb)
    : (cb) => setTimeout(() => cb(performance.now()), 1000 / 60);

function draw() {
  if (engine) renderer.draw(engine.x, engine.y);
  else renderer.clear();
}

function stepFrame() {
  const t0 = performance.now();
  engine.advance(playback.speed);
  physicsMs = performance.now() - t0;
  frames++;
  draw();
}

function postStats() {
  let energyError = null;
  if (engine) {
    const { total, kinetic } = engine.energy();
    // Relative to the system's energy scale: the larger of |E0| and the
    // largest kinetic energy so far (E0 alone can be ~0 with mixed charges).
    energyScale = Math.max(energyScale, kinetic);
    if (energyScale > 0) energyError = (Math.abs(total - initialEnergy) / energyScale) * 100;
  }
  self.postMessage({
    type: "stats",
    frames,
    fps: running ? actualFps : 0,
    physicsMs,
    energyError,
  });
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

function launch() {
  engine?.dispose();
  engine = createEngine({
    particles: initial,
    radius: runSettings.particleRadius,
    ...forceConstants(runSettings),
    restitution: runSettings.restitution,
    accuracy: (ACCURACY_LEVELS[runSettings.accuracy] || ACCURACY_LEVELS.balanced).eta2,
    width: WORLD_WIDTH,
    height: WORLD_HEIGHT,
    createForceSolver: forceSolverFactory,
  });
  renderer.setParticles(initial.colors, runSettings.particleRadius);
  frames = 0;
  physicsMs = 0;
  actualFps = 0;
  initialEnergy = engine.energy().total;
  energyScale = Math.abs(initialEnergy);
  const now = performance.now();
  lastFrameAt = lastStatsAt = fpsWindowStart = now;
  fpsWindowFrames = 0;
  running = true;
  draw();
  self.postMessage({ type: "started", counts: initial.counts, gpu: engine.usesGpu });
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
    case "start":
      runSettings = data.settings;
      playback = data.playback;
      initial = createParticles(runSettings);
      launch();
      break;
    case "restart":
      if (initial) launch();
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
      initial = null;
      frames = 0;
      draw();
      postStats();
      break;
  }
};
