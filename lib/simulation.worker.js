// Runs the whole simulation off the main thread: physics (with GPU forces
// when available), rendering into an OffscreenCanvas, and the ensemble
// measurements for the charts. The page only sends commands and receives
// stats a few times per second, so the UI never stutters.

import { createEngine } from "./engine";
import { createEncounter, createTidalEngine } from "./tidal";
import { MOONLET_MIN, createRings, lagrangePoints, measureRings } from "./rings";
import { gpuForceSolverFactory } from "./gpuForces";
import { createRenderer } from "./renderer";
import { createWaves, EV_PER_OMEGA } from "./waves";
import { createMaxwellGpu } from "./maxwellGpu";
import { createGridLight } from "./gridLight";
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
  REAL_MASS_RATIO,
  WORLD_HEIGHT,
  WORLD_WIDTH,
  electricUnit,
  E_ATOMIC_UNIT,
  EV_PER_RY,
  photonColor,
  FIELD_AXES,
  fieldVectors,
  fromEV,
  lightSpeed,
  magnetismStrength,
  magneticUnit,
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
let glContext = null; // shared by the renderer, GPU forces and the light
// The light waves of the Classical particles tab (waves.js), and why they
// aren't drawn when radiation is on but they can't be: "gpu" or "many".
let waves = null;
// Light emitted before the last change of c, still on its way out of the
// box at the speed it left with (see coast() in waves.js).
let fadingWaves = [];
let lightBlocked = "";
// The light when it acts on the charges: drawn from the engine's Maxwell grid.
let gridLight = null;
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
// Room for extra points after the particles: effects, jets, the rings'
// planet and Roche circles, or the edges of the atom tabs' 3D box.
const BOX_EDGE_DOTS = 40;
// Field arrows (atom tabs): a dotted shaft and a cone of dots for the head.
const ARROW_SHAFT_DOTS = 48;
const ARROW_HEAD_RINGS = 4;
const ARROW_HEAD_DOTS = 12;
const ARROW_POINTS = ARROW_SHAFT_DOTS + ARROW_HEAD_RINGS * ARROW_HEAD_DOTS + 1;
const FIELD_COLORS = { electric: [1, 0.72, 0.28], magnetic: [0.38, 0.84, 1] };
// Photons of the Bohr atom tab in flight (more than this are not drawn).
const MAX_DRAWN_PHOTONS = 2048;
// Absorptions shown at once, each a streak of dots plus a flash.
const MAX_MARKS = 64;
const MARK_DOTS = 10;
const MARK_LIFE_MS = 1200;
// The white beam's windows (the lamp's on the left side, the spectrometer's
// on the right): dots around each, and their colours.
const BEAM_WINDOW_DOTS = 64;
const LAMP_RGB = [1, 0.95, 0.8];
const SPECTROMETER_RGB = [0.45, 0.9, 1];
const BEAM_RGB = [1, 1, 0.94];
// Outside the box: the lamp and the spectrometer stand this far (a share of
// the box's width) from its sides, and the beam's light is drawn crossing
// each gap, moving at the tab's light speed.
const OUTSIDE_GAP = 0.3;
const OUTSIDE_BEAM_DOTS = 400;
const DEVICE_DOTS = 24;
// Each outside dot's fixed place across the beam and along its gap.
const outsideDots = Array.from({ length: OUTSIDE_BEAM_DOTS }, () => [
  Math.random(),
  Math.random(),
  Math.random(),
]);
const EXTRA_POINTS =
  MAX_EFFECTS +
  32 +
  12 * BOX_EDGE_DOTS +
  2 * ARROW_POINTS +
  MAX_DRAWN_PHOTONS +
  MAX_MARKS * (MARK_DOTS + 1) +
  2 * BEAM_WINDOW_DOTS +
  2 * OUTSIDE_BEAM_DOTS +
  2 * DEVICE_DOTS;
const EFFECTS = {
  // Planetary nebula: a slow teal shell.
  nebula: { frames: 160, r0: 1.5, r1: 14, fill: () => 0.12 },
  // Supernova: a fast, bright shell with a flash at the start.
  supernova: { frames: 110, r0: 2, r1: 32, fill: (p) => 0.5 * (1 - p) ** 3 },
  // Galaxy: a young population's supernovae, a brief bright glow.
  flash: { frames: 40, r0: 2, r1: 10, fill: (p) => -1.8 * (1 - p) ** 2 },
};
let effects = []; // { i, kind, age, x, y }
const fxX = new Float64Array(EXTRA_POINTS); // effects, then jets
const fxZ = new Float64Array(EXTRA_POINTS);
const fxY = new Float64Array(EXTRA_POINTS);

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
  // The cube's edges; a flat box shows its edges too once it's no longer the
  // frame itself (Box size other than 1×).
  const edges =
    engine.depth > 0 || (run.box && run.box.width !== WORLD_WIDTH)
      ? styleBoxEdges(engine.n + effects.length + jets, effects.length + jets)
      : 0;
  const before = effects.length + jets + edges;
  const arrows =
    run.mode === "atomic" || run.mode === "classical"
      ? styleFieldArrows(engine.n + before, before)
      : 0;
  const lit = run.mode === "atomic" ? stylePhotons(engine.n + before + arrows, before + arrows) : 0;
  const marked =
    run.mode === "atomic"
      ? styleAbsorptions(engine.n + before + arrows + lit, before + arrows + lit)
      : 0;
  const windows =
    run.mode === "atomic"
      ? styleBeamWindows(engine.n + before + arrows + lit + marked, before + arrows + lit + marked)
      : 0;
  const outside =
    run.mode === "atomic"
      ? styleOutsideBeam(
          engine.n + before + arrows + lit + marked + windows,
          before + arrows + lit + marked + windows,
        )
      : 0;
  renderer.draw(
    engine.n,
    engine.x,
    engine.y,
    engine.z,
    style,
    fill,
    { count: before + arrows + lit + marked + windows + outside, x: fxX, y: fxY, z: fxZ },
    run.mode === "classical" && (waves || gridLight || fadingWaves.length) ? drawLight : null,
  );
}

// The light now and the light still leaving from before a change of c.
function drawLight(...args) {
  for (const f of fadingWaves) f.draw(...args);
  waves?.draw(...args);
  gridLight?.draw(...args);
}

function clearFadingWaves() {
  for (const f of fadingWaves) f.dispose();
  fadingWaves = [];
}

const radiationSpeedUp = (settings) =>
  (RADIATION_LEVELS[settings.radiation] || RADIATION_LEVELS.off).speedUp;

// The light setting of Classical particles: "off" (not drawn), "drawn" (the
// waves are drawn, the charges lose Larmor's energy) or "felt" (Maxwell's
// equations on a grid: the light acts on the charges). Older runs kept a
// true/false.
const lightModeOf = (settings) =>
  settings.light === false || settings.light === "off"
    ? "off"
    : settings.light === "felt"
      ? "felt"
      : "drawn";
// The felt light needs a reduced c (at the real c, or at c ÷ 100 where the
// waves are too short for the grid, a frame would take thousands of grid
// steps) and a GPU that can add float textures.
const FELT_LEVELS = ["c10", "c30"];
const feltPossible = () =>
  !!glContext?.getExtension("EXT_color_buffer_float") &&
  !!glContext.getExtension("EXT_float_blend");
// Grid cells: 5 px in a 3D box (core light at c ÷ 30 spans 23 cells); the
// flat world sits in a slab as deep as it is high, with 12.5 px cells.
function lightGridOptions() {
  return engine.depth > 0
    ? { cell: 5, absorption: run.settings.absorption ?? 1 }
    : { cell: 12.5, slab: engine.height, absorption: run.settings.absorption ?? 1 };
}

// The felt light's source in the engine's units, from the live setting
// { kind: "off" | "plane" | "antenna", axis ("x", "-y", …), energy (photon
// energy, eV), strength (the wave's E, V/m) }.
function lightSourceOf(settings) {
  const src = settings.source;
  if (!src || src.kind === "off" || !(src.energy > 0) || !(src.strength > 0)) return null;
  const v = FIELD_AXES[src.axis] || FIELD_AXES.x;
  const axis = v.findIndex((x) => x !== 0);
  return {
    kind: src.kind,
    axis,
    sign: v[axis],
    omega: src.energy / EV_PER_OMEGA,
    field: (src.strength * electricUnit()) / E_ATOMIC_UNIT,
  };
}

// Classical particles, radiating: follow the light (or say why not). With
// keepEmitted (c changed), the light already on its way keeps going.
function setupWaves(keepEmitted = false) {
  // The felt light: the grid carries its light through a change of c itself.
  const mode = run && run.mode === "classical" ? lightModeOf(run.settings) : "off";
  const felt =
    mode === "felt" &&
    FELT_LEVELS.includes(run.settings.radiation) &&
    !!engine?.setLightCoupling &&
    feltPossible();
  if (felt && engine.lightGrid && gridLight) return;
  gridLight?.dispose();
  gridLight = null;
  if (engine?.setLightCoupling)
    engine.setLightCoupling(felt, felt ? lightGridOptions() : undefined);
  if (felt) {
    waves?.dispose();
    waves = null;
    clearFadingWaves();
    lightBlocked = "";
    engine.setRecorder(null);
    gridLight = createGridLight(glContext, engine.lightGrid, {
      width: engine.width,
      height: engine.height,
      depth: engine.depth,
    });
    return;
  }
  if (keepEmitted && waves) fadingWaves.push(waves);
  else {
    waves?.dispose();
    clearFadingWaves();
  }
  waves = null;
  lightBlocked =
    mode === "felt" && run?.mode === "classical" ? (feltPossible() ? "feltLevel" : "feltGpu") : "";
  if (!engine?.setRecorder) return;
  const speedUp = radiationSpeedUp(run.settings);
  if (run.mode === "classical" && speedUp > 0 && mode !== "off") {
    waves =
      renderer.kind === "webgl"
        ? createWaves(glContext, {
            n: engine.n,
            width: engine.width,
            height: engine.height,
            depth: engine.depth,
            lightSpeed: lightSpeed(1 / REAL_MASS_RATIO) / Math.cbrt(speedUp),
          })
        : null;
    if (!waves && !lightBlocked)
      lightBlocked = renderer.kind === "webgl" && engine.n > 2048 ? "many" : "gpu";
  }
  engine.setRecorder(waves);
}

function stepFrame() {
  const t0 = performance.now();
  const { advanced } = engine.advance(playback.speed, MAX_PHYSICS_MS);
  physicsMs = performance.now() - t0;
  if (fadingWaves.length) {
    fadingWaves = fadingWaves.filter((f) => {
      if (f.coast(advanced)) return true;
      f.dispose();
      return false;
    });
  }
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
  return { ...e, conserved: e.total + e.radiated + e.ejected + e.outside };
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
      magneticShare: engine.magneticShare || 0,
      fastestOverC: engine.fastestOverC || 0,
      light: gridLight ? "felt" : waves ? lightBlocked || "on" : lightBlocked || "off",
      lightOnGpu: !!engine.lightGridOnGpu,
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

// The Bohr tab's photons in flight, each a small glowing point. With "All
// light" (the default) every photon shows: the visible Balmer lines in their
// true colour, the invisible series in false colours (Lyman ultraviolet
// violet-white, Paschen infrared orange, Brackett and beyond deep red).
// Without it only the visible ones (1.65–3.26 eV, 760–380 nm) show.
const SERIES_COLORS = [null, [0.75, 0.6, 1], null, [1, 0.6, 0.16], [0.8, 0.28, 0.24]];
// Invisible photons by energy: ultraviolet (Lyman), near infrared (Paschen,
// from 0.66 eV) or far infrared (Brackett and beyond). The walls' thermal
// photons get the same colours.
const invisibleSeries = (ev) => (ev > 3.26 ? 1 : ev > 0.5 ? 3 : 4);
function stylePhotons(n, offset) {
  const ph = engine.photons;
  if (!ph?.count) return 0;
  const all = !!playback.allLight;
  let drawn = 0;
  // The atoms' own photons first, as sparks; then the white beam's, smaller
  // and white, a stream crossing the box.
  for (let pass = 0; pass < 2; pass++) {
    for (let k = 0; k < ph.count && drawn < MAX_DRAWN_PHOTONS; k++) {
      const beam = ph.beamWeight[k] > 0;
      if (beam !== (pass === 1)) continue;
      const ev = ph.energy[k] * EV_PER_RY;
      const visible = ev >= 1.65 && ev <= 3.26;
      if (!all && !visible && !beam) continue;
      // White light is drawn white: it holds every colour at once.
      const rgb = beam ? BEAM_RGB : visible ? photonColor(ev) : SERIES_COLORS[invisibleSeries(ev)];
      fxX[offset + drawn] = ph.x[k];
      fxY[offset + drawn] = ph.y[k];
      fxZ[offset + drawn] = ph.z[k];
      const j = n + drawn;
      style[4 * j] = beam ? 2.5 : 6;
      style[4 * j + 1] = rgb[0];
      style[4 * j + 2] = rgb[1];
      style[4 * j + 3] = rgb[2];
      // A soft glow, added up: a spark, unlike the solid particles.
      fill[j] = beam ? -0.5 : -1.3;
      drawn++;
    }
  }
  return drawn;
}

// Where atoms absorbed photons: a photon's dot vanishes where its path passes
// nearest the atom, which can be tens of px away (the line's cross-section
// reaches that far). A fading dotted streak joins that point to the atom,
// and the atom flashes in the photon's colour, for MARK_LIFE_MS of real time.
let marks = [];
function photonRgb(ev) {
  return ev >= 1.65 && ev <= 3.26 ? photonColor(ev) : SERIES_COLORS[invisibleSeries(ev)];
}
// The lamp and the spectrometer outside the box, and the light crossing the
// gap from the lamp to the left side and from the right side to the
// spectrometer. Only drawn: the light in the box is the engine's photons.
// The dots stand for the beam's density (photons per frame ÷ light speed).
function styleOutsideBeam(n, offset) {
  const ph = engine.photons;
  if (!engine.beamOn || !engine.beamBand || !(ph?.c > 0)) return 0;
  const { y0, y1, z0, z1 } = engine.beamBand;
  const flat = !(engine.depth > 0);
  const W = engine.width;
  const gap = OUTSIDE_GAP * W;
  const rate = beamRateOf(run.settings);
  const shown = Math.min(OUTSIDE_BEAM_DOTS, Math.round((rate * gap) / ph.c));
  const shift = (engine.time * ph.c) / gap;
  let k = 0;
  const put = (px, py, pz, r, rgb, f) => {
    fxX[offset + k] = px;
    fxY[offset + k] = py;
    fxZ[offset + k] = pz;
    const j = n + k;
    style[4 * j] = r;
    style[4 * j + 1] = rgb[0];
    style[4 * j + 2] = rgb[1];
    style[4 * j + 3] = rgb[2];
    fill[j] = f;
    k++;
  };
  // After the box the stream thins to the share of the lamp's light the
  // spectrometer actually receives, so the gas's absorption shows here too.
  const sp = engine.spectrometer;
  let sent = 0;
  let got = 0;
  for (let k = 0; k < sp.incident.length; k++) {
    sent += sp.incident[k];
    got += sp.transmitted[k];
  }
  const passed = sent > 0 ? Math.min(1, got / sent) : 1;
  for (const start of [-gap, W]) {
    const many = start < 0 ? shown : Math.round(shown * passed);
    for (let q = 0; q < many; q++) {
      const [a, b, c] = outsideDots[q];
      const along = (a + shift) % 1;
      put(
        start + along * gap,
        y0 + b * (y1 - y0),
        flat ? 0 : z0 + c * (z1 - z0),
        2.5,
        BEAM_RGB,
        -0.5,
      );
    }
  }
  // The lamp (a warm glow) and the spectrometer (a cyan screen).
  const cy = 0.5 * (y0 + y1);
  const cz = flat ? 0 : 0.5 * (z0 + z1);
  for (let q = 0; q < DEVICE_DOTS; q++) {
    const t = q / (DEVICE_DOTS - 1);
    put(-gap, cy + (t - 0.5) * 0.5 * (y1 - y0), cz, q % 2 ? 9 : 6, LAMP_RGB, -1.4);
    put(
      W + gap,
      y0 + t * (y1 - y0),
      flat ? 0 : z0 + (((q * 7) % DEVICE_DOTS) / DEVICE_DOTS) * (z1 - z0),
      3.5,
      SPECTROMETER_RGB,
      -1.2,
    );
  }
  return k;
}

// Outlines of the beam's windows: where the lamp's light comes in (left)
// and where the spectrometer catches it (right).
function styleBeamWindows(n, offset) {
  if (!engine.beamOn || !engine.beamBand) return 0;
  const { y0, y1, z0, z1 } = engine.beamBand;
  const flat = !(engine.depth > 0);
  const per = BEAM_WINDOW_DOTS / 4;
  let k = 0;
  for (const [side, rgb] of [
    [0, LAMP_RGB],
    [engine.width, SPECTROMETER_RGB],
  ]) {
    for (let q = 0; q < BEAM_WINDOW_DOTS; q++) {
      const edge = Math.floor(q / per);
      const t = (q % per) / per;
      let y;
      let z;
      if (flat) {
        // A flat box: a bar along the side.
        y = y0 + (q / (BEAM_WINDOW_DOTS - 1)) * (y1 - y0);
        z = 0;
      } else if (edge === 0) [y, z] = [y0 + t * (y1 - y0), z0];
      else if (edge === 1) [y, z] = [y1, z0 + t * (z1 - z0)];
      else if (edge === 2) [y, z] = [y1 - t * (y1 - y0), z1];
      else [y, z] = [y0, z1 - t * (z1 - z0)];
      fxX[offset + k] = side;
      fxY[offset + k] = y;
      fxZ[offset + k] = z;
      const j = n + k;
      style[4 * j] = 2.5;
      style[4 * j + 1] = rgb[0];
      style[4 * j + 2] = rgb[1];
      style[4 * j + 3] = rgb[2];
      fill[j] = -1.6;
      k++;
    }
  }
  return k;
}

function styleAbsorptions(n, offset) {
  const now = performance.now();
  for (const m of engine.takeAbsorptions?.() ?? []) {
    const ev = m.energy * EV_PER_RY;
    marks.push({ ...m, ev, rgb: photonRgb(ev), born: now });
  }
  marks = marks.filter((m) => now - m.born < MARK_LIFE_MS).slice(-MAX_MARKS);
  const all = !!playback.allLight;
  const { x, y, z } = engine;
  let k = 0;
  for (const m of marks) {
    if (!all && !(m.ev >= 1.65 && m.ev <= 3.26)) continue;
    const fade = 1 - (now - m.born) / MARK_LIFE_MS;
    const ax = x[m.atom],
      ay = y[m.atom],
      az = z ? z[m.atom] : 0;
    for (let q = 0; q <= MARK_DOTS; q++) {
      const flash = q === MARK_DOTS;
      const s = q / MARK_DOTS;
      fxX[offset + k] = m.x + s * (ax - m.x);
      fxY[offset + k] = m.y + s * (ay - m.y);
      fxZ[offset + k] = z ? m.z + s * (az - m.z) : 0;
      const j = n + k;
      style[4 * j] = flash ? 4 + 8 * fade : 3.5;
      style[4 * j + 1] = m.rgb[0];
      style[4 * j + 2] = m.rgb[1];
      style[4 * j + 3] = m.rgb[2];
      fill[j] = -(flash ? 2 : 0.9) * fade; // glows, fading out
      k++;
    }
  }
  return k;
}

// The edges of the atom tabs' 3D box, as faint dotted lines, so the cube
// (and which way is up) shows as the camera turns.
function styleBoxEdges(n, offset) {
  const { width: w, height: h, depth: d } = engine;
  let k = 0;
  for (let axis = 0; axis < 3; axis++) {
    for (let corner = 0; corner < 4; corner++) {
      const a = corner & 1;
      const b = corner >> 1;
      for (let t = 0; t < BOX_EDGE_DOTS; t++) {
        const f = (t + 0.5) / BOX_EDGE_DOTS;
        const p =
          axis === 0
            ? [f * w, a * h, b * d]
            : axis === 1
              ? [a * w, f * h, b * d]
              : [a * w, b * h, f * d];
        fxX[offset + k] = p[0];
        fxY[offset + k] = p[1];
        fxZ[offset + k] = p[2];
        const j = n + k;
        style[4 * j] = 0.45;
        style[4 * j + 1] = 0.35;
        style[4 * j + 2] = 0.42;
        style[4 * j + 3] = 0.55;
        fill[j] = 1;
        k++;
      }
    }
  }
  return k;
}

// The external fields as arrows through the middle of the box, in world
// space, so they turn with the camera and always show the true direction.
// In a flat box a field across the plane (B) is drawn the usual way: ⊗
// going into the screen, ⊙ coming out (z points into the screen).
function styleFieldArrows(n, offset) {
  const fields = run.settings.fields;
  if (!fields) return 0;
  const { width: w, height: h, depth: d } = engine;
  const cx = w / 2;
  const cy = h / 2;
  const cz = d / 2;
  const half = 0.42 * Math.min(w, h, d > 0 ? d : Infinity);
  let k = 0;
  const put = (px, py, pz, size, rgb) => {
    fxX[offset + k] = px;
    fxY[offset + k] = py;
    fxZ[offset + k] = pz;
    const j = n + k;
    style[4 * j] = size;
    style[4 * j + 1] = rgb[0];
    style[4 * j + 2] = rgb[1];
    style[4 * j + 3] = rgb[2];
    fill[j] = 1;
    k++;
  };
  for (const kind of ["electric", "magnetic"]) {
    const f = fields[kind];
    if (!f?.on) continue;
    const u = FIELD_AXES[f.axis] || FIELD_AXES.x;
    const rgb = FIELD_COLORS[kind];
    if (d === 0 && u[2] !== 0) {
      // Across a flat box: a ring, with a dot (out of the screen) or a
      // cross (into it).
      const r = 0.12 * half;
      for (let t = 0; t < 20; t++) {
        const a = (2 * Math.PI * t) / 20;
        put(cx + r * Math.cos(a), cy + r * Math.sin(a), 0, 0.9, rgb);
      }
      if (u[2] < 0) put(cx, cy, 0, 2.4, rgb);
      else
        for (let t = -3; t <= 3; t++) {
          if (t === 0) continue;
          const s = (t / 3) * r * 0.62;
          put(cx + s, cy + s, 0, 0.9, rgb);
          put(cx + s, cy - s, 0, 0.9, rgb);
        }
      continue;
    }
    // Shaft from −half to the base of the head, then a cone to the tip.
    const headStart = 0.78;
    for (let t = 0; t < ARROW_SHAFT_DOTS; t++) {
      const s = -half + ((t + 0.5) / ARROW_SHAFT_DOTS) * half * (1 + headStart);
      put(cx + s * u[0], cy + s * u[1], cz + s * u[2], 0.9, rgb);
    }
    // Two directions across the arrow (only the in-plane one when flat).
    const a = Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    let p1 = [a[1] * u[2] - a[2] * u[1], a[2] * u[0] - a[0] * u[2], a[0] * u[1] - a[1] * u[0]];
    if (d === 0) p1 = [-u[1], u[0], 0];
    const l1 = Math.hypot(...p1);
    p1 = p1.map((c) => c / l1);
    const p2 = [
      u[1] * p1[2] - u[2] * p1[1],
      u[2] * p1[0] - u[0] * p1[2],
      u[0] * p1[1] - u[1] * p1[0],
    ];
    const headLength = half * (1 - headStart);
    for (let ring = 0; ring < ARROW_HEAD_RINGS; ring++) {
      const along = half * headStart + (ring / ARROW_HEAD_RINGS) * headLength;
      const radius = 0.11 * half * (1 - ring / ARROW_HEAD_RINGS);
      const dots = d === 0 ? 2 : ARROW_HEAD_DOTS;
      for (let t = 0; t < dots; t++) {
        const ang = (2 * Math.PI * t) / dots;
        const c = Math.cos(ang) * radius;
        const sn = d === 0 ? 0 : Math.sin(ang) * radius;
        put(
          cx + along * u[0] + c * p1[0] + sn * p2[0],
          cy + along * u[1] + c * p1[1] + sn * p2[1],
          cz + along * u[2] + c * p1[2] + sn * p2[2],
          0.9,
          rgb,
        );
      }
    }
    put(cx + half * u[0], cy + half * u[1], cz + half * u[2], 1.4, rgb);
  }
  return k;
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

// Electron mass of a run (proton masses): the Bohr tab's chosen ratio, or
// the real one.
const electronMass = (run) =>
  run.mode === "atomic" ? 1 / run.settings.massRatio : 1 / REAL_MASS_RATIO;

const accuracyOf = (p) => (ACCURACY_LEVELS[p.accuracy] || ACCURACY_LEVELS.balanced).eta2;

function engineOptions(run) {
  const { mode, settings, nmax, G } = run;
  const common = {
    width: run.box?.width ?? WORLD_WIDTH,
    height: run.box?.height ?? WORLD_HEIGHT,
    depth: run.box?.depth ?? 0,
    accuracy: accuracyOf(playback),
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
      ...fieldOptions(run),
      electric: KE,
      gravity: 0,
      softening: ATOMIC_SOFTENING,
      travelPerEta: 0.5,
      symmetricSteps: true,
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
    ...fieldOptions(run),
    electric: KE,
    gravity: KE / ELECTRIC_TO_GRAVITY,
    softening: Math.max(settings.particleRadius, 0.1),
    travelPerEta: 0.5,
    symmetricSteps: true,
    createLightGrid: (options) => createMaxwellGpu(glContext, options),
  };
}

// The walls' temperature (eV): its own once set, the starting one until then.
// The Bohr tab's white beam: photons per frame, 0 when off.
const beamRateOf = (settings) =>
  settings.beam?.on ? Math.max(1, settings.beam.brightness ?? 100) : 0;
const wallTemperatureOf = (settings) => settings.wallTemperature ?? settings.temperature ?? 0;

// External fields of the atom tabs, in simulation units, and the walls'
// temperature.
function fieldOptions(run) {
  const me = electronMass(run);
  return {
    fields: fieldVectors(run.settings.fields, me),
    fieldUnits: { E: electricUnit(), B: magneticUnit(me) },
    magnetism: magnetismStrength(run.settings.magnetism, me),
    wallTemperature: fromEV(wallTemperatureOf(run.settings)),
    wallAbsorption: run.settings.absorption ?? 1,
    beam: beamRateOf(run.settings),
  };
}

const MIN_ZOOM = 0.25;
const MAX_ZOOM = 20;
const CAMERA_DISTANCE = 1500; // world px, for the 3D perspective

function postView() {
  self.postMessage({ type: "view", zoom: renderer.view.zoom });
}

// Centre the view (keeping the zoom and rotation) on the system's centre of
// mass (the middle of the box while nothing is there yet).
function centerView() {
  const v = renderer.view;
  v.cx = (run?.box?.width ?? WORLD_WIDTH) / 2;
  v.cy = (run?.box?.height ?? WORLD_HEIGHT) / 2;
  v.cz = (run?.box?.depth ?? 0) / 2;
  if (engine?.n && engine.x) {
    const stars = run.mode === "gravity" || run.mode === "tidal";
    let m = 0;
    let mx = 0;
    let my = 0;
    let mz = 0;
    for (let i = 0; i < engine.n; i++) {
      if (stars && engine.kind[i] === KIND.HIDDEN) continue;
      const w = engine.mass?.[i] ?? 1;
      if (!(w > 0)) continue;
      m += w;
      mx += w * engine.x[i];
      my += w * engine.y[i];
      if (engine.z) mz += w * engine.z[i];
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
  // The atom tabs' 3D box: fill most of the frame, with a camera close
  // enough for some perspective.
  const side = run?.box?.depth || 0;
  if (side > 0) {
    v.zoom = (0.62 * Math.min(WORLD_WIDTH, WORLD_HEIGHT)) / side;
    v.persp = 4 * side;
  } else if (run?.box && run.box.width !== WORLD_WIDTH) {
    // A resized flat box: fit it in the frame, with a little margin.
    v.zoom = 0.95 * Math.min(WORLD_WIDTH / run.box.width, WORLD_HEIGHT / run.box.height);
  }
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
    const { state, box } = mode === "atomic" ? createAtomic(settings) : createClassical(settings);
    run = { mode, settings, initial: state, box, nmax };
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
  engine.setLightSource?.(lightSourceOf(run.settings));
  setupWaves();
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
  style = new Float32Array((engine.n + EXTRA_POINTS) * 4);
  fill = new Float32Array(engine.n + EXTRA_POINTS);
  effects = [];
  marks = [];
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
      glContext = created.gl;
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
      // Playback changes at any time; the accuracy reaches the engine's next
      // step (only the step sizes change, so no energy is involved).
      if (data.playback.accuracy !== playback.accuracy) {
        engine?.setAccuracy?.(accuracyOf(data.playback));
      }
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
    case "fields":
      // Switch or tune the live controls of the atom tabs during a run or a
      // preview: external fields, the charges' own magnetism, radiation and
      // (Classical particles) the drawn light. A restart keeps them.
      if (engine?.setFields && (run?.mode === "atomic" || run?.mode === "classical")) {
        const me = electronMass(run);
        const before = run.settings;
        run.settings = {
          ...before,
          fields: data.fields,
          magnetism: data.magnetism,
          radiation: data.radiation ?? before.radiation,
          light: data.light ?? before.light,
          wallTemperature: data.wallTemperature ?? before.wallTemperature,
          absorption: data.absorption ?? before.absorption,
          source: data.source ?? before.source,
          beam: data.beam ?? before.beam,
        };
        engine.setBeam?.(beamRateOf(run.settings));
        engine.setLightSource?.(lightSourceOf(run.settings));
        if (run.settings.absorption !== before.absorption)
          engine.setWallAbsorption?.(run.settings.absorption ?? 1);
        engine.setFields(fieldVectors(data.fields, me));
        engine.setWallTemperature(fromEV(wallTemperatureOf(run.settings)));
        if (data.magnetism !== before.magnetism) {
          engine.setMagnetism(magnetismStrength(data.magnetism, me));
        }
        const radiationChanged = run.settings.radiation !== before.radiation;
        if (radiationChanged) engine.setRadiation(radiationSpeedUp(run.settings));
        // A change of c leaves the light already emitted on its way.
        if (radiationChanged || run.settings.light !== before.light) {
          setupWaves(radiationChanged && run.settings.light === before.light);
        }
        // The preview now shows these settings: Start keeps using it.
        if (previewKey) previewKey = runKey(run.mode, run.settings);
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
      waves?.dispose();
      waves = null;
      gridLight?.dispose();
      gridLight = null;
      clearFadingWaves();
      stellar = null;
      run = null;
      frames = 0;
      draw();
      postStats();
      break;
  }
};
