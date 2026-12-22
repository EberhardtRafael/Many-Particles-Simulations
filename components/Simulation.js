"use client";

import { useEffect, useEffectEvent, useRef, useState, useSyncExternalStore } from "react";
import Charts, { formatTemperature } from "./Charts";
import { temperatureColor } from "../lib/diagnostics";
import { EVOLUTION_LEVELS } from "../lib/stellar";
import {
  ACCURACY_LEVELS,
  CLASSICAL_TYPES,
  ELECTRIC_TO_GRAVITY,
  ELECTRON_COLOR,
  LEVEL_COLORS,
  MASS_FUNCTIONS,
  PROTON_COLOR,
  RADIATION_LEVELS,
  REAL_MASS_RATIO,
  STAR_EXAGGERATION,
  STRUCTURES,
  WORLD_HEIGHT,
  WORLD_WIDTH,
} from "../lib/physics";
import { classicalTypes, maxLevelFor } from "../lib/setup";
import { GALAXY_TYPES, PATHS, SIZES, SPINS } from "../lib/tidal";
import { GALAXY_SHAPES } from "../lib/setup";
import HubbleFork from "./HubbleFork";
import Icon from "./Icons";
import {
  MOONS,
  PLANETS,
  SCENARIOS,
  rocheLimit,
  rigidRocheLimit,
  PLANET_RADIUS,
} from "../lib/rings";
import { TIDAL_RGB } from "../lib/diagnostics";

// Stars first: they are the main act, and the tab visitors land on.
const MODES = {
  gravity: {
    tagline: "stars form, age and die",
    label: "Star cluster",
    short: "Cluster",
    summary:
      "Newtonian gravity only, no relativity. Stars fall together, relax into star clusters with a dense core and a halo, and the heavy stars sink to the centre. Colliding stars merge, and the collision energy becomes heat inside them.",
    intro: {
      title: "Watch a star cluster form",
      text: "Thousands of stars fall together under their own gravity, settle into a cluster, age and die as white dwarfs, neutron stars or black holes.",
      tip: "Press Start, then drag to rotate and scroll to zoom.",
    },
  },
  galaxy: {
    tagline: "dark matter, gas, black holes",
    label: "Galaxy",
    short: "Galaxy",
    summary:
      "A disc galaxy of star particles (each a whole population of stars) inside a dark matter halo. Turn on the rotation map to see the galaxy's rotation the way astronomers measure it, and compare the rotation curve with what the visible matter alone could hold.",
    intro: {
      title: "How dark matter was discovered",
      text: "A spinning disc galaxy inside an invisible halo of dark matter. Its outer stars move far too fast for the visible matter alone to hold them.",
      tip: "Press Start, turn on the rotation map, then switch the dark matter off.",
    },
  },
  tidal: {
    tagline: "galaxies collide",
    label: "Tidal tails",
    short: "Tails",
    summary:
      "Two galaxies of your chosen types pass close by. The pull of each one stretches the other's disc: stars on the far side and the near side are pulled differently, and the difference (the tide) flings them into long tails and bridges. Each galaxy is one moving body (its visible core inside a 10¹² M☉ dark matter halo); its stars are tracers that feel both galaxies, as in Toomre & Toomre's classic 1972 model.",
    intro: {
      title: "How galaxies grow tails",
      text: "Two galaxies swing past each other. Their tides pull long streams of stars out of their discs, then the galaxies fall back together and merge.",
      tip: "Press Start, then drag to look from different angles.",
    },
  },
  rings: {
    tagline: "moons torn into rings",
    label: "Planetary rings",
    short: "Rings",
    summary:
      "A moon made of grains, held together only by its own gravity, orbits a planet. Inside the Roche limit the planet's tide (its stronger pull on the moon's near side than on its far side) beats the moon's gravity and tears it into a ring; outside it, colliding grains stick and ring material gathers back into moonlets. Nothing about the Roche limit is put in by hand: it comes out of gravity and collisions.",
    intro: {
      title: "How moons become rings (and rings become moons)",
      text: "Put a moon inside the dashed Roche limit and watch the planet's tide pull grains out through its Lagrange points until it is a ring; outside the limit, ring grains clump back into moonlets.",
      tip: "Press Start, then drag to look from other angles.",
    },
  },
  classical: {
    tagline: "why atoms need quantum rules",
    label: "Classical atom",
    short: "Classical atom",
    summary:
      "Point charges with Coulomb forces and nothing else. Watch electrons and protons bind into “atoms” of any size and energy, and, with radiation on, spiral in. This is why quantization is needed.",
    intro: {
      title: "Why classical atoms can't work",
      text: "Electrons and protons with nothing but electric forces bind into “atoms” of any size and energy, and with radiation they spiral in.",
      tip: "Press Start and watch the bound-pair chart.",
    },
  },
  atomic: {
    tagline: "energy levels and light",
    label: "Bohr atom (semi-classical)",
    short: "Bohr atom",
    summary:
      "Hydrogen with Bohr's rule L = nħ: atoms have real sizes and energy levels, collisions excite and ionize them, and they glow at sharp spectral lines. It has its own limits, listed under “What this model gets wrong”.",
    intro: {
      title: "Hydrogen with Bohr's quantum rule",
      text: "Atoms with real energy levels: a hot gas of electrons and protons recombines, collisions excite and ionize atoms, and they glow at sharp spectral lines.",
      tip: "Press Start and open the spectrum chart.",
    },
  },
};

const MAX_PARTICLES = 10000;
const MAX_NUCLEI = 4000;
const MASS_RATIOS = [
  { value: REAL_MASS_RATIO, label: "Real (1836)" },
  { value: 400, label: "400" },
  { value: 100, label: "100" },
];

const CLASSICAL_DEFAULTS = {
  numberOfParticles: 600,
  chargeTypes: { positive: true, negative: true, neutral: false },
  masses: { positive: REAL_MASS_RATIO, negative: 1, neutral: 1838.68 }, // electron masses
  // Not 1 px: with ε = 2·a0 the classical floor ke/ε would land exactly on
  // Bohr's 13.6 eV by coincidence of units.
  particleRadius: 2,
  temperature: 1, // eV
  accuracy: "balanced",
  radiation: "off",
};

const ATOMIC_DEFAULTS = {
  numberOfNuclei: 600,
  start: "plasma",
  massRatio: 100,
  temperature: 1, // eV
  accuracy: "balanced",
  radiation: "c30",
};

const MAX_STARS = 10000;
const GRAVITY_DEFAULTS = {
  numberOfStars: 2000,
  space: "3d",
  structure: "clumps",
  virial: STRUCTURES.clumps.virial,
  spin: 0.2,
  masses: "salpeter",
  starSize: 0.0005, // px for a 1 M☉ star
  evolution: "x1000",
  accuracy: "balanced",
};
const MAX_GALAXY_PARTICLES = 10000;
const GALAXY_DEFAULTS = {
  type: "disc",
  numberOfParticles: 2000,
  discMass: 5, // 10¹⁰ M☉
  darkMatter: true,
  gas: "disc",
  blackHole: "none",
  accuracy: "balanced",
};
const MAX_TIDAL_STARS = 30000;
const MAX_SELF_GRAVITY_STARS = 10000;
const TIDAL_DEFAULTS = {
  numberOfParticles: 12000,
  firstType: "Sb",
  firstSpin: "with",
  secondType: "Sc",
  secondSize: "equal",
  secondSpin: "with",
  path: "pass",
  selfGravity: false,
  pericentre: 12, // kpc
  friction: true,
};
const MAX_GRAINS = 4000;
const RINGS_DEFAULTS = {
  planet: "saturn",
  moon: "ice",
  scenario: "inside",
  distance: 0.8, // Roche limits
  numberOfParticles: 1000,
  restitution: 0.5,
  decay: "off",
};
const DEFAULTS = {
  rings: RINGS_DEFAULTS,
  galaxy: GALAXY_DEFAULTS,
  tidal: TIDAL_DEFAULTS,
  classical: CLASSICAL_DEFAULTS,
  atomic: ATOMIC_DEFAULTS,
  gravity: GRAVITY_DEFAULTS,
};

const DEFAULT_PLAYBACK = { fps: 60, speed: 1, starScale: 1, velocityMap: false };
// Starting playback speed per tab (frames of simulated time per frame shown).
// Galaxy encounters: 0.25 Myr per frame (15 Myr per second), so discs turn
// at a watchable pace; elsewhere one frame per frame.
const MODE_SPEED = { tidal: 0.25 };

// Phones held upright get their own layout: frame on top, charts below it,
// controls in a bar at the bottom and the setup as a sheet from below.
const PHONE_QUERY = "(max-width: 700px) and (orientation: portrait)";

function useMediaQuery(query) {
  const [matches, setMatches] = useState(false);
  useEffect(() => {
    const mq = window.matchMedia(query);
    const onChange = () => setMatches(mq.matches);
    onChange();
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [query]);
  return matches;
}
// Whether the browser can hand a canvas to a worker. It never changes, so
// there is nothing to subscribe to.
const subscribeToNothing = () => () => {};
const hasOffscreenCanvas = () =>
  typeof HTMLCanvasElement.prototype.transferControlToOffscreen === "function";

const EMPTY_STATS = { frames: 0, fps: 0, physicsMs: 0, energyError: null, charts: null };

// Fill missing keys from the defaults (e.g. state kept by hot reload).
const withDefaults = (defaults, stored) => {
  const merged = { ...defaults, ...stored };
  for (const key of ["chargeTypes", "masses"]) {
    if (typeof defaults[key] === "object") merged[key] = { ...defaults[key], ...stored[key] };
  }
  return merged;
};

export default function Simulation() {
  const [mode, setMode] = useState("gravity");
  const [stored, setStored] = useState(DEFAULTS);
  const settings = withDefaults(DEFAULTS[mode], stored[mode] || {});
  const [playback, setPlayback] = useState(DEFAULT_PLAYBACK);
  // "setup" -> "running" <-> "paused"
  const [phase, setPhase] = useState("setup");
  const [stats, setStats] = useState(EMPTY_STATS);
  const [backend, setBackend] = useState(null);
  const [runInfo, setRunInfo] = useState(null); // settings of the current run
  const [workerError, setWorkerError] = useState(null);
  const offscreenSupported = useSyncExternalStore(
    subscribeToNothing,
    hasOffscreenCanvas,
    () => true, // assume support while rendering on the server
  );
  const error = offscreenSupported
    ? workerError
    : "This browser can't run the simulation (no OffscreenCanvas support).";
  // Drawers: setup (left) and charts (right) slide over the canvas.
  const [setupOpen, setSetupOpen] = useState(true);
  const [chartsOpen, setChartsOpen] = useState(false);
  const isPhone = useMediaQuery(PHONE_QUERY);
  const [zoom, setZoom] = useState(1);
  // Short notices about events in the run (e.g. a black hole seed forming).
  const [notice, setNotice] = useState(null);
  // Maximized: the canvas fills the whole screen (browser fullscreen when
  // allowed), with the charts floating over it, nearly transparent.
  const [maximized, setMaximized] = useState(false);
  // In fullscreen the controls, view buttons and stats hide themselves after
  // a few seconds; a tap on the screen (or moving the mouse) brings them back.
  const [chromeVisible, setChromeVisible] = useState(true);
  const chromeTimer = useRef(null);
  const showChrome = () => {
    setChromeVisible(true);
    clearTimeout(chromeTimer.current);
    chromeTimer.current = setTimeout(() => setChromeVisible(false), 3500);
  };
  // Called from the canvas listeners; always sees the current `maximized`.
  const onCanvasTap = useEffectEvent(() => {
    if (maximized) showChrome();
  });
  useEffect(() => () => clearTimeout(chromeTimer.current), []);
  // Timer that hides the current notice.
  const noticeTimer = useRef(null);
  useEffect(() => () => clearTimeout(noticeTimer.current), []);

  const toggleMaximized = () => {
    const next = !maximized;
    setMaximized(next);
    if (next) {
      // Phones: charts start hidden (a drawer from the side when called).
      setChartsOpen(!window.matchMedia(PHONE_QUERY).matches);
      setSetupOpen(false);
      showChrome();
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else if (document.fullscreenElement) {
      document.exitFullscreen?.().catch(() => {});
    }
  };
  // Leaving browser fullscreen (Esc, or the browser's own control) also
  // leaves the maximized layout.
  useEffect(() => {
    const onChange = () => {
      if (!document.fullscreenElement) setMaximized(false);
    };
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  // On phones the setup starts closed: a first-time visitor sees the
  // simulation and the Start button, not a wall of settings.
  // (Adjusted during render when isPhone changes, not in an effect.)
  const [wasPhone, setWasPhone] = useState(isPhone);
  if (isPhone !== wasPhone) {
    setWasPhone(isPhone);
    if (isPhone) setSetupOpen(false);
  }

  // Dragging the phone setup sheet by its handle. While dragging, the sheet
  // follows the finger; on release it settles open or closed (whichever is
  // nearer), and a tap without movement toggles it.
  const SHEET_PEEK = 30; // px of the closed sheet left visible (the handle)
  const sheetRef = useRef(null);
  const sheetDragRef = useRef(null);
  const [sheetDrag, setSheetDrag] = useState(null);
  const onSheetPointerDown = (e) => {
    if (!isPhone) return;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // pointer already gone
    }
    sheetDragRef.current = {
      y: e.clientY,
      open: setupOpen,
      height: sheetRef.current.offsetHeight,
      moved: false,
    };
  };
  const onSheetPointerMove = (e) => {
    const d = sheetDragRef.current;
    if (!d) return;
    const dy = e.clientY - d.y;
    if (Math.abs(dy) > 4) d.moved = true;
    if (d.moved) setSheetDrag({ dy, open: d.open, height: d.height });
  };
  const onSheetPointerUp = (e) => {
    const d = sheetDragRef.current;
    if (!d) return;
    sheetDragRef.current = null;
    setSheetDrag(null);
    if (!d.moved) {
      setSetupOpen((o) => !o);
      return;
    }
    const closed = d.height - SHEET_PEEK;
    const position = Math.min(closed, Math.max(0, (d.open ? 0 : closed) + (e.clientY - d.y)));
    setSetupOpen(position < closed / 2);
  };
  let sheetStyle;
  if (isPhone && sheetDrag) {
    const d = sheetDrag;
    const closed = d.height - SHEET_PEEK;
    const position = Math.min(closed, Math.max(0, (d.open ? 0 : closed) + d.dy));
    sheetStyle = { transform: `translateY(${position}px)`, transition: "none" };
  }

  const stageRef = useRef(null);
  const workerRef = useRef(null);

  // Create the canvas imperatively (an OffscreenCanvas can only be
  // transferred once, and React may mount effects twice in development) and
  // hand it to the simulation worker.
  useEffect(() => {
    const canvas = document.createElement("canvas");
    // Rendered at 2× the world size so it stays sharp when the canvas is
    // shown larger than 800 px (it scales with the window).
    const dpr = Math.max(2, Math.min(window.devicePixelRatio || 1, 3));
    canvas.width = WORLD_WIDTH * dpr;
    canvas.height = WORLD_HEIGHT * dpr;
    canvas.className = "sim-canvas";
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "Particle simulation");
    stageRef.current.appendChild(canvas);

    // No OffscreenCanvas: the message comes from `offscreenSupported`.
    if (typeof canvas.transferControlToOffscreen !== "function") return () => canvas.remove();

    const worker = new Worker(new URL("../lib/simulation.worker.js", import.meta.url), {
      type: "module",
    });
    workerRef.current = worker;
    let lastSeeds = 0; // black hole seeds in the last stats message
    worker.onmessage = ({ data }) => {
      if (data.type === "ready") {
        setBackend((b) => ({ ...b, renderer: data.renderer, gpuForces: data.gpuForces }));
      } else if (data.type === "started") {
        setBackend((b) => ({ ...b, gpuInUse: data.gpu }));
        setRunInfo((r) => ({ ...r, nmax: data.nmax }));
      } else if (data.type === "view") {
        setZoom(data.zoom);
      } else if (data.type === "stats") {
        setStats(data);
        const seeds = data.events?.seed || 0;
        if (seeds && seeds !== lastSeeds) {
          setNotice("A black hole seed formed in the central starburst. Watch it feed and grow.");
          clearTimeout(noticeTimer.current);
          noticeTimer.current = setTimeout(() => setNotice(null), 7000);
        }
        lastSeeds = seeds;
      }
    };
    worker.onerror = (event) => setWorkerError(`Simulation error: ${event.message}`);

    // View gestures. One pointer drags (pans) the view; two fingers pinch
    // to zoom around their midpoint (and pan with it); the mouse wheel zooms
    // around the cursor; double-click recentres. Positions are sent in world
    // pixels at zoom 1; the view itself lives in the worker.
    // The world size shown at zoom 1 follows the frame's shape: 600 world
    // px tall, as wide as the frame's aspect ratio (800 for the normal 4:3
    // frame, wider when maximized). The canvas is drawn at ≥2x its CSS size.
    const viewSize = { w: WORLD_WIDTH, h: WORLD_HEIGHT };
    const resizeObserver = new ResizeObserver(() => {
      const r = canvas.getBoundingClientRect();
      if (!r.width || !r.height) return;
      const ratio = Math.max(2, Math.min(window.devicePixelRatio || 1, 3));
      viewSize.h = WORLD_HEIGHT;
      viewSize.w = (WORLD_HEIGHT * r.width) / r.height;
      worker.postMessage({
        type: "resize",
        pixelWidth: Math.min(4096, Math.round(r.width * ratio)),
        pixelHeight: Math.min(4096, Math.round(r.height * ratio)),
        viewWidth: viewSize.w,
        viewHeight: viewSize.h,
      });
    });
    const toWorld = (e) => {
      const r = canvas.getBoundingClientRect();
      const k = viewSize.w / r.width;
      return { x: (e.clientX - r.left) * k, y: (e.clientY - r.top) * k };
    };
    const pointers = new Map();
    let pinch = null;
    // In 3D a one-pointer drag rotates the camera; shift-drag, a right or
    // middle-button drag, or two fingers pan instead.
    let panOnly = false;
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    const pinchState = () => {
      const [a, b] = [...pointers.values()];
      return {
        mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 },
        dist: Math.hypot(a.x - b.x, a.y - b.y),
      };
    };
    canvas.addEventListener("pointerdown", (e) => {
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch {
        // pointer already gone
      }
      pointers.set(e.pointerId, toWorld(e));
      tap = { x: e.clientX, y: e.clientY, t: performance.now() };
      panOnly = e.shiftKey || e.button === 1 || e.button === 2;
      canvas.classList.add("dragging");
      if (pointers.size === 2) pinch = pinchState();
    });
    canvas.addEventListener("pointermove", (e) => {
      const last = pointers.get(e.pointerId);
      if (!last) return;
      const p = toWorld(e);
      pointers.set(e.pointerId, p);
      if (pointers.size >= 2 && pinch) {
        const now = pinchState();
        if (pinch.dist > 0 && now.dist > 0) {
          worker.postMessage({
            type: "zoom",
            factor: now.dist / pinch.dist,
            sx: now.mid.x,
            sy: now.mid.y,
          });
        }
        worker.postMessage({
          type: "pan",
          dx: pinch.mid.x - now.mid.x,
          dy: pinch.mid.y - now.mid.y,
          rotate: false,
        });
        pinch = now;
      } else if (pointers.size === 1) {
        worker.postMessage({ type: "pan", dx: last.x - p.x, dy: last.y - p.y, rotate: !panOnly });
      }
    });
    // A short touch or click without dragging is a tap (shows the controls
    // in fullscreen).
    let tap = null;
    const endPointer = (e) => {
      if (
        tap &&
        pointers.size === 1 &&
        Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 8 &&
        performance.now() - tap.t < 350
      ) {
        onCanvasTap();
      }
      tap = null;
      pointers.delete(e.pointerId);
      pinch = pointers.size === 2 ? pinchState() : null;
      if (!pointers.size) canvas.classList.remove("dragging");
    };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", endPointer);
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const p = toWorld(e);
        worker.postMessage({
          type: "zoom",
          factor: Math.exp(-e.deltaY * 0.0015),
          sx: p.x,
          sy: p.y,
        });
      },
      { passive: false },
    );
    canvas.addEventListener("dblclick", () => worker.postMessage({ type: "center" }));

    const offscreen = canvas.transferControlToOffscreen();
    worker.postMessage({ type: "init", canvas: offscreen, dpr }, [offscreen]);
    resizeObserver.observe(canvas);

    return () => {
      resizeObserver.disconnect();
      worker.terminate();
      workerRef.current = null;
      canvas.remove();
    };
  }, []);

  const send = (message) => workerRef.current?.postMessage(message);

  // Esc closes the drawers.
  useEffect(() => {
    const onKey = (e) => {
      if (e.key !== "Escape") return;
      setSetupOpen(false);
      setChartsOpen(false);
      setMaximized(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const isSetup = phase === "setup";
  const update = (key, value) =>
    setStored((s) => ({ ...s, [mode]: { ...withDefaults(settings, s[mode]), [key]: value } }));
  const updateNested = (group, key, value) =>
    setStored((s) => {
      const current = withDefaults(settings, s[mode]);
      return { ...s, [mode]: { ...current, [group]: { ...current[group], [key]: value } } };
    });
  const updatePlayback = (key, value) => {
    const next = { ...playback, [key]: value };
    setPlayback(next);
    send({ type: "playback", playback: next });
  };

  const reset = () => {
    send({ type: "reset" });
    setStats(EMPTY_STATS);
    setRunInfo(null);
    setPhase("setup");
    setSetupOpen(true);
  };
  const switchMode = (next) => {
    if (next === mode) return;
    if (!isSetup) reset();
    setMode(next);
    setPlayback((p) => ({ ...p, speed: MODE_SPEED[next] ?? 1 }));
  };
  const start = () => {
    send({ type: "start", mode, settings, playback });
    setRunInfo({ mode, settings });
    setPhase("running");
    // Make room for the simulation: the setup slides away, and the charts
    // slide in where there's space beside the canvas for them.
    setSetupOpen(false);
    if (window.innerWidth >= 1400) setChartsOpen(true);
  };
  const restart = () => {
    send({ type: "restart" });
    setPhase("running");
  };
  const togglePause = () => {
    send({ type: phase === "running" ? "pause" : "resume" });
    setPhase(phase === "running" ? "paused" : "running");
  };

  // While setting up, show the initial conditions in the frame (rebuilt a
  // moment after each change), so the frame is never an empty black box.
  const settingsKey = JSON.stringify(settings);
  useEffect(() => {
    if (phase !== "setup" || !backend) return;
    const t = setTimeout(
      () => send({ type: "preview", mode, settings: JSON.parse(settingsKey), playback }),
      250,
    );
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, settingsKey, phase, backend]);

  const selectedTypes = Object.values(settings.chargeTypes || {}).filter(Boolean).length;
  const canStart =
    !!backend &&
    (mode === "atomic"
      ? settings.numberOfNuclei > 0
      : mode === "gravity"
        ? settings.numberOfStars > 1
        : mode === "galaxy" || mode === "tidal" || mode === "rings"
          ? settings.numberOfParticles > 1
          : settings.numberOfParticles > 0 && selectedTypes > 0);

  const activeSettings = runInfo?.settings || settings;
  const hasRadiation = mode === "classical" || mode === "atomic";
  const radiationOn = hasRadiation && (activeSettings.radiation || "off") !== "off";

  const statusLine = (
    <div className="stats">
      <span>
        <strong>{phase}</strong>
      </span>
      <span>Frames: {stats.frames}</span>
      {phase === "running" && stats.fps > 0 && <span>FPS: {stats.fps}</span>}
      {!isSetup && <span>Physics: {stats.physicsMs.toFixed(1)} ms</span>}
      {!isSetup && stats.simSpeed < 0.98 && (
        <span
          className="warn"
          title="Tight orbits need tiny time steps. Instead of losing accuracy, each frame advances less simulated time."
        >
          Slow motion: {stats.simSpeed.toFixed(2)}×
        </span>
      )}
      {stats.energyError !== null && (
        <span title="Error in total energy (kinetic + potential + internal + radiated + ejected) since the start, relative to the kinetic energy. Collisions, level jumps, radiation and mass loss are all accounted, so this measures only the integrator.">
          Energy error: {stats.energyError.toFixed(2)}%
        </span>
      )}
      {!isSetup && radiationOn && <span>Radiated: {stats.radiatedEV?.toFixed(1)} eV</span>}
      {!isSetup && mode === "gravity" && stats.frameMyr > 0 && (
        <span title="Simulated time, and the same in initial crossing times (the time a star takes to cross the cluster).">
          Time: {(stats.simTime * stats.frameMyr).toFixed(2)} Myr (
          {(stats.simTime / 150).toFixed(1)} t<sub>cross</sub>)
        </span>
      )}
      {!isSetup && mode === "rings" && stats.frameSeconds > 0 && (
        <span title="Simulated time, and in orbits at the Roche limit.">
          Time: {formatDuration(stats.simTime * stats.frameSeconds)} (
          {(stats.simTime / stats.rochePeriod).toFixed(1)} orbits)
        </span>
      )}
      {!isSetup && mode === "tidal" && stats.charts?.separation != null && (
        <span title="Simulated time, and the distance between the two galaxies' centres.">
          Time: {formatMyr(stats.simTime)} · apart: {stats.charts.separation.toFixed(1)} kpc
        </span>
      )}
      {!isSetup && mode === "galaxy" && stats.period > 0 && (
        <span title="Simulated time, and how many turns the galaxy has made at 8 kpc from its centre (the Sun's distance).">
          Time: {formatMyr(stats.simTime * stats.frameMyr)} (
          {(stats.simTime / stats.period).toFixed(1)} turns)
        </span>
      )}
    </div>
  );

  const backendNote = backend && (
    <p className="hint backend">
      Forces:{" "}
      {!isSetup && backend.gpuInUse === false
        ? "CPU (small system)"
        : backend.gpuForces
          ? "GPU"
          : "CPU (no GPU float support)"}{" "}
      · Rendering: {backend.renderer === "webgl" ? "WebGL" : "2D canvas"}
    </p>
  );

  return (
    <div
      className={
        maximized ? (chromeVisible ? "app maximized" : "app maximized chrome-hidden") : "app"
      }
      onMouseMove={maximized ? showChrome : undefined}
    >
      <header className="topbar">
        {/* Setup sits at the left, next to the drawer it opens (and Charts
            at the right, next to its own). */}
        <button
          type="button"
          className={setupOpen ? "drawer-toggle active" : "drawer-toggle"}
          aria-expanded={setupOpen}
          aria-controls="setup-drawer"
          onClick={() => setSetupOpen((o) => !o)}
        >
          <Icon name="setup" size={18} />
          <span className="label">Setup</span>
        </button>
        <div className="tabs" role="tablist" aria-label="Model">
          {Object.entries(MODES).map(([key, m]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={mode === key}
              className={mode === key ? "tab active" : "tab"}
              onClick={() => switchMode(key)}
            >
              <span className="tab-icon">
                <Icon name={key} size={22} />
              </span>
              <span className="tab-text">
                <span className="long">{m.label}</span>
                <span className="short">{m.short}</span>
                <span className="tagline">{m.tagline}</span>
              </span>
            </button>
          ))}
        </div>
        <h1>Many Particles Simulation</h1>
        <button
          type="button"
          className={chartsOpen ? "drawer-toggle active" : "drawer-toggle"}
          aria-expanded={chartsOpen}
          aria-controls="charts-drawer"
          onClick={() => setChartsOpen((o) => !o)}
        >
          <Icon name="charts" size={18} />
          <span className="label">Charts</span>
        </button>
      </header>

      <main
        className="stage"
        style={{
          "--left": setupOpen ? "var(--drawer-left)" : "0px",
          "--right": chartsOpen ? "var(--drawer-right)" : "0px",
        }}
      >
        <div className="controls">
          {isSetup ? (
            <>
              <button className="primary" onClick={start} disabled={!canStart}>
                ▶︎ Start simulation
              </button>
              <span className="hint">Set the initial conditions in Setup, then press Start.</span>
            </>
          ) : (
            <>
              <button className="primary" onClick={togglePause}>
                {phase === "running" ? "⏸︎ Pause" : "▶︎ Resume"}
              </button>
              <button onClick={() => send({ type: "step" })} disabled={phase === "running"}>
                ⏭︎ Step
              </button>
              <button onClick={restart}>↺︎ Restart</button>
              <button onClick={reset}>New setup</button>
            </>
          )}
        </div>

        <div className="canvas-holder">
          {/* The canvas is inserted here imperatively (see the effect above). */}
          <div ref={stageRef} className="canvas-slot" />
          {notice && !isSetup && (
            <div className="notice" role="status">
              {notice}
            </div>
          )}
          {isSetup && backend && (
            <div className="intro-card">
              <strong>{MODES[mode].intro.title}</strong>
              <p>{MODES[mode].intro.text}</p>
              <p className="intro-tip">{MODES[mode].intro.tip}</p>
            </div>
          )}
          {!isSetup && (
            <div className="view-controls" role="group" aria-label="View">
              {mode === "rings" && (
                <button
                  type="button"
                  onClick={() => send({ type: "nudge" })}
                  title="Slow the biggest body by 8%: its orbit turns eccentric and dips closer to the planet at every pass"
                >
                  Nudge inward
                </button>
              )}
              {mode === "tidal" && (
                <button
                  type="button"
                  className={playback.originColors ? "active" : ""}
                  aria-pressed={!!playback.originColors}
                  onClick={() => updatePlayback("originColors", !playback.originColors)}
                  title="Colour every star by the galaxy it started in (blue: first, orange: second), to see who ends up where"
                >
                  Origin colours
                </button>
              )}
              {mode === "galaxy" && (
                <>
                  <button
                    type="button"
                    className={playback.velocityMap ? "active" : ""}
                    aria-pressed={!!playback.velocityMap}
                    onClick={() => updatePlayback("velocityMap", !playback.velocityMap)}
                    title="Colour the galaxy by its speed along your line of sight: blue coming towards you, red moving away (a velocity map, as astronomers measure rotation)"
                  >
                    Rotation map
                  </button>
                  {runInfo?.settings?.darkMatter && (
                    <button
                      type="button"
                      className={stats.darkMatter ? "active" : ""}
                      aria-pressed={!!stats.darkMatter}
                      onClick={() => send({ type: "halo", enabled: !stats.darkMatter })}
                      title="Switch the dark matter halo off (or back on) while the galaxy runs"
                    >
                      Dark matter {stats.darkMatter ? "on" : "off"}
                    </button>
                  )}
                </>
              )}
              <button
                type="button"
                aria-label="Zoom out"
                onClick={() => send({ type: "zoom", factor: 1 / 1.5, center: true })}
              >
                −
              </button>
              <button
                type="button"
                className="zoom-level"
                title="Zoom level: click to go back to 1× (also: mouse wheel, or pinch on touchscreens)"
                onClick={() => send({ type: "resetZoom" })}
              >
                {zoom < 10 ? zoom.toFixed(1) : Math.round(zoom)}×
              </button>
              <button
                type="button"
                aria-label="Zoom in"
                onClick={() => send({ type: "zoom", factor: 1.5, center: true })}
              >
                +
              </button>
              <button
                type="button"
                onClick={() => send({ type: "center" })}
                title={
                  mode === "gravity"
                    ? "Centre the view on the cluster's centre of mass (or double-click the frame). Drag the frame to look around."
                    : "Centre the view on the box (or double-click the frame). Drag the frame to look around."
                }
              >
                ⌖︎<span className="label"> Center</span>
              </button>
              <button
                type="button"
                onClick={toggleMaximized}
                aria-pressed={maximized}
                title={
                  maximized
                    ? "Back to the normal layout (Esc)"
                    : "Fill the screen with the simulation"
                }
              >
                {maximized ? "⤡︎" : "⤢︎"}
              </button>
              {maximized && (
                <button
                  type="button"
                  className={chartsOpen ? "active" : ""}
                  onClick={() => setChartsOpen((o) => !o)}
                  title="Show or hide the charts"
                >
                  <Icon name="charts" size={16} />
                </button>
              )}
            </div>
          )}
        </div>

        {error && <p className="error">{error}</p>}

        <Legend
          mode={mode}
          velocityMap={!!playback.velocityMap}
          originColors={!!playback.originColors}
          zoom={zoom}
          nmax={runInfo?.nmax ?? (mode === "atomic" ? maxLevelFor(settings.numberOfNuclei) : 0)}
          settings={activeSettings}
        />
        {statusLine}
        {!isSetup && mode === "galaxy" && stats.charts?.curve && (
          <p className="hint events">
            {stats.charts.particles.toLocaleString()} particles (stars and gas), each ≈{" "}
            {formatSolarMasses((activeSettings.discMass * 1e10) / stats.charts.particles)} · dark
            matter {stats.darkMatter ? "on" : "off"}
            {stats.charts.outside > 0 &&
              ` · ${stats.charts.outside.toLocaleString()} beyond the view`}
          </p>
        )}
        {!isSetup && mode === "rings" && stats.charts?.shares && (
          <p className="hint events">
            Biggest body {(100 * stats.charts.shares.biggest).toFixed(0)}% · other moonlets{" "}
            {(100 * stats.charts.shares.moonlets).toFixed(0)}% ({stats.charts.moonlets}) · ring{" "}
            {(100 * stats.charts.shares.ring).toFixed(0)}%
            {stats.charts.shares.escaped > 0.005 &&
              ` · escaping ${(100 * stats.charts.shares.escaped).toFixed(0)}%`}{" "}
            · fell on the planet {(100 * stats.charts.shares.planet).toFixed(0)}% of the grains
          </p>
        )}
        {!isSetup && mode === "tidal" && stats.charts?.stars > 0 && (
          <p className="hint events">
            {stats.charts.stars.toLocaleString()} tracer stars · in tails and bridges{" "}
            {(100 * stats.charts.tails).toFixed(0)}%
            {stats.charts.captured > 0 &&
              ` · captured by the other galaxy ${(100 * stats.charts.captured).toFixed(0)}%`}
          </p>
        )}
        {!isSetup && mode === "gravity" && stats.charts && (
          <p className="hint events">
            Stars {stats.charts.stars.toLocaleString()}
            {stats.charts.outside > 0 &&
              ` (${stats.charts.outside.toLocaleString()} beyond the view)`}{" "}
            · mergers {stats.events.merger.toLocaleString()} · collision heat{" "}
            {(stats.heatFraction * 100).toFixed(1)}% of the initial energy
          </p>
        )}
        {!isSetup && mode === "atomic" && stats.events && (
          <p className="hint events">
            Excitations {stats.events.excitation.toLocaleString()} · de-excitations{" "}
            {stats.events.deexcitation.toLocaleString()} · ionizations{" "}
            {stats.events.ionization.toLocaleString()} · recombinations{" "}
            {stats.events.recombination.toLocaleString()}
            {radiationOn && ` · photons ${stats.events.emission.toLocaleString()}`}
          </p>
        )}
      </main>

      <aside
        id="setup-drawer"
        ref={sheetRef}
        className={setupOpen ? "drawer left open" : "drawer left"}
        aria-label="Setup"
        style={sheetStyle}
      >
        {/* Phones: the setup is a bottom sheet. This handle peeks above the
            bottom bar when it's closed; drag it up or down, or tap it. */}
        <div
          className="sheet-handle"
          role="button"
          tabIndex={isPhone ? 0 : -1}
          aria-label={setupOpen ? "Close setup" : "Open setup"}
          aria-expanded={setupOpen}
          onPointerDown={onSheetPointerDown}
          onPointerMove={onSheetPointerMove}
          onPointerUp={onSheetPointerUp}
          onPointerCancel={onSheetPointerUp}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              setSetupOpen((o) => !o);
            }
          }}
        >
          <span className="grip" />
          {!setupOpen && <span className="sheet-label">Setup</span>}
        </div>

        <div className="drawer-content" inert={!setupOpen}>
          <p className="mode-summary">{MODES[mode].summary}</p>

          <Section title="Initial conditions" defaultOpen>
            <fieldset disabled={!isSetup}>
              {mode === "classical" ? (
                <ClassicalSetup
                  settings={settings}
                  update={update}
                  updateNested={updateNested}
                  selectedTypes={selectedTypes}
                />
              ) : mode === "atomic" ? (
                <AtomicSetup settings={settings} update={update} />
              ) : mode === "galaxy" ? (
                <GalaxySetup settings={settings} update={update} />
              ) : mode === "tidal" ? (
                <TidalSetup settings={settings} update={update} />
              ) : mode === "rings" ? (
                <RingsSetup settings={settings} update={update} />
              ) : (
                <GravitySetup settings={settings} update={update} />
              )}
              {hasRadiation && (
                <Select
                  label="Radiation"
                  options={RADIATION_LEVELS}
                  value={settings.radiation}
                  onChange={(v) => update("radiation", v)}
                  hint={
                    mode === "atomic"
                      ? "Excited atoms emit photons at hydrogen's real rates. Rates grow as 1/c³, so a smaller c shows it within seconds."
                      : "Accelerated charges radiate (Larmor). Power grows as 1/c³, so a smaller c shows the effect within seconds."
                  }
                />
              )}
              {mode !== "tidal" && mode !== "rings" && (
                <Select
                  label="Integration accuracy"
                  options={ACCURACY_LEVELS}
                  value={settings.accuracy}
                  onChange={(v) => update("accuracy", v)}
                  hint="Precise takes smaller time steps: lower energy error, slower."
                />
              )}
            </fieldset>
            {!isSetup && (
              <p className="hint">Locked while running. Press New setup to change them.</p>
            )}
          </Section>

          {(mode === "galaxy" || mode === "tidal") && (
            <Section title="Galaxy types: Hubble's tuning fork" defaultOpen>
              <GalaxyFork mode={mode} settings={settings} update={update} canPick={isSetup} />
            </Section>
          )}

          <Section title="Playback">
            <div className="fields">
              <Slider
                label="Simulation speed"
                min={0.1}
                max={10}
                step={0.05}
                value={playback.speed}
                onChange={(v) => updatePlayback("speed", v)}
                format={(v) => `${v}×`}
                hint={
                  mode === "galaxy" || mode === "tidal"
                    ? `About ${Math.round(playback.speed * playback.fps)} million years per second at ${playback.fps} FPS.`
                    : undefined
                }
              />
              <Slider
                label="Max frames per second"
                min={5}
                max={120}
                step={5}
                value={playback.fps}
                onChange={(v) => updatePlayback("fps", v)}
              />
              {mode === "gravity" && (
                <Slider
                  label="Star drawing size"
                  min={0.5}
                  max={10}
                  step={0.5}
                  value={playback.starScale ?? 1}
                  onChange={(v) => updatePlayback("starScale", v)}
                  format={(v) => `${v}×`}
                  hint="Stars collide (and merge) when the discs you see touch, so bigger stars merge more often. Small clusters are drawn bigger automatically."
                />
              )}
            </div>
          </Section>

          <Section title="What this model gets wrong">
            <Limits
              mode={mode}
              charts={stats.charts}
              settings={activeSettings}
              running={!isSetup}
            />
          </Section>

          {backendNote}
        </div>
      </aside>

      <aside
        id="charts-drawer"
        className={
          isPhone && !maximized
            ? "charts-inline"
            : chartsOpen
              ? "drawer right open"
              : "drawer right"
        }
        aria-label="Charts"
        inert={!(isPhone && !maximized) && !chartsOpen}
      >
        <Charts mode={mode} charts={stats.charts} radiationOn={radiationOn} running={!isSetup} />
      </aside>

      <nav className="bottombar" aria-label="Simulation controls">
        <button
          type="button"
          className={setupOpen ? "bar-btn active" : "bar-btn"}
          aria-expanded={setupOpen}
          aria-controls="setup-drawer"
          onClick={() => setSetupOpen((o) => !o)}
        >
          <Icon name="setup" size={20} />
          Setup
        </button>
        {isSetup ? (
          <button className="bar-btn primary wide" onClick={start} disabled={!canStart}>
            <span aria-hidden="true">▶︎</span>Start
          </button>
        ) : (
          <>
            <button className="bar-btn primary" onClick={togglePause}>
              <span aria-hidden="true">{phase === "running" ? "⏸︎" : "▶︎"}</span>
              {phase === "running" ? "Pause" : "Resume"}
            </button>
            <button
              className="bar-btn"
              onClick={() => send({ type: "step" })}
              disabled={phase === "running"}
            >
              <span aria-hidden="true">⏭︎</span>Step
            </button>
            <button className="bar-btn" onClick={restart}>
              <span aria-hidden="true">↺︎</span>Restart
            </button>
            <button className="bar-btn" onClick={reset}>
              <span aria-hidden="true">✎︎</span>New
            </button>
          </>
        )}
      </nav>
    </div>
  );
}

// Collapsible sidebar section.
function Section({ title, defaultOpen = false, children }) {
  return (
    <details className="section" open={defaultOpen || undefined}>
      <summary>{title}</summary>
      <div className="section-body">{children}</div>
    </details>
  );
}

function ClassicalSetup({ settings, update, updateNested, selectedTypes }) {
  const types = classicalTypes(settings);
  const packing =
    (settings.numberOfParticles * Math.PI * settings.particleRadius ** 2) /
    (WORLD_WIDTH * WORLD_HEIGHT);
  const realMasses =
    Math.abs(settings.masses.positive - REAL_MASS_RATIO) < 0.5 && settings.masses.negative === 1;
  return (
    <>
      <NumberField
        label={`Number of particles (max ${MAX_PARTICLES.toLocaleString()})`}
        value={settings.numberOfParticles}
        max={MAX_PARTICLES}
        onChange={(v) => update("numberOfParticles", v)}
      />

      <div className="field">
        <span>Charge types to include</span>
        <div className="toggle-group">
          {Object.entries(CLASSICAL_TYPES).map(([key, type]) => (
            <button
              key={key}
              type="button"
              className={settings.chargeTypes[key] ? "active" : ""}
              onClick={() => updateNested("chargeTypes", key, !settings.chargeTypes[key])}
            >
              <span className="dot" style={{ background: type.color }} />
              {type.label}
            </button>
          ))}
        </div>
        {selectedTypes === 0 && <small className="hint">Pick at least one charge type.</small>}
        <small className="hint">
          Gravity is included at its real strength, kₑe²/(G·mₚ²) ≈{" "}
          {ELECTRIC_TO_GRAVITY.toExponential(2)} times weaker than the electric force, so it has no
          visible effect here. For gravity, see the Star cluster tab.
        </small>
      </div>

      {types.length > 0 && (
        <div className="field">
          <span className="field-row">
            Particle masses
            <button
              type="button"
              className="link"
              disabled={realMasses}
              onClick={() => {
                updateNested("masses", "positive", REAL_MASS_RATIO);
                updateNested("masses", "negative", 1);
                updateNested("masses", "neutral", 1838.68);
              }}
            >
              {realMasses ? "real masses ✓" : "use real masses"}
            </button>
          </span>
          {types.map((key) => (
            <LogSlider
              key={key}
              label={
                <>
                  <span className="dot" style={{ background: CLASSICAL_TYPES[key].color }} />
                  {CLASSICAL_TYPES[key].label}
                </>
              }
              min={1}
              max={200 * REAL_MASS_RATIO}
              value={settings.masses[key]}
              onChange={(v) => updateNested("masses", key, v)}
              format={formatMass}
            />
          ))}
        </div>
      )}

      <Slider
        label="Particle size ε"
        min={0.25}
        max={8}
        step={0.25}
        value={settings.particleRadius}
        onChange={(v) => update("particleRadius", v)}
        format={(v) => `${v} px`}
      />
      <small className="hint">
        Charges are points whose force is smoothed inside ε; neutral particles are hard disks of
        this radius. ε is the only thing that stops a classical atom from collapsing, so its deepest
        binding is kₑe²/ε ≈ {(13.6 / settings.particleRadius).toFixed(1)} eV.
      </small>
      {packing > 0.5 && (
        <small className="hint">
          The box is {Math.round(packing * 100)}% full: some particles may start overlapping.
        </small>
      )}

      <LogSlider
        label="Initial temperature"
        min={0.05}
        max={30}
        value={settings.temperature}
        onChange={(v) => update("temperature", v)}
        format={formatTemperature}
      />
    </>
  );
}

function AtomicSetup({ settings, update }) {
  const nmax = maxLevelFor(settings.numberOfNuclei);
  return (
    <>
      <NumberField
        label={`Hydrogen nuclei (max ${MAX_NUCLEI.toLocaleString()})`}
        value={settings.numberOfNuclei}
        max={MAX_NUCLEI}
        onChange={(v) => update("numberOfNuclei", v)}
      />
      <small className="hint">
        Levels n = 1…{nmax} fit at this density; larger orbits would overlap the neighbours, so they
        merge into the continuum.
      </small>

      <Select
        label="Start as"
        options={{ atoms: { label: "Neutral atoms (n = 1)" }, plasma: { label: "Ionized plasma" } }}
        value={settings.start}
        onChange={(v) => update("start", v)}
      />

      <LogSlider
        label="Initial temperature"
        min={0.05}
        max={30}
        value={settings.temperature}
        onChange={(v) => update("temperature", v)}
        format={formatTemperature}
      />
      <small className="hint">
        Ionizing hydrogen takes 13.6 eV, so atoms only excite in a hot gas (a few eV is already tens
        of thousands of kelvin).
      </small>

      <Select
        label="Proton / electron mass ratio"
        options={Object.fromEntries(MASS_RATIOS.map((r) => [String(r.value), r]))}
        value={String(settings.massRatio)}
        onChange={(v) => update("massRatio", Number(v))}
        hint="Electrons move √ratio times faster than protons. A smaller ratio runs much faster and keeps the physics qualitatively the same (a standard plasma-simulation trick)."
      />
    </>
  );
}

// Hubble's tuning fork, marking the types in use; clicking a type picks it
// (Galaxy tab: its type; Tidal tails: the first galaxy's type).
const SHAPE_CODE = { disc: "Sb", spiral: "Sc", barred: "SBb", lenticular: "S0", elliptical: "E3" };
const CODE_SHAPE = (code) =>
  code.startsWith("SB")
    ? "barred"
    : code.startsWith("E")
      ? "elliptical"
      : { S0: "lenticular", Sa: "disc", Sb: "disc", Sc: "spiral" }[code];
const typeCode = (t) => (t === "E" ? "E3" : t);
const CODE_TYPE = (code) =>
  code.startsWith("SB") ? null : code.startsWith("E") ? "E" : code in GALAXY_TYPES ? code : null;

function GalaxyFork({ mode, settings, update, canPick }) {
  if (mode === "galaxy") {
    return (
      <HubbleFork
        marks={{ [SHAPE_CODE[settings.type] || "Sb"]: true }}
        onPick={
          canPick
            ? (code, test) =>
                test ? !!CODE_SHAPE(code) : pickGalaxyShape(CODE_SHAPE(code), settings, update)
            : null
        }
        caption="Hubble sorted galaxies from round ellipticals (E0) to flat ones (E6), lenticulars (S0), then spirals with ever smaller bulges and looser arms (Sa → Sc), with or without a bar (SB). The shape doesn't tell the age: it reflects how the galaxy formed and what happened to it since. Click a shape to build it (Sa and Sb: the calm disc; irregulars: try the Tidal tails tab)."
      />
    );
  }
  const a = typeCode(settings.firstType);
  const b = typeCode(settings.secondType);
  return (
    <HubbleFork
      marks={a === b ? { [a]: "both" } : { [a]: "first", [b]: "second" }}
      onPick={
        canPick
          ? (code, test) => (test ? !!CODE_TYPE(code) : update("firstType", CODE_TYPE(code)))
          : null
      }
      caption="Blue ring: the first galaxy; orange: the second. Click a shape to give it to the first galaxy. Bars don't form here (the stars don't pull on each other); collisions of disc galaxies tend to leave an elliptical behind."
    />
  );
}

function RingsSetup({ settings, update }) {
  const planet = PLANETS[settings.planet] || PLANETS.saturn;
  const moon = MOONS[settings.moon] || MOONS.ice;
  const scenario = SCENARIOS[settings.scenario] || SCENARIOS.inside;
  const roche = rocheLimit(planet, moon) / PLANET_RADIUS;
  const rigid = rigidRocheLimit(planet, moon) / PLANET_RADIUS;
  return (
    <>
      <Select
        label="Start with"
        options={SCENARIOS}
        value={settings.scenario}
        onChange={(v) => {
          update("scenario", v);
          update("distance", SCENARIOS[v].distance);
          // Some starts come with their own planet, moon and decay; the
          // others switch tidal decay off, so each start shows its story.
          update("decay", "off");
          for (const [key, value] of Object.entries(SCENARIOS[v].suggest || {})) update(key, value);
        }}
        hint={scenario.hint}
      />
      <Select
        label="Planet"
        options={PLANETS}
        value={settings.planet}
        onChange={(v) => update("planet", v)}
      />
      <Select
        label="Moon made of"
        options={MOONS}
        value={settings.moon}
        onChange={(v) => update("moon", v)}
        hint={`Roche limits: ${roche.toFixed(2)} planet radii for a fluid moon (2.44 × (planet density / moon density)^⅓, red), ${rigid.toFixed(2)} for a rigid one (1.44 ×, orange). A pile of grains breaks somewhere in between. A denser moon can come closer.`}
      />
      {settings.scenario !== "ring" && (
        <Slider
          label={settings.scenario === "comet" ? "Comet's closest approach" : "Moon's distance"}
          min={0.5}
          max={2}
          step={0.05}
          value={settings.distance}
          onChange={(v) => update("distance", v)}
          format={(v) => `${v.toFixed(2)} × Roche limit (${(v * roche).toFixed(2)} planet radii)`}
          hint={
            settings.scenario === "comet"
              ? "Inside 1 the comet is torn apart as it swings by; further out it only gets stretched. (Never closer than 1.25 planet radii: it would hit the planet.)"
              : "Below 1 the planet's tide wins; above it, the moon's own gravity."
          }
        />
      )}
      {settings.scenario !== "comet" && settings.scenario !== "ring" && (
        <Select
          label="Tidal decay"
          options={{
            off: { label: "Off: the orbit stays put" },
            slow: { label: "Slow" },
            fast: { label: "Fast" },
          }}
          value={settings.decay || "off"}
          onChange={(v) => update("decay", v)}
          hint="A moon raises tides on its planet; when it orbits faster than the planet spins, the tidal bulge lags behind and drags it inwards (Phobos is sinking towards Mars this way). Sped up here by many millions of times; stronger for big moons and close in, so loose ring grains don't feel it."
        />
      )}
      <NumberField
        label={`Grains (max ${MAX_GRAINS.toLocaleString()})`}
        value={settings.numberOfParticles}
        max={MAX_GRAINS}
        onChange={(v) => update("numberOfParticles", v)}
      />
      <small className="hint">
        Each grain is a boulder or a clump of ice; real ring particles are centimetres to metres
        across, and there are trillions.
      </small>
      <Slider
        label="Bounciness of collisions"
        min={0.1}
        max={0.9}
        step={0.05}
        value={settings.restitution}
        onChange={(v) => update("restitution", v)}
        format={(v) => `${Math.round(v * 100)}% of the speed kept`}
        hint="Icy ring particles lose most of their speed in a collision (Bridges et al. measured ~30–60% kept at ring speeds). Bouncier grains stay stirred up and clump less."
      />
    </>
  );
}

// Encounter setup: each galaxy's type (and the second one's size), which
// way each disc turns, then the path. Turning only applies to galaxies with
// a disc (an elliptical has none).
const GAS_HINT =
  "Ellipticals and lenticulars bring no gas (a “dry” merger); spirals and irregulars bring gas that the encounter squeezes into new stars (a “wet” merger).";
const SPIN_HINT =
  "Toomre's key result: a disc turning the same way as the orbit is torn into long tails (its stars move along with the passing galaxy and feel its pull for longer); one turning against it barely is.";

function TidalSetup({ settings, update }) {
  const hasDisc = (t) => t !== "E";
  const path = PATHS[settings.path] || PATHS.pass;
  return (
    <>
      <h3 className="field-group">First galaxy</h3>
      <Select
        label="Type"
        options={GALAXY_TYPES}
        value={settings.firstType}
        onChange={(v) => update("firstType", v)}
      />
      {hasDisc(settings.firstType) && (
        <Select
          label="Its disc turns"
          options={SPINS}
          value={settings.firstSpin}
          onChange={(v) => update("firstSpin", v)}
        />
      )}

      <h3 className="field-group">Second galaxy</h3>
      <Select
        label="Type"
        options={GALAXY_TYPES}
        value={settings.secondType}
        onChange={(v) => update("secondType", v)}
      />
      <Select
        label="Size"
        options={SIZES}
        value={settings.secondSize}
        onChange={(v) => update("secondSize", v)}
      />
      {hasDisc(settings.secondType) && (
        <Select
          label="Its disc turns"
          options={SPINS}
          value={settings.secondSpin}
          onChange={(v) => update("secondSpin", v)}
          hint={SPIN_HINT}
        />
      )}
      <small className="hint">{GAS_HINT}</small>

      <h3 className="field-group">The encounter</h3>
      <Select
        label="Path"
        options={PATHS}
        value={settings.path}
        onChange={(v) => update("path", v)}
        hint={path.hint}
      />
      {settings.path !== "headOn" && (
        <Slider
          label="Closest approach"
          min={2}
          max={40}
          step={1}
          value={settings.pericentre}
          onChange={(v) => update("pericentre", v)}
          format={(v) => `${v} kpc`}
          hint="A big disc is 11 kpc across its radius. Close passes tear long tails, and the galaxies merge sooner; distant ones only raise gentle arms."
        />
      )}
      <Select
        label="Halo friction"
        options={{
          yes: { label: "On: the galaxies can merge" },
          no: { label: "Off: they pass and part forever" },
        }}
        value={settings.friction ? "yes" : "no"}
        onChange={(v) => update("friction", v === "yes")}
        hint="Real galaxies sit in huge dark matter halos that soak up their orbital energy when they overlap (dynamical friction), so after a pass or two they fall together and merge. Off, you see the bare tidal effect of Toomre's original model."
      />
      <Select
        label="Disc stars pull on each other"
        options={{
          no: { label: "No: fast, many stars (Toomre's model)" },
          yes: { label: "Yes: arms and bars can grow (slower)" },
        }}
        value={settings.selfGravity ? "yes" : "no"}
        onChange={(v) => {
          update("selfGravity", v === "yes");
          if (v === "yes" && settings.numberOfParticles > MAX_SELF_GRAVITY_STARS)
            update("numberOfParticles", 8000);
        }}
        hint={
          settings.selfGravity
            ? "The discs carry their own mass, as real ones do: their gravity turns small ripples into spiral arms, and a passing galaxy can raise a bar or two grand arms (as the Whirlpool's companion is thought to have done). The discs are denser towards the middle, like real ones. Costly: needs a GPU, at most 10,000 stars."
            : "Each star feels the two galaxies but not the other stars (Toomre & Toomre's model): cheap, so many stars and fine tails, but the discs can't grow arms or bars of their own."
        }
      />
      <NumberField
        label={`Stars (max ${(settings.selfGravity ? MAX_SELF_GRAVITY_STARS : MAX_TIDAL_STARS).toLocaleString()})`}
        value={settings.numberOfParticles}
        max={settings.selfGravity ? MAX_SELF_GRAVITY_STARS : MAX_TIDAL_STARS}
        onChange={(v) => update("numberOfParticles", v)}
      />
    </>
  );
}

// Galaxy tab: pick a type; ellipticals and lenticulars come without gas, and
// arms and bars need enough particles to grow.
function pickGalaxyShape(v, settings, update) {
  update("type", v);
  // Ellipticals and lenticulars have (almost) no gas, and a bar grows
  // fastest (and cheapest) in stars alone; spiral arms show mostly in gas
  // and the young stars it forms there.
  if (v === "spiral") update("gas", "disc");
  else if (v !== "disc") update("gas", "none");
  if ((v === "spiral" || v === "barred") && settings.numberOfParticles < 8000)
    update("numberOfParticles", 8000);
}

function GalaxySetup({ settings, update }) {
  const shape = GALAXY_SHAPES[settings.type] || GALAXY_SHAPES.disc;
  return (
    <>
      <Select
        label="Type"
        options={GALAXY_SHAPES}
        value={settings.type}
        onChange={(v) => pickGalaxyShape(v, settings, update)}
        hint={shape.hint}
      />
      <NumberField
        label={`Particles (max ${MAX_GALAXY_PARTICLES.toLocaleString()})`}
        value={settings.numberOfParticles}
        max={MAX_GALAXY_PARTICLES}
        onChange={(v) => update("numberOfParticles", v)}
      />
      <small className="hint">
        Each particle stands for a whole population of stars (millions of suns), not a single star:
        a real galaxy has ~10¹¹ stars.
      </small>
      <Slider
        label="Visible mass of the disc"
        min={1}
        max={20}
        step={1}
        value={settings.discMass}
        onChange={(v) => update("discMass", v)}
        format={(v) => `${v} × 10¹⁰ M☉`}
        hint="The Milky Way's disc has about 5 × 10¹⁰ M☉ of stars."
      />
      <Select
        label="Gas"
        options={{
          none: { label: "None (stars only)" },
          disc: { label: "A gas disc (20% of the mass)" },
          cloud: { label: "Forming galaxy: a hot gas cloud" },
        }}
        value={settings.gas}
        onChange={(v) => update("gas", v)}
        hint={
          settings.gas === "cloud"
            ? "No stars yet: a hot (10⁶ K), slowly rotating cloud of gas. It radiates its heat away, sinks into a spinning disc and starts forming stars, which is how disc galaxies formed."
            : settings.gas === "disc"
              ? "Cool gas in the disc: where it gathers densely enough it forms new (blue) stars, and their supernovae heat it back up."
              : "Only star particles: no new stars form."
        }
      />
      <Select
        label="Central black hole"
        options={{
          none: { label: "None (one may form)" },
          seed: { label: "A seed of 10⁶ M☉" },
          massive: { label: "Supermassive: 10⁸ M☉" },
        }}
        value={settings.blackHole}
        onChange={(v) => update("blackHole", v)}
        hint={
          settings.gas === "none"
            ? "With no gas it can only pull: black holes grow and shine by swallowing gas."
            : settings.blackHole === "none"
              ? "None at the start, but if a dense starburst crowds young stars into the centre, a 10⁶ M☉ seed forms there (as dense young star clusters are thought to make them), then grows by swallowing gas."
              : "It swallows gas that falls near it, shines (an active galactic nucleus, with jets when bright) and heats the gas around it, which can shut down star formation in the centre."
        }
      />
      <Select
        label="Dark matter halo"
        options={{
          yes: { label: "Yes (10¹² M☉, like the Milky Way)" },
          no: { label: "No: visible matter only" },
        }}
        value={settings.darkMatter ? "yes" : "no"}
        onChange={(v) => update("darkMatter", v === "yes")}
        hint={
          settings.darkMatter
            ? "The disc starts spinning as fast as real galaxies do, held by visible and dark matter together. You can switch the halo off during the run."
            : "The disc starts spinning only as fast as its own visible mass can hold: its rotation curve falls with distance, unlike real galaxies."
        }
      />
    </>
  );
}

function GravitySetup({ settings, update }) {
  const exaggeration = Math.round(settings.starSize * STAR_EXAGGERATION);
  return (
    <>
      <NumberField
        label={`Number of stars (max ${MAX_STARS.toLocaleString()})`}
        value={settings.numberOfStars}
        max={MAX_STARS}
        onChange={(v) => update("numberOfStars", v)}
      />

      <Select
        label="Space"
        options={{
          "3d": { label: "3D (real space)" },
          "2d": { label: "2D (a flat disc)" },
        }}
        value={settings.space}
        onChange={(v) => update("space", v)}
        hint={
          settings.space === "3d"
            ? "Stars move in three dimensions, as in real clusters. Drag the frame to rotate the camera; shift-drag or two fingers to pan."
            : "Stars move in a plane: a flat disc with 3D gravity. It relaxes faster and collides more than a real cluster."
        }
      />
      <Select
        label="Starting structure"
        options={STRUCTURES}
        value={settings.structure}
        onChange={(key) => {
          update("structure", key);
          update("virial", STRUCTURES[key].virial);
        }}
        hint={
          settings.structure === "collapse"
            ? "A cold, uniform disc of stars falls in on itself, bounces and settles into a cluster (violent relaxation)."
            : settings.structure === "clumps"
              ? "Small star clumps fall together and merge into one bigger system, the way galaxy nuclei and massive clusters are thought to build up."
              : "A cluster that starts close to equilibrium. Watch it slowly evolve: the core contracts, the heavy stars sink and the halo expands."
        }
      />

      <Slider
        label="Initial virial ratio 2K/|W|"
        min={0}
        max={1.5}
        step={0.05}
        value={settings.virial}
        onChange={(v) => update("virial", v)}
        format={(v) => `${v.toFixed(2)}${v === 1 ? " (equilibrium)" : v < 0.3 ? " (cold)" : ""}`}
      />
      <Slider
        label="Rotation"
        min={0}
        max={0.9}
        step={0.05}
        value={settings.spin}
        onChange={(v) => update("spin", v)}
        format={(v) => (v === 0 ? "none" : `${Math.round(v * 100)}% of circular speed`)}
      />

      <Select
        label="Star masses"
        options={MASS_FUNCTIONS}
        value={settings.masses}
        onChange={(v) => update("masses", v)}
        hint="Salpeter: mostly light stars and a few heavy ones, as in real clusters. Needed for mass segregation and an interesting HR diagram."
      />
      <Select
        label="Stellar evolution"
        options={EVOLUTION_LEVELS}
        value={settings.evolution}
        onChange={(v) => update("evolution", v)}
        hint="Stars age, become giants and die as white dwarfs or neutron stars. Real lifetimes are millions to billions of years, so evolution can run faster than the dynamics."
      />

      <LogSlider
        label="Star size"
        min={0.0001}
        max={0.1}
        value={settings.starSize}
        onChange={(v) => update("starSize", v)}
        format={() => `~${exaggeration.toLocaleString()}× real`}
      />
      <small className="hint">
        Real stars almost never collide. Bigger stars collide (and merge) more often.
      </small>
    </>
  );
}

// Seconds as minutes, hours or days.
const formatDuration = (s) =>
  s < 3600
    ? `${Math.round(s / 60)} min`
    : s < 2 * 86400
      ? `${(s / 3600).toFixed(1)} h`
      : `${(s / 86400).toFixed(1)} days`;

const formatMyr = (myr) =>
  myr >= 1000 ? `${(myr / 1000).toFixed(2)} Gyr` : `${Math.round(myr)} Myr`;
const formatSolarMasses = (m) => {
  const e = Math.floor(Math.log10(m));
  return `${(m / 10 ** e).toFixed(1)} × 10${String(e).replace(/[0-9]/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d])} M☉`;
};

const formatPc = (v) => (v >= 10 ? Math.round(v) : v >= 1 ? v.toFixed(1) : v.toFixed(2));

function Legend({ mode, nmax, settings, zoom = 1, velocityMap = false, originColors = false }) {
  if (mode === "galaxy") {
    return (
      <div className="legend" aria-label="Legend">
        {velocityMap ? (
          <span className="velocity-scale">
            coming towards you <span className="gradient" /> moving away
            <span className="hint"> (±250 km/s)</span>
          </span>
        ) : (
          <>
            <span
              className="legend-ages"
              title="Star particles are whole populations, coloured by age"
            >
              stars:
              <span className="dot" style={{ background: "rgb(166,204,255)" }} />
              young
              <span className="dot" style={{ background: "rgb(255,237,199)" }} />
              middle-aged
              <span className="dot" style={{ background: "rgb(255,153,102)" }} />
              old
            </span>
            {settings.gas && settings.gas !== "none" && (
              <span className="legend-ages" title="Gas glows: brighter where it is denser">
                gas:
                <span className="dot glow" style={{ background: "rgb(115,153,217)" }} />
                cold
                <span className="dot glow" style={{ background: "rgb(255,89,153)" }} />
                lit by young stars
                <span className="dot glow" style={{ background: "rgb(179,153,255)" }} />
                hot
              </span>
            )}
            {((settings.blackHole && settings.blackHole !== "none") ||
              (settings.gas && settings.gas !== "none")) && (
              <span>
                <span
                  className="dot"
                  style={{
                    background: "rgb(255,230,191)",
                    boxShadow: "0 0 6px 2px rgba(255,220,170,0.7)",
                  }}
                />
                black hole · supernovae flash
              </span>
            )}
          </>
        )}
        <span className="hint">
          view {formatPc(80 / zoom)} × {formatPc(60 / zoom)} kpc
        </span>
      </div>
    );
  }
  if (mode === "rings") {
    const moon = MOONS[settings.moon] || MOONS.ice;
    const css = (c, k = 1) => `rgb(${c.map((v) => Math.round(v * 255 * k)).join(",")})`;
    return (
      <div className="legend" aria-label="Legend">
        <span>
          <span className="dot" style={{ background: css(moon.rgb) }} />
          biggest body
        </span>
        <span>
          <span className="dot" style={{ background: "rgb(255,204,115)" }} />
          other moonlets
        </span>
        <span>
          <span className="dot" style={{ background: css(moon.rgb, 0.75) }} />
          loose ring grains
        </span>
        <span>
          <span className="dot" style={{ background: "rgb(230,115,115)" }} />
          Roche limit: fluid
          <span className="dot" style={{ background: "rgb(217,166,89)", marginLeft: 6 }} />
          rigid (rubble breaks in between)
        </span>
        <span title="Balance points of the planet and the biggest body: L1–L3 unstable, L4 and L5 stable">
          <span className="dot" style={{ background: "rgb(255,89,77)" }} />
          L1–L3
          <span className="dot" style={{ background: "rgb(102,255,128)", marginLeft: 6 }} />
          L4, L5
        </span>
      </div>
    );
  }
  if (mode === "tidal") {
    const css = (c) => `rgb(${c.map((v) => Math.round(v * 255)).join(",")})`;
    const gas = [settings.firstType, settings.secondType].some((t) => GALAXY_TYPES[t]?.gas > 0);
    return (
      <div className="legend" aria-label="Legend">
        {originColors ? (
          TIDAL_RGB.map(([inner, outer], k) => (
            <span key={k} className="legend-ages">
              {k === 0 ? "first galaxy:" : "second:"}
              <span className="dot" style={{ background: css(inner) }} />
              inner
              <span className="dot" style={{ background: css(outer) }} />
              outer
            </span>
          ))
        ) : (
          <span className="legend-ages" title="Stars coloured by age">
            stars:
            <span className="dot" style={{ background: "rgb(166,204,255)" }} />
            newborn
            <span className="dot" style={{ background: "rgb(255,237,199)" }} />
            middle-aged
            <span className="dot" style={{ background: "rgb(255,153,102)" }} />
            old
          </span>
        )}
        {gas && !originColors && (
          <span className="legend-ages" title="Gas glows: brighter where it is denser">
            gas:
            <span className="dot glow" style={{ background: "rgb(115,153,217)" }} />
            cold
            <span className="dot glow" style={{ background: "rgb(255,89,153)" }} />
            lit by young stars
          </span>
        )}
        <span>
          <span className="dot glow" style={{ background: "rgb(255,230,191)" }} />
          galaxy centre{gas ? " · supernovae flash" : ""}
        </span>
        <span className="hint">
          view {formatPc(80 / zoom)} × {formatPc(60 / zoom)} kpc
        </span>
      </div>
    );
  }
  if (mode === "gravity") {
    const toCss = (T) =>
      `rgb(${temperatureColor(T)
        .map((c) => Math.round(c * 255))
        .join(",")})`;
    return (
      <div className="legend" aria-label="Legend">
        <span>surface temperature:</span>
        {[3500, 5800, 10000, 25000].map((T) => (
          <span key={T}>
            <span className="dot" style={{ background: toCss(T) }} />
            {T.toLocaleString()} K{T === 5800 ? " (Sun)" : ""}
          </span>
        ))}
        <span>
          <span className="dot" style={{ background: "rgb(140,191,255)" }} />
          white dwarf
        </span>
        <span>
          <span className="dot" style={{ background: "rgb(158,158,168)" }} />
          neutron star
        </span>
        <span>
          <span className="dot ring" />
          black hole
        </span>
        <span className="hint">
          view {formatPc(8 / zoom)} × {formatPc(6 / zoom)} pc
        </span>
      </div>
    );
  }
  if (mode === "atomic") {
    return (
      <div className="legend" aria-label="Legend">
        <span>
          <span className="dot" style={{ background: ELECTRON_COLOR }} />
          electron
        </span>
        <span>
          <span className="dot" style={{ background: PROTON_COLOR }} />
          proton
        </span>
        <span className="legend-levels">
          atom, by level:
          {Array.from({ length: nmax }, (_, k) => (
            <span key={k}>
              <span className="dot" style={{ background: LEVEL_COLORS[k + 1] }} />
              {k + 1}
            </span>
          ))}
        </span>
        <span className="hint">(drawn at the Bohr radius n²·a₀)</span>
      </div>
    );
  }
  return (
    <div className="legend" aria-label="Legend">
      {classicalTypes(settings).map((key) => (
        <span key={key}>
          <span className="dot" style={{ background: CLASSICAL_TYPES[key].color }} />
          {CLASSICAL_TYPES[key].label}
        </span>
      ))}
    </div>
  );
}

function Limits({ mode, charts, settings, running }) {
  const pairs = charts?.pairs;
  return (
    <div className="limits-list">
      {mode === "classical" ? (
        <ul>
          <li>
            <strong>No natural atom size.</strong> Electron–proton pairs bind at any distance and
            any energy (see “Bound pairs”). The deepest binding is set only by the particle size ε
            you chose.
            {running && pairs?.strongestEV != null && (
              <span className="live">
                {" "}
                Now: {(-pairs.strongestEV).toFixed(1)} eV (Bohr’s hydrogen: 13.6 eV).
              </span>
            )}
          </li>
          <li>
            <strong>Collapse.</strong> Shrink ε and the binding grows without limit: classical
            matter made of point charges is unstable.
          </li>
          <li>
            <strong>Radiation.</strong> With radiation on, orbiting electrons radiate continuously
            and spiral in. Real atoms have a stable ground state and emit sharp lines.
          </li>
          <li>
            <strong>Ever-smaller time steps.</strong> Tighter orbits are faster, so the run slows
            down (“slow motion”) instead of losing accuracy.
          </li>
        </ul>
      ) : mode === "rings" ? (
        <ul>
          <li>
            <strong>Huge grains, few of them.</strong> Thousands of grains stand for trillions of
            ring particles, and the moon is drawn far bigger than real moons are next to their
            planets.
          </li>
          <li>
            <strong>A strengthless moon.</strong> The grains hold together by gravity alone, like a
            pile of sand: real moons near the Roche limit (Phobos, Saturn’s Pan) also have some
            material strength, which lets them survive a little closer.
          </li>
          <li>
            <strong>Smooth, frictionless spheres.</strong> Collisions only slow grains along the
            line between them (no friction, no spin), so piles behave a bit more like a fluid than
            real rubble does.
          </li>
          <li>
            <strong>Resting grains.</strong> Grains sitting on each other inside a moon are handled
            as many tiny collisions, which the step-by-step method follows only approximately: the
            energy check drifts by a few per cent (up to ~6% in a busy debris field) once moons or
            moonlets hold together for long, and big intact moons run slower. A pile that has
            settled tightly is also sturdier than a loose one.
          </li>
          <li>
            <strong>A simple planet.</strong> A perfect sphere with no flattening, no moons of its
            own and no real tides raised in it (tidal decay is a recipe, sped up by millions of
            times), so rings don’t spread or migrate as fast as they would over millions of years.
          </li>
        </ul>
      ) : mode === "tidal" ? (
        <ul>
          <li>
            <strong>Stars don’t pull (unless you ask).</strong> By default the disc stars are
            tracers: they feel the two galaxies but not each other, so the tails can’t clump or form
            spiral arms of their own (Toomre &amp; Toomre’s “restricted” model). With “disc stars
            pull on each other” they do, but the galaxies’ bulges and dark halos stay smooth, rigid
            bodies, and the discs don’t pull back on the other galaxy’s centre.
          </li>
          <li>
            <strong>Rigid galaxies.</strong> Each galaxy (visible part and dark halo) is one round
            body that moves but never stretches; real halos are torn by the same tides, and their
            overlap is only approximated.
          </li>
          <li>
            <strong>Friction by recipe.</strong> The merger is a toy drag while the halos overlap,
            standing in for dynamical friction from billions of dark matter particles.
          </li>
          <li>
            <strong>Gas by recipe.</strong> Gas has pressure, shocks, its own gravity, fast cooling
            and the Galaxy tab’s star formation and supernova recipes, but it is coarse (each gas
            particle is millions of suns). Real mergers funnel more gas to the centres, because
            their stars form bars that drain the gas’s spin; here only the gas pulls on itself, so
            starbursts are milder (about 2× instead of up to 10×).
          </li>
        </ul>
      ) : mode === "galaxy" ? (
        <ul>
          <li>
            <strong>Toy scale.</strong> At most 10⁴ particles, each a population of millions of
            stars; real galaxy simulations use billions on supercomputers.
          </li>
          <li>
            <strong>Grainy arms and bars.</strong> Spiral arms and bars grow by themselves from the
            disc’s gravity, but with 10⁴ particles the disc is grainy: arms are patchy and noisier
            than in a real galaxy, and the bar may come sooner or later than it would.
          </li>
          <li>
            <strong>A fixed halo.</strong> The dark matter is a smooth, unmoving mass distribution
            (the NFW profile from cosmological simulations), not particles of its own.
          </li>
          <li>
            <strong>Recipes, not resolved physics.</strong> Gas cooling, star formation and
            supernova feedback follow simple rules (as in real galaxy simulations, but much cruder);
            each gas particle is millions of suns of gas. The energy check drifts by a few per cent
            with gas.
          </li>
          <li>
            <strong>A cartoon black hole.</strong> Its feeding (Bondi rate, capped at the Eddington
            limit) and its feedback are recipes: the real nucleus is light-years across, far below
            what these ~10⁷ M☉ particles resolve. Jets are drawn, not simulated.
          </li>
          <li>
            <strong>Approximate curves.</strong> The “visible matter alone” speeds treat the mass as
            spherical; a flat disc’s true curve differs a little.
          </li>
        </ul>
      ) : mode === "gravity" ? (
        <ul>
          <li>
            <strong>No relativity.</strong> Black holes are Newtonian point masses: they pull, and
            swallow what hits them, but have no horizon physics or light bending.
          </li>
          <li>
            <strong>Softened gravity.</strong> Forces are smoothed inside 0.01 pc, so very tight
            binaries are not followed exactly.
          </li>
          {settings.space !== "3d" && (
            <li>
              <strong>A 2D world.</strong> A flat disc of stars with 3D gravity: it relaxes faster
              and collides more often than a real, round cluster. Choose 3D in the setup for real
              space.
            </li>
          )}
          <li>
            <strong>Giant stars.</strong> Stars are drawn and collide at ~
            {Math.round((settings.starSize || 0.0005) * STAR_EXAGGERATION).toLocaleString()}× their
            real size; real stellar collisions are too rare to see.
          </li>
          <li>
            <strong>Toy stellar evolution.</strong> Textbook scaling laws (lifetime, giant phase,
            white dwarf or neutron star), sped up relative to the dynamics.
          </li>
          <li>
            <strong>Few stars.</strong> Real globular clusters have 10⁵–10⁶ stars; here each run has
            at most 10⁴. No gas and no galactic tides.
          </li>
        </ul>
      ) : (
        <ul>
          <li>
            <strong>No molecules.</strong> Bohr atoms have no chemical bonds: H₂ can’t form.
          </li>
          <li>
            <strong>Only hydrogen.</strong> Bohr’s rule works for one electron per nucleus.
          </li>
          <li>
            <strong>Statistical transitions.</strong> Level jumps are drawn to satisfy detailed
            balance, not from measured cross sections. Ionization balance (Saha) is only
            approximate.
          </li>
          <li>
            <strong>Borrowed rates.</strong> Bohr’s model gives no emission rates; they come from
            full quantum mechanics.
          </li>
          <li>
            <strong>A 2D world.</strong> 3D force laws in a plane; free charges’ Coulomb force is
            smoothed inside 6 a₀.
          </li>
        </ul>
      )}
    </div>
  );
}

const formatMass = (v) => {
  const me = v < 10 ? v.toFixed(1) : Math.round(v).toLocaleString();
  return v >= 100 ? `${me} mₑ (${(v / REAL_MASS_RATIO).toFixed(2)} mₚ)` : `${me} mₑ`;
};

// Dropdown for one-of-many settings (keeps the sidebar compact).
function Select({ label, options, value, onChange, hint }) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {Object.entries(options).map(([key, option]) => (
          <option key={key} value={key}>
            {option.label}
          </option>
        ))}
      </select>
      {hint && <small className="hint">{hint}</small>}
    </label>
  );
}

function NumberField({ label, value, max, onChange }) {
  return (
    <label className="field">
      <span>{label}</span>
      <input
        type="number"
        min="1"
        max={max}
        value={value}
        onChange={(e) => onChange(Math.min(max, Math.max(0, parseInt(e.target.value, 10) || 0)))}
      />
    </label>
  );
}

function Slider({ label, min, max, step = 1, value, onChange, format = (v) => v, hint }) {
  return (
    <label className="field">
      <span>
        {label}: <strong>{format(value)}</strong>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      {hint && <small className="hint">{hint}</small>}
    </label>
  );
}

// Logarithmic slider for quantities spanning several orders of magnitude.
function LogSlider({ label, min, max, value, onChange, format }) {
  const steps = 1000;
  const toPos = (v) => (Math.log(v / min) / Math.log(max / min)) * steps;
  const fromPos = (p) => {
    const v = min * (max / min) ** (p / steps);
    // Round to 3 significant figures so values read cleanly.
    const mag = 10 ** (Math.floor(Math.log10(v)) - 2);
    return Math.round(v / mag) * mag;
  };
  return (
    <label className="field">
      <span>
        {label}: <strong>{format(value)}</strong>
      </span>
      <input
        type="range"
        min={0}
        max={steps}
        step={1}
        value={toPos(value)}
        onChange={(e) => onChange(fromPos(parseFloat(e.target.value)))}
      />
    </label>
  );
}
