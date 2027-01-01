"use client";

import { Fragment, useEffect, useEffectEvent, useRef, useState, useSyncExternalStore } from "react";
import Charts, { formatTemperature } from "./Charts";
import { temperatureColor } from "../lib/diagnostics";
import { EVOLUTION_LEVELS } from "../lib/stellar";
import {
  ACCURACY_LEVELS,
  AU_TIME_S,
  B_ATOMIC_UNIT,
  CLASSICAL_TYPES,
  E_ATOMIC_UNIT,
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
  atomicTime,
  highestLevelIn,
  ionizationField,
  MAGNETISM_LEVELS,
  KELVIN_PER_EV,
} from "../lib/physics";
import { atomBox, classicalTypes, maxLevelFor } from "../lib/setup";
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
    label: "Classical particles",
    short: "Classical particles",
    summary:
      "Point charges with classical electromagnetism and nothing else. Electrons and protons bind into “atoms” of any size and energy, radiate light waves as they accelerate, and spiral in. This is why quantization is needed.",
    intro: {
      title: "Charges without quantum rules",
      text: "Electrons and protons with only classical electromagnetism: they bind into “atoms” of any size, shine as they accelerate, and spiral in.",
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

// External fields of the atom tabs: off at first, with strengths that show
// something within seconds once switched on.
const DEFAULT_FIELDS = {
  electric: { on: false, strength: 1e8, axis: "x" }, // V/m
  magnetic: { on: false, strength: 1000, axis: "z" }, // T
};
// What the atom tabs let you change while they run (the controls on the
// frame), apart from the initial conditions in Setup: the external fields,
// the charges' own magnetism, radiation and (Classical particles) whether
// the light waves are drawn.
// A light source on the felt light's grid (off until chosen): a plane wave
// or an antenna, its photon energy (eV), the wave's field (V/m) and its
// direction (the plane wave's travel, the antenna's axis).
const DEFAULT_SOURCE = { kind: "off", axis: "x", energy: 2, strength: 1e8 };
const LIVE_DEFAULTS = {
  fields: DEFAULT_FIELDS,
  magnetism: "off",
  radiation: "c30",
  light: "drawn",
  absorption: 1,
  source: DEFAULT_SOURCE,
  // The Bohr tab's white beam from outside: on/off and photons per frame.
  beam: { on: false, brightness: 100 },
};

const CLASSICAL_DEFAULTS = {
  numberOfParticles: 600,
  space: "3d",
  chargeTypes: { positive: true, negative: true, neutral: false },
  masses: { positive: REAL_MASS_RATIO, negative: 1, neutral: 1838.68 }, // electron masses
  // Not 1 px: with ε = 2·a0 the classical floor ke/ε would land exactly on
  // Bohr's 13.6 eV by coincidence of units.
  particleRadius: 2,
  temperature: 1, // eV
  boxScale: "1", // Box size: each side times this
};

const ATOMIC_DEFAULTS = {
  numberOfNuclei: 600,
  space: "3d",
  start: "plasma",
  massRatio: 100,
  temperature: 1, // eV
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
};
const MAX_GALAXY_PARTICLES = 10000;
const GALAXY_DEFAULTS = {
  type: "disc",
  numberOfParticles: 2000,
  discMass: 5, // 10¹⁰ M☉
  darkMatter: true,
  gas: "disc",
  blackHole: "none",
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

// Playback: how the run is shown and stepped, never part of the initial
// conditions (changeable at any time, from the panel on the frame).
const DEFAULT_PLAYBACK = {
  fps: 60,
  speed: 1,
  starScale: 1,
  velocityMap: false,
  // Bohr atom: show every photon in false colour (ultraviolet and infrared
  // too), or only the visible ones as the eye would.
  allLight: true,
  accuracy: "balanced",
};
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

// A panel that opens on demand closes on a click (or tap) anywhere outside
// it, or on Esc. Clicks on its own toggle buttons (`toggles`, a CSS selector)
// are left to those buttons, and so are clicks on the toast, which explains
// what the panel just did.
function useDismiss(open, ref, onClose, toggles) {
  const close = useEffectEvent(onClose);
  useEffect(() => {
    if (!open) return undefined;
    const onDown = (e) => {
      if (ref.current?.contains(e.target)) return;
      if (toggles && e.target.closest?.(toggles)) return;
      if (e.target.closest?.(".toast")) return;
      close();
    };
    const onKey = (e) => {
      if (e.key === "Escape") close();
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, ref, toggles]);
}

export default function Simulation() {
  const [mode, setMode] = useState("gravity");
  const [stored, setStored] = useState(DEFAULTS);
  const settings = withDefaults(DEFAULTS[mode], stored[mode] || {});
  // Live controls of the atom tabs, per tab (see LIVE_DEFAULTS).
  const [liveStored, setLiveStored] = useState({});
  const hasLive = mode === "classical" || mode === "atomic";
  const live = { ...LIVE_DEFAULTS, ...liveStored[mode] };
  // A flat box keeps every force in its plane (E in it, B across it).
  const liveFor = (space, l) =>
    space === "2d" ? { ...l, fields: flatFields(l.fields), source: flatSource(l.source) } : l;
  // What the worker builds a run from: the initial conditions plus, in the
  // atom tabs, the live controls as they are now.
  const runSettings = hasLive ? { ...settings, ...liveFor(settings.space, live) } : settings;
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
  // Drawers: about the model (left) and charts (right) slide over the canvas.
  const [aboutOpen, setAboutOpen] = useState(false);
  const [playbackOpen, setPlaybackOpen] = useState(false);
  // The charts open at Start, Resume or Restart, or when the pointer reaches
  // the screen's right edge, and stay open until closed with their ×.
  const [chartsOpen, setChartsOpen] = useState(false);
  // The right-edge strip that reopens closed charts works only once the
  // pointer has moved away from that edge: the × sits over the strip on wide
  // screens, so closing would otherwise reopen them at once.
  const [edgeArmed, setEdgeArmed] = useState(true);
  useEffect(() => {
    if (edgeArmed) return;
    const arm = (e) => {
      if (e.clientX < window.innerWidth - 80) setEdgeArmed(true);
    };
    window.addEventListener("pointermove", arm, { passive: true });
    return () => window.removeEventListener("pointermove", arm);
  }, [edgeArmed]);
  const isPhone = useMediaQuery(PHONE_QUERY);
  const [zoom, setZoom] = useState(1);
  // The toast: a short pop-up card saying what just happened or what a
  // change will do (a black hole seed forming, a field switched on).
  const [notice, setNotice] = useState(null);
  // Maximized: the canvas fills the whole screen (browser fullscreen when
  // allowed), with the charts floating over it, nearly transparent.
  const [maximized, setMaximized] = useState(false);
  // A phone held upright, not in fullscreen: one column, and everything
  // that explains starts folded.
  const compact = isPhone && !maximized;
  // A phone's Fields panel, opened from the frame's top controls.
  const [fieldsOpen, setFieldsOpen] = useState(false);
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
  useEffect(() => () => clearTimeout(chromeTimer.current), []);
  // Timer that hides the current notice.
  const noticeTimer = useRef(null);
  useEffect(() => () => clearTimeout(noticeTimer.current), []);
  // Show a toast long enough to read it slowly: 6 s plus about 12 letters a
  // second, up to 30 s. It waits while the pointer is on it. A new one
  // replaces the last (the key restarts its slide-in).
  const noticeWait = (n) => Math.min(30000, 6000 + 85 * (n.title.length + n.text.length));
  const hideNoticeLater = (n) => {
    clearTimeout(noticeTimer.current);
    noticeTimer.current = setTimeout(() => setNotice(null), noticeWait(n));
  };
  const showNotice = (title, text) => {
    const n = { title, text, key: Date.now() };
    setNotice(n);
    hideNoticeLater(n);
  };
  // For the worker's messages, set up once when the page loads.
  const announce = useEffectEvent(showNotice);
  const closeNotice = () => {
    clearTimeout(noticeTimer.current);
    setNotice(null);
  };

  const toggleMaximized = () => {
    const next = !maximized;
    setMaximized(next);
    if (next) {
      // Phones: charts start hidden (a drawer from the side when called).
      setChartsOpen(!window.matchMedia(PHONE_QUERY).matches);
      setAboutOpen(false);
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
    if (isPhone) setAboutOpen(false);
  }

  // Dragging the phone setup sheet by its handle. While dragging, the sheet
  // follows the finger; on release it settles open or closed (whichever is
  // nearer), and a tap without movement toggles it.
  const SHEET_PEEK = 0; // px of the closed sheet left visible: none (About opens it)
  const sheetRef = useRef(null);
  useDismiss(aboutOpen, sheetRef, () => setAboutOpen(false), '[aria-controls="about-drawer"]');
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
      open: aboutOpen,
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
      setAboutOpen((o) => !o);
      return;
    }
    const closed = d.height - SHEET_PEEK;
    const position = Math.min(closed, Math.max(0, (d.open ? 0 : closed) + (e.clientY - d.y)));
    setAboutOpen(position < closed / 2);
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
  // A tap on the frame: in fullscreen it shows the controls; with a finger
  // it also pauses or resumes a run.
  const onCanvasTap = useEffectEvent((touch) => {
    if (maximized || compact) showChrome();
    if (touch && phase !== "setup") {
      // As the Pause / Resume button does.
      workerRef.current?.postMessage({ type: phase === "running" ? "pause" : "resume" });
      setPhase(phase === "running" ? "paused" : "running");
      if (phase !== "running") setChartsOpen(true);
    }
  });
  // A double click or double tap on the frame: fullscreen on or off.
  const onCanvasDoubleTap = useEffectEvent(() => toggleMaximized());
  // Holding a finger on the frame's right half plays a run at twice the
  // speed until it lifts (the playback setting itself doesn't change).
  const [holdFast, setHoldFast] = useState(false);
  const onCanvasHold = useEffectEvent((on) => {
    if (on && phase !== "running") return false;
    setHoldFast(on);
    workerRef.current?.postMessage({
      type: "playback",
      playback: on ? { ...playback, speed: playback.speed * 2 } : playback,
    });
    return true;
  });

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
          announce("A black hole seed formed", "In the central starburst. Watch it feed and grow.");
        }
        lastSeeds = seeds;
      }
    };
    worker.onerror = (event) => setWorkerError(`Simulation error: ${event.message}`);

    // View gestures. One pointer drags (pans) the view; two fingers pinch
    // to zoom around their midpoint (and pan with it); the mouse wheel zooms
    // around the cursor; double-click recentres. Positions are sent in world
    // pixels at zoom 1; the view itself lives in the worker.
    // The world size shown at zoom 1 follows the frame's shape (800 × 600
    // for the normal 4:3 frame; see below for other shapes). The canvas is
    // drawn at ≥2x its CSS size.
    const viewSize = { w: WORLD_WIDTH, h: WORLD_HEIGHT };
    const resizeObserver = new ResizeObserver(() => {
      const r = canvas.getBoundingClientRect();
      if (!r.width || !r.height) return;
      const ratio = Math.max(2, Math.min(window.devicePixelRatio || 1, 3));
      // Fit the whole 800 × 600 world: 600 tall on wide frames, 800 wide on
      // frames taller than 4:3 (a phone held upright in fullscreen).
      if (r.width / r.height >= WORLD_WIDTH / WORLD_HEIGHT) {
        viewSize.h = WORLD_HEIGHT;
        viewSize.w = (WORLD_HEIGHT * r.width) / r.height;
      } else {
        viewSize.w = WORLD_WIDTH;
        viewSize.h = (WORLD_WIDTH * r.height) / r.width;
      }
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
      tap = {
        x: e.clientX,
        y: e.clientY,
        t: performance.now(),
        touch: e.pointerType === "touch",
      };
      clearTimeout(holdTimer);
      const r = canvas.getBoundingClientRect();
      if (tap.touch && pointers.size === 1 && e.clientX > r.left + r.width / 2) {
        const start = tap;
        holdTimer = setTimeout(() => {
          if (tap === start && pointers.size === 1) holding = onCanvasHold(true);
        }, 400);
      }
      panOnly = e.shiftKey || e.button === 1 || e.button === 2;
      canvas.classList.add("dragging");
      if (pointers.size === 2) pinch = pinchState();
    });
    canvas.addEventListener("pointermove", (e) => {
      const last = pointers.get(e.pointerId);
      if (!last) return;
      if (tap && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) >= 8) clearTimeout(holdTimer);
      if (holding) return; // a finger held for speed doesn't turn the view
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
    // With a finger a second tap within 300 ms makes a double tap, so a
    // single tap waits that long before it counts.
    let tap = null;
    let holdTimer = null;
    let holding = false;
    let lastTap = null;
    let tapTimer = null;
    const endPointer = (e) => {
      clearTimeout(holdTimer);
      if (holding) {
        holding = false;
        onCanvasHold(false);
        tap = null;
      }
      if (
        tap &&
        pointers.size === 1 &&
        Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 8 &&
        performance.now() - tap.t < 350
      ) {
        if (!tap.touch) onCanvasTap(false);
        else if (lastTap && performance.now() - lastTap < 300) {
          clearTimeout(tapTimer);
          lastTap = null;
          onCanvasDoubleTap();
        } else {
          lastTap = performance.now();
          tapTimer = setTimeout(() => {
            lastTap = null;
            onCanvasTap(true);
          }, 300);
        }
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
    // A double click: fullscreen on or off (with a finger, see endPointer).
    canvas.addEventListener("dblclick", (e) => {
      if (e.pointerType !== "touch" && !e.sourceCapabilities?.firesTouchEvents) {
        onCanvasDoubleTap();
      }
    });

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
      setAboutOpen(false);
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
  // The live controls act at once, on the run or on the preview, without
  // rebuilding anything: the worker books the energy a field change adds or
  // removes, and a restart keeps the new values.
  const updateLive = (changes) => {
    const next = { ...live, ...changes };
    setLiveStored((s) => ({ ...s, [mode]: next }));
    // Say what the change will do. The walls start at the run's temperature.
    const startT = (runInfo?.settings || settings).temperature ?? 0;
    const told = liveChangeNotice(
      mode,
      { ...live, wallTemperature: live.wallTemperature ?? startT },
      { ...next, wallTemperature: next.wallTemperature ?? startT },
      isPhone && !maximized ? "below the frame" : "on the right",
      !isSetup,
    );
    if (told) showNotice(...told);
    const space = (runInfo?.settings || settings).space;
    const applied = liveFor(space, next);
    send({
      type: "fields",
      fields: applied.fields,
      magnetism: applied.magnetism,
      radiation: applied.radiation,
      light: applied.light,
      wallTemperature: applied.wallTemperature,
      absorption: applied.absorption,
      source: applied.source,
      beam: applied.beam,
    });
    setRunInfo((r) => (r ? { ...r, settings: { ...r.settings, ...applied } } : r));
  };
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
    setChartsOpen(false);
  };
  const switchMode = (next) => {
    if (next === mode) return;
    if (!isSetup) reset();
    setMode(next);
    setPlayback((p) => ({ ...p, speed: MODE_SPEED[next] ?? 1 }));
  };
  const start = () => {
    send({ type: "start", mode, settings: runSettings, playback });
    setRunInfo({ mode, settings: runSettings });
    setPhase("running");
    // Make room for the simulation: the setup slides away, and the charts
    // slide in where there's space beside the canvas for them.
    setAboutOpen(false);
    setChartsOpen(true);
    showChrome(); // on a phone the controls fade a few seconds later
  };
  const restart = () => {
    send({ type: "restart" });
    setPhase("running");
    setChartsOpen(true);
    showChrome();
  };
  const togglePause = () => {
    send({ type: phase === "running" ? "pause" : "resume" });
    setPhase(phase === "running" ? "paused" : "running");
    if (phase !== "running") setChartsOpen(true); // resuming
    showChrome();
  };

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

  // While setting up, show the initial conditions in the frame (rebuilt a
  // moment after each change), so the frame is never an empty black box.
  // A setup that can't start (no charge type picked, no particles) keeps the
  // last preview instead: building it would fail.
  const settingsKey = JSON.stringify(settings);
  useEffect(() => {
    if (phase !== "setup" || !backend || !canStart) return;
    const t = setTimeout(
      () =>
        send({
          type: "preview",
          mode,
          settings: hasLive
            ? { ...JSON.parse(settingsKey), ...liveFor(settings.space, live) }
            : JSON.parse(settingsKey),
          playback,
        }),
      250,
    );
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, settingsKey, phase, backend, canStart]);

  const activeSettings = runInfo?.settings || runSettings;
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

  // The live controls: over the frame, or on a phone with the starting
  // conditions above it.
  const docks = (
    <>
      {hasLive && backend && (
        <FieldDock
          mode={mode}
          live={liveFor(activeSettings.space, live)}
          space={activeSettings.space}
          massRatio={mode === "atomic" ? activeSettings.massRatio : REAL_MASS_RATIO}
          startTemperature={activeSettings.temperature}
          share={stats.magneticShare}
          fastest={stats.fastestOverC}
          light={stats.light}
          lightOnGpu={stats.lightOnGpu}
          running={!isSetup}
          inline={false}
          onDismiss={compact ? () => setFieldsOpen(false) : undefined}
          onChange={updateLive}
        />
      )}
    </>
  );
  const startBar = (
    <StartBar
      mode={mode}
      settings={settings}
      update={update}
      updateNested={updateNested}
      selectedTypes={selectedTypes}
      locked={!isSetup}
      aboutOpen={aboutOpen}
      onAbout={() => setAboutOpen((o) => !o)}
      stacked={compact}
    />
  );
  return (
    <div
      className={
        maximized
          ? chromeVisible
            ? "app maximized"
            : "app maximized chrome-hidden"
          : compact && phase === "running" && !chromeVisible && !fieldsOpen
            ? "app compact chrome-hidden"
            : compact
              ? "app compact"
              : "app"
      }
      onMouseMove={maximized ? showChrome : undefined}
    >
      <header className="topbar">
        {/* The site's name on its own bar; the tabs on the menu row below. */}
        <div className="brandbar">
          <h1 className="brand">Many Particles Simulation</h1>
        </div>
        <nav className="tabrow">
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
        </nav>
      </header>

      <main
        className="stage"
        style={{
          "--left": aboutOpen ? "var(--drawer-left)" : "0px",
          "--right": chartsOpen ? "var(--drawer-right)" : "0px",
        }}
      >
        <div className="controls">
          {isSetup ? (
            <>
              <button className="primary" onClick={start} disabled={!canStart}>
                ▶︎ Start simulation
              </button>
              <span className="hint">
                Set the starting conditions beside the frame, then press Start.
              </span>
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
          {compact ? <div className="phone-setup">{startBar}</div> : startBar}
          {/* The frame and what floats over it: placed from the frame's own
              edges (on a phone the starting conditions sit below it). */}
          <div className="frame">
            {/* The canvas is inserted here imperatively (see the effect above). */}
            <div ref={stageRef} className="canvas-slot" />
            {holdFast && (
              <div className="hold-badge" aria-hidden="true">
                ⏩︎ {playback.speed * 2}×
              </div>
            )}
            {playbackOpen && !isSetup && (
              <PlaybackPanel
                mode={mode}
                playback={playback}
                onChange={updatePlayback}
                onClose={() => setPlaybackOpen(false)}
              />
            )}
            {!compact && docks}
            {compact && fieldsOpen && <div className="dock-pop">{docks}</div>}
            {isSetup && backend && !(compact && fieldsOpen) && (
              <div className="intro-card">
                <strong>{MODES[mode].intro.title}</strong>
                <p>{MODES[mode].intro.text}</p>
                <p className="intro-tip">{MODES[mode].intro.tip}</p>
              </div>
            )}
            {(!isSetup || (compact && hasLive)) && (
              <div className="view-controls" role="group" aria-label="View">
                {compact && hasLive && (
                  <button
                    type="button"
                    className={fieldsOpen ? "fields-toggle active" : "fields-toggle"}
                    aria-expanded={fieldsOpen}
                    onClick={() => setFieldsOpen((o) => !o)}
                    title="Fields, magnetism, radiation and walls"
                  >
                    Fields
                  </button>
                )}
                {!isSetup && (
                  <>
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
                    {mode === "atomic" && (
                      <button
                        type="button"
                        className={playback.allLight ? "active" : ""}
                        aria-pressed={!!playback.allLight}
                        onClick={() => updatePlayback("allLight", !playback.allLight)}
                        title="Show every photon, the invisible ones in false colour (ultraviolet Lyman violet-white, infrared orange to red), as astronomers' filters do. Off: only the visible photons, as the eye sees them."
                      >
                        All light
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
                      className={playbackOpen ? "active" : ""}
                      aria-expanded={playbackOpen}
                      aria-controls="playback-panel"
                      onClick={() => setPlaybackOpen((o) => !o)}
                      title="Playback: speed, frame rate and accuracy, at any time"
                      aria-label={`Playback, ${playback.speed}×`}
                    >
                      ▷︎ {playback.speed}×
                    </button>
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
                    {maximized && isPhone && (
                      <button
                        type="button"
                        className={chartsOpen ? "active" : ""}
                        onClick={() => setChartsOpen((o) => !o)}
                        title="Show or hide the charts"
                      >
                        <Icon name="charts" size={16} />
                      </button>
                    )}
                  </>
                )}
              </div>
            )}
            {/* Legend, stats and events: a see-through strip along the frame's
              bottom edge (below the frame on a phone). */}
            <div className={compact && isSetup ? "frame-info hidden" : "frame-info"}>
              <Fold
                folded={compact}
                className={compact ? "legend-fold" : undefined}
                summary="Legend"
              >
                <Legend
                  mode={mode}
                  velocityMap={!!playback.velocityMap}
                  allLight={!!playback.allLight}
                  originColors={!!playback.originColors}
                  zoom={zoom}
                  nmax={
                    runInfo?.nmax ?? (mode === "atomic" ? maxLevelFor(settings.numberOfNuclei) : 0)
                  }
                  settings={activeSettings}
                />
              </Fold>
              {statusLine}
              <Fold
                folded={compact}
                className={compact ? "events-fold" : undefined}
                summary="Events"
              >
                {!isSetup && mode === "galaxy" && stats.charts?.curve && (
                  <p className="hint events">
                    {stats.charts.particles.toLocaleString()} particles (stars and gas), each ≈{" "}
                    {formatSolarMasses((activeSettings.discMass * 1e10) / stats.charts.particles)} ·
                    dark matter {stats.darkMatter ? "on" : "off"}
                    {stats.charts.outside > 0 &&
                      ` · ${stats.charts.outside.toLocaleString()} beyond the view`}
                  </p>
                )}
                {!isSetup && mode === "rings" && stats.charts?.shares && (
                  <p className="hint events">
                    Biggest body {(100 * stats.charts.shares.biggest).toFixed(0)}% · other moonlets{" "}
                    {(100 * stats.charts.shares.moonlets).toFixed(0)}% ({stats.charts.moonlets}) ·
                    ring {(100 * stats.charts.shares.ring).toFixed(0)}%
                    {stats.charts.shares.escaped > 0.005 &&
                      ` · escaping ${(100 * stats.charts.shares.escaped).toFixed(0)}%`}{" "}
                    · fell on the planet {(100 * stats.charts.shares.planet).toFixed(0)}% of the
                    grains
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
                    {stats.events.ionization.toLocaleString()}
                    {(stats.events.fieldIonization > 0 || stats.events.photoionization > 0) &&
                      ` (${[
                        stats.events.fieldIonization > 0 &&
                          `${stats.events.fieldIonization.toLocaleString()} by the field`,
                        stats.events.photoionization > 0 &&
                          `${stats.events.photoionization.toLocaleString()} by light`,
                      ]
                        .filter(Boolean)
                        .join(", ")})`}{" "}
                    · recombinations {stats.events.recombination.toLocaleString()}
                    {stats.events.radiativeRecombination > 0 &&
                      ` (${stats.events.radiativeRecombination.toLocaleString()} giving light)`}
                    {radiationOn &&
                      ` · photons ${stats.events.emission.toLocaleString()}, absorbed again ${(stats.events.absorption ?? 0).toLocaleString()}, stimulated ${(stats.events.stimulated ?? 0).toLocaleString()}`}
                    {stats.events.wallLight > 0 &&
                      ` · walls’ light absorbed ${stats.events.wallLight.toLocaleString()}`}
                  </p>
                )}
              </Fold>
            </div>
          </div>
        </div>

        {error && <p className="error">{error}</p>}
      </main>

      <aside
        id="about-drawer"
        ref={sheetRef}
        className={aboutOpen ? "drawer left open" : "drawer left"}
        aria-label="About this model"
        style={sheetStyle}
      >
        {/* Phones: the setup is a bottom sheet. This handle peeks above the
            bottom bar when it's closed; drag it up or down, or tap it. */}
        <div
          className="sheet-handle"
          role="button"
          tabIndex={isPhone ? 0 : -1}
          aria-label={aboutOpen ? "Close about" : "Open about"}
          aria-expanded={aboutOpen}
          onPointerDown={onSheetPointerDown}
          onPointerMove={onSheetPointerMove}
          onPointerUp={onSheetPointerUp}
          onPointerCancel={onSheetPointerUp}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              setAboutOpen((o) => !o);
            }
          }}
        >
          <span className="grip" />
          {!aboutOpen && <span className="sheet-label">About</span>}
        </div>

        <div className="drawer-content" inert={!aboutOpen}>
          <button
            type="button"
            className="drawer-close"
            onClick={() => setAboutOpen(false)}
            aria-label="Close about"
          >
            ×
          </button>
          <p className="mode-summary">{MODES[mode].summary}</p>

          {hasLive && (
            <p className="hint">
              The electric and magnetic fields, the charges’ own magnetism and radiation are on the
              frame: change them at any time, also while the simulation runs.
            </p>
          )}

          <Section title="What this model gets wrong" defaultOpen>
            <Limits
              mode={mode}
              charts={stats.charts}
              settings={activeSettings}
              light={hasLive ? liveFor(activeSettings.space, live).light : "off"}
              running={!isSetup}
            />
          </Section>

          {backendNote}
        </div>
      </aside>

      {/* Desktop: closed charts slide in when the pointer reaches the
          screen's right edge. */}
      {!isSetup && !chartsOpen && !isPhone && edgeArmed && (
        <div className="charts-edge" aria-hidden="true" onMouseEnter={() => setChartsOpen(true)} />
      )}
      {/* The charts exist only while there is a run. */}
      {!isSetup && (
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
          {!(isPhone && !maximized) && (
            <button
              type="button"
              className="drawer-close"
              onClick={() => {
                setChartsOpen(false);
                setEdgeArmed(false);
              }}
              aria-label="Close charts"
            >
              ×
            </button>
          )}
          <Charts
            mode={mode}
            charts={stats.charts}
            radiationOn={radiationOn}
            lightFelt={stats.light === "felt"}
            running={!isSetup}
            compact={compact}
          />
        </aside>
      )}

      <nav className="bottombar" aria-label="Simulation controls">
        <button
          type="button"
          className={aboutOpen ? "bar-btn active" : "bar-btn"}
          aria-expanded={aboutOpen}
          aria-controls="about-drawer"
          onClick={() => setAboutOpen((o) => !o)}
        >
          <span className="about-icon" aria-hidden="true">
            ⓘ
          </span>
          About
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
      {notice && (
        <div
          key={notice.key}
          className="toast"
          role="status"
          aria-live="polite"
          onMouseEnter={() => clearTimeout(noticeTimer.current)}
          onMouseLeave={() => hideNoticeLater(notice)}
        >
          <strong className="toast-title">{notice.title}</strong>
          <p className="toast-text">{notice.text}</p>
          <button type="button" className="toast-close" aria-label="Close" onClick={closeNotice}>
            ×
          </button>
        </div>
      )}
    </div>
  );
}

// Playback, on the frame: how fast the run is shown and stepped. None of it
// is an initial condition, so it can change at any time, also mid-run.
function PlaybackPanel({ mode, playback, onChange, onClose }) {
  const ref = useRef(null);
  useDismiss(true, ref, onClose, '[aria-controls="playback-panel"]');
  return (
    <div
      ref={ref}
      className="playback-panel"
      id="playback-panel"
      role="group"
      aria-label="Playback"
    >
      <div className="dock-head">
        <span className="dock-title">Playback</span>
        <button type="button" className="dock-close" onClick={onClose} aria-label="Close playback">
          ×
        </button>
      </div>
      <Slider
        label="Simulation speed"
        min={0.1}
        max={10}
        step={0.05}
        value={playback.speed}
        onChange={(v) => onChange("speed", v)}
        format={(v) => `${v}×`}
        hint={
          mode === "galaxy" || mode === "tidal"
            ? `About ${Math.round(playback.speed * playback.fps)} million years per second at ${playback.fps} FPS.`
            : mode === "classical"
              ? "Light crosses the box in a few frames: slow down (0.1×) to watch the waves travel."
              : undefined
        }
      />
      <Slider
        label="Max frames per second"
        min={5}
        max={120}
        step={5}
        value={playback.fps}
        onChange={(v) => onChange("fps", v)}
      />
      {mode !== "tidal" && mode !== "rings" && (
        <Select
          label="Integration accuracy"
          options={ACCURACY_LEVELS}
          value={playback.accuracy || "balanced"}
          onChange={(v) => onChange("accuracy", v)}
          hint="Precise takes smaller time steps: lower energy error, slower."
        />
      )}
      {mode === "gravity" && (
        <Slider
          label="Star drawing size"
          min={0.5}
          max={10}
          step={0.5}
          value={playback.starScale ?? 1}
          onChange={(v) => onChange("starScale", v)}
          format={(v) => `${v}×`}
          hint="Stars collide (and merge) when the discs you see touch, so bigger stars merge more often. Small clusters are drawn bigger automatically."
        />
      )}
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

// The atom tabs' Space choice. Going flat moves the fields into the plane
// (E along x or y, B across the screen), so every force stays in it.
const ATOM_SPACES = {
  "3d": { label: "3D (a cube)" },
  "2d": { label: "2D (a flat box)" },
};
function SpaceSelect({ settings, update, what }) {
  return (
    <Select
      label="Space"
      options={ATOM_SPACES}
      value={settings.space}
      onChange={(v) => update("space", v)}
      hint={
        settings.space === "3d"
          ? `${what} move in a cube with the same spacing as the flat box, so densities and collision rates match. Drag the frame to turn it.`
          : `${what} move in a plane, with 3D force laws: quicker to read, but collisions and the energy distribution differ from real gases.`
      }
    />
  );
}
const flatFields = (f) => ({
  electric: { ...f.electric, axis: f.electric.axis.endsWith("z") ? "x" : f.electric.axis },
  magnetic: { ...f.magnetic, axis: f.magnetic.axis === "-z" ? "-z" : "z" },
});

// Starting conditions, grouped by category. Each category is a chip above
// the frame that opens its own small panel. They are the run's initial
// conditions, so they are locked while a run goes on (New setup unlocks
// them); live controls sit on the frame instead.
const shortLabel = (options, key) =>
  String(options[key]?.short || options[key]?.label || key)
    .split(/[:(]/)[0]
    .trim();
const count = (n, what) => `${Number(n).toLocaleString()} ${what}`;
const startTemperature = (ev) =>
  ev === 0 ? "0 K" : `${ev < 10 ? ev.toFixed(2) : ev.toFixed(1)} eV`;
const CHARGE_SIGNS = { positive: "+", negative: "−", neutral: "0" };
const SETUP_GROUPS = {
  classical: [
    {
      key: "particles",
      label: "Particles",
      summary: (s) => count(s.numberOfParticles, "particles"),
    },
    {
      key: "space",
      label: "Space and box",
      summary: (s) =>
        `${s.space.toUpperCase()} · box ${shortLabel(BOX_SIZES, String(Number(s.boxScale) || 1))}`,
    },
    {
      key: "charges",
      label: "Charges and masses",
      summary: (s) => {
        const signs = classicalTypes(s)
          .map((k) => CHARGE_SIGNS[k])
          .join(" ");
        const real = Math.abs(s.masses.positive - REAL_MASS_RATIO) < 0.5 && s.masses.negative === 1;
        return `${signs || "no charges"} · ${real ? "real masses" : "own masses"}`;
      },
    },
    { key: "size", label: "Particle size", summary: (s) => `ε ${s.particleRadius} px` },
    { key: "temperature", label: "Temperature", summary: (s) => startTemperature(s.temperature) },
  ],
  atomic: [
    { key: "nuclei", label: "Nuclei", summary: (s) => count(s.numberOfNuclei, "nuclei") },
    { key: "space", label: "Space", summary: (s) => s.space.toUpperCase() },
    {
      key: "start",
      label: "Start as",
      summary: (s) => (s.start === "plasma" ? "Ionized plasma" : "Neutral atoms"),
    },
    { key: "temperature", label: "Temperature", summary: (s) => startTemperature(s.temperature) },
    {
      key: "massRatio",
      label: "Mass ratio",
      summary: (s) =>
        Number(s.massRatio) === REAL_MASS_RATIO ? "real mₚ/mₑ" : `mₚ/mₑ = ${s.massRatio}`,
    },
  ],
  rings: [
    {
      key: "scenario",
      label: "Start with",
      summary: (s) =>
        shortLabel(SCENARIOS, s.scenario).replace(/^A (.)/, (_, c) => c.toUpperCase()) +
        (s.scenario === "ring" ? "" : ` · ${Number(s.distance).toFixed(2)}× Roche`),
    },
    {
      key: "bodies",
      label: "Planet and moon",
      summary: (s) => `${shortLabel(PLANETS, s.planet)} · ${shortLabel(MOONS, s.moon)}`,
    },
    {
      key: "decay",
      label: "Tidal decay",
      show: (s) => s.scenario !== "comet" && s.scenario !== "ring",
      summary: (s) => `Tidal decay ${s.decay || "off"}`,
    },
    { key: "grains", label: "Grains", summary: (s) => count(s.numberOfParticles, "grains") },
    {
      key: "bounce",
      label: "Bounciness",
      summary: (s) => `${Math.round(s.restitution * 100)}% bounce`,
    },
  ],
  tidal: [
    {
      key: "first",
      label: "First galaxy",
      summary: (s) => `1st: ${shortLabel(GALAXY_TYPES, s.firstType)}`,
    },
    {
      key: "second",
      label: "Second galaxy",
      summary: (s) =>
        `2nd: ${shortLabel(GALAXY_TYPES, s.secondType)}${s.secondSize === "small" ? ", small" : ""}`,
    },
    {
      key: "encounter",
      label: "The encounter",
      summary: (s) => (s.path === "headOn" ? "Head-on" : `Pass at ${s.pericentre} kpc`),
    },
    {
      key: "friction",
      label: "Halo friction",
      summary: (s) => (s.friction ? "Halo friction" : "No halo friction"),
    },
    {
      key: "selfGravity",
      label: "Disc self-gravity",
      summary: (s) => (s.selfGravity ? "Discs self-gravitating" : "Toomre discs"),
    },
    { key: "stars", label: "Stars", summary: (s) => count(s.numberOfParticles, "stars") },
  ],
  galaxy: [
    { key: "type", label: "Galaxy type", summary: (s) => shortLabel(GALAXY_SHAPES, s.type) },
    {
      key: "particles",
      label: "Particles",
      summary: (s) => count(s.numberOfParticles, "particles"),
    },
    { key: "discMass", label: "Disc mass", summary: (s) => `Disc ${s.discMass} × 10¹⁰ M☉` },
    {
      key: "gas",
      label: "Gas",
      summary: (s) => ({ none: "No gas", disc: "Gas disc", cloud: "Gas cloud" })[s.gas] || s.gas,
    },
    {
      key: "blackHole",
      label: "Black hole",
      summary: (s) =>
        ({ none: "No black hole", seed: "Black hole 10⁶ M☉", massive: "Black hole 10⁸ M☉" })[
          s.blackHole
        ] || s.blackHole,
    },
    {
      key: "darkMatter",
      label: "Dark matter",
      summary: (s) => (s.darkMatter ? "Dark matter halo" : "No dark matter"),
    },
  ],
  gravity: [
    { key: "stars", label: "Stars", summary: (s) => count(s.numberOfStars, "stars") },
    { key: "space", label: "Space", summary: (s) => s.space.toUpperCase() },
    {
      key: "structure",
      label: "Starting structure",
      summary: (s) =>
        `${shortLabel(STRUCTURES, s.structure)} · 2K/|W| ${Number(s.virial).toFixed(2)}`,
    },
    { key: "masses", label: "Star masses", summary: (s) => shortLabel(MASS_FUNCTIONS, s.masses) },
    {
      key: "evolution",
      label: "Stellar evolution",
      summary: (s) => `Evolution: ${shortLabel(EVOLUTION_LEVELS, s.evolution)}`,
    },
    {
      key: "starSize",
      label: "Star size",
      summary: (s) => `Stars ~${Math.round(s.starSize * STAR_EXAGGERATION).toLocaleString()}× real`,
    },
  ],
};

// One category's controls (the tab's setup, filtered).
function SetupGroup({ mode, group, settings, update, updateNested, selectedTypes }) {
  const props = { settings, update, group };
  if (mode === "classical")
    return <ClassicalSetup {...props} updateNested={updateNested} selectedTypes={selectedTypes} />;
  if (mode === "atomic") return <AtomicSetup {...props} />;
  // The galaxy type comes with Hubble's tuning fork: click a shape to pick it.
  const fork = (mode === "galaxy" && group === "type") || (mode === "tidal" && group === "first");
  if (mode === "galaxy" || mode === "tidal")
    return (
      <>
        {fork && <GalaxyFork mode={mode} settings={settings} update={update} canPick />}
        {mode === "galaxy" ? <GalaxySetup {...props} /> : <TidalSetup {...props} />}
      </>
    );
  if (mode === "rings") return <RingsSetup {...props} />;
  return <GravitySetup {...props} />;
}

// The strip of starting-condition chips above the frame.
// Content that starts folded on a phone: a <details> with its summary
// there; elsewhere as it is (in a <div> with the summary on top when it has
// a class, or just the content).
function Fold({ folded, className, summary, children }) {
  if (folded) {
    return (
      <details className={className ? `fold ${className}` : "fold"}>
        <summary>{summary}</summary>
        {children}
      </details>
    );
  }
  if (!className) return children;
  return (
    <div className={className}>
      {summary}
      {children}
    </div>
  );
}

function StartBar({
  mode,
  settings,
  update,
  updateNested,
  selectedTypes,
  locked,
  aboutOpen,
  onAbout,
  stacked = false,
}) {
  const [open, setOpen] = useState(null); // { key, left }
  const barRef = useRef(null);
  const shown = locked ? null : open;
  useEffect(() => {
    if (!shown) return undefined;
    const onDown = (e) => {
      if (!barRef.current?.contains(e.target) && !e.target.closest?.(".toast")) setOpen(null);
    };
    const onKey = (e) => {
      if (e.key === "Escape") setOpen(null);
    };
    // Stacked (a phone), closing on touch-down would move the rows below
    // before the tap lands on one of them: close on the click instead.
    const type = stacked ? "click" : "pointerdown";
    document.addEventListener(type, onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener(type, onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [shown, stacked]);
  const groups = (SETUP_GROUPS[mode] || []).filter((g) => !g.show || g.show(settings));
  const current = shown && groups.find((g) => g.key === shown.key);
  // On a phone the panel opens below the buttons: bring it into view.
  const panelRef = useRef(null);
  const shownKey = shown?.key;
  const panel = current ? (
    <StartPanel
      panelRef={panelRef}
      current={current}
      shown={shown}
      stacked={stacked}
      onClose={() => setOpen(null)}
    >
      <SetupGroup
        mode={mode}
        group={current.key}
        settings={settings}
        update={update}
        updateNested={updateNested}
        selectedTypes={selectedTypes}
      />
    </StartPanel>
  ) : null;
  useEffect(() => {
    if (shownKey && window.matchMedia(PHONE_QUERY).matches) {
      panelRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [shownKey]);
  return (
    <div
      ref={barRef}
      className={locked ? "start-bar locked" : "start-bar"}
      role="group"
      aria-label="Starting conditions"
    >
      {stacked && locked ? (
        <details className="start-fold fold">
          <summary className="start-label">
            Starting conditions
            <span className="start-lock">🔒︎ Locked while running</span>
          </summary>
          <div className="start-chips">
            {groups.map((g) => (
              <Fragment key={g.key}>
                <button
                  type="button"
                  className={shown?.key === g.key ? "start-chip active" : "start-chip"}
                  disabled={locked}
                  aria-expanded={shown?.key === g.key}
                  aria-label={`${g.label}: ${g.summary(settings)}`}
                  title={
                    locked
                      ? `${g.label}: locked while the run goes on (New setup to change)`
                      : g.label
                  }
                  onClick={(e) => {
                    const top = e.currentTarget.offsetTop;
                    setOpen((o) => (o?.key === g.key ? null : { key: g.key, top }));
                  }}
                >
                  <span className="start-name">{g.label}</span>
                  <span className="start-value">{g.summary(settings)}</span>
                  {stacked && !locked && (
                    <span className="start-caret" aria-hidden="true">
                      {shown?.key === g.key ? "▾" : "▸"}
                    </span>
                  )}
                </button>
                {stacked && current?.key === g.key && panel}
              </Fragment>
            ))}
          </div>
        </details>
      ) : (
        <>
          <span
            className="start-label"
            title={
              locked
                ? "The run’s initial conditions: locked while it goes on. Press New setup to change them."
                : "The run’s initial conditions: set them, then press Start."
            }
          >
            Starting conditions
            {locked && <span className="start-lock">🔒︎ Locked while running</span>}
          </span>
          <div className="start-chips">
            {groups.map((g) => (
              <Fragment key={g.key}>
                <button
                  type="button"
                  className={shown?.key === g.key ? "start-chip active" : "start-chip"}
                  disabled={locked}
                  aria-expanded={shown?.key === g.key}
                  aria-label={`${g.label}: ${g.summary(settings)}`}
                  title={
                    locked
                      ? `${g.label}: locked while the run goes on (New setup to change)`
                      : g.label
                  }
                  onClick={(e) => {
                    const top = e.currentTarget.offsetTop;
                    setOpen((o) => (o?.key === g.key ? null : { key: g.key, top }));
                  }}
                >
                  <span className="start-name">{g.label}</span>
                  <span className="start-value">{g.summary(settings)}</span>
                  {stacked && !locked && (
                    <span className="start-caret" aria-hidden="true">
                      {shown?.key === g.key ? "▾" : "▸"}
                    </span>
                  )}
                </button>
                {stacked && current?.key === g.key && panel}
              </Fragment>
            ))}
          </div>
        </>
      )}
      <button
        type="button"
        className={aboutOpen ? "about-btn active" : "about-btn"}
        aria-expanded={aboutOpen}
        aria-controls="about-drawer"
        onClick={onAbout}
        title="What this model shows, and what it gets wrong"
      >
        <span className="about-icon" aria-hidden="true">
          ⓘ
        </span>{" "}
        About this model
      </button>
      {!stacked && panel}
    </div>
  );
}

function StartPanel({ panelRef, current, shown, stacked, onClose, children }) {
  return (
    <div
      ref={panelRef}
      className="start-panel"
      role="dialog"
      aria-label={current.label}
      style={{ "--top": `${shown.top}px` }}
    >
      {/* Stacked, its row above is the title. */}
      {!stacked && (
        <div className="dock-head">
          <span className="dock-title">{current.label}</span>
          <button
            type="button"
            className="dock-close"
            onClick={onClose}
            aria-label={`Close ${current.label}`}
          >
            ×
          </button>
        </div>
      )}
      {children}
    </div>
  );
}

// Classical particles' Box size: every side times the factor.
const BOX_SIZES = {
  0.5: { label: "½× (crowded)" },
  0.75: { label: "¾×" },
  1: { label: "1× (standard)" },
  1.5: { label: "1½×" },
  2: { label: "2×" },
  3: { label: "3× (sparse)" },
};

function ClassicalSetup({ settings, update, updateNested, selectedTypes, group }) {
  const g = (k) => !group || group === k;
  const types = classicalTypes(settings);
  const scale = Number(settings.boxScale) || 1;
  const box = atomBox(settings.space, settings.numberOfParticles, scale);
  const packing =
    box.depth > 0
      ? (settings.numberOfParticles * (4 / 3) * Math.PI * settings.particleRadius ** 3) /
        (box.width * box.height * box.depth)
      : (settings.numberOfParticles * Math.PI * settings.particleRadius ** 2) /
        (box.width * box.height);
  const room = box.depth > 0 ? scale ** 3 : scale ** 2;
  const sides =
    box.depth > 0
      ? `a cube ${Math.round(box.width)} px on a side`
      : `${Math.round(box.width)} × ${Math.round(box.height)} px`;
  const realMasses =
    Math.abs(settings.masses.positive - REAL_MASS_RATIO) < 0.5 && settings.masses.negative === 1;
  return (
    <>
      {g("particles") && (
        <>
          <NumberField
            label={`Number of particles (max ${MAX_PARTICLES.toLocaleString()})`}
            value={settings.numberOfParticles}
            max={MAX_PARTICLES}
            onChange={(v) => update("numberOfParticles", v)}
          />
        </>
      )}
      {g("space") && (
        <>
          <SpaceSelect settings={settings} update={update} what="Charges" />
          <Select
            label="Box size"
            options={BOX_SIZES}
            value={String(scale)}
            onChange={(v) => update("boxScale", v)}
            hint={`The box is ${sides}${
              scale === 1
                ? "."
                : `: ${room < 1 ? `${+(1 / room).toFixed(2)}× less` : `${+room.toFixed(2)}× more`} room than the standard one, so the charges meet ${room < 1 ? "more" : "less"} often.`
            } The light is computed through the whole box at the same number of grid cells, so a smaller box shows finer waves.`}
          />
        </>
      )}

      {g("charges") && (
        <>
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
              {ELECTRIC_TO_GRAVITY.toExponential(2)} times weaker than the electric force, so it has
              no visible effect here. For gravity, see the Star cluster tab.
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
        </>
      )}

      {g("size") && (
        <>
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
            Charges are points whose force is smoothed inside ε; neutral particles are hard{" "}
            {settings.space === "3d" ? "spheres" : "disks"} of this radius. ε is the only thing that
            stops a classical atom from collapsing, so its deepest binding is kₑe²/ε ≈{" "}
            {(13.6 / settings.particleRadius).toFixed(1)} eV.
          </small>
          {packing > 0.5 && (
            <small className="hint">
              The box is {Math.round(packing * 100)}% full: some particles may start overlapping.
            </small>
          )}
        </>
      )}

      {g("temperature") && (
        <>
          <LogSlider
            label="Initial temperature"
            min={0.05}
            max={30}
            zero
            value={settings.temperature}
            onChange={(v) => update("temperature", v)}
            format={formatStartTemperature}
          />
        </>
      )}
    </>
  );
}

// 0 eV: every particle starts at rest.
const formatStartTemperature = (ev) =>
  ev === 0 ? "0 K, −273 °C (at rest)" : formatTemperature(ev);

function AtomicSetup({ settings, update, group }) {
  const g = (k) => !group || group === k;
  const nmax = maxLevelFor(settings.numberOfNuclei);
  return (
    <>
      {g("nuclei") && (
        <>
          <NumberField
            label={`Hydrogen nuclei (max ${MAX_NUCLEI.toLocaleString()})`}
            value={settings.numberOfNuclei}
            max={MAX_NUCLEI}
            onChange={(v) => update("numberOfNuclei", v)}
          />
          <small className="hint">
            Levels n = 1…{nmax} fit at this density; larger orbits would overlap the neighbours, so
            they merge into the continuum.
          </small>
        </>
      )}
      {g("space") && (
        <>
          <SpaceSelect settings={settings} update={update} what="Atoms and charges" />
        </>
      )}

      {g("start") && (
        <>
          <Select
            label="Start as"
            options={{
              atoms: { label: "Neutral atoms (n = 1)" },
              plasma: { label: "Ionized plasma" },
            }}
            value={settings.start}
            onChange={(v) => update("start", v)}
          />
        </>
      )}

      {g("temperature") && (
        <>
          <LogSlider
            label="Initial temperature"
            min={0.05}
            max={30}
            value={settings.temperature}
            onChange={(v) => update("temperature", v)}
            format={formatTemperature}
          />
          <small className="hint">
            Ionizing hydrogen takes 13.6 eV, so atoms only excite in a hot gas (a few eV is already
            tens of thousands of kelvin).
          </small>
        </>
      )}

      {g("massRatio") && (
        <>
          <Select
            label="Proton / electron mass ratio"
            options={Object.fromEntries(MASS_RATIOS.map((r) => [String(r.value), r]))}
            value={String(settings.massRatio)}
            onChange={(v) => update("massRatio", Number(v))}
            hint="Electrons move √ratio times faster than protons. A smaller ratio runs much faster and keeps the physics qualitatively the same (a standard plasma-simulation trick)."
          />
        </>
      )}
    </>
  );
}

function GalaxyFork({ mode, settings, update, canPick, compact = false }) {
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
        caption={compact ? undefined : HUBBLE_CAPTION_GALAXY}
        title={compact ? HUBBLE_CAPTION_GALAXY : undefined}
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
      caption={compact ? undefined : HUBBLE_CAPTION_TIDAL}
      title={compact ? HUBBLE_CAPTION_TIDAL : undefined}
    />
  );
}

function RingsSetup({ settings, update, group }) {
  const g = (k) => !group || group === k;
  const planet = PLANETS[settings.planet] || PLANETS.saturn;
  const moon = MOONS[settings.moon] || MOONS.ice;
  const scenario = SCENARIOS[settings.scenario] || SCENARIOS.inside;
  const roche = rocheLimit(planet, moon) / PLANET_RADIUS;
  const rigid = rigidRocheLimit(planet, moon) / PLANET_RADIUS;
  return (
    <>
      {g("scenario") && (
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
              for (const [key, value] of Object.entries(SCENARIOS[v].suggest || {}))
                update(key, value);
            }}
            hint={scenario.hint}
          />
        </>
      )}
      {g("bodies") && (
        <>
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
              format={(v) =>
                `${v.toFixed(2)} × Roche limit (${(v * roche).toFixed(2)} planet radii)`
              }
              hint={
                settings.scenario === "comet"
                  ? "Inside 1 the comet is torn apart as it swings by; further out it only gets stretched. (Never closer than 1.25 planet radii: it would hit the planet.)"
                  : "Below 1 the planet's tide wins; above it, the moon's own gravity."
              }
            />
          )}
        </>
      )}
      {g("decay") && (
        <>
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
        </>
      )}
      {g("grains") && (
        <>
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
        </>
      )}
      {g("bounce") && (
        <>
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
      )}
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

function TidalSetup({ settings, update, group }) {
  const g = (k) => !group || group === k;
  const hasDisc = (t) => t !== "E";
  const path = PATHS[settings.path] || PATHS.pass;
  return (
    <>
      {g("first") && (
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
        </>
      )}

      {g("second") && (
        <>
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
        </>
      )}

      {g("encounter") && (
        <>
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
        </>
      )}
      {g("friction") && (
        <>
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
        </>
      )}
      {g("selfGravity") && (
        <>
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
        </>
      )}
      {g("stars") && (
        <>
          <NumberField
            label={`Stars (max ${(settings.selfGravity ? MAX_SELF_GRAVITY_STARS : MAX_TIDAL_STARS).toLocaleString()})`}
            value={settings.numberOfParticles}
            max={settings.selfGravity ? MAX_SELF_GRAVITY_STARS : MAX_TIDAL_STARS}
            onChange={(v) => update("numberOfParticles", v)}
          />
        </>
      )}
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

function GalaxySetup({ settings, update, group }) {
  const g = (k) => !group || group === k;
  const shape = GALAXY_SHAPES[settings.type] || GALAXY_SHAPES.disc;
  return (
    <>
      {g("type") && (
        <>
          <Select
            label="Type"
            options={GALAXY_SHAPES}
            value={settings.type}
            onChange={(v) => pickGalaxyShape(v, settings, update)}
            hint={shape.hint}
          />
        </>
      )}
      {g("particles") && (
        <>
          <NumberField
            label={`Particles (max ${MAX_GALAXY_PARTICLES.toLocaleString()})`}
            value={settings.numberOfParticles}
            max={MAX_GALAXY_PARTICLES}
            onChange={(v) => update("numberOfParticles", v)}
          />
          <small className="hint">
            Each particle stands for a whole population of stars (millions of suns), not a single
            star: a real galaxy has ~10¹¹ stars.
          </small>
        </>
      )}
      {g("discMass") && (
        <>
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
        </>
      )}
      {g("gas") && (
        <>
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
        </>
      )}
      {g("blackHole") && (
        <>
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
        </>
      )}
      {g("darkMatter") && (
        <>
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
      )}
    </>
  );
}

function GravitySetup({ settings, update, group }) {
  const g = (k) => !group || group === k;
  const exaggeration = Math.round(settings.starSize * STAR_EXAGGERATION);
  return (
    <>
      {g("stars") && (
        <>
          <NumberField
            label={`Number of stars (max ${MAX_STARS.toLocaleString()})`}
            value={settings.numberOfStars}
            max={MAX_STARS}
            onChange={(v) => update("numberOfStars", v)}
          />
        </>
      )}

      {g("space") && (
        <>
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
        </>
      )}
      {g("structure") && (
        <>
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
            format={(v) =>
              `${v.toFixed(2)}${v === 1 ? " (equilibrium)" : v < 0.3 ? " (cold)" : ""}`
            }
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
        </>
      )}

      {g("masses") && (
        <>
          <Select
            label="Star masses"
            options={MASS_FUNCTIONS}
            value={settings.masses}
            onChange={(v) => update("masses", v)}
            hint="Salpeter: mostly light stars and a few heavy ones, as in real clusters. Needed for mass segregation and an interesting HR diagram."
          />
        </>
      )}
      {g("evolution") && (
        <>
          <Select
            label="Stellar evolution"
            options={EVOLUTION_LEVELS}
            value={settings.evolution}
            onChange={(v) => update("evolution", v)}
            hint="Stars age, become giants and die as white dwarfs or neutron stars. Real lifetimes are millions to billions of years, so evolution can run faster than the dynamics."
          />
        </>
      )}

      {g("starSize") && (
        <>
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
      )}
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

function Legend({
  mode,
  nmax,
  settings,
  zoom = 1,
  velocityMap = false,
  originColors = false,
  allLight = false,
}) {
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
        <span className="hint">
          (excited atoms: a soft glow in their level’s colour, brightest for n = 2)
        </span>
        {allLight ? (
          <span
            className="legend-levels"
            title="Photons: the visible Balmer lines in their true colour, the invisible series in false colours (Lyman ultraviolet, Paschen and Brackett infrared)."
          >
            photons:
            <span>
              <span className="dot" style={{ background: "rgb(190,150,255)" }} />
              UV
            </span>
            <span>
              <span className="dot visible-light" />
              visible
            </span>
            <span>
              <span className="dot" style={{ background: "rgb(255,150,40)" }} />
              IR
            </span>
          </span>
        ) : (
          <span className="hint">photons: only the visible ones, as the eye sees them</span>
        )}
        {settings.beam?.on && (
          <span
            className="legend-levels"
            title="A lamp outside the box shines white light in through the left side; a spectrometer outside the right side catches what gets through (the Spectrometer chart)."
          >
            <span>
              <span className="dot" style={{ background: "rgb(255,242,204)" }} />
              lamp (outside, left)
            </span>
            <span>
              <span className="dot" style={{ background: "rgb(255,255,240)" }} />
              white light
            </span>
            <span>
              <span className="dot" style={{ background: "rgb(115,230,255)" }} />
              spectrometer (outside, right)
            </span>
          </span>
        )}
        <FieldsLegend fields={settings.fields} />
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
      <FieldsLegend fields={settings.fields} />
    </div>
  );
}

// The fields that are on, with their direction.
function FieldsLegend({ fields }) {
  const on = Object.entries(FIELD_KINDS).filter(([kind]) => fields?.[kind]?.on);
  if (!on.length) return null;
  return (
    <span className="hint">
      {on
        .map(
          ([kind, spec]) =>
            `${spec.symbol} ${formatPower(fields[kind].strength, spec.unit)} ${FIELD_AXES[fields[kind].axis]?.glyph ?? ""}`,
        )
        .join(" · ")}
    </span>
  );
}

// Field strengths in powers of ten: 1.0 × 10⁸ V/m.
const SUPERSCRIPT = {
  "-": "⁻",
  0: "⁰",
  1: "¹",
  2: "²",
  3: "³",
  4: "⁴",
  5: "⁵",
  6: "⁶",
  7: "⁷",
  8: "⁸",
  9: "⁹",
};
function formatPower(v, unit) {
  if (v >= 1 && v < 1e4)
    return `${v.toLocaleString(undefined, { maximumSignificantDigits: 3 })} ${unit}`;
  const e = Math.floor(Math.log10(v));
  const m = v / 10 ** e;
  const exp = String(e)
    .split("")
    .map((c) => SUPERSCRIPT[c])
    .join("");
  return `${m.toFixed(1)} × 10${exp} ${unit}`;
}

const FIELD_KINDS = {
  electric: {
    symbol: "E",
    label: "Electric field",
    unit: "V/m",
    min: 1e5,
    max: 1e11,
    flatAxes: ["x", "-x", "y", "-y"],
  },
  magnetic: {
    symbol: "B",
    label: "Magnetic field",
    unit: "T",
    min: 1,
    max: 1e4,
    flatAxes: ["z", "-z"],
  },
};
// Field directions as seen at the starting view: x to the right, y down,
// and (right-handed) z into the screen. In 3D an arrow in the box shows
// the field as the box turns.
const FIELD_AXES = {
  x: { glyph: "→", label: "+x: to the right" },
  "-x": { glyph: "←", label: "−x: to the left" },
  y: { glyph: "↓", label: "+y: down" },
  "-y": { glyph: "↑", label: "−y: up" },
  z: { glyph: "⊗", label: "+z: into the screen" },
  "-z": { glyph: "⊙", label: "−z: out of the screen" },
};

// What a field does, in numbers a reader can check.
function fieldNote(kind, f, mode, massRatio) {
  if (kind === "electric") {
    const top = highestLevelIn(f.strength / E_ATOMIC_UNIT);
    if (mode !== "atomic") {
      return "Pushes positive charges along the axis and negative ones against it. In the box they pile up on opposite walls, and their own field partly cancels the outside one (screening).";
    }
    if (top < 1) return "Strong enough to tear the electron off every level, even n = 1.";
    const next = formatPower(ionizationField(top + 1) * E_ATOMIC_UNIT, "V/m");
    return `Atoms in levels above n = ${top} lose their electron (classically, it spills over the saddle the field opens: F ≥ 1/(16·n⁴) atomic units, ${next} for n = ${top + 1}). Lines split by the Stark effect.`;
  }
  // Electron cyclotron period, in frames of this tab and in real time.
  const me = 1 / massRatio;
  const frames = (2 * Math.PI * atomicTime(me) * B_ATOMIC_UNIT) / f.strength;
  const seconds = (2 * Math.PI * B_ATOMIC_UNIT * AU_TIME_S) / f.strength;
  const zeeman = 5.788e-5 * f.strength;
  return `Electrons circle around it once every ${frames < 10 ? frames.toFixed(1) : Math.round(frames).toLocaleString()} frames (${formatPower(seconds, "s")} of real time); ${mode === "atomic" ? `protons ${massRatio.toFixed(0)}×` : "heavier charges proportionally"} slower.${mode === "atomic" ? ` Lines split by the Zeeman effect: μ_B·B = ${zeeman < 0.1 ? zeeman.toPrecision(2) : zeeman.toFixed(2)} eV.` : ""}`;
}

// The live controls of the atom tabs, on the frame: the external fields and
// the charges' own magnetism. They work before Start and while the
// simulation runs; nothing restarts.
// The felt light's source: kind, photon energy, strength and direction.
// The Bohr tab's white light from outside: on/off and how many photons a
// frame it sends in through the left side.
function BeamControls({ beam, explain, onChange }) {
  return (
    <div className="dock-field own">
      <span className="dock-label" id="dock-beam">
        White light
      </span>
      <div className="dock-row dock-axes" role="radiogroup" aria-labelledby="dock-beam">
        {[
          [false, "Off"],
          [true, "On"],
        ].map(([on, label]) => (
          <button
            key={label}
            type="button"
            role="radio"
            aria-checked={beam.on === on}
            className={beam.on === on ? "active wide" : "wide"}
            onClick={() => onChange({ ...beam, on })}
          >
            {label}
          </button>
        ))}
      </div>
      {beam.on && (
        <div className="dock-row">
          <LogRange
            label="White light brightness"
            min={10}
            max={1000}
            value={beam.brightness}
            onChange={(v) => onChange({ ...beam, brightness: v })}
          />
          <span className="dock-value">{Math.round(beam.brightness)} photons/frame</span>
        </div>
      )}
      {explain && (
        <small className="dock-note">
          A lamp outside the box shines white light in through the left side; a spectrometer outside
          the right side records what comes out (the Spectrometer chart). Atoms take photons at
          their lines and send them off in any direction, so the lines show as dark gaps. For a
          see-through box, set the walls black and at 0 K: then no light comes back from them.
        </small>
      )}
    </div>
  );
}

function SourceControls({ source, flat, explain, onChange }) {
  const set = (key, value) => onChange({ ...source, [key]: value });
  // an antenna has an axis, not a direction
  const antenna = source.kind === "antenna";
  const axes = antenna
    ? flat
      ? ["x", "y"]
      : ["x", "y", "z"]
    : flat
      ? FIELD_KINDS.electric.flatAxes
      : Object.keys(FIELD_AXES);
  const chosen = antenna ? source.axis.replace("-", "") : source.axis;
  const on = source.kind !== "off";
  return (
    <div className="dock-field own">
      <span className="dock-label" id="dock-source">
        Light source
      </span>
      <div className="dock-row dock-axes" role="radiogroup" aria-labelledby="dock-source">
        {SOURCE_KINDS.map(([key, label]) => (
          <button
            key={key}
            type="button"
            role="radio"
            aria-checked={source.kind === key}
            className={source.kind === key ? "active wide" : "wide"}
            onClick={() => set("kind", key)}
          >
            {label}
          </button>
        ))}
      </div>
      {on && (
        <>
          <div className="dock-row">
            <LogRange
              label="Photon energy of the source"
              min={0.1}
              max={20}
              value={source.energy}
              onChange={(v) => set("energy", v)}
            />
            <span className="dock-value">{formatPhoton(source.energy)}</span>
          </div>
          <div className="dock-row">
            <LogRange
              label="Field strength of the source's wave"
              min={1e6}
              max={1e11}
              value={source.strength}
              onChange={(v) => set("strength", v)}
            />
            <span className="dock-value">{formatPower(source.strength, "V/m")}</span>
          </div>
          <div
            className="dock-row dock-axes"
            role="radiogroup"
            aria-label={source.kind === "plane" ? "Direction the wave travels" : "Antenna axis"}
          >
            {axes.map((a) => (
              <button
                key={a}
                type="button"
                role="radio"
                aria-checked={chosen === a}
                aria-label={FIELD_AXES[a].label}
                className={chosen === a ? "active" : ""}
                onClick={() => set("axis", a)}
                title={
                  source.kind === "plane"
                    ? `Travels ${FIELD_AXES[a].label}`
                    : `Antenna along ${FIELD_AXES[a].label.split(":")[0]}`
                }
              >
                {FIELD_AXES[a].glyph}
              </button>
            ))}
          </div>
        </>
      )}
      {on && explain && (
        <small className="dock-note">
          {source.kind === "plane"
            ? "A plane wave enters through the wall behind it and crosses the box; the field strength is its E as it enters. The walls absorb it, or reflect it if you make them shiny."
            : "An oscillating dipole at the box's centre (a tiny antenna): close by its field is strong and falls as 1/r³; farther out it sends light, strongest across its axis. The field strength is that light's E halfway to the walls."}
        </small>
      )}
    </div>
  );
}

function FieldDock({
  mode,
  live,
  space,
  massRatio,
  startTemperature,
  share,
  fastest,
  light,
  lightOnGpu,
  running,
  inline,
  onChange,
  onDismiss,
}) {
  const [openState, setOpenState] = useState(!inline);
  // A popover (a phone's Fields button): always open, and closing it closes
  // the popover.
  const open = onDismiss ? true : openState;
  const setOpen = onDismiss
    ? (v) => {
        if (!(typeof v === "function" ? v(true) : v)) onDismiss();
      }
    : setOpenState;
  const [explain, setExplain] = useState(false);
  const dockRef = useRef(null);
  // Floating over the frame it folds up on a tap outside it. In the page
  // (a phone, not fullscreen) it stays: folding would move what was tapped.
  useDismiss(
    open && !inline,
    dockRef,
    () => setOpen(false),
    onDismiss ? ".fields-toggle" : undefined,
  );
  const flat = space !== "3d";
  const frameFs = (AU_TIME_S / atomicTime(1 / massRatio)) * 1e15;
  const { fields } = live;
  const wallTemperature = live.wallTemperature ?? startTemperature ?? 0;
  const lightMode =
    live.light === false || live.light === "off" ? "off" : live.light === "felt" ? "felt" : "drawn";
  const summary = Object.entries(FIELD_KINDS)
    .filter(([kind]) => fields[kind].on)
    .map(([kind, spec]) => `${spec.symbol} ${FIELD_AXES[fields[kind].axis].glyph}`);
  if (live.magnetism !== "off") summary.push("own B");
  return (
    <div
      ref={dockRef}
      className={open ? "field-dock open" : "field-dock"}
      role="group"
      aria-label="Fields"
    >
      <div className="dock-head">
        <button
          type="button"
          className="dock-title"
          aria-expanded={open}
          onClick={() => setOpen((o) => !o)}
          title={open ? "Hide the field controls" : "Show the field controls"}
        >
          Fields{" "}
          <span className="dock-summary">{summary.length ? summary.join(" · ") : "off"}</span>
          <span aria-hidden="true">{open ? "▾" : "▸"}</span>
        </button>
        {open && (
          <button
            type="button"
            className={explain ? "dock-explain active" : "dock-explain"}
            aria-pressed={explain}
            onClick={() => setExplain((e) => !e)}
            title={explain ? "Hide the explanations" : "Explain what each field does"}
          >
            ?
          </button>
        )}
      </div>
      {open && (
        <div className="dock-body">
          {Object.entries(FIELD_KINDS).map(([kind, spec]) => {
            const f = fields[kind];
            const set = (key, value) =>
              onChange({ fields: { ...fields, [kind]: { ...f, [key]: value } } });
            const axes = flat ? spec.flatAxes : Object.keys(FIELD_AXES);
            return (
              <div key={kind} className={`dock-field ${kind}`}>
                <div className="dock-row">
                  <button
                    type="button"
                    className={f.on ? "dock-switch active" : "dock-switch"}
                    aria-pressed={f.on}
                    onClick={() => set("on", !f.on)}
                    title={`${spec.label}: ${f.on ? "on (click to switch off)" : "off (click to switch on)"}`}
                  >
                    {spec.symbol}
                  </button>
                  <LogRange
                    label={`${spec.label} strength`}
                    min={spec.min}
                    max={spec.max}
                    value={f.strength}
                    onChange={(v) => set("strength", v)}
                  />
                  <span className="dock-value">{formatPower(f.strength, spec.unit)}</span>
                </div>
                <div
                  className="dock-row dock-axes"
                  role="radiogroup"
                  aria-label={`${spec.label} direction`}
                >
                  {axes.map((a) => (
                    <button
                      key={a}
                      type="button"
                      role="radio"
                      aria-checked={f.axis === a}
                      aria-label={FIELD_AXES[a].label}
                      className={f.axis === a ? "active" : ""}
                      onClick={() => set("axis", a)}
                      title={`${FIELD_AXES[a].label}${flat ? "" : " (at the starting view; the arrow in the box turns with it)"}`}
                    >
                      {FIELD_AXES[a].glyph}
                    </button>
                  ))}
                </div>
                {f.on && explain && (
                  <small className="dock-note">{fieldNote(kind, f, mode, massRatio)}</small>
                )}
              </div>
            );
          })}
          <div className="dock-field own">
            <span
              className="dock-label"
              title="Every moving charge makes a magnetic field (Biot–Savart) that bends the paths of the others"
            >
              Charges’ own magnetism
            </span>
            <div
              className="dock-row dock-axes"
              role="radiogroup"
              aria-label="Charges’ own magnetism"
            >
              {Object.entries(MAGNETISM_LEVELS).map(([key, level]) => (
                <button
                  key={key}
                  type="button"
                  role="radio"
                  aria-checked={live.magnetism === key}
                  className={live.magnetism === key ? "active wide" : "wide"}
                  onClick={() => onChange({ magnetism: key })}
                >
                  {level.label}
                </button>
              ))}
            </div>
            {live.magnetism !== "off" && running && share > 0 && (
              <small className="dock-note">
                Magnetic forces between the charges: {formatShare(share)} of the electric ones
                (rms).
              </small>
            )}
            {live.magnetism !== "off" && running && fastest > 0.3 && (
              <small className="dock-note warn">
                The fastest charge reaches {fastest.toFixed(2)} c: beyond the slow-charge
                approximation (Biot–Savart), so treat its magnetism as rough.
              </small>
            )}
            {explain && (
              <small className="dock-note">
                Moving charges make magnetic fields too, so parallel currents attract. At the real c
                that pull is about (v/c)² ≈ 1/20,000 of the electric force here; lowering c
                exaggerates it, as for the radiation.
              </small>
            )}
          </div>
          <div className="dock-field own">
            <span className="dock-label" id="dock-radiation">
              Radiation
            </span>
            <div className="dock-row dock-axes" role="radiogroup" aria-labelledby="dock-radiation">
              {Object.entries(RADIATION_LEVELS).map(([key, level]) => (
                <button
                  key={key}
                  type="button"
                  role="radio"
                  aria-checked={live.radiation === key}
                  className={live.radiation === key ? "active wide" : "wide"}
                  onClick={() => onChange({ radiation: key })}
                >
                  {level.label}
                </button>
              ))}
            </div>
            {mode === "classical" && live.radiation !== "off" && (
              <>
                <span className="dock-label" id="dock-light">
                  Light
                </span>
                <div className="dock-row dock-axes" role="radiogroup" aria-labelledby="dock-light">
                  {LIGHT_MODES.map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      role="radio"
                      aria-checked={lightMode === key}
                      className={lightMode === key ? "active wide" : "wide"}
                      onClick={() => onChange({ light: key })}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </>
            )}
            {mode === "classical" &&
              live.radiation !== "off" &&
              lightMode !== "off" &&
              light === "many" && (
                <small className="dock-note warn">
                  Too many particles to follow their light (at most 2,048).
                </small>
              )}
            {mode === "classical" &&
              live.radiation !== "off" &&
              lightMode !== "off" &&
              light === "gpu" && (
                <small className="dock-note warn">
                  This browser’s graphics can’t draw the light.
                </small>
              )}
            {mode === "classical" && lightMode === "felt" && light === "feltLevel" && (
              <small className="dock-note warn">
                The light can act on the charges only at c ÷ 10 or c ÷ 30 (at the others its waves
                are too short or too fast for the grid): it is only drawn.
              </small>
            )}
            {mode === "classical" && lightMode === "felt" && light === "feltGpu" && (
              <small className="dock-note warn">
                This browser’s graphics can’t run the light’s grid: it is only drawn.
              </small>
            )}
            {mode === "classical" && lightMode === "felt" && light === "felt" && !lightOnGpu && (
              <small className="dock-note warn">
                The light’s grid runs without the graphics card here, so very slowly.
              </small>
            )}
            {explain && (
              <small className="dock-note">
                {mode === "atomic"
                  ? "Excited atoms emit photons at hydrogen’s real rates. Rates grow as 1/c³, so a smaller c shows it within seconds."
                  : lightMode === "felt"
                    ? "Maxwell’s equations on a grid: the light the charges emit pushes on the other charges and back on its source, reflects off the walls and is absorbed by them. Slow: each frame takes about a hundred grid steps."
                    : "Accelerating charges radiate (Larmor), and their light spreads at c and interferes. Power grows as 1/c³, so a smaller c shows it within seconds; light still crosses the box in a few frames, so slow the playback down to watch the waves travel."}
              </small>
            )}
          </div>
          {mode === "classical" && lightMode === "felt" && (
            <SourceControls
              source={{ ...DEFAULT_SOURCE, ...live.source }}
              flat={flat}
              explain={explain}
              onChange={(source) => onChange({ source })}
            />
          )}
          <div className="dock-field own">
            <span className="dock-label">Walls</span>
            <div className="dock-row">
              <LogRange
                label="Wall temperature"
                min={0.05}
                max={30}
                zero
                value={wallTemperature}
                onChange={(v) => onChange({ wallTemperature: v })}
              />
              <span className="dock-value">{formatWallTemperature(wallTemperature)}</span>
            </div>
            {(mode === "atomic" || (mode === "classical" && lightMode === "felt")) && (
              <div className="dock-row">
                <input
                  type="range"
                  aria-label="Wall absorption"
                  min={0}
                  max={mode === "atomic" ? 1 : 2}
                  step={0.05}
                  value={
                    mode === "atomic" ? Math.min(1, live.absorption ?? 1) : (live.absorption ?? 1)
                  }
                  onChange={(e) => onChange({ absorption: parseFloat(e.target.value) })}
                />
                <span className="dock-value">
                  {formatAbsorption(
                    mode === "atomic" ? Math.min(1, live.absorption ?? 1) : (live.absorption ?? 1),
                  )}
                </span>
              </div>
            )}
            {explain && (
              <small className="dock-note">
                The walls have a temperature of their own, the starting one until you move this.
                Anything touching a wall is shaken by the wall’s atoms until it moves at the wall’s
                temperature: at 0 K the walls soak up the motion, and charges a field presses
                against them settle there; hotter walls heat the gas.
                {mode === "classical" && lightMode === "felt"
                  ? " With the light felt, the walls are also a resistive metal: absorption sets how much light they soak up (mirror at the left, black at about the middle). Their thermal noise makes them glow at their temperature, and classically every wave the box can hold then takes the same energy kT: the box fills with light, mostly ultraviolet, the ultraviolet catastrophe that quantum physics cures."
                  : ""}
                {mode === "atomic"
                  ? " Photons reaching a wall are absorbed with the walls’ absorption (black at the right) and otherwise reflect as off a mirror. Walls emit exactly as well as they absorb (Kirchhoff’s law): hot walls fill the box with Planck’s thermal light, which excites and ionizes the atoms (the atom flashes). It isn’t drawn as photons. A mirror box (left) neither takes nor gives light."
                  : ""}
              </small>
            )}
          </div>
          {mode === "atomic" && (
            <BeamControls
              beam={{ ...LIVE_DEFAULTS.beam, ...live.beam }}
              explain={explain}
              onChange={(beam) => onChange({ beam })}
            />
          )}
          {explain && (
            <small className="dock-note dock-footer">
              Real units: one frame ≈ {frameFs.toPrecision(2)} fs of the{" "}
              {mode === "atomic" ? "atoms’" : "charges’"} time. Lab magnets reach about 45 T; air
              breaks down at about 3 × 10⁶ V/m.
            </small>
          )}
        </div>
      )}
    </div>
  );
}

// The light of Classical particles: not drawn, drawn, or acting on the
// charges (Maxwell's equations on a grid).
const SOURCE_KINDS = [
  ["off", "Off"],
  ["plane", "Plane wave"],
  ["antenna", "Antenna"],
];
// The flat world has no z: a source along z points along x there.
const flatSource = (src) =>
  src && (src.axis === "z" || src.axis === "-z") ? { ...src, axis: "x" } : src;
const formatPhoton = (ev) =>
  `${ev < 1 ? ev.toFixed(2) : ev.toPrecision(3)} eV · ${formatWavelength(1239.84 / ev)}`;
const formatWavelength = (nm) =>
  nm >= 1000 ? `${(nm / 1000).toPrecision(3)} µm` : `${Math.round(nm)} nm`;
const LIGHT_MODES = [
  ["off", "Not drawn"],
  ["drawn", "Drawn"],
  ["felt", "Drawn and felt"],
];
const formatAbsorption = (a) =>
  a <= 0 ? "mirror" : a >= 0.95 && a <= 1.05 ? "black" : `${a.toFixed(2)}`;

// The walls' temperature, short enough for the frame's panel.
const formatWallTemperature = (ev) =>
  ev <= 0 ? "0 K" : `${Math.round(ev * KELVIN_PER_EV).toLocaleString()} K`;

const formatShare = (r) =>
  r >= 0.01 ? `${(100 * r).toPrecision(2)}%` : `1/${Math.round(1 / r).toLocaleString()}`;

// A logarithmic slider without a label row (for the frame's controls).
// With zero, its far left end is 0.
function LogRange({ label, min, max, value, onChange, zero = false }) {
  const steps = 1000;
  const first = zero ? 1 : 0;
  const toPos = (v) =>
    zero && v <= 0 ? 0 : first + (Math.log(v / min) / Math.log(max / min)) * (steps - first);
  const fromPos = (p) => {
    if (zero && p <= 0) return 0;
    const v = min * (max / min) ** ((p - first) / (steps - first));
    const mag = 10 ** (Math.floor(Math.log10(v)) - 2);
    return Math.round(v / mag) * mag;
  };
  return (
    <input
      type="range"
      aria-label={label}
      min={0}
      max={steps}
      step={1}
      value={toPos(value)}
      onChange={(e) => onChange(fromPos(parseFloat(e.target.value)))}
    />
  );
}

function Limits({ mode, charts, settings, light, running }) {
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
          {settings.radiation !== "off" && light !== "felt" && (
            <li>
              <strong>Radiation reaction at low speed.</strong> Each charge feels the
              Landau–Lifshitz recoil, which follows how its acceleration changes. It leaves out
              relativity and the change of the other charges’ magnetic fields, and it is only valid
              while a charge loses a small share of its energy per turn (not at c ÷ 100 in tight
              orbits).
            </li>
          )}
          {settings.radiation !== "off" && light === "drawn" && (
            <li>
              <strong>Light drawn, not felt.</strong> The waves are the radiation fields of slow
              charges (no relativistic beaming), on a grid of cells (coarser in 3D, where the whole
              volume is computed, so the shortest waves blur out sooner). They don’t push the
              charges and pass through the walls. After a change of c, the light already on its way
              keeps its old speed, and it doesn’t interfere with the new light. Brightness is on one
              fixed scale of intensity, so a lone charge looks dim, and at the real c the light is
              far too weak to see.
            </li>
          )}
          {settings.radiation !== "off" && light === "drawn" && (
            <li>
              <strong>Colours from the local frequency.</strong> Each wave takes the colour of its
              photons, ħω, from how fast its charge’s acceleration was changing, Doppler-shifted.
              That is exact for an orbit and only a typical value otherwise; it isn’t a full
              spectrum. The light is drawn as bright as the eye sees it, so infrared and ultraviolet
              don’t show and deep red and violet glow dimly; the Emitted spectrum chart shows all of
              it.
            </li>
          )}
          {settings.radiation !== "off" && light === "felt" && (
            <>
              <li>
                <strong>Light on a grid.</strong> Maxwell’s equations are solved on a grid of 5 px
                cells (12.5 px in the flat box, a thin slab). Each charge is a cloud about 1.6 cells
                wide: closer than a few cells, charges push each other directly (Coulomb), farther
                away through the grid, with the light’s delay. Magnetism between charges closer than
                about a cell is lost, and the shortest waves the grid can carry travel a little
                slower than c. Only c ÷ 10 and c ÷ 30: at the real c a frame would need thousands of
                grid steps.
              </li>
              <li>
                <strong>Resistive walls.</strong> Beyond the box lies a gap of empty cells, then a
                resistive layer that absorbs light (or reflects it, as its absorption is lowered).
                Charges passing near a wall drive currents in it and are braked (their image
                currents heat it): with cold walls most of “Radiated” is this, not light. “Radiated”
                counts all the energy the field gives the walls, net (a source’s light included):
                negative when hot walls fill the box.
              </li>
              <li>
                <strong>The ultraviolet catastrophe.</strong> The walls’ atoms jiggle at the wall
                temperature (thermal noise), so they glow, and classically every wave the grid can
                carry gets the same energy, kT: hot walls fill the box with light, mostly
                ultraviolet at the grid’s shortest waves (Rayleigh–Jeans). Real light in a box stays
                far dimmer (Planck); only quantum physics fixes this. Classically the box glows
                visibly at any wall temperature.
              </li>
              <li>
                <strong>Colours from five bands.</strong> The light is split into five bands, 450 to
                650 nm, and coloured from them as the eye would see it. Visible light here is as
                long as the box, so a band holds only a few of its waves and the glow shows patches.
              </li>
              <li>
                <strong>A spectrum from about 160 points.</strong> The chart of the light the walls
                take samples the field at about 160 points just inside them, each standing for its
                share of the walls, in windows of about 10 frames (so it resolves about 0.13 eV at c
                ÷ 30). Its total follows the walls’ absorption on average, not exactly: with hot
                walls it is noisy, and the light they warm inside themselves never reaches the
                points.
              </li>
              <li>
                <strong>Light sources.</strong> The plane wave is made by a one-way sheet at the
                box’s edge (the standard way to send a wave into such a grid); the side walls cut
                its edges, so it spreads a little at its borders. Even “black” walls reflect waves
                much longer than their resistive layer is thick: visible light, about 40 cells long,
                comes back with about 40% of its field. The antenna is a dipole on one grid edge, so
                its near field closer than a few cells is the grid’s, not a point dipole’s. Photon
                energies whose waves are only a few cells long travel slower than c on the grid. The
                energy a source gives the light comes from outside and is booked as such.
              </li>
            </>
          )}
          {settings.radiation !== "off" && (
            <li>
              <strong>Pairs that shrink to nothing.</strong> Classical pairs shrink as they radiate,
              so they collide less and less, and some heat in their motion stays trapped. Real atoms
              keep their size.
            </li>
          )}
          <li>
            <strong>Ever-smaller time steps.</strong> Tighter orbits are faster, so the run slows
            down (“slow motion”) instead of losing accuracy.
          </li>
          {settings.space !== "3d" && (
            <li>
              <strong>A 2D world.</strong> 3D force laws in a plane. Choose 3D in the setup for real
              space.
            </li>
          )}
          <FieldLimits magnetism={settings.magnetism} />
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
            full quantum mechanics. So does the absorption strength of each line, from Einstein’s
            relation to those rates.
          </li>
          <li>
            <strong>Photons as particles.</strong> Each photon the atoms emit flies in a straight
            line and is absorbed by the first atom in the right level whose cross-section it
            crosses: no waves. Light above an atom’s ionization energy can ionize it, with Kramers’
            cross-section (up to about 20% above hydrogen’s exact one near the edge), and free
            electrons can be captured with a photon given off, at the rate detailed balance with
            that sets (Milne’s relation); the electron leaves from the edge of the top level’s
            binding range, where every ionization here starts. Saha’s share on the levels chart
            assumes one temperature for gas and light. A photon passing an atom in its line’s upper
            level can stimulate a twin (same direction, Einstein’s relation fixes the odds). The box
            holds at most 8,192 photons. Free electrons and protons don’t scatter photons (no
            Compton or Thomson scattering; here a photon would fly about 160 box widths before an
            electron scattered it). A line’s cross-section reaches tens of px, so a photon vanishes
            where its path passes nearest the atom that takes it: a fading streak and a flash show
            which atom that was (a real photon of these lines is a wave wider than the box, with no
            sharp point of absorption). Line shapes are Lorentzian (natural width) plus the atoms’
            own Doppler shifts; collisions don’t broaden them. With c lowered, photons are slower
            too and take visible time to cross the box. The walls absorb a photon with their
            absorption and otherwise reflect it like a mirror, whatever its colour or angle.
          </li>
          <li>
            <strong>The walls’ light as a steady bath.</strong> Hot walls fill the box with Planck’s
            radiation at their temperature, held as a field rather than as photons, so it isn’t
            drawn: an atom that takes from it just flashes. It fills the box in a few light-crossing
            times (slower for walls that absorb less; a mirror box keeps what it holds) and always
            has the walls’ current spectrum. Atoms absorb from it, are stimulated by it and are
            ionized by it at the exact rates (Einstein’s and Kramers’), but they don’t dim it, and
            the light they emit flies on top of it. An atom too close to a wall to fit the bigger
            orbit doesn’t absorb from it. With c lowered the box holds divisor³ times more light, as
            it would if light really were that slow.
          </li>
          <li>
            <strong>An ideal lamp and spectrometer.</strong> A lamp outside the box sends its white
            light in through the middle of the left side, all moving straight along the box, and the
            spectrometer sees everything that leaves by the right side, with no window to reflect or
            absorb. Its photons are drawn more often near the lines and each is counted with the
            weight that undoes that, so the chart shows the true transmission with less noise. It
            forgets over about 400 frames, so it shows the gas as it is now. Light the atoms re-emit
            isn’t counted, even the little that heads along the beam. The stream outside the box is
            only drawn: before the box it shows the lamp’s rate, after it the share the spectrometer
            receives.
          </li>
          <li>
            <strong>Smoothed charges.</strong> Free charges’ Coulomb force is smoothed inside 6 a₀,
            where the Bohr levels take over.
          </li>
          {settings.space !== "3d" && (
            <li>
              <strong>A 2D world.</strong> 3D force laws in a plane. Choose 3D in the setup for real
              space.
            </li>
          )}
          <li>
            <strong>First-order line shifts.</strong> Stark and Zeeman shifts are the linear ones
            (Pauli’s two-spin formula): no quadratic (diamagnetic) Zeeman effect, no electron spin
            or fine structure, and decays keep only the Δ(m₁ + m₂) = 0, ±1 rule. Above a few hundred
            tesla the highest levels would really start to mix.
          </li>
          <li>
            <strong>Shifts from the lab fields.</strong> The motional field v × B ionizes moving
            atoms, but line shifts use the lab’s E and B only. The plasma’s own microfield counts
            only through the density cut-off on the levels.
          </li>
          <FieldLimits magnetism={settings.magnetism} />
        </ul>
      )}
    </div>
  );
}

// Limits shared by both atom tabs' fields.
function FieldLimits({ magnetism = "off" }) {
  const own = magnetism !== "off";
  return (
    <>
      <li>
        <strong>Uniform, steady fields.</strong> The outside E and B are the same everywhere and
        change only when you change them: no waves and no light pressure.
      </li>
      {own ? (
        <li>
          <strong>Slow-charge magnetism only.</strong> Each moving charge makes the magnetic field
          of a slow point charge (Biot–Savart), and the others feel it. Left out: induction
          (changing currents making electric fields), retardation (fields travel at c, not
          instantly) and radiation between the charges. These forces do no work, so the energy check
          is unchanged; the charges’ momentum alone isn’t conserved, because the field carries
          momentum too.
        </li>
      ) : (
        <li>
          <strong>No magnetism between the charges.</strong> Moving charges make magnetic fields of
          their own, but that’s switched off (Charges’ own magnetism, on the frame).
        </li>
      )}
      {magnetism !== "off" && magnetism !== "real" && (
        <li>
          <strong>Exaggerated magnetism.</strong> c is lowered for the charges’ own magnetism,
          making it {{ c10: "100", c30: "900", c100: "10,000" }[magnetism]}× stronger than real. It
          also leaves the slow-charge regime sooner: it holds only while the charges stay well below
          this lower c.
        </li>
      )}
      <li>
        <strong>Soft, bare walls.</strong> A wall pushes back with a steep but smooth force that
        fades within about 0.5 px of it (a Bohr radius), so a bounce is a short, real acceleration
        and radiates. How much light a bounce gives depends on that thickness, which is a choice of
        the model. The walls have a temperature of their own (set it on the frame): a particle
        touching one is shaken by friction and random kicks at a rate typical of a solid’s atoms,
        about 10¹⁴ per second, until it moves at the wall’s temperature. The real wall’s atoms are
        not simulated, those kicks don’t radiate, and the walls don’t absorb charges. They hold no
        charges or currents, so they don’t shield or reshape the field as metal walls would. Only
        the charges inside screen it.
      </li>
      <li>
        <strong>Fields far beyond the lab.</strong> A frame is about a femtosecond, so fields act
        within seconds only at strengths found near magnetic white dwarfs or inside atoms.
      </li>
    </>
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
// With `zero`, the far left end is exactly 0 and the log scale starts one
// step to its right.
function LogSlider({ label, min, max, value, onChange, format, zero = false }) {
  const steps = 1000;
  const first = zero ? 1 : 0;
  const toPos = (v) =>
    zero && v <= 0 ? 0 : first + (Math.log(v / min) / Math.log(max / min)) * (steps - first);
  const fromPos = (p) => {
    if (zero && p <= 0) return 0;
    const v = min * (max / min) ** ((p - first) / (steps - first));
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

// What switching a live control on will do, told once in a toast: one or
// two sentences with the physics, then where to look. [title, text], or
// null. Adjusting a control that is already on (its strength, direction or
// level) and switching it off tell nothing. `where` says where the charts are.
function liveChangeNotice(mode, before, after, where, running) {
  const atomic = mode === "atomic";
  const see = (name) =>
    ` Watch the ${name} chart, ${where}${running ? "" : ", once the run starts"}.`;
  const turnedOn = (a, b) => !a && b;
  const field = (state, kind) => (state.fields?.[kind] ?? DEFAULT_FIELDS[kind]).on;
  if (turnedOn(field(before, "electric"), field(after, "electric"))) {
    return [
      "Electric field on",
      atomic
        ? `It pulls each atom's electron and proton opposite ways: the stronger the field, the deeper the levels it ionizes, outer levels first and n = 1 last. Freed electrons and protons drift to opposite walls, and the lines shift (Stark effect).${see("Atomic levels")}`
        : "Positive and negative charges are pushed opposite ways and pile up on opposite walls. Bound pairs stretch, and a strong enough field breaks them; with Radiation on, the accelerated charges glow.",
    ];
  }
  if (turnedOn(field(before, "magnetic"), field(after, "magnetic"))) {
    return [
      "Magnetic field on",
      `Charges circle it: ω = qB/m, r = mv/(qB). It does no work, so it doesn't heat the gas.${atomic ? ` Lines split (Zeeman effect).${see("Line shifts from the fields")}` : ""}`,
    ];
  }
  if (turnedOn(before.magnetism !== "off", after.magnetism !== "off")) {
    return [
      "Charges' own magnetism on",
      "Moving charges now feel each other's magnetic fields, so parallel currents attract. Force ∝ (v/c)².",
    ];
  }
  if (turnedOn(before.radiation !== "off", after.radiation !== "off")) {
    return [
      "Radiation on",
      atomic
        ? `Excited atoms emit photons, so the gas cools and recombines. Rates ∝ 1/c³.${see("Atomic levels")}`
        : `Accelerating charges glow and lose energy, so pairs spiral inward. Larmor power ∝ 1/c³.${see("Emitted spectrum")}`,
    ];
  }
  if (turnedOn(before.light === "felt", after.light === "felt")) {
    return [
      "Light felt by the charges",
      `Light is now solved on a Maxwell grid and pushes the charges, so each frame takes more computing time. Hot walls fill the box with thermal light, piling up at the shortest waves: the ultraviolet catastrophe.${see("Light taken by the walls")}`,
    ];
  }
  if (turnedOn((before.wallTemperature ?? 0) > 0, (after.wallTemperature ?? 0) > 0)) {
    return [
      "Walls warmed up",
      atomic
        ? (after.radiation ?? "c30") === "off"
          ? "Atoms that touch them are heated toward their temperature. Turn Radiation on and the walls also fill the box with thermal light that excites and ionizes atoms."
          : `Atoms that touch them are heated, and they fill the box with thermal light: the hotter the walls, the more atoms get excited, and hot enough walls ionize the gas.${see("Atomic levels")}`
        : `Charges that touch them are heated toward their temperature${after.light === "felt" ? ", and the walls fill the box with thermal light" : ""}.`,
    ];
  }
  const source = (state) => (state.source ?? DEFAULT_SOURCE).kind !== "off";
  if (turnedOn(source(before), source(after))) {
    return [
      "Light source on",
      `Its field shakes the charges, but free electrons barely follow light of a few eV, so the gas is mostly transparent to it; lower photon energies shake them more. Hot walls' own light hides it, so cool them to 0 K.${see("Light taken by the walls")}`,
    ];
  }
  const beam = (state) => (state.beam ?? LIVE_DEFAULTS.beam).on;
  if (turnedOn(beam(before), beam(after))) {
    if ((after.radiation ?? "c30") === "off") {
      return ["White light on", "Radiation is off, so no light gets through: turn Radiation on."];
    }
    return [
      "White light on",
      `It shines through the gas into a spectrometer. The dips are the atoms' absorption lines; Lyman α is the deepest while most atoms sit in n = 1.${see("Spectrometer")}`,
    ];
  }
  return null;
}
