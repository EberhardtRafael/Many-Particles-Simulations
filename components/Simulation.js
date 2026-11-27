"use client";

import { useEffect, useRef, useState } from "react";
import Charts, { formatTemperature } from "./Charts";
import { starColor } from "../lib/diagnostics";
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

const MODES = {
  classical: {
    label: "Classical",
    summary:
      "Point charges with Coulomb forces and nothing else. Watch electrons and protons bind into “atoms” of any size and energy, and, with radiation on, spiral in. This is why quantization is needed.",
  },
  atomic: {
    label: "Semi-classical (Bohr)",
    summary:
      "Hydrogen with Bohr's rule L = nħ: atoms have real sizes and energy levels, collisions excite and ionize them, and they glow at sharp spectral lines. It has its own limits, listed under “What this model gets wrong”.",
  },
  gravity: {
    label: "Gravity (stars)",
    summary:
      "Newtonian gravity only, no relativity. Stars fall together, relax into star clusters with a dense core and a halo, and the heavy stars sink to the centre. Colliding stars merge, and the collision energy becomes heat inside them.",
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
  structure: "clumps",
  virial: STRUCTURES.clumps.virial,
  spin: 0.2,
  masses: "salpeter",
  starSize: 0.0005, // px for a 1 M☉ star
  accuracy: "balanced",
};
const DEFAULTS = {
  classical: CLASSICAL_DEFAULTS,
  atomic: ATOMIC_DEFAULTS,
  gravity: GRAVITY_DEFAULTS,
};

const DEFAULT_PLAYBACK = { fps: 60, speed: 1 };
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
  const [mode, setMode] = useState("classical");
  const [stored, setStored] = useState(DEFAULTS);
  const settings = withDefaults(DEFAULTS[mode], stored[mode] || {});
  const [playback, setPlayback] = useState(DEFAULT_PLAYBACK);
  // "setup" -> "running" <-> "paused"
  const [phase, setPhase] = useState("setup");
  const [stats, setStats] = useState(EMPTY_STATS);
  const [backend, setBackend] = useState(null);
  const [runInfo, setRunInfo] = useState(null); // settings of the current run
  const [error, setError] = useState(null);

  const stageRef = useRef(null);
  const workerRef = useRef(null);

  // Create the canvas imperatively (an OffscreenCanvas can only be
  // transferred once, and React may mount effects twice in development) and
  // hand it to the simulation worker.
  useEffect(() => {
    const canvas = document.createElement("canvas");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = WORLD_WIDTH * dpr;
    canvas.height = WORLD_HEIGHT * dpr;
    canvas.className = "sim-canvas";
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "Particle simulation");
    stageRef.current.appendChild(canvas);

    if (typeof canvas.transferControlToOffscreen !== "function") {
      setError("This browser can't run the simulation (no OffscreenCanvas support).");
      return () => canvas.remove();
    }

    const worker = new Worker(new URL("../lib/simulation.worker.js", import.meta.url), {
      type: "module",
    });
    workerRef.current = worker;
    worker.onmessage = ({ data }) => {
      if (data.type === "ready") {
        setBackend((b) => ({ ...b, renderer: data.renderer, gpuForces: data.gpuForces }));
      } else if (data.type === "started") {
        setBackend((b) => ({ ...b, gpuInUse: data.gpu }));
        setRunInfo((r) => ({ ...r, nmax: data.nmax }));
      } else if (data.type === "stats") {
        setStats(data);
      }
    };
    worker.onerror = (event) => setError(`Simulation error: ${event.message}`);

    const offscreen = canvas.transferControlToOffscreen();
    worker.postMessage({ type: "init", canvas: offscreen, dpr }, [offscreen]);

    return () => {
      worker.terminate();
      workerRef.current = null;
      canvas.remove();
    };
  }, []);

  const send = (message) => workerRef.current?.postMessage(message);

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
  };
  const switchMode = (next) => {
    if (next === mode) return;
    if (!isSetup) reset();
    setMode(next);
  };
  const start = () => {
    send({ type: "start", mode, settings, playback });
    setRunInfo({ mode, settings });
    setPhase("running");
  };
  const restart = () => {
    send({ type: "restart" });
    setPhase("running");
  };
  const togglePause = () => {
    send({ type: phase === "running" ? "pause" : "resume" });
    setPhase(phase === "running" ? "paused" : "running");
  };

  const selectedTypes = Object.values(settings.chargeTypes || {}).filter(Boolean).length;
  const canStart =
    !!backend &&
    (mode === "atomic"
      ? settings.numberOfNuclei > 0
      : mode === "gravity"
        ? settings.numberOfStars > 1
        : settings.numberOfParticles > 0 && selectedTypes > 0);

  const activeSettings = runInfo?.settings || settings;
  const radiationOn = mode !== "gravity" && (activeSettings.radiation || "off") !== "off";

  return (
    <div className="simulation">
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
            {m.label}
          </button>
        ))}
      </div>
      <p className="mode-summary">{MODES[mode].summary}</p>

      <div className="layout">
        <div className="sidebar">
          <section className="panel">
            <h2>Initial conditions</h2>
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
              ) : (
                <GravitySetup settings={settings} update={update} />
              )}
              {mode !== "gravity" && (
                <Choice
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
              <Choice
                label="Integration accuracy"
                options={ACCURACY_LEVELS}
                value={settings.accuracy}
                onChange={(v) => update("accuracy", v)}
                hint="Precise takes smaller time steps: lower energy error, slower."
              />
            </fieldset>
          </section>

          <section className="panel">
            <h2>Playback</h2>
            <div className="fields">
              <Slider
                label="Simulation speed"
                min={0.25}
                max={10}
                step={0.25}
                value={playback.speed}
                onChange={(v) => updatePlayback("speed", v)}
                format={(v) => `${v}×`}
              />
              <Slider
                label="Max frames per second"
                min={5}
                max={120}
                step={5}
                value={playback.fps}
                onChange={(v) => updatePlayback("fps", v)}
              />
            </div>
          </section>

          <Limits mode={mode} charts={stats.charts} settings={activeSettings} running={!isSetup} />
        </div>

        <section className="stage">
          <div className="controls">
            {isSetup ? (
              <button className="primary" onClick={start} disabled={!canStart}>
                ▶ Start simulation
              </button>
            ) : (
              <>
                <button className="primary" onClick={togglePause}>
                  {phase === "running" ? "⏸ Pause" : "▶ Resume"}
                </button>
                <button onClick={() => send({ type: "step" })} disabled={phase === "running"}>
                  ⏭ Step
                </button>
                <button onClick={restart}>↺ Restart</button>
                <button onClick={reset}>⚙ New setup</button>
              </>
            )}
          </div>

          <div className="canvas-holder" ref={stageRef} />

          {error && <p className="error">{error}</p>}

          <Legend
            mode={mode}
            nmax={runInfo?.nmax ?? (mode === "atomic" ? maxLevelFor(settings.numberOfNuclei) : 0)}
            settings={activeSettings}
          />

          <div className="stats">
            <span>
              Status: <strong>{phase}</strong>
            </span>
            <span>Frames: {stats.frames}</span>
            {phase === "running" && stats.fps > 0 && <span>FPS: {stats.fps}</span>}
            {!isSetup && <span>Physics: {stats.physicsMs.toFixed(1)} ms/frame</span>}
            {!isSetup && stats.simSpeed < 0.98 && (
              <span
                className="warn"
                title="Tight orbits need tiny time steps. Instead of losing accuracy, each frame advances less simulated time."
              >
                Slow motion: {stats.simSpeed.toFixed(2)}×
              </span>
            )}
            {stats.energyError !== null && (
              <span title="Error in total energy (kinetic + potential + internal + radiated) since the start, relative to the kinetic energy. Collisions, level jumps and radiation are all accounted, so this measures only the integrator.">
                Energy error: {stats.energyError.toFixed(2)}%
              </span>
            )}
            {!isSetup && radiationOn && mode !== "gravity" && (
              <span>Radiated: {stats.radiatedEV?.toFixed(1)} eV</span>
            )}
            {!isSetup && mode === "gravity" && stats.frameMyr > 0 && (
              <span title="Simulated time, and the same in initial crossing times (the time a star takes to cross the cluster).">
                Time: {(stats.simTime * stats.frameMyr).toFixed(2)} Myr (
                {(stats.simTime / 150).toFixed(1)} t<sub>cross</sub>)
              </span>
            )}
          </div>
          {!isSetup && mode === "gravity" && stats.charts && (
            <p className="hint events">
              Stars {stats.charts.stars.toLocaleString()}
              {stats.charts.outside > 0 &&
                ` (${stats.charts.outside.toLocaleString()} beyond the view)`}{" "}
              · mergers {stats.events.merger.toLocaleString()} · collision heat{" "}
              {(stats.heatFraction * 100).toFixed(1)}% of the cluster's initial energy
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
          {backend && (
            <p className="hint">
              Forces:{" "}
              {!isSetup && backend.gpuInUse === false
                ? "CPU (small system)"
                : backend.gpuForces
                  ? "GPU"
                  : "CPU (no GPU float support)"}{" "}
              · Rendering: {backend.renderer === "webgl" ? "WebGL" : "2D canvas"}
            </p>
          )}
          {isSetup && <p className="hint">Set the initial conditions, then press Start.</p>}
        </section>

        <Charts mode={mode} charts={stats.charts} radiationOn={radiationOn} running={!isSetup} />
      </div>
    </div>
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
          visible effect here. For gravity, see the Gravity tab.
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

      <div className="field">
        <span>Start as</span>
        <div className="toggle-group">
          <button
            type="button"
            className={settings.start === "atoms" ? "active" : ""}
            onClick={() => update("start", "atoms")}
          >
            Neutral atoms (n = 1)
          </button>
          <button
            type="button"
            className={settings.start === "plasma" ? "active" : ""}
            onClick={() => update("start", "plasma")}
          >
            Ionized plasma
          </button>
        </div>
      </div>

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

      <div className="field">
        <span>Proton / electron mass ratio</span>
        <div className="toggle-group">
          {MASS_RATIOS.map((r) => (
            <button
              key={r.label}
              type="button"
              className={settings.massRatio === r.value ? "active" : ""}
              onClick={() => update("massRatio", r.value)}
            >
              {r.label}
            </button>
          ))}
        </div>
        <small className="hint">
          Electrons move √ratio times faster than protons. A smaller ratio runs much faster and
          keeps the physics qualitatively the same (a standard plasma-simulation trick).
        </small>
      </div>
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

      <div className="field">
        <span>Starting structure</span>
        <div className="toggle-group">
          {Object.entries(STRUCTURES).map(([key, s]) => (
            <button
              key={key}
              type="button"
              className={settings.structure === key ? "active" : ""}
              onClick={() => {
                update("structure", key);
                update("virial", s.virial);
              }}
            >
              {s.label}
            </button>
          ))}
        </div>
        <small className="hint">
          {settings.structure === "collapse"
            ? "A cold, uniform disc of stars falls in on itself, bounces and settles into a cluster (violent relaxation)."
            : settings.structure === "clumps"
              ? "Small star clumps fall together and merge into one bigger system, the way galaxy nuclei and massive clusters are thought to build up."
              : "A cluster that starts close to equilibrium. Watch it slowly evolve: the core contracts, the heavy stars sink and the halo expands."}
        </small>
      </div>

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

      <Choice
        label="Star masses"
        options={MASS_FUNCTIONS}
        value={settings.masses}
        onChange={(v) => update("masses", v)}
        hint="Salpeter: mostly light stars and a few heavy ones, as in real clusters. Needed to see mass segregation."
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

function Legend({ mode, nmax, settings }) {
  if (mode === "gravity") {
    const toCss = (m) =>
      `rgb(${starColor(m)
        .map((c) => Math.round(c * 255))
        .join(",")})`;
    return (
      <div className="legend" aria-label="Legend">
        <span>star colour by mass:</span>
        {[0.3, 1, 3, 10].map((m) => (
          <span key={m}>
            <span className="dot" style={{ background: toCss(m) }} />
            {m} M☉
          </span>
        ))}
        <span className="hint">(drawn larger than their collision size · view: 8 × 6 pc)</span>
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
    <section className="panel limits">
      <h2>What this model gets wrong</h2>
      {mode === "classical" ? (
        <ul>
          <li>
            <strong>No natural atom size.</strong> Electron–proton pairs bind at any distance and
            any energy (see “Bound pairs”). The deepest binding is set only by the particle size ε
            you chose.
            {running && pairs?.strongestEV != null && (
              <span className="live">
                {" "}
                Now: {(-pairs.strongestEV).toFixed(1)} eV (Bohr's hydrogen: 13.6 eV).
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
      ) : mode === "gravity" ? (
        <ul>
          <li>
            <strong>No relativity, so no black holes.</strong> Mergers make ever bigger stars;
            nothing collapses further.
          </li>
          <li>
            <strong>Softened gravity.</strong> Forces are smoothed inside 0.01 pc, so very tight
            binaries are not followed exactly.
          </li>
          <li>
            <strong>A 2D world.</strong> A flat disc of stars with 3D gravity: it relaxes faster and
            collides more often than a real, round cluster.
          </li>
          <li>
            <strong>Giant stars.</strong> Stars are drawn and collide at ~
            {Math.round((settings.starSize || 0.0005) * STAR_EXAGGERATION).toLocaleString()}× their
            real size; real stellar collisions are too rare to see.
          </li>
          <li>
            <strong>Few stars.</strong> Real globular clusters have 10⁵–10⁶ stars; here each run has
            at most 10⁴. No gas, no stellar evolution, no galactic tides.
          </li>
        </ul>
      ) : (
        <ul>
          <li>
            <strong>No molecules.</strong> Bohr atoms have no chemical bonds: H₂ can't form.
          </li>
          <li>
            <strong>Only hydrogen.</strong> Bohr's rule works for one electron per nucleus.
          </li>
          <li>
            <strong>Statistical transitions.</strong> Level jumps are drawn to satisfy detailed
            balance, not from measured cross sections. Ionization balance (Saha) is only
            approximate.
          </li>
          <li>
            <strong>Borrowed rates.</strong> Bohr's model gives no emission rates; they come from
            full quantum mechanics.
          </li>
          <li>
            <strong>A 2D world.</strong> 3D force laws in a plane; free charges' Coulomb force is
            smoothed inside 6 a₀.
          </li>
        </ul>
      )}
    </section>
  );
}

const formatMass = (v) => {
  const me = v < 10 ? v.toFixed(1) : Math.round(v).toLocaleString();
  return v >= 100 ? `${me} mₑ (${(v / REAL_MASS_RATIO).toFixed(2)} mₚ)` : `${me} mₑ`;
};

function Choice({ label, options, value, onChange, hint }) {
  return (
    <div className="field">
      <span>{label}</span>
      <div className="toggle-group">
        {Object.entries(options).map(([key, option]) => (
          <button
            key={key}
            type="button"
            className={value === key ? "active" : ""}
            onClick={() => onChange(key)}
          >
            {option.label}
          </button>
        ))}
      </div>
      {hint && <small className="hint">{hint}</small>}
    </div>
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

function Slider({ label, min, max, step = 1, value, onChange, format = (v) => v }) {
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
