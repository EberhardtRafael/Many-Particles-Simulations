"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { createEngine } from "../lib/engine";

const CANVAS_WIDTH = 500;
const CANVAS_HEIGHT = 500;
const TIME_STEP = 1; // simulation time advanced per frame
const STATS_INTERVAL_MS = 250;

// Electric-to-gravitational force ratio between two protons, from CODATA
// constants: ke·e² / (G·mp²) ≈ 1.24 × 10^36. Masses in the simulation are in
// proton masses and charges in elementary charges, so using this ratio between
// the two simulation constants gives physically accurate relative strengths.
const KE = 8.9875517923e9; // N·m²/C²
const G = 6.6743e-11; // N·m²/kg²
const ELEMENTARY_CHARGE = 1.602176634e-19; // C
const PROTON_MASS = 1.67262192595e-27; // kg
const ELECTRIC_TO_GRAVITY =
  (KE * ELEMENTARY_CHARGE ** 2) / (G * PROTON_MASS ** 2);

// Simulation units (pixels, frames) at strength 1, chosen so the dominant
// force produces visible motion within a few seconds.
const GRAVITY_UNIT = 0.01;
const ELECTRIC_UNIT = 50;

const forceConstants = ({ useCharge, forceStrength }) => {
  if (!useCharge) return { gravity: forceStrength * GRAVITY_UNIT, electric: 0 };
  const electric = forceStrength * ELECTRIC_UNIT;
  return { gravity: electric / ELECTRIC_TO_GRAVITY, electric };
};

const CHARGE_TYPES = {
  positive: { charge: 1, color: "yellow", label: "Positive (+)" },
  negative: { charge: -1, color: "red", label: "Negative (−)" },
  neutral: { charge: 0, color: "white", label: "Neutral (0)" },
};

const DEFAULT_SETTINGS = {
  numberOfParticles: 50,
  useCharge: true,
  chargeTypes: { positive: true, negative: true, neutral: false },
  masses: { positive: 100, negative: 20, neutral: 100 },
  particleRadius: 2,
  initialSpeed: 0,
  forceStrength: 1,
  restitution: 1,
  fps: 60,
};

const EMPTY_STATS = { frames: 0, energyError: null, actualFps: 0 };

const randomItem = (items) => items[Math.floor(Math.random() * items.length)];

const activeTypes = (settings) =>
  settings.useCharge
    ? Object.keys(settings.chargeTypes).filter((t) => settings.chargeTypes[t])
    : ["neutral"];

const createParticles = (settings) => {
  const { numberOfParticles, particleRadius: r, initialSpeed } = settings;
  const types = activeTypes(settings);
  const particles = [];

  for (let i = 0; i < numberOfParticles; i++) {
    // Try to place without overlapping existing particles.
    let x, y;
    for (let attempt = 0; attempt < 50; attempt++) {
      x = r + Math.random() * (CANVAS_WIDTH - 2 * r);
      y = r + Math.random() * (CANVAS_HEIGHT - 2 * r);
      if (!particles.some((p) => (p.x - x) ** 2 + (p.y - y) ** 2 < 4 * r * r)) break;
    }
    const typeKey = randomItem(types);
    const angle = Math.random() * 2 * Math.PI;
    const speed = Math.random() * initialSpeed;
    particles.push({
      x,
      y,
      vx: speed * Math.cos(angle),
      vy: speed * Math.sin(angle),
      mass: settings.masses[typeKey],
      charge: CHARGE_TYPES[typeKey].charge,
      color: CHARGE_TYPES[typeKey].color,
    });
  }
  return particles;
};

export default function Simulation() {
  const [storedSettings, setSettings] = useState(DEFAULT_SETTINGS);
  // Fill in any missing keys from the defaults (e.g. state kept by hot reload
  // from before a new setting existed).
  const settings = {
    ...DEFAULT_SETTINGS,
    ...storedSettings,
    chargeTypes: { ...DEFAULT_SETTINGS.chargeTypes, ...storedSettings.chargeTypes },
    masses: { ...DEFAULT_SETTINGS.masses, ...storedSettings.masses },
  };
  // "setup" -> "running" <-> "paused"
  const [phase, setPhase] = useState("setup");
  const [counts, setCounts] = useState({});
  const [stats, setStats] = useState(EMPTY_STATS);

  const canvasRef = useRef(null);
  const engineRef = useRef(null);
  const framesRef = useRef(0);
  const initialEnergyRef = useRef(null);
  const energyScaleRef = useRef(0);
  const actualFpsRef = useRef(0);
  // Initial particles and settings of the current run, so "Restart" can
  // replay exactly the same conditions.
  const runRef = useRef({ particles: [], settings: DEFAULT_SETTINGS });

  const isSetup = phase === "setup";
  const selectedTypes = Object.values(settings.chargeTypes).filter(Boolean).length;
  const canStart =
    settings.numberOfParticles > 0 && (!settings.useCharge || selectedTypes > 0);

  const update = (key, value) => setSettings((s) => ({ ...s, [key]: value }));
  const setMass = (type, value) =>
    setSettings((s) => ({ ...s, masses: { ...s.masses, [type]: value } }));
  const toggleChargeType = (type) =>
    setSettings((s) => ({
      ...s,
      chargeTypes: { ...s.chargeTypes, [type]: !s.chargeTypes[type] },
    }));

  const getContext = () => canvasRef.current?.getContext("2d");

  const draw = useCallback(() => {
    const ctx = getContext();
    if (!ctx) return;
    if (engineRef.current) {
      engineRef.current.draw(ctx);
    } else {
      ctx.fillStyle = "black";
      ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    }
  }, []);

  const publishStats = useCallback(() => {
    const engine = engineRef.current;
    let energyError = null;
    if (engine) {
      // Relative to the system's energy scale: the larger of |E0| and the
      // largest kinetic energy so far (E0 alone can be ~0 with mixed charges).
      const { total, kinetic } = engine.energy();
      energyScaleRef.current = Math.max(energyScaleRef.current, kinetic);
      if (energyScaleRef.current > 0) {
        energyError =
          (Math.abs(total - initialEnergyRef.current) / energyScaleRef.current) * 100;
      }
    }
    setStats({
      frames: framesRef.current,
      energyError,
      actualFps: actualFpsRef.current,
    });
  }, []);

  const launch = (particles, runSettings) => {
    engineRef.current = createEngine({
      particles,
      radius: runSettings.particleRadius,
      ...forceConstants(runSettings),
      restitution: runSettings.restitution,
      width: CANVAS_WIDTH,
      height: CANVAS_HEIGHT,
    });
    framesRef.current = 0;
    actualFpsRef.current = 0;
    initialEnergyRef.current = engineRef.current.energy().total;
    energyScaleRef.current = Math.abs(initialEnergyRef.current);
    const byColor = {};
    particles.forEach((p) => (byColor[p.color] = (byColor[p.color] || 0) + 1));
    setCounts(byColor);
    draw();
    publishStats();
    setPhase("running");
  };

  const start = () => {
    const particles = createParticles(settings);
    runRef.current = { particles, settings };
    launch(particles, settings);
  };

  const restart = () => launch(runRef.current.particles, runRef.current.settings);

  const reset = () => {
    engineRef.current = null;
    framesRef.current = 0;
    initialEnergyRef.current = null;
    setCounts({});
    setStats(EMPTY_STATS);
    setPhase("setup");
  };

  const stepOnce = () => {
    if (!engineRef.current) return;
    engineRef.current.advance(TIME_STEP);
    framesRef.current++;
    draw();
    publishStats();
  };

  // Crisp rendering on high-DPI screens: back the canvas with device pixels.
  useEffect(() => {
    const canvas = canvasRef.current;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = CANVAS_WIDTH * ratio;
    canvas.height = CANVAS_HEIGHT * ratio;
    canvas.getContext("2d").setTransform(ratio, 0, 0, ratio, 0, 0);
    draw();
  }, [draw]);

  // Animation loop: physics + drawing happen outside React; React only gets a
  // few stats updates per second.
  useEffect(() => {
    if (phase !== "running") return;
    const frameInterval = 1000 / runRef.current.settings.fps;
    let rafId;
    let lastFrame = performance.now();
    let lastStats = lastFrame;
    let fpsWindowStart = lastFrame;
    let fpsWindowFrames = 0;

    const loop = (now) => {
      rafId = requestAnimationFrame(loop);
      const elapsed = now - lastFrame;
      // 1 ms tolerance so 60 fps on a 60 Hz screen doesn't skip frames.
      if (elapsed < frameInterval - 1) return;
      lastFrame = now - (elapsed % frameInterval);
      if (elapsed > 4 * frameInterval) lastFrame = now; // tab was hidden

      engineRef.current.advance(TIME_STEP);
      framesRef.current++;
      fpsWindowFrames++;
      draw();

      if (now - fpsWindowStart >= 1000) {
        actualFpsRef.current = Math.round((fpsWindowFrames * 1000) / (now - fpsWindowStart));
        fpsWindowStart = now;
        fpsWindowFrames = 0;
      }
      if (now - lastStats >= STATS_INTERVAL_MS) {
        lastStats = now;
        publishStats();
      }
    };
    rafId = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(rafId);
      publishStats();
    };
  }, [phase, draw, publishStats]);

  return (
    <div className="simulation">
      <section className="panel">
        <h2>Initial conditions</h2>
        <fieldset disabled={!isSetup}>
          <label className="field">
            <span>Number of particles</span>
            <input
              type="number"
              min="1"
              max="1000"
              value={settings.numberOfParticles}
              onChange={(e) =>
                update("numberOfParticles", Math.max(0, parseInt(e.target.value, 10) || 0))
              }
            />
          </label>

          <div className="field">
            <span>Interactions</span>
            <div className="toggle-group">
              <button
                type="button"
                className={settings.useCharge ? "active" : ""}
                onClick={() => update("useCharge", true)}
              >
                Gravity + electric
              </button>
              <button
                type="button"
                className={!settings.useCharge ? "active" : ""}
                onClick={() => update("useCharge", false)}
              >
                Gravity only
              </button>
            </div>
            {settings.useCharge && (
              <small className="hint">
                Real ratio kₑe²/(G·mₚ²) ≈ {ELECTRIC_TO_GRAVITY.toExponential(2)}: with
                charges present, gravity is far too weak to see, exactly as in nature.
              </small>
            )}
          </div>

          {settings.useCharge && (
            <div className="field">
              <span>Charge types to include</span>
              <div className="toggle-group">
                {Object.entries(CHARGE_TYPES).map(([key, type]) => (
                  <button
                    key={key}
                    type="button"
                    className={settings.chargeTypes[key] ? "active" : ""}
                    onClick={() => toggleChargeType(key)}
                  >
                    <span className="dot" style={{ background: type.color }} />
                    {type.label}
                  </button>
                ))}
              </div>
              {selectedTypes === 0 && (
                <small className="hint">Pick at least one charge type.</small>
              )}
            </div>
          )}

          {activeTypes(settings).length > 0 && (
            <div className="field">
              <span>Particle masses (proton masses)</span>
              {activeTypes(settings).map((key) => (
                <Slider
                  key={key}
                  label={
                    <>
                      <span
                        className="dot"
                        style={{ background: CHARGE_TYPES[key].color }}
                      />
                      {CHARGE_TYPES[key].label}
                    </>
                  }
                  min={1}
                  max={200}
                  value={settings.masses[key]}
                  onChange={(v) => setMass(key, v)}
                />
              ))}
            </div>
          )}

          <Slider
            label="Particle radius"
            min={1}
            max={8}
            value={settings.particleRadius}
            onChange={(v) => update("particleRadius", v)}
          />
          <Slider
            label="Initial speed (max)"
            min={0}
            max={5}
            step={0.5}
            value={settings.initialSpeed}
            onChange={(v) => update("initialSpeed", v)}
            format={(v) => (v === 0 ? "at rest" : v)}
          />
          <Slider
            label={settings.useCharge ? "Electric strength (kₑ)" : "Gravity strength (G)"}
            min={0}
            max={5}
            step={0.5}
            value={settings.forceStrength}
            onChange={(v) => update("forceStrength", v)}
          />
          <Slider
            label="Collision elasticity"
            min={0}
            max={1}
            step={0.05}
            value={settings.restitution}
            onChange={(v) => update("restitution", v)}
            format={(v) => (v === 1 ? "1 (elastic)" : v.toFixed(2))}
          />
          <Slider
            label="Frames per second"
            min={5}
            max={120}
            step={5}
            value={settings.fps}
            onChange={(v) => update("fps", v)}
          />
        </fieldset>
      </section>

      <section className="stage">
        <div className="controls">
          {isSetup ? (
            <button className="primary" onClick={start} disabled={!canStart}>
              ▶ Start simulation
            </button>
          ) : (
            <>
              <button
                className="primary"
                onClick={() => setPhase(phase === "running" ? "paused" : "running")}
              >
                {phase === "running" ? "⏸ Pause" : "▶ Resume"}
              </button>
              <button onClick={stepOnce} disabled={phase === "running"}>
                ⏭ Step
              </button>
              <button onClick={restart}>↺ Restart</button>
              <button onClick={reset}>⚙ New setup</button>
            </>
          )}
        </div>

        <canvas
          ref={canvasRef}
          style={{ width: CANVAS_WIDTH, aspectRatio: `${CANVAS_WIDTH} / ${CANVAS_HEIGHT}` }}
        />

        <div className="stats">
          <span>
            Status: <strong>{phase}</strong>
          </span>
          <span>Frames: {stats.frames}</span>
          {phase === "running" && stats.actualFps > 0 && (
            <span>FPS: {stats.actualFps}</span>
          )}
          {stats.energyError !== null && (
            <span title="Numerical error in total energy since the start. Only meaningful with fully elastic collisions; lower elasticity removes energy on purpose.">
              Energy error: {stats.energyError.toFixed(2)}%
            </span>
          )}
          {Object.entries(CHARGE_TYPES)
            .filter(([, t]) => counts[t.color])
            .map(([key, t]) => (
              <span key={key}>
                <span className="dot" style={{ background: t.color }} />
                {counts[t.color]}
              </span>
            ))}
        </div>
        {isSetup && (
          <p className="hint">Set the initial conditions, then press Start.</p>
        )}
      </section>
    </div>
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
