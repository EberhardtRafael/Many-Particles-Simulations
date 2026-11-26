"use client";

import { useEffect, useRef, useState } from "react";
import Canvas from "./Canvas";
import { rungeKutta, interaction } from "../lib/mechanics";

const CANVAS_WIDTH = 500;
const CANVAS_HEIGHT = 500;
const TIME_STEP = 1;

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
  fps: 60,
  forceStrength: 1,
};

const randomItem = (items) => items[Math.floor(Math.random() * items.length)];

const activeTypes = (settings) =>
  settings.useCharge
    ? Object.keys(settings.chargeTypes).filter((t) => settings.chargeTypes[t])
    : ["neutral"];

const createParticles = (settings) => {
  const { numberOfParticles, particleRadius, initialSpeed } = settings;
  const types = activeTypes(settings);

  return Array.from({ length: numberOfParticles }, () => {
    const typeKey = randomItem(types);
    const type = CHARGE_TYPES[typeKey];
    const angle = Math.random() * 2 * Math.PI;
    const speed = Math.random() * initialSpeed;
    return {
      x: 2 * particleRadius + Math.random() * (CANVAS_WIDTH - 4 * particleRadius),
      y: 2 * particleRadius + Math.random() * (CANVAS_HEIGHT - 4 * particleRadius),
      vx: speed * Math.cos(angle),
      vy: speed * Math.sin(angle),
      mass: settings.masses[typeKey],
      color: type.color,
      charge: type.charge,
    };
  });
};

const advance = (particles, settings) =>
  particles.map((p) => {
    const [[x, y], [vx, vy]] = rungeKutta(
      particles,
      p,
      settings.particleRadius,
      interaction,
      TIME_STEP,
      settings.forceStrength,
      CANVAS_WIDTH,
      CANVAS_HEIGHT
    );
    return { ...p, x, y, vx, vy };
  });

const clearCanvas = (ctx) => {
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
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
  const [particles, setParticles] = useState([]);
  const [steps, setSteps] = useState(0);
  // Copy of the initial state, so "Restart" can replay the same conditions.
  const initialParticles = useRef([]);
  // Settings actually used by the current run.
  const runSettings = useRef(DEFAULT_SETTINGS);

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

  const start = () => {
    const created = createParticles(settings);
    runSettings.current = settings;
    initialParticles.current = created;
    setParticles(created);
    setSteps(0);
    setPhase("running");
  };

  const restart = () => {
    setParticles(initialParticles.current);
    setSteps(0);
    setPhase("running");
  };

  const reset = () => {
    setParticles([]);
    setSteps(0);
    setPhase("setup");
  };

  const stepOnce = () => {
    setParticles((ps) => advance(ps, runSettings.current));
    setSteps((s) => s + 1);
  };

  useEffect(() => {
    if (phase !== "running") return;
    const interval = setInterval(stepOnce, 1000 / runSettings.current.fps);
    return () => clearInterval(interval);
  }, [phase]);

  const draw = (ctx) => {
    clearCanvas(ctx);
    const r = runSettings.current.particleRadius;
    particles.forEach((p) => {
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
      ctx.fill();
    });
  };

  const counts = Object.entries(CHARGE_TYPES).map(([key, type]) => ({
    key,
    ...type,
    count: particles.filter((p) => p.charge === type.charge).length,
  }));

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
              max="500"
              value={settings.numberOfParticles}
              onChange={(e) =>
                update("numberOfParticles", Math.max(0, parseInt(e.target.value, 10) || 0))
              }
            />
          </label>

          <div className="field">
            <span>Electrical charge</span>
            <div className="toggle-group">
              <button
                type="button"
                className={settings.useCharge ? "active" : ""}
                onClick={() => update("useCharge", true)}
              >
                On
              </button>
              <button
                type="button"
                className={!settings.useCharge ? "active" : ""}
                onClick={() => update("useCharge", false)}
              >
                Off
              </button>
            </div>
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
              <span>Particle masses</span>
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
            label="Force strength"
            min={0}
            max={5}
            step={0.5}
            value={settings.forceStrength}
            onChange={(v) => update("forceStrength", v)}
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

        <Canvas
          draw={particles.length ? draw : clearCanvas}
          width={CANVAS_WIDTH}
          height={CANVAS_HEIGHT}
        />

        <div className="stats">
          <span>
            Status: <strong>{phase}</strong>
          </span>
          <span>Steps: {steps}</span>
          {counts
            .filter((c) => c.count > 0)
            .map((c) => (
              <span key={c.key}>
                <span className="dot" style={{ background: c.color }} />
                {c.count}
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
