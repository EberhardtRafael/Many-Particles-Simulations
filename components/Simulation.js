"use client";

import { useEffect, useRef, useState } from "react";
import {
  ACCURACY_LEVELS,
  CHARGE_TYPES,
  ELECTRIC_TO_GRAVITY,
  WORLD_HEIGHT,
  WORLD_WIDTH,
  activeTypes,
} from "../lib/particles";

const MAX_PARTICLES = 10000;

const DEFAULT_SETTINGS = {
  numberOfParticles: 1000,
  useCharge: true,
  chargeTypes: { positive: true, negative: true, neutral: false },
  masses: { positive: 100, negative: 20, neutral: 100 },
  particleRadius: 2,
  initialSpeed: 0,
  forceStrength: 1,
  restitution: 1,
  accuracy: "balanced",
};

const DEFAULT_PLAYBACK = { fps: 60, speed: 1 };

const EMPTY_STATS = { frames: 0, fps: 0, physicsMs: 0, energyError: null };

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
  const [playback, setPlayback] = useState(DEFAULT_PLAYBACK);
  // "setup" -> "running" <-> "paused"
  const [phase, setPhase] = useState("setup");
  const [counts, setCounts] = useState({});
  const [stats, setStats] = useState(EMPTY_STATS);
  const [backend, setBackend] = useState(null);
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
        setCounts(data.counts);
        setBackend((b) => ({ ...b, gpuInUse: data.gpu }));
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
  const types = activeTypes(settings);
  const selectedTypes = Object.values(settings.chargeTypes).filter(Boolean).length;
  const canStart =
    !!backend &&
    settings.numberOfParticles > 0 &&
    (!settings.useCharge || selectedTypes > 0);
  const packing =
    (settings.numberOfParticles * Math.PI * settings.particleRadius ** 2) /
    (WORLD_WIDTH * WORLD_HEIGHT);

  const update = (key, value) => setSettings((s) => ({ ...s, [key]: value }));
  const setMass = (type, value) =>
    setSettings((s) => ({ ...s, masses: { ...s.masses, [type]: value } }));
  const toggleChargeType = (type) =>
    setSettings((s) => ({
      ...s,
      chargeTypes: { ...s.chargeTypes, [type]: !s.chargeTypes[type] },
    }));
  const updatePlayback = (key, value) => {
    const next = { ...playback, [key]: value };
    setPlayback(next);
    send({ type: "playback", playback: next });
  };

  const start = () => {
    send({ type: "start", settings, playback });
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
  const reset = () => {
    send({ type: "reset" });
    setCounts({});
    setStats(EMPTY_STATS);
    setPhase("setup");
  };

  return (
    <div className="simulation">
      <div className="sidebar">
        <section className="panel">
          <h2>Initial conditions</h2>
          <fieldset disabled={!isSetup}>
            <label className="field">
              <span>Number of particles (max {MAX_PARTICLES.toLocaleString()})</span>
              <input
                type="number"
                min="1"
                max={MAX_PARTICLES}
                value={settings.numberOfParticles}
                onChange={(e) =>
                  update(
                    "numberOfParticles",
                    Math.min(MAX_PARTICLES, Math.max(0, parseInt(e.target.value, 10) || 0))
                  )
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

            {types.length > 0 && (
              <div className="field">
                <span>Particle masses (proton masses)</span>
                {types.map((key) => (
                  <Slider
                    key={key}
                    label={
                      <>
                        <span className="dot" style={{ background: CHARGE_TYPES[key].color }} />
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
            {packing > 0.5 && (
              <small className="hint">
                The box is {Math.round(packing * 100)}% full: some particles may start
                overlapping. Use fewer or smaller particles.
              </small>
            )}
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
            <div className="field">
              <span>Integration accuracy</span>
              <div className="toggle-group">
                {Object.entries(ACCURACY_LEVELS).map(([key, level]) => (
                  <button
                    key={key}
                    type="button"
                    className={settings.accuracy === key ? "active" : ""}
                    onClick={() => update("accuracy", key)}
                  >
                    {level.label}
                  </button>
                ))}
              </div>
              <small className="hint">
                Precise recomputes forces more often: lower energy error, lower FPS.
              </small>
            </div>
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

        <div className="stats">
          <span>
            Status: <strong>{phase}</strong>
          </span>
          <span>Frames: {stats.frames}</span>
          {phase === "running" && stats.fps > 0 && <span>FPS: {stats.fps}</span>}
          {!isSetup && <span>Physics: {stats.physicsMs.toFixed(1)} ms/frame</span>}
          {stats.energyError !== null && (
            <span title="Numerical error in total energy since the start. Only meaningful with fully elastic collisions; lower elasticity removes energy on purpose.">
              Energy error: {stats.energyError.toFixed(2)}%
            </span>
          )}
          {Object.entries(CHARGE_TYPES)
            .filter(([key]) => counts[key])
            .map(([key, t]) => (
              <span key={key}>
                <span className="dot" style={{ background: t.color }} />
                {counts[key].toLocaleString()}
              </span>
            ))}
        </div>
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
