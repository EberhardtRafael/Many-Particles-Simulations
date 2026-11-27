"use client";

// Side panel of live ensemble charts. Data comes from the worker
// (lib/diagnostics.js) a few times per second.

import { useEffect, useRef, useState } from "react";
import { SPECIES, starColor } from "../lib/diagnostics";
import {
  KELVIN_PER_EV,
  LEVEL_COLORS,
  RY,
  SPECTRUM_BINS,
  SPECTRUM_MAX_EV,
  levelDegeneracy,
  toEV,
} from "../lib/physics";

const RYDBERG_EV = toEV(RY);
const AXIS = "#8a8a8a";
const GRID = "#2a2a2a";
const TEXT = "#bdbdbd";
const MODEL = "#e6e6e6";

// Hydrogen lines worth labelling (eV).
const LINES = [
  { ev: RYDBERG_EV * (1 / 4 - 1 / 9), label: "Hα", row: 0 },
  { ev: RYDBERG_EV * (1 / 4 - 1 / 16), label: "Hβ", row: 1 },
  { ev: RYDBERG_EV * (1 - 1 / 4), label: "Lyα", row: 0 },
  { ev: RYDBERG_EV * (1 - 1 / 9), label: "Lyβ", row: 1 },
  { ev: RYDBERG_EV, label: "ionize", row: 2 },
];

export const formatTemperature = (ev) =>
  `${ev < 10 ? ev.toFixed(2) : ev.toFixed(1)} eV (${Math.round(ev * KELVIN_PER_EV).toLocaleString()} K)`;

function useCanvas(draw, deps) {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr);
    if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = "11px system-ui, sans-serif";
    draw(ctx, w, h);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return ref;
}

const PAD = { left: 42, right: 8, top: 8, bottom: 26 };

function frame(ctx, w, h, { xLabel, yLabel, xTicks = [], xMax, xMin = 0 }) {
  const pw = w - PAD.left - PAD.right;
  const ph = h - PAD.top - PAD.bottom;
  const sx = (v) => PAD.left + ((v - xMin) / (xMax - xMin)) * pw;
  ctx.strokeStyle = GRID;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(PAD.left, PAD.top + ph + 0.5);
  ctx.lineTo(PAD.left + pw, PAD.top + ph + 0.5);
  ctx.stroke();
  ctx.fillStyle = AXIS;
  ctx.textAlign = "center";
  for (const t of xTicks) ctx.fillText(formatTick(t), sx(t), PAD.top + ph + 12);
  ctx.fillStyle = TEXT;
  ctx.fillText(xLabel, PAD.left + pw / 2, h - 2);
  if (yLabel) {
    ctx.save();
    ctx.translate(10, PAD.top + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
  return { pw, ph, sx };
}

const formatTick = (v) =>
  Math.abs(v) >= 100 ? Math.round(v) : Math.abs(v) >= 10 ? v.toFixed(0) : +v.toFixed(1);

function niceTicks(max, count = 4) {
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw || 1));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const ticks = [];
  for (let t = 0; t <= max + 1e-9; t += step) ticks.push(t);
  return ticks;
}

// Log-scale y helper: counts → pixels (empty bins are not drawn).
function logScale(ph, values) {
  const max = Math.max(...values, 1);
  const top = Math.log10(max) + 0.2;
  const bottom = -0.3; // a little below 1 count
  return (v) => PAD.top + ph * (1 - (Math.log10(v) - bottom) / (top - bottom));
}

function EnergyChart({ data, color }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      if (!data) return;
      const { counts, max, kT, count } = data;
      const bins = counts.length;
      const evMax = max;
      const { pw, ph, sx } = frame(ctx, w, h, {
        xLabel: "kinetic energy (eV), relative to local flow",
        yLabel: "particles (log)",
        xTicks: niceTicks(evMax),
        xMax: evMax,
      });
      const binWidth = evMax / bins;
      // 2D Maxwell–Boltzmann: P(E) dE = (1/kT) e^(−E/kT) dE.
      const expected = Array.from(
        { length: bins },
        (_, b) => count * (Math.exp(-(b * binWidth) / kT) - Math.exp(-((b + 1) * binWidth) / kT)),
      );
      const sy = logScale(ph, [...counts, ...expected]);
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.75;
      for (let b = 0; b < bins; b++) {
        if (counts[b] <= 0) continue;
        const x0 = sx(b * binWidth) + 0.5;
        const x1 = sx((b + 1) * binWidth) - 0.5;
        const y = sy(counts[b]);
        ctx.fillRect(x0, y, Math.max(1, x1 - x0), PAD.top + ph - y);
      }
      ctx.globalAlpha = 1;
      ctx.strokeStyle = MODEL;
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      let started = false;
      for (let b = 0; b < bins; b++) {
        if (expected[b] < 0.5) break;
        const px = sx((b + 0.5) * binWidth);
        const py = sy(expected[b]);
        if (!started) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        started = true;
      }
      ctx.stroke();
      ctx.setLineDash([]);
      void pw;
    },
    [data, color],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

function PhaseChart({ data, color }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      if (!data) return;
      const { px, pv } = data;
      let vmax = 0;
      for (let i = 0; i < pv.length; i++) vmax = Math.max(vmax, Math.abs(pv[i]));
      vmax = vmax || 1;
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "position x (px)",
        yLabel: "vₓ (px/frame)",
        xTicks: [0, 200, 400, 600, 800],
        xMax: 800,
      });
      const sy = (v) => PAD.top + ph / 2 - (v / vmax) * (ph / 2) * 0.95;
      ctx.strokeStyle = GRID;
      ctx.beginPath();
      ctx.moveTo(PAD.left, sy(0) + 0.5);
      ctx.lineTo(w - PAD.right, sy(0) + 0.5);
      ctx.stroke();
      ctx.fillStyle = AXIS;
      ctx.textAlign = "right";
      ctx.fillText(formatTick(vmax), PAD.left - 3, sy(vmax) + 4);
      ctx.fillText(formatTick(-vmax), PAD.left - 3, sy(-vmax));
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.6;
      for (let i = 0; i < px.length; i++) ctx.fillRect(sx(px[i]) - 1, sy(pv[i]) - 1, 2, 2);
      ctx.globalAlpha = 1;
    },
    [data, color],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

function LevelsChart({ levels, ions, kT }) {
  const nmax = levels.length - 1;
  const ref = useCanvas(
    (ctx, w, h) => {
      const bound = levels.reduce((s, v) => s + v, 0);
      const { ph } = frame(ctx, w, h, { xLabel: "Bohr level n", xMax: 1 });
      const slot = (w - PAD.left - PAD.right) / nmax;
      const weights = levels.map((_, n) =>
        n === 0 || kT <= 0
          ? 0
          : levelDegeneracy(n) * Math.exp(RYDBERG_EV / (n * n) / kT - RYDBERG_EV / kT),
      );
      const wsum = weights.reduce((s, v) => s + v, 0) || 1;
      const fractions = levels.map((v) => (bound ? v / bound : 0));
      const expected = weights.map((v) => v / wsum);
      const top = Math.min(1, Math.ceil(Math.max(...fractions, ...expected, 0.01) * 10) / 10);
      const sy = (f) => PAD.top + ph * (1 - f / top);
      ctx.textAlign = "center";
      for (let n = 1; n <= nmax; n++) {
        const cx = PAD.left + (n - 0.5) * slot;
        const bw = Math.min(26, slot * 0.6);
        ctx.fillStyle = LEVEL_COLORS[n];
        ctx.globalAlpha = 0.8;
        const y = sy(fractions[n]);
        ctx.fillRect(cx - bw / 2, y, bw, PAD.top + ph - y);
        ctx.globalAlpha = 1;
        // Boltzmann expectation: white tick.
        ctx.fillStyle = MODEL;
        ctx.fillRect(cx - bw / 2 - 3, sy(expected[n]) - 1, bw + 6, 2);
        ctx.fillStyle = AXIS;
        ctx.fillText(String(n), cx, PAD.top + ph + 12);
      }
      ctx.textAlign = "right";
      ctx.fillStyle = AXIS;
      ctx.fillText(`${Math.round(top * 100)}%`, PAD.left - 4, PAD.top + 8);
      ctx.fillText("0%", PAD.left - 4, PAD.top + ph);
      void ions;
    },
    [levels, ions, kT],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

function PairsChart({ pairs }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const { counts, minEV } = pairs;
      const maxBind = -minEV;
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "binding energy of e⁻–p⁺ pairs (eV)",
        yLabel: "pairs",
        xTicks: niceTicks(Math.max(maxBind, 14)),
        xMax: Math.max(maxBind, 14),
      });
      const bins = counts.length;
      const top = Math.max(...counts, 1);
      const sy = (v) => PAD.top + ph * (1 - v / (top * 1.1));
      ctx.fillStyle = "#ff8a80";
      for (let b = 0; b < bins; b++) {
        if (!counts[b]) continue;
        const x0 = sx((b / bins) * maxBind) + 0.5;
        const x1 = sx(((b + 1) / bins) * maxBind) - 0.5;
        const y = sy(counts[b]);
        ctx.fillRect(x0, y, Math.max(1, x1 - x0), PAD.top + ph - y);
      }
      // Bohr's allowed binding energies, for contrast.
      ctx.strokeStyle = MODEL;
      ctx.fillStyle = MODEL;
      ctx.setLineDash([3, 3]);
      ctx.textAlign = "center";
      for (let n = 1; n <= 3; n++) {
        const x = sx(RYDBERG_EV / (n * n));
        ctx.beginPath();
        ctx.moveTo(x + 0.5, PAD.top);
        ctx.lineTo(x + 0.5, PAD.top + ph);
        ctx.stroke();
        ctx.fillText(`n=${n}`, x, PAD.top + 9);
      }
      ctx.setLineDash([]);
    },
    [pairs],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

function SpectrumChart({ spectrum }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "photon energy ħω (eV)",
        yLabel: "energy emitted",
        xTicks: [0, 5, 10, 15, 20, 25, 30],
        xMax: SPECTRUM_MAX_EV,
      });
      const bins = SPECTRUM_BINS;
      const values = Array.from(spectrum.slice(0, bins));
      const top = Math.max(...values);
      ctx.strokeStyle = GRID;
      ctx.fillStyle = AXIS;
      ctx.textAlign = "center";
      // Labels on staggered rows so neighbouring lines stay readable.
      LINES.forEach((line) => {
        const x = sx(line.ev);
        const row = PAD.top + 8 + 11 * line.row;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(x + 0.5, row + 3);
        ctx.lineTo(x + 0.5, PAD.top + ph);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillText(line.label, x, row);
      });
      if (top > 0) {
        const sy = (v) => PAD.top + ph * (1 - v / (top * 1.15));
        ctx.fillStyle = "#ffcc66";
        for (let b = 0; b < bins; b++) {
          if (!values[b]) continue;
          const x0 = sx((b / bins) * SPECTRUM_MAX_EV);
          const x1 = sx(((b + 1) / bins) * SPECTRUM_MAX_EV);
          const y = sy(values[b]);
          ctx.fillRect(x0, y, Math.max(1.5, x1 - x0 - 0.5), PAD.top + ph - y);
        }
      }
    },
    [spectrum],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

// ---------------------------------------------------------------- stars

const LAGRANGE = [
  { key: "r10", label: "10% of mass (core)", color: "#ffcc66" },
  { key: "r50", label: "50% (half-mass)", color: "#64d2ff" },
  { key: "r90", label: "90% (halo)", color: "#bf5af2" },
];

function logAxis(ctx, ph, min, max, sy, label) {
  ctx.fillStyle = AXIS;
  ctx.textAlign = "right";
  for (let e = Math.ceil(Math.log10(min)); e <= Math.floor(Math.log10(max)); e++) {
    const y = sy(10 ** e);
    ctx.strokeStyle = GRID;
    ctx.beginPath();
    ctx.moveTo(PAD.left, y + 0.5);
    ctx.lineTo(PAD.left + 4, y + 0.5);
    ctx.stroke();
    ctx.fillText(e === 0 ? "1" : `10${superscript(e)}`, PAD.left - 3, y + 4);
  }
  void ph;
  void label;
}

const superscript = (e) =>
  String(e)
    .split("")
    .map((c) => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)])
    .join("");

function ProfileChart({ profile, halfMass }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const { values, minPc, maxPc } = profile;
      const bins = values.length;
      const xMin = Math.log10(minPc);
      const xMax = Math.log10(maxPc);
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "radius (pc), log",
        yLabel: "Σ (M☉/pc²), log",
        xTicks: [],
        xMin,
        xMax,
      });
      ctx.fillStyle = AXIS;
      ctx.textAlign = "center";
      for (let e = Math.ceil(xMin); e <= xMax; e++) {
        ctx.fillText(e === 0 ? "1" : `10${superscript(e)}`, sx(e), PAD.top + ph + 12);
      }
      const positive = Array.from(values).filter((v) => v > 0);
      if (!positive.length) return;
      const yMax = Math.max(...positive) * 2;
      const yMin = Math.max(Math.min(...positive) / 2, yMax / 1e7);
      const sy = (v) =>
        PAD.top +
        ph * (1 - (Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin)));
      logAxis(ctx, ph, yMin, yMax, sy);
      if (halfMass > 0) {
        const x = sx(Math.log10(halfMass));
        ctx.strokeStyle = "#64d2ff";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(x + 0.5, PAD.top);
        ctx.lineTo(x + 0.5, PAD.top + ph);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#64d2ff";
        ctx.textAlign = "left";
        ctx.fillText("half-mass", x + 3, PAD.top + 9);
      }
      ctx.strokeStyle = "#ffcc66";
      ctx.fillStyle = "#ffcc66";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      let started = false;
      for (let b = 0; b < bins; b++) {
        if (values[b] <= 0) continue;
        const r = xMin + ((b + 0.5) / bins) * (xMax - xMin);
        const px = sx(r);
        const py = sy(values[b]);
        if (!started) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        started = true;
        ctx.fillRect(px - 1.5, py - 1.5, 3, 3);
      }
      ctx.stroke();
    },
    [profile, halfMass],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

function HistoryChart({ history, series, yLabel, log, reference }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const tMax = Math.max(1, history[history.length - 1]?.t || 1);
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "time (initial crossing times)",
        yLabel,
        xTicks: niceTicks(tMax),
        xMax: tMax,
      });
      const values = history.flatMap((p) => series.map((s) => p[s.key])).filter((v) => v > 0);
      if (!values.length) return;
      let yMin = log ? Math.min(...values) / 1.5 : 0;
      let yMax = log ? Math.max(...values) * 1.5 : Math.max(...values, reference || 0) * 1.15;
      if (log && yMax / yMin < 10) {
        const mid = Math.sqrt(yMax * yMin);
        yMin = mid / 3.2;
        yMax = mid * 3.2;
      }
      const sy = log
        ? (v) =>
            PAD.top +
            ph * (1 - (Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin)))
        : (v) => PAD.top + ph * (1 - v / yMax);
      if (log) logAxis(ctx, ph, yMin, yMax, sy);
      else {
        ctx.fillStyle = AXIS;
        ctx.textAlign = "right";
        for (const t of niceTicks(yMax, 3)) ctx.fillText(formatTick(t), PAD.left - 3, sy(t) + 4);
      }
      if (reference != null) {
        ctx.strokeStyle = MODEL;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(PAD.left, sy(reference) + 0.5);
        ctx.lineTo(w - PAD.right, sy(reference) + 0.5);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.lineWidth = 1.5;
      for (const s of series) {
        ctx.strokeStyle = s.color;
        ctx.beginPath();
        let started = false;
        for (const p of history) {
          const v = p[s.key];
          if (!(v > 0)) continue;
          if (!started) ctx.moveTo(sx(p.t), sy(v));
          else ctx.lineTo(sx(p.t), sy(v));
          started = true;
        }
        ctx.stroke();
      }
    },
    [history, series, yLabel, log, reference],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

function RadialPhaseChart({ phase }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const { r, v, m } = phase;
      let rMax = 0;
      let vMax = 0;
      for (let i = 0; i < r.length; i++) {
        rMax = Math.max(rMax, r[i]);
        vMax = Math.max(vMax, Math.abs(v[i]));
      }
      rMax = Math.min(rMax, 6) || 1;
      vMax = vMax || 1;
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "distance from centre (pc)",
        yLabel: "radial velocity",
        xTicks: niceTicks(rMax),
        xMax: rMax,
      });
      const sy = (val) => PAD.top + ph / 2 - (val / vMax) * (ph / 2) * 0.95;
      ctx.strokeStyle = GRID;
      ctx.beginPath();
      ctx.moveTo(PAD.left, sy(0) + 0.5);
      ctx.lineTo(w - PAD.right, sy(0) + 0.5);
      ctx.stroke();
      ctx.fillStyle = AXIS;
      ctx.textAlign = "right";
      ctx.fillText("out", PAD.left - 3, PAD.top + 10);
      ctx.fillText("in", PAD.left - 3, PAD.top + ph);
      ctx.globalAlpha = 0.75;
      for (let i = 0; i < r.length; i++) {
        if (r[i] > rMax) continue;
        const c = starColor(m[i]);
        ctx.fillStyle = `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)})`;
        const size = m[i] > 3 ? 3 : 2;
        ctx.fillRect(sx(r[i]) - size / 2, sy(v[i]) - size / 2, size, size);
      }
      ctx.globalAlpha = 1;
    },
    [phase],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

function GravityCharts({ charts }) {
  if (!charts) {
    return (
      <aside className="charts">
        <section className="panel">
          <h2>Cluster structure</h2>
          <p className="hint">
            Charts of the whole cluster appear here once the simulation starts: density profile, how
            the core and halo grow or shrink, the virial ratio and radial phase space.
          </p>
        </section>
      </aside>
    );
  }
  const { history, lagrange } = charts;
  return (
    <aside className="charts">
      <section className="panel">
        <div className="chart-header">
          <h2>Cluster structure</h2>
        </div>

        <figure className="chart">
          <figcaption>
            <strong>Density profile</strong>
            <span>r½ = {lagrange[1].toFixed(2)} pc</span>
          </figcaption>
          <ProfileChart profile={charts.profile} halfMass={lagrange[1]} />
          <p className="chart-note">
            Surface density around the centre of mass. A relaxed cluster has a flat, dense core and
            a halo that falls off as a power law.
          </p>
        </figure>

        <figure className="chart">
          <figcaption>
            <strong>Core and halo over time</strong>
          </figcaption>
          <HistoryChart history={history} series={LAGRANGE} yLabel="radius (pc), log" log />
          <p className="chart-note">
            {LAGRANGE.map((s) => (
              <span key={s.key} className="swatch-label">
                <span className="swatch" style={{ background: s.color }} />
                {s.label}
              </span>
            ))}
            <br />
            Radii holding that share of the mass. The core shrinking while the halo grows is
            gravothermal evolution, which leads towards core collapse.
          </p>
        </figure>

        <figure className="chart">
          <figcaption>
            <strong>Virial ratio 2K/|W|</strong>
            <span>{charts.virial.toFixed(2)}</span>
          </figcaption>
          <HistoryChart
            history={history}
            series={[{ key: "q", color: "#ffcc66" }]}
            yLabel="2K/|W|"
            reference={1}
          />
          <p className="chart-note">
            Kinetic vs potential energy. It swings while the system collapses and settles at 1
            (dashed) once it has relaxed into equilibrium.
          </p>
        </figure>

        <figure className="chart">
          <figcaption>
            <strong>Radial phase space</strong>
            <span>
              core stars {charts.coreMeanMass.toFixed(2)} M☉ vs all {charts.meanMass.toFixed(2)} M☉
            </span>
          </figcaption>
          <RadialPhaseChart phase={charts.phase} />
          <p className="chart-note">
            Each dot is a star, coloured by mass. During a collapse it winds into spirals (phase
            mixing). Heavy stars gathering near r = 0 is mass segregation: core stars weigh more on
            average.
          </p>
        </figure>
      </section>
    </aside>
  );
}

export default function Charts({ mode, charts, radiationOn, running }) {
  if (mode === "gravity") return <GravityCharts charts={charts} />;
  return <SpeciesCharts mode={mode} charts={charts} radiationOn={radiationOn} running={running} />;
}

function SpeciesCharts({ mode, charts, radiationOn, running }) {
  const speciesList = SPECIES[mode];
  const present = speciesList.filter((s) => charts?.species?.[s.key]);
  const [selected, setSelected] = useState(null);
  const current = present.find((s) => s.key === selected) || present[0];
  const data = current ? charts.species[current.key] : null;

  if (!charts) {
    return (
      <aside className="charts">
        <section className="panel">
          <h2>Ensemble</h2>
          <p className="hint">
            Charts of the whole ensemble appear here once the simulation starts: energy
            distribution, phase space, {mode === "atomic" ? "level populations" : "bound pairs"} and
            the emitted spectrum.
          </p>
        </section>
      </aside>
    );
  }

  const spectrumTotal = charts.spectrum
    ? Array.from(charts.spectrum).reduce((s, v) => s + v, 0)
    : 0;

  return (
    <aside className="charts">
      <section className="panel">
        <div className="chart-header">
          <h2>Ensemble</h2>
          <div className="pills" role="tablist" aria-label="Species shown">
            {present.map((s) => (
              <button
                key={s.key}
                type="button"
                role="tab"
                aria-selected={current?.key === s.key}
                className={current?.key === s.key ? "pill active" : "pill"}
                onClick={() => setSelected(s.key)}
              >
                <span className="dot" style={{ background: s.color }} />
                {s.label}
              </button>
            ))}
          </div>
        </div>

        <figure className="chart">
          <figcaption>
            <strong>Energy distribution</strong>
            {data && <span>kT = {formatTemperature(data.kT)}</span>}
          </figcaption>
          <EnergyChart data={data} color={current?.color} />
          <p className="chart-note">
            Bars: measured. Dashed: Maxwell–Boltzmann at the measured temperature (in 2D, a straight
            line on this log scale).
          </p>
          {present.length > 1 && (
            <p className="chart-note">
              Temperatures:{" "}
              {present
                .map((s) => `${s.label.toLowerCase()} ${charts.species[s.key].kT.toFixed(2)}`)
                .join(" · ")}{" "}
              eV {running ? "(equipartition: they should converge)" : ""}
            </p>
          )}
        </figure>

        <figure className="chart">
          <figcaption>
            <strong>Phase space</strong>
            <span>{data ? `${data.px.length.toLocaleString()} shown` : ""}</span>
          </figcaption>
          <PhaseChart data={data} color={current?.color} />
        </figure>

        {mode === "atomic" && charts.levels && (
          <figure className="chart">
            <figcaption>
              <strong>Atomic levels</strong>
              <span>
                ionized{" "}
                {Math.round(
                  (100 * charts.ions) /
                    Math.max(1, charts.ions + charts.levels.reduce((s, v) => s + v, 0)),
                )}
                %
              </span>
            </figcaption>
            <LevelsChart levels={charts.levels} ions={charts.ions} kT={charts.kT} />
            <p className="chart-note">
              Bars: share of atoms in each level. White ticks: Boltzmann, 2n²·e^(−Eₙ/kT), at the
              measured temperature.
            </p>
          </figure>
        )}

        {mode === "classical" && charts.pairs && (
          <figure className="chart">
            <figcaption>
              <strong>Bound e⁻–p⁺ pairs</strong>
              <span>{charts.pairs.bound.toLocaleString()} pairs</span>
            </figcaption>
            <PairsChart pairs={charts.pairs} />
            <p className="chart-note">
              Classical "atoms" take any binding energy, all the way to the limit set by the
              particle size ε ({(-charts.pairs.minEV).toFixed(1)} eV now). Dashed: the only values
              Bohr allows.
            </p>
          </figure>
        )}

        <figure className="chart">
          <figcaption>
            <strong>Emitted spectrum</strong>
            {radiationOn && <span>{spectrumTotal.toFixed(1)} eV so far</span>}
          </figcaption>
          {radiationOn ? (
            <>
              <SpectrumChart spectrum={charts.spectrum} />
              <p className="chart-note">
                {mode === "atomic"
                  ? "Bohr atoms emit only at the differences between levels: sharp lines."
                  : "Classical charges radiate at whatever frequency they orbit: a continuum."}
              </p>
            </>
          ) : (
            <p className="hint">Radiation is off. Turn it on in the setup to see the spectrum.</p>
          )}
        </figure>
      </section>
    </aside>
  );
}
