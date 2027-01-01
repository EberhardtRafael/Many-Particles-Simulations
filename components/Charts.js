"use client";

// Side panel of live ensemble charts. Data comes from the worker
// (lib/diagnostics.js) a few times per second.

import { createContext, useContext, useEffect, useRef, useState } from "react";
import { SPECIES, temperatureColor } from "../lib/diagnostics";
import { STAGE_LABELS, msLuminosity, msRadius, temperatureOf, turnoffMass } from "../lib/stellar";
import {
  KELVIN_PER_EV,
  LEVEL_COLORS,
  RY,
  SPECTRUM_BINS,
  SPECTRUM_MAX_EV,
  photonColor,
  levelDegeneracy,
  toEV,
} from "../lib/physics";

// On a phone the charts' explanations start folded.
const Compact = createContext(false);
function ChartNote({ children }) {
  if (!useContext(Compact)) return <p className="chart-note">{children}</p>;
  return (
    <details className="chart-note fold">
      <summary>What this shows</summary>
      <p>{children}</p>
    </details>
  );
}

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

// kT in eV, with the temperature in kelvin and degrees Celsius.
export const formatTemperature = (ev) => {
  const kelvin = ev * KELVIN_PER_EV;
  const celsius = Math.round(kelvin - 273.15).toLocaleString();
  return `${ev < 10 ? ev.toFixed(2) : ev.toFixed(1)} eV (${Math.round(kelvin).toLocaleString()} K, ${celsius} °C)`;
};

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

// Error function (Abramowitz & Stegun 7.1.26, |error| < 1.5 × 10⁻⁷).
function erf(x) {
  const t = 1 / (1 + 0.3275911 * x);
  const poly =
    t *
    (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return 1 - poly * Math.exp(-x * x);
}

// Share of a Maxwell–Boltzmann gas with kinetic energy below E, for f = 2
// or 3 degrees of freedom. 2D: P(E) = e^(−E/kT)/kT. 3D: P(E) =
// 2·√(E/π)·(kT)^(−3/2)·e^(−E/kT).
function maxwellCdf(E, kT, dims) {
  const u = E / kT;
  if (dims === 3) return erf(Math.sqrt(u)) - (2 / Math.sqrt(Math.PI)) * Math.sqrt(u) * Math.exp(-u);
  return 1 - Math.exp(-u);
}

function EnergyChart({ data, color, dims = 2 }) {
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
      // Maxwell–Boltzmann count expected in each bin.
      const expected = Array.from(
        { length: bins },
        (_, b) =>
          count * (maxwellCdf((b + 1) * binWidth, kT, dims) - maxwellCdf(b * binWidth, kT, dims)),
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
    [data, color, dims],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

function PhaseChart({ data, color, xMax = 800 }) {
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
        xTicks: niceTicks(xMax),
        xMax,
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
    [data, color, xMax],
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

// Energy per photon-energy bin. Bars below the axis (the felt light's wall
// spectrum only): light the hot walls sent into the box.
function SpectrumChart({ spectrum, yLabel = "energy emitted" }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "photon energy ħω (eV)",
        yLabel,
        xTicks: [0, 5, 10, 15, 20, 25, 30],
        xMax: SPECTRUM_MAX_EV,
      });
      const bins = SPECTRUM_BINS;
      const values = Array.from(spectrum.slice(0, bins));
      const top = Math.max(0, ...values);
      const bottom = Math.min(0, ...values);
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
      if (top > 0 || bottom < 0) {
        const span = 1.15 * (top - bottom);
        const sy = (v) => PAD.top + ph * ((top * 1.15 - v) / span);
        const zero = sy(0);
        if (bottom < 0) {
          ctx.strokeStyle = AXIS;
          ctx.beginPath();
          ctx.moveTo(sx(0), zero + 0.5);
          ctx.lineTo(sx(SPECTRUM_MAX_EV), zero + 0.5);
          ctx.stroke();
        }
        for (let b = 0; b < bins; b++) {
          if (!values[b]) continue;
          // Each bar in the colour of its light (infrared deep red,
          // ultraviolet violet), the same colours the light waves use.
          const [r, g, bl] = photonColor(((b + 0.5) / bins) * SPECTRUM_MAX_EV);
          ctx.fillStyle = `rgb(${Math.round(255 * r)}, ${Math.round(255 * g)}, ${Math.round(255 * bl)})`;
          const x0 = sx((b / bins) * SPECTRUM_MAX_EV);
          const x1 = sx(((b + 1) / bins) * SPECTRUM_MAX_EV);
          const y = sy(values[b]);
          ctx.fillRect(x0, Math.min(y, zero), Math.max(1.5, x1 - x0 - 0.5), Math.abs(zero - y));
        }
      }
    },
    [spectrum],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

// The spectrometer behind the box: the share of the white beam that comes
// out, bin by bin, against photon energy on a log scale. Dark lines are the
// atoms taking light at their lines; the drop above an edge is
// photoionization. Bins the beam has barely reached aren't drawn.
const SPECTROMETER_MARKS = [
  { ev: RYDBERG_EV * (1 / 9 - 1 / 16), label: "Pα", row: 0 },
  { ev: RYDBERG_EV * (1 / 4 - 1 / 9), label: "Hα", row: 0 },
  { ev: RYDBERG_EV * (1 / 4 - 1 / 16), label: "Hβ", row: 1 },
  { ev: RYDBERG_EV / 4, label: "n=2 edge", row: 3 },
  { ev: RYDBERG_EV * (1 - 1 / 4), label: "Lyα", row: 0 },
  { ev: RYDBERG_EV * (1 - 1 / 9), label: "Lyβ", row: 1 },
  { ev: RYDBERG_EV, label: "n=1 edge", row: 3, align: "right" },
];
function SpectrometerChart({ spectrometer }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const { incident, transmitted, minEV, maxEV } = spectrometer;
      const lo = Math.log10(minEV);
      const hi = Math.log10(maxEV);
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "photon energy ħω (eV, log scale)",
        yLabel: "share that gets through",
        xMin: lo,
        xMax: hi,
      });
      ctx.fillStyle = AXIS;
      ctx.textAlign = "center";
      for (const t of [0.5, 1, 2, 5, 10])
        ctx.fillText(String(t), sx(Math.log10(t)), PAD.top + ph + 12);
      const sy = (v) => PAD.top + ph * (1 - v / 1.2);
      ctx.strokeStyle = GRID;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(PAD.left, sy(1) + 0.5);
      ctx.lineTo(sx(hi), sy(1) + 0.5);
      ctx.stroke();
      SPECTROMETER_MARKS.forEach((m) => {
        const x = sx(Math.log10(m.ev));
        const row = PAD.top + 8 + 11 * m.row;
        ctx.beginPath();
        ctx.moveTo(x + 0.5, row + 3);
        ctx.lineTo(x + 0.5, PAD.top + ph);
        ctx.stroke();
        ctx.textAlign = m.align ?? "center";
        ctx.fillText(m.label, m.align === "right" ? x - 2 : x, row);
        ctx.textAlign = "center";
      });
      ctx.setLineDash([]);
      ctx.fillStyle = AXIS;
      ctx.textAlign = "right";
      for (const t of [0, 0.5, 1]) ctx.fillText(String(t), PAD.left - 3, sy(t) + 3);
      // The transmission as a line, one point per pixel column: what came
      // out ÷ what went in, summed over the column's bins (a line one bin
      // wide still shows as a notch).
      const bins = incident.length;
      const enough = Math.max(...incident) * 0.02;
      const columns = new Map();
      for (let b = 0; b < bins; b++) {
        if (!(incident[b] > 0)) continue;
        const col = Math.round(sx(lo + ((hi - lo) * (b + 0.5)) / bins));
        const ev = minEV * (maxEV / minEV) ** ((b + 0.5) / bins);
        const c = columns.get(col) ?? { sent: 0, out: 0, ev };
        c.sent += incident[b];
        c.out += transmitted[b];
        columns.set(col, c);
      }
      for (const [col, c] of columns) {
        if (!(c.sent > enough)) columns.delete(col);
        else c.t = Math.min(1.2, c.out / c.sent);
      }
      const points = [...columns.entries()].sort((a, b) => a[0] - b[0]);
      ctx.lineWidth = 1.5;
      for (let i = 1; i < points.length; i++) {
        const [x0, p0] = points[i - 1];
        const [x1, p1] = points[i];
        const [r, g, bl] = photonColor(p1.ev);
        ctx.strokeStyle = `rgb(${Math.round(255 * r)}, ${Math.round(255 * g)}, ${Math.round(255 * bl)})`;
        ctx.beginPath();
        ctx.moveTo(x0, sy(p0.t));
        ctx.lineTo(x1, sy(p1.t));
        ctx.stroke();
      }
      ctx.lineWidth = 1;
    },
    [spectrometer],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

// Line shifts caused by the fields: each emitted photon's energy minus the
// unshifted Bohr line, summed over all lines. Zeeman alone gives the normal
// triplet (0, ±μ_B·B); the Stark effect spreads lines symmetrically.
function ShiftChart({ shifts, range }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "shift from the unshifted line (eV)",
        yLabel: "energy emitted",
        xMin: -range,
        xMax: range,
      });
      ctx.fillStyle = AXIS;
      ctx.textAlign = "center";
      for (const t of [-range, -range / 2, 0, range / 2, range]) {
        ctx.fillText(t === 0 ? "0" : t.toPrecision(2), sx(t), PAD.top + ph + 12);
      }
      const bins = shifts.length;
      const top = Math.max(...shifts);
      if (top <= 0) return;
      const sy = (v) => PAD.top + ph * (1 - v / (top * 1.15));
      const width = Math.max(1.5, ((sx(range) - sx(-range)) / bins) * 0.8);
      ctx.fillStyle = "#ffcc66";
      for (let b = 0; b < bins; b++) {
        if (!shifts[b]) continue;
        const x = sx(((b / (bins - 1)) * 2 - 1) * range);
        const y = sy(shifts[b]);
        ctx.fillRect(x - width / 2, y, width, PAD.top + ph - y);
      }
    },
    [shifts, range],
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
        yLabel: profile.volume ? "ρ (M☉/pc³), log" : "Σ (M☉/pc²), log",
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

function HistoryChart({ history, series, yLabel, log, reference, xLabel }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const tMax = Math.max(1, history[history.length - 1]?.t || 1);
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: xLabel || "time (initial crossing times)",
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
    [history, series, yLabel, log, reference, xLabel],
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
        const c = phase.t[i] > 0 ? temperatureColor(phase.t[i]) : [0.6, 0.6, 0.65];
        ctx.fillStyle = `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)})`;
        const size = m[i] > 3 ? 3.5 : m[i] > 1 ? 2.5 : 2;
        ctx.fillRect(sx(r[i]) - size / 2, sy(v[i]) - size / 2, size, size);
      }
      ctx.globalAlpha = 1;
    },
    [phase],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

// Zero-age main sequence, for reference on the HR diagram.
const ZAMS = Array.from({ length: 40 }, (_, k) => {
  const m = 0.15 * (25 / 0.15) ** (k / 39);
  const L = msLuminosity(m);
  return [Math.log10(temperatureOf(L, msRadius(m))), Math.log10(L)];
});
const HR_T = [4.65, 3.35]; // log T, hot on the left (astronomers' convention)
const HR_L = [-4.5, 6];

function HRChart({ hr }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "surface temperature (K) ← hotter",
        yLabel: "luminosity (L☉), log",
        xTicks: [],
        xMin: HR_T[0],
        xMax: HR_T[1],
      });
      const sy = (l) => PAD.top + ph * (1 - (l - HR_L[0]) / (HR_L[1] - HR_L[0]));
      ctx.fillStyle = AXIS;
      ctx.textAlign = "center";
      for (const T of [30000, 10000, 5000, 3000]) {
        const label = T >= 10000 ? `${T / 1000}k` : T.toLocaleString();
        ctx.fillText(label, sx(Math.log10(T)), PAD.top + ph + 12);
      }
      ctx.textAlign = "right";
      for (const e of [-4, -2, 0, 2, 4, 6]) {
        ctx.fillText(e === 0 ? "1" : `10${superscript(e)}`, PAD.left - 3, sy(e) + 4);
      }
      // Main-sequence reference band.
      ctx.strokeStyle = "#333";
      ctx.lineWidth = 6;
      ctx.lineCap = "round";
      ctx.beginPath();
      ZAMS.forEach(([t, l], k) => (k ? ctx.lineTo(sx(t), sy(l)) : ctx.moveTo(sx(t), sy(l))));
      ctx.stroke();
      ctx.lineWidth = 1;
      ctx.fillStyle = "#777";
      ctx.textAlign = "left";
      ctx.fillText("main sequence", sx(4.25), sy(0.6));
      ctx.fillText("giants", sx(3.72), sy(3.6));
      ctx.fillText("white dwarfs", sx(4.5), sy(-3.4));
      // Stars.
      const { logT, logL, stage } = hr;
      for (let i = 0; i < logT.length; i++) {
        const c = temperatureColor(10 ** logT[i]);
        ctx.fillStyle = `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)})`;
        const size = stage[i] === 1 ? 3 : 2;
        const l = Math.min(HR_L[1], Math.max(HR_L[0], logL[i]));
        ctx.fillRect(sx(logT[i]) - size / 2, sy(l) - size / 2, size, size);
      }
    },
    [hr],
  );
  return <canvas ref={ref} className="chart-canvas tall" />;
}

const formatAge = (myr) =>
  myr >= 1000
    ? `${(myr / 1000).toFixed(myr >= 1e4 ? 0 : 1)} Gyr`
    : `${myr.toFixed(myr < 10 ? 1 : 0)} Myr`;

function GravityCharts({ charts }) {
  if (!charts) {
    // Before the first measurement of a run arrives.
    return <aside className="charts" />;
  }
  const { history, lagrange } = charts;
  return (
    <aside className="charts">
      <section className="panel">
        <div className="chart-header">
          <h2>Cluster structure</h2>
        </div>

        {charts.hr && (
          <figure className="chart">
            <figcaption>
              <strong>HR diagram</strong>
              <span>
                age {formatAge(charts.stellarAge)}
                {charts.stellarAge > 0 &&
                  ` · turn-off ${turnoffMass(charts.stellarAge).toFixed(2)} M☉`}
              </span>
            </figcaption>
            <HRChart hr={charts.hr} />
            <ChartNote>
              {charts.stageCounts
                .map((c, k) => `${c.toLocaleString()} ${STAGE_LABELS[k]}`)
                .join(" · ")}
              . All stars are born together, so the heaviest leave the main sequence first: the
              turn-off creeps down as the cluster ages (that is how real cluster ages are measured).
              Stars above it are merger products (blue stragglers).
              {charts.stellarAge > 13800 && " This is already older than the universe (13.8 Gyr)."}
            </ChartNote>
          </figure>
        )}

        <figure className="chart">
          <figcaption>
            <strong>Density profile</strong>
            <span>r½ = {lagrange[1].toFixed(2)} pc</span>
          </figcaption>
          <ProfileChart profile={charts.profile} halfMass={lagrange[1]} />
          <ChartNote>
            {charts.profile.volume ? "Density" : "Surface density"} around the centre of mass. A
            relaxed cluster has a flat, dense core and a halo that falls off as a power law.
          </ChartNote>
        </figure>

        <figure className="chart">
          <figcaption>
            <strong>Core and halo over time</strong>
          </figcaption>
          <HistoryChart history={history} series={LAGRANGE} yLabel="radius (pc), log" log />
          <ChartNote>
            {LAGRANGE.map((s) => (
              <span key={s.key} className="swatch-label">
                <span className="swatch" style={{ background: s.color }} />
                {s.label}
              </span>
            ))}
            <br />
            Radii holding that share of the mass. The core shrinking while the halo grows is
            gravothermal evolution, which leads towards core collapse.
          </ChartNote>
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
          <ChartNote>
            Kinetic vs potential energy. It swings while the system collapses and settles at 1
            (dashed) once it has relaxed into equilibrium.
          </ChartNote>
        </figure>

        <figure className="chart">
          <figcaption>
            <strong>Radial phase space</strong>
            <span>
              core stars {charts.coreMeanMass.toFixed(2)} M☉ vs all {charts.meanMass.toFixed(2)} M☉
            </span>
          </figcaption>
          <RadialPhaseChart phase={charts.phase} />
          <ChartNote>
            Each dot is a star (heavy ones drawn bigger). During a collapse it winds into spirals
            (phase mixing). Heavy stars gathering near r = 0 is mass segregation: core stars weigh
            more on average.
          </ChartNote>
        </figure>
      </section>
    </aside>
  );
}

// ---------------------------------------------------------------- galaxy

const CURVES = [
  { key: "measured", label: "measured", color: "#ffcc66", points: true },
  { key: "visible", label: "visible matter alone", color: "#64d2ff", dash: [5, 4] },
  { key: "dark", label: "dark matter alone", color: "#bf5af2", dash: [2, 3] },
  { key: "total", label: "visible + dark", color: "#e6e6e6" },
];

function RotationCurveChart({ curve, darkMatter }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const rMax = curve.radius[curve.radius.length - 1] + 0.6;
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "distance from the centre (kpc)",
        yLabel: "speed (km/s)",
        xTicks: niceTicks(rMax),
        xMax: rMax,
      });
      const all = CURVES.flatMap((c) => curve[c.key]).filter((v) => v != null);
      const vMax = Math.max(250, ...all) * 1.1;
      const sy = (v) => PAD.top + ph * (1 - v / vMax);
      ctx.fillStyle = AXIS;
      ctx.textAlign = "right";
      for (const t of niceTicks(vMax, 3)) ctx.fillText(formatTick(t), PAD.left - 3, sy(t) + 4);
      for (const c of CURVES) {
        if (c.key === "dark" && !darkMatter) continue;
        if (c.key === "total" && !darkMatter) continue;
        const values = curve[c.key];
        ctx.strokeStyle = c.color;
        ctx.fillStyle = c.color;
        ctx.lineWidth = c.points ? 1 : 1.5;
        ctx.setLineDash(c.dash || []);
        ctx.beginPath();
        let started = false;
        values.forEach((v, k) => {
          if (v == null) return;
          const px = sx(curve.radius[k]);
          const py = sy(v);
          if (c.points) ctx.fillRect(px - 2, py - 2, 4, 4);
          else if (!started) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
          started = true;
        });
        if (!c.points) ctx.stroke();
      }
      ctx.setLineDash([]);
    },
    [curve, darkMatter],
  );
  return <canvas ref={ref} className="chart-canvas tall" />;
}

const formatMass = (m) => {
  const e = Math.floor(Math.log10(m));
  return `${(m / 10 ** e).toFixed(1)}×10${String(e).replace(/[0-9]/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d])}`;
};

const RING_SERIES = [
  { key: "biggest", color: "#e8eeff", label: "biggest body" },
  { key: "moonlets", color: "#ffcc73", label: "other moonlets" },
  { key: "ring", color: "#64d2ff", label: "loose in the ring" },
  { key: "escaped", color: "#b48cff", label: "escaping" },
  { key: "planet", color: "#ff7a6b", label: "fell on the planet" },
];

// Ring profile: grains per unit area at each distance from the planet,
// with the Roche limit marked.
function RingProfileChart({ profile, profileMax, roche, rocheRigid }) {
  const ref = useCanvas(
    (ctx, w, h) => {
      const { ph, sx } = frame(ctx, w, h, {
        xLabel: "distance from the planet's centre (planet radii)",
        yLabel: "grains per area",
        xTicks: niceTicks(profileMax),
        xMax: profileMax,
      });
      const sy = (v) => PAD.top + ph * (1 - v);
      // The planet itself.
      ctx.fillStyle = "rgba(255,255,255,0.06)";
      ctx.fillRect(sx(0), PAD.top, sx(1) - sx(0), ph);
      ctx.setLineDash([4, 3]);
      for (const [d, color] of [
        [roche, "#e67373"],
        [rocheRigid, "#d9a659"],
      ]) {
        if (!d) continue;
        ctx.strokeStyle = color;
        ctx.beginPath();
        ctx.moveTo(sx(d) + 0.5, PAD.top);
        ctx.lineTo(sx(d) + 0.5, PAD.top + ph);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      const bw = profileMax / profile.length;
      ctx.fillStyle = "#64d2ff";
      profile.forEach((v, b) => {
        if (v <= 0) return;
        const x0 = sx(b * bw);
        const x1 = sx((b + 1) * bw);
        ctx.fillRect(x0, sy(v), Math.max(1, x1 - x0 - 1), PAD.top + ph - sy(v));
      });
    },
    [profile, profileMax, roche, rocheRigid],
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

function RingCharts({ charts }) {
  if (!charts?.history?.length) {
    // Before the first measurement of a run arrives.
    return <aside className="charts" />;
  }
  return (
    <aside className="charts">
      <section className="panel">
        <div className="chart-header">
          <h2>Rings</h2>
        </div>
        <figure className="chart">
          <figcaption>
            <strong>Where the grains are</strong>
          </figcaption>
          <HistoryChart
            history={charts.history}
            series={RING_SERIES}
            yLabel="% of grains"
            xLabel="time (orbits at the Roche limit)"
          />
          <ChartNote>
            {RING_SERIES.map((s) => (
              <span key={s.key} className="swatch-label">
                <span className="swatch" style={{ background: s.color }} />
                {s.label}
              </span>
            ))}
            <br />A moon torn apart moves its grains from “biggest body” to “ring”; ring grains
            clumping outside the Roche limit move into “moonlets”.
          </ChartNote>
        </figure>
        <figure className="chart">
          <figcaption>
            <strong>Ring profile</strong>
            <span>Roche limit {charts.roche.toFixed(2)} R</span>
          </figcaption>
          <RingProfileChart
            profile={charts.profile}
            profileMax={charts.profileMax}
            roche={charts.roche}
            rocheRigid={charts.rocheRigid}
          />
          <ChartNote>
            How crowded the grains are at each distance (the shaded band is the planet; dashed, the
            Roche limits for a fluid moon, red, and a rigid one, orange). Real rings end near their
            Roche limit: Saturn’s main rings stop at 2.3 Saturn radii, and its small moons start
            right there.
          </ChartNote>
        </figure>
        {charts.lagrange && (
          <ChartNote>
            The coloured dots around the biggest body are its Lagrange points with the planet: L1
            and L2 (red, either side of it) are where grains spill out when it is torn; L4 and L5
            (green, 60° ahead and behind on its orbit) are stable, where co-orbiting grains or moons
            can stay for good.
          </ChartNote>
        )}
      </section>
    </aside>
  );
}

function TidalCharts({ charts }) {
  if (!charts?.history?.length) {
    // Before the first measurement of a run arrives.
    return <aside className="charts" />;
  }
  const last = charts.history[charts.history.length - 1];
  return (
    <aside className="charts">
      <section className="panel">
        <div className="chart-header">
          <h2>Encounter</h2>
        </div>
        <figure className="chart">
          <figcaption>
            <strong>Distance between the galaxies</strong>
            <span>{last.separation.toFixed(1)} kpc</span>
          </figcaption>
          <HistoryChart
            history={charts.history}
            series={[{ key: "separation", color: "#ffd479" }]}
            yLabel="kpc"
            xLabel="time (Gyr)"
          />
          <ChartNote>
            Each dip is a close pass. With halo friction every swing is shorter, until the two
            centres settle into one: a merger.
          </ChartNote>
        </figure>
        {charts.gas && (
          <figure className="chart">
            <figcaption>
              <strong>Star formation rate</strong>
              <span>{last.sfr.toFixed(1)} M☉/yr</span>
            </figcaption>
            <HistoryChart
              history={charts.history}
              series={[{ key: "sfr", color: "#64d2ff" }]}
              yLabel="M☉ per year"
              xLabel="time (Gyr)"
            />
            <ChartNote>
              Watch it jump at each close pass: the encounter squeezes the gas (the Milky Way today
              makes about 1–2 M☉ of stars a year).
            </ChartNote>
          </figure>
        )}
        <figure className="chart">
          <figcaption>
            <strong>Stars pulled out</strong>
            <span>{last.tails.toFixed(0)}% in tails</span>
          </figcaption>
          <HistoryChart
            history={charts.history}
            series={[
              { key: "tails", color: "#64d2ff" },
              { key: "captured", color: "#ff9f6b" },
            ]}
            yLabel="% of stars"
            xLabel="time (Gyr)"
          />
          <ChartNote>
            <span className="swatch-label">
              <span className="swatch" style={{ background: "#64d2ff" }} />
              in tails and bridges (beyond 1.5 disc radii)
            </span>
            <span className="swatch-label">
              <span className="swatch" style={{ background: "#ff9f6b" }} />
              captured by the other galaxy
            </span>
            <br />
            Tides stretch a disc along the line to the other galaxy: the near side is pulled harder
            than the centre, the far side less, so stars stream out on both sides.
          </ChartNote>
        </figure>
      </section>
    </aside>
  );
}

function GalaxyCharts({ charts }) {
  if (!charts?.curve) {
    // Before the first measurement of a run arrives.
    return <aside className="charts" />;
  }
  const { curve, budget, darkMatter } = charts;
  const total = budget.visible + budget.dark;
  return (
    <aside className="charts">
      <section className="panel">
        <div className="chart-header">
          <h2>Galaxy</h2>
        </div>
        <figure className="chart">
          <figcaption>
            <strong>Rotation curve</strong>
          </figcaption>
          <RotationCurveChart curve={curve} darkMatter={darkMatter} />
          <ChartNote>
            {CURVES.filter((c) => darkMatter || (c.key !== "dark" && c.key !== "total")).map(
              (c) => (
                <span key={c.key} className="swatch-label">
                  <span className="swatch" style={{ background: c.color }} />
                  {c.label}
                </span>
              ),
            )}
            <br />
            {darkMatter
              ? "Real galaxies rotate like the measured points: just as fast far out as near the centre. The visible matter alone would let the speed fall off; the difference is the dark matter."
              : charts.builtWithDarkMatter
                ? "The dark matter is gone, but the stars still move at the speeds it set: far too fast for the visible mass alone (blue) to hold, so the disc flies apart."
                : "Without dark matter the speeds fall with distance, as the visible mass predicts. Real galaxies don't do that: their curves stay flat, which is how dark matter was found."}
          </ChartNote>
        </figure>
        {charts.history?.length > 1 && (
          <figure className="chart">
            <figcaption>
              <strong>Star formation rate</strong>
              <span>{charts.history[charts.history.length - 1].sfr.toFixed(1)} M☉/yr</span>
            </figcaption>
            <HistoryChart
              history={charts.history.map((p) => ({ ...p, t: p.t }))}
              series={[{ key: "sfr", color: "#64d2ff" }]}
              yLabel="M☉ per year"
              xLabel="time (Gyr)"
            />
            <ChartNote>
              How much gas turns into stars each year (the Milky Way today: about 1–2 M☉/yr). Bursts
              follow gas gathering in the disc; supernova feedback slows them down.
            </ChartNote>
          </figure>
        )}

        {charts.blackHole && charts.history?.length > 1 && (
          <figure className="chart">
            <figcaption>
              <strong>Active nucleus</strong>
              <span>
                {formatMass(charts.blackHole.mass)} M☉ ·{" "}
                {(charts.blackHole.eddington * 100).toFixed(0)}% Eddington
              </span>
            </figcaption>
            <HistoryChart
              history={charts.history}
              series={[{ key: "L", color: "#ffd60a" }]}
              yLabel="luminosity (L☉), log"
              xLabel="time (Gyr)"
              log
            />
            <ChartNote>
              The black hole shines as it swallows gas: {charts.blackHole.rate.toFixed(2)} M☉/yr
              now, {formatMass(Math.max(1, charts.blackHole.swallowed))} M☉ so far. At its peak it
              can outshine all the galaxy’s stars (the Milky Way: ~2×10¹⁰ L☉). Its heat pushes gas
              away, so it flickers and slows star formation around it.
            </ChartNote>
          </figure>
        )}

        <figure className="chart">
          <figcaption>
            <strong>Mass within {budget.radiusKpc} kpc</strong>
            <span>{formatMass(total)} M☉</span>
          </figcaption>
          <div className="mass-bars">
            {[
              ["stars", budget.stars, "#ffcc66"],
              ["gas", budget.gas, "#ff6688"],
            ]
              .filter(([, m]) => m > 0)
              .map(([label, m, color]) => (
                <div className="mass-bar" key={label}>
                  <span>{label}</span>
                  <div>
                    <i style={{ width: `${(100 * m) / total}%`, background: color }} />
                  </div>
                  <span>{Math.round((100 * m) / total)}%</span>
                </div>
              ))}
            <div className="mass-bar">
              <span>dark</span>
              <div>
                <i style={{ width: `${(100 * budget.dark) / total}%`, background: "#bf5af2" }} />
              </div>
              <span>{Math.round((100 * budget.dark) / total)}%</span>
            </div>
          </div>
          <ChartNote>
            Most of a galaxy’s mass is dark: it is detected only through its pull on what we can
            see.
          </ChartNote>
        </figure>
      </section>
    </aside>
  );
}

export default function Charts({ compact = false, ...props }) {
  return (
    <Compact.Provider value={compact}>
      <ChartsFor {...props} />
    </Compact.Provider>
  );
}

function ChartsFor({ mode, charts, radiationOn, lightFelt, running }) {
  if (mode === "gravity") return <GravityCharts charts={charts} />;
  if (mode === "galaxy") return <GalaxyCharts charts={charts} />;
  if (mode === "tidal") return <TidalCharts charts={charts} />;
  if (mode === "rings") return <RingCharts charts={charts} />;
  return (
    <SpeciesCharts
      mode={mode}
      charts={charts}
      radiationOn={radiationOn}
      lightFelt={lightFelt}
      running={running}
    />
  );
}

function SpeciesCharts({ mode, charts, radiationOn, lightFelt, running }) {
  const speciesList = SPECIES[mode];
  const present = speciesList.filter((s) => charts?.species?.[s.key]);
  const [selected, setSelected] = useState(null);
  const current = present.find((s) => s.key === selected) || present[0];
  const data = current ? charts.species[current.key] : null;

  if (!charts) {
    // Before the first measurement of a run arrives.
    return <aside className="charts" />;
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
            {data && <span>kinetic kT = {formatTemperature(data.kT)}</span>}
          </figcaption>
          <EnergyChart data={data} color={current?.color} dims={charts.dims} />
          <ChartNote>
            Bars: measured. Dashed: Maxwell–Boltzmann at the measured temperature
            {charts.dims === 3
              ? " (in 3D: rising as √E, then falling off exponentially)."
              : " (in 2D, a straight line on this log scale)."}{" "}
            The kinetic temperature is a true temperature only in equilibrium: when the bars follow
            the dashed curve and the species agree.
          </ChartNote>
          {present.length > 1 && (
            <ChartNote>
              Temperatures:{" "}
              {present
                .map((s) => `${s.label.toLowerCase()} ${charts.species[s.key].kT.toFixed(2)}`)
                .join(" · ")}{" "}
              eV {running ? "(equipartition: they should converge)" : ""}
            </ChartNote>
          )}
        </figure>

        <figure className="chart">
          <figcaption>
            <strong>Phase space</strong>
            <span>{data ? `${data.px.length.toLocaleString()} shown` : ""}</span>
          </figcaption>
          <PhaseChart data={data} color={current?.color} xMax={charts.width} />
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
                %{charts.saha != null && ` · Saha ${(100 * charts.saha).toFixed(0)}%`}
              </span>
            </figcaption>
            <LevelsChart levels={charts.levels} ions={charts.ions} kT={charts.kT} />
            <ChartNote>
              Bars: share of atoms in each level. White ticks: Boltzmann, 2n²·e^(−Eₙ/kT), at the
              measured temperature. Saha: the ionized share a gas in equilibrium would have at that
              temperature and this box&apos;s density.
            </ChartNote>
          </figure>
        )}

        {mode === "atomic" && charts.spectrometer && (
          <figure className="chart">
            <figcaption>
              <strong>Spectrometer</strong>
              <span>white light through the gas</span>
            </figcaption>
            <SpectrometerChart spectrometer={charts.spectrometer} />
            <ChartNote>
              The share of the lamp’s light that comes out of the far side, at each energy. Dark
              gaps: atoms taking light at their lines (Lyman from n = 1, Balmer only from atoms in n
              = 2). Above an edge, atoms in that level are ionized. Light the atoms re-emit goes
              every way and isn’t counted.
            </ChartNote>
          </figure>
        )}

        {mode === "classical" && charts.pairs && (
          <figure className="chart">
            <figcaption>
              <strong>Bound e⁻–p⁺ pairs</strong>
              <span>{charts.pairs.bound.toLocaleString()} pairs</span>
            </figcaption>
            <PairsChart pairs={charts.pairs} />
            <ChartNote>
              Classical “atoms” take any binding energy, all the way to the limit set by the
              particle size ε ({(-charts.pairs.minEV).toFixed(1)} eV now). Dashed: the only values
              Bohr allows.
            </ChartNote>
          </figure>
        )}

        {mode === "atomic" && radiationOn && charts.shifts && (
          <figure className="chart">
            <figcaption>
              <strong>Line shifts from the fields</strong>
              <span>±{charts.shiftRangeEV.toPrecision(2)} eV</span>
            </figcaption>
            <ShiftChart shifts={charts.shifts} range={charts.shiftRangeEV} />
            <ChartNote>
              Every photon’s energy minus its unshifted Bohr line. A magnetic field alone splits
              each line into three (the normal Zeeman effect, 0 and ±μ_B·B); an electric field
              spreads it symmetrically (the linear Stark effect). Restarts when the fields change.
            </ChartNote>
          </figure>
        )}

        <figure className="chart">
          <figcaption>
            <strong>{lightFelt ? "Light taken by the walls" : "Emitted spectrum"}</strong>
            {radiationOn && (
              <span>
                {spectrumTotal.toFixed(1)} eV so far
                {!lightFelt &&
                  charts.spectrumPending >= 0.05 &&
                  ` (+${charts.spectrumPending.toFixed(1)} eV being analysed)`}
              </span>
            )}
          </figcaption>
          {radiationOn ? (
            <>
              <SpectrumChart
                spectrum={charts.spectrum}
                yLabel={lightFelt ? "energy into the walls" : "energy emitted"}
              />
              <ChartNote>
                {mode === "atomic"
                  ? "Bohr atoms emit only at the differences between levels: sharp lines."
                  : lightFelt
                    ? "The light that reaches the walls, split by frequency from the field measured at about 160 points just inside them (every half window of about 10 frames), less the light leaving them: the charges’ light, a source’s, and below the axis what hot walls give off. Near fields that don’t travel add nothing. Its total follows the walls’ absorption on average; the field the walls warm inside themselves isn’t counted."
                    : "Classical charges radiate the spectrum of their own motion (the Fourier transform of their acceleration): a continuum, peaked for an orbit and broad for a collision."}
              </ChartNote>
            </>
          ) : (
            <p className="hint">
              Radiation is off. Turn it on in the panel on the frame to see the spectrum.
            </p>
          )}
        </figure>
      </section>
    </aside>
  );
}
