"use client";

// Side panel of live ensemble charts. Data comes from the worker
// (lib/diagnostics.js) a few times per second.

import { useEffect, useRef, useState } from "react";
import { SPECIES } from "../lib/diagnostics";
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

const PAD = { left: 34, right: 8, top: 8, bottom: 26 };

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
        (_, b) => count * (Math.exp(-(b * binWidth) / kT) - Math.exp(-((b + 1) * binWidth) / kT))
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
    [data, color]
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
    [data, color]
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
        n === 0 || kT <= 0 ? 0 : levelDegeneracy(n) * Math.exp(RYDBERG_EV / (n * n) / kT - RYDBERG_EV / kT)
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
    [levels, ions, kT]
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
    [pairs]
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
    [spectrum]
  );
  return <canvas ref={ref} className="chart-canvas" />;
}

export default function Charts({ mode, charts, radiationOn, running }) {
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
            distribution, phase space, {mode === "atomic" ? "level populations" : "bound pairs"}{" "}
            and the emitted spectrum.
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
            Bars: measured. Dashed: Maxwell–Boltzmann at the measured temperature (in 2D,
            a straight line on this log scale).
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
                ionized {Math.round((100 * charts.ions) / Math.max(1, charts.ions + charts.levels.reduce((s, v) => s + v, 0)))}%
              </span>
            </figcaption>
            <LevelsChart levels={charts.levels} ions={charts.ions} kT={charts.kT} />
            <p className="chart-note">
              Bars: share of atoms in each level. White ticks: Boltzmann, 2n²·e^(−Eₙ/kT), at
              the measured temperature.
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
              particle size ε ({(-charts.pairs.minEV).toFixed(1)} eV now). Dashed: the only
              values Bohr allows.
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
