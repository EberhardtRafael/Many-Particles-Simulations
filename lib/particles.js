export const WORLD_WIDTH = 800;
export const WORLD_HEIGHT = 600;

export const CHARGE_TYPES = {
  positive: { charge: 1, color: "#ffd60a", rgb: [1, 0.84, 0.04], label: "Positive (+)" },
  negative: { charge: -1, color: "#ff453a", rgb: [1, 0.27, 0.23], label: "Negative (−)" },
  neutral: { charge: 0, color: "#ffffff", rgb: [1, 1, 1], label: "Neutral (0)" },
};

// Electric-to-gravitational force ratio between two protons, from CODATA
// constants: ke·e² / (G·mp²) ≈ 1.24 × 10^36. Masses in the simulation are in
// proton masses and charges in elementary charges, so using this ratio between
// the two simulation constants gives physically accurate relative strengths.
const KE = 8.9875517923e9; // N·m²/C²
const G = 6.6743e-11; // N·m²/kg²
const ELEMENTARY_CHARGE = 1.602176634e-19; // C
const PROTON_MASS = 1.67262192595e-27; // kg
export const ELECTRIC_TO_GRAVITY =
  (KE * ELEMENTARY_CHARGE ** 2) / (G * PROTON_MASS ** 2);

// Simulation units (pixels, frames) at strength 1, chosen so the dominant
// force produces visible motion within a few seconds.
const GRAVITY_UNIT = 0.01;
const ELECTRIC_UNIT = 50;

export const forceConstants = ({ useCharge, forceStrength }) => {
  if (!useCharge) return { gravity: forceStrength * GRAVITY_UNIT, electric: 0 };
  const electric = forceStrength * ELECTRIC_UNIT;
  return { gravity: electric / ELECTRIC_TO_GRAVITY, electric };
};

// η² for the force timestep criterion (see engine.js).
export const ACCURACY_LEVELS = {
  fast: { label: "Fast", eta2: 0.1 },
  balanced: { label: "Balanced", eta2: 0.03 },
  precise: { label: "Precise", eta2: 0.01 },
};

export const activeTypes = (settings) =>
  settings.useCharge
    ? Object.keys(settings.chargeTypes).filter((t) => settings.chargeTypes[t])
    : ["neutral"];

// Random, non-overlapping placement (best effort when the box is too full),
// using a grid so it stays fast for thousands of particles.
export function createParticles(settings, width = WORLD_WIDTH, height = WORLD_HEIGHT) {
  const { numberOfParticles: n, particleRadius: r, initialSpeed } = settings;
  const types = activeTypes(settings);
  const cell = 2 * r;
  const cols = Math.ceil(width / cell);
  const grid = new Map();
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  const vx = new Float64Array(n);
  const vy = new Float64Array(n);
  const mass = new Float64Array(n);
  const charge = new Float64Array(n);
  const colors = new Float32Array(n * 3);
  const counts = {};

  const overlaps = (px, py) => {
    const cx = Math.floor(px / cell);
    const cy = Math.floor(py / cell);
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        const list = grid.get((cy + oy) * cols + cx + ox);
        if (!list) continue;
        for (const j of list) {
          if ((x[j] - px) ** 2 + (y[j] - py) ** 2 < cell * cell) return true;
        }
      }
    }
    return false;
  };

  for (let i = 0; i < n; i++) {
    let px, py;
    for (let attempt = 0; attempt < 30; attempt++) {
      px = r + Math.random() * (width - 2 * r);
      py = r + Math.random() * (height - 2 * r);
      if (!overlaps(px, py)) break;
    }
    x[i] = px;
    y[i] = py;
    const key = Math.floor(py / cell) * cols + Math.floor(px / cell);
    if (!grid.has(key)) grid.set(key, []);
    grid.get(key).push(i);

    const typeKey = types[Math.floor(Math.random() * types.length)];
    const type = CHARGE_TYPES[typeKey];
    const angle = Math.random() * 2 * Math.PI;
    const speed = Math.random() * initialSpeed;
    vx[i] = speed * Math.cos(angle);
    vy[i] = speed * Math.sin(angle);
    mass[i] = settings.masses[typeKey];
    charge[i] = type.charge;
    colors.set(type.rgb, 3 * i);
    counts[typeKey] = (counts[typeKey] || 0) + 1;
  }

  return { n, x, y, vx, vy, mass, charge, colors, counts };
}
