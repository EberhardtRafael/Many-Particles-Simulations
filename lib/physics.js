// Units and constants shared by both models.
//
// Simulation units: length = pixel, time = frame, mass = proton mass,
// charge = elementary charge, energy = Rydberg (13.6 eV).
// The Bohr radius is a0 = 0.5 px and the Coulomb constant is fixed by
// Ry = ke·e² / (2·a0), so a classical circular orbit of radius n²·a0 has
// exactly the Bohr energy −Ry/n². That makes the classical Coulomb energy of
// free charges and the quantized energy of atoms one consistent ledger.

export const WORLD_WIDTH = 800;
export const WORLD_HEIGHT = 600;

export const A0 = 0.5; // Bohr radius, px
export const RY = 1; // Rydberg, simulation energy unit
export const KE = 2 * RY * A0; // Coulomb constant (= 1)
export const EV_PER_RY = 13.605693;
export const REAL_MASS_RATIO = 1836.15267; // m_p / m_e

// Electric-to-gravitational force ratio between two protons, from CODATA:
// ke·e² / (G·mp²) ≈ 1.24 × 10^36.
const KE_SI = 8.9875517923e9;
const G_SI = 6.6743e-11;
const E_SI = 1.602176634e-19;
const MP_SI = 1.67262192595e-27;
export const ELECTRIC_TO_GRAVITY = (KE_SI * E_SI ** 2) / (G_SI * MP_SI ** 2);

const FINE_STRUCTURE_INVERSE = 137.035999;
const AU_TIME_S = 2.4188843e-17; // atomic unit of time, s

// Atomic velocity unit (speed of the Bohr n = 1 orbit) and time unit for an
// electron of mass me, in px/frame and frames.
export const atomicVelocity = (me) => Math.sqrt(KE / (me * A0));
export const atomicTime = (me) => A0 / atomicVelocity(me);
// Reduced Planck constant: from a0 = ħ² / (ke·me).
export const hbar = (me) => Math.sqrt(A0 * KE * me);
// Speed of light: c = 137·(atomic velocity).
export const lightSpeed = (me) => FINE_STRUCTURE_INVERSE * atomicVelocity(me);

// Bohr model: L = nħ gives r_n = n²·a0 and E_n = −Ry/n². Degeneracy 2n²
// (orbital n² times electron spin 2).
export const levelEnergy = (n) => -RY / (n * n);
export const levelRadius = (n) => A0 * n * n;
export const levelDegeneracy = (n) => 2 * n * n;

// Spontaneous emission rates of hydrogen n -> m (s⁻¹), averaged over the
// sublevels of each n (NIST Atomic Spectra Database). Bohr's model itself
// gives no rates; these come from full quantum mechanics.
const EINSTEIN_A = {
  2: { 1: 4.699e8 },
  3: { 1: 5.575e7, 2: 4.41e7 },
  4: { 1: 1.278e7, 2: 8.419e6, 3: 8.986e6 },
  5: { 1: 4.125e6, 2: 2.53e6, 3: 2.201e6, 4: 2.699e6 },
  6: { 1: 1.644e6, 2: 9.732e5, 3: 7.783e5, 4: 7.711e5, 5: 1.01e6 },
};
export const MAX_LEVEL = 6;

// Rates in 1/frame for an electron mass me, times a radiation speed-up.
export function emissionRates(me, speedUp) {
  const perFrame = (AU_TIME_S / atomicTime(me)) * speedUp;
  const rates = [];
  for (let n = 0; n <= MAX_LEVEL; n++) {
    rates.push(new Float64Array(MAX_LEVEL + 1));
    for (let m = 1; m < n; m++) rates[n][m] = EINSTEIN_A[n][m] * perFrame;
  }
  return rates;
}

// Radiation options. Radiation scales as 1/c³, so lowering c makes it
// visible within seconds instead of minutes of simulated time.
export const RADIATION_LEVELS = {
  off: { label: "Off", speedUp: 0 },
  real: { label: "Real c", speedUp: 1 },
  c10: { label: "c ÷ 10", speedUp: 1e3 },
  c30: { label: "c ÷ 30", speedUp: 2.7e4 },
  c100: { label: "c ÷ 100", speedUp: 1e6 },
};

// η² for the force timestep criterion h = η·sqrt(ε/|a|).
export const ACCURACY_LEVELS = {
  fast: { label: "Fast", eta2: 0.1 },
  balanced: { label: "Balanced", eta2: 0.03 },
  precise: { label: "Precise", eta2: 0.01 },
};

// Particle kinds (shared by both models).
// GAS and BLACK_HOLE are used by the Galaxy tab.
export const KIND = {
  POSITIVE: 0,
  NEGATIVE: 1,
  NEUTRAL: 2,
  ATOM: 3,
  HIDDEN: 4,
  GAS: 5,
  BLACK_HOLE: 6,
};

export const CLASSICAL_TYPES = {
  positive: { kind: KIND.POSITIVE, charge: 1, color: "#ffd60a", label: "Positive (+)" },
  negative: { kind: KIND.NEGATIVE, charge: -1, color: "#ff453a", label: "Negative (−)" },
  neutral: { kind: KIND.NEUTRAL, charge: 0, color: "#ffffff", label: "Neutral (0)" },
};

export const ELECTRON_COLOR = "#ff453a";
export const PROTON_COLOR = "#ffd60a";
// Atoms coloured by level n = 1..6.
export const LEVEL_COLORS = ["", "#0a84ff", "#30d158", "#64d2ff", "#bf5af2", "#ff9f0a", "#ffffff"];

export const hexToRgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);

// Emitted spectrum histogram (photon energy, eV).
export const SPECTRUM_BINS = 120;
export const SPECTRUM_MAX_EV = 30;

export const toEV = (ry) => ry * EV_PER_RY;
export const fromEV = (ev) => ev / EV_PER_RY;
export const KELVIN_PER_EV = 11604.518;

// ---- Gravity tab (stars). Units: 1 px = 0.01 pc, masses in solar masses.
// The frame duration is chosen per run so the initial crossing time is
// about CROSSING_FRAMES frames; G in px³/(M☉·frame²) follows from it.
export const PC_PER_PX = 0.01;
const G_PC_MSUN_MYR = 4.49850215e-3; // pc³ / (M☉ · Myr²)
export const G_PX_MSUN_MYR = G_PC_MSUN_MYR / PC_PER_PX ** 3;
export const CROSSING_FRAMES = 150;
// A 1 M☉ star of radius 1 px (0.01 pc) is this many times the Sun's size.
export const SOLAR_RADIUS_PC = 2.2546e-8;
export const STAR_EXAGGERATION = PC_PER_PX / SOLAR_RADIUS_PC;
// Main-sequence mass–radius relation: R ∝ M^0.8 below 1 M☉, flatter
// (R ∝ M^0.57) above it, as for real massive stars.
export const starRadius = (mass, scale) => scale * (mass < 1 ? mass ** 0.8 : mass ** 0.57);

export const STRUCTURES = {
  collapse: { label: "Cold collapse", virial: 0.05 },
  // Most of the binding energy is inside the clumps, so Q ≈ 0.6 leaves each
  // clump close to internal equilibrium while the clumps fall together.
  clumps: { label: "Merging clumps", virial: 0.6 },
  plummer: { label: "Equilibrium cluster", virial: 1 },
};

export const MASS_FUNCTIONS = {
  equal: { label: "All 1 M☉" },
  salpeter: { label: "Salpeter 0.2–40 M☉" },
};

// ---- Galaxy tab. Units: 1 px = 0.1 kpc, mass unit = 10⁹ M☉, 1 frame = 1 Myr.
// Particles here are not single stars but whole populations of them.
export const KPC_PER_PX = 0.1;
export const GALAXY_MASS_UNIT = 1e9; // M☉
export const GALAXY_FRAME_MYR = 1;
// G = 4.4985e-12 kpc³ M☉⁻¹ Myr⁻² in px³ / (10⁹ M☉ · frame²).
export const G_GALAXY = 4.4985;
// 1 px/frame = 0.1 kpc/Myr = 97.78 km/s.
export const KMS_PER_PX_FRAME = 97.78;

// Dark matter halo with the NFW profile (the shape dark matter halos take
// in cosmological simulations): ρ ∝ 1 / [(r/rs)(1 + r/rs)²], of total mass
// `mass` within c·rs. Fixed in place: it pulls but is never drawn.
const nfwNorm = (halo) => halo.mass / (Math.log(1 + halo.c) - halo.c / (1 + halo.c));
export function nfwEnclosedMass(r, halo) {
  const x = r / halo.rs;
  return nfwNorm(halo) * (Math.log(1 + x) - x / (1 + x));
}
export function nfwPotential(r, halo, G) {
  const x = r / halo.rs;
  if (x < 1e-6) return (-G * nfwNorm(halo)) / halo.rs;
  return (-G * nfwNorm(halo) * Math.log(1 + x)) / r;
}
