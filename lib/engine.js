// Particle engine shared by every tab except Tidal tails, in 2D (a flat
// world, z = 0) or 3D.
//
// Integration: velocity Verlet (kick-drift-kick), symplectic and
// time-reversible, with multiple time stepping (impulse r-RESPA): long-range
// forces are applied as kicks, recomputed as often as the standard N-body
// criterion h = η·sqrt(ε/|a|) asks for, and never slower than the fastest
// pair oscillation allows (h ≤ η/ω, ω² = |C|/(m·(r² + ε²)^(3/2)) for the
// tightest pair: the acceleration rule alone lets steps grow at the bottom
// of a softened core, where leapfrog then goes unstable), and short enough
// that no particle moves more than a fraction of a softening length per step
// (η/2 for charges, which dive through each other's cores at high speed);
// contacts are handled inside the drift. For charges the step length is
// also made time-symmetric (the mean of the rules at its start and its
// predicted end), which keeps leapfrog from drifting in energy when step
// sizes change a lot along an orbit (see stepSize).
// When the criterion would need more than MAX_FORCE_STEPS per frame, or the
// frame's time budget runs out, the frame advances less simulated time
// instead of losing accuracy ("slow motion"), which is reported to the UI.
//
// Forces: Newtonian gravity plus Coulomb, inverse-square with Plummer
// softening ε. Per pair C = ke·qi·qj − G·mi·mj:
//   F_i = C (r_i − r_j) / (r² + ε²)^(3/2),   U = C / sqrt(r² + ε²)
// The O(N²) sum runs on the GPU when available (gpuForces.js).
//
// Contacts: exact elastic hard-disk collisions with continuous collision
// detection (each pair's time of contact inside the substep is solved
// exactly, so nothing tunnels), found with a uniform grid; large particles
// search a wider ring of cells.
//
// Walls (the charge tabs): soft. Each wall pushes with the potential
// U(d) = A·exp(−d/λ), d the particle's distance to it (A = 1000 Ry,
// λ = 0.5 px, about a Bohr radius), so a bounce is a real force acting over a short time and
// distance: a charge hitting a wall accelerates hard and radiates, and one
// pressed on a wall by a field settles there once its bounces have
// radiated away. The potential is smooth everywhere, so the step rule sees
// the wall's stiffness grow before a particle gets deep. An instant
// reflection stays as a backstop for anything that reaches d = 0. Bohr
// atoms: the wall energy is part of each event's energy budget (an atom
// growing at a collision, splitting or forming next to a wall pays for the
// wall energy it gains), so no event can push an atom into a wall; an atom
// that shrinks as it emits leaves the little wall energy it loses to the
// walls (booked as outside work), as does the backstop.
//
// Semi-classical model (`atomic`): atoms are single particles carrying a
// Bohr level n (L = nħ, E_n = −Ry/n², r_n = n²·a0).
// - At each contact with an atom, the atom's level and the pair's relative
//   kinetic energy are redrawn from the pair's microcanonical distribution:
//   P(m) ∝ g_m · σ_m · sqrt(K_m), with degeneracy g_m = 2m², contact size σ_m
//   and K_m the relative kinetic energy left after the jump. That
//   satisfies detailed balance, so level populations relax to Boltzmann.
//   Energy and momentum are conserved exactly.
// - Ionization: same rule, with the continuum as one extra final state.
// - Recombination: a free electron–proton pair whose energy has fallen
//   below the highest level becomes an atom in the highest level it can
//   reach; the leftover energy goes to the nearest third particle
//   (three-body recombination).
// - Radiation: excited atoms decay with hydrogen's spontaneous emission
//   rates; the photon energy is removed and recorded in the spectrum.
// Stars (`stars`): no walls, and touching stars merge into one (mass and
// momentum conserved). The relative kinetic energy becomes heat inside the
// merged star and the pair's mutual binding becomes its internal binding;
// both are booked exactly in the internal energy.
// Classical model: each accelerated charge radiates Larmor's power
// P = (2/3)·ke·q²·a²/c³ (booked as radiated, recorded at its frequency ħω)
// and feels the radiation reaction in the Landau–Lifshitz form, F = m·τ·da/dt
// with τ = (2/3)·ke·q²/(m·c³), the low-speed limit of the Abraham–Lorentz
// force without its runaway solutions. On average the reaction takes from
// the motion exactly what Larmor radiates; the difference at any moment is
// the Schott energy, −m·τ·(a·v), kept in the near field and counted in the
// total so the check stays exact. It conserves momentum (no drag on a
// charge moving at constant velocity) and can't stop a charge dead.
// The light itself can be drawn: a recorder (see waves.js) gets each
// charge's position and mean acceleration at regular intervals of simulated
// time, the history the retarded fields are made of.
// Radiation can be switched or tuned during a run (setRadiation): only the
// jump of the Schott energy is booked (as outside work).
//
// External fields (atom tabs): uniform E and B. Each charge feels the
// Lorentz force q·(E + v × B). The electric part is an ordinary force with
// potential energy −q·E·r. The magnetic part does no work: it only turns the
// velocity about B at the cyclotron frequency ω = |q|·B/m. It is solved
// exactly (a rotation) in two half steps around the drift, so the scheme
// stays time-reversible and volume-preserving, like the Boris method used in
// plasma codes (Qin et al. 2013), and kinetic energy is untouched by B.
// Steps are kept below 0.3/ω so gyration is followed accurately.
// The charges' own magnetism (optional): every moving charge makes the
// magnetic field of a slow point charge (Biot–Savart),
//   B(r) = (ke/c²)·q·v × (r − r_q)/|r − r_q|³,
// and the others feel q·v × B in it, through the same exact rotation as
// the external B. This is the magnetostatic part of the Darwin model (the
// order-(v/c)² approximation to electrodynamics that plasma codes use
// for slow fields); induction (electric fields from changing currents)
// and radiation between charges are left out. The forces do no work, so
// energy is untouched; mechanical momentum alone is not conserved, because
// the field carries momentum too.
// Bohr atoms in fields:
// - Field ionization: in the atom's rest frame it feels F = E + v × B (the
//   "motional" field). The Coulomb well tilted by F has a saddle at energy
//   −2√F (atomic units), so level n spills over once F ≥ 1/(16·n⁴). The
//   electron then appears at the saddle, 1/√F down-field. Its energy comes
//   from the field, and for the motional part from the atom's own motion:
//   the pair's pseudomomentum Σ(m·v + q·B × r) is conserved, which slows
//   the centre of mass by exactly the work the motional field does.
// - Recombination only forms levels that survive the field.
// - Stark and Zeeman shifts: to first order, hydrogen's level n in fields E
//   and B splits like two independent spins j = (n − 1)/2 precessing at
//   ω₁,₂ = |ω_L ± ω_S|, with ω_L = B/2 and ω_S = (3n/2)·E (Pauli 1926; see
//   Demkov et al. and Valent 2003), so the n² states have energies
//   E_n + ω₁·m₁ + ω₂·m₂ (m₁, m₂ = −j … j). With B alone that is the normal
//   Zeeman effect, m·μ_B·B; with E alone the linear Stark effect,
//   (3/2)·n·k·E. Each atom carries its (m₁, m₂); collisions, recombination
//   and emission draw them with the rest of the state, and the shifts are
//   part of the internal energy, so the ledger stays exact. Emission keeps
//   Δ(m₁ + m₂) = 0, ±1 (the Zeeman selection rule).
// - Switching or tuning a field is an outside intervention: the change in
//   potential energy and in the level shifts is booked as outside work.
// Every change in internal energy, every potential energy change from
// charges appearing or vanishing, and every radiated photon is accounted,
// so (kinetic + potential + internal + radiated) is conserved up to
// integration error.

import { createSPH } from "./sph";
import { createAGN } from "./agn";
import { fft } from "./fft";
import { createPhotons, ABSORBED, STIMULATED } from "./photons";
import { createMaxwell, cloudForce, cloudPotential, selfEnergy, CLOUD_WIDTH } from "./maxwell";
import {
  A0,
  KIND,
  MAX_LEVEL,
  SHIFT_BINS,
  emissionRates,
  highestLevelIn,
  ionizationField,
  nfwEnclosedMass,
  nfwPotential,
  starRadius,
  hbar,
  levelDegeneracy,
  levelEnergy,
  levelRadius,
  lightSpeed,
  REAL_MASS_RATIO,
  SPECTRUM_BINS,
  SPECTRUM_MAX_EV,
  toEV,
  WALL_CONTACT_ENERGY,
  WALL_COUPLING,
  WALL_LENGTH,
  WALL_REACH,
  WALL_STRENGTH,
} from "./physics";

const MAX_FORCE_STEPS = 64;
// Samples per Fourier window of the classical spectrum (a power of two).
const SPECTRUM_WINDOW = 256;

const MAX_SUBSTEPS = 16;
// Below this many particles the CPU is faster than a GPU round-trip.
const GPU_MIN_PARTICLES = 384;
const FORCE_STEP_TRAVEL = 0.5; // in softening lengths
const MAX_GYRATION_ANGLE = 0.3; // radians turned in B per force step

export function createEngine({
  state, // { n, x, y, vx, vy, mass, charge, radius, kind, level } (copied)
  gravity,
  electric,
  softening,
  width,
  height,
  accuracy = 0.03, // η²
  createForceSolver,
  // Optional: makes the Maxwell grid on the GPU (maxwellGpu.js) from the
  // same options as createMaxwell, or returns null (then the CPU's is used).
  createLightGrid,
  radiation = 0, // speed-up factor (c_real / c)³, 0 = off
  atomic = null, // { nmax, me } for the semi-classical model
  stars = null, // { radiusScale, onMerge(i, j, mi, mj) } for the gravity tab
  walls = !stars, // charges stay in a box; stars and galaxies fly free
  // Fixed dark matter halo (galaxy tab): { mass, rs, c, cx, cy, cz, enabled }.
  halo = null,
  // How far (in softening lengths) a particle may move per force step. Tight
  // for close encounters (charges, star clusters); smooth galaxies can use
  // much more, leaving the acceleration criterion in charge.
  forceStepTravel = FORCE_STEP_TRAVEL,
  // Charges: the travel per step follows the accuracy instead, η/2 softening
  // lengths (η = √accuracy) with travelPerEta = 0.5: a fast electron diving through a
  // proton's softened core crossed it in two or three steps at 0.5 ε, and
  // each dive lost ~0.01 eV (the orbit decayed until the pair sat at the core
  // bottom, with no radiation at all).
  travelPerEta = 0,
  // Time-symmetric step sizes (charges, see stepSize): each step's length
  // follows the state at both its ends, not just at its start.
  symmetricSteps = false,
  // Gas (galaxy tab): SPH pressure, cooling, star formation and feedback for
  // particles of kind GAS; their thermal energies come in state.u.
  gas = false,
  onStarFormed = null,
  // Central supermassive black hole (galaxy tab): accretion and feedback.
  agn = false,
  // Fixed planet (rings tab): { mass, radius, cx, cy, cz }. It pulls like a
  // point mass and absorbs whatever touches its surface.
  planet = null,
  // Inelastic contacts (rings tab): touching particles bounce, keeping this
  // fraction of their approach speed (coefficient of restitution); the rest
  // becomes heat. Without it, contacts are elastic (charges) or mergers.
  restitution = null,
  // Depth of the box in 3D (walls on all six sides); 0 in a flat world.
  depth = 0,
  // External fields { E: [x, y, z], B: [x, y, z] } in simulation units, and
  // the size of one atomic unit of each ({ E, B }), for thresholds and shifts.
  fields = null,
  fieldUnits = null,
  // The charges' own magnetism: ke/c² in simulation units (0 = off).
  magnetism = 0,
  // The walls' temperature, kT (energy units): see thermalizeAtWalls.
  wallTemperature = 0,
  // How much of the light reaching the walls they absorb (1 black, 0 a
  // mirror): the felt light's resistive walls and the Bohr tab's photons.
  wallAbsorption = 1,
  beam = 0,
  random = Math.random,
}) {
  const { n } = state;
  const x = Float64Array.from(state.x);
  const y = Float64Array.from(state.y);
  const vx = Float64Array.from(state.vx);
  const vy = Float64Array.from(state.vy);
  // Third dimension: real only when the state has z (3D star clusters);
  // flat worlds keep z = 0 everywhere, so the same code serves both.
  const is3d = !!state.z;
  const z = is3d ? Float64Array.from(state.z) : new Float64Array(n);
  const vz = is3d ? Float64Array.from(state.vz) : new Float64Array(n);
  const mass = Float64Array.from(state.mass);
  const charge = Float64Array.from(state.charge);
  const radius = Float64Array.from(state.radius);
  const kind = Int8Array.from(state.kind);
  const level = Int8Array.from(state.level);
  // Sublevels of each atom: 2·m₁ and 2·m₂ (whole numbers, −(n−1) … n−1).
  const sub1 = new Int8Array(n);
  const sub2 = new Int8Array(n);
  const invMass = mass.map((m) => (m > 0 ? 1 / m : 0));
  const ax = new Float64Array(n);
  const ay = new Float64Array(n);
  const az = new Float64Array(n);
  // Birth times (Myr) of star particles (galaxy tab), for ages and colours.
  const birth = state.birth ? Float64Array.from(state.birth) : null;
  const hydro = gas
    ? createSPH({
        n,
        x,
        y,
        z,
        vx,
        vy,
        vz,
        ax,
        ay,
        az,
        mass,
        kind,
        u: state.u,
        G: gravity,
        birth,
      })
    : null;
  const eps2 = softening * softening;

  let potentialEnergy = 0;
  let internalEnergy = 0;
  let radiated = 0;
  let heat = 0; // collision heat (relative kinetic energy of merged pairs)
  let ejected = 0; // energy carried away by mass that left the system
  // Energy added or removed by outside interventions (switching the dark
  // matter halo, tuning the fields, nudging a moon), booked so the energy
  // check stays meaningful.
  let outsideWork = 0;
  let time = 0;
  const spectrum = new Float64Array(SPECTRUM_BINS + 1); // last bin = overflow
  const events = {
    excitation: 0,
    deexcitation: 0,
    ionization: 0,
    recombination: 0,
    emission: 0,
    absorption: 0,
    stimulated: 0,
    wallLight: 0,
    photoionization: 0,
    radiativeRecombination: 0,
    merger: 0,
    fieldIonization: 0,
  };

  // Hidden electron slots, reused on ionization.
  const freeSlots = [];
  for (let i = 0; i < n; i++) {
    if (kind[i] === KIND.HIDDEN) freeSlots.push(i);
  }

  const nmax = atomic?.nmax ?? 0;
  const me = atomic ? atomic.me : 1 / REAL_MASS_RATIO;
  let rates = null;
  let decayTotal = null;
  // Classical radiation uses the real electron's ħ and c (scaled by the
  // speed-up), so frequencies can be compared with Bohr's lines.
  let cLight = 0;
  const hbarClassical = hbar(1 / REAL_MASS_RATIO);
  // The Bohr tab's photons (see photons.js): they fly at c ÷ divisor
  // (divisor³ = the speed-up of the rates) and can be absorbed by atoms.
  // Absorption keeps the last rates while radiation is off, so photons
  // still in flight then behave as before.
  let photons = null;
  let absorbRates = null;
  let absorbWidth = null;
  // How close (px) a photon of the line l → u must pass an atom to be absorbed
  // at the line's peak: the largest reach of its cross-section.
  const absorbReach = [];
  function applyRadiation(speedUp) {
    rates = atomic && speedUp > 0 ? emissionRates(me, speedUp) : null;
    decayTotal = rates ? rates.map((row) => row.reduce((s, v) => s + v, 0)) : null;
    cLight = speedUp > 0 ? lightSpeed(1 / REAL_MASS_RATIO) / Math.cbrt(speedUp) : 0;
    if (atomic && rates) {
      if (!photons) {
        photons = createAtomPhotons();
        photons.setAbsorptivity(wallAbsorption);
        photons.onBeamEnd((k) => beamPhotonEnds(k));
      }
      photons.setLight(lightSpeed(me) / Math.cbrt(speedUp), hbar(me));
      absorbRates = rates;
      absorbWidth = decayTotal;
      for (let l = 1; l <= MAX_LEVEL; l++) {
        absorbReach[l] = new Float64Array(MAX_LEVEL + 1);
        for (let u = l + 1; u <= MAX_LEVEL; u++) {
          const peak = peakCrossSection(l, u);
          absorbReach[l][u] = is3d ? Math.sqrt(peak / Math.PI) : peak / (2 * photons.slab);
        }
      }
    } else photons?.setLight(0, photons.hbar);
  }
  applyRadiation(radiation);
  // Classical charges radiate (the atom tabs' atoms radiate their lines
  // instead, in spontaneousEmission).
  // With the Maxwell grid on (the light acts on the charges), the grid
  // carries the radiation and its reaction instead.
  let grid = null;
  const radiating = () => cLight > 0 && !atomic && !grid;
  const needJerk = () => symmetricSteps || radiating();

  // Light-wave history (classical model, while radiating): each charge's
  // acceleration summed over the time since the last sample, handed to the
  // recorder every `recorder.interval` frames of simulated time.
  let recorder = null;
  let nextSample = 0;
  let sampleTime = 0;
  const accelSumX = new Float64Array(n);
  const accelSumY = new Float64Array(n);
  const accelSumZ = new Float64Array(n);
  // And Σ|a|²·dt and Σ|da/dt|²·dt: their ratio is the square of the
  // charge's frequency over the sample (exact for an orbit, ω² = |a'|²/|a|²),
  // which sets the colour of its light.
  const accelSumA2 = new Float64Array(n);
  const accelSumJ2 = new Float64Array(n);

  // ---------------------------------------------------------------- fields

  const fieldE = new Float64Array(3);
  const fieldB = new Float64Array(3);
  const eUnit = fieldUnits?.E || 1;
  const bUnit = fieldUnits?.B || 1;
  // The field's potential, −q·E·r, is measured from the middle of the box.
  const originX = width / 2;
  const originY = height / 2;
  const originZ = is3d ? depth / 2 : 0;
  let hasE = false;
  let hasB = false;
  let fieldB2 = 0; // |B|
  let maxGyration = 0; // fastest cyclotron frequency |q|·B/m (1/frame)
  // Stark–Zeeman frequencies of each level, in Ry: ω₁ = |ω_L + ω_S|,
  // ω₂ = |ω_L − ω_S| (see the header), and whether any shift is non-zero.
  const omega1 = new Float64Array(MAX_LEVEL + 2);
  const omega2 = new Float64Array(MAX_LEVEL + 2);
  let hasShifts = false;
  // Histogram of the line shifts (photon energy minus the unshifted line),
  // over ±shiftRange (Ry), reset when the fields change.
  const lineShifts = new Float64Array(SHIFT_BINS);
  let shiftRange = 0;

  // The charges' own magnetic field at each charge (Biot–Savart), the
  // largest cyclotron frequency in the total field, and the size of the
  // magnetic forces relative to the electric ones between charges (rms).
  let kappa = magnetism; // ke/c²
  const selfBx = new Float64Array(n);
  const selfBy = new Float64Array(n);
  const selfBz = new Float64Array(n);
  let selfGyration = 0;
  let magneticShare = 0;
  let fastestOverC = 0; // fastest charge's speed over c (validity check)

  function updateFieldTables() {
    if (!is3d) {
      // A flat world keeps every force in its plane: E in the plane, B
      // across it.
      fieldE[2] = 0;
      fieldB[0] = 0;
      fieldB[1] = 0;
    }
    hasE = fieldE[0] !== 0 || fieldE[1] !== 0 || fieldE[2] !== 0;
    hasB = fieldB[0] !== 0 || fieldB[1] !== 0 || fieldB[2] !== 0;
    fieldB2 = Math.hypot(fieldB[0], fieldB[1], fieldB[2]);
    maxGyration = 0;
    for (let i = 0; i < n; i++) {
      // Atoms can turn into protons and hidden slots into electrons.
      const q = atomic ? 1 : Math.abs(charge[i]);
      if (mass[i] > 0) maxGyration = Math.max(maxGyration, (q * fieldB2) / mass[i]);
    }
    hasShifts = !!atomic && (hasE || hasB);
    shiftRange = 0;
    // Only levels that survive the electric field can emit.
    const top = Math.min(nmax, highestLevelIn(Math.hypot(fieldE[0], fieldE[1], fieldE[2]) / eUnit));
    for (let m = 1; m <= MAX_LEVEL + 1; m++) {
      // In atomic units: ω_L = B/2, ω_S = (3m/2)·E; one hartree = 2 Ry.
      let w1 = 0;
      let w2 = 0;
      for (let c = 0; c < 3; c++) {
        const L = fieldB[c] / bUnit / 2;
        const S = (1.5 * m * fieldE[c]) / eUnit;
        w1 += (L + S) ** 2;
        w2 += (L - S) ** 2;
      }
      omega1[m] = 2 * Math.sqrt(w1);
      omega2[m] = 2 * Math.sqrt(w2);
    }
    // The largest line shift a photon can carry (decays keep Δ(m₁ + m₂) =
    // 0, ±1), for the line-shift chart's range.
    for (let u = 2; u <= top; u++) {
      for (let l = 1; l < u; l++) {
        for (let a1 = 1 - u; a1 < u; a1 += 2) {
          for (let a2 = 1 - u; a2 < u; a2 += 2) {
            for (let b1 = 1 - l; b1 < l; b1 += 2) {
              for (let b2 = 1 - l; b2 < l; b2 += 2) {
                if (Math.abs(a1 + a2 - b1 - b2) > 2) continue;
                const d = Math.abs(shiftOf(u, a1, a2) - shiftOf(l, b1, b2));
                if (d > shiftRange) shiftRange = d;
              }
            }
          }
        }
      }
    }
    shiftRange *= 1.15;
  }

  // Energy of level m in sublevel (s1, s2) = (2·m₁, 2·m₂), Stark–Zeeman
  // shift included.
  const shiftOf = (m, s1, s2) => 0.5 * (omega1[m] * s1 + omega2[m] * s2);
  const stateEnergy = (m, s1, s2) => levelEnergy(m) + shiftOf(m, s1, s2);
  const atomEnergy = (a) => stateEnergy(level[a], sub1[a], sub2[a]);
  // A random sublevel of level m: 2·m₁ ∈ {−(m−1), −(m−3), …, m−1}.
  const randomSub = (m) => 2 * Math.floor(random() * m) - (m - 1);

  // Potential energy of every charge in the external electric field.
  function fieldPotentialEnergy() {
    if (!hasE) return 0;
    let pe = 0;
    for (let i = 0; i < n; i++) {
      if (charge[i] === 0 || kind[i] === KIND.HIDDEN) continue;
      pe -=
        charge[i] *
        (fieldE[0] * (x[i] - originX) +
          fieldE[1] * (y[i] - originY) +
          fieldE[2] * (z[i] - originZ));
    }
    return pe;
  }

  function addFieldForces() {
    for (let i = 0; i < n; i++) {
      if (charge[i] === 0 || kind[i] === KIND.HIDDEN) continue;
      const k = charge[i] * invMass[i];
      ax[i] += k * fieldE[0];
      ay[i] += k * fieldE[1];
      az[i] += k * fieldE[2];
    }
    potentialEnergy += fieldPotentialEnergy();
  }

  // Change the walls' temperature (kT) during a run. Nothing jumps: the
  // walls just hand out or take up heat at the new temperature from now on.
  let wallKT = wallTemperature;
  function setWallTemperature(kT) {
    wallKT = Math.max(0, kT);
    grid?.setTemperature(wallKT);
  }

  // Change the integration accuracy (η²) during a run: only the size of the
  // next steps changes.
  function setAccuracy(eta2) {
    accuracy = eta2;
  }

  // Switch or tune radiation during a run (speed-up factor, 0 = off).
  function setRadiation(speedUp) {
    spectrograph.flush();
    bookSchott(() => applyRadiation(speedUp));
    resetRecording();
    // The grid takes the new c at the end of its current step (the currents
    // of a step are laid down for that step's length).
    if (grid) pendingLightSpeed = cLight;
  }

  // A live change that alters the charges' accelerations or c makes the
  // Schott energy jump; that comes from outside and is booked as such.
  function bookSchott(change) {
    const before = schottEnergy();
    change();
    if (radiating()) computeForces();
    outsideWork -= schottEnergy() - before;
  }

  // Attach (or detach, with null) the light-wave recorder: { interval,
  // record(x, y, z, charge, sumX, sumY, sumZ, dt, count) }. record() gets the
  // accelerations summed over dt (divide by dt for the mean) and writes
  // `count` samples.
  function setRecorder(next) {
    recorder = next;
    resetRecording();
  }
  function resetRecording() {
    accelSumX.fill(0);
    accelSumY.fill(0);
    accelSumZ.fill(0);
    accelSumA2.fill(0);
    accelSumJ2.fill(0);
    sampleTime = 0;
    nextSample = time;
  }

  // Change the fields during a run (between advance() calls). The potential
  // energy of the charges and the shifts of the atoms' levels change at
  // once; that energy comes from outside and is booked as such.
  function setFields(next) {
    bookSchott(() => changeFields(next));
  }
  function changeFields(next) {
    const before = fieldPotentialEnergy();
    let shiftsBefore = 0;
    for (let a = 0; a < n; a++) if (kind[a] === KIND.ATOM) shiftsBefore += atomEnergy(a);
    fieldE.set(next?.E || [0, 0, 0]);
    fieldB.set(next?.B || [0, 0, 0]);
    updateFieldTables();
    let shiftsAfter = 0;
    for (let a = 0; a < n; a++) if (kind[a] === KIND.ATOM) shiftsAfter += atomEnergy(a);
    internalEnergy += shiftsAfter - shiftsBefore;
    outsideWork -= fieldPotentialEnergy() - before + shiftsAfter - shiftsBefore;
    lineShifts.fill(0);
    computeForces();
  }

  // The magnetic part of the Lorentz force over dt, exactly: dv/dt =
  // (q/m)·v × B turns v about B by the angle −(q/m)·|B|·dt (Rodrigues'
  // rotation formula). The speed doesn't change.
  // B here is the external field plus the other charges' (when on).
  function gyrate(dt) {
    if (!hasB && !kappa) return;
    for (let i = 0; i < n; i++) {
      if (charge[i] === 0 || kind[i] === KIND.HIDDEN) continue;
      const bx = fieldB[0] + selfBx[i];
      const by = fieldB[1] + selfBy[i];
      const bz = fieldB[2] + selfBz[i];
      const b = Math.sqrt(bx * bx + by * by + bz * bz);
      if (b === 0) continue;
      const kx = bx / b;
      const ky = by / b;
      const kz = bz / b;
      const angle = -charge[i] * invMass[i] * b * dt;
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      const ux = vx[i];
      const uy = vy[i];
      const uz = vz[i];
      const along = (kx * ux + ky * uy + kz * uz) * (1 - c);
      vx[i] = ux * c + (ky * uz - kz * uy) * s + kx * along;
      vy[i] = uy * c + (kz * ux - kx * uz) * s + ky * along;
      vz[i] = uz * c + (kx * uy - ky * ux) * s + kz * along;
    }
  }

  // Random unit vector (in the plane for a flat world), written to `dir`.
  const dir = new Float64Array(3);
  function randomDirection() {
    if (is3d) {
      const cz = 2 * random() - 1;
      const t = 2 * Math.PI * random();
      const r = Math.sqrt(1 - cz * cz);
      dir[0] = r * Math.cos(t);
      dir[1] = r * Math.sin(t);
      dir[2] = cz;
    } else {
      const t = 2 * Math.PI * random();
      dir[0] = Math.cos(t);
      dir[1] = Math.sin(t);
      dir[2] = 0;
    }
    return dir;
  }

  fieldE.set(fields?.E || [0, 0, 0]);
  fieldB.set(fields?.B || [0, 0, 0]);
  updateFieldTables();
  for (let i = 0; i < n; i++) {
    if (kind[i] !== KIND.ATOM) continue;
    sub1[i] = randomSub(level[i]);
    sub2[i] = randomSub(level[i]);
    internalEnergy += atomEnergy(i);
  }

  const hasForces = gravity !== 0 || electric !== 0 || !!halo || !!planet;
  const solver =
    hasForces && createForceSolver && n >= GPU_MIN_PARTICLES
      ? createForceSolver({ n, gravity, electric, softening2: eps2 })
      : null;
  const forceList = new Int32Array(n);
  // Per particle: the largest |C|/(m·(r² + ε²)^(3/2)) among its partners,
  // the square of the fastest oscillation its tightest pair can have (see
  // stepSize).
  const stiffness = new Float64Array(n);
  // Per particle, with symmetric steps or while radiating: the rate of
  // change of its pair forces, dF/dt (for predicting the state at a step's
  // end, and for the radiation reaction), and how fast its tightest pair's
  // stiffness changes, d ln(stiffness)/dt.
  const jerkX = new Float64Array(n);
  const jerkY = new Float64Array(n);
  const jerkZ = new Float64Array(n);
  const stiffnessRate = new Float64Array(n);
  // The radiation reaction's acceleration, τ·da/dt (kick() adds it), and
  // each charge's a² at the start of the current step (for Larmor's power).
  const reactX = new Float64Array(n);
  const reactY = new Float64Array(n);
  const reactZ = new Float64Array(n);
  const startA2 = new Float64Array(n);

  // ------------------------------------------- Maxwell grid (the felt light)
  // When the light acts on the charges (Classical particles), a Maxwell grid
  // (maxwell.js) carries every charge's field beyond a few cells, with its
  // retardation, its magnetism and its light; the pair sum then gives each
  // charged pair Coulomb's law minus the grid's cloud law, so near pairs
  // still feel exact softened Coulomb. The grid's force changes on the time
  // light takes to cross a cell, so it is a slow force in the multiple time
  // stepping: half a grid step's kick before and after each grid step, with
  // the charges' own (shorter) steps in between (impulse r-RESPA). Their
  // motion during those steps is laid on the grid as current. Kicked that
  // way, the work the grid does on the charges matches the work their
  // currents do on the grid to second order, so the field's energy is part
  // of the total and the check stays meaningful. The radiation reaction
  // comes from the grid too (a charge's own wave acting back on it), so
  // Landau–Lifshitz and the Larmor booking are off; light that the walls
  // absorb is booked as radiated, net of what their heat emits back.
  // The charges' own magnetism (Biot–Savart) is off as well: the grid makes
  // the magnetic fields, down to a few cells.
  let splitWidth = 0; // s of the cloud law the pair sum subtracts (0: off)
  let gridClock = 0; // time since the grid's last step
  let gridKickPending = false; // the next step's first half kick is due
  let pendingLightSpeed = 0;
  let gridSelf = 0; // the field energy of the clouds themselves (constant)
  let gridWallHeat = 0; // grid.wallHeat at the last booking
  let gridSourceWork = 0; // grid.sourceWork at the last booking
  let lightSource = null; // the grid's light source (see setLightSource)
  let savedKappa = 0; // the charges' own magnetism, while the grid is on
  const gridQ = Math.sqrt(electric); // charge in the grid's units (ke = 1)
  const gridAX = new Float64Array(n);
  const gridAY = new Float64Array(n);
  const gridAZ = new Float64Array(n);
  const gridBX = new Float64Array(n);
  const gridBY = new Float64Array(n);
  const gridBZ = new Float64Array(n);
  const gridFields = new Float64Array(6 * n);
  // Where each charge was when the current grid step began.
  const gridStartX = new Float64Array(n);
  const gridStartY = new Float64Array(n);
  const gridStartZ = new Float64Array(n);
  const gridCharge = new Float64Array(n);

  // Contact geometry.
  let radiusSum = 0;
  let radiusCount = 0;
  for (let i = 0; i < n; i++) {
    if (radius[i] > 0) {
      radiusSum += radius[i];
      radiusCount++;
    }
  }
  const meanRadius = radiusCount ? radiusSum / radiusCount : 0;
  const typicalRadius = atomic ? A0 : Math.max(meanRadius, softening, 0.25);
  // Grains move at most one radius per substep (smaller contact cells,
  // fewer pairs to check in a packed pile); others two.
  const travelPerSubstep = (restitution !== null ? 1 : 2) * typicalRadius;
  let visible = 0;
  for (let i = 0; i < n; i++) if (kind[i] !== KIND.HIDDEN) visible++;
  // Grains (inelastic contacts) pack tightly: cells just big enough for a
  // contact within one substep.
  // A closed 3D box gets 3D cells (a flat grid would stack the whole depth
  // of the box in each cell).
  const boxed3d = is3d && depth > 0;
  const cellSize =
    restitution !== null
      ? 2 * (typicalRadius + travelPerSubstep)
      : Math.max(
          2 * (typicalRadius + travelPerSubstep),
          boxed3d
            ? 0.8 * Math.cbrt((width * height * depth) / Math.max(1, visible))
            : 0.8 * Math.sqrt((width * height) / Math.max(1, visible)),
        );
  const cols = Math.max(1, Math.ceil(width / cellSize));
  const rows = Math.max(1, Math.ceil(height / cellSize));
  const layers = boxed3d ? Math.max(1, Math.ceil(depth / cellSize)) : 1;
  const cellCount = cols * rows * layers;
  const cellStart = new Int32Array(cellCount + 1);
  const cellFill = new Int32Array(cellCount);
  const cellItems = new Int32Array(n);
  const cellOf = new Int32Array(n);
  const reach = new Float64Array(n);
  let gridCount = 0;

  function setMass(i, m) {
    mass[i] = m;
    invMass[i] = m > 0 ? 1 / m : 0;
  }

  // The grid's push on every charge now: q·E/m, and the B it turns in.
  // A flat world keeps E in its plane and B across it (the slab is
  // symmetric about the plane; its thermal noise is not, and its parts that
  // would lift a charge out of the plane are left out).
  function gridForces() {
    grid.gatherAll(n, gridCharge, x, y, is3d ? z : null, gridFields);
    for (let i = 0; i < n; i++) {
      const f = 6 * i;
      const qm = gridCharge[i] * invMass[i];
      gridAX[i] = qm * gridFields[f];
      gridAY[i] = qm * gridFields[f + 1];
      gridAZ[i] = is3d ? qm * gridFields[f + 2] : 0;
      gridBX[i] = is3d ? gridQ * gridFields[f + 3] : 0;
      gridBY[i] = is3d ? gridQ * gridFields[f + 4] : 0;
      gridBZ[i] = gridQ * gridFields[f + 5];
    }
  }
  // Half of the grid's kick: E's push and the turn in B (exact rotation, as
  // in gyrate), in mirror order before and after a grid step.
  function gridKick(dt, before) {
    if (before) addGridPush(dt);
    for (let i = 0; i < n; i++) {
      const bx = gridBX[i];
      const by = gridBY[i];
      const bz = gridBZ[i];
      const b = Math.sqrt(bx * bx + by * by + bz * bz);
      if (b === 0) continue;
      const kx = bx / b;
      const ky = by / b;
      const kz = bz / b;
      const angle = -charge[i] * invMass[i] * b * dt;
      const c = Math.cos(angle);
      const sn = Math.sin(angle);
      const ux = vx[i];
      const uy = vy[i];
      const uz = vz[i];
      const along = (kx * ux + ky * uy + kz * uz) * (1 - c);
      vx[i] = ux * c + (ky * uz - kz * uy) * sn + kx * along;
      vy[i] = uy * c + (kz * ux - kx * uz) * sn + ky * along;
      vz[i] = uz * c + (kx * uy - ky * ux) * sn + kz * along;
    }
    if (!before) addGridPush(dt);
  }
  function addGridPush(dt) {
    for (let i = 0; i < n; i++) {
      vx[i] += gridAX[i] * dt;
      vy[i] += gridAY[i] * dt;
      vz[i] += gridAZ[i] * dt;
    }
  }
  // The charges' motion over the grid step just ended, laid on the grid.
  function depositMotion() {
    grid.depositAll(
      n,
      gridCharge,
      gridStartX,
      gridStartY,
      is3d ? gridStartZ : null,
      x,
      y,
      is3d ? z : null,
    );
    gridStartX.set(x);
    gridStartY.set(y);
    gridStartZ.set(z);
  }
  // End of a grid step: the field moves on, the walls' net absorption is
  // booked, and the step's second half kick is given with the new field.
  function gridBoundary() {
    const dtg = grid.dt;
    depositMotion();
    grid.step();
    const taken = grid.takeSpectrum();
    if (taken) addWallSpectrum(taken);
    gridClock = 0;
    if (pendingLightSpeed > 0) {
      outsideWork -= grid.setLightSpeed(pendingLightSpeed);
      pendingLightSpeed = 0;
    }
    gridForces();
    gridKick(0.5 * dtg, false);
    gridKickPending = true;
  }
  // The walls' net absorption since the last booking, booked as radiated.
  // (Read only when the energy is asked for: on the GPU every reading makes
  // the CPU wait.)
  // The source's work on the field comes from outside.
  function bookWallHeat() {
    if (!grid) return;
    const heat = grid.wallHeat;
    radiated -= heat - gridWallHeat;
    gridWallHeat = heat;
    const work = grid.sourceWork;
    outsideWork -= work - gridSourceWork;
    gridSourceWork = work;
  }
  // The grid's wall spectrometer (see maxwell.js): the net light the walls
  // took in one window, per frequency, into the chart's bins (negative where
  // hot walls gave more than they took). Frequency m covers photon energies
  // (m ± ½)·dOmega·ħ, shared between the bins it overlaps.
  function addWallSpectrum({ energies, dOmega }) {
    const step = toEV(hbarClassical) * dOmega;
    const chartBin = SPECTRUM_MAX_EV / SPECTRUM_BINS;
    for (let m = 1; m < energies.length; m++) {
      const amount = toEV(energies[m]);
      if (amount === 0) continue;
      const lo = (m - 0.5) * step;
      const hi = (m + 0.5) * step;
      if (lo >= SPECTRUM_MAX_EV) {
        spectrum[SPECTRUM_BINS] += amount;
        continue;
      }
      for (let b = Math.floor(lo / chartBin); b * chartBin < hi; b++) {
        const overlap = Math.min(hi, (b + 1) * chartBin) - Math.max(lo, b * chartBin);
        if (overlap > 0) spectrum[Math.min(b, SPECTRUM_BINS)] += (amount * overlap) / (hi - lo);
      }
    }
  }
  // A light source on the grid (only while the light acts on the charges):
  // null, or { kind: "plane" | "antenna", axis (0–2), sign (±1), omega
  // (rad/frame), field (the wave's E, in the engine's field units) }.
  function setLightSource(request) {
    // the grid's E pushes a charge q·gridQ, an external E pushes it q
    lightSource = request ? { ...request, field: request.field / gridQ } : null;
    grid?.setSource(lightSource);
  }
  // Let the light act on the charges (a Maxwell grid of `cell` px), or stop.
  // Switching on starts the grid from the charges' static field (the light
  // drawn before isn't on it); the change in the energy's make-up is booked
  // as outside work.
  function setLightCoupling(on, { cell = 5, absorption = 1, slab = 0, gap } = {}) {
    if (!!grid === !!on || (on && (atomic || !(cLight > 0)))) return;
    spectrograph.flush();
    const before = energy().total;
    if (on) {
      savedKappa = kappa;
      if (kappa) changeMagnetism(0);
      const options = {
        width,
        height,
        depth: is3d ? depth : 0,
        slab,
        cell,
        c: cLight,
        absorption,
        kT: wallKT,
        gap,
        random,
      };
      grid = createLightGrid?.(options) ?? createMaxwell(options);
      splitWidth = CLOUD_WIDTH * cell;
      gridSelf = 0;
      for (let i = 0; i < n; i++) {
        const live = charge[i] !== 0 && kind[i] !== KIND.HIDDEN;
        gridCharge[i] = live ? gridQ * charge[i] : 0;
        if (live) gridSelf += gridCharge[i] * gridCharge[i] * selfEnergy(cell);
      }
      grid.solveStatic(n, gridCharge, x, y, is3d ? z : null);
      gridStartX.set(x);
      gridStartY.set(y);
      gridStartZ.set(z);
      gridClock = 0;
      gridKickPending = true;
      gridWallHeat = 0;
      gridSourceWork = 0;
      pendingLightSpeed = 0;
      grid.setSource?.(lightSource);
      computeForces();
      gridForces();
    } else {
      grid.dispose();
      grid = null;
      splitWidth = 0;
      gridKickPending = false;
      computeForces();
      if (savedKappa) changeMagnetism(savedKappa);
    }
    resetRecording();
    // The spectrum measures something else now (the light the walls take,
    // or the charges' own): it starts over.
    spectrum.fill(0);
    outsideWork -= energy().total - before;
  }

  // ---------------------------------------------------------------- forces

  function computeForces() {
    if (!hasForces) return;
    computeParticleForces();
    if (kappa) computeMagnetism();
    if (hasE) addFieldForces();
    if (walls) addWallForces();
    if (halo?.enabled) addHaloForces();
    if (planet) addPlanetForces();
    hydro?.addForces();
    if (radiating()) computeReaction();
  }

  // One wall's push on particle i: d its distance to the wall, vn = dd/dt,
  // sign = +1 when the push points along +axis. Adds the potential energy,
  // the acceleration, the rate of change of the force (for the radiation
  // reaction and the step prediction) and the stiffness U''/m.
  function wallTerm(i, d, vn, sign, axis) {
    if (d >= WALL_REACH * WALL_LENGTH) return;
    const u = WALL_STRENGTH * Math.exp(-Math.max(d, 0) / WALL_LENGTH);
    potentialEnergy += u;
    const push = (u / WALL_LENGTH) * sign * invMass[i];
    const d2u = u / (WALL_LENGTH * WALL_LENGTH);
    const jerk = needJerk() ? -sign * d2u * vn : 0;
    if (axis === 0) {
      ax[i] += push;
      jerkX[i] += jerk;
    } else if (axis === 1) {
      ay[i] += push;
      jerkY[i] += jerk;
    } else {
      az[i] += push;
      jerkZ[i] += jerk;
    }
    const st = d2u * invMass[i];
    if (st > stiffness[i]) {
      stiffness[i] = st;
      stiffnessRate[i] = -vn / WALL_LENGTH; // exact for an exponential
    }
  }
  function addWallForces() {
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      const r = radius[i];
      wallTerm(i, x[i] - r, vx[i], 1, 0);
      wallTerm(i, width - r - x[i], -vx[i], -1, 0);
      wallTerm(i, y[i] - r, vy[i], 1, 1);
      wallTerm(i, height - r - y[i], -vy[i], -1, 1);
      if (boxed3d) {
        wallTerm(i, z[i] - r, vz[i], 1, 2);
        wallTerm(i, depth - r - z[i], -vz[i], -1, 2);
      }
    }
  }
  // The walls' potential energy of a particle of radius r at (px, py, pz).
  const wallTermAt = (d) =>
    d < WALL_REACH * WALL_LENGTH ? WALL_STRENGTH * Math.exp(-Math.max(d, 0) / WALL_LENGTH) : 0;
  function wallEnergyAt(px, py, pz, r) {
    if (!walls) return 0;
    let u =
      wallTermAt(px - r) +
      wallTermAt(width - r - px) +
      wallTermAt(py - r) +
      wallTermAt(height - r - py);
    if (boxed3d) u += wallTermAt(pz - r) + wallTermAt(depth - r - pz);
    return u;
  }
  // Particle i's energy in the walls' potential.
  function wallEnergyOf(i) {
    if (!walls || kind[i] === KIND.HIDDEN) return 0;
    return wallEnergyAt(x[i], y[i], z[i], radius[i]);
  }
  // Wall energy gained when atom a becomes a proton at p and an electron at e.
  function wallSplitGain(a, px, py, pz, ex, ey, ez) {
    if (!walls) return 0;
    return wallEnergyAt(px, py, pz, 0) + wallEnergyAt(ex, ey, ez, 0) - wallEnergyOf(a);
  }
  // Run change(), which makes particles i and j (−1: none) jump, and book
  // the wall energy they gain or lose as outside work.
  function withWallJump(i, j, change) {
    if (!walls) return change();
    const before = wallEnergyOf(i) + (j >= 0 ? wallEnergyOf(j) : 0);
    const result = change();
    outsideWork -= wallEnergyOf(i) + (j >= 0 ? wallEnergyOf(j) : 0) - before;
    return result;
  }

  // The planet's pull, −G·M/r² towards its centre, and its potential energy.
  function addPlanetForces() {
    let pe = 0;
    const GM = gravity * planet.mass;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN || mass[i] === 0) continue;
      const dx = x[i] - planet.cx;
      const dy = y[i] - planet.cy;
      const dz = z[i] - planet.cz;
      const r = Math.max(Math.hypot(dx, dy, dz), planet.radius);
      const s = -GM / (r * r * r);
      ax[i] += s * dx;
      ay[i] += s * dy;
      az[i] += s * dz;
      pe -= (GM * mass[i]) / r;
    }
    potentialEnergy += pe;
  }

  // Particles touching the planet's surface are absorbed. Their kinetic and
  // potential energy leave with them (booked as ejected, like mass lost).
  let absorbedMass = 0;
  function absorbOnPlanet() {
    const GM = gravity * planet.mass;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      const r = Math.hypot(x[i] - planet.cx, y[i] - planet.cy, z[i] - planet.cz);
      if (r > planet.radius + radius[i]) continue;
      const m = mass[i];
      ejected +=
        0.5 * m * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]) -
        (GM * m) / Math.max(r, planet.radius) +
        m * gravityPotentialAt(x[i], y[i], z[i], i, -1);
      absorbedMass += m;
      kind[i] = KIND.HIDDEN;
      setMass(i, 0);
      radius[i] = 0;
      events.absorbed = (events.absorbed || 0) + 1;
    }
  }

  // The halo's pull on every particle: −G·M(<r)/r² towards its centre (with
  // the same softening as the particles), and its potential energy.
  function haloPotentialEnergy() {
    let pe = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN || mass[i] === 0) continue;
      const r = Math.hypot(x[i] - halo.cx, y[i] - halo.cy, z[i] - halo.cz);
      pe += mass[i] * nfwPotential(r, halo, gravity);
    }
    return pe;
  }

  function addHaloForces() {
    let pe = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN || mass[i] === 0) continue;
      const dx = x[i] - halo.cx;
      const dy = y[i] - halo.cy;
      const dz = z[i] - halo.cz;
      const r = Math.hypot(dx, dy, dz);
      const rs = Math.sqrt(r * r + eps2);
      const s = (-gravity * nfwEnclosedMass(rs, halo)) / (rs * rs * rs);
      ax[i] += s * dx;
      ay[i] += s * dy;
      az[i] += s * dz;
      pe += mass[i] * nfwPotential(r, halo, gravity);
    }
    potentialEnergy += pe;
  }

  // An outside push on particle i (rings tab: tidal decay, the nudge
  // button): its velocity changes by dv; the kinetic energy that adds or
  // removes is booked with the other outside interventions (outsideWork), so
  // the energy check still measures only the integrator. Call between
  // advance() calls, when velocities are in step with positions.
  function nudge(i, dvx, dvy, dvz) {
    if (kind[i] === KIND.HIDDEN) return;
    const before = vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i];
    vx[i] += dvx;
    vy[i] += dvy;
    vz[i] += dvz;
    const after = vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i];
    outsideWork -= 0.5 * mass[i] * (after - before);
  }

  function setHaloEnabled(on) {
    if (!halo || halo.enabled === on) return;
    const pe = haloPotentialEnergy();
    outsideWork += on ? -pe : pe;
    halo.enabled = on;
    computeForces();
  }

  // Arguments for the GPU to compute the charges' field in the same pass.
  const gpuMagnetism = {
    vx,
    vy,
    vz: is3d ? vz : null,
    bx: selfBx,
    by: selfBy,
    bz: selfBz,
  };
  const gpuJerk = {
    vx,
    vy,
    vz: is3d ? vz : null,
    jx: jerkX,
    jy: jerkY,
    jz: jerkZ,
    rate: stiffnessRate,
  };
  let fieldFromGpu = false;

  function computeParticleForces() {
    if (solver) {
      fieldFromGpu = !!kappa;
      potentialEnergy = solver.compute(
        x,
        y,
        charge,
        mass,
        ax,
        ay,
        is3d ? z : null,
        az,
        kappa ? gpuMagnetism : null,
        stiffness,
        needJerk() ? gpuJerk : null,
        splitWidth,
      );
      for (let i = 0; i < n; i++) {
        ax[i] *= invMass[i];
        ay[i] *= invMass[i];
        az[i] *= invMass[i];
        stiffness[i] *= invMass[i];
      }
      return;
    }
    let count = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      if (gravity !== 0 || charge[i] !== 0) forceList[count++] = i;
    }
    ax.fill(0);
    ay.fill(0);
    az.fill(0);
    stiffness.fill(0);
    const withJerk = needJerk();
    if (withJerk) {
      jerkX.fill(0);
      jerkY.fill(0);
      jerkZ.fill(0);
      stiffnessRate.fill(0);
    }
    let pe = 0;
    for (let a = 0; a < count; a++) {
      const i = forceList[a];
      const qi = electric * charge[i];
      const mi = gravity * mass[i];
      let fxi = 0;
      let fyi = 0;
      let fzi = 0;
      let stiffi = 0;
      let jxi = 0;
      let jyi = 0;
      let jzi = 0;
      let ratei = 0;
      for (let b = a + 1; b < count; b++) {
        const j = forceList[b];
        const c = qi * charge[j] - mi * mass[j];
        if (c === 0) continue;
        const dx = x[i] - x[j];
        const dy = y[i] - y[j];
        const dz = z[i] - z[j];
        const invR = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
        const invR3 = invR * invR * invR;
        let s = c * invR3;
        pe += c * invR;
        if (splitWidth > 0 && qi * charge[j] !== 0) {
          // Beyond a few cells the Maxwell grid carries this pair's pull.
          const ce = qi * charge[j];
          const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
          s -= ce * cloudForce(r, splitWidth);
          pe -= ce * cloudPotential(r, splitWidth);
        }
        fxi += s * dx;
        fyi += s * dy;
        fzi += s * dz;
        ax[j] -= s * dx;
        ay[j] -= s * dy;
        az[j] -= s * dz;
        const k = Math.abs(c) * invR3;
        if (!withJerk) {
          if (k > stiffi) stiffi = k;
          if (k > stiffness[j]) stiffness[j] = k;
        } else {
          // d/dt of C·d/(r² + ε²)^(3/2), with u = v_i − v_j; the pair's
          // stiffness changes at the rate −3(d·u)/(r² + ε²) (logarithmic).
          const ux = vx[i] - vx[j];
          const uy = vy[i] - vy[j];
          const uz = vz[i] - vz[j];
          const t = 3 * (dx * ux + dy * uy + dz * uz) * invR * invR;
          if (k > stiffi) {
            stiffi = k;
            ratei = -t;
          }
          if (k > stiffness[j]) {
            stiffness[j] = k;
            stiffnessRate[j] = -t;
          }
          const jx = s * (ux - t * dx);
          const jy = s * (uy - t * dy);
          const jz = s * (uz - t * dz);
          jxi += jx;
          jyi += jy;
          jzi += jz;
          jerkX[j] -= jx;
          jerkY[j] -= jy;
          jerkZ[j] -= jz;
        }
      }
      ax[i] += fxi;
      ay[i] += fyi;
      az[i] += fzi;
      if (stiffi > stiffness[i]) {
        stiffness[i] = stiffi;
        stiffnessRate[i] = ratei;
      }
      if (withJerk) {
        jerkX[i] += jxi;
        jerkY[i] += jyi;
        jerkZ[i] += jzi;
      }
    }
    for (let a = 0; a < count; a++) {
      const i = forceList[a];
      ax[i] *= invMass[i];
      ay[i] *= invMass[i];
      az[i] *= invMass[i];
      stiffness[i] *= invMass[i];
    }
    potentialEnergy = pe;
  }

  // The charges' own magnetic field at every charge, from their positions
  // and velocities now (Biot–Savart, softened like Coulomb):
  //   B_i = (ke/c²) Σ_j q_j·v_j × (r_i − r_j) / (r² + ε²)^(3/2)
  // It acts in gyrate(), so like the external B it turns velocities and
  // never changes a speed: these forces do no work, and the energy check
  // needs no new entry. They break Newton's third law (the field carries
  // the missing momentum), which is the physics, not an error.
  function computeMagnetism() {
    // On the GPU the field came with the forces (computeParticleForces).
    if (fieldFromGpu) {
      for (let i = 0; i < n; i++) {
        selfBx[i] *= kappa;
        selfBy[i] *= kappa;
        selfBz[i] *= kappa;
      }
    } else {
      selfBx.fill(0);
      selfBy.fill(0);
      selfBz.fill(0);
      let count = 0;
      for (let i = 0; i < n; i++) {
        if (charge[i] !== 0 && kind[i] !== KIND.HIDDEN) forceList[count++] = i;
      }
      for (let a = 0; a < count; a++) {
        const i = forceList[a];
        const qi = kappa * charge[i];
        for (let b = a + 1; b < count; b++) {
          const j = forceList[b];
          const qj = kappa * charge[j];
          const dx = x[i] - x[j];
          const dy = y[i] - y[j];
          const dz = z[i] - z[j];
          const invR = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
          const s = invR * invR * invR;
          // At i from j: q_j·v_j × d; at j from i: q_i·v_i × (−d).
          const sj = qj * s;
          selfBx[i] += sj * (vy[j] * dz - vz[j] * dy);
          selfBy[i] += sj * (vz[j] * dx - vx[j] * dz);
          selfBz[i] += sj * (vx[j] * dy - vy[j] * dx);
          const si = -qi * s;
          selfBx[j] += si * (vy[i] * dz - vz[i] * dy);
          selfBy[j] += si * (vz[i] * dx - vx[i] * dz);
          selfBz[j] += si * (vx[i] * dy - vy[i] * dx);
        }
      }
    }
    // Fastest turning in the total field (for the step size), and the rms
    // magnetic acceleration from the charges against their Coulomb one
    // (ax..az hold only the particle forces at this point).
    selfGyration = 0;
    let mag2 = 0;
    let coul2 = 0;
    let fastest2 = 0;
    for (let i = 0; i < n; i++) {
      if (charge[i] === 0 || kind[i] === KIND.HIDDEN) continue;
      const qm = Math.abs(charge[i]) * invMass[i];
      const bx = fieldB[0] + selfBx[i];
      const by = fieldB[1] + selfBy[i];
      const bz = fieldB[2] + selfBz[i];
      selfGyration = Math.max(selfGyration, qm * Math.sqrt(bx * bx + by * by + bz * bz));
      const mx = vy[i] * selfBz[i] - vz[i] * selfBy[i];
      const my = vz[i] * selfBx[i] - vx[i] * selfBz[i];
      const mz = vx[i] * selfBy[i] - vy[i] * selfBx[i];
      mag2 += qm * qm * (mx * mx + my * my + mz * mz);
      fastest2 = Math.max(fastest2, vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
      coul2 += ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i];
    }
    magneticShare = coul2 > 0 ? Math.sqrt(mag2 / coul2) : 0;
    // κ = ke/c², so c = sqrt(ke/κ).
    fastestOverC = Math.sqrt((fastest2 * kappa) / electric);
  }

  // Switch the charges' own magnetism on or off, or change its c, during a
  // run. Magnetic forces do no work, so no energy has to be booked.
  function setMagnetism(k) {
    // With the Maxwell grid on, the grid makes the charges' magnetic fields;
    // the setting waits until it is switched off.
    if (grid) {
      savedKappa = k;
      return;
    }
    bookSchott(() => changeMagnetism(k));
  }
  function changeMagnetism(k) {
    kappa = k;
    if (!kappa) {
      selfBx.fill(0);
      selfBy.fill(0);
      selfBz.fill(0);
      selfGyration = 0;
      magneticShare = 0;
      fastestOverC = 0;
    }
    computeForces();
  }

  // Electric potential at (px, py, pz) from every charge except two, plus
  // the external field's, −E·r.
  function potentialAt(px, py, pz, skipA, skipB) {
    let phi = 0;
    for (let k = 0; k < n; k++) {
      if (charge[k] === 0 || k === skipA || k === skipB) continue;
      const dx = px - x[k];
      const dy = py - y[k];
      const dz = pz - z[k];
      phi += charge[k] / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
    }
    return (
      electric * phi -
      (fieldE[0] * (px - originX) + fieldE[1] * (py - originY) + fieldE[2] * (pz - originZ))
    );
  }

  // Gravitational potential at (px, py, pz) from every mass except two.
  function gravityPotentialAt(px, py, pz, skipA, skipB) {
    let phi = 0;
    for (let k = 0; k < n; k++) {
      if (mass[k] === 0 || kind[k] === KIND.HIDDEN || k === skipA || k === skipB) continue;
      const dx = px - x[k];
      const dy = py - y[k];
      const dz = pz - z[k];
      phi -= mass[k] / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
    }
    return gravity * phi;
  }

  // Merge star j into star i at their contact instant. Mass, momentum and
  // the centre of mass are conserved; the mechanical energy that disappears
  // (relative kinetic energy, plus the pair's mutual binding, plus the tiny
  // change in the potential of the others) becomes internal energy.
  //
  // Inside a leapfrog step velocities are half-step values; the true
  // relative velocity at the contact instant t (time into the force step of
  // length h) is u + (a_j − a_i)·(t − h/2). Booking the half-step value
  // instead would create or destroy energy at every merger.
  function mergeStars(i, j, contactTime) {
    const mi = mass[i];
    const mj = mass[j];
    const lag = contactTime - forceStepLength / 2;
    const ux = vx[j] - vx[i] + (ax[j] - ax[i]) * lag;
    const uy = vy[j] - vy[i] + (ay[j] - ay[i]) * lag;
    const uz = vz[j] - vz[i] + (az[j] - az[i]) * lag;
    const relativeKinetic =
      (0.5 * mass[i] * mass[j] * (ux * ux + uy * uy + uz * uz)) / (mass[i] + mass[j]);
    const M = mass[i] + mass[j];
    const X = (mass[i] * x[i] + mass[j] * x[j]) / M;
    const Y = (mass[i] * y[i] + mass[j] * y[j]) / M;
    const Z = (mass[i] * z[i] + mass[j] * z[j]) / M;
    const VX = (mass[i] * vx[i] + mass[j] * vx[j]) / M;
    const VY = (mass[i] * vy[i] + mass[j] * vy[j]) / M;
    const VZ = (mass[i] * vz[i] + mass[j] * vz[j]) / M;
    const dx = x[i] - x[j];
    const dy = y[i] - y[j];
    const dz = z[i] - z[j];
    const before =
      relativeKinetic -
      (gravity * mass[i] * mass[j]) / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2) +
      mass[i] * gravityPotentialAt(x[i], y[i], z[i], i, j) +
      mass[j] * gravityPotentialAt(x[j], y[j], z[j], i, j);
    const after = M * gravityPotentialAt(X, Y, Z, i, j);
    internalEnergy += before - after;
    heat += relativeKinetic;

    x[i] = X;
    y[i] = Y;
    z[i] = Z;
    vx[i] = VX;
    vy[i] = VY;
    vz[i] = VZ;
    // Momentum-weighted acceleration until the next force evaluation (used
    // if this star merges again within the same step).
    ax[i] = (mass[i] * ax[i] + mass[j] * ax[j]) / M;
    ay[i] = (mass[i] * ay[i] + mass[j] * ay[j]) / M;
    az[i] = (mass[i] * az[i] + mass[j] * az[j]) / M;
    setMass(i, M);
    if (stars) radius[i] = starRadius(M, stars.radiusScale);

    kind[j] = KIND.HIDDEN;
    setMass(j, 0);
    radius[j] = 0;
    vx[j] = vy[j] = vz[j] = ax[j] = ay[j] = az[j] = 0;
    events.merger++;
    stars?.onMerge?.(i, j, mi, mj);
  }

  // Star i sheds mass (stellar wind, planetary nebula, supernova) down to
  // newMass. The lost mass leaves with the star's velocity and position, so
  // it carries ½·Δm·v² of kinetic and Δm·φ of potential energy; both are
  // booked as ejected, keeping the energy check exact.
  function loseMass(i, newMass) {
    const dm = mass[i] - newMass;
    if (dm <= 0) return;
    const phi = gravityPotentialAt(x[i], y[i], z[i], i, -1);
    ejected += 0.5 * dm * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]) + dm * phi;
    potentialEnergy -= dm * phi;
    // Same acceleration (gravity doesn't depend on the mass that feels it).
    setMass(i, newMass);
  }

  function kick(dt) {
    if (radiating()) {
      for (let i = 0; i < n; i++) {
        vx[i] += (ax[i] + reactX[i]) * dt;
        vy[i] += (ay[i] + reactY[i]) * dt;
        vz[i] += (az[i] + reactZ[i]) * dt;
      }
    } else {
      for (let i = 0; i < n; i++) {
        vx[i] += ax[i] * dt;
        vy[i] += ay[i] * dt;
        vz[i] += az[i] * dt;
      }
    }
    hydro?.kick(dt);
  }

  function recordPhoton(energyRy, amount) {
    const bin = Math.floor((toEV(energyRy) / SPECTRUM_MAX_EV) * SPECTRUM_BINS);
    spectrum[Math.min(SPECTRUM_BINS, Math.max(0, bin))] += toEV(amount);
  }

  // Each charge's total acceleration g (the magnetic part (q/m)·v × B
  // included) into out[0..2].
  const accel = new Float64Array(3);
  function totalAcceleration(i, out) {
    out[0] = ax[i];
    out[1] = ay[i];
    out[2] = az[i];
    if (hasB || kappa) {
      const qm = charge[i] * invMass[i];
      const bx = fieldB[0] + selfBx[i];
      const by = fieldB[1] + selfBy[i];
      const bz = fieldB[2] + selfBz[i];
      out[0] += qm * (vy[i] * bz - vz[i] * by);
      out[1] += qm * (vz[i] * bx - vx[i] * bz);
      out[2] += qm * (vx[i] * by - vy[i] * bx);
    }
  }

  // Walls with a temperature of their own. A particle touching a wall is
  // shaken by the wall's atoms: its velocity relaxes towards the wall's
  // thermal motion at rate γ, with the matching random kicks (an exact
  // Ornstein–Uhlenbeck step, v → c·v + √((1 − c²)·kT/m)·ξ, c = e^(−γh)),
  // so whatever touches a wall long enough leaves it at the wall's
  // temperature (at 0 K the walls simply absorb the motion). γ is
  // WALL_COUPLING while the wall's push holds at least WALL_CONTACT_ENERGY
  // and fades with it further out. The heat exchanged (with the Schott
  // energy, which follows the velocity) is booked as outside work. The
  // kicks are not counted as radiation.
  function thermalizeAtWalls(h) {
    const k = radiating() ? larmor() : 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN || mass[i] === 0) continue;
      const uw = wallEnergyOf(i);
      if (uw <= 0) continue;
      const gamma = WALL_COUPLING * Math.min(1, uw / WALL_CONTACT_ENERGY);
      const c = Math.exp(-gamma * h);
      if (c > 1 - 1e-12) continue;
      const s = Math.sqrt(((1 - c * c) * wallKT) / mass[i]);
      const q2k = k * charge[i] * charge[i];
      const energyOf = () => {
        let e = 0.5 * mass[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
        if (q2k) {
          totalAcceleration(i, accel); // its magnetic part depends on v
          e -= q2k * (accel[0] * vx[i] + accel[1] * vy[i] + accel[2] * vz[i]);
        }
        return e;
      };
      const before = energyOf();
      vx[i] = c * vx[i] + s * normal();
      vy[i] = c * vy[i] + s * normal();
      if (is3d) vz[i] = c * vz[i] + s * normal();
      outsideWork -= energyOf() - before;
    }
  }
  // A normal deviate (Box–Muller).
  function normal() {
    let u = 0;
    while (u === 0) u = random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
  }

  // (2/3)·ke/c³: Larmor's power is this × q²a², and m·τ is this × q².
  const larmor = () => ((2 / 3) * electric) / (cLight * cLight * cLight);

  // Schott energy, −Σ m·τ·(a·v): energy held in each charge's near field,
  // which goes up and down with the motion. With it in the total, the
  // energy the radiation reaction takes from the motion equals what Larmor
  // radiates on average, and the check stays exact at every moment.
  function schottEnergy() {
    if (!radiating()) return 0;
    const k = larmor();
    let sum = 0;
    for (let i = 0; i < n; i++) {
      if (charge[i] === 0 || kind[i] === KIND.HIDDEN) continue;
      totalAcceleration(i, accel);
      sum -= k * charge[i] * charge[i] * (accel[0] * vx[i] + accel[1] * vy[i] + accel[2] * vz[i]);
    }
    return sum;
  }

  // Radiation of accelerated charges (classical model). Larmor's power
  // P = m·τ·a² leaves as light (booked as radiated), and the charge feels
  // the radiation reaction in the Landau–Lifshitz form, F = m·τ·da/dt,
  // τ = (2/3)·ke·q²/(m·c³) (low-speed limit). da/dt is the rate of change
  // of the forces on it: from the other charges (computed with the forces,
  // jerkX/Y/Z) and from the magnetic fields, (q/m)·a × B. The uniform E is
  // constant, so it adds nothing; the change of the charges' own B is left
  // out. Unlike a drag along the velocity, this force follows the
  // acceleration: a charge moving at constant velocity feels nothing, and
  // an isolated pair keeps its momentum.
  // The reaction is computed with the forces and applied in the same half
  // kicks, so it is integrated to the same (second) order; the velocities
  // it uses are those at force time, mid-step.
  function computeReaction() {
    const k = larmor();
    for (let i = 0; i < n; i++) {
      reactX[i] = 0;
      reactY[i] = 0;
      reactZ[i] = 0;
      if (charge[i] === 0 || kind[i] === KIND.HIDDEN) continue;
      const tau = k * charge[i] * charge[i] * invMass[i];
      let dax = jerkX[i] * invMass[i];
      let day = jerkY[i] * invMass[i];
      let daz = jerkZ[i] * invMass[i];
      if (hasB || kappa) {
        totalAcceleration(i, accel);
        const qm = charge[i] * invMass[i];
        const bx = fieldB[0] + selfBx[i];
        const by = fieldB[1] + selfBy[i];
        const bz = fieldB[2] + selfBz[i];
        dax += qm * (accel[1] * bz - accel[2] * by);
        day += qm * (accel[2] * bx - accel[0] * bz);
        daz += qm * (accel[0] * by - accel[1] * bx);
      }
      reactX[i] = tau * dax;
      reactY[i] = tau * day;
      reactZ[i] = tau * daz;
    }
  }

  // Each charge's a² now, into startA2 (the start of a step).
  function measureStartA2() {
    for (let i = 0; i < n; i++) {
      if (charge[i] === 0 || kind[i] === KIND.HIDDEN) continue;
      totalAcceleration(i, accel);
      startA2[i] = accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2];
    }
  }

  // Book what each charge radiated over a step of length dt: Larmor's power
  // averaged over the step's two ends (trapezoid rule), at the frequency of
  // its motion; and hand its acceleration to the light recorder.
  function radiate(dt) {
    const k = larmor();
    for (let i = 0; i < n; i++) {
      if (charge[i] === 0 || kind[i] === KIND.HIDDEN) continue;
      totalAcceleration(i, accel);
      const gx = accel[0];
      const gy = accel[1];
      const gz = accel[2];
      const a2 = gx * gx + gy * gy + gz * gz;
      if (recorder) {
        accelSumX[i] += gx * dt;
        accelSumY[i] += gy * dt;
        accelSumZ[i] += gz * dt;
        // da/dt, from the reaction (τ·da/dt) computed with the forces.
        const tau = k * charge[i] * charge[i] * invMass[i];
        if (tau > 0) {
          accelSumA2[i] += a2 * dt;
          accelSumJ2[i] +=
            ((reactX[i] * reactX[i] + reactY[i] * reactY[i] + reactZ[i] * reactZ[i]) /
              (tau * tau)) *
            dt;
        }
      }
      const emitted = k * charge[i] * charge[i] * 0.5 * (startA2[i] + a2) * dt;
      radiated += emitted;
      spectrograph.add(i, gx, gy, gz, emitted, dt);
    }
    spectrograph.tick(dt);
  }

  // The classical spectrum. A charge's radiation has the spectrum of its
  // acceleration: Larmor's energy per frequency is ∝ q²·|ã(ω)|², with ã the
  // Fourier transform of a(t). Each charge's acceleration is sampled every
  // `spacing` frames of simulated time (its mean over the interval) and,
  // every SPECTRUM_WINDOW samples, transformed (with a Hann window); the
  // energy it radiated in that window is shared out over the frequencies in
  // proportion to |ã(ω)|², so the chart adds up to exactly what was booked
  // as radiated. The spacing puts the highest frequency (Nyquist, π/spacing)
  // at the chart's right edge; a window covers ~6 frames, so motions slower
  // than that all land in the lowest bin.
  const spectrograph = createSpectrograph();
  function createSpectrograph() {
    const N = SPECTRUM_WINDOW;
    const evPerOmega = toEV(hbarClassical);
    const spacing = (Math.PI * evPerOmega) / SPECTRUM_MAX_EV;
    const binEV = (2 * SPECTRUM_MAX_EV) / N; // photon energy step between frequencies
    let samples = null; // per charge: N samples of x, y, z
    let sumX = null;
    let sumY = null;
    let sumZ = null;
    let energy = null; // radiated in the current window, per charge
    let filled = 0;
    let clock = 0;
    const re = new Float64Array(N);
    const im = new Float64Array(N);
    const hann = Float64Array.from(
      { length: N },
      (_, j) => 0.5 - 0.5 * Math.cos((2 * Math.PI * j) / N),
    );
    const power = new Float64Array(N / 2 + 1);
    function ensure() {
      if (samples) return;
      samples = new Float32Array(n * N * 3);
      sumX = new Float64Array(n);
      sumY = new Float64Array(n);
      sumZ = new Float64Array(n);
      energy = new Float64Array(n);
    }
    // Share one charge's window energy out over the chart, by |ã|².
    function transform(i) {
      const base = i * N * 3;
      power.fill(0);
      // x and y together as one complex signal: for real X and Y,
      // |Z_k|² + |Z_−k|² = 2·(|X_k|² + |Y_k|²).
      for (let j = 0; j < N; j++) {
        re[j] = samples[base + 3 * j] * hann[j];
        im[j] = samples[base + 3 * j + 1] * hann[j];
      }
      fft(re, im);
      for (let m = 0; m <= N / 2; m++) {
        const back = (N - m) % N;
        power[m] += re[m] * re[m] + im[m] * im[m] + re[back] * re[back] + im[back] * im[back];
      }
      if (is3d) {
        for (let j = 0; j < N; j++) {
          re[j] = samples[base + 3 * j + 2] * hann[j];
          im[j] = 0;
        }
        fft(re, im);
        for (let m = 0; m <= N / 2; m++) {
          const back = (N - m) % N;
          power[m] += re[m] * re[m] + im[m] * im[m] + re[back] * re[back] + im[back] * im[back];
        }
      }
      let total = 0;
      for (let m = 0; m <= N / 2; m++) total += power[m];
      if (!(total > 0)) {
        spectrum[0] += toEV(energy[i]);
        return;
      }
      // Frequency m covers photon energies (m ± ½)·binEV, shared between the
      // chart's bins it overlaps.
      const chartBin = SPECTRUM_MAX_EV / SPECTRUM_BINS;
      for (let m = 0; m <= N / 2; m++) {
        if (power[m] === 0) continue;
        const amount = (toEV(energy[i]) * power[m]) / total;
        const lo = Math.max(0, (m - 0.5) * binEV);
        const hi = (m + 0.5) * binEV;
        for (let b = Math.floor(lo / chartBin); b * chartBin < hi; b++) {
          const overlap = Math.min(hi, (b + 1) * chartBin) - Math.max(lo, b * chartBin);
          if (overlap > 0) spectrum[Math.min(b, SPECTRUM_BINS)] += (amount * overlap) / (hi - lo);
        }
      }
    }
    function flush() {
      if (!samples || filled === 0) return;
      // Missing samples (a part-filled window) count as zero.
      for (let i = 0; i < n; i++) {
        if (energy[i] === 0) continue;
        for (let j = filled; j < N; j++) {
          const at = (i * N + j) * 3;
          samples[at] = samples[at + 1] = samples[at + 2] = 0;
        }
        transform(i);
        energy[i] = 0;
      }
      filled = 0;
    }
    return {
      // Radiated in the window still open, not on the chart yet (eV).
      pending() {
        if (!energy) return 0;
        let sum = 0;
        for (let i = 0; i < n; i++) sum += energy[i];
        return toEV(sum);
      },
      add(i, gx, gy, gz, emitted, dt) {
        ensure();
        sumX[i] += gx * dt;
        sumY[i] += gy * dt;
        sumZ[i] += gz * dt;
        energy[i] += emitted;
      },
      // After every step: close the samples whose interval has passed (a
      // step longer than the spacing repeats its mean).
      tick(dt) {
        if (!samples) return;
        clock += dt;
        if (clock < spacing) return;
        let count = Math.floor(clock / spacing);
        const inv = 1 / clock;
        while (count > 0) {
          const take = Math.min(count, N - filled);
          for (let i = 0; i < n; i++) {
            const mx = sumX[i] * inv;
            const my = sumY[i] * inv;
            const mz = sumZ[i] * inv;
            for (let j = filled; j < filled + take; j++) {
              const at = (i * N + j) * 3;
              samples[at] = mx;
              samples[at + 1] = my;
              samples[at + 2] = mz;
            }
          }
          filled += take;
          count -= take;
          if (filled === N) flush();
        }
        sumX.fill(0);
        sumY.fill(0);
        sumZ.fill(0);
        clock -= Math.floor(clock / spacing) * spacing;
      },
      flush,
    };
  }

  // ---------------------------------------------------------------- atoms

  // Give the pair (a, b) relative kinetic energy K, keeping the centre of
  // mass velocity (so momentum is conserved) and the relative direction.
  function setRelativeEnergy(a, b, K) {
    const M = mass[a] + mass[b];
    const mu = (mass[a] * mass[b]) / M;
    const cx = (mass[a] * vx[a] + mass[b] * vx[b]) / M;
    const cy = (mass[a] * vy[a] + mass[b] * vy[b]) / M;
    const cz = (mass[a] * vz[a] + mass[b] * vz[b]) / M;
    let ux = vx[b] - vx[a];
    let uy = vy[b] - vy[a];
    let uz = vz[b] - vz[a];
    const u = Math.hypot(ux, uy, uz);
    const speed = Math.sqrt((2 * Math.max(0, K)) / mu);
    if (u > 0) {
      ux *= speed / u;
      uy *= speed / u;
      uz *= speed / u;
    } else {
      randomDirection();
      ux = speed * dir[0];
      uy = speed * dir[1];
      uz = speed * dir[2];
    }
    vx[a] = cx - (mass[b] / M) * ux;
    vy[a] = cy - (mass[b] / M) * uy;
    vz[a] = cz - (mass[b] / M) * uz;
    vx[b] = cx + (mass[a] / M) * ux;
    vy[b] = cy + (mass[a] / M) * uy;
    vz[b] = cz + (mass[a] / M) * uz;
  }

  function relativeEnergy(a, b) {
    const mu = (mass[a] * mass[b]) / (mass[a] + mass[b]);
    const ux = vx[b] - vx[a];
    const uy = vy[b] - vy[a];
    const uz = vz[b] - vz[a];
    return 0.5 * mu * (ux * ux + uy * uy + uz * uz);
  }

  // bookWall: book the wall energy the new size gains or loses as outside
  // work (false when the caller has put it in the event's energy).
  function setLevel(a, m, s1, s2, bookWall = true) {
    internalEnergy += stateEnergy(m, s1, s2) - atomEnergy(a);
    level[a] = m;
    sub1[a] = s1;
    sub2[a] = s2;
    if (bookWall) {
      withWallJump(a, -1, () => {
        radius[a] = levelRadius(m);
      });
    } else radius[a] = levelRadius(m);
  }

  // Statistical weight of a final state with relative kinetic energy K and
  // contact size σ (sum of the two radii), per quantum state: collision
  // rate × density of states of the relative motion. In 3D that is
  // σ²·v·√K ∝ σ²·K; in a plane σ·v ∝ σ·√K. Either way detailed balance
  // holds, so the level populations relax to Boltzmann's.
  const contactWeight = is3d ? (size, K) => size * size * K : (size, K) => size * Math.sqrt(K);

  const weights = new Float64Array(MAX_LEVEL + 2);
  const wallGain = new Float64Array(MAX_LEVEL + 2);

  // Inelastic contact between an atom and another particle. Returns the
  // index of a newly freed electron (to be moved with the pair) or -1.
  function atomContact(i, j) {
    let a = i;
    let q = j;
    if (kind[i] !== KIND.ATOM || (kind[j] === KIND.ATOM && random() < 0.5)) {
      a = j;
      q = i;
    }
    const K = relativeEnergy(a, q);
    const n0 = level[a];
    const wallNow = wallEnergyOf(a);
    const available = K + atomEnergy(a);
    let total = 0;
    for (let m = 1; m <= nmax; m++) {
      const size = levelRadius(m) + radius[q];
      // Next to a wall, a bigger atom also gains wall energy.
      wallGain[m] = walls ? wallEnergyAt(x[a], y[a], z[a], levelRadius(m)) - wallNow : 0;
      const room = available - wallGain[m];
      let w = 0;
      if (!hasShifts) {
        // All 2m² states of the level share one energy.
        const Km = room - levelEnergy(m);
        if (Km > 0) w = levelDegeneracy(m) * contactWeight(size, Km);
      } else {
        // Each of the m² sublevels has its own energy (×2 for spin).
        for (let s1 = 1 - m; s1 < m; s1 += 2) {
          for (let s2 = 1 - m; s2 < m; s2 += 2) {
            const Km = room - stateEnergy(m, s1, s2);
            if (Km > 0) w += 2 * contactWeight(size, Km);
          }
        }
      }
      weights[m] = w;
      total += w;
    }
    // The continuum, treated as one extra state just above the top level.
    let ion = null;
    let ionWeight = 0;
    if (available > 0 && freeSlots.length) {
      ion = planIonization(a);
      ion.K = available - ion.externalEnergy;
      if (ion.K > 0) {
        const nc = nmax + 1;
        ionWeight = levelDegeneracy(nc) * contactWeight(levelRadius(nc) + radius[q], ion.K);
      }
    }
    total += ionWeight;
    if (total === 0) return -1;
    let pick = random() * total;
    if (pick < ionWeight) return ionize(a, q, ion);
    pick -= ionWeight;
    let m = 1;
    while (m < nmax && pick >= weights[m]) pick -= weights[m++];
    let s1 = randomSub(m);
    let s2 = randomSub(m);
    if (!hasShifts) {
      if (m === n0) return -1; // elastic
    } else {
      // The sublevel, by the same weights.
      const size = levelRadius(m) + radius[q];
      let left = random() * weights[m];
      for (let t1 = 1 - m; t1 < m && left >= 0; t1 += 2) {
        for (let t2 = 1 - m; t2 < m; t2 += 2) {
          const Km = available - wallGain[m] - stateEnergy(m, t1, t2);
          if (Km <= 0) continue;
          s1 = t1;
          s2 = t2;
          left -= 2 * contactWeight(size, Km);
          if (left < 0) break;
        }
      }
      if (m === n0 && s1 === sub1[a] && s2 === sub2[a]) return -1; // elastic
    }
    setRelativeEnergy(a, q, available - wallGain[m] - stateEnergy(m, s1, s2));
    if (m !== n0) events[m > n0 ? "excitation" : "deexcitation"]++;
    setLevel(a, m, s1, s2, false);
    return -1;
  }

  // Where the electron and proton of atom a would appear if it ionized, in a
  // random direction, with zero pair energy (just unbound). They start at
  // the edge of the binding range (ke/|E_nmax|, the widest pair the top
  // level can hold) rather than at the orbit radius: the energy ledger is the
  // same, but the electron leaves with a modest speed in a weak field instead
  // of a huge one that the current timestep was not chosen for.
  // externalEnergy is the potential energy the two new charges would have
  // with every other charge and the external field.
  function planIonization(a) {
    const M = mass[a];
    const e = freeSlots[freeSlots.length - 1];
    const mElectron = mass[e];
    const d = releaseDistance;
    const [dx, dy, dz] = randomDirection();
    const kp = (mElectron / M) * d;
    const ke = ((M - mElectron) / M) * d;
    const px = x[a] - kp * dx;
    const py = y[a] - kp * dy;
    const pz = z[a] - kp * dz;
    const ex = x[a] + ke * dx;
    const ey = y[a] + ke * dy;
    const ez = z[a] + ke * dz;
    const externalEnergy =
      potentialAt(px, py, pz, a, -1) -
      potentialAt(ex, ey, ez, a, -1) +
      wallSplitGain(a, px, py, pz, ex, ey, ez);
    return { d, px, py, pz, ex, ey, ez, externalEnergy, K: 0 };
  }

  // Turn atom a into a proton and a free electron at the planned places,
  // with relative velocity u (electron minus proton) and centre of mass
  // velocity (cvx, cvy, cvz).
  function split(a, plan, cvx, cvy, cvz, ux, uy, uz) {
    const e = freeSlots.pop();
    const M = mass[a];
    const mElectron = mass[e];
    const mProton = M - mElectron;
    internalEnergy -= atomEnergy(a);

    kind[a] = KIND.POSITIVE;
    level[a] = 0;
    charge[a] = 1;
    radius[a] = 0;
    setMass(a, mProton);
    x[a] = plan.px;
    y[a] = plan.py;
    z[a] = plan.pz;
    vx[a] = cvx - (mElectron / M) * ux;
    vy[a] = cvy - (mElectron / M) * uy;
    vz[a] = cvz - (mElectron / M) * uz;

    kind[e] = KIND.NEGATIVE;
    charge[e] = -1;
    radius[e] = 0;
    setMass(e, mElectron);
    x[e] = plan.ex;
    y[e] = plan.ey;
    z[e] = plan.ez;
    vx[e] = cvx + (mProton / M) * ux;
    vy[e] = cvy + (mProton / M) * uy;
    vz[e] = cvz + (mProton / M) * uz;
    ax[e] = ay[e] = az[e] = 0;
    events.ionization++;
    return e;
  }

  function ionize(a, q, plan) {
    setRelativeEnergy(a, q, plan.K);
    const M = mass[a];
    const mElectron = mass[freeSlots[freeSlots.length - 1]];
    const mu = (mElectron * (M - mElectron)) / M;
    // Relative speed for zero pair energy: ½μu² = ke / sqrt(d² + ε²).
    const u = Math.sqrt((2 * electric) / (mu * Math.sqrt(plan.d * plan.d + eps2)));
    const [dx, dy, dz] = randomDirection();
    return split(a, plan, vx[a], vy[a], vz[a], u * dx, u * dy, u * dz);
  }

  // Field ionization (see the header): every atom whose level lies above
  // the saddle point of the field it feels, F = E + v × B, ionizes.
  function fieldIonize() {
    for (let a = 0; a < n && freeSlots.length; a++) {
      if (kind[a] !== KIND.ATOM) continue;
      const fx = fieldE[0] + vy[a] * fieldB[2] - vz[a] * fieldB[1];
      const fy = fieldE[1] + vz[a] * fieldB[0] - vx[a] * fieldB[2];
      const fz = fieldE[2] + vx[a] * fieldB[1] - vy[a] * fieldB[0];
      const F = Math.hypot(fx, fy, fz);
      if (F / eUnit < ionizationField(level[a])) continue;
      fieldIonizeAtom(a, fx / F, fy / F, fz / F, F / eUnit);
    }
  }

  function fieldIonizeAtom(a, fx, fy, fz, fieldAU) {
    const M = mass[a];
    const mElectron = mass[freeSlots[freeSlots.length - 1]];
    const mu = (mElectron * (M - mElectron)) / M;
    // The saddle point: 1/√F Bohr radii down-field (the electron is pushed
    // against F), the proton just behind the centre of mass.
    const d = A0 / Math.sqrt(fieldAU);
    const kp = (mElectron / M) * d;
    const ke = ((M - mElectron) / M) * d;
    const plan = {
      px: x[a] + kp * fx,
      py: y[a] + kp * fy,
      pz: z[a] + kp * fz,
      ex: x[a] - ke * fx,
      ey: y[a] - ke * fy,
      ez: z[a] - ke * fz,
    };
    // Atoms closer to a wall than that wait until they move away from it.
    if (outside(plan.px, plan.py, plan.pz) || outside(plan.ex, plan.ey, plan.ez)) return;
    // Pseudomomentum: M·V + B × (r_p − r_e) stays the same, so pulling the
    // pair apart by s = r_e − r_p changes the centre of mass velocity by
    // B × s / M (zero without a magnetic field).
    const sx = -d * fx;
    const sy = -d * fy;
    const sz = -d * fz;
    const cvx = vx[a] + (fieldB[1] * sz - fieldB[2] * sy) / M;
    const cvy = vy[a] + (fieldB[2] * sx - fieldB[0] * sz) / M;
    const cvz = vz[a] + (fieldB[0] * sy - fieldB[1] * sx) / M;
    const centreGain =
      0.5 * M * (cvx * cvx + cvy * cvy + cvz * cvz - vx[a] * vx[a] - vy[a] * vy[a] - vz[a] * vz[a]);
    const external =
      potentialAt(plan.px, plan.py, plan.pz, a, -1) -
      potentialAt(plan.ex, plan.ey, plan.ez, a, -1) +
      wallSplitGain(a, plan.px, plan.py, plan.pz, plan.ex, plan.ey, plan.ez);
    const pair = -electric / Math.sqrt(d * d + eps2);
    // Energy left for the pair's relative motion; none (in the softened
    // model, or near other charges) means the atom holds on for now.
    const K = atomEnergy(a) - centreGain - pair - external;
    if (K <= 0) return;
    const u = Math.sqrt((2 * K) / mu);
    split(a, plan, cvx, cvy, cvz, -u * fx, -u * fy, -u * fz);
    events.fieldIonization++;
  }

  function outside(px, py, pz) {
    return (
      px < 0 || px > width || py < 0 || py > height || (is3d && depth > 0 && (pz < 0 || pz > depth))
    );
  }

  // Coarse grid for recombination: cell = largest separation of a pair
  // bound below the top level, ke / |E_nmax|.
  const releaseDistance = atomic ? electric / -levelEnergy(nmax || 1) : 0;
  const captureCell = atomic ? Math.max(4, releaseDistance * 1.05) : 1;
  const capCols = Math.max(1, Math.ceil(width / captureCell));
  const capRows = Math.max(1, Math.ceil(height / captureCell));
  const capLayers = boxed3d ? Math.max(1, Math.ceil(depth / captureCell)) : 1;
  const capCount = capCols * capRows * capLayers;
  const capStart = new Int32Array(capCount + 1);
  const capFill = new Int32Array(capCount);
  // The 27 (or 9, flat) capture cells around cell c, for the loops below.
  const capNear = new Int32Array(27);
  function captureNeighbours(c) {
    const cx = c % capCols;
    const cy = ((c / capCols) | 0) % capRows;
    const cz = (c / (capCols * capRows)) | 0;
    let count = 0;
    for (let oz = capLayers > 1 ? -1 : 0; oz <= (capLayers > 1 ? 1 : 0); oz++) {
      const zz = cz + oz;
      if (zz < 0 || zz >= capLayers) continue;
      for (let oy = -1; oy <= 1; oy++) {
        const yy = cy + oy;
        if (yy < 0 || yy >= capRows) continue;
        for (let ox = -1; ox <= 1; ox++) {
          const xx = cx + ox;
          if (xx < 0 || xx >= capCols) continue;
          capNear[count++] = (zz * capRows + yy) * capCols + xx;
        }
      }
    }
    return count;
  }
  const capItems = new Int32Array(n);
  const capOf = new Int32Array(n);

  function buildCaptureGrid() {
    capStart.fill(0);
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) {
        capOf[i] = -1;
        continue;
      }
      const cx = Math.min(capCols - 1, Math.max(0, (x[i] / captureCell) | 0));
      const cy = Math.min(capRows - 1, Math.max(0, (y[i] / captureCell) | 0));
      const cz = capLayers > 1 ? Math.min(capLayers - 1, Math.max(0, (z[i] / captureCell) | 0)) : 0;
      capOf[i] = (cz * capRows + cy) * capCols + cx;
      capStart[capOf[i] + 1]++;
    }
    for (let c = 0; c < capCount; c++) capStart[c + 1] += capStart[c];
    capFill.set(capStart.subarray(0, capCount));
    for (let i = 0; i < n; i++) if (capOf[i] >= 0) capItems[capFill[capOf[i]]++] = i;
  }

  function nearestOther(i, skip) {
    let best = -1;
    let bestD = Infinity;
    const near = captureNeighbours(capOf[i]);
    for (let w = 0; w < near; w++) {
      const nc = capNear[w];
      for (let k = capStart[nc]; k < capStart[nc + 1]; k++) {
        const j = capItems[k];
        if (j === i || j === skip || kind[j] === KIND.HIDDEN) continue;
        const d = (x[j] - x[i]) ** 2 + (y[j] - y[i]) ** 2 + (z[j] - z[i]) ** 2;
        if (d < bestD) {
          bestD = d;
          best = j;
        }
      }
    }
    if (best >= 0) return best;
    for (let tries = 0; tries < 20; tries++) {
      const j = Math.floor(random() * n);
      if (j !== i && j !== skip && kind[j] !== KIND.HIDDEN) return j;
    }
    return -1;
  }

  function recombine() {
    buildCaptureGrid();
    const threshold = levelEnergy(nmax);
    for (let e = 0; e < n; e++) {
      if (kind[e] !== KIND.NEGATIVE) continue;
      let best = -1;
      let bestE = threshold;
      const near = captureNeighbours(capOf[e]);
      for (let w = 0; w < near; w++) {
        const nc = capNear[w];
        for (let k = capStart[nc]; k < capStart[nc + 1]; k++) {
          const p = capItems[k];
          if (kind[p] !== KIND.POSITIVE) continue;
          const dx = x[p] - x[e];
          const dy = y[p] - y[e];
          const dz = z[p] - z[e];
          const E =
            relativeEnergy(e, p) +
            (electric * charge[e] * charge[p]) / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
          if (E <= bestE) {
            bestE = E;
            best = p;
          }
        }
      }
      if (best >= 0) capture(e, best, bestE);
    }
  }

  function capture(e, p, pairEnergy) {
    // Highest level at or below the pair's energy (a softening ε ≥ 2·a0
    // keeps every pair energy ≥ −ke/ε ≥ E_1, so there is always one).
    let m = nmax;
    while (m > 1 && levelEnergy(m) > pairEnergy) m--;
    const M = mass[p] + mass[e];
    const cvx = (mass[p] * vx[p] + mass[e] * vx[e]) / M;
    const cvy = (mass[p] * vy[p] + mass[e] * vy[e]) / M;
    const cvz = (mass[p] * vz[p] + mass[e] * vz[e]) / M;
    if (hasE || hasB) {
      // Only levels below the saddle point of the field the new atom would
      // feel (E + v × B) can hold the electron.
      const fx = fieldE[0] + cvy * fieldB[2] - cvz * fieldB[1];
      const fy = fieldE[1] + cvz * fieldB[0] - cvx * fieldB[2];
      const fz = fieldE[2] + cvx * fieldB[1] - cvy * fieldB[0];
      const top = highestLevelIn(Math.hypot(fx, fy, fz) / eUnit);
      if (top < 1) return;
      m = Math.min(m, top);
    }
    const s1 = randomSub(m);
    const s2 = randomSub(m);
    const external = potentialAt(x[p], y[p], z[p], e, p) - potentialAt(x[e], y[e], z[e], e, p);
    // The new atom's wall energy, at the centre of mass with its size, in
    // place of the two charges'.
    const wallGain =
      wallEnergyAt(
        (mass[p] * x[p] + mass[e] * x[e]) / M,
        (mass[p] * y[p] + mass[e] * y[e]) / M,
        (mass[p] * z[p] + mass[e] * z[e]) / M,
        levelRadius(m),
      ) -
      wallEnergyOf(p) -
      wallEnergyOf(e);
    const released = pairEnergy + external - wallGain - stateEnergy(m, s1, s2);
    const third = nearestOther(p, e);
    if (third < 0) return;

    // Check the third body can absorb (or supply) the energy difference.
    const mu3 = (M * mass[third]) / (M + mass[third]);
    const K3 =
      0.5 * mu3 * ((vx[third] - cvx) ** 2 + (vy[third] - cvy) ** 2 + (vz[third] - cvz) ** 2);
    if (K3 + released < 0) return;

    x[p] = (mass[p] * x[p] + mass[e] * x[e]) / M;
    y[p] = (mass[p] * y[p] + mass[e] * y[e]) / M;
    z[p] = (mass[p] * z[p] + mass[e] * z[e]) / M;
    vx[p] = cvx;
    vy[p] = cvy;
    vz[p] = cvz;
    kind[p] = KIND.ATOM;
    charge[p] = 0;
    setMass(p, M);
    level[p] = m;
    sub1[p] = s1;
    sub2[p] = s2;
    radius[p] = levelRadius(m);
    internalEnergy += stateEnergy(m, s1, s2);
    ax[p] = ay[p] = az[p] = 0;

    kind[e] = KIND.HIDDEN;
    charge[e] = 0;
    vx[e] = vy[e] = vz[e] = ax[e] = ay[e] = az[e] = 0;
    freeSlots.push(e);

    setRelativeEnergy(p, third, K3 + released);
    events.recombination++;
  }

  const sublevelChoices = new Int8Array(2 * (MAX_LEVEL * MAX_LEVEL));

  // ---------------------------------------------------------------- photons

  function createAtomPhotons() {
    // A flat box is a slab as thick as the nuclei's mean spacing.
    let nuclei = 0;
    for (let i = 0; i < n; i++)
      if (kind[i] === KIND.ATOM || (kind[i] === KIND.POSITIVE && atomic)) nuclei++;
    return createPhotons({
      random,
      is3d,
      width,
      height,
      depth,
      slab: Math.sqrt((width * height) / Math.max(1, nuclei)),
    });
  }

  // Einstein's relation: the line l → u absorbs with integrated strength
  // ∫σ dω = (π²c²/ω₀²)·(g_u/g_l)·A_ul over a Lorentzian of width Γ (the decay
  // rates of both levels), so its peak is that times 2/(π·Γ).
  function lineStrength(l, u, omega0, c) {
    return (
      ((Math.PI * Math.PI * c * c) / (omega0 * omega0)) *
      (levelDegeneracy(u) / levelDegeneracy(l)) *
      absorbRates[u][l]
    );
  }
  function lineWidth(l, u) {
    return absorbWidth[u] + absorbWidth[l];
  }
  function peakCrossSection(l, u) {
    const omega0 = (levelEnergy(u) - levelEnergy(l)) / photons.hbar;
    return (lineStrength(l, u, omega0, photons.c) * 2) / (Math.PI * lineWidth(l, u));
  }

  // Atoms by level, rebuilt before the photons move.
  const byLevel = Array.from({ length: MAX_LEVEL + 1 }, () => new Int32Array(n));
  const byLevelCount = new Int32Array(MAX_LEVEL + 1);
  const photonAtoms = {
    x,
    y,
    z,
    list: (l) => byLevel[l],
    size: (l) => byLevelCount[l],
    reach: (l, u) => absorbReach[l]?.[u] ?? 0,
    top: nmax,
    // The lowest level a photon of energy E can ionize (a 1% margin for
    // Doppler shifts), 0 if none.
    ionizableFrom(E) {
      if (!absorbRates || !freeSlots.length) return 0;
      const m = Math.ceil(Math.sqrt(-levelEnergy(1) / (1.01 * E)) - 1e-9);
      return m <= nmax ? Math.max(1, m) : 0;
    },
    ionReach(m, E) {
      const sigma = ionCrossSection(m, Math.max(E / 1.01, -levelEnergy(m)));
      return is3d ? Math.sqrt(sigma / Math.PI) : sigma / (2 * photons.slab);
    },
    ionize: (k, a, b2, test) => photonIonizes(k, a, b2, test),
  };
  // Kramers' photoionization cross-section of level m at photon energy E
  // (zero below the edge): σ = (64π/(3√3))·α·a₀²·m·(I_m/E)³, with α =
  // ke/(ħc) at the light speed in use (so it grows as c is lowered, like
  // every radiative rate here). Within about 20% of hydrogen's exact value
  // near the edge (Kramers leaves out the Gaunt factor).
  function ionCrossSection(m, E) {
    const I = -levelEnergy(m);
    if (E < I) return 0;
    const alpha = electric / (photons.hbar * photons.c);
    const r = I / E;
    return ((64 * Math.PI) / (3 * Math.sqrt(3))) * alpha * A0 * A0 * m * r * r * r;
  }
  // Absorptions since the drawing last asked (see takeAbsorptions).
  let absorptionMarks = [];
  // Photon k crossing atom a at impact parameter² b2: inside its
  // cross-section? With test false, the atom absorbs it.
  const absorbShare = new Float64Array(MAX_LEVEL * MAX_LEVEL);
  function photonMeetsAtom(k, a, b2, test) {
    if (!absorbRates || kind[a] !== KIND.ATOM) return 0;
    // (An atom that changed level earlier in this pass has left its list.)
    if (level[a] === photons.upper[k]) return photonStimulates(k, a, b2, test);
    if (level[a] !== photons.lower[k]) return 0;
    const l = level[a];
    const u = photons.upper[k];
    const E = photons.energy[k];
    const c = photons.speed[k];
    const M = mass[a];
    const ux = photons.kx[k],
      uy = photons.ky[k],
      uz = photons.kz[k];
    const along = vx[a] * ux + vy[a] * uy + vz[a] * uz;
    // The energy the atom would take: Doppler-shifted, less its recoil.
    const G = E - (along * E) / c - (E * E) / (2 * M * c * c);
    const hb = photons.hbar;
    const width = lineWidth(l, u);
    // Allowed upper sublevels (m₁ + m₂ changes by 0 or ±1), equal shares.
    const M2 = sub1[a] + sub2[a];
    // Near a wall the bigger orbit reaches further into the wall's push: that
    // energy shifts the line (it must come from the photon too).
    const wallShift = walls ? wallEnergyAt(x[a], y[a], z[a], levelRadius(u)) - wallEnergyOf(a) : 0;
    const here = atomEnergy(a) - wallShift;
    let count = 0;
    for (let s1 = 1 - u; s1 < u; s1 += 2) {
      for (let s2 = 1 - u; s2 < u; s2 += 2) {
        if (Math.abs(s1 + s2 - M2) > 2) continue;
        sublevelChoices[2 * count] = s1;
        sublevelChoices[2 * count + 1] = s2;
        count++;
      }
    }
    if (!count) return 0;
    let total = 0;
    for (let q = 0; q < count; q++) {
      const Etr = stateEnergy(u, sublevelChoices[2 * q], sublevelChoices[2 * q + 1]) - here;
      const omega0 = Etr / hb;
      const dw = (G - Etr) / hb;
      const L = width / (2 * Math.PI) / (dw * dw + 0.25 * width * width);
      absorbShare[q] = (lineStrength(l, u, omega0, c) * L) / count;
      total += absorbShare[q];
    }
    total *= photons.boost[k];
    const inside = is3d ? Math.PI * b2 < total : b2 < (total / (2 * photons.slab)) ** 2;
    if (test || !inside) return inside ? ABSORBED : 0;
    let pick = random() * (total / photons.boost[k]); // the shares aren't boosted
    let q = 0;
    while (q < count - 1 && pick >= absorbShare[q]) pick -= absorbShare[q++];
    const s1 = sublevelChoices[2 * q];
    const s2 = sublevelChoices[2 * q + 1];
    const Etr = stateEnergy(u, s1, s2) - here;
    const kick = E / (M * c);
    vx[a] += kick * ux;
    vy[a] += kick * uy;
    vz[a] += kick * uz;
    // The wall energy is paid out of the photon (Etr includes it), so it
    // isn't booked as outside work.
    setLevel(a, u, s1, s2, false);
    // What the atom took beyond the level's exact energy (within the line
    // width) is booked with the light.
    radiated += G - Etr;
    events.absorption++;
    // Where it happened, for the drawing: the point of the photon's path
    // nearest the atom, and the atom.
    if (absorptionMarks.length < 256) {
      const t =
        (x[a] - photons.x[k]) * ux + (y[a] - photons.y[k]) * uy + (z[a] - photons.z[k]) * uz;
      absorptionMarks.push({
        x: photons.x[k] + t * ux,
        y: photons.y[k] + t * uy,
        z: photons.z[k] + t * uz,
        atom: a,
        energy: E,
      });
    }
    return ABSORBED;
  }

  // Photon k passing atom a, which is in the line's upper level: stimulated
  // emission, cross-section (g_l/g_u)·σ_abs at the same Lorentzian. The twin
  // flies along the photon; the energy the atom gives (its level drop, plus
  // the wall energy its smaller orbit frees) sets the twin's energy through
  // the exact emission kinematics.
  const twinDirection = new Float64Array(3);
  function photonStimulates(k, a, b2, test) {
    const u = level[a];
    const l = photons.lower[k];
    const E = photons.energy[k];
    const c = photons.speed[k];
    const ux = photons.kx[k],
      uy = photons.ky[k],
      uz = photons.kz[k];
    const along = vx[a] * ux + vy[a] * uy + vz[a] * uz;
    const G = E - (along * E) / c; // the photon's energy in the atom's frame
    const hb = photons.hbar;
    const width = lineWidth(l, u);
    const M2 = sub1[a] + sub2[a];
    const freed = walls ? wallEnergyOf(a) - wallEnergyAt(x[a], y[a], z[a], levelRadius(l)) : 0;
    const here = atomEnergy(a) + freed;
    let count = 0;
    for (let s1 = 1 - l; s1 < l; s1 += 2) {
      for (let s2 = 1 - l; s2 < l; s2 += 2) {
        if (Math.abs(s1 + s2 - M2) > 2) continue;
        sublevelChoices[2 * count] = s1;
        sublevelChoices[2 * count + 1] = s2;
        count++;
      }
    }
    if (!count) return 0;
    const weight = levelDegeneracy(l) / levelDegeneracy(u);
    let total = 0;
    for (let q = 0; q < count; q++) {
      const Etr = here - stateEnergy(l, sublevelChoices[2 * q], sublevelChoices[2 * q + 1]);
      const dw = (G - Etr) / hb;
      const L = width / (2 * Math.PI) / (dw * dw + 0.25 * width * width);
      absorbShare[q] = (weight * lineStrength(l, u, Etr / hb, c) * L) / count;
      total += absorbShare[q];
    }
    total *= photons.boost[k];
    const inside = is3d ? Math.PI * b2 < total : b2 < (total / (2 * photons.slab)) ** 2;
    if (test || !inside) return inside ? STIMULATED : 0;
    let pick = random() * (total / photons.boost[k]); // the shares aren't boosted
    let q = 0;
    while (q < count - 1 && pick >= absorbShare[q]) pick -= absorbShare[q++];
    const s1 = sublevelChoices[2 * q];
    const s2 = sublevelChoices[2 * q + 1];
    const E0 = here - stateEnergy(l, s1, s2);
    emitVelocity[0] = vx[a];
    emitVelocity[1] = vy[a];
    emitVelocity[2] = vz[a];
    twinDirection[0] = ux;
    twinDirection[1] = uy;
    twinDirection[2] = uz;
    if (photons.emit(a, mass[a], emitVelocity, E0, u, l, x[a], y[a], z[a], twinDirection) < 0)
      return 0;
    // The twin is a copy of the photon that stimulated it, energy included;
    // what that differs from what the atom gave (within the line width) is
    // booked with the light, as for absorption. A twin of the beam's light
    // joins the beam (same weight).
    const twin = photons.count - 1;
    radiated -= E - photons.energy[twin];
    photons.setEnergy(twin, E);
    photons.beamWeight[twin] = photons.beamWeight[k];
    vx[a] = emitVelocity[0];
    vy[a] = emitVelocity[1];
    vz[a] = emitVelocity[2];
    // The freed wall energy went into the twin, so it isn't outside work.
    setLevel(a, l, s1, s2, false);
    events.stimulated++;
    return STIMULATED;
  }
  // Photon k crossing atom a above its level's ionization edge: with test
  // false, the atom takes the photon and splits into a proton and a free
  // electron. The photon's momentum goes to the atom; the energy it brings
  // in the atom's frame, G, pays the binding and the rest becomes the pair's
  // relative motion, exactly as a collision's ionization (planIonization).
  function photonIonizes(k, a, b2, test) {
    if (kind[a] !== KIND.ATOM || !freeSlots.length) return 0;
    const m = level[a];
    const E = photons.energy[k];
    const c = photons.speed[k];
    const M = mass[a];
    const ux = photons.kx[k],
      uy = photons.ky[k],
      uz = photons.kz[k];
    const along = vx[a] * ux + vy[a] * uy + vz[a] * uz;
    const G = E - (along * E) / c - (E * E) / (2 * M * c * c);
    const sigma = ionCrossSection(m, G);
    if (!(sigma > 0)) return 0;
    const inside = is3d ? Math.PI * b2 < sigma : b2 < (sigma / (2 * photons.slab)) ** 2;
    if (test || !inside) return inside ? ABSORBED : 0;
    const t = (x[a] - photons.x[k]) * ux + (y[a] - photons.y[k]) * uy + (z[a] - photons.z[k]) * uz;
    const mark = {
      x: photons.x[k] + t * ux,
      y: photons.y[k] + t * uy,
      z: photons.z[k] + t * uz,
      atom: a,
      energy: E,
    };
    if (!ionizeWithLight(a, E, ux, uy, uz, c)) return 0;
    if (absorptionMarks.length < 256) absorptionMarks.push(mark);
    return ABSORBED;
  }
  // Atom a takes a photon of lab energy E flying along (ux, uy, uz) and
  // splits; false (nothing changed) if the photon is below the edge in the
  // atom's frame or the pair can't be placed.
  function ionizeWithLight(a, E, ux, uy, uz, c) {
    const M = mass[a];
    const along = vx[a] * ux + vy[a] * uy + vz[a] * uz;
    const G = E - (along * E) / c - (E * E) / (2 * M * c * c);
    if (!(ionCrossSection(level[a], G) > 0) || !freeSlots.length) return false;
    const plan = planIonization(a);
    if (outside(plan.px, plan.py, plan.pz) || outside(plan.ex, plan.ey, plan.ez)) return false;
    const mElectron = mass[freeSlots[freeSlots.length - 1]];
    const mu = (mElectron * (M - mElectron)) / M;
    // Kinetic energy of the pair's relative motion at the planned distance.
    const K =
      atomEnergy(a) + G + electric / Math.sqrt(plan.d * plan.d + eps2) - plan.externalEnergy;
    if (K <= 0) return false;
    const kick = E / (M * c);
    const cvx = vx[a] + kick * ux;
    const cvy = vy[a] + kick * uy;
    const cvz = vz[a] + kick * uz;
    const u = Math.sqrt((2 * K) / mu) / plan.d;
    split(
      a,
      plan,
      cvx,
      cvy,
      cvz,
      u * (plan.ex - plan.px),
      u * (plan.ey - plan.py),
      u * (plan.ez - plan.pz),
    );
    events.photoionization++;
    return true;
  }

  // Radiative recombination, the reverse of photoionization: a free electron
  // passing a proton is captured into level m and the energy it releases
  // leaves as one photon. Its cross-section follows from Kramers' by the
  // Milne relation (detailed balance with photoionization, so the two
  // settle into Saha's balance in light at the gas's temperature):
  // σ_rec,m = g_m·(hν)²/(2μc²ε)·σ_ion,m(hν), hν = ε + I_m, for a pair with
  // energy ε > 0 (relative speed far away v, ½μv² = ε). Each step every
  // electron is captured by one of the protons near it with probability
  // Σ σ_rec·v·h / V (V the volume searched: the local proton density).
  const recombineOdds = new Float64Array(MAX_LEVEL + 1);
  function radiativeRecombine(h) {
    const c = photons.c;
    const top = nmax;
    for (let e = 0; e < n; e++) {
      if (kind[e] !== KIND.NEGATIVE || capOf[e] < 0) continue;
      const near = captureNeighbours(capOf[e]);
      let volume = 0;
      for (let w = 0; w < near; w++) volume += captureCellVolume(capNear[w]);
      let total = 0;
      let draw = random();
      let chosen = -1;
      let chosenEnergy = 0;
      for (let w = 0; w < near && chosen < 0; w++) {
        const nc = capNear[w];
        for (let q = capStart[nc]; q < capStart[nc + 1]; q++) {
          const p = capItems[q];
          if (kind[p] !== KIND.POSITIVE) continue;
          const dx = x[p] - x[e];
          const dy = y[p] - y[e];
          const dz = z[p] - z[e];
          const eps =
            relativeEnergy(e, p) +
            (electric * charge[e] * charge[p]) / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
          if (eps <= 0) continue;
          const mu = (mass[e] * mass[p]) / (mass[e] + mass[p]);
          const v = Math.sqrt((2 * eps) / mu);
          let sum = 0;
          for (let m = 1; m <= top; m++) sum += recombinationCrossSection(m, eps, mu, c);
          const odds = (sum * v * h) / volume;
          total += odds;
          if (draw < odds) {
            chosen = p;
            chosenEnergy = eps;
            break;
          }
          draw -= odds;
        }
      }
      if (chosen < 0) continue;
      const mu = (mass[e] * mass[chosen]) / (mass[e] + mass[chosen]);
      let sum = 0;
      for (let m = 1; m <= top; m++) {
        recombineOdds[m] = recombinationCrossSection(m, chosenEnergy, mu, c);
        sum += recombineOdds[m];
      }
      let pick = random() * sum;
      let m = 1;
      while (m < top && pick >= recombineOdds[m]) pick -= recombineOdds[m++];
      captureWithPhoton(e, chosen, m);
    }
  }
  function recombinationCrossSection(m, eps, mu, c) {
    const I = -levelEnergy(m);
    const hv = eps + I;
    // Stimulated by the walls' light: × (1 + n̄(hν)).
    const stimulated = bathFill > 0 && wallKT > 0 ? 1 + bathFill * occupation(hv, wallKT) : 1;
    return (
      ((stimulated * levelDegeneracy(m) * hv * hv) / (2 * mu * c * c * eps)) *
      ionCrossSection(m, hv)
    );
  }
  // Volume of capture cell c inside the box (a flat box: its area times the
  // photons' slab thickness).
  function captureCellVolume(c) {
    const cx = c % capCols;
    const cy = ((c / capCols) | 0) % capRows;
    const cz = (c / (capCols * capRows)) | 0;
    const wx = Math.min(width, (cx + 1) * captureCell) - cx * captureCell;
    const wy = Math.min(height, (cy + 1) * captureCell) - cy * captureCell;
    if (!boxed3d) return wx * wy * photons.slab;
    const wz = capLayers > 1 ? Math.min(depth, (cz + 1) * captureCell) - cz * captureCell : depth;
    return wx * wy * wz;
  }
  // Electron e and proton p become an atom in level m at their centre of
  // mass; everything the pair had beyond the new state's energy (with the
  // other charges' and the walls' energy, as in capture) leaves as a photon.
  function captureWithPhoton(e, p, m) {
    const M = mass[p] + mass[e];
    const cvx = (mass[p] * vx[p] + mass[e] * vx[e]) / M;
    const cvy = (mass[p] * vy[p] + mass[e] * vy[e]) / M;
    const cvz = (mass[p] * vz[p] + mass[e] * vz[e]) / M;
    if (hasE || hasB) {
      const fx = fieldE[0] + cvy * fieldB[2] - cvz * fieldB[1];
      const fy = fieldE[1] + cvz * fieldB[0] - cvx * fieldB[2];
      const fz = fieldE[2] + cvx * fieldB[1] - cvy * fieldB[0];
      if (m > highestLevelIn(Math.hypot(fx, fy, fz) / eUnit)) return;
    }
    const dx = x[p] - x[e];
    const dy = y[p] - y[e];
    const dz = z[p] - z[e];
    const pairEnergy =
      relativeEnergy(e, p) +
      (electric * charge[e] * charge[p]) / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
    const s1 = randomSub(m);
    const s2 = randomSub(m);
    const external = potentialAt(x[p], y[p], z[p], e, p) - potentialAt(x[e], y[e], z[e], e, p);
    const cx = (mass[p] * x[p] + mass[e] * x[e]) / M;
    const cy = (mass[p] * y[p] + mass[e] * y[e]) / M;
    const cz = (mass[p] * z[p] + mass[e] * z[e]) / M;
    const wallGain = wallEnergyAt(cx, cy, cz, levelRadius(m)) - wallEnergyOf(p) - wallEnergyOf(e);
    const released = pairEnergy + external - wallGain - stateEnergy(m, s1, s2);
    if (!(released > 0) || photons.count >= photons.CAPACITY) return;

    x[p] = cx;
    y[p] = cy;
    z[p] = cz;
    kind[p] = KIND.ATOM;
    charge[p] = 0;
    setMass(p, M);
    level[p] = m;
    sub1[p] = s1;
    sub2[p] = s2;
    radius[p] = levelRadius(m);
    internalEnergy += stateEnergy(m, s1, s2);
    ax[p] = ay[p] = az[p] = 0;
    kind[e] = KIND.HIDDEN;
    charge[e] = 0;
    vx[e] = vy[e] = vz[e] = ax[e] = ay[e] = az[e] = 0;
    freeSlots.push(e);

    // The photon, tagged with a line it could still be absorbed in (as the
    // walls' photons are).
    const lu = lineFor(released);
    emitVelocity[0] = cvx;
    emitVelocity[1] = cvy;
    emitVelocity[2] = cvz;
    photons.emit(
      p,
      M,
      emitVelocity,
      released,
      lu ? lu[1] : 0,
      lu ? lu[0] : 0,
      cx,
      cy,
      cz,
      null,
      lu ? lu[2] : 1,
    );
    vx[p] = emitVelocity[0];
    vy[p] = emitVelocity[1];
    vz[p] = emitVelocity[2];
    events.recombination++;
    events.radiativeRecombination++;
  }

  // ------------------------------------------------- the walls' thermal light
  //
  // Hot walls fill the box with their thermal light, held as a Planck field
  // rather than as photons: a fraction φ of a black body's radiation at the
  // walls' temperature (its spectrum always the walls' current one). The
  // walls feed it at their absorptivity A, so φ → 1 at the rate a box fills,
  // A·(c/4)·area/volume (A·(c/π)·perimeter/area in a flat box), whatever
  // the walls are made of (Kirchhoff); a mirror box (A = 0) keeps what it
  // holds, walls at 0 K hold none. In it every atom, at the exact rates
  // (Einstein's, with n̄ = φ/(e^(ΔE/kT) − 1) photons per mode at the line):
  //   absorbs l → u at (g_u/g_l)·A_ul·n̄, the atom taking the photon's
  //     energy and momentum from a random direction;
  //   is stimulated u → l at A_ul·n̄, the twin flying off as a photon;
  //   is ionized from level m at ∫ c·σ_m(E)·n(E) dE (Kramers' σ, Planck's
  //     photon density n(E)), the photon's energy drawn from that integrand;
  // and radiative recombination is stimulated by the factor 1 + n̄(hν).
  // The light's energy, φ times Planck's energy density times the volume, is
  // part of the total; whatever it gains or gives to the atoms comes from
  // the walls (booked as their outside work, and in the walls' spectrum). The
  // atoms' own photons fly on top of it and don't change it.
  let bathFill = 0;
  let bathEnergy = 0;
  let bathKey = "";
  const bathUp = Array.from({ length: MAX_LEVEL + 1 }, () => new Float64Array(MAX_LEVEL + 1));
  const bathDown = Array.from({ length: MAX_LEVEL + 1 }, () => new Float64Array(MAX_LEVEL + 1));
  const bathIonize = new Float64Array(MAX_LEVEL + 1);
  const occupation = (E, kT) => (kT > 0 ? 1 / Math.expm1(E / kT) : 0);
  // Exponential integral E₁(x), x > 0 (series below 1, Abramowitz & Stegun
  // 5.1.56 above).
  function expIntegral(x) {
    if (x < 1) {
      let sum = 0;
      let term = 1;
      for (let k = 1; k < 30; k++) {
        term *= -x / k;
        sum += term / k;
      }
      return -0.5772156649 - Math.log(x) - sum;
    }
    return (
      (Math.exp(-x) / x) * ((x * x + 2.334733 * x + 0.250621) / (x * x + 3.330657 * x + 1.681534))
    );
  }
  function bathRates() {
    const key = `${wallKT}|${photons.c}|${absorbRates === rates}`;
    if (key === bathKey) return;
    bathKey = key;
    const kT = wallKT;
    const hb = photons.hbar;
    const c = photons.c;
    for (let u = 2; u <= nmax; u++) {
      for (let l = 1; l < u; l++) {
        const nbar = occupation(levelEnergy(u) - levelEnergy(l), kT);
        bathDown[u][l] = absorbRates[u][l] * nbar;
        bathUp[l][u] = (levelDegeneracy(u) / levelDegeneracy(l)) * absorbRates[u][l] * nbar;
      }
    }
    // ∫ dx / (x·(eˣ − 1)) from x₀ = I/kT: Σ_j E₁(j·x₀).
    for (let m = 1; m <= nmax; m++) {
      const I = -levelEnergy(m);
      if (!(kT > 0)) {
        bathIonize[m] = 0;
        continue;
      }
      const x0 = I / kT;
      let J = 0;
      const terms = Math.min(200000, Math.ceil(40 / x0) + 1);
      for (let j = 1; j <= terms; j++) J += expIntegral(j * x0);
      bathIonize[m] =
        (ionCrossSection(m, I) * I * I * I * J) / (Math.PI * Math.PI * hb ** 3 * c * c);
    }
  }
  function bathVolume() {
    return boxed3d ? width * height * depth : width * height * photons.slab;
  }
  function bathFillRate() {
    const c = photons.c;
    if (boxed3d)
      return (
        (wallAbsorption * c * 2 * (width * height + height * depth + width * depth)) /
        (4 * width * height * depth)
      );
    return (wallAbsorption * c * 2 * (width + height)) / (Math.PI * width * height);
  }
  // Black-body energy density (π²/15)·(kT)⁴/(ħc)³.
  function planckEnergyDensity(kT) {
    return (((Math.PI * Math.PI) / 15) * kT ** 4) / (photons.hbar * photons.c) ** 3;
  }
  const bathDirection = new Float64Array(3);
  function randomBathDirection() {
    if (is3d) {
      const dz = 2 * random() - 1;
      const phi = 2 * Math.PI * random();
      const r = Math.sqrt(1 - dz * dz);
      bathDirection[0] = r * Math.cos(phi);
      bathDirection[1] = r * Math.sin(phi);
      bathDirection[2] = dz;
    } else {
      const phi = 2 * Math.PI * random();
      bathDirection[0] = Math.cos(phi);
      bathDirection[1] = Math.sin(phi);
      bathDirection[2] = 0;
    }
    return bathDirection;
  }
  function bathMark(a, E) {
    if (absorptionMarks.length < 256)
      absorptionMarks.push({ x: x[a], y: y[a], z: z[a], atom: a, energy: E });
  }
  function bathe(h) {
    // The light's fill, and its energy, booked against the walls.
    if (wallAbsorption > 0) {
      const target = wallKT > 0 ? 1 : 0;
      bathFill += (target - bathFill) * (1 - Math.exp(-bathFillRate() * h));
    }
    const U = wallKT > 0 ? bathFill * planckEnergyDensity(wallKT) * bathVolume() : 0;
    outsideWork -= U - bathEnergy;
    bathEnergy = U;
    if (!(wallKT > 0) || !(bathFill > 0)) return;
    bathRates();
    const phi = bathFill;
    const c = photons.c;
    for (let a = 0; a < n; a++) {
      if (kind[a] !== KIND.ATOM) continue;
      const l = level[a];
      let total = phi * bathIonize[l];
      for (let u = l + 1; u <= nmax; u++) total += phi * bathUp[l][u];
      for (let m = 1; m < l; m++) total += phi * bathDown[l][m];
      if (!(total > 0) || random() >= 1 - Math.exp(-total * h)) continue;
      let pick = random() * total;
      if (pick < phi * bathIonize[l]) {
        bathIonizeAtom(a, l, c);
        continue;
      }
      pick -= phi * bathIonize[l];
      let done = false;
      for (let u = l + 1; u <= nmax && !done; u++) {
        if (pick < phi * bathUp[l][u]) {
          bathAbsorb(a, u, c);
          done = true;
        } else pick -= phi * bathUp[l][u];
      }
      for (let m = 1; m < l && !done; m++) {
        if (pick < phi * bathDown[l][m] || m === l - 1) {
          bathStimulate(a, m);
          done = true;
        } else pick -= phi * bathDown[l][m];
      }
    }
  }
  // Pick an allowed sublevel of level m for an atom now in sublevels with
  // m₁ + m₂ = M2 (it changes by 0 or ±1); false if there is none.
  const bathSub = [0, 0];
  function allowedSublevel(m, M2) {
    let count = 0;
    for (let s1 = 1 - m; s1 < m; s1 += 2) {
      for (let s2 = 1 - m; s2 < m; s2 += 2) {
        if (Math.abs(s1 + s2 - M2) > 2) continue;
        sublevelChoices[2 * count] = s1;
        sublevelChoices[2 * count + 1] = s2;
        count++;
      }
    }
    if (!count) return false;
    const q = Math.floor(random() * count);
    bathSub[0] = sublevelChoices[2 * q];
    bathSub[1] = sublevelChoices[2 * q + 1];
    return true;
  }
  function bathAbsorb(a, u, c) {
    if (!allowedSublevel(u, sub1[a] + sub2[a])) return;
    const [s1, s2] = bathSub;
    // An atom too close to a wall to fit the bigger orbit doesn't absorb:
    // the orbit would swell into the wall's steep push. (A small push is
    // paid out of the photon, as for line photons.)
    const wallShift = walls ? wallEnergyAt(x[a], y[a], z[a], levelRadius(u)) - wallEnergyOf(a) : 0;
    const gap = levelEnergy(u) - levelEnergy(level[a]);
    if (wallShift > 0.01 * gap) return;
    const Etr = stateEnergy(u, s1, s2) - atomEnergy(a) + wallShift;
    if (!(Etr > 0)) return;
    const M = mass[a];
    const d = randomBathDirection();
    // The lab energy E that gives the atom exactly Etr:
    // E − u·E/c − E²/(2Mc²) = Etr.
    const b = 1 - (vx[a] * d[0] + vy[a] * d[1] + vz[a] * d[2]) / c;
    const disc = b * b - (2 * Etr) / (M * c * c);
    if (disc < 0) return;
    const E = (2 * Etr) / (b + Math.sqrt(disc));
    const kick = E / (M * c);
    vx[a] += kick * d[0];
    vy[a] += kick * d[1];
    vz[a] += kick * d[2];
    setLevel(a, u, s1, s2, false);
    outsideWork -= E;
    recordPhoton(E, -E);
    events.wallLight++;
    bathMark(a, E);
  }
  function bathStimulate(a, m) {
    const nl = level[a];
    if (!allowedSublevel(m, sub1[a] + sub2[a])) return;
    const [s1, s2] = bathSub;
    const E0 = atomEnergy(a) - stateEnergy(m, s1, s2);
    if (!(E0 > 0)) return;
    emitVelocity[0] = vx[a];
    emitVelocity[1] = vy[a];
    emitVelocity[2] = vz[a];
    if (photons.emit(a, mass[a], emitVelocity, E0, nl, m, x[a], y[a], z[a]) < 0) return;
    vx[a] = emitVelocity[0];
    vy[a] = emitVelocity[1];
    vz[a] = emitVelocity[2];
    setLevel(a, m, s1, s2);
    events.stimulated++;
  }
  // A photon from the light's ionizing part: energy x·kT with x ≥ I/kT
  // weighted by σ·n ∝ 1/(x·(eˣ − 1)), drawn by rejection from e^(−(x − x₀)).
  function bathIonizeAtom(a, m, c) {
    const kT = wallKT;
    const x0 = -levelEnergy(m) / kT;
    const norm = x0 * -Math.expm1(-x0);
    let xs = x0;
    for (let tries = 0; tries < 100; tries++) {
      xs = x0 - Math.log(1 - random());
      if (random() < norm / (xs * -Math.expm1(-xs))) break;
    }
    const E = xs * kT;
    const d = randomBathDirection();
    if (!ionizeWithLight(a, E, d[0], d[1], d[2], c)) return;
    outsideWork -= E;
    recordPhoton(E, -E);
    bathMark(a, E);
  }

  // ---------------------------------------------------- the white beam
  //
  // White light from a lamp outside the box shines in through the left side
  // (x = 0), straight along +x, in a beam through the middle; a
  // spectrometer outside the right side records what comes out. The lamp's
  // spectrum is flat in log energy from 0.3 to 15 eV. A white beam puts few
  // photons into each narrow line, so its photons are drawn half from that
  // flat spectrum and half within ±2% of the lines, each with the weight
  // (true ÷ drawn probability) the spectrometer counts it with: the ratio of
  // what comes out to what went in, bin by bin, is the gas's transmission,
  // unbiased. The beam's energy comes from outside and goes back out (booked
  // as outside work), except what the gas keeps. Stimulated twins of beam
  // photons join the beam. Light the atoms re-emit isn't counted: almost
  // none of it heads along the beam.
  const SPECTROMETER_BINS = 300;
  const SPECTROMETER_MIN_EV = 0.3;
  const SPECTROMETER_MAX_EV = 15;
  const LINE_SPREAD = 0.02;
  const logSpan = Math.log(SPECTROMETER_MAX_EV / SPECTROMETER_MIN_EV);
  const spectrometer = {
    incident: new Float64Array(SPECTROMETER_BINS),
    transmitted: new Float64Array(SPECTROMETER_BINS),
    minEV: SPECTROMETER_MIN_EV,
    maxEV: SPECTROMETER_MAX_EV,
  };
  let beamRate = 0;
  let beamCarry = 0;
  // The beam's cross-section: the middle quarter of the side's height (and
  // depth), so it reads as a beam crossing the box.
  const beamBand = {
    y0: 0.375 * height,
    y1: 0.625 * height,
    z0: boxed3d ? 0.375 * depth : 0,
    z1: boxed3d ? 0.625 * depth : 0,
  };
  function spectrometerBin(E) {
    const ev = toEV(E);
    const b = Math.floor((Math.log(ev / SPECTROMETER_MIN_EV) / logSpan) * SPECTROMETER_BINS);
    return b >= 0 && b < SPECTROMETER_BINS ? b : -1;
  }
  // The lines' energies (Ry) within the lamp's range.
  const beamLines = [];
  for (let l = 1; l < nmax; l++) {
    for (let u = l + 1; u <= nmax; u++) {
      const E = levelEnergy(u) - levelEnergy(l);
      const ev = toEV(E);
      if (ev > SPECTROMETER_MIN_EV && ev < SPECTROMETER_MAX_EV) beamLines.push(Math.log(E));
    }
  }
  function setBeam(rate) {
    const on = rate > 0;
    if (on && !(beamRate > 0)) {
      spectrometer.incident.fill(0);
      spectrometer.transmitted.fill(0);
    }
    beamRate = on ? rate : 0;
  }
  setBeam(beam);
  function gaussianSample() {
    return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  }
  function shine(h) {
    beamCarry += beamRate * h;
    const lnMin = Math.log(SPECTROMETER_MIN_EV / toEV(1));
    while (beamCarry >= 1) {
      beamCarry -= 1;
      let lnE;
      if (!beamLines.length || random() < 0.5) lnE = lnMin + random() * logSpan;
      else {
        const j = Math.floor(random() * beamLines.length);
        lnE = beamLines[j] + LINE_SPREAD * gaussianSample();
        if (lnE < lnMin || lnE > lnMin + logSpan) continue;
      }
      // Drawn probability (per ln E) against the lamp's flat 1/span.
      let lines = 0;
      for (const L of beamLines) lines += Math.exp(-0.5 * ((lnE - L) / LINE_SPREAD) ** 2);
      const drawn =
        (beamLines.length ? 0.5 : 1) / logSpan +
        (beamLines.length
          ? (0.5 * lines) / (beamLines.length * LINE_SPREAD * Math.sqrt(2 * Math.PI))
          : 0);
      const weight = 1 / logSpan / drawn;
      const E = Math.exp(lnE);
      const lu = lineFor(E);
      const py = beamBand.y0 + random() * (beamBand.y1 - beamBand.y0);
      const pz = boxed3d ? beamBand.z0 + random() * (beamBand.z1 - beamBand.z0) : 0;
      if (
        !photons.inject(
          1e-9,
          py,
          pz,
          1,
          0,
          0,
          E,
          lu ? lu[0] : 0,
          lu ? lu[1] : 0,
          lu ? lu[2] : 1,
          weight,
        )
      )
        return;
      outsideWork -= E;
    }
  }
  // As each beam photon's trip ends, count the light the lamp sent (so
  // what went in and what came out are counted at the same moments, and the
  // delay of crossing the box doesn't bias their ratio).
  function beamPhotonEnds(k) {
    const b = spectrometerBin(photons.energy[k]);
    if (b >= 0) spectrometer.incident[b] += photons.beamSent[k];
  }
  // The spectrometer forgets slowly (time constant 400 frames), so it shows
  // the gas as it is now.
  function fadeSpectrometer(dt) {
    const f = Math.exp(-dt / 400);
    for (let b = 0; b < SPECTROMETER_BINS; b++) {
      spectrometer.incident[b] *= f;
      spectrometer.transmitted[b] *= f;
    }
  }

  // The walls take photon k: its energy leaves as radiation.
  function photonEscapes(k) {
    const E = photons.energy[k];
    const w = photons.beamWeight[k];
    if (w > 0) {
      // The beam's light just passes through: it goes back out (booked as
      // the source's outside work), and what leaves by the far side is the
      // spectrometer's.
      outsideWork += E;
      if (photons.x[k] > width) {
        const b = spectrometerBin(E);
        if (b >= 0) spectrometer.transmitted[b] += w;
      }
      return;
    }
    radiated += E;
    recordPhoton(E, E);
    if (shiftRange > 0 && photons.lower[k] > 0) {
      const u = photons.upper[k];
      const l = photons.lower[k];
      const shift = E - (levelEnergy(u) - levelEnergy(l));
      const bin = Math.round(((shift / shiftRange + 1) / 2) * (SHIFT_BINS - 1));
      if (bin >= 0 && bin < SHIFT_BINS) lineShifts[bin] += toEV(E);
    }
  }
  function movePhotons(dt) {
    byLevelCount.fill(0);
    for (let a = 0; a < n; a++) {
      if (kind[a] !== KIND.ATOM) continue;
      const l = level[a];
      byLevel[l][byLevelCount[l]++] = a;
    }
    photons.step(dt, photonAtoms, photonMeetsAtom, photonEscapes);
  }
  // A wall photon of energy E meets every line. It carries one, picked with
  // odds in proportion to each line's cross-section at E (at rest, summed
  // over absorption by its lower level), and a boost, the sum over lines ÷
  // the picked line's, that its cross-section is multiplied by: then on
  // average each line takes it at exactly its own rate. Lines more than
  // 50 widths off are left out (under 1/10,000 of their peak); null when no
  // line is that near.
  const linePick = [0, 0, 1];
  const lineOdds = new Float64Array(MAX_LEVEL * MAX_LEVEL);
  function lineFor(E) {
    if (!absorbRates) return null;
    const hb = photons.hbar;
    let total = 0;
    let q = 0;
    for (let l = 1; l < nmax; l++) {
      for (let u = l + 1; u <= nmax; u++, q++) {
        const dE = levelEnergy(u) - levelEnergy(l);
        const width = lineWidth(l, u);
        const dw = (E - dE) / hb;
        lineOdds[q] =
          Math.abs(dw) > 50 * width
            ? 0
            : (lineStrength(l, u, dE / hb, photons.c) * width) /
              (2 * Math.PI) /
              (dw * dw + 0.25 * width * width);
        total += lineOdds[q];
      }
    }
    if (!(total > 0)) return null;
    let pick = random() * total;
    q = 0;
    for (let l = 1; l < nmax; l++) {
      for (let u = l + 1; u <= nmax; u++, q++) {
        if (pick < lineOdds[q] || (l === nmax - 1 && u === nmax)) {
          linePick[0] = l;
          linePick[1] = u;
          linePick[2] = lineOdds[q] > 0 ? total / lineOdds[q] : 1;
          return linePick;
        }
        pick -= lineOdds[q];
      }
    }
    return null;
  }
  // The walls send a photon of energy E: it comes out of their heat, booked
  // as negative radiation (a negative bar in the walls' spectrum).
  const emitVelocity = new Float64Array(3);
  function spontaneousEmission(dt) {
    for (let a = 0; a < n; a++) {
      if (kind[a] !== KIND.ATOM || level[a] < 2) continue;
      const nl = level[a];
      if (random() >= 1 - Math.exp(-decayTotal[nl] * dt)) continue;
      // Lower level, by the rates, among those that can take the photon:
      // m₁ + m₂ changes by 0 or ±1, so a state with |m₁ + m₂| = M needs a
      // level m ≥ M (high-M states cascade down one step at a time).
      const M2 = sub1[a] + sub2[a];
      const lowest = Math.max(1, Math.abs(M2) / 2);
      let allowed = 0;
      for (let k = lowest; k < nl; k++) allowed += rates[nl][k];
      let pick = random() * allowed;
      let m = lowest;
      while (m < nl - 1 && pick >= rates[nl][m]) pick -= rates[nl][m++];
      // Final sublevel: any with m₁ + m₂ changed by 0 or ±1.
      let count = 0;
      for (let s1 = 1 - m; s1 < m; s1 += 2) {
        for (let s2 = 1 - m; s2 < m; s2 += 2) {
          if (Math.abs(s1 + s2 - M2) > 2) continue;
          sublevelChoices[2 * count] = s1;
          sublevelChoices[2 * count + 1] = s2;
          count++;
        }
      }
      const c = count ? Math.floor(random() * count) : 0;
      const s1 = count ? sublevelChoices[2 * c] : randomSub(m);
      const s2 = count ? sublevelChoices[2 * c + 1] : randomSub(m);
      const photon = atomEnergy(a) - stateEnergy(m, s1, s2);
      // The photon flies off (Doppler-shifted, the atom recoiling); when
      // the photons are full it leaves at once.
      emitVelocity[0] = vx[a];
      emitVelocity[1] = vy[a];
      emitVelocity[2] = vz[a];
      const sent = photons
        ? photons.emit(a, mass[a], emitVelocity, photon, nl, m, x[a], y[a], z[a])
        : -1;
      if (sent >= 0) {
        vx[a] = emitVelocity[0];
        vy[a] = emitVelocity[1];
        vz[a] = emitVelocity[2];
      } else {
        radiated += photon;
        recordPhoton(photon, photon);
        if (shiftRange > 0) {
          const shift = photon - (levelEnergy(nl) - levelEnergy(m));
          const bin = Math.round(((shift / shiftRange + 1) / 2) * (SHIFT_BINS - 1));
          if (bin >= 0 && bin < SHIFT_BINS) lineShifts[bin] += toEV(photon);
        }
      }
      setLevel(a, m, s1, s2);
      events.emission++;
    }
  }

  // ---------------------------------------------------------------- contacts

  // The backstop of the soft walls: anything that reached a wall itself
  // (more than 1000 Ry against it) is reflected there. The jump in its wall
  // energy is booked as outside work.
  function bounceOffWalls() {
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      const r = radius[i];
      const hiX = width - r;
      const hiY = height - r;
      const through =
        x[i] < r ||
        x[i] > hiX ||
        y[i] < r ||
        y[i] > hiY ||
        (boxed3d && (z[i] < r || z[i] > depth - r));
      if (!through) continue;
      withWallJump(i, -1, () => reflect(i, r, hiX, hiY));
    }
  }
  function reflect(i, r, hiX, hiY) {
    if (x[i] < r) {
      x[i] = Math.min(hiX, 2 * r - x[i]);
      vx[i] = Math.abs(vx[i]);
    } else if (x[i] > hiX) {
      x[i] = Math.max(r, 2 * hiX - x[i]);
      vx[i] = -Math.abs(vx[i]);
    }
    if (y[i] < r) {
      y[i] = Math.min(hiY, 2 * r - y[i]);
      vy[i] = Math.abs(vy[i]);
    } else if (y[i] > hiY) {
      y[i] = Math.max(r, 2 * hiY - y[i]);
      vy[i] = -Math.abs(vy[i]);
    }
    if (!boxed3d) return;
    const hiZ = depth - r;
    if (z[i] < r) {
      z[i] = Math.min(hiZ, 2 * r - z[i]);
      vz[i] = Math.abs(vz[i]);
    } else if (z[i] > hiZ) {
      z[i] = Math.max(r, 2 * hiZ - z[i]);
      vz[i] = -Math.abs(vz[i]);
    }
  }

  function buildGrid(h) {
    cellStart.fill(0);
    gridCount = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) {
        cellOf[i] = -1;
        continue;
      }
      reach[i] = radius[i] + Math.hypot(vx[i], vy[i], vz[i]) * h;
      const cx = Math.min(cols - 1, Math.max(0, (x[i] / cellSize) | 0));
      const cy = Math.min(rows - 1, Math.max(0, (y[i] / cellSize) | 0));
      const cz = layers > 1 ? Math.min(layers - 1, Math.max(0, (z[i] / cellSize) | 0)) : 0;
      cellOf[i] = (cz * rows + cy) * cols + cx;
      cellStart[cellOf[i] + 1]++;
      gridCount++;
    }
    for (let c = 0; c < cellCount; c++) cellStart[c + 1] += cellStart[c];
    cellFill.set(cellStart.subarray(0, cellCount));
    for (let i = 0; i < n; i++) if (cellOf[i] >= 0) cellItems[cellFill[cellOf[i]]++] = i;
  }

  function move(i, dt) {
    x[i] += vx[i] * dt;
    y[i] += vy[i] * dt;
    z[i] += vz[i] * dt;
  }

  // Exact contact: find when the pair touched during the last h (straight
  // lines within the substep), rewind both to that instant, collide, then
  // replay the remaining time with the new velocities.
  function resolvePair(i, j, h) {
    const contact = radius[i] + radius[j];
    if (contact <= 0) return;
    if (atomic && kind[i] !== KIND.ATOM && kind[j] !== KIND.ATOM) return;
    const ux = vx[j] - vx[i];
    const uy = vy[j] - vy[i];
    const uz = vz[j] - vz[i];
    const d0x = x[j] - x[i] - ux * h;
    const d0y = y[j] - y[i] - uy * h;
    const d0z = z[j] - z[i] - uz * h;
    const b = d0x * ux + d0y * uy + d0z * uz;
    if (b >= 0) return; // not approaching
    const c0 = d0x * d0x + d0y * d0y + d0z * d0z - contact * contact;
    let t = 0;
    if (c0 > 0) {
      const a = ux * ux + uy * uy + uz * uz;
      const disc = b * b - a * c0;
      if (disc < 0) return;
      t = (-b - Math.sqrt(disc)) / a;
      if (t > h) return;
    }
    const tau = h - t;
    move(i, -tau);
    move(j, -tau);
    if (stars) {
      mergeStars(i, j, driftClock + h - tau);
      move(i, tau);
      return;
    }

    let freed = -1;
    if (atomic) freed = atomContact(i, j);

    let nx = x[j] - x[i];
    let ny = y[j] - y[i];
    let nz = z[j] - z[i];
    const d = Math.hypot(nx, ny, nz) || 1e-12;
    nx /= d;
    ny /= d;
    nz /= d;
    const vn = (vx[j] - vx[i]) * nx + (vy[j] - vy[i]) * ny + (vz[j] - vz[i]) * nz;
    // (No bounce if the atom just ionized into two point charges.)
    if (vn < 0 && radius[i] + radius[j] > 0) {
      const wi = invMass[i];
      const wj = invMass[j];
      // Elastic (e = 1) for charges; grains keep a fraction e of the
      // approach speed, and the lost energy, ½·μ·vn²·(1 − e²), is heat.
      const e = restitution ?? 1;
      const impulse = (-(1 + e) * vn) / (wi + wj);
      if (e < 1) {
        const loss = (0.5 * vn * vn * (1 - e * e)) / (wi + wj);
        heat += loss;
        internalEnergy += loss;
      }
      vx[i] -= impulse * wi * nx;
      vy[i] -= impulse * wi * ny;
      vz[i] -= impulse * wi * nz;
      vx[j] += impulse * wj * nx;
      vy[j] += impulse * wj * ny;
      vz[j] += impulse * wj * nz;
    }
    move(i, tau);
    move(j, tau);
    if (freed >= 0) move(freed, tau);
  }

  function visitPairs(i, ring, h, smallOnly) {
    const c = cellOf[i];
    const cx = c % cols;
    const cy = ((c / cols) | 0) % rows;
    const cz = (c / (cols * rows)) | 0;
    const ringZ = layers > 1 ? ring : 0;
    for (let oz = -ringZ; oz <= ringZ; oz++) {
      const zz = cz + oz;
      if (zz < 0 || zz >= layers) continue;
      for (let oy = -ring; oy <= ring; oy++) {
        const yy = cy + oy;
        if (yy < 0 || yy >= rows) continue;
        for (let ox = -ring; ox <= ring; ox++) {
          const xx = cx + ox;
          if (xx < 0 || xx >= cols) continue;
          const nc = (zz * rows + yy) * cols + xx;
          for (let k = cellStart[nc]; k < cellStart[nc + 1]; k++) {
            const j = cellItems[k];
            if (j === i || kind[j] === KIND.HIDDEN) continue;
            const jSmall = reach[j] <= cellSize / 2;
            // Each pair once: small–small from the lower index, any pair
            // with a large particle from the large one (lower index if both
            // large).
            if (smallOnly ? !jSmall || j < i : !jSmall && j < i) continue;
            resolvePair(i, j, h);
            if (kind[i] === KIND.HIDDEN) return;
            // A merger can grow particle i beyond the ring searched so far;
            // remaining contacts are picked up in the next substep.
          }
        }
      }
    }
  }

  // Grains (all the same size, packed in 3D): a hashed 3D grid, so a grain
  // only checks the grains in the 27 cells around it, not every grain
  // stacked above and below it. Cells are at least twice a grain's reach
  // within a substep (cellSize), so touching pairs are always neighbours.
  const G_TABLE = 1 << 16;
  const gHead = new Int32Array(G_TABLE);
  const gNext = new Int32Array(n);
  const gStamp = new Int32Array(G_TABLE);
  const gCell = new Int32Array(3 * n);
  let gQuery = 0;
  const gKey = (a, b, c) => (((a * 73856093) ^ (b * 19349663) ^ (c * 83492791)) >>> 0) % G_TABLE;

  function resolveGrainContacts(h) {
    gHead.fill(-1);
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      const a = Math.floor(x[i] / cellSize);
      const b = Math.floor(y[i] / cellSize);
      const c = Math.floor(z[i] / cellSize);
      gCell[3 * i] = a;
      gCell[3 * i + 1] = b;
      gCell[3 * i + 2] = c;
      const k = gKey(a, b, c);
      gNext[i] = gHead[k];
      gHead[k] = i;
    }
    const far2 = 4 * cellSize * cellSize;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      const a = gCell[3 * i];
      const b = gCell[3 * i + 1];
      const c = gCell[3 * i + 2];
      gQuery++;
      for (let da = -1; da <= 1; da++)
        for (let db = -1; db <= 1; db++)
          for (let dc = -1; dc <= 1; dc++) {
            const k = gKey(a + da, b + db, c + dc);
            if (gStamp[k] === gQuery) continue; // bucket already visited
            gStamp[k] = gQuery;
            for (let j = gHead[k]; j >= 0; j = gNext[j]) {
              if (j <= i || kind[j] === KIND.HIDDEN) continue;
              const dx = x[j] - x[i];
              const dy = y[j] - y[i];
              const dz = z[j] - z[i];
              if (dx * dx + dy * dy + dz * dz > far2) continue;
              resolvePair(i, j, h);
            }
          }
    }
  }

  function resolveContacts(h) {
    if (restitution !== null) {
      resolveGrainContacts(h);
      return;
    }
    buildGrid(h);
    let maxReach = 0;
    for (let i = 0; i < n; i++) if (cellOf[i] >= 0) maxReach = Math.max(maxReach, reach[i]);
    for (let i = 0; i < n; i++) {
      if (cellOf[i] < 0 || kind[i] === KIND.HIDDEN) continue;
      if (reach[i] <= cellSize / 2) visitPairs(i, 1, h, true);
      else visitPairs(i, Math.ceil((reach[i] + maxReach) / cellSize), h, false);
    }
  }

  function maxSpeed() {
    let v2 = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      v2 = Math.max(v2, vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    }
    return Math.sqrt(v2);
  }

  // Time since the start of the current force step, at the start of the
  // current drift substep (for synchronizing velocities at contacts).
  let driftClock = 0;
  let forceStepLength = 0;

  function drift(dt) {
    const substeps = Math.min(
      MAX_SUBSTEPS,
      Math.max(1, Math.ceil((maxSpeed() * dt) / travelPerSubstep)),
    );
    const h = dt / substeps;
    forceStepLength = dt;
    for (let s = 0; s < substeps; s++) {
      driftClock = s * h;
      for (let i = 0; i < n; i++) if (kind[i] !== KIND.HIDDEN) move(i, h);
      resolveContacts(h);
      if (walls) bounceOffWalls();
      if (planet) absorbOnPlanet();
    }
    return substeps;
  }

  // ---------------------------------------------------------------- stepping

  // Largest safe force step for the current state: the N-body criterion
  // h = η·sqrt(ε/|a|) plus a travel limit, so a fast particle can't cross a
  // softened core in a single step.
  // The step-size rules, applied to the state predicted `ahead` frames on
  // (0: the state now) from each particle's velocity, acceleration, rate of
  // change of its pair forces and of its tightest pair's stiffness.
  function stepRule(limit, ahead) {
    let h = limit;
    // Follow gyration in B with at least ~20 steps per turn.
    const gyration = kappa ? Math.max(maxGyration, selfGyration) : maxGyration;
    if (gyration > 0) h = Math.min(h, MAX_GYRATION_ANGLE / gyration);
    if (!hasForces) return h;
    let maxAccel = 0;
    let maxStiffness = 0;
    let maxSpeed2 = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      let gx = ax[i];
      let gy = ay[i];
      let gz = az[i];
      let ux = vx[i];
      let uy = vy[i];
      let uz = vz[i];
      let st = stiffness[i];
      if (ahead > 0) {
        const t = ahead * invMass[i];
        gx += jerkX[i] * t;
        gy += jerkY[i] * t;
        gz += jerkZ[i] * t;
        ux += ax[i] * ahead;
        uy += ay[i] * ahead;
        uz += az[i] * ahead;
        st *= Math.exp(stiffnessRate[i] * ahead);
      }
      maxAccel = Math.max(maxAccel, gx * gx + gy * gy + gz * gz);
      maxSpeed2 = Math.max(maxSpeed2, ux * ux + uy * uy + uz * uz);
      if (st > maxStiffness) maxStiffness = st;
    }
    maxAccel = Math.sqrt(maxAccel);
    if (maxAccel > 0) h = Math.min(h, Math.sqrt((accuracy * softening) / maxAccel));
    // Stiffness: the fastest pair oscillation anywhere, ω² = |C|/(m·(r² + ε²)^(3/2))
    // for the tightest pair, is followed with ω·h ≤ √accuracy (the same step
    // the acceleration rule gives at r = ε, so it only bites deeper inside).
    // The acceleration rule alone fails at the bottom of a softened core:
    // there the force is a spring, small near the centre while its frequency
    // stays the same, so steps grew until ω·h passed 2, where leapfrog is
    // unstable and pumps energy in.
    if (maxStiffness > 0) h = Math.min(h, Math.sqrt(accuracy / maxStiffness));
    const v = Math.sqrt(maxSpeed2);
    const travel = travelPerEta > 0 ? travelPerEta * Math.sqrt(accuracy) : forceStepTravel;
    if (v > 0) h = Math.min(h, (travel * softening) / v);
    if (hydro) h = Math.min(h, hydro.timestep());
    return h;
  }

  // Leapfrog conserves energy over long runs only if it is time-symmetric:
  // run backwards, a step must retrace itself. A step whose length depends
  // on the state at its start alone isn't, and on an orbit whose steps
  // change a lot (an electron diving through a proton, tiny steps at the
  // dive, long ones at the far end) the energy drifts steadily: up to
  // 0.3 eV in 1,500 frames, and several eV created in a radiating plunge.
  // With symmetricSteps the length is the mean of the rules at the step's
  // start and at its predicted end, h = ½·(τ(start) + τ(end)), solved by two
  // iterations (Hut, Makino & McMillan 1995, "Building a better leapfrog").
  function stepSize(limit) {
    const atStart = stepRule(limit, 0);
    if (!symmetricSteps) return atStart;
    let h = atStart;
    for (let k = 0; k < 2; k++) h = 0.5 * (atStart + stepRule(limit, h));
    return h;
  }

  // Advance up to dt (frames). The step size is re-evaluated before every
  // force step, so a particle that speeds up during the frame (falling into
  // a dense core) gets smaller steps right away. Stops early, after a whole
  // step, at MAX_FORCE_STEPS or when budgetMs of wall time is used. Returns
  // the simulated time actually advanced.
  function advance(dt = 1, budgetMs = Infinity) {
    const started = performance.now();
    let advanced = 0;
    let steps = 0;
    let substeps = 0;
    // With the grid on, every grid step ends a force step, so allow those.
    const maxSteps = grid ? MAX_FORCE_STEPS + 2 * grid.perFrame : MAX_FORCE_STEPS;
    while (advanced < dt * (1 - 1e-9) && steps < maxSteps) {
      if (steps > 0 && performance.now() - started > budgetMs) break;
      if (grid && gridKickPending) {
        gridKick(0.5 * grid.dt, true);
        gridKickPending = false;
      }
      // Steps never cross a grid step's end.
      const remaining = grid ? Math.min(dt - advanced, grid.dt - gridClock) : dt - advanced;
      // Split what's left of the frame evenly (no tiny leftover step).
      const h = remaining / Math.ceil(remaining / stepSize(remaining) - 1e-9);
      if (radiating()) measureStartA2();
      kick(0.5 * h);
      gyrate(0.5 * h);
      substeps += drift(h);
      if (atomic) {
        recombine();
        if (photons && absorbRates && photons.c > 0) radiativeRecombine(h);
        if (hasE || hasB) fieldIonize();
        if (rates) spontaneousEmission(h);
        if (photons && rates && photons.c > 0 && (wallKT > 0 || bathEnergy > 0)) bathe(h);
        if (photons && beamRate > 0 && photons.c > 0) shine(h);
        if (photons && photons.count) movePhotons(h);
      }
      hydro?.cool(h, onStarFormed);
      blackHole?.step(h);
      computeForces();
      gyrate(0.5 * h);
      kick(0.5 * h);
      if (walls) thermalizeAtWalls(h);
      if (radiating()) radiate(h);
      advanced += h;
      steps++;
      if (grid) {
        gridClock += h;
        if (gridClock >= grid.dt * (1 - 1e-9)) gridBoundary();
      }
      if (recorder && radiating()) {
        sampleTime += h;
        const now = time + advanced;
        if (now >= nextSample) {
          // Sample times passed in this step (more than one when a step is
          // longer than the interval): each gets the current positions and
          // the mean acceleration since the last sample.
          const count = 1 + Math.floor((now - nextSample) / recorder.interval);
          recorder.record(
            x,
            y,
            is3d ? z : null,
            charge,
            accelSumX,
            accelSumY,
            accelSumZ,
            sampleTime,
            count,
            accelSumA2,
            accelSumJ2,
          );
          nextSample += count * recorder.interval;
          accelSumX.fill(0);
          accelSumY.fill(0);
          accelSumZ.fill(0);
          accelSumA2.fill(0);
          accelSumJ2.fill(0);
          sampleTime = 0;
        }
      }
    }
    time += advanced;
    if (beamRate > 0) fadeSpectrometer(advanced);
    return { forceSteps: steps, substeps, advanced };
  }

  function energy() {
    const schott = schottEnergy();
    let kinetic = 0;
    for (let i = 0; i < n; i++) {
      if (kind[i] === KIND.HIDDEN) continue;
      kinetic += 0.5 * mass[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    }
    // The Maxwell grid's field energy, less the clouds' own (constant) part:
    // the far part of the charges' mutual energy, and the light in the box.
    bookWallHeat();
    const field =
      (grid ? grid.energy() - gridSelf : 0) + (photons ? photons.inFlight : 0) + bathEnergy;
    return {
      kinetic,
      potential: potentialEnergy,
      field,
      internal: internalEnergy,
      heat,
      ejected,
      outside: outsideWork,
      // Gas: energy radiated by cooling or locked into new stars, minus the
      // energy supernovae injected.
      radiated: radiated + (hydro ? hydro.radiated - hydro.injected : 0),
      thermal: hydro ? hydro.thermal() : 0,
      schott,
      total:
        kinetic + potentialEnergy + field + internalEnergy + schott + (hydro ? hydro.thermal() : 0),
    };
  }

  // A gas particle swallowed by the black hole: its thermal energy is booked
  // by the gas (as lost), its kinetic and binding energy by the merger (as
  // the black hole's internal energy), at the end of the drift.
  function swallow(bh, j) {
    hydro.swallow(j);
    mergeStars(bh, j, forceStepLength);
  }
  // A black hole seed of mass m forms out of star particle `star` (same
  // place and velocity) in an unused slot. Splitting one particle into two
  // at the same spot adds their mutual (softened) binding, −G·m·(M−m)/ε,
  // which is booked so the energy check stays exact.
  function seedBlackHole(slot, star, m) {
    const M = mass[star];
    const binding = (-gravity * m * (M - m)) / softening;
    potentialEnergy += binding;
    internalEnergy -= binding;
    kind[slot] = KIND.BLACK_HOLE;
    setMass(slot, m);
    setMass(star, M - m);
    x[slot] = x[star];
    y[slot] = y[star];
    z[slot] = z[star];
    vx[slot] = vx[star];
    vy[slot] = vy[star];
    vz[slot] = vz[star];
    ax[slot] = ax[star];
    ay[slot] = ay[star];
    az[slot] = az[star];
    radius[slot] = 0;
    events.seed = (events.seed || 0) + 1;
  }
  // Move mass dm from gas particle j into black hole b (gradual accretion).
  // Momentum is conserved (the black hole takes the parcel's velocity into
  // its own); the kinetic and potential energy that disappear, and the
  // parcel's heat, are booked so the energy check stays exact.
  function transferMass(j, b, dm) {
    if (dm >= mass[j]) {
      swallow(b, j);
      return;
    }
    const M = mass[b];
    const mj = mass[j];
    // Potentials from everything except j and b (particles and halo).
    let phiB = gravityPotentialAt(x[b], y[b], z[b], b, j);
    let phiJ = gravityPotentialAt(x[j], y[j], z[j], b, j);
    if (halo?.enabled) {
      phiB += nfwPotential(
        Math.hypot(x[b] - halo.cx, y[b] - halo.cy, z[b] - halo.cz),
        halo,
        gravity,
      );
      phiJ += nfwPotential(
        Math.hypot(x[j] - halo.cx, y[j] - halo.cy, z[j] - halo.cz),
        halo,
        gravity,
      );
    }
    const d = Math.sqrt((x[b] - x[j]) ** 2 + (y[b] - y[j]) ** 2 + (z[b] - z[j]) ** 2 + eps2);
    const dPE = dm * (phiB - phiJ) - (gravity / d) * ((mj - dm) * (M + dm) - mj * M);
    const vxN = (M * vx[b] + dm * vx[j]) / (M + dm);
    const vyN = (M * vy[b] + dm * vy[j]) / (M + dm);
    const vzN = (M * vz[b] + dm * vz[j]) / (M + dm);
    const dKE =
      0.5 * (M + dm) * (vxN * vxN + vyN * vyN + vzN * vzN) -
      0.5 * M * (vx[b] * vx[b] + vy[b] * vy[b] + vz[b] * vz[b]) -
      0.5 * dm * (vx[j] * vx[j] + vy[j] * vy[j] + vz[j] * vz[j]);
    potentialEnergy += dPE;
    internalEnergy -= dPE + dKE;
    hydro.drain(j, dm);
    vx[b] = vxN;
    vy[b] = vyN;
    vz[b] = vzN;
    setMass(b, M + dm);
    setMass(j, mj - dm);
  }
  const blackHole = agn
    ? createAGN({
        n,
        x,
        y,
        z,
        vx,
        vy,
        vz,
        mass,
        kind,
        hydro,
        gravity,
        transferMass,
        seedBlackHole,
      })
    : null;

  computeForces();

  return {
    advance,
    energy,
    n,
    width,
    height,
    depth: boxed3d ? depth : 0,
    setFields,
    setMagnetism,
    setRadiation,
    setRecorder,
    setAccuracy,
    setWallTemperature,
    setLightCoupling,
    setLightSource,
    // The white beam: photons per frame (0: off), and its spectrometer.
    setBeam,
    get beamOn() {
      return beamRate > 0;
    },
    spectrometer,
    beamBand,
    setWallAbsorption: (a) => {
      wallAbsorption = a;
      grid?.setAbsorption(a);
      photons?.setAbsorptivity(a);
    },
    // The Maxwell grid (or null): its light, for drawing.
    get lightGridOnGpu() {
      return !!grid?.gpu;
    },
    get lightGrid() {
      return grid;
    },
    // Rms magnetic force between the charges over their Coulomb force.
    get magneticShare() {
      return magneticShare;
    },
    // The fastest charge's speed over c: the Biot–Savart field of a point
    // charge holds only well below 1.
    get fastestOverC() {
      return fastestOverC;
    },
    lineShifts,
    get shiftRangeEV() {
      return toEV(shiftRange);
    },
    get fieldsOn() {
      return hasE || hasB;
    },
    x,
    y,
    vx,
    vy,
    // 3D only (null when flat):
    z: is3d ? z : null,
    vz: is3d ? vz : null,
    mass,
    charge,
    radius,
    kind,
    level,
    // The Bohr tab's photons in flight (null without radiation).
    // The absorptions since the last call: { x, y, z (where the photon
    // vanished), atom, energy }.
    // For Saha's prediction: the electron–proton reduced mass, ħ, and the
    // box's volume (its area in a flat box, where the charges move in a
    // plane).
    saha: atomic
      ? {
          mu: me / (1 + me),
          hbar: hbar(me),
          space: boxed3d ? width * height * depth : width * height,
        }
      : null,
    takeAbsorptions() {
      const marks = absorptionMarks;
      absorptionMarks = [];
      return marks;
    },
    get photons() {
      return photons;
    },
    spectrum,
    spectrumPending: () => spectrograph.pending(),
    events,
    softening,
    electric,
    gravity,
    loseMass,
    setHaloEnabled,
    hydro,
    blackHole,
    birth,
    get haloEnabled() {
      return !!halo?.enabled;
    },
    usesGpu: !!solver,
    dispose: () => {
      solver?.dispose();
      grid?.dispose();
      grid = null;
    },
    nudge,
    get absorbedMass() {
      return absorbedMass;
    },
    get time() {
      return time;
    },
  };
}
