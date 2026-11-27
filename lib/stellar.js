// Simple stellar evolution for the Gravity tab (textbook scaling laws, not a
// stellar-structure code). Units: solar masses, luminosities and radii,
// kelvin, Myr.
//
// Main sequence: L(M) from the standard mass–luminosity relation, R ∝ M^0.8
//   (M < 1) or M^0.57 (M ≥ 1), lifetime t = 10⁴ Myr · M/L (fuel ∝ mass,
//   burn rate ∝ luminosity; the Sun gets 10 Gyr).
// Giant: lasts 10% of the main-sequence life; the star brightens and cools to
//   ~4,000 K (red giant / supergiant), so its radius grows enormously.
// Death: stars below 8 M☉ shed their envelope and leave a white dwarf
//   (M_WD = 0.109·M₀ + 0.394, initial–final mass relation), which then cools
//   (Mestel, L ∝ t^-1.4). Heavier stars explode and leave a 1.4 M☉ neutron
//   star. By request there are no black holes: every massive star leaves a
//   neutron star.
// Mergers: the product is a main-sequence star of the combined mass that has
//   used the mass-weighted fraction of its fuel: it looks younger than the
//   stars around it (a blue straggler).

export const T_SUN = 5772; // K

export const STAGE = { MS: 0, GIANT: 1, WD: 2, NS: 3 };
export const STAGE_LABELS = ["main sequence", "giants", "white dwarfs", "neutron stars"];

export const EVOLUTION_LEVELS = {
  off: { label: "Off", speedUp: 0 },
  real: { label: "Real time", speedUp: 1 },
  x100: { label: "100× faster", speedUp: 100 },
  x1000: { label: "1,000× faster", speedUp: 1e3 },
  x1e4: { label: "10,000× faster", speedUp: 1e4 },
};

const GIANT_FRACTION = 0.1;
const SUBGIANT_FRACTION = 0.3; // of the giant phase, spent moving to the red
const GIANT_T = 4000;
const SUPERGIANT_T = 3600;
const MAX_GIANT_RADIUS = 300; // R☉, caps how far collisions reach
const NEUTRON_STAR_MASS = 1.4;
const SUPERNOVA_MASS = 8;

export function msLuminosity(m) {
  if (m < 0.43) return 0.23 * m ** 2.3;
  if (m < 2) return m ** 4;
  return 1.4 * m ** 3.5;
}

export const msRadius = (m) => (m < 1 ? m ** 0.8 : m ** 0.57);
export const lifetimeMyr = (m) => (1e4 * m) / msLuminosity(m);
export const temperatureOf = (L, R) => T_SUN * (L / (R * R)) ** 0.25;
const radiusOf = (L, T) => Math.sqrt(L) / (T / T_SUN) ** 2;

// Mass whose main-sequence lifetime equals the given age (the turn-off).
export function turnoffMass(ageMyr) {
  if (ageMyr <= 0) return Infinity;
  let lo = 0.08;
  let hi = 100;
  for (let k = 0; k < 50; k++) {
    const mid = Math.sqrt(lo * hi);
    if (lifetimeMyr(mid) > ageMyr) lo = mid;
    else hi = mid;
  }
  return Math.sqrt(lo * hi);
}

// Stellar state for every slot of a star engine. `loseMass(i, m)` must
// update the dynamics (and the energy ledger) when a star sheds mass.
export function createStellar({
  n,
  mass,
  kind,
  hiddenKind,
  speedUp,
  radiusScale,
  radius,
  loseMass,
}) {
  const stage = new Int8Array(n);
  const age = new Float64Array(n); // Myr since birth (or since becoming a remnant)
  const lifetime = new Float64Array(n);
  const lum = new Float64Array(n);
  const temp = new Float64Array(n);
  const rad = new Float64Array(n); // R☉
  const initial = Float64Array.from(mass);
  let clusterAge = 0;

  function setMainSequence(i) {
    stage[i] = STAGE.MS;
    lifetime[i] = lifetimeMyr(mass[i]);
    lum[i] = msLuminosity(mass[i]);
    rad[i] = msRadius(mass[i]);
    temp[i] = temperatureOf(lum[i], rad[i]);
  }

  function setCollisionRadius(i) {
    radius[i] = radiusScale * Math.min(rad[i], MAX_GIANT_RADIUS);
  }

  for (let i = 0; i < n; i++) {
    if (kind[i] === hiddenKind) continue;
    setMainSequence(i);
    setCollisionRadius(i);
  }

  function becomeRemnant(i) {
    age[i] = 0;
    if (initial[i] >= SUPERNOVA_MASS || mass[i] >= SUPERNOVA_MASS) {
      stage[i] = STAGE.NS;
      loseMass(i, NEUTRON_STAR_MASS);
      lum[i] = 0;
      rad[i] = 1.4e-5; // ~10 km
      temp[i] = 1e6;
    } else {
      stage[i] = STAGE.WD;
      const mWD = Math.min(1.3, 0.109 * initial[i] + 0.394);
      if (mWD < mass[i]) loseMass(i, mWD);
      rad[i] = 0.012 * mass[i] ** (-1 / 3);
      updateWhiteDwarf(i);
    }
  }

  function updateWhiteDwarf(i) {
    // Mestel cooling, L ≈ 10⁻³ L☉ after 1 Gyr, brighter when young.
    lum[i] = Math.min(10, 1e-3 * (Math.max(age[i], 0.01) / 1000) ** -1.4);
    temp[i] = temperatureOf(lum[i], rad[i]);
  }

  function update(dtMyr) {
    const dt = dtMyr * speedUp;
    if (dt <= 0) return;
    clusterAge += dt;
    for (let i = 0; i < n; i++) {
      if (kind[i] === hiddenKind) continue;
      age[i] += dt;
      switch (stage[i]) {
        case STAGE.MS:
          if (age[i] >= lifetime[i]) {
            stage[i] = STAGE.GIANT;
            age[i] -= lifetime[i];
          } else {
            break;
          }
        // falls through into the giant phase
        case STAGE.GIANT: {
          const duration = GIANT_FRACTION * lifetime[i];
          if (age[i] >= duration) {
            becomeRemnant(i);
            break;
          }
          // Move from the main-sequence point to the giant branch, then stay.
          const p = Math.min(1, age[i] / (SUBGIANT_FRACTION * duration));
          const L0 = msLuminosity(mass[i]);
          const T0 = temperatureOf(L0, msRadius(mass[i]));
          const L1 = Math.max(1.5 * L0, 100 * mass[i]);
          const T1 = mass[i] >= 10 ? SUPERGIANT_T : GIANT_T;
          lum[i] = L0 * (L1 / L0) ** p;
          temp[i] = T0 * (T1 / T0) ** p;
          rad[i] = radiusOf(lum[i], temp[i]);
          break;
        }
        case STAGE.WD:
          updateWhiteDwarf(i);
          break;
        default:
          break;
      }
      setCollisionRadius(i);
    }
  }

  // Called by the engine after star j merged into star i (mi, mj: masses
  // before the merger; mass[i] is already the sum).
  function merge(i, j, mi, mj) {
    const live = (k) => stage[k] === STAGE.MS || stage[k] === STAGE.GIANT;
    if (live(i) || live(j)) {
      // Fraction of fuel used, mass-weighted over the stars that still burn.
      const used = (k) => (stage[k] === STAGE.MS ? Math.min(1, age[k] / lifetime[k]) : 1);
      const wi = live(i) ? mi : 0;
      const wj = live(j) ? mj : 0;
      const fraction = (wi * used(i) + wj * used(j)) / (wi + wj);
      initial[i] = mass[i];
      setMainSequence(i);
      age[i] = fraction * lifetime[i];
    } else {
      // Two remnants: a heavy enough white-dwarf pair becomes a neutron star.
      initial[i] = Math.max(initial[i], initial[j]);
      if (mass[i] > 1.4 || stage[i] === STAGE.NS || stage[j] === STAGE.NS) {
        stage[i] = STAGE.NS;
        lum[i] = 0;
        rad[i] = 1.4e-5;
      } else {
        rad[i] = 0.012 * mass[i] ** (-1 / 3);
        updateWhiteDwarf(i);
      }
    }
    setCollisionRadius(i);
  }

  return {
    stage,
    lum,
    temp,
    rad,
    update,
    merge,
    get age() {
      return clusterAge;
    },
  };
}
