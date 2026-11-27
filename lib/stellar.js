// Simple stellar evolution for the Star cluster tab (textbook scaling laws, not a
// stellar-structure code). Units: solar masses, luminosities and radii,
// kelvin, Myr.
//
// Main sequence: L(M) from the standard mass–luminosity relation, R ∝ M^0.8
//   (M < 1) or M^0.57 (M ≥ 1), lifetime t = 10⁴ Myr · M/L (fuel ∝ mass,
//   burn rate ∝ luminosity; the Sun gets 10 Gyr).
// Giant: lasts 10% of the main-sequence life; the star brightens and cools to
//   ~4,000 K (red giant / supergiant), so its radius grows enormously.
// Death, by initial mass M₀ (the remnant then does nothing but pull):
//   M₀ < 8 M☉: the envelope is shed as a planetary nebula, leaving a white
//     dwarf (M_WD = 0.109·M₀ + 0.394) that slowly cools (Mestel, L ∝ t^-1.4);
//   8–20 M☉: supernova, leaving a 1.4 M☉ neutron star;
//   > 20 M☉: supernova, leaving a black hole of 0.4·M₀ (at least 3 M☉).
//   Black holes are Newtonian point masses: no relativity, no horizon physics.
// Mergers: two stars make a main-sequence star of the combined mass that has
//   used the mass-weighted fraction of its fuel (a blue straggler); anything
//   falling onto a black hole is swallowed; onto a neutron star, it grows into
//   a black hole above 3 M☉.

export const T_SUN = 5772; // K

export const STAGE = { MS: 0, GIANT: 1, WD: 2, NS: 3, BH: 4 };
export const STAGE_LABELS = [
  "main sequence",
  "giants",
  "white dwarfs",
  "neutron stars",
  "black holes",
];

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
const MAX_NEUTRON_STAR_MASS = 3;
const SUPERNOVA_MASS = 8;
const BLACK_HOLE_MASS = 20;

export function msLuminosity(m) {
  if (m < 0.43) return 0.23 * m ** 2.3;
  if (m < 2) return m ** 4;
  return 1.4 * m ** 3.5;
}

export const msRadius = (m) => (m < 1 ? m ** 0.8 : m ** 0.57);
export const lifetimeMyr = (m) => (1e4 * m) / msLuminosity(m);
export const temperatureOf = (L, R) => T_SUN * (L / (R * R)) ** 0.25;
const radiusOf = (L, T) => Math.sqrt(L) / (T / T_SUN) ** 2;

// Drawn radius (world px) of a star at drawing scale `scale`. Stars are drawn
// by mass so the heavy ones stand out, giants twice as big; remnants stay
// small (a white dwarf, then a neutron star, then a black hole as a point)
// and grow only with √scale.
export function drawnRadius(stage, mass, scale) {
  switch (stage) {
    case STAGE.MS:
      return 0.9 * mass ** 0.35 * scale;
    case STAGE.GIANT:
      return Math.min(3.5, 1.8 * mass ** 0.35) * scale;
    case STAGE.WD:
      return 0.45 * Math.sqrt(scale);
    case STAGE.NS:
      return 0.35 * Math.sqrt(scale);
    default:
      return 0.25 * Math.sqrt(scale);
  }
}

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
// update the dynamics (and the energy ledger) when a star sheds mass;
// `onDeath(i, kind)` is told about planetary nebulae ("nebula") and
// supernovae ("supernova") for drawing.
export function createStellar({
  n,
  mass,
  kind,
  hiddenKind,
  speedUp,
  radiusScale,
  radius,
  loseMass,
  onDeath = () => {},
}) {
  const stage = new Int8Array(n);
  const age = new Float64Array(n); // Myr since birth (or since becoming a remnant)
  const lifetime = new Float64Array(n);
  const lum = new Float64Array(n);
  const temp = new Float64Array(n);
  const rad = new Float64Array(n); // R☉
  const initial = Float64Array.from(mass);
  let clusterAge = 0;
  let drawScale = 1;

  function setMainSequence(i) {
    stage[i] = STAGE.MS;
    lifetime[i] = lifetimeMyr(mass[i]);
    lum[i] = msLuminosity(mass[i]);
    rad[i] = msRadius(mass[i]);
    temp[i] = temperatureOf(lum[i], rad[i]);
  }

  // Collision radius: the (exaggerated) physical radius, plus however much
  // bigger than a plain dot the star is drawn. Stars drawn at the basic size
  // (large clusters) collide at their physical size; enlarged ones (few
  // stars, or the drawing-size slider) collide when the discs you see touch.
  function setCollisionRadius(i) {
    const physical = radiusScale * Math.min(rad[i], MAX_GIANT_RADIUS);
    const enlarged = drawnRadius(stage[i], mass[i], drawScale) - drawnRadius(stage[i], mass[i], 1);
    radius[i] = physical + Math.max(0, enlarged);
  }

  for (let i = 0; i < n; i++) {
    if (kind[i] === hiddenKind) continue;
    setMainSequence(i);
    setCollisionRadius(i);
  }

  function setNeutronStar(i) {
    stage[i] = STAGE.NS;
    lum[i] = 0;
    rad[i] = 1.4e-5; // ~10 km
    temp[i] = 1e6;
  }

  function setBlackHole(i) {
    stage[i] = STAGE.BH;
    lum[i] = 0;
    rad[i] = 4.2e-6 * mass[i]; // Schwarzschild radius, in R☉
    temp[i] = 0;
  }

  function becomeRemnant(i) {
    age[i] = 0;
    const m0 = Math.max(initial[i], mass[i]);
    if (m0 >= BLACK_HOLE_MASS) {
      loseMass(i, Math.max(MAX_NEUTRON_STAR_MASS, 0.4 * m0));
      setBlackHole(i);
      onDeath(i, "supernova");
    } else if (m0 >= SUPERNOVA_MASS) {
      loseMass(i, NEUTRON_STAR_MASS);
      setNeutronStar(i);
      onDeath(i, "supernova");
    } else {
      const mWD = Math.min(1.3, 0.109 * m0 + 0.394);
      if (mWD < mass[i]) loseMass(i, mWD);
      stage[i] = STAGE.WD;
      rad[i] = 0.012 * mass[i] ** (-1 / 3);
      updateWhiteDwarf(i);
      onDeath(i, "nebula");
    }
  }

  function updateWhiteDwarf(i) {
    // Mestel cooling, L ≈ 10⁻³ L☉ after 1 Gyr, brighter when young.
    lum[i] = Math.min(10, 1e-3 * (Math.max(age[i], 0.01) / 1000) ** -1.4);
    temp[i] = temperatureOf(lum[i], rad[i]);
  }

  function update(dtMyr) {
    const dt = dtMyr * speedUp;
    if (dt > 0) clusterAge += dt;
    for (let i = 0; i < n; i++) {
      if (kind[i] === hiddenKind) continue;
      if (dt > 0) {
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
            break; // neutron stars and black holes just pull
        }
      }
      setCollisionRadius(i);
    }
  }

  // Called by the engine after star j merged into star i (mi, mj: masses
  // before the merger; mass[i] is already the sum).
  function merge(i, j, mi, mj) {
    const si = stage[i];
    const sj = stage[j];
    const live = (s) => s === STAGE.MS || s === STAGE.GIANT;
    initial[i] = Math.max(initial[i], initial[j]);
    if (si === STAGE.BH || sj === STAGE.BH) {
      setBlackHole(i); // the black hole swallows the other
    } else if (si === STAGE.NS || sj === STAGE.NS) {
      if (mass[i] > MAX_NEUTRON_STAR_MASS) setBlackHole(i);
      else setNeutronStar(i);
    } else if (live(si) || live(sj)) {
      // Fraction of fuel used, mass-weighted over the stars that still burn.
      const used = (k) => (stage[k] === STAGE.MS ? Math.min(1, age[k] / lifetime[k]) : 1);
      const wi = live(si) ? mi : 0;
      const wj = live(sj) ? mj : 0;
      const fraction = (wi * used(i) + wj * used(j)) / (wi + wj);
      initial[i] = mass[i];
      setMainSequence(i);
      age[i] = fraction * lifetime[i];
    } else if (mass[i] > 1.4) {
      setNeutronStar(i); // two white dwarfs above the Chandrasekhar mass
    } else {
      stage[i] = STAGE.WD;
      rad[i] = 0.012 * mass[i] ** (-1 / 3);
      updateWhiteDwarf(i);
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
    setDrawScale(scale) {
      drawScale = scale;
    },
    get age() {
      return clusterAge;
    },
  };
}
