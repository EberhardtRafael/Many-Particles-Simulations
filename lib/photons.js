// Photons of the Bohr atom tab: emitted by atoms, travelling
// at the tab's speed of light, absorbed by atoms or by the walls, or
// reflected by the walls.
//
// Emission by atoms. An excited atom that decays (engine.js,
// spontaneousEmission) sends its photon in a random direction (in the plane
// for a flat box). The photon's lab energy E follows from energy and
// momentum conservation with the atom's recoil, p = E/c along the photon:
// for an atom of mass M moving at v, with u = v·k along the photon's
// direction k and E₀ the energy the atom loses,
//   E₀ = E − u·E/c + E²/(2Mc²),
// solved exactly, so the photon is Doppler-shifted by the emitter's motion
// and the atom recoils.
//
// Absorption by atoms. A photon of the line l → u (lower level l) can be
// absorbed only by atoms in level l. In such an atom's frame its energy is
// the energy the atom would take, G = E − u·E/c − E²/(2Mc²) (Doppler shift
// and recoil), and the atom's absorption cross-section at that energy is the
// textbook one fixed by Einstein's relation between absorption and emission:
//   σ(ω) = (π²c²/ω₀²)·(g_u/g_l)·A_ul·L(ω − ω₀),
// L a Lorentzian of width Γ = the decay rates of both levels (its integral
// is 1), A_ul the emission rate, g = 2n² the levels' degeneracies. With the
// fields on, each allowed upper sublevel takes an equal share, at its own
// energy. Doppler broadening isn't put in: it comes from the atoms' own
// motion. The photon is absorbed by the first atom on its path whose disc
// σ it passes through (in a flat box, a strip of width σ/d, the box being a
// slab of the atoms' mean spacing d). The atom takes the photon's momentum;
// the small mismatch between G and the exact level energy (within the line
// width) is booked as radiated, so the energy check stays exact.
//
// Stimulated emission. The same photon passing an atom in the line's upper
// level u can make it emit a twin: same direction, and in the atom's frame
// the same line, with cross-section σ_stim = (g_l/g_u)·σ_abs (Einstein's
// relation B_ul·g_u = B_lu·g_l), same Lorentzian. The atom drops to l and
// recoils; the twin's energy follows from the emission kinematics above, so
// the books stay exact. This is what lets light and atoms in a closed box
// settle into Planck's law.
//
// With c reduced the emission rates grow as divisor³ and the wavelength
// shrinks as 1/divisor, so the line's integrated cross-section grows as the
// divisor, and so does its Doppler width: the peak cross-section, and the
// distance a photon travels before it is absorbed, stay as in a real gas.
//
// Walls. A photon reaching a wall is absorbed with the walls' absorptivity A
// (booked as radiated, and counted in the spectrum of light the walls take);
// otherwise it reflects as off a mirror. A = 0 is a mirror box, A = 1 a
// black one. The walls' own thermal light isn't made of these photons: it
// is a Planck field the atoms bathe in (engine.js, bathe).
//
// Photoionization. A photon above the ionization energy I_m of an atom's
// level can tear the electron off, with Kramers' cross-section
//   σ_m(E) = (64π/(3√3))·α·a₀²·m·(I_m/E)³ for E ≥ I_m,
// checked along the path like a line's (engine.js, photonIonizes). The
// reverse, radiative recombination (an electron captured with a photon
// given off), is in engine.js too.
//
// Photons in flight are part of the energy total.

const CAPACITY = 8192;
export const ABSORBED = 1;
export const STIMULATED = 2;

export function createPhotons(opts) {
  const {
    random,
    is3d,
    width,
    height,
    depth,
    slab, // a flat box's thickness (the atoms' mean spacing)
  } = opts;
  let c = 0; // speed of light (px/frame), 0 = no new photons
  let hbar = 1;
  let absorptivity = 1; // of the walls: 1 black, 0 a mirror
  const x = new Float64Array(CAPACITY);
  const y = new Float64Array(CAPACITY);
  const z = new Float64Array(CAPACITY);
  const kx = new Float64Array(CAPACITY);
  const ky = new Float64Array(CAPACITY);
  const kz = new Float64Array(CAPACITY);
  const energy = new Float64Array(CAPACITY);
  const speed = new Float64Array(CAPACITY);
  // The line a photon can be absorbed in (0: none, a thermal photon off
  // every line).
  const lower = new Int8Array(CAPACITY);
  const upper = new Int8Array(CAPACITY);
  const source = new Int32Array(CAPACITY); // emitting atom (−1: a wall)
  // A wall photon can meet every line; it carries one, picked with odds in
  // proportion to that line's cross-section at its energy, and that line's
  // cross-section times this boost (the sum over lines ÷ the picked one), so
  // on average each line meets it at exactly its own rate. 1 for an atom's
  // photon, which is in its own line.
  const boost = new Float64Array(CAPACITY);
  const travelled = new Float64Array(CAPACITY);
  // A beam photon's sampling weight for the spectrometer (0: not the
  // beam's), and the weight it counts as light sent in (0 for a stimulated
  // twin, which the lamp didn't send).
  const beamWeight = new Float64Array(CAPACITY);
  const beamSent = new Float64Array(CAPACITY);
  // Called with a beam photon's index as its trip ends (absorbed or out).
  let beamEnds = null;
  let count = 0;
  let inFlight = 0; // energy of the photons in flight (Ry)

  function setLight(lightSpeed, planck) {
    c = lightSpeed;
    hbar = planck;
  }

  function add(px, py, pz, dx, dy, dz, E, l, u, from, gain = 1) {
    const k = count++;
    x[k] = px;
    y[k] = py;
    z[k] = pz;
    kx[k] = dx;
    ky[k] = dy;
    kz[k] = dz;
    energy[k] = E;
    speed[k] = c;
    lower[k] = l;
    upper[k] = u;
    source[k] = from;
    boost[k] = gain;
    travelled[k] = 0;
    beamWeight[k] = 0;
    beamSent[k] = 0;
    inFlight += E;
  }
  // A photon from outside the box (the white beam): false when full.
  function inject(px, py, pz, dx, dy, dz, E, l, u, gain, weight) {
    if (count >= CAPACITY || !(c > 0)) return false;
    add(px, py, pz, dx, dy, dz, E, l, u, -1, gain);
    beamWeight[count - 1] = weight;
    beamSent[count - 1] = weight;
    return true;
  }

  // Atom a (mass M, velocity v) loses E0 going from level `from` to `to` and
  // sends a photon from (px, py, pz), in a random direction or along `dir`
  // (stimulated emission): returns its energy, and applies the recoil to v
  // (−1 when no photon can be sent).
  function emit(a, M, v, E0, from, to, px, py, pz, dir, gain = 1) {
    if (count >= CAPACITY || !(c > 0)) return -1;
    let dx, dy, dz;
    if (dir) {
      dx = dir[0];
      dy = dir[1];
      dz = dir[2];
    } else if (is3d) {
      dz = 2 * random() - 1;
      const phi = 2 * Math.PI * random();
      const s = Math.sqrt(1 - dz * dz);
      dx = s * Math.cos(phi);
      dy = s * Math.sin(phi);
    } else {
      const phi = 2 * Math.PI * random();
      dx = Math.cos(phi);
      dy = Math.sin(phi);
      dz = 0;
    }
    const b = 1 - (v[0] * dx + v[1] * dy + v[2] * dz) / c;
    const Mc2 = M * c * c;
    // E²/(2Mc²) + b·E − E0 = 0, the root that goes to E0 as M → ∞.
    const E = (2 * E0) / (b + Math.sqrt(b * b + (2 * E0) / Mc2));
    const kick = E / (M * c);
    v[0] -= kick * dx;
    v[1] -= kick * dy;
    v[2] -= kick * dz;
    add(px, py, pz, dx, dy, dz, E, to, from, a, gain);
    return E;
  }

  function remove(k) {
    if (beamWeight[k] > 0) beamEnds?.(k);
    inFlight -= energy[k];
    const last = --count;
    if (k === last) return;
    x[k] = x[last];
    y[k] = y[last];
    z[k] = z[last];
    kx[k] = kx[last];
    ky[k] = ky[last];
    kz[k] = kz[last];
    energy[k] = energy[last];
    speed[k] = speed[last];
    lower[k] = lower[last];
    upper[k] = upper[last];
    source[k] = source[last];
    boost[k] = boost[last];
    travelled[k] = travelled[last];
    beamWeight[k] = beamWeight[last];
    beamSent[k] = beamSent[last];
  }

  // Move every photon by its speed × dt. atoms: { list(level) → indices of
  // atoms in that level, size(level), reach(l, u), x, y, z };
  // meet(k, a, b2, test) tries photon k on atom a (in the line's lower level:
  // absorption; in its upper level: stimulated emission) at impact
  // parameter² b2: with test, only whether it is inside the cross-section;
  // otherwise it returns ABSORBED, STIMULATED (the photon flies on, with a
  // twin) or 0. wallTakes(k) books a photon the walls absorb.
  function step(dt, atoms, meet, wallTakes) {
    if (!count) return;
    const { x: ax, y: ay, z: az } = atoms;
    for (let k = count - 1; k >= 0; k--) {
      const L = speed[k] * dt;
      const ox = x[k],
        oy = y[k],
        oz = z[k];
      const dx = kx[k],
        dy = ky[k],
        dz = kz[k];
      // The first atom along the segment whose cross-section it crosses.
      let best = -1;
      let bestT = Infinity;
      let bestB2 = 0;
      let bestIonizes = false;
      if (lower[k] > 0) {
        const reach = atoms.reach(lower[k], upper[k]) * (is3d ? Math.sqrt(boost[k]) : boost[k]);
        // Atoms in the line's lower level, then in its upper level.
        for (let pass = 0; pass < 2; pass++) {
          const lev = pass ? upper[k] : lower[k];
          const list = atoms.list(lev);
          const size = atoms.size(lev);
          for (let q = 0; q < size; q++) {
            const a = list[q];
            if (a === source[k] && travelled[k] < 50) continue;
            const rx = ax[a] - ox,
              ry = ay[a] - oy,
              rz = is3d ? az[a] - oz : 0;
            const t = rx * dx + ry * dy + rz * dz;
            if (t < 0 || t > L || t >= bestT) continue;
            const b2 = rx * rx + ry * ry + rz * rz - t * t;
            if (b2 > reach * reach) continue;
            if (!meet(k, a, b2, true)) continue;
            best = a;
            bestT = t;
            bestB2 = b2;
          }
        }
      }
      // Photoionization: atoms in every level whose ionization energy the
      // photon exceeds.
      const first = atoms.ionizableFrom(energy[k]);
      for (let lev = first; first > 0 && lev <= atoms.top; lev++) {
        const reach = atoms.ionReach(lev, energy[k]);
        const list = atoms.list(lev);
        const size = atoms.size(lev);
        for (let q = 0; q < size; q++) {
          const a = list[q];
          if (a === source[k] && travelled[k] < 50) continue;
          const rx = ax[a] - ox,
            ry = ay[a] - oy,
            rz = is3d ? az[a] - oz : 0;
          const t = rx * dx + ry * dy + rz * dz;
          if (t < 0 || t > L || t >= bestT) continue;
          const b2 = rx * rx + ry * ry + rz * rz - t * t;
          if (b2 > reach * reach) continue;
          if (!atoms.ionize(k, a, b2, true)) continue;
          best = a;
          bestT = t;
          bestB2 = b2;
          bestIonizes = true;
        }
      }
      if (best >= 0) {
        const result = bestIonizes
          ? atoms.ionize(k, best, bestB2, false)
          : meet(k, best, bestB2, false);
        if (result === ABSORBED) {
          remove(k);
          continue;
        }
      }
      x[k] = ox + L * dx;
      y[k] = oy + L * dy;
      z[k] = oz + L * dz;
      travelled[k] += L;
      const out =
        x[k] < 0 ||
        x[k] > width ||
        y[k] < 0 ||
        y[k] > height ||
        (is3d && (z[k] < 0 || z[k] > depth));
      if (!out) continue;
      if (absorptivity >= 1 || random() < absorptivity) {
        wallTakes(k);
        remove(k);
        continue;
      }
      // A mirror: reflect off every wall it crossed.
      if (x[k] < 0) {
        x[k] = -x[k];
        kx[k] = -kx[k];
      } else if (x[k] > width) {
        x[k] = 2 * width - x[k];
        kx[k] = -kx[k];
      }
      if (y[k] < 0) {
        y[k] = -y[k];
        ky[k] = -ky[k];
      } else if (y[k] > height) {
        y[k] = 2 * height - y[k];
        ky[k] = -ky[k];
      }
      if (is3d) {
        if (z[k] < 0) {
          z[k] = -z[k];
          kz[k] = -kz[k];
        } else if (z[k] > depth) {
          z[k] = 2 * depth - z[k];
          kz[k] = -kz[k];
        }
      }
    }
  }

  return {
    CAPACITY,
    setLight,
    emit,
    step,
    setAbsorptivity(a) {
      absorptivity = Math.min(1, Math.max(0, a));
    },
    slab,
    x,
    y,
    z,
    kx,
    ky,
    kz,
    energy,
    speed,
    lower,
    upper,
    boost,
    beamWeight,
    beamSent,
    inject,
    // Change photon k's energy (a stimulated twin copies its parent's).
    setEnergy(k, E) {
      inFlight += E - energy[k];
      energy[k] = E;
    },
    onBeamEnd(f) {
      beamEnds = f;
    },
    get count() {
      return count;
    },
    get inFlight() {
      return inFlight;
    },
    get c() {
      return c;
    },
    get hbar() {
      return hbar;
    },
  };
}
