# Molecule Collisions

A 2D simulation of colliding charged particles, in two tabs that tell one story:
why atoms need quantization.

## Classical

Point charges with Coulomb forces (plus gravity, at the real ratio
ke·e² / (G·mp²) ≈ 1.24 × 10³⁶, so it's invisible whenever charges are present),
or a gravity-only mode. Electrons and protons bind into classical "atoms",
which run into all of classical physics' problems:

- **No natural size.** Bound pairs take any binding energy. The deepest one is
  set only by the arbitrary particle size ε (ke·e²/ε). Shrink ε and it grows
  without limit.
- **Radiation (Larmor).** Orbiting charges radiate continuously and spiral in,
  emitting a continuum instead of spectral lines.
- **Ever-smaller time steps.** Tighter orbits are faster, and the run slows down.

## Semi-classical (Bohr)

Hydrogen with Bohr's rule L = nħ. Atoms are particles carrying a level n, with
energy Eₙ = −13.6 eV / n² and radius rₙ = n²·a₀.

- **Collisions with atoms** redraw the level and the pair's relative kinetic
  energy from the pair's microcanonical distribution, P(m) ∝ gₘ·σₘ·√Kₘ. That
  satisfies detailed balance, so level populations relax to Boltzmann. Energy
  and momentum are conserved exactly.
- **Ionization.** The atom splits into a free proton and electron.
  **Recombination** is three-body: a pair bound below the top level becomes an
  atom, and the leftover energy goes to the nearest particle.
- **Radiation.** Excited atoms decay at hydrogen's real spontaneous emission
  rates and emit sharp lines (Lyman, Balmer).
- **Levels above n_max are dropped.** At the chosen density those orbits would
  overlap their neighbours (pressure ionization).
- **Its own limits** are listed in the app: no molecules, hydrogen only,
  statistical transition rules, emission rates borrowed from quantum mechanics,
  and a 2D world.

## Measurements

Temperature is measured from the ensemble (⟨KE⟩ relative to the local flow),
never per particle. The side charts show:

- the kinetic energy distribution against Maxwell–Boltzmann;
- phase space (x, vₓ);
- level populations against Boltzmann (Bohr tab), or bound-pair binding
  energies (classical tab);
- the emitted spectrum.

The energy error counts kinetic + potential + internal + radiated energy, so it
measures only the integrator.

## Numerics and performance

- **Velocity Verlet** with multiple time stepping (impulse r-RESPA). The force
  step uses the N-body criterion h = η·√(ε/|a|) plus a travel limit.
- **Slow motion.** When a frame would need too many steps or more than 30 ms of
  physics, it advances less simulated time instead of losing accuracy, and the
  UI says so.
- **Exact all-pairs forces on the GPU** (WebGL2 fragment shader).
- **Hard-disk contacts** with continuous collision detection on a uniform grid.
- **Everything runs in a Web Worker** that renders into an OffscreenCanvas.

## Units

Pixel, frame, proton mass, elementary charge, and Rydberg (13.6 eV). The Bohr
radius is a₀ = 0.5 px and ke·e² = 2·Ry·a₀, so a classical circular orbit of
radius n²·a₀ has exactly the Bohr energy, which keeps one consistent energy
ledger.

## Running locally

```bash
npm install
npm run dev
```

Then open http://localhost:3000.

## Structure

- `components/Simulation.js`: tabs, setup panels, playback and stats (UI only)
- `components/Charts.js`: ensemble charts
- `lib/simulation.worker.js`: simulation loop, runs off the main thread
- `lib/engine.js`: integrator, forces, contacts, Bohr transitions, radiation
- `lib/gpuForces.js`: all-pairs forces on the GPU
- `lib/renderer.js`: WebGL point-sprite renderer
- `lib/diagnostics.js`: temperatures, histograms, phase space, bound pairs
- `lib/physics.js`: units, constants, Bohr levels, emission rates
- `lib/setup.js`: initial conditions

The original Create React App version is kept on the `backup/original-cra` branch.
