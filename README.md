# Many Particles Simulation

<a href="https://www.sarate.com.br">
  <img src="docs/hero-galaxy.webp" width="100%" alt="A hot cloud of gas cools, collapses and spins up into a bright, star-forming galaxy, in the Galaxy tab">
</a>

Interactive many-particle simulations in six tabs: star clusters forming
(the landing tab), a galaxy with dark matter, gas and an active nucleus,
galaxies tearing tidal tails out of each other, moons torn into planetary
rings, and two tabs that tell why atoms need quantization (the classical
atom, then the Bohr atom).

**Live at [www.sarate.com.br](https://www.sarate.com.br)**

It runs in any recent desktop or mobile browser with Web Workers and
OffscreenCanvas. WebGL2 is used when available, for drawing and for the
all-pairs forces; without it the app falls back to a 2D canvas and CPU forces.

## Star cluster

![Four clumps of stars fall together and merge into one star cluster](docs/demo-star-cluster.webp)

Newtonian gravity only, no relativity, in physical units
(1 px = 0.01 pc, masses in M☉, time in Myr). Start from a cold collapse, merging
clumps (hierarchical build-up of a nucleus) or an equilibrium cluster, with
equal masses or a Salpeter mass function, and optional rotation. There are no
walls, so stars can escape. Colliding stars merge: mass and momentum are
conserved, and the collision energy becomes heat inside the merged star,
booked exactly so total energy stays checkable. Stars collide when the discs
you see touch, unless they are drawn as plain dots (large clusters), where
their much smaller physical size is used. Side charts:

- the density profile (core plus power-law halo);
- Lagrangian radii over time (core collapse, halo expansion);
- the virial ratio 2K/|W| (settles at 1 after violent relaxation);
- radial phase space coloured by mass (phase mixing, mass segregation).

**3D or 2D:** stars move in real 3D space by default (round clusters, drawn
with a perspective camera you rotate by dragging; shift-drag or two fingers
pan), or in a flat disc.

**Stellar evolution** (textbook scaling laws, optionally sped up relative to
the dynamics): stars live on the main sequence for t = 10 Gyr · (M/M☉)/(L/L☉),
swell into red giants, then die: below 8 M☉ they shed a planetary nebula and
leave a white dwarf (small, bright blue); from 8 to 20 M☉ a supernova leaves a
1.4 M☉ neutron star (small, grey); above 20 M☉ a black hole (a dark point;
Newtonian, it only pulls and swallows). Mass loss is booked in the energy
ledger, and the cluster expands as it loses mass. Merger products are
rejuvenated (blue stragglers). An **HR diagram** shows the main-sequence
turn-off moving down as the cluster ages, the giants and the white-dwarf
cooling sequence. Stars are coloured by surface temperature.

Its limits: softened gravity (0.01 pc), in 2D mode a flat disc with 3D gravity, stars
hundreds of times larger than real so collisions can happen at all, toy
stellar evolution, and at most 10⁴ stars.

## Galaxy

A toy disc galaxy in galaxy units (0.1 kpc, 10⁹ M☉, 1 Myr per frame), where
each particle is a whole population of stars or a cloud of gas, inside a
fixed dark matter halo (the NFW profile, 10¹² M☉ like the Milky Way's).

- **Dark matter:** a rotation map colours the galaxy by line-of-sight speed
  (blue approaching, red receding), as astronomers measure it, and the
  rotation curve compares the measured speeds with what the visible matter
  alone could hold. The halo can be switched off mid-run: the disc flies
  apart. A bar shows how much of the mass is dark.
- **Gas** (toy SPH, `lib/sph.js`): pressure and shocks, cooling towards 10⁴ K,
  star formation in cold dense gas, and supernova feedback. Start from a gas
  disc, or from a hot rotating gas cloud that cools into a disc and forms its
  own stars. A chart shows the star formation rate.
- **Stellar populations:** star particles are coloured by age (young blue-white
  to old orange-red), with an old bulge and a faint stellar halo from the
  start; young populations light up the gas around them (pink HII regions)
  and their supernovae flash and heat the gas over 3–40 Myr. Gas is drawn as
  soft glows that add up where it is dense.
- **Black hole seeds:** with no black hole at the start, a 10⁶ M☉ seed forms
  when a dense starburst crowds young stars into the centre (as in the
  forming galaxy), then grows by draining gas at up to the Eddington rate.
- **Active nucleus** (`lib/agn.js`): a central black hole feeds on gas at the
  Bondi rate, capped at the Eddington limit, shines with 10% of the swallowed
  mass-energy (with jets drawn when bright), and heats the gas around it,
  which makes it flicker and slows star formation nearby.

It stays a toy on purpose: at most 10⁴ particles with direct gravity, and
simple recipes for cooling, star formation and feedback; with gas the energy
check drifts by a few per cent.

- **Types** (`GALAXY_SHAPES` in `lib/setup.js`): a calm disc (Sb, the
  default), a spiral (Sc) and a barred spiral (SBb), whose arms and bar are
  not drawn in but grow by themselves from a cold disc (Toomre Q ≈ 1; the
  barred one with a less concentrated halo, so the disc dominates its
  centre), a lenticular (S0: big bulge, hot disc) and an elliptical (old
  stars on randomly tilted orbits). Arms and bars need ≥ 8,000 particles; arms show mostly in the gas and the young stars it forms.

Stars and galaxies fly free: only the charges of the atom tabs bounce off the
frame's walls.

## Tidal tails

![Two disc galaxies swing past each other and tear long tidal tails out of each other's discs](docs/demo-tidal-tails.webp)

Two galaxies swing past each other, in the restricted model with which Alar
and Juri Toomre explained tidal tails and bridges in 1972 (`lib/tidal.js`):

- Each galaxy is one moving body: a compact visible part (5×10¹⁰ M☉, a
  Plummer sphere) inside an extended NFW dark matter halo (10¹² M☉), so its
  rotation curve stays flat at ~200 km/s. The pair pull on each other with
  a symmetric force that weakens as their halos overlap.
- They fall together from rest 150 kpc apart and meet at ~500 km/s, as
  bound pairs do; the tab plays at 15 Myr per second so discs turn at a
  watchable pace.
- Its disc stars are massless tracers on circular orbits: they feel both
  galaxies but not each other, so tens of thousands cost little (direct
  sums over two bodies, on the CPU).
- Independent controls: each galaxy's type, the second one's size (equal,
  or a small companion), which way each disc turns relative to the orbit
  (with it, prograde, it grows long tails; against it, retrograde, it
  barely does), and the path: a close pass with an adjustable closest
  approach, or straight through the first galaxy's centre (an expanding
  ring, like the Cartwheel).
- Optional self-gravitating discs: disc stars carry the disc's mass and
  pull on each other and on the gas (on the GPU, up to 10⁴ stars), the
  smooth central body keeping only the bulge's share; the discs are
  exponential and start in balance (Toomre Q ≈ 1.2), so arms and bars can
  grow, and tides can raise them.
- Halo friction (optional): a toy dynamical friction damps the galaxies'
  relative motion while their halos overlap, so they fall back and merge;
  momentum is conserved and the energy removed is booked.
- Galaxy types for each galaxy along Hubble's sequence: elliptical,
  lenticular, Sa, Sb, Sc and irregular, mixing an old spheroid (stars on
  randomly tilted orbits), a disc of stars of all ages and a disc of gas.
- Gas (the Galaxy tab's SPH: pressure, shocks, fast cooling, star
  formation, supernovae) with its own gravity, on the GPU when there is one;
  the encounters squeeze it into starbursts about twice the quiet rate, and
  a gas-rich dwarf falling into an elliptical lights it up with young stars.
- Charts: the distance between the galaxies over time, the star formation
  rate, and the share of stars in tails and bridges or captured by the
  other galaxy. Stars coloured by age, or (Origin colours) by the galaxy
  they came from.

A Hubble tuning-fork card in the setup of both galaxy tabs marks the types
in use, and picks a type when clicked.

## Planetary rings

![A moon inside the Roche limit is stretched, torn into a stream of grains, and spread into a ring around the planet](docs/demo-planetary-rings.webp)

A moon made of grains orbits a planet (`lib/rings.js`), in the spirit of
Hyodo, Charnoz et al. (2017) and Crida & Charnoz (2012):

- Grains pull on each other (all pairs, on the GPU) and collide
  inelastically (adjustable restitution, the lost energy booked as heat);
  the planet is a fixed point mass whose surface absorbs grains. Planets
  (Saturn, Uranus, Earth, Mars) and moon materials (ice, porous or solid
  rock) set the densities.
- The Roche limits are drawn but not imposed: fluid, 2.44·R·(ρ_planet/ρ_moon)^⅓,
  and rigid (a tidally locked sphere whose Hill sphere shrinks to its own
  size), about 1.44·R·(ρ_planet/ρ_moon)^⅓. A pile of grains breaks in between
  (Holsapple & Michel): stretched until grains spill through its L1 and L2
  points and spread into a ring.
- Things happen: tidal decay (off, slow, fast) drags moons inwards as the
  tides they raise on the planet do (Phobos' fate, sped up enormously); a
  Nudge button slows the biggest body so its orbit dips closer; a moon can
  start in a field of debris that it sweeps up or scatters; and a fluffy
  captured comet on an eccentric orbit is torn on its close pass into a
  string of fragments that keep returning and hitting the planet, like
  Shoemaker–Levy 9 at Jupiter.
- A ring straddling the limit stays a ring inside it, while outside it
  colliding grains stick (their Hill sphere is bigger than they are) and
  gather into moonlets: how moons are thought to be born at the edge of
  Saturn's rings.
- The biggest body's five Lagrange points are drawn (L1–L3 unstable, L4 and
  L5 stable); charts show where the grains are over time (biggest body,
  moonlets, ring, planet) and the ring's radial profile against the Roche
  limit.

## Classical atom

![Electrons and protons as classical point charges, pairing up and radiating](docs/demo-classical-atom.webp)

Point charges with Coulomb forces (plus gravity, at the real ratio
ke·e² / (G·mp²) ≈ 1.24 × 10³⁶, so it's invisible whenever charges are present).
Electrons and protons bind into classical "atoms", which run into all of
classical physics' problems:

- **No natural size.** Bound pairs take any binding energy. The deepest one is
  set only by the arbitrary particle size ε (ke·e²/ε). Shrink ε and it grows
  without limit.
- **Radiation (Larmor).** Orbiting charges radiate continuously and spiral in,
  emitting a continuum instead of spectral lines.
- **Ever-smaller time steps.** Tighter orbits are faster, and the run slows down.

## Bohr atom (semi-classical)

![A hydrogen gas in the Bohr model: atoms drawn by the size of their energy level, among free protons and electrons](docs/demo-bohr-atom.webp)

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

## Measurements (atom tabs)

Temperature is measured from the ensemble (⟨KE⟩ relative to the local flow),
never per particle. The side charts show:

- the kinetic energy distribution against Maxwell–Boltzmann;
- phase space (x, vₓ);
- level populations against Boltzmann (Bohr tab), or bound-pair binding
  energies (classical tab);
- the emitted spectrum.

The energy error counts kinetic + potential + internal + radiated energy, so it
measures only the integrator.

## Units (atom tabs)

The astronomical tabs give their own units in their sections above. The atom
tabs use pixel, frame, proton mass, elementary charge, and Rydberg (13.6 eV).
The Bohr radius is a₀ = 0.5 px and ke·e² = 2·Ry·a₀, so a classical circular
orbit of radius n²·a₀ has exactly the Bohr energy, which keeps one consistent
energy ledger.

## Viewing

Drag the frame to move around (in 3D: to rotate; shift-drag or two fingers
pan), zoom with the wheel, a pinch or the − / + buttons, and ⌖ (or a
double-click) recentres on the centre of mass. ⤢ fills the screen with the
simulation; the charts then float over it, nearly transparent, and the controls
hide after a few seconds until you tap the screen or move the mouse.

On a phone held upright the frame sits on top with the charts below it, the
controls in a bar at the bottom, and the setup in a sheet you drag up by its
handle. In fullscreen the charts become a drawer from the side.

## Numerics and performance

- **Velocity Verlet** with multiple time stepping (impulse r-RESPA). The force
  step uses the N-body criterion h = η·√(ε/|a|) plus a travel limit, and is
  re-evaluated before every step. Contact events (mergers) synchronize the
  half-step velocities to the contact instant before booking energy.
- **Slow motion.** When a frame would need too many steps or more than 30 ms of
  physics, it advances less simulated time instead of losing accuracy, and the
  UI says so.
- **Exact all-pairs forces on the GPU** (WebGL2 fragment shader), with the same
  sums on the CPU when WebGL2 is missing.
- **Hard-disk contacts** with continuous collision detection on a uniform grid.
- **Everything runs in a Web Worker** that renders into an OffscreenCanvas.

## Running locally

You need Node.js 22 (or 20.19+, or 24+) and pnpm 10 (the exact version is in
`packageManager` in package.json; `corepack enable` installs it).

```bash
pnpm install
pnpm dev
```

Then open http://localhost:3000. Installing also turns on the git hooks below.

| Command             | What it does                                               |
| ------------------- | ---------------------------------------------------------- |
| `pnpm dev`          | development server                                         |
| `pnpm build`        | production build (checks that everything compiles)         |
| `pnpm lint`         | ESLint, with the Next.js rules (`eslint.config.mjs`)       |
| `pnpm format`       | formats every file with Prettier (`.prettierrc.json`)      |
| `pnpm format:check` | reports files Prettier would change, without changing them |
| `pnpm demos [name]` | re-records the README animations (after `pnpm build`)      |

## Quality checks

ESLint checks the code and Prettier formats it. They run at three points:

- **On commit** (`.husky/pre-commit`): lint-staged runs ESLint (`--fix`) and
  Prettier on the staged files, adds their fixes to the commit, and stops the
  commit if ESLint finds an error it can't fix. Rules in `.lintstagedrc.json`.
- **On push** (`.husky/pre-push`): `pnpm lint` over the whole project; errors
  stop the push.
- **On every pull request** (`.github/workflows/quality.yml`): lint, format
  check and build on GitHub Actions.

`main` is protected: changes reach it only through a pull request, and only
once the pull request's quality check passes.

## Deployment

The site is hosted on Vercel. Every merge into `main` deploys to production at
www.sarate.com.br (`sarate.com.br` redirects there), and every pull request
gets a preview deployment. Vercel Web Analytics counts page views and
visitors, without cookies.

## Structure

- `app/`: the Next.js App Router page, layout (metadata, analytics), global
  styles and icon
- `components/Simulation.js`: tabs, setup panels, playback and stats (UI only)
- `components/Charts.js`: ensemble charts
- `components/HubbleFork.js`: the tuning-fork diagram of galaxy types
- `components/Icons.js`: the monochrome line icons
- `lib/simulation.worker.js`: simulation loop, runs off the main thread
- `lib/engine.js`: integrator, forces, contacts, Bohr transitions, radiation
- `lib/gpuForces.js`: all-pairs forces on the GPU
- `lib/renderer.js`: WebGL point-sprite renderer
- `lib/diagnostics.js`: temperatures, histograms, phase space, bound pairs
- `lib/physics.js`: units, constants, Bohr levels, emission rates
- `lib/setup.js`: initial conditions (charges, hydrogen, star clusters)
- `lib/stellar.js`: stellar evolution (lifetimes, giants, white dwarfs, neutron stars)
- `lib/sph.js`: galaxy gas (SPH, cooling, star formation, supernova feedback)
- `lib/agn.js`: the galaxy's central black hole (accretion, luminosity, feedback)
- `lib/rings.js`: planetary rings (grains, Roche limit, clumps, Lagrange points)
- `lib/tidal.js`: galaxy encounters (restricted model, galaxy types, gas, halo friction)
- `lib/view.js`: the camera (2D, or 3D with rotation and perspective)
- `scripts/record-demos.mjs`: records the README animations in `docs/` (one per tab)

The original Create React App version and its backups are kept in the
[first-project](https://github.com/EberhardtRafael/first-project) repository (`backup/*` branches).
