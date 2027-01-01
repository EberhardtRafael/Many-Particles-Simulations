# Many Particles Simulation

<a href="https://www.sarate.com.br">
  <img src="docs/hero-galaxy.webp" width="100%" alt="A hot cloud of gas cools, collapses and spins up into a bright, star-forming galaxy, in the Galaxy tab">
</a>

Interactive many-particle simulations in six tabs: star clusters forming
(the landing tab), a galaxy with dark matter, gas and an active nucleus,
galaxies tearing tidal tails out of each other, moons torn into planetary
rings, and two tabs that tell why atoms need quantization (classical
particles, then the Bohr atom).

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

A Hubble tuning fork inside the galaxy-type panel of both galaxy tabs marks the types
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

## Classical particles

![Electrons and protons as classical point charges in a turning 3D box, pairing up and radiating](docs/demo-classical-particles.webp)

Point charges with classical electromagnetism and no quantum rules: Coulomb
forces (plus gravity, at the real ratio ke·e² / (G·mp²) ≈ 1.24 × 10³⁶, so it's
invisible whenever charges are present), the external fields, the charges' own
magnetism, and radiation. There are no real atoms here, only particles.
Electrons and protons do bind into classical "atoms" (Rutherford's planetary
picture), and those run into all of classical physics' problems:

- **No natural size.** Bound pairs take any binding energy. The deepest one is
  set only by the arbitrary particle size ε (ke·e²/ε). Shrink ε and it grows
  without limit.
- **Radiation (Larmor).** Orbiting charges radiate continuously and spiral in,
  emitting a continuum instead of spectral lines. Circling in a magnetic field
  counts too (cyclotron radiation, at ħ·ω_c).
- **Pairs that shrink to nothing.** As a pair radiates it shrinks, so it
  collides less and less with other pairs, and some heat in the pairs' motion
  stays trapped: the gas never cools all the way. Real atoms keep their size.
- **Ever-smaller time steps.** Tighter orbits are faster, and the run slows down.

The setup chooses the number and kinds of particles, their masses and size, the
initial temperature (down to 0 K, where every particle starts at rest), 3D or
2D, and the box size (½× to 3× each side, same number of particles).
Temperatures are shown in eV, kelvin and degrees Celsius.

**Radiation reaction (Landau–Lifshitz).** Each charge loses exactly Larmor's
power, P = (2/3)·ke·q²·a²/c³, through the low-speed Landau–Lifshitz force
F = m·τ·da/dt, with τ = (2/3)·ke·q²/(m·c³), where da/dt is the rate of change of
the forces from the other charges and the fields. The Schott energy, m·τ·v·a,
is part of the energy total, so the ledger balances exactly. The recoil
conserves momentum, so a pair's centre of mass stays put. It leaves out
relativity and holds only while a charge loses a small share of its energy per
turn (not at c ÷ 100 in tight orbits).

**The emitted spectrum** is the charges' real classical spectrum: the engine
samples each charge's acceleration at fixed steps of simulated time, Fourier
transforms it in windows of 256 samples (about 6 frames, a Hann window), and
shares the Larmor energy booked in each window out over frequency by |ã(ω)|².
An orbit gives a line, a dive through a proton a broad continuum. The
resolution is 0.23 eV, and the chart header shows the energy still being
analysed, so the chart and Radiated always add up.

**The light.** With radiation on, the frame shows the light the charges give off:
the radiation field of each accelerating charge (the far-field part of the
Liénard–Wiechert field of a slow charge),
E = (ke·q/c²)·n × (n × a(t_r))/R, taken at the retarded time t_r = t − R/c, so
the field at a point is what the charge did when its light left. The fields of
all charges are added as vectors, so waves reinforce and cancel (interference).
It's computed on the GPU on a grid of cells, from a history of each charge's
position and acceleration that the engine records at fixed steps of simulated
time: in 2D on the box's plane, in 3D through the whole volume (48 cells a
side), drawn by marching along each line of sight and adding up the light, as
you'd see glowing gas. The power these waves carry is exactly Larmor's formula,
so the energy ledger already counts it. Even at c ÷ 100, light crosses the box
in about 12 frames, so slow the playback down to watch the waves travel.

- **Brightness** is the light's real intensity, I = c·|E|²/(4π·ke), on one
  fixed scale, so a lone charge looks dim, a radiating gas bright, and at the
  real c the light is far too weak to see.
- **Colours.** Each wave takes the colour of its photons, ħω, with ω measured
  from how fast its charge's acceleration was changing,
  ω² = ⟨|da/dt|²⟩/⟨|a|²⟩, and Doppler-shifted by the charge's motion,
  ω/(1 − n·v/c). That is exact for an orbit and a typical value otherwise. The
  light is drawn as bright as the eye sees it (the photopic luminosity V(λ)):
  infrared and ultraviolet don't show, deep red and violet glow dimly. The
  Emitted spectrum chart shows all of it, in the same colours.
- **A change of c** doesn't erase the light already on its way: it keeps its
  old speed until it leaves the box, alongside the new light.

The limits of the drawn light:

- the waves are drawn, but they don't push the charges;
- slow charges only (no relativistic beaming);
- coarser in 3D, where the shortest waves blur out sooner;
- the walls don't reflect light;
- light from before and after a change of c doesn't interfere;
- at most 2,048 particles.

**Light that the charges feel.** The Light control in the field panel has three
choices: not drawn, drawn (the waves above) and drawn and felt. Felt, the light
is Maxwell's equations themselves, solved on a grid (the Yee scheme: E on the
cells' edges, B on their faces, 5 px cells in 3D, a 12.5 px slab in the flat
box, on the GPU). The charges lay their currents on the grid (Esirkepov's
scheme, so charge is exactly conserved) and feel its E and B, so light pushes
on the other charges and back on its source, and a charge feels another one's
change only after light has crossed between them.

- **Split by distance.** Each charge is a cloud about 1.6 cells wide on the
  grid. Closer than a few cells, charges push each other directly, pair by
  pair: Coulomb minus the force between their clouds. Farther out the grid
  carries the force. The two parts add up to Coulomb at every distance (within
  1.4%). The charges' own magnetism comes from the grid's B, and radiation
  reaction from each charge's field acting back on it, so the separate
  magnetism and Landau–Lifshitz calculations are off.
- **Resistive walls.** Beyond the box lies a gap of three empty cells, then a
  layer that conducts (Ohm's law, J = σE): it absorbs light and screens static
  fields instead of draining them, the way a real resistive wall does. An
  absorption slider sets σ live: low gives a shiny metal box, high a black one.
- **The ultraviolet catastrophe.** The walls' electrons jiggle at the wall
  temperature (Johnson–Nyquist noise, sized by the same σ, as the
  fluctuation–dissipation theorem requires), so absorption and emission
  balance in equilibrium. Classically every wave the grid carries then gets
  kT (Rayleigh–Jeans): hot walls fill the box with light, nearly all of it
  ultraviolet at the grid's shortest waves, and even walls at room
  temperature would glow visibly. This is the failure of classical physics
  that Planck fixed in 1900. Walls at 0 K only absorb.
- **What the eye sees.** The grid keeps a smoothed copy of B (a triangle
  average over a twentieth of a frame, which removes the ultraviolet) and runs
  it through five band-pass filters, 450 to 650 nm, each with its band's
  energy. Those five samples of the spectrum give the colour through the CIE
  1931 colour-matching functions, then sRGB. With hot walls and no charges,
  the bands measure the Rayleigh–Jeans energy within 2–30% from 0.5 to 6 eV
  (the box is only a few visible wavelengths across).
- **The ledger.** The field's energy on the grid is part of the total, and
  "Radiated" is the net energy the field gives the walls: negative when hot
  walls fill the box. With cold walls most of it is the walls braking charges
  that pass near them (their image currents heat the wall), not light. It
  also counts the light a source puts in.
- **Light sources.** With the light felt, the field panel adds a light source:
  off, a plane wave or an antenna, with its photon energy (0.1–20 eV), the
  strength of its wave (10⁶–10¹¹ V/m) and its direction (for an antenna, the
  axis it oscillates along). The plane wave starts at one wall from a one-way
  sheet (total-field/scattered-field), so it travels into the box only. The
  antenna is an oscillating dipole at the centre, driven through its moment so
  it never leaves a stray charge. A source ramps up and down smoothly, and the
  work it does on the field is booked exactly as outside work.
- **Light taken by the walls.** The spectrum chart then measures the light
  that reaches the walls: about 160 points just inside them record E and B,
  and half-overlapping windows of about 10 frames give the net energy flowing
  into the walls at each frequency. Bars below the axis are light the hot
  walls give back, so the ultraviolet catastrophe shows there too.

The limits of the felt light: only c ÷ 10 and c ÷ 30 (at the real c a frame
would need thousands of grid steps); magnetism between charges closer than
about a cell is lost; the shortest waves travel a little slower than c;
visible light here is as long as the box, so each colour band holds only a few
waves and the glow shows patches; the spectrum comes from about 160 points
near the walls, so it adds up to the walls' absorption only on average and is
noisy with hot walls; even "black" walls reflect about 40% of visible light's
field (its waves are much longer than the 6-cell resistive layer), so a plane
wave forms standing waves; without the GPU's float textures the grid runs on the CPU, very slowly.

It runs in 3D (a cube) or 2D (a flat box), and takes the same external fields,
walls and the charges' own magnetism as the Bohr tab (see
[External fields](#external-fields-and-the-charges-own-magnetism-atom-tabs)).

## Bohr atom (semi-classical)

![A hydrogen gas in the Bohr model, in a turning 3D box: excited atoms glow in their level's colour among free protons and electrons, and photons fly between them](docs/demo-bohr-atom.webp)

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
  rates and emit sharp lines (Lyman, Balmer). The photons travel and can be
  absorbed again (next subsection).
- **Levels above n_max are dropped.** At the chosen density those orbits would
  overlap their neighbours (pressure ionization).
- **3D or 2D.** By default the gas fills a cube with the same mean spacing as
  the flat 800 × 600 px box, so densities, collision rates and n_max match. In
  3D the collision weights become P(m) ∝ gₘ·σₘ²·Kₘ (cross-section × density of
  states), which keeps detailed balance.
- **External fields** ionize atoms and split their lines, and moving charges
  can feel each other's magnetism (next section).
- **Its own limits** are listed in the app: no molecules, hydrogen only,
  statistical transition rules, emission and absorption rates borrowed from
  quantum mechanics, first-order line shifts from the lab fields only, uniform
  and steady fields, only the slow-charge part of the charges' own magnetism,
  soft walls that don't absorb charges, photons as particles, the walls' light
  as a steady bath, an ideal lamp and spectrometer, and (in 2D) a flat world.

### Light in the Bohr atom tab

- **Photons travel.** A decaying atom sends its photon in a random direction,
  with the exact Doppler shift and recoil, and the photon flies at the tab's c.
  The first atom in the line's lower level whose cross-section it crosses
  absorbs it (strength from the Einstein relations, natural Lorentzian width,
  Doppler shift from the atom's motion). In the flat box the photons move in a
  slab one mean spacing thick. Photons that escape fill the spectrum chart.
- **What you see.** Photons are glowing sparks. The "All light" button (on by
  default) shows every photon, the invisible series in false colours: Lyman
  (ultraviolet) violet-white, Paschen (infrared) orange, Brackett deep red. Off,
  only the visible Balmer photons show, as the eye sees them. When an atom
  absorbs, a fading dotted streak joins the point where the photon vanished to
  the atom, and the atom flashes in the photon's colour. Excited atoms are soft
  glows in their level's colour, brightest for n = 2.
- **Stimulated emission.** A photon passing an atom in its line's upper level
  can stimulate a twin, with σ_stim = (g_l/g_u)·σ_abs. Checked against
  Einstein's prediction: 187 stimulated emissions against 173 expected.
- **Photoionization and radiative recombination.** Photons above a level's
  edge ionize atoms with Kramers' cross-section σ = (64π/3√3)·α·a₀²·m·(I/E)³,
  α taken at the tab's c. A free electron can also be captured alone, giving
  off a photon (Milne's relation, σ_rec = g_m·(hν)²/(2μc²ε)·σ_ion). The levels
  chart shows the ionized share next to Saha's value at the measured
  temperature.
- **The walls.** The Wall absorption slider runs from mirror (0) to black (1):
  a photon reaching a wall is absorbed with that probability, otherwise
  reflected. The walls' own thermal light is a Planck field at their
  temperature, not individual photons, so it reaches Planck's density at any
  temperature. Atoms absorb from it, are stimulated by it and are ionized by
  it at the exact rates, and its energy is booked as the walls' outside work.
  Checked: levels relax to Boltzmann at the walls' temperature (91% in n = 1
  against 90.2% at 2 eV), and 30 eV walls ionize 92–99% of the gas against
  Saha's 93–98%.
- **White light and the spectrometer.** The White light control in the Fields
  panel turns on a lamp outside the box, shining in through the middle of the
  left side. A spectrometer outside the right side records what comes out, and
  the Spectrometer chart plots the share of light that gets through against
  energy. The dips are the atoms' absorption lines: Lyman α is the deepest while
  most atoms sit in n = 1 (0.62 transmitted in 3D at 1 eV), and Hα barely shows
  until many atoms sit in n = 2. The photons are drawn more often near the
  lines and weighted to undo that, so the chart settles faster. The stream
  between the lamp, the box and the spectrometer is only drawn; after the box
  it is thinned to the measured transmission. For a see-through box, set the
  walls to black and 0 K.

## External fields and the charges' own magnetism (atom tabs)

The fields are not part of the starting conditions: they sit in a panel on the
frame (on a phone, behind a Fields button in the frame's top controls), together with the charges' own magnetism,
radiation (off, or c at its real value or divided by 10, 30 or 100; c ÷ 30 by
default), the walls' temperature and, in Classical particles, the switch for
drawing the light. Every change acts at once, before Start or in the middle of
a run, without starting over.

Both atom tabs take a uniform electric field E (10⁵–10¹¹ V/m) and magnetic field
B (1–10⁴ T), each switched on or off, tuned on a slider and pointed along ±x,
±y or ±z. Axes are right-handed: x to the right, y down the screen and z into
it at the starting view. The box shows each field as an arrow through its
centre (E amber, B cyan) that turns with the camera. In 2D, E lies in the plane
and B points into (⊗) or out of (⊙) the screen, so the forces stay in the
plane. Strengths are real SI values, converted through
atomic units (5.14 × 10¹¹ V/m and 2.35 × 10⁵ T). A frame is about a
femtosecond, so effects show within seconds only at strengths found near
magnetic white dwarfs.

- **Lorentz force** q·(E + v × B) on every charge. E is an ordinary force with
  potential energy −q·E·r. B does no work: it turns each velocity about B at
  the cyclotron frequency ω = |q|·B/m. That rotation is solved exactly in two
  half steps around the drift, so the integrator stays time-reversible and
  volume-preserving, like the Boris scheme of plasma codes
  ([Qin et al. 2013](https://ui.adsabs.harvard.edu/abs/2013PhPl...20h4503Q)), and
  steps stay below 0.3/ω. Crossed fields give the E × B drift, the same for
  electrons and protons; the plasma's own charges screen the applied E.
- **Field ionization (Bohr tab).** In its own frame a moving atom feels
  F = E + v × B. The tilted Coulomb well has a saddle at energy −2√F, so level n
  spills over when F ≥ 1/(16·n⁴) atomic units, the classical threshold measured
  for hydrogen's Rydberg states. The electron appears at the saddle, 1/√F down
  the field. The energy comes from the field and, for the motional part, from
  the atom's motion: the pair's pseudomomentum Σ(m·v + q·B × r) is conserved, so
  the centre of mass slows by exactly the work the motional field does.
  Recombination only forms levels that survive the field.
- **Stark and Zeeman shifts (Bohr tab).** To first order, level n in fields E
  and B splits like two independent spins j = (n − 1)/2 precessing at
  ω₁,₂ = |ω_L ± ω_S|, with ω_L = B/2 and ω_S = (3n/2)·E in atomic units (Pauli's
  result; see [Demkov et al.](https://arxiv.org/abs/physics/9812022) and
  [Valent 2003](https://arxiv.org/abs/quant-ph/0212010)). With B alone that is the
  normal Zeeman effect, m·μ_B·B; with E alone, the linear Stark effect
  (3/2)·n·k·E. Each atom carries its sublevel. Collisions, recombination and
  emission draw sublevels with the rest of the state, decays keep
  Δ(m₁ + m₂) = 0, ±1, and the shifts are part of the internal energy. The
  "Line shifts" chart shows each photon's offset from its unshifted line.
- **Booking.** Switching or tuning a field changes the charges' potential energy
  and the atoms' shifts at once. That energy comes from outside and is booked
  as outside work, so the energy error still measures only the integrator.
- **Soft walls with a temperature.** A wall pushes back with
  U = A·e^(−d/λ) (A = 1000 Ry, λ = 0.5 px, about a Bohr radius), so a bounce
  takes real time and distance, accelerates the charge and radiates. How much
  light a bounce gives depends on λ, a choice of the model. The walls also have
  a temperature of their own (the Walls slider; it follows the starting
  temperature until you move it, and 0 K makes them pure absorbers of motion):
  in the wall's skin a particle feels friction and random kicks at about
  10¹⁴ per second, the rate a solid's atoms vibrate at, until it moves at the
  wall's temperature. That heat is booked as outside work. Without it, ions
  bounce almost forever, because a proton radiates about 80,000 times less of
  its energy per bounce than an electron. The wall's own atoms aren't
  simulated, the kicks don't radiate, the walls don't absorb charges, and they
  hold no charges or currents, so they don't shield the field as metal would.
  In the Bohr tab, atoms that change size next to a wall (collisions,
  ionization, recombination) pay the wall's energy out of their own budget.
- **The charges' own magnetism.** A moving charge makes a magnetic field too,
  and every other moving charge feels it. Each charge j adds
  B = ke·q_j·v_j × r / (c²·r³) at every other charge (Biot–Savart for a slow
  point charge, the magnetic part of the
  [Darwin model](https://en.wikipedia.org/wiki/Darwin_Lagrangian), softened
  like the Coulomb force). This field joins the external B in the exact
  rotation above, so it does no work and needs no entry in the energy ledger.
  Two charges moving side by side attract magnetically, by (v/c)² of their
  Coulomb force.
  - At the real speed of light this is tiny: (v/c)² ≈ 1/19,000 for an electron
    in hydrogen's ground state, and under 1/200,000 for the gas as a whole,
    too weak to see. The panel can shrink c by 10, 30 or 100, which
    makes the effect 100, 900 or 10,000 times stronger; it then shows the share
    of magnetic to electric forces, and warns when the fastest charge passes
    0.3 c, where the slow-charge formula stops being accurate.
  - It costs time: all pairs are summed once more (on the GPU in the same pass as
    the Coulomb forces), and runs play at about half the speed.
  - Left out: induction (the electric field of changing currents), the delay
    while fields travel, and radiation from one charge to another. Momentum of
    the charges alone is not conserved, because the field itself carries
    momentum.

## Measurements (atom tabs)

Temperature is measured from the ensemble, never per particle: ⟨KE⟩ with 2 or
3 degrees of freedom, each particle's velocity taken relative to the flow of
the other particles in its region (or of the whole box when its region holds
too few, or the box's own frame when the box does). The others' mean velocity
jitters too, so each energy is divided by (1 + m/M), M the mass of those
others, which makes the reading exact in equilibrium; a lone particle reads its
own energy. It is shown in eV, kelvin and degrees Celsius, as a kinetic
temperature: a true temperature only in equilibrium, when the energies follow
the Maxwell–Boltzmann curve and the species agree. The side charts show:

- the kinetic energy distribution against Maxwell–Boltzmann (in 2D or 3D);
- phase space (x, vₓ);
- level populations against Boltzmann (Bohr tab), or bound-pair binding
  energies (classical tab);
- the line shifts caused by the fields (Bohr tab, while a field is on);
- the emitted spectrum.

The energy error counts kinetic + potential + internal + radiated energy (with
the Schott energy of radiation reaction), plus the work done from outside
(fields switched or tuned, heat exchanged with the walls), so it measures only
the integrator.

## Units (atom tabs)

The astronomical tabs give their own units in their sections above. The atom
tabs use pixel, frame, proton mass, elementary charge, and Rydberg (13.6 eV).
The Bohr radius is a₀ = 0.5 px and ke·e² = 2·Ry·a₀, so a classical circular
orbit of radius n²·a₀ has exactly the Bohr energy, which keeps one consistent
energy ledger.

## Viewing

Drag the frame to move around (in 3D: to rotate, with x right, y down and z
into the screen at the start; shift-drag or two fingers pan), zoom with the
wheel, a pinch or the − / + buttons, and ⌖ recentres on the system's centre of
mass. ⤢ (or a double-click on the frame) fills the screen with the simulation; the charts then float
over it, nearly transparent, and the controls hide after a few seconds until
you tap the screen or move the mouse.

The starting conditions sit in a column beside the frame, one button per
category (for example particles, masses, temperature, space), each opening its
own panel. They are locked while a run goes on, because they only matter at
the start; New setup unlocks them. "About this model", at the foot of the
column, opens the tab's summary and its limits. In the Galaxy and Tidal tails
tabs the Hubble tuning fork sits inside the galaxy-type panel, so clicking a
shape sets the type.

Everything else changes at any time, also mid-run, from see-through controls on
the frame: the playback button (next to zoom and ⌖, once a run starts) opens
the simulation speed, the frame rate limit, the integration accuracy and (Star
cluster) the star drawing size; the atom tabs add their field panel. Panels that
open on demand close when you click outside them or press Esc.

The legend, the stats line (frames, FPS, energy error and so on) and the
tab's event counts sit in a see-through strip along the frame's bottom edge,
so the frame gets that height too.

The charts slide in from the right when a run starts or resumes, stay until you
close them with their ×, and come back when the pointer reaches the right edge
of the screen (after it has left that edge once, so closing them doesn't
reopen them). They exist only while there is a run.

Switching a live control on pops up a toast at the top centre of the screen:
what the change does, and which chart to watch. It stays longer for longer
text, waits while the pointer is on it, and closes with its ×. Adjusting a
control that is already on, or switching it off, shows none.

On computer screens the whole page is drawn at 80% of its size, as a browser
zoom of 80% would; phones keep the full size.

On a phone held upright, a tab opens showing only its preview with the intro
card over it. The starting conditions sit above the frame as a column of rows,
all closed, each opening its panel right under it. The field panel opens from a
Fields button among the frame's top controls (zoom, ⌖, playback and the tab's
own switches) and closes when you tap outside it. Once a run starts the intro
card gives way to a strip over the frame's bottom edge with the stats, the
legend and the event counts folded; the starting conditions fold into one
locked row, and the charts' explanations into "What this shows". While a run
plays, everything but the simulation fades after a few seconds and comes back
when you tap. A tap on the frame pauses or resumes, a double tap toggles
fullscreen, and holding a finger on the frame's right half plays at twice the
speed until you lift it. Pause, Step, Restart and New are in a bar at the
bottom, and "About this model" is a sheet that opens from it and closes with
its ×. Fullscreen fills the whole screen, with the world fitted to its width
and centred, so the view can be dragged anywhere on it; the charts become a
drawer from the side, with a Charts button.

## Numerics and performance

- **Velocity Verlet** with multiple time stepping (impulse r-RESPA). The force
  step uses the N-body criterion h = η·√(ε/|a|) plus a travel limit, and is
  re-evaluated before every step. Contact events (mergers) synchronize the
  half-step velocities to the contact instant before booking energy.
- **A stiffness limit** keeps close encounters resolved: h ≤ √η/ω, where ω² is
  the largest |C|/(m·(r² + ε²)^{3/2}) among a particle's partners (C = ke·q₁q₂
  or G·m₁m₂), summed on the GPU with the forces. It costs the dense tabs some
  speed (Star cluster about 0.50× → 0.41× real time) and stops isolated tight
  pairs from gaining energy.
- **Charges** also move at most η/2 of their size ε per step, and their step is
  time-symmetric: the average of the step rules at its start and its predicted
  end (from the jerk), after
  [Hut, Makino & McMillan 1995](https://ui.adsabs.harvard.edu/abs/1995ApJ...443L..93H).
  Together they keep a radiating electron's plunge through a proton from
  creating energy, and the Bohr tab's energy error under 0.1%.
- **Slow motion.** When a frame would need too many steps or more than 30 ms of
  physics, it advances less simulated time instead of losing accuracy, and the
  UI says so.
- **Exact all-pairs forces on the GPU** (WebGL2 fragment shader), with the same
  sums on the CPU when WebGL2 is missing. A pass's results (forces, stiffness,
  the rate of change of the forces) are copied into one texture on the GPU and
  read back once: each read makes the CPU wait for the GPU (about 1.2 ms), so
  one read instead of three runs the atom tabs about 1.5–2× faster.
  Per-particle time steps were measured and left out: a GPU pass costs about
  the same for 50 particles as for 600, so they would save little.
- **Hard-disk (in 3D, hard-sphere) contacts** with continuous collision
  detection on a uniform grid.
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
- `components/Simulation.js`: tabs, the starting-conditions column, the atom
  tabs' field panel, playback and stats (UI only)
- `components/Charts.js`: ensemble charts
- `components/HubbleFork.js`: the tuning-fork diagram of galaxy types
- `components/Icons.js`: the monochrome line icons
- `lib/simulation.worker.js`: simulation loop, runs off the main thread
- `lib/engine.js`: integrator, forces, external fields, the charges' own
  magnetism, soft walls and their temperature, contacts, Bohr transitions,
  field ionization, Stark and Zeeman shifts, radiation reaction and the
  emitted spectrum
- `lib/gpuForces.js`: all-pairs forces on the GPU (flat, 3D gravity or 3D charges),
  and the charges' own magnetic field in the same pass
- `lib/renderer.js`: WebGL point-sprite renderer
- `lib/photons.js`: the Bohr atom tab's photons (travel, absorption,
  stimulated emission, photoionization, walls, the white beam)
- `lib/waves.js`: the light of the Classical particles tab (retarded radiation
  fields of the charges, coloured by frequency and seen as the eye would,
  computed and drawn on the GPU)
- `lib/maxwell.js`: the Maxwell grid for the felt light (Yee scheme, charge
  clouds, current laying, resistive walls with thermal noise), on the CPU: the
  reference and the fallback
- `lib/maxwellGpu.js`: the same grid on the GPU, and its colour filters
- `lib/gridLight.js`: draws the grid's light from the five colour bands
- `lib/fft.js`: the fast Fourier transform shared by the emitted spectrum and
  the walls' spectrometer
- `lib/diagnostics.js`: temperatures, histograms, phase space, bound pairs
- `lib/physics.js`: units, constants, Bohr levels, emission rates, field units,
  ionization thresholds and the magnetism levels
- `lib/setup.js`: initial conditions (charges and hydrogen in a 2D or 3D box, star
  clusters)
- `lib/stellar.js`: stellar evolution (lifetimes, giants, white dwarfs, neutron stars)
- `lib/sph.js`: galaxy gas (SPH, cooling, star formation, supernova feedback)
- `lib/agn.js`: the galaxy's central black hole (accretion, luminosity, feedback)
- `lib/rings.js`: planetary rings (grains, Roche limit, clumps, Lagrange points)
- `lib/tidal.js`: galaxy encounters (restricted model, galaxy types, gas, halo friction)
- `lib/view.js`: the camera (2D, or 3D with rotation and perspective)
- `scripts/record-demos.mjs`: records the README animations in `docs/` (one per tab)

The original Create React App version and its backups are kept in the
[first-project](https://github.com/EberhardtRafael/first-project) repository (`backup/*` branches).
