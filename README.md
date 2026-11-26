# Molecule Collisions

A 2D simulation of particles (molecules/ions) moving and colliding inside a box.
Two modes: **gravity only** (every particle attracts every other), or **gravity +
electric**, where particles can be positive (yellow), negative (red) or neutral
(white). Both forces are inverse-square, and the ratio between their constants is
the real one, ke·e² / (G·mp²) ≈ 1.24 × 10³⁶ (masses in proton masses, charges in
elementary charges). That means gravity is invisible whenever charges are present,
just as in nature.

## Numerics

- **Velocity Verlet** (symplectic, time-reversible): total energy stays bounded
  instead of drifting; the "Energy error" stat shows this live.
- **Multiple time stepping** (impulse r-RESPA): the O(N²) Coulomb force is
  recomputed only as often as the accelerations require, while the cheap
  drift + collision handling is substepped by velocity so nothing tunnels.
- **Hard-disk collisions** resolved at the exact moment of contact (each
  colliding pair is rewound to contact, bounced, and replayed), with an
  adjustable coefficient of restitution, detected with a uniform spatial grid.
- Plummer-softened forces, typed arrays, batched canvas drawing, and an
  animation loop that runs outside React.

## Running locally

```bash
npm install
npm run dev
```

Then open http://localhost:3000, set the initial conditions and click **Start simulation**.

## Structure

- `app/` – Next.js App Router page and layout
- `components/Simulation.js` – setup panel, playback controls and animation loop
- `lib/engine.js` – physics engine (forces, integrator, collisions, drawing)

The original Create React App version is kept on the `backup/original-cra` branch.
