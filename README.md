# Molecule Collisions

A 2D simulation of particles (molecules/ions) moving and colliding inside a box.
Particles get a random charge (positive = yellow, negative = red), interact through
a 2D Coulomb force and collide with each other and the walls.

## Numerics

- **Velocity Verlet** (symplectic, time-reversible): total energy stays bounded
  instead of drifting; the "Energy drift" stat shows this live.
- **Multiple time stepping** (impulse r-RESPA): the O(N²) Coulomb force is
  recomputed only as often as the accelerations require, while the cheap
  drift + collision handling is substepped by velocity so nothing tunnels.
- **Impulse-based hard-disk collisions** with an adjustable coefficient of
  restitution, detected with a uniform spatial grid (O(N)).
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
