# Molecule Collisions

A 2D simulation of particles (molecules/ions) moving and colliding inside a box.
Two modes: **gravity only** (every particle attracts every other), or **gravity +
electric**, where particles can be positive (yellow), negative (red) or neutral
(white). Both forces are inverse-square, and the ratio between their constants is
the real one, ke·e² / (G·mp²) ≈ 1.24 × 10³⁶ (masses in proton masses, charges in
elementary charges). That means gravity is invisible whenever charges are present,
just as in nature.

## Numerics and performance

- **Velocity Verlet** (symplectic, time-reversible) with **multiple time
  stepping** (impulse r-RESPA): long-range forces are applied as kicks, with the
  force timestep set by the standard N-body criterion h = η·√(ε/|a|)
  (the "Integration accuracy" setting picks η). Drift and collisions are
  substepped by velocity so nothing tunnels.
- **Exact all-pairs forces on the GPU**: a WebGL2 fragment shader sums every
  pair (no tree/mesh approximation); the CPU is used for small systems.
- **Hard-disk collisions** resolved at the exact moment of contact (each
  colliding pair is rewound to contact, bounced, and replayed), detected with a
  uniform spatial grid.
- Everything runs in a **Web Worker** that renders into an OffscreenCanvas with
  WebGL point sprites, so the page never blocks.

Rough numbers on an Intel HD 620 (integrated, 2016): 1,000 particles at 60 FPS,
5,000 at ~25 FPS, 10,000 at ~16 FPS (Balanced accuracy).

## Running locally

```bash
npm install
npm run dev
```

Then open http://localhost:3000, set the initial conditions and click **Start simulation**.

## Structure

- `app/` – Next.js App Router page and layout
- `components/Simulation.js` – setup panel and playback controls (UI only)
- `lib/simulation.worker.js` – simulation loop, runs off the main thread
- `lib/engine.js` – integrator, CPU forces, collisions
- `lib/gpuForces.js` – exact all-pairs forces on the GPU (WebGL2)
- `lib/renderer.js` – WebGL point-sprite renderer (2D canvas fallback)
- `lib/particles.js` – particle types, physical constants, initial placement

The original Create React App version is kept on the `backup/original-cra` branch.
