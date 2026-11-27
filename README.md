# Molecule Collisions

A 2D simulation of particles (molecules/ions) moving and colliding inside a box.
Particles get a random charge (positive = yellow, negative = red), interact through
an electrical force and bounce off each other and the walls. Motion is integrated
with a Runge–Kutta (RK4) step.

## Running locally

```bash
npm install
npm run dev
```

Then open http://localhost:3000, enter a number of particles, press Enter and click
**Start Simulation**.

## Structure

- `app/` – Next.js App Router page and layout
- `components/Simulation.js` – simulation state, controls and rendering loop
- `components/Canvas.js`, `components/useCanvas.js` – canvas + animation-frame hook
- `lib/mechanics.js` – forces (`interaction`) and the RK4 integrator (`rungeKutta`)
