<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

# Many Particles Simulation

Guide for coding agents working in this repository. [README.md](README.md) explains
the physics of each tab in detail; read the section for the tab you are changing.

## What it is

An interactive physics simulation site with six tabs:

- Star cluster (the landing tab)
- Galaxy (dark matter, gas, active nucleus)
- Tidal tails (galaxy encounters)
- Planetary rings
- Classical atom
- Bohr atom

It is live at **https://www.sarate.com.br** (`sarate.com.br` redirects there).

## Stack

- **Next.js 16** with the **App Router** (`app/`). Check `node_modules/next/dist/docs/`
  before using any Next.js API (see the block above).
- **React 19**, plain JavaScript (no TypeScript).
- **@vercel/analytics**: `<Analytics />` in `app/layout.js`.
- No test framework, linter or formatter is configured. No CSS framework: all styles
  are in `app/globals.css`.
- Node.js 20.9 or newer (Next.js 16 needs it). There is no `.nvmrc`.

## Commands

```bash
npm install     # do this first: a stale node_modules may still hold an old Next.js
npm run dev     # dev server at http://localhost:3000
npm run build   # production build; run it to check a change compiles
npm start       # serve the production build
```

## Architecture

The page renders a single client component. All physics runs off the main thread:

```
app/page.js → components/Simulation.js (UI: tabs, setup panels, playback, stats)
                 │  creates a canvas, transfers it as an OffscreenCanvas
                 ▼
              lib/simulation.worker.js (Web Worker: simulation loop + rendering)
                 ├─ lib/engine.js       integrator, forces, contacts, Bohr transitions, radiation
                 ├─ lib/gpuForces.js    exact all-pairs forces on the GPU (WebGL2)
                 ├─ lib/renderer.js     WebGL point-sprite renderer
                 ├─ lib/diagnostics.js  temperatures, histograms, phase space, bound pairs
                 └─ tab-specific modules:
                    lib/setup.js    initial conditions; GALAXY_SHAPES (galaxy types)
                    lib/stellar.js  stellar evolution
                    lib/sph.js      galaxy gas (SPH, cooling, star formation, feedback)
                    lib/agn.js      the galaxy's central black hole
                    lib/tidal.js    galaxy encounters (Toomre & Toomre restricted model)
                    lib/rings.js    planetary rings (grains, Roche limits, Lagrange points)
                    lib/physics.js  units, constants, Bohr levels, emission rates
                    lib/view.js     camera (2D, or 3D with rotation and perspective)
components/Charts.js      side charts (the worker posts the data)
components/HubbleFork.js  Hubble tuning-fork diagram of galaxy types
components/Icons.js       monochrome line icons
```

The UI and the worker talk only through `postMessage`. `onmessage` in
`lib/simulation.worker.js` handles the UI's commands, and the worker posts back
messages such as `stats`, `view` and `started`. Keep physics out of the components
and DOM code out of `lib/`.

## Rules for physics changes

- **Keep the energy ledger exact.** The displayed energy error counts kinetic +
  potential + internal + radiated energy, so it measures only the integrator. Anything
  that adds or removes energy (mergers, collisions, radiation, mass loss, friction,
  feedback) must book it. If it can't be booked, say so in the UI, as the gas tabs do.
- **Conserve momentum** in contacts and mergers.
- **Don't trade accuracy for speed.** When a frame would need too many steps, the
  engine advances less simulated time ("slow motion") and reports it. Keep that
  behaviour rather than enlarging time steps.
- **Mind each tab's units.** The atom tabs use pixels, frames, proton masses and Rydbergs
  (a₀ = 0.5 px). The star cluster uses 0.01 pc, M☉ and Myr. The galaxy uses 0.1 kpc,
  10⁹ M☉ and Myr. See the Units section of the README.
- Every tab lists its own limits, both in the app and in the README. When you add a
  simplification, update those lists.
- Explain the physics in comments at the top of the module, as `lib/engine.js` does.

## Conventions

- 2-space indentation, double quotes, semicolons.
- Comments and UI text are in plain English that a student could follow.
- When you add a tab, a feature or a module, update the matching section and the
  Structure list in `README.md`.
- Commit messages are one plain sentence in the imperative. A change confined to one tab
  starts with that tab's name, for example "Tidal tails: optional self-gravitating discs"
  or "Rings: tidal decay, a nudge button, ...".

## Deployment

- The Vercel project is **`eberhardt-rafael-learning`**, linked to the GitHub repo
  `EberhardtRafael/LearningRepo`. Every push to `main` deploys to production at
  www.sarate.com.br.
- Vercel Authentication protects the `*.vercel.app` deployment URLs. Only the custom
  domain is public.
- A second Vercel project, `learning-repo`, used to deploy the same repo. It was deleted
  in Dec 2026. Don't create another Vercel project for this repo: use
  `vercel link` to link to the existing one.

## Related repository

[first-project](https://github.com/EberhardtRafael/first-project) holds the original
Create React App version of this project and its backups (`backup/*` branches). It is
private and no longer deployed: make changes here.
