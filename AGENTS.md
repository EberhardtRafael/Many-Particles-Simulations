<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

# Many Particles Simulation

Guide for coding agents working in this repository. It holds the rules and the
reasoning behind them. Facts that change as the project grows live in their own
sources of truth, and this file points to them:

| To find out                        | Look at                                   |
| ---------------------------------- | ----------------------------------------- |
| which tabs exist and their physics | [README.md](README.md), one section a tab |
| each tab's units and limits        | that tab's section of the README          |
| which file does what               | the Structure list in the README          |
| framework and library versions     | [package.json](package.json)              |
| available commands                 | the `scripts` in package.json             |

If this file and the code disagree, the code is right: fix this file.

## What it is

An interactive physics simulation site, one simulation per tab, live at
**https://www.sarate.com.br** (`sarate.com.br` redirects there).

## Stack

- **Next.js** with the **App Router** (`app/`), **React**, plain JavaScript (no
  TypeScript). Check `node_modules/next/dist/docs/` before using any Next.js API (see
  the block above).
- Use a Node.js version the installed Next.js supports. Its `engines` field in
  `node_modules/next/package.json` says which.
- Before assuming a test framework, linter, formatter or CSS framework exists, check
  package.json and the config files at the repo root. If one exists, use it.

## Commands

Run `npm install` first: a stale `node_modules` may hold an older Next.js. The
`scripts` in package.json are the commands; `npm run build` checks that a change
compiles.

## Linting and formatting

- ESLint is the linter (`eslint.config.mjs`) and Prettier the formatter
  (`.prettierrc.json`). `pnpm lint` and `pnpm format` run them on the whole project.
- **Every commit must pass ESLint and Prettier on its staged files.** The
  `pre-commit` hook (`.husky/pre-commit`) runs [lint-staged](https://github.com/lint-staged/lint-staged)
  (rules in `.lintstagedrc.json`): it fixes what ESLint and Prettier can fix, adds
  the fixes to the commit, and blocks the commit when ESLint reports errors it can't
  fix. Check what the hook changed after committing.
- **Every push must pass `pnpm lint`.** The `pre-push` hook (`.husky/pre-push`) runs
  it on the whole project and blocks the push when ESLint reports errors.
- The hooks are managed by [Husky](https://typicode.github.io/husky/). Its `prepare`
  script turns them on when dependencies are installed. Edit the hooks in `.husky/`,
  not in `.git/hooks/`.
- When a hook blocks you, fix the problem and try again. Don't bypass a hook with
  `--no-verify`, and don't silence a rule with `eslint-disable` unless the code is
  right and the rule is wrong; then say why in a comment.

## Architecture

The page renders one client component that holds the UI (tabs, setup panels,
playback, stats). It transfers a canvas as an OffscreenCanvas to a Web Worker,
`lib/simulation.worker.js`, which runs the simulation loop and the rendering off the
main thread. The worker uses the modules in `lib/`: shared ones (integrator, GPU
forces, renderer, diagnostics, camera) and one or more per tab.

- The UI and the worker talk only through `postMessage`. `onmessage` in the worker
  handles the UI's commands, and the worker posts results back.
- Keep physics out of `components/` and DOM code out of `lib/`.

## Rules for physics changes

- **Keep the energy ledger exact.** The displayed energy error counts kinetic +
  potential + internal + radiated energy, so it measures only the integrator. Anything
  that adds or removes energy (mergers, collisions, radiation, mass loss, friction,
  feedback) must book it. If it can't be booked, say so in the UI.
- **Conserve momentum** in contacts and mergers.
- **Don't trade accuracy for speed.** When a frame would need too many steps, the
  engine advances less simulated time ("slow motion") and reports it. Keep that
  behaviour rather than enlarging time steps.
- **Mind each tab's units.** Tabs use different units (the atom tabs work in pixels,
  the astronomical tabs in physical units). Read the tab's README section before
  changing its numbers.
- Every tab lists its own limits, both in the app and in the README. When you add a
  simplification, update both lists.
- Explain the physics in comments at the top of each module, as `lib/engine.js` does.

## Conventions

- Match the style of the surrounding code (currently 2-space indentation, double
  quotes, semicolons).
- Comments and UI text are in plain English that a student could follow.
- When you add, remove or rename a tab, a feature or a module, update the matching
  README section and its Structure list.
- When a change visibly alters what a tab shows (its look, its default run, or a new
  feature), re-record that tab's README animation in `docs/` with
  `pnpm build && pnpm demos <name>` (settings in `scripts/record-demos.mjs`).
- Commit messages are one plain sentence in the imperative. A change confined to one
  tab starts with that tab's name, for example "Rings: add a nudge button".

## Deployment

- The Vercel project is **`eberhardt-rafael-learning`**, linked to the GitHub repo
  `EberhardtRafael/LearningRepo`. Every push to `main` deploys to production.
- Vercel Authentication protects the `*.vercel.app` deployment URLs. Only the custom
  domain is public.
- Don't create another Vercel project for this repo: use `vercel link` to link to the
  existing one.

## Related repository

[first-project](https://github.com/EberhardtRafael/first-project) holds the original
Create React App version and its backups. It is no longer deployed: make changes here.
