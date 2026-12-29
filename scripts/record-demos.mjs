// Records the README's demo animations: one looping animated WebP per tab,
// made from screenshots of the real app running in Chromium.
//
// Usage: pnpm build, then pnpm demos [name ...]  (no names: all of them)
// Needs: ffmpeg with libwebp on the PATH, a display (the browser runs headed,
// with its window off-screen, because headless Chromium has no GPU and the
// simulation would crawl), and the Playwright Chromium (pnpm exec playwright
// install chromium).
//
// Each demo starts the tab with the settings below, records screenshots at a
// fixed interval, and turns them into a time-lapse that fades in and out of
// black, so the loop restarts cleanly.

import { chromium } from "@playwright/test";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const PORT = 3123;
const OUT_DIR = "docs";
const OUTPUT_FPS = 24;
const QUALITY = 92; // lower qualities turn the dark sky blocky

const select = (label, value) => (page) =>
  page.locator("label.field", { hasText: label }).locator("select").selectOption(value);
const number = (label, value) => (page) =>
  page.locator("label.field", { hasText: label }).locator("input").fill(String(value));
// Range inputs can't be typed into: set the value the way React notices.
const slider = (label, value) => (page) =>
  page
    .locator("label.field", { hasText: label })
    .locator('input[type="range"]')
    .evaluate((el, v) => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(el, String(v));
      el.dispatchEvent(new Event("input", { bubbles: true }));
    }, value);

// width × height: the viewport, which is also the shape of the animation.
// seconds: how long to record; every: ms between screenshots; skip: seconds
// cut from the start; size: width of the animation in pixels; brighten
// (optional): lifts the mid-tones of dim scenes for the README, keeping the
// black sky black, without touching the simulation. turn (optional): turns a
// 3D camera by dragging this many pixels sideways between screenshots.
const DEMOS = {
  galaxy: {
    file: "hero-galaxy.webp",
    tab: "Galaxy",
    setup: [select(/^Gas/, "cloud"), select(/^Central black hole/, "seed")],
    zoomClicks: 1,
    width: 1280,
    height: 640,
    seconds: 60,
    every: 250,
    skip: 0,
    size: 800,
  },
  cluster: {
    file: "demo-star-cluster.webp",
    tab: "Star cluster",
    // Real-time evolution keeps the bright stars alive for the whole clip.
    setup: [select(/^Stellar evolution/, "real")],
    zoomClicks: 1,
    brighten: true,
    width: 1280,
    height: 720,
    seconds: 30,
    every: 200,
    skip: 0,
    size: 800,
  },
  tidal: {
    file: "demo-tidal-tails.webp",
    tab: "Tidal tails",
    setup: [],
    zoomClicks: 0,
    // Square: the galaxies meet top to bottom. Viewports stay 1280 px wide,
    // because narrower ones switch the app to its drawer layout.
    width: 1280,
    height: 1280,
    seconds: 30,
    every: 250,
    skip: 0,
    size: 600,
  },
  rings: {
    file: "demo-planetary-rings.webp",
    tab: "Planetary rings",
    setup: [],
    zoomClicks: 2,
    width: 1280,
    height: 720,
    seconds: 25,
    every: 200,
    skip: 0,
    size: 800,
  },
  classical: {
    file: "demo-classical-particles.webp",
    tab: "Classical particles",
    // Radiating charges spiral into each other and shine (radiation is on
    // at c ÷ 30 by default): the classical atom's flaw.
    setup: [],
    // The 3D cube, turning slowly so its depth shows.
    zoomClicks: 1,
    turn: 1.5,
    width: 1280,
    height: 720,
    seconds: 25,
    every: 200,
    skip: 0,
    size: 800,
  },
  bohr: {
    file: "demo-bohr-atom.webp",
    tab: "Bohr atom",
    setup: [],
    zoomClicks: 1,
    turn: 1.5,
    width: 1280,
    height: 720,
    seconds: 25,
    every: 200,
    skip: 0,
    // Translucent, overlapping atoms compress poorly: a smaller image.
    size: 640,
  },
};

// Hides the app's own controls and overlays: only the simulation is recorded.
const RECORDING_CSS = `
  .stage .controls, .view-controls, .stats, .notice, .legend, .bottombar, .field-dock, .charts-edge { visibility: hidden !important; }
  html, body { overflow: hidden !important; }
`;

const serverIsUp = () =>
  fetch(`http://localhost:${PORT}`).then(
    (r) => r.ok,
    () => false,
  );

// `next start` runs the server in a child process, so the whole process group
// is stopped, or the server would outlive this script.
const stopServer = (server) => process.kill(-server.pid, "SIGTERM");

async function startServer() {
  if (await serverIsUp()) {
    throw new Error(`Port ${PORT} is already in use: stop whatever runs there first.`);
  }
  const server = spawn("node_modules/.bin/next", ["start", "-p", String(PORT)], {
    stdio: "ignore",
    detached: true,
  });
  for (let i = 0; i < 60; i++) {
    if (await serverIsUp()) return server;
    await new Promise((r) => setTimeout(r, 500));
  }
  stopServer(server);
  throw new Error("The server didn't start: run pnpm build first.");
}

async function record(name, demo, framesDir) {
  // A fresh browser for each demo: later pages of one browser stop painting.
  const browser = await chromium.launch({
    headless: false,
    args: ["--window-position=-3000,-3000"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: demo.width, height: demo.height } });
    page.on("pageerror", (e) => console.log(`${name}: page error: ${e.message}`));
    await page.goto(`http://localhost:${PORT}`);
    // By text: on narrow screens the tabs show only icons, so they have no name.
    await page.locator('[role="tab"]', { hasText: demo.tab }).click();
    for (const step of demo.setup) await step(page);
    await page.getByRole("button", { name: /Start/ }).first().click();
    for (let k = 0; k < demo.zoomClicks; k++) {
      await page.getByRole("button", { name: "Zoom in" }).click();
    }
    await page.getByTitle("Fill the screen with the simulation").click();
    // The charts slide in at Start; close them with their ×.
    const closeCharts = page.getByRole("button", { name: "Close charts" });
    if (await closeCharts.isVisible().catch(() => false)) await closeCharts.click();
    await page.addStyleTag({ content: RECORDING_CSS });
    // A drag across the frame turns a 3D camera: hold the button down and
    // move a little before each screenshot.
    const box = await page.locator("canvas").first().boundingBox();
    let dragX = box.x + box.width * 0.3;
    if (demo.turn) {
      await page.mouse.move(dragX, box.y + box.height / 2);
      await page.mouse.down();
    }

    const t0 = Date.now();
    let i = 0;
    while (Date.now() - t0 < demo.seconds * 1000) {
      if (demo.turn) {
        dragX += demo.turn;
        await page.mouse.move(dragX, box.y + box.height / 2);
      }
      const file = path.join(framesDir, `f${String(i).padStart(4, "0")}.png`);
      await page.screenshot({ path: file, timeout: 10000 });
      i++;
      await page.waitForTimeout(Math.max(0, i * demo.every - (Date.now() - t0)));
    }
    if (demo.turn) await page.mouse.up();
    return i;
  } finally {
    await browser.close();
  }
}

function encode(demo, framesDir, frames) {
  const first = Math.round((demo.skip * 1000) / demo.every);
  const count = frames - first;
  const duration = count / OUTPUT_FPS;
  const height = Math.round((demo.size * demo.height) / demo.width / 2) * 2;
  const out = path.join(OUT_DIR, demo.file);
  execFileSync("ffmpeg", [
    ...["-loglevel", "error", "-y", "-framerate", String(OUTPUT_FPS)],
    ...["-start_number", String(first), "-i", path.join(framesDir, "f%04d.png")],
    ...["-frames:v", String(count)],
    "-vf",
    [
      `scale=${demo.size}:${height}:flags=lanczos`,
      ...(demo.brighten ? ["curves=master='0/0 0.04/0 0.3/0.55 1/1'"] : []),
      "fade=t=in:st=0:d=0.4",
      `fade=t=out:st=${(duration - 0.6).toFixed(3)}:d=0.6`,
    ].join(","),
    ...["-c:v", "libwebp_anim", "-loop", "0", "-quality", String(QUALITY)],
    ...["-compression_level", "6", "-preset", "picture"],
    out,
  ]);
  const mb = (fs.statSync(out).size / 1e6).toFixed(1);
  console.log(`${out}: ${count} frames, ${duration.toFixed(1)} s, ${mb} MB`);
}

const names = process.argv.slice(2);
for (const name of names) {
  if (!DEMOS[name]) throw new Error(`No demo "${name}". Demos: ${Object.keys(DEMOS).join(", ")}`);
}
const server = await startServer();
try {
  for (const name of names.length ? names : Object.keys(DEMOS)) {
    const framesDir = fs.mkdtempSync(path.join(os.tmpdir(), `demo-${name}-`));
    console.log(`${name}: recording ${DEMOS[name].seconds} s...`);
    const frames = await record(name, DEMOS[name], framesDir);
    encode(DEMOS[name], framesDir, frames);
    fs.rmSync(framesDir, { recursive: true, force: true });
  }
} finally {
  stopServer(server);
}
