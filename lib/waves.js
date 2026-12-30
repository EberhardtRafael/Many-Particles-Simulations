// The light of the Classical particles tab: the radiation field of every
// accelerating charge, as it spreads out at the speed of light and
// interferes, computed on the GPU. In a flat box it is drawn as a glowing
// sheet (the box itself); in a 3D box it is computed through the whole
// volume and drawn as glowing fog: each pixel adds up the light along its
// line of sight through the box (ray marching), so the light fills the
// cube from every viewing angle.
//
// Physics. A charge q accelerating at a radiates the far field of a slow
// point charge (the radiation part of the Liénard–Wiechert field, to lowest
// order in v/c):
//   E(r, t) = (ke·q / c²) · n × (n × a(t_r)) / R,
// where R = |r − r_q(t_r)|, n is the unit vector from the charge to r, and
// t_r = t − R/c is the retarded time: the field at r now is what the charge
// did when its light left. Its strength falls as 1/R and it is zero along
// the acceleration, strongest across it (the sin²θ pattern of Larmor's
// formula). The fields of all charges are added as vectors, so waves from
// different charges reinforce or cancel (interference); what is drawn is
// their energy density |E|² (in 3D, summed along the line of sight).
//
// Colour. Each wave is drawn in the colour of its photons, ħω, with the
// frequency the charge had when the light left (from how fast its
// acceleration changes, ω² = ⟨|da/dt|²⟩/⟨|a|²⟩ over each sample, which the
// engine measures)
// and the Doppler shift seen at that point, ω/(1 − n·v/c): bluer ahead of
// a moving charge, redder behind it. A tight orbit emits bluer light than
// a wide one, so a pair spiralling in shifts from red to violet. Where
// waves overlap, their colours mix in proportion to each one's energy;
// the brightness is still that of the summed fields. The colours are those
// of real light, as bright as the eye sees them (the photopic luminosity
// V(λ)): infrared and ultraviolet don't show, deep red and violet glow
// dimly, and the Emitted spectrum chart still shows all of it.
//
// History. The engine hands over each charge's position and mean
// acceleration every `interval` frames of simulated time (the same
// acceleration Larmor's formula uses for the energy lost). Light runs
// c·interval = 1.5 grid cells between samples, so the history covers the
// time light needs to cross the box. Beyond that the field is not drawn: it
// left the box.
//
// A change of c. Light already on its way keeps the speed, strength and
// colour it left with: the old history goes on drawing, fed with silent
// samples (no acceleration) so its wavefronts keep moving out at the old c,
// until the last of it has left the box (coast). The new light starts
// alongside it, and the two are drawn on top of each other (their
// intensities add; where they overlap they don't interfere).
//
// Simplifications (listed in the app):
// - Only the radiation field is drawn, not the charges' own electric field
//   (the Coulomb part), and it doesn't act on the charges: their energy loss
//   is Larmor's formula, which is exactly the power these waves carry away.
// - Slow charges only (no relativistic beaming), positions at the retarded
//   time found by one correction from the present ones.
// - The walls neither reflect nor absorb the light. (Bounces off them do
//   radiate: the walls push with a real force, see engine.js.)
// - The frequency is the charge's local one, not a full spectrum: exact
//   for an orbit, its typical value for other motions, and 0 (infrared) for
//   a charge whose acceleration doesn't change, as in a uniform E field.
// - Within a few cells of a charge the field is capped (the far-field
//   formula doesn't hold there).
// - The 3D field is computed on a coarser grid (VOLUME_CELLS along a side)
//   than the flat one, so the shortest waves blur out sooner there.
// Brightness is on a fixed scale: the light's intensity in real units,
// I = c·|E|²/(4π·ke) (power per area, the same units Larmor's power is
// booked in), through one tone curve that never adapts, b = (I/I_full)^γ.
// A lone charge looks dim and a radiating gas bright; more radiation (a
// smaller c) looks brighter, and at the real c the light is far too weak
// to see. In 3D a line of sight shows the light added up along it.

import { KE, REAL_MASS_RATIO, hbar, toEV } from "./physics";

// Photon energy (eV) of light at ω = 1 rad per frame, with the classical
// charges' ħ (the one the Emitted spectrum uses).
export const EV_PER_OMEGA = toEV(hbar(1 / REAL_MASS_RATIO));

const GRID_CELLS = 160; // cells along the longer side of a flat box
const VOLUME_CELLS = 48; // cells along the longest side of a 3D box
const MARCH_STEPS = 64; // samples along each line of sight through the box
const ROWS_PER_CROSSING_CELL = 1.5; // cells light runs between samples
const MAX_ROWS = 512;
const MAX_CHARGES = 2048;
const EXPOSURE_SAMPLES = 2000; // memory of the power estimate (samples)
// Tone curve: intensity I_full (Ry per frame per px²) shows at full
// brightness, and brightness goes as (I/I_full)^TONE_GAMMA, so about three
// decades below it are still visible. The default run (600 charges at
// c ÷ 30) has a mean of ~6·10⁻¹⁰.
export const FULL_INTENSITY = 2e-6;
const TONE_GAMMA = 0.6;
// In 3D a line of sight shows the light added up along it, per this length
// (px): what the eye sees through a glowing gas, so a deeper box glows more.
export const SIGHT_LENGTH = 200;

// The colour of a photon of energy ev (eV); the same as photonColor() in
// physics.js. And how bright it looks to the eye: the photopic luminosity
// function V(λ), peaking at 555 nm (Gaussian fit), so infrared and
// ultraviolet light, which the spectrum chart still shows, are invisible
// here, and deep red and violet only glow dimly.
export const SPECTRAL_GLSL = `
float eye(float ev) {
  float um = 1.23984 / max(ev, 1e-9) - 0.559;
  return 1.019 * exp(-285.4 * um * um);
}
vec3 spectral(float ev) {
  float nm = clamp(1239.84 / max(ev, 1e-9), 400.0, 700.0);
  if (nm < 440.0) return vec3((440.0 - nm) / 60.0, 0.0, 1.0);
  if (nm < 490.0) return vec3(0.0, (nm - 440.0) / 50.0, 1.0);
  if (nm < 510.0) return vec3(0.0, 1.0, (510.0 - nm) / 20.0);
  if (nm < 580.0) return vec3((nm - 510.0) / 70.0, 1.0, 0.0);
  if (nm < 645.0) return vec3(1.0, (645.0 - nm) / 65.0, 0.0);
  return vec3(1.0, 0.0, 0.0);
}`;

const FIELD_VERTEX = `#version 300 es
in vec2 aCorner;
void main() { gl_Position = vec4(aCorner * 2.0 - 1.0, 0.0, 1.0); }`;

const FIELD_FRAGMENT = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uPos; // x, y, z, q per charge (column) and sample (row)
uniform sampler2D uAcc; // mean acceleration (xyz) and frequency (w) per charge and sample
uniform int uCharges;
uniform int uRows;
uniform int uHead; // newest row
uniform int uFilled; // rows recorded so far
uniform float uRunPerRow; // px light runs between samples
uniform vec3 uOrigin; // world position of cell (0, 0, 0)
uniform vec3 uCell; // world size of a cell
uniform ivec3 uGrid; // cells along x, y, z
uniform int uTilesX; // 3D: layers side by side per row of the atlas
uniform float uRmin; // the field is capped inside this distance
uniform float uNorm; // 1/sqrt(reference energy density)
uniform float uEvPerOmega; // photon energy (eV) per unit of ω (rad/frame)
out vec4 outColor;
int rowBack(float k) { return ((uHead - int(k)) % uRows + uRows) % uRows; }
${SPECTRAL_GLSL}
void main() {
  // 3D: the layers lie side by side in one texture (an atlas); this pixel's
  // tile is its layer.
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  ivec2 tile = pixel / uGrid.xy;
  int layer = tile.y * uTilesX + tile.x;
  if (layer >= uGrid.z) { outColor = vec4(0.0); return; }
  vec2 local = gl_FragCoord.xy - vec2(tile * uGrid.xy);
  vec3 r = uOrigin + vec3(local, float(layer) + 0.5) * uCell;
  vec3 field = vec3(0.0);
  vec3 colour = vec3(0.0);
  float energy = 0.0;
  float reach = float(uFilled - 2);
  for (int i = 0; i < uCharges; i++) {
    vec4 now = texelFetch(uPos, ivec2(i, uHead), 0);
    if (now.w == 0.0) continue;
    // Retarded time: from the present distance, then once more from the
    // position the charge had then.
    float back = length(r - now.xyz) / uRunPerRow;
    if (back > reach) continue;
    float f = fract(back);
    vec3 then = mix(texelFetch(uPos, ivec2(i, rowBack(back)), 0).xyz,
                    texelFetch(uPos, ivec2(i, rowBack(back + 1.0)), 0).xyz, f);
    vec3 d = r - then;
    float R = length(d);
    back = R / uRunPerRow;
    if (back > reach) continue;
    f = fract(back);
    vec4 then4 = mix(texelFetch(uAcc, ivec2(i, rowBack(back)), 0),
                     texelFetch(uAcc, ivec2(i, rowBack(back + 1.0)), 0), f);
    vec3 a = then4.xyz;
    vec3 n = d / max(R, 1e-6);
    vec3 wave = cross(n, cross(n, a)) * (now.w / max(R, uRmin));
    field += wave;
    // Its photon energy: the charge's frequency then (from the engine),
    // Doppler-shifted by its velocity then along the line to this point
    // (in units of c: light runs uRunPerRow between samples).
    float k = floor(back);
    vec3 step = texelFetch(uPos, ivec2(i, rowBack(k)), 0).xyz
              - texelFetch(uPos, ivec2(i, rowBack(k + 1.0)), 0).xyz;
    float approach = clamp(dot(n, step) / uRunPerRow, -0.8, 0.8);
    float ev = uEvPerOmega * then4.w / (1.0 - approach);
    // Each wave's colour, as bright as it looks to the eye, counts as much
    // as its own energy here.
    // Each colour is scaled so its luminance is the eye's V(λ): a broad
    // spectrum then looks whitish, as it does to a real eye, not green.
    float e = dot(wave, wave);
    vec3 hue = spectral(ev);
    float lum = dot(hue, vec3(0.2126, 0.7152, 0.0722));
    colour += hue * (eye(ev) / max(lum, 0.05)) * e;
    energy += e;
  }
  field *= uNorm;
  // r: the energy density (the waves added as fields, so they interfere);
  // g, b, a: the mean colour of the light here as the eye sees it (each
  // wave's colour times its visibility, weighted by its energy).
  outColor = vec4(dot(field, field), colour / max(energy, 1e-30));
}`;

// The sheet, placed in the world and seen through the same camera as the
// particles (view.js), with perspective-correct texturing.
export const SHEET_VERTEX = `#version 300 es
in vec2 aCorner;
uniform vec3 uOrigin;
uniform vec2 uSize;
uniform vec3 uCenter;
uniform mat3 uRot;
uniform float uPersp;
uniform vec2 uView;
uniform float uZoom;
out vec2 vUv;
void main() {
  vUv = aCorner;
  vec3 p = uRot * (uOrigin + vec3(aCorner * uSize, 0.0) - uCenter);
  vec2 clip = p.xy * uZoom * 2.0 / uView;
  if (uPersp > 0.0) {
    float d = max(uPersp - p.z, uPersp * 0.05);
    gl_Position = vec4(clip.x * uPersp, -clip.y * uPersp, 0.0, d);
  } else {
    gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  }
}`;

export const SHEET_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D uField;
uniform float uGain;
in vec2 vUv;
out vec4 outColor;
void main() {
  vec4 cell = texture(uField, vUv);
  // The light's luminance to the eye (V(λ), averaged over its waves) dims
  // what the eye can't see before the tone curve.
  float seen = dot(cell.gba, vec3(0.2126, 0.7152, 0.0722));
  float b = pow(min(1.0, cell.r * seen * uGain), ${TONE_GAMMA.toFixed(3)});
  vec3 hue = cell.gba / max(max(max(cell.g, cell.b), cell.a), 1e-20);
  outColor = vec4(hue * b, 1.0);
}`;

// The fog: every pixel's line of sight, from the camera through the box,
// in world coordinates (the inverse of view.js's projection). Along it the
// energy density is sampled MARCH_STEPS times (trilinear from the 3D grid)
// and added up; the start is jittered per pixel so the samples don't show
// as layers.
export const VOLUME_VERTEX = `#version 300 es
in vec2 aCorner;
out vec2 vNdc;
void main() { vNdc = aCorner * 2.0 - 1.0; gl_Position = vec4(vNdc, 0.0, 1.0); }`;

export const VOLUME_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D uField; // the layers, side by side (see the field pass)
uniform ivec3 uGrid;
uniform int uTilesX;
uniform vec2 uAtlas; // atlas size in pixels
uniform vec3 uBox;
uniform vec3 uCenter;
uniform mat3 uRot;
uniform float uPersp;
uniform vec2 uView;
uniform float uZoom;
uniform float uGain;
in vec2 vNdc;
out vec4 outColor;
// One layer, filtered across x and y (kept inside its tile), and the next
// one along z, mixed: trilinear filtering by hand.
vec4 layerAt(int layer, vec2 xy) {
  vec2 grid = vec2(uGrid.xy);
  vec2 tile = vec2(float(layer % uTilesX), float(layer / uTilesX)) * grid;
  return texture(uField, (tile + clamp(xy, vec2(0.5), grid - 0.5)) / uAtlas);
}
vec4 cellAt(vec3 p) {
  vec3 cell = p / uBox * vec3(uGrid);
  float z = clamp(cell.z - 0.5, 0.0, float(uGrid.z - 1));
  int below = int(z);
  int above = min(below + 1, uGrid.z - 1);
  return mix(layerAt(below, cell.xy), layerAt(above, cell.xy), z - float(below));
}
void main() {
  vec2 s = vec2(vNdc.x, -vNdc.y) * uView / (2.0 * uZoom);
  vec3 eye = uPersp > 0.0 ? vec3(0.0, 0.0, uPersp) : vec3(s, 1e7);
  vec3 dir = uPersp > 0.0 ? vec3(s, -uPersp) : vec3(0.0, 0.0, -1.0);
  mat3 back = transpose(uRot);
  vec3 o = back * eye + uCenter;
  vec3 d = normalize(back * dir);
  // Where the line enters and leaves the box (slab method).
  vec3 safe = mix(d, vec3(1e-9), vec3(lessThan(abs(d), vec3(1e-9))));
  vec3 inv = 1.0 / safe;
  vec3 t0 = (vec3(0.0) - o) * inv;
  vec3 t1 = (uBox - o) * inv;
  vec3 lo = min(t0, t1);
  vec3 hi = max(t0, t1);
  float enter = max(max(max(lo.x, lo.y), lo.z), 0.0);
  float leave = min(min(hi.x, hi.y), hi.z);
  if (leave <= enter) { outColor = vec4(0.0); return; }
  float ds = (leave - enter) / float(${MARCH_STEPS});
  float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  vec4 sum = vec4(0.0);
  for (int k = 0; k < ${MARCH_STEPS}; k++) {
    vec3 p = o + d * (enter + (float(k) + jitter) * ds);
    vec4 cell = cellAt(p);
    sum += vec4(cell.r, cell.gba * cell.r); // colours weighted by energy
  }
  vec3 mean = sum.gba / max(sum.r, 1e-30);
  float seen = dot(mean, vec3(0.2126, 0.7152, 0.0722));
  float b = pow(min(1.0, sum.r * seen * ds * uGain), ${TONE_GAMMA.toFixed(3)});
  vec3 hue = mean / max(max(max(mean.r, mean.g), mean.b), 1e-20);
  outColor = vec4(hue * b, 1.0);
}`;

export function compile(gl, vertex, fragment) {
  const shader = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, shader(gl.VERTEX_SHADER, vertex));
  gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fragment));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

export const uniforms = (gl, p, names) =>
  Object.fromEntries(names.map((name) => [name, gl.getUniformLocation(p, name)]));

// Returns null when the GPU can't do it (no float render targets) or there
// are too many particles to follow.
export function createWaves(gl, { n, width, height, depth, lightSpeed }) {
  if (!gl || !gl.getExtension("EXT_color_buffer_float")) return null;
  const maxTexture = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  if (n > Math.min(MAX_CHARGES, maxTexture) || !(lightSpeed > 0)) return null;

  const volume = depth > 0;
  const longest = Math.max(width, height, depth);
  const cellSize = volume ? longest / VOLUME_CELLS : Math.max(width, height) / GRID_CELLS;
  const gridW = Math.max(1, Math.round(width / cellSize));
  const gridH = Math.max(1, Math.round(height / cellSize));
  const gridD = volume ? Math.max(1, Math.round(depth / cellSize)) : 1;
  const runPerRow = ROWS_PER_CROSSING_CELL * cellSize;
  const interval = runPerRow / lightSpeed; // frames of simulated time
  const diagonal = Math.hypot(width, height, depth);
  const rows = Math.min(MAX_ROWS, Math.ceil(diagonal / runPerRow) + 3);
  const planeZ = depth / 2;
  const rmin = 3 * cellSize;

  const pos = new Float32Array(n * rows * 4);
  const acc = new Float32Array(n * rows * 4);
  let head = 0;
  let filled = 0;
  let pending = 0; // rows written since the last upload
  let reference = 0; // smoothed mean energy density (relative units)
  let stale = true; // the field must be computed even without new rows
  let coastTime = 0; // simulated time not yet turned into silent samples
  let silent = 0; // silent samples since the light stopped being fed

  const fieldProgram = compile(gl, FIELD_VERTEX, FIELD_FRAGMENT);
  const drawProgram = volume
    ? compile(gl, VOLUME_VERTEX, VOLUME_FRAGMENT)
    : compile(gl, SHEET_VERTEX, SHEET_FRAGMENT);
  const fieldU = uniforms(gl, fieldProgram, [
    "uPos",
    "uAcc",
    "uCharges",
    "uRows",
    "uHead",
    "uFilled",
    "uRunPerRow",
    "uOrigin",
    "uCell",
    "uGrid",
    "uTilesX",
    "uRmin",
    "uNorm",
    "uEvPerOmega",
  ]);
  const drawU = uniforms(gl, drawProgram, [
    "uOrigin",
    "uSize",
    "uBox",
    "uGrid",
    "uTilesX",
    "uAtlas",
    "uCenter",
    "uRot",
    "uPersp",
    "uView",
    "uZoom",
    "uField",
    "uGain",
  ]);

  const dataTexture = () => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, n, rows, 0, gl.RGBA, gl.FLOAT, null);
    return t;
  };
  const posTex = dataTexture();
  const accTex = dataTexture();

  // The energy density on the grid: half floats, filtered when drawn. A
  // cube's layers lie side by side in the one 2D texture (an atlas, written
  // in a single draw: 3D textures were three times slower to render into).
  const tilesX = Math.ceil(Math.sqrt(gridD));
  const tilesY = Math.ceil(gridD / tilesX);
  const atlasW = tilesX * gridW;
  const atlasH = tilesY * gridH;
  const fieldTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, fieldTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, 0);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, atlasW, atlasH, 0, gl.RGBA, gl.HALF_FLOAT, null);
  const framebuffer = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fieldTex, 0);
  const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  if (!complete) return null;
  // The numbers stored for the field are scaled by 1/reference (to stay
  // well inside half-float range); the scale used for the last field.
  let storedScale = 1;

  const corners = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, corners);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  const vao = (p) => {
    const v = gl.createVertexArray();
    gl.bindVertexArray(v);
    gl.bindBuffer(gl.ARRAY_BUFFER, corners);
    const loc = gl.getAttribLocation(p, "aCorner");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    return v;
  };
  const fieldVao = vao(fieldProgram);
  const drawVao = vao(drawProgram);

  // Mean energy density over the box if the charges' waves added up
  // without interference: Σ q²·a²·⟨sin²θ⟩ times the mean of 1/R² (for
  // sources spread through it: ≈ 2π·ln(R_max/R_min)/area over a plane,
  // ≈ 4π·L/volume through a volume of size L). It only sets the scale of
  // the stored numbers, not the brightness.
  const geometry = volume
    ? (4 * Math.PI * 0.5 * Math.cbrt(width * height * depth)) / (width * height * depth)
    : ((2 * Math.PI) / (width * height)) * Math.log(Math.max(2, diagonal / rmin));

  function upload(texture, data, first, count) {
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      first,
      n,
      count,
      gl.RGBA,
      gl.FLOAT,
      data.subarray(first * n * 4, (first + count) * n * 4),
    );
  }

  return {
    interval,
    // Engine callback: `count` samples of the current positions and the
    // mean accelerations (sums over dt).
    record(x, y, z, charge, sumX, sumY, sumZ, dt, count, sumA2, sumJ2) {
      const inv = dt > 0 ? 1 / dt : 0;
      let power = 0;
      for (let c = 0; c < count; c++) {
        head = (head + 1) % rows;
        const base = head * n * 4;
        for (let i = 0; i < n; i++) {
          const k = base + 4 * i;
          const q = charge[i];
          pos[k] = x[i];
          pos[k + 1] = y[i];
          pos[k + 2] = z ? z[i] : 0;
          pos[k + 3] = q;
          const ax = sumX[i] * inv;
          const ay = sumY[i] * inv;
          const az = sumZ[i] * inv;
          acc[k] = ax;
          acc[k + 1] = ay;
          acc[k + 2] = az;
          // The charge's frequency over the sample, ω = √(⟨|a'|²⟩/⟨|a|²⟩).
          acc[k + 3] = sumA2 && sumA2[i] > 0 ? Math.sqrt(sumJ2[i] / sumA2[i]) : 0;
          if (c === 0 && q !== 0) power += q * q * (ax * ax + ay * ay + az * az);
        }
      }
      filled = Math.min(rows, filled + count);
      pending = Math.min(rows, pending + count);
      const mean = (2 / 3) * power * geometry;
      reference = reference > 0 ? reference + (mean - reference) / EXPOSURE_SAMPLES : mean;
    },
    // Compute the field and draw it, before the particles. view is the
    // renderer's camera, R its rotation (row-major).
    draw(view, R, canvasWidth, canvasHeight) {
      if (filled < 3 || !(reference > 0)) return;
      // The field only changes with a new sample: without one (slow motion,
      // a pause), the last one is drawn again.
      const fresh = pending > 0 || stale;
      stale = false;
      // New rows (one or two contiguous blocks of the ring).
      if (pending) {
        const first = (head - pending + 1 + rows) % rows;
        const tail = Math.min(pending, rows - first);
        upload(posTex, pos, first, tail);
        upload(accTex, acc, first, tail);
        if (pending > tail) {
          upload(posTex, pos, 0, pending - tail);
          upload(accTex, acc, 0, pending - tail);
        }
        pending = 0;
      }
      gl.disable(gl.BLEND);
      if (fresh) computeField();
      drawField(view, R, canvasWidth, canvasHeight);
    },
    // No new light any more (c changed): the light already emitted keeps
    // going for dt more frames. Returns false once all of it has left the
    // box.
    coast(dt) {
      coastTime += dt;
      const count = Math.min(rows, Math.floor(coastTime / interval));
      coastTime -= count * interval;
      for (let c = 0; c < count; c++) {
        const from = head * n * 4;
        head = (head + 1) % rows;
        const to = head * n * 4;
        pos.copyWithin(to, from, from + n * 4);
        acc.fill(0, to, to + n * 4);
      }
      filled = Math.min(rows, filled + count);
      pending = Math.min(rows, pending + count);
      silent += count;
      return silent < rows;
    },
    // Forget the history: the field starts again.
    reset() {
      filled = 0;
      pending = 0;
      reference = 0;
      stale = true;
    },
    dispose() {
      for (const t of [posTex, accTex, fieldTex]) gl.deleteTexture(t);
      gl.deleteFramebuffer(framebuffer);
      gl.deleteBuffer(corners);
      gl.deleteVertexArray(fieldVao);
      gl.deleteVertexArray(drawVao);
      gl.deleteProgram(fieldProgram);
      gl.deleteProgram(drawProgram);
    },
  };

  function computeField() {
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.viewport(0, 0, atlasW, atlasH);
    gl.useProgram(fieldProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, posTex);
    gl.uniform1i(fieldU.uPos, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, accTex);
    gl.uniform1i(fieldU.uAcc, 1);
    gl.uniform1i(fieldU.uCharges, n);
    gl.uniform1i(fieldU.uRows, rows);
    gl.uniform1i(fieldU.uHead, head);
    gl.uniform1i(fieldU.uFilled, filled);
    gl.uniform1f(fieldU.uRunPerRow, runPerRow);
    gl.uniform3f(fieldU.uOrigin, 0, 0, volume ? 0 : planeZ);
    gl.uniform3f(fieldU.uCell, width / gridW, height / gridH, volume ? depth / gridD : 0);
    gl.uniform1f(fieldU.uRmin, rmin);
    storedScale = reference;
    gl.uniform1f(fieldU.uNorm, 1 / Math.sqrt(reference));
    gl.uniform1f(fieldU.uEvPerOmega, EV_PER_OMEGA);
    gl.uniform3i(fieldU.uGrid, gridW, gridH, gridD);
    gl.uniform1i(fieldU.uTilesX, tilesX);
    gl.bindVertexArray(fieldVao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  function drawField(view, R, canvasWidth, canvasHeight) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvasWidth, canvasHeight);
    gl.useProgram(drawProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, fieldTex);
    gl.uniform1i(drawU.uField, 0);
    gl.uniform3f(drawU.uCenter, view.cx, view.cy, view.cz);
    gl.uniformMatrix3fv(drawU.uRot, false, [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]);
    gl.uniform1f(drawU.uPersp, view.persp);
    gl.uniform2f(drawU.uView, view.w, view.h);
    gl.uniform1f(drawU.uZoom, view.zoom);
    // Stored numbers to intensity, I = ke·|Σ q·n × (n × a)/R|²/(4π·c³), as
    // a share of FULL_INTENSITY; in a volume, the sum along a line of sight
    // per SIGHT_LENGTH.
    const thickness = volume ? SIGHT_LENGTH : 1;
    const toIntensity = (KE * storedScale) / (4 * Math.PI * lightSpeed ** 3);
    gl.uniform1f(drawU.uGain, toIntensity / (FULL_INTENSITY * thickness));
    if (volume) {
      gl.uniform3f(drawU.uBox, width, height, depth);
      gl.uniform3i(drawU.uGrid, gridW, gridH, gridD);
      gl.uniform1i(drawU.uTilesX, tilesX);
      gl.uniform2f(drawU.uAtlas, atlasW, atlasH);
    } else {
      gl.uniform3f(drawU.uOrigin, 0, 0, planeZ);
      gl.uniform2f(drawU.uSize, width, height);
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.bindVertexArray(drawVao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }
}
