// Drawing the light of the Maxwell grid (maxwellGpu.js), when the light acts
// on the charges: the same glowing sheet (flat box) or fog (3D box) as
// waves.js, but the light is the grid's own field, not a formula.
//
// Each cell of the box shows the light's intensity and colour the way an
// eye sees them. The grid keeps a smoothed copy of B and runs it through
// five band-pass filters (maxwellGpu.js, "sight"), centred on 450, 500, 550,
// 600 and 650 nm, each with the energy of its band, ⟨|B_band|²⟩, averaged
// over about half a frame. A band's intensity is I = c·u with the energy
// density of a wave u = ε0·c²·B² (a wave carries as much energy in B as in
// E, and charges at rest make no B, so their static fields don't glow).
// The five bands sample the light's spectrum, which gives its colour through
// the CIE 1931 colour-matching functions (the eye's three kinds of cone),
// then sRGB. Infrared and ultraviolet light, the slow magnetic fields of
// moving charges and the ultraviolet of hot walls fall outside the bands:
// invisible here, as to the eye.

import {
  EV_PER_OMEGA,
  FULL_INTENSITY,
  SIGHT_LENGTH,
  SHEET_VERTEX,
  SHEET_FRAGMENT,
  VOLUME_VERTEX,
  VOLUME_FRAGMENT,
  compile,
  uniforms,
} from "./waves";

// The colour bands: 450 to 650 nm, 50 nm apart, each two filters of
// quality 4 (about 0.15·ω0 wide), so together they cover the visible range.
const BANDS_NM = [450, 500, 550, 600, 650];
const BAND_QUALITY = 4;
// CIE 1931 colour-matching functions (x̄, ȳ, z̄) at those wavelengths. A band
// of constant quality is λ/Q wide, so its energy is the spectrum per
// wavelength times λ: each band counts with weight 1/λ (here relative to
// 550 nm) to sample the spectrum evenly.
const CIE = [
  [0.3362, 0.038, 1.7721],
  [0.0049, 0.323, 0.272],
  [0.4334, 0.995, 0.0087],
  [1.0622, 0.631, 0.0008],
  [0.2835, 0.107, 0.0],
].map((xyz, k) => xyz.map((v) => (v * 550) / BANDS_NM[k]));

const FIELD_VERTEX = `#version 300 es
in vec2 aCorner;
void main() { gl_Position = vec4(aCorner * 2.0 - 1.0, 0.0, 1.0); }`;

const FIELD_FRAGMENT = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uBand[5]; // each band's state; ⟨B²⟩ in .w (coarse grid)
uniform ivec3 uN;          // coarse nodes per axis
uniform int uTiles;        // coarse atlas: z-slices per row
uniform ivec3 uGrid;       // cells drawn per axis
uniform int uTilesX;       // drawn atlas: layers per row
uniform vec3 uOrigin;      // world position of the drawn cell (0, 0, 0)
uniform vec3 uCell;        // world size of a drawn cell
uniform vec3 uNode0;       // world position of coarse node (0, 0, 0)
uniform float uGridCell;   // coarse cell (px)
uniform float uScale;      // ε0·c³ / FULL_INTENSITY
uniform vec3 uCie[5];      // each band's (x̄, ȳ, z̄), weighted
out vec4 outColor;
ivec2 atlas(ivec3 p) {
  return ivec2(p.x + (p.z % uTiles) * uN.x, p.y + (p.z / uTiles) * uN.y);
}
// The bands' ⟨B²⟩ at coarse node p (0 outside the grid).
void energies(ivec3 p, float w, inout float e[5]) {
  if (any(lessThan(p, ivec3(0))) || any(greaterThanEqual(p, uN))) return;
  ivec2 t = atlas(p);
  e[0] += w * texelFetch(uBand[0], t, 0).w;
  e[1] += w * texelFetch(uBand[1], t, 0).w;
  e[2] += w * texelFetch(uBand[2], t, 0).w;
  e[3] += w * texelFetch(uBand[3], t, 0).w;
  e[4] += w * texelFetch(uBand[4], t, 0).w;
}
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  ivec2 tile = pixel / uGrid.xy;
  int layer = tile.y * uTilesX + tile.x;
  if (layer >= uGrid.z) { outColor = vec4(0.0); return; }
  vec2 local = gl_FragCoord.xy - vec2(tile * uGrid.xy);
  vec3 r = uOrigin + vec3(local, float(layer) + 0.5) * uCell;
  // Trilinear between the eight coarse nodes around r.
  vec3 g = (r - uNode0) / uGridCell;
  ivec3 m = ivec3(floor(g));
  vec3 f = g - vec3(m);
  float e[5] = float[5](0.0, 0.0, 0.0, 0.0, 0.0);
  for (int i = 0; i < 8; i++) {
    ivec3 o = ivec3(i & 1, (i >> 1) & 1, i >> 2);
    vec3 w = mix(1.0 - f, f, vec3(o));
    energies(m + o, w.x * w.y * w.z, e);
  }
  float total = 0.0;
  vec3 xyz = vec3(0.0);
  for (int k = 0; k < 5; k++) {
    float i = uScale * max(e[k], 0.0);
    total += i;
    xyz += i * uCie[k];
  }
  // CIE XYZ to linear sRGB (colours outside the screen's range clipped).
  vec3 rgb = max(mat3(3.2406, -0.9689, 0.0557, -1.5372, 1.8758, -0.2040, -0.4986, 0.0415, 1.0570) * xyz, 0.0);
  // r: intensity (share of FULL_INTENSITY); g, b, a: the colour as seen
  // (as bright as the eye finds it: luminance Y per unit intensity).
  outColor = vec4(total, total > 0.0 ? rgb / total : vec3(0.0));
}`;

export function createGridLight(gl, grid, { width, height, depth }) {
  if (!gl || !grid?.gpu) return null;
  const volume = depth > 0;
  const cell = grid.cell;
  const gridW = Math.max(1, Math.round(width / cell));
  const gridH = Math.max(1, Math.round(height / cell));
  const gridD = volume ? Math.max(1, Math.round(depth / cell)) : 1;
  const tilesX = Math.ceil(Math.sqrt(gridD));
  const atlasW = tilesX * gridW;
  const atlasH = Math.ceil(gridD / tilesX) * gridH;
  const planeZ = depth / 2;

  const fieldProgram = compile(gl, FIELD_VERTEX, FIELD_FRAGMENT);
  const drawProgram = volume
    ? compile(gl, VOLUME_VERTEX, VOLUME_FRAGMENT)
    : compile(gl, SHEET_VERTEX, SHEET_FRAGMENT);
  const fieldU = uniforms(gl, fieldProgram, [
    "uBand",
    "uN",
    "uTiles",
    "uGrid",
    "uTilesX",
    "uOrigin",
    "uCell",
    "uNode0",
    "uGridCell",
    "uScale",
    "uCie",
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
  grid.enableSight(
    BANDS_NM.map((nm) => 1239.84 / nm / EV_PER_OMEGA),
    BAND_QUALITY,
  );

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

  function computeField() {
    const sight = grid.sight;
    if (!sight) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.viewport(0, 0, atlasW, atlasH);
    gl.disable(gl.BLEND);
    gl.useProgram(fieldProgram);
    sight.energies.forEach((t, k) => {
      gl.activeTexture(gl.TEXTURE0 + k);
      gl.bindTexture(gl.TEXTURE_2D, t);
    });
    gl.uniform1iv(fieldU.uBand, [0, 1, 2, 3, 4]);
    gl.uniform3i(fieldU.uN, sight.N[0], sight.N[1], sight.N[2]);
    gl.uniform1i(fieldU.uTiles, sight.tiles);
    gl.uniform3i(fieldU.uGrid, gridW, gridH, gridD);
    gl.uniform1i(fieldU.uTilesX, tilesX);
    gl.uniform3f(fieldU.uOrigin, 0, 0, volume ? 0 : planeZ);
    gl.uniform3f(fieldU.uCell, width / gridW, height / gridH, volume ? depth / gridD : 0);
    const [x0, y0, z0] = sight.origin;
    gl.uniform3f(fieldU.uNode0, x0, y0, volume ? z0 : z0 + planeZ);
    gl.uniform1f(fieldU.uGridCell, sight.cell);
    const c = grid.c;
    gl.uniform1f(fieldU.uScale, (c * c * c) / (4 * Math.PI * FULL_INTENSITY));
    gl.uniform3fv(fieldU.uCie, CIE.flat());
    gl.bindVertexArray(fieldVao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.activeTexture(gl.TEXTURE0);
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
    gl.uniform1f(drawU.uGain, volume ? 1 / SIGHT_LENGTH : 1);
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

  return {
    // Drawn before the particles, with the renderer's camera (view) and
    // rotation R (row-major).
    draw(view, R, canvasWidth, canvasHeight) {
      computeField();
      drawField(view, R, canvasWidth, canvasHeight);
    },
    dispose() {
      grid.disableSight?.();
      gl.deleteTexture(fieldTex);
      gl.deleteFramebuffer(framebuffer);
      gl.deleteBuffer(corners);
      gl.deleteVertexArray(fieldVao);
      gl.deleteVertexArray(drawVao);
      gl.deleteProgram(fieldProgram);
      gl.deleteProgram(drawProgram);
    },
  };
}
