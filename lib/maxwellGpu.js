// The Maxwell grid of maxwell.js, run on the GPU (WebGL2 fragment shaders).
// Same equations, same walls, same charge clouds, step for step: maxwell.js
// explains the physics and stays the reference (and the fallback without a
// GPU); this file only moves the work.
//
// Layout: the grid's nodes (nx+1)·(ny+1)·(nz+1) live in 2D float textures,
// one z-slice per tile, slices tiled across and down. One texel holds the
// three components of a field at one node (E on the node's three edges, B on
// its three faces, as on the CPU). Textures, all RGBA32F:
//   E: (Ex, Ey, Ez, wall heat and source work gathered since the last
//      reading; the source's edges are never in the walls)
//   B, and B one step earlier (three textures, rotated each step), with the
//      plane-wave source's work on B gathered in w
//   J: this step's currents (added up from every charge, then filtered)
// A grid step is: lay the currents (one small quad per charge and z-slice,
// added by blending), filter them (six passes), update E (with the walls'
// conduction, noise and heat), update B. The fields the charges feel are
// read in one pass (one texel per charge) and copied back to the CPU; the
// field energy and wall heat are summed on the GPU and read only on request.
// Float32 on the GPU (doubles on the CPU): the sums differ in the 7th digit.

import {
  createMaxwell,
  createSourceDriver,
  createSpectrometer,
  probeLayout,
  sourceCells,
} from "./maxwell";

const PAD = 6;
const GAP = 3;
const FOUR_PI = 4 * Math.PI;
const W = 4; // nodes per axis a piece (under a cell long) can touch
const PARTICLE_ROW = 1024; // particles per texture row
const REDUCE = 4; // block size of the summing pass

const VERTEX = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const COMMON = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform ivec3 uN;   // node counts per axis (nx + 1, ny + 1, nz + 1)
uniform int uTiles; // z-slices per row of tiles
ivec2 atlas(ivec3 p) {
  return ivec2(p.x + (p.z % uTiles) * uN.x, p.y + (p.z / uTiles) * uN.y);
}
bool inside(ivec3 p) {
  return all(greaterThanEqual(p, ivec3(0))) && all(lessThan(p, uN));
}
vec4 at(sampler2D t, ivec3 p) {
  return inside(p) ? texelFetch(t, atlas(p), 0) : vec4(0.0);
}
// The node this fragment holds (z beyond the last slice: none).
ivec3 node() {
  ivec2 f = ivec2(gl_FragCoord.xy);
  int tx = f.x / uN.x, ty = f.y / uN.y;
  return ivec3(f.x - tx * uN.x, f.y - ty * uN.y, tx + ty * uTiles);
}
// Quadratic spline weight of a point at u (cells) on a node at n.
float spl(float u, float n) {
  float d = abs(u - n);
  if (d <= 0.5) return 0.75 - d * d;
  if (d < 1.5) return 0.5 * (1.5 - d) * (1.5 - d);
  return 0.0;
}
`;

// E: vacuum update, then the walls (decay, noise, heat).
const E_SHADER = `${COMMON}
uniform sampler2D uE, uB, uJ;
uniform float uK2, uSrc;   // c²·dt/cell, 4π·dt
uniform float uSigmaDt;    // σ_max·dt/ε0
uniform float uAmp;        // sqrt(kT/(ε0·ΔV)) (0: walls at 0 K)
uniform float uHeatScale;  // ε0·ΔV/2
uniform int uReset;        // 1: the heat gathered so far has been read
uniform uint uStep;
uniform int uSrcComp;      // the source's E component (−1: no source)
uniform ivec3 uSrcLo, uSrcHi;
uniform float uSrcDE;      // its change to that component this step
uniform float uSrcWork;    // ε0·ΔV/2
out vec4 outE;
const float PADF = ${PAD}.0;
float depthAt(vec3 q) {
  vec3 n = vec3(uN - 1);
  vec3 lo = PADF - q, hi = q - (n - PADF);
  float d = max(max(max(lo.x, hi.x), max(lo.y, hi.y)), max(lo.z, hi.z));
  return clamp(d, 0.0, PADF);
}
// Random numbers: a hash of (node, component, step), then Box–Muller.
uvec3 pcg(uvec3 v) {
  v = v * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> 16u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}
float gauss(ivec3 p, uint a) {
  uvec3 h = pcg(uvec3(uint(p.x) + (uint(p.y) << 10u) + (a << 20u), uint(p.z) ^ (uStep * 3u + a), uStep));
  float u1 = (float(h.x >> 8u) + 1.0) / 16777217.0;
  float u2 = float(h.y >> 8u) / 16777216.0;
  return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
void main() {
  ivec3 p = node();
  if (p.z >= uN.z) { outE = vec4(0.0); return; }
  ivec3 n = uN - 1;
  vec4 e = at(uE, p);
  vec4 bc = at(uB, p);
  vec4 bx = at(uB, p - ivec3(1, 0, 0));
  vec4 by = at(uB, p - ivec3(0, 1, 0));
  vec4 bz = at(uB, p - ivec3(0, 0, 1));
  vec4 j = at(uJ, p);
  bvec3 ok = bvec3(
    p.x < n.x && p.y > 0 && p.y < n.y && p.z > 0 && p.z < n.z,
    p.y < n.y && p.x > 0 && p.x < n.x && p.z > 0 && p.z < n.z,
    p.z < n.z && p.x > 0 && p.x < n.x && p.y > 0 && p.y < n.y);
  vec3 before = e.xyz;
  vec3 curl = vec3(bc.z - by.z - bc.y + bz.y, bc.x - bz.x - bc.z + bx.z, bc.y - bx.y - bc.x + by.x);
  vec3 v = before + uK2 * curl - uSrc * j.xyz;
  vec3 vac = vec3(ok.x ? v.x : before.x, ok.y ? v.y : before.y, ok.z ? v.z : before.z);
  bool source = uSrcComp >= 0 && all(greaterThanEqual(p, uSrcLo)) && all(lessThanEqual(p, uSrcHi));
  if (source) vac[uSrcComp] += uSrcDE;
  vec3 after = vac;
  vec3 q = vec3(p);
  vec3 depth = vec3(depthAt(q + vec3(0.5, 0.0, 0.0)), depthAt(q + vec3(0.0, 0.5, 0.0)), depthAt(q + vec3(0.0, 0.0, 0.5)));
  float heat = 0.0;
  for (int a = 0; a < 3; a++) {
    if (!ok[a] || depth[a] <= 0.0) continue;
    float share = (depth[a] / PADF) * (depth[a] / PADF);
    float decay = exp(-uSigmaDt * share);
    float x = decay * vac[a];
    if (uAmp > 0.0) x += uAmp * sqrt(max(0.0, 1.0 - decay * decay)) * gauss(p, uint(a));
    after[a] = x;
    heat += (x - vac[a]) * (before[a] + x);
  }
  float work = source ? uSrcWork * uSrcDE * (before[uSrcComp] + after[uSrcComp]) : 0.0;
  outE = vec4(after, (uReset == 1 ? 0.0 : e.w) + uHeatScale * heat + work);
}`;

const B_SHADER = `${COMMON}
uniform sampler2D uE, uB;
uniform float uD; // dt/cell
uniform int uReset;
uniform int uSrcQ;         // the plane wave's B component (−1: none)
uniform ivec3 uSrcLo, uSrcHi;
uniform float uSrcDB, uSrcDBSum, uSrcWork; // change, change + the last one, ε0·c²·ΔV/2
out vec4 outB;
void main() {
  ivec3 p = node();
  if (p.z >= uN.z) { outB = vec4(0.0); return; }
  ivec3 n = uN - 1;
  vec4 b = at(uB, p);
  vec3 start = b.xyz;
  float w = uReset == 1 ? 0.0 : b.w;
  if (p.x < n.x && p.y < n.y && p.z < n.z) {
    vec4 e0 = at(uE, p);
    vec4 ex = at(uE, p + ivec3(1, 0, 0));
    vec4 ey = at(uE, p + ivec3(0, 1, 0));
    vec4 ez = at(uE, p + ivec3(0, 0, 1));
    b.x -= uD * (ey.z - e0.z - ez.y + e0.y);
    b.y -= uD * (ez.x - e0.x - ex.z + e0.z);
    b.z -= uD * (ex.y - e0.y - ey.x + e0.x);
  }
  if (uSrcQ >= 0 && all(greaterThanEqual(p, uSrcLo)) && all(lessThanEqual(p, uSrcHi))) {
    w += uSrcWork * uSrcDBSum * start[uSrcQ];
    b[uSrcQ] += uSrcDB;
  }
  outB = vec4(b.xyz, w);
}`;

// The light drawing (sight), on a grid twice as coarse (each coarse node
// averages 2 × 2 × 2 nodes of B). Every step adds the new B into two running
// sums: O, a triangle-weighted average of B over the last 2M steps
// (finished every M steps), and N, the first half of the next one. A
// triangle average removes the ultraviolet before B is sampled M times more
// slowly for the colour filters (it has zeros at every frequency that would
// fold onto the sampled ones).
const COARSE = `
uniform ivec3 uNC;          // coarse nodes per axis
uniform int uTilesC;
// The coarse node this fragment holds (z beyond the last slice: none).
ivec3 coarseNode() {
  ivec2 f = ivec2(gl_FragCoord.xy);
  int tx = f.x / uNC.x, ty = f.y / uNC.y;
  return ivec3(f.x - tx * uNC.x, f.y - ty * uNC.y, tx + ty * uTilesC);
}`;
const ACCUMULATE_SHADER = `${COMMON}${COARSE}
uniform sampler2D uB, uSO, uSN;
uniform float uWo, uWn;     // this step's weights in O and N
uniform int uSwap;          // 1: O was finished (O ← N, N ← 0); 2: clear both
layout(location = 0) out vec4 outO;
layout(location = 1) out vec4 outN;
void main() {
  ivec3 q = coarseNode();
  if (q.z >= uNC.z) { outO = vec4(0.0); outN = vec4(0.0); return; }
  vec3 b = vec3(0.0);
  float k = 0.0;
  for (int i = 0; i < 8; i++) {
    ivec3 p = 2 * q + ivec3(i & 1, (i >> 1) & 1, i >> 2);
    if (inside(p)) { b += at(uB, p).xyz; k += 1.0; }
  }
  b /= max(k, 1.0);
  ivec2 f = ivec2(gl_FragCoord.xy);
  vec4 o = uSwap == 2 ? vec4(0.0) : uSwap == 1 ? texelFetch(uSN, f, 0) : texelFetch(uSO, f, 0);
  vec4 m = uSwap == 0 ? texelFetch(uSN, f, 0) : vec4(0.0);
  outO = o + uWo * vec4(b, 0.0);
  outN = m + uWn * vec4(b, 0.0);
}`;

// One colour filter (every M steps): two equal band-pass filters in a row
// (each a resonance at ω0 of quality Q, the biquad of R. Bristow-Johnson's
// cookbook, transposed direct form II), so light outside the band is cut as
// 1/ω², on each component of the sampled B, and the band's energy,
// ⟨|B_band|²⟩, averaged over about half a frame.
// State: A = (s1, ⟨B²⟩), S = (s2, 0) of the first filter, T, U of the second.
const BAND_SHADER = `${COMMON}${COARSE}
uniform sampler2D uO, uA, uS, uT, uU;
uniform float uB0, uA1, uA2, uMix;
layout(location = 0) out vec4 outA;
layout(location = 1) out vec4 outS;
layout(location = 2) out vec4 outT;
layout(location = 3) out vec4 outU;
void main() {
  if (coarseNode().z >= uNC.z) {
    outA = vec4(0.0); outS = vec4(0.0); outT = vec4(0.0); outU = vec4(0.0);
    return;
  }
  ivec2 f = ivec2(gl_FragCoord.xy);
  vec3 x = texelFetch(uO, f, 0).xyz;
  vec4 a = texelFetch(uA, f, 0), s = texelFetch(uS, f, 0);
  vec3 t = texelFetch(uT, f, 0).xyz, u = texelFetch(uU, f, 0).xyz;
  vec3 y = uB0 * x + a.xyz;
  outS = vec4(-uB0 * x - uA2 * y, 0.0);
  vec3 s1 = -uA1 * y + s.xyz;
  vec3 z = uB0 * y + t;
  outT = vec4(-uA1 * z + u, 0.0);
  outU = vec4(-uB0 * y - uA2 * z, 0.0);
  outA = vec4(s1, a.w + uMix * (dot(z, z) - a.w));
}`;

// Both (1,2,1)/4 passes along one axis at once: (1,4,6,4,1)/16.
const FILTER_SHADER = `${COMMON}
uniform sampler2D uJ;
uniform ivec3 uAxis;
out vec4 outJ;
void main() {
  ivec3 p = node();
  if (p.z >= uN.z) { outJ = vec4(0.0); return; }
  outJ = 0.0625 * (at(uJ, p - 2 * uAxis) + at(uJ, p + 2 * uAxis)) + 0.25 * (at(uJ, p - uAxis) + at(uJ, p + uAxis)) + 0.375 * at(uJ, p);
}`;

// Multiply a texture's field (B, when c changes), keeping its gathered work.
const SCALE_SHADER = `${COMMON}
uniform sampler2D uT;
uniform float uF;
out vec4 outT;
void main() {
  vec4 t = texelFetch(uT, ivec2(gl_FragCoord.xy), 0);
  outT = vec4(uF * t.xyz, t.w);
}`;

// Currents: one quad per (piece, z-slice) covering the W × W nodes of that
// slice the piece can touch; each fragment adds Esirkepov's current there.
const DEPOSIT_VERTEX = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform ivec3 uN;
uniform int uTiles;
uniform sampler2D uPieces; // row 2r: (u0, v0, w0, scale), row 2r + 1: (u1, v1, w1, 0)
uniform vec2 uAtlas;       // atlas size in texels
flat out vec4 vA;
flat out vec4 vB;
flat out ivec3 vBase;
const int W = ${W};
void main() {
  int piece = gl_InstanceID / W;
  int layer = gl_InstanceID - piece * W;
  ivec2 t = ivec2(piece % ${PARTICLE_ROW}, 2 * (piece / ${PARTICLE_ROW}));
  vA = texelFetch(uPieces, t, 0);
  vB = texelFetch(uPieces, t + ivec2(0, 1), 0);
  vBase = ivec3(min(floor(vA.xyz + 0.5), floor(vB.xyz + 0.5))) - 1;
  int k = vBase.z + layer;
  ivec2 corner = ivec2(vBase.x + (k % uTiles) * uN.x, vBase.y + (k / uTiles) * uN.y);
  int c = gl_VertexID;
  vec2 q = vec2(float(c == 1 || c == 4 || c == 5), float(c == 2 || c == 3 || c == 5));
  vec2 px = vec2(corner) + q * float(W);
  gl_Position = vec4(px / uAtlas * 2.0 - 1.0, 0.0, 1.0);
}`;

const DEPOSIT_SHADER = `${COMMON}
flat in vec4 vA;
flat in vec4 vB;
flat in ivec3 vBase;
out vec4 outJ;
const int W = ${W};
void main() {
  ivec3 p = node();
  ivec3 o = p - vBase;
  vec3 b = vec3(vBase);
  // Shapes at the start (S) and their change (D) across the piece.
  vec3 S = vec3(spl(vA.x, b.x + float(o.x)), spl(vA.y, b.y + float(o.y)), spl(vA.z, b.z + float(o.z)));
  vec3 D = vec3(spl(vB.x, b.x + float(o.x)), spl(vB.y, b.y + float(o.y)), spl(vB.z, b.z + float(o.z))) - S;
  // Esirkepov: J_a at this node's a-edge = −scale·T·Σ_{m ≤ o_a} D_a(m).
  vec3 run = vec3(0.0);
  for (int m = 0; m < W - 1; m++) {
    if (m <= o.x) run.x += spl(vB.x, b.x + float(m)) - spl(vA.x, b.x + float(m));
    if (m <= o.y) run.y += spl(vB.y, b.y + float(m)) - spl(vA.y, b.y + float(m));
    if (m <= o.z) run.z += spl(vB.z, b.z + float(m)) - spl(vA.z, b.z + float(m));
  }
  float tx = S.y * S.z + 0.5 * D.y * S.z + 0.5 * S.y * D.z + D.y * D.z / 3.0;
  float ty = S.z * S.x + 0.5 * D.z * S.x + 0.5 * S.z * D.x + D.z * D.x / 3.0;
  float tz = S.x * S.y + 0.5 * D.x * S.y + 0.5 * S.x * D.y + D.x * D.y / 3.0;
  vec3 j = -vA.w * run * vec3(tx, ty, tz);
  outJ = vec4(o.x < W - 1 ? j.x : 0.0, o.y < W - 1 ? j.y : 0.0, o.z < W - 1 ? j.z : 0.0, 0.0);
}`;

// The fields each charge feels, in partial sums: row (8·g + k)·uRows + r
// holds slice k of its stencil, for E (g = 0) or the time-centred B (g = 1);
// the CPU adds the 8 slices. (Many small sums keep more of the GPU busy.)
const GATHER_SHADER = `${COMMON}
uniform sampler2D uE, uB, uO, uParticles; // particle: (u, v, w, 0) in cells
uniform int uRows, uCount;
out vec4 outF;
const float F[5] = float[5](0.0625, 0.25, 0.375, 0.25, 0.0625);
void kernels(float u, out float K8[8], out float G[8], out float Sk[8], out int lo) {
  float n0 = floor(u + 0.5);
  float K[7];
  for (int e = 0; e < 7; e++) K[e] = 0.0;
  for (int s = 0; s < 3; s++) {
    float w = spl(u, n0 - 1.0 + float(s));
    for (int f = 0; f < 5; f++) K[s + f] += w * F[f];
  }
  for (int e = 0; e < 8; e++) {
    K8[e] = e > 0 ? K[e - 1] : 0.0;
    G[e] = 0.5 * ((e > 0 ? K[e - 1] : 0.0) + (e < 7 ? K[e] : 0.0));
    Sk[e] = 0.0;
  }
  float t = u - n0 + 0.5;
  for (int f = 0; f < 5; f++) {
    Sk[1 + f] += (1.0 - t) * F[f];
    Sk[2 + f] += t * F[f];
  }
  lo = int(n0) - 4; // first edge: node lo + 1 is the kernels' first node
}
void main() {
  ivec2 f = ivec2(gl_FragCoord.xy);
  int slab = f.y / uRows;
  bool magnetic = slab >= 8;
  int k = slab - (magnetic ? 8 : 0);
  int index = f.x + ${PARTICLE_ROW} * (f.y - slab * uRows);
  if (index >= uCount) { outF = vec4(0.0); return; }
  vec4 pos = texelFetch(uParticles, ivec2(index % ${PARTICLE_ROW}, index / ${PARTICLE_ROW}), 0);
  float Kx[8], Gx[8], Sx[8], Ky[8], Gy[8], Sy[8], Kz[8], Gz[8], Sz[8];
  int lx, ly, lz;
  kernels(pos.x, Kx, Gx, Sx, lx);
  kernels(pos.y, Ky, Gy, Sy, ly);
  kernels(pos.z, Kz, Gz, Sz, lz);
  vec3 sum = vec3(0.0);
  for (int j = 0; j < 8; j++) {
    vec3 row = vec3(0.0);
    for (int i = 0; i < 8; i++) {
      ivec3 p = ivec3(lx + i, ly + j, lz + k);
      if (magnetic) {
        vec3 b = at(uB, p).xyz + at(uO, p).xyz;
        row += vec3(Kx[i] * b.x, Gx[i] * b.y, Gx[i] * b.z);
      } else {
        vec3 e = at(uE, p).xyz;
        row += vec3(Sx[i] * e.x, Kx[i] * e.y, Kx[i] * e.z);
      }
    }
    if (magnetic) sum += 0.5 * row * vec3(Gy[j] * Gz[k], Ky[j] * Gz[k], Gy[j] * Kz[k]);
    else sum += row * vec3(Ky[j] * Kz[k], Sy[j] * Kz[k], Ky[j] * Sz[k]);
  }
  outF = vec4(sum, 0.0);
}`;

// The spectrometer's probes (one fragment each, one row per step): the
// field split into arriving and leaving light, as probeValue in maxwell.js.
const PROBE_SHADER = `${COMMON}
uniform sampler2D uE, uP, uO, uInfo; // E after and before the step, B between
uniform float uC;
out vec4 outP;
void main() {
  vec4 info = texelFetch(uInfo, ivec2(int(gl_FragCoord.x), 0), 0);
  ivec3 p = ivec3(info.xyz);
  int code = int(info.w);
  int a = code % 3;
  float s = code >= 3 ? 1.0 : -1.0;
  ivec3 f = s > 0.0 ? p : p - ivec3(a == 0, a == 1, a == 2);
  int t1 = (a + 1) % 3, t2 = (a + 2) % 3;
  vec3 e = 0.5 * (at(uE, p).xyz + at(uP, p).xyz);
  vec3 b = at(uO, f).xyz;
  float b1 = s * uC * b[t2], b2 = -s * uC * b[t1];
  outP = vec4(e[t1] + b1, e[t2] + b2, e[t1] - b1, e[t2] - b2);
}`;

// Sums: one pass turns each texel into (E², B·B_before, heat, source work) and adds
// REDUCE × REDUCE of them; the CPU adds the partial sums in doubles. (With
// hot walls the box holds a million times the charges' energy as light, and
// a total kept in single precision would be off by more than the charges'
// energy changes.)
const REDUCE_FIRST = `${COMMON}
uniform sampler2D uE, uB, uO;
uniform ivec2 uSize;
uniform ivec3 uSrcLo, uSrcHi; // E.w on these nodes is source work, not heat
out vec4 outS;
void main() {
  ivec2 base = ivec2(gl_FragCoord.xy) * ${REDUCE};
  vec4 s = vec4(0.0);
  for (int j = 0; j < ${REDUCE}; j++)
    for (int i = 0; i < ${REDUCE}; i++) {
      ivec2 t = base + ivec2(i, j);
      if (t.x >= uSize.x || t.y >= uSize.y) continue;
      vec4 e = texelFetch(uE, t, 0), b = texelFetch(uB, t, 0);
      vec3 o = texelFetch(uO, t, 0).xyz;
      int tx = t.x / uN.x, ty = t.y / uN.y;
      ivec3 p = ivec3(t.x - tx * uN.x, t.y - ty * uN.y, tx + ty * uTiles);
      bool source = all(greaterThanEqual(p, uSrcLo)) && all(lessThanEqual(p, uSrcHi));
      s += vec4(dot(e.xyz, e.xyz), dot(b.xyz, o), source ? 0.0 : e.w, (source ? e.w : 0.0) + b.w);
    }
  outS = s;
}`;
function compile(gl, vertexSource, fragmentSource) {
  const make = (type, source) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const program = gl.createProgram();
  gl.attachShader(program, make(gl.VERTEX_SHADER, vertexSource));
  gl.attachShader(program, make(gl.FRAGMENT_SHADER, fragmentSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(program));
  // Locations looked up on first use (null for one the compiler dropped).
  const uniforms = new Proxy(
    {},
    {
      get: (cache, name) =>
        name in cache ? cache[name] : (cache[name] = gl.getUniformLocation(program, name)),
    },
  );
  return { program, uniforms };
}

function texture(gl, width, height, data = null) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, data);
  return t;
}

// null when the GPU can't do it (no float render targets or float blending):
// the engine then uses maxwell.js.
export function createMaxwellGpu(gl, options) {
  if (!gl || !gl.getExtension("EXT_color_buffer_float") || !gl.getExtension("EXT_float_blend"))
    return null;
  try {
    return build(gl, options);
  } catch (error) {
    console.warn("Maxwell grid on the GPU failed, using the CPU:", error);
    return null;
  }
}

function build(
  gl,
  {
    width,
    height,
    depth,
    slab = 0,
    cell,
    c,
    absorption = 1,
    kT = 0,
    gap = GAP,
    reach = 0.5 * Math.min(width, height),
    random = Math.random,
  },
) {
  const flat = !(depth > 0);
  const D = flat ? slab : depth;
  const ins = [width, height, D].map((l) => Math.max(4, Math.ceil(l / cell)) + 2 * gap);
  const nx = ins[0] + 2 * PAD,
    ny = ins[1] + 2 * PAD,
    nz = ins[2] + 2 * PAD;
  const N = [nx + 1, ny + 1, nz + 1];
  const ox = -PAD * cell - (ins[0] * cell - width) / 2;
  const oy = -PAD * cell - (ins[1] * cell - height) / 2;
  const oz = (flat ? -D / 2 : 0) - PAD * cell - (ins[2] * cell - D) / 2;
  const tiles = Math.ceil(Math.sqrt(N[2]));
  const AW = N[0] * tiles,
    AH = N[1] * Math.ceil(N[2] / tiles);
  const maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  if (AW > maxSize || AH > maxSize) throw new Error(`grid atlas ${AW}×${AH} too large`);
  const dV = cell * cell * cell;
  const eps0 = 1 / FOUR_PI;
  let dt = 0,
    perFrame = 0;
  function setTiming() {
    const limit = (0.99 * cell) / (c * Math.sqrt(3));
    perFrame = Math.ceil(1 / limit - 1e-9);
    dt = 1 / perFrame;
  }
  setTiming();

  const programs = {
    e: compile(gl, VERTEX, E_SHADER),
    b: compile(gl, VERTEX, B_SHADER),
    accumulate: compile(gl, VERTEX, ACCUMULATE_SHADER),
    band: compile(gl, VERTEX, BAND_SHADER),
    filter: compile(gl, VERTEX, FILTER_SHADER),
    scale: compile(gl, VERTEX, SCALE_SHADER),
    deposit: compile(gl, DEPOSIT_VERTEX, DEPOSIT_SHADER),
    gather: compile(gl, VERTEX, GATHER_SHADER),
    reduceFirst: compile(gl, VERTEX, REDUCE_FIRST),
    probe: compile(gl, VERTEX, PROBE_SHADER),
  };
  const vao = gl.createVertexArray();
  const fb = gl.createFramebuffer();
  const zero = new Float32Array(AW * AH * 4);
  const E = [texture(gl, AW, AH, zero), texture(gl, AW, AH, zero)];
  const B = [texture(gl, AW, AH, zero), texture(gl, AW, AH, zero), texture(gl, AW, AH, zero)];
  const J = [texture(gl, AW, AH, zero), texture(gl, AW, AH, zero)];
  // Current E and B; the third B texture is B one step earlier.
  let e = 0,
    b = 0,
    bOld = 2;
  // Sight (only while the light is drawn): the running sums O, N (two each,
  // swapped every step) and, on the coarse grid, each colour band's state.
  const SAMPLE_TIME = 0.05; // frames between samples of the smoothed B
  const ENVELOPE_TIME = 0.5; // frames the band energies are averaged over
  const NC = N.map((k) => Math.ceil(k / 2));
  const tilesC = Math.ceil(Math.sqrt(NC[2]));
  const CW = NC[0] * tilesC,
    CH = NC[1] * Math.ceil(NC[2] / tilesC);
  let sight = null;
  function enableSight(omegas, quality) {
    disableSight();
    const coarseZero = new Float32Array(CW * CH * 4);
    const coarse = () => texture(gl, CW, CH, coarseZero);
    sight = {
      omegas,
      quality,
      O: [coarse(), coarse()],
      N: [coarse(), coarse()],
      s: 0,
      bands: omegas.map(() => {
        const state = [0, 1].map(() => [coarse(), coarse(), coarse(), coarse()]);
        // One framebuffer per direction (state 0 → 1 and 1 → 0).
        return { state, fb: [makeTargets(state[1]), makeTargets(state[0])] };
      }),
      t: 0,
      phase: 0,
      swap: 2,
      M: 1,
      coef: [],
    };
    // Running sums: framebuffers writing O[1], N[1] (from O[0], N[0]) and back.
    sight.fbSum = [makeTargets([sight.O[1], sight.N[1]]), makeTargets([sight.O[0], sight.N[0]])];
    sightTiming();
  }
  function sightTiming() {
    if (!sight) return;
    sight.M = Math.max(1, Math.round(SAMPLE_TIME / dt));
    sight.phase = 0;
    sight.swap = 2;
    const T = sight.M * dt;
    sight.coef = sight.omegas.map((w0) => {
      const w = w0 * T,
        alpha = Math.sin(w) / (2 * sight.quality),
        a0 = 1 + alpha;
      return { b0: alpha / a0, a1: (-2 * Math.cos(w)) / a0, a2: (1 - alpha) / a0 };
    });
    sight.mix = Math.min(1, T / ENVELOPE_TIME);
  }
  function disableSight() {
    if (!sight) return;
    for (const t of [...sight.O, ...sight.N]) gl.deleteTexture(t);
    for (const band of sight.bands) {
      for (const t of band.state.flat()) gl.deleteTexture(t);
      for (const f of band.fb) gl.deleteFramebuffer(f);
    }
    for (const f of sight.fbSum) gl.deleteFramebuffer(f);
    sight = null;
  }
  // A framebuffer writing several textures at once, wired once (rewiring
  // one every step costs more than the pass).
  function makeTargets(textures) {
    const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    textures.forEach((t, k) =>
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + k, gl.TEXTURE_2D, t, 0),
    );
    gl.drawBuffers(textures.map((_, k) => gl.COLOR_ATTACHMENT0 + k));
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return f;
  }
  function targetsOf(f, w, h) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
  }
  // Every step: the new B into the running sums; every M steps, the
  // finished O through each colour filter.
  function accumulate(newB) {
    const { M, phase, s } = sight;
    targetsOf(sight.fbSum[s], CW, CH);
    const u = bind(programs.accumulate, { uB: newB, uSO: sight.O[s], uSN: sight.N[s] });
    gl.uniform3i(u.uNC, NC[0], NC[1], NC[2]);
    gl.uniform1i(u.uTilesC, tilesC);
    gl.uniform1f(u.uWo, (M - phase) / (M * (M + 1)));
    gl.uniform1f(u.uWn, (phase + 1) / (M * (M + 1)));
    gl.uniform1i(u.uSwap, sight.swap);
    fullScreen();
    sight.s = 1 - s;
    sight.swap = 0;
    if (++sight.phase === M) {
      sampleBands();
      sight.phase = 0;
      sight.swap = 1;
    }
  }
  // The finished O through each colour filter.
  function sampleBands() {
    const O = sight.O[sight.s];
    for (let k = 0; k < sight.bands.length; k++) {
      const band = sight.bands[k],
        cf = sight.coef[k],
        [A, S, T, U] = band.state[sight.t];
      targetsOf(band.fb[sight.t], CW, CH);
      const u = bind(programs.band, { uO: O, uA: A, uS: S, uT: T, uU: U });
      gl.uniform3i(u.uNC, NC[0], NC[1], NC[2]);
      gl.uniform1i(u.uTilesC, tilesC);
      gl.uniform1f(u.uB0, cf.b0);
      gl.uniform1f(u.uA1, cf.a1);
      gl.uniform1f(u.uA2, cf.a2);
      gl.uniform1f(u.uMix, sight.mix);
      fullScreen();
    }
    sight.t = 1 - sight.t;
  }

  // The spectrometer: probe positions, one row of readings per step on the
  // GPU (half a window of rows, then copied into the CPU's record).
  const layout = probeLayout([nx, ny, nz], cell);
  const spectrometer = createSpectrometer(layout);
  const probeInfo = texture(gl, layout.count, 1, Float32Array.from(layout.nodes));
  let probeTex = null,
    probeRows = 0,
    probeRow = 0;
  function resetSpectrometer() {
    spectrometer.reset(perFrame, dt, c);
    probeRow = 0;
    if (probeRows !== spectrometer.half) {
      if (probeTex) gl.deleteTexture(probeTex);
      probeRows = spectrometer.half;
      probeTex = texture(gl, layout.count, probeRows);
    }
  }
  // After each step: this step's readings; every half window, read back.
  function probe() {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, probeTex, 0);
    gl.viewport(0, probeRow, layout.count, 1);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    const u = bind(programs.probe, { uE: E[e], uP: E[1 - e], uO: B[bOld], uInfo: probeInfo });
    gl.uniform1f(u.uC, c);
    fullScreen();
    if (++probeRow === probeRows) {
      gl.readPixels(
        0,
        0,
        layout.count,
        probeRows,
        gl.RGBA,
        gl.FLOAT,
        spectrometer.rowsFor(probeRows),
        0,
      );
      spectrometer.commit(probeRows);
      probeRow = 0;
    }
    spectrometer.work();
  }
  // The source, and the nodes whose E.w holds its work since the last reading.
  const source = createSourceDriver({ cell, c, reach });
  let lastDB = 0;
  const NONE = [
    [1, 1, 1],
    [0, 0, 0],
  ];
  let sourceNodes = NONE; // source nodes of the E.w gathered since the last reading

  // Partial sums.
  const RW = Math.ceil(AW / REDUCE),
    RH = Math.ceil(AH / REDUCE);
  const reduceTex = texture(gl, RW, RH);
  const partial = new Float32Array(4 * RW * RH);
  // Particles and pieces (sized on first use).
  let particleTex = null,
    gatherTex = null,
    pieceTex = null;
  let particleCap = 0,
    pieceCap = 0;
  let positions = null,
    gathered = null,
    pieces = null;

  function target(tex, w, h) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.viewport(0, 0, w, h);
    // The context is shared with the renderer, which leaves blending on:
    // every grid pass writes its values, it never adds to what's there.
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
  }
  function bind(p, textures = {}) {
    gl.useProgram(p.program);
    gl.uniform3i(p.uniforms.uN, N[0], N[1], N[2]);
    gl.uniform1i(p.uniforms.uTiles, tiles);
    let unit = 0;
    for (const [name, tex] of Object.entries(textures)) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(p.uniforms[name], unit);
      unit++;
    }
    return p.uniforms;
  }
  function fullScreen() {
    gl.bindVertexArray(vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  function done() {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindVertexArray(null);
    gl.activeTexture(gl.TEXTURE0);
  }

  // -------------------------------------------------------------- deposit
  let pieceCount = 0;
  function depositAll(count, q, x0, y0, z0, x1, y1, z1) {
    // Pieces on the CPU (cheap), currents on the GPU at the next step.
    let total = 0;
    const pieceOf = (i) =>
      Math.max(
        1,
        Math.ceil(
          (1.01 *
            Math.max(
              Math.abs(x1[i] - x0[i]),
              Math.abs(y1[i] - y0[i]),
              z0 ? Math.abs(z1[i] - z0[i]) : 0,
            )) /
            cell,
        ),
      );
    for (let i = 0; i < count; i++) if (q[i]) total += pieceOf(i);
    if (total > pieceCap) {
      pieceCap = Math.max(total, 2 * pieceCap, 64);
      const rows = Math.ceil(pieceCap / PARTICLE_ROW);
      pieces = new Float32Array(PARTICLE_ROW * 2 * rows * 4);
      if (pieceTex) gl.deleteTexture(pieceTex);
      pieceTex = texture(gl, PARTICLE_ROW, 2 * rows);
    }
    const scale0 = 1 / (cell * cell * dt);
    let at = 0;
    for (let i = 0; i < count; i++) {
      if (!q[i]) continue;
      const parts = pieceOf(i);
      const ax = (x0[i] - ox) / cell,
        ay = (y0[i] - oy) / cell,
        az = ((z0 ? z0[i] : 0) - oz) / cell;
      const bx = (x1[i] - ox) / cell,
        by = (y1[i] - oy) / cell,
        bz = ((z1 ? z1[i] : 0) - oz) / cell;
      for (let p = 0; p < parts; p++, at++) {
        const s0 = p / parts,
          s1 = (p + 1) / parts;
        const col = at % PARTICLE_ROW,
          row = 2 * Math.floor(at / PARTICLE_ROW);
        const i0 = 4 * (row * PARTICLE_ROW + col),
          i1 = i0 + 4 * PARTICLE_ROW;
        pieces[i0] = ax + (bx - ax) * s0;
        pieces[i0 + 1] = ay + (by - ay) * s0;
        pieces[i0 + 2] = az + (bz - az) * s0;
        pieces[i0 + 3] = q[i] * scale0;
        pieces[i1] = ax + (bx - ax) * s1;
        pieces[i1 + 1] = ay + (by - ay) * s1;
        pieces[i1 + 2] = az + (bz - az) * s1;
        pieces[i1 + 3] = 0;
      }
    }
    pieceCount = total;
  }
  function layCurrents() {
    // Clear J, then add every piece's current.
    target(J[0], AW, AH);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!pieceCount) return false;
    const rows = Math.ceil(pieceCount / PARTICLE_ROW);
    gl.bindTexture(gl.TEXTURE_2D, pieceTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, PARTICLE_ROW, 2 * rows, gl.RGBA, gl.FLOAT, pieces, 0);
    const u = bind(programs.deposit, { uPieces: pieceTex });
    gl.uniform2f(u.uAtlas, AW, AH);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.bindVertexArray(vao);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, pieceCount * W);
    gl.disable(gl.BLEND);
    pieceCount = 0;
    return true;
  }

  // ------------------------------------------------------------------ step
  let stepCount = 0;
  let heatBase = 0; // wall heat already read back (double precision)
  let heatRead = false; // E.w holds heat already added to heatBase
  let sigmaDt = 0,
    amp = 0;
  function setWalls() {
    sigmaDt = (2 * absorption * eps0 * (c / cell) * dt) / eps0;
    amp = Math.sqrt(Math.max(kT, 0) / (eps0 * dV));
  }
  setWalls();
  resetSpectrometer();
  function step() {
    // This step's source (see sourceCells in maxwell.js).
    const drive = source.advance(dt);
    const where = drive
      ? sourceCells(source.active.kind, source.active.axis, source.active.sign, [nx, ny, nz])
      : null;
    let dE = 0,
      dB = 0;
    const k2 = (c * c * dt) / cell;
    if (where) {
      if (drive.kind === "antenna") dE = -FOUR_PI * dt * drive.current;
      else {
        const P = where.plane;
        const bIncident = (P.chi * P.sign * drive.wave(cell / (2 * c) - 0.5 * dt)) / c;
        dE = (P.sign > 0 ? -1 : 1) * P.eps * k2 * bIncident;
        dB = (P.sign > 0 ? 1 : -1) * P.eta * (dt / cell) * drive.wave(0);
      }
    }
    // E.w on other source nodes than before: read what was gathered first.
    const box = where && dE ? [where.lo, where.hi] : null;
    if (box && sourceNodes !== NONE && String(box) !== String(sourceNodes)) readAccumulated();
    if (box) sourceNodes = box;
    let j = 0;
    if (layCurrents()) {
      const axes = [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ];
      for (const axis of axes) {
        target(J[1 - j], AW, AH);
        const u = bind(programs.filter, { uJ: J[j] });
        gl.uniform3i(u.uAxis, axis[0], axis[1], axis[2]);
        fullScreen();
        j = 1 - j;
      }
    }
    // E (J[j] is zero if nothing moved: it was just cleared).
    target(E[1 - e], AW, AH);
    let u = bind(programs.e, { uE: E[e], uB: B[b], uJ: J[j] });
    gl.uniform1f(u.uK2, k2);
    gl.uniform1f(u.uSrc, FOUR_PI * dt);
    gl.uniform1f(u.uSigmaDt, sigmaDt);
    gl.uniform1f(u.uAmp, amp);
    gl.uniform1f(u.uHeatScale, 0.5 * eps0 * dV);
    gl.uniform1i(u.uReset, heatRead ? 1 : 0);
    gl.uniform1ui(u.uStep, stepCount++ >>> 0);
    gl.uniform1i(u.uSrcComp, where && dE ? where.comp : -1);
    if (where) {
      gl.uniform3i(u.uSrcLo, ...where.lo);
      gl.uniform3i(u.uSrcHi, ...where.hi);
    }
    gl.uniform1f(u.uSrcDE, dE);
    gl.uniform1f(u.uSrcWork, 0.5 * eps0 * dV);
    fullScreen();
    e = 1 - e;
    // B: the oldest texture receives the new B.
    target(B[bOld], AW, AH);
    u = bind(programs.b, { uE: E[e], uB: B[b] });
    gl.uniform1f(u.uD, dt / cell);
    gl.uniform1i(u.uReset, heatRead ? 1 : 0);
    const plane = where?.plane;
    gl.uniform1i(u.uSrcQ, plane ? plane.q : -1);
    if (plane) {
      gl.uniform3i(u.uSrcLo, ...plane.loB);
      gl.uniform3i(u.uSrcHi, ...plane.hiB);
    }
    gl.uniform1f(u.uSrcDB, dB);
    gl.uniform1f(u.uSrcDBSum, dB + lastDB);
    gl.uniform1f(u.uSrcWork, 0.5 * eps0 * c * c * dV);
    fullScreen();
    heatRead = false;
    lastDB = dB;
    source.settle();
    if (sight) accumulate(B[bOld]);
    const next = bOld;
    bOld = b;
    b = next;
    probe();
    done();
    sums = null;
  }

  // --------------------------------------------------------------- gather
  function ensureParticles(count) {
    if (count <= particleCap) return;
    particleCap = count;
    const rows = Math.ceil(count / PARTICLE_ROW);
    positions = new Float32Array(PARTICLE_ROW * rows * 4);
    gathered = new Float32Array(PARTICLE_ROW * 16 * rows * 4);
    if (particleTex) gl.deleteTexture(particleTex);
    if (gatherTex) gl.deleteTexture(gatherTex);
    particleTex = texture(gl, PARTICLE_ROW, rows);
    gatherTex = texture(gl, PARTICLE_ROW, 16 * rows);
  }
  // Queue the reading (the GPU works on it while the CPU goes on)...
  let pending = 0;
  function gatherBegin(count, q, xs, ys, zs) {
    ensureParticles(count);
    for (let i = 0; i < count; i++) {
      positions[4 * i] = (xs[i] - ox) / cell;
      positions[4 * i + 1] = (ys[i] - oy) / cell;
      positions[4 * i + 2] = ((zs ? zs[i] : 0) - oz) / cell;
      positions[4 * i + 3] = q[i] ? 1 : 0;
    }
    const rows = Math.ceil(count / PARTICLE_ROW);
    gl.bindTexture(gl.TEXTURE_2D, particleTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, PARTICLE_ROW, rows, gl.RGBA, gl.FLOAT, positions, 0);
    target(gatherTex, PARTICLE_ROW, 16 * rows);
    const u = bind(programs.gather, { uE: E[e], uB: B[b], uO: B[bOld], uParticles: particleTex });
    gl.uniform1i(u.uRows, rows);
    gl.uniform1i(u.uCount, count);
    fullScreen();
    done();
    pending = count;
  }
  // ...and collect it: out[6i … 6i + 5] = Ex, Ey, Ez, Bx, By, Bz.
  function gatherEnd(q, out) {
    const count = pending;
    const rows = Math.ceil(count / PARTICLE_ROW);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, gatherTex, 0);
    gl.readPixels(0, 0, PARTICLE_ROW, 16 * rows, gl.RGBA, gl.FLOAT, gathered, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const slab = 4 * PARTICLE_ROW * rows;
    for (let i = 0; i < count; i++) {
      const o = 6 * i;
      out.fill(0, o, o + 6);
      if (!q[i]) continue;
      for (let k = 0; k < 8; k++) {
        const e = k * slab + 4 * i,
          b = (8 + k) * slab + 4 * i;
        out[o] += gathered[e];
        out[o + 1] += gathered[e + 1];
        out[o + 2] += gathered[e + 2];
        out[o + 3] += gathered[b];
        out[o + 4] += gathered[b + 1];
        out[o + 5] += gathered[b + 2];
      }
    }
  }
  function gatherAll(count, q, xs, ys, zs, out) {
    gatherBegin(count, q, xs, ys, zs);
    gatherEnd(q, out);
  }

  // ----------------------------------------------------------------- sums
  let sums = null; // [ΣE², ΣB·B_before, Σheat, Σsource work] of the current state
  function reduce() {
    if (sums) return sums;
    target(reduceTex, RW, RH);
    const u = bind(programs.reduceFirst, { uE: E[e], uB: B[b], uO: B[bOld] });
    gl.uniform2i(u.uSize, AW, AH);
    gl.uniform3i(u.uSrcLo, ...sourceNodes[0]);
    gl.uniform3i(u.uSrcHi, ...sourceNodes[1]);
    fullScreen();
    gl.readPixels(0, 0, RW, RH, gl.RGBA, gl.FLOAT, partial, 0);
    done();
    let e2 = 0,
      b2 = 0,
      h = 0,
      w = 0;
    for (let k = 0; k < partial.length; k += 4) {
      e2 += partial[k];
      b2 += partial[k + 1];
      h += partial[k + 2];
      w += partial[k + 3];
    }
    sums = [e2, b2, h, w];
    return sums;
  }
  function energy() {
    const [e2, b2] = reduce();
    return 0.5 * eps0 * dV * (e2 + c * c * b2);
  }
  // The wall heat and source work gathered on the GPU since the last
  // reading, added to the totals (the next step starts gathering anew).
  let workBase = 0;
  function readAccumulated() {
    if (heatRead) return;
    const [, , h, w] = reduce();
    heatBase += h;
    workBase += w;
    heatRead = true;
  }
  function readHeat() {
    readAccumulated();
    return heatBase;
  }

  // ------------------------------------------------------ starting field
  // Solved on the CPU (maxwell.js, conjugate gradients in doubles), then
  // copied in. The heat already read is kept.
  function solveStatic(count, q, xs, ys, zs) {
    const cpu = createMaxwell({
      width,
      height,
      depth,
      slab,
      cell,
      c,
      absorption,
      kT: 0,
      gap,
      random,
    });
    cpu.solveStatic(count, q, xs, ys, zs);
    const [Ex, Ey, Ez] = cpu.fields();
    const data = new Float32Array(AW * AH * 4);
    const sy = N[0],
      sz = N[0] * N[1];
    for (let k = 0; k < N[2]; k++)
      for (let j = 0; j < N[1]; j++)
        for (let i = 0; i < N[0]; i++) {
          const m = i + sy * j + sz * k;
          const tx = i + (k % tiles) * N[0],
            ty = j + Math.floor(k / tiles) * N[1];
          const t = 4 * (tx + ty * AW);
          data[t] = Ex[m];
          data[t + 1] = Ey[m];
          data[t + 2] = Ez[m];
        }
    gl.bindTexture(gl.TEXTURE_2D, E[e]);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, AW, AH, gl.RGBA, gl.FLOAT, data, 0);
    for (const t of B) {
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, AW, AH, gl.RGBA, gl.FLOAT, zero, 0);
    }
    heatRead = false;
    sums = null;
    if (sight) sight.swap = 2;
    resetSpectrometer();
  }

  // A new speed of light: B (and B before) scaled by c_old/c_new, so light
  // in the box keeps going with its energy. Returns the change in energy.
  function setLightSpeed(next) {
    const before = energy();
    const f = c / next;
    for (const which of [b, bOld]) {
      // scale into the spare texture, then swap it in
      const spare = [0, 1, 2].find((t) => t !== b && t !== bOld);
      target(B[spare], AW, AH);
      const u = bind(programs.scale, { uT: B[which] });
      gl.uniform1f(u.uF, f);
      fullScreen();
      if (which === b) b = spare;
      else bOld = spare;
    }
    done();
    c = next;
    setTiming();
    sightTiming();
    setWalls();
    source.setLightSpeed(next);
    resetSpectrometer();
    sums = null;
    return energy() - before;
  }

  function dispose() {
    disableSight();
    for (const t of [
      ...E,
      ...B,
      ...J,
      reduceTex,
      particleTex,
      gatherTex,
      pieceTex,
      probeInfo,
      probeTex,
    ])
      if (t) gl.deleteTexture(t);
    for (const p of Object.values(programs)) gl.deleteProgram(p.program);
    gl.deleteFramebuffer(fb);
    gl.deleteVertexArray(vao);
  }

  return {
    gpu: true,
    depositAll,
    gatherAll,
    gatherBegin,
    gatherEnd,
    step,
    solveStatic,
    energy,
    setLightSpeed,
    setAbsorption(a) {
      absorption = a;
      setWalls();
    },
    setTemperature(t) {
      kT = t;
      setWalls();
    },
    dispose,
    // The light drawing's colour filters: band-pass resonances at omegas
    // (rad/frame) of the given quality; off again with disableSight().
    enableSight,
    disableSight,
    get sight() {
      if (!sight) return null;
      return {
        energies: sight.bands.map((band) => band.state[sight.t][0]), // ⟨B²⟩ in .w
        N: NC,
        tiles: tilesC,
        cell: 2 * cell,
        // world position of coarse node (0, 0, 0): the middle of fine nodes 0 and 1
        origin: [ox + 0.5 * cell, oy + 0.5 * cell, oz + 0.5 * cell],
      };
    },
    get dt() {
      return dt;
    },
    get perFrame() {
      return perFrame;
    },
    get c() {
      return c;
    },
    get wallHeat() {
      return readHeat();
    },
    get sourceWork() {
      readAccumulated();
      return workBase;
    },
    setSource: (request) => source.set(request),
    takeSpectrum: () => spectrometer.take(),
    cell,
    cells: ins,
    origin: [ox + PAD * cell, oy + PAD * cell, oz + PAD * cell],
    nodeOrigin: [ox, oy, oz], // world position of node (0, 0, 0)
    // For drawing the light: the textures and their layout.
    get textures() {
      return { B: B[b], O: B[bOld], N, tiles, AW, AH };
    },
  };
}
