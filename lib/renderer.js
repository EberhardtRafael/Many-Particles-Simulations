// Draws particles as anti-aliased point sprites with WebGL2 (one draw call
// for all particles). Each particle has its own size and colour, plus a
// "fill" value: 1 draws a solid disc, lower values a translucent disc with a
// bright rim (used for atoms, whose size shows their Bohr level).
// Falls back to a 2D canvas when WebGL2 is not available.
//
// The camera is described in view.js: flat (2D) or rotated with perspective
// (3D). Positions are always 3D; flat worlds pass z = 0.

import { createView, rotation } from "./view";

const VERTEX_SHADER = `#version 300 es
in vec3 aPosition;
in vec4 aStyle; // radius (world px), r, g, b
in float aFill;
uniform vec3 uCenter; // view centre (world px)
uniform mat3 uRot; // view rotation
uniform float uPersp; // camera distance (world px); 0 = flat
uniform vec2 uView; // world size shown at zoom 1
uniform float uZoom; // view magnification
uniform float uSizeZoom; // how much drawn sizes grow with the zoom
uniform float uScale; // device pixels per world pixel
// Two passes: 0 draws only soft glows (fill < 0, added together), 1 draws
// everything else on top (normal blending).
uniform int uPass;
out vec3 vColor;
out float vFill;
out float vSize;
void main() {
  vec3 p = uRot * (aPosition - uCenter);
  float k = 1.0;
  if (uPersp > 0.0) {
    float d = uPersp - p.z;
    if (d < uPersp * 0.05) { // behind the camera
      gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
      gl_PointSize = 0.0;
      vSize = 0.0;
      return;
    }
    k = uPersp / d;
  }
  vec2 clip = p.xy * k * uZoom * 2.0 / uView;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  vSize = aStyle.x > 0.0 ? max(2.0, 2.0 * aStyle.x * uScale * uSizeZoom * k + 1.0) : 0.0;
  gl_PointSize = vSize;
  // Depth cue in 3D: nearer stars a little brighter, farther ones dimmer.
  vColor = aStyle.yzw * (uPersp > 0.0 ? clamp(k * k, 0.45, 1.3) : 1.0);
  vFill = aFill;
  if ((uPass == 0) != (aFill < 0.0)) {
    gl_PointSize = 0.0;
    vSize = 0.0;
  }
}`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;
in vec3 vColor;
in float vFill;
in float vSize;
out vec4 outColor;
void main() {
  float r = length(gl_PointCoord * 2.0 - 1.0);
  float edge = 2.0 / vSize;
  float alpha = 1.0 - smoothstep(1.0 - edge, 1.0, r);
  if (alpha <= 0.0) discard;
  if (vFill <= -10.0) {
    // A solid planet (drawn first, so everything in front shows over it):
    // a sphere lit from the upper left, darker towards its edge.
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float zz = sqrt(max(0.0, 1.0 - r * r));
    float light = clamp(dot(vec3(q.x, -q.y, zz), normalize(vec3(-0.5, 0.5, 0.7))), 0.0, 1.0);
    outColor = vec4(vColor * (0.12 + 0.88 * light) * alpha, 1.0);
    return;
  }
  if (vFill < 0.0) {
    // Soft glow (gas): a Gaussian blob of strength −fill, added up.
    float g = exp(-4.0 * r * r) * (1.0 - smoothstep(0.85, 1.0, r));
    outColor = vec4(vColor * g * -vFill, 1.0);
    return;
  }
  float rim = smoothstep(1.0 - 3.0 * edge, 1.0 - edge, r);
  outColor = vec4(vColor, alpha * mix(vFill, 1.0, rim));
}`;

function program(gl) {
  const compile = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, VERTEX_SHADER));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

function createWebGLRenderer(gl, canvas, width, height, dpr) {
  const prog = program(gl);
  const aPosition = gl.getAttribLocation(prog, "aPosition");
  const aStyle = gl.getAttribLocation(prog, "aStyle");
  const aFill = gl.getAttribLocation(prog, "aFill");
  const uCenter = gl.getUniformLocation(prog, "uCenter");
  const uRot = gl.getUniformLocation(prog, "uRot");
  const uPersp = gl.getUniformLocation(prog, "uPersp");
  const uView = gl.getUniformLocation(prog, "uView");
  const uZoom = gl.getUniformLocation(prog, "uZoom");
  const uSizeZoom = gl.getUniformLocation(prog, "uSizeZoom");
  const uScale = gl.getUniformLocation(prog, "uScale");
  const uPass = gl.getUniformLocation(prog, "uPass");

  const vao = gl.createVertexArray();
  const positionBuffer = gl.createBuffer();
  const styleBuffer = gl.createBuffer();
  const fillBuffer = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
  gl.enableVertexAttribArray(aPosition);
  gl.vertexAttribPointer(aPosition, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, styleBuffer);
  gl.enableVertexAttribArray(aStyle);
  gl.vertexAttribPointer(aStyle, 4, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, fillBuffer);
  gl.enableVertexAttribArray(aFill);
  gl.vertexAttribPointer(aFill, 1, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  let positions = new Float32Array(0);
  const view = createView(width, height);

  return {
    kind: "webgl",
    view,
    // New canvas size (device px) and world size shown at zoom 1.
    resize(pixelWidth, pixelHeight, viewWidth, viewHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
      view.w = viewWidth;
      view.h = viewHeight;
    },
    // style: Float32Array (radius, r, g, b) and fill per point. Points
    // 0..n-1 take their positions from x, y, z (z may be null: flat);
    // `extra` (optional) appends more points ({ count, x, y, z }) whose
    // styles follow in style/fill. `underlay` (optional) draws first, under
    // the particles: underlay(view, R, canvasWidth, canvasHeight) (the light
    // of the Classical particles tab).
    draw(n, x, y, z, style, fill, extra, underlay) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (underlay) {
        underlay(view, rotation(view), canvas.width, canvas.height);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, canvas.width, canvas.height);
      }
      const total = n + (extra?.count || 0);
      if (!total) return;
      if (positions.length < 3 * total) positions = new Float32Array(3 * total);
      for (let i = 0; i < n; i++) {
        positions[3 * i] = x[i];
        positions[3 * i + 1] = y[i];
        positions[3 * i + 2] = z ? z[i] : 0;
      }
      for (let k = 0; k < total - n; k++) {
        positions[3 * (n + k)] = extra.x[k];
        positions[3 * (n + k) + 1] = extra.y[k];
        positions[3 * (n + k) + 2] = extra.z ? extra.z[k] : 0;
      }
      gl.useProgram(prog);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, positions.subarray(0, 3 * total), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, styleBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, style.subarray(0, 4 * total), gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, fillBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, fill.subarray(0, total), gl.DYNAMIC_DRAW);
      const R = rotation(view);
      // GLSL mat3 is column-major: pass the transpose of the row-major R.
      gl.uniformMatrix3fv(uRot, false, [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]);
      gl.uniform3f(uCenter, view.cx, view.cy, view.cz);
      gl.uniform1f(uPersp, view.persp);
      gl.uniform2f(uView, view.w, view.h);
      gl.uniform1f(uZoom, view.zoom);
      // Physical sizes (atoms, disks) scale with the zoom; exaggerated ones
      // (stars) only with its square root, so zooming in separates them.
      gl.uniform1f(uSizeZoom, view.trueSizes ? view.zoom : Math.sqrt(view.zoom));
      gl.uniform1f(uScale, canvas.width / view.w);
      gl.bindVertexArray(vao);
      // Soft glows first, added together (so overlapping gas builds up into
      // clouds), then the sharp particles on top.
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.uniform1i(uPass, 0);
      gl.drawArrays(gl.POINTS, 0, total);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.uniform1i(uPass, 1);
      gl.drawArrays(gl.POINTS, 0, total);
      gl.bindVertexArray(null);
    },
  };
}

// Fallback renderer: flat views only (3D is drawn as seen from the front).
function create2DRenderer(ctx, canvas, width, height) {
  const view = createView(width, height);
  return {
    kind: "2d",
    view,
    resize(pixelWidth, pixelHeight, viewWidth, viewHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
      view.w = viewWidth;
      view.h = viewHeight;
    },
    draw(n, x, y, z, style, fill, extra) {
      const s = canvas.width / view.w;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = "black";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.setTransform(s, 0, 0, s, 0, 0);
      ctx.translate(view.w / 2, view.h / 2);
      ctx.scale(view.zoom, view.zoom);
      ctx.translate(-view.cx, -view.cy);
      const total = n + (extra?.count || 0);
      for (let i = 0; i < total; i++) {
        const r = style[4 * i];
        if (r <= 0) continue;
        const px = i < n ? x[i] : extra.x[i - n];
        const py = i < n ? y[i] : extra.y[i - n];
        const [cr, cg, cb] = [1, 2, 3].map((k) => Math.round(style[4 * i + k] * 255));
        ctx.fillStyle = `rgba(${cr},${cg},${cb},${fill[i]})`;
        ctx.beginPath();
        ctx.arc(px, py, Math.max(r, 0.6), 0, 2 * Math.PI);
        ctx.fill();
      }
    },
  };
}

// Returns { renderer, gl }; gl is shared with the GPU force solver.
export function createRenderer(canvas, { width, height, dpr }) {
  const gl = canvas.getContext("webgl2", {
    antialias: false,
    alpha: false,
    depth: false,
    stencil: false,
    preserveDrawingBuffer: false,
    powerPreference: "high-performance",
  });
  // A canvas can't switch context types, so once WebGL2 is obtained a shader
  // failure is reported instead of falling back to 2D.
  if (gl) return { renderer: createWebGLRenderer(gl, canvas, width, height, dpr), gl };
  const ctx = canvas.getContext("2d");
  return { renderer: create2DRenderer(ctx, canvas, width, height), gl: null };
}
