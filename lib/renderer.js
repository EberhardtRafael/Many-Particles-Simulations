// Draws particles as anti-aliased point sprites with WebGL2 (one draw call
// for all particles). Each particle has its own size and colour, plus a
// "fill" value: 1 draws a solid disc, lower values a translucent disc with a
// bright rim (used for atoms, whose size shows their Bohr level).
// Falls back to a 2D canvas when WebGL2 is not available.

const VERTEX_SHADER = `#version 300 es
in vec2 aPosition;
in vec4 aStyle; // radius (world px), r, g, b
in float aFill;
uniform vec2 uWorld;
uniform vec2 uOffset; // top-left corner of the view (world px)
uniform float uZoom; // view magnification
uniform float uSizeZoom; // how much drawn sizes grow with the zoom
uniform float uScale; // device pixels per world pixel
out vec3 vColor;
out float vFill;
out float vSize;
void main() {
  vec2 clip = (aPosition - uOffset) * uZoom / uWorld * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  vSize = aStyle.x > 0.0 ? max(2.0, 2.0 * aStyle.x * uScale * uSizeZoom + 1.0) : 0.0;
  gl_PointSize = vSize;
  vColor = aStyle.yzw;
  vFill = aFill;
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
  const uWorld = gl.getUniformLocation(prog, "uWorld");
  const uOffset = gl.getUniformLocation(prog, "uOffset");
  const uZoom = gl.getUniformLocation(prog, "uZoom");
  const uSizeZoom = gl.getUniformLocation(prog, "uSizeZoom");
  const uScale = gl.getUniformLocation(prog, "uScale");

  const vao = gl.createVertexArray();
  const positionBuffer = gl.createBuffer();
  const styleBuffer = gl.createBuffer();
  const fillBuffer = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
  gl.enableVertexAttribArray(aPosition);
  gl.vertexAttribPointer(aPosition, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, styleBuffer);
  gl.enableVertexAttribArray(aStyle);
  gl.vertexAttribPointer(aStyle, 4, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, fillBuffer);
  gl.enableVertexAttribArray(aFill);
  gl.vertexAttribPointer(aFill, 1, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  let positions = new Float32Array(0);
  const view = { x: 0, y: 0, zoom: 1, trueSizes: true };

  return {
    kind: "webgl",
    view,
    // style: Float32Array n*4 (radius, r, g, b); fill: Float32Array n.
    draw(n, x, y, style, fill) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (!n) return;
      if (positions.length !== 2 * n) positions = new Float32Array(2 * n);
      for (let i = 0; i < n; i++) {
        positions[2 * i] = x[i];
        positions[2 * i + 1] = y[i];
      }
      gl.useProgram(prog);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, styleBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, style, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, fillBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, fill, gl.DYNAMIC_DRAW);
      gl.uniform2f(uWorld, width, height);
      gl.uniform2f(uOffset, view.x, view.y);
      gl.uniform1f(uZoom, view.zoom);
      // Physical sizes (atoms, disks) scale with the zoom; exaggerated ones
      // (stars) only with its square root, so zooming in separates them.
      gl.uniform1f(uSizeZoom, view.trueSizes ? view.zoom : Math.sqrt(view.zoom));
      gl.uniform1f(uScale, dpr);
      gl.bindVertexArray(vao);
      gl.drawArrays(gl.POINTS, 0, n);
      gl.bindVertexArray(null);
    },
  };
}

function create2DRenderer(ctx, width, height, dpr) {
  const view = { x: 0, y: 0, zoom: 1, trueSizes: true };
  return {
    kind: "2d",
    view,
    draw(n, x, y, style, fill) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = "black";
      ctx.fillRect(0, 0, width, height);
      ctx.scale(view.zoom, view.zoom);
      ctx.translate(-view.x, -view.y);
      for (let i = 0; i < n; i++) {
        const r = style[4 * i];
        if (r <= 0) continue;
        const [cr, cg, cb] = [1, 2, 3].map((k) => Math.round(style[4 * i + k] * 255));
        ctx.fillStyle = `rgba(${cr},${cg},${cb},${fill[i]})`;
        ctx.beginPath();
        ctx.arc(x[i], y[i], Math.max(r, 0.6), 0, 2 * Math.PI);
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
  return { renderer: create2DRenderer(ctx, width, height, dpr), gl: null };
}
