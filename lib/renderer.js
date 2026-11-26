// Draws particles as anti-aliased point sprites with WebGL2 (one draw call
// for all particles). Falls back to a batched 2D canvas when WebGL2 is not
// available.

const BACKGROUND = [0, 0, 0];

const VERTEX_SHADER = `#version 300 es
in vec2 aPosition;
in vec3 aColor;
uniform vec2 uWorld;
uniform float uPointSize;
out vec3 vColor;
void main() {
  vec2 clip = aPosition / uWorld * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  gl_PointSize = uPointSize;
  vColor = aColor;
}`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;
in vec3 vColor;
uniform float uPointSize;
out vec4 outColor;
void main() {
  float r = length(gl_PointCoord * 2.0 - 1.0);
  float edge = 2.0 / uPointSize;
  float alpha = 1.0 - smoothstep(1.0 - edge, 1.0, r);
  if (alpha <= 0.0) discard;
  outColor = vec4(vColor, alpha);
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
  const aColor = gl.getAttribLocation(prog, "aColor");
  const uWorld = gl.getUniformLocation(prog, "uWorld");
  const uPointSize = gl.getUniformLocation(prog, "uPointSize");
  const [, maxPointSize] = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);

  const vao = gl.createVertexArray();
  const positionBuffer = gl.createBuffer();
  const colorBuffer = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
  gl.enableVertexAttribArray(aPosition);
  gl.vertexAttribPointer(aPosition, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
  gl.enableVertexAttribArray(aColor);
  gl.vertexAttribPointer(aColor, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  let count = 0;
  let positions = new Float32Array(0);
  let pointSize = 2;

  return {
    kind: "webgl",
    setParticles(colors, radius) {
      count = colors.length / 3;
      positions = new Float32Array(count * 2);
      gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, colors, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, positions.byteLength, gl.DYNAMIC_DRAW);
      // At least ~2 device pixels so tiny particles stay visible.
      pointSize = Math.min(maxPointSize, Math.max(2, 2 * radius * dpr + 1));
    },
    draw(x, y) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(...BACKGROUND, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (!count) return;
      for (let i = 0; i < count; i++) {
        positions[2 * i] = x[i];
        positions[2 * i + 1] = y[i];
      }
      gl.useProgram(prog);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, positions);
      gl.uniform2f(uWorld, width, height);
      gl.uniform1f(uPointSize, pointSize);
      gl.bindVertexArray(vao);
      gl.drawArrays(gl.POINTS, 0, count);
      gl.bindVertexArray(null);
    },
    clear() {
      count = 0;
      this.draw();
    },
  };
}

function create2DRenderer(ctx, width, height, dpr) {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  let groups = [];
  let r = 1;
  return {
    kind: "2d",
    setParticles(colors, radius) {
      r = radius;
      const byColor = new Map();
      for (let i = 0; i < colors.length / 3; i++) {
        const key = `rgb(${colors[3 * i] * 255},${colors[3 * i + 1] * 255},${colors[3 * i + 2] * 255})`;
        if (!byColor.has(key)) byColor.set(key, []);
        byColor.get(key).push(i);
      }
      groups = [...byColor];
    },
    draw(x, y) {
      ctx.fillStyle = "black";
      ctx.fillRect(0, 0, width, height);
      for (const [color, indices] of groups) {
        ctx.fillStyle = color;
        ctx.beginPath();
        for (const i of indices) {
          ctx.moveTo(x[i] + r, y[i]);
          ctx.arc(x[i], y[i], r, 0, 2 * Math.PI);
        }
        ctx.fill();
      }
    },
    clear() {
      groups = [];
      this.draw();
    },
  };
}

// Returns { renderer, gl } — gl is shared with the GPU force solver.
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
