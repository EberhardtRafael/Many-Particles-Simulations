// Exact all-pairs gravity + Coulomb forces on the GPU (WebGL2 fragment shader).
//
// Each particle is one texel (x, y, charge, mass) of a float texture. The
// output has one fragment per (particle, chunk): each sums the forces from one
// chunk of the other particles and writes (Fx, Fy, potential, 0) into a float
// render target. Splitting into chunks keeps the GPU busy even for a few
// thousand particles; the partial sums are added on readback.
// Same formula as the CPU loop in engine.js, no approximation (no tree codes,
// no cut-offs): the GPU just runs the N^2 pairs thousands at a time.

const TEX_WIDTH = 128;
// Aim for at least this many fragments (parallel threads) per pass.
const TARGET_FRAGMENTS = 8192;
const MAX_CHUNKS = 32;

const VERTEX_SHADER = `#version 300 es
void main() {
  // Full-screen triangle, no vertex buffers needed.
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uParticles;
uniform int uCount;
uniform int uTexWidth;
uniform int uChunkRows; // each chunk covers this many whole texture rows
uniform float uKe;
uniform float uG;
uniform float uEps2;
uniform bool u3D; // 3D gravity: the texel holds (x, y, z, mass), no charge
out vec4 outForce;

void main() {
  ivec2 frag = ivec2(gl_FragCoord.xy);
  int chunk = frag.x / uTexWidth;
  ivec2 coord = ivec2(frag.x - chunk * uTexWidth, frag.y);
  int i = coord.y * uTexWidth + coord.x;
  int totalRows = (uCount + uTexWidth - 1) / uTexWidth;
  int rowStart = chunk * uChunkRows;
  int rowEnd = min(totalRows, rowStart + uChunkRows);
  if (i >= uCount || rowStart >= rowEnd) { outForce = vec4(0.0); return; }

  vec4 pi = texelFetch(uParticles, coord, 0);
  float qi = u3D ? 0.0 : uKe * pi.z;
  float mi = uG * pi.w;
  vec3 ri = u3D ? pi.xyz : vec3(pi.xy, 0.0);
  vec3 force = vec3(0.0);
  float pe = 0.0;

  for (int row = rowStart; row < rowEnd; row++) {
    int cols = min(uTexWidth, uCount - row * uTexWidth);
    for (int col = 0; col < cols; col++) {
      vec4 pj = texelFetch(uParticles, ivec2(col, row), 0);
      // C > 0 repels, C < 0 attracts.
      float c = (u3D ? 0.0 : qi * pj.z) - mi * pj.w;
      vec3 d = ri - (u3D ? pj.xyz : vec3(pj.xy, 0.0));
      float invR = inversesqrt(dot(d, d) + uEps2);
      force += (c * invR * invR * invR) * d;
      pe += c * invR;
    }
  }
  // Remove the self-interaction term (its force is already zero since d = 0).
  if (coord.y >= rowStart && coord.y < rowEnd) {
    pe -= ((u3D ? 0.0 : qi * pi.z) - mi * pi.w) * inversesqrt(uEps2);
  }

  outForce = vec4(force.xy, pe, force.z);
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(shader));
  }
  return shader;
}

function link(gl, vs, fs) {
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  return program;
}

function floatTexture(gl, width, height, data) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, data);
  return tex;
}

// Returns a factory for engine.js, or null if this GPU can't do float compute.
export function gpuForceSolverFactory(gl) {
  if (!gl || !gl.getExtension("EXT_color_buffer_float")) return null;

  let program;
  try {
    program = link(gl, VERTEX_SHADER, FRAGMENT_SHADER);
  } catch (error) {
    console.warn("GPU force shader failed, using CPU:", error);
    return null;
  }
  const uniforms = Object.fromEntries(
    ["uParticles", "uCount", "uTexWidth", "uChunkRows", "uKe", "uG", "uEps2", "u3D"].map((name) => [
      name,
      gl.getUniformLocation(program, name),
    ]),
  );
  const vao = gl.createVertexArray();

  return ({ n, gravity, electric, softening2 }) => {
    const width = Math.min(n, TEX_WIDTH);
    const height = Math.ceil(n / width);
    const input = new Float32Array(width * height * 4);
    // Chunks are whole texture rows, so the shader loop has no branches.
    const wanted = Math.max(1, Math.min(MAX_CHUNKS, Math.ceil(TARGET_FRAGMENTS / n)));
    const chunkRows = Math.ceil(height / Math.min(wanted, height));
    const chunks = Math.ceil(height / chunkRows);
    const outWidth = width * chunks;
    const output = new Float32Array(outWidth * height * 4);

    const inputTex = floatTexture(gl, width, height, input);
    const outputTex = floatTexture(gl, outWidth, height, null);
    const framebuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outputTex, 0);
    const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!complete) return null;

    return {
      // Charges and masses are uploaded every time: atoms ionize and
      // recombine during a run.
      // z (optional): 3D gravity, packed where the charge goes otherwise;
      // the z force comes back in fz.
      compute(x, y, charge, mass, fx, fy, z = null, fz = null) {
        for (let i = 0; i < n; i++) {
          input[4 * i] = x[i];
          input[4 * i + 1] = y[i];
          input[4 * i + 2] = z ? z[i] : charge[i];
          input[4 * i + 3] = mass[i];
        }
        gl.bindTexture(gl.TEXTURE_2D, inputTex);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.FLOAT, input);

        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.viewport(0, 0, outWidth, height);
        gl.disable(gl.BLEND);
        gl.useProgram(program);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, inputTex);
        gl.uniform1i(uniforms.uParticles, 0);
        gl.uniform1i(uniforms.uCount, n);
        gl.uniform1i(uniforms.uTexWidth, width);
        gl.uniform1i(uniforms.uChunkRows, chunkRows);
        gl.uniform1f(uniforms.uKe, electric);
        gl.uniform1f(uniforms.uG, gravity);
        gl.uniform1f(uniforms.uEps2, softening2);
        gl.uniform1i(uniforms.u3D, z ? 1 : 0);
        gl.bindVertexArray(vao);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.readPixels(0, 0, outWidth, height, gl.RGBA, gl.FLOAT, output);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);

        // Add up the partial sums of each chunk. Output row r holds, for
        // each chunk k, the texels of particles r*width .. r*width+width-1.
        let pe = 0;
        for (let i = 0; i < n; i++) {
          const row = (i / width) | 0;
          const base = (row * outWidth + (i - row * width)) * 4;
          let sx = 0;
          let sy = 0;
          let sz = 0;
          for (let k = 0; k < chunks; k++) {
            const o = base + k * width * 4;
            sx += output[o];
            sy += output[o + 1];
            pe += output[o + 2];
            sz += output[o + 3];
          }
          fx[i] = sx;
          fy[i] = sy;
          if (fz) fz[i] = sz;
        }
        return 0.5 * pe; // each pair was counted from both sides
      },
      dispose() {
        gl.deleteTexture(inputTex);
        gl.deleteTexture(outputTex);
        gl.deleteFramebuffer(framebuffer);
      },
    };
  };
}
