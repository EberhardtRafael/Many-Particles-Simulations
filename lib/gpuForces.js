// Exact all-pairs gravity + Coulomb forces on the GPU (WebGL2 fragment shader),
// and optionally the charges' own magnetic field in the same pass.
//
// Each particle is one texel (x, y, charge, mass) of a float texture. The
// output has one fragment per (particle, chunk): each sums the forces from one
// chunk of the other particles and writes (Fx, Fy, potential, Fz) into a
// float render target. Splitting into chunks keeps the GPU busy even for a
// few thousand particles; the partial sums are added on readback.
// With magnetism on, a second texture holds the velocities and a second
// render target receives each charge's Biot–Savart field, so forces and
// field come from one draw and one wait for the GPU, not two. The second
// target's fourth component carries each particle's stiffness, the largest
// |C|/(r² + ε²)^(3/2) among its partners (C = ke·qi·qj − G·mi·mj): divided
// by the mass it is the square of the fastest oscillation a pair can have
// (a tight orbit, or the bottom of a softened core), which sets the largest
// stable time step. The strongest pair, not the sum: the pulls of distant
// particles mostly cancel, and a sum over thousands of stars would slow the
// galaxy tabs for nothing.
// On request (the charge tabs), a third target receives the rate of change
// of each particle's pair forces, dF/dt, and how fast its tightest pair's
// stiffness changes, which the time-symmetric step sizes and the radiation
// reaction need (see engine.js); it reads the same velocity texture.
// The targets are read back in one go: the GPU copies them one above the
// other into a tall texture, which is read once. Every read makes the CPU
// wait for the GPU (about 1.2 ms each, most of a pass), so one read instead
// of three makes a pass of the charge tabs about 3× faster.
// Same formulas as the CPU loops in engine.js, no approximation (no tree
// codes, no cut-offs): the GPU just runs the N² pairs thousands at a time.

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
uniform sampler2D uVelocities; // vx, vy, vz, 0 (read with uMagnetic or uJerk)
uniform int uCount;
uniform int uTexWidth;
uniform int uChunkRows; // each chunk covers this many whole texture rows
uniform float uKe;
uniform float uG;
uniform float uEps2;
// What a texel holds: 0 = flat (x, y, charge, mass); 1 = 3D gravity
// (x, y, z, mass); 2 = 3D charges (x, y, z, charge).
uniform int uMode;
uniform bool uMagnetic;
uniform bool uJerk;
// Width s (px) of the charge clouds the Maxwell grid sees (maxwell.js); the
// grid carries their Coulomb field beyond a few cells, so each charged pair
// here gets Coulomb's law minus that cloud law. 0: plain Coulomb.
uniform float uSplit;
layout(location = 0) out vec4 outForce;
// The charges' field, without the ke/c² factor:
// sum of q_j v_j × (r_i − r_j) / (r² + ε²)^(3/2); w: the stiffness (strongest pair).
layout(location = 1) out vec4 outField;
// The rate of change of each pair force (for radiation reaction):
// sum of C·[u/(r² + ε²)^(3/2) − 3(d·u)·d/(r² + ε²)^(5/2)], u = v_i − v_j.
layout(location = 2) out vec4 outJerk;

const float SQRT2PI = 0.7978845608;
// erf to 1.5e-7 (Abramowitz & Stegun 7.1.26).
float erfApprox(float x) {
  float t = 1.0 / (1.0 + 0.3275911 * abs(x));
  float y = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
  return x < 0.0 ? -y : y;
}
// The cloud law: force factor (times C·d) and potential (times C).
vec2 cloudLaw(float r, float s) {
  float u = r / s;
  if (u < 0.5) {
    float u2 = u * u;
    float g = SQRT2PI / (s * s * s) * (1.0 / 3.0 - u2 / 10.0 + u2 * u2 / 56.0 - u2 * u2 * u2 / 432.0);
    float p = SQRT2PI / s * (1.0 - u2 / 6.0 + u2 * u2 / 40.0 - u2 * u2 * u2 / 336.0);
    return vec2(g, p);
  }
  float e = erfApprox(u * 0.7071067812);
  return vec2((e - SQRT2PI * u * exp(-0.5 * u * u)) / (r * r * r), e / r);
}

void main() {
  ivec2 frag = ivec2(gl_FragCoord.xy);
  int chunk = frag.x / uTexWidth;
  ivec2 coord = ivec2(frag.x - chunk * uTexWidth, frag.y);
  int i = coord.y * uTexWidth + coord.x;
  int totalRows = (uCount + uTexWidth - 1) / uTexWidth;
  int rowStart = chunk * uChunkRows;
  int rowEnd = min(totalRows, rowStart + uChunkRows);
  outField = vec4(0.0);
  outJerk = vec4(0.0);
  if (i >= uCount || rowStart >= rowEnd) { outForce = vec4(0.0); return; }

  vec4 pi = texelFetch(uParticles, coord, 0);
  bool planar = uMode == 0;
  float qi = planar ? uKe * pi.z : uMode == 2 ? uKe * pi.w : 0.0;
  float mi = uMode == 2 ? 0.0 : uG * pi.w;
  vec3 ri = planar ? vec3(pi.xy, 0.0) : pi.xyz;
  vec3 force = vec3(0.0);
  vec3 field = vec3(0.0);
  float pe = 0.0;
  float stiff = 0.0;
  vec3 jerk = vec3(0.0);
  float rate = 0.0;
  vec3 vi = uJerk ? texelFetch(uVelocities, coord, 0).xyz : vec3(0.0);

  for (int row = rowStart; row < rowEnd; row++) {
    int cols = min(uTexWidth, uCount - row * uTexWidth);
    for (int col = 0; col < cols; col++) {
      vec4 pj = texelFetch(uParticles, ivec2(col, row), 0);
      float qj = planar ? pj.z : pj.w;
      // C > 0 repels, C < 0 attracts.
      float c = qi * qj - mi * pj.w;
      vec3 d = ri - (planar ? vec3(pj.xy, 0.0) : pj.xyz);
      float invR = inversesqrt(dot(d, d) + uEps2);
      float invR3 = invR * invR * invR;
      force += (c * invR3) * d;
      pe += c * invR;
      if (uSplit > 0.0) {
        float ce = qi * qj; // the electric part of C only
        if (ce != 0.0) {
          vec2 law = cloudLaw(length(d), uSplit);
          force -= (ce * law.x) * d;
          pe -= ce * law.y;
        }
      }
      vec3 u = uJerk ? vi - texelFetch(uVelocities, ivec2(col, row), 0).xyz : vec3(0.0);
      float k = abs(c) * invR3;
      if (ivec2(col, row) != coord && k > stiff) {
        stiff = k;
        rate = -3.0 * dot(d, u) * invR * invR;
      }
      // The self term vanishes on its own: d = 0, so the cross product is 0.
      if (uMagnetic && qj != 0.0) {
        vec3 vj = texelFetch(uVelocities, ivec2(col, row), 0).xyz;
        field += (qj * invR3) * cross(vj, d);
      }
      // The self term vanishes too: d = 0 and u = 0.
      if (uJerk && c != 0.0) {
        jerk += c * (invR3 * u - (3.0 * dot(d, u) * invR3 * invR * invR) * d);
      }
    }
  }
  // Remove the self-interaction term (its force is already zero since d = 0).
  if (coord.y >= rowStart && coord.y < rowEnd) {
    float self = qi * (planar ? pi.z : pi.w) - mi * pi.w;
    float invEps = inversesqrt(uEps2);
    pe -= self * invEps;
    // The loop also took the cloud law's value at r = 0 off the self term.
    if (uSplit > 0.0) pe += qi * (planar ? pi.z : pi.w) * SQRT2PI / uSplit;
  }

  outForce = vec4(force.xy, pe, force.z);
  outField = vec4(field, stiff);
  outJerk = vec4(jerk, rate);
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
    [
      "uParticles",
      "uVelocities",
      "uCount",
      "uTexWidth",
      "uChunkRows",
      "uKe",
      "uG",
      "uEps2",
      "uMode",
      "uMagnetic",
      "uJerk",
      "uSplit",
    ].map((name) => [name, gl.getUniformLocation(program, name)]),
  );
  const vao = gl.createVertexArray();

  return ({ n, gravity, electric, softening2 }) => {
    const width = Math.min(n, TEX_WIDTH);
    const height = Math.ceil(n / width);
    const input = new Float32Array(width * height * 4);
    const velocities = new Float32Array(width * height * 4);
    // Chunks are whole texture rows, so the shader loop has no branches.
    const wanted = Math.max(1, Math.min(MAX_CHUNKS, Math.ceil(TARGET_FRAGMENTS / n)));
    const chunkRows = Math.ceil(height / Math.min(wanted, height));
    const chunks = Math.ceil(height / chunkRows);
    const outWidth = width * chunks;
    const block = outWidth * height * 4;
    const packed = new Float32Array(3 * block);
    const output = packed.subarray(0, block);
    const fieldOutput = packed.subarray(block, 2 * block);
    const jerkOutput = packed.subarray(2 * block, 3 * block);

    const inputTex = floatTexture(gl, width, height, input);
    const velocityTex = floatTexture(gl, width, height, velocities);
    const outputTex = floatTexture(gl, outWidth, height, null);
    const fieldTex = floatTexture(gl, outWidth, height, null);
    const jerkTex = floatTexture(gl, outWidth, height, null);
    const framebuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outputTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, fieldTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, jerkTex, 0);
    const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    const packedTex = floatTexture(gl, outWidth, 3 * height, null);
    const packedFramebuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, packedFramebuffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, packedTex, 0);
    const packedComplete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!complete || !packedComplete) return null;

    // Partial sums of one output texture into a, b, c (components 0, 1, 3
    // for forces, 0, 1, 2 for the field); returns the sum of component 2
    // for the forces (the potential).
    const gather = (out, a, b, c, third) => {
      let pe = 0;
      for (let i = 0; i < n; i++) {
        const row = (i / width) | 0;
        const base = (row * outWidth + (i - row * width)) * 4;
        let sx = 0;
        let sy = 0;
        let sz = 0;
        for (let k = 0; k < chunks; k++) {
          const o = base + k * width * 4;
          sx += out[o];
          sy += out[o + 1];
          if (third === 3) pe += out[o + 2];
          sz += out[o + third];
        }
        a[i] = sx;
        b[i] = sy;
        if (c) c[i] = sz;
      }
      return pe;
    };

    return {
      // Charges and masses are uploaded every time: atoms ionize and
      // recombine during a run.
      // z (optional): 3D, packed where the charge goes otherwise; the z
      // force comes back in fz. A texel has room for four numbers, so 3D
      // runs carry either masses (gravity) or charges (Coulomb): with
      // charges, gravity is left out. In the atom tabs it is 10³⁶ times
      // weaker, far below what single precision can even add.
      // magnetic (optional): { vx, vy, vz, bx, by, bz }; the charges' own
      // field (without ke/c²) comes back in bx, by, bz. vz may be null.
      // stiffness (optional): receives each particle's strongest |C|/(r² + ε²)^(3/2).
      // jerk (optional): { vx, vy, vz, jx, jy, jz, rate }; the rate of change
      // of the pair forces on each particle comes back in jx, jy, jz, and
      // d ln(stiffness)/dt of its tightest pair in rate (with stiffness).
      compute(
        x,
        y,
        charge,
        mass,
        fx,
        fy,
        z = null,
        fz = null,
        magnetic = null,
        stiffness = null,
        jerk = null,
        split = 0,
      ) {
        const second = !!(magnetic || stiffness);
        const mode = !z ? 0 : electric !== 0 ? 2 : 1;
        for (let i = 0; i < n; i++) {
          input[4 * i] = x[i];
          input[4 * i + 1] = y[i];
          input[4 * i + 2] = z ? z[i] : charge[i];
          input[4 * i + 3] = mode === 2 ? charge[i] : mass[i];
        }
        gl.bindTexture(gl.TEXTURE_2D, inputTex);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.FLOAT, input);
        const moving = magnetic || jerk;
        if (moving) {
          const { vx, vy, vz } = moving;
          for (let i = 0; i < n; i++) {
            velocities[4 * i] = vx[i];
            velocities[4 * i + 1] = vy[i];
            velocities[4 * i + 2] = vz ? vz[i] : 0;
          }
          gl.bindTexture(gl.TEXTURE_2D, velocityTex);
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.FLOAT, velocities);
        }

        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.drawBuffers([
          gl.COLOR_ATTACHMENT0,
          second ? gl.COLOR_ATTACHMENT1 : gl.NONE,
          jerk ? gl.COLOR_ATTACHMENT2 : gl.NONE,
        ]);
        gl.viewport(0, 0, outWidth, height);
        gl.disable(gl.BLEND);
        gl.useProgram(program);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, inputTex);
        gl.uniform1i(uniforms.uParticles, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, velocityTex);
        gl.uniform1i(uniforms.uVelocities, 1);
        gl.activeTexture(gl.TEXTURE0);
        gl.uniform1i(uniforms.uCount, n);
        gl.uniform1i(uniforms.uTexWidth, width);
        gl.uniform1i(uniforms.uChunkRows, chunkRows);
        gl.uniform1f(uniforms.uKe, electric);
        gl.uniform1f(uniforms.uG, gravity);
        gl.uniform1f(uniforms.uEps2, softening2);
        gl.uniform1i(uniforms.uMode, mode);
        gl.uniform1i(uniforms.uMagnetic, magnetic ? 1 : 0);
        gl.uniform1i(uniforms.uJerk, jerk ? 1 : 0);
        gl.uniform1f(uniforms.uSplit, split);
        gl.bindVertexArray(vao);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        // One read-back: copy the outputs one above the other into a tall
        // texture on the GPU, then read that once (each read waits for the
        // GPU, which costs far more than the copies).
        const parts = jerk ? 3 : second ? 2 : 1;
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, packedFramebuffer);
        for (let k = 0; k < parts; k++) {
          gl.readBuffer(gl.COLOR_ATTACHMENT0 + k);
          gl.blitFramebuffer(
            0,
            0,
            outWidth,
            height,
            0,
            k * height,
            outWidth,
            (k + 1) * height,
            gl.COLOR_BUFFER_BIT,
            gl.NEAREST,
          );
        }
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, packedFramebuffer);
        gl.readBuffer(gl.COLOR_ATTACHMENT0);
        gl.readPixels(0, 0, outWidth, parts * height, gl.RGBA, gl.FLOAT, packed, 0);
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, framebuffer);
        gl.readBuffer(gl.COLOR_ATTACHMENT0);
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.NONE, gl.NONE]);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);

        const pe = gather(output, fx, fy, fz, 3);
        if (magnetic) gather(fieldOutput, magnetic.bx, magnetic.by, magnetic.bz, 2);
        if (jerk) gather(jerkOutput, jerk.jx, jerk.jy, jerk.jz, 2);
        if (stiffness) {
          for (let i = 0; i < n; i++) {
            const row = (i / width) | 0;
            const base = (row * outWidth + (i - row * width)) * 4 + 3;
            let strongest = 0;
            let from = 0;
            for (let k = 0; k < chunks; k++) {
              const value = fieldOutput[base + k * width * 4];
              if (value > strongest) {
                strongest = value;
                from = k;
              }
            }
            stiffness[i] = strongest;
            if (jerk) jerk.rate[i] = jerkOutput[base + from * width * 4];
          }
        }
        return 0.5 * pe; // each pair was counted from both sides
      },
      dispose() {
        gl.deleteTexture(inputTex);
        gl.deleteTexture(velocityTex);
        gl.deleteTexture(outputTex);
        gl.deleteTexture(fieldTex);
        gl.deleteTexture(jerkTex);
        gl.deleteFramebuffer(framebuffer);
        gl.deleteTexture(packedTex);
        gl.deleteFramebuffer(packedFramebuffer);
      },
    };
  };
}
