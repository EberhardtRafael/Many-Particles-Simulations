export const interaction = (
  particles,
  particle,
  particleRadius,
  x,
  v,
  t,
  g
) => {
  let fx = 0;
  let fy = 0;
  particles.forEach((p) => {
    if (p != particle) {
      const dx = p.x - x[0];
      const dy = p.y - x[1];
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d > particleRadius * 2 + 1 && d < 1000) {
        const F = (1 * g * p.charge * particle.charge) / d;
        fx = fx + (F * dx) / d;
        fy = fy + (F * dy) / d;
      }
        else if (d <= particleRadius * 2) {
          const Fx = -2 * particle.vx;
          const Fy = -2 * particle.vy;
          fx = fx + Fx;
          fy = fy + Fy;
        }
         else if (d < 2 * particleRadius) {
          const F = 10;
          fx = fx + (F * dx) / d;
          fy = fy + (F * dy) / d;
        }
    }
  });
  return [fx / particle.mass, fy / particle.mass];
};

export function rungeKutta(
  particles,
  particle,
  particleRadius,
  a,
  dt,
  g,
  canvasWidth,
  canvasHeight
) {
  const x1 = [particle.x, particle.y];
  const v1 = [particle.vx, particle.vy];
  const a1 = a(particles, particle, particleRadius, x1, v1, 0, g);

  const x2 = [x1[0] + 0.5 * v1[0] * dt, x1[1] + 0.5 * v1[1] * dt];
  const v2 = [v1[0] + 0.5 * a1[0] * dt, v1[1] + 0.5 * a1[1] * dt];
  const a2 = a(particles, particle, particleRadius, x2, v2, dt / 2, g);

  const x3 = [x1[0] + 0.5 * v2[0] * dt, x1[1] + 0.5 * v2[1] * dt];
  const v3 = [v1[0] + 0.5 * a2[0] * dt, v1[1] + 0.5 * a2[1] * dt];
  const a3 = a(particles, particle, particleRadius, x3, v3, dt / 2, g);

  const x4 = [x1[0] + v3[0] * dt, x1[1] + v3[1] * dt];
  const v4 = [v1[0] + a3[0] * dt, v1[1] + a3[1] * dt];
  const a4 = a(particles, particle, particleRadius, x4, v4, dt, g);

  const xf = [
    x1[0] + (dt / 6) * (v1[0] + 2 * v2[0] + 2 * v3[0] + v4[0]),
    x1[1] + (dt / 6) * (v1[1] + 2 * v2[1] + 2 * v3[1] + v4[1]),
  ];

  const vf = [
    v1[0] + (dt / 6) * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0]) * 0.5,
    v1[1] + (dt / 6) * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1]) * 0.5,
  ];

  containInBox(xf, vf, 0, particleRadius, canvasWidth - particleRadius);
  containInBox(xf, vf, 1, particleRadius, canvasHeight - particleRadius);

  return [xf, vf];
}

// Elastic bounce off the walls: mirror the position back inside the box and
// make the velocity point inward, so a particle can never stay outside, no
// matter how fast it moves.
function containInBox(x, v, axis, min, max) {
  if (!Number.isFinite(x[axis])) {
    x[axis] = (min + max) / 2;
    v[axis] = 0;
    return;
  }
  if (!Number.isFinite(v[axis])) v[axis] = 0;

  if (x[axis] < min) {
    x[axis] = Math.min(max, min + (min - x[axis]));
    v[axis] = Math.abs(v[axis]);
  } else if (x[axis] > max) {
    x[axis] = Math.max(min, max - (x[axis] - max));
    v[axis] = -Math.abs(v[axis]);
  }
}
