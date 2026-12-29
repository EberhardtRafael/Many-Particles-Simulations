// The camera ("view") shared by the renderer, the worker and the charts.
//
// Flat (2D): the view shows a w × h world rectangle (at zoom 1) centred on
// (cx, cy). In 3D the world is first rotated about the centre (yaw around
// the vertical axis, then pitch), and drawn in perspective from a camera at
// distance `persp` (world px) in front of the centre.

export function createView(w, h) {
  return {
    cx: w / 2,
    cy: h / 2,
    cz: 0,
    zoom: 1,
    w,
    h,
    yaw: 0,
    pitch: 0,
    persp: 0,
    trueSizes: true,
  };
}

// Rotation matrix (row-major 3x3) for the view: R = F · Rx(pitch) · Ry(yaw).
// Rows 1 and 2 are the screen's right and down directions in the world;
// row 3 points from the centre towards the camera. The screen's y points
// down, so for a right-handed world (the one the physics uses: x × y = z)
// world z must point into the screen at the starting view, away from the
// camera: F = diag(1, 1, −1) flips the depth row. Without it every
// handed effect (which way charges circle in B, the E × B drift) would be
// shown mirrored.
export function rotation(view) {
  const cy = Math.cos(view.yaw);
  const sy = Math.sin(view.yaw);
  const cp = Math.cos(view.pitch);
  const sp = Math.sin(view.pitch);
  return [cy, 0, sy, sp * sy, cp, -sp * cy, cp * sy, -sp, -cp * cy];
}

// Screen position of a world point, in world px from the view centre at
// zoom 1 (so it is inside the frame when |x| < w/2 and |y| < h/2), and the
// perspective factor k (0 if the point is behind the camera).
export function project(view, R, x, y, z) {
  const dx = x - view.cx;
  const dy = y - view.cy;
  const dz = z - view.cz;
  const px = R[0] * dx + R[1] * dy + R[2] * dz;
  const py = R[3] * dx + R[4] * dy + R[5] * dz;
  const pz = R[6] * dx + R[7] * dy + R[8] * dz;
  let k = 1;
  if (view.persp > 0) {
    const d = view.persp - pz;
    if (d < view.persp * 0.05) return { sx: 0, sy: 0, k: 0 };
    k = view.persp / d;
  }
  return { sx: px * k * view.zoom, sy: py * k * view.zoom, k };
}

export function inView(view, R, x, y, z) {
  const p = project(view, R, x, y, z);
  return p.k > 0 && Math.abs(p.sx) <= view.w / 2 && Math.abs(p.sy) <= view.h / 2;
}

// Move the view centre by a screen displacement (world px at zoom 1).
export function panView(view, dx, dy) {
  const R = rotation(view);
  const ux = dx / view.zoom;
  const uy = dy / view.zoom;
  // Screen axes in world space are the first two rows of R.
  view.cx += R[0] * ux + R[3] * uy;
  view.cy += R[1] * ux + R[4] * uy;
  view.cz += R[2] * ux + R[5] * uy;
}

export function rotateView(view, dx, dy) {
  view.yaw += dx * 0.008;
  view.pitch = Math.max(-1.55, Math.min(1.55, view.pitch + dy * 0.008));
}

// Zoom by `factor` keeping the point under (sx, sy) in place; (sx, sy) are
// measured from the frame's top-left corner in world px at zoom 1.
export function zoomView(view, factor, sx, sy, minZoom, maxZoom) {
  const zoom = Math.min(maxZoom, Math.max(minZoom, view.zoom * factor));
  const ox = sx - view.w / 2;
  const oy = sy - view.h / 2;
  panView(view, ox * (1 - view.zoom / zoom), oy * (1 - view.zoom / zoom));
  view.zoom = zoom;
}
