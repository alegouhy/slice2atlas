// keypoint warps P -> Q (pixel coords)
// tps: thin-plate spline (1 point: translation, 2: similarity); smooth, global; adding a keypoint on the current warp leaves it unchanged
// mls: moving-least-squares rigid (Schaefer et al. 2006), weights 1/dist^(2·alpha); local, as-rigid-as-possible
export function fitWarp(P, Q, model = 'mls', alpha = 1) {
  return model === 'tps' ? tps(P, Q) : mls(P, Q, alpha);
}

function mls(P, Q, alpha) {
  const n = P.length, w = new Float64Array(n);
  if (!n) return (x, y) => [x, y];
  return (x, y) => {
    let sw = 0, px = 0, py = 0, qx = 0, qy = 0;
    for (let i = 0; i < n; i++) {
      const dx = P[i][0] - x, dy = P[i][1] - y, d = dx * dx + dy * dy;
      if (d < 1e-12) return [Q[i][0], Q[i][1]];
      const wi = w[i] = alpha === 1 ? 1 / d : d ** -alpha;
      sw += wi; px += wi * P[i][0]; py += wi * P[i][1]; qx += wi * Q[i][0]; qy += wi * Q[i][1];
    }
    px /= sw; py /= sw; qx /= sw; qy /= sw;
    let a = 0, b = 0;
    for (let i = 0; i < n; i++) {
      const ux = P[i][0] - px, uy = P[i][1] - py, vx = Q[i][0] - qx, vy = Q[i][1] - qy;
      a += w[i] * (ux * vx + uy * vy); b += w[i] * (ux * vy - uy * vx);
    }
    const r = Math.hypot(a, b), c = r ? a / r : 1, s = r ? b / r : 0, dx = x - px, dy = y - py;
    return [c * dx - s * dy + qx, s * dx + c * dy + qy];
  };
}

const kern = r2 => (r2 > 0 ? 0.5 * r2 * Math.log(r2) : 0);

function similarity(P, Q) {
  const n = P.length;
  let px = 0, py = 0, qx = 0, qy = 0;
  for (let i = 0; i < n; i++) { px += P[i][0]; py += P[i][1]; qx += Q[i][0]; qy += Q[i][1]; }
  px /= n; py /= n; qx /= n; qy /= n;
  let a = 0, b = 0, d = 0;
  for (let i = 0; i < n; i++) {
    const ux = P[i][0] - px, uy = P[i][1] - py, vx = Q[i][0] - qx, vy = Q[i][1] - qy;
    a += ux * vx + uy * vy; b += ux * vy - uy * vx; d += ux * ux + uy * uy;
  }
  if (d > 0) { a /= d; b /= d; } else { a = 1; b = 0; }
  return (x, y) => [a * (x - px) - b * (y - py) + qx, b * (x - px) + a * (y - py) + qy];
}

function solve(A, B) {
  const n = A.length;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-12) return null;
    [A[c], A[p]] = [A[p], A[c]]; [B[c], B[p]] = [B[p], B[c]];
    for (let r = 0; r < n; r++) if (r !== c) {
      const f = A[r][c] / A[c][c];
      if (!f) continue;
      for (let k = c; k < n; k++) A[r][k] -= f * A[c][k];
      B[r][0] -= f * B[c][0]; B[r][1] -= f * B[c][1];
    }
  }
  return B.map((b, i) => [b[0] / A[i][i], b[1] / A[i][i]]);
}

function tps(P, Q) {
  const n = P.length;
  if (!n) return (x, y) => [x, y];
  if (n === 1) { const dx = Q[0][0] - P[0][0], dy = Q[0][1] - P[0][1]; return (x, y) => [x + dx, y + dy]; }
  const sim = similarity(P, Q);
  if (n === 2) return sim;
  let S = 0;
  for (const p of P) S = Math.max(S, Math.abs(p[0]), Math.abs(p[1]));
  S = S || 1;
  const p = P.map(([x, y]) => [x / S, y / S]), m = n + 3;
  const A = Array.from({ length: m }, () => new Float64Array(m)), B = Array.from({ length: m }, () => [0, 0]);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) A[i][j] = kern((p[i][0] - p[j][0]) ** 2 + (p[i][1] - p[j][1]) ** 2);
    A[i][n] = A[n][i] = 1; A[i][n + 1] = A[n + 1][i] = p[i][0]; A[i][n + 2] = A[n + 2][i] = p[i][1];
    B[i] = [Q[i][0], Q[i][1]];
  }
  const W = solve(A, B);
  if (!W) return sim;
  return (x, y) => {
    x /= S; y /= S;
    let fx = W[n][0] + W[n + 1][0] * x + W[n + 2][0] * y, fy = W[n][1] + W[n + 1][1] * x + W[n + 2][1] * y;
    for (let i = 0; i < n; i++) { const u = kern((x - p[i][0]) ** 2 + (y - p[i][1]) ** 2); fx += W[i][0] * u; fy += W[i][1] * u; }
    return [fx, fy];
  };
}

// solve f(s) = t by Newton iteration (numeric Jacobian)
export function invert(f, t, s = t.slice()) {
  for (let k = 0; k < 40; k++) {
    const v = f(s[0], s[1]), ex = t[0] - v[0], ey = t[1] - v[1];
    if (ex * ex + ey * ey < 1e-12) break;
    const h = 0.05, fx = f(s[0] + h, s[1]), fy = f(s[0], s[1] + h);
    const a = (fx[0] - v[0]) / h, b = (fy[0] - v[0]) / h, c = (fx[1] - v[1]) / h, d = (fy[1] - v[1]) / h, det = a * d - b * c;
    s = Math.abs(det) < 1e-9 ? [s[0] + ex, s[1] + ey] : [s[0] + (d * ex - b * ey) / det, s[1] + (a * ey - c * ex) / det];
  }
  return s;
}

// warped positions of an (n+1)² grid over a w×h image, normalized to [0,1]
export function warpGrid(f, w, h, n, out) {
  for (let j = 0, k = 0; j <= n; j++) for (let i = 0; i <= n; i++, k += 2) {
    const [x, y] = f(i / n * w, j / n * h);
    out[k] = x / w; out[k + 1] = y / h;
  }
  return out;
}
