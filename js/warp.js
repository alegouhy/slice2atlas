// keypoint warps P -> Q (pixel coords)
// tps: thin-plate spline (1 point: translation, 2: similarity); smooth, global; adding a keypoint on the current warp leaves it unchanged
// mls: moving-least-squares rigid (Schaefer et al. 2006), weights 1/dist^(2·alpha); local, as-rigid-as-possible
// polyrigid: log-Euclidean polyrigid (Arsigny et al. 2009), one rigid transform per keypoint (its translation, rotation A in radians),
// fused with weights 1/dist^(2·alpha); invertible
import { bil, expv } from './svf.js';
export function fitWarp(P, Q, model = 'mls', alpha = 1, w = 1, h = 1, A = []) {
  return model === 'tps' ? tps(P, Q) : model === 'polyrigid' ? polyrigid(P, Q, A, alpha, w, h) : mls(P, Q, alpha);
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

// log of x ↦ M x + t (M = [a, b, c, d]: x' = a x + c y), as velocity x ↦ X x + u; null without a real log
function alog([a, b, c, d], t) {
  const D = a * d - b * c, r = Math.sqrt(D), h = (a + d) / (2 * r);
  if (!(D > 0) || h <= -1 + 1e-9) return null;
  const f = h < 1 - 1e-9 ? Math.acos(h) / Math.sqrt(1 - h * h) : h > 1 + 1e-9 ? Math.acosh(h) / Math.sqrt(h * h - 1) : 1, l = Math.log(D) / 2;
  const X = [l + f * (a / r - h), f * b / r, f * c / r, l + f * (d / r - h)];
  // u = V⁻¹ t, V = Σ X^k / (k+1)!
  let V = [1, 0, 0, 1], T = [1, 0, 0, 1];
  for (let k = 1; k < 40; k++) { T = [T[0] * X[0] + T[2] * X[1], T[1] * X[0] + T[3] * X[1], T[0] * X[2] + T[2] * X[3], T[1] * X[2] + T[3] * X[3]].map(x => x / (k + 1)); V = V.map((x, i) => x + T[i]); }
  const e = V[0] * V[3] - V[1] * V[2];
  return [X, [(V[3] * t[0] - V[2] * t[1]) / e, (V[0] * t[1] - V[1] * t[0]) / e]];
}
// T_i: x ↦ R(A_i)(x − P_i) + Q_i; v(x) = Σ w_i(x) log(T_i) x̃ (w_i ∝ 1/dist^(2·alpha), normalized), φ = exp(v) on a grid over the
// image and keypoints; the translations of the T_i are then corrected until φ(P_i) = Q_i
function polyrigid(P, Q, A, alpha, W, H) {
  const n = P.length;
  if (!n) return (x, y) => [x, y];
  let x0 = 0, y0 = 0, x1 = W, y1 = H;
  for (const p of [...P, ...Q]) { x0 = Math.min(x0, p[0]); y0 = Math.min(y0, p[1]); x1 = Math.max(x1, p[0]); y1 = Math.max(y1, p[1]); }
  const m = Math.max(x1 - x0, y1 - y0) / 10, h = 12 * m / 128;
  x0 -= m; y0 -= m;
  const nx = Math.ceil((x1 + m - x0) / h) + 1, ny = Math.ceil((y1 + m - y0) / h) + 1, N = nx * ny;
  const M = P.map((_, i) => { const a = Math.max(-3.1, Math.min(3.1, A[i] || 0)); return [Math.cos(a), Math.sin(a), -Math.sin(a), Math.cos(a)]; });
  const w = new Float32Array(N * n), d = new Float64Array(n);
  for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k++) {
    const x = x0 + i * h, y = y0 + j * h;
    let s = 0, hit = -1;
    for (let q = 0; q < n; q++) { const r = (x - P[q][0]) ** 2 + (y - P[q][1]) ** 2; if (r < 1e-12) hit = q; s += d[q] = r ** -alpha; }
    for (let q = 0; q < n; q++) w[k * n + q] = hit < 0 ? d[q] / s : +(q === hit);
  }
  // translation correction, quasi-Newton: ∂φ(P_i)/∂c_j ≈ weight of j averaged along the path P_i → Q_i
  const wAt = (x, y) => { const r = P.map(p => (x - p[0]) ** 2 + (y - p[1]) ** 2), z = r.findIndex(q => q < 1e-12); if (z >= 0) return r.map((_, q) => +(q === z)); const t = r.map(q => q ** -alpha), s = t.reduce((a, b) => a + b); return t.map(q => q / s); };
  const J = P.map((p, i) => { const o = new Float64Array(n); for (let k = 0; k < 8; k++) wAt(p[0] + (Q[i][0] - p[0]) * k / 8, p[1] + (Q[i][1] - p[1]) * k / 8).forEach((x, j) => (o[j] += x / 8)); return o; });
  const c = Q.map(q => [...q]), v = new Float32Array(N * 2), X = M.map(R => alog(R, [0, 0])[0]), base = new Float32Array(N * 2);
  for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k++) {
    const x = x0 + i * h, y = y0 + j * h;
    let a = 0, b = 0;
    for (let q = 0; q < n; q++) { const wq = w[k * n + q], Z = X[q]; a += wq * (Z[0] * x + Z[2] * y); b += wq * (Z[1] * x + Z[3] * y); }
    base[2 * k] = a / h; base[2 * k + 1] = b / h;
  }
  let u, best = null, be = Infinity;
  const at = (x, y, f = u) => { const e = bil(f, nx, ny, (x - x0) / h, (y - y0) / h); return [x + e[0] * h, y + e[1] * h]; };
  for (let it = 0; it < 12; it++) {
    const T = M.flatMap((R, i) => alog(R, [c[i][0] - R[0] * P[i][0] - R[2] * P[i][1], c[i][1] - R[1] * P[i][0] - R[3] * P[i][1]])[1].map(t => t / h));
    for (let k = 0; k < N; k++) {
      let a = base[2 * k], b = base[2 * k + 1];
      for (let q = 0, o = k * n; q < n; q++) { a += w[o + q] * T[2 * q]; b += w[o + q] * T[2 * q + 1]; }
      v[2 * k] = a; v[2 * k + 1] = b;
    }
    u = expv(v, nx, ny);
    const E = P.map((p, i) => { const q = at(p[0], p[1]); return [Q[i][0] - q[0], Q[i][1] - q[1]]; }), e = Math.max(...E.map(q => Math.hypot(...q)));
    if (e < be) { be = e; best = u; }
    if (e < 0.05 || e > 4 * be) break;
    const d = solve(J.map(r => Float64Array.from(r)), E.map(q => [...q])) || E;
    d.forEach((q, i) => { c[i][0] += q[0]; c[i][1] += q[1]; });
  }
  return (x, y) => at(x, y, best);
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
