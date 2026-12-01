// keypoint warps P -> Q (pixel coords)
// tps: thin-plate spline (1 point: translation, 2: similarity); smooth, global; adding a keypoint on the current warp leaves it unchanged
// mls: moving-least-squares rigid (Schaefer et al. 2006), weights 1/dist^(2·alpha); local, as-rigid-as-possible
// polyrigid, polyaffine: log-Euclidean polyaffine (Arsigny et al. 2009), one rigid / affine transform per keypoint (its translation and
// a 2×2 matrix M), fused with weights 1/dist^(2·alpha), and with the identity (background) with the constant weight 1/R^(2·alpha) if R > 0; invertible
export function fitWarp(P, Q, model = 'mls', alpha = 1, w = 1, h = 1, M = [], R = 0) {
  return model === 'tps' ? tps(P, Q) : /^poly/.test(model) ? poly(P, Q, M, alpha, w, h, R) : mls(P, Q, alpha);
}
// M has a usable log: no reflection, not (close to) a half turn
export const loggable = ([a, b, c, d]) => { const D = a * d - b * c; return D > 1e-3 && (a + d) / (2 * Math.sqrt(D)) > -0.999; };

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
// T_i: x ↦ M_i (x − P_i) + Q_i; v(x) = Σ w_i(x) log(T_i) x̃ (w_i ∝ 1/dist^(2·alpha), normalized with the background weight), φ = exp(v): flow of v over unit time
// (RK4, steps doubled until it is accurate over the image); the translations of the T_i are corrected until φ(P_i) = Q_i
function poly(P, Q, M, alpha, W, H, R) {
  const n = P.length, w0 = R > 0 ? R ** (-2 * alpha) : 0;
  if (!n) return (x, y) => [x, y];
  M = P.map((_, i) => (M[i] && loggable(M[i]) ? M[i] : [1, 0, 0, 1]));
  const X = M.map(m => alog(m, [0, 0])[0]), L = new Float64Array(6 * n), wt = new Float64Array(n), o = [0, 0];
  // log(T_i) x̃ = X_i (x − P_i) + u_i, stored as X_i x + t_i
  const set = c => c.forEach((q, i) => { const [x, y] = P[i], Z = X[i], u = alog(M[i], [q[0] - x, q[1] - y])[1]; L.set([...Z, u[0] - Z[0] * x - Z[2] * y, u[1] - Z[1] * x - Z[3] * y], 6 * i); });
  const k4 = 4 * alpha, quart = Number.isInteger(k4);  // ** is slow, the slider moves by 0.25
  const weights = (x, y) => {
    let s = w0;
    for (let i = 0; i < n; i++) {
      const dx = x - P[i][0], dy = y - P[i][1], r = dx * dx + dy * dy;
      if (r < 1e-12) { wt.fill(0); wt[i] = 1; return 1; }
      let z = 1 / r;
      if (!quart) z **= alpha;
      else if (k4 !== 4) { const q = Math.sqrt(Math.sqrt(z)); z = q; for (let k = 1; k < k4; k++) z *= q; }
      s += wt[i] = z;
    }
    return s;
  };
  const vel = (x, y) => {
    const s = weights(x, y);
    let a = 0, b = 0;
    for (let i = 0, k = 0; i < n; i++, k += 6) { a += wt[i] * (L[k] * x + L[k + 2] * y + L[k + 4]); b += wt[i] * (L[k + 1] * x + L[k + 3] * y + L[k + 5]); }
    o[0] = a / s; o[1] = b / s;
  };
  const flow = (x, y, S, dir = 1) => {
    const h = dir / S;
    for (let k = 0; k < S; k++) {
      vel(x, y); const a = o[0], b = o[1];
      vel(x + h / 2 * a, y + h / 2 * b); const c = o[0], d = o[1];
      vel(x + h / 2 * c, y + h / 2 * d); const e = o[0], f = o[1];
      vel(x + h * e, y + h * f);
      x += h / 6 * (a + 2 * c + 2 * e + o[0]); y += h / 6 * (b + 2 * d + 2 * f + o[1]);
    }
    return [x, y];
  };
  // quasi-Newton: ∂φ(P_i)/∂c_j ≈ weight of j averaged along the path P_i → Q_i; the step is halved when the error grows
  const J = P.map((p, i) => { const r = new Float64Array(n); for (let k = 0; k < 8; k++) { const s = weights(p[0] + (Q[i][0] - p[0]) * k / 8, p[1] + (Q[i][1] - p[1]) * k / 8); wt.forEach((x, j) => (r[j] += x / s / 8)); } return r; });
  const err = S => { const E = P.map((p, i) => { const q = flow(...p, S); return [Q[i][0] - q[0], Q[i][1] - q[1]]; }); return [E, Math.max(...E.map(e => Math.hypot(...e)))]; };
  const pts = [...P];
  for (let j = 0; j <= 8; j++) for (let i = 0; i <= 8; i++) pts.push([i * W / 8, j * H / 8]);
  let c = Q.map(q => [...q]), S = 4;
  set(c);
  for (; ; S *= 2) {
    let [E, e] = err(S), g = 1;
    for (let it = 0; it < 30 && !(e < 0.01) && g > 0.05; it++) {
      const d = solve(J.map(r => r.slice()), E.map(q => [...q])) || E, c1 = c.map((q, i) => [q[0] + g * d[i][0], q[1] + g * d[i][1]]);
      set(c1);
      const [E1, e1] = err(S);
      if (e1 < e) { c = c1; E = E1; e = e1; g = Math.min(1, 2 * g); } else g /= 2;
    }
    set(c);
    if (S >= 32 || pts.every(p => { const a = flow(...p, S), b = flow(...p, 2 * S); return Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.05; })) break;
  }
  return Object.assign((x, y) => flow(x, y, S), { inv: (x, y) => flow(x, y, S, -1) });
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

// solve f(s) = t by Newton iteration (numeric Jacobian), from the approximate inverse if there is one
export function invert(f, t, s = f.inv ? f.inv(...t) : t.slice()) {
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
