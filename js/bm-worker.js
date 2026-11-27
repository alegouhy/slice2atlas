// 2D block matching in the SVF framework, coarse to fine.
// R: reference (atlas plane), M: moving (slice) resampled on the same grid; masks: 1 = valid.
// φ = T ∘ exp(v) maps the reference grid into the moving image: R(x) ≈ M(φ(x)), T rigid or affine.
// Each iteration: blocks of R are matched in M∘φ. Linear stages: T ← T ∘ δ, δ = robust weighted least-squares fit of the matches.
// Non-linear stage (T fixed): the matches are smoothed into a correction δ (fluid), v ← G_diffusion * (v + δ)  (first-order BCH: exp(v)∘exp(δ) ≈ exp(v + δ)).
import { expv, blur, amul, aapply } from './svf.js';

onmessage = ({ data }) => {
  try { run(data); } catch (e) { postMessage({ error: e.message }); }
};

function run({ R, Rm, M, Mm, nx, ny, opt }) {
  M = blur(M, nx, ny, 1);  // histology is much sharper than the atlas
  const pyr = [{ R, Rm, M, Mm, nx, ny }];
  while (pyr.length < opt.levels) {
    const p = pyr[pyr.length - 1], cx = ((p.nx - 1) >> 1) + 1, cy = ((p.ny - 1) >> 1) + 1;
    if (Math.min(cx, cy) < 2 * opt.patch + 4) break;
    pyr.push({ R: down(blur(p.R, p.nx, p.ny, 1), p.nx, p.ny), Rm: down(erode(p.Rm, p.nx, p.ny), p.nx, p.ny), M: down(blur(p.M, p.nx, p.ny, 1), p.nx, p.ny), Mm: down(erode(p.Mm, p.nx, p.ny), p.nx, p.ny), nx: cx, ny: cy });
  }
  const L = pyr.length, lin = opt.stage !== 'nonlinear', at = (A, k) => [A[0], A[1], A[2], A[3], A[4] / 2 ** k, A[5] / 2 ** k];
  let A = opt.T0 || [1, 0, 0, 1, 0, 0], v = null, ok = false;  // A in finest-grid units
  for (let k = L - 1; k >= 0; k--) {
    const p = pyr[k];
    if (!lin) v = v ? up(v, pyr[k + 1], p) : new Float32Array(p.nx * p.ny * 2);
    for (let it = 0; it < opt.iterations; it++) {
      const w = warp(p.M, p.Mm, field(at(A, k), v, p.nx, p.ny), p.nx, p.ny), m = match(p.R, p.Rm, w.img, w.mask, p.nx, p.ny, opt, opt.search);
      if (!m.n) { if (!ok) throw Error('no overlapping blocks with contrast'); break; }
      ok = true;
      let s;
      if (lin) {
        const D = fitLinear(m, opt.stage === 'rigid');
        s = Math.max(...[[0, 0], [p.nx - 1, 0], [0, p.ny - 1], [p.nx - 1, p.ny - 1]].map(([x, y]) => { const q = aapply(D, x, y); return Math.hypot(q[0] - x, q[1] - y); }));
        A = amul(A, [D[0], D[1], D[2], D[3], D[4] * 2 ** k, D[5] * 2 ** k]);
      } else {
        const r = regularize(m, p.nx, p.ny, Math.max(0.5, opt.fluid), 0.3);
        for (let i = 0; i < v.length; i++) v[i] += r.d[i];
        v = blur(v, p.nx, p.ny, opt.diffusion, 2);
        s = r.step;
      }
      postMessage({ level: L - k, levels: L, it: it + 1, score: m.score, blocks: m.n, nx: p.nx, ny: p.ny, scale: 2 ** k, v, A: at(A, k) });
      if (s < 0.02) break;
    }
  }
  const w = warp(M, Mm, field(A, v, nx, ny), nx, ny);
  postMessage({ done: true, score: match(R, Rm, w.img, w.mask, nx, ny, opt, 0).score, nx, ny, scale: 1, v, A });
}
// displacement of T ∘ exp(v) on the grid
function field(T, v, nx, ny) {
  const e = v && expv(v, nx, ny), u = new Float32Array(nx * ny * 2);
  for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k += 2) {
    const q = aapply(T, i + (e ? e[k] : 0), j + (e ? e[k + 1] : 0));
    u[k] = q[0] - i; u[k + 1] = q[1] - j;
  }
  return u;
}

function down(f, nx, ny) {
  const cx = ((nx - 1) >> 1) + 1, cy = ((ny - 1) >> 1) + 1, o = new f.constructor(cx * cy);
  for (let j = 0; j < cy; j++) for (let i = 0; i < cx; i++) o[j * cx + i] = f[2 * j * nx + 2 * i];
  return o;
}
function erode(m, nx, ny) {
  const o = new Uint8Array(m.length);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let ok = 1;
    for (let b = Math.max(0, j - 1); b <= Math.min(ny - 1, j + 1) && ok; b++) for (let a = Math.max(0, i - 1); a <= Math.min(nx - 1, i + 1); a++) if (!m[b * nx + a]) { ok = 0; break; }
    o[j * nx + i] = ok;
  }
  return o;
}
// coarse → fine: fine node i sits at coarse coordinate i/2; grid units halve
function up(v, c, f) {
  const o = new Float32Array(f.nx * f.ny * 2);
  for (let j = 0, k = 0; j < f.ny; j++) for (let i = 0; i < f.nx; i++, k += 2) {
    const x = Math.min(c.nx - 1, i / 2), y = Math.min(c.ny - 1, j / 2), a = Math.min(c.nx - 2, x | 0), b = Math.min(c.ny - 2, y | 0), s = x - a, t = y - b;
    for (let q = 0; q < 2; q++) {
      const p = (b * c.nx + a) * 2 + q, r = p + c.nx * 2;
      o[k + q] = 2 * ((1 - t) * ((1 - s) * v[p] + s * v[p + 2]) + t * ((1 - s) * v[r] + s * v[r + 2]));
    }
  }
  return o;
}
function warp(M, Mm, u, nx, ny) {
  const img = new Float32Array(nx * ny), mask = new Uint8Array(nx * ny);
  for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k++) {
    const x = i + u[2 * k], y = j + u[2 * k + 1];
    if (!(x >= 0 && y >= 0 && x <= nx - 1 && y <= ny - 1)) continue;
    const a = Math.min(nx - 2, x | 0), b = Math.min(ny - 2, y | 0), s = x - a, t = y - b, p = b * nx + a, r = p + nx;
    if (!(Mm[p] && Mm[p + 1] && Mm[r] && Mm[r + 1])) continue;
    img[k] = (1 - t) * ((1 - s) * M[p] + s * M[p + 1]) + t * ((1 - s) * M[r] + s * M[r + 1]);
    mask[k] = 1;
  }
  return { img, mask };
}
function sat(nx, ny, f) {
  const s = new Float64Array((nx + 1) * (ny + 1));
  for (let j = 0; j < ny; j++) for (let i = 0, row = 0; i < nx; i++) {
    row += f(j * nx + i);
    s[(j + 1) * (nx + 1) + i + 1] = s[j * (nx + 1) + i + 1] + row;
  }
  return s;
}

// best displacement (±S px) of every block of R in W; similarity cc2 = squared correlation, cc = correlation
const PRIOR = 0.003;
// symmetric [[a, b], [b, c]] with negative eigenvalues set to 0
function psd(a, b, c) {
  const m = (a + c) / 2, r = Math.hypot((a - c) / 2, b), l1 = Math.max(0, m + r), l2 = Math.max(0, m - r), t = Math.atan2(2 * b, a - c) / 2, co = Math.cos(t), si = Math.sin(t);
  return [l1 * co * co + l2 * si * si, (l1 - l2) * co * si, l1 * si * si + l2 * co * co];
}
function match(R, Rm, W, Wm, nx, ny, opt, S) {
  const P = opt.patch, lo = -(P >> 1), hi = lo + P - 1, n = P * P, st = Math.max(1, P >> 1), cc2 = opt.similarity !== 'cc', w1 = nx + 1;
  const box = (s, x, y) => s[(y + hi + 1) * w1 + x + hi + 1] - s[(y + lo) * w1 + x + hi + 1] - s[(y + hi + 1) * w1 + x + lo] + s[(y + lo) * w1 + x + lo];
  const sW = sat(nx, ny, i => W[i]), sW2 = sat(nx, ny, i => W[i] * W[i]), sBW = sat(nx, ny, i => !Wm[i]), sBR = sat(nx, ny, i => !Rm[i]);
  const cand = [];
  for (let cy = -lo; cy + hi < ny; cy += st) for (let cx = -lo; cx + hi < nx; cx += st) {
    if (box(sBR, cx, cy) > 0) continue;
    let s = 0, s2 = 0;
    for (let b = lo; b <= hi; b++) for (let a = lo; a <= hi; a++) { const r = R[(cy + b) * nx + cx + a]; s += r; s2 += r * r; }
    const vr = s2 - s * s / n;
    if (vr > 1e-9) cand.push([cx, cy, vr, s / n]);
  }
  // discard the flattest quarter of the reference blocks
  const th = cand.map(c => c[2]).sort((a, b) => a - b)[Math.floor(cand.length * 0.25)] ?? 0;
  const r = new Float64Array(n), D = 2 * S + 1, sc = new Float64Array(D * D), out = { cx: [], cy: [], dx: [], dy: [], C: [], n: 0, score: 0 };
  const sR = sat(nx, ny, i => R[i]), sR2 = sat(nx, ny, i => R[i] * R[i]);
  // similarity of the current reference block (r, variance vr) with the block of I centred at (x, y)
  const sim = (I, s1, s2, sB, x, y, vr) => {
    if (x + lo < 0 || y + lo < 0 || x + hi >= nx || y + hi >= ny || box(sB, x, y) > 0) return -Infinity;
    const sm = box(s1, x, y), vm = box(s2, x, y) - sm * sm / n;
    if (vm <= 1e-9) return -Infinity;
    let cov = 0;
    for (let b = lo, q = 0; b <= hi; b++) { const o = (y + b) * nx + x; for (let a = lo; a <= hi; a++, q++) cov += r[q] * I[o + a]; }
    return cc2 ? cov * cov / (vr * vm) : cov / Math.sqrt(vr * vm);
  };
  const para = (a, b, c) => { const den = a - 2 * b + c; return a > -Infinity && c > -Infinity && den < 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (a - c) / den)) : 0; };
  let s0 = 0, n0 = 0;
  for (const [cx, cy, vr, mr] of cand) {
    if (vr < th) continue;
    for (let b = lo, q = 0; b <= hi; b++) for (let a = lo; a <= hi; a++, q++) r[q] = R[(cy + b) * nx + cx + a] - mr;
    // near-ties (aperture problem: ramp-like blocks) go to the smallest displacement
    let best = -Infinity, bi = -1, pb = 0, sm = 0, c = 0;
    for (let dy = -S, k = 0; dy <= S; dy++) for (let dx = -S; dx <= S; dx++, k++) {
      const s = sc[k] = sim(W, sW, sW2, sBW, cx + dx, cy + dy, vr), d2 = dx * dx + dy * dy;
      if (s > -Infinity) { sm += s; c++; }
      if (s - PRIOR * d2 > best - PRIOR * pb) { best = s; bi = k; pb = d2; }
    }
    const c0 = sc[S * D + S];
    if (c0 > -Infinity) { s0 += c0; n0++; }
    // weight = how much the peak stands out of the search window (0 for blocks that match everywhere)
    const w = best - sm / c;
    if (bi < 0 || best <= 0 || !(w > 0)) continue;
    const bx = bi % D - S, by = ((bi / D) | 0) - S;
    // parabolic sub-pixel peak, minus the offset the same fit gives for a perfect match (reference block against itself)
    const ox = (Math.abs(bx) < S ? para(sc[bi - 1], best, sc[bi + 1]) : 0) - para(sim(R, sR, sR2, sBR, cx - 1, cy, vr), 1, sim(R, sR, sR2, sBR, cx + 1, cy, vr));
    const oy = (Math.abs(by) < S ? para(sc[bi - D], best, sc[bi + D]) : 0) - para(sim(R, sR, sR2, sBR, cx, cy - 1, vr), 1, sim(R, sR, sR2, sBR, cx, cy + 1, vr));
    // confidence tensor = −Hessian of the similarity at the peak, made positive semi-definite:
    // a line-like block (aperture problem) only constrains the direction across the line
    let C = [w, 0, w];
    if (Math.abs(bx) < S && Math.abs(by) < S) {
      const g = [1, -1, D, -D, D + 1, D - 1, 1 - D, -1 - D].map(o => sc[bi + o]);
      if (g.every(x => x > -Infinity)) C = psd(2 * best - g[0] - g[1], -(g[4] - g[5] - g[6] + g[7]) / 4, 2 * best - g[2] - g[3]);
    }
    if (!(C[0] + C[2] > 0)) continue;
    out.cx.push(cx); out.cy.push(cy); out.dx.push(bx + ox); out.dy.push(by + oy); out.C.push(C);
  }
  out.n = out.C.length; out.score = n0 ? s0 / n0 : 0;
  return out;
}

// sparse matches → dense correction: tensor-weighted normalized convolution (each match counts along its confident
// directions), then one pass of outlier rejection
function regularize(m, nx, ny, sigma, floor) {
  const keep = new Uint8Array(m.n).fill(1), n = nx * ny;
  let d;
  for (let pass = 0; pass < 2; pass++) {
    const F = new Float32Array(n * 2), T = new Float32Array(n * 3);
    for (let i = 0; i < m.n; i++) if (keep[i]) {
      const k = m.cy[i] * nx + m.cx[i], [a, b, c] = m.C[i], x = m.dx[i], y = m.dy[i];
      F[2 * k] += a * x + b * y; F[2 * k + 1] += b * x + c * y; T[3 * k] += a; T[3 * k + 1] += b; T[3 * k + 2] += c;
    }
    const Fb = blur(F, nx, ny, sigma, 2), Tb = blur(T, nx, ny, sigma, 3);
    let mx = 0;
    for (let k = 0; k < n; k++) mx = Math.max(mx, Tb[3 * k] + Tb[3 * k + 2]);
    const e = floor * mx / 2 || 1;
    d = new Float32Array(n * 2);
    for (let k = 0; k < n; k++) {
      const a = Tb[3 * k] + e, b = Tb[3 * k + 1], c = Tb[3 * k + 2] + e, det = a * c - b * b, x = Fb[2 * k], y = Fb[2 * k + 1];
      d[2 * k] = (c * x - b * y) / det; d[2 * k + 1] = (a * y - b * x) / det;
    }
    if (pass) break;
    const res = Array.from({ length: m.n }, (_, i) => {
      const k = m.cy[i] * nx + m.cx[i], [a, b, c] = m.C[i], x = m.dx[i] - d[2 * k], y = m.dy[i] - d[2 * k + 1];
      return Math.sqrt((a * x * x + 2 * b * x * y + c * y * y) / ((a + c) / 2));
    });
    const th = Math.max(0.5, 3 * [...res].sort((a, b) => a - b)[m.n >> 1]);
    res.forEach((x, i) => (keep[i] = x <= th));
  }
  let s = 0, sw = 0;
  for (let i = 0; i < m.n; i++) if (keep[i]) { const k = m.cy[i] * nx + m.cx[i], w = m.C[i][0] + m.C[i][2]; s += w * Math.hypot(d[2 * k], d[2 * k + 1]); sw += w; }
  return { d, step: sw ? s / sw : 0 };
}

// rigid or affine δ with δ(c_i) ≈ c_i + d_i: least squares weighted by the confidence tensors (rotation linearized),
// trimmed twice (residual > max(0.5, 3·median))
function fitLinear(m, rigid) {
  const keep = new Uint8Array(m.n).fill(1);
  let mx = 0, my = 0, s = 0;
  for (let i = 0; i < m.n; i++) { mx += m.cx[i] / m.n; my += m.cy[i] / m.n; }
  for (let i = 0; i < m.n; i++) s += ((m.cx[i] - mx) ** 2 + (m.cy[i] - my) ** 2) / (2 * m.n);
  s = Math.sqrt(s) || 1;
  const J = i => { const u = (m.cx[i] - mx) / s, w = (m.cy[i] - my) / s; return rigid ? [[-w, u], [1, 0], [0, 1]] : [[u, 0], [w, 0], [1, 0], [0, u], [0, w], [0, 1]]; };
  const np = rigid ? 3 : 6, D = (p, i) => J(i).reduce((d, j, k) => [d[0] + p[k] * j[0], d[1] + p[k] * j[1]], [0, 0]);
  let p;
  for (let pass = 0; pass < 3; pass++) {
    const H = Array.from({ length: np }, () => new Float64Array(np + 1));
    for (let i = 0; i < m.n; i++) if (keep[i]) {
      const b = J(i), [a, o, c] = m.C[i], x = m.dx[i], y = m.dy[i], Cb = b.map(([u, w]) => [a * u + o * w, o * u + c * w]);
      for (let q = 0; q < np; q++) {
        for (let r = 0; r < np; r++) H[q][r] += Cb[q][0] * b[r][0] + Cb[q][1] * b[r][1];
        H[q][np] += Cb[q][0] * x + Cb[q][1] * y;
      }
    }
    const tr = H.reduce((t, r, q) => t + r[q], 0);
    H.forEach((r, q) => (r[q] += 1e-6 * tr + 1e-12));
    p = solve(H);
    if (pass === 2) break;
    const res = Array.from({ length: m.n }, (_, i) => {
      const [a, b, c] = m.C[i], e = D(p, i), x = m.dx[i] - e[0], y = m.dy[i] - e[1];
      return Math.sqrt((a * x * x + 2 * b * x * y + c * y * y) / ((a + c) / 2));
    });
    const th = Math.max(0.5, 3 * [...res].sort((a, b) => a - b)[m.n >> 1]);
    res.forEach((x, i) => (keep[i] = x <= th));
  }
  if (rigid) {
    const t = p[0] / s, c = Math.cos(t), si = Math.sin(t);
    return [c, si, -si, c, mx - c * mx + si * my + p[1], my - si * mx - c * my + p[2]];
  }
  return [1 + p[0] / s, p[3] / s, p[1] / s, 1 + p[4] / s, p[2] - (p[0] * mx + p[1] * my) / s, p[5] - (p[3] * mx + p[4] * my) / s];
}
// Gaussian elimination with partial pivoting on an augmented n×(n+1) matrix
function solve(H) {
  const n = H.length;
  for (let c = 0; c < n; c++) {
    let b = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(H[r][c]) > Math.abs(H[b][c])) b = r;
    [H[c], H[b]] = [H[b], H[c]];
    for (let r = c + 1; r < n; r++) { const t = H[r][c] / H[c][c]; for (let q = c; q <= n; q++) H[r][q] -= t * H[c][q]; }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) { let t = H[r][n]; for (let q = r + 1; q < n; q++) t -= H[r][q] * x[q]; x[r] = t / H[r][r]; }
  return x;
}

