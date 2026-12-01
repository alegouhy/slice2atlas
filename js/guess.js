// slice search: which atlas plane does the slice come from?
// The slice is the fixed image, so that every plane is scored on the same grid; the atlas plane is registered to it
// (rigid, then affine block matching). B: slice grid index → plane grid index.
import { blur, amul, aapply } from './svf.js';
import { match, fitLinear } from './bm.js';
import { add, aff } from './vec.js';

// box-downsampled volume; b = fraction of brain (non-zero) voxels
export function shrink({ data, dims, vdims, Ai }, F) {
  const [nx, ny, nz] = dims, [mx, my, mz] = dims.map(n => Math.ceil(n / F)), n = mx * my * mz, g = new Float32Array(n), b = new Float32Array(n), c = new Float32Array(n);
  for (let z = 0, k = 0; z < nz; z++) for (let y = 0; y < ny; y++) {
    const q = mx * (((y / F) | 0) + my * ((z / F) | 0));
    for (let x = 0; x < nx; x++, k++) { const p = q + ((x / F) | 0); g[p] += data[k]; b[p] += data[k] > 0; c[p]++; }
  }
  for (let i = 0; i < n; i++) { g[i] /= 255 * c[i]; b[i] /= c[i]; }
  return { g, b, dims: [mx, my, mz], r: dims.map((d, i) => d / vdims[i] / F), Ai };
}
// plane through o spanned by U, V (world mm) on a grid (x0, y0, h, nx, ny): intensities and brain mask
function reslice(vol, o, U, Vv, { x0, y0, h, nx, ny }) {
  const R = new Float32Array(nx * ny), B = new Uint8Array(nx * ny), [dx, dy, dz] = vol.dims, at = p => aff(vol.Ai, p).map((c, a) => (c + 0.5) * vol.r[a] - 0.5);
  const p0 = at(add(add(o, U, x0), Vv, y0)), pu = at(add(add(o, U, x0 + h), Vv, y0)).map((c, a) => c - p0[a]), pv = at(add(add(o, U, x0), Vv, y0 + h)).map((c, a) => c - p0[a]);
  for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k++) {
    const x = p0[0] + i * pu[0] + j * pv[0], y = p0[1] + i * pu[1] + j * pv[1], z = p0[2] + i * pu[2] + j * pv[2];
    if (x < -0.5 || y < -0.5 || z < -0.5 || x > dx - 0.5 || y > dy - 0.5 || z > dz - 0.5) continue;
    const X = Math.min(dx - 1, Math.max(0, x)), Y = Math.min(dy - 1, Math.max(0, y)), Z = Math.min(dz - 1, Math.max(0, z));
    const a = Math.min(dx - 2, X | 0), b = Math.min(dy - 2, Y | 0), c = Math.min(dz - 2, Z | 0), s = X - a, t = Y - b, u = Z - c;
    let g = 0, m = 0;
    for (let e = 0; e < 8; e++) {
      const w = (e & 1 ? s : 1 - s) * (e & 2 ? t : 1 - t) * (e & 4 ? u : 1 - u), q = a + (e & 1) + dx * (b + (e >> 1 & 1) + dy * (c + (e >> 2)));
      g += w * vol.g[q]; m += w * vol.b[q];
    }
    R[k] = g; B[k] = m > 0.5;
  }
  return { R, B: fill(B, nx, ny) };
}
// binary morphology on a (2r+1)² square: v = 1 dilates, v = 0 erodes (outside the image counts for neither)
function morph(m, nx, ny, r, v) {
  const pass = (s, n, st, N, ot) => {
    const o = new Uint8Array(s.length).fill(1 - v);
    for (let b = 0; b < N; b++) for (let a = 0; a < n; a++) if (s[b * ot + a * st] === v) for (let q = Math.max(0, a - r); q <= Math.min(n - 1, a + r); q++) o[b * ot + q * st] = v;
    return o;
  };
  return pass(pass(m, nx, 1, ny, nx), ny, nx, nx, 1);
}
// holes filled
function fill(m, nx, ny) {
  const o = new Uint8Array(m.length).fill(1), q = [];
  const go = k => { if (!m[k] && o[k]) { o[k] = 0; q.push(k); } };
  for (let i = 0; i < nx; i++) { go(i); go((ny - 1) * nx + i); }
  for (let j = 0; j < ny; j++) { go(j * nx); go(j * nx + nx - 1); }
  while (q.length) { const k = q.pop(), i = k % nx; if (i) go(k - 1); if (i < nx - 1) go(k + 1); if (k >= nx) go(k - nx); if (k < m.length - nx) go(k + nx); }
  return o;
}
function moments(m, nx, ny) {
  let n = 0, x = 0, y = 0;
  for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k++) if (m[k]) { n++; x += i; y += j; }
  return { n, x: x / n, y: y / n };
}
// image {g, w, h, bg} pulled back through B (grid index → image index); outside = background
function pull(s, B, nx, ny) {
  const img = new Float32Array(nx * ny);
  for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k++) {
    const x = B[0] * i + B[2] * j + B[4], y = B[1] * i + B[3] * j + B[5];
    if (!(x >= 0 && y >= 0 && x <= s.w - 1 && y <= s.h - 1)) { img[k] = s.bg; continue; }
    const a = Math.min(s.w - 2, x | 0), b = Math.min(s.h - 2, y | 0), u = x - a, v = y - b, p = b * s.w + a, r = p + s.w;
    img[k] = (1 - v) * ((1 - u) * s.g[p] + u * s.g[p + 1]) + v * ((1 - u) * s.g[r] + u * s.g[r + 1]);
  }
  return img;
}

// slice grey levels g and opacity a → √tissue area of about `target` px, smoothed (sigma px), cropped to the tissue, padded; P×P patches.
// The tissue mask (closed, filled) only serves to crop and to start the registration.
// toGrid: full-resolution px (edges at 0 and w) → grid index
export function prepare({ g, a, w, h, bg }, { target, sigma, P }) {
  const area = a.reduce((n, x) => n + (x > 0.5), 0);
  let k = 1;
  if (!area) throw Error('no tissue: check the background settings');
  while (Math.sqrt(area) / (2 * k) > 0.9 * target) {
    const w2 = w >> 1, h2 = h >> 1, half = f => Float32Array.from({ length: w2 * h2 }, (_, q) => { const p = 2 * ((q / w2) | 0) * w + 2 * (q % w2); return (f[p] + f[p + 1] + f[p + w] + f[p + w + 1]) / 4; });
    g = half(g); a = half(a); w = w2; h = h2; k *= 2;
  }
  const r = Math.max(1, Math.round(0.02 * Math.sqrt(area) / k)), m = fill(morph(morph(Uint8Array.from(a, x => x > 0.4), w, h, r, 1), w, h, r, 0), w, h);
  g = blur(g, w, h, sigma);
  let i0 = w, i1 = 0, j0 = h, j1 = 0;
  for (let q = 0; q < m.length; q++) if (m[q]) { const i = q % w, j = (q / w) | 0; i0 = Math.min(i0, i); i1 = Math.max(i1, i); j0 = Math.min(j0, j); j1 = Math.max(j1, j); }
  const pad = Math.round(0.12 * Math.max(i1 - i0, j1 - j0)), W = i1 - i0 + 1 + 2 * pad, H = j1 - j0 + 1 + 2 * pad, I = new Float32Array(W * H).fill(bg), M = new Uint8Array(W * H);
  for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) { const q = (j - j0 + pad) * W + i - i0 + pad; I[q] = g[j * w + i]; M[q] = m[j * w + i]; }
  return { I, W, H, P, patches: patches(I, W, H, P), one: new Uint8Array(W * H).fill(1), c: moments(M, W, H), toGrid: [1 / k, 0, 0, 1 / k, pad - i0 - 0.5, pad - j0 - 0.5] };
}

// fixed patch set: every P×P block of the slice (every 2 px) with contrast, whatever the plane; q = first index, r = zero-mean, unit-norm values
function patches(I, W, H, P) {
  const q = [], r = [], n = P * P;
  for (let y = 0; y + P <= H; y += 2) for (let x = 0; x + P <= W; x += 2) {
    const v = new Float64Array(n);
    let m = 0, e = 0;
    for (let k = 0; k < n; k++) m += (v[k] = I[(y + ((k / P) | 0)) * W + x + k % P]) / n;
    for (let k = 0; k < n; k++) e += (v[k] -= m) ** 2;
    if (e > 1e-3) { q.push(y * W + x); for (const z of v) r.push(z / Math.sqrt(e)); }
  }
  if (!q.length) throw Error('no contrast in the slice');
  return { q: Int32Array.from(q), r: Float32Array.from(r) };
}
// mean CC² over the fixed patch set (0 where the atlas is flat)
function score({ patches: { q, r }, W, P }, img) {
  const n = P * P;
  let s = 0;
  for (let i = 0, k = 0; i < q.length; i++) {
    let b = 0, bb = 0, ab = 0;
    for (let j = 0, o = q[i]; j < P; j++, o += W) for (let x = 0; x < P; x++, k++) { const t = img[o + x]; b += t; bb += t * t; ab += r[k] * t; }
    const vb = bb - b * b / n;
    if (vb > 1e-5) s += ab * ab / vb;
  }
  return s / q.length;
}
function register(s, A, B, iters) {
  const { I, one, W, H } = s, opt = { patch: 5, similarity: 'cc2' };
  iters.forEach((n, stage) => {
    for (let it = 0; it < n; it++) {
      const m = match(I, one, pull(A, B, W, H), one, W, H, opt, 3);
      if (m.n < 8) return;
      const D = fitLinear(m, stage === 0);
      if (!D.every(isFinite)) return;
      B = amul(B, D);
      if (Math.max(...[[0, 0], [W, 0], [0, H], [W, H]].map(([x, y]) => { const q = aapply(D, x, y); return Math.hypot(q[0] - x, q[1] - y); })) < 0.1) break;
    }
  });
  return B;
}
// one plane {o, U, V, g: its grid} → best {score, B}, or null if there is almost no brain in it.
// With B0: affine from B0. Without: 24 rotations about the centroids, unmirrored and mirrored, at equal areas (the pixel size is not
// used), then rigid + affine from the best of each. The brain is nearly symmetric: the parity `flip` (1 unmirrored, -1 mirrored) is
// kept unless the other one is more than 5% better
export function evaluate({ vol, s }, { o, U, V, g }, B0, flip = 1) {
  const { R, B: brain } = reslice(vol, o, U, V, g), c = moments(brain, g.nx, g.ny);
  if (c.n < 60) return null;
  const A = { g: R, w: g.nx, h: g.ny, bg: 0 }, val = B => score(s, pull(A, B, s.W, s.H));
  if (B0) { const B = register(s, A, B0, [0, 6]); return { B, score: val(B) }; }
  const k = Math.sqrt(c.n / s.c.n), r = [flip, -flip].map(f => {
    let best = null;
    for (let a = 0; a < 24; a++) {
      const x = Math.cos(a * Math.PI / 12) * k, y = Math.sin(a * Math.PI / 12) * k, L = [f * x, -y, -f * y, -x];
      const B = [...L, c.x - L[0] * s.c.x - L[2] * s.c.y, c.y - L[1] * s.c.x - L[3] * s.c.y], v = val(B);
      if (!best || v > best.v) best = { B, v };
    }
    const B = register(s, A, best.B, [8, 8]);
    return { B, score: val(B) };
  });
  return r[1].score > 1.05 * r[0].score ? r[1] : r[0];
}

// local search over the plane: p = [shift along the normal (mm), tilt, yaw (degrees)] around the start, pivoting on the slice's
// centroid. Every round tries ± one step on each, then the improving ones together; steps are halved when nothing improves.
// evalAll(planes, B0) → results; axes(tilt, yaw) → [U, V, N] (offsets from the start)
export async function refine(evalAll, axes, start, s, step, onRound = () => {}) {
  const { g } = start, [, , N0] = axes(0, 0);
  const first = (await evalAll([start], start.B))[0];
  if (!first) throw Error('no brain in this plane');
  const q = aapply(first.B, s.c.x, s.c.y), X = g.x0 + g.h * q[0], Y = g.y0 + g.h * q[1], c = add(add(start.o, start.U, X), start.V, Y);
  const plane = p => { const [U, V] = axes(p[1], p[2]); return { p, o: add(add(add(c, N0, p[0]), U, -X), V, -Y), U, V, g }; };
  const lim = [2, 15, 15], ok = p => p.every((x, i) => Math.abs(x) <= lim[i]);
  const run = async ps => { const l = ps.filter(ok).map(plane), r = await evalAll(l, best.B); return l.map((x, i) => ({ ...x, score: -1, ...r[i] })); };
  let best = { ...plane([0, 0, 0]), ...first }, d = [4 * step, 4, 4], n = 0;
  const score0 = best.score;
  while (d[1] >= 0.25 && n++ < 40) {
    const r = await run([0, 1, 2].flatMap(i => [1, -1].map(e => best.p.map((x, k) => (k === i ? x + e * d[i] : x)))));
    const up = [0, 1, 2].map(i => r.filter(x => x.p[i] !== best.p[i]).reduce((a, b) => (b.score > a.score ? b : a), best)), mv = up.filter(x => x.score > best.score);
    const all = mv.length > 1 ? await run([best.p.map((x, i) => up[i].p[i])]) : [];
    const top = [...mv, ...all].reduce((a, b) => (b.score > a.score ? b : a), best);
    if (top.score > best.score + 1e-5) best = top; else d = d.map(x => x / 2);
    onRound(best, score0, n);
  }
  return { ...best, score0, edge: best.p.some((x, i) => Math.abs(x) > lim[i] - 0.1) };
}

// worker pool on one level {vol, s}: run([{plane, B0, flip}], onResult) → results in order
export function pool(level, n = Math.min(8, Math.max(1, (navigator.hardwareConcurrency || 4) - 1))) {
  const ws = Array.from({ length: n }, () => { const w = new Worker(new URL('./guess-worker.js', import.meta.url), { type: 'module' }); w.postMessage({ level }); return w; });
  return {
    close: () => ws.forEach(w => w.terminate()),
    run: (tasks, onResult = () => {}) => new Promise((res, rej) => {
      const out = new Array(tasks.length);
      let next = 0, done = 0;
      if (!tasks.length) return res(out);
      const feed = w => { if (next < tasks.length) { w.postMessage({ id: next, ...tasks[next] }); next++; } };
      for (const w of ws) {
        w.onerror = e => rej(Error(e.message || 'worker failed'));
        w.onmessage = ({ data: m }) => {
          if (m.error) return rej(Error(m.error));
          out[m.id] = m.r; onResult(m.r, m.id, ++done);
          if (done === tasks.length) res(out); else feed(w);
        };
        feed(w); feed(w);  // one task queued ahead
      }
    }),
  };
}
