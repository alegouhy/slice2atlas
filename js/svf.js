// dense 2D vector fields on an nx×ny grid, interleaved [x, y], in grid units

// bilinear lookup, clamped to the grid
export function bil(f, nx, ny, x, y, c = 2, o = [0, 0]) {
  x = Math.min(nx - 1, Math.max(0, x)); y = Math.min(ny - 1, Math.max(0, y));
  const i = Math.min(nx - 2, x | 0), j = Math.min(ny - 2, y | 0), a = x - i, b = y - j;
  const k = (j * nx + i) * c, l = k + nx * c;
  for (let q = 0; q < c; q++) o[q] = (1 - b) * ((1 - a) * f[k + q] + a * f[k + c + q]) + b * ((1 - a) * f[l + q] + a * f[l + c + q]);
  return o;
}

// displacement of a∘b: x ↦ b(x) + a(x + b(x))
export function compose(a, b, nx, ny, out = new Float32Array(a.length)) {
  const o = [0, 0];
  for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k += 2) {
    bil(a, nx, ny, i + b[k], j + b[k + 1], 2, o);
    out[k] = b[k] + o[0]; out[k + 1] = b[k + 1] + o[1];
  }
  return out;
}

// exp(s·v) by scaling and squaring
export function expv(v, nx, ny, s = 1) {
  let m = 0;
  for (let k = 0; k < v.length; k += 2) m = Math.max(m, Math.hypot(v[k], v[k + 1]));
  const K = m * Math.abs(s) > 0.25 ? Math.ceil(Math.log2(m * Math.abs(s) / 0.25)) : 0, f = s / 2 ** K;
  let u = v.map(x => x * f), t = new Float32Array(v.length);
  for (let n = 0; n < K; n++) { compose(u, u, nx, ny, t); [u, t] = [t, u]; }
  return u;
}

// separable Gaussian, c interleaved components, clamped borders
export function blur(f, nx, ny, sigma, c = 1) {
  if (!(sigma > 0)) return f;
  const r = Math.ceil(3 * sigma), w = Float64Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const sw = w.reduce((a, b) => a + b);
  w.forEach((x, i) => (w[i] = x / sw));
  const t = new Float32Array(f.length), o = new Float32Array(f.length);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) for (let q = 0; q < c; q++) {
    let s = 0;
    for (let d = -r; d <= r; d++) s += w[d + r] * f[(j * nx + Math.min(nx - 1, Math.max(0, i + d))) * c + q];
    t[(j * nx + i) * c + q] = s;
  }
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) for (let q = 0; q < c; q++) {
    let s = 0;
    for (let d = -r; d <= r; d++) s += w[d + r] * t[(Math.min(ny - 1, Math.max(0, j + d)) * nx + i) * c + q];
    o[(j * nx + i) * c + q] = s;
  }
  return o;
}

// 2D affine maps [a, b, c, d, e, f]: (x, y) ↦ (a x + c y + e, b x + d y + f)
export const amul = (A, B) => [A[0] * B[0] + A[2] * B[1], A[1] * B[0] + A[3] * B[1], A[0] * B[2] + A[2] * B[3], A[1] * B[2] + A[3] * B[3], A[0] * B[4] + A[2] * B[5] + A[4], A[1] * B[4] + A[3] * B[5] + A[5]];
export function ainv([a, b, c, d, e, f]) {
  const t = a * d - b * c;
  return [d / t, -b / t, -c / t, a / t, (c * f - d * e) / t, (b * e - a * f) / t];
}
export const aapply = (A, x, y) => [A[0] * x + A[2] * y + A[4], A[1] * x + A[3] * y + A[5]];
