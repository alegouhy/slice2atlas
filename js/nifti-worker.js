const TYPES = { 2: Uint8Array, 4: Int16Array, 8: Int32Array, 16: Float32Array, 64: Float64Array, 256: Int8Array, 512: Uint16Array, 768: Uint32Array };

self.onmessage = ({ data: file }) => run(file).catch(e => postMessage({ error: String(e.message || e) }));

async function run(file) {
  const sig = new Uint8Array(await file.slice(0, 2).arrayBuffer());
  let s = file.stream();
  if (sig[0] === 0x1f && sig[1] === 0x8b) s = s.pipeThrough(new DecompressionStream('gzip'));
  const rd = s.getReader();
  let cur = null, pos = 0;
  const read = async n => {
    const buf = new Uint8Array(n);
    for (let o = 0; o < n;) {
      if (!cur || pos >= cur.length) {
        const r = await rd.read();
        if (r.done) throw Error('unexpected end of file');
        cur = r.value; pos = 0;
      }
      const k = Math.min(n - o, cur.length - pos);
      buf.set(cur.subarray(pos, pos + k), o);
      o += k; pos += k;
    }
    return buf;
  };

  const hb = await read(348), dv = new DataView(hb.buffer);
  const le = dv.getInt32(0, true) === 348;
  if (!le && dv.getInt32(0, false) !== 348) throw Error('not a NIfTI-1 file');
  const i16 = o => dv.getInt16(o, le), f32 = o => dv.getFloat32(o, le);
  const dim = [...Array(8)].map((_, k) => i16(40 + 2 * k)), pix = [...Array(8)].map((_, k) => f32(76 + 4 * k));
  const type = i16(70), T = TYPES[type];
  if (!T) throw Error(`unsupported datatype ${type}`);
  let slope = f32(112), inter = f32(116);
  if (!slope || !isFinite(slope)) { slope = 1; inter = 0; }
  const units = hb[123], su = { 1: 1000, 3: 0.001 }[units & 7] || 1;
  const tunit = { 8: 's', 16: 'ms', 24: 'µs' }[units & 0x38] || '';
  const dims = [1, 2, 3].map(k => Math.max(1, dim[0] >= k ? dim[k] : 1));
  const nt = dim[0] >= 4 ? Math.max(1, dim[4]) : 1;

  let A;
  if (i16(254) > 0) A = [280, 296, 312].map(o => [0, 1, 2, 3].map(k => f32(o + 4 * k)));
  else if (i16(252) > 0) {
    const b = f32(256), c = f32(260), d = f32(264), a = Math.sqrt(Math.max(0, 1 - b * b - c * c - d * d));
    const R = [[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
      [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
      [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - c * c - b * b]];
    const z = [pix[1], pix[2], pix[3] * (pix[0] < 0 ? -1 : 1)];
    A = R.map((r, i) => [r[0] * z[0], r[1] * z[1], r[2] * z[2], f32(268 + 4 * i)]);
  } else A = [0, 1, 2].map(i => [0, 1, 2, 3].map(k => (k === i ? pix[i + 1] || 1 : 0)));
  A = [...A.map(r => r.map(x => x * su)), [0, 0, 0, 1]];

  const dt = pix[4] || 1, t0 = f32(136) || 0;
  postMessage({ meta: { name: file.name, dims, affine: A, nt, times: [...Array(nt)].map((_, i) => +(t0 + i * dt).toFixed(6)), tunit } });

  const off = Math.max(352, f32(108));
  await read(off - 348);
  const n = dims[0] * dims[1] * dims[2], bpe = T.BYTES_PER_ELEMENT;
  for (let t = 0; t < nt; t++) {
    const raw = await read(n * bpe);
    if (!le && bpe > 1) for (let i = 0; i < raw.length; i += bpe) raw.subarray(i, i + bpe).reverse();
    const { q, lo, hi } = quant(new T(raw.buffer));
    const a = lo * slope + inter, b = hi * slope + inter;
    postMessage({ t, data: q, lo: Math.min(a, b), hi: Math.max(a, b) }, [q.buffer]);
  }
  postMessage({ done: true });
}

function quant(a, pct = 0.9995) {
  const n = a.length;
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < n; i++) { const v = a[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
  if (!isFinite(mn) || !isFinite(mx)) { mn = 0; mx = 1; }
  const B = 4096, h = new Uint32Array(B), k = (B - 1) / (mx - mn || 1);
  let cnt = 0;
  for (let i = 0; i < n; i++) { const v = a[i]; if (v > mn && v <= mx) { h[((v - mn) * k) | 0]++; cnt++; } }
  let hi = mx;
  if (cnt) for (let b = 0, s = 0, tg = cnt * pct; b < B; b++) if ((s += h[b]) >= tg) { hi = mn + (b + 1) / k; break; }
  if (!(hi > mn)) hi = mn + 1;
  const q = new Uint8ClampedArray(n), sc = 255 / (hi - mn);
  for (let i = 0; i < n; i++) q[i] = (a[i] - mn) * sc;
  return { q: new Uint8Array(q.buffer), lo: mn, hi };
}
