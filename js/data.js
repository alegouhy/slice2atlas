export async function bytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw Error(`${url}: ${r.status}`);
  const b = new Uint8Array(await r.arrayBuffer());
  if (b[0] !== 0x1f || b[1] !== 0x8b) return b;
  return new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}

export async function openPrepared(base, onFrame, cap = 16) {
  const meta = await (await fetch(`${base}/meta.json`)).json();
  const pn = meta.preview.reduce((a, b) => a * b);
  const lru = new Map(), pend = new Set();
  let prev = null, want = [];
  bytes(`${base}/preview.raw.gz`).then(b => { prev = b; onFrame(-1); }).catch(console.error);

  const pump = () => {
    for (const t of want) {
      if (pend.size >= 2) return;
      if (t < 0 || t >= meta.nt || lru.has(t) || pend.has(t)) continue;
      pend.add(t);
      bytes(`${base}/frames/${String(t).padStart(3, '0')}.raw.gz`).then(b => {
        lru.set(t, b);
        for (const k of lru.keys()) { if (lru.size <= cap) break; if (!want.includes(k)) lru.delete(k); }
        onFrame(t);
      }).catch(console.error).finally(() => { pend.delete(t); pump(); });
    }
  };

  return {
    meta,
    get(t) {
      const [lo, hi] = meta.frames[t], f = lru.get(t);
      if (f) { lru.delete(t); lru.set(t, f); return { t, data: f, dims: meta.dims, lo, hi, full: true }; }
      return prev ? { t, data: prev.subarray(t * pn, (t + 1) * pn), dims: meta.preview, lo, hi, full: false } : null;
    },
    request(t, ahead = 2) {
      want = [t];
      for (let k = 1; k <= ahead; k++) want.push(t + k, t - k);
      pump();
    },
    loaded: () => meta.nt,
    samples: () => (prev ? meta.frames.map(([lo, hi], t) => ({ data: prev.subarray(t * pn, (t + 1) * pn), lo, hi })) : []),
    close() {},
  };
}

export function openNifti(file, onFrame) {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL('./nifti-worker.js', import.meta.url));
    const frames = [];
    let meta = null, n = 0;
    const ds = {
      get meta() { return meta; },
      get(t) {
        const f = frames[t];
        return f ? { t, data: f, dims: meta.dims, lo: meta.frames[t][0], hi: meta.frames[t][1], full: true } : null;
      },
      request() {},
      loaded: () => n,
      samples: () => frames.map((data, t) => data && { data, lo: meta.frames[t][0], hi: meta.frames[t][1] }).filter(Boolean),
      close: () => w.terminate(),
    };
    w.onmessage = ({ data: m }) => {
      if (m.error) { w.terminate(); meta ? alert(m.error) : reject(Error(m.error)); }
      else if (m.meta) { meta = { ...m.meta, frames: [] }; resolve(ds); }
      else if (m.data) { frames[m.t] = m.data; meta.frames[m.t] = [m.lo, m.hi]; n++; onFrame(m.t); }
      else if (m.done) w.terminate();
    };
    w.postMessage(file);
  });
}
