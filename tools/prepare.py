#!/usr/bin/env python3
import argparse, gzip, json, os, sys, time
import numpy as np
import nibabel as nib


def frames(path, hdr, off):
    shape = hdr.get_data_shape()
    nt = shape[3] if len(shape) > 3 else 1
    dt = hdr.get_data_dtype()
    n = int(np.prod(shape[:3]))
    slope, inter = hdr.get_slope_inter()
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rb') as f:
        f.read(off)
        for _ in range(nt):
            a = np.frombuffer(f.read(n * dt.itemsize), dt).astype(np.float32)
            if slope not in (None, 0) and not np.isnan(slope):
                a = a * slope + (inter or 0)
            yield a.reshape(shape[:3], order='F')


def quantize(a, pct):
    lo = float(a.min())
    nz = a[a != lo]
    hi = float(np.percentile(nz, pct)) if nz.size else lo + 1
    if hi <= lo:
        hi = lo + 1
    q = np.clip((a - lo) * (255 / (hi - lo)) + 0.5, 0, 255).astype(np.uint8)
    return q, lo, hi


def half(q):
    p = [(0, s % 2) for s in q.shape]
    q = np.pad(q, p, mode='edge').astype(np.uint16)
    s = q[0::2, 0::2, 0::2] + q[1::2, 0::2, 0::2] + q[0::2, 1::2, 0::2] + q[0::2, 0::2, 1::2] \
        + q[1::2, 1::2, 0::2] + q[1::2, 0::2, 1::2] + q[0::2, 1::2, 1::2] + q[1::2, 1::2, 1::2]
    return ((s + 4) // 8).astype(np.uint8)


def bbox(path, hdr, off, margin):
    shape = hdr.get_data_shape()[:3]
    m = np.zeros(shape, bool)
    for f in frames(path, hdr, off):
        m |= f != f.min()
    if not m.any():
        return [slice(0, s) for s in shape]
    sl = []
    for ax, n in enumerate(shape):
        p = np.where(m.any(axis=tuple(i for i in range(3) if i != ax)))[0]
        a, b = max(0, p[0] - margin), min(n, p[-1] + 1 + margin)
        if (b - a) % 2:
            b, a = (b + 1, a) if b < n else (b, max(0, a - 1))
        sl.append(slice(int(a), int(b)))
    return sl


def main():
    ap = argparse.ArgumentParser(description='Convert a 3D/4D NIfTI into the viewer format')
    ap.add_argument('nifti')
    ap.add_argument('out')
    ap.add_argument('--name')
    ap.add_argument('--t0', type=float, default=None)
    ap.add_argument('--dt', type=float, default=None)
    ap.add_argument('--tunit', default=None)
    ap.add_argument('--pct', type=float, default=99.95)
    ap.add_argument('--margin', type=int, default=2, help='voxels kept around the union of non-background voxels')
    ap.add_argument('--no-crop', action='store_true')
    a = ap.parse_args()

    img = nib.load(a.nifti)
    hdr = img.header
    shape = hdr.get_data_shape()
    nt = shape[3] if len(shape) > 3 else 1
    zooms = hdr.get_zooms()
    dt = a.dt if a.dt is not None else (float(zooms[3]) if len(zooms) > 3 and zooms[3] > 0 else 1.0)
    t0 = a.t0 if a.t0 is not None else float(hdr['toffset'])
    tunit = a.tunit if a.tunit is not None else (hdr.get_xyzt_units()[1] or '')
    os.makedirs(os.path.join(a.out, 'frames'), exist_ok=True)
    off = img.dataobj.offset

    crop = [slice(0, s) for s in shape[:3]] if a.no_crop else bbox(a.nifti, hdr, off, a.margin)
    A = img.affine.copy()
    A[:3, 3] = (A @ ([c.start for c in crop] + [1]))[:3]
    dims = [c.stop - c.start for c in crop]
    print(f'crop {list(shape[:3])} -> {dims} (offset {[c.start for c in crop]})', file=sys.stderr)

    meta = dict(name=a.name or os.path.basename(a.out.rstrip('/')), dims=dims, crop=[c.start for c in crop],
                pixdim=[float(z) for z in zooms[:3]], affine=A.tolist(), nt=nt,
                times=[t0 + i * dt for i in range(nt)], tunit=tunit, frames=[])
    preview = []
    t = time.time()
    for i, f in enumerate(frames(a.nifti, hdr, off)):
        q, lo, hi = quantize(f[tuple(crop)], a.pct)
        with gzip.open(os.path.join(a.out, 'frames', f'{i:03d}.raw.gz'), 'wb', compresslevel=6) as g:
            g.write(q.tobytes(order='F'))
        h = half(q)
        preview.append(h.tobytes(order='F'))
        meta['frames'].append([lo, hi])
        print(f'\rframe {i + 1}/{nt}  {time.time() - t:.0f}s', end='', file=sys.stderr)
    meta['preview'] = [int(s) for s in h.shape]
    with gzip.open(os.path.join(a.out, 'preview.raw.gz'), 'wb', compresslevel=6) as g:
        g.write(b''.join(preview))
    mp = os.path.join(a.out, 'meta.json')
    if os.path.exists(mp) and 'surface' in (old := json.load(open(mp))):
        meta['surface'] = old['surface']
    with open(mp, 'w') as f:
        json.dump(meta, f)

    idx_path = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'index.json')
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else []
    rel = os.path.basename(a.out.rstrip('/'))
    idx = [d for d in idx if d['path'] != rel] + [dict(name=meta['name'], path=rel)]
    json.dump(idx, open(idx_path, 'w'), indent=1)
    print(f'\ndone -> {a.out}', file=sys.stderr)


if __name__ == '__main__':
    main()
