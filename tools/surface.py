#!/usr/bin/env python3
import argparse, gzip, json, os
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser(description='Attach a surface (static, or one per time point) to a prepared dataset')
ap.add_argument('dataset')
ap.add_argument('mesh', help='mesh file; use {t} for one mesh per time point, e.g. traj_{t}.vtp')
ap.add_argument('--lps', action='store_true', help='meshes are in LPS (ITK) coordinates: negate x and y')
ap.add_argument('--reduce', type=float, default=0.75, help='fraction of triangles removed')
ap.add_argument('--smooth', type=int, default=10, help='Taubin smoothing iterations')
a = ap.parse_args()

mp = os.path.join(a.dataset, 'meta.json')
meta = json.load(open(mp))
paths = [a.mesh.format(t=t) for t in range(meta['nt'])] if '{t}' in a.mesh else [a.mesh]
meshes = [pv.read(p).triangulate() for p in paths]
ref = meshes[-1]
if any(m.n_points != ref.n_points or not np.array_equal(m.faces, ref.faces) for m in meshes):
    raise SystemExit('meshes must share the same topology')

dec = ref.decimate_pro(a.reduce, preserve_topology=True) if a.reduce > 0 else ref
keep = cKDTree(ref.points).query(dec.points)[1]
faces = dec.faces.reshape(-1, 4)[:, 1:]
if a.lps:
    faces = faces[:, ::-1]

P, Nm = [], []
for m in meshes:
    s = pv.PolyData(np.asarray(m.points)[keep] * ([-1, -1, 1] if a.lps else 1), np.c_[np.full(len(faces), 3), faces].ravel())
    if a.smooth > 0:
        s = s.smooth_taubin(n_iter=a.smooth, pass_band=0.05)
    s = s.compute_normals(cell_normals=False, split_vertices=False, consistent_normals=False)
    P.append(np.asarray(s.points, np.float32)); Nm.append(np.asarray(s.point_data['Normals'], np.float32))
P, Nm = np.stack(P), np.stack(Nm)
lo, hi = P.min((0, 1)), P.max((0, 1))
sc = (hi - lo) / 65534
qp = np.round((P - lo) / sc - 32767).astype(np.int16)
qn = np.round(Nm * 127).astype(np.int8)

with gzip.open(os.path.join(a.dataset, 'surface.bin.gz'), 'wb') as o:
    o.write(faces.astype(np.uint32).tobytes()); o.write(qp.tobytes()); o.write(qn.tobytes())
old = os.path.join(a.dataset, 'surface.bin')
if os.path.exists(old):
    os.remove(old)
meta['surface'] = dict(file='surface.bin.gz', nv=len(keep), nf=len(faces), nt=len(meshes), lo=lo.tolist(), scale=sc.tolist())
json.dump(meta, open(mp, 'w'))
print(f'{len(meshes)} meshes, {len(keep)} vertices, {len(faces)} triangles -> {a.dataset}/surface.bin.gz')
