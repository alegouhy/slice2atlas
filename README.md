# slice2atlas

Browser tool to map a 2D histological slice onto a 4D (3D + time) atlas by manual annotation. The included example is a developing ferret brain MRI atlas (postnatal days 0–64) with a coronal Nissl section.

No build step, no dependencies: plain HTML + JavaScript (WebGL2).

## Run

```bash
python3 tools/serve.py 8765
```

Open http://localhost:8765. `serve.py` is a static server with caching disabled and an endpoint that saves annotations to `annotations/`. Any static host (e.g. GitHub Pages) also works; annotations are then kept with *Export* / *Import* only.

## Layout

- **Left panel — slice** (moving image): loading, overlay, placement, keypoints, annotation file.
- **Right panel — atlas** (reference): dataset, time, view, rotation, orientation, intensity. The vertical slider moves through the atlas.
- **Header toggle** (`Tab`): chooses which side is movable. The movable side's panel is highlighted; the other side's placement controls are locked.

The middle view shows the atlas resliced along the current plane, with the slice drawn on top.

## Atlas

Views are defined in world (RAS, mm) space from the NIfTI affine; the plane can be tilted to any oblique orientation. Contrast is one window in physical intensity units, shared by all time points. *Auto* sets it from the lowest value to the 99th percentile of brain voxels over all time points. The orientation view shows the brain surface of the current day and where the plane cuts it.

| | |
|---|---|
| two-finger scroll ↕ / ↔ | slice / time |
| pinch, ⌘+scroll | zoom at cursor |
| ⌥ + two-finger scroll | translate the view |
| click-drag | drag tool: Translate (`p`), Contrast (`c`), Rotate (`o`), Zoom (`z`) |
| drag + ⌃ / ⌘ / ⇧ / ⌥ | contrast / zoom / rotate (tilt + yaw) / in-plane spin |
| two-finger click-drag | contrast |
| double-click | recenter (atlas mode) |
| ↑ ↓ (⇧ ×10), ← →, space | slice, time, play |
| `+` `−` `f`, `r` | zoom in / out / fit, reset drag-tool changes |
| `1` `2` `3`, `i` | axial / coronal / sagittal, trilinear ↔ nearest |

## Slice

Images listed in `histo/index.json` appear in the slice menu; any JPEG/PNG/WebP can also be opened or dropped. The slice lies in the current atlas plane and follows its translation, zoom, depth and rotation. *Hide background* keys out the slide's border colour.

In slice mode: two-finger scroll or drag translates the slice, ⇧-drag (or the Rotate tool) rotates it around its centre following the cursor, ⌘-drag scales it. Arrows nudge it, `,` `.` rotate by 0.5°, `[` `]` change opacity, `h` hides it.

**Keypoints**: *Add* (`k`), then click on the slice; drag a keypoint to deform the slice. Remove one with *Remove* (`x`), ⌥-click, or hover + ⌫. Both models match keypoints exactly, and a new keypoint is placed on the tissue under the cursor:

- **MLS** (default): moving-least-squares rigid warp (Schaefer et al. 2006), weights 1/dist^(2α). Local and as-rigid-as-possible; *Locality* sets α.
- **TPS**: thin-plate spline. Smooth and more global; adding a keypoint leaves the existing deformation unchanged.

## Annotation file

With `serve.py`, work autosaves to `annotations/<slice>.json` and is restored when the slice is reopened. A save made from a stale tab is refused and the panel asks which version to keep. The file contains:

- `atlas`: time point and cutting plane (centre, `u`, `v`, `normal`, in mm)
- `placement`: slice position, angle, µm per pixel, flips
- `deformation`: `mls-rigid` (with `mls_alpha`) or `tps`
- `keypoints`: `source` (image pixel where placed), `target` (image pixel after dragging), `world` (atlas mm)

## Preparing data

The viewer reads a prepared dataset (`data/<name>/`), listed in `data/index.json`:

```bash
python3 tools/prepare.py atlas_4D.nii.gz data/ferret --name "Ferret P0–P64" --t0 0 --dt 1 --tunit days
python3 tools/surface.py data/ferret 'surfaces/traj_{t}.vtp' --lps
```

`prepare.py` (needs `numpy`, `nibabel`) crops the volume to the brain over all time points (world coordinates unchanged), stores each time point as a gzipped 8-bit frame with its intensity range, plus a half-resolution preview of all frames. The viewer shows the preview at once and streams full frames on demand.

`surface.py` (needs `pyvista`, `scipy`) attaches one brain surface per time point (`{t}` = frame index, shared topology), decimated and smoothed for the orientation view. `--lps` converts from ITK/LPS coordinates.

A `.nii` / `.nii.gz` can also be opened directly in the browser (*Open…* in the atlas panel); it is decoded frame by frame in a worker.
