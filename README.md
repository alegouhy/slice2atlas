# slice2atlas

Browser tool to map a 2D histological slice onto a 4D (3D + time) atlas by manual annotation. The included example is a developing ferret brain MRI atlas (postnatal days 0–64) with a coronal Nissl section.

No build step, no dependencies: plain HTML + JavaScript (WebGL2).

## Run

```bash
python3 tools/serve.py 8765
```

Open http://localhost:8765. `serve.py` is a static server with caching disabled and an endpoint that saves annotations to `annotations/`. Any static host (e.g. GitHub Pages) also works; annotations are then kept with *Export* / *Import* only.

## Layout

- **Left panel — slice** (moving image): loading, overlay, placement, automatic alignment, keypoint refinement, annotation file.
- **Right panel — atlas** (reference): dataset, time, view, rotation, orientation, intensity. The vertical slider moves through the atlas.
- **Header toggle** (`Tab`): chooses which side is movable. The movable side's panel is highlighted; the other side's placement controls are locked.
- **Undo / redo** (↶ ↷, `⌘Z` / `⇧⌘Z`): steps through alignment changes — plane, depth, day, slice placement, keypoints, model. View zoom/translation and display settings are not part of the history.
- **`?`** (or the header button) shows every keyboard and trackpad shortcut; **ⓘ** (or the lab logos) shows acknowledgments and references.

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

**Keypoint refinement**: after the automatic alignment, keypoints refine the aligned slice. *Add* (`k`), then click on the slice; drag a keypoint to deform the slice. Remove one with *Remove* (`x`), ⌥-click, or hover + ⌫. The models match keypoints exactly (polyrigid and polyaffine numerically, usually within 0.02 px; extreme displacements or keypoints too close with conflicting handles can leave a visible gap), and a new keypoint is placed on the tissue under the cursor:

- **MLS** (default): moving-least-squares rigid warp (Schaefer et al. 2006), weights 1/dist^(2α). Local and as-rigid-as-possible; *Locality* sets α.
- **TPS**: thin-plate spline. Smooth and more global; adding a keypoint leaves the existing deformation unchanged.
- **Polyrigid**: Log-Euclidean polyrigid (Arsigny et al. 2009). Each keypoint carries a rigid transform T<sub>i</sub>: its translation (drag the keypoint) and a rotation (drag its handle). They are fused in the log domain, v(x) = Σ w<sub>i</sub>(x) log(T<sub>i</sub>) x̃ with normalized weights 1/dist^(2α), and the warp is exp(v), the flow of v over unit time (RK4), so it is invertible; the translations are then corrected so the keypoints are matched. *Locality* sets α. Without rotations it is a polytranslation.
- **Polyaffine**: the same with an affine transform per keypoint. Each keypoint has two handles, the images of the image x (orange) and y (blue) axes: pull one to scale along it (×0.4 to ×3), swing it to rotate that axis (both the same way: rotation, only one: shear). While dragging, the dotted line is the undeformed axis and the label gives its scale and angle. Moves that would flip or flatten the frame are ignored. Until its handles are moved, a keypoint keeps its polyrigid rotation.

## Automatic alignment

2D block matching in the stationary velocity field (SVF) framework, after Commowick et al., MICCAI 2012 (block matching with an SVF) and Arsigny et al., MICCAI 2006 (Log-Euclidean framework, exp by scaling and squaring). It runs on the placed slice, before keypoints. The reference is the atlas resliced on the current plane at the atlas voxel size, over the slice footprint; the moving image is the slice (luminance, background keyed as in the overlay, smoothed by σ = 1 px) after placement. The transformation is φ = T ∘ exp(v), T rigid or affine.

Three stages, each with its own *Run* and its own options (click the stage name), usually in order (✓ marks those in the current result):

- **Rigid**: rotation + translation, from the placement. Drops the affine and non-linear results.
- **Affine**: from the current rigid or affine result. Drops the non-linear result.
- **Non-linear**: v from zero, T kept.

Every stage runs coarse to fine (*Levels*, ×2 per level). At each iteration, every *Patch*×*Patch* block of the reference (in reference-grid pixels of that level, every half patch, flattest quarter discarded) is searched within ±*Search* px in the warped slice. The best displacement maximizes the similarity: **squared correlation** (CC², default; insensitive to contrast inversion) or correlation. Each match has a sub-pixel peak and a confidence tensor, the curvature of the similarity at the peak, so blocks along an edge only constrain the direction across it.

- Rigid / affine: the matches give a correction δ by least squares weighted by the confidence tensors (rotation linearized), trimmed twice for outliers; T ← T ∘ δ.
- Non-linear: the matches are combined into a dense correction δ by tensor-weighted Gaussian averaging (*Fluid σ*, regularizes each update) with one pass of outlier rejection. Then v ← G<sub>*Diffusion σ*</sub> ∗ (v + δ) (first-order BCH; regularizes the whole field).

A level ends after *Iterations* or when the correction falls below 0.02 px. The result follows the slice when it is moved. Existing keypoints stay on the same tissue and keep their targets. *Stop* keeps the current estimate, *Clear* removes the alignment; both are part of undo.

## Annotation file

With `serve.py`, work autosaves to `annotations/<slice>.json` and is restored when the slice is reopened. A save made from a stale tab is refused and the panel asks which version to keep. The file contains:

- `atlas`: time point and cutting plane (centre, `u`, `v`, `normal`, in mm)
- `placement`: slice position, angle, µm per pixel, flips
- `deformation`: `mls-rigid` (with `mls_alpha`), `tps`, `polyrigid` (with `polyrigid_alpha`) or `polyaffine` (with `polyaffine_alpha`)
- `keypoints`: `source` (pixel of the aligned slice where placed), `target` (pixel after dragging), `world` (atlas mm), `rotation` (polyrigid handle, degrees in image pixel axes, y down; omitted when 0), `matrix` (polyaffine handles, 2×2 in image pixel axes, column-major; when omitted, polyaffine uses `rotation`). Without automatic alignment, the aligned slice is the image itself
- `auto` (after an automatic alignment): `stages` (each with its parameters), `grid` (origin, spacing in mm and size, in the plane at run time), `placement` (A0: 2×3 affine from image px to that plane, column-major), `affine` (T, 2×3 in that plane, mm) and `velocity` (SVF v, mm, interleaved x y, row-major, `null` without a non-linear stage). An image px p maps to the aligned slice px A0⁻¹ ∘ exp(−v) ∘ T⁻¹ ∘ A0 (p); keypoints and the current placement apply after

## Preparing data

The viewer reads a prepared dataset (`data/<name>/`), listed in `data/index.json`:

```bash
python3 tools/prepare.py atlas_4D.nii.gz data/ferret --name "Ferret P0–P64" --t0 0 --dt 1 --tunit days
python3 tools/surface.py data/ferret 'surfaces/traj_{t}.vtp' --lps
```

`prepare.py` (needs `numpy`, `nibabel`) crops the volume to the brain over all time points (world coordinates unchanged), stores each time point as a gzipped 8-bit frame with its intensity range, plus a half-resolution preview of all frames. The viewer shows the preview at once and streams full frames on demand.

`surface.py` (needs `pyvista`, `scipy`) attaches one brain surface per time point (`{t}` = frame index, shared topology), decimated and smoothed for the orientation view. `--lps` converts from ITK/LPS coordinates.

A `.nii` / `.nii.gz` can also be opened directly in the browser (*Open…* in the atlas panel); it is decoded frame by frame in a worker.
