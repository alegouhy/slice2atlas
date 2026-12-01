import { Renderer } from './gl.js';
import { openPrepared, openNifti } from './data.js';
import { listImages, isImage, decode } from './slice.js';
import { SurfaceView, loadSurface } from './surface.js';
import { fitWarp, invert, loggable, warpGrid } from './warp.js';
import { bil, expv, amul, ainv, aapply } from './svf.js';
import { shrink, prepare, refine, pool } from './guess.js';
import { hit } from './stats.js';
import { dot, add, sub, scale, cross, norm, rot, aff, lin, affInv } from './vec.js';

const $ = id => document.getElementById(id);
const rad = d => d * Math.PI / 180;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const setNum = (id, v) => { if (document.activeElement !== $(id)) $(id).value = v; };  // not while typing
const wrap = d => ((d + 180) % 360 + 360) % 360 - 180;
const BG = [0.07, 0.08, 0.1];
const BASES = {
  axial: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  coronal: [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
  sagittal: [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
};
const VIEWS = Object.keys(BASES);

const st = { view: 'axial', tilt: 0, yaw: 0, spin: 0, t: 0, c: [0, 0, 0], zoom: 0.1, win: [0, 1] };
const W = { az: -40, el: 25 };
const GN = 128;
const sl = { name: '', w: 0, h: 0, s: 0.01, x: 0, y: 0, rot: 0, fx: 1, fy: 1, bg: [0, 0, 0], loaded: false, pins: [], model: 'mls', alpha: 1, reach: 10, auto: null, rgb: null, warp: (x, y) => [x, y], grid: new Float32Array((GN + 1) ** 2 * 2) };
let hoverPin = -1, anno = { saved: null, exists: false, pending: null, ok: true, base: null, conflict: null };
let ds = null, V = null, frame = null, U, Vv, N, sr = null, playing = null, pending = false, mouse = null, wheelAcc = 0;

const view = $('view'), ov = $('ov'), octx = ov.getContext('2d');
let gl, surf = false, surfR = 0;
const sv = new SurfaceView($('orientGL'));
try { gl = new Renderer($('gl')); gl.sliceMesh(GN); } catch (e) { $('status').textContent = e.message; throw e; }

function setVolume(meta) {
  const A = meta.affine, d = meta.dims, Ai = affInv(A), corners = [];
  for (let b = 0; b < 8; b++) corners.push(aff(A, [0, 1, 2].map(k => (b >> k & 1 ? d[k] - 0.5 : -0.5))));
  V = { meta, dims: d, A, Ai, corners, vc: aff(A, d.map(x => (x - 1) / 2)) };
}

function axesOf(view, tilt, yaw, spin) {
  let [u, v, n] = BASES[view];
  const y = rad(yaw), x = rad(tilt), z = rad(spin);
  u = rot(u, v, y); n = rot(n, v, y);
  v = rot(v, u, x); n = rot(n, u, x);
  u = rot(u, n, z); v = rot(v, n, z);
  return [norm(u), norm(v), norm(n)];
}
function slicesAlong(n) {
  const p = V.corners.map(c => dot(sub(c, V.vc), n)), step = 1 / Math.max(...lin(V.Ai, n).map(Math.abs)), lo = Math.min(...p), hi = Math.max(...p);
  return { lo, hi, step, n: Math.max(1, Math.round((hi - lo) / step)) };
}
function orient() {
  [U, Vv, N] = axesOf(st.view, st.tilt, st.yaw, st.spin);
  sr = slicesAlong(N);
}

const depth = () => dot(sub(st.c, V.vc), N);
function setDepth(s) { st.c = add(st.c, N, clamp(s, sr.lo, sr.hi) - depth()); }
const moveSlice = k => { setDepth(depth() + k * sr.step); sync(); draw(); };

let needFit = false;
function fit(recenter) {
  const cw = view.clientWidth, ch = view.clientHeight;
  if (recenter) st.c = V.vc.slice();
  if (cw < 2 || ch < 2) { needFit = true; return; }
  needFit = false;
  fitZoom();
  st.c = add(V.vc, N, depth());
}
function fitZoom() {
  const cw = view.clientWidth, ch = view.clientHeight;
  if (cw < 2 || ch < 2) return;
  const pu = V.corners.map(c => dot(c, U)), pv = V.corners.map(c => dot(c, Vv));
  st.zoom = Math.max((Math.max(...pu) - Math.min(...pu)) / cw, (Math.max(...pv) - Math.min(...pv)) / ch) * 1.06;
}

function setView(name) {
  st.view = name; st.tilt = st.yaw = st.spin = 0;
  orient(); fit(false); sync(); draw();
}

function resetTools() {
  st.tilt = st.yaw = st.spin = 0;
  orient(); fit(false); autoWin(); sync(); draw();
}

function reset() {
  st.view = 'axial'; st.tilt = st.yaw = st.spin = 0;
  orient(); fit(true); sync(); draw();
}

// shared window for all time points: [lowest value, 99th percentile of brain (non-background) voxels over all frames]
function autoWin() {
  const f = V.meta.frames.filter(Boolean);
  if (!f.length) return;
  const lo = Math.min(...f.map(x => x[0])), hi = Math.max(...f.map(x => x[1])), S = ds.samples(), B = 4096, h = new Float64Array(B);
  let n = 0;
  for (const s of S) {
    const k = (s.hi - s.lo) / 255, a = B / (hi - lo || 1), d = s.data;
    for (let i = 0; i < d.length; i += 3) if (d[i]) { h[Math.min(B - 1, ((s.lo + d[i] * k - lo) * a) | 0)]++; n++; }
  }
  let top = hi;
  if (n) for (let b = 0, c = 0; b < B; b++) if ((c += h[b]) >= 0.99 * n) { top = lo + (b + 1) / B * (hi - lo); break; }
  st.win = [lo, top];
  st.winAuto = true;
}

function setTime(t) {
  if (!V) return;
  st.t = clamp(t, 0, V.meta.nt - 1);
  ds.request(st.t, playing ? 3 : 2);
  sync(); draw();
}

function texMap(cw, ch) {
  const d = V.dims, hw = cw / 2 * st.zoom, hh = ch / 2 * st.zoom;
  const e0 = add(aff(V.Ai, st.c), [0.5, 0.5, 0.5]).map((x, i) => x / d[i]);
  const ex = lin(V.Ai, scale(U, hw)).map((x, i) => x / d[i]);
  const ey = lin(V.Ai, scale(Vv, hh)).map((x, i) => x / d[i]);
  return { e0, ex, ey };
}

// slice lives in the current atlas plane: (x, y) mm from the plane's volume-centre point, rot deg, s mm/px
const planeC = () => { const o = add(V.vc, N, depth()), d = sub(st.c, o); return [dot(d, U), dot(d, Vv)]; };
function sliceAxes() {
  const a = rad(sl.rot), c = Math.cos(a), s = Math.sin(a), R = ([x, y]) => [c * x - s * y, s * x + c * y];
  return [R([sl.w * sl.s * sl.fx, 0]), R([0, -sl.h * sl.s * sl.fy])];
}
function sliceM(cw, ch) {
  const hw = cw / 2 * st.zoom, hh = ch / 2 * st.zoom, [cx, cy] = planeC(), [X, Y] = sliceAxes();
  const tx = sl.x - cx - (X[0] + Y[0]) / 2, ty = sl.y - cy - (X[1] + Y[1]) / 2;
  return [X[0] / hw, X[1] / hh, 0, Y[0] / hw, Y[1] / hh, 0, tx / hw, ty / hh, 1];
}
// placement: image px (after automatic alignment and keypoint warp) ↔ plane mm
function place([px, py]) {
  const [X, Y] = sliceAxes(), u = px / sl.w - 0.5, v = py / sl.h - 0.5;
  return [sl.x + X[0] * u + Y[0] * v, sl.y + X[1] * u + Y[1] * v];
}
const placeM = () => { const t = place([0, 0]), ex = place([1, 0]), ey = place([0, 1]); return [ex[0] - t[0], ex[1] - t[1], ey[0] - t[0], ey[1] - t[1], t[0], t[1]].map(p7); };
function unplace([x, y]) {
  const dx = x - sl.x, dy = y - sl.y, a = -rad(sl.rot), c = Math.cos(a), s = Math.sin(a);
  return [(c * dx - s * dy) / (sl.s * sl.fx) + sl.w / 2, -(s * dx + c * dy) / (sl.s * sl.fy) + sl.h / 2];
}
function planeToScreen([x, y]) {
  const [cx, cy] = planeC();
  return [view.clientWidth / 2 + (x - cx) / st.zoom, view.clientHeight / 2 - (y - cy) / st.zoom];
}
function toPixel(mx, my) {
  const [cx, cy] = planeC();
  return unplace([cx + (mx - view.clientWidth / 2) * st.zoom, cy + (view.clientHeight / 2 - my) * st.zoom]);
}
// pins: s = where placed, t = where dragged (image px after automatic alignment, before placement)
const pixToScreen = p => planeToScreen(place(p));
// automatic alignment ψ = A0⁻¹ ∘ exp(−v) ∘ T⁻¹ ∘ A0 (image px → aligned image px), ψ⁻¹ = A0⁻¹ ∘ T ∘ exp(v) ∘ A0:
// T affine and v SVF on the atlas plane grid of the run, A0 = placement at that time
function psiAt(a, f, x, y) {
  if (!a) return [x, y];
  const { pre, u, post } = a[f], [X, Y] = aapply(pre, x, y), d = u ? bil(u, a.nx, a.ny, (X - a.x0) / a.h, (Y - a.y0) / a.h) : [0, 0];
  return aapply(post, X + d[0] * a.h, Y + d[1] * a.h);
}
const psi = (x, y) => psiAt(sl.auto, 'f', x, y);
const srcOf = q => invert(sl.warp, q);
function updateWarp() {
  sl.warp = fitWarp(sl.pins.map(p => p.s), sl.pins.map(p => p.t), sl.model, sl.alpha, sl.w, sl.h, sl.pins.map(matOf), sl.reach / 100 * Math.max(sl.w, sl.h));
  warpGrid((x, y) => sl.warp(...psi(x, y)), sl.w, sl.h, GN, sl.grid);
  gl.sliceWarp(sl.grid);
  $('kpN').textContent = sl.pins.length ? `${sl.pins.length}` : '';
  bmButtons();
  draw();
}
function hitPin(x, y, at = p => pixToScreen(p.t)) {
  let best = -1, bd = 81;
  sl.pins.forEach((p, i) => { const [a, b] = at(p), d = (a - x) ** 2 + (b - y) ** 2; if (d < bd) { bd = d; best = i; } });
  return best;
}
// 2×2 matrix of a keypoint [a, b, c, d] (columns = images of the x and y axes): polyrigid r, polyaffine m (r until a handle is moved)
const RMAX = 3.09, rotM = (r = 0) => { r = clamp(r, -RMAX, RMAX); return [Math.cos(r), Math.sin(r), -Math.sin(r), Math.cos(r)]; };
const matOf = p => (sl.model === 'polyaffine' && p.m) || rotM(p.r);
// handles: one (polyrigid) or two (polyaffine) knobs per keypoint at the tips of the matrix columns, hLen() screen px for length 1
const hLen = () => (sl.model === 'polyaffine' ? 44 : 28), hAxes = () => ({ polyrigid: [0], polyaffine: [0, 1] })[sl.model] || [];
const knob = (p, j, M = matOf(p)) => { const k = hLen() * st.zoom / sl.s; return pixToScreen([p.t[0] + M[2 * j] * k, p.t[1] + M[2 * j + 1] * k]); };
function hitKnob(x, y) {
  let best = null, bd = 81;
  sl.pins.forEach((p, pin) => { for (const axis of hAxes()) { const [a, b] = knob(p, axis), d = (a - x) ** 2 + (b - y) ** 2; if (d < bd) { bd = d; best = { pin, axis, ox: a - x, oy: b - y }; } } });
  return best;
}
// scale along an axis kept in [0.4, 3]; moves that would flip or flatten the frame are ignored
function moveKnob({ pin, axis, ox, oy }, x, y) {
  const p = sl.pins[pin], q = toPixel(x + ox, y + oy), dx = q[0] - p.t[0], dy = q[1] - p.t[1], l = Math.hypot(dx, dy);
  if (!l) return;
  if (sl.model === 'polyrigid') p.r = clamp(Math.atan2(dy, dx), -RMAX, RMAX);
  else {
    const M = matOf(p).slice(), f = clamp(l * sl.s / (hLen() * st.zoom), 0.4, 3) / l;
    M[2 * axis] = dx * f; M[2 * axis + 1] = dy * f;
    if (!loggable(M) || M[0] * M[3] - M[1] * M[2] < 0.2 * Math.hypot(M[0], M[1]) * Math.hypot(M[2], M[3])) return;
    p.m = M;
  }
  updateWarp();
}
function removePin(i) { sl.pins.splice(i, 1); hoverPin = -1; updateWarp(); }

function fitSlice() {
  if (!V || !sl.loaded) return;
  const pu = V.corners.map(c => dot(c, U)), pv = V.corners.map(c => dot(c, Vv));
  const r = (sl.rot / 90) % 2 ? [sl.h, sl.w] : [sl.w, sl.h];
  sl.s = 0.95 * Math.min((Math.max(...pu) - Math.min(...pu)) / r[0], (Math.max(...pv) - Math.min(...pv)) / r[1]);
  sl.x = sl.y = 0;
  syncSlice(); draw();
}
function syncSlice() {
  setNum('sOpV', `${$('sOp').value}%`);
  setNum('sTolV', $('sTol').value);
  if (document.activeElement !== $('sPx')) $('sPx').value = sl.loaded ? +(sl.s * 1000).toPrecision(4) : '';
  if (document.activeElement !== $('sRot')) $('sRot').value = sl.loaded ? +sl.rot.toFixed(2) : '';
  $('shud').textContent = sl.loaded ? `${sl.name}\n${sl.w}×${sl.h} px · ${+(sl.s * 1000).toPrecision(3)} µm/px` : '';
}
// annotation file: atlas plane + slice placement + keypoints (image px and atlas mm)
const canSave = location.hostname !== 'alegouhy.github.io';  // public site: file names and annotations must not leave the browser
const annoPath = () => `annotations/${sl.name.replace(/\.[^.]+$/, '')}.json`;
const r4 = x => Math.round(x * 1e4) / 1e4, rv = a => a.map(r4);
const atlasName = () => $('dataset').value || V.meta.name;
function snapshot() {
  const o = add(V.vc, N, depth());
  const world = p => { const [x, y] = place(p); return rv(add(add(o, U, x), Vv, y)); };
  return {
    version: 1,
    slice: { name: sl.name, width: sl.w, height: sl.h },
    atlas: { dataset: atlasName(), t: st.t, time: V.meta.times[st.t], tunit: V.meta.tunit, view: st.view, tilt: st.tilt, yaw: st.yaw, spin: st.spin, center: rv(st.c), origin: rv(o), u: rv(U), v: rv(Vv), normal: rv(N) },
    placement: { x: r4(sl.x), y: r4(sl.y), rot: r4(sl.rot), pixel_um: r4(sl.s * 1000), flip: [sl.fx, sl.fy] },
    deformation: { tps: 'tps', mls: 'mls-rigid' }[sl.model] || sl.model, ...(sl.model !== 'tps' ? { [`${sl.model}_alpha`]: sl.alpha } : {}),
    ...(/^poly/.test(sl.model) && sl.reach ? { [`${sl.model}_reach`]: sl.reach } : {}),
    keypoints: sl.pins.map(p => ({ source: rv(p.s), target: rv(p.t), world: world(p.t), ...(p.r ? { rotation: r4(p.r * 180 / Math.PI) } : {}), ...(p.m ? { matrix: rv(p.m) } : {}) })),
    ...(sl.auto ? { auto: sl.auto.json } : {}),
  };
}
function restore(a) {
  if (!V) { anno.pending = a; return; }
  const A = a.atlas, P = a.placement;
  Object.assign(st, { view: A.view, tilt: A.tilt, yaw: A.yaw, spin: A.spin });
  orient(); fitZoom();
  st.c = A.center.slice();
  Object.assign(sl, { x: P.x, y: P.y, rot: P.rot, s: P.pixel_um / 1000, fx: P.flip[0], fy: P.flip[1] });
  sl.pins = a.keypoints.map(k => ({ s: k.source.slice(), t: k.target.slice(), r: (k.rotation || 0) * Math.PI / 180, m: k.matrix?.slice() }));
  sl.model = ['tps', 'polyrigid', 'polyaffine'].includes(a.deformation) ? a.deformation : 'mls'; sl.alpha = a[`${sl.model}_alpha`] ?? 1; sl.reach = /^poly/.test(sl.model) ? a[`${sl.model}_reach`] ?? 0 : 10; syncModel();
  bmStop(); gsStop(); sl.auto = a.auto ? keepAuto(makeAuto(a.auto)) : null;
  anno.pending = null;
  setTime(A.t);
  updateWarp(); syncSlice();
}
function syncModel() {
  $('kpModel').value = sl.model; $('kpAlpha').value = sl.alpha; setNum('kpAlphaV', sl.alpha);
  $('kpAlphaRow').style.display = sl.model !== 'tps' ? '' : 'none';
  $('kpReach').value = sl.reach || 105; setNum('kpReachV', sl.reach ? `${sl.reach}%` : 'off');
  $('kpReachRow').style.display = /^poly/.test(sl.model) ? '' : 'none';
}
function setSaveMsg(t) { $('saveMsg').textContent = t; }
// each save names the version it was based on; the server refuses (409) if the file changed since
const sha = async t => crypto.subtle ? [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(t)))].map(b => b.toString(16).padStart(2, '0')).join('') : null;
let saving = false;
async function autosave() {
  if (!canSave || !sl.loaded || !V || drag || anno.pending || anno.conflict || saving || bm.worker || gs.pool) return;
  const j = JSON.stringify(snapshot());
  if (j === anno.saved || (!sl.pins.length && !sl.auto && !anno.exists) || !anno.ok) return;
  saving = true;
  try {
    const h = anno.base === null ? 'none' : await sha(anno.base), headers = h ? { 'X-Base': h } : {};
    const r = await fetch(`save?path=${encodeURIComponent(annoPath())}`, { method: 'POST', body: j, headers });
    if (r.status === 409) return showConflict(await r.text());
    if (!r.ok) throw Error(r.status);
    anno.saved = anno.base = j; anno.exists = true;
    setSaveMsg(`saved ${new Date().toLocaleTimeString()} → ${annoPath()}`);
  } catch (e) {
    anno.ok = false;
    setSaveMsg('use Export to save');
  } finally { saving = false; }
}
function showConflict(theirs) {
  anno.conflict = theirs === 'null' ? '' : theirs;
  $('conflictMsg').textContent = anno.conflict
    ? `${annoPath()} was saved from another tab or program after this tab loaded it. Autosave is paused here.`
    : `${annoPath()} was deleted after this tab loaded it. Autosave is paused here.`;
  $('cfTheirs').textContent = anno.conflict ? 'Load saved version' : 'Discard my keypoints';
  $('conflict').hidden = false;
  setSaveMsg('');
}
function resolveConflict(mine) {
  const theirs = anno.conflict;
  anno.base = theirs || null;
  if (!mine) {
    if (theirs) restore(JSON.parse(theirs)); else { sl.pins = []; updateWarp(); }
    anno.exists = !!theirs;
    anno.saved = JSON.stringify(snapshot());
  }
  anno.conflict = null;
  $('conflict').hidden = true;
  setSaveMsg(mine ? 'overwriting with this tab…' : 'loaded the saved version');
}
setInterval(autosave, 1000);
async function loadAnno() {
  anno.exists = false; anno.saved = null; anno.ok = true; anno.base = null; anno.conflict = null;
  $('conflict').hidden = true;
  if (!canSave) return setSaveMsg('use Export to save');
  try {
    const r = await fetch(annoPath());
    if (r.ok) { const t = await r.text(); restore(JSON.parse(t)); anno.base = t; anno.exists = true; setSaveMsg(`loaded ${annoPath()}`); }
    else setSaveMsg('');
  } catch { setSaveMsg(''); }
  if (V && !anno.pending) anno.saved = JSON.stringify(snapshot());
}
function exportAnno() {
  if (!sl.loaded || !V) return;
  hit('export');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(snapshot(), null, 1)], { type: 'application/json' }));
  a.download = annoPath().split('/').pop();
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
async function importAnno(file) {
  try {
    const a = JSON.parse(await file.text());
    if (!a.keypoints || !a.placement || !a.atlas) throw Error('not an annotation file');
    if (!V || !sl.loaded) throw Error('open the atlas and the slice first');
    const A = a.atlas, S = a.slice || {}, diff = [
      ['atlas', A.dataset, atlasName()], ['time point', A.time, V.meta.times[A.t] ?? 'none'],
      ['slice', S.name, sl.name], ['image size', S.width && `${S.width}×${S.height}`, `${sl.w}×${sl.h}`],
    ].filter(([, x, y]) => x != null && x !== y);
    if (diff.length && !confirm(`This annotation was made for something else:\n${diff.map(([k, x, y]) => `${k}: ${x} (here: ${y})`).join('\n')}\n\nImport anyway?`)) return setSaveMsg('import cancelled');
    restore(a);
  } catch (e) { setSaveMsg(`import failed: ${e.message}`); }
}

async function loadSlice(blob, name) {
  try {
    $('status').textContent = `loading ${name}…`;
    const im = await decode(blob, Math.min(gl.max2D, 8192));
    gl.uploadImage(im.bmp);
    const k = Math.min(1, 2048 / Math.max(im.w, im.h)), gw = Math.max(1, Math.round(im.w * k)), gh = Math.max(1, Math.round(im.h * k));
    const g = new OffscreenCanvas(gw, gh).getContext('2d', { willReadFrequently: true });
    g.imageSmoothingQuality = 'high'; g.drawImage(im.bmp, 0, 0, gw, gh);
    im.bmp.close();
    bmStop(); gsStop(); $('gsInfo').textContent = $('bmInfo').textContent = '';
    Object.assign(sl, { name, w: im.w, h: im.h, bg: im.bg, rot: 0, fx: 1, fy: 1, loaded: true, pins: [], auto: null, rgb: { w: gw, h: gh, d: g.getImageData(0, 0, gw, gh).data } });
    updateWarp();
    $('sMeta').textContent = `${name} — ${im.w}×${im.h} px`;
    $('status').textContent = '';
    if (blob instanceof File) hit('open-slice');
    if (V) fitSlice(); else syncSlice();
    await loadAnno();
    resetHistory();
  } catch (e) {
    console.error(e);
    $('status').textContent = `error: ${e.message}`;
  }
}

// undo/redo of the alignment (plane, depth, day, slice placement, keypoints, model);
// view zoom/translation and display settings are not tracked
const hist = { list: [], i: -1, timer: 0, restoring: false };
function alignState() {
  return JSON.stringify({
    view: st.view, tilt: st.tilt, yaw: st.yaw, spin: st.spin, depth: Math.round(depth() * 1e6) / 1e6, t: st.t,
    sl: sl.loaded ? { x: sl.x, y: sl.y, rot: sl.rot, s: sl.s, fx: sl.fx, fy: sl.fy, model: sl.model, alpha: sl.alpha, reach: sl.reach, pins: sl.pins, auto: sl.auto?.id ?? 0 } : null,
  });
}
function checkpoint() {
  clearTimeout(hist.timer);
  if (!V || drag || hist.restoring || bm.worker || gs.pool) return;
  const s = alignState();
  if (s === hist.list[hist.i]) return;
  hist.list = hist.list.slice(0, hist.i + 1);
  hist.list.push(s);
  if (hist.list.length > 300) hist.list.shift();
  hist.i = hist.list.length - 1;
  syncUndo();
}
const scheduleCheckpoint = () => { clearTimeout(hist.timer); hist.timer = setTimeout(checkpoint, 400); };
function resetHistory() { hist.list = []; hist.i = -1; checkpoint(); }
function applyState(s) {
  const a = JSON.parse(s);
  hist.restoring = true;
  Object.assign(st, { view: a.view, tilt: a.tilt, yaw: a.yaw, spin: a.spin });
  orient(); setDepth(a.depth);
  if (a.sl && sl.loaded) {
    const { pins, auto, ...p } = a.sl;
    Object.assign(sl, p);
    sl.auto = bm.store.get(auto) || null;
    sl.pins = pins.map(q => ({ s: q.s.slice(), t: q.t.slice(), r: q.r || 0, m: q.m?.slice() }));
    hoverPin = -1; syncModel(); updateWarp(); syncSlice();
  }
  setTime(a.t);
  hist.restoring = false;
}
function undo() { if (gs.pool) return; checkpoint(); if (hist.i > 0) applyState(hist.list[--hist.i]); syncUndo(); }
function redo() { if (gs.pool) return; if (hist.i < hist.list.length - 1) applyState(hist.list[++hist.i]); syncUndo(); }
function syncUndo() { $('undo').disabled = hist.i <= 0; $('redo').disabled = hist.i >= hist.list.length - 1; }

// automatic alignment: 2D block matching in the SVF framework (js/bm-worker.js); reference = atlas plane, moving = slice
const bm = { worker: null, run: null, seq: 0, store: new Map() };
const SIM = { cc2: 'CC²', cc: 'CC' };
const p7 = x => +x.toPrecision(7);
function makeAuto({ grid, placement: A0, affine: T = [1, 0, 0, 1, 0, 0], velocity, ...opt }) {
  opt.stages ??= [];
  const [nx, ny] = grid.dims, h = grid.spacing, vg = velocity && Float32Array.from(velocity, x => x / h), Ai = ainv(A0);
  return {
    id: ++bm.seq, x0: grid.origin[0], y0: grid.origin[1], h, nx, ny,
    f: { pre: amul(ainv(T), A0), u: vg && expv(vg, nx, ny, -1), post: Ai },
    b: { pre: A0, u: vg && expv(vg, nx, ny, 1), post: amul(Ai, T) },
    T, A0, json: { method: 'block-matching-svf', ...opt, grid, placement: A0, affine: T, velocity: velocity && Array.from(velocity, r4) },
  };
}
const keepAuto = a => (bm.store.set(a.id, a), a);
// options of one stage (each stage has its own)
const bmOpt = stage => {
  const v = k => $(`bm-${stage}-${k}`), n = (k, d, lo, hi, int = true) => { const x = +v(k).value; return isFinite(x) && x > 0 ? clamp(int ? Math.round(x) : x, lo, hi) : d; };
  const o = { similarity: v('similarity').value, patch: n('patch', 5, 2, 31), search: n('search', 3, 1, 20), levels: n('levels', 3, 1, 6), iterations: n('iterations', 10, 1, 200) };
  return stage === 'nonlinear' ? { ...o, fluid_sigma: n('fluid_sigma', 4, 0.5, 20, false), diffusion_sigma: +v('diffusion_sigma').value > 0 ? n('diffusion_sigma', 4, 0, 20, false) : 0 } : o;
};
const STAGES = { rigid: 'rigid', affine: 'affine', nonlinear: 'non-linear' };
// slice luminance g, background keyed to its colour as in the overlay (opacity a)
function sliceKeyed() {
  const { w, h, d } = sl.rgb, g = new Float32Array(w * h), A = new Float32Array(w * h);
  const L = (r, g, b) => 0.299 * r + 0.587 * g + 0.114 * b, bg = sl.bg, bL = L(...bg), key = $('sKey').checked, tol = $('sTol').value / 100;
  for (let i = 0; i < g.length; i++) {
    const r = d[4 * i] / 255, gg = d[4 * i + 1] / 255, b = d[4 * i + 2] / 255, dist = Math.hypot(r - bg[0], gg - bg[1], b - bg[2]);
    let a = d[4 * i + 3] / 255;
    if (key) { const e = tol * 1.6 + 0.02, t = clamp((dist - tol) / (e - tol), 0, 1); a *= t * t * (3 - 2 * t); }
    g[i] = bL + a * (L(r, gg, b) - bL); A[i] = a;
  }
  return { g, a: A, w, h, bg: bL };
}
// the same, box-halved down to about the reference spacing
function sliceGray(h) {
  let { g, w, h: H } = sliceKeyed(), px = sl.s * sl.w / w;
  while (px * 2 <= h && w > 16 && H > 16) {
    const w2 = w >> 1, h2 = H >> 1, o = new Float32Array(w2 * h2);
    for (let j = 0; j < h2; j++) for (let i = 0; i < w2; i++) { const k = 2 * j * w + 2 * i; o[j * w2 + i] = (g[k] + g[k + 1] + g[k + w] + g[k + w + 1]) / 4; }
    g = o; w = w2; H = h2; px *= 2;
  }
  return { g, w, h: H, k: w / sl.w };
}
// reference grid on the atlas plane (atlas voxel spacing) over the slice footprint; R = atlas, M = slice pulled back through the placement
function bmInput() {
  const f = ds.get(st.t);
  if (!f) throw Error('atlas frame not loaded');
  let h = Math.min(...[0, 1, 2].map(k => Math.hypot(V.A[0][k], V.A[1][k], V.A[2][k])));
  const o = add(V.vc, N, depth()), P = [];
  for (let i = 0; i <= 32; i++) for (const [a, b] of [[i / 32, 0], [i / 32, 1], [0, i / 32], [1, i / 32]]) P.push(place([a * sl.w, b * sl.h]), place(psi(a * sl.w, b * sl.h)));
  const cu = V.corners.map(c => dot(sub(c, o), U)), cv = V.corners.map(c => dot(sub(c, o), Vv));
  let [x0, x1, y0, y1] = [Math.min(...P.map(p => p[0])), Math.max(...P.map(p => p[0])), Math.min(...P.map(p => p[1])), Math.max(...P.map(p => p[1]))];
  const px = (x1 - x0) * 0.1, py = (y1 - y0) * 0.1;
  x0 = Math.max(x0 - px, Math.min(...cu)); x1 = Math.min(x1 + px, Math.max(...cu)); y0 = Math.max(y0 - py, Math.min(...cv)); y1 = Math.min(y1 + py, Math.max(...cv));
  if (!(x1 > x0 && y1 > y0)) throw Error('slice is outside the atlas');
  h = Math.max(h, (x1 - x0) / 767, (y1 - y0) / 767);
  const nx = Math.floor((x1 - x0) / h) + 1, ny = Math.floor((y1 - y0) / h) + 1, n = nx * ny;
  const R = new Float32Array(n), Rm = new Uint8Array(n), M = new Float32Array(n), Mm = new Uint8Array(n);
  const G = sliceGray(h), fd = f.dims, sc = fd.map((x, i) => x / V.dims[i]), D = f.data, Vd = V.dims;
  for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k++) {
    const x = x0 + i * h, y = y0 + j * h, vx = aff(V.Ai, add(add(o, U, x), Vv, y));
    if (vx.every((c, a) => c >= -0.5 && c <= Vd[a] - 0.5)) {
      const q = vx.map((c, a) => clamp((c + 0.5) * sc[a] - 0.5, 0, fd[a] - 1)), b = q.map((c, a) => Math.min(fd[a] - 2, c | 0)), t = q.map((c, a) => c - b[a]);
      let s = 0;
      for (let c = 0; c < 8; c++) {
        const e = [c & 1, c >> 1 & 1, c >> 2 & 1], w = e.reduce((m, z, a) => m * (z ? t[a] : 1 - t[a]), 1);
        if (w) s += w * D[b[0] + e[0] + fd[0] * (b[1] + e[1] + fd[1] * (b[2] + e[2]))];
      }
      R[k] = s; Rm[k] = 1;
    }
    const p = unplace([x, y]);
    if (p[0] >= 0 && p[1] >= 0 && p[0] <= sl.w && p[1] <= sl.h) {
      const gx = clamp(p[0] * G.k - 0.5, 0, G.w - 1), gy = clamp(p[1] * G.k - 0.5, 0, G.h - 1);
      M[k] = bil(G.g, G.w, G.h, gx, gy, 1)[0]; Mm[k] = 1;
    }
  }
  return { R, Rm, M, Mm, nx, ny, h, x0, y0, A0: placeM(), preview: !f.full };
}
// rigid / affine start from identity / the current linear part and drop what follows; non-linear keeps the linear part
function bmRun(stage) {
  if (bm.worker) { bmStop(); return; }
  if (!V || !sl.loaded || gs.pool) return;
  let inp;
  try { inp = bmInput(); } catch (e) { $('bmInfo').textContent = e.message; return; }
  const opt = bmOpt(stage), t0 = performance.now(), sim = SIM[opt.similarity], h = inp.h, [ox, oy] = [inp.x0, inp.y0], prev = sl.auto;
  const sopt = { stage: STAGES[stage], ...opt };
  const keepT = stage !== 'rigid' && prev, stages = [...(keepT ? prev.json.stages.filter(x => x.stage !== 'non-linear' && (stage === 'nonlinear' || x.stage !== 'affine')) : []), sopt];
  // current linear part moved into this run's frame: T' = A0' A0⁻¹ T A0 A0'⁻¹ (plane mm), then grid units
  const T = keepT ? amul(amul(inp.A0, ainv(prev.A0)), amul(prev.T, amul(prev.A0, ainv(inp.A0)))) : [1, 0, 0, 1, 0, 0];
  const T0 = [T[0], T[1], T[2], T[3], (T[4] - ox + T[0] * ox + T[2] * oy) / h, (T[5] - oy + T[1] * ox + T[3] * oy) / h];
  const toMM = ([a, b, c, d, e, f], s) => [a, b, c, d, ox - a * ox - c * oy + s * e, oy - b * ox - d * oy + s * f].map(p7);
  const result = m => makeAuto({ stages, grid: { origin: [p7(ox), p7(oy)], spacing: p7(h * m.scale), dims: [m.nx, m.ny] }, placement: inp.A0, affine: toMM(m.A, h * m.scale), velocity: m.v && m.v.map(x => x * h * m.scale) });
  // keypoints stay on the same tissue (targets stay put)
  const src = new WeakMap(sl.pins.map(p => [p, psiAt(prev, 'b', ...p.s)]));
  const w = bm.worker = new Worker(new URL('./bm-worker.js', import.meta.url), { type: 'module' });
  bm.run = stage; bmButtons(); hit(`align-${stage}`);
  $('bmInfo').textContent = `${inp.nx}×${inp.ny} reference grid, ${+(h * 1000).toPrecision(3)} µm${inp.preview ? ' (atlas preview)' : ''}…`;
  w.onmessage = ({ data: m }) => {
    if (m.error) { bmStop(); $('bmInfo').textContent = `failed: ${m.error}`; return; }
    const a = result(m);
    for (const p of sl.pins) p.s = psiAt(a, 'f', ...(src.get(p) ?? psiAt(sl.auto, 'b', ...p.s)));
    sl.auto = a; updateWarp();
    if (!m.done) { $('bmInfo').textContent = `${STAGES[stage]} · level ${m.level}/${m.levels} · iteration ${m.it} · ${m.blocks} blocks · ${sim} ${m.score.toFixed(3)}`; return; }
    bmStop();
    $('bmInfo').textContent = `${STAGES[stage]} done in ${((performance.now() - t0) / 1000).toFixed(1)} s · ${sim} ${m.score.toFixed(3)}`;
  };
  w.onerror = e => { bmStop(); $('bmInfo').textContent = `failed: ${e.message}`; };
  w.postMessage({ R: inp.R, Rm: inp.Rm, M: inp.M, Mm: inp.Mm, nx: inp.nx, ny: inp.ny, opt: { ...opt, stage, T0, fluid: opt.fluid_sigma, diffusion: opt.diffusion_sigma } }, [inp.R.buffer, inp.Rm.buffer, inp.M.buffer, inp.Mm.buffer]);
}
// running: the clicked stage button becomes Stop, the others are disabled; ✓ marks the stages of the current alignment
function bmButtons(run = bm.run) {
  const done = new Set((sl.auto?.json.stages || []).map(x => x.stage));
  document.querySelectorAll('[data-bm]').forEach(b => {
    const k = b.dataset.bm;
    b.textContent = run === k ? 'Stop' : 'Run'; b.classList.toggle('on', run === k); b.disabled = !!gs.pool || (!!run && run !== k);
    $(`bmOk-${k}`).textContent = done.has(STAGES[k]) ? '✓' : '';
  });
  $('bmClear').disabled = $('annoExport').disabled = !!run || !!gs.pool;
  for (const [id, k] of [['gsFind', 'find'], ['gsRefine', 'refine']]) { const b = $(id); b.textContent = gs.run === k ? 'Stop' : 'Run'; b.classList.toggle('on', gs.run === k); b.disabled = !!run || (!!gs.run && gs.run !== k); }
}
// stopping keeps the latest estimate
function bmStop() {
  if (!bm.worker) return;
  bm.worker.terminate(); bm.worker = null; bm.run = null;
  if (sl.auto) keepAuto(sl.auto);
  bmButtons();
  if (/^(rigid|affine|non-linear) ·/.test($('bmInfo').textContent)) $('bmInfo').textContent += ' · stopped';
  checkpoint();
}
// slice search (js/guess.js) at the current time point. Find: every slice of the current view; refine: depth, tilt and yaw around the current plane
const gs = { pool: null, run: null, back: null };  // back: puts back the state before a search
const gridMM = g => [g.h, 0, 0, g.h, g.x0, g.y0];
// atlas volume shrunk to about n voxels along its longest side; slice: √tissue area of about target px, smoothed by sigma px, P×P patches
// (refinement: twice the resolution, so about the same patch size in mm)
const GS = { find: { n: 64, target: 32, sigma: 0.7, P: 5 }, refine: { n: 128, target: 64, sigma: 1.5, P: 9 } };
function gsLevel({ n, ...o }) {
  const f = ds.get(st.t);
  if (!f) throw Error('atlas frame not loaded');
  const F = Math.max(1, Math.round(Math.max(...f.dims) / n)), vx = Math.min(...[0, 1, 2].map(k => Math.hypot(V.A[0][k], V.A[1][k], V.A[2][k]) * V.dims[k] / f.dims[k]));
  const s = prepare(sliceKeyed(), o), k = sl.rgb.w / sl.w;
  return { vol: shrink({ data: f.data, dims: f.dims, vdims: V.dims, Ai: V.Ai }, F), s, h: F * vx, toGrid: amul(s.toGrid, [k, 0, 0, k, 0, 0]) };
}
function gsGrid(u, v, h) {
  const [[x0, x1], [y0, y1]] = [u, v].map(e => { const p = V.corners.map(c => dot(sub(c, V.vc), e)); return [Math.min(...p), Math.max(...p)]; });
  return { x0, y0, h, nx: Math.ceil((x1 - x0) / h), ny: Math.ceil((y1 - y0) / h) };
}
// shows a result {view, tilt, yaw, spin, t, o, g, B}: plane, placement (closest similarity) and the rest as the affine stage; keypoints are dropped
function gsApply(r, toGrid, live) {
  Object.assign(st, { view: r.view, tilt: r.tilt, yaw: r.yaw, spin: r.spin });
  orient();
  const d = dot(sub(r.o, V.vc), N), e = sub(r.o, add(V.vc, N, d)), sx = dot(e, U), sy = dot(e, Vv);
  st.c = add(V.vc, N, d);
  const F = amul([1, 0, 0, 1, sx, sy], amul(gridMM(r.g), amul(r.B, toGrid))), fx = F[0] * F[3] - F[1] * F[2] < 0 ? 1 : -1, p = fx * F[0] - F[3], q = fx * F[1] + F[2];
  const [x, y] = aapply(F, sl.w / 2, sl.h / 2);
  Object.assign(sl, { x, y, s: Math.hypot(p, q) / 2, rot: Math.atan2(q, p) * 180 / Math.PI, fx, fy: 1, pins: [] });
  const A0 = placeM(), g = r.g;
  sl.auto = makeAuto({ stages: ['rigid', 'affine'].map(stage => ({ stage, from: 'slice search' })), grid: { origin: [p7(g.x0 + sx), p7(g.y0 + sy)], spacing: p7(g.h), dims: [g.nx, g.ny] }, placement: A0, affine: amul(A0, ainv(F)).map(p7), velocity: null });
  if (!live) keepAuto(sl.auto);
  hoverPin = -1;
  fitZoom(); updateWarp(); syncSlice(); setTime(r.t);
}
const gsName = r => `${r.view} ${r.d.toFixed(2)} mm`;
async function gsRun(mode) {
  if (gs.pool) { gsStop(' · stopped'); return; }
  if (!V || !sl.loaded || bm.worker) return;
  checkpoint();
  const t = st.t, info = x => ($('gsInfo').textContent = x), age = `${V.meta.times[t]} ${V.meta.tunit}`.trim();
  try {
    const L = gsLevel(GS[mode]), P = gs.pool = pool({ vol: L.vol, s: L.s }), live = () => gs.pool === P;
    gs.run = mode; bmButtons(); hit(mode === 'find' ? 'find-slice' : 'refine-plane');
    if (mode === 'find') {
      const { view } = st, [u, v, n] = axesOf(view, 0, 0, 0), r = slicesAlong(n), g = gsGrid(u, v, L.h);
      const list = Array.from({ length: r.n }, (_, i) => { const d = r.lo + (i + 0.5) * r.step; return { view, tilt: 0, yaw: 0, spin: 0, t, d, o: add(V.vc, n, d), U: u, V: v, g }; });
      let best = null, cur = null, shown = -1;
      const before = alignState(), c0 = st.c, z0 = st.zoom;
      gs.back = () => { applyState(before); st.c = c0; st.zoom = z0; sync(); draw(); };
      // scrolls through the planes as they are done (always forward, at most one per frame)
      const scroll = () => { if (live() && cur.i > shown) { shown = cur.i; gsApply(cur, L.toGrid, true); } };
      await P.run(list.map(({ o, U: u, V: v, g }) => ({ plane: { o, U: u, V: v, g }, flip: sl.fx * sl.fy })), (r, i, n) => {
        if (!live()) return;
        if (r && !(best?.score >= r.score)) best = { ...list[i], ...r };
        if (r && i > (cur?.i ?? -1)) { cur = { ...list[i], ...r, i }; requestAnimationFrame(scroll); }
        info(`${age} · ${n}/${list.length}${cur ? ` · ${gsName(cur)} (${cur.score.toFixed(3)})` : ''}${best ? ` · best ${gsName(best)} (${best.score.toFixed(3)})` : ''}`);
      });
      if (!live()) return;
      if (!best) throw Error('no plane with enough brain');
      gsStop(); gsApply(best, L.toGrid);
      info(`${age} · ${gsName(best)} · score ${best.score.toFixed(3)}`);
    } else {
      const { view, tilt, yaw, spin } = st, g = gsGrid(U, Vv, L.h), A = placeM(), a = sl.auto;
      const F = a ? amul(amul(A, ainv(a.A0)), amul(ainv(a.T), a.A0)) : A;
      const start = { o: add(V.vc, N, depth()), U, V: Vv, g, B: amul(ainv(gridMM(g)), amul(F, ainv(L.toGrid))) };
      const show = (r, live) => gsApply({ ...r, view, tilt: tilt + r.p[1], yaw: yaw + r.p[2], spin, t }, L.toGrid, live);
      const r = await refine((ps, B0) => P.run(ps.map(({ o, U: u, V: v, g: q }) => ({ plane: { o, U: u, V: v, g: q }, B0 }))), (dt, dy) => axesOf(view, tilt + dt, yaw + dy, spin), start, L.s, slicesAlong(N).step,
        (b, s0, n) => { if (live()) { show(b, true); info(`refine · round ${n} · score ${s0.toFixed(3)} → ${b.score.toFixed(3)} · tilt ${st.tilt.toFixed(1)}° yaw ${st.yaw.toFixed(1)}°`); } });
      if (!live()) return;
      gsStop(); show(r);
      info(`refined · score ${r.score0.toFixed(3)} → ${r.score.toFixed(3)}${r.edge ? ' · stopped at the ±2 mm / ±15° limit: check the plane' : ''}`);
    }
    checkpoint();
  } catch (e) { const back = gs.back; gsStop(); back?.(); info(`failed: ${e.message}`); }
}
function gsStop(msg = '') {
  if (!gs.pool) return;
  const back = gs.back;
  gs.pool.close(); gs.pool = gs.run = gs.back = null;
  bmButtons();
  if (!msg) return;
  if (back) back(); else if (sl.auto) keepAuto(sl.auto);
  $('gsInfo').textContent += msg; checkpoint();
}

const draw = () => { if (!pending) { pending = true; requestAnimationFrame(render); } };

function render() {
  pending = false;
  scheduleCheckpoint();
  const cw = view.clientWidth, ch = view.clientHeight;
  if (!V) { gl.draw(null, [0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0], BG); return; }
  const f = ds.get(st.t);
  if (f) frame = f;
  let key = null;
  if (frame) {
    key = frame.full ? 'full' : 'prev';
    if (gl.shown[key] !== frame.t || gl.tex[key]?.dims.join() !== frame.dims.join()) {
      gl.upload(key, frame.dims, frame.data);
      gl.shown[key] = frame.t;
    }
  }
  const { e0, ex, ey } = texMap(cw, ch);
  const [wl, wh] = st.win, r = (wh - wl) || 1e-9;
  gl.draw(key, e0, ex, ey, frame ? [(frame.hi - frame.lo) / r, (frame.lo - wl) / r] : [1, 0], BG);
  if (sl.loaded && $('sShow').checked) gl.drawSlice(sliceM(cw, ch), sl.bg, $('sKey').checked, $('sTol').value / 100, $('sOp').value / 100);
  overlay(cw, ch);
  widget();
  hud();
  info();
}

function letters(w) {
  const L = [['R', 'L'], ['A', 'P'], ['S', 'I']], a = w.map(Math.abs);
  return [0, 1, 2].sort((i, j) => a[j] - a[i]).filter((i, k) => k < 2 && (k === 0 || a[i] > 0.3)).map(i => L[i][w[i] > 0 ? 0 : 1]).join('');
}

function overlay(cw, ch) {
  const d = devicePixelRatio || 1;
  if (ov.width !== Math.round(cw * d) || ov.height !== Math.round(ch * d)) { ov.width = Math.round(cw * d); ov.height = Math.round(ch * d); }
  octx.setTransform(d, 0, 0, d, 0, 0);
  octx.clearRect(0, 0, cw, ch);
  const target = 120 * st.zoom, p = 10 ** Math.floor(Math.log10(target));
  const mm = [5, 2, 1].map(k => k * p).find(x => x <= target) || p, px = mm / st.zoom;
  octx.strokeStyle = octx.fillStyle = '#e6e9ee';
  octx.lineWidth = 2;
  octx.beginPath(); octx.moveTo(14, ch - 16); octx.lineTo(14 + px, ch - 16); octx.stroke();
  octx.font = '11px system-ui'; octx.fillText(`${+mm.toPrecision(3)} mm`, 14, ch - 22);
  if (sl.loaded && $('sShow').checked) {
    if ($('kpGrid').checked) {
      const m = GN + 1, S = (i, j) => planeToScreen(place([sl.grid[(j * m + i) * 2] * sl.w, sl.grid[(j * m + i) * 2 + 1] * sl.h]));
      octx.strokeStyle = '#ff9f5a66'; octx.lineWidth = 1; octx.beginPath();
      for (let a = 0; a <= GN; a += GN / 16) for (const ij of [0, 1]) for (let b = 0; b <= GN; b++) {
        const p = ij ? S(a, b) : S(b, a);
        b ? octx.lineTo(...p) : octx.moveTo(...p);
      }
      octx.stroke();
    }
    if (drag?.mode === 'srot') {
      const [ox, oy] = planeToScreen(place([sl.w / 2, sl.h / 2]));
      octx.strokeStyle = '#ff9f5a'; octx.lineWidth = 1.5;
      octx.beginPath(); octx.arc(ox, oy, 6, 0, 7); octx.moveTo(ox - 11, oy); octx.lineTo(ox + 11, oy); octx.moveTo(ox, oy - 11); octx.lineTo(ox, oy + 11); octx.stroke();
      octx.setLineDash([4, 4]); octx.beginPath(); octx.moveTo(ox, oy); octx.lineTo(drag.lx, drag.ly); octx.stroke(); octx.setLineDash([]);
    }
    if ($('kpShow').checked) sl.pins.forEach((p, i) => {
      const t = pixToScreen(p.t), s0 = pixToScreen(p.s), hot = i === hoverPin || drag?.pin === i;
      if (Math.hypot(t[0] - s0[0], t[1] - s0[1]) > 1) {
        octx.strokeStyle = '#ffffff88'; octx.lineWidth = 1; octx.setLineDash([3, 3]);
        octx.beginPath(); octx.moveTo(...s0); octx.lineTo(...t); octx.stroke(); octx.setLineDash([]);
        octx.fillStyle = '#ffffffaa'; octx.beginPath(); octx.arc(...s0, 2, 0, 7); octx.fill();
      }
      for (const j of hAxes()) {
        const k = knob(p, j), on = drag?.mode === 'knob' && drag.pin === i && drag.axis === j, col = j ? '#5ad1ff' : '#ff9f5a';
        if (on) {
          const k0 = knob(p, j, [1, 0, 0, 1]), a = [k0[0] - t[0], k0[1] - t[1]], b = [k[0] - t[0], k[1] - t[1]], d = -Math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]) * 180 / Math.PI;
          octx.strokeStyle = '#ffffff66'; octx.lineWidth = 1; octx.setLineDash([2, 3]); octx.beginPath(); octx.moveTo(...t); octx.lineTo(...k0); octx.stroke(); octx.setLineDash([]);
          octx.fillStyle = '#fff'; octx.font = '600 11px system-ui';
          octx.fillText(`${sl.model === 'polyaffine' ? `×${(Math.hypot(...b) / Math.hypot(...a)).toFixed(2)}  ` : ''}${d > 0 ? '+' : ''}${d.toFixed(1)}°`, k[0] + 7, k[1] + 4);
        }
        octx.strokeStyle = hot ? '#fff' : col + 'cc'; octx.lineWidth = 1.5; octx.beginPath(); octx.moveTo(...t); octx.lineTo(...k); octx.stroke();
        octx.fillStyle = on ? '#fff' : col; octx.strokeStyle = '#1a0d00'; octx.beginPath(); octx.arc(...k, 3.5, 0, 7); octx.fill(); octx.stroke();
      }
      octx.fillStyle = hot ? (stool === 'premove' && mode === 'slice' ? '#ff4d4d' : '#fff') : '#ff9f5a'; octx.strokeStyle = '#1a0d00'; octx.lineWidth = 1.5;
      octx.beginPath(); octx.arc(...t, hot ? 7 : 5.5, 0, 7); octx.fill(); octx.stroke();
      octx.fillStyle = '#ffd9bd'; octx.font = '600 11px system-ui'; octx.fillText(i + 1, t[0] + 8, t[1] - 7);
    });
  }
  $('lR').textContent = letters(U); $('lL').textContent = letters(scale(U, -1));
  $('lT').textContent = letters(Vv); $('lB').textContent = letters(scale(Vv, -1));
}

function hud() {
  const m = V.meta, n = ds.loaded();
  let s = `${m.name}\n${V.dims.join('×')}${m.nt > 1 ? `×${m.nt}` : ''}`;
  if (frame && !frame.full) s += '\npreview…';
  if (!frame || frame.t !== st.t) s += '\nloading…';
  $('hud').textContent = s;
  $('status').textContent = n < m.nt ? `decoding ${n}/${m.nt}` : '';
}

function info() {
  if (mouse && sl.loaded && V) {
    const [px, py] = srcOf(toPixel(...mouse)), inside = px >= 0 && py >= 0 && px < sl.w && py < sl.h;
    $('sInfo').textContent = `pixel ${px.toFixed(1).padStart(8)}${py.toFixed(1).padStart(8)}${inside ? '' : '\n(outside image)'}`;
  }
  if (!mouse || !frame) return;
  const cw = view.clientWidth, ch = view.clientHeight;
  const p = add(add(st.c, U, (mouse[0] - cw / 2) * st.zoom), Vv, (ch / 2 - mouse[1]) * st.zoom);
  const vx = aff(V.Ai, p), ijk = vx.map(Math.round);
  let val = '—';
  if (ijk.every((x, i) => x >= 0 && x < V.dims[i])) {
    const fd = frame.dims, q = vx.map((x, i) => clamp(Math.floor((x + 0.5) * fd[i] / V.dims[i]), 0, fd[i] - 1));
    const raw = frame.data[q[0] + fd[0] * (q[1] + fd[1] * q[2])];
    val = (frame.lo + raw / 255 * (frame.hi - frame.lo)).toPrecision(4) + (frame.full ? '' : ' (preview)');
  }
  $('info').textContent = `mm    ${p.map(x => x.toFixed(2).padStart(7)).join('')}\nvoxel ${ijk.map(x => String(x).padStart(7)).join('')}\nvalue ${val}`;
}

function sync() {
  if (!V) return;
  const m = V.meta, s = $('slice');
  s.max = sr.n;
  s.value = Math.round((depth() - sr.lo) / sr.step);
  setNum('sliceN', s.value);
  $('time').max = m.nt - 1; $('time').value = st.t;
  $('timebar').style.display = $('timeH').style.display = m.nt > 1 ? '' : 'none';
  setNum('ageV', m.times[st.t]); $('tlabel').textContent = m.tunit || '';
  for (const k of ['tilt', 'yaw', 'spin']) { $(k).value = st[k]; setNum(k + 'V', `${+st[k].toFixed(2)}°`); }
  document.querySelectorAll('[data-view]').forEach(b => b.classList.toggle('on', b.dataset.view === st.view));
  syncWin();
}

// contrast window slider: domain = intensity range of the loaded frames
function syncWin() {
  const f = V.meta.frames.filter(Boolean);
  if (!f.length) return;
  const lo = Math.min(...f.map(x => x[0])), hi = Math.max(...f.map(x => x[1])), step = (hi - lo) / 1000 || 1e-3;
  for (const [id, v] of [['wlo', st.win[0]], ['whi', st.win[1]]]) Object.assign($(id), { min: lo, max: hi, step, value: v });
  const pct = v => clamp((v - lo) / (hi - lo || 1), 0, 1) * 100;
  Object.assign($('wfill').style, { left: `calc(7px + (100% - 14px) * ${pct(st.win[0]) / 100})`, width: `calc((100% - 14px) * ${(pct(st.win[1]) - pct(st.win[0])) / 100})` });
  const fmt = x => +x.toPrecision(3);
  $('wlo').style.zIndex = pct(st.win[0]) > 50 ? 2 : '';
  if (document.activeElement !== $('wloV')) $('wloV').value = fmt(st.win[0]);
  if (document.activeElement !== $('whiV')) $('whiV').value = fmt(st.win[1]);
}

function widget() {
  const cv = $('orient'), d = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * d)) { cv.width = Math.round(w * d); cv.height = Math.round(h * d); }
  const g = cv.getContext('2d');
  g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
  const az = rad(W.az), el = rad(W.el);
  const f = [-Math.cos(el) * Math.sin(az), Math.cos(el) * Math.cos(az), -Math.sin(el)];
  const r = norm(cross(f, [0, 0, 1])), up = cross(r, f);
  const R = surf ? surfR : Math.max(...V.corners.map(c => Math.hypot(...sub(c, V.vc)))), k = Math.min(w, h) * 0.46 / R;
  const P = p => { const q = sub(p, V.vc); return [w / 2 + dot(q, r) * k, h / 2 - dot(q, up) * k]; };
  const line = (a, b) => { const A = P(a), B = P(b); g.beginPath(); g.moveTo(...A); g.lineTo(...B); g.stroke(); };
  const edges = [];
  for (let a = 0; a < 8; a++) for (let b = 0; b < 3; b++) if (!(a >> b & 1)) edges.push([a, a | 1 << b]);
  g.strokeStyle = '#4a5260'; g.lineWidth = 1;
  if (!surf) edges.forEach(([a, b]) => line(V.corners[a], V.corners[b]));
  const pts = [];
  for (const [a, b] of edges) {
    const A = V.corners[a], B = V.corners[b], da = dot(sub(A, st.c), N), db = dot(sub(B, st.c), N);
    if ((da < 0) !== (db < 0)) pts.push(add(A, sub(B, A), da / (da - db)));
  }
  if (pts.length > 2) {
    const cc = scale(pts.reduce((s, p) => add(s, p), [0, 0, 0]), 1 / pts.length);
    pts.sort((p, q) => Math.atan2(dot(sub(p, cc), Vv), dot(sub(p, cc), U)) - Math.atan2(dot(sub(q, cc), Vv), dot(sub(q, cc), U)));
    g.beginPath(); pts.map(P).forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.closePath();
    if (!surf) { g.fillStyle = '#4cc2ff33'; g.fill(); }
    g.strokeStyle = '#4cc2ff'; g.stroke();
  }
  if (surf) sv.setTime(st.t);
  sv.draw(r, up, f, V.vc, k, Math.max(...V.corners.map(c => Math.hypot(...sub(c, V.vc)))), surf ? pts : null);
  if (surf) {
    g.strokeStyle = '#7fdcff'; g.lineWidth = 1.6; g.beginPath();
    for (const [a, b] of sv.contour(st.c, N)) { g.moveTo(...P(a)); g.lineTo(...P(b)); }
    g.stroke(); g.lineWidth = 1;
  }
  const cw = view.clientWidth, ch = view.clientHeight, hw = cw / 2 * st.zoom, hh = ch / 2 * st.zoom;
  const q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => add(add(st.c, U, a * hw), Vv, b * hh));
  g.setLineDash([3, 3]); g.strokeStyle = '#ffd75e99';
  g.beginPath(); q.map(P).forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.closePath(); g.stroke();
  g.setLineDash([]); g.strokeStyle = '#ffd75e'; g.lineWidth = 2; line(q[2], q[3]);
  const o = [22, h - 22];
  [['R', [1, 0, 0], '#ff6b6b'], ['A', [0, 1, 0], '#6bdc8b'], ['S', [0, 0, 1], '#6ba8ff']].forEach(([L, a, c]) => {
    const e = [o[0] + dot(a, r) * 14, o[1] - dot(a, up) * 14];
    g.strokeStyle = g.fillStyle = c; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(...o); g.lineTo(...e); g.stroke();
    g.font = '10px system-ui'; g.fillText(L, e[0] + (e[0] - o[0]) * 0.3 - 3, e[1] + (e[1] - o[1]) * 0.3 + 3);
  });
}

async function load(src) {
  try {
    stop(); bmStop(); gsStop(); $('gsInfo').textContent = $('bmInfo').textContent = '';
    ds?.close();
    ds = null; V = null; frame = null; gl.shown = {}; surf = false; sv.set(null);
    $('status').textContent = 'loading…';
    const onFrame = t => {
      if (!ds) return;
      if (st.winAuto && V && (t === -1 || (typeof src !== 'string' && [1, ds.meta.nt].includes(ds.loaded())))) { autoWin(); sync(); }
      if (t === -1 || t === st.t || !frame) draw(); else if (V) hud();
    };
    if (typeof src !== 'string') $('dataset').value = '';
    ds = typeof src === 'string' ? await openPrepared(src, onFrame) : await openNifti(src, onFrame);
    setVolume(ds.meta);
    if (typeof src !== 'string') hit('open-atlas');
    const sf = ds.meta.surface;
    if (sf && typeof src === 'string') loadSurface(`${src}/${sf.file}`, sf).then(m => {
      sv.set(m); surf = true; surfR = 0;
      const p = m.frame(m.nt - 1).pos;
      for (let i = 0; i < p.length; i += 3) surfR = Math.max(surfR, Math.hypot(p[i] - V.vc[0], p[i + 1] - V.vc[1], p[i + 2] - V.vc[2]));
      draw();
    }).catch(console.error);
    st.t = 0;
    autoWin();
    reset();
    setTime(0);
    if (anno.pending) restore(anno.pending);
    else if (sl.loaded) fitSlice();
    resetHistory();
    $('status').textContent = '';
  } catch (e) {
    console.error(e);
    $('status').textContent = `error: ${e.message}`;
  }
}

function play() {
  if (playing) return stop();
  $('play').textContent = '❚❚';
  playing = setInterval(() => setTime((st.t + 1) % V.meta.nt), 1000 / 8);
}
function stop() { clearInterval(playing); playing = null; $('play').textContent = '▶'; }

// UI wiring
document.querySelectorAll('[data-view]').forEach(b => (b.onclick = () => V && setView(b.dataset.view)));
$('reset').onclick = () => V && resetTools();
$('rot0').onclick = () => { if (!V) return; st.tilt = st.yaw = st.spin = 0; orient(); sync(); draw(); };
for (const k of ['tilt', 'yaw', 'spin']) $(k).oninput = e => { if (!V) return; st[k] = +e.target.value; orient(); sync(); draw(); };
$('slice').oninput = e => { if (!V) return; setDepth(sr.lo + +e.target.value * sr.step); setNum('sliceN', e.target.value); draw(); };
// numbers typed next to the sliders: Enter or leaving the box applies, Esc cancels
const numBox = (id, apply, refresh) => {
  const b = $(id);
  b.onfocus = () => b.select();
  b.onchange = () => { const x = parseFloat(b.value.replace(',', '.')); b.blur(); if (isFinite(x)) apply(x); refresh(); };
  b.onkeydown = e => { if (e.key === 'Enter') b.blur(); if (e.key === 'Escape') { b.value = ''; b.blur(); refresh(); } };
};
for (const k of ['tilt', 'yaw', 'spin']) numBox(k + 'V', x => { if (!V) return; st[k] = k === 'spin' ? wrap(x) : clamp(x, -90, 90); orient(); draw(); }, sync);
numBox('sliceN', x => { if (!V) return; setDepth(sr.lo + clamp(Math.round(x), 0, sr.n) * sr.step); draw(); }, sync);
numBox('ageV', x => { if (!V) return; const T = V.meta.times; setTime(T.reduce((b, a, i) => (Math.abs(a - x) < Math.abs(T[b] - x) ? i : b), 0)); }, sync);
for (const id of ['sOp', 'sTol']) numBox(id + 'V', x => { $(id).value = x; draw(); }, syncSlice);
numBox('kpAlphaV', x => { sl.alpha = clamp(+x.toFixed(2), 0.5, 3); updateWarp(); }, syncModel);
numBox('kpReachV', x => { sl.reach = x > 0 && x <= 100 ? Math.max(5, +x.toFixed(1)) : 0; updateWarp(); }, syncModel);
$('time').oninput = e => setTime(+e.target.value);
$('play').onclick = () => V && play();
$('auto').onclick = () => { if (!V) return; autoWin(); sync(); draw(); };
for (const [id, k] of [['wloV', 0], ['whiV', 1]]) {
  $(id).onchange = e => {
    const v = parseFloat(e.target.value.replace(',', '.'));
    if (V && isFinite(v)) {
      const w = st.win.slice(); w[k] = v;
      if (w[1] <= w[0]) w[1 - k] = k ? v - 1e-6 : v + 1e-6;
      st.win = w; st.winAuto = false; draw();
    }
    e.target.blur(); syncWin();
  };
  $(id).onkeydown = e => { if (e.key === 'Enter') e.target.blur(); if (e.key === 'Escape') { e.target.value = ''; e.target.blur(); syncWin(); } };
}
for (const id of ['wlo', 'whi']) $(id).oninput = () => {
  if (!V) return;
  let a = +$('wlo').value, b = +$('whi').value, eps = +$('wlo').step;
  if (b - a < eps) id === 'wlo' ? (a = b - eps) : (b = a + eps);
  st.win = [a, b]; st.winAuto = false; syncWin(); draw();
};
$('smooth').onchange = e => { gl.setLinear(e.target.checked); draw(); };
$('openBtn').onclick = () => $('file').click();
$('openImg').onclick = () => $('imgFile').click();
$('imgFile').onchange = e => { const f = e.target.files[0]; if (f) { $('slices').value = ''; loadSlice(f, f.name); } };
$('slices').onchange = async e => { const n = e.target.value; if (n) loadSlice(await (await fetch(`histo/${encodeURIComponent(n)}`)).blob(), n); };
for (const id of ['sShow', 'sKey']) $(id).onchange = () => draw();
for (const id of ['sOp', 'sTol']) $(id).oninput = () => { syncSlice(); draw(); };
$('sPx').onchange = e => { if (+e.target.value > 0) { sl.s = e.target.value / 1000; syncSlice(); draw(); } };
$('sRot').onchange = e => { sl.rot = wrap(+e.target.value || 0); syncSlice(); draw(); };
$('sFit').onclick = fitSlice;
$('kpReset').onclick = () => { sl.pins.forEach(p => { p.t = p.s.slice(); p.r = 0; p.m = undefined; }); updateWarp(); checkpoint(); };
$('kpClear').onclick = () => { sl.pins = []; hoverPin = -1; updateWarp(); };
$('annoExport').onclick = exportAnno;
document.querySelectorAll('[data-bm]').forEach(b => (b.onclick = e => { e.preventDefault(); bmRun(b.dataset.bm); }));
$('gsFind').onclick = () => gsRun('find');
$('gsRefine').onclick = () => gsRun('refine');
$('bmClear').onclick = () => { bmStop(); for (const p of sl.pins) p.s = psiAt(sl.auto, 'b', ...p.s); sl.auto = null; $('bmInfo').textContent = ''; updateWarp(); checkpoint(); };
$('kpModel').onchange = e => { sl.model = e.target.value; syncModel(); updateWarp(); };
$('kpAlpha').oninput = e => { sl.alpha = +e.target.value; syncModel(); updateWarp(); };
$('kpReach').oninput = e => { sl.reach = +e.target.value % 105; syncModel(); updateWarp(); };
syncModel();
$('cfTheirs').onclick = () => resolveConflict(false);
$('cfMine').onclick = () => resolveConflict(true);
$('annoImport').onclick = () => $('annoFile').click();
$('annoFile').onchange = e => { const f = e.target.files[0]; if (f) importAnno(f); e.target.value = ''; };
for (const id of ['kpShow', 'kpGrid']) $(id).onchange = () => draw();
$('sFlipH').onclick = () => { sl.fx *= -1; draw(); };
$('sFlipV').onclick = () => { sl.fy *= -1; draw(); };
$('sR90').onclick = () => { sl.rot = wrap(sl.rot + 90); syncSlice(); draw(); };
const bumpOp = d => { $('sOp').value = clamp(+$('sOp').value + d, 0, 100); syncSlice(); draw(); };
$('file').onchange = e => e.target.files[0] && load(e.target.files[0]);
$('dataset').onchange = e => e.target.value && load(`data/${e.target.value}`);

let drag = null, tool = 'pan', gest = null, gZoom = 0;
const TOOLS = { p: 'pan', c: 'wl', o: 'rot', z: 'zoom' }, STOOLS = { p: 'smove', o: 'srot', z: 'sscale', k: 'pins', x: 'premove' };
let mode = 'atlas', stool = 'smove';
function setMode(m) {
  mode = m; document.body.dataset.mode = m;
  document.querySelectorAll('[data-mode]').forEach(b => b.classList.toggle('on', b.dataset.mode === m));
  $('lockP').inert = $('lockL').inert = m !== 'slice';
  $('lockR').inert = $('sliceWrap').inert = m !== 'atlas';
  if (m === 'slice') stop();
}
function setSTool(t) {
  stool = t; view.dataset.stool = t;
  document.querySelectorAll('[data-stool]').forEach(b => b.classList.toggle('on', b.dataset.stool === t));
}
const nudge = (dx, dy) => { sl.x += dx * st.zoom; sl.y -= dy * st.zoom; syncSlice(); draw(); };
const turn = d => { sl.rot = wrap(sl.rot + d); syncSlice(); draw(); };
function setTool(t) {
  tool = t; view.dataset.tool = t;
  document.querySelectorAll('[data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === t));
}
function local(e) { const b = view.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top, b.width, b.height]; }
function zoomAt(z, x, y) {
  const cw = view.clientWidth, ch = view.clientHeight;
  const off = add(scale(U, (x - cw / 2) * st.zoom), Vv, (ch / 2 - y) * st.zoom);
  z = clamp(z, 1e-4, 10);
  st.c = add(add(st.c, off), off, -z / st.zoom);
  st.zoom = z;
  draw();
}
const pan = (dx, dy) => { st.c = add(add(st.c, U, -dx * st.zoom), Vv, dy * st.zoom); draw(); };
function bumpWin(dx, dy) {
  const R = frame ? frame.hi - frame.lo : 1, w0 = st.win[1] - st.win[0], l0 = (st.win[0] + st.win[1]) / 2;
  const w = Math.max(R * 1e-3, w0 + dx * R * 0.003), l = l0 - dy * R * 0.003;
  st.win = [l - w / 2, l + w / 2]; st.winAuto = false;
}

view.addEventListener('contextmenu', e => e.preventDefault());
view.addEventListener('pointerdown', e => {
  if (!V) return;
  view.setPointerCapture(e.pointerId);
  const [x0, y0] = local(e);
  if (mode === 'slice' && sl.loaded && e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
    const h = $('kpShow').checked ? hitPin(x0, y0) : -1, hk = h < 0 && $('kpShow').checked && stool !== 'premove' && !e.altKey ? hitKnob(x0, y0) : null;
    if (hk) { drag = { x: e.clientX, y: e.clientY, mode: 'knob', ...hk }; view.classList.add('dragging'); e.preventDefault(); draw(); return; }
    if (h >= 0 && (e.altKey || stool === 'premove')) { removePin(h); e.preventDefault(); return; }
    if (h >= 0 || stool === 'pins') {
      drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, mode: h >= 0 ? 'pin' : 'addpin', pin: h >= 0 ? h : undefined };
      view.classList.add('dragging');
      e.preventDefault();
      return;
    }
  }
  const dm = mode === 'slice'
    ? (!sl.loaded ? 'pan' : e.shiftKey || e.altKey ? 'srot' : e.metaKey ? 'sscale' : e.button === 2 || e.ctrlKey ? 'wl' : stool)
    : e.button === 2 || e.ctrlKey ? 'wl' : e.metaKey ? 'zoom' : e.button === 1 || e.shiftKey ? 'rot' : e.altKey ? 'spin' : tool;
  const [x, y] = local(e);
  drag = { x: e.clientX, y: e.clientY, px: x, py: y, lx: x, ly: y, mode: dm, z: st.zoom, tilt: st.tilt, yaw: st.yaw, spin: st.spin };
  view.classList.add('dragging');
  e.preventDefault();
});
view.addEventListener('pointermove', e => {
  const [x, y] = local(e);
  mouse = [x, y];
  if (!V) return;
  if (!drag) {
    if (mode === 'slice' && sl.loaded && $('kpShow').checked) {
      let h = hitPin(x, y);
      if (h < 0) h = hitKnob(x, y)?.pin ?? -1;
      if (h !== hoverPin) { hoverPin = h; view.classList.toggle('onpin', h >= 0); draw(); }
    }
    if (frame) info();
    return;
  }
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.mode === 'addpin' && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > 4) {
    drag.mode = 'smove'; sl.x += (e.clientX - drag.x0) * st.zoom; sl.y -= (e.clientY - drag.y0) * st.zoom; syncSlice(); draw(); return;
  }
  if (drag.mode === 'addpin') return;
  if (drag.mode === 'pin') { sl.pins[drag.pin].t = toPixel(x, y); updateWarp(); info(); return; }
  if (drag.mode === 'knob') { moveKnob(drag, x, y); return; }
  if (drag.mode === 'pan') pan(dx, dy);
  else if (drag.mode === 'zoom') zoomAt(st.zoom * Math.exp(dy * 0.01), drag.px, drag.py);
  else if (drag.mode === 'rot') { st.yaw = clamp(st.yaw + dx * 0.3, -90, 90); st.tilt = clamp(st.tilt + dy * 0.3, -90, 90); orient(); }
  else if (drag.mode === 'spin') { st.spin = wrap(st.spin + dx * 0.4); orient(); }
  else if (drag.mode === 'smove') { sl.x += dx * st.zoom; sl.y -= dy * st.zoom; }
  else if (drag.mode === 'srot') {
    // grab-rotate about the slice centre: the slice turns with the cursor
    const [ox, oy] = planeToScreen(place([sl.w / 2, sl.h / 2]));
    if (Math.hypot(x - ox, y - oy) > 12 && Math.hypot(drag.lx - ox, drag.ly - oy) > 12)
      sl.rot = wrap(sl.rot + (Math.atan2(oy - y, x - ox) - Math.atan2(oy - drag.ly, drag.lx - ox)) * 180 / Math.PI);
  }
  else if (drag.mode === 'sscale') { sl.s *= Math.exp(-dy * 0.004); }
  else bumpWin(dx, dy);
  drag.lx = x; drag.ly = y;
  if (drag.mode[0] === 's' && drag.mode !== 'spin') syncSlice();
  sync(); draw();
});
const endDrag = e => {
  if (drag?.mode === 'addpin' && e?.type === 'pointerup') {
    const [x, y] = local(e), t = toPixel(x, y);
    sl.pins.push({ s: srcOf(t), t });
    hit('add-keypoint');
    hoverPin = sl.pins.length - 1;
    updateWarp();
  }
  if (drag?.mode === 'knob') { drag = null; draw(); }
  drag = null; view.classList.remove('dragging');
  checkpoint();
};
view.addEventListener('pointerup', endDrag);
view.addEventListener('pointercancel', endDrag);
view.addEventListener('pointerleave', () => { if (!drag) mouse = null; });
view.addEventListener('dblclick', e => {
  if (!V || mode === 'slice') return;
  const [x, y, cw, ch] = local(e);
  pan(cw / 2 - x, ch / 2 - y);
});

// trackpad: pinch (ctrl+wheel) zooms, ⌥+scroll translates, two-finger scroll moves slices (vertical) or time (horizontal)
view.addEventListener('wheel', e => {
  e.preventDefault();
  if (!V) return;
  const k = e.deltaMode ? 40 : 1, dx = e.deltaX * k, dy = e.deltaY * k, [x, y] = local(e);
  if (e.ctrlKey || e.metaKey) return zoomAt(st.zoom * Math.exp(dy * 0.01), x, y);
  if (e.altKey) return pan(-dx, -dy);
  if (mode === 'slice') {
    if (!sl.loaded) return;
    return e.shiftKey ? turn((dx + dy) * 0.15) : nudge(-dx, -dy);
  }
  const now = performance.now();
  if (!gest || now - gest.t > 200) gest = { axis: null, acc: 0 };
  gest.t = now;
  if (!gest.axis) {
    if (Math.abs(dx) + Math.abs(dy) < 2) return;
    gest.axis = Math.abs(dx) > Math.abs(dy) * 1.5 ? 'x' : 'y';
  }
  const d = gest.axis === 'x' ? dx : dy, th = gest.axis === 'x' ? 60 : 40;
  const mv = n => (gest.axis === 'x' ? setTime(st.t + n) : moveSlice(-n));
  const wd = gest.axis === 'x' ? e.wheelDeltaX : e.wheelDeltaY;
  if (wd && wd % 120 === 0) return mv(-Math.sign(wd));
  gest.acc += d;
  const n = Math.trunc(gest.acc / th);
  if (n) { gest.acc -= n * th; mv(n); }
}, { passive: false });

// Safari pinch
view.addEventListener('gesturestart', e => { e.preventDefault(); gZoom = st.zoom; });
view.addEventListener('gesturechange', e => {
  e.preventDefault();
  if (!V) return;
  const [x, y] = local(e);
  zoomAt(gZoom / e.scale, x, y);
});
view.addEventListener('gestureend', e => e.preventDefault());

document.querySelectorAll('[data-tool]').forEach(b => (b.onclick = () => setTool(b.dataset.tool)));
$('zin').onclick = () => V && zoomAt(st.zoom / 1.25, view.clientWidth / 2, view.clientHeight / 2);
$('zout').onclick = () => V && zoomAt(st.zoom * 1.25, view.clientWidth / 2, view.clientHeight / 2);
$('zfit').onclick = () => { if (V) { fit(false); sync(); draw(); } };
setTool('pan');
document.querySelectorAll('[data-stool]').forEach(b => (b.onclick = () => setSTool(b.dataset.stool)));
document.querySelectorAll('[data-mode]').forEach(b => (b.onclick = () => setMode(b.dataset.mode)));
setSTool('smove');
setMode('atlas');

const oc = $('orient');
oc.addEventListener('pointerdown', e => { if (!V) return; oc.setPointerCapture(e.pointerId); oc.d = [e.clientX, e.clientY, W.az, W.el]; });
oc.addEventListener('pointermove', e => {
  if (!oc.d) return;
  W.az = oc.d[2] - (e.clientX - oc.d[0]) * 0.5;
  W.el = clamp(oc.d[3] + (e.clientY - oc.d[1]) * 0.5, -89, 89);
  draw();
});
oc.addEventListener('pointerup', () => { oc.d = null; });

const helpOpen = () => !$('help').hidden || !$('ack').hidden;
function toggleHelp(on = !helpOpen(), id = 'help') { $('help').hidden = $('ack').hidden = true; $(id).hidden = !on; }
$('helpBtn').onclick = () => toggleHelp(true);
$('ackBtn').onclick = $('lab').onclick = () => toggleHelp(true, 'ack');
for (const id of ['help', 'ack']) { $(`${id}Close`).onclick = () => toggleHelp(false); $(id).onclick = e => { if (e.target === $(id)) toggleHelp(false); }; }
$('undo').onclick = undo;
$('redo').onclick = redo;

addEventListener('keydown', e => {
  const typing = e.target.matches?.('input[type=number], input[type=text], select');
  if (helpOpen() && (e.key === 'Escape' || e.key === '?')) { toggleHelp(false); e.preventDefault(); return; }
  if (!typing && e.key === '?') { toggleHelp(true); e.preventDefault(); return; }
  if (!typing && (e.metaKey || e.ctrlKey) && !e.altKey) {
    const k = e.key.toLowerCase();
    if (k === 'z' || k === 'y') { e.preventDefault(); if (k === 'y' || e.shiftKey) redo(); else undo(); return; }
  }
  if (helpOpen()) return;
  if (!V || e.metaKey || e.ctrlKey || e.target.matches?.('input[type=number], input[type=text], select')) return;
  const k = e.key, big = e.shiftKey ? 10 : 1;
  if (k === 'Tab') setMode(mode === 'atlas' ? 'slice' : 'atlas');
  else if (k === '+' || k === '=') $('zin').click();
  else if (k === '-') $('zout').click();
  else if (k === 'f') $('zfit').click();
  else if (k === 'h') { $('sShow').checked = !$('sShow').checked; draw(); }
  else if (k === '[') bumpOp(-10);
  else if (k === ']') bumpOp(10);
  else if (k === 'i') { $('smooth').checked = !$('smooth').checked; $('smooth').onchange({ target: $('smooth') }); }
  else if (mode === 'slice') {
    if (k === 'ArrowUp') nudge(0, -big);
    else if (k === 'ArrowDown') nudge(0, big);
    else if (k === 'ArrowLeft') nudge(-big, 0);
    else if (k === 'ArrowRight') nudge(big, 0);
    else if (k === ',') turn(-0.5 * big);
    else if (k === '.') turn(0.5 * big);
    else if (STOOLS[k]) setSTool(STOOLS[k]);
    else if ((k === 'Backspace' || k === 'Delete') && hoverPin >= 0) removePin(hoverPin);
    else return;
  }
  else if (k === 'ArrowUp' || k === 'PageUp') moveSlice(big);
  else if (k === 'ArrowDown' || k === 'PageDown') moveSlice(-big);
  else if (k === 'ArrowRight') setTime(st.t + big);
  else if (k === 'ArrowLeft') setTime(st.t - big);
  else if (k >= '1' && k <= '3') setView(VIEWS[+k - 1]);
  else if (k === 'r') resetTools();
  else if (TOOLS[k]) setTool(TOOLS[k]);
  else if (k === ' ') play();
  else return;
  e.preventDefault();
});

new ResizeObserver(() => { if (V && needFit) fit(false); draw(); }).observe(view);
addEventListener('dragover', e => { e.preventDefault(); view.classList.add('over'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) view.classList.remove('over'); });
addEventListener('drop', e => {
  e.preventDefault(); view.classList.remove('over');
  const f = e.dataTransfer.files[0];
  if (f && /\.json$/i.test(f.name)) importAnno(f);
  else if (f && isImage(f)) { $('slices').value = ''; loadSlice(f, f.name); }
  else if (f) load(f);
});

(async () => {
  const imgs = await listImages('histo/');
  $('slices').innerHTML = '<option value="">— histo/ —</option>' + imgs.map(n => `<option>${n}</option>`).join('');
  syncSlice();
})();

(async () => {
  let list = [];
  try { list = await (await fetch('data/index.json')).json(); } catch {}
  const sel = $('dataset');
  sel.innerHTML = '<option value="">— prepared datasets —</option>' + list.map(d => `<option value="${d.path}">${d.name}</option>`).join('');
  sel.style.display = list.length ? '' : 'none';
  const want = new URLSearchParams(location.search).get('data') || list[0]?.path;
  if (want) { sel.value = want; load(`data/${want}`); }
  else { $('status').textContent = 'open or drop a NIfTI file'; draw(); }
})();
