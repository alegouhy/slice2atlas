const VS = `#version 300 es
uniform mat4 M;
uniform mat3 R;
in vec3 p;
in vec3 nrm;
out vec3 vn;
void main() { vn = R * nrm; gl_Position = M * vec4(p, 1.); }`;

const FS = `#version 300 es
precision highp float;
uniform vec4 col;
in vec3 vn;
out vec4 o;
void main() {
  if (col.a > 0.) { o = col; return; }
  float d = abs(normalize(vn).z);
  o = vec4(vec3(.56, .54, .52) * (.55 + .45 * d), 1.);
}`;

import { bytes } from './data.js';

// layout: faces u32[nf*3], positions i16[nt*nv*3] (lo + (q+32767)*scale), normals i8[nt*nv*3]
export async function loadSurface(url, m) {
  const b = (await bytes(url)).buffer, n = m.nv * 3, fo = m.nf * 12;
  const idx = new Uint32Array(b, 0, m.nf * 3), qp = new Int16Array(b, fo, m.nt * n), qn = new Int8Array(b, fo + m.nt * n * 2, m.nt * n);
  const frame = t => {
    const pos = new Float32Array(n), nrm = new Float32Array(n), o = t * n;
    for (let i = 0; i < n; i++) { const k = i % 3; pos[i] = m.lo[k] + (qp[o + i] + 32767) * m.scale[k]; nrm[i] = qn[o + i] / 127; }
    return { pos, nrm };
  };
  return { idx, nt: m.nt, frame };
}

export class SurfaceView {
  constructor(cv) {
    this.cv = cv;
    const gl = this.gl = cv.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: false });
    const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); return x; };
    const p = this.p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
    gl.bindAttribLocation(p, 0, 'p');
    gl.bindAttribLocation(p, 1, 'nrm');
    gl.linkProgram(p);
    this.uM = gl.getUniformLocation(p, 'M');
    this.uC = gl.getUniformLocation(p, 'col');
    this.uR = gl.getUniformLocation(p, 'R');
    this.vao = gl.createVertexArray();
    this.pvao = gl.createVertexArray();
    this.pbuf = gl.createBuffer();
    gl.bindVertexArray(this.pvao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pbuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    this.n = 0;
  }

  set(surf) {
    const gl = this.gl;
    this.surf = surf; this.t = -1; this.n = 0; this.mesh = null;
    if (!surf) return;
    gl.bindVertexArray(this.vao);
    this.pb = gl.createBuffer(); this.nb = gl.createBuffer();
    for (const [i, b] of [[0, this.pb], [1, this.nb]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, surf.idx, gl.STATIC_DRAW);
  }

  setTime(t) {
    const s = this.surf;
    if (!s) return;
    t = Math.min(t, s.nt - 1);
    if (t === this.t) return;
    const gl = this.gl, f = s.frame(t);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pb); gl.bufferData(gl.ARRAY_BUFFER, f.pos, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.nb); gl.bufferData(gl.ARRAY_BUFFER, f.nrm, gl.DYNAMIC_DRAW);
    this.t = t; this.n = s.idx.length; this.mesh = { pos: f.pos, idx: s.idx };
  }

  // segments where the plane (point c, normal n) cuts the mesh
  contour(c, n) {
    const m = this.mesh, P = m?.pos, I = m?.idx, out = [];
    if (!I?.length) return out;
    const nv = P.length / 3, d = new Float32Array(nv);
    for (let i = 0; i < nv; i++) d[i] = (P[3 * i] - c[0]) * n[0] + (P[3 * i + 1] - c[1]) * n[1] + (P[3 * i + 2] - c[2]) * n[2];
    const lerp = (a, b) => { const t = d[a] / (d[a] - d[b]); return [0, 1, 2].map(k => P[3 * a + k] + t * (P[3 * b + k] - P[3 * a + k])); };
    for (let f = 0; f < I.length; f += 3) {
      const v = [I[f], I[f + 1], I[f + 2]], pts = [];
      for (let e = 0; e < 3; e++) { const a = v[e], b = v[(e + 1) % 3]; if ((d[a] < 0) !== (d[b] < 0)) pts.push(lerp(a, b)); }
      if (pts.length === 2) out.push(pts);
    }
    return out;
  }

  // r, up, f: camera right/up/forward; world p -> ndc via centre c and scale k (px/mm)
  draw(r, up, f, c, k, R, poly) { // R: depth range (mm)
    const gl = this.gl, cv = this.cv, d = devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d)) { cv.width = Math.round(w * d); cv.height = Math.round(h * d); }
    gl.viewport(0, 0, cv.width, cv.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.n) return;
    const sx = 2 * k / w, sy = 2 * k / h, sz = 1 / (R * 1.05), row = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
    const rows = [row(r, sx), row(up, sy), row(f, sz)];
    const t = rows.map(a => -(a[0] * c[0] + a[1] * c[1] + a[2] * c[2]));
    const M = new Float32Array([
      rows[0][0], rows[1][0], rows[2][0], 0,
      rows[0][1], rows[1][1], rows[2][1], 0,
      rows[0][2], rows[1][2], rows[2][2], 0,
      t[0], t[1], t[2], 1]);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(this.p);
    gl.uniformMatrix4fv(this.uM, false, M);
    gl.uniform4f(this.uC, 0, 0, 0, 0);
    gl.uniformMatrix3fv(this.uR, false, new Float32Array([r[0], up[0], f[0], r[1], up[1], f[1], r[2], up[2], f[2]]));
    gl.bindVertexArray(this.vao);
    gl.drawElements(gl.TRIANGLES, this.n, gl.UNSIGNED_INT, 0);
    if (poly?.length > 2) {
      gl.bindVertexArray(this.pvao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.pbuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(poly.flat()), gl.STREAM_DRAW);
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      gl.uniform4f(this.uC, .3, .76, 1, .5);
      gl.drawArrays(gl.TRIANGLE_FAN, 0, poly.length);
      gl.disable(gl.DEPTH_TEST);
      gl.uniform4f(this.uC, .3, .76, 1, .18);
      gl.drawArrays(gl.TRIANGLE_FAN, 0, poly.length);
      gl.disable(gl.BLEND); gl.depthMask(true);
    }
  }
}
