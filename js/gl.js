const VS = `#version 300 es
uniform vec3 e0, ex, ey;
out vec3 tc;
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.);
  tc = e0 + p.x * ex + p.y * ey;
  gl_Position = vec4(p, 0., 1.);
}`;

const FS = `#version 300 es
precision highp float;
precision mediump sampler3D;
uniform sampler3D vol;
uniform vec2 ab;
uniform vec3 bg;
in vec3 tc;
out vec4 o;
void main() {
  if (any(lessThan(tc, vec3(0.))) || any(greaterThan(tc, vec3(1.)))) { o = vec4(bg, 1.); return; }
  o = vec4(vec3(clamp(texture(vol, tc).r * ab.x + ab.y, 0., 1.)), 1.);
}`;

const SVS = `#version 300 es
layout(location = 0) in vec2 a_uv;
layout(location = 1) in vec2 a_w;
uniform mat3 M;
out vec2 uv;
void main() {
  uv = a_uv;
  gl_Position = vec4((M * vec3(a_w, 1.)).xy, 0., 1.);
}`;

const SFS = `#version 300 es
precision highp float;
uniform sampler2D img;
uniform vec3 bg;
uniform vec3 kto;
in vec2 uv;
out vec4 o;
void main() {
  vec4 c = texture(img, uv);
  float a = c.a * kto.z;
  if (kto.x > 0.) a *= smoothstep(kto.y, kto.y * 1.6 + .02, distance(c.rgb, bg));
  o = vec4(c.rgb, a);
}`;

export class Renderer {
  constructor(cv) {
    this.cv = cv;
    const gl = this.gl = cv.getContext('webgl2', { antialias: false, depth: false, stencil: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw Error('WebGL2 not available');
    const sh = (type, src) => {
      const x = gl.createShader(type);
      gl.shaderSource(x, src); gl.compileShader(x);
      if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(x));
      return x;
    };
    const prog = (vs, fs, names) => {
      const p = gl.createProgram();
      gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
      gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
      return { p, ...Object.fromEntries(names.map(k => [k, gl.getUniformLocation(p, k)])) };
    };
    this.vp = prog(VS, FS, ['e0', 'ex', 'ey', 'ab', 'bg', 'vol']);
    this.sp = prog(SVS, SFS, ['M', 'img', 'bg', 'kto']);
    this.vao0 = gl.createVertexArray();
    gl.bindVertexArray(this.vao0);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.maxSize = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
    this.max2D = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.img = null;
    this.tex = {};
    this.shown = {};
    this.linear = true;
  }

  upload(key, dims, data) {
    const gl = this.gl;
    let t = this.tex[key];
    if (!t || t.dims.join() !== dims.join()) {
      if (dims.some(d => d > this.maxSize)) throw Error(`volume ${dims.join('×')} exceeds GPU 3D texture limit ${this.maxSize}`);
      if (t) gl.deleteTexture(t.tex);
      t = this.tex[key] = { tex: gl.createTexture(), dims: dims.slice() };
      gl.bindTexture(gl.TEXTURE_3D, t.tex);
      gl.texStorage3D(gl.TEXTURE_3D, 1, gl.R8, ...dims);
      for (const w of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, w, gl.CLAMP_TO_EDGE);
      this.filter(t);
    }
    gl.bindTexture(gl.TEXTURE_3D, t.tex);
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, ...dims, gl.RED, gl.UNSIGNED_BYTE, data);
  }

  filter(t) {
    const gl = this.gl, f = this.linear ? gl.LINEAR : gl.NEAREST;
    gl.bindTexture(gl.TEXTURE_3D, t.tex);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, f);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, f);
  }

  setLinear(on) {
    this.linear = on;
    Object.values(this.tex).forEach(t => this.filter(t));
  }

  resize() {
    const cv = this.cv, d = devicePixelRatio || 1;
    const w = Math.max(1, Math.round(cv.clientWidth * d)), h = Math.max(1, Math.round(cv.clientHeight * d));
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    this.gl.viewport(0, 0, w, h);
  }

  uploadImage(bmp) {
    const gl = this.gl;
    if (!this.img) this.img = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.img);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }

  // (n+1)² vertex grid: static texture coords, dynamic warped positions
  sliceMesh(n) {
    const gl = this.gl, m = n + 1, uv = new Float32Array(m * m * 2), idx = new Uint16Array(n * n * 6);
    for (let j = 0, k = 0; j <= n; j++) for (let i = 0; i <= n; i++, k += 2) { uv[k] = i / n; uv[k + 1] = j / n; }
    for (let j = 0, k = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const a = j * m + i, b = a + 1, c = a + m, d = c + 1;
      idx.set([a, b, c, b, d, c], k); k += 6;
    }
    this.svao = gl.createVertexArray();
    gl.bindVertexArray(this.svao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.wbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.wbuf);
    gl.bufferData(gl.ARRAY_BUFFER, uv, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    this.scount = idx.length;
    gl.bindVertexArray(this.vao0);
  }

  sliceWarp(w) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.wbuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, w);
  }

  drawSlice(M, bg, key, tol, op) {
    const gl = this.gl, L = this.sp;
    if (!this.img || !this.svao) return;
    gl.useProgram(L.p);
    gl.bindVertexArray(this.svao);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.img);
    gl.uniform1i(L.img, 1);
    gl.uniformMatrix3fv(L.M, false, M);
    gl.uniform3fv(L.bg, bg);
    gl.uniform3f(L.kto, key ? 1 : 0, tol, op);
    gl.drawElements(gl.TRIANGLES, this.scount, gl.UNSIGNED_SHORT, 0);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.vao0);
  }

  draw(key, e0, ex, ey, ab, bg) {
    const gl = this.gl, L = this.vp;
    this.resize();
    gl.clearColor(...bg, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const t = this.tex[key];
    if (!t) return;
    gl.useProgram(L.p);
    gl.bindVertexArray(this.vao0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, t.tex);
    gl.uniform1i(L.vol, 0);
    gl.uniform3fv(L.e0, e0); gl.uniform3fv(L.ex, ex); gl.uniform3fv(L.ey, ey);
    gl.uniform2fv(L.ab, ab); gl.uniform3fv(L.bg, bg);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
