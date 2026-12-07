// Classifier variants for clsexp.mjs. Each: (trainImgs) -> { classify(img) -> [6 digits] }
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const R = require('./recognizer.js');
const CFG = R.KP_CFG;

const geoCache = new WeakMap();
function geometry(train) {
  const rec = R.createRecognizer({ n: 6 });
  for (const im of train) rec.learn(im.gray, im.w, im.h, im.tlabel);
  rec.train();
  const d = rec.debug();
  return R.kpGeom(d.band, d.W);
}
function prepImg(im, g) {
  if (!im._prep) im._prep = new Map();
  const key = g.b0 + ',' + g.fy + ',' + g.W;
  if (im._prep.has(key)) return im._prep.get(key);
  const ni = R.kpNormImage(R.kpInkMap(im.gray, im.w, im.h), im.w, im.h);
  const st = R.kpStrip(ni, g);
  const X = st.SW - g.W + 1;
  const lefts = im.glyphs.map((gl) => Math.max(0, Math.min(X - 1, Math.round(gl.cx * ni.nw / im.w / g.fx + g.PADX - g.W / 2))));
  const p = { st, lefts, X, ni };
  im._prep.set(key, p);
  return p;
}

// ---- v0: current classifier (cosine, vshift via padded proto, hshift +-1 on query, mean of best 2) ----
export function v0(train, opts = {}) {
  const g = geometry(train), W = g.W, D = CFG.HS * W;
  const protos = [[], [], [], [], [], [], [], [], [], []];
  for (const im of train) {
    const p = prepImg(im, g);
    for (let i = 0; i < 6; i++) {
      const f = new Float32Array(D);
      R.kpWindow(p.st, p.lefts[i], W, f);
      protos[+im.tlabel[i]].push(R.kpMakeProto(f, W, 0, +im.tlabel[i]));
    }
  }
  const kk = opts.k || 2;
  return {
    classify(im) {
      const p = prepImg(im, g), out = [];
      for (let i = 0; i < 6; i++) {
        const qs = [], qn = [];
        for (let dx = -1; dx <= 1; dx++) { const x = p.lefts[i] + dx; if (x < 0 || x >= p.X) continue; const q = new Float32Array(D); qn.push(R.kpWindow(p.st, x, W, q)); qs.push(q); }
        let best = -1, bv = Infinity;
        for (let c = 0; c < 10; c++) {
          const ds = protos[c].map((pr) => { let d = 1; for (let a = 0; a < qs.length; a++) d = Math.min(d, R.kpDist(qs[a], qn[a], pr, D, W)); return d; }).sort((a, b) => a - b);
          const m = ds.length ? ds.slice(0, kk).reduce((a, b) => a + b, 0) / Math.min(kk, ds.length) : 1;
          if (m < bv) { bv = m; best = c; }
        }
        out.push(best);
      }
      return out;
    },
  };
}
export const v0k1 = (t) => v0(t, { k: 1 });
export const v0k3 = (t) => v0(t, { k: 3 });
export const v0k5 = (t) => v0(t, { k: 5 });

// ---------------- plane-based features (blurred planes sampled on a grid) ----------------
function gaussKernel(sig) {
  const r = Math.max(1, Math.ceil(2.5 * sig)), k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-0.5 * (i / sig) ** 2); s += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return { k, r };
}
function blur(a, w, h, sig) {
  if (!(sig > 0)) return a;
  const { k, r } = gaussKernel(sig), t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let j = -r; j <= r; j++) { const xx = x + j; if (xx >= 0 && xx < w) s += a[y * w + xx] * k[j + r]; }
    t[y * w + x] = s;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let j = -r; j <= r; j++) { const yy = y + j; if (yy >= 0 && yy < h) s += t[yy * w + x] * k[j + r]; }
    o[y * w + x] = s;
  }
  return o;
}
// planes: [ink?] + gradient direction planes; returns array of Float32Array (each HS x SW)
function makePlanes(st, o) {
  const HS = CFG.HS, SW = st.SW, s = st.s, planes = [];
  const src = o.gamma && o.gamma !== 1 ? s.map((v) => Math.pow(v, o.gamma)) : s;
  if (o.ink) planes.push(blur(src, SW, HS, o.sigInk ?? o.sig));
  if (o.dirs) {
    const nd = o.dirs, P = Array.from({ length: nd }, () => new Float32Array(HS * SW));
    const at = (x, y) => (x < 0 || y < 0 || x >= SW || y >= HS ? 0 : src[y * SW + x]);
    for (let y = 0; y < HS; y++) for (let x = 0; x < SW; x++) {
      const gx = at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1);
      const gy = at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1);
      const m = Math.hypot(gx, gy);
      if (m < 1e-6) continue;
      let th = Math.atan2(gy, gx);
      const period = nd === 8 ? 2 * Math.PI : Math.PI;
      th = ((th % period) + period) % period;
      const u = th / (period / nd), k0 = Math.floor(u) % nd, f = u - Math.floor(u);
      P[k0][y * SW + x] += m * (1 - f);
      P[(k0 + 1) % nd][y * SW + x] += m * f;
    }
    for (const p of P) planes.push(blur(p, SW, HS, o.sig));
  }
  return planes;
}
// sample planes for window left x, vertical offset dy -> feature (power transform, col weights, L2 norm)
function sampleFeat(planes, SW, W, x, dy, o, out) {
  const HS = CFG.HS, GX = o.gx, GY = o.gy, nP = planes.length;
  let k = 0, n2 = 0;
  for (let p = 0; p < nP; p++) {
    const P = planes[p], wgt = o.ink && p === 0 ? o.inkW ?? 1 : 1;
    for (let j = 0; j < GY; j++) {
      const yy = Math.round((j + 0.5) * HS / GY - 0.5) + dy;
      for (let i = 0; i < GX; i++) {
        const xf = (i + 0.5) * W / GX - 0.5;
        const xx = Math.round(x + xf);
        let v = yy < 0 || yy >= HS || xx < 0 || xx >= SW ? 0 : P[yy * SW + xx];
        const t = (xf + 0.5 - W / 2) / (o.xw * W);
        v *= o.xw > 0 ? Math.exp(-0.5 * t * t) : 1;
        v = o.pow !== 1 ? Math.pow(Math.max(0, v), o.pow) : v;
        v *= wgt;
        out[k++] = v; n2 += v * v;
      }
    }
  }
  const inv = n2 > 0 ? 1 / Math.sqrt(n2) : 0;
  for (let i = 0; i < k; i++) out[i] *= inv;
  return k;
}
export function planeKnn(train, o) {
  o = { ink: 0, dirs: 8, sig: 1, gx: 4, gy: 4, xw: 0.5, pow: 0.5, k: 3, sx: 1, sy: 2, ...o };
  const g = geometry(train), W = g.W;
  const dim = ((o.ink ? 1 : 0) + (o.dirs || 0)) * o.gx * o.gy;
  const protos = [], cls = [];
  const planesOf = (im) => { const p = prepImg(im, g); if (!p._pl) p._pl = new Map(); const key = JSON.stringify(o); if (!p._pl.has(key)) p._pl.set(key, makePlanes(p.st, o)); return p._pl.get(key); };
  for (const im of train) {
    const p = prepImg(im, g), pl = planesOf(im);
    for (let i = 0; i < 6; i++) { const f = new Float32Array(dim); sampleFeat(pl, p.st.SW, W, p.lefts[i], 0, o, f); protos.push(f); cls.push(+im.tlabel[i]); }
  }
  const N = protos.length;
  return {
    classify(im) {
      const p = prepImg(im, g), pl = planesOf(im), out = [];
      const qf = [];
      for (let i = 0; i < 6; i++) {
        const qs = [];
        for (let dx = -o.sx; dx <= o.sx; dx++) for (let dy = -o.sy; dy <= o.sy; dy++) { const f = new Float32Array(dim); sampleFeat(pl, p.st.SW, W, p.lefts[i] + dx, dy, o, f); qs.push(f); }
        const best = new Float32Array(N);
        for (let n = 0; n < N; n++) {
          const P = protos[n]; let m = -1;
          for (const q of qs) { let d = 0; for (let t = 0; t < dim; t++) d += q[t] * P[t]; if (d > m) m = d; }
          best[n] = 1 - m;
        }
        const per = Array.from({ length: 10 }, () => []);
        for (let n = 0; n < N; n++) per[cls[n]].push(best[n]);
        let bc = 0, bv = Infinity;
        for (let c = 0; c < 10; c++) { const a = per[c].sort((x, y) => x - y); const kk = Math.min(o.k, a.length); const v = kk ? a.slice(0, kk).reduce((x, y) => x + y, 0) / kk : 9; if (v < bv) { bv = v; bc = c; } }
        out.push(bc);
      }
      return out;
    },
  };
}
export const g8 = (t) => planeKnn(t, {});
export const g4 = (t) => planeKnn(t, { dirs: 4 });
export const g8i = (t) => planeKnn(t, { ink: 1 });
export const g8_5 = (t) => planeKnn(t, { gx: 5, gy: 5 });
export const g8_s15 = (t) => planeKnn(t, { sig: 1.5 });
export const g8_p1 = (t) => planeKnn(t, { pow: 1 });
export const ink8 = (t) => planeKnn(t, { ink: 1, dirs: 0, gx: 8, gy: 8, sig: 0.7, pow: 1 });
export const g8s07 = (t) => planeKnn(t, { sig: 0.7 });
export const g8g34 = (t) => planeKnn(t, { gx: 3, gy: 4 });
export const g8g45 = (t) => planeKnn(t, { gx: 4, gy: 5 });
export const g8k1 = (t) => planeKnn(t, { k: 1 });
export const g8k5 = (t) => planeKnn(t, { k: 5 });
export const g8sy1 = (t) => planeKnn(t, { sy: 1 });
export const g8sx2 = (t) => planeKnn(t, { sx: 2 });
export const g8xw0 = (t) => planeKnn(t, { xw: 0 });
export const g8xw7 = (t) => planeKnn(t, { xw: 0.7 });
export const g8gam = (t) => planeKnn(t, { gamma: 2 });

// ---- metric-learned variant: within-class whitening (shrinkage) then cosine/euclid kNN ----
function cholesky(A, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = A[i * n + j];
    for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
    if (i === j) L[i * n + i] = Math.sqrt(Math.max(s, 1e-12)); else L[i * n + j] = s / L[j * n + j];
  }
  return L;
}
function fwdSolve(L, n, b, out) { for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * out[k]; out[i] = s / L[i * n + i]; } return out; }
export function planeWhite(train, o) {
  o = { ink: 0, dirs: 8, sig: 0.7, gx: 4, gy: 4, xw: 0.5, pow: 0.5, k: 3, sx: 1, sy: 2, shrink: 0.5, metric: 'cos', ...o };
  const g = geometry(train), W = g.W;
  const dim = ((o.ink ? 1 : 0) + (o.dirs || 0)) * o.gx * o.gy;
  const raw = [], cls = [];
  const planesOf = (im) => { const p = prepImg(im, g); if (!p._pl) p._pl = new Map(); const key = JSON.stringify({ ...o, shrink: 0, metric: 0, k: 0 }); if (!p._pl.has(key)) p._pl.set(key, makePlanes(p.st, o)); return p._pl.get(key); };
  for (const im of train) {
    const p = prepImg(im, g), pl = planesOf(im);
    for (let i = 0; i < 6; i++) { const f = new Float32Array(dim); sampleFeat(pl, p.st.SW, W, p.lefts[i], 0, o, f); raw.push(f); cls.push(+im.tlabel[i]); }
  }
  const N = raw.length;
  // augmented samples (only for the covariance estimate)
  const aug = [], acls = [];
  if (o.aug) for (const im of train) {
    const p = prepImg(im, g), pl = planesOf(im);
    for (let i = 0; i < 6; i++) for (const [dx, dy] of o.aug) { const f = new Float32Array(dim); sampleFeat(pl, p.st.SW, W, p.lefts[i] + dx, dy, o, f); aug.push(f); acls.push(+im.tlabel[i]); }
  }
  const mu = Array.from({ length: 10 }, () => new Float64Array(dim)), cnt = new Float64Array(10);
  for (let n = 0; n < N; n++) { cnt[cls[n]]++; for (let t = 0; t < dim; t++) mu[cls[n]][t] += raw[n][t]; }
  for (let c = 0; c < 10; c++) if (cnt[c]) for (let t = 0; t < dim; t++) mu[c][t] /= cnt[c];
  const Sw = new Float64Array(dim * dim);
  const all = raw.concat(aug), acl = cls.concat(acls);
  for (let n = 0; n < all.length; n++) { const c = acl[n], d = new Float64Array(dim); for (let t = 0; t < dim; t++) d[t] = all[n][t] - mu[c][t]; for (let i = 0; i < dim; i++) for (let j = 0; j <= i; j++) Sw[i * dim + j] += d[i] * d[j]; }
  let tr = 0;
  for (let i = 0; i < dim; i++) for (let j = 0; j <= i; j++) { Sw[i * dim + j] /= all.length; Sw[j * dim + i] = Sw[i * dim + j]; }
  for (let i = 0; i < dim; i++) tr += Sw[i * dim + i];
  for (let i = 0; i < dim; i++) for (let j = 0; j < dim; j++) Sw[i * dim + j] = (1 - o.shrink) * Sw[i * dim + j] + (i === j ? o.shrink * tr / dim : 0);
  const L = cholesky(Sw, dim);
  let proj = null;
  if (o.pca) {
    // PCA of whitened prototypes (total scatter), top o.pca dirs via subspace iteration
    const Z = raw.map((f) => fwdSolve(L, dim, f, new Float64Array(dim)));
    const C = new Float64Array(dim * dim), m = new Float64Array(dim);
    for (const z of Z) for (let t = 0; t < dim; t++) m[t] += z[t] / Z.length;
    for (const z of Z) for (let i = 0; i < dim; i++) { const a = z[i] - m[i]; for (let j = 0; j < dim; j++) C[i * dim + j] += a * (z[j] - m[j]); }
    const d = o.pca;
    let V = Array.from({ length: d }, (_, k) => { const v = new Float64Array(dim); for (let t = 0; t < dim; t++) v[t] = Math.sin(1 + k * 7.3 + t * 1.7); return v; });
    for (let it = 0; it < 40; it++) {
      V = V.map((v) => { const u = new Float64Array(dim); for (let i = 0; i < dim; i++) { let s2 = 0; for (let j = 0; j < dim; j++) s2 += C[i * dim + j] * v[j]; u[i] = s2; } return u; });
      for (let k = 0; k < d; k++) { for (let q = 0; q < k; q++) { let dp = 0; for (let t = 0; t < dim; t++) dp += V[k][t] * V[q][t]; for (let t = 0; t < dim; t++) V[k][t] -= dp * V[q][t]; } let n2 = 0; for (let t = 0; t < dim; t++) n2 += V[k][t] ** 2; n2 = Math.sqrt(n2) || 1; for (let t = 0; t < dim; t++) V[k][t] /= n2; }
    }
    proj = V;
  }
  const tf0 = (f) => { const z = new Float64Array(dim); fwdSolve(L, dim, f, z); if (!proj) return z; return Float64Array.from(proj.map((v) => { let s2 = 0; for (let t = 0; t < dim; t++) s2 += v[t] * z[t]; return s2; })); };
  const tf = (f) => { const z = tf0(f); const dd = z.length; if (o.metric === 'cos') { let n2 = 0; for (const v of z) n2 += v * v; const inv = 1 / Math.sqrt(n2 || 1); for (let i = 0; i < dd; i++) z[i] *= inv; } return z; };
  const protos = raw.map(tf);
  return {
    classify(im) {
      const p = prepImg(im, g), pl = planesOf(im), out = [];
      for (let i = 0; i < 6; i++) {
        const qs = [];
        for (let dx = -o.sx; dx <= o.sx; dx++) for (let dy = -o.sy; dy <= o.sy; dy++) { const f = new Float32Array(dim); sampleFeat(pl, p.st.SW, W, p.lefts[i] + dx, dy, o, f); qs.push(tf(f)); }
        const best = new Float32Array(N);
        for (let n = 0; n < N; n++) {
          const P = protos[n]; let m = Infinity;
          for (const q of qs) { let d = 0; const dd = q.length; if (o.metric === 'cos') { for (let t = 0; t < dd; t++) d += q[t] * P[t]; d = 1 - d; } else { for (let t = 0; t < dd; t++) d += (q[t] - P[t]) ** 2; } if (d < m) m = d; }
          best[n] = m;
        }
        const per = Array.from({ length: 10 }, () => []);
        for (let n = 0; n < N; n++) per[cls[n]].push(best[n]);
        let bc = 0, bv = Infinity;
        for (let c = 0; c < 10; c++) { const a = per[c].sort((x, y) => x - y); const kk = Math.min(o.k, a.length); const v = kk ? a.slice(0, kk).reduce((x, y) => x + y, 0) / kk : 1e9; if (v < bv) { bv = v; bc = c; } }
        out.push(bc);
      }
      return out;
    },
  };
}
export const w3 = (t) => planeWhite(t, { shrink: 0.3 });
export const w5 = (t) => planeWhite(t, { shrink: 0.5 });
export const w8 = (t) => planeWhite(t, { shrink: 0.8 });
export const w5e = (t) => planeWhite(t, { shrink: 0.5, metric: 'euc' });

const A4 = [[-1, 0], [1, 0], [0, -1], [0, 1]];
const A8 = [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [1, 1], [-1, 1], [1, -1]];
export const w5a4 = (t) => planeWhite(t, { shrink: 0.5, aug: A4 });
export const w5a8 = (t) => planeWhite(t, { shrink: 0.5, aug: A8 });
export const w5i = (t) => planeWhite(t, { shrink: 0.5, ink: 1 });
export const w5g55 = (t) => planeWhite(t, { shrink: 0.5, gx: 5, gy: 5 });
export const w5g45 = (t) => planeWhite(t, { shrink: 0.5, gx: 4, gy: 5 });
export const w5s1 = (t) => planeWhite(t, { shrink: 0.5, sig: 1 });
export const w5k5 = (t) => planeWhite(t, { shrink: 0.5, k: 5 });
export const w5d4 = (t) => planeWhite(t, { shrink: 0.5, dirs: 4 });
export const w55s1 = (t) => planeWhite(t, { shrink: 0.5, gx: 5, gy: 5, sig: 1 });
export const w55s12 = (t) => planeWhite(t, { shrink: 0.5, gx: 5, gy: 5, sig: 1.2 });
export const w55s1h7 = (t) => planeWhite(t, { shrink: 0.7, gx: 5, gy: 5, sig: 1 });
export const w66s1 = (t) => planeWhite(t, { shrink: 0.6, gx: 6, gy: 6, sig: 1 });
export const w56s1 = (t) => planeWhite(t, { shrink: 0.5, gx: 5, gy: 6, sig: 1 });
export const w45s1 = (t) => planeWhite(t, { shrink: 0.5, gx: 4, gy: 5, sig: 1 });

export const w45p24 = (t) => planeWhite(t, { shrink: 0.5, gx: 4, gy: 5, sig: 1, pca: 24 });
export const w45p40 = (t) => planeWhite(t, { shrink: 0.5, gx: 4, gy: 5, sig: 1, pca: 40 });
export const w45p64 = (t) => planeWhite(t, { shrink: 0.5, gx: 4, gy: 5, sig: 1, pca: 64 });
