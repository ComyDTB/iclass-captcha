/*
 * knn-plus: instance-based (no neural net) captcha digit recognizer.  Classic script, no imports, no Node APIs.
 *
 * Pipeline
 *   1. ink map: polarity from histogram tails, per-column/per-row background removal, noise floor,
 *      contrast normalisation, despeckle  -> ink in 0..1 (style independent)
 *   2. normalised image (whole image height -> NH rows, 4-bit) is what gets stored per learned captcha
 *   3. text band + pitch are estimated from the stored captchas; a strip (band -> HS rows) is cut
 *   4. features: 8 gradient-direction planes (Sobel, parallelogram split), Gaussian-blurred, sampled on a
 *      GX x GY grid over a pitch-wide window, sqrt power transform, L2-normalised
 *   5. metric: within-class whitening (shrinkage covariance learned from the user's own glyphs), cosine
 *   6. segmentation: DP over window positions (scan cost = nearest class representative) + spacing prior;
 *      labelled captchas are force-aligned the same way to cut their glyph prototypes
 *   7. classification: per-class mean of the k nearest prototypes over small x/y shifts
 *   8. confidence: threshold on the smallest per-slot margin, chosen from leave-one-captcha-out
 *      predictions on the stored captchas (target precision), with a wrong-label guard
 */
var KP_CFG = {
  NH: 32, // stored normalized image height (whole image height)
  NW_MAX: 256,
  Q: 15, // ink quantization levels for storage
  HS: 16, // strip (band) rows
  GX: 4, // feature grid columns
  GY: 5, // feature grid rows
  NDIR: 8, // gradient directions
  SIG: 1.0, // plane blur sigma (strip px)
  XW: 0.5, // gaussian column weighting (fraction of window width)
  SX: 1, // query x shifts (+-)
  SY: 2, // query y shifts (+-)
  SHRINK: 0.5, // covariance shrinkage
  KNN: 3,
  WIN: 1.0, // window width = pitch * WIN
  GAP_MIN: 0.5,
  GAP_MAX: 1.7,
  GAP_W: 0.15,
  EVEN_W: 0.1,
  C0: 0.55,
  DELTA: 0.08,
  M_REP: 6, // representative prototypes per class for the scan
  REP_TYP: 0.6,
  TOPC: 4, // classes fully evaluated per slot
  REALIGN_FRAC: 0.5,
  N_CAL: 60,
  PREC: 0.97,
  TAU_MIN: 0.02,
  PRIOR_ERR: 0.5,
  SUSPECT_RANK: 2,
  SUSPECT_MARGIN: 0.1,
  REEST_UNTIL: 12,
  TAU0: 0.25,
};

/* ---------------- image -> ink ---------------- */

// k-th smallest of t[0..m) (in place, Hoare quickselect)
function kpSelect(t, m, k) {
  var lo = 0, hi = m - 1;
  while (hi > lo) {
    var piv = t[(lo + hi) >> 1], i = lo, j = hi;
    while (i <= j) {
      while (t[i] < piv) i++;
      while (t[j] > piv) j--;
      if (i <= j) { var tv = t[i]; t[i] = t[j]; t[j] = tv; i++; j--; }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else break;
  }
  return t[k];
}

// q-quantile of arr[a..b) (copied into tmp)
function kpQuantOf(arr, a, b, tmp, qq) {
  var m = b - a;
  for (var i = 0; i < m; i++) tmp[i] = arr[a + i];
  return kpSelect(tmp, m, Math.min(m - 1, Math.floor(m * qq)));
}

function kpInkMap(gray, w, h) {
  var n = w * h, x, y, i;
  var tmp = new Float32Array(Math.max(w, h, n) + 4);
  // 1. polarity from the global histogram tails: ink lives in the longer tail
  var q02 = kpQuantOf(gray, 0, n, tmp, 0.02), q50 = kpQuantOf(gray, 0, n, tmp, 0.5), q98 = kpQuantOf(gray, 0, n, tmp, 0.98);
  var pol = q98 - q50 > q50 - q02 ? 1 : -1;
  var t = new Float32Array(n);
  for (i = 0; i < n; i++) t[i] = pol > 0 ? gray[i] : 255 - gray[i];
  // 2. background per column = low quantile (robust to ink/lines covering up to ~2/3 of a column), smoothed
  var col = new Float32Array(h), colQ = new Float32Array(w);
  for (x = 0; x < w; x++) {
    for (y = 0; y < h; y++) col[y] = t[y * w + x];
    colQ[x] = kpQuantOf(col, 0, h, tmp, 0.3);
  }
  var R = Math.max(3, Math.round(w / 10));
  var bgc = new Float32Array(w);
  for (x = 0; x < w; x++) bgc[x] = kpQuantOf(colQ, Math.max(0, x - R), Math.min(w, x + R + 1), tmp, 0.5);
  var res = new Float32Array(n);
  for (y = 0; y < h; y++) for (x = 0; x < w; x++) res[y * w + x] = t[y * w + x] - bgc[x];
  // 3. same per row (vertical gradients)
  var rowQ = new Float32Array(h);
  for (y = 0; y < h; y++) rowQ[y] = kpQuantOf(res, y * w, y * w + w, tmp, 0.3);
  var Ry = Math.max(2, Math.round(h / 8));
  var bgr = new Float32Array(h);
  for (y = 0; y < h; y++) bgr[y] = kpQuantOf(rowQ, Math.max(0, y - Ry), Math.min(h, y + Ry + 1), tmp, 0.5);
  for (y = 0; y < h; y++) for (x = 0; x < w; x++) res[y * w + x] -= bgr[y];
  // 4. noise level from the (background) lower part of the residual distribution
  var r05 = kpQuantOf(res, 0, n, tmp, 0.05), r25 = kpQuantOf(res, 0, n, tmp, 0.25), r40 = kpQuantOf(res, 0, n, tmp, 0.4);
  var sigma = Math.max(1.5, (r40 - r05) / 1.39);
  var mu = r25 + 0.674 * sigma;
  var floor = mu + 2 * sigma;
  var ink = new Float32Array(n);
  var npos = 0;
  for (i = 0; i < n; i++) {
    var u = res[i] - floor;
    if (u > 0) { ink[i] = u; npos++; }
  }
  var scale = 1;
  if (npos > 0) {
    var pv = new Float32Array(npos), k = 0;
    for (i = 0; i < n; i++) if (ink[i] > 0) pv[k++] = ink[i];
    scale = Math.max(1e-3, kpSelect(pv, npos, Math.floor(npos * 0.9)));
  }
  for (i = 0; i < n; i++) ink[i] = Math.min(1, ink[i] / scale);
  // despeckle: a pixel keeps at most the ink of its strongest 8-neighbour (isolated dots vanish)
  var out = new Float32Array(n);
  for (y = 0; y < h; y++) {
    for (x = 0; x < w; x++) {
      var p = y * w + x, iv = ink[p];
      if (!iv) continue;
      var m = 0;
      for (var dy = -1; dy <= 1; dy++) {
        var yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (var dx = -1; dx <= 1; dx++) {
          var xx = x + dx;
          if ((dx || dy) && xx >= 0 && xx < w) { var q = ink[yy * w + xx]; if (q > m) m = q; }
        }
      }
      out[p] = iv < m ? iv : m;
    }
  }
  return out;
}

/* ---------------- resampling ---------------- */

// For each destination index: source indices and weights so that dest = average of src over [s0+i*f, s0+(i+1)*f)
function kpAxis(s0, f, dn, sn) {
  var idx = [], wts = [], start = new Int32Array(dn + 1);
  for (var i = 0; i < dn; i++) {
    start[i] = idx.length;
    var a = s0 + i * f, b = a + f;
    var k0 = Math.floor(a), k1 = Math.ceil(b);
    for (var k = k0; k < k1; k++) {
      var ov = Math.min(b, k + 1) - Math.max(a, k);
      if (ov <= 1e-6 || k < 0 || k >= sn) continue;
      idx.push(k);
      wts.push(ov / f);
    }
  }
  start[dn] = idx.length;
  return { idx: Int32Array.from(idx), wts: Float32Array.from(wts), start: start };
}

function kpResample(src, sw, sh, ax, ay, dw, dh) {
  // vertical then horizontal
  var tmp = new Float32Array(dh * sw), out = new Float32Array(dh * dw), j, i, k;
  for (j = 0; j < dh; j++) {
    var ro = j * sw;
    for (k = ay.start[j]; k < ay.start[j + 1]; k++) {
      var so = ay.idx[k] * sw, wt = ay.wts[k];
      for (i = 0; i < sw; i++) tmp[ro + i] += src[so + i] * wt;
    }
  }
  for (j = 0; j < dh; j++) {
    var to = j * sw, oo = j * dw;
    for (i = 0; i < dw; i++) {
      var s = 0;
      for (k = ax.start[i]; k < ax.start[i + 1]; k++) s += tmp[to + ax.idx[k]] * ax.wts[k];
      out[oo + i] = s;
    }
  }
  return out;
}

// ink (w x h) -> quantized normalized image (nw x NH), whole height
function kpNormImage(ink, w, h) {
  var NH = KP_CFG.NH;
  var nw = Math.max(8, Math.min(KP_CFG.NW_MAX, Math.round((w * NH) / h)));
  var ax = kpAxis(0, w / nw, nw, w), ay = kpAxis(0, h / NH, NH, h);
  var f = kpResample(ink, w, h, ax, ay, nw, NH);
  var q = new Uint8Array(nw * NH), Q = KP_CFG.Q;
  for (var i = 0; i < q.length; i++) q[i] = Math.round(Math.min(1, f[i]) * Q);
  return { q: q, nw: nw };
}

/* ---------------- strip & geometry ---------------- */

function kpGeom(band, W) {
  var fy = (band[1] - band[0]) / KP_CFG.HS;
  return { b0: band[0], fy: fy, fx: fy, W: W, PADX: Math.ceil(W / 2) + 1 };
}

function kpStrip(ni, g) {
  var HS = KP_CFG.HS, NH = KP_CFG.NH, Q = KP_CFG.Q;
  var swc = Math.ceil(ni.nw / g.fx);
  var SW = swc + 2 * g.PADX;
  var src = new Float32Array(ni.q.length);
  for (var i = 0; i < src.length; i++) src[i] = ni.q[i] / Q;
  var ay = kpAxis(g.b0, g.fy, HS, NH);
  var ax = kpAxis(-g.PADX * g.fx, g.fx, SW, ni.nw);
  var out = kpResample(src, ni.nw, NH, ax, ay, SW, HS);
  if (KP_CFG.BLUR) out = kpBlur(out, SW, HS);
  return { s: out, SW: SW, swc: swc };
}

function kpBlur(a, w, h) {
  var t = new Float32Array(w * h), o = new Float32Array(w * h), x, y;
  for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
    var i = y * w + x;
    t[i] = (2 * a[i] + (x > 0 ? a[i - 1] : 0) + (x < w - 1 ? a[i + 1] : 0)) / 4;
  }
  for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
    var j = y * w + x;
    o[j] = (2 * t[j] + (y > 0 ? t[j - w] : 0) + (y < h - 1 ? t[j + w] : 0)) / 4;
  }
  return o;
}

// strip column (window left edge) <-> NI x of window center
function kpLeftToCenter(x, g) { return (x - g.PADX + g.W / 2) * g.fx; }
function kpCenterToLeft(c, g) { return Math.round(c / g.fx + g.PADX - g.W / 2); }

// robust text extent along x of a strip (strip columns, excluding padding)
function kpExtent(st, g) {
  var HS = KP_CFG.HS, SW = st.SW, a = g.PADX, b = g.PADX + st.swc;
  var prof = new Float32Array(SW);
  for (var r = 0; r < HS; r++) for (var x = a; x < b; x++) prof[x] += st.s[r * SW + x];
  var sm = new Float32Array(SW);
  for (x = a; x < b; x++) sm[x] = (prof[Math.max(a, x - 1)] + prof[x] + prof[Math.min(b - 1, x + 1)]) / 3;
  var vals = Float32Array.from(sm.subarray(a, b)).sort();
  var lo = vals[Math.floor(vals.length * 0.2)], hi = vals[Math.floor(vals.length * 0.9)];
  if (!(hi > lo)) return [a, b];
  var th = lo + 0.25 * (hi - lo);
  var x0 = a, x1 = b - 1;
  while (x0 < b && sm[x0] < th) x0++;
  while (x1 > x0 && sm[x1] < th) x1--;
  if (x1 + 1 - x0 < 0.3 * st.swc) return [a, b];
  return [x0, x1 + 1];
}
/* ---------------- gradient-direction planes & features ---------------- */

var kpGKcache = {};
function kpGaussK(sig) {
  var key = '' + sig;
  if (kpGKcache[key]) return kpGKcache[key];
  var r = Math.max(1, Math.ceil(2.5 * sig)), k = new Float32Array(2 * r + 1), s = 0, i;
  for (i = -r; i <= r; i++) { k[i + r] = Math.exp(-0.5 * (i / sig) * (i / sig)); s += k[i + r]; }
  for (i = 0; i < k.length; i++) k[i] /= s;
  return (kpGKcache[key] = { k: k, r: r });
}

// separable gaussian blur of plane a (w x h) at offset off inside buffer buf (in place via tmp)
function kpBlurPlane(buf, off, w, h, gk, tmp) {
  var k = gk.k, r = gk.r, x, y, j, s;
  for (y = 0; y < h; y++) {
    var ro = off + y * w;
    for (x = 0; x < w; x++) {
      s = 0;
      var j0 = x - r < 0 ? r - x : 0, j1 = x + r >= w ? w - 1 - x + r : 2 * r;
      for (j = j0; j <= j1; j++) s += buf[ro + x - r + j] * k[j];
      tmp[y * w + x] = s;
    }
  }
  for (x = 0; x < w; x++) {
    for (y = 0; y < h; y++) {
      s = 0;
      var i0 = y - r < 0 ? r - y : 0, i1 = y + r >= h ? h - 1 - y + r : 2 * r;
      for (j = i0; j <= i1; j++) s += tmp[(y - r + j) * w + x] * k[j];
      buf[off + y * w + x] = s;
    }
  }
}

// strip -> NDIR blurred gradient-direction planes (Float32Array NDIR*HS*SW)
function kpPlanes(st) {
  var HS = KP_CFG.HS, SW = st.SW, s = st.s, nd = KP_CFG.NDIR, PL = HS * SW;
  var P = new Float32Array(nd * PL), x, y;
  var step = (2 * Math.PI) / nd;
  for (y = 0; y < HS; y++) {
    for (x = 0; x < SW; x++) {
      var xm = x > 0, xp = x < SW - 1, ym = y > 0, yp = y < HS - 1, i = y * SW + x;
      var a = ym && xm ? s[i - SW - 1] : 0, b = ym ? s[i - SW] : 0, c = ym && xp ? s[i - SW + 1] : 0;
      var d = xm ? s[i - 1] : 0, f = xp ? s[i + 1] : 0;
      var g = yp && xm ? s[i + SW - 1] : 0, hh = yp ? s[i + SW] : 0, k = yp && xp ? s[i + SW + 1] : 0;
      var gx = c + 2 * f + k - a - 2 * d - g, gy = g + 2 * hh + k - a - 2 * b - c;
      var m = Math.sqrt(gx * gx + gy * gy);
      if (m < 1e-6) continue;
      var th = Math.atan2(gy, gx);
      if (th < 0) th += 2 * Math.PI;
      var u = th / step, k0 = Math.floor(u), fr = u - k0;
      k0 %= nd;
      P[k0 * PL + i] += m * (1 - fr);
      P[((k0 + 1) % nd) * PL + i] += m * fr;
    }
  }
  var gk = kpGaussK(KP_CFG.SIG), tmp = new Float32Array(PL);
  for (var p = 0; p < nd; p++) kpBlurPlane(P, p * PL, SW, HS, gk, tmp);
  return P;
}

var kpGridCache = {};
function kpGrid(W) {
  var key = W + ':' + KP_CFG.GX + ':' + KP_CFG.GY + ':' + KP_CFG.XW;
  if (kpGridCache[key]) return kpGridCache[key];
  var GX = KP_CFG.GX, GY = KP_CFG.GY, HS = KP_CFG.HS, i;
  var xs = new Int32Array(GX), cw = new Float32Array(GX), ys = new Int32Array(GY);
  for (i = 0; i < GX; i++) {
    var xf = ((i + 0.5) * W) / GX - 0.5;
    xs[i] = Math.round(xf);
    var t = (xf + 0.5 - W / 2) / (KP_CFG.XW * W);
    cw[i] = KP_CFG.XW > 0 ? Math.exp(-0.5 * t * t) : 1;
  }
  for (i = 0; i < GY; i++) ys[i] = Math.round(((i + 0.5) * HS) / GY - 0.5);
  return (kpGridCache[key] = { xs: xs, cw: cw, ys: ys });
}

function kpDim() { return KP_CFG.NDIR * KP_CFG.GX * KP_CFG.GY; }

// feature of the window with left edge x, vertical offset dy -> out (L2 normalised); returns 0 if empty
function kpFeat(P, SW, W, x, dy, out) {
  var HS = KP_CFG.HS, GX = KP_CFG.GX, GY = KP_CFG.GY, nd = KP_CFG.NDIR, PL = HS * SW;
  var gr = kpGrid(W), xs = gr.xs, cw = gr.cw, ys = gr.ys, k = 0, n2 = 0;
  for (var p = 0; p < nd; p++) {
    var po = p * PL;
    for (var j = 0; j < GY; j++) {
      var yy = ys[j] + dy;
      var rowOk = yy >= 0 && yy < HS, ro = po + yy * SW;
      for (var i = 0; i < GX; i++) {
        var xx = x + xs[i], v = 0;
        if (rowOk && xx >= 0 && xx < SW) {
          v = P[ro + xx] * cw[i];
          v = v > 0 ? Math.sqrt(v) : 0;
        }
        out[k++] = v;
        n2 += v * v;
      }
    }
  }
  if (!(n2 > 0)) return 0;
  var inv = 1 / Math.sqrt(n2);
  for (var t = 0; t < k; t++) out[t] *= inv;
  return 1;
}

/* ---------------- metric (within-class whitening) ---------------- */

// lower-triangular inverse of the Cholesky factor of A (n x n, Float64Array) -> Float32Array n*n
function kpWhitener(A, n) {
  var L = new Float64Array(n * n), i, j, k, s;
  for (i = 0; i < n; i++) {
    for (j = 0; j <= i; j++) {
      s = A[i * n + j];
      for (k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i === j) L[i * n + i] = Math.sqrt(Math.max(s, 1e-12));
      else L[i * n + j] = s / L[j * n + j];
    }
  }
  var Inv = new Float64Array(n * n);
  for (i = 0; i < n; i++) {
    Inv[i * n + i] = 1 / L[i * n + i];
    for (j = 0; j < i; j++) {
      s = 0;
      for (k = j; k < i; k++) s += L[i * n + k] * Inv[k * n + j];
      Inv[i * n + j] = -s / L[i * n + i];
    }
  }
  return Float32Array.from(Inv);
}

// z = normalize(M f) with M lower triangular (or copy when M is null)
function kpWhiten(M, f, n, out) {
  var i, k, s, n2 = 0;
  if (!M) { for (i = 0; i < n; i++) out[i] = f[i]; return out; }
  for (i = 0; i < n; i++) {
    s = 0;
    var ro = i * n;
    for (k = 0; k <= i; k++) s += M[ro + k] * f[k];
    out[i] = s;
    n2 += s * s;
  }
  var inv = n2 > 0 ? 1 / Math.sqrt(n2) : 0;
  for (i = 0; i < n; i++) out[i] *= inv;
  return out;
}

function kpDot(a, ao, b, bo, n) {
  var s = 0;
  for (var i = 0; i < n; i++) s += a[ao + i] * b[bo + i];
  return s;
}

/* ---------------- DP segmentation ---------------- */

function kpDP(costs, n, X, gmin, gmax, P, gapW) {
  var D = new Float32Array(n * X), B = new Int32Array(n * X), x, i, g;
  var pen = new Float32Array(gmax + 1);
  for (g = gmin; g <= gmax; g++) { var t = (g - P) / P; pen[g] = gapW * t * t; }
  for (x = 0; x < X; x++) D[x] = costs[x];
  for (i = 1; i < n; i++) {
    for (x = 0; x < X; x++) {
      var best = Infinity, arg = -1;
      for (g = gmin; g <= gmax; g++) {
        var xp = x - g;
        if (xp < 0) break;
        var v = D[(i - 1) * X + xp] + pen[g];
        if (v < best) { best = v; arg = xp; }
      }
      D[i * X + x] = best + costs[i * X + x];
      B[i * X + x] = arg;
    }
  }
  var bx = -1, bv = Infinity;
  for (x = 0; x < X; x++) if (D[(n - 1) * X + x] < bv) { bv = D[(n - 1) * X + x]; bx = x; }
  if (bx < 0 || bv === Infinity) return null;
  var pos = new Int32Array(n);
  pos[n - 1] = bx;
  for (i = n - 1; i > 0; i--) pos[i - 1] = B[i * X + pos[i]];
  return pos;
}

/* ---------------- recognizer ---------------- */

function createRecognizer(opts) {
  var CFG = KP_CFG;
  var S;
  function fresh() {
    S = { imgs: [], band: [0, CFG.NH], pitchNI: 0, W: 0, gkey: '', protos: [], rep: null, M: null, mver: 0, tau: CFG.TAU0, nextId: 1, calib: null };
  }
  fresh();

  function geom() { return kpGeom(S.band, S.W); }
  function pitchS() { return S.pitchNI / geom().fx; }

  /* ---- per-image view under the current geometry: strip, planes, all window features ---- */
  function view(ni) {
    var g = geom(), st = kpStrip(ni, g), P = kpPlanes(st), W = g.W, X = st.SW - W + 1;
    var D = kpDim(), NS = 2 * CFG.SY + 1;
    var F = new Float32Array(X * NS * D), ok = new Uint8Array(X * NS), tmp = new Float32Array(D);
    for (var x = 0; x < X; x++) {
      for (var s = 0; s < NS; s++) {
        var o = (x * NS + s) * D;
        if (kpFeat(P, st.SW, W, x, s - CFG.SY, tmp)) { F.set(tmp, o); ok[x * NS + s] = 1; }
      }
    }
    return { g: g, st: st, X: X, F: F, ok: ok, NS: NS, D: D };
  }

  /* ---- style geometry (band, pitch, window) learned from the stored images ---- */
  function reestimate() {
    var NH = CFG.NH, prof = new Float32Array(NH), i, y, x;
    for (i = 0; i < S.imgs.length; i++) {
      var im = S.imgs[i], tot = 0, rp = new Float32Array(NH);
      for (y = 0; y < NH; y++) for (x = 0; x < im.nw; x++) rp[y] += im.q[y * im.nw + x];
      for (y = 0; y < NH; y++) tot += rp[y];
      if (tot > 0) for (y = 0; y < NH; y++) prof[y] += rp[y] / tot;
    }
    var mx = -1, mn = Infinity;
    for (y = 0; y < NH; y++) { if (prof[y] > mx) mx = prof[y]; if (prof[y] < mn) mn = prof[y]; }
    var b0 = 0, b1 = NH;
    if (mx > mn) {
      var th = mn + 0.3 * (mx - mn);
      var y0 = 0, y1 = NH - 1;
      while (y0 < NH && prof[y0] < th) y0++;
      while (y1 > y0 && prof[y1] < th) y1--;
      b0 = Math.max(0, y0 - 1);
      b1 = Math.min(NH, y1 + 2);
      if (b1 - b0 < 0.4 * NH) { var mid = (b0 + b1) / 2; b0 = Math.max(0, mid - 0.2 * NH); b1 = Math.min(NH, b0 + 0.4 * NH); }
    }
    S.band = [b0, b1];
    var gaps = [], ext = [];
    var g0 = kpGeom(S.band, 8);
    for (i = 0; i < S.imgs.length; i++) {
      var im2 = S.imgs[i];
      if (im2.centers && im2.alignN > 0) {
        for (var k = 1; k < im2.centers.length; k++) gaps.push(im2.centers[k] - im2.centers[k - 1]);
      }
      if (gaps.length < 12) {
        var st = kpStrip(im2, g0);
        var e = kpExtent(st, g0);
        ext.push(((e[1] - e[0]) * g0.fx) / im2.label.length);
      }
    }
    var arr = gaps.length >= 12 ? gaps : ext;
    arr.sort(function (a, b) { return a - b; });
    S.pitchNI = arr[arr.length >> 1];
    S.W = Math.max(4, Math.round((S.pitchNI / g0.fx) * CFG.WIN));
    var key = S.band[0] + ',' + S.band[1] + ',' + S.W;
    var changed = key !== S.gkey;
    S.gkey = key;
    return changed;
  }

  /* ---- scan representatives per class (raw-feature cosine) ---- */
  function buildRep() {
    var D = kpDim(), M = CFG.M_REP, c, j, k;
    var by = [];
    for (c = 0; c < 10; c++) by.push([]);
    for (j = 0; j < S.protos.length; j++) by[S.protos[j].cls].push(S.protos[j]);
    S.rep = [];
    for (c = 0; c < 10; c++) {
      var list = by[c];
      if (list.length <= M) { S.rep.push(list.slice()); continue; }
      var mean = new Float32Array(D);
      for (j = 0; j < list.length; j++) for (k = 0; k < D; k++) mean[k] += list[j].f[k];
      var sc = [];
      for (j = 0; j < list.length; j++) sc.push([-kpDot(list[j].f, 0, mean, 0, D), j]);
      sc.sort(function (a, b) { return a[0] - b[0]; });
      var cand = [];
      for (j = 0; j < Math.max(M, Math.ceil(list.length * CFG.REP_TYP)); j++) cand.push(list[sc[j][1]]);
      var pick = [cand[0]], md = new Float32Array(cand.length);
      for (j = 0; j < cand.length; j++) md[j] = 1 - kpDot(cand[j].f, 0, cand[0].f, 0, D);
      while (pick.length < M) {
        var bj = -1, bv = -1;
        for (j = 0; j < cand.length; j++) if (md[j] > bv) { bv = md[j]; bj = j; }
        if (bj < 0 || bv <= 0) break;
        pick.push(cand[bj]);
        for (j = 0; j < cand.length; j++) { var d = 1 - kpDot(cand[j].f, 0, cand[bj].f, 0, D); if (d < md[j]) md[j] = d; }
      }
      S.rep.push(pick);
    }
  }

  // per-x, per-class min distance over the representatives and vertical shifts (X*10), excluding image excl
  function scanMatrix(v, excl) {
    if (!S.rep) buildRep();
    var X = v.X, NS = v.NS, D = v.D, F = v.F, M = new Float32Array(X * 10).fill(1);
    var reps = [], rc = [];
    for (var c = 0; c < 10; c++) for (var j = 0; j < S.rep[c].length; j++) if (S.rep[c][j].img !== excl) { reps.push(S.rep[c][j].f); rc.push(c); }
    var R = reps.length;
    for (var x = 0; x < X; x++) {
      for (var s = 0; s < NS; s++) {
        if (!v.ok[x * NS + s]) continue;
        var o = (x * NS + s) * D;
        for (var r = 0; r < R; r++) {
          var d = 1 - kpDot(F, o, reps[r], 0, D), mi = x * 10 + rc[r];
          if (d < M[mi]) M[mi] = d;
        }
      }
    }
    return M;
  }

  function evenPrior(st, g, n, X, costs, wgt) {
    if (!(wgt > 0)) return;
    var e = kpExtent(st, g), P = (e[1] - e[0]) / n, ps = Math.max(1, pitchS());
    for (var i = 0; i < n; i++) {
      var ec = e[0] + (i + 0.5) * P;
      for (var x = 0; x < X; x++) {
        var t = (x + g.W / 2 - ec) / ps;
        costs[i * X + x] += wgt * t * t;
      }
    }
  }

  function runDP(st, g, costs, n, X) {
    var P = pitchS();
    var pos = kpDP(costs, n, X, Math.max(1, Math.floor(CFG.GAP_MIN * P)), Math.ceil(CFG.GAP_MAX * P), P, CFG.GAP_W);
    if (!pos) {
      pos = new Int32Array(n);
      var e = kpExtent(st, g), Pw = (e[1] - e[0]) / n;
      for (var i = 0; i < n; i++) pos[i] = Math.max(0, Math.min(X - 1, Math.round(e[0] + (i + 0.5) * Pw - g.W / 2)));
    }
    return pos;
  }

  /* ---- forced alignment of a labeled image ---- */
  function alignImage(im) {
    var v = view(im), g = v.g, n = im.label.length, X = v.X, i, x, c;
    var costs = new Float32Array(n * X);
    var have = [], total = 0;
    if (!S.rep) buildRep();
    for (c = 0; c < 10; c++) {
      var cnt = 0;
      for (var j = 0; j < S.rep[c].length; j++) if (S.rep[c][j].img !== im.id) cnt++;
      have.push(cnt > 0);
      total += cnt;
    }
    if (total) {
      var M = scanMatrix(v, im.id);
      for (i = 0; i < n; i++) {
        var cls = +im.label[i];
        for (x = 0; x < X; x++) {
          var any = 1;
          for (c = 0; c < 10; c++) if (M[x * 10 + c] < any) any = M[x * 10 + c];
          // a wrong label digit must not drag the slot elsewhere: fall back to "any digit here" + penalty
          costs[i * X + x] = have[cls] ? Math.min(M[x * 10 + cls], any + CFG.DELTA) : any + CFG.DELTA;
        }
      }
    } else {
      for (i = 0; i < n * X; i++) costs[i] = CFG.C0;
    }
    evenPrior(v.st, g, n, X, costs, CFG.EVEN_W);
    var pos = runDP(v.st, g, costs, n, X);
    var centers = new Float32Array(n);
    for (i = 0; i < n; i++) centers[i] = kpLeftToCenter(pos[i], g);
    im.centers = centers;
    im.alignN = S.protos.length;
    return v;
  }

  function removeProtosOf(id) {
    S.protos = S.protos.filter(function (p) { return p.img !== id; });
    S.rep = null;
  }

  function extractProtos(im, v) {
    var g = geom(), n = im.label.length, D = kpDim();
    if (!v) v = view(im);
    for (var i = 0; i < n; i++) {
      var x = Math.max(0, Math.min(v.X - 1, kpCenterToLeft(im.centers[i], g)));
      var o = (x * v.NS + CFG.SY) * D;
      var f = Float32Array.from(v.F.subarray(o, o + D));
      S.protos.push({ f: f, z: null, zv: -1, cls: +im.label[i], img: im.id });
    }
    S.rep = null;
  }

  function reextractAll() {
    S.protos = [];
    for (var i = 0; i < S.imgs.length; i++) if (S.imgs[i].centers) extractProtos(S.imgs[i]);
  }

  function realignAllSequential() {
    S.protos = [];
    S.rep = null;
    for (var i = 0; i < S.imgs.length; i++) {
      var v = alignImage(S.imgs[i]);
      extractProtos(S.imgs[i], v);
    }
  }

  /* ---- metric ---- */
  function trainMetric() {
    var D = kpDim(), N = S.protos.length, j, k, i, c;
    if (N < 20) { S.M = null; S.mver++; return; }
    var mu = new Float64Array(10 * D), cnt = new Float64Array(10);
    for (j = 0; j < N; j++) { c = S.protos[j].cls; cnt[c]++; for (k = 0; k < D; k++) mu[c * D + k] += S.protos[j].f[k]; }
    for (c = 0; c < 10; c++) if (cnt[c]) for (k = 0; k < D; k++) mu[c * D + k] /= cnt[c];
    var Sw = new Float64Array(D * D), d = new Float64Array(D);
    for (j = 0; j < N; j++) {
      var p = S.protos[j], mo = p.cls * D;
      for (k = 0; k < D; k++) d[k] = p.f[k] - mu[mo + k];
      for (i = 0; i < D; i++) { var di = d[i], ro = i * D; if (di === 0) continue; for (k = 0; k <= i; k++) Sw[ro + k] += di * d[k]; }
    }
    var tr = 0, a = CFG.SHRINK;
    for (i = 0; i < D; i++) tr += Sw[i * D + i] / N;
    for (i = 0; i < D; i++) for (k = 0; k <= i; k++) { var vv = ((1 - a) * Sw[i * D + k]) / N + (i === k ? (a * tr) / D : 0); Sw[i * D + k] = vv; Sw[k * D + i] = vv; }
    S.M = kpWhitener(Sw, D);
    S.mver++;
  }

  function protoZ(p) {
    if (p.zv !== S.mver) { var D = kpDim(); p.z = kpWhiten(S.M, p.f, D, p.z || new Float32Array(D)); p.zv = S.mver; }
    return p.z;
  }

  /* ---- classification of one slot ---- */
  function classifySlot(v, x, excl, M, byClass) {
    var D = v.D, NS = v.NS, X = v.X, T = CFG.TOPC, c, dx, s;
    var sd = new Float32Array(10);
    for (c = 0; c < 10; c++) {
      var mv = 1;
      for (dx = -1; dx <= 1; dx++) { var xx = x + dx; if (xx >= 0 && xx < X && M[xx * 10 + c] < mv) mv = M[xx * 10 + c]; }
      sd[c] = mv;
    }
    var order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].sort(function (p, q) { return sd[p] - sd[q]; });
    var Z = [];
    for (dx = -CFG.SX; dx <= CFG.SX; dx++) {
      var x2 = x + dx;
      if (x2 < 0 || x2 >= X) continue;
      for (s = 0; s < NS; s++) {
        if (!v.ok[x2 * NS + s]) continue;
        var o = (x2 * NS + s) * D;
        Z.push(kpWhiten(S.M, v.F.subarray(o, o + D), D, new Float32Array(D)));
      }
    }
    var dist = new Float32Array(10).fill(1), kk = CFG.KNN, best = new Float32Array(kk);
    for (var t = 0; t < T && t < 10; t++) {
      c = order[t];
      var list = byClass[c], nb = 0;
      for (var b = 0; b < kk; b++) best[b] = 2;
      for (var j = 0; j < list.length; j++) {
        var p = list[j];
        if (p.img === excl) continue;
        var pz = protoZ(p), m = -2;
        for (var a = 0; a < Z.length; a++) { var dd = kpDot(Z[a], 0, pz, 0, D); if (dd > m) m = dd; }
        var dist1 = 1 - m;
        if (dist1 < best[kk - 1]) {
          var q = kk - 1;
          while (q > 0 && best[q - 1] > dist1) { best[q] = best[q - 1]; q--; }
          best[q] = dist1;
        }
        nb++;
      }
      if (nb) { var su = 0, cn = Math.min(kk, nb); for (b = 0; b < cn; b++) su += best[b]; dist[c] = su / cn; }
    }
    var b1 = 0, b2 = -1;
    for (c = 1; c < 10; c++) if (dist[c] < dist[b1]) b1 = c;
    for (c = 0; c < 10; c++) if (c !== b1 && (b2 < 0 || dist[c] < dist[b2])) b2 = c;
    var margin = (dist[b2] - dist[b1]) / (dist[b2] + 1e-6);
    return { digit: b1, d1: dist[b1], d2: dist[b2], margin: margin, dist: dist };
  }

  function protosByClass() {
    var by = [];
    for (var c = 0; c < 10; c++) by.push([]);
    for (var j = 0; j < S.protos.length; j++) by[S.protos[j].cls].push(S.protos[j]);
    return by;
  }

  function predictInternal(ni, n, excl, byClass) {
    var v = view(ni), g = v.g, X = v.X, i, x, c;
    var M = scanMatrix(v, excl);
    var costs = new Float32Array(n * X);
    for (x = 0; x < X; x++) {
      var any = 1;
      for (c = 0; c < 10; c++) if (M[x * 10 + c] < any) any = M[x * 10 + c];
      for (i = 0; i < n; i++) costs[i * X + x] = any;
    }
    evenPrior(v.st, g, n, X, costs, CFG.EVEN_W);
    var pos = runDP(v.st, g, costs, n, X);
    var digits = '', minMargin = Infinity, slots = [], centers = [];
    byClass = byClass || protosByClass();
    for (i = 0; i < n; i++) {
      var r = classifySlot(v, pos[i], excl, M, byClass);
      slots.push(r);
      digits += r.digit;
      if (r.margin < minMargin) minMargin = r.margin;
      centers.push(kpLeftToCenter(pos[i], g));
    }
    return { digits: digits, conf: minMargin, slots: slots, centersNI: centers, pos: pos, v: v };
  }

  /* ---- confidence calibration: leave-one-image-out predictions on stored images ---- */
  function calibrate() {
    var N = S.imgs.length, from = Math.max(0, N - CFG.N_CAL), recs = [], i, k;
    var by = protosByClass();
    for (i = from; i < N; i++) {
      var im = S.imgs[i];
      var r = predictInternal(im, im.label.length, im.id, by);
      var ok = r.digits === im.label ? 1 : 0, suspect = 0;
      if (!ok) {
        // exactly one differing digit whose labelled class looks nothing like the glyph -> probably a wrong label
        var diff = [];
        for (k = 0; k < im.label.length; k++) if (r.digits[k] !== im.label[k]) diff.push(k);
        if (diff.length === 1) {
          var sl = r.slots[diff[0]], lc = +im.label[diff[0]], rank = 0;
          for (var c = 0; c < 10; c++) if (sl.dist[c] < sl.dist[lc]) rank++;
          if (rank >= CFG.SUSPECT_RANK && sl.margin >= CFG.SUSPECT_MARGIN) suspect = 1;
        }
      }
      recs.push([r.conf, ok, suspect]);
    }
    S.lastRecs = recs;
    var use = recs.filter(function (r) { return !r[2]; }).sort(function (a, b) { return b[0] - a[0]; });
    var tau = Infinity, err = 0;
    for (k = 0; k < use.length; k++) {
      if (!use[k][1]) err++;
      if (use[k][0] < CFG.TAU_MIN) break;
      if ((err + CFG.PRIOR_ERR) / (k + 1 + CFG.PRIOR_ERR) <= 1 - CFG.PREC && (k + 1 === use.length || use[k + 1][0] < use[k][0])) tau = use[k][0];
    }
    if (tau === Infinity) {
      var bad = 0;
      for (k = 0; k < use.length; k++) if (!use[k][1] && use[k][0] >= CFG.TAU0) bad++;
      if (!bad) tau = CFG.TAU0;
    }
    S.calib = { n: recs.length, susp: recs.length - use.length, acc: +(use.reduce(function (s, r) { return s + r[1]; }, 0) / Math.max(1, use.length)).toFixed(3) };
    S.tau = tau;
  }

  /* ---- public API ---- */
  function learn(gray, w, h, label) {
    label = String(label);
    if (!/^[0-9]+$/.test(label)) return false;
    var ni = kpNormImage(kpInkMap(gray, w, h), w, h);
    var im = { q: ni.q, nw: ni.nw, w: w, h: h, label: label, centers: null, alignN: 0, id: S.nextId++ };
    S.imgs.push(im);
    if (S.imgs.length <= CFG.REEST_UNTIL) {
      reestimate();
      realignAllSequential();
    } else {
      var v = alignImage(im);
      extractProtos(im, v);
    }
    return true;
  }

  function train() {
    if (!S.imgs.length) return;
    if (reestimate()) reextractAll();
    var total = S.protos.length;
    for (var i = 0; i < S.imgs.length; i++) {
      var im = S.imgs[i];
      if (im.alignN < CFG.REALIGN_FRAC * total) {
        removeProtosOf(im.id);
        var v = alignImage(im);
        extractProtos(im, v);
      }
    }
    buildRep();
    trainMetric();
    calibrate();
  }

  function predict(gray, w, h, n) {
    n = n || 6;
    if (!S.protos.length) return { digits: '', confident: false, conf: 0 };
    var ni = kpNormImage(kpInkMap(gray, w, h), w, h);
    var r = predictInternal(ni, n, -1);
    var sx = w / ni.nw;
    return {
      digits: r.digits,
      confident: r.conf >= S.tau,
      conf: r.conf,
      centers: r.centersNI.map(function (v) { return v * sx; }),
    };
  }

  function exportJSON() {
    return JSON.stringify({ v: 2, n: S.imgs.length });
  }

  function debug() {
    var cnt = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    S.protos.forEach(function (p) { cnt[p.cls]++; });
    return { band: S.band, pitchNI: +S.pitchNI.toFixed(2), W: S.W, tau: +S.tau.toFixed(3), calib: S.calib, nprotos: cnt.join(',') };
  }

  function debugCenters() {
    return S.imgs.map(function (im) { var sx = im.w / im.nw; return Array.prototype.map.call(im.centers, function (v) { return v * sx; }); });
  }

  function debugCalib() { return S.lastRecs; }

  function debugClassifyAt(gray, w, h, centersPx) {
    var ni = kpNormImage(kpInkMap(gray, w, h), w, h), v = view(ni), g = v.g;
    var M = scanMatrix(v, -1), d = '', by = protosByClass();
    for (var i = 0; i < centersPx.length; i++) {
      var x = Math.max(0, Math.min(v.X - 1, kpCenterToLeft((centersPx[i] * ni.nw) / w, g)));
      d += classifySlot(v, x, -1, M, by).digit;
    }
    return d;
  }

  function debugStrip(gray, w, h, n) {
    var ni = kpNormImage(kpInkMap(gray, w, h), w, h);
    var r = predictInternal(ni, n || 6, -1);
    return { s: r.v.st.s, SW: r.v.st.SW, HS: CFG.HS, W: r.v.g.W, lefts: Array.prototype.slice.call(r.pos), digits: r.digits, slots: r.slots };
  }

  return { learn: learn, train: train, predict: predict, exportJSON: exportJSON, debug: debug, debugCenters: debugCenters, debugCalib: debugCalib, debugClassifyAt: debugClassifyAt, debugStrip: debugStrip };
}

if (typeof module !== 'undefined' && module.exports) module.exports = { createRecognizer: createRecognizer, KP_CFG: KP_CFG, kpInkMap: kpInkMap, kpNormImage: kpNormImage, kpStrip: kpStrip, kpGeom: kpGeom, kpPlanes: kpPlanes, kpFeat: kpFeat, kpCenterToLeft: kpCenterToLeft };
