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
