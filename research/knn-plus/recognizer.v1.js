/*
 * knn-plus: instance-based (no neural net) captcha digit recognizer.  Classic script, no imports.
 * v1 skeleton: ink map -> height-normalized strip -> template scan + DP segmentation -> kNN.
 */
var KP_CFG = {
  NH: 32, // stored normalized image height (whole image height)
  NW_MAX: 256,
  Q: 15, // ink quantization levels for storage
  HS: 16, // strip (band) rows = feature rows
  SY: 2, // vertical shift tolerance (strip rows)
  WIN: 1.0, // window width = pitch * WIN
  GAP_MIN: 0.5,
  GAP_MAX: 1.7,
  GAP_W: 0.15,
  EVEN_W: 0.1,
  C0: 0.55,
  DELTA: 0.08,
  KNN: 2,
  M_REP: 8, // representative prototypes per class (scan + alignment)
  REP_TYP: 0.6, // ...drawn from the most typical fraction of the class
  TOPC: 4, // classes fully evaluated per slot
  REALIGN_FRAC: 0.5,
  N_CAL: 60,
  MIN_CAL: 15,
  PREC: 0.97,
  TAU_MIN: 0.05,
  PRIOR_ERR: 0.5,
  SUSPECT_RANK: 2,
  SUSPECT_MARGIN: 0.1,
  REEST_UNTIL: 12,
  TAU0: 0.25,
  XW: 0.5,
  BLUR: 0,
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

/* ---------------- prototypes & distances ---------------- */

var kpCWcache = {};
function kpColWeights(W) {
  var key = W + ':' + KP_CFG.XW;
  if (kpCWcache[key]) return kpCWcache[key];
  var cw = new Float32Array(W);
  for (var c = 0; c < W; c++) {
    var t = (c + 0.5 - W / 2) / (KP_CFG.XW * W);
    cw[c] = KP_CFG.XW > 0 ? Math.exp(-0.5 * t * t) : 1;
  }
  return (kpCWcache[key] = cw);
}

function kpWindow(st, x, W, out) {
  var HS = KP_CFG.HS, SW = st.SW, s = st.s, n2 = 0, cw = kpColWeights(W);
  for (var r = 0; r < HS; r++) {
    var so = r * SW + x, oo = r * W;
    for (var c = 0; c < W; c++) { var v = s[so + c] * cw[c]; out[oo + c] = v; n2 += v * v; }
  }
  return n2;
}

function kpMakeProto(f, W, img, cls) {
  var HS = KP_CFG.HS, SY = KP_CFG.SY, D = HS * W;
  var pad = new Float32Array((HS + 2 * SY) * W);
  pad.set(f, SY * W);
  var norms = new Float32Array(2 * SY + 1);
  for (var s = 0; s <= 2 * SY; s++) {
    var nb = 0, o = s * W;
    for (var k = 0; k < D; k++) nb += pad[o + k] * pad[o + k];
    norms[s] = nb;
  }
  return { f: f, pad: pad, norms: norms, img: img, cls: cls };
}

// min over vertical shifts of cosine distance between query window q (norm^2 qn) and prototype p
function kpDist(q, qn, p, D, W) {
  if (!qn) return 1;
  var best = 0, pad = p.pad, norms = p.norms, S = norms.length;
  for (var s = 0; s < S; s++) {
    var nb = norms[s];
    if (!nb) continue;
    var o = s * W, dot = 0;
    for (var k = 0; k < D; k++) dot += q[k] * pad[o + k];
    var c = dot / Math.sqrt(qn * nb);
    if (c > best) best = c;
  }
  return 1 - best;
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
    S = { imgs: [], band: [0, CFG.NH], pitchNI: 0, W: 0, gkey: '', protos: [], rep: null, tau: CFG.TAU0, nextId: 1, calib: null };
    for (var c = 0; c < 10; c++) S.protos.push([]);
  }
  fresh();

  function geom() { return kpGeom(S.band, S.W); }
  function pitchS() { return S.pitchNI / geom().fx; }
  function totalProtos() { var t = 0; for (var c = 0; c < 10; c++) t += S.protos[c].length; return t; }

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

  /* ---- representative prototypes per class (scan + alignment) ---- */
  function buildRep() {
    var g = geom(), D = CFG.HS * g.W, M = CFG.M_REP, SY = CFG.SY;
    S.rep = [];
    for (var c = 0; c < 10; c++) {
      var list = S.protos[c];
      if (list.length <= M) { S.rep.push(list.slice()); continue; }
      // typical half (closest to class mean), then farthest-point picks for diversity
      var mean = new Float32Array(D), j, k;
      for (j = 0; j < list.length; j++) for (k = 0; k < D; k++) mean[k] += list[j].f[k];
      var mn = 0;
      for (k = 0; k < D; k++) mn += mean[k] * mean[k];
      var mp = { pad: mean, norms: [mn] };
      var sc = [];
      for (j = 0; j < list.length; j++) sc.push([kpDist(list[j].f, list[j].norms[SY], mp, D, g.W), j]);
      sc.sort(function (a, b) { return a[0] - b[0]; });
      var cand = [];
      for (j = 0; j < Math.max(M, Math.ceil(list.length * CFG.REP_TYP)); j++) cand.push(list[sc[j][1]]);
      var pick = [cand[0]], md = new Float32Array(cand.length);
      for (j = 0; j < cand.length; j++) md[j] = kpDist(cand[j].f, cand[j].norms[SY], cand[0], D, g.W);
      while (pick.length < M) {
        var bj = -1, bv = -1;
        for (j = 0; j < cand.length; j++) if (md[j] > bv) { bv = md[j]; bj = j; }
        if (bj < 0 || bv <= 0) break;
        pick.push(cand[bj]);
        for (j = 0; j < cand.length; j++) { var d = kpDist(cand[j].f, cand[j].norms[SY], cand[bj], D, g.W); if (d < md[j]) md[j] = d; }
      }
      S.rep.push(pick);
    }
  }

  // per-x, per-class min distance over the representative prototypes (X*10), excluding image excl
  function scanMatrix(st, g, excl, X) {
    if (!S.rep) buildRep();
    var W = g.W, D = CFG.HS * W, q = new Float32Array(D), M = new Float32Array(X * 10);
    for (var x = 0; x < X; x++) {
      var qn = kpWindow(st, x, W, q);
      for (var c = 0; c < 10; c++) {
        var list = S.rep[c], best = 1;
        for (var j = 0; j < list.length; j++) {
          if (list[j].img === excl) continue;
          var d = kpDist(q, qn, list[j], D, W);
          if (d < best) best = d;
        }
        M[x * 10 + c] = best;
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
    var g = geom(), st = kpStrip(im, g), n = im.label.length;
    var X = st.SW - g.W + 1, i, x, c;
    var costs = new Float32Array(n * X);
    var have = [], nHave = 0, total = 0;
    if (!S.rep) buildRep();
    for (c = 0; c < 10; c++) {
      var cnt = 0;
      for (var j = 0; j < S.rep[c].length; j++) if (S.rep[c][j].img !== im.id) cnt++;
      have.push(cnt > 0);
      if (cnt) nHave++;
      total += cnt;
    }
    if (total) {
      var M = scanMatrix(st, g, im.id, X);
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
    evenPrior(st, g, n, X, costs, CFG.EVEN_W);
    var pos = runDP(st, g, costs, n, X);
    var centers = new Float32Array(n);
    for (i = 0; i < n; i++) centers[i] = kpLeftToCenter(pos[i], g);
    im.centers = centers;
    im.alignN = total;
    return st;
  }

  function removeProtosOf(id) {
    for (var c = 0; c < 10; c++) S.protos[c] = S.protos[c].filter(function (p) { return p.img !== id; });
    S.rep = null;
  }

  function extractProtos(im, st) {
    var g = geom(), W = g.W, n = im.label.length;
    if (!st) st = kpStrip(im, g);
    var X = st.SW - W + 1;
    for (var i = 0; i < n; i++) {
      var x = Math.max(0, Math.min(X - 1, kpCenterToLeft(im.centers[i], g)));
      var f = new Float32Array(CFG.HS * W);
      kpWindow(st, x, W, f);
      S.protos[+im.label[i]].push(kpMakeProto(f, W, im.id, +im.label[i]));
    }
    S.rep = null;
  }

  function reextractAll() {
    for (var c = 0; c < 10; c++) S.protos[c] = [];
    for (var i = 0; i < S.imgs.length; i++) if (S.imgs[i].centers) extractProtos(S.imgs[i]);
  }

  function realignAllSequential() {
    for (var c = 0; c < 10; c++) S.protos[c] = [];
    S.rep = null;
    for (var i = 0; i < S.imgs.length; i++) {
      var st = alignImage(S.imgs[i]);
      extractProtos(S.imgs[i], st);
    }
  }

  /* ---- classification of one slot ---- */
  function classifySlot(st, g, x, excl, X, M) {
    var W = g.W, D = CFG.HS * W, T = CFG.TOPC, c, a;
    // candidate classes: best T by scan distance around x
    var sd = new Float32Array(10);
    for (c = 0; c < 10; c++) {
      var v = 1;
      for (var dx = -1; dx <= 1; dx++) { var xx = x + dx; if (xx >= 0 && xx < X && M[xx * 10 + c] < v) v = M[xx * 10 + c]; }
      sd[c] = v;
    }
    var order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].sort(function (p, q) { return sd[p] - sd[q]; });
    var qs = [], qns = [];
    for (dx = -1; dx <= 1; dx++) {
      xx = x + dx;
      if (xx < 0 || xx >= X) continue;
      var q = new Float32Array(D);
      qns.push(kpWindow(st, xx, W, q));
      qs.push(q);
    }
    var dist = new Float32Array(10);
    for (c = 0; c < 10; c++) dist[c] = 1;
    for (var t = 0; t < 10 && t < T; t++) {
      c = order[t];
      var list = S.protos[c], d1 = Infinity, d2 = Infinity;
      for (var j = 0; j < list.length; j++) {
        var p = list[j];
        if (p.img === excl) continue;
        var d = 1;
        for (a = 0; a < qs.length; a++) { var vv = kpDist(qs[a], qns[a], p, D, W); if (vv < d) d = vv; }
        if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d;
      }
      dist[c] = d1 === Infinity ? 1 : CFG.KNN >= 2 && d2 !== Infinity ? (d1 + d2) / 2 : d1;
    }
    var b1 = 0, b2 = -1;
    for (c = 1; c < 10; c++) if (dist[c] < dist[b1]) b1 = c;
    for (c = 0; c < 10; c++) if (c !== b1 && (b2 < 0 || dist[c] < dist[b2])) b2 = c;
    var margin = (dist[b2] - dist[b1]) / (dist[b2] + 1e-6);
    return { digit: b1, d1: dist[b1], d2: dist[b2], margin: margin, dist: dist };
  }

  function predictInternal(ni, n, excl) {
    var g = geom(), st = kpStrip(ni, g), W = g.W;
    var X = st.SW - W + 1, i, x, c;
    var M = scanMatrix(st, g, excl, X);
    var costs = new Float32Array(n * X);
    for (x = 0; x < X; x++) {
      var any = 1;
      for (c = 0; c < 10; c++) if (M[x * 10 + c] < any) any = M[x * 10 + c];
      for (i = 0; i < n; i++) costs[i * X + x] = any;
    }
    evenPrior(st, g, n, X, costs, CFG.EVEN_W);
    var pos = runDP(st, g, costs, n, X);
    var digits = '', minMargin = Infinity, slots = [], centers = [];
    for (i = 0; i < n; i++) {
      var r = classifySlot(st, g, pos[i], excl, X, M);
      slots.push(r);
      digits += r.digit;
      if (r.margin < minMargin) minMargin = r.margin;
      centers.push(kpLeftToCenter(pos[i], g));
    }
    return { digits: digits, conf: minMargin, slots: slots, centersNI: centers };
  }

  /* ---- confidence calibration: leave-one-image-out predictions on stored images ---- */
  function calibrate() {
    var N = S.imgs.length, from = Math.max(0, N - CFG.N_CAL), recs = [], i, k;
    for (i = from; i < N; i++) {
      var im = S.imgs[i];
      var r = predictInternal(im, im.label.length, im.id);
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
    // smallest threshold whose LOO precision passes a small-sample-safe test
    var tau = Infinity, err = 0;
    for (k = 0; k < use.length; k++) {
      if (!use[k][1]) err++;
      if (use[k][0] < CFG.TAU_MIN) break;
      if ((err + CFG.PRIOR_ERR) / (k + 1 + CFG.PRIOR_ERR) <= 1 - CFG.PREC && (k + 1 === use.length || use[k + 1][0] < use[k][0])) tau = use[k][0];
    }
    if (tau === Infinity) {
      // not enough evidence: fall back to the prior threshold unless LOO shows errors above it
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
      var st = alignImage(im);
      extractProtos(im, st);
    }
    return true;
  }

  function train() {
    if (!S.imgs.length) return;
    if (reestimate()) reextractAll();
    // re-align images that were aligned with a much weaker model
    var total = totalProtos();
    for (var i = 0; i < S.imgs.length; i++) {
      var im = S.imgs[i];
      if (im.alignN < CFG.REALIGN_FRAC * total) {
        removeProtosOf(im.id);
        var st = alignImage(im);
        extractProtos(im, st);
      }
    }
    buildRep();
    calibrate();
  }

  function predict(gray, w, h, n) {
    n = n || 6;
    if (!totalProtos()) return { digits: '', confident: false, conf: 0 };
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
    return JSON.stringify({ v: 1, n: S.imgs.length });
  }

  function debug() {
    return { band: S.band, pitchNI: +S.pitchNI.toFixed(2), W: S.W, tau: +S.tau.toFixed(3), calib: S.calib, nprotos: S.protos.map(function (l) { return l.length; }).join(',') };
  }

  function debugStrip(gray, w, h, n) {
    var ni = kpNormImage(kpInkMap(gray, w, h), w, h), g = geom(), st = kpStrip(ni, g);
    var r = predictInternal(ni, n || 6, -1);
    return { s: st.s, SW: st.SW, HS: CFG.HS, W: g.W, lefts: r.centersNI.map(function (c) { return kpCenterToLeft(c, g); }), digits: r.digits, slots: r.slots };
  }

  function debugCenters() {
    return S.imgs.map(function (im) { var sx = im.w / im.nw; return Array.prototype.map.call(im.centers, function (v) { return v * sx; }); });
  }

  function debugCalib() { return S.lastRecs; }

  // classification with externally given slot centers (original-image px) -> digits (oracle diagnostics)
  function debugClassifyAt(gray, w, h, centersPx) {
    var ni = kpNormImage(kpInkMap(gray, w, h), w, h), g = geom(), st = kpStrip(ni, g), X = st.SW - g.W + 1;
    var M = scanMatrix(st, g, -1, X), d = '';
    for (var i = 0; i < centersPx.length; i++) {
      var x = Math.max(0, Math.min(X - 1, kpCenterToLeft((centersPx[i] * ni.nw) / w, g)));
      d += classifySlot(st, g, x, -1, X, M).digit;
    }
    return d;
  }

  return { debugClassifyAt: debugClassifyAt, debugCalib: debugCalib, learn: learn, train: train, predict: predict, exportJSON: exportJSON, debug: debug, debugCenters: debugCenters, debugStrip: debugStrip };
}

if (typeof module !== 'undefined' && module.exports) module.exports = { createRecognizer: createRecognizer, KP_CFG: KP_CFG, kpInkMap: kpInkMap, kpNormImage: kpNormImage, kpStrip: kpStrip, kpGeom: kpGeom, kpWindow: kpWindow, kpCenterToLeft: kpCenterToLeft, kpMakeProto: kpMakeProto, kpDist: kpDist };
