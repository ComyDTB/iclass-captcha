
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
