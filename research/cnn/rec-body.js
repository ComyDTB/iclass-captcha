/*
 * cnn/rec-body.js — on-device part of the tiny-CNN recognizer (classic script; concatenated after core.js
 * and the pretrained-weights constant CNN_PRETRAINED by build.mjs).
 *
 * v3 "fine-tune": every layer (c1..c5, about 65K weights) is trained on the user's own captchas, starting from the
 * weights pretrained on synthetic digits. Nothing leaves the device.
 * (Measured on hard synthetic styles, research/cnn/ft-eval.mjs: adapting only the head barely moved digit accuracy;
 * training all layers kept improving as answers accumulated. Synthetic only — no real captchas were used.)
 *
 *   learn(gray, w, h, label):  records the prediction made BEFORE training on this captcha (score, right or wrong).
 *                              These "prequential" records are honest (the model had never seen the captcha) and
 *                              decide the confidence threshold. Training itself happens in trainSteps().
 *   trainSteps(items, nNew):   incremental training after new answers: a few small batches, each mixing the newest
 *                              captchas with random older ones (replay), with augmentation (shifts, contrast) and an
 *                              L2 pull toward the pretrained weights. Labels are placed on output columns by forced
 *                              alignment (DP) with the current model.
 *   replaySteps(items, from, count):  rebuild from the pretrained weights (new engine version, import): replays the
 *                              stored captchas in order as if they were answered again — read captcha i first (honest
 *                              calibration record), then train on it with replay of 0..i. Done in chunks; the caller
 *                              saves after every chunk, so leaving the page never loses the progress.
 *   predict():                 forward + DP over columns; confident = score >= calibrated threshold.
 *
 * items: sample-store records { w, h, g: base64 gray bytes, l: label } in chronological order (newest last).
 * Every job is split into small steps (job.step(budgetMs) -> finished?), so a page never freezes.
 */
var CNN_CFG = {
  layers: ['c1', 'c2', 'c3', 'c4', 'c5'], // trained on the device
  lr: 2e-3, // Adam
  beta1: 0.9,
  beta2: 0.999,
  l2sp: 0, // L2 pull toward the pretrained weights (in the gradient); off: it slowed adaptation without helping
  batch: 8, // captchas per update
  newPerBatch: 3, // newest captchas put into each batch of an incremental job
  updatesPerNew: 3, // updates of an incremental job per new captcha
  minUpdates: 3,
  maxUpdates: 12,
  replayUpdatesPerItem: 2, // rebuild: updates per replayed captcha
  bgWeight: 0.5,
  shiftX: 2, // augmentation (pixels of the height-32 image)
  shiftY: 1,
  gain: 0.2,
  gminDefault: 2,
  learnGaps: true,
  calibWindow: 40, // only the latest prequential records: training raises the scores, so old records would make the
                   // threshold too lenient (window 150: 98% right when "sure"; 40: 100%, synthetic test, 3 seeds)
  calibMinN: 12,
  calibMaxErr: 0.05, // allowed Wilson upper bound of the error rate among confident predictions (the brain adds its own 95% check)
  calibZ: 1.0,
  cacheMax: 4000, // preprocessed captchas kept in memory
};

function cnnSoftmaxRow(z, off, NC, out) {
  var m = -Infinity, k;
  for (k = 0; k < NC; k++) if (z[off + k] > m) m = z[off + k];
  var s = 0;
  for (k = 0; k < NC; k++) { out[k] = Math.exp(z[off + k] - m); s += out[k]; }
  for (k = 0; k < NC; k++) out[k] /= s;
}

/* ---- float16 storage of the trained weights (half the size of float32, plenty of precision) ---- */
var cnnF32 = new Float32Array(1), cnnU32 = new Uint32Array(cnnF32.buffer);
function cnnToHalf(v) {
  cnnF32[0] = v;
  var x = cnnU32[0], sign = (x >>> 16) & 0x8000, exp = (x >>> 23) & 0xff, mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  var e = exp - 112;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant = (mant | 0x800000) >> (1 - e);
    return sign | ((mant + 0x1000) >> 13);
  }
  return (sign | (e << 10) | (mant >> 13)) + ((mant >> 12) & 1);
}
function cnnFromHalf(h) {
  var s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 5.960464477539063e-8;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * Math.pow(2, e - 15);
}
function cnnHalfB64(arr) {
  var b = new Uint8Array(arr.length * 2);
  for (var i = 0; i < arr.length; i++) { var h = cnnToHalf(arr[i]); b[2 * i] = h & 255; b[2 * i + 1] = h >> 8; }
  return cnnBytesToB64(b);
}
function cnnHalfFromB64(b64, n) {
  var b = cnnB64ToBytes(b64);
  if (b.length !== n * 2) return null;
  var out = new Float32Array(n);
  for (var i = 0; i < n; i++) out[i] = cnnFromHalf(b[2 * i] | (b[2 * i + 1] << 8));
  return out;
}

/* ---- backward pass (stops below the lowest trained layer) ---- */
// dW[co*F+f] += sum_p dOut[co,p] * X[p*F+f]   (dOut row-major p*CO+co, or channel-major co*NP+p)
function cnnGradW(dOut, X, NP, F, CO, dW, dB, rowMajor) {
  for (var co = 0; co < CO; co++) {
    var wb = co * F, sb = 0;
    for (var p = 0; p < NP; p++) {
      var d = rowMajor ? dOut[p * CO + co] : dOut[co * NP + p];
      if (d === 0) continue;
      sb += d;
      var xb = p * F;
      for (var f = 0; f < F; f++) dW[wb + f] += d * X[xb + f];
    }
    dB[co] += sb;
  }
}
// dX[p*F+f] = sum_co dOut[co,p] * Wt[co*F+f]
function cnnGradX(dOut, Wt, NP, F, CO, dX, rowMajor) {
  for (var p = 0; p < NP; p++) {
    var xb = p * F;
    for (var co = 0; co < CO; co++) {
      var d = rowMajor ? dOut[p * CO + co] : dOut[co * NP + p];
      if (d === 0) continue;
      var wb = co * F;
      for (var f = 0; f < F; f++) dX[xb + f] += d * Wt[wb + f];
    }
  }
}
var cnnBackBufs = {};
function cnnZeros(name, n) {
  var b = cnnBackBufs[name];
  if (!b || b.length < n) { b = new Float32Array(Math.max(n, 1024)); cnnBackBufs[name] = b; }
  var v = b.subarray(0, n);
  v.fill(0);
  return v;
}
// 3x3 im2col transpose: dX (H*W x C*9) -> dIn (C x H x W)
function cnnCol2im3(dX, C, H, W, dIn) {
  var F = C * 9, HW = H * W;
  for (var y = 0; y < H; y++) for (var x = 0; x < W; x++) {
    var base = (y * W + x) * F;
    for (var ci = 0; ci < C; ci++) {
      var ib = ci * HW, o = base + ci * 9;
      for (var ky = 0; ky < 3; ky++) {
        var yy = y + ky - 1;
        if (yy < 0 || yy >= H) continue;
        for (var kx = 0; kx < 3; kx++) {
          var xx = x + kx - 1;
          if (xx >= 0 && xx < W) dIn[ib + yy * W + xx] += dX[o + ky * 3 + kx];
        }
      }
    }
  }
}
// 2x2 max-pool back (to the max of each window), then ReLU mask
function cnnPool22Back(a, C, H, W, dOut, dIn) {
  var Ho = H >> 1, Wo = W >> 1;
  for (var c = 0; c < C; c++) {
    var ib = c * H * W, ob = c * Ho * Wo;
    for (var y = 0; y < Ho; y++) {
      var r0 = ib + 2 * y * W, r1 = r0 + W;
      for (var x = 0; x < Wo; x++) {
        var i0 = r0 + 2 * x, mi = i0, m = a[i0];
        if (a[i0 + 1] > m) { m = a[i0 + 1]; mi = i0 + 1; }
        if (a[r1 + 2 * x] > m) { m = a[r1 + 2 * x]; mi = r1 + 2 * x; }
        if (a[r1 + 2 * x + 1] > m) { mi = r1 + 2 * x + 1; }
        dIn[mi] += dOut[ob + y * Wo + x];
      }
    }
  }
  for (var i = 0; i < C * H * W; i++) if (a[i] <= 0) dIn[i] = 0;
}
// first layer (1 input channel, 3x3, zero padding): weight gradient only
function cnnConv1Back(x, H, W, CO, dOut, dW, dB) {
  var HW = H * W;
  for (var co = 0; co < CO; co++) {
    var ob = co * HW, sb = 0, wb = co * 9;
    for (var p = 0; p < HW; p++) sb += dOut[ob + p];
    dB[co] += sb;
    for (var ky = 0; ky < 3; ky++) {
      var dy = ky - 1, y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H - 1 : H;
      for (var kx = 0; kx < 3; kx++) {
        var dx = kx - 1, x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W - 1 : W, g = 0;
        for (var y = y0; y < y1; y++) {
          var orow = ob + y * W, irow = (y + dy) * W + dx;
          for (var xx = x0; xx < x1; xx++) g += dOut[orow + xx] * x[irow + xx];
        }
        dW[wb + ky * 3 + kx] += g;
      }
    }
  }
}
// F = cnnForward(P, x, W, A, true); dZ = d loss / d logits (J x NC); G = gradient views like P (only trained layers)
function cnnBackwardTop(P, G, F, dZ, A, x) {
  var J = F.J, E = A.emb, NC = A.ncls, KW = A.kw4, half = (KW - 1) >> 1, C3 = A.c3;
  var H2 = F.dims.H2, W2 = F.dims.W2, H3 = F.dims.H3, i, j, c, r, kx;
  cnnGradW(dZ, F.emb, J, E, NC, G.c5.w, G.c5.b, true);
  if (!G.c4) return;
  var dEmb = cnnZeros('dEmb', J * E);
  cnnGradX(dZ, P.c5.w, J, E, NC, dEmb, true);
  for (i = 0; i < dEmb.length; i++) if (F.emb[i] <= 0) dEmb[i] = 0;
  var fan4 = C3 * H3 * KW;
  cnnGradW(dEmb, F.X4, J, fan4, E, G.c4.w, G.c4.b, true);
  if (!G.c3) return;
  var dX4 = cnnZeros('dX4', J * fan4);
  cnnGradX(dEmb, P.c4.w, J, fan4, E, dX4, true);
  var dP3 = cnnZeros('dP3', C3 * H3 * W2);
  for (j = 0; j < J; j++) for (c = 0; c < C3; c++) for (r = 0; r < H3; r++) {
    var rowBase = (c * H3 + r) * J, ob = j * fan4 + (c * H3 + r) * KW;
    for (kx = 0; kx < KW; kx++) { var xx = j + kx - half; if (xx >= 0 && xx < J) dP3[rowBase + xx] += dX4[ob + kx]; }
  }
  // max-pool 2x1 back, then ReLU
  var a3 = F.a3, dA3 = cnnZeros('dA3', a3.length);
  for (c = 0; c < C3; c++) for (var py = 0; py < H3; py++) for (var px = 0; px < W2; px++) {
    var i0 = c * H2 * W2 + 2 * py * W2 + px, i1 = i0 + W2;
    dA3[a3[i1] > a3[i0] ? i1 : i0] += dP3[c * H3 * W2 + py * W2 + px];
  }
  for (i = 0; i < dA3.length; i++) if (a3[i] <= 0) dA3[i] = 0;
  var NP3 = H2 * W2, F3 = A.c2 * 9;
  cnnGradW(dA3, F.X3, NP3, F3, C3, G.c3.w, G.c3.b, false);
  if (!G.c2) return;
  var d = F.dims, dX3 = cnnZeros('dX3', NP3 * F3);
  cnnGradX(dA3, P.c3.w, NP3, F3, C3, dX3, false);
  var dP2 = cnnZeros('dP2', F.p2.length);
  cnnCol2im3(dX3, A.c2, H2, W2, dP2);
  var dA2 = cnnZeros('dA2', F.a2.length);
  cnnPool22Back(F.a2, A.c2, d.H1, d.W1, dP2, dA2);
  var NP2 = d.H1 * d.W1, F2 = A.c1 * 9;
  cnnGradW(dA2, F.X2, NP2, F2, A.c2, G.c2.w, G.c2.b, false);
  if (!G.c1) return;
  var dX2 = cnnZeros('dX2', NP2 * F2);
  cnnGradX(dA2, P.c2.w, NP2, F2, A.c2, dX2, false);
  var dP1 = cnnZeros('dP1', F.p1.length);
  cnnCol2im3(dX2, A.c1, d.H1, d.W1, dP1);
  var dA1 = cnnZeros('dA1', F.a1.length);
  cnnPool22Back(F.a1, A.c1, d.H, d.W, dP1, dA1);
  cnnConv1Back(x, d.H, d.W, A.c1, dA1, G.c1.w, G.c1.b);
}

function cnnRng(seed) {
  var a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    var t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createRecognizer(cfg) {
  cfg = cfg || {};
  var C = {};
  for (var key in CNN_CFG) C[key] = cfg[key] !== undefined ? cfg[key] : CNN_CFG[key];
  var nDefault = cfg.n || 6;
  var A = CNN_PRETRAINED.arch;
  var P = cnnUnpackParams(CNN_PRETRAINED.b64, A);
  var NC = A.ncls, BG = NC - 1;
  var LAYERS = C.layers.filter(function (n) { return P[n]; });
  var P0 = {}, G = {}, M1 = {}, M2 = {};
  LAYERS.forEach(function (n) {
    P0[n] = { w: Float32Array.from(P[n].w), b: Float32Array.from(P[n].b) };
    G[n] = { w: new Float32Array(P[n].w.length), b: new Float32Array(P[n].b.length) };
    M1[n] = { w: new Float32Array(P[n].w.length), b: new Float32Array(P[n].b.length) };
    M2[n] = { w: new Float32Array(P[n].w.length), b: new Float32Array(P[n].b.length) };
  });
  var tuned = false; // weights differ from the pretrained ones
  var adamT = 0;
  var learned = 0, trainedSteps = 0;
  var recs = []; // prequential: { s: score, ok }
  var threshold = Infinity;
  var gmin = C.gminDefault, gmax = 1e9, gaps = [];
  var cache = new Map(); // g -> { x: Float32Array, W, lab }
  var rnd = cnnRng(cfg.seed || 0x5eed);

  function analyze(gray, w, h) {
    var pre = cnnPreprocess(gray, w, h, A.H);
    var F = cnnForward(P, pre.x, pre.W, A, false);
    return { J: F.J, z: F.logits, lp: cnnLogSoftmaxRows(F.logits, F.J, NC) };
  }

  function gapLimits(J, n) {
    var g0 = Math.min(gmin, Math.max(1, Math.floor((J - 1) / Math.max(1, n - 1))));
    return [g0, Math.max(gmax, g0)];
  }

  // best reading: n columns (ordered, gaps within limits) maximizing the sum of best-digit log-probabilities
  function decode(an, n) {
    var J = an.J, lp = an.lp;
    var best = new Float32Array(J), arg = new Int8Array(J);
    for (var j = 0; j < J; j++) {
      var bd = 0;
      for (var k = 1; k < 10; k++) if (lp[j * NC + k] > lp[j * NC + bd]) bd = k;
      best[j] = lp[j * NC + bd];
      arg[j] = bd;
    }
    var g = gapLimits(J, n);
    var sc = function (i, j) { return best[j]; };
    var dp = cnnDP(J, n, g[0], g[1], sc) || cnnDP(J, n, 1, J, sc);
    if (!dp) return { digits: '', pos: [], score: -1e9 };
    var digits = '', minLogit = Infinity, pr = new Float32Array(NC);
    for (var i = 0; i < n; i++) {
      var jj = dp.pos[i];
      digits += arg[jj];
      cnnSoftmaxRow(an.z, jj * NC, NC, pr);
      var p = Math.min(1 - 1e-7, pr[arg[jj]]);
      var lg = Math.log(p / (1 - p));
      if (lg < minLogit) minLogit = lg;
    }
    // a strong digit peak that the DP did not use makes the reading ambiguous
    var leftover = 0;
    for (j = 0; j < J; j++) {
      var near = false;
      for (i = 0; i < n; i++) if (Math.abs(j - dp.pos[i]) < Math.max(1, g[0])) near = true;
      if (!near) { var pe = Math.exp(best[j]); if (pe > leftover) leftover = pe; }
    }
    var lo = Math.min(1 - 1e-7, leftover);
    var score = Math.min(minLogit, -Math.log(lo / (1 - lo) + 1e-12) + 2);
    return { digits: digits, pos: dp.pos, score: score };
  }

  function align(lp, J, lab) {
    var g = gapLimits(J, lab.length);
    var sc = function (i, j) { return lp[j * NC + lab[i]]; };
    var dp = cnnDP(J, lab.length, g[0], g[1], sc) || cnnDP(J, lab.length, 1, J, sc);
    return dp ? dp.pos : null;
  }

  function updateGaps() {
    if (gaps.length < 10 || !C.learnGaps) { gmin = C.gminDefault; gmax = 1e9; return; }
    var s = gaps.slice().sort(function (a, b) { return a - b; });
    var lo = s[Math.floor(s.length * 0.03)], hi = s[Math.floor(s.length * 0.97)];
    gmin = Math.max(1, Math.min(C.gminDefault, lo));
    gmax = hi + 2;
  }

  // threshold = lowest score t such that among records with score >= t the Wilson upper bound of the error rate
  // is <= calibMaxErr
  function thresholdFrom(list) {
    if (list.length < C.calibMinN) return Infinity;
    list = list.slice().sort(function (a, b) { return b.s - a.s; });
    var n = 0, err = 0, bestT = Infinity, z = C.calibZ, z2 = z * z;
    for (var i = 0; i < list.length; i++) {
      n++;
      if (!list[i].ok) err++;
      var ph = err / n;
      var upper = (ph + z2 / (2 * n) + z * Math.sqrt((ph * (1 - ph)) / n + z2 / (4 * n * n))) / (1 + z2 / n);
      if (n >= C.calibMinN && upper <= C.calibMaxErr && (i + 1 >= list.length || list[i + 1].s < list[i].s)) bestT = list[i].s;
    }
    return bestT;
  }
  function addRec(r) {
    r.s = Math.round(r.s * 100) / 100; // kept exactly as saved, so a reload gives the same threshold
    recs.push(r);
    if (recs.length > C.calibWindow) recs.splice(0, recs.length - C.calibWindow);
    threshold = thresholdFrom(recs);
  }

  function parseLabel(label) {
    var t = String(label), out = [];
    for (var i = 0; i < t.length; i++) { var c = t.charCodeAt(i) - 48; if (c < 0 || c > 9) return null; out.push(c); }
    return out;
  }

  // sample-store record -> preprocessed input (cached)
  function prep(it) {
    var hit = cache.get(it.g);
    if (hit) return hit;
    var lab = parseLabel(it.l);
    var w = it.w | 0, h = it.h | 0;
    var bytes = cnnB64ToBytes(String(it.g));
    if (!lab || !lab.length || w < 1 || h < 1 || bytes.length !== w * h) return null;
    var gray = new Float32Array(bytes.length);
    for (var i = 0; i < bytes.length; i++) gray[i] = bytes[i];
    var pre = cnnPreprocess(gray, w, h, A.H);
    var v = { x: pre.x, W: pre.W, lab: lab };
    if (cache.size >= C.cacheMax) cache.delete(cache.keys().next().value);
    cache.set(it.g, v);
    return v;
  }

  var augBuf = null;
  function augment(s) {
    var H = A.H, W = s.W, n = H * W;
    if (!augBuf || augBuf.length < n) augBuf = new Float32Array(Math.max(n, 4096));
    var out = augBuf.subarray(0, n);
    var dx = Math.round((rnd() * 2 - 1) * C.shiftX), dy = Math.round((rnd() * 2 - 1) * C.shiftY);
    var gn = 1 + (rnd() * 2 - 1) * C.gain;
    for (var y = 0; y < H; y++) {
      var sy = y - dy;
      for (var x = 0; x < W; x++) {
        var sx = x - dx, v = 0;
        if (sy >= 0 && sy < H && sx >= 0 && sx < W) { v = s.x[sy * W + sx] * gn; if (v > 1) v = 1; }
        out[y * W + x] = v;
      }
    }
    return out;
  }

  // one captcha: forward, align the label, CE on the columns, backward into G. Returns the loss weight (0 = skipped)
  var dZbuf = null, prBuf = new Float32Array(NC);
  function accumulate(s) {
    var x = augment(s);
    var F = cnnForward(P, x, s.W, A, true);
    var J = F.J;
    var lp = cnnLogSoftmaxRows(F.logits, J, NC);
    var pos = align(lp, J, s.lab);
    if (!pos) return 0;
    for (var i = 1; i < pos.length; i++) gaps.push(pos[i] - pos[i - 1]);
    if (gaps.length > 600) gaps.splice(0, gaps.length - 600);
    if (!dZbuf || dZbuf.length < J * NC) dZbuf = new Float32Array(Math.max(J * NC, 1024));
    var dZ = dZbuf.subarray(0, J * NC);
    dZ.fill(0);
    var cnt = 0;
    for (var j = 0; j < J; j++) {
      var t = -1, near = false;
      for (i = 0; i < pos.length; i++) {
        if (pos[i] === j) t = s.lab[i];
        if (Math.abs(j - pos[i]) < 2) near = true;
      }
      var wgt;
      if (t >= 0) wgt = 1;
      else if (!near) { t = BG; wgt = C.bgWeight; }
      else continue;
      cnnSoftmaxRow(F.logits, j * NC, NC, prBuf);
      for (var k = 0; k < NC; k++) dZ[j * NC + k] = wgt * (prBuf[k] - (k === t ? 1 : 0));
      cnt += wgt;
    }
    if (!cnt) return 0;
    cnnBackwardTop(P, G, F, dZ, A, x);
    return cnt;
  }

  // Adam step on the accumulated gradient (mean over the batch's columns) + L2 pull toward the pretrained weights.
  // Only the second moment is bias-corrected: the first updates of a page are smaller (a built-in warm-up).
  function applyUpdate(cnt) {
    adamT++;
    var b1 = C.beta1, b2 = C.beta2, lr = C.lr, lam = C.l2sp, inv = 1 / cnt;
    var bc2 = 1 - Math.pow(b2, adamT);
    for (var li = 0; li < LAYERS.length; li++) {
      var n = LAYERS[li];
      ['w', 'b'].forEach(function (f) {
        var p = P[n][f], p0 = P0[n][f], g = G[n][f], m = M1[n][f], v = M2[n][f];
        for (var i = 0; i < p.length; i++) {
          var gi = g[i] * inv + lam * (p[i] - p0[i]);
          m[i] = b1 * m[i] + (1 - b1) * gi;
          v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          p[i] -= (lr * m[i]) / (Math.sqrt(v[i] / bc2) + 1e-8);
        }
        g.fill(0);
      });
    }
    tuned = true;
    trainedSteps++;
  }

  function now() { return typeof performance !== 'undefined' ? performance.now() : Date.now(); }

  // after a job: round the trained weights to what is saved (float16), so a reload predicts exactly the same
  function settle() {
    for (var li = 0; li < LAYERS.length; li++) {
      var L = P[LAYERS[li]];
      for (var i = 0; i < L.w.length; i++) L.w[i] = cnnFromHalf(cnnToHalf(L.w[i]));
      for (i = 0; i < L.b.length; i++) L.b[i] = cnnFromHalf(cnnToHalf(L.b[i]));
    }
  }

  /*
   * A job made of "captcha-steps" (one forward + backward each); an Adam update after every `batch` of them.
   * pick() -> preprocessed captcha or null (stop). step(budgetMs) works until the budget is used (at least one
   * captcha-step) and returns true when the job is finished.
   */
  function stepJob(total, pick, onDone) {
    var k = 0, inBatch = 0, cnt = 0, done = false;
    return {
      get total() { return total; },
      get count() { return k; },
      step: function (budgetMs) {
        if (done) return true;
        var t0 = now();
        do {
          if (k >= total) break;
          var s = pick(k);
          k++;
          if (s) { cnt += accumulate(s); inBatch++; }
          if (inBatch >= C.batch || (k >= total && inBatch)) {
            if (cnt > 0) applyUpdate(cnt);
            inBatch = 0;
            cnt = 0;
          }
        } while (now() - t0 < (budgetMs || 0));
        if (k < total) return false;
        updateGaps();
        if (total) settle();
        done = true;
        if (onDone) onDone();
        return true;
      },
    };
  }

  // the usable captchas of a list of store records (null entries dropped)
  function usable(items) {
    var out = [];
    for (var i = 0; i < (items || []).length; i++) if (items[i] && typeof items[i].g === 'string') out.push(items[i]);
    return out;
  }

  /* incremental training after nNew new answers (the last nNew records of items) */
  function trainSteps(items, nNew) {
    var list = usable(items);
    if (!list.length) return stepJob(0, function () { return null; });
    var nn = Math.max(1, Math.min(list.length, nNew | 0 || 1));
    var updates = Math.max(C.minUpdates, Math.min(C.maxUpdates, C.updatesPerNew * nn));
    var perNew = Math.min(C.newPerBatch, nn);
    var newest = list.length - nn;
    return stepJob(updates * C.batch, function (k) {
      var slot = k % C.batch;
      var idx;
      if (slot < perNew) idx = newest + Math.floor(rnd() * nn);
      else idx = Math.floor(rnd() * list.length);
      return prep(list[idx]);
    });
  }

  /*
   * rebuild step: replay items[from .. from+count) in order. For item i: read it with the current weights (calibration
   * record: the model has not been trained on it yet), then `replayUpdatesPerItem` updates on batches of item i plus
   * random earlier items. from === 0 starts again from the pretrained weights.
   */
  function replaySteps(items, from, count) {
    var list = usable(items);
    from = Math.max(0, from | 0);
    if (from === 0) reset();
    var end = Math.min(list.length, from + Math.max(0, count | 0));
    var i = from, inItem = 0, k = 0, inBatch = 0, cnt = 0, done = false;
    var perItem = C.replayUpdatesPerItem * C.batch;
    return {
      total: (end - from) * (perItem + 1),
      get count() { return k; },
      get next() { return i; },
      step: function (budgetMs) {
        if (done) return true;
        var t0 = now();
        do {
          if (i >= end) break;
          var s;
          if (inItem === 0) {
            s = prep(list[i]);
            if (s) {
              var F = cnnForward(P, s.x, s.W, A, false);
              var d = decode({ J: F.J, z: F.logits, lp: cnnLogSoftmaxRows(F.logits, F.J, NC) }, s.lab.length);
              addRec({ s: d.score, ok: d.digits === s.lab.join('') });
              learned++;
            }
            if (!s) { i++; continue; }
          }
          s = prep(list[(inItem % C.batch) === 0 ? i : Math.floor(rnd() * (i + 1))]);
          inItem++;
          k++;
          if (s) { cnt += accumulate(s); inBatch++; }
          if (inBatch >= C.batch) { if (cnt > 0) applyUpdate(cnt); inBatch = 0; cnt = 0; }
          if (inItem >= perItem) { inItem = 0; i++; }
        } while (now() - t0 < (budgetMs || 0));
        if (i < end) return false;
        if (inBatch && cnt > 0) applyUpdate(cnt);
        updateGaps();
        if (tuned) settle();
        done = true;
        return true;
      },
    };
  }

  function reset() {
    LAYERS.forEach(function (n) {
      P[n].w.set(P0[n].w); P[n].b.set(P0[n].b);
      M1[n].w.fill(0); M1[n].b.fill(0); M2[n].w.fill(0); M2[n].b.fill(0);
    });
    adamT = 0;
    tuned = false;
    learned = 0;
    trainedSteps = 0;
    recs = [];
    threshold = Infinity;
    gaps = [];
    gmin = C.gminDefault;
    gmax = 1e9;
  }

  function drive(job) { while (!job.step(Infinity)) { /* keep going */ } }

  return {
    // record what the model reads BEFORE it is trained on this captcha (honest calibration record)
    learn: function (gray, w, h, label) {
      var lab = parseLabel(label);
      if (!lab || !lab.length) return false;
      var d = decode(analyze(gray, w, h), lab.length);
      addRec({ s: d.score, ok: d.digits === String(label) });
      learned++;
      return true;
    },
    trainSteps: trainSteps,
    replaySteps: replaySteps,
    train: function (items, nNew) { drive(trainSteps(items, nNew)); },
    rebuild: function (items) { drive(replaySteps(items, 0, (items || []).length)); },
    size: function () { return learned; },
    predict: function (gray, w, h, n) {
      n = n || nDefault;
      var d = decode(analyze(gray, w, h), n);
      return { digits: d.digits, confident: d.score >= threshold, conf: d.score };
    },
    exportJSON: function () {
      var wts = null;
      if (tuned) {
        wts = {};
        LAYERS.forEach(function (n) { wts[n] = cnnHalfB64(P[n].w) + '.' + cnnHalfB64(P[n].b); });
      }
      return JSON.stringify({
        v: 3, arch: A, layers: LAYERS.join(','), learned: learned, steps: trainedSteps,
        threshold: threshold === Infinity ? null : threshold, gmin: gmin, gmax: gmax === 1e9 ? null : gmax,
        gaps: gaps.slice(-200).join(','),
        recs: recs.map(function (r) { return Math.round(r.s * 100) / 100 + (r.ok ? '' : 'x'); }).join(' '),
        w: wts,
      });
    },
    importJSON: function (str) {
      var o = typeof str === 'string' ? JSON.parse(str) : str;
      if (!o || o.v !== 3 || JSON.stringify(o.arch) !== JSON.stringify(A) || o.layers !== LAYERS.join(',')) return false;
      var loaded = {};
      if (o.w) {
        for (var li = 0; li < LAYERS.length; li++) {
          var n = LAYERS[li], parts = String(o.w[n] || '').split('.');
          var w = cnnHalfFromB64(parts[0] || '', P[n].w.length), b = cnnHalfFromB64(parts[1] || '', P[n].b.length);
          if (!w || !b) return false;
          loaded[n] = { w: w, b: b };
        }
        LAYERS.forEach(function (n) { P[n].w.set(loaded[n].w); P[n].b.set(loaded[n].b); });
        tuned = true;
      }
      learned = o.learned | 0;
      trainedSteps = o.steps | 0;
      gmin = typeof o.gmin === 'number' ? o.gmin : C.gminDefault;
      gmax = typeof o.gmax === 'number' ? o.gmax : 1e9;
      gaps = String(o.gaps || '').split(',').filter(Boolean).map(Number).filter(function (v) { return v > 0; });
      recs = String(o.recs || '').split(' ').filter(Boolean).map(function (t) { return { s: parseFloat(t), ok: t.slice(-1) !== 'x' }; });
      threshold = thresholdFrom(recs);
      return true;
    },
    _debug: function () { return { threshold: threshold, gmin: gmin, gmax: gmax, learned: learned, recs: recs, steps: trainedSteps, tuned: tuned }; },
  };
}
