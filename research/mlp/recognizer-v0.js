/*
 * MLP digit recognizer (research/mlp) — classic script, no imports, no Node APIs.
 *
 * Pipeline
 *   1. gray -> "ink" map (per-column background median, auto polarity, soft noise threshold, robust scale)
 *   2. text extent (x0..x1, y0..y1) from a 2x2-min-filtered ink profile (thin interference lines fade out)
 *   3. "strip": the text band (plus 10% margin) resampled to SH rows, same scale horizontally (aspect kept)
 *   4. sliding windows (width WIN x pitch, pitch = text width / n) -> small MLP with 11 outputs
 *      (digits 0-9 + "not centred on a digit")
 *   5. dynamic programming picks n window centres (spacing + position prior); forced alignment with the
 *      known label is used at train time to find where each digit really is
 *   6. on-device SGD with augmentation (shift/scale/rotate/shear/gain/noise/extra lines); warm-started
 *      from the previous weights (and from embedded pretrained weights if present)
 */

var MLPR_CFG = {
  SH: 24, // strip height
  BAND: 20, // rows of the strip that hold the text band (rest is margin)
  FW: 16, // network input width
  FH: 20, // network input height (== BAND)
  WIN: 1.3, // window width / pitch
  HIDDEN: [192, 96],
  NOUT: 11,
  STEP_DIV: 6, // candidate step = pitch / STEP_DIV
  EXT: 0.6, // candidates extend this many pitches beyond the even-split range
  PRIOR: 2.0, // position prior strength (per slot, in nats per pitch^2)
  GAP_MIN: 0.5,
  GAP_MAX: 1.6,
  MAX_SAMPLES: 250,
  CONF_P: 0.9,
  STEPS_MIN: 300,
  STEPS_MAX: 900,
  STEPS_PER: 4,
  BATCH: 16,
  GARB: 0.3, // fraction of 'not centred' training windows
  SMOOTH: 0.05, // label smoothing
  LR: 0.05, // from-scratch learning rate
  LR_FT: 0.01, // fine-tuning learning rate (pretrained start)
  WD: 1e-4,
  WD_REF: 1e-3, // pull toward pretrained weights while fine-tuning
  USE_PRETRAINED: 1,
  ALIGN: 1,
};

/* ---------------- small utils ---------------- */

function mlprRng(seed) {
  var a = seed | 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    var t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function mlprQuantile(arr, q) {
  var s = Float32Array.from(arr).sort();
  if (!s.length) return 0;
  var i = Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))));
  return s[i];
}

/* ---------------- preprocessing ---------------- */

function mlprInk(gray, w, h) {
  var n = w * h;
  var col = new Float32Array(h);
  var bgc = new Float32Array(w);
  for (var x = 0; x < w; x++) {
    for (var y = 0; y < h; y++) col[y] = gray[y * w + x];
    col.sort();
    bgc[x] = col[h >> 1];
  }
  var bg = new Float32Array(w);
  for (var x2 = 0; x2 < w; x2++) {
    var s = 0, c = 0;
    for (var k = -3; k <= 3; k++) {
      var xx = x2 + k;
      if (xx >= 0 && xx < w) { s += bgc[xx]; c++; }
    }
    bg[x2] = s / c;
  }
  var dev = new Float32Array(n);
  for (var p = 0; p < n; p++) dev[p] = gray[p] - bg[p % w];
  // noise level from horizontally adjacent differences (robust even when most pixels are ink/lines)
  var ad = new Float32Array(h * (w - 1));
  var q = 0;
  for (var yy = 0; yy < h; yy++) for (var xq = 0; xq < w - 1; xq++) ad[q++] = Math.abs(gray[yy * w + xq + 1] - gray[yy * w + xq]);
  var sigma = mlprQuantile(ad, 0.5) / 0.954;
  var T = Math.max(6, 2 * sigma);
  var neg = 0, pos = 0;
  for (var p2 = 0; p2 < n; p2++) {
    var d = dev[p2];
    if (d > T) pos += d - T;
    else if (d < -T) neg += -d - T;
  }
  var sign = neg >= pos ? -1 : 1;
  var raw = new Float32Array(n);
  var posVals = [];
  for (var p3 = 0; p3 < n; p3++) {
    var v = sign * dev[p3] - T;
    if (v > 0) { raw[p3] = v; posVals.push(v); }
  }
  var scale = Math.max(20, posVals.length ? mlprQuantile(posVals, 0.9) : 20);
  for (var p4 = 0; p4 < n; p4++) raw[p4] = raw[p4] >= scale ? 1 : raw[p4] / scale;
  return raw;
}

function mlprMin2(ink, w, h) {
  var out = new Float32Array(w * h);
  for (var y = 0; y < h - 1; y++) {
    for (var x = 0; x < w - 1; x++) {
      var p = y * w + x;
      var a = ink[p], b = ink[p + 1], c = ink[p + w], d = ink[p + w + 1];
      out[p] = Math.min(a, b, c, d);
    }
  }
  return out;
}

function mlprSpan(ink, w, h, alongX) {
  var len = alongX ? w : h;
  var prof = new Float32Array(len);
  for (var y = 0; y < h; y++) for (var x = 0; x < w; x++) prof[alongX ? x : y] += ink[y * w + x];
  var sm = new Float32Array(len);
  for (var i = 0; i < len; i++) sm[i] = (prof[Math.max(0, i - 1)] + prof[i] + prof[Math.min(len - 1, i + 1)]) / 3;
  var ref = mlprQuantile(sm, 0.9);
  if (!(ref > 0)) return [0, len];
  var th = ref * 0.2;
  var a = 0;
  while (a < len && sm[a] < th) a++;
  var b = len - 1;
  while (b > a && sm[b] < th) b--;
  if (b - a + 1 < len * (alongX ? 0.3 : 0.25)) return [0, len];
  return [Math.max(0, a - 1), Math.min(len, b + 2)];
}

// area resample of src (w x h) region [sx0, sx0+sw) x [sy0, sy0+sh) to (W x H); outside = 0
function mlprResample(src, w, h, sx0, sy0, sw, sh, W, H) {
  function weights(start, size, outN, srcN) {
    var list = [];
    var f = size / outN;
    for (var o = 0; o < outN; o++) {
      var a = start + o * f, b = a + f;
      var ws = [];
      var i0 = Math.floor(a), i1 = Math.ceil(b);
      for (var i = i0; i < i1; i++) {
        var ov = Math.min(b, i + 1) - Math.max(a, i);
        if (ov > 0 && i >= 0 && i < srcN) ws.push(i, ov / f);
      }
      list.push(ws);
    }
    return list;
  }
  var wy = weights(sy0, sh, H, h);
  var wx = weights(sx0, sw, W, w);
  var tmp = new Float32Array(H * w);
  for (var Y = 0; Y < H; Y++) {
    var ly = wy[Y];
    for (var k = 0; k < ly.length; k += 2) {
      var row = ly[k] * w, wt = ly[k + 1];
      for (var x = 0; x < w; x++) tmp[Y * w + x] += wt * src[row + x];
    }
  }
  var out = new Float32Array(W * H);
  for (var X = 0; X < W; X++) {
    var lx = wx[X];
    for (var Y2 = 0; Y2 < H; Y2++) {
      var s = 0;
      for (var k2 = 0; k2 < lx.length; k2 += 2) s += lx[k2 + 1] * tmp[Y2 * w + lx[k2]];
      out[Y2 * W + X] = s;
    }
  }
  return out;
}

/** gray -> { s: Uint8Array(W*SH), W, x0, x1 } (x0/x1 = text extent in strip px) */
function mlprStrip(gray, w, h) {
  var C = MLPR_CFG;
  var ink = mlprInk(gray, w, h);
  var thick = mlprMin2(ink, w, h);
  var tIn = 0, tTh = 0;
  for (var q = 0; q < ink.length; q++) { tIn += ink[q]; tTh += thick[q]; }
  if (tTh < 0.15 * tIn) thick = ink; // very thin strokes: the min filter would erase the text itself
  var sx = mlprSpan(thick, w, h, true);
  var sy = mlprSpan(thick, w, h, false);
  var H = Math.max(4, sy[1] - sy[0]);
  var m = H * ((C.SH - C.BAND) / 2 / C.BAND);
  var top = sy[0] - m, srcH = H + 2 * m;
  var sc = C.SH / srcH;
  var W = Math.max(8, Math.round(w * sc));
  var f = mlprResample(ink, w, h, 0, top, W / sc, srcH, W, C.SH);
  var s = new Uint8Array(W * C.SH);
  for (var i = 0; i < s.length; i++) s[i] = Math.max(0, Math.min(255, Math.round(f[i] * 255)));
  return { s: s, W: W, x0: sx[0] * sc, x1: sx[1] * sc, sc: sc, top: top };
}

/* ---------------- windows ---------------- */

// plain window (no augmentation) centred at c, width winW, into out (FH*FW floats 0..1)
function mlprWindow(st, c, winW, out) {
  var C = MLPR_CFG;
  var FW = C.FW, FH = C.FH, W = st.W, s = st.s;
  var r0 = (C.SH - C.BAND) >> 1;
  var f = winW / FW;
  for (var fx = 0; fx < FW; fx++) {
    var x = c + (fx + 0.5 - FW / 2) * f - 0.5;
    var xi = Math.floor(x), t = x - xi;
    var wa = xi >= 0 && xi < W ? (1 - t) / 255 : 0;
    var wb = xi + 1 >= 0 && xi + 1 < W ? t / 255 : 0;
    for (var fy = 0; fy < FH; fy++) {
      var row = (r0 + fy) * W;
      out[fy * FW + fx] = (wa ? wa * s[row + xi] : 0) + (wb ? wb * s[row + xi + 1] : 0);
    }
  }
}

// augmented window for training
function mlprAugWindow(st, c, winW, rnd, out, aug) {
  var C = MLPR_CFG;
  var FW = C.FW, FH = C.FH, W = st.W, SH = C.SH, s = st.s;
  var ang = (rnd() - 0.5) * 2 * aug.rot;
  var sh = (rnd() - 0.5) * 2 * aug.shear;
  var scx = (winW * (1 + (rnd() - 0.5) * 2 * aug.scale)) / FW;
  var scy = (C.BAND * (1 + (rnd() - 0.5) * 2 * aug.scale)) / FH;
  var cx = c + (rnd() - 0.5) * 2 * aug.shift * winW;
  var cy = SH / 2 + (rnd() - 0.5) * 2 * aug.shiftY * C.BAND;
  var ca = Math.cos(ang), sa = Math.sin(ang);
  var gain = 1 + (rnd() - 0.5) * 2 * aug.gain;
  for (var fy = 0; fy < FH; fy++) {
    var v = (fy + 0.5 - FH / 2) * scy;
    for (var fx = 0; fx < FW; fx++) {
      var u = (fx + 0.5 - FW / 2) * scx;
      var px = cx + u * ca - v * sa + sh * v - 0.5;
      var py = cy + u * sa + v * ca - 0.5;
      var xi = Math.floor(px), yi = Math.floor(py);
      var tx = px - xi, ty = py - yi;
      var val = 0;
      if (yi >= 0 && yi < SH) {
        var r = yi * W;
        if (xi >= 0 && xi < W) val += (1 - tx) * (1 - ty) * s[r + xi];
        if (xi + 1 >= 0 && xi + 1 < W) val += tx * (1 - ty) * s[r + xi + 1];
      }
      if (yi + 1 >= 0 && yi + 1 < SH) {
        var r2 = (yi + 1) * W;
        if (xi >= 0 && xi < W) val += (1 - tx) * ty * s[r2 + xi];
        if (xi + 1 >= 0 && xi + 1 < W) val += tx * ty * s[r2 + xi + 1];
      }
      out[fy * FW + fx] = (val / 255) * gain;
    }
  }
  // extra thin random line
  if (rnd() < aug.line) {
    var y0 = rnd() * FH, y1 = rnd() * FH, lum = 0.3 + rnd() * 0.6;
    for (var fx2 = 0; fx2 < FW; fx2++) {
      var yy = y0 + ((y1 - y0) * fx2) / (FW - 1);
      var yi2 = Math.floor(yy), t2 = yy - yi2;
      if (yi2 >= 0 && yi2 < FH) out[yi2 * FW + fx2] = Math.max(out[yi2 * FW + fx2], lum * (1 - t2));
      if (yi2 + 1 >= 0 && yi2 + 1 < FH) out[(yi2 + 1) * FW + fx2] = Math.max(out[(yi2 + 1) * FW + fx2], lum * t2);
    }
  }
  if (aug.noise > 0) {
    for (var i = 0; i < FW * FH; i++) {
      var nv = out[i] + (rnd() + rnd() - 1) * aug.noise;
      out[i] = nv < 0 ? 0 : nv > 1.2 ? 1.2 : nv;
    }
  }
}

/* ---------------- network (generic MLP, ReLU hidden, softmax out) ---------------- */
// weights stored input-major: W[l][i * nout + j]  (lets forward skip zero inputs)

function mlprNetCreate(sizes, rnd) {
  var net = { sizes: sizes.slice(), W: [], b: [] };
  for (var l = 0; l + 1 < sizes.length; l++) {
    var nin = sizes[l], nout = sizes[l + 1];
    var W = new Float32Array(nin * nout);
    if (rnd) {
      var sd = Math.sqrt((l + 2 < sizes.length ? 2 : 1) / nin);
      for (var i = 0; i < W.length; i++) W[i] = (rnd() + rnd() + rnd() + rnd() - 2) * 1.732 * sd;
    }
    net.W.push(W);
    net.b.push(new Float32Array(nout));
  }
  return net;
}

function mlprNetClone(net) {
  return { sizes: net.sizes.slice(), W: net.W.map(function (a) { return Float32Array.from(a); }), b: net.b.map(function (a) { return Float32Array.from(a); }) };
}

function mlprActs(net) {
  return net.sizes.map(function (n) { return new Float32Array(n); });
}

// acts[0] must hold the input; fills acts[1..L]; last = softmax probabilities
function mlprForward(net, acts) {
  var L = net.W.length;
  for (var l = 0; l < L; l++) {
    var a = acts[l], z = acts[l + 1], W = net.W[l];
    var nin = a.length, nout = z.length;
    z.set(net.b[l]);
    for (var i = 0; i < nin; i++) {
      var ai = a[i];
      if (ai === 0) continue;
      var off = i * nout;
      for (var j = 0; j < nout; j++) z[j] += ai * W[off + j];
    }
    if (l + 1 < L) {
      for (var j2 = 0; j2 < nout; j2++) if (z[j2] < 0) z[j2] = 0;
    } else {
      var mx = -Infinity;
      for (var k = 0; k < nout; k++) if (z[k] > mx) mx = z[k];
      var sum = 0;
      for (var k2 = 0; k2 < nout; k2++) { z[k2] = Math.exp(z[k2] - mx); sum += z[k2]; }
      for (var k3 = 0; k3 < nout; k3++) z[k3] /= sum;
    }
  }
  return acts[L];
}

function mlprTrainer(net) {
  var tr = { gW: [], gb: [], vW: [], vb: [], acts: mlprActs(net), d: mlprActs(net), n: 0, ref: null };
  for (var l = 0; l < net.W.length; l++) {
    tr.gW.push(new Float32Array(net.W[l].length));
    tr.gb.push(new Float32Array(net.b[l].length));
    tr.vW.push(new Float32Array(net.W[l].length));
    tr.vb.push(new Float32Array(net.b[l].length));
  }
  return tr;
}

// x already copied into tr.acts[0]; accumulate cross-entropy gradient for class y (label smoothing eps)
function mlprAccum(net, tr, y, eps) {
  var L = net.W.length, acts = tr.acts, d = tr.d;
  var out = mlprForward(net, acts);
  var nout = out.length;
  var loss = -Math.log(out[y] + 1e-9);
  var dl = d[L];
  for (var k = 0; k < nout; k++) dl[k] = out[k] - (k === y ? 1 - eps : eps / (nout - 1));
  for (var l = L - 1; l >= 0; l--) {
    var a = acts[l], dz = d[l + 1], W = net.W[l], gW = tr.gW[l], gb = tr.gb[l];
    var nin = a.length, no = dz.length;
    for (var j = 0; j < no; j++) gb[j] += dz[j];
    var da = l > 0 ? d[l] : null;
    for (var i = 0; i < nin; i++) {
      var ai = a[i];
      if (ai === 0) { if (da) da[i] = 0; continue; }
      var off = i * no, s = 0;
      for (var j2 = 0; j2 < no; j2++) {
        gW[off + j2] += ai * dz[j2];
        s += W[off + j2] * dz[j2];
      }
      if (da) da[i] = s; // relu': a>0 here (hidden acts are >= 0; zero skipped)
    }
  }
  tr.n++;
  return loss;
}

// SGD momentum step; weight decay pulls toward tr.ref (pretrained weights) if set, else toward 0
function mlprStep(net, tr, lr, mom, wd) {
  if (!tr.n) return;
  var inv = 1 / tr.n;
  for (var l = 0; l < net.W.length; l++) {
    var W = net.W[l], g = tr.gW[l], v = tr.vW[l], R = tr.ref ? tr.ref.W[l] : null;
    for (var i = 0; i < W.length; i++) {
      var gi = g[i] * inv + wd * (R ? W[i] - R[i] : W[i]);
      v[i] = mom * v[i] - lr * gi;
      W[i] += v[i];
      g[i] = 0;
    }
    var B = net.b[l], gb = tr.gb[l], vb = tr.vb[l];
    for (var j = 0; j < B.length; j++) {
      vb[j] = mom * vb[j] - lr * gb[j] * inv;
      B[j] += vb[j];
      gb[j] = 0;
    }
  }
  tr.n = 0;
}

/* ---------------- decoding ---------------- */

// score n window centres with DP; label (Int8Array) = forced alignment, else free decoding
function mlprDecode(net, st, n, label, acts) {
  var C = MLPR_CFG;
  acts = acts || mlprActs(net);
  var pitch = Math.max(2, (st.x1 - st.x0) / n);
  var winW = C.WIN * pitch;
  var step = Math.max(0.75, pitch / C.STEP_DIV);
  var a = st.x0 + 0.5 * pitch - C.EXT * pitch, b = st.x1 - 0.5 * pitch + C.EXT * pitch;
  var nc = Math.max(n, Math.floor((b - a) / step) + 1);
  var cs = new Float64Array(nc);
  for (var j = 0; j < nc; j++) cs[j] = a + j * step;
  var nout = net.sizes[net.sizes.length - 1];
  var P = new Float32Array(nc * nout);
  for (var j2 = 0; j2 < nc; j2++) {
    mlprWindow(st, cs[j2], winW, acts[0]);
    P.set(mlprForward(net, acts), j2 * nout);
  }
  var NEG = -1e30;
  var best = new Float64Array(n * nc).fill(NEG);
  var from = new Int32Array(n * nc).fill(-1);
  var gmin = C.GAP_MIN * pitch, gmax = C.GAP_MAX * pitch;
  for (var i = 0; i < n; i++) {
    var e = st.x0 + (i + 0.5) * pitch;
    for (var j3 = 0; j3 < nc; j3++) {
      var pr;
      if (label) pr = P[j3 * nout + label[i]];
      else {
        pr = 0;
        for (var k = 0; k < 10; k++) if (P[j3 * nout + k] > pr) pr = P[j3 * nout + k];
      }
      var dz = (cs[j3] - e) / pitch;
      var sc = Math.log(pr + 1e-4) - C.PRIOR * dz * dz;
      if (i === 0) { best[j3] = sc; continue; }
      var bb = NEG, bf = -1;
      for (var j4 = 0; j4 < j3; j4++) {
        var g = cs[j3] - cs[j4];
        if (g < gmin || g > gmax) continue;
        var v = best[(i - 1) * nc + j4];
        if (v > bb) { bb = v; bf = j4; }
      }
      if (bf >= 0) { best[i * nc + j3] = bb + sc; from[i * nc + j3] = bf; }
    }
  }
  var bj = -1, bv = NEG;
  for (var j5 = 0; j5 < nc; j5++) if (best[(n - 1) * nc + j5] > bv) { bv = best[(n - 1) * nc + j5]; bj = j5; }
  var centers = new Float64Array(n), probs = new Float32Array(n * nout), idx = new Int32Array(n);
  if (bj < 0) {
    for (var i2 = 0; i2 < n; i2++) {
      centers[i2] = st.x0 + (i2 + 0.5) * pitch;
      mlprWindow(st, centers[i2], winW, acts[0]);
      probs.set(mlprForward(net, acts), i2 * nout);
      idx[i2] = -1;
    }
    return { centers: centers, probs: probs, pitch: pitch, idx: idx, P: P, nc: nc };
  }
  for (var i3 = n - 1; i3 >= 0; i3--) {
    centers[i3] = cs[bj];
    idx[i3] = bj;
    probs.set(P.subarray(bj * nout, bj * nout + nout), i3 * nout);
    bj = from[i3 * nc + bj];
  }
  return { centers: centers, probs: probs, pitch: pitch, idx: idx, P: P, nc: nc };
}

/* ---------------- persistence helpers ---------------- */

function mlprB64(bytes) {
  var s = '';
  for (var i = 0; i < bytes.length; i += 8192) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  return btoa(s);
}
function mlprUnB64(b64) {
  var s = atob(b64);
  var out = new Uint8Array(s.length);
  for (var i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}
function mlprPack4(u8) {
  var out = new Uint8Array((u8.length + 1) >> 1);
  for (var i = 0; i < u8.length; i++) {
    var q = Math.min(15, Math.round(u8[i] / 17));
    out[i >> 1] |= i & 1 ? q << 4 : q;
  }
  return out;
}
function mlprUnpack4(p, len) {
  var out = new Uint8Array(len);
  for (var i = 0; i < len; i++) out[i] = ((i & 1 ? p[i >> 1] >> 4 : p[i >> 1]) & 15) * 17;
  return out;
}
function mlprNetArrays(net) {
  var arrs = [];
  for (var l = 0; l < net.W.length; l++) arrs.push(net.W[l], net.b[l]);
  return arrs;
}
// quantise all arrays to int (bits = 8 or 16) with a per-array scale -> { sizes, bits, s: [scales], d: base64 }
function mlprPackNet(net, bits) {
  var arrs = mlprNetArrays(net);
  var total = 0;
  for (var a = 0; a < arrs.length; a++) total += arrs[a].length;
  var buf = bits === 8 ? new Int8Array(total) : new Int16Array(total);
  var lim = bits === 8 ? 127 : 32767, scales = [], o = 0;
  for (var a2 = 0; a2 < arrs.length; a2++) {
    var A = arrs[a2], mx = 0;
    for (var i = 0; i < A.length; i++) mx = Math.max(mx, Math.abs(A[i]));
    var sc = mx > 0 ? mx / lim : 1;
    scales.push(sc);
    for (var i2 = 0; i2 < A.length; i2++) buf[o++] = Math.round(A[i2] / sc);
  }
  return { sizes: net.sizes, bits: bits, s: scales, d: mlprB64(new Uint8Array(buf.buffer)) };
}
function mlprUnpackNet(obj) {
  var net = mlprNetCreate(obj.sizes, null);
  var bytes = mlprUnB64(obj.d);
  var buf = obj.bits === 8 ? new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length) : new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length >> 1);
  var arrs = mlprNetArrays(net), o = 0;
  for (var a = 0; a < arrs.length; a++) {
    var A = arrs[a], sc = obj.s[a];
    for (var i = 0; i < A.length; i++) A[i] = buf[o++] * sc;
  }
  return net;
}

/* ---------------- embedded pretrained weights (generated by research/mlp/pretrain.mjs) ---------------- */
/*PRETRAINED_BEGIN*/
var MLPR_PRETRAINED = null;
/*PRETRAINED_END*/

/* ---------------- recognizer ---------------- */

var MLPR_AUG = { rot: 0.1, shear: 0.15, scale: 0.1, shift: 0.08, shiftY: 0.06, gain: 0.2, noise: 0.06, line: 0.3 };

function createRecognizer(opts) {
  var C = MLPR_CFG;
  var nDefault = (opts && opts.n) || 6;
  var rnd = mlprRng(12345);
  var samples = []; // {st, label: Int8Array, centers: Float64Array|null}
  var base = null; // pretrained net (never modified)
  if (C.USE_PRETRAINED && MLPR_PRETRAINED) base = mlprUnpackNet(MLPR_PRETRAINED);
  var net = base ? mlprNetClone(base) : null;
  var tr = null;
  var tuned = 0; // number of SGD steps done on user samples

  function ensureNet() {
    if (!net) net = mlprNetCreate([C.FW * C.FH].concat(C.HIDDEN, [C.NOUT]), rnd);
    if (!tr) {
      tr = mlprTrainer(net);
      tr.ref = base;
    }
  }

  function learn(gray, w, h, label) {
    var text = String(label);
    if (!/^[0-9]+$/.test(text)) return false;
    var st = mlprStrip(gray, w, h);
    var lab = new Int8Array(text.length);
    for (var i = 0; i < text.length; i++) lab[i] = text.charCodeAt(i) - 48;
    samples.push({ st: st, label: lab, centers: null });
    if (samples.length > C.MAX_SAMPLES) samples.shift();
    return true;
  }

  function evenCenters(s) {
    var n = s.label.length, p = (s.st.x1 - s.st.x0) / n, c = new Float64Array(n);
    for (var i = 0; i < n; i++) c[i] = s.st.x0 + (i + 0.5) * p;
    return c;
  }

  function align(useNet) {
    var acts = useNet ? mlprActs(net) : null;
    for (var i = 0; i < samples.length; i++) {
      var s = samples[i];
      s.centers = useNet && C.ALIGN ? mlprDecode(net, s.st, s.label.length, s.label, acts).centers : evenCenters(s);
    }
  }

  function sgd(steps, lr0) {
    var x = tr.acts[0];
    var B = C.BATCH;
    for (var t = 0; t < steps; t++) {
      var lr = lr0 * 0.5 * (1 + Math.cos((Math.PI * t) / steps));
      for (var b = 0; b < B; b++) {
        var s = samples[Math.floor(rnd() * samples.length)];
        var n = s.label.length;
        var pitch = (s.st.x1 - s.st.x0) / n;
        var winW = C.WIN * pitch;
        var cls, c;
        if (rnd() < C.GARB) {
          cls = 10;
          var k = Math.floor(rnd() * (n + 1));
          if (k === 0) c = s.centers[0] - (0.85 + 0.3 * rnd()) * pitch;
          else if (k === n) c = s.centers[n - 1] + (0.85 + 0.3 * rnd()) * pitch;
          else c = 0.5 * (s.centers[k - 1] + s.centers[k]) + (rnd() - 0.5) * 0.15 * pitch;
        } else {
          var i = Math.floor(rnd() * n);
          cls = s.label[i];
          c = s.centers[i];
        }
        mlprAugWindow(s.st, c, winW, rnd, x, MLPR_AUG);
        mlprAccum(net, tr, cls, C.SMOOTH);
      }
      mlprStep(net, tr, lr, 0.9, base ? C.WD_REF : C.WD);
    }
    tuned += steps;
  }

  function train() {
    if (!samples.length) return;
    ensureNet();
    var N = samples.length;
    var steps = Math.min(C.STEPS_MAX, Math.max(C.STEPS_MIN, Math.round(N * C.STEPS_PER)));
    if (!base && !tuned) {
      // from scratch: bootstrap on evenly split slots first
      align(false);
      sgd(steps, C.LR);
    }
    align(true);
    sgd(steps, base ? C.LR_FT : C.LR * 0.6);
  }

  function predict(gray, w, h, n) {
    n = n || nDefault;
    if (!net) return { digits: '', confident: false, conf: 0 };
    var st = mlprStrip(gray, w, h);
    var r = mlprDecode(net, st, n, null);
    var digits = '', minP = 1, prod = 1;
    for (var i = 0; i < n; i++) {
      var bk = 0, bp = -1;
      for (var k = 0; k < 10; k++) {
        var pk = r.probs[i * C.NOUT + k];
        if (pk > bp) { bp = pk; bk = k; }
      }
      digits += bk;
      if (bp < minP) minP = bp;
      prod *= bp;
    }
    return { digits: digits, confident: minP >= C.CONF_P, conf: prod };
  }

  function exportJSON() {
    var ss = samples.map(function (s) {
      return { l: Array.prototype.join.call(s.label, ''), W: s.st.W, x0: +s.st.x0.toFixed(2), x1: +s.st.x1.toFixed(2), s: mlprB64(mlprPack4(s.st.s)) };
    });
    var o = { v: 2, tuned: tuned, samples: ss };
    if (net && tuned) o.net = mlprPackNet(net, 16);
    return JSON.stringify(o);
  }

  function importJSON(text) {
    try {
      var o = JSON.parse(text);
      if (!o || o.v !== 2) return false;
      samples = (o.samples || []).map(function (q) {
        var lab = new Int8Array(q.l.length);
        for (var i = 0; i < q.l.length; i++) lab[i] = q.l.charCodeAt(i) - 48;
        return { st: { s: mlprUnpack4(mlprUnB64(q.s), q.W * C.SH), W: q.W, x0: q.x0, x1: q.x1 }, label: lab, centers: null };
      });
      if (o.net) {
        net = mlprUnpackNet(o.net);
        tr = null;
        tuned = o.tuned || 1;
      }
      return true;
    } catch (e) {
      return false;
    }
  }

  if (opts && opts.json) importJSON(opts.json);

  return { learn: learn, train: train, predict: predict, exportJSON: exportJSON, importJSON: importJSON };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    createRecognizer: createRecognizer,
    MLPR_CFG: MLPR_CFG, MLPR_AUG: MLPR_AUG,
    mlprStrip: mlprStrip, mlprInk: mlprInk, mlprWindow: mlprWindow, mlprAugWindow: mlprAugWindow,
    mlprNetCreate: mlprNetCreate, mlprNetClone: mlprNetClone, mlprActs: mlprActs, mlprForward: mlprForward,
    mlprTrainer: mlprTrainer, mlprAccum: mlprAccum, mlprStep: mlprStep, mlprDecode: mlprDecode,
    mlprPackNet: mlprPackNet, mlprUnpackNet: mlprUnpackNet, mlprRng: mlprRng,
    setPretrained: function (p) { MLPR_PRETRAINED = p; },
  };
}
