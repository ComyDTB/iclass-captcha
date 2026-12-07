/*
 * cnn/core.js — shared pieces of the tiny-CNN captcha recognizer (classic script, no Node APIs).
 * Used by recognizer.js (browser) and by the offline training scripts (Node).
 *
 * Pipeline: gray -> local-background "ink" map -> resize to height 32 -> fully-convolutional CNN
 *           -> per-column (stride 4 px) class scores {0..9, background} -> DP picks n columns.
 */
var CNN_ARCH = { H: 32, c1: 8, c2: 16, c3: 32, emb: 64, ncls: 11, kh4: 4, kw4: 3 };

function cnnLayerShapes(a) {
  return [
    { name: 'c1', co: a.c1, fanIn: 1 * 9 },
    { name: 'c2', co: a.c2, fanIn: a.c1 * 9 },
    { name: 'c3', co: a.c3, fanIn: a.c2 * 9 },
    { name: 'c4', co: a.emb, fanIn: a.c3 * a.kh4 * a.kw4 },
    { name: 'c5', co: a.ncls, fanIn: a.emb },
  ];
}

/* ---------------- preprocessing ---------------- */

// ink = |gray - local background| (background = median of a sliding block of columns, full height),
// scaled by the 97th percentile, then resized to height H with area averaging.
function cnnPreprocess(gray, w, h, H) {
  H = H || CNN_ARCH.H;
  var bw = Math.max(4, Math.round(h * 0.5));
  var nb = Math.max(1, Math.ceil(w / bw));
  var hist = new Int32Array(nb * 256);
  var x, y, i, b, k;
  for (y = 0; y < h; y++) {
    for (x = 0; x < w; x++) {
      var v = gray[y * w + x];
      v = v < 0 ? 0 : v > 255 ? 255 : v | 0;
      hist[((x / bw) | 0) * 256 + v]++;
    }
  }
  var med = new Float32Array(nb);
  var acc = new Int32Array(256);
  for (b = 0; b < nb; b++) {
    acc.fill(0);
    var tot = 0;
    for (var bb = Math.max(0, b - 1); bb <= Math.min(nb - 1, b + 1); bb++) {
      for (k = 0; k < 256; k++) acc[k] += hist[bb * 256 + k];
    }
    for (k = 0; k < 256; k++) tot += acc[k];
    var half = tot / 2, c = 0;
    for (k = 0; k < 256; k++) { c += acc[k]; if (c >= half) break; }
    med[b] = k;
  }
  var bgCol = new Float32Array(w);
  for (x = 0; x < w; x++) {
    var fb = (x + 0.5) / bw - 0.5;
    var b0 = Math.floor(fb), t = fb - b0;
    if (b0 < 0) { b0 = 0; t = 0; }
    if (b0 >= nb - 1) { b0 = nb - 1; t = 0; }
    bgCol[x] = b0 + 1 < nb ? med[b0] * (1 - t) + med[b0 + 1] * t : med[b0];
  }
  var ink = new Float32Array(w * h);
  var ih = new Int32Array(256);
  for (y = 0; y < h; y++) {
    for (x = 0; x < w; x++) {
      var d = Math.abs(gray[y * w + x] - bgCol[x]);
      ink[y * w + x] = d;
      ih[d > 255 ? 255 : d | 0]++;
    }
  }
  var target = w * h * 0.97, cc = 0, p97 = 255;
  for (k = 0; k < 256; k++) { cc += ih[k]; if (cc >= target) { p97 = k + 1; break; } }
  var sc = 1 / Math.max(20, p97);
  for (i = 0; i < ink.length; i++) { var q = ink[i] * sc; ink[i] = q > 1 ? 1 : q; }
  var W = Math.max(16, Math.min(256, Math.round((w * H) / h)));
  var tmp = cnnResizeAxis(ink, w, h, W, true);
  var out = cnnResizeAxis(tmp, W, h, H, false);
  return { x: out, W: W, H: H, sx: W / w, sy: H / h };
}

// resize along x (alongX) or y; area averaging when shrinking, linear when enlarging
function cnnResizeAxis(src, w, h, nOut, alongX) {
  var nIn = alongX ? w : h;
  var outW = alongX ? nOut : w, outH = alongX ? h : nOut;
  var out = new Float32Array(outW * outH);
  var f = nIn / nOut;
  for (var o = 0; o < nOut; o++) {
    var idx = [], wt = [];
    if (f > 1) {
      var a = o * f, b = (o + 1) * f;
      for (var s = Math.floor(a); s < Math.ceil(b) && s < nIn; s++) {
        var ov = Math.min(b, s + 1) - Math.max(a, s);
        if (ov > 0) { idx.push(s); wt.push(ov / f); }
      }
    } else {
      var c = (o + 0.5) * f - 0.5;
      var s0 = Math.floor(c), tt = c - s0;
      if (s0 < 0) { s0 = 0; tt = 0; }
      if (s0 >= nIn - 1) { s0 = nIn - 1; tt = 0; }
      idx.push(s0); wt.push(1 - tt);
      if (tt > 0) { idx.push(s0 + 1); wt.push(tt); }
    }
    for (var r = 0; r < (alongX ? h : w); r++) {
      var sum = 0;
      for (var m = 0; m < idx.length; m++) sum += wt[m] * (alongX ? src[r * w + idx[m]] : src[idx[m] * w + r]);
      if (alongX) out[r * outW + o] = sum; else out[o * outW + r] = sum;
    }
  }
  return out;
}

/* ---------------- network forward ---------------- */

function cnnConv3(inp, C, H, W, wts, wo, bias, bo, CO, out) {
  var HW = H * W;
  for (var co = 0; co < CO; co++) {
    var ob = co * HW;
    var bv = bias[bo + co];
    for (var p = 0; p < HW; p++) out[ob + p] = bv;
    for (var ci = 0; ci < C; ci++) {
      var ib = ci * HW;
      var wb = wo + (co * C + ci) * 9;
      for (var ky = 0; ky < 3; ky++) {
        var dy = ky - 1;
        var y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H - 1 : H;
        for (var kx = 0; kx < 3; kx++) {
          var wv = wts[wb + ky * 3 + kx];
          if (wv === 0) continue;
          var dx = kx - 1;
          var x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W - 1 : W;
          for (var y = y0; y < y1; y++) {
            var orow = ob + y * W, irow = ib + (y + dy) * W + dx;
            for (var x = x0; x < x1; x++) out[orow + x] += wv * inp[irow + x];
          }
        }
      }
    }
  }
}

function cnnRelu(a, n) { for (var i = 0; i < n; i++) if (a[i] < 0) a[i] = 0; }

// 2x2 (or 2x1 when px=1) max pool; floor sizes
function cnnPool(inp, C, H, W, py, px, out) {
  var Ho = (H / py) | 0, Wo = (W / px) | 0;
  for (var c = 0; c < C; c++) {
    for (var y = 0; y < Ho; y++) {
      for (var x = 0; x < Wo; x++) {
        var m = -Infinity;
        for (var a = 0; a < py; a++) for (var b = 0; b < px; b++) {
          var v = inp[c * H * W + (y * py + a) * W + x * px + b];
          if (v > m) m = v;
        }
        out[c * Ho * Wo + y * Wo + x] = m;
      }
    }
  }
  return [Ho, Wo];
}

// im2col for 3x3 same-padding conv: X[pos][ci*9+ky*3+kx]
function cnnIm2col3(inp, C, H, W, X) {
  var F = C * 9, HW = H * W;
  for (var y = 0; y < H; y++) {
    for (var x = 0; x < W; x++) {
      var base = (y * W + x) * F;
      for (var ci = 0; ci < C; ci++) {
        var ib = ci * HW, o = base + ci * 9;
        for (var ky = 0; ky < 3; ky++) {
          var yy = y + ky - 1;
          for (var kx = 0; kx < 3; kx++) {
            var xx = x + kx - 1;
            X[o + ky * 3 + kx] = yy >= 0 && yy < H && xx >= 0 && xx < W ? inp[ib + yy * W + xx] : 0;
          }
        }
      }
    }
  }
}

// out[co*NP + p] = act(b[co] + sum_f Wt[co*F+f] * X[p*F+f])   (or out[p*CO+co] when rowMajor)
// blocked 2 positions x 4 output channels (about 2x faster than the naive loop in V8)
function cnnMatmulRelu(X, NP, F, Wt, b, CO, out, rowMajor, relu) {
  var p = 0, co, f, v;
  var CO4 = CO - (CO % 4);
  for (; p < NP; p += 2) {
    var two = p + 1 < NP;
    var xa = p * F, xb = two ? xa + F : xa;
    for (co = 0; co < CO4; co += 4) {
      var w0 = co * F, w1 = w0 + F, w2 = w1 + F, w3 = w2 + F;
      var a0 = 0, a1 = 0, a2 = 0, a3 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      for (f = 0; f < F; f++) {
        var u = X[xa + f], q = X[xb + f];
        var k0 = Wt[w0 + f], k1 = Wt[w1 + f], k2 = Wt[w2 + f], k3 = Wt[w3 + f];
        a0 += k0 * u; a1 += k1 * u; a2 += k2 * u; a3 += k3 * u;
        c0 += k0 * q; c1 += k1 * q; c2 += k2 * q; c3 += k3 * q;
      }
      cnnPut(out, rowMajor, NP, CO, p, co, b[co] + a0, relu); cnnPut(out, rowMajor, NP, CO, p, co + 1, b[co + 1] + a1, relu);
      cnnPut(out, rowMajor, NP, CO, p, co + 2, b[co + 2] + a2, relu); cnnPut(out, rowMajor, NP, CO, p, co + 3, b[co + 3] + a3, relu);
      if (two) {
        cnnPut(out, rowMajor, NP, CO, p + 1, co, b[co] + c0, relu); cnnPut(out, rowMajor, NP, CO, p + 1, co + 1, b[co + 1] + c1, relu);
        cnnPut(out, rowMajor, NP, CO, p + 1, co + 2, b[co + 2] + c2, relu); cnnPut(out, rowMajor, NP, CO, p + 1, co + 3, b[co + 3] + c3, relu);
      }
    }
    for (; co < CO; co++) {
      var wb = co * F, s0 = 0, s1 = 0;
      for (f = 0; f < F; f++) { s0 += Wt[wb + f] * X[xa + f]; s1 += Wt[wb + f] * X[xb + f]; }
      cnnPut(out, rowMajor, NP, CO, p, co, b[co] + s0, relu);
      if (two) cnnPut(out, rowMajor, NP, CO, p + 1, co, b[co] + s1, relu);
    }
  }
}
function cnnPut(out, rowMajor, NP, CO, p, co, v, relu) {
  if (relu && v < 0) v = 0;
  if (rowMajor) out[p * CO + co] = v; else out[co * NP + p] = v;
}

// first layer (1 input channel): all output channels per pixel, ReLU fused
function cnnConv1(x, H, W, Wt, b, CO, out) {
  var HW = H * W;
  for (var y = 0; y < H; y++) {
    for (var xx = 0; xx < W; xx++) {
      var n0 = 0, n1 = 0, n2 = 0, n3 = 0, n4 = x[y * W + xx], n5 = 0, n6 = 0, n7 = 0, n8 = 0;
      var l = xx > 0, r = xx + 1 < W, t = y > 0, d = y + 1 < H;
      if (t) { var rt = (y - 1) * W + xx; n1 = x[rt]; if (l) n0 = x[rt - 1]; if (r) n2 = x[rt + 1]; }
      var rc = y * W + xx; if (l) n3 = x[rc - 1]; if (r) n5 = x[rc + 1];
      if (d) { var rd = (y + 1) * W + xx; n7 = x[rd]; if (l) n6 = x[rd - 1]; if (r) n8 = x[rd + 1]; }
      for (var co = 0; co < CO; co++) {
        var o = co * 9;
        var v = b[co] + Wt[o] * n0 + Wt[o + 1] * n1 + Wt[o + 2] * n2 + Wt[o + 3] * n3 + Wt[o + 4] * n4 + Wt[o + 5] * n5 + Wt[o + 6] * n6 + Wt[o + 7] * n7 + Wt[o + 8] * n8;
        out[co * HW + rc] = v > 0 ? v : 0;
      }
    }
  }
}

// 2x2 max pool (floor sizes)
function cnnPool22(inp, C, H, W, out) {
  var Ho = H >> 1, Wo = W >> 1;
  for (var c = 0; c < C; c++) {
    var ib = c * H * W, ob = c * Ho * Wo;
    for (var y = 0; y < Ho; y++) {
      var r0 = ib + 2 * y * W, r1 = r0 + W, o = ob + y * Wo;
      for (var x = 0; x < Wo; x++) {
        var a = inp[r0 + 2 * x], bb = inp[r0 + 2 * x + 1], cc = inp[r1 + 2 * x], dd = inp[r1 + 2 * x + 1];
        var m = a; if (bb > m) m = bb; if (cc > m) m = cc; if (dd > m) m = dd;
        out[o + x] = m;
      }
    }
  }
}

var cnnBufCache = {};
function cnnBuf(name, n) {
  var b = cnnBufCache[name];
  if (!b || b.length < n) { b = new Float32Array(Math.max(n, 1024)); cnnBufCache[name] = b; }
  return b;
}

// params: { c1: {w, b}, ... } with Float32Array weights laid out [co][fanIn]
// returns { J, emb (J x E: emb[j*E+e]), logits (J x ncls) }. keep=true also returns activations (fresh arrays).
function cnnForward(P, x, W, A, keep) {
  A = A || CNN_ARCH;
  var H = A.H;
  // activation buffers are reused between calls (valid until the next cnnForward call)
  var buf = function (name, n) { return cnnBuf(name, n).subarray(0, n); };
  var a1 = buf('a1', A.c1 * H * W);
  cnnConv1(x, H, W, P.c1.w, P.c1.b, A.c1, a1);
  var H1 = H >> 1, W1 = W >> 1;
  var p1 = buf('p1', A.c1 * H1 * W1);
  cnnPool22(a1, A.c1, H, W, p1);
  var X2 = buf('X2', H1 * W1 * A.c1 * 9);
  cnnIm2col3(p1, A.c1, H1, W1, X2);
  var a2 = buf('a2', A.c2 * H1 * W1);
  cnnMatmulRelu(X2, H1 * W1, A.c1 * 9, P.c2.w, P.c2.b, A.c2, a2, false, true);
  var H2 = H1 >> 1, W2 = W1 >> 1;
  var p2 = buf('p2', A.c2 * H2 * W2);
  cnnPool22(a2, A.c2, H1, W1, p2);
  var X3 = buf('X3', H2 * W2 * A.c2 * 9);
  cnnIm2col3(p2, A.c2, H2, W2, X3);
  var a3 = buf('a3', A.c3 * H2 * W2);
  cnnMatmulRelu(X3, H2 * W2, A.c2 * 9, P.c3.w, P.c3.b, A.c3, a3, false, true);
  var H3 = H2 >> 1;
  var p3 = buf('p3', A.c3 * H3 * W2);
  cnnPool(a3, A.c3, H2, W2, 2, 1, p3);
  // c4: kernel (H3 rows) x (kw4 cols), same padding along x -> im2col X4[j][(c*H3+r)*KW+kx]
  var J = W2, E = A.emb, KW = A.kw4, half = (KW - 1) >> 1, C3 = A.c3;
  var fan4 = C3 * H3 * KW;
  var X4 = buf('X4', J * fan4);
  for (var j = 0; j < J; j++) {
    for (var c = 0; c < C3; c++) {
      for (var r = 0; r < H3; r++) {
        var rowBase = (c * H3 + r) * J, ob = j * fan4 + (c * H3 + r) * KW;
        for (var kx = 0; kx < KW; kx++) {
          var xx = j + kx - half;
          X4[ob + kx] = xx >= 0 && xx < J ? p3[rowBase + xx] : 0;
        }
      }
    }
  }
  var emb = new Float32Array(J * E);
  cnnMatmulRelu(X4, J, fan4, P.c4.w, P.c4.b, E, emb, true, true);
  var NC = A.ncls;
  var logits = new Float32Array(J * NC);
  cnnMatmulRelu(emb, J, E, P.c5.w, P.c5.b, NC, logits, true, false);
  var res = { J: J, emb: emb, logits: logits };
  if (keep) { res.a1 = a1; res.p1 = p1; res.a2 = a2; res.p2 = p2; res.a3 = a3; res.p3 = p3; res.X2 = X2; res.X3 = X3; res.X4 = X4; res.dims = { H: H, W: W, H1: H1, W1: W1, H2: H2, W2: W2, H3: H3 }; }
  return res;
}

function cnnLogSoftmaxRows(z, J, NC) {
  var out = new Float32Array(J * NC);
  for (var j = 0; j < J; j++) {
    var m = -Infinity, k;
    for (k = 0; k < NC; k++) if (z[j * NC + k] > m) m = z[j * NC + k];
    var s = 0;
    for (k = 0; k < NC; k++) s += Math.exp(z[j * NC + k] - m);
    var l = m + Math.log(s);
    for (k = 0; k < NC; k++) out[j * NC + k] = z[j * NC + k] - l;
  }
  return out;
}

/* ---------------- decoding ---------------- */

// choose n columns j1<...<jn (gap in [gmin, gmax]) maximizing sum of score(i, j)
// score: function(i, j) or a Float32Array (J) used for all i
function cnnDP(J, n, gmin, gmax, score) {
  var NEG = -1e30;
  var best = new Float64Array(n * J).fill(NEG);
  var from = new Int32Array(n * J).fill(-1);
  var i, j, jp;
  for (j = 0; j < J; j++) best[j] = score(0, j);
  for (i = 1; i < n; i++) {
    for (j = 0; j < J; j++) {
      var bv = NEG, bj = -1;
      var lo = Math.max(0, j - gmax), hi = j - gmin;
      for (jp = lo; jp <= hi; jp++) {
        var v = best[(i - 1) * J + jp];
        if (v > bv) { bv = v; bj = jp; }
      }
      if (bj >= 0) { best[i * J + j] = bv + score(i, j); from[i * J + j] = bj; }
    }
  }
  var bestEnd = -1, bestVal = NEG;
  for (j = 0; j < J; j++) if (best[(n - 1) * J + j] > bestVal) { bestVal = best[(n - 1) * J + j]; bestEnd = j; }
  if (bestEnd < 0) return null;
  var pos = new Array(n);
  pos[n - 1] = bestEnd;
  for (i = n - 1; i > 0; i--) pos[i - 1] = from[i * J + pos[i]];
  return { pos: pos, score: bestVal };
}

/* ---------------- weight (de)serialization ---------------- */

function cnnB64ToBytes(b64) {
  var s = atob(b64);
  var out = new Uint8Array(s.length);
  for (var i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}
function cnnBytesToB64(bytes) {
  var s = '';
  for (var i = 0; i < bytes.length; i += 8192) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  return btoa(s);
}

// int8 weights with a per-output-channel float32 scale; float32 biases
function cnnPackParams(P, A) {
  var shapes = cnnLayerShapes(A || CNN_ARCH);
  var size = 0, li;
  for (li = 0; li < shapes.length; li++) size += shapes[li].co * 4 * 2 + shapes[li].co * shapes[li].fanIn;
  var buf = new ArrayBuffer(size), dv = new DataView(buf), off = 0;
  for (li = 0; li < shapes.length; li++) {
    var sh = shapes[li], L = P[sh.name];
    for (var co = 0; co < sh.co; co++) {
      var m = 0;
      for (var f = 0; f < sh.fanIn; f++) m = Math.max(m, Math.abs(L.w[co * sh.fanIn + f]));
      var scale = m / 127 || 1e-8;
      dv.setFloat32(off, scale, true); off += 4;
      dv.setFloat32(off, L.b[co], true); off += 4;
      for (f = 0; f < sh.fanIn; f++) { dv.setInt8(off, Math.round(L.w[co * sh.fanIn + f] / scale)); off++; }
    }
  }
  return cnnBytesToB64(new Uint8Array(buf));
}

function cnnUnpackParams(b64, A) {
  var shapes = cnnLayerShapes(A || CNN_ARCH);
  var bytes = cnnB64ToBytes(b64);
  var dv = new DataView(bytes.buffer), off = 0, P = {};
  for (var li = 0; li < shapes.length; li++) {
    var sh = shapes[li];
    var w = new Float32Array(sh.co * sh.fanIn), b = new Float32Array(sh.co);
    for (var co = 0; co < sh.co; co++) {
      var scale = dv.getFloat32(off, true); off += 4;
      b[co] = dv.getFloat32(off, true); off += 4;
      for (var f = 0; f < sh.fanIn; f++) { w[co * sh.fanIn + f] = dv.getInt8(off) * scale; off++; }
    }
    P[sh.name] = { w: w, b: b };
  }
  return P;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    CNN_ARCH: CNN_ARCH, cnnLayerShapes: cnnLayerShapes, cnnPreprocess: cnnPreprocess, cnnResizeAxis: cnnResizeAxis,
    cnnConv3: cnnConv3, cnnPool: cnnPool, cnnIm2col3: cnnIm2col3, cnnConv1: cnnConv1, cnnPool22: cnnPool22, cnnMatmulRelu: cnnMatmulRelu, cnnForward: cnnForward, cnnLogSoftmaxRows: cnnLogSoftmaxRows, cnnDP: cnnDP,
    cnnPackParams: cnnPackParams, cnnUnpackParams: cnnUnpackParams, cnnB64ToBytes: cnnB64ToBytes, cnnBytesToB64: cnnBytesToB64,
  };
}
