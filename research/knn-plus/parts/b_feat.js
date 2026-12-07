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

