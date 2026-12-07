/*
 * segment/recognizer.js -- robust localisation of the N digits of a numeric captcha + a kNN classifier on top.
 * Classic script (no import/export), no Node APIs; module.exports only when available.
 * (v0 skeleton; see later versions for details)
 */

var SEG = {
  OPEN_LEN: 5, // vertical opening length used for the localisation map (kills thin, flat interference lines)
  EXT_TAU: 0.12, // max-subarray threshold for the text extent, relative to the 90th percentile column mass
  CUT_RANGE: 0.42, // interior cut may move +-this*pitch from the even split
  CUT_PRIOR: 0.6, // weight of (deviation/pitch)^2 against valley depth
  CUT_PAIR: 1.0, // weight of ((spacing - pitch)/pitch)^2 between neighbouring cuts
  WIN_W: 1.2, // crop width in pitches
  WIN_H: 1.15, // crop height in glyph heights
  LINES: false, // remove long thin interference lines
  LINE_ON: 0.15, // ridge (thin horizontal-ish ink) threshold
  LINE_SLOPE: 1.0, // max |slope| of a line (px per column)
  LINE_INK: 0.2, // verification: ink level that counts as "on the line"
  LINE_GAP: 4, // verification: cost of an off column (gain of an on column is 1)
  LINE_MIN_LEN: 0.3, // verification: contiguous run >= this fraction of the width
  LINE_MIN_ON: 0.5, // verification: fraction of the run that is thin ridge ink
  LINE_CONS: 0.8, // verification: fraction of those with the line's own intensity
  LINE_MAX: 12,
  LINE_TRIES: 24,
};

function quantile(arr, q) {
  var s = Float32Array.from(arr).sort();
  var i = Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))));
  return s[i];
}

// ---------- ink map: polarity, background plane, noise floor, contrast ----------
function solve3(A, b) {
  // A 3x3 symmetric (array of 9), b length 3 -> x (Cramer)
  var a = A[0], bb = A[1], c = A[2], d = A[3], e = A[4], f = A[5], g = A[6], hh = A[7], i = A[8];
  var det = a * (e * i - f * hh) - bb * (d * i - f * g) + c * (d * hh - e * g);
  if (Math.abs(det) < 1e-9) return [b[0] / (a || 1), 0, 0];
  var x0 = (b[0] * (e * i - f * hh) - bb * (b[1] * i - f * b[2]) + c * (b[1] * hh - e * b[2])) / det;
  var x1 = (a * (b[1] * i - f * b[2]) - b[0] * (d * i - f * g) + c * (d * b[2] - b[1] * g)) / det;
  var x2 = (a * (e * b[2] - b[1] * hh) - bb * (d * b[2] - b[1] * g) + b[0] * (d * hh - e * g)) / det;
  return [x0, x1, x2];
}

function inkMap(gray, w, h) {
  var N = w * h;
  var sorted = Float32Array.from(gray).sort();
  var med = sorted[N >> 1];
  var lo = sorted[Math.floor(N * 0.02)];
  var hi = sorted[Math.floor(N * 0.98)];
  var dark = med - lo >= hi - med; // ink darker than background?
  var v = new Float32Array(N);
  for (var p = 0; p < N; p++) v[p] = dark ? med - gray[p] : gray[p] - med;
  // robust background plane on v (ink is positive, background around 0)
  var plane = [0, 0, 0];
  var r = new Float32Array(N);
  var sigma = 0;
  for (var it = 0; it < 3; it++) {
    for (var y = 0, k = 0; y < h; y++) for (var x = 0; x < w; x++, k++) r[k] = v[k] - (plane[0] + plane[1] * x + plane[2] * y);
    // noise from the background side of the residuals
    var neg = [];
    for (k = 0; k < N; k++) if (r[k] <= 0) neg.push(-r[k]);
    sigma = neg.length ? 1.4826 * quantile(neg, 0.5) : 4;
    if (sigma < 1) sigma = 1;
    if (it === 2) break;
    var thr = 2.5 * sigma;
    var S = [0, 0, 0, 0, 0, 0, 0, 0, 0], B = [0, 0, 0];
    for (y = 0, k = 0; y < h; y++) {
      for (x = 0; x < w; x++, k++) {
        if (r[k] > thr) continue;
        var xs = x / w - 0.5, ys = y / h - 0.5, val = v[k];
        S[0] += 1; S[1] += xs; S[2] += ys; S[4] += xs * xs; S[5] += xs * ys; S[8] += ys * ys;
        B[0] += val; B[1] += val * xs; B[2] += val * ys;
      }
    }
    S[3] = S[1]; S[6] = S[2]; S[7] = S[5];
    var sol = solve3(S, B);
    // convert from normalised coords to pixel coords
    plane = [sol[0] - sol[1] * 0.5 - sol[2] * 0.5, sol[1] / w, sol[2] / h];
  }
  // 3x3 binomial smoothing of the residual
  var sm = new Float32Array(N);
  var tmp = new Float32Array(N);
  for (y = 0; y < h; y++) {
    var row = y * w;
    for (x = 0; x < w; x++) {
      var l = x > 0 ? r[row + x - 1] : r[row + x], rr = x < w - 1 ? r[row + x + 1] : r[row + x];
      tmp[row + x] = (l + 2 * r[row + x] + rr) * 0.25;
    }
  }
  for (y = 0; y < h; y++) {
    var up = y > 0 ? y - 1 : y, dn = y < h - 1 ? y + 1 : y;
    for (x = 0; x < w; x++) sm[y * w + x] = (tmp[up * w + x] + 2 * tmp[y * w + x] + tmp[dn * w + x]) * 0.25;
  }
  var sigS = sigma * 0.45;
  var t0 = 3 * sigS;
  var scale = quantile(sm, 0.98);
  if (scale < t0 + 20) scale = t0 + 20;
  var ink = new Float32Array(N);
  var inv = 1 / (scale - t0);
  for (p = 0; p < N; p++) {
    var q = (sm[p] - t0) * inv;
    ink[p] = q <= 0 ? 0 : q >= 1 ? 1 : q;
  }
  return { ink: ink, w: w, h: h, dark: dark, sigma: sigma, scale: scale };
}

// vertical grey-level opening with a 1xL element: keeps only ink that belongs to vertical runs >= L
function vOpen(ink, w, h, L) {
  var N = w * h;
  var er = new Float32Array(N);
  var out = new Float32Array(N);
  var x, y, k, m;
  for (x = 0; x < w; x++) {
    for (y = 0; y + L <= h; y++) {
      m = 1;
      for (k = 0; k < L; k++) { var vv = ink[(y + k) * w + x]; if (vv < m) m = vv; }
      er[y * w + x] = m; // erosion result stored at the top of the run
    }
  }
  for (x = 0; x < w; x++) {
    for (y = 0; y < h; y++) {
      m = 0;
      for (k = 0; k < L; k++) { var yy = y - k; if (yy >= 0 && yy + L <= h) { var e = er[yy * w + x]; if (e > m) m = e; } }
      out[y * w + x] = m;
    }
  }
  return out;
}

// maximum-sum interval of (a[i] - tau); returns [start, endExclusive]
function maxSubarray(a, tau) {
  var best = -Infinity, bs = 0, be = a.length, cur = 0, cs = 0;
  for (var i = 0; i < a.length; i++) {
    if (cur <= 0) { cur = 0; cs = i; }
    cur += a[i] - tau;
    if (cur > best) { best = cur; bs = cs; be = i + 1; }
  }
  if (!(best > 0)) return [0, a.length];
  return [bs, be];
}

function smooth3(a) {
  var n = a.length, o = new Float32Array(n);
  for (var i = 0; i < n; i++) o[i] = (a[i > 0 ? i - 1 : i] + 2 * a[i] + a[i < n - 1 ? i + 1 : i]) * 0.25;
  return o;
}

// ---------- interference curves ----------
// Long thin curves (straight lines, sine waves) that cross many digits. Found one at a time as the best
// "local seam": a left-to-right path y(x) (|dy| <= LINE_STEP per column) maximising the sum of (ridge - tau),
// where ridge = how much a pixel stands out from the pixels d rows above/below (thin, roughly horizontal ink).
// Accepted only if it spans >= LINE_MIN_LEN of the width (digits are much narrower). Removal clips the thin band
// around the path to the ink level just outside it, so digit strokes crossing the curve survive.
function ridgeMap(ink, w, h, d, out) {
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      var a = y - d >= 0 ? ink[(y - d) * w + x] : 0;
      var b = y + d < h ? ink[(y + d) * w + x] : 0;
      var r = ink[y * w + x] - (a > b ? a : b);
      out[y * w + x] = r > 0 ? r : 0;
    }
  }
  return out;
}

// Straight interference lines: Hough voting with the ridge map (thin, roughly horizontal ink), then every
// peak is VERIFIED along the image: the best contiguous run of (ridge on ? ridge - tau : -gap) must span
// >= LINE_MIN_LEN of the width and be mostly on ink (one digit is far narrower; a chain of digit bars has gaps).
// Removal clips the thin band around the line to the ink level just outside it, so crossing strokes survive.
function clipBand(ink, w, h, x, yf, d) {
  var yc = Math.round(yf);
  if (yc < 0 || yc >= h) return 0;
  // snap to the local ink maximum
  var best = yc;
  for (var dy = -1; dy <= 1; dy++) { var yy = yc + dy; if (yy >= 0 && yy < h && ink[yy * w + x] > ink[best * w + x]) best = yy; }
  yc = best;
  var ya = yc, yb = yc, floor = 0.08;
  while (ya - 1 >= 0 && yc - (ya - 1) <= d && ink[(ya - 1) * w + x] <= ink[ya * w + x] + 0.03 && ink[(ya - 1) * w + x] > floor) ya--;
  while (yb + 1 < h && (yb + 1) - yc <= d && ink[(yb + 1) * w + x] <= ink[yb * w + x] + 0.03 && ink[(yb + 1) * w + x] > floor) yb++;
  var outA = ya - 1 >= 0 ? ink[(ya - 1) * w + x] : 0;
  var outB = yb + 1 < h ? ink[(yb + 1) * w + x] : 0;
  var lim = outA < outB ? outA : outB;
  var rem = 0;
  for (var y = ya; y <= yb; y++) { var k = y * w + x; if (ink[k] > lim) { rem += ink[k] - lim; ink[k] = lim; } }
  return rem;
}

function removeLines(ink0, w, h, n) {
  var ink = Float32Array.from(ink0);
  var N = w * h;
  var d = Math.max(3, Math.round(h / 11));
  var ridge = ridgeMap(ink, w, h, d, new Float32Array(N));
  var onT = SEG.LINE_ON;
  var kMax = SEG.LINE_SLOPE;
  var dk = 1.5 / w; // slope step: <= 1.5 px drift across the image
  var NK = 2 * Math.ceil(kMax / dk) + 1;
  var kOff = (NK - 1) >> 1;
  var cMin = -Math.ceil(kMax * w) - 2, NC = h + 2 * Math.ceil(kMax * w) + 5;
  var acc = new Float32Array(NK * NC);
  var x, y, ki;
  for (y = 0; y < h; y++) {
    for (x = 0; x < w; x++) {
      var r = ridge[y * w + x];
      if (r < onT) continue;
      for (ki = 0; ki < NK; ki++) {
        var c = Math.round(y - (ki - kOff) * dk * x) - cMin;
        acc[ki * NC + c] += r;
      }
    }
  }
  var minLen = Math.max(8, Math.round(SEG.LINE_MIN_LEN * w));
  var minVotes = minLen * 0.25;
  var lines = [];
  for (var it = 0; it < SEG.LINE_TRIES && lines.length < SEG.LINE_MAX; it++) {
    var bi = 0;
    for (var i = 1; i < acc.length; i++) if (acc[i] > acc[bi]) bi = i;
    if (acc[bi] < minVotes) break;
    var bk = (bi / NC) | 0, bc = (bi % NC) + cMin;
    var slope = (bk - kOff) * dk;
    // suppress the neighbourhood of this peak
    for (var a = Math.max(0, bk - 3); a <= Math.min(NK - 1, bk + 3); a++) {
      for (var cc = Math.max(0, bi % NC - 3); cc <= Math.min(NC - 1, (bi % NC) + 3); cc++) acc[a * NC + cc] = 0;
    }
    // verify along the line on the CURRENT maps: ink must be continuous (a real line has ink in the gaps
    // between digits; a chain of aligned digit bars does not), and mostly thin (ridge) where it is alone
    var cur = 0, cs = 0, best = 0, bs = -1, be = -1;
    for (x = 0; x < w; x++) {
      var yf = bc + slope * x, y0f = Math.floor(yf), v = 0;
      for (var yy = y0f; yy <= y0f + 1; yy++) if (yy >= 0 && yy < h && ink[yy * w + x] > v) v = ink[yy * w + x];
      if (cur <= 0) { cur = 0; cs = x; }
      cur += v >= SEG.LINE_INK ? 1 : -SEG.LINE_GAP;
      if (cur > best) { best = cur; bs = cs; be = x; }
    }
    if (bs < 0 || be - bs + 1 < minLen) continue;
    // thin + constant intensity where the line is alone (a chain of digit bars and line pieces is not)
    var solo = [];
    for (x = bs; x <= be; x++) {
      y0f = Math.floor(bc + slope * x);
      var rv = 0, iv = 0;
      for (yy = y0f - 1; yy <= y0f + 2; yy++) if (yy >= 0 && yy < h) { if (ridge[yy * w + x] > rv) rv = ridge[yy * w + x]; if (ink[yy * w + x] > iv) iv = ink[yy * w + x]; }
      if (rv >= onT) solo.push(iv);
    }
    if (solo.length < SEG.LINE_MIN_ON * (be - bs + 1)) continue;
    solo.sort(function (p1, p2) { return p1 - p2; });
    var med = solo[solo.length >> 1], cons = 0;
    for (i = 0; i < solo.length; i++) if (Math.abs(solo[i] - med) <= 0.3 * med + 0.06) cons++;
    if (SEG.DEBUG) console.log('cand', bc, slope.toFixed(2), bs, be, 'solo', solo.length, 'med', med.toFixed(2), 'cons', cons, solo.map(function (q) { return q.toFixed(1); }).join(','));
    if (cons < SEG.LINE_CONS * solo.length) continue;
    for (x = bs; x <= be; x++) clipBand(ink, w, h, x, bc + slope * x, d);
    lines.push({ c: bc, k: slope, x0: bs, x1: be });
    // refresh the ridge map near the removed line
    ridgeMap(ink, w, h, d, ridge);
  }
  return { ink: ink, paths: lines };
}

// ---------- localisation ----------
function segment(gray, w, h, n) {
  var im = inkMap(gray, w, h);
  var ink = im.ink;
  var paths = [];
  if (SEG.LINES) { var rl = removeLines(ink, w, h, n); ink = rl.ink; paths = rl.paths; }
  var op = vOpen(ink, w, h, Math.max(3, Math.min(SEG.OPEN_LEN, Math.round(h / 7))));
  var x, y;
  // vertical band
  var rowP = new Float32Array(h);
  for (y = 0; y < h; y++) { var s = 0; for (x = 0; x < w; x++) s += op[y * w + x]; rowP[y] = s; }
  var rq = quantile(rowP, 0.9);
  var band = maxSubarray(smooth3(rowP), 0.12 * rq);
  var y0 = band[0], y1 = band[1];
  if (y1 - y0 < h * 0.3) { y0 = 0; y1 = h; }
  // column profile inside the band
  var colP = new Float32Array(w);
  for (x = 0; x < w; x++) { s = 0; for (y = y0; y < y1; y++) s += op[y * w + x]; colP[x] = s; }
  var colS = smooth3(colP);
  var cq = quantile(colS, 0.9);
  var ext = maxSubarray(colS, SEG.EXT_TAU * cq);
  var L = ext[0], R = ext[1];
  if (R - L < w * 0.25) { L = 0; R = w; }
  var P = (R - L) / n;
  // DP over interior cuts
  var cuts = [L];
  if (n > 1) {
    var ref = cq > 0 ? cq : 1;
    var rng = Math.max(1, Math.round(SEG.CUT_RANGE * P));
    var cand = [], cost = [], back = [];
    for (var i = 1; i < n; i++) {
      var e = L + i * P;
      var cs = [], cc = [];
      for (var xx = Math.round(e) - rng; xx <= Math.round(e) + rng; xx++) {
        if (xx <= L || xx >= R) continue;
        var dv = (xx - e) / P;
        cs.push(xx);
        cc.push(colS[xx] / ref + SEG.CUT_PRIOR * dv * dv);
      }
      if (!cs.length) { cs.push(Math.round(e)); cc.push(0); }
      cand.push(cs); cost.push(cc); back.push(new Int32Array(cs.length));
    }
    for (i = 1; i < n - 1; i++) {
      var prevC = cand[i - 1], prevV = cost[i - 1], cur = cand[i], curV = cost[i];
      for (var a = 0; a < cur.length; a++) {
        var bestV = Infinity, bestJ = 0;
        for (var j = 0; j < prevC.length; j++) {
          var sp = cur[a] - prevC[j];
          if (sp <= 0) continue;
          var dd = (sp - P) / P;
          var tv = prevV[j] + SEG.CUT_PAIR * dd * dd;
          if (tv < bestV) { bestV = tv; bestJ = j; }
        }
        curV[a] += bestV === Infinity ? 1e6 : bestV;
        back[i][a] = bestJ;
      }
    }
    var last = n - 2, bi = 0;
    for (a = 1; a < cost[last].length; a++) if (cost[last][a] < cost[last][bi]) bi = a;
    var picks = new Array(n - 1);
    for (i = last; i >= 0; i--) { picks[i] = cand[i][bi]; bi = back[i][bi]; }
    for (i = 0; i < n - 1; i++) cuts.push(picks[i]);
  }
  cuts.push(R);
  // per-slot refinement: column centroid inside the slot, vertical extent inside the slot
  var slots = [];
  var heights = [];
  for (i = 0; i < n; i++) {
    var xa = cuts[i], xb = Math.max(cuts[i + 1], xa + 1);
    var m = 0, mx = 0;
    var rp = new Float32Array(h);
    for (x = xa; x < xb; x++) {
      for (y = y0; y < y1; y++) { var v = op[y * w + x]; m += v; mx += v * x; }
      for (y = 0; y < h; y++) rp[y] += op[y * w + x];
    }
    var cx = m > 0 ? mx / m + 0.5 : (xa + xb) / 2;
    var rq2 = quantile(rp, 0.9);
    var vb = maxSubarray(smooth3(rp), 0.15 * rq2);
    var ya = vb[0], yb = vb[1];
    if (yb - ya < (y1 - y0) * 0.35) { ya = y0; yb = y1; }
    heights.push(yb - ya);
    slots.push({ x0: xa, x1: xb, cx: cx, y0: ya, y1: yb, cy: (ya + yb) / 2 });
  }
  var hs = heights.slice().sort(function (p1, p2) { return p1 - p2; });
  var Hg = hs[hs.length >> 1];
  return { ink: ink, raw: im.ink, paths: paths, op: op, w: w, h: h, slots: slots, pitch: P, gh: Hg, band: [y0, y1], ext: [L, R], dark: im.dark };
}

// area-average crop of a (cx,cy)-centred window to outW x outH, values 0..1
function cropSlot(ink, w, h, cx, cy, winW, winH, outW, outH) {
  var out = new Float32Array(outW * outH);
  var x0 = cx - winW / 2, y0 = cy - winH / 2;
  for (var fy = 0; fy < outH; fy++) {
    var ya = Math.floor(y0 + (fy * winH) / outH);
    var yb = Math.max(ya + 1, Math.floor(y0 + ((fy + 1) * winH) / outH));
    for (var fx = 0; fx < outW; fx++) {
      var xa = Math.floor(x0 + (fx * winW) / outW);
      var xb = Math.max(xa + 1, Math.floor(x0 + ((fx + 1) * winW) / outW));
      var sum = 0, cnt = 0;
      for (var y = ya; y < yb; y++) {
        for (var x = xa; x < xb; x++) {
          cnt++;
          if (x >= 0 && x < w && y >= 0 && y < h) sum += ink[y * w + x];
        }
      }
      out[fy * outW + fx] = cnt ? sum / cnt : 0;
    }
  }
  return out;
}

function slotImagesFromSeg(sg, outW, outH) {
  var res = [];
  var winH = SEG.WIN_H * sg.gh;
  var winW = SEG.WIN_W * sg.pitch;
  for (var i = 0; i < sg.slots.length; i++) {
    var s = sg.slots[i];
    res.push(cropSlot(sg.ink, sg.w, sg.h, s.cx, s.cy, winW, winH, outW, outH));
  }
  return res;
}

/** extractSlots(gray, w, h, n, outW, outH) -> n Float32Array(outW*outH), ink 0..1 (1 = ink), digit centred */
function extractSlots(gray, w, h, n, outW, outH) {
  return slotImagesFromSeg(segment(gray, w, h, n), outW || 16, outH || 20);
}

// ---------- classifier: shifted-cosine kNN (adapted from src/local-ocr.js) ----------
var CLS = { FW: 16, FH: 20, SHIFT: 2, SHIFT_Y: 2, K: 2, CAP: 50, DUP: 0.03, MARGIN: 0.08, MAX_DIST: 0.55 };

function createKnn() {
  var FW = CLS.FW, FH = CLS.FH, S = CLS.SHIFT, SY = CLS.SHIFT_Y;
  var PW = FW + 2 * S, PH = FH + 2 * SY;
  var protos = [];
  for (var c = 0; c < 10; c++) protos.push([]);

  function toBytes(f) { var b = new Uint8Array(f.length); for (var i = 0; i < f.length; i++) b[i] = Math.round(f[i] * 255); return b; }
  function prepProto(f) {
    var pad = new Float32Array(PW * PH);
    for (var y = 0; y < FH; y++) for (var x = 0; x < FW; x++) pad[(y + SY) * PW + x + S] = f[y * FW + x];
    var norms = new Float32Array((2 * SY + 1) * (2 * S + 1));
    var k = 0;
    for (var sy = -SY; sy <= SY; sy++) for (var s = -S; s <= S; s++, k++) {
      var nb = 0;
      for (y = 0; y < FH; y++) { var rb = (y - sy + SY) * PW + (S - s); for (x = 0; x < FW; x++) nb += pad[rb + x] * pad[rb + x]; }
      norms[k] = nb;
    }
    return { f: f, pad: pad, norms: norms };
  }
  function prepQuery(f) { var a = Float32Array.from(f), na = 0; for (var i = 0; i < a.length; i++) na += a[i] * a[i]; return { a: a, na: na }; }
  function protoDist(q, p) {
    if (!q.na) return 1;
    var a = q.a, pad = p.pad, best = 1, k = 0;
    for (var sy = -SY; sy <= SY; sy++) for (var s = -S; s <= S; s++, k++) {
      var nb = p.norms[k];
      if (!nb) continue;
      var dot = 0;
      for (var y = 0; y < FH; y++) { var ra = y * FW, rb = (y - sy + SY) * PW + (S - s); for (var x = 0; x < FW; x++) dot += a[ra + x] * pad[rb + x]; }
      var d = 1 - dot / Math.sqrt(q.na * nb);
      if (d < best) best = d;
    }
    return best;
  }
  function plainDist(a, b) {
    var dot = 0, na = 0, nb = 0;
    for (var i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return na && nb ? 1 - dot / Math.sqrt(na * nb) : 1;
  }
  function addProto(c, f) {
    var list = protos[c], q = prepQuery(f), nearest = 1;
    for (var i = 0; i < list.length; i++) nearest = Math.min(nearest, protoDist(q, list[i]));
    if (nearest < CLS.DUP) return;
    var entry = prepProto(f);
    if (list.length < CLS.CAP) { list.push(entry); return; }
    var worst = 0, worstD = 2;
    for (i = 0; i < list.length; i++) {
      var nn = 2;
      for (var j = 0; j < list.length; j++) if (j !== i) nn = Math.min(nn, plainDist(list[i].f, list[j].f));
      if (nn < worstD) { worstD = nn; worst = i; }
    }
    list[worst] = entry;
  }
  function classify(f) {
    var q = prepQuery(f), D = [];
    for (var c = 0; c < 10; c++) {
      var d1 = Infinity, d2 = Infinity, list = protos[c];
      for (var i = 0; i < list.length; i++) {
        var d = protoDist(q, list[i]);
        if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d;
      }
      D.push(CLS.K >= 2 && d2 !== Infinity ? (d1 + d2) / 2 : d1);
    }
    var b1 = -1, b2 = -1;
    for (c = 0; c < 10; c++) {
      if (D[c] === Infinity) continue;
      if (b1 < 0 || D[c] < D[b1]) { b2 = b1; b1 = c; } else if (b2 < 0 || D[c] < D[b2]) b2 = c;
    }
    if (b1 < 0) return { digit: '?', dist: 1, margin: 0, usable: false };
    var margin = b2 < 0 ? 0 : (D[b2] - D[b1]) / (D[b2] + 1e-6);
    return { digit: String(b1), dist: D[b1], margin: margin, usable: D[b1] <= CLS.MAX_DIST && margin >= CLS.MARGIN };
  }
  return { add: addProto, classify: classify, protos: protos, toBytes: toBytes };
}

function createRecognizer(opts) {
  opts = opts || {};
  var FW = CLS.FW, FH = CLS.FH;
  var knn = createKnn();
  var trained = 0;
  return {
    learn: function (gray, w, h, label) {
      label = String(label);
      if (!/^[0-9]+$/.test(label)) return false;
      var sl = extractSlots(gray, w, h, label.length, FW, FH);
      for (var i = 0; i < sl.length; i++) knn.add(Number(label[i]), sl[i]);
      trained++;
      return true;
    },
    predict: function (gray, w, h, n) {
      var sl = extractSlots(gray, w, h, n || 6, FW, FH);
      var res = sl.map(knn.classify);
      var minM = Infinity;
      for (var i = 0; i < res.length; i++) minM = Math.min(minM, res[i].margin);
      return { digits: res.map(function (r) { return r.digit; }).join(''), confident: res.every(function (r) { return r.usable; }), conf: minM };
    },
    exportJSON: function () {
      return JSON.stringify({ v: 1, trained: trained, protos: knn.protos.map(function (l) { return l.map(function (p) { return Array.prototype.slice.call(knn.toBytes(p.f)); }); }) });
    },
  };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { createRecognizer: createRecognizer, createKnn: createKnn, extractSlots: extractSlots, segment: segment, inkMap: inkMap, removeLines: removeLines, cropSlot: cropSlot, SEG: SEG, CLS: CLS };
}
