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
  CUT_PAIR: 2.0, // weight of ((spacing - pitch)/pitch)^2 between neighbouring cuts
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
  WIN_WMAX: 0, // cap of the crop width relative to its height (0 = off)
  TAPER_A: 0.4, // crop taper start (pitches from the slot centre)
  TAPER_B: 0.7, // crop taper end (0 = off)
  PROF_MIX: 1, // column profile map = mix * ink + (1 - mix) * vertically opened ink
  CY_MIX: 0, // per-slot vertical extent map = mix * ink + (1 - mix) * opened ink
  CY_TAU: 0.15, // per-slot vertical extent threshold (relative to the 90th percentile row mass)
  MS_ITERS: 1, // mean-shift refinement of the slot centres (0 = off)
  MS_R: 0.6, // mean-shift kernel radius (pitches)
  MS_A: 1, // step size
  EXT_OP: 1, // text extent from the opened map even when PROF_MIX > 0
  CX_MIX: 1, // same for the per-slot centroid
  REF: 0, // recognition-guided refinement of the slot centres (needs templates)
  REF_RX: 0.35, // search range in pitches
  REF_STEP: 0.07, // search step in pitches (>= 1 px)
  REF_RY: 2, // vertical search range (px)
  REF_W: 1, // weight of the template similarity
  REF_PX: 0.15, // prior on the horizontal move ((dx/pitch)^2)
  REF_PY: 0.5, // prior on the vertical move ((dy/glyph height)^2)
  REF_SP: 0.1, // prior on the change of spacing between neighbours
  REF_MIN: 2, // samples a class needs before its template is used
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
  var op0 = vOpen(ink, w, h, Math.max(3, Math.min(SEG.OPEN_LEN, Math.round(h / 7))));
  var x, y, N = w * h;
  var op = op0;
  if (SEG.PROF_MIX > 0) { op = new Float32Array(N); for (x = 0; x < N; x++) op[x] = SEG.PROF_MIX * ink[x] + (1 - SEG.PROF_MIX) * op0[x]; }
  var cm = op0;
  if (SEG.CX_MIX > 0) { cm = new Float32Array(N); for (x = 0; x < N; x++) cm[x] = SEG.CX_MIX * ink[x] + (1 - SEG.CX_MIX) * op0[x]; }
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
  var ext;
  if (SEG.EXT_OP) {
    var colE = new Float32Array(w);
    for (x = 0; x < w; x++) { s = 0; for (y = y0; y < y1; y++) s += op0[y * w + x]; colE[x] = s; }
    colE = smooth3(colE);
    ext = maxSubarray(colE, SEG.EXT_TAU * quantile(colE, 0.9));
  } else ext = maxSubarray(colS, SEG.EXT_TAU * cq);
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
      for (y = y0; y < y1; y++) { var v = cm[y * w + x]; m += v; mx += v * x; }
      for (y = 0; y < h; y++) rp[y] += SEG.CY_MIX * ink[y * w + x] + (1 - SEG.CY_MIX) * op0[y * w + x];
    }
    var cx = m > 0 ? mx / m + 0.5 : (xa + xb) / 2;
    var rq2 = quantile(rp, 0.9);
    var vb = maxSubarray(smooth3(rp), SEG.CY_TAU * rq2);
    var ya = vb[0], yb = vb[1];
    if (yb - ya < (y1 - y0) * 0.35) { ya = y0; yb = y1; }
    heights.push(yb - ya);
    slots.push({ x0: xa, x1: xb, cx: cx, y0: ya, y1: yb, cy: (ya + yb) / 2 });
  }
  var hs = heights.slice().sort(function (p1, p2) { return p1 - p2; });
  var Hg = hs[hs.length >> 1];
  if (SEG.MS_ITERS > 0) {
    // mean shift of every centre on the column mass of the centroid map (kernel radius MS_R pitches)
    var cmP = new Float32Array(w);
    for (x = 0; x < w; x++) { s = 0; for (y = y0; y < y1; y++) s += cm[y * w + x]; cmP[x] = s; }
    var Rk = SEG.MS_R * P;
    for (var itr = 0; itr < SEG.MS_ITERS; itr++) {
      for (i = 0; i < n; i++) {
        var c0 = slots[i].cx, sw = 0, sx = 0;
        for (x = Math.max(0, Math.floor(c0 - Rk)); x <= Math.min(w - 1, Math.ceil(c0 + Rk)); x++) {
          var u = (x + 0.5 - c0) / Rk;
          if (u <= -1 || u >= 1) continue;
          var kw = (1 - u * u) * cmP[x];
          sw += kw; sx += kw * (x + 0.5);
        }
        if (sw > 0) slots[i].cx = SEG.MS_A * (sx / sw) + (1 - SEG.MS_A) * c0;
      }
    }
  }
  return { ink: ink, raw: im.ink, paths: paths, op: op, w: w, h: h, slots: slots, pitch: P, gh: Hg, band: [y0, y1], ext: [L, R], dark: im.dark };
}

// area-average crop of a (cx,cy)-centred window to outW x outH, values 0..1.
// taper (optional): columns further than taperA pitches from cx fade linearly to 0 at taperB pitches,
// which suppresses neighbouring glyphs that leak into the window on tight/overlapping layouts.
function cropSlot(ink, w, h, cx, cy, winW, winH, outW, outH, pitch, taperA, taperB) {
  var out = new Float32Array(outW * outH);
  var x0 = cx - winW / 2, y0 = cy - winH / 2;
  var colW = new Float32Array(outW);
  for (var fx = 0; fx < outW; fx++) {
    var wt = 1;
    if (taperB > 0 && pitch > 0) {
      var dx = Math.abs(x0 + ((fx + 0.5) * winW) / outW - cx) / pitch;
      wt = dx <= taperA ? 1 : dx >= taperB ? 0 : 1 - (dx - taperA) / (taperB - taperA);
    }
    colW[fx] = wt;
  }
  for (var fy = 0; fy < outH; fy++) {
    var ya = Math.floor(y0 + (fy * winH) / outH);
    var yb = Math.max(ya + 1, Math.floor(y0 + ((fy + 1) * winH) / outH));
    for (fx = 0; fx < outW; fx++) {
      var xa = Math.floor(x0 + (fx * winW) / outW);
      var xb = Math.max(xa + 1, Math.floor(x0 + ((fx + 1) * winW) / outW));
      var sum = 0, cnt = 0;
      for (var y = ya; y < yb; y++) {
        for (var x = xa; x < xb; x++) {
          cnt++;
          if (x >= 0 && x < w && y >= 0 && y < h) sum += ink[y * w + x];
        }
      }
      out[fy * outW + fx] = cnt ? (sum / cnt) * colW[fx] : 0;
    }
  }
  return out;
}

function slotWindow(sg) {
  var winH = SEG.WIN_H * sg.gh;
  var winW = SEG.WIN_W * sg.pitch;
  if (SEG.WIN_WMAX > 0 && winW > SEG.WIN_WMAX * winH) winW = SEG.WIN_WMAX * winH;
  return [winW, winH];
}

function slotImagesFromSeg(sg, outW, outH) {
  var res = [];
  var win = slotWindow(sg);
  for (var i = 0; i < sg.slots.length; i++) {
    var s = sg.slots[i];
    res.push(cropSlot(sg.ink, sg.w, sg.h, s.cx, s.cy, win[0], win[1], outW, outH, sg.pitch, SEG.TAPER_A, SEG.TAPER_B));
  }
  return res;
}

/** extractSlots(gray, w, h, n, outW, outH) -> n Float32Array(outW*outH), ink 0..1 (1 = ink), digit centred */
function extractSlots(gray, w, h, n, outW, outH) {
  return slotImagesFromSeg(segment(gray, w, h, n), outW || 16, outH || 20);
}


// FWxFH slot image -> (FW/2)x(FH/2) blurred, L2-normalised vector written to o[base..]
function coarseOf(f, FW, FH, o, base) {
  var CW = FW >> 1, CH = FH >> 1, DC = CW * CH, n = 0;
  for (var cy = 0; cy < CH; cy++) {
    for (var cx = 0; cx < CW; cx++) {
      var s = 0;
      for (var y = 2 * cy - 1; y <= 2 * cy + 2; y++) {
        if (y < 0 || y >= FH) continue;
        var wy = y === 2 * cy - 1 || y === 2 * cy + 2 ? 0.5 : 1;
        for (var x = 2 * cx - 1; x <= 2 * cx + 2; x++) {
          if (x < 0 || x >= FW) continue;
          var wx = x === 2 * cx - 1 || x === 2 * cx + 2 ? 0.5 : 1;
          s += f[y * FW + x] * wx * wy;
        }
      }
      o[base + cy * CW + cx] = s; n += s * s;
    }
  }
  n = n > 0 ? 1 / Math.sqrt(n) : 0;
  for (var i = 0; i < DC; i++) o[base + i] *= n;
  return o;
}

// Recognition-guided refinement of the slot centres: every slot centre is moved (dx, dy) within a small
// window so that its crop best matches the per-class mean templates (all classes at predict time, the
// labelled class at learn time), with a quadratic prior on the move and on the spacing of neighbours (DP).
// tmpl: Float32Array(10*DC) of L2-normalised class means; has[c] = template c usable.
function refineSlots(sg, tmpl, has, label, FW, FH) {
  var n = sg.slots.length, P = sg.pitch, win = slotWindow(sg);
  var DC = (FW >> 1) * (FH >> 1);
  var stepX = Math.max(1, Math.round(SEG.REF_STEP * P)), rx = Math.max(1, Math.round(SEG.REF_RX * P / stepX));
  var ry = SEG.REF_RY;
  var q = new Float32Array(DC);
  var cand = [], score = [];
  for (var i = 0; i < n; i++) {
    var s = sg.slots[i], cs = [], sc = [];
    var cl = label ? Number(label[i]) : -1;
    for (var a = -rx; a <= rx; a++) {
      for (var b = -ry; b <= ry; b++) {
        var cx = s.cx + a * stepX, cy = s.cy + b;
        var f = cropSlot(sg.ink, sg.w, sg.h, cx, cy, win[0], win[1], FW, FH, P, SEG.TAPER_A, SEG.TAPER_B);
        coarseOf(f, FW, FH, q, 0);
        var best = -1;
        for (var c = 0; c < 10; c++) {
          if (!has[c] || (cl >= 0 && c !== cl)) continue;
          var d = 0, o = c * DC;
          for (var k = 0; k < DC; k++) d += q[k] * tmpl[o + k];
          if (d > best) best = d;
        }
        var dxp = (a * stepX) / P, dyp = b / sg.gh;
        cs.push([cx, cy]);
        sc.push(SEG.REF_W * best - SEG.REF_PX * dxp * dxp - SEG.REF_PY * dyp * dyp);
      }
    }
    cand.push(cs); score.push(sc);
  }
  // DP over slots: maximise sum(score) - REF_SP * ((x_{i+1} - x_i - P)/P)^2
  var val = [score[0].slice()], back = [null];
  for (i = 1; i < n; i++) {
    var cur = [], bk = [];
    for (a = 0; a < cand[i].length; a++) {
      var bv = -Infinity, bj = 0;
      for (var j = 0; j < cand[i - 1].length; j++) {
        var sp = (cand[i][a][0] - cand[i - 1][j][0] - (sg.slots[i].cx - sg.slots[i - 1].cx)) / P;
        var v = val[i - 1][j] - SEG.REF_SP * sp * sp;
        if (v > bv) { bv = v; bj = j; }
      }
      cur.push(bv + score[i][a]); bk.push(bj);
    }
    val.push(cur); back.push(bk);
  }
  var bi = 0;
  for (a = 1; a < val[n - 1].length; a++) if (val[n - 1][a] > val[n - 1][bi]) bi = a;
  for (i = n - 1; i >= 0; i--) {
    sg.slots[i].cx = cand[i][bi][0]; sg.slots[i].cy = cand[i][bi][1];
    if (i > 0) bi = back[i][bi];
  }
  return sg;
}

// ---------- classifier: two-stage shifted-cosine kNN with leave-one-out calibrated confidence ----------
var CLS = {
  FW: 16, FH: 20, // slot image size
  SX: 1, SY: 1, // shift search (px of the slot image) in the fine stage
  CAP: 120, // stored samples per digit class
  TOPC: 3, // classes that get the fine (shifted) comparison
  TOPP: 4, // samples per class that get the fine comparison
  KNN: 2, // class distance = mean of the KNN best fine distances
  P_TH: 0.97, // target precision of 'confident'
  CAL: 1, // 1 = slot-level LOO margin threshold, 2 = image-level LOO min-margin threshold
  PRIOR_A: 0.5, // beta prior (pseudo errors) for the calibration error estimate
  PRIOR_E: 0.01, // prior slot error rate (CAL 1) ...
  PRIOR_EI: 0.05, // ... and image error rate (CAL 2)
  NOISE_M: 0.25, // train(): a sample whose LOO prediction disagrees with its label with margin >= this is ignored
  NOISE: true,
  TAU0: 0.2, // margin threshold before the first train()
};

function createKnn() {
  var FW = CLS.FW, FH = CLS.FH, D = FW * FH;
  var CW = FW >> 1, CH = FH >> 1, DC = CW * CH;
  var SX = CLS.SX, SY = CLS.SY, PW = FW + 2 * SX, PH = FH + 2 * SY, NS = (2 * SX + 1) * (2 * SY + 1);
  var MAXN = CLS.CAP * 10;
  var coarse = new Float32Array(MAXN * DC);
  var lab = new Int8Array(MAXN), imgOf = new Int32Array(MAXN), off = new Uint8Array(MAXN);
  var feats = [], pads = [], norms = [];
  var count = 0;
  var perClass = new Int32Array(10);

  function coarseInto(f, o, base) { return coarseOf(f, FW, FH, o, base); }

  function setItem(i, c, img, f) {
    coarseInto(f, coarse, i * DC);
    lab[i] = c; imgOf[i] = img; off[i] = 0;
    var pad = new Float32Array(PW * PH);
    for (var y = 0; y < FH; y++) for (var x = 0; x < FW; x++) pad[(y + SY) * PW + x + SX] = f[y * FW + x];
    var nr = new Float32Array(NS), k = 0;
    for (var sy = -SY; sy <= SY; sy++) for (var s = -SX; s <= SX; s++, k++) {
      var nb = 0;
      for (y = 0; y < FH; y++) { var rb = (y - sy + SY) * PW + (SX - s); for (x = 0; x < FW; x++) nb += pad[rb + x] * pad[rb + x]; }
      nr[k] = nb;
    }
    feats[i] = f; pads[i] = pad; norms[i] = nr;
  }
  function fineDist(a, na, i) {
    if (!na) return 1;
    var pad = pads[i], nr = norms[i], best = 1, k = 0;
    for (var sy = -SY; sy <= SY; sy++) for (var s = -SX; s <= SX; s++, k++) {
      var nb = nr[k];
      if (!nb) continue;
      var dot = 0;
      for (var y = 0; y < FH; y++) { var ra = y * FW, rb = (y - sy + SY) * PW + (SX - s); for (var x = 0; x < FW; x++) dot += a[ra + x] * pad[rb + x]; }
      var d = 1 - dot / Math.sqrt(na * nb);
      if (d < best) best = d;
    }
    return best;
  }
  function add(c, img, f) {
    if (perClass[c] < CLS.CAP) { setItem(count, c, img, f); count++; perClass[c]++; return; }
    // class full: replace its most redundant sample (highest coarse similarity to a same-class neighbour)
    var worst = -1, worstS = -2;
    for (var i = 0; i < count; i++) {
      if (lab[i] !== c) continue;
      var nn = -2;
      for (var j = 0; j < count; j++) {
        if (j === i || lab[j] !== c) continue;
        var s = 0, bi = i * DC, bj = j * DC;
        for (var q = 0; q < DC; q++) s += coarse[bi + q] * coarse[bj + q];
        if (s > nn) nn = s;
      }
      if (nn > worstS) { worstS = nn; worst = i; }
    }
    setItem(worst, c, img, f);
  }
  var qc = new Float32Array(DC), topS = new Float32Array(10 * CLS.TOPP), topI = new Int32Array(10 * CLS.TOPP);
  // classify slot image f; samples from image `skipImg` are ignored (leave-one-out)
  function classify(f, skipImg) {
    coarseInto(f, qc, 0);
    var na = 0;
    for (var i = 0; i < D; i++) na += f[i] * f[i];
    var TP = CLS.TOPP;
    topS.fill(-2); topI.fill(-1);
    for (i = 0; i < count; i++) {
      if (off[i] || imgOf[i] === skipImg) continue;
      var b = i * DC, s = 0;
      for (var k = 0; k < DC; k++) s += coarse[b + k] * qc[k];
      var o = lab[i] * TP;
      if (s <= topS[o + TP - 1]) continue;
      var j = TP - 1;
      while (j > 0 && topS[o + j - 1] < s) { topS[o + j] = topS[o + j - 1]; topI[o + j] = topI[o + j - 1]; j--; }
      topS[o + j] = s; topI[o + j] = i;
    }
    var cs = [], order = [];
    for (var c = 0; c < 10; c++) {
      var t0 = topS[c * TP], t1 = topS[c * TP + 1];
      cs.push(t0 < -1 ? -2 : t1 < -1 ? t0 : (t0 + t1) / 2);
      if (t0 > -1) order.push(c);
    }
    order.sort(function (a, b2) { return cs[b2] - cs[a]; });
    var best = -1, d1 = 1, sec = -1, d2 = 1;
    for (var r = 0; r < Math.min(CLS.TOPC, order.length); r++) {
      c = order[r];
      var e1 = 2, e2 = 2;
      for (j = 0; j < TP; j++) {
        var id = topI[c * TP + j];
        if (id < 0) break;
        var d = fineDist(f, na, id);
        if (d < e1) { e2 = e1; e1 = d; } else if (d < e2) e2 = d;
      }
      var dc = CLS.KNN >= 2 && e2 < 2 ? (e1 + e2) / 2 : e1;
      if (best < 0 || dc < d1) { sec = best; d2 = d1; best = c; d1 = dc; } else if (sec < 0 || dc < d2) { sec = c; d2 = dc; }
    }
    if (best < 0) return { digit: '?', c: -1, dist: 1, margin: 0, second: -1 };
    return { digit: String(best), c: best, dist: d1, margin: sec < 0 ? 1 : (d2 - d1) / (d2 + 1e-6), second: sec };
  }
  return {
    add: add, classify: classify,
    size: function () { return count; },
    item: function (i) { return { c: lab[i], img: imgOf[i], f: feats[i], off: off[i] }; },
    setOff: function (i, v) { off[i] = v ? 1 : 0; },
  };
}

// smallest threshold t such that the beta-smoothed error rate of the samples with score >= t is <= eMax
function pickThreshold(scores, wrong, a, e0, eMax) {
  var idx = [];
  for (var i = 0; i < scores.length; i++) idx.push(i);
  idx.sort(function (p, q) { return scores[q] - scores[p]; });
  var b = a / e0 - a, n = 0, wr = 0, best = Infinity;
  for (i = 0; i < idx.length; i++) {
    n++; wr += wrong[idx[i]];
    if (i + 1 < idx.length && scores[idx[i + 1]] === scores[idx[i]]) continue;
    if ((wr + a) / (n + a + b) <= eMax) best = scores[idx[i]];
  }
  return best;
}

function createRecognizer(opts) {
  opts = opts || {};
  var FW = CLS.FW, FH = CLS.FH;
  var knn = createKnn();
  var nImg = 0;
  var tau = CLS.TAU0;
  var lastN = 6;
  var DC = (FW >> 1) * (FH >> 1);
  var tsum = new Float32Array(10 * DC), tcnt = new Int32Array(10), tmpl = new Float32Array(10 * DC), has = [], tdirty = true;
  var qtmp = new Float32Array(DC);
  function templates() {
    if (!tdirty) return;
    for (var c = 0; c < 10; c++) {
      has[c] = tcnt[c] >= SEG.REF_MIN;
      var n2 = 0, o = c * DC;
      for (var k = 0; k < DC; k++) n2 += tsum[o + k] * tsum[o + k];
      n2 = n2 > 0 ? 1 / Math.sqrt(n2) : 0;
      for (k = 0; k < DC; k++) tmpl[o + k] = tsum[o + k] * n2;
    }
    tdirty = false;
  }
  function slotsOf(gray, w, h, n, label) {
    var sg = segment(gray, w, h, n);
    if (SEG.REF) {
      templates();
      var any = false;
      for (var c = 0; c < 10; c++) if (has[c]) any = true;
      if (any) refineSlots(sg, tmpl, has, label, FW, FH);
    }
    return slotImagesFromSeg(sg, FW, FH);
  }
  function train() {
    var N = knn.size();
    for (var i = 0; i < N; i++) knn.setOff(i, false);
    var res = [];
    for (i = 0; i < N; i++) { var it = knn.item(i); res.push(knn.classify(it.f, it.img)); }
    var noisy = new Uint8Array(N);
    if (CLS.NOISE) for (i = 0; i < N; i++) if (res[i].c >= 0 && res[i].c !== knn.item(i).c && res[i].margin >= CLS.NOISE_M) { noisy[i] = 1; knn.setOff(i, true); }
    if (CLS.CAL === 1) {
      var sc = [], wr = [];
      for (i = 0; i < N; i++) { if (noisy[i] || res[i].c < 0) continue; sc.push(res[i].margin); wr.push(res[i].c === knn.item(i).c ? 0 : 1); }
      tau = pickThreshold(sc, wr, CLS.PRIOR_A, CLS.PRIOR_E, 1 - Math.pow(CLS.P_TH, 1 / lastN));
    } else {
      var byImg = {};
      for (i = 0; i < N; i++) { var im = knn.item(i).img; (byImg[im] = byImg[im] || []).push(i); }
      sc = []; wr = [];
      for (var key in byImg) {
        var ids = byImg[key], bad = 0, mm = Infinity, skip = false;
        if (ids.length < lastN) continue;
        for (var j = 0; j < ids.length; j++) {
          if (noisy[ids[j]]) skip = true;
          if (res[ids[j]].c !== knn.item(ids[j]).c) bad = 1;
          mm = Math.min(mm, res[ids[j]].margin);
        }
        if (skip) continue;
        sc.push(mm); wr.push(bad);
      }
      tau = pickThreshold(sc, wr, CLS.PRIOR_A, CLS.PRIOR_EI, 1 - CLS.P_TH);
    }
  }
  return {
    learn: function (gray, w, h, label) {
      label = String(label);
      if (!/^[0-9]+$/.test(label)) return false;
      lastN = label.length;
      var sl = slotsOf(gray, w, h, label.length, label);
      for (var i = 0; i < sl.length; i++) {
        var c = Number(label[i]);
        knn.add(c, nImg, sl[i]);
        coarseOf(sl[i], FW, FH, qtmp, 0);
        for (var k = 0; k < DC; k++) tsum[c * DC + k] += qtmp[k];
        tcnt[c]++;
      }
      tdirty = true;
      nImg++;
      return true;
    },
    train: train,
    predict: function (gray, w, h, n) {
      var sl = slotsOf(gray, w, h, n || 6, null);
      var digits = '', minM = Infinity;
      for (var i = 0; i < sl.length; i++) {
        var r = knn.classify(sl[i], -1);
        digits += r.digit;
        if (r.margin < minM) minM = r.margin;
      }
      return { digits: digits, confident: minM >= tau && digits.indexOf('?') < 0, conf: minM, tau: tau };
    },
    exportJSON: function () {
      var N = knn.size(), bytes = new Uint8Array(N * ((FW * FH + 1) >> 1)), o = 0;
      var labels = '', imgs = [];
      for (var i = 0; i < N; i++) {
        var it = knn.item(i), f = it.f;
        for (var p = 0; p < FW * FH; p += 2) {
          var a = Math.round(f[p] * 15), b = p + 1 < FW * FH ? Math.round(f[p + 1] * 15) : 0;
          bytes[o++] = (a << 4) | b;
        }
        labels += it.c;
        imgs.push(it.img);
      }
      var bin = '';
      for (i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      return JSON.stringify({ v: 2, fw: FW, fh: FH, n: nImg, labels: labels, imgs: imgs, data: btoa(bin), tau: tau });
    },
  };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { createRecognizer: createRecognizer, createKnn: createKnn, extractSlots: extractSlots, segment: segment, inkMap: inkMap, removeLines: removeLines, cropSlot: cropSlot, slotWindow: slotWindow, SEG: SEG, CLS: CLS };
}
