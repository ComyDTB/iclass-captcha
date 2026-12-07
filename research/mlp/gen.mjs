// Synthetic digit-captcha generator for PRETRAINING (research/mlp).
// Written from scratch: own glyph designs (several stroke fonts with variants, seven-segment, own bitmap fonts,
// dot-matrix), broad random layouts / degradations. It does NOT use research/bench/synth.mjs glyphs or STYLES.
//
//   sampleStyle(rnd)            -> random style object (broad distribution)
//   renderStyle(style, rnd, n)  -> { gray, w, h, label, centers:[{x,y,gw,gh}] }
//   HOLDOUT                     -> a few fixed styles for my own generalisation checks

export function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rr = (rnd, a, b) => a + (b - a) * rnd();
const pickOne = (rnd, arr) => arr[Math.floor(rnd() * arr.length)];

/* ------------------------------------------------------------------ glyphs */
// angles: screen coords (y down). a=0 right, PI/2 bottom, PI left, -PI/2 top.
function arc(cx, cy, rx, ry, a0, a1, k = 14) {
  const pts = [];
  for (let i = 0; i <= k; i++) {
    const a = a0 + ((a1 - a0) * i) / k;
    pts.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)]);
  }
  return pts;
}
const PI = Math.PI;
const cat = (...parts) => parts.flat();

// Font "round": own design, round sans
const ROUND = {
  0: [[arc(0.5, 0.5, 0.4, 0.5, -PI / 2, 1.5 * PI, 20)]],
  1: [
    [[[0.22, 0.24], [0.56, 0.0], [0.56, 1.0]]],
    [[[0.5, 0.0], [0.5, 1.0]]],
    [[[0.25, 0.2], [0.52, 0.0], [0.52, 1.0]], [[0.22, 1.0], [0.82, 1.0]]],
  ],
  2: [
    [cat(arc(0.5, 0.3, 0.38, 0.3, PI + 0.35, 2 * PI + 0.45, 12), [[0.1, 1.0], [0.92, 1.0]])],
    [cat(arc(0.48, 0.28, 0.36, 0.28, PI + 0.2, 2 * PI + 0.2, 10), [[0.6, 0.55], [0.12, 1.0], [0.9, 1.0]])],
  ],
  3: [
    [cat(arc(0.48, 0.26, 0.34, 0.26, -2.7, PI / 2, 12)), cat(arc(0.48, 0.74, 0.4, 0.26, -PI / 2, 2.7, 12))],
    [[[0.12, 0.0], [0.86, 0.0], [0.45, 0.42]], cat(arc(0.48, 0.7, 0.4, 0.3, -2.0, 2.6, 12))],
  ],
  4: [
    [[[0.72, 1.0], [0.72, 0.0], [0.06, 0.7], [0.94, 0.7]]],
    [[[0.38, 0.0], [0.1, 0.66], [0.92, 0.66]], [[0.7, 0.3], [0.7, 1.0]]],
  ],
  5: [
    [cat([[0.86, 0.0], [0.24, 0.0], [0.18, 0.44]], arc(0.5, 0.68, 0.38, 0.32, -2.3, 2.6, 12))],
    [[[0.86, 0.0], [0.22, 0.0]], cat([[0.22, 0.0], [0.2, 0.46]], arc(0.48, 0.7, 0.4, 0.3, -2.6, 2.5, 12))],
  ],
  6: [
    [cat([[0.82, 0.06], [0.55, 0.0], [0.3, 0.12], [0.14, 0.4], [0.12, 0.7]]), arc(0.5, 0.7, 0.38, 0.3, 0, 2 * PI, 16)],
    [[[0.7, 0.0], [0.2, 0.6]], arc(0.48, 0.72, 0.34, 0.28, 0, 2 * PI, 16)],
  ],
  7: [
    [[[0.08, 0.0], [0.92, 0.0], [0.4, 1.0]]],
    [[[0.08, 0.0], [0.92, 0.0], [0.62, 0.42], [0.48, 1.0]]],
    [[[0.08, 0.0], [0.92, 0.0], [0.42, 1.0]], [[0.3, 0.5], [0.78, 0.5]]],
  ],
  8: [
    [arc(0.5, 0.25, 0.32, 0.25, 0, 2 * PI, 16), arc(0.5, 0.73, 0.4, 0.27, 0, 2 * PI, 16)],
    [arc(0.5, 0.27, 0.36, 0.27, 0, 2 * PI, 16), arc(0.5, 0.74, 0.36, 0.26, 0, 2 * PI, 16)],
  ],
  9: [
    [arc(0.5, 0.3, 0.38, 0.3, 0, 2 * PI, 16), [[0.87, 0.3], [0.86, 0.6], [0.7, 0.9], [0.4, 1.0], [0.18, 0.94]]],
    [arc(0.52, 0.28, 0.34, 0.28, 0, 2 * PI, 16), [[0.85, 0.32], [0.3, 1.0]]],
  ],
};

// Font "square": angular digits with chamfers
const SQ = (pts) => pts;
const SQUARE = {
  0: [[SQ([[0.25, 0], [0.75, 0], [0.9, 0.15], [0.9, 0.85], [0.75, 1], [0.25, 1], [0.1, 0.85], [0.1, 0.15], [0.25, 0]])]],
  1: [[[[0.28, 0.18], [0.55, 0], [0.55, 1]]], [[[0.3, 0.15], [0.5, 0], [0.5, 1]], [[0.25, 1], [0.75, 1]]]],
  2: [[[[0.1, 0.12], [0.22, 0], [0.78, 0], [0.9, 0.12], [0.9, 0.4], [0.1, 0.78], [0.1, 1], [0.9, 1]]]],
  3: [[[[0.1, 0], [0.9, 0], [0.9, 0.44], [0.4, 0.5], [0.9, 0.56], [0.9, 1], [0.1, 1]]], [[[0.1, 0], [0.85, 0], [0.45, 0.4], [0.9, 0.55], [0.9, 0.88], [0.78, 1], [0.1, 1]]]],
  4: [[[[0.12, 0], [0.1, 0.62], [0.9, 0.62]], [[0.7, 0.25], [0.7, 1]]], [[[0.65, 1], [0.65, 0], [0.1, 0.65], [0.9, 0.65]]]],
  5: [[[[0.9, 0], [0.1, 0], [0.1, 0.45], [0.78, 0.45], [0.9, 0.57], [0.9, 0.88], [0.78, 1], [0.1, 1]]]],
  6: [[[[0.85, 0], [0.22, 0], [0.1, 0.12], [0.1, 0.88], [0.22, 1], [0.78, 1], [0.9, 0.88], [0.9, 0.57], [0.78, 0.45], [0.1, 0.45]]]],
  7: [[[[0.1, 0], [0.9, 0], [0.9, 0.2], [0.45, 1]]], [[[0.1, 0.1], [0.1, 0], [0.9, 0], [0.55, 1]]]],
  8: [[[[0.22, 0], [0.78, 0], [0.88, 0.1], [0.88, 0.4], [0.78, 0.48], [0.22, 0.48], [0.12, 0.4], [0.12, 0.1], [0.22, 0]], [[0.22, 0.48], [0.1, 0.6], [0.1, 0.88], [0.22, 1], [0.78, 1], [0.9, 0.88], [0.9, 0.6], [0.78, 0.48]]]],
  9: [[[[0.9, 0.55], [0.22, 0.55], [0.1, 0.43], [0.1, 0.12], [0.22, 0], [0.78, 0], [0.9, 0.12], [0.9, 0.88], [0.78, 1], [0.15, 1]]]],
};

// Seven-segment
const SEG = { a: [[0.12, 0], [0.88, 0]], b: [[0.92, 0.04], [0.92, 0.46]], c: [[0.92, 0.54], [0.92, 0.96]], d: [[0.12, 1], [0.88, 1]], e: [[0.08, 0.54], [0.08, 0.96]], f: [[0.08, 0.04], [0.08, 0.46]], g: [[0.12, 0.5], [0.88, 0.5]] };
const SEGS = { 0: 'abcdef', 1: 'bc', 2: 'abged', 3: 'abgcd', 4: 'fgbc', 5: 'afgcd', 6: 'afgedc', 7: 'abc', 8: 'abcdefg', 9: 'abcdfg' };
const SEVEN = {};
for (let d = 0; d < 10; d++) {
  SEVEN[d] = [SEGS[d].split('').map((k) => SEG[k])];
  if (d === 6) SEVEN[d].push('fgedc'.split('').map((k) => SEG[k]));
  if (d === 9) SEVEN[d].push('abcfg'.split('').map((k) => SEG[k]));
  if (d === 7) SEVEN[d].push('fabc'.split('').map((k) => SEG[k]));
}

// Font "narrow": condensed, flat-sided ovals
const NARROW = {
  0: [[cat(arc(0.5, 0.2, 0.38, 0.2, PI, 2 * PI, 8), [[0.88, 0.8]], arc(0.5, 0.8, 0.38, 0.2, 0, PI, 8), [[0.12, 0.2]])]],
  1: [[[[0.3, 0.12], [0.6, 0], [0.6, 1]]]],
  2: [[cat(arc(0.5, 0.22, 0.38, 0.22, PI, 2 * PI, 8), [[0.88, 0.35], [0.12, 0.92], [0.12, 1], [0.9, 1]])]],
  3: [[cat(arc(0.5, 0.22, 0.38, 0.22, PI, 2 * PI, 8), [[0.88, 0.32], [0.65, 0.5], [0.35, 0.5]]), cat([[0.65, 0.5], [0.88, 0.66]], arc(0.5, 0.78, 0.38, 0.22, 0, PI, 8))]],
  4: [[[[0.75, 1], [0.75, 0], [0.12, 0.72], [0.12, 0.78], [0.92, 0.78]]]],
  5: [[cat([[0.88, 0], [0.15, 0], [0.12, 0.45], [0.5, 0.4]], arc(0.5, 0.7, 0.38, 0.3, -PI / 2, PI * 0.95, 10))]],
  6: [[cat([[0.85, 0.12]], arc(0.5, 0.22, 0.38, 0.22, -0.3, -PI, 6), [[0.12, 0.75]], arc(0.5, 0.76, 0.38, 0.24, PI, 3 * PI, 14))]],
  7: [[[[0.12, 0.12], [0.12, 0], [0.9, 0], [0.9, 0.12], [0.45, 1]]]],
  8: [[arc(0.5, 0.25, 0.34, 0.25, 0, 2 * PI, 14), arc(0.5, 0.74, 0.39, 0.26, 0, 2 * PI, 14)]],
  9: [[cat(arc(0.5, 0.26, 0.38, 0.26, 0, 2 * PI, 14)), cat([[0.88, 0.26], [0.88, 0.8]], arc(0.5, 0.78, 0.38, 0.22, 0, PI * 0.9, 8))]],
};

// Own bitmap fonts
const BM35 = {
  0: ['111', '101', '101', '101', '111'], 1: ['010', '110', '010', '010', '111'], 2: ['111', '001', '111', '100', '111'],
  3: ['111', '001', '111', '001', '111'], 4: ['101', '101', '111', '001', '001'], 5: ['111', '100', '111', '001', '111'],
  6: ['111', '100', '111', '101', '111'], 7: ['111', '001', '001', '010', '010'], 8: ['111', '101', '111', '101', '111'],
  9: ['111', '101', '111', '001', '111'],
};
const BM47 = {
  0: ['0110', '1001', '1001', '1001', '1001', '1001', '0110'], 1: ['0010', '0110', '1010', '0010', '0010', '0010', '0111'],
  2: ['0110', '1001', '0001', '0010', '0100', '1000', '1111'], 3: ['1110', '0001', '0001', '0110', '0001', '0001', '1110'],
  4: ['1001', '1001', '1001', '1111', '0001', '0001', '0001'], 5: ['1111', '1000', '1110', '0001', '0001', '1001', '0110'],
  6: ['0111', '1000', '1000', '1110', '1001', '1001', '0110'], 7: ['1111', '0001', '0010', '0010', '0100', '0100', '0100'],
  8: ['0110', '1001', '1001', '0110', '1001', '1001', '0110'], 9: ['0110', '1001', '1001', '0111', '0001', '0001', '1110'],
};
const BM68 = {
  0: ['011110', '110011', '110111', '111011', '110011', '110011', '110011', '011110'],
  1: ['001100', '011100', '111100', '001100', '001100', '001100', '001100', '111111'],
  2: ['011110', '110011', '000011', '000110', '001100', '011000', '110000', '111111'],
  3: ['011110', '110011', '000011', '001110', '000011', '000011', '110011', '011110'],
  4: ['000110', '001110', '011110', '110110', '111111', '000110', '000110', '000110'],
  5: ['111111', '110000', '111110', '000011', '000011', '000011', '110011', '011110'],
  6: ['001110', '011000', '110000', '111110', '110011', '110011', '110011', '011110'],
  7: ['111111', '000011', '000110', '001100', '011000', '011000', '011000', '011000'],
  8: ['011110', '110011', '110011', '011110', '110011', '110011', '110011', '011110'],
  9: ['011110', '110011', '110011', '110011', '011111', '000011', '000110', '011100'],
};
const BM59 = {
  0: ['01110', '10001', '10001', '10001', '10001', '10001', '10001', '10001', '01110'],
  1: ['00100', '01100', '10100', '00100', '00100', '00100', '00100', '00100', '11111'],
  2: ['01110', '10001', '00001', '00001', '00010', '00100', '01000', '10000', '11111'],
  3: ['11111', '00010', '00100', '01110', '00001', '00001', '00001', '10001', '01110'],
  4: ['00011', '00101', '01001', '10001', '11111', '00001', '00001', '00001', '00001'],
  5: ['11111', '10000', '10000', '11110', '00001', '00001', '00001', '10001', '01110'],
  6: ['00111', '01000', '10000', '10110', '11001', '10001', '10001', '10001', '01110'],
  7: ['11111', '00001', '00001', '00010', '00010', '00100', '00100', '01000', '01000'],
  8: ['01110', '10001', '10001', '01110', '10001', '10001', '10001', '10001', '01110'],
  9: ['01110', '10001', '10001', '10001', '10011', '01101', '00001', '00010', '11100'],
};

// Font "serif" (gen v2): bookish digits with serifs / flags, slashed-zero variant
const ell = (cx, cy, rx, ry) => arc(cx, cy, rx, ry, 0, 2 * PI, 18);
const SERIF = {
  0: [[ell(0.5, 0.5, 0.36, 0.5)], [ell(0.5, 0.5, 0.36, 0.5), [[0.28, 0.85], [0.72, 0.15]]]],
  1: [[[[0.3, 0.18], [0.55, 0], [0.55, 1]], [[0.3, 1], [0.8, 1]]], [[[0.15, 0.3], [0.55, 0], [0.55, 1]]]],
  2: [[cat(arc(0.5, 0.28, 0.36, 0.28, PI + 0.4, 2 * PI + 0.5, 12), [[0.12, 1], [0.9, 1], [0.9, 0.86]])]],
  3: [[cat(arc(0.5, 0.22, 0.3, 0.22, -2.6, PI / 2, 10)), cat(arc(0.5, 0.7, 0.4, 0.3, -PI / 2, 2.6, 12))]],
  4: [[[[0.7, 1], [0.7, 0], [0.1, 0.68], [0.92, 0.68]], [[0.55, 1], [0.85, 1]]]],
  5: [[cat([[0.85, 0.1], [0.85, 0], [0.25, 0], [0.22, 0.42]], arc(0.5, 0.67, 0.38, 0.33, -2.2, 2.7, 12))]],
  6: [[[[0.8, 0.02], [0.45, 0.1], [0.22, 0.35], [0.14, 0.65], [0.2, 0.88]], ell(0.5, 0.72, 0.36, 0.27)]],
  7: [[[[0.1, 0.15], [0.1, 0], [0.9, 0], [0.6, 0.45], [0.45, 1]]]],
  8: [[ell(0.52, 0.24, 0.28, 0.23), ell(0.48, 0.72, 0.38, 0.28)]],
  9: [[ell(0.48, 0.3, 0.36, 0.3), [[0.84, 0.3], [0.82, 1]], [[0.65, 1], [0.95, 1]]], [ell(0.5, 0.28, 0.36, 0.28), [[0.86, 0.32], [0.8, 0.7], [0.55, 0.95], [0.2, 1]]]],
};

export const STROKE_FONTS = { round: ROUND, square: SQUARE, seven: SEVEN, narrow: NARROW, serif: SERIF };
export const BITMAP_FONTS = { bm35: BM35, bm47: BM47, bm68: BM68, bm59: BM59 };

/* ------------------------------------------------------------------ raster */
function segDist2(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const L = dx * dx + dy * dy;
  let t = L ? ((px - ax) * dx + (py - ay) * dy) / L : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const ex = ax + t * dx - px, ey = ay + t * dy - py;
  return ex * ex + ey * ey;
}
// analytic-AA stroke rasterizer: coverage = clamp(r + 0.5 - d)
function drawSegs(cov, w, h, segs, thick) {
  if (!segs.length) return;
  const r = thick / 2;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of segs) {
    x0 = Math.min(x0, s[0], s[2]); x1 = Math.max(x1, s[0], s[2]);
    y0 = Math.min(y0, s[1], s[3]); y1 = Math.max(y1, s[1], s[3]);
  }
  const xa = Math.max(0, Math.floor(x0 - r - 1)), xb = Math.min(w - 1, Math.ceil(x1 + r + 1));
  const ya = Math.max(0, Math.floor(y0 - r - 1)), yb = Math.min(h - 1, Math.ceil(y1 + r + 1));
  const lim = (r + 0.5) * (r + 0.5);
  for (let y = ya; y <= yb; y++) {
    for (let x = xa; x <= xb; x++) {
      const px = x + 0.5, py = y + 0.5;
      let best = Infinity;
      for (const s of segs) {
        if (px < Math.min(s[0], s[2]) - r - 1 || px > Math.max(s[0], s[2]) + r + 1 || py < Math.min(s[1], s[3]) - r - 1 || py > Math.max(s[1], s[3]) + r + 1) continue;
        const d = segDist2(px, py, s[0], s[1], s[2], s[3]);
        if (d < best) best = d;
      }
      if (best >= lim) continue;
      const c = Math.min(1, r + 0.5 - Math.sqrt(best));
      const p = y * w + x;
      if (c > cov[p]) cov[p] = c;
    }
  }
}
function drawDisc(cov, w, h, cx, cy, rad) {
  const xa = Math.max(0, Math.floor(cx - rad - 1)), xb = Math.min(w - 1, Math.ceil(cx + rad + 1));
  const ya = Math.max(0, Math.floor(cy - rad - 1)), yb = Math.min(h - 1, Math.ceil(cy + rad + 1));
  for (let y = ya; y <= yb; y++) for (let x = xa; x <= xb; x++) {
    const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
    const c = Math.min(1, Math.max(0, rad + 0.5 - d));
    const p = y * w + x;
    if (c > cov[p]) cov[p] = c;
  }
}
function fillQuad(cov, w, h, q) {
  // q: 4 corner points (convex); 2x2 supersampling
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of q) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const xa = Math.max(0, Math.floor(x0)), xb = Math.min(w - 1, Math.ceil(x1));
  const ya = Math.max(0, Math.floor(y0)), yb = Math.min(h - 1, Math.ceil(y1));
  const inside = (px, py) => {
    let sgn = 0;
    for (let i = 0; i < 4; i++) {
      const [ax, ay] = q[i], [bx, by] = q[(i + 1) & 3];
      const c = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
      if (c !== 0) { const s = c > 0 ? 1 : -1; if (sgn && s !== sgn) return false; sgn = s; }
    }
    return true;
  };
  for (let y = ya; y <= yb; y++) for (let x = xa; x <= xb; x++) {
    let hit = 0;
    for (let sy = 0; sy < 3; sy++) for (let sx = 0; sx < 3; sx++) if (inside(x + (sx + 0.5) / 3, y + (sy + 0.5) / 3)) hit++;
    if (hit) { const p = y * w + x; const c = hit / 9; if (c > cov[p]) cov[p] = c; }
  }
}

/* ------------------------------------------------------------------ glyph placement */
function glyphCov(st, digit, w, h, g, rnd) {
  const cov = new Float32Array(w * h);
  const c = Math.cos(g.ang), s = Math.sin(g.ang);
  const jit = st.jitterPts || 0;
  let wp = null;
  if (st.warp) wp = [st.warp * rnd(), rr(rnd, 0.5, 1.5), rnd(), st.warp * rnd(), rr(rnd, 0.5, 1.5), rnd()];
  const fwd = (u0, v0) => {
    let u = u0, v = v0;
    if (wp) { u = u0 + wp[0] * Math.sin(2 * PI * (wp[1] * v0 + wp[2])); v = v0 + wp[3] * Math.sin(2 * PI * (wp[4] * u0 + wp[5])); }
    let lx = (u - 0.5) * g.gw;
    const ly = (v - 0.5) * g.gh;
    lx += g.sh * ly;
    return [g.cx + lx * c - ly * s, g.cy + lx * s + ly * c];
  };
  if (st.kind === 'stroke') {
    const font = STROKE_FONTS[st.mixFonts ? pickOne(rnd, STROKE_NAMES) : st.font];
    const variants = font[digit];
    const vi = st.variantSeed !== undefined ? (st.variantSeed + digit) % variants.length : Math.floor(rnd() * variants.length);
    const polys = variants[Math.min(vi, variants.length - 1)];
    const segs = [];
    for (const poly of polys) {
      const pts = poly.map(([u, v]) => fwd(u + (rnd() - 0.5) * 2 * jit, v + (rnd() - 0.5) * 2 * jit));
      for (let i = 0; i + 1 < pts.length; i++) segs.push([pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]]);
    }
    drawSegs(cov, w, h, segs, g.thick);
    if (st.outline && g.thick >= 2.6) {
      const inner = new Float32Array(w * h);
      drawSegs(inner, w, h, segs, g.thick - 2 * Math.max(0.8, g.thick * 0.22));
      for (let p = 0; p < cov.length; p++) cov[p] = Math.max(0, cov[p] - inner[p]);
    }
  } else {
    const bm = BITMAP_FONTS[st.font][digit];
    const R = bm.length, Cn = bm[0].length;
    for (let r = 0; r < R; r++) for (let q = 0; q < Cn; q++) {
      if (bm[r][q] !== '1') continue;
      if (st.dots) {
        const [x, y] = fwd((q + 0.5) / Cn, (r + 0.5) / R);
        drawDisc(cov, w, h, x, y, (Math.min(g.gw / Cn, g.gh / R) / 2) * st.dotFill);
      } else {
        const gap = st.cellGap || 0;
        const u0 = (q + gap) / Cn, u1 = (q + 1 - gap) / Cn, v0 = (r + gap) / R, v1 = (r + 1 - gap) / R;
        fillQuad(cov, w, h, [fwd(u0, v0), fwd(u1, v0), fwd(u1, v1), fwd(u0, v1)]);
      }
    }
  }
  return cov;
}

/* ------------------------------------------------------------------ styles */
const STROKE_NAMES = ['round', 'square', 'seven', 'narrow', 'serif'];
const ALL_FONTS = [
  ['stroke', 'round'], ['stroke', 'round'], ['stroke', 'square'], ['stroke', 'seven'], ['stroke', 'narrow'], ['stroke', 'round'],
  ['bitmap', 'bm35'], ['bitmap', 'bm47'], ['bitmap', 'bm68'], ['bitmap', 'bm59'],
];

export function sampleStyle(rnd, ver = 1) {
  const st = sampleStyleV1(rnd);
  if (ver >= 2) {
    // v2: serif font, elastic warp, outlined strokes, mixed fonts, bolder strokes
    if (st.kind === 'stroke' && rnd() < 0.2) st.font = 'serif';
    st.warp = rnd() < 0.35 ? rr(rnd, 0.02, 0.08) : 0;
    st.outline = st.kind === 'stroke' && rnd() < 0.08;
    if (st.outline) { st.thick = [st.thick[0] + 1.5, st.thick[1] + 2]; }
    st.mixFonts = st.kind === 'stroke' && rnd() < 0.08;
    if (st.kind === 'stroke' && rnd() < 0.15) st.thick = [st.thick[0] * 1.5, st.thick[1] * 1.7];
  }
  return st;
}
function sampleStyleV1(rnd) {
  const [kind, font] = pickOne(rnd, ALL_FONTS);
  const h = Math.round(rr(rnd, 22, 64));
  const w = Math.round(h * rr(rnd, 2.6, 5.2));
  const inverted = rnd() < 0.25;
  const lowContrast = rnd() < 0.3;
  const layout = pickOne(rnd, ['even', 'even', 'tight', 'jitter', 'overlap', 'spread']);
  return {
    kind, font, w, h, layout, inverted, lowContrast,
    variantSeed: rnd() < 0.5 ? Math.floor(rnd() * 7) : undefined,
    jitterPts: kind === 'stroke' ? rr(rnd, 0, 0.05) : 0,
    dots: kind === 'bitmap' && rnd() < 0.3, dotFill: rr(rnd, 0.8, 1.25), cellGap: rnd() < 0.3 ? rr(rnd, 0.05, 0.2) : 0,
    heightFrac: (() => { const a = rr(rnd, 0.45, 0.7); return [a, Math.min(0.9, a + rr(rnd, 0.03, 0.2))]; })(),
    aspect: rr(rnd, 0.45, 0.8),
    rot: rr(rnd, 0, 0.45), shear: rr(rnd, 0, 0.35) * (rnd() < 0.5 ? 1 : -1) * (rnd() < 0.3 ? 0 : 1), shearVar: rr(rnd, 0, 0.15),
    thick: (() => { const a = rr(rnd, 0.9, 2.2); return [a, a + rr(rnd, 0, 0.8)]; })(),
    lines: Math.floor(rr(rnd, 0, rnd() < 0.3 ? 10 : 5)), lineThick: [rr(rnd, 0.6, 1.4), rr(rnd, 0, 1.2)],
    arcs: Math.floor(rr(rnd, 0, 3)), circles: rnd() < 0.2 ? Math.floor(rr(rnd, 1, 4)) : 0,
    dotsN: Math.floor(rr(rnd, 0, 0.06) * w * h), noise: rr(rnd, 0, rnd() < 0.3 ? 40 : 15),
    gradient: rnd() < 0.4 ? rr(rnd, 10, 50) : 0, blur: rnd() < 0.25, blobs: rnd() < 0.2,
    grid: rnd() < 0.08, baselineWave: rnd() < 0.2 ? rr(rnd, 0.02, 0.1) : 0,
  };
}
export function renderStyle(st0, rnd, n = 6) {
  const st = st0;
  const { w, h } = st;
  let label = '';
  for (let i = 0; i < n; i++) label += Math.floor(rnd() * 10);
  const gray = new Float32Array(w * h);
  const bgBase = st.inverted ? rr(rnd, 15, 90) : rr(rnd, 170, 250);
  const gx = st.gradient ? rr(rnd, -1, 1) * st.gradient : 0, gy = st.gradient ? rr(rnd, -0.5, 0.5) * st.gradient : 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) gray[y * w + x] = bgBase + gx * (x / w - 0.5) + gy * (y / h - 0.5);
  if (st.blobs) {
    for (let b = 0; b < 6; b++) {
      const cx = rnd() * w, cy = rnd() * h, rad = rr(rnd, 0.1, 0.4) * h * 2, amp = rr(rnd, -25, 25);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const d = Math.hypot(x - cx, y - cy) / rad; if (d < 1) gray[y * w + x] += amp * (1 - d * d); }
    }
  }
  // layout
  let span = w * rr(rnd, 0.8, 0.96), left = (w - span) / 2;
  let wf = rr(rnd, 0.6, 0.8), jx = 0.1, jy = 0.05;
  if (st.layout === 'tight') { span = w * rr(rnd, 0.45, 0.8); left = rnd() * (w - span); wf = rr(rnd, 0.75, 0.92); }
  else if (st.layout === 'overlap') { span = w * rr(rnd, 0.65, 0.9); left = rnd() * (w - span); wf = rr(rnd, 0.95, 1.25); }
  else if (st.layout === 'jitter') { jx = 0.25; jy = 0.13; }
  else if (st.layout === 'spread') { span = w * rr(rnd, 0.85, 0.98); left = (w - span) / 2; wf = rr(rnd, 0.4, 0.6); jx = 0.15; }
  const pitch = span / n;
  // per-char spacing variation
  const offs = [];
  for (let i = 0; i < n; i++) offs.push((rnd() - 0.5) * 2 * jx * pitch);
  const wavePh = rnd() * 6.28, waveF = rr(rnd, 0.5, 2);
  const centers = [];
  const inkBase = st.inverted ? (st.lowContrast ? rr(rnd, 120, 190) : rr(rnd, 170, 250)) : st.lowContrast ? rr(rnd, 70, 140) : rr(rnd, 0, 90);
  for (let i = 0; i < n; i++) {
    const sv = st.layout === 'jitter' ? rr(rnd, 0.85, 1.15) : rr(rnd, 0.95, 1.05);
    let gh = h * rr(rnd, st.heightFrac[0], st.heightFrac[1]) * sv;
    let gw = Math.min(gh * st.aspect * rr(rnd, 0.92, 1.08), pitch * wf * sv);
    gh = Math.min(gh, h * 0.92);
    const g = {
      cx: left + (i + 0.5) * pitch + offs[i],
      cy: h / 2 + (rnd() - 0.5) * 2 * jy * h + (st.baselineWave || 0) * h * Math.sin(wavePh + (waveF * i * 2 * PI) / n),
      gw, gh,
      ang: (rnd() - 0.5) * 2 * st.rot,
      sh: (st.shear || 0) + (rnd() - 0.5) * 2 * (st.shearVar || 0),
      thick: rr(rnd, st.thick[0], st.thick[1]) * Math.max(0.7, h / 40),
    };
    const cov = glyphCov(st, Number(label[i]), w, h, g, rnd);
    const ink = Math.max(0, Math.min(255, inkBase + rr(rnd, -25, 25)));
    for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + ink * cov[p];
    centers.push({ x: g.cx, y: g.cy, gw, gh });
  }
  const lineLum = () => (st.inverted ? rr(rnd, 90, 230) : rr(rnd, 30, 190));
  for (let l = 0; l < st.lines; l++) {
    const cov = new Float32Array(w * h);
    const ax = rnd() * w * 0.4, bx = w - rnd() * w * 0.4;
    drawSegs(cov, w, h, [[ax, rnd() * h, bx, rnd() * h]], rr(rnd, st.lineThick[0], st.lineThick[0] + st.lineThick[1]));
    const lum = lineLum();
    for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + lum * cov[p];
  }
  for (let a = 0; a < st.arcs; a++) {
    const cov = new Float32Array(w * h);
    const amp = rr(rnd, 0.08, 0.35) * h, freq = (rr(rnd, 0.5, 3) * 2 * PI) / w, ph = rnd() * 6.28, mid = rr(rnd, 0.25, 0.75) * h;
    const segs = [];
    let prev = null;
    for (let x = 0; x <= w; x += 2) {
      const pt = [x, mid + amp * Math.sin(freq * x + ph)];
      if (prev) segs.push([prev[0], prev[1], pt[0], pt[1]]);
      prev = pt;
    }
    drawSegs(cov, w, h, segs, rr(rnd, 0.8, 2.2));
    const lum = lineLum();
    for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + lum * cov[p];
  }
  for (let c = 0; c < st.circles; c++) {
    const cov = new Float32Array(w * h);
    const cx = rnd() * w, cy = rnd() * h, rx = rr(rnd, 0.2, 0.6) * h, ry = rx * rr(rnd, 0.6, 1.4);
    const pts = arc(cx, cy, rx, ry, 0, 2 * PI, 24);
    const segs = [];
    for (let i = 0; i + 1 < pts.length; i++) segs.push([pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]]);
    drawSegs(cov, w, h, segs, rr(rnd, 0.8, 1.8));
    const lum = lineLum();
    for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + lum * cov[p];
  }
  if (st.grid) {
    const step = rr(rnd, 5, 12), lum = lineLum(), a = rr(rnd, 0.2, 0.5);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (Math.floor(x % step) === 0 || Math.floor(y % step) === 0) gray[y * w + x] = gray[y * w + x] * (1 - a) + lum * a;
  }
  if (st.blur) {
    const tmp = Float32Array.from(gray);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0, c = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx >= 0 && xx < w && yy >= 0 && yy < h) { const wt = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1; s += wt * tmp[yy * w + xx]; c += wt; }
      }
      gray[y * w + x] = s / c;
    }
  }
  for (let d = 0; d < st.dotsN; d++) gray[Math.floor(rnd() * gray.length)] = rr(rnd, 0, 255);
  for (let p = 0; p < gray.length; p++) {
    const v = gray[p] + (rnd() + rnd() - 1) * st.noise;
    gray[p] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return { gray, w, h, label, centers };
}

// Fixed styles for my own held-out checks (layouts/fonts/degradations chosen to differ from the bench)
export const HOLDOUT = {
  h_round: { kind: 'stroke', font: 'round', w: 150, h: 44, layout: 'even', inverted: false, lowContrast: false, variantSeed: 2, jitterPts: 0.02, heightFrac: [0.55, 0.7], aspect: 0.6, rot: 0.2, shear: 0.1, shearVar: 0.05, thick: [1.4, 2.2], lines: 2, lineThick: [0.8, 0.6], arcs: 1, circles: 0, dotsN: 40, noise: 10, gradient: 0 },
  h_seven: { kind: 'stroke', font: 'seven', w: 110, h: 32, layout: 'tight', inverted: true, lowContrast: false, jitterPts: 0, heightFrac: [0.55, 0.7], aspect: 0.55, rot: 0.08, shear: 0.2, shearVar: 0.03, thick: [1.6, 2.4], lines: 3, lineThick: [0.7, 0.5], arcs: 0, circles: 1, dotsN: 30, noise: 12, gradient: 20 },
  h_bm68: { kind: 'bitmap', font: 'bm68', w: 130, h: 36, layout: 'jitter', inverted: false, lowContrast: true, dots: false, cellGap: 0, heightFrac: [0.5, 0.62], aspect: 0.7, rot: 0.15, shear: 0, shearVar: 0.05, thick: [1, 1], lines: 5, lineThick: [0.8, 0.8], arcs: 1, circles: 0, dotsN: 120, noise: 18, gradient: 30 },
  h_dots: { kind: 'bitmap', font: 'bm59', w: 120, h: 40, layout: 'even', inverted: false, lowContrast: false, dots: true, dotFill: 1.1, heightFrac: [0.6, 0.75], aspect: 0.55, rot: 0.25, shear: 0.15, shearVar: 0.05, thick: [1, 1], lines: 4, lineThick: [1, 1], arcs: 1, circles: 0, dotsN: 60, noise: 14, gradient: 0, blur: true },
  h_narrow: { kind: 'stroke', font: 'narrow', w: 100, h: 40, layout: 'overlap', inverted: false, lowContrast: false, variantSeed: 0, jitterPts: 0.03, heightFrac: [0.6, 0.78], aspect: 0.5, rot: 0.3, shear: 0.2, shearVar: 0.1, thick: [1.8, 2.6], lines: 3, lineThick: [1, 0.8], arcs: 2, circles: 0, dotsN: 50, noise: 12, gradient: 0 },
};
