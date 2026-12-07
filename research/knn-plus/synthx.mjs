// knn-plus research renderer (diagnostics + generalization checks only; NOT used by recognizer.js).
// 1) For the bench styles it reproduces research/bench/synth.mjs pixel-for-pixel (same RNG order) and
//    additionally returns the ground-truth glyph geometry, so segmentation error can be measured.
// 2) It adds HOLDOUT styles with fonts/layouts/sizes/degradations that do NOT exist in the bench
//    (own glyph shapes: 7-segment, 3x5 and bold 6x7 bitmaps, an angular hand-drawn stroke font),
//    used to check that the recognizer is not tuned to the bench styles.
import { STYLES as BENCH, mulberry32, corruptLabel } from '../bench/synth.mjs';
export { mulberry32, corruptLabel, BENCH };

const BITMAP = {
  0: ['01110', '10001', '10011', '10101', '11001', '10001', '01110'],
  1: ['00100', '01100', '00100', '00100', '00100', '00100', '01110'],
  2: ['01110', '10001', '00001', '00010', '00100', '01000', '11111'],
  3: ['11110', '00001', '00001', '01110', '00001', '00001', '11110'],
  4: ['00010', '00110', '01010', '10010', '11111', '00010', '00010'],
  5: ['11111', '10000', '11110', '00001', '00001', '10001', '01110'],
  6: ['00110', '01000', '10000', '11110', '10001', '10001', '01110'],
  7: ['11111', '00001', '00010', '00100', '01000', '01000', '01000'],
  8: ['01110', '10001', '10001', '01110', '10001', '10001', '01110'],
  9: ['01110', '10001', '10001', '01111', '00001', '00010', '01100'],
};
// holdout: tiny 3x5 font
const B35 = {
  0: ['111', '101', '101', '101', '111'], 1: ['110', '010', '010', '010', '111'], 2: ['111', '001', '111', '100', '111'],
  3: ['111', '001', '111', '001', '111'], 4: ['101', '101', '111', '001', '001'], 5: ['111', '100', '111', '001', '111'],
  6: ['111', '100', '111', '101', '111'], 7: ['111', '001', '001', '010', '010'], 8: ['111', '101', '111', '101', '111'],
  9: ['111', '101', '111', '001', '111'],
};
// holdout: bold 6x8 font
const B68 = {
  0: ['011110', '111111', '110011', '110011', '110011', '110011', '111111', '011110'],
  1: ['001100', '011100', '111100', '001100', '001100', '001100', '111111', '111111'],
  2: ['011110', '110011', '000011', '000110', '001100', '011000', '111111', '111111'],
  3: ['111110', '000011', '000011', '011110', '011110', '000011', '000011', '111110'],
  4: ['110000', '110000', '110110', '110110', '111111', '111111', '000110', '000110'],
  5: ['111111', '110000', '110000', '111110', '000011', '000011', '110011', '011110'],
  6: ['001110', '011000', '110000', '111110', '110011', '110011', '110011', '011110'],
  7: ['111111', '111111', '000011', '000110', '001100', '011000', '011000', '011000'],
  8: ['011110', '110011', '110011', '011110', '110011', '110011', '110011', '011110'],
  9: ['011110', '110011', '110011', '110011', '011111', '000011', '000110', '011100'],
};

function ellipse(cx, cy, rx, ry, k = 18, a0 = 0, a1 = Math.PI * 2) {
  const pts = [];
  for (let i = 0; i <= k; i++) {
    const a = a0 + (i / k) * (a1 - a0);
    pts.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)]);
  }
  return pts;
}
const SIX = [[0.78, 0.06], [0.45, 0.0], [0.2, 0.22], [0.13, 0.55], [0.22, 0.9], [0.52, 1.0], [0.82, 0.85], [0.84, 0.6], [0.55, 0.45], [0.25, 0.55], [0.15, 0.68]];
const STROKE = {
  0: [ellipse(0.5, 0.5, 0.36, 0.48)],
  1: [[[0.28, 0.2], [0.55, 0.0], [0.55, 1.0]], [[0.3, 1.0], [0.8, 1.0]]],
  2: [[[0.15, 0.25], [0.3, 0.04], [0.62, 0.0], [0.84, 0.2], [0.8, 0.45], [0.15, 1.0], [0.88, 1.0]]],
  3: [[[0.15, 0.08], [0.5, 0.0], [0.83, 0.14], [0.8, 0.38], [0.45, 0.5], [0.82, 0.62], [0.86, 0.86], [0.5, 1.0], [0.13, 0.9]]],
  4: [[[0.68, 1.0], [0.68, 0.0], [0.1, 0.7], [0.92, 0.7]]],
  5: [[[0.85, 0.0], [0.22, 0.0], [0.16, 0.46], [0.58, 0.38], [0.86, 0.58], [0.82, 0.88], [0.5, 1.0], [0.14, 0.9]]],
  6: [SIX],
  7: [[[0.1, 0.0], [0.9, 0.0], [0.38, 1.0]]],
  8: [ellipse(0.5, 0.25, 0.3, 0.24), ellipse(0.5, 0.72, 0.37, 0.28)],
  9: [SIX.map(([x, y]) => [1 - x, 1 - y])],
};
// holdout: angular hand-drawn font (different topology for 1/4/7/9, slashed 0, boxy 8)
const STROKE2 = {
  0: [[[0.3, 0], [0.7, 0], [0.9, 0.2], [0.9, 0.8], [0.7, 1], [0.3, 1], [0.1, 0.8], [0.1, 0.2], [0.3, 0]], [[0.25, 0.8], [0.75, 0.2]]],
  1: [[[0.3, 0.2], [0.6, 0], [0.6, 1]]],
  2: [[[0.12, 0.12], [0.85, 0.0], [0.85, 0.45], [0.12, 1.0], [0.9, 1.0]]],
  3: [[[0.12, 0], [0.88, 0], [0.45, 0.42], [0.85, 0.6], [0.85, 0.88], [0.5, 1], [0.12, 0.9]]],
  4: [[[0.6, 0], [0.1, 0.65], [0.9, 0.65]], [[0.7, 0.35], [0.7, 1.0]]],
  5: [[[0.85, 0], [0.2, 0], [0.2, 0.45], [0.8, 0.45], [0.85, 0.95], [0.15, 1]]],
  6: [[[0.8, 0], [0.2, 0.45], [0.15, 0.8], [0.4, 1], [0.8, 0.9], [0.85, 0.6], [0.5, 0.45], [0.2, 0.6]]],
  7: [[[0.1, 0], [0.9, 0], [0.45, 1]], [[0.35, 0.5], [0.8, 0.5]]],
  8: [[[0.2, 0], [0.8, 0], [0.8, 0.45], [0.2, 0.45], [0.2, 0]], [[0.12, 0.45], [0.88, 0.45], [0.88, 1], [0.12, 1], [0.12, 0.45]]],
  9: [ellipse(0.5, 0.28, 0.35, 0.28), [[0.85, 0.28], [0.8, 1.0]]],
};
// holdout: 7-segment font
const SEG = {
  a: [[0.18, 0.0], [0.82, 0.0]], b: [[0.9, 0.06], [0.9, 0.44]], c: [[0.9, 0.56], [0.9, 0.94]], d: [[0.18, 1.0], [0.82, 1.0]],
  e: [[0.1, 0.56], [0.1, 0.94]], f: [[0.1, 0.06], [0.1, 0.44]], g: [[0.18, 0.5], [0.82, 0.5]],
};
const SEGD = ['abcdef', 'bc', 'abged', 'abgcd', 'fgbc', 'afgcd', 'afgedc', 'abc', 'abcdefg', 'abcdfg'];
const SEG7 = {};
for (let d = 0; d < 10; d++) SEG7[d] = SEGD[d].split('').map((k) => SEG[k]);
// holdout: rounded "script" font (curvy, different 1/4/7)
const ROUND = {
  0: [ellipse(0.5, 0.5, 0.4, 0.5, 22)],
  1: [[[0.2, 0.25], [0.5, 0.0], [0.5, 1.0]], [[0.15, 1.0], [0.85, 1.0]]],
  2: [ellipse(0.5, 0.28, 0.36, 0.28, 10, Math.PI, Math.PI * 2.25).concat([[0.1, 1.0], [0.92, 1.0]])],
  3: [ellipse(0.48, 0.26, 0.34, 0.26, 10, -Math.PI * 0.9, Math.PI * 0.5), ellipse(0.48, 0.74, 0.38, 0.26, 10, -Math.PI * 0.5, Math.PI * 0.9)],
  4: [[[0.65, 1.0], [0.65, 0.0], [0.05, 0.72], [0.95, 0.72]]],
  5: [[[0.85, 0.0], [0.25, 0.0], [0.2, 0.42]], ellipse(0.5, 0.68, 0.37, 0.32, 12, -Math.PI * 0.85, Math.PI * 0.8)],
  6: [ellipse(0.5, 0.7, 0.36, 0.3, 14), [[0.14, 0.7], [0.3, 0.25], [0.7, 0.0]]],
  7: [[[0.08, 0.05], [0.92, 0.0], [0.6, 0.5], [0.45, 1.0]]],
  8: [ellipse(0.5, 0.26, 0.3, 0.26, 14), ellipse(0.5, 0.73, 0.38, 0.27, 14)],
  9: [ellipse(0.5, 0.3, 0.36, 0.3, 14), [[0.86, 0.3], [0.7, 0.75], [0.3, 1.0]]],
};

export const FONTS = {
  bitmap: { type: 'bitmap', map: BITMAP, cols: 5, rows: 7, aspect: 0.72 },
  b35: { type: 'bitmap', map: B35, cols: 3, rows: 5, aspect: 0.62 },
  b68: { type: 'bitmap', map: B68, cols: 6, rows: 8, aspect: 0.7 },
  stroke: { type: 'stroke', polys: STROKE },
  stroke2: { type: 'stroke', polys: STROKE2 },
  seg7: { type: 'stroke', polys: SEG7 },
  round: { type: 'stroke', polys: ROUND },
};

// Holdout styles: different fonts, sizes, layouts and degradations than the bench.
export const HOLDOUT = {
  seg7: { w: 130, h: 40, font: 'seg7', layout: 'even', rot: 0.1, shear: 0.15, lines: 4, arcs: 0, dots: 50, noise: 10, thick: [2.0, 3.0] },
  tiny35: { w: 90, h: 30, font: 'b35', layout: 'tight', rot: 0.12, shear: 0, lines: 2, arcs: 0, dots: 30, noise: 8 },
  bold68: { w: 150, h: 44, font: 'b68', layout: 'jitter', rot: 0.15, shear: 0.1, lines: 5, lineThick: [1, 1.8], arcs: 0, dots: 80, noise: 14, blur: 1 },
  thin2: { w: 150, h: 50, font: 'stroke2', layout: 'even', rot: 0.25, shear: 0.2, lines: 5, arcs: 1, dots: 100, noise: 12, thick: [1.0, 1.4] },
  gappyinv: { w: 160, h: 48, font: 'stroke2', layout: 'gappy', rot: 0.25, shear: 0.1, lines: 6, arcs: 2, dots: 120, noise: 16, inverted: true, gradient: true, thick: [2.2, 3.4] },
  roundgrid: { w: 120, h: 36, font: 'round', layout: 'even', rot: 0.25, shear: 0.15, lines: 3, arcs: 1, dots: 40, noise: 10, lowContrast: true, grid: 6, blur: 1, thick: [1.6, 2.4] },
  bigover: { w: 180, h: 56, font: 'round', layout: 'overlap', rot: 0.3, shear: 0.2, lines: 4, arcs: 1, dots: 80, noise: 12, thick: [2.5, 4.0] },
  right35: { w: 140, h: 40, font: 'b35', layout: 'right', rot: 0.08, shear: 0.2, lines: 3, arcs: 1, dots: 60, noise: 10 },
};

export const ALL_STYLES = { ...BENCH, ...HOLDOUT };

const rr = (rnd, a, b) => a + (b - a) * rnd();
const pick = (rnd, range, def) => (Array.isArray(range) ? rr(rnd, range[0], range[1]) : range === undefined ? def : range);
function randomLabel(rnd, n = 6) {
  let s = '';
  for (let i = 0; i < n; i++) s += Math.floor(rnd() * 10);
  return s;
}
function segDist2(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const L = dx * dx + dy * dy;
  let t = L ? ((px - ax) * dx + (py - ay) * dy) / L : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const ex = ax + t * dx - px, ey = ay + t * dy - py;
  return ex * ex + ey * ey;
}
const SS = 3;
function drawSegments(cov, w, h, segs, thick) {
  const r = thick / 2, r2 = r * r;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of segs) {
    x0 = Math.min(x0, s[0], s[2]); x1 = Math.max(x1, s[0], s[2]);
    y0 = Math.min(y0, s[1], s[3]); y1 = Math.max(y1, s[1], s[3]);
  }
  const xa = Math.max(0, Math.floor(x0 - r - 1)), xb = Math.min(w - 1, Math.ceil(x1 + r + 1));
  const ya = Math.max(0, Math.floor(y0 - r - 1)), yb = Math.min(h - 1, Math.ceil(y1 + r + 1));
  for (let y = ya; y <= yb; y++) {
    for (let x = xa; x <= xb; x++) {
      let hit = 0;
      for (let sy = 0; sy < SS; sy++) {
        for (let sx = 0; sx < SS; sx++) {
          const px = x + (sx + 0.5) / SS, py = y + (sy + 0.5) / SS;
          for (const s of segs) if (segDist2(px, py, s[0], s[1], s[2], s[3]) <= r2) { hit++; break; }
        }
      }
      if (hit) cov[y * w + x] = Math.max(cov[y * w + x], hit / (SS * SS));
    }
  }
}

function glyphCoverage(font, digit, w, h, g) {
  const cov = new Float32Array(w * h);
  const c = Math.cos(g.ang), s = Math.sin(g.ang);
  const fwd = (u, v) => {
    let lx = (u - 0.5) * g.gw;
    const ly = (v - 0.5) * g.gh;
    lx += g.sh * ly;
    return [g.cx + lx * c - ly * s, g.cy + lx * s + ly * c];
  };
  if (font.type === 'stroke') {
    const segs = [];
    for (const poly of font.polys[digit]) {
      for (let i = 0; i + 1 < poly.length; i++) {
        const a = fwd(poly[i][0], poly[i][1]);
        const b = fwd(poly[i + 1][0], poly[i + 1][1]);
        segs.push([a[0], a[1], b[0], b[1]]);
      }
    }
    drawSegments(cov, w, h, segs, g.thick);
  } else {
    const bm = font.map[digit];
    const R = Math.hypot(g.gw, g.gh) / 2 + 2;
    const xa = Math.max(0, Math.floor(g.cx - R)), xb = Math.min(w - 1, Math.ceil(g.cx + R));
    const ya = Math.max(0, Math.floor(g.cy - R)), yb = Math.min(h - 1, Math.ceil(g.cy + R));
    for (let y = ya; y <= yb; y++) {
      for (let x = xa; x <= xb; x++) {
        let hit = 0;
        for (let sy = 0; sy < SS; sy++) {
          for (let sx = 0; sx < SS; sx++) {
            const dx = x + (sx + 0.5) / SS - g.cx, dy = y + (sy + 0.5) / SS - g.cy;
            const rx0 = dx * c + dy * s, ry = -dx * s + dy * c;
            const rx = rx0 - g.sh * ry;
            const u = rx / g.gw + 0.5, v = ry / g.gh + 0.5;
            const cu = Math.floor(u * font.cols), cv = Math.floor(v * font.rows);
            if (cu >= 0 && cu < font.cols && cv >= 0 && cv < font.rows && bm[cv][cu] === '1') hit++;
          }
        }
        if (hit) cov[y * w + x] = hit / (SS * SS);
      }
    }
  }
  return cov;
}

function boxBlur(gray, w, h) {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0, c = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy >= 0 && yy < h && xx >= 0 && xx < w) { s += gray[yy * w + xx] * (dx || dy ? 1 : 2); c += dx || dy ? 1 : 2; }
      }
      out[y * w + x] = s / c;
    }
  }
  return out;
}

// Same as bench renderCaptcha (identical RNG order for bench styles) + glyph geometry + holdout extras.
export function renderX(styleName, rnd, n = 6) {
  const st = typeof styleName === 'string' ? ALL_STYLES[styleName] : styleName;
  if (!st) throw new Error('unknown style ' + styleName);
  const font = FONTS[st.font];
  const { w, h } = st;
  const label = randomLabel(rnd, n);
  let gray = new Float32Array(w * h);
  const bgBase = st.inverted ? rr(rnd, 35, 75) : rr(rnd, 205, 245);
  const gradAmt = st.gradient ? rr(rnd, -35, 35) : 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) gray[y * w + x] = bgBase + gradAmt * (x / w - 0.5);
  if (st.grid) {
    const step = st.grid, lum = st.inverted ? bgBase + 25 : bgBase - 25;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (x % step === 0 || y % step === 0) gray[y * w + x] = lum;
  }

  let pitch = w / n;
  let left = 0;
  let wf = rr(rnd, 0.58, 0.72);
  let gaps = null;
  if (st.layout === 'tight') {
    const span = w * rr(rnd, 0.55, 0.8);
    left = rnd() * (w - span);
    pitch = span / n;
    wf = rr(rnd, 0.72, 0.85);
  } else if (st.layout === 'overlap') {
    const span = w * rr(rnd, 0.72, 0.88);
    left = rnd() * (w - span);
    pitch = span / n;
    wf = rr(rnd, 1.0, 1.2);
  } else if (st.layout === 'right') {
    const span = w * rr(rnd, 0.5, 0.62);
    left = w - span - rr(rnd, 0, 0.08) * w;
    pitch = span / n;
    wf = rr(rnd, 0.75, 0.9);
  } else if (st.layout === 'gappy') {
    // random gaps between glyphs (some glyphs close together, some far apart)
    const raw = [];
    for (let i = 0; i < n; i++) raw.push(rr(rnd, 0.6, 1.5));
    const tot = raw.reduce((a, b) => a + b, 0);
    const span = w * rr(rnd, 0.8, 0.92);
    left = rnd() * (w - span);
    gaps = [];
    let acc = left;
    for (let i = 0; i < n; i++) { gaps.push(acc + (raw[i] / tot) * span * 0.5); acc += (raw[i] / tot) * span; }
    pitch = span / n;
    wf = rr(rnd, 0.6, 0.7);
  }
  const jitterX = st.layout === 'jitter' ? 0.25 : 0.12;
  const jitterY = st.layout === 'jitter' ? 0.12 : 0.06;
  const glyphs = [];
  for (let i = 0; i < n; i++) {
    const sizeVar = st.layout === 'jitter' ? rr(rnd, 0.85, 1.15) : rr(rnd, 0.95, 1.05);
    let gh = h * rr(rnd, 0.58, 0.74) * sizeVar;
    let gw = Math.min(gh * rr(rnd, 0.55, 0.68), pitch * wf * sizeVar);
    if (font.type === 'bitmap') gw = Math.min(gh * font.aspect, pitch * wf * sizeVar);
    gh = Math.min(gh, h * 0.86);
    const cx0 = gaps ? gaps[i] : left + (i + 0.5) * pitch;
    const g = {
      cx: cx0 + (rnd() - 0.5) * 2 * jitterX * pitch,
      cy: h / 2 + (rnd() - 0.5) * 2 * jitterY * h,
      gw, gh,
      ang: (rnd() - 0.5) * 2 * st.rot,
      sh: (rnd() - 0.5) * 2 * (st.shear || 0),
      thick: pick(rnd, st.thick, 2),
    };
    glyphs.push(g);
    const cov = glyphCoverage(font, label[i], w, h, g);
    let ink;
    if (st.inverted) ink = st.lowContrast ? rr(rnd, 150, 205) : rr(rnd, 190, 245);
    else ink = st.lowContrast ? rr(rnd, 95, 150) : rr(rnd, 25, 100);
    for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + ink * cov[p];
  }
  for (let l = 0; l < (st.lines || 0); l++) {
    const cov = new Float32Array(w * h);
    const ax = rnd() * w * 0.3, bx = w - rnd() * w * 0.3;
    drawSegments(cov, w, h, [[ax, rnd() * h, bx, rnd() * h]], pick(rnd, st.lineThick, 1.1));
    const lum = st.inverted ? rr(rnd, 120, 220) : rr(rnd, 60, 170);
    for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + lum * cov[p];
  }
  for (let a = 0; a < (st.arcs || 0); a++) {
    const cov = new Float32Array(w * h);
    const amp = rr(rnd, 0.1, 0.3) * h, freq = rr(rnd, 1, 3) * Math.PI * 2 / w, ph = rnd() * 6.28, mid = rr(rnd, 0.3, 0.7) * h;
    const segs = [];
    let prev = null;
    for (let x = 0; x <= w; x += 2) {
      const pt = [x, mid + amp * Math.sin(freq * x + ph)];
      if (prev) segs.push([prev[0], prev[1], pt[0], pt[1]]);
      prev = pt;
    }
    drawSegments(cov, w, h, segs, rr(rnd, 1, 1.8));
    const lum = st.inverted ? rr(rnd, 130, 220) : rr(rnd, 70, 160);
    for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + lum * cov[p];
  }
  for (let d = 0; d < (st.dots || 0); d++) gray[Math.floor(rnd() * gray.length)] = rr(rnd, 40, 220);
  for (let p = 0; p < gray.length; p++) {
    const v = gray[p] + (rnd() + rnd() - 1) * (st.noise || 0);
    gray[p] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  if (st.blur) gray = boxBlur(gray, w, h);
  return { gray, w, h, label, glyphs };
}
