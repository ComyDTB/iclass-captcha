// Research-only renderer for the segment/ experiments.
// 1) Reproduces research/bench/synth.mjs pixel-for-pixel for the bench styles, but ALSO returns the
//    ground-truth glyph geometry (center, size, angle) so segmentation error can be measured.
// 2) Adds extra fonts / layouts / degradations that are NOT in the bench ("holdout" styles), used only to
//    check that the segmenter generalizes. Nothing here is used inside recognizer.js.
import { STYLES as BENCH_STYLES, mulberry32, randomLabel, corruptLabel } from '../bench/synth.mjs';
export { mulberry32, corruptLabel };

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
// Holdout bitmap fonts (different shapes from the bench)
const BITMAP35 = {
  0: ['111', '101', '101', '101', '111'],
  1: ['010', '110', '010', '010', '111'],
  2: ['111', '001', '111', '100', '111'],
  3: ['111', '001', '011', '001', '111'],
  4: ['101', '101', '111', '001', '001'],
  5: ['111', '100', '111', '001', '111'],
  6: ['111', '100', '111', '101', '111'],
  7: ['111', '001', '010', '010', '010'],
  8: ['111', '101', '111', '101', '111'],
  9: ['111', '101', '111', '001', '111'],
};
const BITMAP_ALT = {
  0: ['011110', '110011', '110011', '110011', '110011', '110011', '011110'],
  1: ['001100', '011100', '001100', '001100', '001100', '001100', '001100'],
  2: ['011110', '110011', '000011', '000110', '001100', '011000', '111111'],
  3: ['111110', '000011', '000011', '011110', '000011', '000011', '111110'],
  4: ['000110', '001110', '011110', '110110', '111111', '000110', '000110'],
  5: ['111111', '110000', '111110', '000011', '000011', '110011', '011110'],
  6: ['011110', '110000', '110000', '111110', '110011', '110011', '011110'],
  7: ['111111', '000011', '000110', '001100', '001100', '001100', '001100'],
  8: ['011110', '110011', '110011', '011110', '110011', '110011', '011110'],
  9: ['011110', '110011', '110011', '011111', '000011', '000011', '011110'],
};
const BITMAPS = { bitmap: [BITMAP, 5, 7], bitmap35: [BITMAP35, 3, 5], bitmapAlt: [BITMAP_ALT, 6, 7] };

function ellipse(cx, cy, rx, ry, k = 18) {
  const pts = [];
  for (let i = 0; i <= k; i++) {
    const a = (i / k) * Math.PI * 2;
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
// Holdout stroke font: different construction for most digits
const STROKE2 = {
  0: [[[0.2, 0.0], [0.8, 0.0], [0.8, 1.0], [0.2, 1.0], [0.2, 0.0]], [[0.8, 0.1], [0.2, 0.9]]],
  1: [[[0.5, 0.0], [0.5, 1.0]], [[0.25, 0.25], [0.5, 0.0]]],
  2: [[[0.12, 0.2], [0.5, 0.0], [0.86, 0.2], [0.86, 0.4], [0.12, 1.0], [0.9, 1.0]]],
  3: [[[0.12, 0.0], [0.85, 0.0], [0.45, 0.42], [0.85, 0.6], [0.85, 0.85], [0.55, 1.0], [0.12, 0.92]]],
  4: [[[0.55, 0.0], [0.1, 0.65], [0.9, 0.65]], [[0.65, 0.35], [0.65, 1.0]]],
  5: [[[0.85, 0.0], [0.2, 0.0], [0.2, 0.45], [0.75, 0.45], [0.88, 0.7], [0.75, 1.0], [0.15, 1.0]]],
  6: [[[0.8, 0.0], [0.3, 0.3], [0.15, 0.7], [0.3, 1.0], [0.75, 1.0], [0.85, 0.72], [0.7, 0.5], [0.3, 0.5], [0.15, 0.7]]],
  7: [[[0.1, 0.0], [0.9, 0.0], [0.45, 1.0]], [[0.35, 0.5], [0.8, 0.5]]],
  8: [[[0.5, 0.48], [0.2, 0.3], [0.25, 0.04], [0.75, 0.04], [0.8, 0.3], [0.5, 0.48], [0.15, 0.7], [0.25, 1.0], [0.75, 1.0], [0.85, 0.7], [0.5, 0.48]]],
  9: [[[0.85, 0.5], [0.3, 0.5], [0.15, 0.28], [0.3, 0.0], [0.75, 0.0], [0.85, 0.28], [0.85, 0.5], [0.6, 1.0]]],
};
// 7-segment
const SEGP = { a: [[0.1, 0], [0.9, 0]], b: [[0.9, 0], [0.9, 0.5]], c: [[0.9, 0.5], [0.9, 1]], d: [[0.1, 1], [0.9, 1]], e: [[0.1, 0.5], [0.1, 1]], f: [[0.1, 0], [0.1, 0.5]], g: [[0.1, 0.5], [0.9, 0.5]] };
const SEG_ON = { 0: 'abcdef', 1: 'bc', 2: 'abged', 3: 'abgcd', 4: 'fgbc', 5: 'afgcd', 6: 'afgedc', 7: 'abc', 8: 'abcdefg', 9: 'abcdfg' };
const SEG7 = {};
for (let d = 0; d < 10; d++) SEG7[d] = SEG_ON[d].split('').map((k) => SEGP[k]);
const STROKES = { stroke: STROKE, stroke2: STROKE2, seg7: SEG7 };

export const HOLDOUT = {
  // big 7-segment, thick strokes, jittered
  big7: { w: 150, h: 50, font: 'seg7', layout: 'jitter', rot: 0.15, shear: 0.2, lines: 5, lineThick: [1, 2], arcs: 0, dots: 80, noise: 10, thick: [3, 4.5] },
  // tiny 3x5 bitmap, low resolution
  tiny35: { w: 80, h: 24, font: 'bitmap35', layout: 'even', rot: 0.1, shear: 0, lines: 2, arcs: 0, dots: 30, noise: 6 },
  // alternative stroke font, light-on-dark (not low contrast), vertical gradient
  altinv: { w: 130, h: 42, font: 'stroke2', layout: 'jitter', rot: 0.25, shear: 0.15, lines: 5, arcs: 2, dots: 60, noise: 12, inverted: true, vgrad: true, thick: [1.8, 2.6] },
  // fixed slot positions with wide margins, blurred, thick interference lines
  fixedgap: { w: 150, h: 40, font: 'stroke2', layout: 'fixed', rot: 0.2, shear: 0.1, lines: 6, lineThick: [1.3, 1.8], arcs: 0, dots: 50, noise: 10, blur: true, thick: [2, 3] },
  // bold bitmap, touching neighbours
  boldtouch: { w: 110, h: 32, font: 'bitmapAlt', layout: 'touch', rot: 0.12, shear: 0.1, lines: 3, arcs: 1, dots: 40, noise: 10 },
  // thin stroke font with heavy curved clutter, small
  thinarc: { w: 110, h: 34, font: 'stroke', layout: 'jitter', rot: 0.3, shear: 0.15, lines: 2, arcs: 3, dots: 120, noise: 14, thick: [1.3, 1.8], gradient: true },
};
export const STYLES = { ...BENCH_STYLES };

const rr = (rnd, a, b) => a + (b - a) * rnd();
const pick = (rnd, range, def) => (Array.isArray(range) ? rr(rnd, range[0], range[1]) : range === undefined ? def : range);

function segDist2(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const L = dx * dx + dy * dy;
  let t = L ? ((px - ax) * dx + (py - ay) * dy) / L : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const ex = ax + t * dx - px;
  const ey = ay + t * dy - py;
  return ex * ex + ey * ey;
}
const SS = 3;
function drawSegments(cov, w, h, segs, thick) {
  const r = thick / 2;
  const r2 = r * r;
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
          const px = x + (sx + 0.5) / SS;
          const py = y + (sy + 0.5) / SS;
          for (const s of segs) {
            if (segDist2(px, py, s[0], s[1], s[2], s[3]) <= r2) { hit++; break; }
          }
        }
      }
      if (hit) cov[y * w + x] = Math.max(cov[y * w + x], hit / (SS * SS));
    }
  }
}

function glyphCoverage(style, digit, w, h, g) {
  const cov = new Float32Array(w * h);
  const c = Math.cos(g.ang), s = Math.sin(g.ang);
  const fwd = (u, v) => {
    let lx = (u - 0.5) * g.gw;
    const ly = (v - 0.5) * g.gh;
    lx += g.sh * ly;
    return [g.cx + lx * c - ly * s, g.cy + lx * s + ly * c];
  };
  if (STROKES[style.font]) {
    const segs = [];
    for (const poly of STROKES[style.font][digit]) {
      for (let i = 0; i + 1 < poly.length; i++) {
        const a = fwd(poly[i][0], poly[i][1]);
        const b = fwd(poly[i + 1][0], poly[i + 1][1]);
        segs.push([a[0], a[1], b[0], b[1]]);
      }
    }
    drawSegments(cov, w, h, segs, g.thick);
  } else {
    const [font, BW, BH] = BITMAPS[style.font];
    const bm = font[digit];
    const R = Math.hypot(g.gw, g.gh) / 2 + 2;
    const xa = Math.max(0, Math.floor(g.cx - R)), xb = Math.min(w - 1, Math.ceil(g.cx + R));
    const ya = Math.max(0, Math.floor(g.cy - R)), yb = Math.min(h - 1, Math.ceil(g.cy + R));
    for (let y = ya; y <= yb; y++) {
      for (let x = xa; x <= xb; x++) {
        let hit = 0;
        for (let sy = 0; sy < SS; sy++) {
          for (let sx = 0; sx < SS; sx++) {
            const dx = x + (sx + 0.5) / SS - g.cx;
            const dy = y + (sy + 0.5) / SS - g.cy;
            const rx0 = dx * c + dy * s;
            const ry = -dx * s + dy * c;
            const rx = rx0 - g.sh * ry;
            const u = rx / g.gw + 0.5;
            const v = ry / g.gh + 0.5;
            const cu = Math.floor(u * BW), cv = Math.floor(v * BH);
            if (cu >= 0 && cu < BW && cv >= 0 && cv < BH && bm[cv][cu] === '1') hit++;
          }
        }
        if (hit) cov[y * w + x] = hit / (SS * SS);
      }
    }
  }
  return cov;
}

// returns { gray, w, h, label, glyphs:[{cx,cy,gw,gh,ang,sh,x0,x1,y0,y1}] } ; x0..y1 = ink bbox of that glyph
export function renderCaptchaGT(styleName, rnd, n = 6) {
  const st = typeof styleName === 'string' ? (STYLES[styleName] || HOLDOUT[styleName]) : styleName;
  if (!st) throw new Error('unknown style ' + styleName);
  const { w, h } = st;
  const label = randomLabel(rnd, n);
  const gray = new Float32Array(w * h);
  const bgBase = st.inverted ? rr(rnd, 35, 75) : rr(rnd, 205, 245);
  const gradAmt = st.gradient ? rr(rnd, -35, 35) : 0;
  const vgradAmt = st.vgrad ? rr(rnd, -30, 30) : 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) gray[y * w + x] = bgBase + gradAmt * (x / w - 0.5) + vgradAmt * (y / h - 0.5);

  let pitch = w / n;
  let left = 0;
  let wf = rr(rnd, 0.58, 0.72);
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
  } else if (st.layout === 'touch') {
    const span = w * rr(rnd, 0.6, 0.8);
    left = rnd() * (w - span);
    pitch = span / n;
    wf = rr(rnd, 0.9, 1.0);
  } else if (st.layout === 'fixed') {
    const span = w * 0.7;
    left = w * 0.12;
    pitch = span / n;
    wf = rr(rnd, 0.6, 0.7);
  }
  const jitterX = st.layout === 'jitter' ? 0.25 : st.layout === 'fixed' ? 0.05 : 0.12;
  const jitterY = st.layout === 'jitter' ? 0.12 : 0.06;
  const glyphs = [];
  const isStroke = !!STROKES[st.font];

  for (let i = 0; i < n; i++) {
    const sizeVar = st.layout === 'jitter' ? rr(rnd, 0.85, 1.15) : rr(rnd, 0.95, 1.05);
    let gh = h * rr(rnd, 0.58, 0.74) * sizeVar;
    let gw = Math.min(gh * rr(rnd, 0.55, 0.68), pitch * wf * sizeVar);
    if (!isStroke) gw = Math.min(gh * 0.72, pitch * wf * sizeVar);
    gh = Math.min(gh, h * 0.86);
    const g = {
      cx: left + (i + 0.5) * pitch + (rnd() - 0.5) * 2 * jitterX * pitch,
      cy: h / 2 + (rnd() - 0.5) * 2 * jitterY * h,
      gw, gh,
      ang: (rnd() - 0.5) * 2 * st.rot,
      sh: (rnd() - 0.5) * 2 * (st.shear || 0),
      thick: pick(rnd, st.thick, 2),
    };
    const cov = glyphCoverage(st, label[i], w, h, g);
    let ink;
    if (st.inverted) ink = st.lowContrast ? rr(rnd, 150, 205) : rr(rnd, 190, 245);
    else ink = st.lowContrast ? rr(rnd, 95, 150) : rr(rnd, 25, 100);
    let x0 = w, x1 = -1, y0 = h, y1 = -1;
    for (let p = 0; p < gray.length; p++) {
      if (cov[p]) {
        gray[p] = gray[p] * (1 - cov[p]) + ink * cov[p];
        if (cov[p] > 0.3) {
          const x = p % w, y = (p / w) | 0;
          if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        }
      }
    }
    glyphs.push({ ...g, x0, x1, y0, y1, bcx: (x0 + x1 + 1) / 2, bcy: (y0 + y1 + 1) / 2 });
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
  if (st.blur) {
    const tmp = Float32Array.from(gray);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0, c = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        const wt = (dx ? 1 : 2) * (dy ? 1 : 2);
        s += tmp[yy * w + xx] * wt; c += wt;
      }
      gray[y * w + x] = s / c;
    }
  }
  for (let d = 0; d < (st.dots || 0); d++) gray[Math.floor(rnd() * gray.length)] = rr(rnd, 40, 220);
  for (let p = 0; p < gray.length; p++) {
    const v = gray[p] + (rnd() + rnd() - 1) * (st.noise || 0);
    gray[p] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return { gray, w, h, label, glyphs };
}
