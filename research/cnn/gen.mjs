// Synthetic captcha generator for cnn/ pretraining and holdout evaluation.
// v2 (used for ckpt L2+): adds lineDark (interference darker than the ink). gen-v1.mjs = generator used for L1.
// Independent of research/bench/synth.mjs (own fonts in fonts.mjs, own renderer, much wider parameter ranges).
// renderStyled(style, rnd) -> { gray: Float32Array, w, h, label, cx: number[], gw: number[] }  (cx = glyph centers, px)
// randomStyle(rnd) -> a fully random pretraining style (pretraining fonts only)
// HOLDOUT: fixed styles built from holdout fonts that are never used for pretraining.
import { STROKE_P, STROKE_H, BITMAPS_P, BITMAP_H, seg7 } from './fonts.mjs';

export function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rr = (rnd, a, b) => a + (b - a) * rnd();
const pick = (rnd, v) => (Array.isArray(v) ? rr(rnd, v[0], v[1]) : v);
const choice = (rnd, arr) => arr[Math.floor(rnd() * arr.length)];
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

/* ---------------- glyph geometry ---------------- */

function arcPoints(pr, boxP, out) {
  const span = pr.a1 - pr.a0;
  const k = Math.max(6, Math.ceil(Math.abs(span) / 12));
  for (let i = 0; i <= k; i++) {
    const a = ((pr.a0 + (span * i) / k) * Math.PI) / 180;
    const c = Math.cos(a), s = Math.sin(a);
    const e = 2 / boxP;
    out.push([pr.cx + pr.rx * Math.sign(c) * Math.pow(Math.abs(c), e), pr.cy + pr.ry * Math.sign(s) * Math.pow(Math.abs(s), e)]);
  }
}

// glyph strokes -> polylines in unit coords
function glyphPolylines(def, boxP) {
  const lines = [];
  for (const stroke of def) {
    const pts = [];
    for (const pr of stroke) {
      if (pr.t === 'L') for (const p of pr.p) pts.push([p[0], p[1]]);
      else arcPoints(pr, boxP, pts);
    }
    lines.push(pts);
  }
  return lines;
}

// smooth random warp field in unit coords (elastic jitter of the skeleton)
function makeElastic(rnd, amp) {
  const f = [rr(rnd, 1, 3), rr(rnd, 1, 3), rr(rnd, 1, 3), rr(rnd, 1, 3)];
  const p = [rnd() * 6.28, rnd() * 6.28, rnd() * 6.28, rnd() * 6.28];
  const a = [amp * (rnd() - 0.5) * 2, amp * (rnd() - 0.5) * 2, amp * (rnd() - 0.5) * 2, amp * (rnd() - 0.5) * 2];
  return (u, v) => [u + a[0] * Math.sin(f[0] * v * 3.14 + p[0]) + a[1] * Math.sin(f[1] * u * 3.14 + p[1]), v + a[2] * Math.sin(f[2] * u * 3.14 + p[2]) + a[3] * Math.sin(f[3] * v * 3.14 + p[3])];
}

function makeXform(g) {
  const c = Math.cos(g.ang), s = Math.sin(g.ang);
  return (u, v) => {
    let lx = (u - 0.5) * g.gw;
    const ly = (v - 0.5) * g.gh;
    lx += g.sh * ly;
    return [g.cx + lx * c - ly * s, g.cy + lx * s + ly * c];
  };
}

function segDist2(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const L = dx * dx + dy * dy;
  let t = L ? ((px - ax) * dx + (py - ay) * dy) / L : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const ex = ax + t * dx - px, ey = ay + t * dy - py;
  return ex * ex + ey * ey;
}

// coverage of a set of segments [x0,y0,x1,y1,thick] (pixel coords, pixel centers at +0.5)
function drawSegs(cov, w, h, segs) {
  for (const s of segs) {
    const r = s[4] / 2;
    const xa = Math.max(0, Math.floor(Math.min(s[0], s[2]) - r - 1)), xb = Math.min(w - 1, Math.ceil(Math.max(s[0], s[2]) + r + 1));
    const ya = Math.max(0, Math.floor(Math.min(s[1], s[3]) - r - 1)), yb = Math.min(h - 1, Math.ceil(Math.max(s[1], s[3]) + r + 1));
    const cap = Math.min(1, s[4]);
    for (let y = ya; y <= yb; y++) {
      for (let x = xa; x <= xb; x++) {
        const d = Math.sqrt(segDist2(x + 0.5, y + 0.5, s[0], s[1], s[2], s[3]));
        const c = clamp(r + 0.5 - d, 0, cap);
        if (c > cov[y * w + x]) cov[y * w + x] = c;
      }
    }
  }
}

function strokeGlyphCov(def, g, f, w, h, rnd) {
  const el = f.elastic > 0 ? makeElastic(rnd, f.elastic) : null;
  const X = makeXform(g);
  const segsFor = (thickMul) => {
    const segs = [];
    for (const pl of glyphPolylines(def, f.boxP)) {
      const P = pl.map(([u, v]) => (el ? X(...el(u, v)) : X(u, v)));
      for (let i = 0; i + 1 < P.length; i++) {
        let t = g.thick * thickMul;
        if (f.calli > 0) {
          const ang = Math.atan2(P[i + 1][1] - P[i][1], P[i + 1][0] - P[i][0]);
          t *= 1 - f.calli + f.calli * Math.abs(Math.sin(ang - f.calliAng)) * 1.6;
        }
        segs.push([P[i][0], P[i][1], P[i + 1][0], P[i + 1][1], Math.max(0.6, t)]);
      }
    }
    return segs;
  };
  const cov = new Float32Array(w * h);
  drawSegs(cov, w, h, segsFor(1));
  if (f.outline && g.thick >= 3.2) {
    const inner = new Float32Array(w * h);
    drawSegs(inner, w, h, segsFor((g.thick - 2 * f.outlineW) / g.thick));
    for (let i = 0; i < cov.length; i++) cov[i] = clamp(cov[i] - inner[i], 0, 1);
  }
  return cov;
}

function bitmapGlyphCov(bm, g, f, w, h) {
  const rows = bm.length, cols = bm[0].length;
  const cov = new Float32Array(w * h);
  const c = Math.cos(g.ang), s = Math.sin(g.ang);
  const R = Math.hypot(g.gw, g.gh) / 2 + 2;
  const xa = Math.max(0, Math.floor(g.cx - R)), xb = Math.min(w - 1, Math.ceil(g.cx + R));
  const ya = Math.max(0, Math.floor(g.cy - R)), yb = Math.min(h - 1, Math.ceil(g.cy + R));
  const SS = 3;
  for (let y = ya; y <= yb; y++) {
    for (let x = xa; x <= xb; x++) {
      let hit = 0;
      for (let sy = 0; sy < SS; sy++) {
        for (let sx = 0; sx < SS; sx++) {
          const dx = x + (sx + 0.5) / SS - g.cx, dy = y + (sy + 0.5) / SS - g.cy;
          const ry = -dx * s + dy * c;
          const rx = dx * c + dy * s - g.sh * ry;
          const u = rx / g.gw + 0.5, v = ry / g.gh + 0.5;
          const fu = u * cols, fv = v * rows;
          const cu = Math.floor(fu), cv = Math.floor(fv);
          if (cu < 0 || cu >= cols || cv < 0 || cv >= rows || bm[cv][cu] !== '1') continue;
          if (f.dot) {
            const du = fu - cu - 0.5, dv = fv - cv - 0.5;
            if (du * du + dv * dv <= f.dotR * f.dotR) hit++;
          } else if (f.cellFill < 1) {
            if (Math.abs(fu - cu - 0.5) <= f.cellFill / 2 && Math.abs(fv - cv - 0.5) <= f.cellFill / 2) hit++;
          } else hit++;
        }
      }
      if (hit) cov[y * w + x] = hit / (SS * SS);
    }
  }
  return cov;
}

function glyphCov(font, digit, g, w, h, rnd) {
  if (font.kind === 'bitmap') return bitmapGlyphCov(font.set[digit], g, font, w, h);
  if (font.kind === 'seg7') return strokeGlyphCov(seg7(digit, font.gap), g, { ...font, boxP: 2 }, w, h, rnd);
  const variants = font.set[digit];
  const vi = font.variant && font.variant[digit] !== undefined ? font.variant[digit] : Math.floor(rnd() * variants.length);
  return strokeGlyphCov(variants[vi % variants.length], g, font, w, h, rnd);
}

/* ---------------- full captcha ---------------- */

function blend(gray, cov, lum) {
  for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + lum * cov[p];
}

export function renderStyled(st, rnd) {
  const n = st.n || 6;
  const h = Math.round(pick(rnd, st.h));
  const w = Math.round(st.aspect ? h * pick(rnd, st.aspect) : pick(rnd, st.w));
  let label = '';
  for (let i = 0; i < n; i++) label += Math.floor(rnd() * 10);
  const gray = new Float32Array(w * h);
  const light = st.polarity === 'light' || (st.polarity === 'either' && rnd() < 0.3);
  const bgBase = light ? rr(rnd, 10, 90) : rr(rnd, 160, 250);
  const gradAmt = pick(rnd, st.gradient || 0) * (rnd() < 0.5 ? -1 : 1);
  const gradAng = rnd() * Math.PI * 2;
  const tex = pick(rnd, st.texture || 0);
  const tf = [rr(rnd, 0.05, 0.3), rr(rnd, 0.05, 0.3), rnd() * 6.28, rnd() * 6.28];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const gx = (x / w - 0.5) * Math.cos(gradAng) + (y / h - 0.5) * Math.sin(gradAng) * (h / w);
      gray[y * w + x] = bgBase + gradAmt * gx + (tex ? tex * Math.sin(tf[0] * x + tf[2]) * Math.sin(tf[1] * y + tf[3]) : 0);
    }
  }
  // contrast: ink luminance relative to background
  const contrast = pick(rnd, st.contrast || [90, 200]);
  const inkBase = light ? clamp(bgBase + contrast, 0, 255) : clamp(bgBase - contrast, 0, 255);

  // layout
  const span = w * pick(rnd, st.span || [0.75, 0.95]);
  const left = rnd() * (w - span);
  const pitch = span / n;
  const wf = pick(rnd, st.wf || [0.55, 0.75]);
  const gapVar = pick(rnd, st.gapVar || 0);
  const pos = [];
  let acc = 0;
  const gaps = [];
  for (let i = 0; i < n; i++) gaps.push(1 + (rnd() - 0.5) * 2 * gapVar);
  const gsum = gaps.reduce((a, b) => a + b, 0);
  for (let i = 0; i < n; i++) {
    pos.push(left + ((acc + gaps[i] / 2) / gsum) * span);
    acc += gaps[i];
  }
  const jx = pick(rnd, st.jitterX || 0.1), jy = pick(rnd, st.jitterY || 0.06);
  const ghFrac = pick(rnd, st.gh || [0.58, 0.74]);
  const aspectG = pick(rnd, st.glyphAspect || [0.55, 0.68]);
  const font = typeof st.font === 'function' ? st.font(rnd) : st.font;
  const thickFrac = pick(rnd, st.thick || [0.07, 0.12]);
  const rotMax = pick(rnd, st.rot || 0.2), shMax = pick(rnd, st.shear || 0);
  const shBase = (rnd() - 0.5) * 2 * pick(rnd, st.slant || 0);
  const cxs = [], gws = [];
  for (let i = 0; i < n; i++) {
    const sv = rr(rnd, 1 - (st.sizeVar || 0.05), 1 + (st.sizeVar || 0.05));
    let gh = h * ghFrac * sv;
    let gw = Math.min(gh * aspectG, pitch * wf * sv * 1.0);
    if (font.kind === 'bitmap') gw = Math.min(gh * aspectG * (font.set[0][0].length / font.set[0].length) * 1.3, pitch * wf * sv);
    gh = Math.min(gh, h * 0.92);
    const g = {
      cx: pos[i] + (rnd() - 0.5) * 2 * jx * pitch,
      cy: h / 2 + (rnd() - 0.5) * 2 * jy * h,
      gw, gh,
      ang: (rnd() - 0.5) * 2 * rotMax,
      sh: shBase + (rnd() - 0.5) * 2 * shMax,
      thick: Math.max(0.8, thickFrac * gh * rr(rnd, 0.9, 1.1)),
    };
    // keep glyph inside the canvas horizontally (most of it)
    g.cx = clamp(g.cx, gw * 0.45, w - gw * 0.45);
    g.cy = clamp(g.cy, gh * 0.45, h - gh * 0.45);
    const cov = glyphCov(font, label[i], g, w, h, rnd);
    const ink = clamp(inkBase + (rnd() - 0.5) * 2 * (st.inkVar || 15), 0, 255);
    blend(gray, cov, ink);
    cxs.push(g.cx);
    gws.push(gw);
  }

  const lumNear = () => {
    // interference luminance: between background and ink, sometimes equal to ink
    const u = rnd(), same = st.lineSameInk || 0.25;
    const t = u < same ? rr(rnd, 0.85, 1.05) : u < same + (st.lineDark || 0) ? rr(rnd, 1.05, 1.6) : rr(rnd, 0.3, 0.9);
    return clamp(bgBase + (inkBase - bgBase) * t, 0, 255);
  };
  // straight lines
  const nLines = Math.round(pick(rnd, st.lines || 0));
  for (let l = 0; l < nLines; l++) {
    const cov = new Float32Array(w * h);
    const full = rnd() < 0.7;
    const ax = full ? rnd() * w * 0.3 : rnd() * w, bx = full ? w - rnd() * w * 0.3 : rnd() * w;
    drawSegs(cov, w, h, [[ax, rnd() * h, bx, rnd() * h, pick(rnd, st.lineThick || [0.8, 1.6])]]);
    blend(gray, cov, lumNear());
  }
  // sine arcs / wavy curves
  const nArcs = Math.round(pick(rnd, st.arcs || 0));
  for (let a = 0; a < nArcs; a++) {
    const cov = new Float32Array(w * h);
    const amp = rr(rnd, 0.08, 0.35) * h, freq = (rr(rnd, 0.5, 3) * Math.PI * 2) / w, ph = rnd() * 6.28, mid = rr(rnd, 0.25, 0.75) * h;
    const t = pick(rnd, st.arcThick || [1, 2]);
    const segs = [];
    let prev = null;
    const x0 = rnd() < 0.7 ? 0 : rnd() * w * 0.5, x1 = rnd() < 0.7 ? w : w * rr(rnd, 0.5, 1);
    for (let x = x0; x <= x1; x += 2) {
      const pt = [x, mid + amp * Math.sin(freq * x + ph)];
      if (prev) segs.push([prev[0], prev[1], pt[0], pt[1], t]);
      prev = pt;
    }
    drawSegs(cov, w, h, segs);
    blend(gray, cov, lumNear());
  }
  // small ellipses / circles
  const nCirc = Math.round(pick(rnd, st.circles || 0));
  for (let c = 0; c < nCirc; c++) {
    const cov = new Float32Array(w * h);
    const cx = rnd() * w, cy = rnd() * h, rx = rr(rnd, 0.1, 0.4) * h, ry = rr(rnd, 0.1, 0.4) * h;
    const segs = [];
    for (let k = 0; k < 16; k++) {
      const a0 = (k / 16) * 6.283, a1 = ((k + 1) / 16) * 6.283;
      segs.push([cx + rx * Math.cos(a0), cy + ry * Math.sin(a0), cx + rx * Math.cos(a1), cy + ry * Math.sin(a1), rr(rnd, 0.8, 1.6)]);
    }
    drawSegs(cov, w, h, segs);
    blend(gray, cov, lumNear());
  }
  // dots
  const nDots = Math.round(pick(rnd, st.dots || 0) * (w * h) / 4000);
  for (let d = 0; d < nDots; d++) {
    const p = Math.floor(rnd() * gray.length);
    gray[p] = rnd() < 0.5 ? rr(rnd, 0, 255) : lumNear();
    if (st.bigDots && rnd() < 0.3 && p + 1 < gray.length) gray[p + 1] = gray[p];
  }
  // warp (inverse mapping)
  let out = gray;
  const warp = pick(rnd, st.warp || 0);
  if (warp > 0) {
    const ax = warp * rr(rnd, 0.3, 1), ay = warp * rr(rnd, 0.3, 1) * 0.6;
    const ly = rr(rnd, 0.6, 2) * h, lx = rr(rnd, 0.3, 1) * w;
    const p1 = rnd() * 6.28, p2 = rnd() * 6.28;
    const dx = (y) => ax * Math.sin((2 * Math.PI * y) / ly + p1);
    const dy = (x) => ay * Math.sin((2 * Math.PI * x) / lx + p2);
    out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const sx = clamp(x + dx(y), 0, w - 1.001), sy = clamp(y + dy(x), 0, h - 1.001);
        const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
        const i0 = y0 * w + x0;
        out[y * w + x] = (gray[i0] * (1 - fx) + gray[i0 + 1] * fx) * (1 - fy) + (gray[i0 + w] * (1 - fx) + gray[i0 + w + 1] * fx) * fy;
      }
    }
    for (let i = 0; i < n; i++) cxs[i] = clamp(cxs[i] - dx(h / 2), 0, w);
  }
  // blur
  if (rnd() < (st.blur || 0)) {
    const tmp = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const a = out[y * w + Math.max(0, x - 1)], b = out[y * w + x], c = out[y * w + Math.min(w - 1, x + 1)];
      tmp[y * w + x] = (a + 2 * b + c) / 4;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const a = tmp[Math.max(0, y - 1) * w + x], b = tmp[y * w + x], c = tmp[Math.min(h - 1, y + 1) * w + x];
      out[y * w + x] = (a + 2 * b + c) / 4;
    }
  }
  // pixel noise
  const noise = pick(rnd, st.noise || 0);
  for (let p = 0; p < out.length; p++) {
    const v = out[p] + (rnd() + rnd() - 1) * noise;
    out[p] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return { gray: out, w, h, label, cx: cxs, gw: gws };
}

/* ---------------- random pretraining styles ---------------- */

export function randomFont(rnd) {
  const r = rnd();
  if (r < 0.55) {
    // stroke font, one variant per digit fixed for the whole captcha (like a real font), sometimes mixed
    const variant = {};
    if (rnd() < 0.8) for (let d = 0; d < 10; d++) variant[d] = Math.floor(rnd() * 4);
    return {
      kind: 'stroke', set: STROKE_P, variant, boxP: rnd() < 0.6 ? rr(rnd, 1.8, 2.4) : rr(rnd, 2.4, 6),
      elastic: rnd() < 0.5 ? rr(rnd, 0, 0.03) : rr(rnd, 0.03, 0.08),
      calli: rnd() < 0.3 ? rr(rnd, 0.3, 0.8) : 0, calliAng: rnd() * Math.PI,
      outline: rnd() < 0.08, outlineW: rr(rnd, 0.9, 1.4),
    };
  }
  if (r < 0.65) return { kind: 'seg7', gap: rr(rnd, 0, 0.12), elastic: rr(rnd, 0, 0.03), calli: 0, boxP: 2 };
  const name = choice(rnd, Object.keys(BITMAPS_P));
  const dot = rnd() < 0.2;
  return { kind: 'bitmap', set: BITMAPS_P[name], dot, dotR: rr(rnd, 0.35, 0.55), cellFill: rnd() < 0.2 ? rr(rnd, 0.7, 0.95) : 1 };
}

export function randomStyle(rnd) {
  const font = randomFont(rnd);
  const lay = rnd();
  let span, wf, jitterX, gapVar;
  if (lay < 0.4) { span = rr(rnd, 0.7, 0.98); wf = rr(rnd, 0.5, 0.8); jitterX = rr(rnd, 0, 0.15); gapVar = rr(rnd, 0, 0.15); } // even
  else if (lay < 0.6) { span = rr(rnd, 0.4, 0.75); wf = rr(rnd, 0.7, 0.95); jitterX = rr(rnd, 0, 0.12); gapVar = rr(rnd, 0, 0.15); } // tight
  else if (lay < 0.8) { span = rr(rnd, 0.55, 0.92); wf = rr(rnd, 0.95, 1.3); jitterX = rr(rnd, 0, 0.12); gapVar = rr(rnd, 0, 0.15); } // overlap
  else { span = rr(rnd, 0.6, 0.98); wf = rr(rnd, 0.5, 0.9); jitterX = rr(rnd, 0.15, 0.3); gapVar = rr(rnd, 0.1, 0.35); } // jitter
  const heavy = rnd();
  const lowC = rnd() < 0.25;
  return {
    n: rnd() < 0.8 ? 6 : choice(rnd, [4, 5, 7, 8]),
    h: rr(rnd, 20, 64), aspect: rr(rnd, 2.4, 5.5),
    polarity: 'either',
    contrast: lowC ? rr(rnd, 40, 90) : rr(rnd, 90, 220),
    inkVar: rr(rnd, 0, 40),
    gradient: rnd() < 0.4 ? rr(rnd, 0, 50) : 0,
    texture: rnd() < 0.25 ? rr(rnd, 0, 25) : 0,
    span, wf, jitterX, gapVar, jitterY: rr(rnd, 0, 0.15),
    gh: rr(rnd, 0.4, 0.88), glyphAspect: rr(rnd, 0.45, 0.85), sizeVar: rr(rnd, 0, 0.18),
    thick: rnd() < 0.15 ? rr(rnd, 0.14, 0.22) : rr(rnd, 0.05, 0.14),
    rot: rr(rnd, 0, 0.5), shear: rr(rnd, 0, 0.3), slant: rnd() < 0.3 ? rr(rnd, 0, 0.35) : 0,
    font,
    lines: heavy < 0.15 ? 0 : heavy < 0.75 || lowC ? rr(rnd, 1, 5) : rr(rnd, 4, 9),
    lineThick: rnd() < 0.7 ? [0.7, 1.6] : [1, 3],
    lineSameInk: rr(rnd, 0, 0.5),
    lineDark: rnd() < 0.3 ? rr(rnd, 0.1, 0.5) : 0, // v2: interference darker/stronger than the glyphs
    arcs: heavy < 0.3 ? 0 : rr(rnd, 0, 3),
    arcThick: [0.8, 2.4],
    circles: rnd() < 0.15 ? rr(rnd, 1, 4) : 0,
    dots: heavy < 0.2 ? 0 : heavy < 0.8 ? rr(rnd, 20, 120) : rr(rnd, 120, 400),
    bigDots: rnd() < 0.3,
    noise: rnd() < 0.3 ? rr(rnd, 0, 6) : rnd() < 0.7 || lowC ? rr(rnd, 6, 18) : rr(rnd, 18, 35),
    warp: rnd() < 0.2 ? rr(rnd, 0.5, 3) : 0,
    blur: rnd() < 0.2 ? 1 : 0,
  };
}

export function renderPretrain(rnd) {
  return renderStyled(randomStyle(rnd), rnd);
}

/* ---------------- holdout styles (fonts never seen in pretraining) ---------------- */

const HB = { kind: 'bitmap', set: BITMAP_H, dot: false, cellFill: 1 };
const HD = { kind: 'bitmap', set: BITMAP_H, dot: true, dotR: 0.5, cellFill: 1 };
const HS = { kind: 'stroke', set: STROKE_H, variant: {}, boxP: 2, elastic: 0.02, calli: 0, calliAng: 0, outline: false };
const HSC = { ...HS, calli: 0.6, calliAng: 0.6, boxP: 2.6 };
export const HOLDOUT = {
  h_bitmap: { w: 110, h: 32, font: HB, span: [0.8, 0.95], wf: [0.6, 0.75], jitterX: 0.2, jitterY: 0.1, gh: [0.55, 0.7], glyphAspect: [0.6, 0.7], rot: 0.15, lines: 4, lineThick: [0.8, 1.4], dots: 60, noise: 10, contrast: [120, 190], polarity: 'dark' },
  h_hand: { w: 130, h: 40, font: HSC, span: [0.8, 0.95], wf: [0.6, 0.8], jitterX: 0.12, gh: [0.6, 0.75], glyphAspect: [0.55, 0.7], thick: [0.08, 0.12], rot: 0.25, shear: 0.2, lines: 3, arcs: 1, dots: 50, noise: 12, contrast: [110, 190], polarity: 'dark' },
  h_handov: { w: 120, h: 38, font: HS, span: [0.7, 0.85], wf: [1.0, 1.2], jitterX: 0.08, gh: [0.6, 0.75], glyphAspect: [0.6, 0.72], thick: [0.08, 0.12], rot: 0.35, shear: 0.2, lines: 3, arcs: 1, dots: 60, noise: 14, polarity: 'light', contrast: [90, 140], warp: [1, 2] },
  h_big: { w: 200, h: 60, font: HS, span: [0.5, 0.7], wf: [0.6, 0.8], jitterX: 0.15, jitterY: 0.12, gh: [0.4, 0.5], glyphAspect: [0.55, 0.7], thick: [0.05, 0.07], rot: 0.25, lines: 6, lineThick: [0.6, 1.2], dots: 100, noise: 20, blur: 0.5, contrast: [100, 180], polarity: 'dark', gradient: [20, 40] },
  h_dots: { w: 100, h: 30, font: HD, span: [0.5, 0.7], wf: [0.8, 0.95], jitterX: 0.05, gh: [0.6, 0.75], glyphAspect: [0.6, 0.7], rot: 0.1, lines: 2, dots: 40, noise: 8, contrast: [60, 100], polarity: 'dark' },
};
