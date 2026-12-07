// 研究用合成驗證碼：多種風格，只用來比較本機辨識方法。
// 全部由程式自己畫，不碰學校網站；不代表學校真實驗證碼的樣子或難度。
//
// renderCaptcha(styleName, rnd) -> { gray: Float32Array(w*h, 0~255), w, h, label }

export function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randomLabel(rnd, n = 6) {
  let s = '';
  for (let i = 0; i < n; i++) s += Math.floor(rnd() * 10);
  return s;
}

// 5×7 點陣字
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

// 筆畫字：0~1 方框裡的折線（x 往右、y 往下），粗細另外給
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

/*
 * 風格參數
 *   font: bitmap | stroke         layout: even | tight | jitter | overlap
 *   rot: 最大旋轉（弧度）          shear: 最大斜切
 *   lines/arcs/dots: 干擾          noise: 每像素雜訊幅度
 *   inverted: 淺字深底             lowContrast: 字與底色接近
 *   labelNoise: 訓練答案有這個比例「其中一碼是錯的」（模擬 Gemini 偶爾看錯）
 */
export const STYLES = {
  clean: { w: 100, h: 28, font: 'bitmap', layout: 'even', rot: 0.2, shear: 0, lines: 3, arcs: 0, dots: 40, noise: 8 },
  tight: { w: 100, h: 28, font: 'bitmap', layout: 'tight', rot: 0.2, shear: 0, lines: 3, arcs: 0, dots: 40, noise: 8 },
  stroke: { w: 120, h: 36, font: 'stroke', layout: 'even', rot: 0.3, shear: 0.15, lines: 4, arcs: 1, dots: 60, noise: 10, thick: [1.6, 2.8] },
  noisy: { w: 120, h: 36, font: 'stroke', layout: 'jitter', rot: 0.35, shear: 0.2, lines: 7, lineThick: [1, 2.2], arcs: 2, dots: 220, noise: 28, gradient: true, thick: [1.5, 2.6] },
  overlap: { w: 110, h: 34, font: 'stroke', layout: 'overlap', rot: 0.45, shear: 0.25, lines: 3, arcs: 1, dots: 60, noise: 12, thick: [1.8, 2.8] },
  inverted: { w: 120, h: 40, font: 'stroke', layout: 'jitter', rot: 0.3, shear: 0.15, lines: 4, arcs: 1, dots: 80, noise: 14, inverted: true, lowContrast: true, thick: [1.6, 2.6] },
  labelnoise: { w: 120, h: 36, font: 'stroke', layout: 'even', rot: 0.3, shear: 0.15, lines: 4, arcs: 1, dots: 60, noise: 10, thick: [1.6, 2.8], labelNoise: 0.05 },
};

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

const SS = 3; // 超取樣，讓邊緣有反鋸齒

// 在 cov（每像素覆蓋率 0~1）上畫一組線段（像素座標），粗細 thick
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

function glyphCoverage(style, digit, w, h, g, rnd) {
  // g: { cx, cy, gw, gh, ang, sh, thick }
  const cov = new Float32Array(w * h);
  const c = Math.cos(g.ang), s = Math.sin(g.ang);
  const fwd = (u, v) => {
    let lx = (u - 0.5) * g.gw;
    const ly = (v - 0.5) * g.gh;
    lx += g.sh * ly;
    return [g.cx + lx * c - ly * s, g.cy + lx * s + ly * c];
  };
  if (style.font === 'stroke') {
    const segs = [];
    for (const poly of STROKE[digit]) {
      for (let i = 0; i + 1 < poly.length; i++) {
        const a = fwd(poly[i][0], poly[i][1]);
        const b = fwd(poly[i + 1][0], poly[i + 1][1]);
        segs.push([a[0], a[1], b[0], b[1]]);
      }
    }
    drawSegments(cov, w, h, segs, g.thick);
  } else {
    const bm = BITMAP[digit];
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
            const cu = Math.floor(u * 5), cv = Math.floor(v * 7);
            if (cu >= 0 && cu < 5 && cv >= 0 && cv < 7 && bm[cv][cu] === '1') hit++;
          }
        }
        if (hit) cov[y * w + x] = hit / (SS * SS);
      }
    }
  }
  return cov;
}

export function renderCaptcha(styleName, rnd, n = 6) {
  const st = typeof styleName === 'string' ? STYLES[styleName] : styleName;
  if (!st) throw new Error('unknown style ' + styleName);
  const { w, h } = st;
  const label = randomLabel(rnd, n);
  const gray = new Float32Array(w * h);

  // 背景
  const bgBase = st.inverted ? rr(rnd, 35, 75) : rr(rnd, 205, 245);
  const gradAmt = st.gradient ? rr(rnd, -35, 35) : 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) gray[y * w + x] = bgBase + gradAmt * (x / w - 0.5);

  // 版面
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
  }
  const jitterX = st.layout === 'jitter' ? 0.25 : 0.12;
  const jitterY = st.layout === 'jitter' ? 0.12 : 0.06;

  for (let i = 0; i < n; i++) {
    const sizeVar = st.layout === 'jitter' ? rr(rnd, 0.85, 1.15) : rr(rnd, 0.95, 1.05);
    let gh = h * rr(rnd, 0.58, 0.74) * sizeVar;
    let gw = Math.min(gh * rr(rnd, 0.55, 0.68), pitch * wf * sizeVar);
    if (st.font === 'bitmap') gw = Math.min(gh * 0.72, pitch * wf * sizeVar);
    gh = Math.min(gh, h * 0.86);
    const g = {
      cx: left + (i + 0.5) * pitch + (rnd() - 0.5) * 2 * jitterX * pitch,
      cy: h / 2 + (rnd() - 0.5) * 2 * jitterY * h,
      gw, gh,
      ang: (rnd() - 0.5) * 2 * st.rot,
      sh: (rnd() - 0.5) * 2 * (st.shear || 0),
      thick: pick(rnd, st.thick, 2),
    };
    const cov = glyphCoverage(st, label[i], w, h, g, rnd);
    let ink;
    if (st.inverted) ink = st.lowContrast ? rr(rnd, 150, 205) : rr(rnd, 190, 245);
    else ink = st.lowContrast ? rr(rnd, 95, 150) : rr(rnd, 25, 100);
    for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + ink * cov[p];
  }

  // 干擾線
  for (let l = 0; l < (st.lines || 0); l++) {
    const cov = new Float32Array(w * h);
    const ax = rnd() * w * 0.3, bx = w - rnd() * w * 0.3;
    drawSegments(cov, w, h, [[ax, rnd() * h, bx, rnd() * h]], pick(rnd, st.lineThick, 1.1));
    const lum = st.inverted ? rr(rnd, 120, 220) : rr(rnd, 60, 170);
    for (let p = 0; p < gray.length; p++) if (cov[p]) gray[p] = gray[p] * (1 - cov[p]) + lum * cov[p];
  }
  // 干擾弧線（正弦曲線，橫跨整張）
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
  // 雜點與每像素雜訊
  for (let d = 0; d < (st.dots || 0); d++) gray[Math.floor(rnd() * gray.length)] = rr(rnd, 40, 220);
  for (let p = 0; p < gray.length; p++) {
    const v = gray[p] + (rnd() + rnd() - 1) * (st.noise || 0);
    gray[p] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return { gray, w, h, label };
}

// 訓練答案加雜訊：其中一碼換成別的數字
export function corruptLabel(label, rnd) {
  const i = Math.floor(rnd() * label.length);
  const d = (Number(label[i]) + 1 + Math.floor(rnd() * 9)) % 10;
  return label.slice(0, i) + d + label.slice(i + 1);
}

// 存成 PGM（研究時想用眼睛看合成圖長怎樣可以用）
export function toPGM(img) {
  const head = `P5\n${img.w} ${img.h}\n255\n`;
  const buf = Buffer.alloc(head.length + img.w * img.h);
  buf.write(head, 'latin1');
  for (let i = 0; i < img.gray.length; i++) buf[head.length + i] = Math.round(img.gray[i]);
  return buf;
}
