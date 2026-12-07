// 合成驗證碼產生器（5×7 點陣字 + 旋轉/位移/縮放 + 雜訊與干擾線），只用來測試機制，不代表真實驗證碼。
export const FONT = {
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
// layout：'even' = 字平均分散在整張圖；'tight' = 字擠在一起、左右留白（位置每張不同），模擬「不是滿版」的驗證碼
export function renderCaptcha(label, rnd, w = 100, h = 28, layout = 'even') {
  const g = new Float32Array(w * h);
  for (let i = 0; i < g.length; i++) g[i] = 232 + (rnd() - 0.5) * 16;
  const n = label.length;
  let slotW = w / n;
  let left = 0;
  let scale = 1;
  if (layout === 'tight') {
    const span = w * (0.6 + rnd() * 0.25);
    left = rnd() * (w - span);
    slotW = span / n;
    scale = slotW / (w / n);
  }
  for (let i = 0; i < n; i++) {
    const bm = FONT[label[i]];
    const sx = (2.4 + rnd() * 0.7) * scale;
    const sy = 3.0 + rnd() * 0.5;
    const ang = (rnd() - 0.5) * 0.4;
    const cx = left + (i + 0.5) * slotW + (rnd() - 0.5) * 5 * scale;
    const cy = h / 2 + (rnd() - 0.5) * 3;
    const ink = 40 + rnd() * 50;
    const c = Math.cos(-ang);
    const s = Math.sin(-ang);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const u = Math.floor((dx * c - dy * s) / sx + 2.5);
        const v = Math.floor((dx * s + dy * c) / sy + 3.5);
        if (u >= 0 && u < 5 && v >= 0 && v < 7 && bm[v][u] === '1') g[y * w + x] = ink + (rnd() - 0.5) * 20;
      }
    }
  }
  for (let l = 0; l < 3; l++) { // 干擾線
    const x0 = rnd() * w, y0 = rnd() * h, x1 = rnd() * w, y1 = rnd() * h;
    for (let t = 0; t <= 1; t += 0.01) {
      const x = Math.round(x0 + (x1 - x0) * t), y = Math.round(y0 + (y1 - y0) * t);
      if (x >= 0 && x < w && y >= 0 && y < h) g[y * w + x] = 120 + rnd() * 40;
    }
  }
  for (let d = 0; d < 40; d++) g[Math.floor(rnd() * g.length)] = 140 + rnd() * 60; // 雜點
  return g;
}
