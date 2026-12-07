// Measures localisation error of segment() against ground-truth glyph geometry (from synthx.mjs),
// on the bench styles AND on holdout styles that are not in the bench. Compares with the baseline's
// "text extent + even split" localisation (copied from src/local-ocr.js).
// usage: node research/segment/segeval.mjs [recognizer.js] [--n 80] [--styles a,b]
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { renderCaptchaGT, mulberry32, STYLES, HOLDOUT } from './synthx.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const recPath = args.find((a) => a.endsWith('.js')) || 'research/segment/recognizer.js';
const require = createRequire(import.meta.url);
const mod = require(resolve(recPath));
const M = Number(opt('n', 80));
const styles = (opt('styles', '') || [...Object.keys(STYLES), ...Object.keys(HOLDOUT)].join(',')).split(',');

// baseline localisation (src/local-ocr.js extractFeatures geometry)
function toInk(gray) {
  const n = gray.length;
  const med = Float32Array.from(gray).sort()[n >> 1];
  const ink = new Float32Array(n);
  for (let i = 0; i < n; i++) ink[i] = Math.abs(gray[i] - med);
  const hi = Math.max(Float32Array.from(ink).sort()[Math.floor(n * 0.98)], 24);
  for (let i = 0; i < n; i++) ink[i] = Math.min(1, ink[i] / hi);
  return ink;
}
function inkSpan(ink, w, h, alongX) {
  const len = alongX ? w : h;
  const prof = new Float32Array(len);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) prof[alongX ? x : y] += ink[y * w + x];
  const sm = new Float32Array(len);
  for (let i = 0; i < len; i++) sm[i] = (prof[Math.max(0, i - 1)] + prof[i] + prof[Math.min(len - 1, i + 1)]) / 3;
  const ref = Float32Array.from(sm).sort()[Math.floor(len * 0.9)];
  if (!(ref > 0)) return [0, len];
  const th = ref * 0.2;
  let a = 0; while (a < len && sm[a] < th) a++;
  let b = len - 1; while (b > a && sm[b] < th) b--;
  if (b - a + 1 < len * (alongX ? 0.4 : 0.3)) return [0, len];
  return [Math.max(0, a - 1), Math.min(len, b + 2)];
}
function baseSeg(gray, w, h, n) {
  const ink = toInk(gray);
  const [x0, x1] = inkSpan(ink, w, h, true);
  const [y0, y1] = inkSpan(ink, w, h, false);
  const sw = (x1 - x0) / n;
  return { slots: Array.from({ length: n }, (_, i) => ({ cx: x0 + (i + 0.5) * sw, cy: (y0 + y1) / 2 })) };
}

const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
console.log('style       method  meanErr  p(err>.25)  imgAllOk  yErr   ms');
let tot = { base: [], seg: [] };
for (const st of styles) {
  const r = mulberry32(hashStr(st) ^ 4242);
  const imgs = Array.from({ length: M }, () => renderCaptchaGT(st, r));
  for (const [name, fn] of [['base', baseSeg], ['seg', mod.segment]]) {
    let errSum = 0, bad = 0, cnt = 0, allOk = 0, yErr = 0, ms = 0, pErr = 0, hErr = 0;
    for (const im of imgs) {
      const t = performance.now();
      const sg = fn(im.gray, im.w, im.h, 6);
      ms += performance.now() - t;
      const gx = im.glyphs.map((g) => g.bcx);
      const pitch = (gx[5] - gx[0]) / 5;
      let ok = true;
      for (let i = 0; i < 6; i++) {
        const e = Math.abs(sg.slots[i].cx - gx[i]) / pitch;
        errSum += e; cnt++;
        if (e > 0.25) { bad++; ok = false; }
        yErr += Math.abs(sg.slots[i].cy - im.glyphs[i].bcy) / (im.glyphs[i].y1 - im.glyphs[i].y0 + 1);
      }
      if (ok) allOk++;
      if (sg.pitch) pErr += sg.pitch / pitch - 1;
      const hs = im.glyphs.map((g) => g.y1 - g.y0 + 1).sort((a, b) => a - b);
      if (sg.gh) hErr += sg.gh / hs[3] - 1;
    }
    tot[name].push(allOk / M);
    console.log(st.padEnd(11), name.padEnd(6), (errSum / cnt).toFixed(3).padStart(7), (bad / cnt).toFixed(3).padStart(10), (allOk / M).toFixed(3).padStart(9), (yErr / cnt).toFixed(3).padStart(6), (ms / M).toFixed(2).padStart(6), ' pitchBias', (pErr / M).toFixed(3), ' hBias', (hErr / M).toFixed(3));
  }
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
console.log('mean imgAllOk: base', mean(tot.base).toFixed(3), ' seg', mean(tot.seg).toFixed(3));
