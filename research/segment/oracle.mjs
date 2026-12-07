// Classification accuracy with ORACLE slot geometry (ground-truth glyph boxes) vs. segment(),
// using the same ink map, crop and kNN. Shows how much of the error is localisation.
// modes: seg = segment(); gt = GT centre + GT window size; gtx = GT centre + seg window; gtw = seg centre + GT window
// usage: node research/segment/oracle.mjs [--k 80] [--test 60] [--styles a,b] [--modes gt,seg]
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { renderCaptchaGT, mulberry32, STYLES, HOLDOUT } from './synthx.mjs';
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const require = createRequire(import.meta.url);
const mod = require(resolve(opt('rec', 'research/segment/recognizer.js')));
for (const kv of (opt('set', '') || '').split(',').filter(Boolean)) { const [k, v] = kv.split('='); const [o, key] = k.split('.'); mod[o][key] = Number(v); }
const K = Number(opt('k', 80)), T = Number(opt('test', 60));
const styles = (opt('styles', '') || [...Object.keys(STYLES), ...Object.keys(HOLDOUT)].join(',')).split(',');
const modes = (opt('modes', 'gt,gtx,gtw,seg')).split(',');
const { FW, FH } = mod.CLS;
const SEG = mod.SEG;
function feats(im, mode) {
  const sg = mod.segment(im.gray, im.w, im.h, 6);
  const gs = im.glyphs;
  const pitch = (gs[5].bcx - gs[0].bcx) / 5;
  const hs = gs.map((g) => g.y1 - g.y0 + 1).sort((a, b) => a - b);
  const gh = hs[3];
  const winS = mod.slotWindow(sg), winG = mod.slotWindow({ pitch, gh });
  const crop = (cx, cy, win, P) => mod.cropSlot(sg.ink, im.w, im.h, cx, cy, win[0], win[1], FW, FH, P, SEG.TAPER_A, SEG.TAPER_B);
  if (mode === 'seg') return sg.slots.map((s) => crop(s.cx, s.cy, winS, sg.pitch));
  if (mode === 'gtx') return gs.map((g) => crop(g.bcx, g.bcy, winS, sg.pitch));
  if (mode === 'gx') return gs.map((g, i) => crop(g.bcx, sg.slots[i].cy, winS, sg.pitch));
  if (mode === 'gy') return gs.map((g, i) => crop(sg.slots[i].cx, g.bcy, winS, sg.pitch));
  if (mode === 'gtw') return sg.slots.map((s) => crop(s.cx, s.cy, winG, pitch));
  return gs.map((g) => crop(g.bcx, g.bcy, winG, pitch));
}
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
console.log('style      ' + modes.map((m) => (m + ' whole/digit').padStart(18)).join(''));
const tot = {};
for (const st of styles) {
  const rt = mulberry32(hashStr(st) ^ 777), rs = mulberry32(hashStr(st) ^ 999);
  const train = Array.from({ length: K }, () => renderCaptchaGT(st, rt));
  const test = Array.from({ length: T }, () => renderCaptchaGT(st, rs));
  let line = st.padEnd(11);
  for (const mode of modes) {
    const knn = mod.createKnn();
    train.forEach((im, j) => feats(im, mode).forEach((f, i) => knn.add(Number(im.label[i]), j, f)));
    let whole = 0, dig = 0;
    for (const im of test) {
      const d = feats(im, mode).map((f) => knn.classify(f, -1).digit).join('');
      if (d === im.label) whole++;
      for (let i = 0; i < 6; i++) if (d[i] === im.label[i]) dig++;
    }
    (tot[mode] = tot[mode] || []).push(whole / T);
    line += ((whole / T).toFixed(3) + '/' + (dig / T / 6).toFixed(3)).padStart(18);
  }
  console.log(line);
}
console.log('MEAN       ' + modes.map((m) => (tot[m].reduce((a, b) => a + b, 0) / tot[m].length).toFixed(3).padStart(18)).join(''));
