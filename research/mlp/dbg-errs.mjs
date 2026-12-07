// print confident errors after fine-tuning at K (label vs prediction, per-slot probs, centres)
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { STYLES, mulberry32, renderCaptcha, corruptLabel } from '../bench/synth.mjs';
import * as G from './gen.mjs';
import { grayPNG } from './png.mjs';
const require = createRequire(import.meta.url);
const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : def; };
const R = require('./recognizer.js');
Object.assign(R.MLPR_CFG, JSON.parse(opt('cfg', '{"PREQ":0}')));
R.setPretrained(JSON.parse(readFileSync(opt('pre', 'pretrained-a1.json'), 'utf8')));
const C = R.MLPR_CFG;
const style = opt('style', 'overlap');
const K = Number(opt('k', 80));
const thr = Number(opt('thr', 0.8));
const render = (s, r) => (G.HOLDOUT[s] ? G.renderStyle(G.HOLDOUT[s], r) : renderCaptcha(s, r));
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const seed = 1;
const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
const rec = R.createRecognizer({ n: 6 });
for (let i = 0; i < K; i++) { const img = render(style, rTrain); rec.learn(img.gray, img.w, img.h, img.label); }
if (K) rec.train();
const { net } = rec._debug();
const bad = [];
for (let t = 0; t < 120; t++) {
  const img = render(style, rTest);
  const st = R.mlprStrip(img.gray, img.w, img.h);
  const r = R.mlprDecode(net, st, 6, null);
  const s = R.mlprSummarize(r.probs, 6, C.NOUT);
  if (s.digits !== img.label && s.minP >= thr) {
    const ps = [];
    for (let i = 0; i < 6; i++) { let b = 0; for (let k = 0; k < 10; k++) if (r.probs[i * C.NOUT + k] > r.probs[i * C.NOUT + b]) b = k; ps.push(r.probs[i * C.NOUT + b].toFixed(2)); }
    console.log(img.label, s.digits, 'minP', s.minP.toFixed(3), 'p', ps.join(','), 'c', Array.from(r.centers).map((c) => c.toFixed(0)).join(','), 'x0/x1', st.x0.toFixed(0), st.x1.toFixed(0), 'W', st.W);
    bad.push({ img, st, r });
  }
}
// sheet: original (x3) + strip (x3) with decoded centres
const Z = 3, cw = 130 * Z, ch = 44 * Z + 26 * Z;
const rows = Math.max(1, bad.length);
const W = cw, H = rows * ch;
const px = new Uint8Array(W * H).fill(128);
bad.forEach(({ img, st, r }, bi) => {
  const oy = bi * ch;
  for (let y = 0; y < img.h * Z; y++) for (let x = 0; x < Math.min(img.w * Z, cw); x++) px[(oy + y) * W + x] = Math.round(img.gray[Math.floor(y / Z) * img.w + Math.floor(x / Z)]);
  const oy2 = oy + img.h * Z + 2;
  for (let y = 0; y < C.SH * Z; y++) for (let x = 0; x < Math.min(st.W * Z, cw); x++) px[(oy2 + y) * W + x] = 255 - st.s[Math.floor(y / Z) * st.W + Math.floor(x / Z)];
  for (const c of r.centers) { const X = Math.round(c * Z); if (X < cw) for (let y = 0; y < C.SH * Z; y += 2) px[(oy2 + y) * W + X] = 0; }
});
writeFileSync('dbg-errs.png', grayPNG(px, W, H));
