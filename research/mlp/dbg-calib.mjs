// debug: prequential calibration records + per-K test predictions for one style
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { STYLES, mulberry32, renderCaptcha, corruptLabel } from '../bench/synth.mjs';
const require = createRequire(import.meta.url);
const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : def; };
const mod = require('./recognizer.js');
Object.assign(mod.MLPR_CFG, JSON.parse(opt('cfg', '{}')));
const pre = opt('pre', null);
if (pre) mod.setPretrained(JSON.parse(readFileSync(pre, 'utf8')));
const style = opt('style', 'stroke');
const ks = opt('ks', '20,60').split(',').map(Number);
const seed = Number(opt('seed', 1));
const testN = Number(opt('test', 60));
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
const test = Array.from({ length: testN }, () => renderCaptcha(style, rTest));
const R = mod.createRecognizer({ n: 6 });
let learned = 0;
for (const K of ks) {
  while (learned < K) {
    const img = renderCaptcha(style, rTrain);
    let label = img.label;
    if (STYLES[style].labelNoise && rNoise() < STYLES[style].labelNoise) label = corruptLabel(label, rNoise);
    R.learn(img.gray, img.w, img.h, label);
    learned++;
  }
  R.train();
  const d = R._debug();
  const recs = d.calib.slice().sort((a, b) => b.s - a.s);
  console.log(`K=${K} thr=${d.thr} calib n=${recs.length} ok=${recs.filter((r) => r.ok).length}`);
  console.log('  top calib:', recs.slice(0, 25).map((r) => r.s.toFixed(3) + (r.ok ? '+' : '-')).join(' '));
  const res = test.map((img) => { const p = R.predict(img.gray, img.w, img.h, 6); return { s: p.conf, ok: p.digits === img.label }; }).sort((a, b) => b.s - a.s);
  console.log(`  test whole=${(res.filter((r) => r.ok).length / testN).toFixed(3)}`);
  console.log('  test:', res.slice(0, 40).map((r) => r.s.toFixed(3) + (r.ok ? '+' : '-')).join(' '));
}
