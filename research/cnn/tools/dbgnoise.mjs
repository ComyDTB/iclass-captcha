// debug: effect of label noise / learning on one bench style
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mulberry32, renderCaptcha, corruptLabel, STYLES } from '../../bench/synth.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.argv[2]));
const style = process.argv[3] || 'labelnoise';
const K = Number(process.argv[4] || 20);
const mode = process.argv[5] || 'noisy'; // noisy | clean | none
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const seed = 1;
const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
const test = Array.from({ length: 60 }, () => renderCaptcha(style, rTest));
const R = mod.createRecognizer({ n: 6, ...JSON.parse(process.argv[6] || "{}") });
if (mode !== 'none') {
  for (let k = 0; k < K; k++) {
    const img = renderCaptcha(style, rTrain);
    let label = img.label;
    if (mode === 'noisy' && STYLES[style].labelNoise && rNoise() < STYLES[style].labelNoise) { label = corruptLabel(label, rNoise); console.log('corrupt', k, img.label, '->', label); }
    R.learn(img.gray, img.w, img.h, label);
  }
  R.train();
}
let ok = 0, conf = 0, cok = 0;
const errs = [];
for (const img of test) { const p = R.predict(img.gray, img.w, img.h, 6); if (p.digits === img.label) ok++; else errs.push(p.digits + '/' + img.label + '@' + (p.conf||0).toFixed(1)); if (p.confident) { conf++; if (p.digits === img.label) cok++; } }
console.log(mode, 'K', K, 'whole', (ok / test.length).toFixed(3), 'cov', (conf / test.length).toFixed(3), 'prec', conf ? (cok / conf).toFixed(3) : '-');
console.log(errs.slice(0, 15).join(' '));
if (R._debug) { const d = R._debug(); console.log('thr', d.threshold, 'gmin', d.gmin, 'gmax', d.gmax, JSON.stringify(d.info)); }
