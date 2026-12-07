// Oracle-segmentation diagnostic: whole/digit accuracy with predicted slots vs ground-truth glyph centers.
//   node oracle.mjs [recognizer.js] [--styles all] [--k 80] [--test 60]
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { renderX, mulberry32, corruptLabel, BENCH, HOLDOUT, ALL_STYLES } from './synthx.mjs';
const args = process.argv.slice(2);
const opt = (n, d) => { const i = args.indexOf('--' + n); return i >= 0 ? args[i + 1] : d; };
const require = createRequire(import.meta.url);
const mod = require(resolve(args.find((a) => a.endsWith('.js')) || './recognizer.js'));
const sa = opt('styles', 'all');
const styles = sa === 'bench' ? Object.keys(BENCH) : sa === 'holdout' ? Object.keys(HOLDOUT) : sa === 'all' ? Object.keys(ALL_STYLES) : sa.split(',');
const K = Number(opt('k', 80)), T = Number(opt('test', 60)), seed = Number(opt('seed', 1));
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
let sp = 0, so = 0;
for (const style of styles) {
  const st = ALL_STYLES[style];
  const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
  const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
  const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
  const test = Array.from({ length: T }, () => renderX(style, rTest));
  const R = mod.createRecognizer({ n: 6 });
  for (let k = 0; k < K; k++) { const img = renderX(style, rTrain); let l = img.label; if (st.labelNoise && rNoise() < st.labelNoise) l = corruptLabel(l, rNoise); R.learn(img.gray, img.w, img.h, l); }
  R.train();
  let wp = 0, dp = 0, wo = 0, dO = 0;
  for (const img of test) {
    const p = R.predict(img.gray, img.w, img.h, 6).digits;
    const o = R.debugClassifyAt(img.gray, img.w, img.h, img.glyphs.map((g) => g.cx));
    if (p === img.label) wp++; if (o === img.label) wo++;
    for (let i = 0; i < 6; i++) { if (p[i] === img.label[i]) dp++; if (o[i] === img.label[i]) dO++; }
  }
  sp += wp / T; so += wo / T;
  console.log(style.padEnd(11), 'pred', (wp / T).toFixed(3), (dp / T / 6).toFixed(3), '  oracle', (wo / T).toFixed(3), (dO / T / 6).toFixed(3));
}
console.log('MEAN       pred', (sp / styles.length).toFixed(3), '  oracle', (so / styles.length).toFixed(3));
