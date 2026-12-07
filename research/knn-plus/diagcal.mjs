// Calibration diagnostics: LOO (conf, ok) vs test (conf, ok) for a style at several K.
import { createRequire } from 'node:module';
import { renderX, mulberry32, corruptLabel, ALL_STYLES } from './synthx.mjs';
const require = createRequire(import.meta.url);
const mod = require('./recognizer.js');
const style = process.argv[2] || 'stroke', ks = (process.argv[3] || '20,80').split(',').map(Number), seed = Number(process.argv[4] || 1);
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const st = ALL_STYLES[style];
const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
const test = Array.from({ length: 60 }, () => renderX(style, rTest));
const R = mod.createRecognizer({ n: 6 });
let k = 0;
const fmt = (recs) => recs.map((r) => (r[1] ? '' : '*') + r[0].toFixed(2)).join(' ');
for (const K of ks) {
  for (; k < K; k++) { const img = renderX(style, rTrain); let l = img.label; if (st.labelNoise && rNoise() < st.labelNoise) l = corruptLabel(l, rNoise); R.learn(img.gray, img.w, img.h, l); }
  R.train();
  const loo = R.debugCalib().slice().sort((a, b) => b[0] - a[0]);
  const te = test.map((img) => { const p = R.predict(img.gray, img.w, img.h, 6); return [p.conf, p.digits === img.label ? 1 : 0]; }).sort((a, b) => b[0] - a[0]);
  console.log(style, 'K', K, 'tau', R.debug().tau);
  console.log(' LOO :', fmt(loo));
  console.log(' TEST:', fmt(te));
}
