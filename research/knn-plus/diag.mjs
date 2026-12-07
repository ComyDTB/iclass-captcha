// Diagnostics: confusion pairs and per-class proto counts for one style/seed/K.
import { createRequire } from 'node:module';
import { renderX, mulberry32, corruptLabel, ALL_STYLES } from './synthx.mjs';
const require = createRequire(import.meta.url);
const mod = require('./recognizer.js');
const style = process.argv[2] || 'labelnoise', K = Number(process.argv[3] || 80), seed = Number(process.argv[4] || 1), testN = 60;
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const st = ALL_STYLES[style];
const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
const test = Array.from({ length: testN }, () => renderX(style, rTest));
const R = mod.createRecognizer({ n: 6 });
const bad = [];
for (let k = 0; k < K; k++) {
  const img = renderX(style, rTrain);
  let label = img.label;
  if (st.labelNoise && rNoise() < st.labelNoise) { label = corruptLabel(label, rNoise); bad.push([k, img.label, label]); }
  R.learn(img.gray, img.w, img.h, label);
}
R.train();
console.log('corrupted train labels:', JSON.stringify(bad));
const conf = {};
let wrong = 0;
for (const img of test) {
  const p = R.predict(img.gray, img.w, img.h, 6);
  for (let i = 0; i < 6; i++) if (p.digits[i] !== img.label[i]) { const key = img.label[i] + '->' + p.digits[i]; conf[key] = (conf[key] || 0) + 1; wrong++; }
}
console.log('wrong digits', wrong, Object.entries(conf).sort((a, b) => b[1] - a[1]).slice(0, 15).map(([k, v]) => k + ':' + v).join(' '));
if (R.debug) console.log(JSON.stringify(R.debug()));
