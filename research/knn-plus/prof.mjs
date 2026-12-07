import { createRequire } from 'node:module';
import { renderX, mulberry32 } from './synthx.mjs';
const require = createRequire(import.meta.url);
const mod = require('./recognizer.js');
const r = mulberry32(3);
const K = Number(process.argv[2] || 80);
const R = mod.createRecognizer({ n: 6 });
for (let i = 0; i < K; i++) { const im = renderX('stroke', r); R.learn(im.gray, im.w, im.h, im.label); }
R.train();
const test = Array.from({ length: 40 }, () => renderX('stroke', r));
let t = performance.now();
for (const im of test) mod.kpInkMap(im.gray, im.w, im.h);
console.log('inkMap ms', ((performance.now() - t) / 40).toFixed(2));
for (let p = 0; p < 3; p++) { t = performance.now(); for (const im of test) R.predict(im.gray, im.w, im.h, 6); console.log('predict ms', ((performance.now() - t) / 40).toFixed(2)); }
