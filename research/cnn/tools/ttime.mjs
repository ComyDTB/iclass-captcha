// time learn/train/predict for one style at K (single thread)
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mulberry32, renderCaptcha } from '../../bench/synth.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.argv[2]));
const style = process.argv[3] || 'stroke';
const K = Number(process.argv[4] || 160);
const cfg = JSON.parse(process.argv[5] || '{}');
const r = mulberry32(11);
const imgs = Array.from({ length: K + 40 }, () => renderCaptcha(style, r));
const R = mod.createRecognizer({ n: 6, ...cfg });
let t = performance.now();
for (let k = 0; k < K; k++) R.learn(imgs[k].gray, imgs[k].w, imgs[k].h, imgs[k].label);
const tl = (performance.now() - t) / K;
t = performance.now(); R.train(); const tt = performance.now() - t;
t = performance.now(); R.train(); const tt2 = performance.now() - t;
t = performance.now(); let ok = 0;
for (let k = K; k < K + 40; k++) { const p = R.predict(imgs[k].gray, imgs[k].w, imgs[k].h, 6); if (p.digits === imgs[k].label) ok++; }
const tp = (performance.now() - t) / 40;
console.log(style, 'K', K, 'learnMs', tl.toFixed(1), 'trainMs', tt.toFixed(0), tt2.toFixed(0), 'predMs', tp.toFixed(1), 'acc', ok / 40, 'size KB', (R.exportJSON().length / 1024).toFixed(0), JSON.stringify(R._debug().info));
