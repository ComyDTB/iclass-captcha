import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mulberry32, renderCaptcha } from '../../bench/synth.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.argv[2]));
const style = process.argv[3] || 'noisy';
const K = Number(process.argv[4] || 160);
const r = mulberry32(11);
const R = mod.createRecognizer({ n: 6 });
for (let k = 0; k < K; k++) { const im = renderCaptcha(style, r); R.learn(im.gray, im.w, im.h, im.label); }
for (const o of [{ iters: 0 }, { iters: 4 }, { iters: 8 }, { iters: 12 }, { iters: 20 }, { iters: 40 }, { iters: 100 }, { iters: 8, momentum: 0.3 }, { iters: 8, eta: 1.5 }, { iters: 8, momentum: 0.8 }, { iters: 6, eta: 1.5, momentum: 0.5 }])
  console.log(JSON.stringify(o), JSON.stringify(R._fitObjective(o)));
