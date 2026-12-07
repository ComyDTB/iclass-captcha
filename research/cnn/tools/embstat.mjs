import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mulberry32, renderCaptcha } from '../../bench/synth.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.argv[2]));
const core = require('../core.js');
const A = mod.CNN_PRETRAINED.arch;
const P = core.cnnUnpackParams(mod.CNN_PRETRAINED.b64, A);
const r = mulberry32(5);
for (const st of ['clean', 'stroke', 'noisy', 'inverted']) {
  let s2 = 0, n = 0, mx = 0, zl = 0;
  for (let i = 0; i < 20; i++) {
    const img = renderCaptcha(st, r);
    const pre = core.cnnPreprocess(img.gray, img.w, img.h, A.H);
    const F = core.cnnForward(P, pre.x, pre.W, A, false);
    for (let j = 0; j < F.J; j++) { let q = 0; for (let e = 0; e < A.emb; e++) { const v = F.emb[j * A.emb + e]; q += v * v; if (v > mx) mx = v; } s2 += q; n++; }
    for (let k = 0; k < F.logits.length; k++) zl = Math.max(zl, Math.abs(F.logits[k]));
  }
  console.log(st, 'mean ||emb||^2', (s2 / n).toFixed(1), 'max', mx.toFixed(2), 'max|logit|', zl.toFixed(1));
}
