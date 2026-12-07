// zero-shot accuracy of a raw checkpoint (pretrained head, no on-device learning) on bench + holdout styles
//   node research/cnn/tools/evalzs.mjs research/cnn/ckpt-L1-ema.bin [n=100]
import { readFileSync, existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { mulberry32, renderCaptcha, STYLES } from '../../bench/synth.mjs';
import { renderStyled, HOLDOUT } from '../gen.mjs';
const require = createRequire(import.meta.url);
const core = require('../core.js');
const ckpt = process.argv[2];
const N = Number(process.argv[3] || 100);
const metaPath = [ckpt + '.json', ckpt.replace(/-(ema|best)\.bin$/, '.bin') + '.json'].find((p) => existsSync(p));
const A = JSON.parse(readFileSync(metaPath, 'utf8')).arch;
const flat = new Float32Array(readFileSync(ckpt).buffer.slice(0));
const P = {};
let off = 0;
for (const sh of core.cnnLayerShapes(A)) { P[sh.name] = { w: flat.subarray(off, off + sh.co * sh.fanIn), b: flat.subarray(off + sh.co * sh.fanIn, off + sh.co * sh.fanIn + sh.co) }; off += sh.co * sh.fanIn + sh.co; }
const read = (img) => {
  const pre = core.cnnPreprocess(img.gray, img.w, img.h, A.H);
  const F = core.cnnForward(P, pre.x, pre.W, A, false);
  const lp = core.cnnLogSoftmaxRows(F.logits, F.J, A.ncls);
  const sc = new Float32Array(F.J), dg = new Int8Array(F.J);
  for (let j = 0; j < F.J; j++) { let bd = 0; for (let k = 1; k < 10; k++) if (lp[j * 11 + k] > lp[j * 11 + bd]) bd = k; sc[j] = lp[j * 11 + bd]; dg[j] = bd; }
  const dp = core.cnnDP(F.J, img.label.length, 2, F.J, (i, j) => sc[j]);
  return dp ? dp.pos.map((j) => dg[j]).join('') : '';
};
const out = [];
let tb = 0, th = 0;
for (const st of Object.keys(STYLES)) { const r = mulberry32(4242 + st.length); let ok = 0; for (let i = 0; i < N; i++) { const im = renderCaptcha(st, r); if (read(im) === im.label) ok++; } out.push(st + ' ' + (ok / N).toFixed(2)); tb += ok / N; }
for (const st of Object.keys(HOLDOUT)) { const r = mulberry32(777 + st.length); let ok = 0; for (let i = 0; i < N; i++) { const im = renderStyled(HOLDOUT[st], r); if (read(im) === im.label) ok++; } out.push(st + ' ' + (ok / N).toFixed(2)); th += ok / N; }
console.log(ckpt.split(/[\/]/).pop(), 'BENCH', (tb / 7).toFixed(3), 'HOLD', (th / 5).toFixed(3), '|', out.join(' | '));
