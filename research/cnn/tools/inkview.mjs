// render raw + preprocessed ink maps of bench images, and column predictions
import { writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mulberry32, renderCaptcha } from '../../bench/synth.mjs';
import { grayPNG } from './png.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.argv[2]));
const core = require('../core.js');
const style = process.argv[3] || 'noisy';
const out = process.argv[4] || 'research/cnn/ink.png';
const A = mod.CNN_PRETRAINED.arch;
const P = core.cnnUnpackParams(mod.CNN_PRETRAINED.b64, A);
const r = mulberry32(77);
const Z = 3, rows = 8, cellH = 34 * Z * 2 + 10, Wc = 260 * Z;
const px = new Uint8Array(Wc * rows * cellH).fill(128);
const labels = [];
for (let k = 0; k < rows; k++) {
  const im = renderCaptcha(style, r);
  const pre = core.cnnPreprocess(im.gray, im.w, im.h, A.H);
  const F = core.cnnForward(P, pre.x, pre.W, A, false);
  const lp = core.cnnLogSoftmaxRows(F.logits, F.J, A.ncls);
  let s = '';
  for (let j = 0; j < F.J; j++) { let am = 0; for (let c = 1; c < 11; c++) if (lp[j * 11 + c] > lp[j * 11 + am]) am = c; s += am === 10 ? '.' : am; }
  labels.push(im.label + ' ' + s);
  const oy = k * cellH;
  for (let y = 0; y < im.h * Z; y++) for (let x = 0; x < im.w * Z && x < Wc; x++) px[(oy + y) * Wc + x] = im.gray[Math.floor(y / Z) * im.w + Math.floor(x / Z)];
  const oy2 = oy + im.h * Z + 4;
  for (let y = 0; y < 32 * Z; y++) for (let x = 0; x < pre.W * Z && x < Wc; x++) px[(oy2 + y) * Wc + x] = 255 - Math.round(255 * pre.x[Math.floor(y / Z) * pre.W + Math.floor(x / Z)]);
}
writeFileSync(out, grayPNG(px, Wc, rows * cellH));
console.log(labels.join('\n'));
