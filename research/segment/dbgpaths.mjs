import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { renderCaptchaGT, mulberry32 } from './synthx.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve('research/segment/recognizer.js'));
const st = process.argv[2] || 'clean';
const r = mulberry32(Number(process.argv[3] || 5));
for (let k = 0; k < Number(process.argv[4] || 2); k++) {
  const im = renderCaptchaGT(st, r);
  const ink = mod.inkMap(im.gray, im.w, im.h).ink;
  const rl = mod.removeLines(ink, im.w, im.h);
  console.log('label', im.label, 'paths', rl.paths.length);
  const mark = new Uint8Array(im.w * im.h);
  rl.paths.forEach((p, j) => { for (let x = p.x0; x <= p.x1; x++) mark[p.y[x - p.x0] * im.w + x] = j + 1; });
  const chars = ' .:-=+*#%@';
  for (let y = 0; y < im.h; y++) {
    let line = '';
    for (let x = 0; x < im.w; x++) line += mark[y * im.w + x] ? String.fromCharCode(96 + mark[y * im.w + x]) : chars[Math.min(9, Math.floor(ink[y * im.w + x] * 10))];
    console.log(line);
  }
}
