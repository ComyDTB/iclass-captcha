import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { renderCaptchaGT, mulberry32 } from './synthx.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve('research/segment/recognizer.js'));
const st = process.argv[2] || 'noisy';
const r = mulberry32(Number(process.argv[3] || 5));
for (let k = 0; k < Number(process.argv[4] || 6); k++) {
  const im = renderCaptchaGT(st, r);
  const sg = mod.segment(im.gray, im.w, im.h, 6);
  console.log('w', im.w, 'ext', sg.ext, 'band', sg.band, 'P', sg.pitch.toFixed(1), 'gh', sg.gh, 'dark', sg.dark);
  console.log(' gt x0..x1', im.glyphs.map(g => g.x0 + '-' + g.x1).join(' '), ' bcx', im.glyphs.map(g => g.bcx.toFixed(0)).join(' '));
  console.log(' cuts', sg.slots.map(s => s.x0 + '-' + s.x1).join(' '), ' cx', sg.slots.map(s => s.cx.toFixed(0)).join(' '));
  // ascii art of op
  const chars = ' .:-=+*#%@';
  if (process.argv[5]) for (let y = 0; y < im.h; y++) {
    let line = '';
    for (let x = 0; x < im.w; x++) line += chars[Math.min(9, Math.floor((process.argv[5]==='op'?sg.op:sg.ink)[y * im.w + x] * 10))];
    console.log(line);
  }
}
