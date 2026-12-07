// dump a few rendered images + ink map + opened map + slot crops as one PNG for eyeballing
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { writeFileSync } from 'node:fs';
import { renderCaptchaGT, mulberry32 } from './synthx.mjs';
import { grayPNG } from './png.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.env.REC || 'research/segment/recognizer.js'));
const st = process.argv[2] || 'noisy', seed = Number(process.argv[3] || 5), cnt = Number(process.argv[4] || 4);
const out = process.argv[5] || 'C:/Users/user/AppData/Local/Temp/claude/s/775890165802/scratchpad/dump.png';
const r = mulberry32(seed);
const Z = 3, rows = [];
let W = 0;
for (let k = 0; k < cnt; k++) {
  const im = renderCaptchaGT(st, r);
  const sg = mod.segment(im.gray, im.w, im.h, 6);
  const crops = mod.extractSlots(im.gray, im.w, im.h, 6, 16, 20);
  rows.push({ im, sg, crops });
  W = Math.max(W, im.w * 3 + 6 * 18 + 10);
}
const H = rows.reduce((s, r) => s + Math.max(r.im.h, 22) + 4, 0);
const px = new Uint8Array(W * H).fill(128);
let oy = 0;
for (const { im, sg, crops } of rows) {
  const put = (ox, arr, w, h, f) => { for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) px[(oy + y) * W + ox + x] = f(arr[y * w + x]); };
  put(0, im.gray, im.w, im.h, (v) => v);
  put(im.w + 2, sg.ink, im.w, im.h, (v) => 255 - v * 255);
  put(2 * im.w + 4, sg.op, im.w, im.h, (v) => 255 - v * 255);
  // mark cuts / centers on the gray copy
  for (const s of sg.slots) { const x = Math.round(s.cx); for (let y = 0; y < 3; y++) px[(oy + y) * W + x] = 255; px[(oy + Math.round(s.cy)) * W + x] = 0; }
  for (const g of im.glyphs) { const x = Math.round(g.bcx); for (let y = im.h - 3; y < im.h; y++) px[(oy + y) * W + x] = 0; }
  crops.forEach((c, i) => put(3 * im.w + 6 + i * 18, c, 16, 20, (v) => 255 - v * 255));
  oy += Math.max(im.h, 22) + 4;
}
// upscale
const W2 = W * Z, H2 = H * Z, big = new Uint8Array(W2 * H2);
for (let y = 0; y < H2; y++) for (let x = 0; x < W2; x++) big[y * W2 + x] = px[Math.floor(y / Z) * W + Math.floor(x / Z)];
writeFileSync(out, grayPNG(big, W2, H2));
console.log('wrote', out);
