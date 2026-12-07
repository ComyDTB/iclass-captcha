// dump images with GT centres (green-ish = white tick bottom) vs estimated centres (top tick) and cuts; only images with a bad slot
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { writeFileSync } from 'node:fs';
import { renderCaptchaGT, mulberry32 } from './synthx.mjs';
import { grayPNG } from './png.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.env.REC || 'research/segment/recognizer.js'));
const st = process.argv[2] || 'overlap', seed = Number(process.argv[3] || 5), cnt = Number(process.argv[4] || 6);
const out = process.argv[5] || 'C:/Users/user/AppData/Local/Temp/claude/s/775890165802/scratchpad/dump2.png';
const r = mulberry32(seed);
const rows = [];
let tries = 0;
while (rows.length < cnt && tries++ < 500) {
  const im = renderCaptchaGT(st, r);
  const sg = mod.segment(im.gray, im.w, im.h, 6);
  const pitch = (im.glyphs[5].bcx - im.glyphs[0].bcx) / 5;
  const errs = sg.slots.map((s, i) => (s.cx - im.glyphs[i].bcx) / pitch);
  if (!errs.some((e) => Math.abs(e) > 0.25)) continue;
  rows.push({ im, sg, errs });
  console.log(im.label, 'errs', errs.map((e) => e.toFixed(2)).join(' '), 'cuts', sg.slots.map((s) => s.x0).join(','), sg.ext[1]);
}
const w = rows[0].im.w, h = rows[0].im.h, W = 2 * w + 2, H = rows.length * (h + 3);
const px = new Uint8Array(W * H).fill(128);
rows.forEach(({ im, sg }, j) => {
  const oy = j * (h + 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { px[(oy + y) * W + x] = im.gray[y * w + x]; px[(oy + y) * W + w + 2 + x] = 255 - 255 * sg.op[y * w + x]; }
  for (const s of sg.slots) { const x = Math.round(s.cx); for (let y = 0; y < 4; y++) px[(oy + y) * W + w + 2 + x] = 0; px[(oy + h - 1) * W + w + 2 + s.x0] = 0; px[(oy + h - 2) * W + w + 2 + s.x0] = 0; }
  for (const g of im.glyphs) { const x = Math.round(g.bcx); for (let y = 0; y < 4; y++) px[(oy + y) * W + x] = 255; }
});
const Z = 4, big = new Uint8Array(W * Z * H * Z);
for (let y = 0; y < H * Z; y++) for (let x = 0; x < W * Z; x++) big[y * W * Z + x] = px[Math.floor(y / Z) * W + Math.floor(x / Z)];
writeFileSync(out, grayPNG(big, W * Z, H * Z));
