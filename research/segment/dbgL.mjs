import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { writeFileSync } from 'node:fs';
import { renderCaptchaGT, mulberry32 } from './synthx.mjs';
import { grayPNG } from './png.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve('research/segment/recognizer.js'));
const st = process.argv[2] || 'clean', r = mulberry32(Number(process.argv[3] || 5)), cnt = Number(process.argv[4] || 4);
const rows = [];
for (let k = 0; k < cnt; k++) {
  const im = renderCaptchaGT(st, r);
  const ink = mod.inkMap(im.gray, im.w, im.h).ink;
  const t = performance.now();
  const rl = mod.removeLines(ink, im.w, im.h, 6);
  const ms = performance.now() - t;
  rows.push({ im, ink, rl, ms }); console.log(im.label, rl.paths.map(p=>p.x0+'-'+p.x1+'@'+p.c+'/'+p.k.toFixed(2)).join(' '));
}
const w = rows[0].im.w, h = rows[0].im.h, W = 4 * (w + 2), H = cnt * (h + 2), Z = 3;
const px = new Uint8Array(W * H).fill(128);
rows.forEach(({ im, ink, rl }, j) => {
  const put = (ox, arr, f) => { for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) px[(j * (h + 2) + y) * W + ox + x] = f(arr[y * w + x]); };
  put(0, im.gray, (v) => v); put(w + 2, ink, (v) => 255 - 255 * v); put(2 * (w + 2), ink.map((v,i)=>Math.max(0,v-rl.ink[i])), (v) => 255 - 255 * v); put(3 * (w + 2), rl.ink, (v) => 255 - 255 * v);
});
const big = new Uint8Array(W * Z * H * Z);
for (let y = 0; y < H * Z; y++) for (let x = 0; x < W * Z; x++) big[y * W * Z + x] = px[Math.floor(y / Z) * W + Math.floor(x / Z)];
writeFileSync('C:/Users/user/AppData/Local/Temp/claude/s/775890165802/scratchpad/lines.png', grayPNG(big, W * Z, H * Z));
console.log('ms', rows.map((r) => r.ms.toFixed(2)).join(' '));
