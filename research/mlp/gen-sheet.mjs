// contact sheet of generator output: node research/mlp/gen-sheet.mjs [out.png] [seed]
import { writeFileSync } from 'node:fs';
import { grayPNG } from './png.mjs';
import { sampleStyle, renderStyle, mulberry32, HOLDOUT } from './gen.mjs';
const out = process.argv[2] || 'research/mlp/gen-sheet.png';
const rnd = mulberry32(Number(process.argv[3] || 7));
const imgs = [];
const ver = Number(process.argv[4] || 1);
for (let i = 0; i < 30; i++) imgs.push(renderStyle(sampleStyle(rnd, ver), rnd));
for (const k of Object.keys(HOLDOUT)) imgs.push(renderStyle(HOLDOUT[k], rnd));
const cols = 5, Z = 2, cw = 230 * Z, ch = 70 * Z;
const W = cols * cw, H = Math.ceil(imgs.length / cols) * ch;
const px = new Uint8Array(W * H).fill(128);
imgs.forEach((img, i) => {
  const ox = (i % cols) * cw, oy = Math.floor(i / cols) * ch;
  for (let y = 0; y < Math.min(img.h * Z, ch - 2); y++) for (let x = 0; x < Math.min(img.w * Z, cw - 2); x++) px[(oy + y) * W + ox + x] = Math.round(img.gray[Math.floor(y / Z) * img.w + Math.floor(x / Z)]);
  for (const c of img.centers) { const X = ox + Math.round(c.x * Z); if (X < ox + cw - 2) px[(oy + Math.min(img.h * Z, ch - 3)) * W + X] = 255; }
});
writeFileSync(out, grayPNG(px, W, H));
console.log('wrote', out, imgs.map((m) => m.label).join(' '));
