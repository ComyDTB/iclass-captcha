// Debug: render a few images of a style, show gray | ink map (x3 zoom) into a PNG.
import { writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { renderX, mulberry32 } from './synthx.mjs';
import { grayPNG } from './png.mjs';
const require = createRequire(import.meta.url);
const R = require('./recognizer.js');
const style = process.argv[2] || 'noisy', out = process.argv[3], N = 4, Z = 3;
const r = mulberry32(7);
const imgs = Array.from({ length: N }, () => renderX(style, r));
const W = imgs[0].w, H = imgs[0].h;
const PW = (2 * W + 4) * Z, PH = N * (H + 2) * Z;
const px = new Uint8Array(PW * PH).fill(128);
imgs.forEach((img, k) => {
  const ink = R.kpInkMap(img.gray, img.w, img.h);
  for (let y = 0; y < H * Z; y++) for (let x = 0; x < W * Z; x++) {
    const sy = Math.floor(y / Z), sx = Math.floor(x / Z);
    px[(k * (H + 2) * Z + y) * PW + x] = img.gray[sy * W + sx];
    px[(k * (H + 2) * Z + y) * PW + x + (W + 4) * Z] = 255 - Math.round(255 * ink[sy * W + sx]);
  }
  for (const g of img.glyphs) for (let y = 0; y < 4; y++) px[(k * (H + 2) * Z + y) * PW + Math.round(g.cx * Z) + (W + 4) * Z] = 0;
});
writeFileSync(out, grayPNG(px, PW, PH));
