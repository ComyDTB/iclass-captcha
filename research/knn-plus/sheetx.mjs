// Visual check of the holdout styles (and parity check vs the bench renderer).
import { writeFileSync } from 'node:fs';
import { grayPNG } from './png.mjs';
import { renderCaptcha, STYLES } from '../bench/synth.mjs';
import { renderX, mulberry32, HOLDOUT } from './synthx.mjs';

// parity
let bad = 0;
for (const s of Object.keys(STYLES)) {
  const r1 = mulberry32(5), r2 = mulberry32(5);
  for (let k = 0; k < 20; k++) {
    const a = renderCaptcha(s, r1), b = renderX(s, r2);
    if (a.label !== b.label) bad++;
    for (let i = 0; i < a.gray.length; i++) if (a.gray[i] !== b.gray[i]) { bad++; break; }
  }
}
console.log('parity mismatches:', bad);
const styles = process.argv[3] ? process.argv[3].split(',') : Object.keys(HOLDOUT);
const per = 3, Z = 3, pad = 6;
const cellW = 180 * Z, cellH = 56 * Z;
const W = per * (cellW + pad) + pad, H = styles.length * (cellH + pad) + pad;
const px = new Uint8Array(W * H).fill(128);
styles.forEach((s, row) => {
  const r = mulberry32(11 + row);
  for (let k = 0; k < per; k++) {
    const img = renderX(s, r);
    const ox = pad + k * (cellW + pad), oy = pad + row * (cellH + pad);
    for (let y = 0; y < img.h * Z; y++) for (let x = 0; x < img.w * Z; x++) {
      px[(oy + y) * W + ox + x] = Math.round(img.gray[Math.floor(y / Z) * img.w + Math.floor(x / Z)]);
    }
  }
});
const out = process.argv[2] || "holdout-sheet.png";
writeFileSync(out, grayPNG(px, W, H));
console.log('wrote', out, styles.join(' / '));
