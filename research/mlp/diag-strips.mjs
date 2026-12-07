// Diagnostic: render a few captchas per bench style, show original + strip (with text extent / even split marks).
// node research/mlp/diag-strips.mjs [out.png]
import { createRequire } from 'node:module';
import { writeFileSync } from 'node:fs';
import { renderCaptcha, mulberry32, STYLES } from '../bench/synth.mjs';
import { grayPNG } from './png.mjs';
import * as G from './gen.mjs';

const require = createRequire(import.meta.url);
const R = require('./recognizer.js');
const out = process.argv[2] || 'research/mlp/diag-strips.png';
const styles = process.argv[3] ? process.argv[3].split(',') : Object.keys(STYLES);
const rc = (s, r) => (G.HOLDOUT[s] ? G.renderStyle(G.HOLDOUT[s], r) : renderCaptcha(s, r));
const per = 4, Z = 3;
const cellW = 160 * Z, cellH = 48 * Z + 30 * Z;
const W = per * cellW, H = styles.length * cellH;
const px = new Uint8Array(W * H).fill(128);
styles.forEach((s, si) => {
  const rnd = mulberry32(1000 + si);
  for (let k = 0; k < per; k++) {
    const img = rc(s, rnd);
    const ox = k * cellW, oy = si * cellH;
    for (let y = 0; y < img.h * Z; y++) for (let x = 0; x < img.w * Z; x++) px[(oy + y) * W + ox + x] = Math.round(img.gray[Math.floor(y / Z) * img.w + Math.floor(x / Z)]);
    const st = R.mlprStrip(img.gray, img.w, img.h);
    const oy2 = oy + img.h * Z + 2;
    const SH = R.MLPR_CFG.SH;
    for (let y = 0; y < SH * 2; y++) for (let x = 0; x < Math.min(st.W * 2, cellW - 4); x++) {
      px[(oy2 + y) * W + ox + x] = 255 - st.s[Math.floor(y / 2) * st.W + Math.floor(x / 2)];
    }
    const mark = (xx, v) => { for (let y = 0; y < SH * 2; y++) { const X = ox + Math.round(xx * 2); if (X >= ox && X < ox + cellW) px[(oy2 + y) * W + X] = v; } };
    mark(st.x0, 0); mark(st.x1, 0);
    const p = (st.x1 - st.x0) / 6;
    for (let i = 1; i < 6; i++) mark(st.x0 + i * p, 200);
  }
});
writeFileSync(out, grayPNG(px, W, H));
console.log('wrote', out);
