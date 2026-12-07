// Dump strips (with chosen windows) of misclassified test images to a PNG; prints truth/pred.
import { writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { renderX, mulberry32, corruptLabel, ALL_STYLES } from './synthx.mjs';
import { grayPNG } from './png.mjs';
const require = createRequire(import.meta.url);
const mod = require('./recognizer.js');
const style = process.argv[2] || 'stroke', K = Number(process.argv[3] || 80), out = process.argv[4];
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const seed = 1, st = ALL_STYLES[style];
const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
const test = Array.from({ length: 60 }, () => renderX(style, rTest));
const R = mod.createRecognizer({ n: 6 });
for (let k = 0; k < K; k++) { const img = renderX(style, rTrain); let l = img.label; if (st.labelNoise && rNoise() < st.labelNoise) l = corruptLabel(l, rNoise); R.learn(img.gray, img.w, img.h, l); }
R.train();
const errs = [];
for (const img of test) { const d = R.debugStrip(img.gray, img.w, img.h, 6); if (d.digits !== img.label) errs.push([img, d]); }
const show = errs.slice(0, 10), Z = 4;
const SW = Math.max(...show.map((e) => e[1].SW)), HS = show[0][1].HS;
const PW = SW * Z, PH = show.length * (HS + 2) * Z;
const px = new Uint8Array(PW * PH).fill(200);
show.forEach(([img, d], k) => {
  for (let y = 0; y < HS * Z; y++) for (let x = 0; x < d.SW * Z; x++) px[(k * (HS + 2) * Z + y) * PW + x] = 255 - Math.round(255 * Math.min(1, d.s[Math.floor(y / Z) * d.SW + Math.floor(x / Z)]));
  d.lefts.forEach((l, i) => { for (let y = 0; y < HS * Z; y += 2) { const a = (k * (HS + 2) * Z + y) * PW; if (l * Z >= 0 && l * Z < PW) px[a + l * Z] = i % 2 ? 60 : 0; } });
  console.log(k, 'truth', img.label, 'pred', d.digits, d.slots.map((s) => s.margin.toFixed(2)).join(' '));
});
writeFileSync(out, grayPNG(px, PW, PH));
