// extent / per-slot error breakdown
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { renderCaptchaGT, mulberry32 } from './synthx.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.env.REC || 'research/segment/recognizer.js'));
const styles = (process.argv[2] || 'tight,overlap,boldtouch,fixedgap,noisy').split(',');
const M = Number(process.argv[3] || 60);
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
for (const st of styles) {
  const r = mulberry32(hashStr(st) ^ 4242);
  let eL = 0, eR = 0, badL = 0, badR = 0, slotErr = new Float64Array(6), slotBad = new Int32Array(6);
  for (let k = 0; k < M; k++) {
    const im = renderCaptchaGT(st, r);
    const sg = mod.segment(im.gray, im.w, im.h, 6);
    const g = im.glyphs;
    const pitch = (g[5].bcx - g[0].bcx) / 5;
    const gl = Math.min(...g.map((q) => q.x0)), gr = Math.max(...g.map((q) => q.x1)) + 1;
    const dl = (sg.ext[0] - gl) / pitch, dr = (sg.ext[1] - gr) / pitch;
    eL += Math.abs(dl); eR += Math.abs(dr);
    if (Math.abs(dl) > 0.3) badL++; if (Math.abs(dr) > 0.3) badR++;
    for (let i = 0; i < 6; i++) { const e = (sg.slots[i].cx - g[i].bcx) / pitch; slotErr[i] += Math.abs(e); if (Math.abs(e) > 0.25) slotBad[i]++; }
  }
  console.log(st.padEnd(10), 'extL', (eL / M).toFixed(2), 'badL', badL, ' extR', (eR / M).toFixed(2), 'badR', badR, ' slotErr', Array.from(slotErr, (v) => (v / M).toFixed(2)).join(' '), ' bad', Array.from(slotBad).join(' '));
}
