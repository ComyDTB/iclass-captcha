// compact localisation summary: per style imgAllOk (all 6 centres within 0.25 pitch of GT bbox centre); env SETS = overrides
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { renderCaptchaGT, mulberry32, STYLES, HOLDOUT } from './synthx.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.env.REC || 'research/segment/recognizer.js'));
const sets = process.env.SETS || '';
for (const kv of sets.split(',').filter(Boolean)) { const [k, v] = kv.split('='); const [o, key] = k.split('.'); mod[o][key] = Number(v); }
const M = Number(process.env.M || 80);
const styles = [...Object.keys(STYLES), ...Object.keys(HOLDOUT)];
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const parts = []; let tot = 0, totE = 0, totY = 0;
for (const st of styles) {
  const r = mulberry32(hashStr(st) ^ 4242);
  let ok = 0, err = 0, ye = 0;
  for (let k = 0; k < M; k++) {
    const im = renderCaptchaGT(st, r);
    const sg = mod.segment(im.gray, im.w, im.h, 6);
    const pitch = (im.glyphs[5].bcx - im.glyphs[0].bcx) / 5;
    let good = true;
    for (let i = 0; i < 6; i++) { const e = Math.abs(sg.slots[i].cx - im.glyphs[i].bcx) / pitch; err += e; if (e > 0.25) good = false; ye += Math.abs(sg.slots[i].cy - im.glyphs[i].bcy) / (im.glyphs[i].y1 - im.glyphs[i].y0 + 1); }
    if (good) ok++;
  }
  tot += ok / M; totE += err / M / 6; totY += ye / M / 6;
  parts.push(st.slice(0, 5) + ' ' + (ok / M).toFixed(2));
}
console.log('SEG', (sets || 'default').padEnd(36), 'mean', (tot / styles.length).toFixed(3), 'err', (totE / styles.length).toFixed(3), 'yerr', (totY / styles.length).toFixed(3), '|', parts.join(' '));
