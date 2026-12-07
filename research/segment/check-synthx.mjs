// verifies synthx.mjs reproduces bench synth exactly for bench styles
import { renderCaptcha, mulberry32, STYLES } from '../bench/synth.mjs';
import { renderCaptchaGT } from './synthx.mjs';
let bad = 0;
for (const st of Object.keys(STYLES)) {
  const r1 = mulberry32(123), r2 = mulberry32(123);
  for (let i = 0; i < 20; i++) {
    const a = renderCaptcha(st, r1), b = renderCaptchaGT(st, r2);
    if (a.label !== b.label) bad++;
    for (let p = 0; p < a.gray.length; p++) if (a.gray[p] !== b.gray[p]) { bad++; break; }
  }
}
console.log('mismatches', bad);
