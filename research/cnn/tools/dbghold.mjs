// calibration diagnostics on a holdout style (same protocol as evalhold.mjs)
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mulberry32, renderStyled, HOLDOUT } from '../gen.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.argv[2]));
const style = process.argv[3] || 'h_hand';
const K = Number(process.argv[4] || 80);
const seed = Number(process.argv[5] || 1);
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
const rNoise = mulberry32((hashStr(style) ^ (seed * 104729)) >>> 0);
const R = mod.createRecognizer({ n: 6, ...JSON.parse(process.argv[6] || '{}') });
const corrupt = new Set();
for (let k = 0; k < K; k++) {
  const img = renderStyled(HOLDOUT[style], rTrain);
  let label = img.label;
  if (rNoise() < 0.05) { const i = Math.floor(rNoise() * 6); label = label.slice(0, i) + ((Number(label[i]) + 1 + Math.floor(rNoise() * 9)) % 10) + label.slice(i + 1); corrupt.add(k); }
  R.learn(img.gray, img.w, img.h, label);
}
R.train();
const d = R._debug();
console.log(style, 'K', K, 'corrupt', corrupt.size, JSON.stringify(d.info), 'thr', d.threshold);
const recs = d.cvAll.slice().sort((a, b) => b.s - a.s);
console.log(recs.map((r) => r.s.toFixed(1) + (r.ok ? '' : (corrupt.has(r.q) ? 'N' : 'x') + (r.susp ? '*' : '') + (r.nm > 1 ? 'm' : '') + (r.lgm !== undefined ? `(${r.lgm.toFixed(0)},${r.lpl.toFixed(0)})` : ''))).join(' '));
