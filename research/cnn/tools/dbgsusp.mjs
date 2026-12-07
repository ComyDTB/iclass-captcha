// print single-digit CV disagreements: model logit of its digit, log-prob of the label digit, whether label was corrupted
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mulberry32, renderCaptcha, corruptLabel, STYLES } from '../../bench/synth.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.argv[2]));
const K = Number(process.argv[3] || 60);
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
for (const style of (process.argv[4] || 'labelnoise,inverted,noisy,overlap,tight').split(',')) for (const seed of [1, 2]) {
  const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
  const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
  const R = mod.createRecognizer({ n: 6 });
  const corrupt = new Set();
  for (let k = 0; k < K; k++) {
    const img = renderCaptcha(style, rTrain); let label = img.label;
    if (STYLES[style].labelNoise && rNoise() < STYLES[style].labelNoise) { label = corruptLabel(label, rNoise); corrupt.add(k); }
    R.learn(img.gray, img.w, img.h, label);
  }
  R.train();
  const d = R._debug();
  const singles = d.cvAll.filter((r) => r.lgm !== undefined).map((r) => `${corrupt.has(r.q) ? 'NOISE' : 'err'}:${r.pair} lg ${r.lgm.toFixed(1)} lpl ${r.lpl.toFixed(1)}`);
  console.log('  multi:', d.cvAll.filter((r) => r.nm > 1).map((r) => (corrupt.has(r.q) ? 'NOISE ' : '') + r.pred + ' s=' + r.s.toFixed(1)).join(' | '), 'flagged', d.cvAll.filter((r)=>r.susp).length, JSON.stringify(d.info));
  console.log(style, seed, 'corrupt', corrupt.size, 'multi-errors', d.cvAll.filter((r) => !r.ok && r.lgm === undefined).length, '|', singles.join(' | '));
}
