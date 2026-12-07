// Speed micro-benchmark: train to K, then time predict (min over 3 passes) for a recognizer; compares with baseline.
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { renderX, mulberry32 } from './synthx.mjs';
const require = createRequire(import.meta.url);
const recs = process.argv.slice(2).filter((a) => a.endsWith('.js'));
const style = process.argv.find((a) => a.startsWith('style=')) ?.slice(6) || 'stroke';
const K = Number(process.argv.find((a) => a.startsWith('K='))?.slice(2) || 160);
const r = mulberry32(3);
const train = Array.from({ length: K }, () => renderX(style, r));
const test = Array.from({ length: 40 }, () => renderX(style, r));
for (const p of recs) {
  const mod = require(resolve(p));
  const R = mod.createRecognizer({ n: 6 });
  let t = performance.now();
  for (const im of train) R.learn(im.gray, im.w, im.h, im.label);
  const learnMs = (performance.now() - t) / K;
  t = performance.now();
  if (R.train) R.train();
  const trainMs = performance.now() - t;
  let best = Infinity;
  for (let pass = 0; pass < 3; pass++) {
    t = performance.now();
    for (const im of test) R.predict(im.gray, im.w, im.h, 6);
    best = Math.min(best, (performance.now() - t) / test.length);
  }
  const size = R.exportJSON ? (R.exportJSON().length / 1024).toFixed(0) : '-';
  console.log(p, style, 'K=' + K, 'predMs', best.toFixed(2), 'learnMs', learnMs.toFixed(2), 'trainMs', trainMs.toFixed(0), 'sizeKB', size);
}
