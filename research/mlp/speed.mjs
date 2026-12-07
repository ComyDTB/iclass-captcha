// predict-time microbenchmark: node speed.mjs [pre.json] [cfg-json]
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { mulberry32, renderCaptcha } from '../bench/synth.mjs';
const require = createRequire(import.meta.url);
const R = require('./recognizer.js');
if (process.argv[2]) R.setPretrained(JSON.parse(readFileSync(process.argv[2], 'utf8')));
Object.assign(R.MLPR_CFG, JSON.parse(process.argv[3] || '{}'));
const rnd = mulberry32(3);
const imgs = [];
for (const s of ['clean', 'stroke', 'noisy', 'overlap', 'inverted']) for (let i = 0; i < 30; i++) imgs.push(renderCaptcha(s, rnd));
const rec = R.createRecognizer({ n: 6 });
for (let rep = 0; rep < 2; rep++) {
  const t = performance.now();
  for (const img of imgs) rec.predict(img.gray, img.w, img.h, 6);
  console.log('predict ms/img', ((performance.now() - t) / imgs.length).toFixed(2));
}
