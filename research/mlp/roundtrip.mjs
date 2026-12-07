// export/import round trip check: predictions before and after must match
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { mulberry32, renderCaptcha } from '../bench/synth.mjs';
const require = createRequire(import.meta.url);
const R = require('./recognizer.js');
if (process.argv[2]) R.setPretrained(JSON.parse(readFileSync(process.argv[2], 'utf8')));
const rnd = mulberry32(9);
const rec = R.createRecognizer({ n: 6 });
for (let i = 0; i < 40; i++) { const img = renderCaptcha('stroke', rnd); rec.learn(img.gray, img.w, img.h, img.label); }
rec.train();
const js = rec.exportJSON();
const rec2 = R.createRecognizer({ n: 6, json: js });
let same = 0, sameConf = 0;
const N = 40;
for (let i = 0; i < N; i++) {
  const img = renderCaptcha('stroke', rnd);
  const a = rec.predict(img.gray, img.w, img.h, 6), b = rec2.predict(img.gray, img.w, img.h, 6);
  if (a.digits === b.digits) same++;
  if (a.confident === b.confident) sameConf++;
}
console.log('json KB', (js.length / 1024).toFixed(1), 'same digits', same, '/', N, 'same conf', sameConf, '/', N);
