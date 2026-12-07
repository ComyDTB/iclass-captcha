// Pretrained-only accuracy of a recognizer on the HARD styles (nothing learned).
//   node research/cnn/hardbase.mjs <recognizer.js>
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mulberry32, renderStyled } from './gen.mjs';
import { HARD } from './hard.mjs';
const require = createRequire(import.meta.url);
const mod = require(resolve(process.argv[2]));
for (const [name, st] of Object.entries(HARD)) {
  const rnd = mulberry32(12345);
  const R = mod.createRecognizer({ n: 6 });
  let whole = 0, digit = 0; const N = 150;
  for (let i = 0; i < N; i++) {
    const img = renderStyled(st, rnd);
    const d = R.predict(img.gray, img.w, img.h, 6).digits;
    if (d === img.label) whole++;
    for (let k = 0; k < 6; k++) if (d[k] === img.label[k]) digit++;
  }
  console.log(name.padEnd(10), 'whole', (whole / N).toFixed(2), 'digit', (digit / N / 6).toFixed(2));
}
