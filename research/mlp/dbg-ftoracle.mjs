// fine-tune with oracle centres vs forced alignment (gen HOLDOUT styles)
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import * as G from './gen.mjs';
const require = createRequire(import.meta.url);
const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : def; };
const R = require('./recognizer.js');
Object.assign(R.MLPR_CFG, JSON.parse(opt('cfg', '{"PREQ":0}')));
R.setPretrained(JSON.parse(readFileSync(opt('pre', 'pretrained-a1.json'), 'utf8')));
const styles = opt('styles', 'h_seven,h_bm68,h_narrow').split(',');
const K = Number(opt('k', 80));
for (const sname of styles) {
  const out = [];
  for (const mode of ['align', 'oracle']) {
    const rTr = G.mulberry32(5), rTe = G.mulberry32(77);
    const rec = R.createRecognizer({ n: 6 });
    for (let i = 0; i < K; i++) {
      const img = G.renderStyle(G.HOLDOUT[sname], rTr);
      if (mode === 'oracle') rec._learnFixed(img.gray, img.w, img.h, img.label, img.centers.map((c) => c.x));
      else rec.learn(img.gray, img.w, img.h, img.label);
    }
    rec.train();
    let wh = 0, dg = 0;
    for (let t = 0; t < 60; t++) {
      const img = G.renderStyle(G.HOLDOUT[sname], rTe);
      const p = rec.predict(img.gray, img.w, img.h, 6);
      if (p.digits === img.label) wh++;
      for (let i = 0; i < 6; i++) if (p.digits[i] === img.label[i]) dg++;
    }
    out.push(`${mode} whole ${(wh / 60).toFixed(3)} digit ${(dg / 360).toFixed(3)}`);
  }
  console.log(sname.padEnd(10), out.join('  |  '));
}
