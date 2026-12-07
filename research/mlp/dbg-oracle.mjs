// Oracle check on gen HOLDOUT styles: digit accuracy with DP-decoded centres vs. true centres (pretrained net, optional fine-tune)
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import * as G from './gen.mjs';
const require = createRequire(import.meta.url);
const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : def; };
const R = require('./recognizer.js');
Object.assign(R.MLPR_CFG, JSON.parse(opt('cfg', '{}')));
const pre = JSON.parse(readFileSync(opt('pre', 'pretrained-a1.json'), 'utf8'));
const net = R.mlprUnpackNet(pre);
const C = R.MLPR_CFG;
const styles = opt('styles', Object.keys(G.HOLDOUT).join(',')).split(',');
for (const sname of styles) {
  const rnd = G.mulberry32(99);
  let dDP = 0, dOr = 0, tot = 0, posErr = 0, segBad = 0, wDP = 0, wOr = 0;
  const acts = R.mlprActs(net);
  for (let t = 0; t < 60; t++) {
    const img = G.renderStyle(G.HOLDOUT[sname], rnd);
    const st = R.mlprStrip(img.gray, img.w, img.h);
    const r = R.mlprDecode(net, st, 6, null, acts);
    const pitch = (st.x1 - st.x0) / 6;
    let okDP = 0, okOr = 0;
    for (let i = 0; i < 6; i++) {
      const truth = Number(img.label[i]);
      let bk = 0, bp = -1;
      for (let k = 0; k < 10; k++) if (r.probs[i * C.NOUT + k] > bp) { bp = r.probs[i * C.NOUT + k]; bk = k; }
      if (bk === truth) okDP++;
      const gc = img.centers[i].x * st.sc;
      posErr += Math.abs(r.centers[i] - gc) / pitch;
      if (Math.abs(r.centers[i] - gc) > 0.35 * pitch) segBad++;
      R.mlprWindow(st, gc, C.WIN * pitch, acts[0]);
      const p = R.mlprForward(net, acts);
      let ok = 0, op = -1;
      for (let k = 0; k < 10; k++) if (p[k] > op) { op = p[k]; ok = k; }
      if (ok === truth) okOr++;
    }
    dDP += okDP; dOr += okOr; tot += 6; if (okDP === 6) wDP++; if (okOr === 6) wOr++;
  }
  console.log(sname.padEnd(10), 'digit DP', (dDP / tot).toFixed(3), 'oracle', (dOr / tot).toFixed(3), 'whole DP', (wDP / 60).toFixed(3), 'oracle', (wOr / 60).toFixed(3), 'meanPosErr', (posErr / tot).toFixed(3), 'segBad', (segBad / tot).toFixed(3));
}
