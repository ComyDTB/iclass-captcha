// Confidence-score study: after fine-tuning at K, collect test predictions with several candidate scores
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { STYLES, mulberry32, renderCaptcha, corruptLabel } from '../bench/synth.mjs';
import * as G from './gen.mjs';
const require = createRequire(import.meta.url);
const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : def; };
const R = require('./recognizer.js');
Object.assign(R.MLPR_CFG, JSON.parse(opt('cfg', '{"PREQ":0}')));
R.setPretrained(JSON.parse(readFileSync(opt('pre', 'pretrained-a1.json'), 'utf8')));
const C = R.MLPR_CFG;
const styles = opt('styles', Object.keys(STYLES).join(',') + ',' + Object.keys(G.HOLDOUT).join(',')).split(',');
const K = Number(opt('k', 80));
const testN = Number(opt('test', 120));
const seed = Number(opt('seed', 1));
const render = (s, r) => (G.HOLDOUT[s] ? G.renderStyle(G.HOLDOUT[s], r) : renderCaptcha(s, r));
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const all = [];
function decodeWith(net, st, win) {
  const save = C.WIN; C.WIN = win;
  const r = R.mlprDecode(net, st, 6, null);
  C.WIN = save;
  return r;
}
for (const style of styles) {
  const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
  const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
  const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
  const rec = R.createRecognizer({ n: 6 });
  for (let i = 0; i < K; i++) {
    const img = render(style, rTrain);
    let label = img.label;
    const ln = (STYLES[style] || {}).labelNoise;
    if (ln && rNoise() < ln) label = corruptLabel(label, rNoise);
    rec.learn(img.gray, img.w, img.h, label);
  }
  if (K) rec.train();
  const { net, base } = rec._debug();
  const rows = [];
  for (let t = 0; t < testN; t++) {
    const img = render(style, rTest);
    const st = R.mlprStrip(img.gray, img.w, img.h);
    const r0 = decodeWith(net, st, C.WIN);
    const s0 = R.mlprSummarize(r0.probs, 6, C.NOUT);
    const r1 = decodeWith(net, st, C.WIN * 0.88);
    const s1 = R.mlprSummarize(r1.probs, 6, C.NOUT);
    const r2 = decodeWith(net, st, C.WIN * 1.12);
    const s2 = R.mlprSummarize(r2.probs, 6, C.NOUT);
    const rb = decodeWith(base, st, C.WIN);
    const sb = R.mlprSummarize(rb.probs, 6, C.NOUT);
    // averaged probabilities over the 3 window widths (positions from each decode)
    const avg = new Float32Array(6 * C.NOUT);
    for (let i = 0; i < avg.length; i++) avg[i] = (r0.probs[i] + r1.probs[i] + r2.probs[i]) / 3;
    const sa = R.mlprSummarize(avg, 6, C.NOUT);
    const acts = R.mlprActs(net);
    const sl = R.mlprSummarize(R.mlprTTA(net, st, r0, acts, C.TTA), 6, C.NOUT);
    const lAgree = sl.digits === s0.digits;
    rows.push({
      ok: s0.digits === img.label, okA: sa.digits === img.label, okL: sl.digits === img.label,
      lMin: sl.minP * (lAgree ? 1 : 0.5), lProd: sl.prod * (lAgree ? 1 : 0.5),
      minP: s0.minP, prod: s0.prod, minM: s0.minM,
      tta: s0.digits === s1.digits && s0.digits === s2.digits ? 1 : 0,
      ttaMin: Math.min(s0.minP, s1.minP, s2.minP) * (s0.digits === s1.digits && s0.digits === s2.digits ? 1 : 0),
      avgMin: sa.minP,
      baseAgree: sb.digits === s0.digits ? 1 : 0,
    });
  }
  all.push({ style, rows });
}
const scores = ['minP', 'prod', 'minM', 'ttaMin', 'avgMin', 'lMin', 'lProd'];
function covAt(rows, key, thr) {
  const sel = rows.filter((r) => r[key] >= thr);
  return [sel.length / rows.length, sel.length ? sel.filter((r) => r.ok).length / sel.length : null];
}
console.log('style       whole  wholeAvg  tta-agree(cov/prec) | per score: oracle cov@prec>=.97 ; cov/prec at fixed thr');
for (const { style, rows } of all) {
  const whole = rows.filter((r) => r.ok).length / rows.length;
  const wholeA = rows.filter((r) => r.okA).length / rows.length;
  const wholeL = rows.filter((r) => r.okL).length / rows.length;
  const ta = covAt(rows, 'tta', 1);
  let line = `${style.padEnd(10)} ${whole.toFixed(3)} ${wholeA.toFixed(3)} ${wholeL.toFixed(3)}  tta ${ta[0].toFixed(2)}/${ta[1] === null ? '-' : ta[1].toFixed(2)}`;
  for (const key of scores) {
    const sorted = rows.slice().sort((a, b) => b[key] - a[key]);
    let best = 0, wrong = 0;
    for (let i = 0; i < sorted.length; i++) { if (!sorted[i].ok) wrong++; if ((i + 1 - wrong) / (i + 1) >= 0.97) best = i + 1; }
    line += ` | ${key} ${(best / rows.length).toFixed(2)}`;
  }
  console.log(line);
}
// fixed-threshold table
const thrs = { minP: [0.85, 0.9, 0.93], prod: [0.6, 0.7, 0.8], minM: [0.7, 0.8, 0.9], ttaMin: [0.8, 0.85, 0.9], avgMin: [0.8, 0.85, 0.9], lMin: [0.8, 0.85, 0.9], lProd: [0.5, 0.6, 0.7] };
for (const key of scores) {
  let line = key.padEnd(7);
  for (const th of thrs[key]) {
    line += `  @${th}: `;
    for (const { style, rows } of all) { const [c, p] = covAt(rows, key, th); line += `${style.slice(0, 4)} ${c.toFixed(2)}/${p === null ? '-' : p.toFixed(2)} `; }
  }
  console.log(line);
}
