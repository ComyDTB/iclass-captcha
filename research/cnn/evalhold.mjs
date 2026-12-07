// Same protocol as research/bench/run.mjs, but on cnn/gen.mjs HOLDOUT styles (fonts never used in pretraining).
//   node research/cnn/evalhold.mjs <recognizer.js> [--quick] [--styles a,b] [--ks 20,60,160] [--json out]
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { writeFileSync } from 'node:fs';
import { mulberry32, renderStyled, HOLDOUT } from './gen.mjs';
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const quick = args.includes('--quick');
const styles = (opt('styles', '') || Object.keys(HOLDOUT).join(',')).split(',');
const seeds = opt('seeds', quick ? '1' : '1,2').split(',').map(Number);
const ks = opt('ks', quick ? '20,80' : '20,60,160').split(',').map(Number);
const testN = Number(opt('test', quick ? 60 : 120));
const require = createRequire(import.meta.url);
const mod = require(resolve(args[0]));
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const rows = [];
for (const style of styles) for (const seed of seeds) {
  const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
  const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
  const rNoise = mulberry32((hashStr(style) ^ (seed * 104729)) >>> 0);
  const test = Array.from({ length: testN }, () => renderStyled(HOLDOUT[style], rTest));
  const R = mod.createRecognizer({ n: 6 });
  let learned = 0;
  for (const K of ks) {
    while (learned < K) {
      const img = renderStyled(HOLDOUT[style], rTrain);
      let label = img.label;
      if (rNoise() < 0.05) { const i = Math.floor(rNoise() * 6); label = label.slice(0, i) + ((Number(label[i]) + 1 + Math.floor(rNoise() * 9)) % 10) + label.slice(i + 1); }
      R.learn(img.gray, img.w, img.h, label); learned++;
    }
    let t = performance.now(); if (R.train) R.train(); const trainMs = performance.now() - t;
    let whole = 0, digit = 0, conf = 0, confOk = 0, predMs = 0;
    for (const img of test) {
      t = performance.now(); const p = R.predict(img.gray, img.w, img.h, 6); predMs += performance.now() - t;
      const d = String(p.digits || '');
      if (d === img.label) whole++;
      for (let i = 0; i < 6; i++) if (d[i] === img.label[i]) digit++;
      if (p.confident) { conf++; if (d === img.label) confOk++; }
    }
    rows.push({ style, seed, K, whole: whole / testN, digit: digit / testN / 6, cov: conf / testN, prec: conf ? confOk / conf : null, predMs: predMs / testN, trainMs });
  }
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const f = (v) => (v === null ? '  -  ' : v.toFixed(3));
console.log('style       K   whole  digit  cov    prec   predMs trainMs');
for (const style of [...styles, 'ALL']) for (const K of ks) {
  const rs = rows.filter((r) => (style === 'ALL' || r.style === style) && r.K === K);
  const pr = rs.map((r) => r.prec).filter((v) => v !== null);
  console.log(style.padEnd(10), String(K).padStart(4), ' ', f(mean(rs.map((r) => r.whole))), f(mean(rs.map((r) => r.digit))), f(mean(rs.map((r) => r.cov))), pr.length ? f(Math.min(...pr)) : '  -  ', mean(rs.map((r) => r.predMs)).toFixed(1).padStart(6), Math.max(...rs.map((r) => r.trainMs)).toFixed(0).padStart(7));
}
if (opt('json', null)) writeFileSync(opt('json'), JSON.stringify(rows, null, 1));
