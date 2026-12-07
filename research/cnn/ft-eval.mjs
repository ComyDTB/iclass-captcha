// On-device learning test on the HARD synthetic styles (never real captchas).
// Streams K captchas (5% wrong labels, like occasional AI mistakes) into a recognizer the way the extension does:
// learn() each answer, then train right away (from 12 answers on). At checkpoints, reads a fixed test set.
//   node research/cnn/ft-eval.mjs <recognizer.js> [--styles a,b] [--ks 25,50,100,200] [--test 100] [--cfg '{"lr":1e-3}']
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mulberry32, renderStyled } from './gen.mjs';
import { HARD } from './hard.mjs';
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const require = createRequire(import.meta.url);
const mod = require(resolve(args[0]));
const styles = opt('styles', 'x_dark,x_scrawl,x_big,x_dots').split(',');
const ks = opt('ks', '25,50,100,200').split(',').map(Number);
const testN = Number(opt('test', 100));
const cfg = JSON.parse(opt('cfg', '{}'));
const seed = Number(opt('seed', 1));
const probe = mod.createRecognizer({ n: 6 });
const isNew = !!(probe.replaySteps || probe.retrainSteps);
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const b64 = (u8) => Buffer.from(u8).toString('base64');
const rows = [];
for (const style of styles) {
  const st = HARD[style];
  const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
  const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
  const rNoise = mulberry32((hashStr(style) ^ (seed * 104729)) >>> 0);
  const test = Array.from({ length: testN }, () => renderStyled(st, rTest));
  const R = mod.createRecognizer({ n: 6, ...cfg });
  const items = [];
  let untrained = 0, trainMs = 0, preq = [];
  const t0 = performance.now();
  for (let k = 1; k <= ks[ks.length - 1]; k++) {
    const img = renderStyled(st, rTrain);
    let label = img.label;
    if (rNoise() < 0.05) { const i = Math.floor(rNoise() * 6); label = label.slice(0, i) + ((Number(label[i]) + 1 + Math.floor(rNoise() * 9)) % 10) + label.slice(i + 1); }
    preq.push(R.predict(img.gray, img.w, img.h, 6).digits === img.label ? 1 : 0);
    R.learn(img.gray, img.w, img.h, label);
    const bytes = Uint8Array.from(img.gray, (v) => Math.max(0, Math.min(255, Math.round(v))));
    items.push({ w: img.w, h: img.h, g: b64(bytes), l: label });
    untrained++;
    const t = performance.now();
    if (isNew && items.length >= 12) { R.train(items, untrained); untrained = 0; }
    if (!isNew && ks.includes(k) && R.train) R.train();
    trainMs += performance.now() - t;
    if (ks.includes(k)) {
      let whole = 0, digit = 0, conf = 0, confOk = 0;
      for (const im of test) {
        const p = R.predict(im.gray, im.w, im.h, 6);
        const d = String(p.digits || '');
        if (d === im.label) whole++;
        for (let i = 0; i < 6; i++) if (d[i] === im.label[i]) digit++;
        if (p.confident) { conf++; if (d === im.label) confOk++; }
      }
      const last = preq.slice(-25);
      rows.push({ style, K: k, whole: whole / testN, digit: digit / testN / 6, cov: conf / testN, prec: conf ? confOk / conf : null, preq25: last.reduce((a, b) => a + b, 0) / last.length, trainMsPerLearn: trainMs / k });
    }
  }
  process.stderr.write(style + ' done ' + ((performance.now() - t0) / 1000).toFixed(0) + 's\n');
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const f = (v) => (v === null || v === undefined ? '  -  ' : v.toFixed(3));
console.log('style       K   whole  digit  cov    prec   preq25 trainMs/learn');
for (const style of [...styles, 'ALL']) for (const K of ks) {
  const rs = rows.filter((r) => (style === 'ALL' || r.style === style) && r.K === K);
  const pr = rs.map((r) => r.prec).filter((v) => v !== null);
  console.log(style.padEnd(10), String(K).padStart(4), ' ', f(mean(rs.map((r) => r.whole))), f(mean(rs.map((r) => r.digit))), f(mean(rs.map((r) => r.cov))), pr.length ? f(Math.min(...pr)) : '  -  ', f(mean(rs.map((r) => r.preq25))), mean(rs.map((r) => r.trainMsPerLearn)).toFixed(0).padStart(6));
}
