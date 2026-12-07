// Fast experiment harness: cached synthetic sets (bench styles + holdout styles from synthx.mjs),
// parameter overrides, same metrics as the bench (whole/digit/cov/prec/predMs) + train/learn timing.
// usage: node research/segment/exp.mjs [--rec path] [--styles a,b] [--ks 20,60,160] [--test 100] [--seeds 1]
//        [--set SEG.X=1,CLS.Y=2] [--holdout]
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { existsSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { renderCaptchaGT, mulberry32, corruptLabel, STYLES, HOLDOUT } from './synthx.mjs';
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const require = createRequire(import.meta.url);
const mod = require(resolve(opt('rec', 'research/segment/recognizer.js')));
const ks = opt('ks', '20,60,160').split(',').map(Number);
const T = Number(opt('test', 100));
const seeds = opt('seeds', '1').split(',').map(Number);
let styles = opt('styles', '');
if (!styles) styles = args.includes('--holdout') ? Object.keys(HOLDOUT).join(',') : args.includes('--all') ? [...Object.keys(STYLES), ...Object.keys(HOLDOUT)].join(',') : Object.keys(STYLES).join(',');
styles = styles.split(',');
for (const kv of (opt('set', '') || '').split(',').filter(Boolean)) {
  const [k, v] = kv.split('=');
  const [obj, key] = k.split('.');
  mod[obj][key] = v === 'true' ? true : v === 'false' ? false : Number(v);
}
const CACHE = 'C:/Users/user/AppData/Local/Temp/claude/s/775890165802/scratchpad/cache/';
mkdirSync(CACHE, { recursive: true });
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
function getSet(st, seed, kind, n) {
  const f = CACHE + st + '-' + seed + '-' + kind + '-' + n + '.bin';
  const sty = STYLES[st] || HOLDOUT[st];
  if (existsSync(f)) {
    const j = JSON.parse(readFileSync(f, 'utf8'));
    return j.map((o) => ({ w: o.w, h: o.h, label: o.label, truth: o.truth, truth: o.truth, gray: (() => { const b = Buffer.from(o.g, 'base64'); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); })(), glyphs: o.glyphs }));
  }
  const r = mulberry32((hashStr(st) ^ (seed * (kind === 'train' ? 7919 : 15485863)) ^ 0x1234) >>> 0);
  const rn = mulberry32((hashStr(st) ^ (seed * 104729)) >>> 0);
  const out = [];
  for (let i = 0; i < n; i++) {
    const im = renderCaptchaGT(st, r);
    let label = im.label;
    if (kind === 'train' && st === 'labelnoise') { if (rn() < 0.05) label = corruptLabel(label, rn); }
    if (kind === 'train' && sty.labelNoise === undefined && args.includes('--noise-all')) { if (rn() < 0.05) label = corruptLabel(label, rn); }
    out.push({ w: im.w, h: im.h, label, truth: im.label, gray: im.gray, glyphs: im.glyphs });
  }
  writeFileSync(f, JSON.stringify(out.map((o) => ({ w: o.w, h: o.h, label: o.label, truth: o.truth, truth: o.truth, g: Buffer.from(o.gray.buffer).toString('base64'), glyphs: o.glyphs.map((g) => ({ bcx: g.bcx, bcy: g.bcy, x0: g.x0, x1: g.x1, y0: g.y0, y1: g.y1 })) }))));
  return out;
}
const Kmax = Math.max(...ks);
const rows = [];
const t00 = performance.now();
for (const st of styles) {
  for (const seed of seeds) {
    const train = getSet(st, seed, 'train', Kmax);
    const test = getSet(st, seed, 'test', T);
    const truthOf = (im) => im.truth || im.label;
    const R = mod.createRecognizer({ n: 6 });
    let learned = 0, learnMs = 0;
    for (const K of ks) {
      while (learned < K) { const im = train[learned]; const t = performance.now(); R.learn(im.gray, im.w, im.h, im.label); learnMs += performance.now() - t; learned++; }
      let t = performance.now();
      if (R.train) R.train();
      const trainMs = performance.now() - t;
      let whole = 0, digit = 0, conf = 0, confOk = 0, predMs = 0;
      for (const im of test) {
        t = performance.now();
        const p = R.predict(im.gray, im.w, im.h, 6);
        predMs += performance.now() - t;
        const d = String(p.digits);
        if (d === im.label) whole++;
        for (let i = 0; i < 6; i++) if (d[i] === im.label[i]) digit++;
        if (p.confident) { conf++; if (d === im.label) confOk++; }
      }
      rows.push({ st, seed, K, whole: whole / T, digit: digit / T / 6, cov: conf / T, prec: conf ? confOk / conf : null, predMs: predMs / T, trainMs, learnMs: learnMs / learned, size: K === Kmax && R.exportJSON ? R.exportJSON().length / 1024 : null });
    }
  }
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const f = (v, d = 3) => (v === null || v === undefined ? '  -  ' : v.toFixed(d));
console.log('style        K  whole  digit  cov    prec   predMs trainMs learnMs');
for (const st of [...styles, 'ALL']) for (const K of ks) {
  const rs = rows.filter((r) => (st === 'ALL' || r.st === st) && r.K === K);
  const pr = rs.map((r) => r.prec).filter((v) => v !== null);
  console.log(st.padEnd(10), String(K).padStart(4), f(mean(rs.map((r) => r.whole))), f(mean(rs.map((r) => r.digit))), f(mean(rs.map((r) => r.cov))), pr.length ? f(Math.min(...pr)) : '  -  ', f(mean(rs.map((r) => r.predMs)), 1).padStart(6), f(Math.max(...rs.map((r) => r.trainMs)), 0).padStart(6), f(mean(rs.map((r) => r.learnMs)), 1).padStart(6));
}
const sz = rows.map((r) => r.size).filter((v) => v !== null);
console.log('sizeKB', Math.round(Math.max(...sz)), ' total s', ((performance.now() - t00) / 1000).toFixed(1));
if (args.includes('--brief')) {
  const K = Kmax;
  const parts = styles.map((st) => { const r = rows.filter((x) => x.st === st && x.K === K); return st.slice(0, 5) + ' ' + mean(r.map((x) => x.whole)).toFixed(2) + '/' + mean(r.map((x) => x.cov)).toFixed(2); });
  const all = (k) => mean(rows.filter((x) => x.K === k).map((x) => x.whole)).toFixed(3);
  const pr = rows.filter((x) => x.K === K && x.prec !== null && x.cov > 0.05).map((x) => x.prec);
  console.log('BRIEF', (opt('set', '') || 'default').padEnd(40), 'ALL', ks.map(all).join(' '), 'cov', mean(rows.filter((x) => x.K === K).map((x) => x.cov)).toFixed(3), 'precMin', pr.length ? Math.min(...pr).toFixed(3) : '-', '|', parts.join(' | '));
}
