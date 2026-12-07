// Quick experiment harness (same protocol as research/bench/run.mjs, but configurable and with CFG overrides).
// node research/mlp/exp.mjs --styles clean,noisy --ks 20,80 --seeds 1 --test 60 --cfg '{"STEPS_MAX":3000}' [--gen holdout]
import { createRequire } from 'node:module';
import { STYLES, mulberry32, renderCaptcha, corruptLabel } from '../bench/synth.mjs';

const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : def; };
const require = createRequire(import.meta.url);
const recPath = opt('rec', './recognizer.js');
const mod = require(recPath);
const cfg = JSON.parse(opt('cfg', '{}'));
Object.assign(mod.MLPR_CFG, cfg);
const aug = JSON.parse(opt('aug', '{}'));
if (mod.MLPR_AUG) Object.assign(mod.MLPR_AUG, aug);
const pre = opt('pre', null);
if (pre) {
  const { readFileSync } = await import('node:fs');
  mod.setPretrained(pre === 'none' ? null : JSON.parse(readFileSync(pre, 'utf8')));
}
const useGen = opt('gen', null);
const g = await import('./gen.mjs');
const styleTable = { ...STYLES, ...g.HOLDOUT };
const render = (s, r) => (g.HOLDOUT[s] ? g.renderStyle(g.HOLDOUT[s], r) : renderCaptcha(s, r));
const styles = opt('styles', Object.keys(useGen ? g.HOLDOUT : STYLES).join(',')).split(',');
const ks = opt('ks', '20,80').split(',').map(Number);
const seeds = opt('seeds', '1').split(',').map(Number);
const testN = Number(opt('test', 60));
const seedOffset = Number(opt('seed-offset', 0));
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const res = {};
for (const style of styles) {
  for (const seed0 of seeds) {
    const seed = seed0 + seedOffset;
    const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
    const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
    const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
    const test = Array.from({ length: testN }, () => render(style, rTest));
    const R = mod.createRecognizer({ n: 6 });
    let learned = 0;
    for (const K of ks) {
      while (learned < K) {
        const img = render(style, rTrain);
        let label = img.label;
        const ln = styleTable[style].labelNoise;
        if (ln && rNoise() < ln) label = corruptLabel(label, rNoise);
        R.learn(img.gray, img.w, img.h, label);
        learned++;
      }
      let t = performance.now();
      if (R.train && K > 0) R.train();
      const trainMs = performance.now() - t;
      let whole = 0, digit = 0, conf = 0, confOk = 0, predMs = 0;
      for (const img of test) {
        t = performance.now();
        const p = R.predict(img.gray, img.w, img.h, 6);
        predMs += performance.now() - t;
        const d = String(p.digits || '');
        if (d === img.label) whole++;
        for (let i = 0; i < 6; i++) if (d[i] === img.label[i]) digit++;
        if (p.confident) { conf++; if (d === img.label) confOk++; }
      }
      const key = style + ' ' + K;
      (res[key] ||= []).push({ whole: whole / testN, digit: digit / testN / 6, cov: conf / testN, prec: conf ? confOk / conf : null, predMs: predMs / testN, trainMs });
    }
  }
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const all = {};
for (const [k, rs] of Object.entries(res)) {
  const ps = rs.map((r) => r.prec).filter((v) => v !== null);
  const K = k.split(' ')[1];
  (all[K] ||= []).push(mean(rs.map((r) => r.whole)));
  console.log(k.padEnd(14), 'whole', mean(rs.map((r) => r.whole)).toFixed(3), 'digit', mean(rs.map((r) => r.digit)).toFixed(3), 'cov', mean(rs.map((r) => r.cov)).toFixed(3), 'prec', ps.length ? Math.min(...ps).toFixed(3) : ' -  ', 'pred', mean(rs.map((r) => r.predMs)).toFixed(1), 'train', Math.max(...rs.map((r) => r.trainMs)).toFixed(0));
}
for (const [K, v] of Object.entries(all)) console.log('ALL', K, 'whole', mean(v).toFixed(3));
