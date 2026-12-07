// Classification-only experiments with ground-truth glyph centers (isolates the classifier from segmentation).
//   node clsexp.mjs --styles all --variants v0,v1 [--k 20,80] [--test 60] [--jobs 15]
// Child mode: node clsexp.mjs --child style seed variants k test
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { renderX, mulberry32, corruptLabel, BENCH, HOLDOUT, ALL_STYLES } from './synthx.mjs';
import * as V from './clsvariants.mjs';
const require = createRequire(import.meta.url);
const args = process.argv.slice(2);
const opt = (n, d) => { const i = args.indexOf('--' + n); return i >= 0 ? args[i + 1] : d; };
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const TMP = 'C:/Users/user/AppData/Local/Temp/claude/s/775890165802/scratchpad/cls';

if (args[0] === '--child') {
  const [, style, seedS, variants, kS, testS, out] = args;
  const seed = Number(seedS), ks = kS.split(',').map(Number), T = Number(testS), Kmax = Math.max(...ks);
  const st = ALL_STYLES[style];
  const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
  const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
  const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
  const test = Array.from({ length: T }, () => renderX(style, rTest));
  const train = [];
  for (let k = 0; k < Kmax; k++) { const img = renderX(style, rTrain); let l = img.label; if (st.labelNoise && rNoise() < st.labelNoise) l = corruptLabel(l, rNoise); img.tlabel = l; train.push(img); }
  const res = [];
  for (const vn of variants.split(',')) {
    const mk = V[vn];
    if (!mk) throw new Error('no variant ' + vn);
    for (const K of ks) {
      const t0 = performance.now();
      const C = mk(train.slice(0, K));
      const t1 = performance.now();
      let dig = 0, whole = 0;
      for (const img of test) {
        const d = C.classify(img);
        let ok = 1;
        for (let i = 0; i < 6; i++) { if (d[i] === +img.label[i]) dig++; else ok = 0; }
        whole += ok;
      }
      res.push({ style, seed, v: vn, K, digit: dig / T / 6, whole: whole / T, trainMs: t1 - t0, predMs: (performance.now() - t1) / T });
    }
  }
  writeFileSync(out, JSON.stringify(res));
  process.exit(0);
}

const sa = opt('styles', 'all');
const styles = sa === 'bench' ? Object.keys(BENCH) : sa === 'holdout' ? Object.keys(HOLDOUT) : sa === 'all' ? Object.keys(ALL_STYLES) : sa.split(',');
const seeds = opt('seeds', '1').split(','), variants = opt('variants', 'v0'), ks = opt('k', '20,80'), T = opt('test', '60'), jobs = Number(opt('jobs', 15));
const tasks = [];
for (const s of styles) for (const sd of seeds) tasks.push([s, sd]);
const rows = [];
let running = 0, idx = 0;
await new Promise((done) => {
  const next = () => {
    if (idx >= tasks.length && running === 0) return done();
    while (running < jobs && idx < tasks.length) {
      const [s, sd] = tasks[idx++];
      const out = `${TMP}/${s}-${sd}-${process.pid}.json`;
      running++;
      const ch = spawn(process.execPath, ['clsexp.mjs', '--child', s, sd, variants, ks, T, out], { stdio: ['ignore', 'inherit', 'inherit'] });
      ch.on('exit', () => { running--; try { rows.push(...JSON.parse(readFileSync(out, 'utf8'))); } catch (e) { console.error('fail', s, sd); } next(); });
    }
  };
  next();
});
const vs = variants.split(','), K = ks.split(',').map(Number);
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
let hdr = 'style      ';
for (const v of vs) for (const k of K) hdr += (v + '@' + k).padStart(12);
console.log(hdr + '   (digit acc)');
for (const s of [...styles, 'ALL']) {
  let line = s.padEnd(11);
  for (const v of vs) for (const k of K) {
    const rs = rows.filter((r) => (s === 'ALL' || r.style === s) && r.v === v && r.K === k);
    line += mean(rs.map((r) => r.digit)).toFixed(3).padStart(12);
  }
  console.log(line);
}
let line = 'ALLwhole   ';
for (const v of vs) for (const k of K) line += mean(rows.filter((r) => r.v === v && r.K === k).map((r) => r.whole)).toFixed(3).padStart(12);
console.log(line);
line = 'predMs     ';
for (const v of vs) for (const k of K) line += mean(rows.filter((r) => r.v === v && r.K === k).map((r) => r.predMs)).toFixed(2).padStart(12);
console.log(line);
