// knn-plus eval harness: same protocol/seeding as research/bench/run.mjs, but also supports the HOLDOUT
// styles from synthx.mjs and prints segmentation diagnostics when the recognizer exposes them.
//   node research/knn-plus/eval.mjs <recognizer.js> [--styles a,b|bench|holdout|all] [--seeds 1] [--ks 20,80] [--test 60]
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { writeFileSync } from 'node:fs';
import { renderX, mulberry32, corruptLabel, BENCH, HOLDOUT, ALL_STYLES } from './synthx.mjs';

const args = process.argv.slice(2);
const recPath = args.find((a) => a.endsWith('.js'));
const opt = (name, def) => {
  const i = args.indexOf('--' + name);
  return i >= 0 ? args[i + 1] : def;
};
let styleArg = opt('styles', 'bench');
const styles = styleArg === 'bench' ? Object.keys(BENCH) : styleArg === 'holdout' ? Object.keys(HOLDOUT) : styleArg === 'all' ? Object.keys(ALL_STYLES) : styleArg.split(',');
const seeds = opt('seeds', '1').split(',').map(Number);
const ks = opt('ks', '20,80').split(',').map(Number);
const testN = Number(opt('test', 60));
const seedOffset = Number(opt('seed-offset', 0));
const jsonOut = opt('json', null);
const verbose = args.includes('--verbose');

const require = createRequire(import.meta.url);
const mod = require(resolve(recPath));
const sets = opt('set', '');
if (sets) for (const kv of sets.split(',')) { const [k, v] = kv.split('='); if (!(k in mod.KP_CFG)) throw new Error('unknown cfg ' + k); mod.KP_CFG[k] = Number(v); }
const quiet = args.includes('--quiet');
const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const now = () => performance.now();

const rows = [];
const t0 = now();
for (const style of styles) {
  const st = ALL_STYLES[style];
  for (const seed0 of seeds) {
    const seed = seed0 + seedOffset;
    const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
    const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
    const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
    const test = Array.from({ length: testN }, () => renderX(style, rTest));
    const R = mod.createRecognizer({ n: 6 });
    let learned = 0, learnMsTotal = 0;
    const trainGT = [];
    for (const K of ks) {
      while (learned < K) {
        const img = renderX(style, rTrain);
        let label = img.label;
        if (st.labelNoise && rNoise() < st.labelNoise) label = corruptLabel(label, rNoise);
        const t = now();
        R.learn(img.gray, img.w, img.h, label);
        learnMsTotal += now() - t;
        trainGT.push(img.glyphs.map((g) => g.cx));
        learned++;
      }
      let t = now();
      if (R.train) R.train();
      const trainMs = now() - t;
      let trSeg = null;
      if (R.debugCenters) {
        const dc = R.debugCenters();
        let bad = 0, tot = 0;
        dc.forEach((cs, k) => {
          const gt = trainGT[k];
          const pitch = (gt[5] - gt[0]) / 5;
          for (let i = 0; i < 6; i++) { bad += Math.abs(cs[i] - gt[i]) > 0.3 * pitch ? 1 : 0; tot++; }
        });
        trSeg = bad / tot;
      }
      let whole = 0, digit = 0, conf = 0, confOk = 0, predMs = 0, segErr = 0, segN = 0;
      const confs = [];
      for (const img of test) {
        t = now();
        const p = R.predict(img.gray, img.w, img.h, 6);
        predMs += now() - t;
        const d = String(p.digits || '');
        const ok = d === img.label;
        if (ok) whole++;
        for (let i = 0; i < 6; i++) if (d[i] === img.label[i]) digit++;
        if (p.confident) { conf++; if (ok) confOk++; }
        confs.push([p.conf ?? 0, ok]);
        if (p.centers && img.glyphs) {
          // centers are in original-image x pixels; error relative to pitch
          const pitch = (img.glyphs[5].cx - img.glyphs[0].cx) / 5;
          for (let i = 0; i < 6; i++) { segErr += Math.abs(p.centers[i] - img.glyphs[i].cx) > 0.3 * pitch ? 1 : 0; segN++; }
        }
      }
      // oracle coverage at precision>=0.97 (best achievable threshold on this test set)
      confs.sort((a, b) => b[0] - a[0]);
      let okc = 0, best = 0;
      for (let i = 0; i < confs.length; i++) { if (confs[i][1]) okc++; if (okc / (i + 1) >= 0.97) best = i + 1; }
      rows.push({
        style, seed, K, whole: whole / testN, digit: digit / (testN * 6), cov: conf / testN, prec: conf ? confOk / conf : null,
        oracleCov: best / testN, trSeg, segBad: segN ? segErr / segN : null,
        predMs: predMs / testN, trainMs, learnMs: learnMsTotal / learned,
        sizeKB: K === ks[ks.length - 1] && R.exportJSON ? R.exportJSON().length / 1024 : null,
        dbg: R.debug ? R.debug() : null,
      });
    }
  }
}
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const f = (v, d = 3) => (v === null || v === undefined ? '  -  ' : v.toFixed(d));
if (!quiet) console.log('style       K   whole  digit  cov    prec   oraCov segBad trSeg  predMs trainMs learnMs');
const agg = [];
for (const style of [...styles, 'ALL']) {
  for (const K of ks) {
    const rs = rows.filter((r) => (style === 'ALL' || r.style === style) && r.K === K);
    const precs = rs.map((r) => r.prec).filter((v) => v !== null);
    const a = {
      style, K, whole: mean(rs.map((r) => r.whole)), digit: mean(rs.map((r) => r.digit)), cov: mean(rs.map((r) => r.cov)),
      prec: precs.length ? Math.min(...precs) : null, oracleCov: mean(rs.map((r) => r.oracleCov)),
      segBad: mean(rs.map((r) => r.segBad).filter((v) => v !== null)),
      trSeg: mean(rs.map((r) => r.trSeg).filter((v) => v !== null)),
      predMs: mean(rs.map((r) => r.predMs)), trainMs: Math.max(...rs.map((r) => r.trainMs)), learnMs: mean(rs.map((r) => r.learnMs)),
    };
    agg.push(a);
    if (!quiet) console.log(style.padEnd(10), String(K).padStart(4), ' ', f(a.whole), f(a.digit), f(a.cov), f(a.prec), ' ', f(a.oracleCov), f(a.segBad), f(a.trSeg), f(a.predMs, 1).padStart(6), f(a.trainMs, 0).padStart(7), f(a.learnMs, 1).padStart(7));
  }
}
if (verbose) for (const r of rows) if (r.dbg) console.log(r.style, r.K, JSON.stringify(r.dbg));
const size = rows.map((r) => r.sizeKB).filter((v) => v !== null);
if (size.length) console.log('sizeKB max', Math.round(Math.max(...size)));
console.log('total s', ((now() - t0) / 1000).toFixed(1));
if (jsonOut) writeFileSync(jsonOut, JSON.stringify({ rows, agg }, null, 1));
