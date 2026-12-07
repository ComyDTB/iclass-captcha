// Parallel runner: one child process per (style, seed); prints the merged table.
//   node prun.mjs <recognizer.js> [--styles bench|holdout|all|a,b] [--seeds 1] [--ks 20,80] [--test 60] [--set K=V,...] [--jobs 7] [--tag name]
import { spawn } from 'node:child_process';
import { readFileSync, mkdirSync } from 'node:fs';
import { BENCH, HOLDOUT, ALL_STYLES } from './synthx.mjs';
const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : def; };
const rec = args.find((a) => a.endsWith('.js'));
const sa = opt('styles', 'bench');
const styles = sa === 'bench' ? Object.keys(BENCH) : sa === 'holdout' ? Object.keys(HOLDOUT) : sa === 'all' ? Object.keys(ALL_STYLES) : sa.split(',');
const seeds = opt('seeds', '1').split(',');
const ks = opt('ks', '20,80'), test = opt('test', '60'), set = opt('set', ''), jobs = Number(opt('jobs', 7)), off = opt('seed-offset', '0');
const tmp = 'C:/Users/user/AppData/Local/Temp/claude/s/775890165802/scratchpad/prun';
mkdirSync(tmp, { recursive: true });
const tasks = [];
for (const s of styles) for (const sd of seeds) tasks.push([s, sd]);
const rows = [];
let running = 0, idx = 0;
const t0 = Date.now();
await new Promise((done) => {
  const next = () => {
    if (idx >= tasks.length && running === 0) return done();
    while (running < jobs && idx < tasks.length) {
      const [s, sd] = tasks[idx++];
      const out = `${tmp}/${s}-${sd}-${process.pid}.json`;
      const a = ['eval.mjs', rec, '--styles', s, '--seeds', sd, '--ks', ks, '--test', test, '--json', out, '--quiet', '--seed-offset', off];
      if (set) a.push('--set', set);
      running++;
      const ch = spawn(process.execPath, a, { cwd: process.cwd(), stdio: ['ignore', 'ignore', 'inherit'] });
      ch.on('exit', () => { running--; try { rows.push(...JSON.parse(readFileSync(out, 'utf8')).rows); } catch (e) { console.error('fail', s, sd); } next(); });
    }
  };
  next();
});
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const f = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? '  -  ' : v.toFixed(d));
console.log('style       K   whole  digit  cov    prec   oraCov segBad trSeg  predMs trainMs learnMs  ' + (set || ''));
for (const style of [...styles, 'ALL']) for (const K of ks.split(',').map(Number)) {
  const rs = rows.filter((r) => (style === 'ALL' || r.style === style) && r.K === K);
  const precs = rs.map((r) => r.prec).filter((v) => v !== null);
  const g = (k) => mean(rs.map((r) => r[k]).filter((v) => v !== null && v !== undefined));
  console.log(style.padEnd(10), String(K).padStart(4), ' ', f(g('whole')), f(g('digit')), f(g('cov')), f(precs.length ? Math.min(...precs) : null), ' ', f(g('oracleCov')), f(g('segBad')), f(g('trSeg')), f(g('predMs'), 1).padStart(6), f(Math.max(...rs.map((r) => r.trainMs)), 0).padStart(7), f(g('learnMs'), 1).padStart(7));
}
const size = rows.map((r) => r.sizeKB).filter((v) => v !== null);
if (size.length) console.log('sizeKB max', Math.round(Math.max(...size)));
console.log('wall s', ((Date.now() - t0) / 1000).toFixed(1));
