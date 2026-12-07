// 本機辨識方法的共同評測台（只用合成驗證碼）
//
// 用法：
//   node research/bench/run.mjs <recognizer.js> [--quick] [--styles a,b] [--seeds 1,2] [--ks 20,60,160] [--test 120] [--json out.json]
//
// <recognizer.js> 是一般 script（不是 ES module），最後用 module.exports = { createRecognizer } 匯出：
//   createRecognizer({ n }) -> {
//     learn(gray, w, h, label)          // 學一張（label 是數字字串；可能有少數答案標錯，見 labelnoise 風格）
//     train?()                          // 選用：一批 learn 之後呼叫一次（例如重新訓練神經網路），會計時
//     predict(gray, w, h, n) -> { digits, confident, conf? }   // confident=true 代表「有把握到可以直接填」
//     exportJSON?() -> string           // 選用：存檔內容，用來量大小
//   }
// gray 是 Float32Array(w*h)，0~255 灰階（與瀏覽器裡 canvas 轉出來的一樣）。
//
// 評測流程（每個風格 × 每個 seed）：從頭建立一個 recognizer，依序學到 K 張（K 由小到大），
// 每到一個 K 就呼叫 train()，再用同一組沒學過的測試圖評分。
//
// 指標：
//   whole   整串 6 碼全對的比例（不論有無把握；本機會一律先填最佳猜測，所以這個很重要）
//   digit   單一數字正確率
//   cov     有把握（confident）的比例
//   prec    有把握時整串全對的比例（要很高，否則「有把握」就沒意義）
//   predMs  每張預測平均毫秒（Node 單執行緒；手機約慢 3～5 倍）
//   trainMs 該 K 的 train() 毫秒；learnMs 每張 learn() 平均毫秒
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { writeFileSync } from 'node:fs';
import { mulberry32, renderCaptcha, corruptLabel, STYLES } from './synth.mjs';

const args = process.argv.slice(2);
const recPath = args.find((a) => !a.startsWith('--') && !/^[0-9,a-z]+$/.test(a) ? true : a.endsWith('.js'));
const opt = (name, def) => {
  const i = args.indexOf('--' + name);
  return i >= 0 ? args[i + 1] : def;
};
const quick = args.includes('--quick');
const styles = (opt('styles', '') || Object.keys(STYLES).join(',')).split(',').filter(Boolean);
const seeds = (opt('seeds', quick ? '1' : '1,2')).split(',').map(Number);
const ks = (opt('ks', quick ? '20,80' : '20,60,160')).split(',').map(Number);
const testN = Number(opt('test', quick ? 60 : 120));
const jsonOut = opt('json', null);
const seedOffset = Number(opt('seed-offset', 0));

if (!recPath) {
  console.error('用法：node research/bench/run.mjs <recognizer.js> [--quick] ...');
  process.exit(2);
}
const require = createRequire(import.meta.url);
const mod = require(resolve(recPath));
if (typeof mod.createRecognizer !== 'function') throw new Error(recPath + ' 沒有匯出 createRecognizer');

const hashStr = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
const now = () => performance.now();

const rows = [];
for (const style of styles) {
  for (const seed0 of seeds) {
    const seed = seed0 + seedOffset;
    const rTrain = mulberry32((hashStr(style) ^ (seed * 7919)) >>> 0);
    const rNoise = mulberry32((hashStr(style) ^ (seed * 104729) ^ 0x5bd1e995) >>> 0);
    const rTest = mulberry32((hashStr(style) ^ (seed * 15485863) ^ 0x9e3779b9) >>> 0);
    const test = Array.from({ length: testN }, () => renderCaptcha(style, rTest));
    const R = mod.createRecognizer({ n: 6 });
    let learned = 0;
    let learnMsTotal = 0;
    for (const K of ks) {
      while (learned < K) {
        const img = renderCaptcha(style, rTrain);
        let label = img.label;
        if (STYLES[style].labelNoise && rNoise() < STYLES[style].labelNoise) label = corruptLabel(label, rNoise);
        const t = now();
        R.learn(img.gray, img.w, img.h, label);
        learnMsTotal += now() - t;
        learned++;
      }
      let t = now();
      if (R.train) R.train();
      const trainMs = now() - t;
      let whole = 0, digit = 0, conf = 0, confOk = 0, predMs = 0;
      for (const img of test) {
        t = now();
        const p = R.predict(img.gray, img.w, img.h, 6);
        predMs += now() - t;
        const d = String(p.digits || '');
        if (d === img.label) whole++;
        for (let i = 0; i < 6; i++) if (d[i] === img.label[i]) digit++;
        if (p.confident) { conf++; if (d === img.label) confOk++; }
      }
      rows.push({
        style, seed, K,
        whole: whole / testN, digit: digit / (testN * 6), cov: conf / testN, prec: conf ? confOk / conf : null,
        predMs: predMs / testN, trainMs, learnMs: learnMsTotal / learned,
        sizeKB: K === ks[ks.length - 1] && R.exportJSON ? R.exportJSON().length / 1024 : null,
      });
    }
  }
}

// 彙總：每個風格 × K 取 seed 平均；再算所有風格平均
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const agg = [];
for (const style of [...styles, 'ALL']) {
  for (const K of ks) {
    const rs = rows.filter((r) => (style === 'ALL' || r.style === style) && r.K === K);
    const precs = rs.map((r) => r.prec).filter((v) => v !== null);
    agg.push({
      style, K,
      whole: mean(rs.map((r) => r.whole)), digit: mean(rs.map((r) => r.digit)),
      cov: mean(rs.map((r) => r.cov)), prec: precs.length ? Math.min(...precs) : null, precMean: mean(precs),
      predMs: mean(rs.map((r) => r.predMs)), trainMs: Math.max(...rs.map((r) => r.trainMs)), learnMs: mean(rs.map((r) => r.learnMs)),
    });
  }
}
const f = (v, d = 3) => (v === null || v === undefined ? '  -  ' : v.toFixed(d));
console.log('style       K   whole  digit  cov    prec(min) predMs  trainMs learnMs');
for (const a of agg) {
  console.log(
    a.style.padEnd(10), String(a.K).padStart(4), ' ', f(a.whole), f(a.digit), f(a.cov), ' ', f(a.prec), '  ', f(a.predMs, 1).padStart(6), f(a.trainMs, 0).padStart(8), f(a.learnMs, 1).padStart(7),
  );
}
const size = rows.map((r) => r.sizeKB).filter((v) => v !== null);
if (size.length) console.log('存檔大小（最大 K）約', Math.round(Math.max(...size)), 'KB');
const head = agg.filter((a) => a.style === 'ALL');
const headline = {
  wholeAtMidK: head.length > 1 ? head[head.length - 2].whole : head[0].whole,
  wholeAtMaxK: head[head.length - 1].whole,
  covAtMaxK: head[head.length - 1].cov,
  precMinAtMaxK: head[head.length - 1].prec,
  predMs: head[head.length - 1].predMs,
};
console.log('HEADLINE', JSON.stringify(headline));
if (jsonOut) writeFileSync(jsonOut, JSON.stringify({ recPath, styles, seeds, ks, testN, seedOffset, rows, agg, headline }, null, 1));
