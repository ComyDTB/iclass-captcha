// 執行：node --test test/ocr-cnn.test.mjs
// 測辨識引擎（src/ocr-cnn.js + src/ocr-engine.js：整個網路在裝置上訓練）與它和大腦的配合。
// 載入方式跟打包後一樣：包在 'use strict' 的函式裡、沒有 module —— 只在打包後才會壞的寫法這裡就會抓到。
// 合成驗證碼只是替身，準確度數字不代表學校真實驗證碼。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { mulberry32, randomLabel, renderCaptcha } from './synth-captcha.mjs';

const require = createRequire(import.meta.url);
const B = require('../src/local-brain.js');

const read = (p) => readFileSync(new URL('../' + p, import.meta.url), 'utf8');
const ctx = vm.createContext({ console, performance, atob, btoa });
vm.runInContext(
  "(function () {\n'use strict';\n" + read('src/ocr-cnn.js') + '\n' + read('src/ocr-engine.js') +
    '\nglobalThis.__E = { createOcrEngine, createRecognizer, grayFromRGBA, migrateLegacyState, CNN_CFG, OCR_ENGINE_ID };\n})();',
  ctx,
);
const E = ctx.__E;

function img(rnd, label = randomLabel(rnd)) {
  return { gray: renderCaptcha(label, rnd), w: 100, h: 28, label };
}
const set = (seed, n) => { const r = mulberry32(seed); return Array.from({ length: n }, () => img(r)); };

// 樣本庫的一筆（跟 local-brain.js 存的一樣）
const rec = (c) => ({ w: c.w, h: c.h, g: btoa(String.fromCharCode(...Uint8Array.from(c.gray, (v) => Math.max(0, Math.min(255, Math.round(v)))))), l: c.label, s: 'login' });
// 照擴充功能的流程學：每張先 learn（記「沒練過時」讀得對不對），12 張起每學一張就訓練一下
function stream(e, list, items = []) {
  for (const c of list) {
    e.learn(c.gray, c.w, c.h, c.label);
    items.push(rec(c));
    if (items.length >= 12) e.trainSteps(items, 1).step(Infinity);
  }
  return items;
}

test('沒學過：有內建模型可以猜，但一律「沒把握」', () => {
  const e = E.createOcrEngine('');
  assert.equal(e.hasBase(), true);
  assert.equal(e.describe(), 'cnn-ft1');
  assert.equal(e.size(), 0);
  let right = 0;
  for (const c of set(1, 20)) {
    const p = e.predict(c.gray, c.w, c.h, 6);
    assert.match(p.digits, /^[0-9]{6}$/);
    assert.equal(p.confident, false);
    if (p.digits === c.label) right++;
  }
  console.log('  （參考）沒學過、整串猜對', right, '/ 20');
});

test('分小段訓練 = 一次做完（結果一模一樣）；整個網路都會動，不只最後一層', () => {
  const items = set(2, 20).map(rec);
  const a = E.createOcrEngine('');
  const b = E.createOcrEngine('');
  const before = JSON.parse(a.toJSON());
  assert.equal(before.w, null, '還沒訓練：用內建的權重，不用存');
  const job = a.trainSteps(items, 3);
  let steps = 0;
  while (!job.step(0)) steps++;
  assert.ok(steps >= 10, '應該分很多段，實際 ' + steps);
  b.trainSteps(items, 3).step(Infinity);
  assert.equal(a.toJSON(), b.toJSON());
  const w = JSON.parse(a.toJSON()).w;
  assert.deepEqual(Object.keys(w), ['c1', 'c2', 'c3', 'c4', 'c5'], '五層都訓練');
});

test('存檔讀回：預測與把握完全一樣；壞掉的存檔標記「讀不回來」', () => {
  const e = E.createOcrEngine('');
  stream(e, set(4, 30));
  const json = e.toJSON();
  const back = E.createOcrEngine(json);
  assert.equal(back.restored, true);
  assert.equal(back.size(), 30);
  for (const c of set(5, 20)) {
    const p = e.predict(c.gray, c.w, c.h, 6);
    const q = back.predict(c.gray, c.w, c.h, 6);
    assert.equal(q.digits, p.digits);
    assert.equal(q.conf, p.conf);
    assert.equal(q.confident, p.confident);
  }
  assert.equal(back.toJSON(), json);
  assert.ok(json.length < 250000, '存檔大小 ' + json.length);
  // 壞掉的存檔：當作全新（用內建模型），不丟例外，大腦看到 restored=false 會用樣本庫重建
  for (const bad of ['{', '{"v":1}', 'null', JSON.stringify({ ...JSON.parse(json), w: { c1: 'xx' } })]) {
    const z = E.createOcrEngine(bad);
    assert.equal(z.size(), 0);
    assert.equal(z.restored, false, bad.slice(0, 20));
  }
});

test('把握是用「還沒練過時」的讀法算的：記錄夠多、高分時幾乎都對，才會說有把握', () => {
  const e = E.createOcrEngine('');
  const first = set(6, 11);
  for (const c of first) e.learn(c.gray, c.w, c.h, c.label); // 只記錄、不訓練
  assert.ok(set(7, 20).every((c) => !e.predict(c.gray, c.w, c.h, 6).confident), '記錄不到 12 筆：一律沒把握');
  for (const c of set(16, 60)) e.learn(c.gray, c.w, c.h, c.label);
  let sure = 0, sureRight = 0;
  for (const c of set(7, 80)) {
    const p = e.predict(c.gray, c.w, c.h, 6);
    if (p.confident) { sure++; if (p.digits === c.label) sureRight++; }
  }
  console.log('  （參考）記錄 71 筆：有把握', sure, '/ 80 次、其中對', sureRight);
  assert.ok(sure > 0, '記錄夠多、內建模型又讀得準：應該有一些有把握的');
  assert.ok(sureRight / sure >= 0.95, '有把握時的正確率 ' + sureRight + '/' + sure);
});

test('邊學邊訓練：讀得對的比例維持或變好；有把握時幾乎都對', () => {
  const e = E.createOcrEngine('');
  stream(e, set(6, 60));
  let sure = 0, sureRight = 0, right = 0;
  for (const c of set(7, 60)) {
    const p = e.predict(c.gray, c.w, c.h, 6);
    if (p.digits === c.label) right++;
    if (p.confident) { sure++; if (p.digits === c.label) sureRight++; }
  }
  console.log('  （參考）學 60 張：整串對', right, '/ 60，有把握', sure, '次、其中對', sureRight);
  assert.ok(right >= 45, '整串對 ' + right + '/60');
  if (sure) assert.ok(sureRight / sure >= 0.95, '有把握時的正確率 ' + sureRight + '/' + sure);
});

test('重建：分段重播樣本庫，每段存檔讀回再接著做，也能做完；做完的「已學」張數正確', () => {
  const items = set(10, 30).map(rec);
  let json = '';
  let from = 0, chunks = 0;
  while (from < items.length) {
    const e = E.createOcrEngine(json); // 每段都像換了一頁：從存檔讀回
    const job = e.replaySteps(items, from, 8);
    while (!job.step(5)) { /* 分小段 */ }
    from = job.next;
    json = e.toJSON();
    chunks++;
  }
  assert.equal(chunks, 4);
  const done = E.createOcrEngine(json);
  assert.equal(done.size(), 30);
  assert.ok(JSON.parse(json).w, '重建後有自己的權重');
  assert.equal(JSON.parse(json).recs.split(' ').length, 30, '每張重播前都記了一筆「沒練過時」的讀法');
});

test('速度：一張辨識的時間（Node，單執行緒）', () => {
  const e = E.createOcrEngine('');
  stream(e, set(8, 16));
  const ms = [];
  for (const c of set(9, 30)) {
    const t0 = performance.now();
    e.predict(c.gray, c.w, c.h, 6);
    ms.push(performance.now() - t0);
  }
  ms.sort((x, y) => x - y);
  console.log('  （參考）辨識中位數', ms[15].toFixed(1), 'ms，最慢', ms[29].toFixed(1), 'ms');
  assert.ok(ms[15] < 250, '中位數 ' + ms[15]);
});

test('灰階轉換與 canvas 一致（0.299R + 0.587G + 0.114B）', () => {
  const g = E.grayFromRGBA(new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 10, 20, 30, 255]), 4, 1);
  const want = [0.299 * 255, 0.587 * 255, 0.114 * 255, 0.299 * 10 + 0.587 * 20 + 0.114 * 30];
  for (let i = 0; i < 4; i++) assert.ok(Math.abs(g[i] - want[i]) < 1e-3, i + ': ' + g[i] + ' vs ' + want[i]);
});

/* ---- 和大腦一起：純本機，只靠登入成功學 ---- */

test('大腦＋CNN（純本機）：至少 5 次登入成功才開始填猜測；學到 12 張才開始整理；啟用前絕不「有把握直接填」', () => {
  const b = B.createLocalBrain('', { engineFactory: E.createOcrEngine });
  const rnd = mulberry32(21);
  let firstGuess = -1, activatedAt = -1, trains = 0;
  for (let i = 1; i <= 120 && activatedAt < 0; i++) {
    const c = img(rnd);
    const s = b.extract(c.gray, c.w, c.h, 6);
    const pred = b.predict(s);
    if (i <= 5) assert.equal(pred.canGuess, false, '第 ' + i + ' 次不該填猜測');
    if (!b.ready()) assert.equal(pred.confident, false, '還沒啟用就不該有把握直接填');
    const kind = pred.confident ? 'confident' : pred.canGuess ? 'guess' : 'none';
    if (kind === 'guess' && firstGuess < 0) firstGuess = i;
    const rec = {
      t: Date.now(), sample: b.encodeSample(s), value: c.label, filled: kind === 'none' ? '' : pred.digits, fillKind: kind,
      pred: { digits: pred.digits, engineConfident: pred.engineConfident }, typed: false, geminiLabel: null, observed: false,
    };
    b.settleLogin(rec, true);
    if (b.stats().trained < 12) assert.equal(b.trainDue(), false);
    if (b.trainDue()) {
      const job = b.trainStepper();
      while (!job.step()) { /* 分段 */ }
      trains++;
      assert.equal(b.trainDue(), false);
    }
    if (b.ready() && activatedAt < 0) activatedAt = i;
  }
  console.log('  （參考）第', firstGuess, '次開始填猜測，第', activatedAt, '次啟用，整理了', trains, '次');
  assert.ok(firstGuess >= 6, '第 ' + firstGuess + ' 次開始猜');
  assert.ok(activatedAt > 0, '120 次登入內應該要啟用（合成的乾淨驗證碼）');
  const st = JSON.parse(b.toJSON());
  assert.equal(st.engineId, 'cnn-ft1');
  assert.ok(Number.isInteger(st.untrained) && st.untrained < 10, '還沒整理的張數有存檔，而且不會累積超過 10');
});

test('更新版本（換引擎）：用樣本庫裡學過的全部重建，分段做、每段存檔，換頁接著做，不會從頭來', () => {
  // 舊版存檔：學了 20 張（樣本庫裡都有）
  let b = B.createLocalBrain('', { engineFactory: E.createOcrEngine });
  const rnd = mulberry32(31);
  for (let i = 0; i < 20; i++) {
    const c = img(rnd);
    b.learnAnswer(b.extract(c.gray, c.w, c.h, 6), c.label, { source: 'login' });
  }
  const store = B.mergeSampleStore('', b.takeNewSamples());
  const old = JSON.parse(b.toJSON());
  old.engineId = 'cnn-l1'; // 上一版的引擎
  let json = JSON.stringify(old);
  b = B.createLocalBrain(json, { engineFactory: E.createOcrEngine });
  assert.equal(b.needsRetrain(), true);
  assert.equal(b.stats().trained, 20, '已學的張數不會歸零');
  assert.match(b.describe(), /已學 20 張，模型重建中/);
  const seen = [];
  for (let page = 0; page < 10 && b.needsRetrain(); page++) {
    assert.equal(b.trainDue(), false, '重建完之前不另外整理');
    const job = b.retrainStepper(store);
    while (!job.step(5)) { /* 分小段 */ }
    json = b.toJSON(); // 每段存檔
    seen.push(b.stats().replayAt);
    b = B.createLocalBrain(json, { engineFactory: E.createOcrEngine }); // 換頁
  }
  assert.deepEqual(seen, [8, 16, 0], '8 → 16 → 做完（每一頁接著上一頁）');
  assert.equal(b.needsRetrain(), false);
  assert.equal(b.stats().trained, 20);
  assert.equal(JSON.parse(json).retrain, undefined);
  assert.equal(JSON.parse(json).engineId, 'cnn-ft1');
});

test('合併樣本庫：同一張圖只留一筆（登入確認的優先），其他加在一起', () => {
  const a = { w: 2, h: 1, g: 'AAA=', l: '12', s: 'gemini' };
  const a2 = { ...a, l: '13', s: 'login' };
  const b2 = { w: 2, h: 1, g: 'AQE=', l: '45', s: 'login' };
  const base = B.mergeSampleStore('', [a]);
  const r = B.unionSampleStores(base, B.mergeSampleStore('', [a2, b2]));
  assert.equal(r.added, 1);
  assert.equal(r.total, 2);
  const items = B.parseSampleStore(r.text);
  assert.equal(items.find((it) => it.g === 'AAA=').l, '13', '同一張圖：留登入確認的答案');
  assert.equal(B.unionSampleStores(r.text, r.text).added, 0);
  assert.equal(B.BRAIN_CFG.SAMPLE_CAP >= 3000, true, '樣本庫留得夠多（學過的都一起練）');
});

test('即時訓練：12 張以前不整理；之後每學一張就整理；「還沒整理」有存檔', () => {
  // 假引擎：只數 learn/step 次數，看大腦什麼時候叫它整理
  let size = 0, steps = 0;
  const fake = () => ({
    learn() { size++; },
    trainSteps() { let k = 0; return { step: () => { steps++; return ++k >= 3; } }; },
    predict: () => ({ digits: '123456', confident: false, conf: 0 }),
    size: () => size,
    toJSON: () => '',
    describe: () => 'fake',
  });
  let b = B.createLocalBrain('', { engineFactory: fake });
  const s = { bytes: new Uint8Array(600), w: 30, h: 20, n: 6 };
  const dueAt = [];
  for (let i = 1; i <= 60; i++) {
    b.learnAnswer(s, '123456', { source: 'login' });
    if (i === 30) {
      // 學了但還沒整理就換頁：重新開頁要接得上
      b = B.createLocalBrain(b.toJSON(), { engineFactory: fake });
      assert.equal(b.stats().untrained, 1);
    }
    if (b.trainDue()) {
      dueAt.push(i);
      const job = b.trainStepper();
      while (!job.step()) { /* 3 段 */ }
      assert.equal(b.trainDue(), false);
    }
  }
  assert.deepEqual(dueAt, Array.from({ length: 49 }, (_, k) => k + 12));
  assert.equal(steps, dueAt.length * 3);
});

test('狀態那一行：很短，不提「還沒整理」（已經即時訓練）', () => {
  let size = 0;
  const fake = () => ({
    learn() { size++; },
    trainSteps() { return { step: () => true }; },
    predict: () => ({ digits: '123456', confident: false, conf: 0 }),
    size: () => size,
    toJSON: () => '',
    describe: () => 'fake',
  });
  const b = B.createLocalBrain('', { engineFactory: fake });
  assert.match(b.describe(), /還沒學/);
  const s = { bytes: new Uint8Array(600), w: 30, h: 20, n: 6 };
  for (let i = 1; i <= 41; i++) b.learnAnswer(s, '123456', { source: 'gemini' });
  assert.match(b.describe(), /學習中，已學 41 張/);
  assert.doesNotMatch(b.describe(), /沒整理|立即重新訓練/);
  assert.ok(b.describe().length <= 30, b.describe());
  assert.match(B.describeLocalBrain(b.toJSON(), { engineFactory: fake }), /已學 41 張/, '設定頁讀存檔也看得到');
});

test('1.2 版存檔：換成 CNN 後舊的啟用紀錄不算數、標記重新訓練（1.2 版沒有樣本可用，就從頭學）', () => {
  const v1 = require('../src/local-ocr.js');
  const old = v1.createLocalOcr();
  const rnd = mulberry32(13);
  for (let i = 0; i < 200 && !old.ready(); i++) {
    const c = img(rnd);
    old.observe(v1.extractFeatures(c.gray, 100, 28, 6), c.label);
  }
  assert.equal(old.ready(), true);
  const migrated = E.migrateLegacyState(old.toJSON());
  const b = B.createLocalBrain(migrated, { engineFactory: E.createOcrEngine });
  assert.equal(b.needsRetrain(), true);
  assert.equal(b.ready(), false);
  assert.equal(b.stats().trained, 0, '新引擎什麼都還沒學，「已學」照實從 0 算');
  // 還沒重新訓練就存檔、換頁：標記要留著（下一頁接著做）
  assert.equal(B.createLocalBrain(b.toJSON(), { engineFactory: E.createOcrEngine }).needsRetrain(), true);
  const job = b.retrainStepper('');
  while (!job.step(10)) { /* 沒有樣本，很快就好 */ }
  assert.equal(b.needsRetrain(), false);
  assert.equal(JSON.parse(b.toJSON()).engineId, 'cnn-ft1');
  assert.equal(JSON.parse(b.toJSON()).retrain, undefined, '做完了：標記清掉');
  for (const bad of ['', 'x', '{"v":2}', null]) assert.equal(E.migrateLegacyState(bad), '');
});
