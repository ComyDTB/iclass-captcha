// 執行：node --test test/local-ocr.test.mjs
// 用「合成驗證碼」測本機辨識的機制（學習、陪跑門檻、複核退回、存檔）。
// 注意：合成圖只是替身，這裡的準確度數字不代表學校真實驗證碼的準確度。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { createLocalOcr, describeLocalOcr, extractFeatures, LOCAL_CFG } = require('../src/local-ocr.js');

import { mulberry32, randomLabel, renderCaptcha } from './synth-captcha.mjs';

const feats = (gray, n = 6) => extractFeatures(gray, 100, 28, n);

function trainModel(ocr, rnd, count) {
  for (let i = 0; i < count; i++) {
    const label = randomLabel(rnd);
    ocr.observe(feats(renderCaptcha(label, rnd)), label);
  }
}
function evaluate(ocr, rnd, count) {
  let usable = 0, usableOk = 0, anyOk = 0;
  for (let i = 0; i < count; i++) {
    const label = randomLabel(rnd);
    const p = ocr.predict(feats(renderCaptcha(label, rnd)));
    if (p.digits === label) anyOk++;
    if (p.usable) { usable++; if (p.digits === label) usableOk++; }
  }
  return { coverage: usable / count, precision: usable ? usableOk / usable : 0, rawAccuracy: anyOk / count };
}

test('特徵：每個字格一組，大小固定', () => {
  const f = feats(renderCaptcha('123456', mulberry32(1)));
  assert.equal(f.length, 6);
  f.forEach((x) => assert.equal(x.length, LOCAL_CFG.FW * LOCAL_CFG.FH));
  assert.equal(feats(renderCaptcha('1234', mulberry32(1)), 4).length, 4);
});

test('學習曲線（合成圖，僅供機制參考）：樣本越多越準，且「有把握」時的準確度夠高', () => {
  const rows = [];
  for (const k of [10, 20, 40, 80, 160]) {
    const ocr = createLocalOcr();
    trainModel(ocr, mulberry32(100 + k), k);
    const e = evaluate(ocr, mulberry32(999), 200);
    rows.push({ 學過幾張: k, 有把握比例: e.coverage.toFixed(2), 有把握時的整串正確率: e.precision.toFixed(3), 不論有無把握的整串正確率: e.rawAccuracy.toFixed(3) });
  }
  console.table(rows);
  const last = rows[rows.length - 1];
  assert.ok(Number(last.有把握時的整串正確率) >= 0.9, '樣本夠多時，有把握的預測應該夠準');
  assert.ok(Number(last.有把握比例) >= 0.5, '而且不能把大部分都判成沒把握');
  assert.ok(Number(rows[0].不論有無把握的整串正確率) <= Number(last.不論有無把握的整串正確率), '樣本越多不該變差');
});

test('陪跑門檻：學得夠準才會啟用；樣本太少不會啟用', () => {
  const ocr = createLocalOcr();
  const rnd = mulberry32(7);
  let becameReadyAt = null;
  for (let i = 1; i <= 200; i++) {
    const label = randomLabel(rnd);
    ocr.observe(feats(renderCaptcha(label, rnd)), label);
    if (ocr.ready() && becameReadyAt === null) becameReadyAt = i;
  }
  console.log('合成圖：第', becameReadyAt, '張時啟用');
  assert.ok(becameReadyAt !== null, '合成圖夠乾淨，最終應該能啟用');
  assert.ok(becameReadyAt >= LOCAL_CFG.MIN_TRAIN_IMAGES, '不會在樣本數不足時啟用');
});

test('字擠在一起、左右留白、每張位置不同（不是滿版）也能學會：先找出字實際佔的範圍再切字格', () => {
  const ocr = createLocalOcr();
  const rnd = mulberry32(13);
  let readyAt = null;
  for (let i = 1; i <= 150; i++) {
    const label = randomLabel(rnd);
    ocr.observe(feats(renderCaptcha(label, rnd, 100, 28, 'tight')), label);
    if (readyAt === null && ocr.ready()) readyAt = i;
  }
  const r2 = mulberry32(14);
  let usable = 0, usableOk = 0;
  for (let i = 0; i < 150; i++) {
    const label = randomLabel(r2);
    const p = ocr.predict(feats(renderCaptcha(label, r2, 100, 28, 'tight')));
    if (p.usable) { usable++; if (p.digits === label) usableOk++; }
  }
  console.log('擠在一起的合成圖：第', readyAt, '張啟用；有把握比例', (usable / 150).toFixed(2), '、有把握時正確率', (usableOk / Math.max(1, usable)).toFixed(3));
  assert.ok(readyAt !== null, '應該能啟用');
  assert.ok(usableOk / usable >= 0.9, '有把握時要夠準');
});

test('陪跑門檻：答案跟圖片對不上（模擬 Gemini 一直答錯）永遠不會啟用', () => {
  const ocr = createLocalOcr();
  const rnd = mulberry32(8);
  for (let i = 0; i < 200; i++) {
    const img = renderCaptcha(randomLabel(rnd), rnd);
    ocr.observe(feats(img), randomLabel(rnd)); // 標的是別的數字
  }
  assert.equal(ocr.ready(), false);
});

test('啟用後：複核錯太多自動退回學習階段；偶爾錯一次不會', () => {
  const ocr = createLocalOcr();
  const rnd = mulberry32(9);
  for (let i = 0; i < 200 && !ocr.ready(); i++) {
    const label = randomLabel(rnd);
    ocr.observe(feats(renderCaptcha(label, rnd)), label);
  }
  assert.equal(ocr.ready(), true);
  for (let i = 0; i < 10; i++) ocr.recordVerified(true);
  assert.equal(ocr.recordVerified(false), 'ok'); // 錯 1 次還在容許範圍
  assert.equal(ocr.ready(), true);
  assert.equal(ocr.recordVerified(false), 'deactivated'); // 第 2 次就退回
  assert.equal(ocr.ready(), false);
  assert.equal(ocr.stats().shadowN, 0, '退回後要重新陪跑、重新達標才會再啟用');
});

test('秒填次數會記下來、存檔後還在，說明文字會顯示', () => {
  const ocr = createLocalOcr();
  const rnd = mulberry32(9);
  for (let i = 0; i < 200 && !ocr.ready(); i++) {
    const label = randomLabel(rnd);
    ocr.observe(feats(renderCaptcha(label, rnd)), label);
  }
  assert.equal(ocr.ready(), true);
  for (let i = 0; i < 3; i++) ocr.noteActiveFill();
  const back = createLocalOcr(ocr.toJSON());
  assert.equal(back.stats().activeFills, 3);
  assert.match(back.describe(), /已秒填 3 次/);
});

test('一個標錯的樣本不會把同一個字帶偏（每個數字看最像的 2 個樣本）', () => {
  // Gemini 實際會犯的錯通常是「6 個字裡看錯 1 個」：把最後一格的 7 看成 1
  const ocr = createLocalOcr();
  trainModel(ocr, mulberry32(81), 120);
  const countSevens = (seed) => {
    const r = mulberry32(seed);
    let ok = 0;
    for (let i = 0; i < 20; i++) ok += ocr.predict(feats(renderCaptcha('777777', r))).digits === '777777' ? 1 : 0;
    return ok;
  };
  const before = countSevens(83);
  ocr.learn(feats(renderCaptcha('384757', mulberry32(82))), '384751');
  const after = countSevens(83);
  assert.ok(after >= before - 1, '標錯 1 格之前認對 ' + before + ' 張，之後 ' + after + ' 張');
});

test('存檔：序列化再讀回，預測與啟用狀態完全一致；大小在合理範圍', () => {
  const a = createLocalOcr();
  trainModel(a, mulberry32(11), 60);
  const json = a.toJSON();
  assert.ok(json.length < 200 * 1024, '存檔大小 ' + json.length + ' 字元');
  const b = createLocalOcr(json);
  assert.equal(b.ready(), a.ready());
  assert.deepEqual(b.stats(), a.stats());
  const rnd = mulberry32(12);
  for (let i = 0; i < 20; i++) {
    const f = feats(renderCaptcha(randomLabel(rnd), rnd));
    assert.equal(b.predict(f).digits, a.predict(f).digits);
  }
});

test('存檔壞掉或格式不對 → 當作全新，不會丟例外', () => {
  for (const bad of ['', 'not json', '{}', '{"v":2}', '{"v":1,"protos":[]}', '{"v":1,"protos":[1,2,3,4,5,6,7,8,9,10]}', null, undefined]) {
    const ocr = createLocalOcr(bad);
    assert.equal(ocr.stats().trained, 0);
    assert.equal(ocr.ready(), false);
  }
  assert.match(describeLocalOcr('garbage'), /尚未學習/);
});

test('底色深淺相反（深字淺底 vs 淺字深底）特徵一致', () => {
  const g = renderCaptcha('482913', mulberry32(21));
  const inv = g.map((v) => 255 - v);
  const f1 = feats(g), f2 = feats(inv);
  for (let i = 0; i < 6; i++) {
    let maxDiff = 0;
    for (let k = 0; k < f1[i].length; k++) maxDiff = Math.max(maxDiff, Math.abs(f1[i][k] - f2[i][k]));
    assert.ok(maxDiff <= 3, '字格 ' + i + ' 差異 ' + maxDiff);
  }
});

test('空白圖片、全黑圖片：不會當機，也不會被當成「有把握」', () => {
  const ocr = createLocalOcr();
  trainModel(ocr, mulberry32(31), 40);
  for (const fill of [255, 0, 128]) {
    const p = ocr.predict(feats(new Float32Array(100 * 28).fill(fill)));
    assert.equal(p.usable, false, '純色圖 ' + fill);
  }
});

test('每個數字的樣本數有上限，學很多張也不會無限變大', () => {
  const ocr = createLocalOcr();
  trainModel(ocr, mulberry32(41), 400);
  assert.ok(ocr.stats().samples <= LOCAL_CFG.CAP_PER_DIGIT * 10);
  assert.ok(createLocalOcr(ocr.toJSON()).stats().samples === ocr.stats().samples);
});

test('learn 會擋掉格式不對的答案', () => {
  const ocr = createLocalOcr();
  const f = feats(renderCaptcha('123456', mulberry32(51)));
  assert.equal(ocr.learn(f, '12345'), false); // 長度不對
  assert.equal(ocr.learn(f, '12345a'), false);
  assert.equal(ocr.learn(f, '123456'), true);
});

test('效能：樣本裝滿時，一張圖的預測時間（毫秒）', () => {
  const ocr = createLocalOcr();
  trainModel(ocr, mulberry32(61), 300);
  const rnd = mulberry32(62);
  const imgs = Array.from({ length: 20 }, () => feats(renderCaptcha(randomLabel(rnd), rnd)));
  const t0 = process.hrtime.bigint();
  imgs.forEach((f) => ocr.predict(f));
  const ms = Number(process.hrtime.bigint() - t0) / 1e6 / imgs.length;
  console.log('每張預測約', ms.toFixed(1), 'ms（Node；瀏覽器通常在同一個數量級）');
  assert.ok(ms < 100, '預測太慢：' + ms);
});

test('說明文字：學習中與已啟用各有對應描述', () => {
  const ocr = createLocalOcr();
  assert.match(ocr.describe(), /尚未學習/);
  trainModel(ocr, mulberry32(71), 5);
  assert.match(ocr.describe(), /學習中：已學 5 張/);
  trainModel(ocr, mulberry32(72), 200);
  if (ocr.ready()) assert.match(ocr.describe(), /已啟用/);
});
