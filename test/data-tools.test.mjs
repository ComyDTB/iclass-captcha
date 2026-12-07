// 執行：node --test test/data-tools.test.mjs
// 設定頁（與手機「⚙」面板）的學習資料工具：匯入、匯出、診斷檔（重新訓練、清除留著給程式用，畫面上沒有按鈕）。
// 載入方式跟 options.html 一樣：ocr-cnn.js、ocr-engine.js、local-brain.js、data-tools.js 依序當成一般 script（這裡包在 'use strict' 裡）。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { mulberry32, randomLabel, renderCaptcha } from './synth-captcha.mjs';

const read = (p) => readFileSync(new URL('../' + p, import.meta.url), 'utf8');
const ctx = vm.createContext({ console, performance, atob, btoa, setTimeout, clearTimeout });
vm.runInContext(
  "(function () {\n'use strict';\n" + ['src/ocr-cnn.js', 'src/ocr-engine.js', 'src/local-brain.js', 'src/data-tools.js'].map(read).join('\n') +
    '\nglobalThis.__T = { createLocalBrain, mergeSampleStore, parseSampleStore, retrainNow, importLearned, clearLearned, exportLearned, describeLearned, exportDiagnostics, flowWarnings, bumpFlow, DATA_KEYS };\n})();',
  ctx,
);
const T = ctx.__T;

// 假的 storage.local：get(預設值) / set(物件)，和 chrome.storage.local 一樣是非同步
function memStore(init = {}) {
  const data = { ...init };
  return { data, get: async (d) => ({ ...d, ...Object.fromEntries(Object.keys(d).filter((k) => k in data).map((k) => [k, data[k]])) }), set: async (o) => { Object.assign(data, o); } };
}

// 用合成驗證碼做出一份「登入成功學了 n 張」的存檔
function learnedStore(n, seed) {
  const b = T.createLocalBrain('');
  const rnd = mulberry32(seed);
  for (let i = 0; i < n; i++) {
    const label = randomLabel(rnd);
    b.learnAnswer(b.extract(renderCaptcha(label, rnd), 100, 28, 6), label, { source: 'login' });
  }
  return memStore({ localBrain: b.toJSON(), localBrainRev: 'r0', localSamples: T.mergeSampleStore('', b.takeNewSamples()) });
}

test('重建模型（程式裡用）：只做記號，下次開 iClass 時分段重建；會換新的版本號', async () => {
  const store = learnedStore(20, 2);
  const r = await T.retrainNow(store);
  assert.equal(r.ok, true, r.message);
  assert.notEqual(store.data.localBrainRev, 'r0');
  const st = JSON.parse(store.data.localBrain);
  assert.equal(st.trained, 20);
  assert.equal(st.retrain, true);
  assert.match(await T.describeLearned(store), /已學 20 張，模型重建中/);
  assert.equal((await T.retrainNow(memStore())).ok, false, '樣本庫是空的就不做');
});

test('匯入＝合併：兩邊學的加在一起，同一張圖只算一次；重複匯入不會變多；統計留學得多的那邊', async () => {
  const here = learnedStore(30, 3); // 這台學了 30 張
  const there = learnedStore(20, 4); // 另一台學了 20 張（不同的圖）
  const fileThere = (await T.exportLearned(there, { version: 'test' })).text;
  here.data.localFlow = flowOf('submit');
  const r = await T.importLearned(here, fileThere);
  assert.equal(r.ok, true, r.message);
  assert.match(r.message, /已匯入 20 張，共 50 張/);
  assert.equal(T.parseSampleStore(here.data.localSamples).length, 50, '兩邊的樣本都在');
  const st = JSON.parse(here.data.localBrain);
  assert.equal(st.trained, 50, '「已學」是加在一起的張數');
  assert.equal(st.retrain, true, '開 iClass 時用全部 50 張重建');
  assert.notEqual(here.data.localBrainRev, 'r0', '換版本號：開著的登入頁不會拿舊資料蓋過');
  assert.notEqual(here.data.localFlow, '', '合併不會把每一步的次數歸零');
  // 同一個檔再匯入一次：沒有新的
  const again = await T.importLearned(here, fileThere);
  assert.equal(again.ok, true);
  assert.match(again.message, /沒有新的/);
  assert.equal(T.parseSampleStore(here.data.localSamples).length, 50);
  // 自己匯出再匯回自己：也沒有新的
  const self = (await T.exportLearned(here, { version: 'test' })).text;
  assert.match((await T.importLearned(here, self)).message, /沒有新的/);
  // 全新安裝匯入：全部收下
  const fresh = memStore();
  assert.match((await T.importLearned(fresh, self)).message, /已匯入 50 張，共 50 張/);
  assert.match(await T.describeLearned(fresh), /已學 50 張/);
});

test('匯入同時只能做一件；清除會換版本號、次數歸零', async () => {
  const store = learnedStore(30, 5);
  const exported = (await T.exportLearned(learnedStore(10, 6), { version: 'test' })).text;
  const first = T.importLearned(store, exported);
  const second = await T.importLearned(store, exported);
  assert.equal(second.ok, false);
  assert.match(second.message, /還在進行/);
  assert.equal((await first).ok, true);
  const rev = store.data.localBrainRev;
  store.data.localFlow = flowOf('submit', 'submit', 'submit');
  await T.clearLearned(store);
  assert.notEqual(store.data.localBrainRev, rev);
  assert.equal(store.data.localFlow, '', '清除也把每一步的次數歸零');
  assert.doesNotMatch(await T.describeLearned(store), /⚠/, '清除後舊的提醒不會再出現');
});

const flowOf = (...names) => names.reduce((t, n) => T.bumpFlow(t, n), '');

test('診斷檔：多了每一步的次數（flow），仍然沒有任何圖片或驗證碼答案', async () => {
  const store = learnedStore(15, 4);
  store.data.localFlow = flowOf('loginPage', 'submit', 'pending', 'settleOk', 'otherPage', 'trainStart', 'trainDone');
  const d = JSON.parse((await T.exportDiagnostics(store, { version: 't' })).text);
  assert.deepEqual(d.flow, { loginPage: 1, submit: 1, pending: 1, settleOk: 1, otherPage: 1, trainStart: 1, trainDone: 1 });
  assert.equal(d.sampleStore.count, 15);
  const text = JSON.stringify(d);
  const samples = JSON.parse(store.data.localSamples).items;
  for (const it of samples) {
    assert.ok(!text.includes(it.g.slice(0, 40)), '沒有圖片');
    assert.ok(!text.includes('"' + it.l + '"'), '沒有驗證碼答案');
  }
});

test('狀態提醒：成功後又送出 3 次都沒判斷到成功、只看過登入頁、記錄／整理／存檔出錯時才提醒', async () => {
  const w = (...names) => T.flowWarnings(JSON.parse(flowOf(...names))).join('\n');
  assert.equal(T.flowWarnings({}).length, 0);
  assert.equal(w('submit', 'submit'), '', '送出 2 次（可能還在下一頁、或打錯一次）不提醒');
  assert.match(w('submit', 'submit', 'submit'), /最近送出 3 次都沒認出登入成功/);
  assert.equal(w('submit', 'settleOk', 'submit', 'settleOk', 'submit', 'settleOk'), '', '每次都判斷到成功');
  // 以前打錯過一次、或成功過幾次，之後才壞掉的也要提醒（只看累計次數會漏掉）
  assert.match(w('submit', 'settleFail', 'submit', 'submit', 'submit'), /最近送出 4 次/);
  assert.match(w('submit', 'settleOk', 'submit', 'submit', 'submit'), /最近送出 3 次/);
  // 同一頁換圖的登入失敗（settleFailAjax）不會被當成「沒判斷到結果」以外的錯
  assert.equal(w('submit', 'settleFailAjax', 'submit', 'settleOk'), '');
  assert.match(w(...Array(5).fill('loginPage')), /從沒看過登入後的頁面/);
  assert.equal(w(...Array(5).fill('loginPage'), 'otherPage'), '');
  assert.match(w('settleBadSample', 'settleBadSample'), /讀不回來/);
  assert.match(w('pendingWriteFail', 'brainError'), /記錄登入結果出錯 2 次/);
  assert.match(T.flowWarnings({ trainError: 1, retrainError: 1 }).join(), /訓練出錯 2 次/);
  assert.match(T.flowWarnings({ saveError: 4 }).join(), /存檔失敗 4 次/);
  assert.equal(w('trainStart', 'trainStart'), '', '即時訓練：換頁打斷一兩次很正常，不提');
  assert.match(w('trainStart', 'trainStart', 'trainStart'), /訓練開始 3 次都沒做完/);
  assert.equal(w('trainStart', 'trainStart', 'trainStart', 'trainDone'), '');
  for (const line of T.flowWarnings({ sinceOk: 9, loginPage: 9, settleBadSample: 9, trainError: 9, saveError: 9, trainStart: 9 })) {
    assert.ok(line.length <= 30, '提醒要短：' + line);
  }
  assert.equal(T.flowWarnings({ sinceOk: 'x', trainError: -1 }).length, 0, '壞掉的數字當 0');

  const store = learnedStore(15, 5);
  store.data.localFlow = flowOf('submit', 'submit', 'submit');
  assert.match(await T.describeLearned(store), /\n⚠ 最近送出 3 次/);
  store.data.localFlow = flowOf('submit', 'submit', 'submit', 'settleOk');
  assert.doesNotMatch(await T.describeLearned(store), /⚠/);
});
