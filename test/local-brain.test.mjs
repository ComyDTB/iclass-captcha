// 執行：node --test test/local-brain.test.mjs
// 測「大腦」的規則：從哪裡學、什麼時候啟用／先填猜測／退回、登入結果怎麼算、存檔與匯出。
// 引擎用一個簡單的 kNN 包裝（規則與引擎無關）；合成圖只是替身，準確度數字不代表學校真實驗證碼。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { mulberry32, randomLabel, renderCaptcha } from './synth-captcha.mjs';

const require = createRequire(import.meta.url);
const v1 = require('../src/local-ocr.js');
const B = require('../src/local-brain.js');

// 測試用引擎：沿用 1.2 版的 kNN
function knnEngine(json) {
  const ocr = v1.createLocalOcr(json || '');
  return {
    learn: (gray, w, h, label) => ocr.learn(v1.extractFeatures(gray, w, h, label.length), label),
    predict: (gray, w, h, n) => {
      const p = ocr.predict(v1.extractFeatures(gray, w, h, n));
      return { digits: p.digits, confident: p.usable, conf: p.minMargin };
    },
    toJSON: () => ocr.toJSON(),
    describe: () => 'knn-v1-test',
  };
}
const opts = { engineFactory: knnEngine };
const brain = (json) => B.createLocalBrain(json, opts);

function img(rnd, label = randomLabel(rnd)) {
  return { gray: renderCaptcha(label, rnd), w: 100, h: 28, label };
}
function geminiRound(b, rnd) {
  const c = img(rnd);
  const s = b.extract(c.gray, c.w, c.h, 6);
  const pred = b.predict(s);
  return { c, s, pred, r: b.learnAnswer(s, c.label, { source: 'gemini', pred }) };
}
// 模擬 captcha-core 送出時記下的紀錄
function pendingRec(b, c, s, pred, value, fillKind) {
  return {
    t: Date.now(), sample: b.encodeSample(s), value, filled: fillKind === 'none' ? '' : pred.digits, fillKind,
    pred: { digits: pred.digits, engineConfident: pred.engineConfident }, typed: false, geminiLabel: null, observed: false,
  };
}

test('全新：沒學過什麼都不填；學 Gemini 的答案到夠準才啟用', () => {
  const b = brain();
  const rnd = mulberry32(1);
  const c = img(rnd);
  const p = b.predict(b.extract(c.gray, 100, 28, 6));
  assert.equal(p.confident, false);
  assert.equal(p.canGuess, false);
  let at = null;
  for (let i = 1; i <= 200 && at === null; i++) if (geminiRound(b, rnd).r.justActivated) at = i;
  console.log('Gemini 學習：第', at, '張啟用');
  assert.ok(at !== null && at >= B.BRAIN_CFG.MIN_TRAIN_IMAGES);
  assert.equal(b.ready(), true);
});

test('純本機（完全不用 Gemini）：只靠登入成功的答案也能學會並啟用', () => {
  const b = brain();
  const rnd = mulberry32(2);
  let at = null;
  let guessedAt = null;
  for (let i = 1; i <= 200 && at === null; i++) {
    const c = img(rnd);
    const s = b.extract(c.gray, 100, 28, 6);
    const pred = b.predict(s);
    if (guessedAt === null && pred.canGuess) guessedAt = i;
    const kind = pred.confident ? 'confident' : pred.canGuess ? 'guess' : 'none';
    // 使用者看圖自己打（或修正猜測）→ 送出 → 下一頁沒有登入表單 = 成功
    b.settleLogin(JSON.parse(JSON.stringify(pendingRec(b, c, s, pred, c.label, kind))), true);
    if (b.ready()) at = i;
  }
  console.log('純本機：第', guessedAt, '次登入起開始先填猜測，第', at, '次登入後啟用');
  assert.ok(guessedAt !== null && guessedAt > B.BRAIN_CFG.GUESS_MIN_OBS);
  assert.ok(at !== null && at >= B.BRAIN_CFG.MIN_TRAIN_IMAGES);
  assert.equal(b.stats().learnedFromLogin, b.stats().trained);
});

test('猜測：近期常猜錯就不填猜測（留白），不會一直填錯的', () => {
  const b = brain();
  const rnd = mulberry32(3);
  for (let i = 0; i < 40; i++) {
    const c = img(rnd);
    const s = b.extract(c.gray, 100, 28, 6);
    b.learnAnswer(s, randomLabel(rnd), { source: 'gemini', pred: b.predict(s) }); // 答案跟圖對不上
  }
  const c = img(rnd);
  const p = b.predict(b.extract(c.gray, 100, 28, 6));
  assert.equal(p.canGuess, false);
  assert.equal(p.confident, false);
  assert.equal(b.ready(), false);
});

function activeBrain(seed) {
  const b = brain();
  const rnd = mulberry32(seed);
  for (let i = 0; i < 300 && !b.ready(); i++) geminiRound(b, rnd);
  assert.equal(b.ready(), true);
  return { b, rnd };
}

test('啟用後：有把握填的答案被你改過才登入成功 = 1 次錯；錯第 3 次退回學習', () => {
  const { b, rnd } = activeBrain(4);
  const c = img(rnd);
  const s = b.extract(c.gray, 100, 28, 6);
  const pred = { digits: '111111', engineConfident: true, confident: true };
  const rec = pendingRec(b, c, s, pred, c.label, 'confident'); // 本機填 111111、你改成正確答案
  assert.equal(b.settleLogin(rec, true).active, 'ok');
  assert.equal(b.settleLogin(rec, true).active, 'ok');
  assert.equal(b.settleLogin(rec, true).active, 'deactivated');
  assert.equal(b.ready(), false);
  assert.equal(b.stats().shadowN, 0, '退回後要重新陪跑、重新達標');
});

test('啟用後：原封不動送出卻回到登入頁（可能是密碼錯）只算半次', () => {
  const { b, rnd } = activeBrain(5);
  const c = img(rnd);
  const s = b.extract(c.gray, 100, 28, 6);
  const pred = b.predict(s);
  const rec = pendingRec(b, c, s, pred, pred.digits, 'confident');
  // 每次算半次；超過 2 次才退回 → 前 4 次（= 2 次）還在，第 5 次（= 2.5 次）退回
  for (let i = 0; i < 4; i++) assert.equal(b.settleLogin(rec, false).active, 'ok', '第 ' + (i + 1) + ' 次失敗');
  assert.equal(b.settleLogin(rec, false).active, 'deactivated', '第 5 次退回');
});

test('登入成功且沒改：記一次「對」，同一張圖用一樣的答案學過就不重複學', () => {
  const { b, rnd } = activeBrain(6);
  const c = img(rnd);
  const s = b.extract(c.gray, 100, 28, 6);
  const pred = b.predict(s);
  const before = b.stats();
  const rec = pendingRec(b, c, s, pred, c.label, pred.confident ? 'confident' : 'guess');
  b.settleLogin(rec, true);
  assert.equal(b.stats().trained, before.trained + 1);
  // Gemini 已經用同一個答案學過這張 → 不重複學
  const rec2 = { ...rec, observed: true, geminiLabel: c.label };
  const t2 = b.stats().trained;
  assert.equal(b.settleLogin(rec2, true).learned, false);
  assert.equal(b.stats().trained, t2);
  // Gemini 答錯、登入成功的是另一個答案 → 學正確的
  const rec3 = { ...rec, observed: true, geminiLabel: '000000' };
  assert.equal(b.settleLogin(rec3, true).learned, true);
});

test('Gemini 答錯、登入證明了正確答案：陪跑分數改用正確答案重打', () => {
  // 假引擎：永遠說「有把握」，猜的數字由測試決定
  let guess = '123456';
  const fake = () => ({
    learn() {}, predict: () => ({ digits: guess, confident: true, conf: 9 }), hasBase: () => true, toJSON: () => '', describe: () => 'fake-sure',
  });
  const b = B.createLocalBrain('', { engineFactory: fake });
  const s = { bytes: new Uint8Array(600), w: 30, h: 20, n: 6 };
  const lastShadow = () => JSON.parse(b.toJSON()).shadow.slice(-1);
  // 只有幾張時診斷檔不放誤認表，所以直接看存檔裡的
  const confusion = () => JSON.parse(b.toJSON()).stats.confusion;
  const round = (local, gemini, truth) => {
    guess = local;
    const pred = b.predict(s);
    b.learnAnswer(s, gemini, { source: 'gemini', pred }); // 開頁時 Gemini 的答案先學
    const before = lastShadow();
    const rec = {
      t: Date.now(), sample: b.encodeSample(s), value: truth, filled: gemini, fillKind: 'guess',
      pred: { digits: pred.digits, engineConfident: pred.engineConfident }, typed: true, geminiLabel: gemini, observed: true,
    };
    const trained = b.stats().trained;
    assert.equal(b.settleLogin(rec, true).learned, true, '正確答案還是要學');
    assert.equal(b.stats().trained, trained + 1);
    return { before, after: lastShadow() };
  };
  // 1) 本機其實猜對，Gemini 答錯 → 原本記成「有把握卻錯」(2)，改成「有把握又對」(1)
  assert.deepEqual(round('123456', '123457', '123456'), { before: '2', after: '1' });
  assert.equal(confusion()[7][6], 0, '撤回「7 被認成 6」那筆（7 是 Gemini 的錯答案）');
  assert.equal(confusion()[6][6], 1, '改記成「6 認成 6」');
  assert.equal(confusion()[1][1], 1, '其他 5 碼不變（撤回一次、補記一次）');
  // 2) 本機和 Gemini 一起錯 → 原本記成「有把握又對」(1)，改成「有把握卻錯」(2)
  assert.deepEqual(round('123457', '123457', '123456').after, '2');
});

test('送出紀錄壞掉、過期格式、長度不符：不會丟例外，也不會學', () => {
  const b = brain();
  for (const bad of [null, {}, { value: '123456' }, { value: '123456', sample: 'garbage' }, { value: '12', sample: b.encodeSample(b.extract(new Float32Array(2800).fill(200), 100, 28, 6)) }]) {
    assert.doesNotThrow(() => b.settleLogin(bad, true));
  }
  assert.equal(b.stats().trained, 0);
});

test('圖讀不回來的登入：登入次數照記、標成 skipped，但不學；答案不是數字就整筆不算', () => {
  const b = brain();
  const out = b.settleLogin({ value: '123456', sample: 'garbage', fillKind: 'guess' }, true);
  assert.deepEqual([out.skipped, out.learned], [true, false]);
  const d = b.diagnostics();
  assert.deepEqual(d.logins, { ok: 1, fail: 0 });
  assert.equal(d.fills.guess, 1);
  assert.equal(b.stats().trained, 0);
  assert.equal(d.events.at(-1).skip, true);
  // 頁面上別的程式寫進 sessionStorage 的怪東西：不算登入、事件裡也不會出現奇怪的字串
  const weird = b.settleLogin({ value: '<img>', fillKind: 'x'.repeat(50) }, true);
  assert.equal(weird.skipped, true);
  assert.deepEqual(b.diagnostics().logins, { ok: 1, fail: 0 });
  b.settleLogin({ value: '111111', sample: 'garbage', fillKind: 'x'.repeat(50) }, false);
  assert.equal(b.diagnostics().events.at(-1).k, 'none', '填入種類只會是 confident／guess／none');
});

test('流程計數：只收英文字母名稱、錯誤只留名稱、壞掉的存檔從頭記', () => {
  let t = '';
  t = B.bumpFlow(t, 'submit');
  t = B.bumpFlow(t, 'submit');
  t = B.bumpFlow(t, 'trainError', 'TypeError');
  t = B.bumpFlow(t, 'saveError', 'SyntaxError: Unexpected token "123456" in JSON'); // 訊息可能夾帶資料 → 只留 Error
  t = B.bumpFlow(t, 'bad name!');
  t = B.bumpFlow(t, 'lastErr');
  const o = B.parseFlow(t);
  assert.deepEqual(o, { submit: 2, sinceOk: 2, trainError: 1, lastErr: 'saveError:Error', saveError: 1 });
  assert.equal(B.parseFlow(B.bumpFlow(t, 'settleOk')).sinceOk, undefined, '判斷到登入成功 → 「成功後又送出幾次」歸零');
  assert.doesNotMatch(t, /[0-9]{6}/, '沒有任何 6 位數字');
  assert.deepEqual(B.parseFlow('not json'), {});
  assert.deepEqual(B.parseFlow('[1,2]'), {});
  assert.equal(B.parseFlow(B.bumpFlow('{"submit":-5}', 'submit')).submit, 1, '負數或不是整數就當 0');
  // 存檔裡混了別的東西：讀出來只剩合法的次數
  const dirty = JSON.stringify({ submit: 3, note: '123456', nested: { a: 1 }, 'bad key': 2, __proto__x: 1, frac: 1.5, lastErr: 'x:<img src=a>', huge: 1e12 });
  assert.deepEqual(B.parseFlow(dirty), { submit: 3, huge: 1e6 });
  assert.deepEqual(B.parseFlow('{"__proto__":{"polluted":1},"submit":1}'), { submit: 1 });
  assert.equal({}.polluted, undefined);
  // 開過幾次 iClass 頁面：封頂 50，不記你用得多頻繁
  let p = '';
  for (let i = 0; i < 80; i++) p = B.bumpFlow(B.bumpFlow(p, 'otherPage'), 'submit');
  assert.deepEqual(B.parseFlow(p), { otherPage: 50, submit: 80, sinceOk: 80 });
});

test('診斷檔的事件紀錄：舊版或匯入檔裡夾帶的文字、網址、時間都濾掉，只留認得的欄位', () => {
  const b0 = brain();
  const saved = JSON.parse(b0.toJSON());
  saved.stats.log = [
    { e: 'login-fail', k: 'student=S1234567;pw=abc', edited: 'x' }, // 2.0.0 把頁面寫的 fillKind 原樣記進來
    'free text 123456',
    { label: '654321', url: 'https://iclass.ntunhs.edu.tw/x', t: 1765000000000 },
    { e: 'learn', src: 'https://evil', out: 7, extra: 'S1234567' },
    { e: 'train', n: 40, ms: 812.5, note: 'hi' },
    { e: 'regrade', from: 2, to: 1 },
    null, [1, 2],
  ];
  const b = brain(JSON.stringify(saved));
  const events = b.diagnostics().events;
  assert.deepEqual(JSON.parse(JSON.stringify(events)), [
    { e: 'login-fail', edited: null },
    { e: 'learn', out: null },
    { e: 'train', n: 40, ms: 812.5 },
    { e: 'regrade', from: 2, to: 1 },
  ]);
  const text = JSON.stringify(b.diagnostics()) + b.toJSON();
  for (const bad of ['S1234567', '654321', 'https://', 'free text', '1765000000000', 'evil']) assert.ok(!text.includes(bad), bad);
  // 學習的來源只會是 login／gemini
  const rnd = mulberry32(3);
  const x = img(rnd);
  b.learnAnswer(b.extract(x.gray, x.w, x.h, 6), x.label, { source: 'whatever<script>' });
  assert.equal(b.diagnostics().events.at(-1).src, 'gemini');
});

test('記過的登入結果：記下是哪次送出的（存檔讀回也在），同一筆不會記兩次；圖讀不回來／答案不是數字分得出來', () => {
  const b = brain();
  const rnd = mulberry32(11);
  const x = img(rnd);
  const rec = { t: 1700000000123, value: x.label, sample: b.encodeSample(b.extract(x.gray, x.w, x.h, 6)), fillKind: 'none' };
  assert.equal(b.settledBefore(rec.t), false);
  b.settleLogin(rec, true);
  assert.equal(b.settledBefore(rec.t), true);
  assert.equal(brain(b.toJSON()).settledBefore(rec.t), true, '存檔讀回後還記得');
  assert.equal(b.settledBefore(rec.t + 1), false);
  assert.equal(b.settleLogin({ t: 5, value: '12ab', fillKind: 'none' }, true).bad, 'value');
  assert.equal(b.settledBefore(5), false, '整筆不算的不記');
  assert.equal(b.settleLogin({ t: 6, value: '123456', sample: 'garbage' }, true).bad, 'sample');
  const st = b.diagnostics().state;
  for (const k of ['untrained', 'engineSize', 'trainDue', 'needsRetrain', 'rejected']) assert.ok(k in st, k);
});

test('辨識器收不下的圖：照樣算學了，但另外記一筆 rejected', () => {
  const b = B.createLocalBrain('', { engineFactory: () => ({ learn: () => false, predict: () => null, toJSON: () => '', describe: () => 'fake' }) });
  const s = { bytes: new Uint8Array(600), w: 30, h: 20, n: 6 };
  b.learnAnswer(s, '123456', { source: 'gemini' });
  assert.equal(b.stats().trained, 1);
  assert.equal(b.stats().rejected, 1);
  assert.equal(B.createLocalBrain(b.toJSON(), { engineFactory: () => ({ learn() {}, predict: () => null, toJSON: () => '', describe: () => 'fake' }) }).stats().rejected, 1);
});

test('診斷檔的誤認表：學到的數字不到 60 個時不放（只有幾張時看得出那幾張驗證碼有哪些數字）', () => {
  let guess = '123456';
  const b = B.createLocalBrain('', {
    engineFactory: () => ({ learn() {}, hasBase: () => true, predict: () => ({ digits: guess, confident: false, conf: 0 }), toJSON: () => '', describe: () => 'fake' }),
  });
  const s = { bytes: new Uint8Array(600), w: 30, h: 20, n: 6 };
  for (let i = 0; i < 9; i++) b.learnAnswer(s, '123456', { source: 'gemini', pred: b.predict(s) });
  assert.equal(b.diagnostics().confusion, null, '9 張 = 54 個數字');
  b.learnAnswer(s, '123456', { source: 'gemini', pred: b.predict(s) });
  assert.equal(b.diagnostics().confusion[1][1], 10, '10 張 = 60 個數字 → 放進去');
});

test('存檔：讀回後預測、啟用狀態、統計都一致；1.2 版的舊存檔當作全新', () => {
  const { b, rnd } = activeBrain(7);
  const json = b.toJSON();
  const b2 = brain(json);
  assert.equal(b2.ready(), true);
  assert.deepEqual(b2.stats(), b.stats());
  for (let i = 0; i < 10; i++) {
    const c = img(rnd);
    const s = b.extract(c.gray, 100, 28, 6);
    assert.equal(b2.predict(s).digits, b.predict(s).digits);
  }
  const old = v1.createLocalOcr();
  assert.equal(brain(old.toJSON()).stats().trained, 0);
  for (const bad of ['', 'x', '{"v":2,"engine":5}', null]) assert.doesNotThrow(() => brain(bad));
});

test('樣本庫：新樣本交給存檔；滿了先丟 Gemini 的、留登入確認的；可用樣本庫重新訓練', () => {
  const b = brain();
  const rnd = mulberry32(8);
  for (let i = 0; i < 6; i++) geminiRound(b, rnd);
  const c = img(rnd);
  const s = b.extract(c.gray, 100, 28, 6);
  b.settleLogin(pendingRec(b, c, s, b.predict(s), c.label, 'none'), true);
  const fresh = b.takeNewSamples();
  assert.equal(fresh.length, 7);
  assert.equal(b.takeNewSamples().length, 0, '拿過就清空');
  const store = B.mergeSampleStore('', fresh, 3);
  const items = B.parseSampleStore(store);
  assert.equal(items.length, 3);
  assert.ok(items.some((it) => it.s === 'login'), '登入確認的樣本要留著');

  const big = brain();
  const rnd2 = mulberry32(9);
  for (let i = 0; i < 80; i++) geminiRound(big, rnd2);
  const full = B.mergeSampleStore('', big.takeNewSamples());
  const rebuilt = brain();
  assert.equal(rebuilt.retrainFrom(full), 80);
  let same = 0;
  for (let i = 0; i < 20; i++) {
    const t = img(rnd2);
    const ts = big.extract(t.gray, 100, 28, 6);
    if (rebuilt.predict(ts).digits === big.predict(ts).digits) same++;
  }
  assert.ok(same >= 18, '重新訓練後預測應幾乎一樣：' + same + '/20');
});

test('匯出／匯入：格式檢查；壞檔回傳 null', () => {
  const { b } = activeBrain(10);
  const store = B.mergeSampleStore('', b.takeNewSamples());
  const text = B.buildLearnedExport(b.toJSON(), store, { from: 'test' });
  const back = B.parseLearnedExport(text);
  assert.ok(back && back.count > 0);
  assert.equal(brain(back.state).ready(), true);
  for (const bad of ['', '{}', '{"kind":"other"}', 'not json']) assert.equal(B.parseLearnedExport(bad), null);
});

test('診斷檔：沒有任何圖片或樣本資料，只有次數與毫秒', () => {
  const { b, rnd } = activeBrain(11);
  const c = img(rnd);
  const s = b.extract(c.gray, 100, 28, 6);
  b.settleLogin(pendingRec(b, c, s, b.predict(s), c.label, 'confident'), true);
  const d = b.diagnostics({ version: 'test' });
  const text = JSON.stringify(d);
  assert.equal(d.kind, 'iclass-captcha-diagnostics');
  assert.ok(!/"g":|"sample"|"bytes"|"engine":"\{/.test(text), '不能含圖片／樣本／引擎內容');
  assert.ok(!text.includes(c.label), '不能含驗證碼答案');
  assert.ok(text.length < 30000, '診斷檔要小：' + text.length);
  assert.ok(d.localMs.n > 0);
});

test('換新版引擎：舊的啟用紀錄不算數、標記要重新訓練；分小段重新訓練後恢復，途中學到的也不會漏', () => {
  const { b, rnd } = activeBrain(12);
  const store = B.mergeSampleStore('', b.takeNewSamples());
  const json = b.toJSON();
  const otherEngine = (j) => ({ ...knnEngine(j), describe: () => 'other-engine-v9' });
  const b2 = B.createLocalBrain(json, { engineFactory: otherEngine });
  assert.equal(b2.needsRetrain(), true);
  assert.equal(b2.ready(), false, '新引擎要自己重新證明夠準');
  const job = b2.retrainStepper(store);
  let steps = 0;
  while (!job.step(3)) {
    steps++;
    if (steps === 1) { // 重新訓練途中剛好學到一張新的
      const c = img(rnd);
      b2.learnAnswer(b2.extract(c.gray, 100, 28, 6), c.label, { source: 'gemini' });
    }
  }
  console.log('分', steps + 1, '段重新訓練', job.count, '張');
  assert.ok(steps >= 1, '應該分好幾段');
  assert.equal(b2.needsRetrain(), false);
  let same = 0;
  for (let i = 0; i < 20; i++) {
    const t = img(rnd);
    const ts = b.extract(t.gray, 100, 28, 6);
    if (b2.predict(ts).digits === b.predict(ts).digits) same++;
  }
  assert.ok(same >= 17, '重新訓練後預測應幾乎一樣：' + same + '/20');
  // 同一個引擎讀回自己的存檔：不需要重新訓練
  assert.equal(brain(json).needsRetrain(), false);
});

// 1.2 版存檔升級到 2.0（CNN 引擎）的測試在 test/ocr-cnn.test.mjs
