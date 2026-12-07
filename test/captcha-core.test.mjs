// 執行：node --test test/captcha-core.test.mjs
// 一頁一頁跑真的 captcha-core start()（假的網頁元件、假的儲存空間，不連網）：
// 送出登入 → 下一頁判斷成敗 → 存檔 → 刪掉「送出中」紀錄，以及每一步的次數（flow）。
// 同一個分頁的 sessionStorage 用同一個 Map；擴充功能的 storage.local 用同一個物件。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { mulberry32, randomLabel, renderCaptcha } from './synth-captcha.mjs';

const read = (p) => readFileSync(new URL('../' + p, import.meta.url), 'utf8');
const SRC = ['src/ocr-cnn.js', 'src/ocr-engine.js', 'src/local-brain.js', 'src/data-tools.js', 'src/captcha-core.js'].map(read).join('\n');
const KEY = '__iclassCaptchaPending';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function fakeEl(tag) {
  const listeners = {};
  return {
    tagName: String(tag).toUpperCase(), style: {}, dataset: {}, children: [], attrs: {}, textContent: '',
    setAttribute(k, v) { this.attrs[k] = v; },
    getAttribute(k) { return this.attrs[k] ?? null; },
    attachShadow() { this.shadow = fakeEl('shadow'); return this.shadow; },
    append(...c) { this.children.push(...c); },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren() { this.children = []; },
    addEventListener(t, fn) { (listeners[t] ||= []).push(fn); },
    dispatchEvent(ev) { (listeners[ev.type] || []).forEach((f) => f(ev)); return true; },
    fire(t, ev = {}) { (listeners[t] || []).slice().forEach((f) => f({ type: t, ...ev })); },
    closest() { return null; },
  };
}

// 一個分頁：session（sessionStorage）＋ storage（擴充功能的儲存空間）＋ flow（每次 noteFlow 的名稱）
const newTab = () => ({ session: new Map(), storage: {}, flow: [], badges: [] });

// 正常的存檔：比對版本號（跟 ext-content.js 的 saveLocal 一樣）
function normalSave(storage) {
  return async (json, expectRev, newRev) => {
    if (typeof expectRev === 'string' && (storage.localBrainRev || '') !== expectRev) return false;
    storage.localBrain = json;
    storage.localBrainRev = newRev;
    return true;
  };
}

function makePage(tab, { hasForm = true, host: over = {} } = {}) {
  const { session, storage, flow, badges } = tab;
  let parsed = false;
  const docListeners = {};
  let observers = [];
  class HTMLInputElement {
    constructor() { this._v = ''; Object.assign(this, fakeEl('input')); }
  }
  Object.defineProperty(HTMLInputElement.prototype, 'value', { get() { return this._v; }, set(v) { this._v = String(v); }, configurable: true });
  const form = fakeEl('form');
  const input = new HTMLInputElement();
  input.form = form;
  input.tagName = 'INPUT';
  input.parentElement = fakeEl('div');
  const img = fakeEl('img');
  Object.assign(img, { naturalWidth: 100, naturalHeight: 28, complete: true, src: 'https://example.test/sys/libs/class/capcha/secimg.php?charLens=6' });
  const button = fakeEl('button');
  Object.assign(button, { type: 'submit', form, closest: () => button });
  const document = {
    readyState: 'loading',
    querySelector(sel) {
      if (!parsed || !hasForm) return null;
      if (sel.includes('img.js-captcha')) return img;
      if (sel.includes('input[name="captcha"]')) return input;
      return sel.includes('js-refresh-captcha') || sel.includes('fs-form-control') ? fakeEl('div') : null;
    },
    addEventListener(t, fn) { (docListeners[t] ||= []).push(fn); },
    createElement(tag) {
      const el = fakeEl(tag);
      if (tag === 'div') badges.push(el); // 徽章（登入頁的提示）是 div；看有沒有 data-iclass-captcha-badge
      if (tag === 'canvas') {
        el.getContext = () => ({
          fillRect() {}, drawImage() {},
          getImageData: (x, y, w, h) => {
            const d = new Uint8ClampedArray(w * h * 4);
            for (let i = 0; i < d.length; i++) d[i] = (i * 37) % 255;
            return { data: d };
          },
        });
        el.toDataURL = () => 'data:image/jpeg;base64,AAAA';
      }
      return el;
    },
  };
  class MutationObserver {
    constructor(cb) { this.cb = cb; observers.push(this); }
    observe() {}
    disconnect() { observers = observers.filter((o) => o !== this); }
  }
  const sessionStorage = {
    getItem: (k) => (session.has(k) ? session.get(k) : null),
    setItem: (k, v) => { session.set(k, String(v)); },
    removeItem: (k) => { session.delete(k); },
  };
  const ctx = vm.createContext({
    console: { debug() {}, log: console.log, warn() {} }, performance, atob, btoa, setTimeout, clearTimeout, Date, URL,
    Event: class { constructor(t) { this.type = t; } },
    document, MutationObserver, sessionStorage, HTMLInputElement, location: { href: 'https://example.test/index/login' },
  });
  vm.runInContext(SRC + '\nglobalThis.__C = { start, bumpFlow, parseFlow, mergeSampleStore, createLocalBrain };', ctx);
  const C = ctx.__C;
  const host = {
    loadLocal: async () => ({ localMode: true, geminiAssist: !!tab.ai, json: storage.localBrain || '', rev: storage.localBrainRev || '' }),
    saveLocal: normalSave(storage),
    addSamples: async (recs) => { storage.localSamples = C.mergeSampleStore(storage.localSamples || '', recs); },
    loadSamples: async () => storage.localSamples || '',
    noteFlow: (name, err) => {
      flow.push(name);
      storage.localFlow = C.bumpFlow(storage.localFlow || '', name, err);
      return Promise.resolve();
    },
    solve: async () => {
      if (tab.aiDelay) await sleep(tab.aiDelay);
      return tab.ai ? { ok: true, digits: tab.ai, ms: 5 } : { ok: false, code: 'no-key', message: 'x' };
    },
    ...over,
  };
  C.start(host);
  return {
    form, button, img, input,
    // 頁面 HTML 解析完：元件出現、DOMContentLoaded
    parse() {
      parsed = true;
      document.readyState = 'interactive';
      observers.slice().forEach((o) => o.cb([]));
      (docListeners.DOMContentLoaded || []).forEach((f) => f({}));
    },
    imageLoad() { img.fire('load'); },
    // 輸入驗證碼後按「登入」：按鈕 click 和表單 submit 都會觸發（跟真的瀏覽器一樣）
    submit(value) {
      input._v = value;
      form.fire('click', { target: button });
      form.fire('submit', { target: form });
    },
  };
}

async function loginPage(tab, opts) {
  const p = makePage(tab, { hasForm: true, ...opts });
  await sleep(5);
  p.parse();
  await sleep(20);
  p.imageLoad();
  await sleep(5);
  return p;
}
async function otherPage(tab, opts, stayMs = 60) {
  const p = makePage(tab, { hasForm: false, ...opts });
  await sleep(5);
  p.parse();
  await sleep(stayMs);
  return p;
}
const saved = (tab) => JSON.parse(tab.storage.localBrain || '{"stats":{"logins":{"ok":0,"fail":0}}}');
const count = (tab, name) => tab.flow.filter((x) => x === name).length;

test('登入成功：下一頁判斷成功、存檔、存好才刪送出紀錄；每一步各記一次', async () => {
  const tab = newTab();
  const p1 = await loginPage(tab);
  p1.submit('123456');
  p1.form.fire('keydown', { key: 'Enter', target: { tagName: 'INPUT' } });
  await sleep(5);
  assert.equal(count(tab, 'submit'), 1, '按鈕、submit、Enter 同一張圖只算一次');
  assert.ok(tab.session.has(KEY));
  await otherPage(tab, {}, 1300);
  assert.deepEqual(saved(tab).stats.logins, { ok: 1, fail: 0 });
  assert.equal(tab.session.has(KEY), false, '存好後刪掉');
  for (const k of ['loginPage', 'submit', 'pending', 'settleOk', 'otherPage']) assert.equal(count(tab, k), 1, k);
  assert.equal(JSON.parse(tab.storage.localFlow).sinceOk, undefined);
});

test('打錯：又回到登入頁 = 失敗，照樣存檔、刪紀錄', async () => {
  const tab = newTab();
  (await loginPage(tab)).submit('123456');
  await sleep(5);
  await loginPage(tab);
  await sleep(60);
  assert.deepEqual(saved(tab).stats.logins, { ok: 0, fail: 1 });
  assert.equal(tab.session.has(KEY), false);
  assert.equal(count(tab, 'settleFail'), 1);
});

test('登入後的頁面馬上又跳走、存檔沒做完：下一頁照「成功」再記一次，不會記兩次', async () => {
  const tab = newTab();
  (await loginPage(tab)).submit('123456');
  await sleep(5);
  // 第 2 頁：判斷成功了，但存檔永遠做不完（頁面被關掉）
  await otherPage(tab, { host: { saveLocal: () => new Promise(() => {}) } });
  const left = JSON.parse(tab.session.get(KEY));
  assert.equal(left.settled, 1, '同步標記成「判斷過了：成功」');
  assert.equal(saved(tab).stats.logins.ok, 0, '還沒存進去');
  // 第 3 頁（就算是登入頁，也照標記的「成功」記）
  await loginPage(tab);
  await sleep(60);
  assert.deepEqual(saved(tab).stats.logins, { ok: 1, fail: 0 });
  assert.equal(count(tab, 'settleRetry'), 1);
  assert.equal(count(tab, 'pending'), 1, '重試不重複算「讀到送出紀錄」');
});

test('存好了、但還沒刪紀錄就換頁：下一頁認得是同一筆，不重複記', async () => {
  const tab = newTab();
  (await loginPage(tab)).submit('123456');
  await sleep(5);
  const save = normalSave(tab.storage);
  // 存檔真的寫進去了，但頁面在「刪紀錄」之前就被關掉
  await otherPage(tab, { host: { saveLocal: (...a) => save(...a).then(() => new Promise(() => {})) } });
  assert.equal(saved(tab).stats.logins.ok, 1);
  assert.ok(tab.session.has(KEY));
  await otherPage(tab);
  assert.equal(saved(tab).stats.logins.ok, 1, '還是 1 次');
  assert.equal(count(tab, 'settleDup'), 1);
  assert.equal(tab.session.has(KEY), false);
});

test('同一頁換圖（AJAX 登入失敗）：記成失敗、存好才刪紀錄', async () => {
  const tab = newTab();
  const p = await loginPage(tab);
  p.submit('123456');
  await sleep(5);
  p.imageLoad();
  await sleep(60);
  assert.deepEqual(saved(tab).stats.logins, { ok: 0, fail: 1 });
  assert.equal(count(tab, 'settleFailAjax'), 1);
  assert.equal(tab.session.has(KEY), false);
});

test('存檔時發現別的分頁剛改過學習資料：改讀最新的，再把這筆登入結果記上去', async () => {
  const tab = newTab();
  (await loginPage(tab)).submit('123456');
  await sleep(5);
  const save = normalSave(tab.storage);
  let first = true;
  const racing = (...a) => {
    if (first) {
      first = false;
      tab.storage.localBrainRev = 'other-tab'; // 另一個分頁剛存過
    }
    return save(...a);
  };
  await otherPage(tab, { host: { saveLocal: racing } });
  assert.equal(count(tab, 'saveConflict'), 1);
  assert.equal(count(tab, 'settleReapply'), 1);
  assert.deepEqual(saved(tab).stats.logins, { ok: 1, fail: 0 }, '登入結果沒有因為搶存檔而不見');
  assert.equal(tab.session.has(KEY), false);
});

test('送出的不是純數字：不記送出紀錄，但記下原因；空的不記', async () => {
  const tab = newTab();
  const p = await loginPage(tab);
  p.submit('');
  p.submit('12a456');
  await sleep(5);
  assert.equal(tab.session.has(KEY), false);
  assert.equal(count(tab, 'submit'), 0);
  assert.equal(count(tab, 'submitBadValue'), 1);
});

// 登入頁上看得到的提示（沒有的話是 ''）
function badgeText(tab) {
  const shown = tab.badges.filter((b) => 'data-iclass-captcha-badge' in b.attrs && b.style.display !== 'none');
  if (!shown.length) return '';
  const box = shown[shown.length - 1].shadow.children[1];
  return box.children[0].textContent;
}

// 用合成驗證碼先學 n 張（只收下、還沒整理進模型），存進儲存空間
const PRE = vm.createContext({ console: { debug() {}, log: console.log, warn() {} }, performance, atob, btoa, setTimeout, clearTimeout, Date, URL });
vm.runInContext(SRC + '\nglobalThis.__B = createLocalBrain;', PRE);
function preload(tab, n, seed) {
  const b = PRE.__B('');
  const rnd = mulberry32(seed);
  for (let i = 0; i < n; i++) {
    const label = randomLabel(rnd);
    b.learnAnswer(b.extract(renderCaptcha(label, rnd), 100, 28, 6), label, { source: 'login' });
  }
  tab.storage.localBrain = b.toJSON();
  tab.storage.localBrainRev = 'r0';
}
const untrained = (tab) => JSON.parse(tab.storage.localBrain).untrained || 0;
// 等到條件成立（最多 ms 毫秒）：訓練真的在跑，所有測試一起跑時 CPU 被分掉，固定等多久不準
async function until(fn, ms = 5000) {
  const t0 = Date.now();
  while (!fn() && Date.now() - t0 < ms) await sleep(20);
  return fn();
}

test('AI 辨識中顯示「辨識中…」；填好了就不顯示任何字（不再出現「已填入 …，核對後按「登入」」）', async () => {
  const tab = newTab();
  tab.ai = '654321';
  tab.aiDelay = 80;
  const p = await loginPage(tab);
  assert.equal(badgeText(tab), '辨識中…');
  await until(() => p.input.value === '654321');
  assert.equal(badgeText(tab), '');
});

test('需要你注意時才出現一行短提示（AI 關掉、本機還沒學會）', async () => {
  const tab = newTab();
  const p = await loginPage(tab);
  await sleep(20);
  assert.equal(p.input.value, '');
  assert.equal(badgeText(tab), '本機還沒學會，請開啟 AI 辨識');
});

test('即時訓練：在登入頁學到 AI 的答案就馬上訓練，不必等離開登入頁', async () => {
  const tab = newTab();
  preload(tab, 11, 7);
  assert.equal(untrained(tab), 11, '不到 12 張還不訓練');
  tab.ai = '654321';
  await loginPage(tab);
  assert.ok(await until(() => count(tab, 'trainStart') === 1, 1300), '比「開頁 1.5 秒後補做」早就開始了');
  assert.ok(await until(() => count(tab, 'trainDone') === 1 && untrained(tab) === 0), '訓練完存檔了');
});

test('即時訓練：上一頁沒做完的，其他頁面一開就做；登入頁等圖片填好、1.5 秒後才做', async () => {
  const a = newTab();
  preload(a, 13, 8);
  await otherPage(a, {}, 5);
  assert.ok(await until(() => count(a, 'trainStart') === 1, 300), '一開頁就開始');
  assert.ok(await until(() => count(a, 'trainDone') === 1 && untrained(a) === 0));

  const b = newTab();
  preload(b, 13, 9);
  await loginPage(b);
  await sleep(300);
  assert.equal(count(b, 'trainStart'), 0, '不跟登入頁的辨識搶時間');
  assert.ok(await until(() => count(b, 'trainDone') === 1 && untrained(b) === 0));
});

test('登入成功：下一頁馬上把登入確認的答案訓練進去', async () => {
  const tab = newTab();
  preload(tab, 11, 10);
  (await loginPage(tab)).submit('123456');
  await sleep(5);
  await otherPage(tab, {}, 5);
  assert.ok(await until(() => count(tab, 'trainStart') === 1, 300), '判斷到成功就開始，不等 1 秒的「不是登入頁」寬限');
  assert.ok(await until(() => count(tab, 'trainDone') === 1 && untrained(tab) === 0));
  assert.equal(count(tab, 'settleOk'), 1);
});
