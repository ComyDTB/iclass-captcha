// 執行：node build.mjs && node --test test/ext-background.test.mjs
// 把打包後的 extension/background.js 放進沙盒，用假的 chrome / fetch 驅動，驗證訊息路由與安全檢查。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';

const code = readFileSync(new URL('../extension/background.js', import.meta.url), 'utf8');
const ok200 = (text) => ({ status: 200, text: async () => JSON.stringify({ candidates: [{ content: { parts: [{ text }] } }] }) });
const IMG = 'iVBORw0KGgo=';

function boot(initial = {}, fetchImpl) {
  const store = { apiKey: 'KEY', model: 'gemini-3.5-flash-lite', enabled: true, ...initial };
  const fetches = [];
  let listener = null;
  const chrome = {
    runtime: {
      id: 'EXT',
      onMessage: { addListener: (fn) => { listener = fn; } },
      getURL: (p) => 'chrome-extension://EXT/' + p,
      openOptionsPage() {},
    },
    storage: { local: { get: async (d) => Object.assign({}, d, store), set: async (o) => { Object.assign(store, o); } } },
  };
  const fetchStub = async (url, init) => {
    fetches.push({ url, method: (init && init.method) || 'GET', body: init && init.body ? JSON.parse(init.body) : undefined, headers: init && init.headers });
    return fetchImpl ? fetchImpl(url, init) : ok200('482913');
  };
  vm.runInNewContext(code, { chrome, fetch: fetchStub, AbortController, setTimeout, clearTimeout, console, Promise, JSON });
  const send = (msg, sender = { id: 'EXT', url: 'https://iclass.ntunhs.edu.tw/' }) =>
    new Promise((resolve) => {
      const async_ = listener(msg, sender, resolve);
      if (async_ !== true) resolve({ handledSync: true, returned: async_ });
    });
  return { send, fetches, store };
}
const solveMsg = (extra) => ({ type: 'iclass:solve', image: IMG, mime: 'image/jpeg', expectedLen: 6, ...extra });
const posts = (f) => f.filter((x) => x.method === 'POST');

test('solve：用儲存的 key / 模型 / 解析度送出，圖片是 JPEG，key 放在 header', async () => {
  const { send, fetches } = boot({ resolution: 'medium' });
  const r = await send(solveMsg());
  assert.equal(r.ok, true);
  assert.equal(r.digits, '482913');
  const p = posts(fetches)[0];
  assert.match(p.url, /models\/gemini-3\.5-flash-lite:generateContent$/);
  assert.equal(p.headers['x-goog-api-key'], 'KEY');
  assert.equal(p.body.contents[0].parts[1].inline_data.mime_type, 'image/jpeg');
  assert.deepEqual(p.body.contents[0].parts[1].mediaResolution, { level: 'MEDIA_RESOLUTION_MEDIUM' });
});

test('solve：沒存過解析度就用預設「低」；存成 default 則不送', async () => {
  const a = boot();
  await a.send(solveMsg());
  assert.deepEqual(posts(a.fetches)[0].body.contents[0].parts[1].mediaResolution, { level: 'MEDIA_RESOLUTION_LOW' });
  const b = boot({ resolution: 'default' });
  await b.send(solveMsg());
  assert.equal(posts(b.fetches)[0].body.contents[0].parts[1].mediaResolution, undefined);
});

test('solve：舊版存過「停用」也不理，照常辨識（v1.0 拿掉了這個開關）', async () => {
  const { send } = boot({ enabled: false });
  assert.equal((await send(solveMsg())).ok, true);
});

test('solve：關掉「AI 辨識」後，送來的圖一律不送出（每次都重新讀設定）', async () => {
  const { send, fetches, store } = boot();
  assert.equal((await send(solveMsg())).ok, true); // 開著：照常送
  const sent = posts(fetches).length;
  store.geminiAssist = false; // 登入頁還開著時，在設定裡關掉
  const r = await send(solveMsg());
  assert.deepEqual([r.ok, r.code], [false, 'assist-off']);
  assert.equal(posts(fetches).length, sent, '關掉之後沒有任何新請求');
  await send({ type: 'iclass:warmup' });
  await new Promise((res) => setTimeout(res, 20));
  assert.equal(fetches.filter((f) => f.method === 'HEAD').length, 0, '也不預熱連線');
  const t = await send(solveMsg(), { id: 'EXT', url: 'chrome-extension://EXT/options.html' });
  assert.equal(t.code, 'assist-off', '設定頁也不例外（已經沒有測試按鈕）');
});

test('solve：壞掉的圖片資料被拒絕，不發請求', async () => {
  const { send, fetches } = boot();
  for (const image of ['', 'not base64!!', 'A'.repeat(3 * 1024 * 1024 + 1), 123]) {
    const r = await send(solveMsg({ image }));
    assert.equal(r.ok, false);
  }
  assert.equal(fetches.length, 0);
});

test('warmup：有 key 且開著 AI 辨識才預熱（只發 HEAD）；沒 key 或關掉就不發', async () => {
  const on = boot();
  await on.send({ type: 'iclass:warmup' });
  await new Promise((r) => setTimeout(r, 20));
  assert.deepEqual(on.fetches.map((f) => f.method), ['HEAD']);
  const noKey = boot({ apiKey: '' });
  await noKey.send({ type: 'iclass:warmup' });
  const off = boot({ geminiAssist: false });
  await off.send({ type: 'iclass:warmup' });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(noKey.fetches.length + off.fetches.length, 0);
});

test('bench：測速功能拿掉了，送來也不理、不花額度', async () => {
  const { send, fetches } = boot();
  const r = await send({ type: 'iclass:bench', models: ['m'], images: [{ b64: IMG, digits: '123456' }] }, { id: 'EXT', url: 'chrome-extension://EXT/options.html' });
  assert.equal(r.returned, false);
  assert.equal(fetches.length, 0);
});

test('別的擴充功能傳來的訊息一律不理', async () => {
  const { send, fetches } = boot();
  const r = await send(solveMsg(), { id: 'OTHER-EXT', url: 'chrome-extension://OTHER-EXT/x.html' });
  assert.equal(r.handledSync, true);
  assert.equal(r.returned, false);
  assert.equal(fetches.length, 0);
});
