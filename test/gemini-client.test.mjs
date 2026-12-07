// 執行：node --test test/gemini-client.test.mjs
// 用假的 transport 驗證請求格式與各種錯誤情境，不會真的連網。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { createGeminiClient, normalizeModel, normalizeResolution, formatBenchmark, DEFAULT_MODEL, GEMINI_ORIGIN } = require('../src/gemini-client.js');

const IMG = 'iVBORw0KGgo='; // 任意 base64，內容不重要
const ok200 = (text) => ({ status: 200, text: JSON.stringify({ candidates: [{ content: { parts: [{ text }] } }] }) });
const errBody = (status, message) => ({ status, text: JSON.stringify({ error: { code: status, message } }) });

// 模擬儲存空間（擴充功能的 storage.local / 腳本管理器的 GM.setValue）；可在多個 client 之間共用
const makeStore = () => {
  const s = { data: {}, saves: 0 };
  s.load = async () => JSON.parse(JSON.stringify(s.data));
  s.save = async (caps) => { s.data = JSON.parse(JSON.stringify(caps)); s.saves++; };
  return s;
};

// transport 依序吐出 responses（Error 會被 reject）；超過的話重複最後一個
function setup(responses, store) {
  const calls = [];
  const transport = async (req) => {
    calls.push({ ...req, json: req.body ? JSON.parse(req.body) : undefined });
    const r = responses[Math.min(calls.length - 1, responses.length - 1)];
    if (r instanceof Error) throw r;
    return r;
  };
  return { client: createGeminiClient(transport, store), calls };
}
const solve = (client, extra) => client.solve({ apiKey: 'KEY', imageB64: IMG, expectedLen: 6, ...extra });
const thinkingOf = (call) => call.json.generationConfig.thinkingConfig;

test('預設模型是最快的穩定版，不是 -latest 別名', () => {
  assert.equal(DEFAULT_MODEL, 'gemini-3.5-flash-lite');
  assert.ok(!DEFAULT_MODEL.includes('latest'));
});

test('舊版預設與已淘汰的模型名稱，自動遷移成目前預設', () => {
  assert.equal(normalizeModel('gemini-flash-latest'), DEFAULT_MODEL);
  assert.equal(normalizeModel('gemini-2.5-flash'), DEFAULT_MODEL);
  assert.equal(normalizeModel('  '), DEFAULT_MODEL);
  assert.equal(normalizeModel(undefined), DEFAULT_MODEL);
  assert.equal(normalizeModel('gemini-3.6-flash'), 'gemini-3.6-flash'); // 使用者自己選的保持不變
});

test('成功：請求格式正確、回傳耗時', async () => {
  const { client, calls } = setup([ok200('482913')]);
  const res = await solve(client);
  assert.deepEqual([res.ok, res.digits], [true, '482913']);
  assert.equal(typeof res.ms, 'number');

  const c = calls[0];
  assert.equal(c.method, undefined); // 預設 POST
  assert.equal(c.url, `https://generativelanguage.googleapis.com/v1beta/models/${DEFAULT_MODEL}:generateContent`);
  assert.equal(c.headers['x-goog-api-key'], 'KEY'); // key 放 header，不放網址
  assert.ok(!c.url.includes('KEY'));
  const parts = c.json.contents[0].parts;
  assert.match(parts[0].text, /6 個阿拉伯數字/);
  assert.deepEqual(parts[1].inline_data, { mime_type: 'image/png', data: IMG });
  assert.equal(c.json.generationConfig.temperature, 0);
  assert.deepEqual(thinkingOf(c), { thinkingLevel: 'minimal' }); // 第一次先試最省時間的寫法
});

test('送出 JPEG 圖片時 mime_type 正確（頁面端為了加速改送 JPEG）', async () => {
  const { client, calls } = setup([ok200('482913')]);
  await solve(client, { mimeType: 'image/jpeg' });
  assert.equal(calls[0].json.contents[0].parts[1].inline_data.mime_type, 'image/jpeg');
});

test('舊的 -latest 設定送出時被換成預設模型', async () => {
  const { client, calls } = setup([ok200('482913')]);
  await solve(client, { model: 'gemini-flash-latest' });
  assert.ok(calls[0].url.includes(`/models/${DEFAULT_MODEL}:`));
});

test('全形數字、空白、換行都能正規化', async () => {
  assert.equal((await solve(setup([ok200('４８２９１３')]).client)).digits, '482913');
  assert.equal((await solve(setup([ok200(' 4 8 2 9 1 3\n')]).client)).digits, '482913');
});

test('長度不對 → bad-format（讓前端換圖重試）', async () => {
  const res = await solve(setup([ok200('48291')]).client);
  assert.deepEqual([res.ok, res.code], [false, 'bad-format']);
});

test('沒有 key → no-key，而且完全不會發出請求', async () => {
  const { client, calls } = setup([ok200('482913')]);
  const res = await client.solve({ apiKey: '  ', imageB64: IMG });
  assert.equal(res.code, 'no-key');
  assert.equal(calls.length, 0);
});

test('模型名稱含奇怪字元 → bad-model，不發請求（避免網址注入）', async () => {
  const { client, calls } = setup([ok200('482913')]);
  for (const model of ['../x', 'a/b', 'm?x=1', 'a b']) {
    assert.equal((await solve(client, { model })).code, 'bad-model');
  }
  assert.equal(calls.length, 0);
});

test('HTTP 錯誤分類', async () => {
  const cases = [
    [errBody(400, 'API key not valid. Please pass a valid API key.'), 'bad-key'],
    [errBody(403, 'Permission denied'), 'bad-key'],
    [errBody(404, 'models/xxx is not found'), 'bad-model'],
    [errBody(429, 'Resource exhausted'), 'quota'],
    [errBody(503, 'overloaded'), 'server'],
    [errBody(418, 'teapot'), 'http'],
  ];
  for (const [resp, code] of cases) {
    const res = await solve(setup([resp]).client);
    assert.equal(res.code, code, `HTTP ${resp.status} 應為 ${code}`);
  }
});

test('與思考無關的 400（例如 key 錯）不會被當成思考設定問題而白白重試', async () => {
  const { client, calls } = setup([errBody(400, 'API key not valid. Please pass a valid API key.')]);
  assert.equal((await solve(client)).code, 'bad-key');
  assert.equal(calls.length, 1);
});

test('思考設定被拒絕 → 依序往下試，成功後記住；下一次直接用，不再試錯', async () => {
  const store = makeStore();
  const { client, calls } = setup(
    [
      errBody(400, 'Thinking level "minimal" is not supported for this model.'),
      errBody(400, 'thinking_budget must be greater than 0 for this model.'),
      ok200('482913'),
      ok200('111111'),
    ],
    store
  );

  const r1 = await solve(client);
  assert.equal(r1.digits, '482913');
  assert.equal(calls.length, 3);
  assert.deepEqual(calls.map(thinkingOf), [{ thinkingLevel: 'minimal' }, { thinkingBudget: 0 }, { thinkingLevel: 'low' }]);
  assert.deepEqual(store.data, { [DEFAULT_MODEL]: 2, ['res:' + DEFAULT_MODEL]: true }); // 記下「第 3 種思考寫法」與「解析度設定可用」

  const r2 = await solve(client);
  assert.equal(r2.digits, '111111');
  assert.equal(calls.length, 4); // 第二次只花 1 次請求
  assert.deepEqual(thinkingOf(calls[3]), { thinkingLevel: 'low' });
  assert.equal(store.saves, 1); // 沒變就不重複寫入
});

test('背景程式被瀏覽器休眠、重新啟動後（新的 client）仍記得，第一次請求就用對', async () => {
  const store = makeStore();
  store.data = { [DEFAULT_MODEL]: 2 };
  const { client, calls } = setup([ok200('482913')], store);
  assert.equal((await solve(client)).digits, '482913');
  assert.equal(calls.length, 1);
  assert.deepEqual(thinkingOf(calls[0]), { thinkingLevel: 'low' });
});

test('每個模型各自記住自己的思考設定', async () => {
  const store = makeStore();
  const a = setup([errBody(400, 'thinking level not supported'), ok200('111111')], store);
  await solve(a.client, { model: 'model-a' });
  const b = setup([ok200('222222')], store);
  await solve(b.client, { model: 'model-b' });
  assert.deepEqual(store.data, { 'model-a': 1, 'res:model-a': true, 'model-b': 0, 'res:model-b': true });
});

test('所有思考設定都被拒絕 → 最後不指定思考設定，仍能辨識', async () => {
  const reject = errBody(400, 'thinking is not configurable');
  const { client, calls } = setup([reject, reject, reject, ok200('482913')]);
  assert.equal((await solve(client)).digits, '482913');
  assert.equal(calls.length, 4);
  assert.equal(thinkingOf(calls[3]), undefined);
});

test('儲存空間讀寫失敗不影響辨識', async () => {
  const broken = { load: async () => { throw new Error('boom'); }, save: async () => { throw new Error('boom'); } };
  const { client } = setup([ok200('482913')], broken);
  assert.equal((await solve(client)).digits, '482913');
});

test('網路錯誤與逾時', async () => {
  const net = Object.assign(new Error('x'), { code: 'network' });
  const to = Object.assign(new Error('x'), { code: 'timeout' });
  assert.equal((await solve(setup([net]).client)).code, 'network');
  assert.equal((await solve(setup([to]).client)).code, 'timeout');
});

test('被安全機制擋下 / 沒有候選 / 回傳不是 JSON', async () => {
  const blocked = { status: 200, text: JSON.stringify({ promptFeedback: { blockReason: 'SAFETY' } }) };
  assert.equal((await solve(setup([blocked]).client)).code, 'blocked');
  const empty = { status: 200, text: JSON.stringify({ candidates: [] }) };
  assert.equal((await solve(setup([empty]).client)).code, 'empty');
  assert.equal((await solve(setup([{ status: 200, text: '<html>' }]).client)).code, 'http');
});

test('warmup：對 Google 送 HEAD 預先建立連線，且 15 秒內不重複', async () => {
  const { client, calls } = setup([{ status: 404, text: '' }]);
  client.warmup();
  client.warmup();
  await new Promise((r) => setImmediate(r));
  assert.equal(calls.length, 1);
  assert.equal(calls[0].method, 'HEAD');
  assert.equal(calls[0].url, GEMINI_ORIGIN);
  assert.equal(calls[0].body, undefined); // 沒帶任何資料，也沒帶 API key
  assert.deepEqual(calls[0].headers, {});
});

test('warmup 失敗不會丟出例外', async () => {
  const { client } = setup([Object.assign(new Error('x'), { code: 'network' })]);
  client.warmup();
  await new Promise((r) => setImmediate(r)); // 若有未處理的 rejection，測試會在這裡失敗
});

/* ---------- 圖片解析度 ---------- */

const imagePartOf = (call) => call.json.contents[0].parts[1];

test('解析度：預設是「低」；各檔位送出對應的 mediaResolution；「官方預設」就不送', async () => {
  assert.equal(normalizeResolution(undefined), 'low');
  assert.equal(normalizeResolution('garbage'), 'low');
  assert.equal(normalizeResolution('medium'), 'medium');
  assert.equal(normalizeResolution('default'), 'default');

  const levelFor = async (resolution) => {
    const { client, calls } = setup([ok200('482913')]);
    await solve(client, resolution === undefined ? {} : { resolution });
    return imagePartOf(calls[0]).mediaResolution;
  };
  assert.deepEqual(await levelFor(undefined), { level: 'MEDIA_RESOLUTION_LOW' });
  assert.deepEqual(await levelFor('low'), { level: 'MEDIA_RESOLUTION_LOW' });
  assert.deepEqual(await levelFor('medium'), { level: 'MEDIA_RESOLUTION_MEDIUM' });
  assert.equal(await levelFor('default'), undefined);
});

test('解析度設定被模型拒絕 → 去掉重送、成功後記住；下次直接不送，只花 1 次請求', async () => {
  const store = makeStore();
  const { client, calls } = setup(
    [errBody(400, 'Invalid JSON payload received. Unknown name "mediaResolution" at contents[0].parts[1]'), ok200('482913'), ok200('111111')],
    store
  );
  const r1 = await solve(client);
  assert.equal(r1.digits, '482913');
  assert.equal(calls.length, 2);
  assert.ok(imagePartOf(calls[0]).mediaResolution);
  assert.equal(imagePartOf(calls[1]).mediaResolution, undefined);
  assert.equal(r1.meta.resolution, 'default');
  assert.equal(store.data['res:' + DEFAULT_MODEL], false);

  const r2 = await solve(client);
  assert.equal(r2.digits, '111111');
  assert.equal(calls.length, 3); // 第二次只送 1 次
  assert.equal(imagePartOf(calls[2]).mediaResolution, undefined);
});

test('解析度被拒、思考設定也被拒：兩種都能依序退回，最後仍成功', async () => {
  const { client, calls } = setup([
    errBody(400, 'Unknown name "mediaResolution": Cannot find field.'),
    errBody(400, 'Thinking level "minimal" is not supported for this model.'),
    ok200('482913'),
  ]);
  const r = await solve(client);
  assert.equal(r.digits, '482913');
  assert.equal(calls.length, 3);
  assert.deepEqual(thinkingOf(calls[2]), { thinkingBudget: 0 });
  assert.equal(imagePartOf(calls[2]).mediaResolution, undefined);
});

test('選「官方預設」時不碰解析度的記錄', async () => {
  const store = makeStore();
  await solve(setup([ok200('482913')], store).client, { resolution: 'default' });
  assert.deepEqual(store.data, { [DEFAULT_MODEL]: 0 });
});

/* ---------- 慢請求補發 ---------- */

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
// handler(callIndex) 回傳 {delay, resp}；用來模擬「第一個請求特別慢」
function setupTimed(handler, options) {
  const calls = [];
  const transport = async (req) => {
    const i = calls.length;
    calls.push(req);
    const { delay, resp } = handler(i);
    if (delay) await wait(delay);
    if (resp instanceof Error) throw resp;
    return resp;
  };
  return { client: createGeminiClient(transport, makeStore(), options), calls };
}

test('補發：第一個請求太慢 → 再送一個，誰先成功用誰', async () => {
  const { client, calls } = setupTimed(
    (i) => (i === 0 ? { delay: 400, resp: ok200('111111') } : { delay: 10, resp: ok200('222222') }),
    { hedgeMs: 30 }
  );
  const t = Date.now();
  const r = await solve(client);
  assert.equal(r.digits, '222222'); // 補發的比較快回來
  assert.equal(r.meta.hedged, true);
  assert.equal(calls.length, 2);
  assert.ok(Date.now() - t < 300, '不必等第一個慢請求');
});

test('補發：請求夠快就不補發（不浪費額度）', async () => {
  const { client, calls } = setupTimed(() => ({ delay: 5, resp: ok200('482913') }), { hedgeMs: 200 });
  const r = await solve(client);
  assert.equal(r.digits, '482913');
  assert.equal(r.meta.hedged, false);
  assert.equal(calls.length, 1);
});

test('補發：429 額度用完、401/403/404 這類確定的錯誤不補發，馬上回報', async () => {
  for (const [resp, code] of [[errBody(429, 'x'), 'quota'], [errBody(403, 'x'), 'bad-key'], [errBody(404, 'x'), 'bad-model']]) {
    const { client, calls } = setupTimed(() => ({ delay: 5, resp }), { hedgeMs: 20 });
    assert.equal((await solve(client)).code, code);
    assert.equal(calls.length, 1, code + ' 不該補發');
  }
});

test('補發：第一個因 5xx 或網路錯誤失敗 → 不用等門檻，立刻補發', async () => {
  for (const first of [errBody(503, 'overloaded'), Object.assign(new Error('x'), { code: 'network' })]) {
    const { client, calls } = setupTimed((i) => (i === 0 ? { delay: 5, resp: first } : { delay: 5, resp: ok200('482913') }), {
      hedgeMs: 5000,
    });
    const t = Date.now();
    const r = await solve(client);
    assert.equal(r.digits, '482913');
    assert.equal(calls.length, 2);
    assert.ok(Date.now() - t < 1000);
  }
});

test('補發：兩個都失敗 → 回報錯誤，不會無限重送', async () => {
  const { client, calls } = setupTimed(() => ({ delay: 5, resp: errBody(503, 'overloaded') }), { hedgeMs: 20 });
  assert.equal((await solve(client)).code, 'server');
  assert.equal(calls.length, 2);
});

test('補發：hedgeMs 設成 Infinity 就完全停用', async () => {
  const { client, calls } = setupTimed(() => ({ delay: 80, resp: ok200('482913') }), { hedgeMs: Infinity });
  assert.equal((await solve(client)).digits, '482913');
  assert.equal(calls.length, 1);
});

/* ---------- 實測各模型速度 ---------- */

test('benchmark：逐模型量中位數與答對數；不補發；不可用的模型標示原因', async () => {
  const images = [
    { b64: 'AAAA', digits: '111111' },
    { b64: 'BBBB', digits: '222222' },
    { b64: 'CCCC', digits: '333333' },
  ];
  const answers = Object.fromEntries(images.map((i) => [i.b64, i.digits]));
  const delays = { 'fast-model': 5, 'slow-model': 40, 'sloppy-model': 2 };
  const calls = [];
  const transport = async (req) => {
    calls.push(req);
    if (req.method === 'HEAD') return { status: 404, text: '' };
    const model = decodeURIComponent(req.url.split('/models/')[1].split(':')[0]);
    if (model === 'gone-model') return errBody(404, 'models/gone-model is not found');
    const body = JSON.parse(req.body);
    const truth = answers[body.contents[0].parts[1].inline_data.data];
    await wait(delays[model]);
    // sloppy-model 很快但每張都答錯
    return ok200(model === 'sloppy-model' ? '000000' : truth);
  };
  const client = createGeminiClient(transport, makeStore(), { hedgeMs: 1 }); // 即使門檻很低，benchmark 也不能補發

  const results = await client.benchmark({
    apiKey: 'KEY',
    models: ['slow-model', 'fast-model', 'sloppy-model', 'gone-model'],
    images,
  });

  assert.equal(calls.filter((c) => c.method === 'HEAD').length, 1); // 先暖連線
  assert.equal(calls.filter((c) => c.method !== 'HEAD').length, 3 * 3 + 1); // 3 模型 × 3 張 + gone-model 失敗 1 次就停
  const by = Object.fromEntries(results.map((r) => [r.model, r]));
  assert.deepEqual([by['fast-model'].answered, by['fast-model'].correct], [3, 3]);
  assert.deepEqual([by['sloppy-model'].answered, by['sloppy-model'].correct], [3, 0]);
  assert.equal(by['gone-model'].answered, 0);
  assert.match(by['gone-model'].error, /找不到這個模型/);
  assert.ok(by['slow-model'].medianMs > by['fast-model'].medianMs);

  const { text, best } = formatBenchmark(results);
  assert.equal(best, 'fast-model'); // 最快的「全部答對」；sloppy 雖然快但全錯，不能選
  assert.match(text, /fast-model：中位數 \d+\.\d 秒/);
  assert.match(text, /gone-model：不可用/);
});

test('benchmark：key 錯誤就整個停下來，不再浪費請求', async () => {
  const calls = [];
  const transport = async (req) => {
    calls.push(req);
    return req.method === 'HEAD' ? { status: 404, text: '' } : errBody(400, 'API key not valid. Please pass a valid API key.');
  };
  const client = createGeminiClient(transport, makeStore());
  const results = await client.benchmark({ apiKey: 'BAD', models: ['a', 'b', 'c'], images: [{ b64: 'AAAA', digits: '111111' }] });
  assert.equal(results.length, 1);
  assert.equal(calls.filter((c) => c.method !== 'HEAD').length, 1);
  assert.equal(formatBenchmark(results).best, null);
});
