/* 自動產生：請改 src/ 後執行 node build.mjs，不要直接改這個檔 */
(function () {
'use strict';
/*
 * Gemini 驗證碼辨識客戶端
 *
 * - 不依賴任何瀏覽器擴充 API（renderTestImage 是自我測試用的輔助函式，只在需要時才碰 DOM）
 * - 實際的網路請求由呼叫端注入的 transport 負責：
 *     transport({ url, method?, headers, body?, timeoutMs }) -> Promise<{ status, text }>
 *     失敗時 reject 一個帶 .code（'timeout' | 'network'）的 Error
 * - 只會把「驗證碼圖片」送給 Gemini，不會送帳號、密碼或頁面內容
 *
 * 速度相關的設計：
 * - 預設用最快的穩定版模型；名稱含「-latest」的別名會被 Google 悄悄換成較新的推理模型，延遲可能多好幾秒
 * - 關閉「思考」的寫法依模型世代而異。第一次依序試出可用的寫法並記住（capsStore），之後直接用，沒有試錯成本
 * - 圖片解析度預設用「低」：Gemini 3 系列送圖預設最多 1120 個 token，低解析度只有 280，前處理時間較短
 * - 慢請求補發：請求超過門檻還沒回來，就再送一個一模一樣的，誰先成功用誰（只壓縮「偶爾特別慢」的長尾）
 * - warmup() 先對 Google 建立連線，真正送圖時省掉 TLS 握手
 */

const GEMINI_ORIGIN = 'https://generativelanguage.googleapis.com/';
const GEMINI_ENDPOINT = GEMINI_ORIGIN + 'v1beta/models/';
const DEFAULT_MODEL = 'gemini-3.5-flash-lite';
// 舊版預設值，以及已被官方淘汰（會被自動轉走）的名稱：一律當作「用預設」
const LEGACY_MODELS = ['gemini-flash-latest', 'gemini-2.5-flash'];
const REQUEST_TIMEOUT_MS = 20000;
const WARMUP_MIN_INTERVAL_MS = 15000;

// 圖片解析度：'low' / 'medium' 會對這張圖指定 mediaResolution；'default' 不指定（官方預設，最準也最慢）
const DEFAULT_RESOLUTION = 'low';
const RESOLUTION_LEVELS = { low: 'MEDIA_RESOLUTION_LOW', medium: 'MEDIA_RESOLUTION_MEDIUM' };

// 慢請求補發的等待時間：還沒有統計時用預設值；有了就取「最近幾次中位數的 1.4 倍」（夾在上下限之間）
const DEFAULT_HEDGE_MS = 1200;
const MIN_HEDGE_MS = 600;
const MAX_HEDGE_MS = 3000;
const RECENT_KEEP = 7;

// 依序嘗試；成功的那一種（索引）會被記住。最後一個 null = 不指定，用模型預設
const THINKING_VARIANTS = [
  { thinkingLevel: 'minimal' }, // Gemini 3.x：近乎關閉思考，延遲最低
  { thinkingBudget: 0 }, // Gemini 2.5 的寫法
  { thinkingLevel: 'low' }, // 不支援 minimal 的新模型（例如 3.8、4.x）
  null,
];

function normalizeModel(model) {
  const m = String(model || '').trim();
  return !m || LEGACY_MODELS.indexOf(m) !== -1 ? DEFAULT_MODEL : m;
}

function normalizeResolution(v) {
  return v === 'medium' || v === 'default' ? v : DEFAULT_RESOLUTION;
}

function buildPrompt(n) {
  return (
    '這張圖片是網站登入用的驗證碼，內容是 ' + n + ' 個阿拉伯數字（0-9），背景有雜訊。' +
    '請只回覆這 ' + n + ' 個數字，不要空格、標點、說明或任何其他文字。'
  );
}

// 全形數字轉半形，並濾掉所有非數字字元
function normalizeDigits(text) {
  return String(text || '')
    .replace(/[０-９]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0))
    .replace(/\D/g, '');
}

function extractText(json) {
  const cand = json && json.candidates && json.candidates[0];
  const parts = cand && cand.content && cand.content.parts;
  if (!Array.isArray(parts)) return '';
  return parts.map((p) => (p && typeof p.text === 'string' ? p.text : '')).join('');
}

function failure(code, message, status) {
  return { ok: false, code, message, status };
}

function median(list) {
  const s = list.slice().sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : 0;
}

// 把 HTTP 錯誤翻成使用者看得懂的訊息
function classifyHttpError(status, bodyText) {
  let apiMsg = '';
  try {
    apiMsg = JSON.parse(bodyText).error.message || '';
  } catch (_) {
    /* 不是 JSON，忽略 */
  }
  const hint = apiMsg ? '（' + apiMsg.slice(0, 120) + '）' : '';

  if (/API key not valid|API_KEY_INVALID|API key expired/i.test(apiMsg || String(bodyText).slice(0, 500))) {
    return failure('bad-key', 'API key 無效，請到設定重新貼上。', status);
  }
  if (status === 400 && /thinking|thought/i.test(apiMsg)) {
    return Object.assign(failure('http', '模型不接受這個思考設定' + hint, status), { thinkingUnsupported: true });
  }
  if (status === 400 && /media.?resolution/i.test(apiMsg)) {
    return Object.assign(failure('http', '模型不接受這個圖片解析度設定' + hint, status), { resolutionUnsupported: true });
  }
  if (status === 401 || status === 403) {
    return failure('bad-key', 'API key 沒有權限或已被限制' + hint, status);
  }
  if (status === 404) {
    return failure('bad-model', '找不到這個模型，請到設定檢查模型名稱' + hint, status);
  }
  if (status === 429) {
    return failure('quota', '超過 Gemini 的額度或速率限制，稍後再試。', status);
  }
  if (status >= 500) {
    return failure('server', 'Gemini 服務暫時有問題，稍後再試。', status);
  }
  return failure('http', '呼叫 Gemini 失敗（HTTP ' + status + '）' + hint, status);
}

/**
 * @param transport 見檔頭說明
 * @param capsStore 選用。{ load(): Promise<object>, save(obj): Promise<void> }，用來記住每個模型可用的設定
 *                  內容：{ [model]: 思考設定索引, ['res:' + model]: 圖片解析度設定是否被接受 }
 * @param options 選用。{ hedgeMs?: number }  指定慢請求補發的等待毫秒數；Infinity = 停用；不給 = 自動
 */
function createGeminiClient(transport, capsStore, options) {
  const opt = options || {};
  let caps = null;
  let lastWarm = 0;
  const recent = []; // 最近幾次「成功請求」的耗時，只放記憶體，用來決定補發門檻

  async function loadCaps() {
    if (caps) return caps;
    try {
      caps = (capsStore && (await capsStore.load())) || {};
    } catch (_) {
      caps = {};
    }
    if (typeof caps !== 'object') caps = {};
    return caps;
  }

  // 一次寫入多個項目；沒有任何變動就不寫
  async function remember(updates) {
    const c = await loadCaps();
    let changed = false;
    Object.keys(updates).forEach((k) => {
      if (c[k] !== updates[k]) {
        c[k] = updates[k];
        changed = true;
      }
    });
    if (!changed) return;
    try {
      if (capsStore) await capsStore.save(c);
    } catch (_) {
      /* 存不進去只是下次要重試，不影響這次結果 */
    }
  }

  function buildBody(imageB64, mimeType, n, variant, resolutionLevel) {
    const generationConfig = { temperature: 0 };
    if (variant) generationConfig.thinkingConfig = variant;
    const imagePart = { inline_data: { mime_type: mimeType, data: imageB64 } };
    if (resolutionLevel) imagePart.mediaResolution = { level: resolutionLevel };
    return {
      contents: [{ role: 'user', parts: [{ text: buildPrompt(n) }, imagePart] }],
      generationConfig,
    };
  }

  async function call(apiKey, model, body) {
    const url = GEMINI_ENDPOINT + encodeURIComponent(model) + ':generateContent';
    const t = Date.now();
    try {
      const r = await transport({
        url,
        headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
        body: JSON.stringify(body),
        timeoutMs: REQUEST_TIMEOUT_MS,
      });
      if (r.status >= 200 && r.status < 300) {
        recent.push(Date.now() - t);
        if (recent.length > RECENT_KEEP) recent.shift();
      }
      return r;
    } catch (e) {
      return { transportError: e };
    }
  }

  function hedgeDelay() {
    if (typeof opt.hedgeMs === 'number') return opt.hedgeMs;
    if (recent.length < 3) return DEFAULT_HEDGE_MS;
    return Math.min(MAX_HEDGE_MS, Math.max(MIN_HEDGE_MS, Math.round(median(recent) * 1.4)));
  }

  /**
   * 送出請求；若超過門檻還沒回來（或第一個因網路/5xx 失敗），就補發第二個，誰先成功用誰。
   * 4xx（含 429 額度）是確定性的錯誤，補發沒有意義，直接回傳。
   * @returns {Promise<{res:object, hedged:boolean}>}
   */
  function callMaybeHedged(apiKey, model, body, allowHedge) {
    const delay = allowHedge ? hedgeDelay() : Infinity;
    return new Promise((resolve) => {
      let done = false;
      let hedged = false;
      let pending = 0;
      let lastRes = null;
      let timer = null;

      const finish = (res) => {
        if (done) return;
        done = true;
        if (timer) clearTimeout(timer);
        resolve({ res, hedged });
      };
      const launch = () => {
        pending++;
        call(apiKey, model, body).then((res) => {
          pending--;
          const ok = !res.transportError && res.status >= 200 && res.status < 300;
          const retriable = res.transportError || res.status >= 500;
          if (ok || !retriable) return finish(res);
          lastRes = res;
          if (pending === 0) {
            if (!hedged && Number.isFinite(delay)) {
              hedged = true;
              launch();
            } else {
              finish(lastRes);
            }
          }
        });
      };

      launch();
      if (Number.isFinite(delay)) {
        timer = setTimeout(() => {
          if (!done && !hedged) {
            hedged = true;
            launch();
          }
        }, delay);
      }
    });
  }

  /** 先把連線建好（TLS 握手 + HTTP/2），之後真正送圖就少一個來回。失敗一律忽略。 */
  function warmup() {
    const now = Date.now();
    if (now - lastWarm < WARMUP_MIN_INTERVAL_MS) return;
    lastWarm = now;
    Promise.resolve()
      .then(() => transport({ url: GEMINI_ORIGIN, method: 'HEAD', headers: {}, timeoutMs: 5000 }))
      .catch(() => {});
  }

  /**
   * @param {{apiKey:string, model?:string, imageB64:string, mimeType?:string, expectedLen?:number,
   *          resolution?:'low'|'medium'|'default', hedge?:boolean}} opts
   * @returns {Promise<{ok:true,digits:string,raw:string,ms:number,meta:object}|{ok:false,code:string,message:string,status?:number}>}
   */
  async function solve(opts) {
    const t0 = Date.now();
    const apiKey = String(opts.apiKey || '').trim();
    const model = normalizeModel(opts.model);
    const n = opts.expectedLen || 6;
    const mimeType = opts.mimeType || 'image/png';
    const resolution = normalizeResolution(opts.resolution);

    if (!apiKey) return failure('no-key', '尚未設定 Gemini API key。');
    if (!/^[A-Za-z0-9._-]+$/.test(model)) return failure('bad-model', '模型名稱格式不正確。');

    // 從上次試出來的設定開始；被拒絕才退一步，成功後記住
    const known = await loadCaps();
    let idx = Number.isInteger(known[model]) && known[model] >= 0 && known[model] < THINKING_VARIANTS.length ? known[model] : 0;
    let useRes = resolution !== 'default' && known['res:' + model] !== false;

    let res;
    let hedged = false;
    for (let guard = 0; guard < THINKING_VARIANTS.length + 2; guard++) {
      const out = await callMaybeHedged(
        apiKey,
        model,
        buildBody(opts.imageB64, mimeType, n, THINKING_VARIANTS[idx], useRes ? RESOLUTION_LEVELS[resolution] : null),
        opts.hedge !== false
      );
      res = out.res;
      hedged = hedged || out.hedged;
      if (!res.transportError && res.status === 400) {
        const info = classifyHttpError(res.status, res.text);
        if (info.resolutionUnsupported && useRes) {
          useRes = false;
          continue;
        }
        if (info.thinkingUnsupported && idx < THINKING_VARIANTS.length - 1) {
          idx++;
          continue;
        }
      }
      break;
    }

    if (res.transportError) {
      return res.transportError.code === 'timeout'
        ? failure('timeout', 'Gemini 回應逾時，稍後再試。')
        : failure('network', '連不上 Gemini，請檢查網路。');
    }
    if (res.status < 200 || res.status >= 300) {
      const err = classifyHttpError(res.status, res.text);
      delete err.thinkingUnsupported;
      delete err.resolutionUnsupported;
      return err;
    }

    const updates = { [model]: idx };
    if (resolution !== 'default') updates['res:' + model] = useRes;
    await remember(updates);

    let json;
    try {
      json = JSON.parse(res.text);
    } catch (_) {
      return failure('http', 'Gemini 回傳的內容無法解析。', res.status);
    }

    const text = extractText(json);
    if (!text) {
      const block = json && json.promptFeedback && json.promptFeedback.blockReason;
      return block
        ? failure('blocked', 'Gemini 拒絕處理這張圖片（' + block + '）。')
        : failure('empty', 'Gemini 沒有回傳文字。');
    }

    const digits = normalizeDigits(text);
    if (digits.length !== n) {
      return failure('bad-format', 'Gemini 回傳「' + text.trim().slice(0, 20) + '」，不是 ' + n + ' 位數字。');
    }
    return {
      ok: true,
      digits,
      raw: text.trim(),
      ms: Date.now() - t0,
      meta: { model, resolution: useRes ? resolution : 'default', hedged },
    };
  }

  /**
   * 實測：用「自己畫的」測試圖，逐一量每個模型的回應時間與答對數（不補發，量的是單次請求）。
   * 順便讓各模型的思考設定、解析度設定先被學起來並記住。
   * @param {{apiKey:string, models:string[], images:{b64:string,digits:string,mime?:string}[], resolution?:string}} o
   * @returns {Promise<{model,runs,answered,correct,medianMs,minMs,maxMs,error}[]>}
   */
  async function benchmark(o) {
    const results = [];
    await transport({ url: GEMINI_ORIGIN, method: 'HEAD', headers: {}, timeoutMs: 5000 }).catch(() => {});
    for (const m of o.models) {
      const model = normalizeModel(m);
      const times = [];
      let correct = 0;
      let error = null;
      let fatal = false;
      for (const img of o.images) {
        const r = await solve({
          apiKey: o.apiKey,
          model,
          imageB64: img.b64,
          mimeType: img.mime || 'image/png',
          expectedLen: img.digits.length,
          resolution: o.resolution,
          hedge: false,
        });
        if (r.ok) {
          times.push(r.ms);
          if (r.digits === img.digits) correct++;
        } else {
          error = r.message;
          if (r.code === 'bad-key' || r.code === 'no-key' || r.code === 'bad-model') {
            fatal = r.code !== 'bad-model';
            break;
          }
        }
      }
      results.push({
        model,
        runs: o.images.length,
        answered: times.length,
        correct,
        medianMs: median(times),
        minMs: times.length ? Math.min.apply(null, times) : 0,
        maxMs: times.length ? Math.max.apply(null, times) : 0,
        error,
      });
      if (fatal) break;
    }
    return results;
  }

  return { solve, warmup, benchmark };
}

/*
 * 自我測試用：畫一張「我們自己產生」的 6 位數字假驗證碼，用來確認 API key / 模型 / 連線可用。
 * 不會碰學校的驗證碼，也不會呼叫學校的伺服器。
 */
function renderTestImage(len) {
  const n = len || 6;
  let digits = '';
  for (let i = 0; i < n; i++) digits += Math.floor(Math.random() * 10);

  const W = 20 * n;
  const H = 44;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#f4f6fb';
  ctx.fillRect(0, 0, W, H);
  ctx.font = 'bold 28px Arial, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#1b3a8a';
  for (let i = 0; i < n; i++) {
    ctx.save();
    ctx.translate(8 + i * 19, 23);
    ctx.rotate((Math.random() - 0.5) * 0.35);
    ctx.fillText(digits[i], 0, 0);
    ctx.restore();
  }
  ctx.fillStyle = 'rgba(60, 90, 200, 0.45)';
  for (let i = 0; i < 160; i++) ctx.fillRect(Math.random() * W, Math.random() * H, 1.5, 1.5);

  const url = c.toDataURL('image/png');
  return { digits, b64: url.slice(url.indexOf(',') + 1) };
}

// 把實測結果排成一行一個模型的文字（設定頁與 userscript 面板共用）；回傳 { text, best }
function formatBenchmark(results) {
  const fmt = (ms) => (ms / 1000).toFixed(1) + ' 秒';
  const lines = results.map((r) => {
    if (!r.answered) return r.model + '：不可用（' + (r.error || '沒有回應') + '）';
    return (
      r.model + '：中位數 ' + fmt(r.medianMs) + '（' + fmt(r.minMs) + '～' + fmt(r.maxMs) + '），答對 ' + r.correct + '/' + r.runs
    );
  });
  // 最佳 = 全部答對裡中位數最快的
  const good = results.filter((r) => r.answered === r.runs && r.correct === r.runs);
  good.sort((a, b) => a.medianMs - b.medianMs);
  return { text: lines.join('\n'), best: good.length ? good[0].model : null };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    createGeminiClient, classifyHttpError, normalizeDigits, normalizeModel, normalizeResolution, buildPrompt,
    formatBenchmark, DEFAULT_MODEL, LEGACY_MODELS, THINKING_VARIANTS, GEMINI_ENDPOINT, GEMINI_ORIGIN,
    DEFAULT_RESOLUTION,
  };
}

/*
 * 擴充功能背景程式：唯一會碰 API key、也是唯一會連到 Gemini 的地方。
 * content script（跑在學校網頁裡）只負責傳圖片過來，拿不到 key。
 */

const extApi = globalThis.browser || globalThis.chrome;

async function fetchTransport({ url, method, headers, body, timeoutMs }) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(url, { method: method || 'POST', headers, body, signal: ctrl.signal });
    return { status: r.status, text: method === 'HEAD' ? '' : await r.text() };
  } catch (e) {
    const err = new Error(e && e.message ? e.message : 'network');
    err.code = e && e.name === 'AbortError' ? 'timeout' : 'network';
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

// 「這個模型要用哪種寫法關思考」存在 storage.local：背景程式被瀏覽器休眠再喚醒後，不必重新試錯
const geminiClient = createGeminiClient(fetchTransport, {
  load: async () => (await extApi.storage.local.get({ thinkingCaps: {} })).thinkingCaps,
  save: (caps) => extApi.storage.local.set({ thinkingCaps: caps }),
});

const MAX_IMAGE_B64_LEN = 3 * 1024 * 1024; // 驗證碼只有幾 KB，超過這個大小一定不對

async function handleSolve(msg) {
  const image = msg.image;
  if (typeof image !== 'string' || !image || image.length > MAX_IMAGE_B64_LEN || !/^[A-Za-z0-9+/=]+$/.test(image)) {
    return { ok: false, code: 'internal', message: '圖片資料不正確。' };
  }
  const expectedLen = Number.isInteger(msg.expectedLen) && msg.expectedLen >= 1 && msg.expectedLen <= 10 ? msg.expectedLen : 6;
  const mimeType = msg.mime === 'image/jpeg' ? 'image/jpeg' : 'image/png';

  const s = await extApi.storage.local.get({ apiKey: '', model: DEFAULT_MODEL, resolution: DEFAULT_RESOLUTION, geminiAssist: true });
  // 每次都重新讀設定：登入頁開著時才在設定裡關掉「AI 辨識」，下一張圖也不會送出去
  if (s.geminiAssist === false) return { ok: false, code: 'assist-off', message: '已關閉 AI 辨識。' };

  return geminiClient.solve({
    apiKey: s.apiKey, model: s.model, imageB64: image, mimeType, expectedLen, resolution: s.resolution,
  });
}

async function handleWarmup() {
  const s = await extApi.storage.local.get({ apiKey: '', geminiAssist: true });
  if (s.apiKey && s.geminiAssist !== false) geminiClient.warmup();
}

extApi.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg.type !== 'string') return false;
  if (sender && sender.id && sender.id !== extApi.runtime.id) return false; // 只理會自己的擴充功能

  if (msg.type === 'iclass:solve') {
    handleSolve(msg).then(sendResponse, (e) =>
      sendResponse({ ok: false, code: 'internal', message: String((e && e.message) || e) })
    );
    return true; // 非同步回應
  }

  if (msg.type === 'iclass:warmup') {
    handleWarmup().catch(() => {});
    sendResponse({ ok: true });
    return false;
  }

  if (msg.type === 'iclass:open-options') {
    try {
      extApi.runtime.openOptionsPage();
      sendResponse({ ok: true });
    } catch (_) {
      sendResponse({ ok: false });
    }
    return false;
  }

  return false;
});

})();
