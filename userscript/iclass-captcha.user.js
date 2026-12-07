// ==UserScript==
// @name         北護大 iClass 驗證碼自動填入（Gemini）
// @namespace    https://github.com/local/iclass-captcha-gemini
// @version      1.1
// @description  在北護大 iClass 登入頁自動填入 6 位數驗證碼：本機辨識，從你每次成功登入（或 Gemini）學習，學會後圖片一出現就直接填；可設成純本機、完全不連網。不處理帳號與密碼。
// @match        https://iclass.ntunhs.edu.tw/*
// @run-at       document-start
// @noframes
// @grant        GM.getValue
// @grant        GM.setValue
// @grant        GM.xmlHttpRequest
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        GM_xmlhttpRequest
// @connect      generativelanguage.googleapis.com
// ==/UserScript==

(function () {
'use strict';
const BUILD_VERSION = "1.1";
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

/* research/cnn/recognizer.js — GENERATED by research/cnn/build.mjs from core.js + rec-body.js + pretrained weights.
 * Pretrained weights: ckpt-L1-ema.bin (synthetic data from research/cnn/gen.mjs only; see README.md). Do not edit by hand. */
/*
 * cnn/core.js — shared pieces of the tiny-CNN captcha recognizer (classic script, no Node APIs).
 * Used by recognizer.js (browser) and by the offline training scripts (Node).
 *
 * Pipeline: gray -> local-background "ink" map -> resize to height 32 -> fully-convolutional CNN
 *           -> per-column (stride 4 px) class scores {0..9, background} -> DP picks n columns.
 */
var CNN_ARCH = { H: 32, c1: 8, c2: 16, c3: 32, emb: 64, ncls: 11, kh4: 4, kw4: 3 };

function cnnLayerShapes(a) {
  return [
    { name: 'c1', co: a.c1, fanIn: 1 * 9 },
    { name: 'c2', co: a.c2, fanIn: a.c1 * 9 },
    { name: 'c3', co: a.c3, fanIn: a.c2 * 9 },
    { name: 'c4', co: a.emb, fanIn: a.c3 * a.kh4 * a.kw4 },
    { name: 'c5', co: a.ncls, fanIn: a.emb },
  ];
}

/* ---------------- preprocessing ---------------- */

// ink = |gray - local background| (background = median of a sliding block of columns, full height),
// scaled by the 97th percentile, then resized to height H with area averaging.
function cnnPreprocess(gray, w, h, H) {
  H = H || CNN_ARCH.H;
  var bw = Math.max(4, Math.round(h * 0.5));
  var nb = Math.max(1, Math.ceil(w / bw));
  var hist = new Int32Array(nb * 256);
  var x, y, i, b, k;
  for (y = 0; y < h; y++) {
    for (x = 0; x < w; x++) {
      var v = gray[y * w + x];
      v = v < 0 ? 0 : v > 255 ? 255 : v | 0;
      hist[((x / bw) | 0) * 256 + v]++;
    }
  }
  var med = new Float32Array(nb);
  var acc = new Int32Array(256);
  for (b = 0; b < nb; b++) {
    acc.fill(0);
    var tot = 0;
    for (var bb = Math.max(0, b - 1); bb <= Math.min(nb - 1, b + 1); bb++) {
      for (k = 0; k < 256; k++) acc[k] += hist[bb * 256 + k];
    }
    for (k = 0; k < 256; k++) tot += acc[k];
    var half = tot / 2, c = 0;
    for (k = 0; k < 256; k++) { c += acc[k]; if (c >= half) break; }
    med[b] = k;
  }
  var bgCol = new Float32Array(w);
  for (x = 0; x < w; x++) {
    var fb = (x + 0.5) / bw - 0.5;
    var b0 = Math.floor(fb), t = fb - b0;
    if (b0 < 0) { b0 = 0; t = 0; }
    if (b0 >= nb - 1) { b0 = nb - 1; t = 0; }
    bgCol[x] = b0 + 1 < nb ? med[b0] * (1 - t) + med[b0 + 1] * t : med[b0];
  }
  var ink = new Float32Array(w * h);
  var ih = new Int32Array(256);
  for (y = 0; y < h; y++) {
    for (x = 0; x < w; x++) {
      var d = Math.abs(gray[y * w + x] - bgCol[x]);
      ink[y * w + x] = d;
      ih[d > 255 ? 255 : d | 0]++;
    }
  }
  var target = w * h * 0.97, cc = 0, p97 = 255;
  for (k = 0; k < 256; k++) { cc += ih[k]; if (cc >= target) { p97 = k + 1; break; } }
  var sc = 1 / Math.max(20, p97);
  for (i = 0; i < ink.length; i++) { var q = ink[i] * sc; ink[i] = q > 1 ? 1 : q; }
  var W = Math.max(16, Math.min(256, Math.round((w * H) / h)));
  var tmp = cnnResizeAxis(ink, w, h, W, true);
  var out = cnnResizeAxis(tmp, W, h, H, false);
  return { x: out, W: W, H: H, sx: W / w, sy: H / h };
}

// resize along x (alongX) or y; area averaging when shrinking, linear when enlarging
function cnnResizeAxis(src, w, h, nOut, alongX) {
  var nIn = alongX ? w : h;
  var outW = alongX ? nOut : w, outH = alongX ? h : nOut;
  var out = new Float32Array(outW * outH);
  var f = nIn / nOut;
  for (var o = 0; o < nOut; o++) {
    var idx = [], wt = [];
    if (f > 1) {
      var a = o * f, b = (o + 1) * f;
      for (var s = Math.floor(a); s < Math.ceil(b) && s < nIn; s++) {
        var ov = Math.min(b, s + 1) - Math.max(a, s);
        if (ov > 0) { idx.push(s); wt.push(ov / f); }
      }
    } else {
      var c = (o + 0.5) * f - 0.5;
      var s0 = Math.floor(c), tt = c - s0;
      if (s0 < 0) { s0 = 0; tt = 0; }
      if (s0 >= nIn - 1) { s0 = nIn - 1; tt = 0; }
      idx.push(s0); wt.push(1 - tt);
      if (tt > 0) { idx.push(s0 + 1); wt.push(tt); }
    }
    for (var r = 0; r < (alongX ? h : w); r++) {
      var sum = 0;
      for (var m = 0; m < idx.length; m++) sum += wt[m] * (alongX ? src[r * w + idx[m]] : src[idx[m] * w + r]);
      if (alongX) out[r * outW + o] = sum; else out[o * outW + r] = sum;
    }
  }
  return out;
}

/* ---------------- network forward ---------------- */

function cnnConv3(inp, C, H, W, wts, wo, bias, bo, CO, out) {
  var HW = H * W;
  for (var co = 0; co < CO; co++) {
    var ob = co * HW;
    var bv = bias[bo + co];
    for (var p = 0; p < HW; p++) out[ob + p] = bv;
    for (var ci = 0; ci < C; ci++) {
      var ib = ci * HW;
      var wb = wo + (co * C + ci) * 9;
      for (var ky = 0; ky < 3; ky++) {
        var dy = ky - 1;
        var y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H - 1 : H;
        for (var kx = 0; kx < 3; kx++) {
          var wv = wts[wb + ky * 3 + kx];
          if (wv === 0) continue;
          var dx = kx - 1;
          var x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W - 1 : W;
          for (var y = y0; y < y1; y++) {
            var orow = ob + y * W, irow = ib + (y + dy) * W + dx;
            for (var x = x0; x < x1; x++) out[orow + x] += wv * inp[irow + x];
          }
        }
      }
    }
  }
}

function cnnRelu(a, n) { for (var i = 0; i < n; i++) if (a[i] < 0) a[i] = 0; }

// 2x2 (or 2x1 when px=1) max pool; floor sizes
function cnnPool(inp, C, H, W, py, px, out) {
  var Ho = (H / py) | 0, Wo = (W / px) | 0;
  for (var c = 0; c < C; c++) {
    for (var y = 0; y < Ho; y++) {
      for (var x = 0; x < Wo; x++) {
        var m = -Infinity;
        for (var a = 0; a < py; a++) for (var b = 0; b < px; b++) {
          var v = inp[c * H * W + (y * py + a) * W + x * px + b];
          if (v > m) m = v;
        }
        out[c * Ho * Wo + y * Wo + x] = m;
      }
    }
  }
  return [Ho, Wo];
}

// im2col for 3x3 same-padding conv: X[pos][ci*9+ky*3+kx]
function cnnIm2col3(inp, C, H, W, X) {
  var F = C * 9, HW = H * W;
  for (var y = 0; y < H; y++) {
    for (var x = 0; x < W; x++) {
      var base = (y * W + x) * F;
      for (var ci = 0; ci < C; ci++) {
        var ib = ci * HW, o = base + ci * 9;
        for (var ky = 0; ky < 3; ky++) {
          var yy = y + ky - 1;
          for (var kx = 0; kx < 3; kx++) {
            var xx = x + kx - 1;
            X[o + ky * 3 + kx] = yy >= 0 && yy < H && xx >= 0 && xx < W ? inp[ib + yy * W + xx] : 0;
          }
        }
      }
    }
  }
}

// out[co*NP + p] = act(b[co] + sum_f Wt[co*F+f] * X[p*F+f])   (or out[p*CO+co] when rowMajor)
// blocked 2 positions x 4 output channels (about 2x faster than the naive loop in V8)
function cnnMatmulRelu(X, NP, F, Wt, b, CO, out, rowMajor, relu) {
  var p = 0, co, f, v;
  var CO4 = CO - (CO % 4);
  for (; p < NP; p += 2) {
    var two = p + 1 < NP;
    var xa = p * F, xb = two ? xa + F : xa;
    for (co = 0; co < CO4; co += 4) {
      var w0 = co * F, w1 = w0 + F, w2 = w1 + F, w3 = w2 + F;
      var a0 = 0, a1 = 0, a2 = 0, a3 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      for (f = 0; f < F; f++) {
        var u = X[xa + f], q = X[xb + f];
        var k0 = Wt[w0 + f], k1 = Wt[w1 + f], k2 = Wt[w2 + f], k3 = Wt[w3 + f];
        a0 += k0 * u; a1 += k1 * u; a2 += k2 * u; a3 += k3 * u;
        c0 += k0 * q; c1 += k1 * q; c2 += k2 * q; c3 += k3 * q;
      }
      cnnPut(out, rowMajor, NP, CO, p, co, b[co] + a0, relu); cnnPut(out, rowMajor, NP, CO, p, co + 1, b[co + 1] + a1, relu);
      cnnPut(out, rowMajor, NP, CO, p, co + 2, b[co + 2] + a2, relu); cnnPut(out, rowMajor, NP, CO, p, co + 3, b[co + 3] + a3, relu);
      if (two) {
        cnnPut(out, rowMajor, NP, CO, p + 1, co, b[co] + c0, relu); cnnPut(out, rowMajor, NP, CO, p + 1, co + 1, b[co + 1] + c1, relu);
        cnnPut(out, rowMajor, NP, CO, p + 1, co + 2, b[co + 2] + c2, relu); cnnPut(out, rowMajor, NP, CO, p + 1, co + 3, b[co + 3] + c3, relu);
      }
    }
    for (; co < CO; co++) {
      var wb = co * F, s0 = 0, s1 = 0;
      for (f = 0; f < F; f++) { s0 += Wt[wb + f] * X[xa + f]; s1 += Wt[wb + f] * X[xb + f]; }
      cnnPut(out, rowMajor, NP, CO, p, co, b[co] + s0, relu);
      if (two) cnnPut(out, rowMajor, NP, CO, p + 1, co, b[co] + s1, relu);
    }
  }
}
function cnnPut(out, rowMajor, NP, CO, p, co, v, relu) {
  if (relu && v < 0) v = 0;
  if (rowMajor) out[p * CO + co] = v; else out[co * NP + p] = v;
}

// first layer (1 input channel): all output channels per pixel, ReLU fused
function cnnConv1(x, H, W, Wt, b, CO, out) {
  var HW = H * W;
  for (var y = 0; y < H; y++) {
    for (var xx = 0; xx < W; xx++) {
      var n0 = 0, n1 = 0, n2 = 0, n3 = 0, n4 = x[y * W + xx], n5 = 0, n6 = 0, n7 = 0, n8 = 0;
      var l = xx > 0, r = xx + 1 < W, t = y > 0, d = y + 1 < H;
      if (t) { var rt = (y - 1) * W + xx; n1 = x[rt]; if (l) n0 = x[rt - 1]; if (r) n2 = x[rt + 1]; }
      var rc = y * W + xx; if (l) n3 = x[rc - 1]; if (r) n5 = x[rc + 1];
      if (d) { var rd = (y + 1) * W + xx; n7 = x[rd]; if (l) n6 = x[rd - 1]; if (r) n8 = x[rd + 1]; }
      for (var co = 0; co < CO; co++) {
        var o = co * 9;
        var v = b[co] + Wt[o] * n0 + Wt[o + 1] * n1 + Wt[o + 2] * n2 + Wt[o + 3] * n3 + Wt[o + 4] * n4 + Wt[o + 5] * n5 + Wt[o + 6] * n6 + Wt[o + 7] * n7 + Wt[o + 8] * n8;
        out[co * HW + rc] = v > 0 ? v : 0;
      }
    }
  }
}

// 2x2 max pool (floor sizes)
function cnnPool22(inp, C, H, W, out) {
  var Ho = H >> 1, Wo = W >> 1;
  for (var c = 0; c < C; c++) {
    var ib = c * H * W, ob = c * Ho * Wo;
    for (var y = 0; y < Ho; y++) {
      var r0 = ib + 2 * y * W, r1 = r0 + W, o = ob + y * Wo;
      for (var x = 0; x < Wo; x++) {
        var a = inp[r0 + 2 * x], bb = inp[r0 + 2 * x + 1], cc = inp[r1 + 2 * x], dd = inp[r1 + 2 * x + 1];
        var m = a; if (bb > m) m = bb; if (cc > m) m = cc; if (dd > m) m = dd;
        out[o + x] = m;
      }
    }
  }
}

var cnnBufCache = {};
function cnnBuf(name, n) {
  var b = cnnBufCache[name];
  if (!b || b.length < n) { b = new Float32Array(Math.max(n, 1024)); cnnBufCache[name] = b; }
  return b;
}

// params: { c1: {w, b}, ... } with Float32Array weights laid out [co][fanIn]
// returns { J, emb (J x E: emb[j*E+e]), logits (J x ncls) }. keep=true also returns activations (fresh arrays).
function cnnForward(P, x, W, A, keep) {
  A = A || CNN_ARCH;
  var H = A.H;
  // activation buffers are reused between calls (valid until the next cnnForward call)
  var buf = function (name, n) { return cnnBuf(name, n).subarray(0, n); };
  var a1 = buf('a1', A.c1 * H * W);
  cnnConv1(x, H, W, P.c1.w, P.c1.b, A.c1, a1);
  var H1 = H >> 1, W1 = W >> 1;
  var p1 = buf('p1', A.c1 * H1 * W1);
  cnnPool22(a1, A.c1, H, W, p1);
  var X2 = buf('X2', H1 * W1 * A.c1 * 9);
  cnnIm2col3(p1, A.c1, H1, W1, X2);
  var a2 = buf('a2', A.c2 * H1 * W1);
  cnnMatmulRelu(X2, H1 * W1, A.c1 * 9, P.c2.w, P.c2.b, A.c2, a2, false, true);
  var H2 = H1 >> 1, W2 = W1 >> 1;
  var p2 = buf('p2', A.c2 * H2 * W2);
  cnnPool22(a2, A.c2, H1, W1, p2);
  var X3 = buf('X3', H2 * W2 * A.c2 * 9);
  cnnIm2col3(p2, A.c2, H2, W2, X3);
  var a3 = buf('a3', A.c3 * H2 * W2);
  cnnMatmulRelu(X3, H2 * W2, A.c2 * 9, P.c3.w, P.c3.b, A.c3, a3, false, true);
  var H3 = H2 >> 1;
  var p3 = buf('p3', A.c3 * H3 * W2);
  cnnPool(a3, A.c3, H2, W2, 2, 1, p3);
  // c4: kernel (H3 rows) x (kw4 cols), same padding along x -> im2col X4[j][(c*H3+r)*KW+kx]
  var J = W2, E = A.emb, KW = A.kw4, half = (KW - 1) >> 1, C3 = A.c3;
  var fan4 = C3 * H3 * KW;
  var X4 = buf('X4', J * fan4);
  for (var j = 0; j < J; j++) {
    for (var c = 0; c < C3; c++) {
      for (var r = 0; r < H3; r++) {
        var rowBase = (c * H3 + r) * J, ob = j * fan4 + (c * H3 + r) * KW;
        for (var kx = 0; kx < KW; kx++) {
          var xx = j + kx - half;
          X4[ob + kx] = xx >= 0 && xx < J ? p3[rowBase + xx] : 0;
        }
      }
    }
  }
  var emb = new Float32Array(J * E);
  cnnMatmulRelu(X4, J, fan4, P.c4.w, P.c4.b, E, emb, true, true);
  var NC = A.ncls;
  var logits = new Float32Array(J * NC);
  cnnMatmulRelu(emb, J, E, P.c5.w, P.c5.b, NC, logits, true, false);
  var res = { J: J, emb: emb, logits: logits };
  if (keep) { res.a1 = a1; res.p1 = p1; res.a2 = a2; res.p2 = p2; res.a3 = a3; res.p3 = p3; res.X2 = X2; res.X3 = X3; res.X4 = X4; res.dims = { H: H, W: W, H1: H1, W1: W1, H2: H2, W2: W2, H3: H3 }; }
  return res;
}

function cnnLogSoftmaxRows(z, J, NC) {
  var out = new Float32Array(J * NC);
  for (var j = 0; j < J; j++) {
    var m = -Infinity, k;
    for (k = 0; k < NC; k++) if (z[j * NC + k] > m) m = z[j * NC + k];
    var s = 0;
    for (k = 0; k < NC; k++) s += Math.exp(z[j * NC + k] - m);
    var l = m + Math.log(s);
    for (k = 0; k < NC; k++) out[j * NC + k] = z[j * NC + k] - l;
  }
  return out;
}

/* ---------------- decoding ---------------- */

// choose n columns j1<...<jn (gap in [gmin, gmax]) maximizing sum of score(i, j)
// score: function(i, j) or a Float32Array (J) used for all i
function cnnDP(J, n, gmin, gmax, score) {
  var NEG = -1e30;
  var best = new Float64Array(n * J).fill(NEG);
  var from = new Int32Array(n * J).fill(-1);
  var i, j, jp;
  for (j = 0; j < J; j++) best[j] = score(0, j);
  for (i = 1; i < n; i++) {
    for (j = 0; j < J; j++) {
      var bv = NEG, bj = -1;
      var lo = Math.max(0, j - gmax), hi = j - gmin;
      for (jp = lo; jp <= hi; jp++) {
        var v = best[(i - 1) * J + jp];
        if (v > bv) { bv = v; bj = jp; }
      }
      if (bj >= 0) { best[i * J + j] = bv + score(i, j); from[i * J + j] = bj; }
    }
  }
  var bestEnd = -1, bestVal = NEG;
  for (j = 0; j < J; j++) if (best[(n - 1) * J + j] > bestVal) { bestVal = best[(n - 1) * J + j]; bestEnd = j; }
  if (bestEnd < 0) return null;
  var pos = new Array(n);
  pos[n - 1] = bestEnd;
  for (i = n - 1; i > 0; i--) pos[i - 1] = from[i * J + pos[i]];
  return { pos: pos, score: bestVal };
}

/* ---------------- weight (de)serialization ---------------- */

function cnnB64ToBytes(b64) {
  var s = atob(b64);
  var out = new Uint8Array(s.length);
  for (var i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}
function cnnBytesToB64(bytes) {
  var s = '';
  for (var i = 0; i < bytes.length; i += 8192) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  return btoa(s);
}

// int8 weights with a per-output-channel float32 scale; float32 biases
function cnnPackParams(P, A) {
  var shapes = cnnLayerShapes(A || CNN_ARCH);
  var size = 0, li;
  for (li = 0; li < shapes.length; li++) size += shapes[li].co * 4 * 2 + shapes[li].co * shapes[li].fanIn;
  var buf = new ArrayBuffer(size), dv = new DataView(buf), off = 0;
  for (li = 0; li < shapes.length; li++) {
    var sh = shapes[li], L = P[sh.name];
    for (var co = 0; co < sh.co; co++) {
      var m = 0;
      for (var f = 0; f < sh.fanIn; f++) m = Math.max(m, Math.abs(L.w[co * sh.fanIn + f]));
      var scale = m / 127 || 1e-8;
      dv.setFloat32(off, scale, true); off += 4;
      dv.setFloat32(off, L.b[co], true); off += 4;
      for (f = 0; f < sh.fanIn; f++) { dv.setInt8(off, Math.round(L.w[co * sh.fanIn + f] / scale)); off++; }
    }
  }
  return cnnBytesToB64(new Uint8Array(buf));
}

function cnnUnpackParams(b64, A) {
  var shapes = cnnLayerShapes(A || CNN_ARCH);
  var bytes = cnnB64ToBytes(b64);
  var dv = new DataView(bytes.buffer), off = 0, P = {};
  for (var li = 0; li < shapes.length; li++) {
    var sh = shapes[li];
    var w = new Float32Array(sh.co * sh.fanIn), b = new Float32Array(sh.co);
    for (var co = 0; co < sh.co; co++) {
      var scale = dv.getFloat32(off, true); off += 4;
      b[co] = dv.getFloat32(off, true); off += 4;
      for (var f = 0; f < sh.fanIn; f++) { w[co * sh.fanIn + f] = dv.getInt8(off) * scale; off++; }
    }
    P[sh.name] = { w: w, b: b };
  }
  return P;
}


/* pretrained backbone + head, int8 per-channel (86 KB base64) */
var CNN_PRETRAINED = { arch: {"H":32,"c1":8,"c2":16,"c3":48,"emb":96,"ncls":11,"kh4":4,"kw4":3},
  b64: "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" };
/*
 * cnn/rec-body.js — on-device part of the tiny-CNN recognizer (classic script; concatenated after core.js
 * and the pretrained-weights constant CNN_PRETRAINED by build.mjs).
 *
 * v3 "fine-tune": every layer (c1..c5, about 65K weights) is trained on the user's own captchas, starting from the
 * weights pretrained on synthetic digits. Nothing leaves the device.
 * (Measured on hard synthetic styles, research/cnn/ft-eval.mjs: adapting only the head barely moved digit accuracy;
 * training all layers kept improving as answers accumulated. Synthetic only — no real captchas were used.)
 *
 *   learn(gray, w, h, label):  records the prediction made BEFORE training on this captcha (score, right or wrong).
 *                              These "prequential" records are honest (the model had never seen the captcha) and
 *                              decide the confidence threshold. Training itself happens in trainSteps().
 *   trainSteps(items, nNew):   incremental training after new answers: a few small batches, each mixing the newest
 *                              captchas with random older ones (replay), with augmentation (shifts, contrast) and an
 *                              L2 pull toward the pretrained weights. Labels are placed on output columns by forced
 *                              alignment (DP) with the current model.
 *   replaySteps(items, from, count):  rebuild from the pretrained weights (new engine version, import): replays the
 *                              stored captchas in order as if they were answered again — read captcha i first (honest
 *                              calibration record), then train on it with replay of 0..i. Done in chunks; the caller
 *                              saves after every chunk, so leaving the page never loses the progress.
 *   predict():                 forward + DP over columns; confident = score >= calibrated threshold.
 *
 * items: sample-store records { w, h, g: base64 gray bytes, l: label } in chronological order (newest last).
 * Every job is split into small steps (job.step(budgetMs) -> finished?), so a page never freezes.
 */
var CNN_CFG = {
  layers: ['c1', 'c2', 'c3', 'c4', 'c5'], // trained on the device
  lr: 2e-3, // Adam
  beta1: 0.9,
  beta2: 0.999,
  l2sp: 0, // L2 pull toward the pretrained weights (in the gradient); off: it slowed adaptation without helping
  batch: 8, // captchas per update
  newPerBatch: 3, // newest captchas put into each batch of an incremental job
  updatesPerNew: 3, // updates of an incremental job per new captcha
  minUpdates: 3,
  maxUpdates: 12,
  replayUpdatesPerItem: 2, // rebuild: updates per replayed captcha
  bgWeight: 0.5,
  shiftX: 2, // augmentation (pixels of the height-32 image)
  shiftY: 1,
  gain: 0.2,
  gminDefault: 2,
  learnGaps: true,
  calibWindow: 40, // only the latest prequential records: training raises the scores, so old records would make the
                   // threshold too lenient (window 150: 98% right when "sure"; 40: 100%, synthetic test, 3 seeds)
  calibMinN: 12,
  calibMaxErr: 0.05, // allowed Wilson upper bound of the error rate among confident predictions (the brain adds its own 95% check)
  calibZ: 1.0,
  cacheMax: 4000, // preprocessed captchas kept in memory
};

function cnnSoftmaxRow(z, off, NC, out) {
  var m = -Infinity, k;
  for (k = 0; k < NC; k++) if (z[off + k] > m) m = z[off + k];
  var s = 0;
  for (k = 0; k < NC; k++) { out[k] = Math.exp(z[off + k] - m); s += out[k]; }
  for (k = 0; k < NC; k++) out[k] /= s;
}

/* ---- float16 storage of the trained weights (half the size of float32, plenty of precision) ---- */
var cnnF32 = new Float32Array(1), cnnU32 = new Uint32Array(cnnF32.buffer);
function cnnToHalf(v) {
  cnnF32[0] = v;
  var x = cnnU32[0], sign = (x >>> 16) & 0x8000, exp = (x >>> 23) & 0xff, mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  var e = exp - 112;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant = (mant | 0x800000) >> (1 - e);
    return sign | ((mant + 0x1000) >> 13);
  }
  return (sign | (e << 10) | (mant >> 13)) + ((mant >> 12) & 1);
}
function cnnFromHalf(h) {
  var s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 5.960464477539063e-8;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * Math.pow(2, e - 15);
}
function cnnHalfB64(arr) {
  var b = new Uint8Array(arr.length * 2);
  for (var i = 0; i < arr.length; i++) { var h = cnnToHalf(arr[i]); b[2 * i] = h & 255; b[2 * i + 1] = h >> 8; }
  return cnnBytesToB64(b);
}
function cnnHalfFromB64(b64, n) {
  var b = cnnB64ToBytes(b64);
  if (b.length !== n * 2) return null;
  var out = new Float32Array(n);
  for (var i = 0; i < n; i++) out[i] = cnnFromHalf(b[2 * i] | (b[2 * i + 1] << 8));
  return out;
}

/* ---- backward pass (stops below the lowest trained layer) ---- */
// dW[co*F+f] += sum_p dOut[co,p] * X[p*F+f]   (dOut row-major p*CO+co, or channel-major co*NP+p)
function cnnGradW(dOut, X, NP, F, CO, dW, dB, rowMajor) {
  for (var co = 0; co < CO; co++) {
    var wb = co * F, sb = 0;
    for (var p = 0; p < NP; p++) {
      var d = rowMajor ? dOut[p * CO + co] : dOut[co * NP + p];
      if (d === 0) continue;
      sb += d;
      var xb = p * F;
      for (var f = 0; f < F; f++) dW[wb + f] += d * X[xb + f];
    }
    dB[co] += sb;
  }
}
// dX[p*F+f] = sum_co dOut[co,p] * Wt[co*F+f]
function cnnGradX(dOut, Wt, NP, F, CO, dX, rowMajor) {
  for (var p = 0; p < NP; p++) {
    var xb = p * F;
    for (var co = 0; co < CO; co++) {
      var d = rowMajor ? dOut[p * CO + co] : dOut[co * NP + p];
      if (d === 0) continue;
      var wb = co * F;
      for (var f = 0; f < F; f++) dX[xb + f] += d * Wt[wb + f];
    }
  }
}
var cnnBackBufs = {};
function cnnZeros(name, n) {
  var b = cnnBackBufs[name];
  if (!b || b.length < n) { b = new Float32Array(Math.max(n, 1024)); cnnBackBufs[name] = b; }
  var v = b.subarray(0, n);
  v.fill(0);
  return v;
}
// 3x3 im2col transpose: dX (H*W x C*9) -> dIn (C x H x W)
function cnnCol2im3(dX, C, H, W, dIn) {
  var F = C * 9, HW = H * W;
  for (var y = 0; y < H; y++) for (var x = 0; x < W; x++) {
    var base = (y * W + x) * F;
    for (var ci = 0; ci < C; ci++) {
      var ib = ci * HW, o = base + ci * 9;
      for (var ky = 0; ky < 3; ky++) {
        var yy = y + ky - 1;
        if (yy < 0 || yy >= H) continue;
        for (var kx = 0; kx < 3; kx++) {
          var xx = x + kx - 1;
          if (xx >= 0 && xx < W) dIn[ib + yy * W + xx] += dX[o + ky * 3 + kx];
        }
      }
    }
  }
}
// 2x2 max-pool back (to the max of each window), then ReLU mask
function cnnPool22Back(a, C, H, W, dOut, dIn) {
  var Ho = H >> 1, Wo = W >> 1;
  for (var c = 0; c < C; c++) {
    var ib = c * H * W, ob = c * Ho * Wo;
    for (var y = 0; y < Ho; y++) {
      var r0 = ib + 2 * y * W, r1 = r0 + W;
      for (var x = 0; x < Wo; x++) {
        var i0 = r0 + 2 * x, mi = i0, m = a[i0];
        if (a[i0 + 1] > m) { m = a[i0 + 1]; mi = i0 + 1; }
        if (a[r1 + 2 * x] > m) { m = a[r1 + 2 * x]; mi = r1 + 2 * x; }
        if (a[r1 + 2 * x + 1] > m) { mi = r1 + 2 * x + 1; }
        dIn[mi] += dOut[ob + y * Wo + x];
      }
    }
  }
  for (var i = 0; i < C * H * W; i++) if (a[i] <= 0) dIn[i] = 0;
}
// first layer (1 input channel, 3x3, zero padding): weight gradient only
function cnnConv1Back(x, H, W, CO, dOut, dW, dB) {
  var HW = H * W;
  for (var co = 0; co < CO; co++) {
    var ob = co * HW, sb = 0, wb = co * 9;
    for (var p = 0; p < HW; p++) sb += dOut[ob + p];
    dB[co] += sb;
    for (var ky = 0; ky < 3; ky++) {
      var dy = ky - 1, y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H - 1 : H;
      for (var kx = 0; kx < 3; kx++) {
        var dx = kx - 1, x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W - 1 : W, g = 0;
        for (var y = y0; y < y1; y++) {
          var orow = ob + y * W, irow = (y + dy) * W + dx;
          for (var xx = x0; xx < x1; xx++) g += dOut[orow + xx] * x[irow + xx];
        }
        dW[wb + ky * 3 + kx] += g;
      }
    }
  }
}
// F = cnnForward(P, x, W, A, true); dZ = d loss / d logits (J x NC); G = gradient views like P (only trained layers)
function cnnBackwardTop(P, G, F, dZ, A, x) {
  var J = F.J, E = A.emb, NC = A.ncls, KW = A.kw4, half = (KW - 1) >> 1, C3 = A.c3;
  var H2 = F.dims.H2, W2 = F.dims.W2, H3 = F.dims.H3, i, j, c, r, kx;
  cnnGradW(dZ, F.emb, J, E, NC, G.c5.w, G.c5.b, true);
  if (!G.c4) return;
  var dEmb = cnnZeros('dEmb', J * E);
  cnnGradX(dZ, P.c5.w, J, E, NC, dEmb, true);
  for (i = 0; i < dEmb.length; i++) if (F.emb[i] <= 0) dEmb[i] = 0;
  var fan4 = C3 * H3 * KW;
  cnnGradW(dEmb, F.X4, J, fan4, E, G.c4.w, G.c4.b, true);
  if (!G.c3) return;
  var dX4 = cnnZeros('dX4', J * fan4);
  cnnGradX(dEmb, P.c4.w, J, fan4, E, dX4, true);
  var dP3 = cnnZeros('dP3', C3 * H3 * W2);
  for (j = 0; j < J; j++) for (c = 0; c < C3; c++) for (r = 0; r < H3; r++) {
    var rowBase = (c * H3 + r) * J, ob = j * fan4 + (c * H3 + r) * KW;
    for (kx = 0; kx < KW; kx++) { var xx = j + kx - half; if (xx >= 0 && xx < J) dP3[rowBase + xx] += dX4[ob + kx]; }
  }
  // max-pool 2x1 back, then ReLU
  var a3 = F.a3, dA3 = cnnZeros('dA3', a3.length);
  for (c = 0; c < C3; c++) for (var py = 0; py < H3; py++) for (var px = 0; px < W2; px++) {
    var i0 = c * H2 * W2 + 2 * py * W2 + px, i1 = i0 + W2;
    dA3[a3[i1] > a3[i0] ? i1 : i0] += dP3[c * H3 * W2 + py * W2 + px];
  }
  for (i = 0; i < dA3.length; i++) if (a3[i] <= 0) dA3[i] = 0;
  var NP3 = H2 * W2, F3 = A.c2 * 9;
  cnnGradW(dA3, F.X3, NP3, F3, C3, G.c3.w, G.c3.b, false);
  if (!G.c2) return;
  var d = F.dims, dX3 = cnnZeros('dX3', NP3 * F3);
  cnnGradX(dA3, P.c3.w, NP3, F3, C3, dX3, false);
  var dP2 = cnnZeros('dP2', F.p2.length);
  cnnCol2im3(dX3, A.c2, H2, W2, dP2);
  var dA2 = cnnZeros('dA2', F.a2.length);
  cnnPool22Back(F.a2, A.c2, d.H1, d.W1, dP2, dA2);
  var NP2 = d.H1 * d.W1, F2 = A.c1 * 9;
  cnnGradW(dA2, F.X2, NP2, F2, A.c2, G.c2.w, G.c2.b, false);
  if (!G.c1) return;
  var dX2 = cnnZeros('dX2', NP2 * F2);
  cnnGradX(dA2, P.c2.w, NP2, F2, A.c2, dX2, false);
  var dP1 = cnnZeros('dP1', F.p1.length);
  cnnCol2im3(dX2, A.c1, d.H1, d.W1, dP1);
  var dA1 = cnnZeros('dA1', F.a1.length);
  cnnPool22Back(F.a1, A.c1, d.H, d.W, dP1, dA1);
  cnnConv1Back(x, d.H, d.W, A.c1, dA1, G.c1.w, G.c1.b);
}

function cnnRng(seed) {
  var a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    var t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createRecognizer(cfg) {
  cfg = cfg || {};
  var C = {};
  for (var key in CNN_CFG) C[key] = cfg[key] !== undefined ? cfg[key] : CNN_CFG[key];
  var nDefault = cfg.n || 6;
  var A = CNN_PRETRAINED.arch;
  var P = cnnUnpackParams(CNN_PRETRAINED.b64, A);
  var NC = A.ncls, BG = NC - 1;
  var LAYERS = C.layers.filter(function (n) { return P[n]; });
  var P0 = {}, G = {}, M1 = {}, M2 = {};
  LAYERS.forEach(function (n) {
    P0[n] = { w: Float32Array.from(P[n].w), b: Float32Array.from(P[n].b) };
    G[n] = { w: new Float32Array(P[n].w.length), b: new Float32Array(P[n].b.length) };
    M1[n] = { w: new Float32Array(P[n].w.length), b: new Float32Array(P[n].b.length) };
    M2[n] = { w: new Float32Array(P[n].w.length), b: new Float32Array(P[n].b.length) };
  });
  var tuned = false; // weights differ from the pretrained ones
  var adamT = 0;
  var learned = 0, trainedSteps = 0;
  var recs = []; // prequential: { s: score, ok }
  var threshold = Infinity;
  var gmin = C.gminDefault, gmax = 1e9, gaps = [];
  var cache = new Map(); // g -> { x: Float32Array, W, lab }
  var rnd = cnnRng(cfg.seed || 0x5eed);

  function analyze(gray, w, h) {
    var pre = cnnPreprocess(gray, w, h, A.H);
    var F = cnnForward(P, pre.x, pre.W, A, false);
    return { J: F.J, z: F.logits, lp: cnnLogSoftmaxRows(F.logits, F.J, NC) };
  }

  function gapLimits(J, n) {
    var g0 = Math.min(gmin, Math.max(1, Math.floor((J - 1) / Math.max(1, n - 1))));
    return [g0, Math.max(gmax, g0)];
  }

  // best reading: n columns (ordered, gaps within limits) maximizing the sum of best-digit log-probabilities
  function decode(an, n) {
    var J = an.J, lp = an.lp;
    var best = new Float32Array(J), arg = new Int8Array(J);
    for (var j = 0; j < J; j++) {
      var bd = 0;
      for (var k = 1; k < 10; k++) if (lp[j * NC + k] > lp[j * NC + bd]) bd = k;
      best[j] = lp[j * NC + bd];
      arg[j] = bd;
    }
    var g = gapLimits(J, n);
    var sc = function (i, j) { return best[j]; };
    var dp = cnnDP(J, n, g[0], g[1], sc) || cnnDP(J, n, 1, J, sc);
    if (!dp) return { digits: '', pos: [], score: -1e9 };
    var digits = '', minLogit = Infinity, pr = new Float32Array(NC);
    for (var i = 0; i < n; i++) {
      var jj = dp.pos[i];
      digits += arg[jj];
      cnnSoftmaxRow(an.z, jj * NC, NC, pr);
      var p = Math.min(1 - 1e-7, pr[arg[jj]]);
      var lg = Math.log(p / (1 - p));
      if (lg < minLogit) minLogit = lg;
    }
    // a strong digit peak that the DP did not use makes the reading ambiguous
    var leftover = 0;
    for (j = 0; j < J; j++) {
      var near = false;
      for (i = 0; i < n; i++) if (Math.abs(j - dp.pos[i]) < Math.max(1, g[0])) near = true;
      if (!near) { var pe = Math.exp(best[j]); if (pe > leftover) leftover = pe; }
    }
    var lo = Math.min(1 - 1e-7, leftover);
    var score = Math.min(minLogit, -Math.log(lo / (1 - lo) + 1e-12) + 2);
    return { digits: digits, pos: dp.pos, score: score };
  }

  function align(lp, J, lab) {
    var g = gapLimits(J, lab.length);
    var sc = function (i, j) { return lp[j * NC + lab[i]]; };
    var dp = cnnDP(J, lab.length, g[0], g[1], sc) || cnnDP(J, lab.length, 1, J, sc);
    return dp ? dp.pos : null;
  }

  function updateGaps() {
    if (gaps.length < 10 || !C.learnGaps) { gmin = C.gminDefault; gmax = 1e9; return; }
    var s = gaps.slice().sort(function (a, b) { return a - b; });
    var lo = s[Math.floor(s.length * 0.03)], hi = s[Math.floor(s.length * 0.97)];
    gmin = Math.max(1, Math.min(C.gminDefault, lo));
    gmax = hi + 2;
  }

  // threshold = lowest score t such that among records with score >= t the Wilson upper bound of the error rate
  // is <= calibMaxErr
  function thresholdFrom(list) {
    if (list.length < C.calibMinN) return Infinity;
    list = list.slice().sort(function (a, b) { return b.s - a.s; });
    var n = 0, err = 0, bestT = Infinity, z = C.calibZ, z2 = z * z;
    for (var i = 0; i < list.length; i++) {
      n++;
      if (!list[i].ok) err++;
      var ph = err / n;
      var upper = (ph + z2 / (2 * n) + z * Math.sqrt((ph * (1 - ph)) / n + z2 / (4 * n * n))) / (1 + z2 / n);
      if (n >= C.calibMinN && upper <= C.calibMaxErr && (i + 1 >= list.length || list[i + 1].s < list[i].s)) bestT = list[i].s;
    }
    return bestT;
  }
  function addRec(r) {
    r.s = Math.round(r.s * 100) / 100; // kept exactly as saved, so a reload gives the same threshold
    recs.push(r);
    if (recs.length > C.calibWindow) recs.splice(0, recs.length - C.calibWindow);
    threshold = thresholdFrom(recs);
  }

  function parseLabel(label) {
    var t = String(label), out = [];
    for (var i = 0; i < t.length; i++) { var c = t.charCodeAt(i) - 48; if (c < 0 || c > 9) return null; out.push(c); }
    return out;
  }

  // sample-store record -> preprocessed input (cached)
  function prep(it) {
    var hit = cache.get(it.g);
    if (hit) return hit;
    var lab = parseLabel(it.l);
    var w = it.w | 0, h = it.h | 0;
    var bytes = cnnB64ToBytes(String(it.g));
    if (!lab || !lab.length || w < 1 || h < 1 || bytes.length !== w * h) return null;
    var gray = new Float32Array(bytes.length);
    for (var i = 0; i < bytes.length; i++) gray[i] = bytes[i];
    var pre = cnnPreprocess(gray, w, h, A.H);
    var v = { x: pre.x, W: pre.W, lab: lab };
    if (cache.size >= C.cacheMax) cache.delete(cache.keys().next().value);
    cache.set(it.g, v);
    return v;
  }

  var augBuf = null;
  function augment(s) {
    var H = A.H, W = s.W, n = H * W;
    if (!augBuf || augBuf.length < n) augBuf = new Float32Array(Math.max(n, 4096));
    var out = augBuf.subarray(0, n);
    var dx = Math.round((rnd() * 2 - 1) * C.shiftX), dy = Math.round((rnd() * 2 - 1) * C.shiftY);
    var gn = 1 + (rnd() * 2 - 1) * C.gain;
    for (var y = 0; y < H; y++) {
      var sy = y - dy;
      for (var x = 0; x < W; x++) {
        var sx = x - dx, v = 0;
        if (sy >= 0 && sy < H && sx >= 0 && sx < W) { v = s.x[sy * W + sx] * gn; if (v > 1) v = 1; }
        out[y * W + x] = v;
      }
    }
    return out;
  }

  // one captcha: forward, align the label, CE on the columns, backward into G. Returns the loss weight (0 = skipped)
  var dZbuf = null, prBuf = new Float32Array(NC);
  function accumulate(s) {
    var x = augment(s);
    var F = cnnForward(P, x, s.W, A, true);
    var J = F.J;
    var lp = cnnLogSoftmaxRows(F.logits, J, NC);
    var pos = align(lp, J, s.lab);
    if (!pos) return 0;
    for (var i = 1; i < pos.length; i++) gaps.push(pos[i] - pos[i - 1]);
    if (gaps.length > 600) gaps.splice(0, gaps.length - 600);
    if (!dZbuf || dZbuf.length < J * NC) dZbuf = new Float32Array(Math.max(J * NC, 1024));
    var dZ = dZbuf.subarray(0, J * NC);
    dZ.fill(0);
    var cnt = 0;
    for (var j = 0; j < J; j++) {
      var t = -1, near = false;
      for (i = 0; i < pos.length; i++) {
        if (pos[i] === j) t = s.lab[i];
        if (Math.abs(j - pos[i]) < 2) near = true;
      }
      var wgt;
      if (t >= 0) wgt = 1;
      else if (!near) { t = BG; wgt = C.bgWeight; }
      else continue;
      cnnSoftmaxRow(F.logits, j * NC, NC, prBuf);
      for (var k = 0; k < NC; k++) dZ[j * NC + k] = wgt * (prBuf[k] - (k === t ? 1 : 0));
      cnt += wgt;
    }
    if (!cnt) return 0;
    cnnBackwardTop(P, G, F, dZ, A, x);
    return cnt;
  }

  // Adam step on the accumulated gradient (mean over the batch's columns) + L2 pull toward the pretrained weights.
  // Only the second moment is bias-corrected: the first updates of a page are smaller (a built-in warm-up).
  function applyUpdate(cnt) {
    adamT++;
    var b1 = C.beta1, b2 = C.beta2, lr = C.lr, lam = C.l2sp, inv = 1 / cnt;
    var bc2 = 1 - Math.pow(b2, adamT);
    for (var li = 0; li < LAYERS.length; li++) {
      var n = LAYERS[li];
      ['w', 'b'].forEach(function (f) {
        var p = P[n][f], p0 = P0[n][f], g = G[n][f], m = M1[n][f], v = M2[n][f];
        for (var i = 0; i < p.length; i++) {
          var gi = g[i] * inv + lam * (p[i] - p0[i]);
          m[i] = b1 * m[i] + (1 - b1) * gi;
          v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          p[i] -= (lr * m[i]) / (Math.sqrt(v[i] / bc2) + 1e-8);
        }
        g.fill(0);
      });
    }
    tuned = true;
    trainedSteps++;
  }

  function now() { return typeof performance !== 'undefined' ? performance.now() : Date.now(); }

  // after a job: round the trained weights to what is saved (float16), so a reload predicts exactly the same
  function settle() {
    for (var li = 0; li < LAYERS.length; li++) {
      var L = P[LAYERS[li]];
      for (var i = 0; i < L.w.length; i++) L.w[i] = cnnFromHalf(cnnToHalf(L.w[i]));
      for (i = 0; i < L.b.length; i++) L.b[i] = cnnFromHalf(cnnToHalf(L.b[i]));
    }
  }

  /*
   * A job made of "captcha-steps" (one forward + backward each); an Adam update after every `batch` of them.
   * pick() -> preprocessed captcha or null (stop). step(budgetMs) works until the budget is used (at least one
   * captcha-step) and returns true when the job is finished.
   */
  function stepJob(total, pick, onDone) {
    var k = 0, inBatch = 0, cnt = 0, done = false;
    return {
      get total() { return total; },
      get count() { return k; },
      step: function (budgetMs) {
        if (done) return true;
        var t0 = now();
        do {
          if (k >= total) break;
          var s = pick(k);
          k++;
          if (s) { cnt += accumulate(s); inBatch++; }
          if (inBatch >= C.batch || (k >= total && inBatch)) {
            if (cnt > 0) applyUpdate(cnt);
            inBatch = 0;
            cnt = 0;
          }
        } while (now() - t0 < (budgetMs || 0));
        if (k < total) return false;
        updateGaps();
        if (total) settle();
        done = true;
        if (onDone) onDone();
        return true;
      },
    };
  }

  // the usable captchas of a list of store records (null entries dropped)
  function usable(items) {
    var out = [];
    for (var i = 0; i < (items || []).length; i++) if (items[i] && typeof items[i].g === 'string') out.push(items[i]);
    return out;
  }

  /* incremental training after nNew new answers (the last nNew records of items) */
  function trainSteps(items, nNew) {
    var list = usable(items);
    if (!list.length) return stepJob(0, function () { return null; });
    var nn = Math.max(1, Math.min(list.length, nNew | 0 || 1));
    var updates = Math.max(C.minUpdates, Math.min(C.maxUpdates, C.updatesPerNew * nn));
    var perNew = Math.min(C.newPerBatch, nn);
    var newest = list.length - nn;
    return stepJob(updates * C.batch, function (k) {
      var slot = k % C.batch;
      var idx;
      if (slot < perNew) idx = newest + Math.floor(rnd() * nn);
      else idx = Math.floor(rnd() * list.length);
      return prep(list[idx]);
    });
  }

  /*
   * rebuild step: replay items[from .. from+count) in order. For item i: read it with the current weights (calibration
   * record: the model has not been trained on it yet), then `replayUpdatesPerItem` updates on batches of item i plus
   * random earlier items. from === 0 starts again from the pretrained weights.
   */
  function replaySteps(items, from, count) {
    var list = usable(items);
    from = Math.max(0, from | 0);
    if (from === 0) reset();
    var end = Math.min(list.length, from + Math.max(0, count | 0));
    var i = from, inItem = 0, k = 0, inBatch = 0, cnt = 0, done = false;
    var perItem = C.replayUpdatesPerItem * C.batch;
    return {
      total: (end - from) * (perItem + 1),
      get count() { return k; },
      get next() { return i; },
      step: function (budgetMs) {
        if (done) return true;
        var t0 = now();
        do {
          if (i >= end) break;
          var s;
          if (inItem === 0) {
            s = prep(list[i]);
            if (s) {
              var F = cnnForward(P, s.x, s.W, A, false);
              var d = decode({ J: F.J, z: F.logits, lp: cnnLogSoftmaxRows(F.logits, F.J, NC) }, s.lab.length);
              addRec({ s: d.score, ok: d.digits === s.lab.join('') });
              learned++;
            }
            if (!s) { i++; continue; }
          }
          s = prep(list[(inItem % C.batch) === 0 ? i : Math.floor(rnd() * (i + 1))]);
          inItem++;
          k++;
          if (s) { cnt += accumulate(s); inBatch++; }
          if (inBatch >= C.batch) { if (cnt > 0) applyUpdate(cnt); inBatch = 0; cnt = 0; }
          if (inItem >= perItem) { inItem = 0; i++; }
        } while (now() - t0 < (budgetMs || 0));
        if (i < end) return false;
        if (inBatch && cnt > 0) applyUpdate(cnt);
        updateGaps();
        if (tuned) settle();
        done = true;
        return true;
      },
    };
  }

  function reset() {
    LAYERS.forEach(function (n) {
      P[n].w.set(P0[n].w); P[n].b.set(P0[n].b);
      M1[n].w.fill(0); M1[n].b.fill(0); M2[n].w.fill(0); M2[n].b.fill(0);
    });
    adamT = 0;
    tuned = false;
    learned = 0;
    trainedSteps = 0;
    recs = [];
    threshold = Infinity;
    gaps = [];
    gmin = C.gminDefault;
    gmax = 1e9;
  }

  function drive(job) { while (!job.step(Infinity)) { /* keep going */ } }

  return {
    // record what the model reads BEFORE it is trained on this captcha (honest calibration record)
    learn: function (gray, w, h, label) {
      var lab = parseLabel(label);
      if (!lab || !lab.length) return false;
      var d = decode(analyze(gray, w, h), lab.length);
      addRec({ s: d.score, ok: d.digits === String(label) });
      learned++;
      return true;
    },
    trainSteps: trainSteps,
    replaySteps: replaySteps,
    train: function (items, nNew) { drive(trainSteps(items, nNew)); },
    rebuild: function (items) { drive(replaySteps(items, 0, (items || []).length)); },
    size: function () { return learned; },
    predict: function (gray, w, h, n) {
      n = n || nDefault;
      var d = decode(analyze(gray, w, h), n);
      return { digits: d.digits, confident: d.score >= threshold, conf: d.score };
    },
    exportJSON: function () {
      var wts = null;
      if (tuned) {
        wts = {};
        LAYERS.forEach(function (n) { wts[n] = cnnHalfB64(P[n].w) + '.' + cnnHalfB64(P[n].b); });
      }
      return JSON.stringify({
        v: 3, arch: A, layers: LAYERS.join(','), learned: learned, steps: trainedSteps,
        threshold: threshold === Infinity ? null : threshold, gmin: gmin, gmax: gmax === 1e9 ? null : gmax,
        gaps: gaps.slice(-200).join(','),
        recs: recs.map(function (r) { return Math.round(r.s * 100) / 100 + (r.ok ? '' : 'x'); }).join(' '),
        w: wts,
      });
    },
    importJSON: function (str) {
      var o = typeof str === 'string' ? JSON.parse(str) : str;
      if (!o || o.v !== 3 || JSON.stringify(o.arch) !== JSON.stringify(A) || o.layers !== LAYERS.join(',')) return false;
      var loaded = {};
      if (o.w) {
        for (var li = 0; li < LAYERS.length; li++) {
          var n = LAYERS[li], parts = String(o.w[n] || '').split('.');
          var w = cnnHalfFromB64(parts[0] || '', P[n].w.length), b = cnnHalfFromB64(parts[1] || '', P[n].b.length);
          if (!w || !b) return false;
          loaded[n] = { w: w, b: b };
        }
        LAYERS.forEach(function (n) { P[n].w.set(loaded[n].w); P[n].b.set(loaded[n].b); });
        tuned = true;
      }
      learned = o.learned | 0;
      trainedSteps = o.steps | 0;
      gmin = typeof o.gmin === 'number' ? o.gmin : C.gminDefault;
      gmax = typeof o.gmax === 'number' ? o.gmax : 1e9;
      gaps = String(o.gaps || '').split(',').filter(Boolean).map(Number).filter(function (v) { return v > 0; });
      recs = String(o.recs || '').split(' ').filter(Boolean).map(function (t) { return { s: parseFloat(t), ok: t.slice(-1) !== 'x' }; });
      threshold = thresholdFrom(recs);
      return true;
    },
    _debug: function () { return { threshold: threshold, gmin: gmin, gmax: gmax, learned: learned, recs: recs, steps: trainedSteps, tuned: tuned }; },
  };
}

if (typeof module !== 'undefined' && module.exports) module.exports = { createRecognizer: createRecognizer, cnnPreprocess: cnnPreprocess, cnnForward: cnnForward, CNN_PRETRAINED: CNN_PRETRAINED, CNN_CFG: CNN_CFG };

/*
 * 辨識引擎：看灰階圖、認出數字。大腦（local-brain.js）只透過這個介面使用它：
 *   createOcrEngine(json?) -> {
 *     learn(gray, w, h, label)                     記下「還沒練過這張時」讀得對不對（決定多有把握才算有把握）
 *     trainSteps(items, nNew) -> { step(ms) }      學到新答案後的即時訓練：新的幾張＋從樣本庫隨機抽舊的一起複習
 *     replaySteps(items, from, count) -> { step(ms), next }
 *                                                  重建：照順序重播樣本庫（換新版引擎、匯入合併後），分段做
 *     predict(gray, w, h, n) -> { digits, confident, conf }
 *     toJSON() -> string                           存檔（之後傳回 createOcrEngine 還原）
 *     describe() -> string                         引擎名稱與版本（換了名稱 = 舊存檔不能用，要用樣本庫重建）
 *     hasBase() -> boolean                         有內建的預訓練模型（還沒學過也能猜）
 *     restored                                     false = 存檔讀不回來（大腦會用樣本庫重建）
 *   }
 *   items = 樣本庫裡的紀錄 { w, h, g: 灰階小圖, l: 答案 }，舊的在前
 *
 * 用的是 ocr-cnn.js 的小型卷積網路（CNN）：
 *   - 起點是事先用「電腦產生的合成數字圖」訓練好的權重（各種字型、雜點、干擾線；沒有用任何學校的真實驗證碼）。
 *   - 在你的裝置上，用你登入成功（或 AI 辨識）的答案訓練「所有層」（約 6.5 萬個權重），不只最後一層：
 *     只調最後一層時，跟合成圖差很多的驗證碼幾乎學不進去；整個網路一起調，答案越多越準。
 *   - 每學一張就練一下（新的那張＋舊的隨機複習）；樣本庫裡學過的全部留著一起練。
 *   - 「多有把握才算有把握」用的是每張圖「還沒練過時」的讀法對不對（誠實的紀錄），
 *     什麼時候先填猜測、什麼時候直接填，仍由大腦依實際的正確答案決定。
 */
const OCR_ENGINE_ID = 'cnn-ft1';

function createOcrEngine(json) {
  const rec = createRecognizer({ n: 6 });
  let restored = true;
  if (json) {
    try {
      restored = rec.importJSON(json) !== false; // 讀不懂就當作全新（大腦會用樣本庫重建）
    } catch (_) {
      restored = false;
    }
  }
  return {
    learn: (gray, w, h, label) => rec.learn(gray, w, h, label),
    trainSteps: (items, nNew) => rec.trainSteps(items, nNew),
    replaySteps: (items, from, count) => rec.replaySteps(items, from, count),
    size: () => rec.size(),
    predict(gray, w, h, n) {
      const p = rec.predict(gray, w, h, n);
      return { digits: p.digits, confident: !!p.confident, conf: Number.isFinite(p.conf) ? p.conf : 0 };
    },
    toJSON: () => rec.exportJSON(),
    describe: () => OCR_ENGINE_ID,
    hasBase: () => true,
    restored,
  };
}

/** canvas 的 RGBA → 0~255 灰階（captcha-core 擷取圖片時用） */
function grayFromRGBA(data, w, h) {
  const g = new Float32Array(w * h);
  for (let i = 0, p = 0; i < g.length; i++, p += 4) {
    g[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }
  return g;
}

/*
 * 1.2 版存檔（localOcr）→ 新版大腦存檔。1.2 版的 kNN 資料新引擎用不上（1.2 版也沒有存原始小圖可以重新訓練），
 * 所以新引擎從頭學：「已學」從 0 算起，啟用也要重新證明；新引擎一開始就比 1.2 版準。格式不對就回傳 ''（當作全新）。
 */
function migrateLegacyState(v1json) {
  try {
    const o = JSON.parse(v1json);
    if (!o || o.v !== 1 || !Array.isArray(o.protos)) return '';
    return JSON.stringify({
      v: 2,
      trained: 0, // 1.2 版學過的 o.trained 張新引擎都沒學到，照實從 0 算
      shadow: String(o.shadow || '').replace(/[^0-2]/g, ''), // 代碼 0/1/2 意思相同（0 = 沒把握）
      active: o.active === true,
      activeLog: String(o.activeLog || '').replace(/[^01]/g, ''),
      activeFills: Number.isInteger(o.activeFills) ? o.activeFills : 0,
      engineId: 'knn-v1', // 舊引擎 → 大腦會發現引擎換了，清掉舊的啟用紀錄、重新證明
      engine: v1json,
    });
  } catch (_) {
    return '';
  }
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { createOcrEngine, grayFromRGBA, migrateLegacyState, OCR_ENGINE_ID };
}

/*
 * 本機辨識的「大腦」：決定什麼時候可以自己填、從哪些答案學、學到的東西怎麼存／匯出。
 * 真正看圖認字的是「辨識引擎」（ocr-engine.js 的 createOcrEngine），這裡不管引擎怎麼做，只管：
 *
 *   1. 學習來源（都只在你的瀏覽器裡）：
 *      - 登入成功：你送出的驗證碼一定是對的 → 最可靠的答案，不需要 Gemini
 *      - Gemini 的答案（約 95% 正確；少數錯的會被其他樣本蓋過）
 *   2. 陪跑：每次知道正確答案時，先看本機「當時」猜了什麼、有沒有把握，記在最近 30 次的紀錄裡
 *   3. 啟用（有把握就直接填、不問 Gemini）：至少學過 15 張，近 30 次裡本機有把握 ≥ 12 次、
 *      有把握時 ≥ 95% 正確，而且有把握的比例 ≥ 25%
 *   4. 猜測（還沒啟用時）：近期整串猜對 ≥ 50%（至少看過 5 次）才先填猜測，否則留白給你或 Gemini
 *   5. 退回：啟用後，有把握而填的答案你改過才登入成功（一定錯）算 1 次錯；
 *      原封不動送出卻回到登入頁（可能是驗證碼錯，也可能是密碼打錯）算半次；近 20 次超過 2 次 → 退回學習
 *
 * 存檔分兩份：
 *   - 狀態（toJSON）：引擎學到的東西（調整過的權重）＋陪跑紀錄，每次開頁都要讀
 *   - 樣本庫（原始灰階小圖＋答案，最多 3000 張，學過的全部留著）：訓練時從這裡取舊的一起複習；
 *     也用來匯出、搬到另一台裝置、換新版引擎時重建模型（匯入是「合併」，兩邊學的加在一起）
 * 診斷檔（diagnostics）沒有任何圖片、也沒有驗證碼內容，只有次數、毫秒、哪個數字常被認錯成哪個，可以放心傳給別人看。
 *
 * 這個檔案不碰 DOM，可以在 Node 裡直接測試。
 */

const BRAIN_CFG = {
  WINDOW: 30, // 陪跑統計看最近幾次
  MIN_TRAIN_IMAGES: 15,
  MIN_USABLE: 12,
  MIN_PRECISION: 0.95,
  MIN_COVERAGE: 0.25,
  ACTIVE_WINDOW: 20, // 啟用後，看最近幾次登入結果
  ACTIVE_MAX_MISS: 2, // 超過這麼多次錯（半次可累加）就退回學習
  GUESS_MIN_OBS: 5, // 至少看過幾次正確答案才開始填猜測
  GUESS_MIN_ACC: 0.5, // 近期整串猜對比例要到多少才先填猜測
  TRAIN_MIN: 12, // 至少學幾張才開始把答案整理進模型（之前只用預訓練模型）
  SAMPLE_CAP: 3000, // 樣本庫最多幾張（學過的都留著一起訓練）
  REPLAY_CHUNK: 8, // 重建模型時每段重播幾張（每段做完就存檔，換頁也不會從頭來）
  RECENT_KEEP: 40, // 這一頁學到、可能還沒寫進樣本庫的樣本（訓練時一起用）
  MAX_SAMPLE_PIXELS: 240 * 96, // 太大的圖不存原圖（學校的驗證碼遠小於這個）
  LOG_MAX: 200, // 診斷用事件紀錄
};

// 陪跑結果代碼：0 沒把握且猜錯、1 有把握且對、2 有把握但錯、3 沒把握但猜對
const SH_UNSURE_WRONG = 0, SH_SURE_RIGHT = 1, SH_SURE_WRONG = 2, SH_UNSURE_RIGHT = 3;
// 啟用後的結果代碼：1 對、0 錯、2 可能錯（半次）
const ACT_HIT = 1, ACT_MISS = 0, ACT_MAYBE = 2;

const brainCount = (list, pred) => list.reduce((n, v) => n + (pred(v) ? 1 : 0), 0);

function brainB64(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  return btoa(s);
}
function brainUnB64(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

/* ---------- 樣本（原始灰階圖） ---------- */

function grayToBytes(gray) {
  const out = new Uint8Array(gray.length);
  for (let i = 0; i < gray.length; i++) {
    const v = Math.round(gray[i]);
    out[i] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return out;
}

function encodeSample(s) {
  return JSON.stringify({ w: s.w, h: s.h, n: s.n, g: brainB64(s.bytes) });
}
function decodeSample(text) {
  try {
    const o = typeof text === 'string' ? JSON.parse(text) : text;
    const w = o.w | 0, h = o.h | 0, n = o.n | 0;
    if (w < 1 || h < 1 || n < 1 || n > 10 || w * h > BRAIN_CFG.MAX_SAMPLE_PIXELS) return null;
    const bytes = brainUnB64(String(o.g));
    if (bytes.length !== w * h) return null;
    return { bytes, w, h, n };
  } catch (_) {
    return null;
  }
}
const sampleGray = (s) => Float32Array.from(s.bytes);

/*
 * 樣本庫（另一個存檔）：{ v:1, items:[{ w, h, g, l: 答案, s: 'login'|'gemini' }] }
 * 滿了先丟最舊的 Gemini 樣本（登入確認過的最可靠，盡量留著）。
 */
function parseSampleStore(text) {
  try {
    const o = JSON.parse(text);
    if (o && o.v === 1 && Array.isArray(o.items)) {
      return o.items.filter((it) => it && typeof it.g === 'string' && /^[0-9]{1,10}$/.test(String(it.l)) && (it.w | 0) > 0 && (it.h | 0) > 0);
    }
  } catch (_) {
    /* 壞掉就當空的 */
  }
  return [];
}
function mergeSampleStore(text, records, cap = BRAIN_CFG.SAMPLE_CAP) {
  let items = parseSampleStore(text || '');
  for (const r of records || []) {
    if (!r) continue;
    // 同一張圖登入確認了答案：Gemini 先前給的那筆（可能答錯）就不留，重新訓練時只用正確的
    if (r.s === 'login') items = items.filter((it) => !(it.s !== 'login' && it.g === r.g));
    items.push(r);
  }
  while (items.length > cap) {
    let i = items.findIndex((it) => it.s !== 'login');
    if (i < 0) i = 0;
    items.splice(i, 1);
  }
  return JSON.stringify({ v: 1, items });
}

/**
 * 合併兩份樣本庫（匯入用）：同一張圖只留一筆（登入確認的優先），其他全部加在一起。
 * @returns {{ text:string, added:number, total:number }}
 */
function unionSampleStores(baseText, addText, cap = BRAIN_CFG.SAMPLE_CAP) {
  const items = parseSampleStore(baseText || '');
  const at = new Map();
  items.forEach((it, i) => at.set(it.g, i));
  let added = 0;
  for (const it of parseSampleStore(addText || '')) {
    const i = at.get(it.g);
    if (i === undefined) {
      at.set(it.g, items.length);
      items.push(it);
      added++;
    } else if (it.s === 'login' && items[i].s !== 'login') {
      items[i] = it; // 登入確認的答案比 Gemini 的可靠
    }
  }
  while (items.length > cap) {
    let i = items.findIndex((it) => it.s !== 'login');
    if (i < 0) i = 0;
    items.splice(i, 1);
  }
  return { text: JSON.stringify({ v: 1, items }), added, total: items.length };
}

/*
 * 存檔的「版本號」（另存一個小欄位 localBrainRev）：每次寫入學習狀態都換一個新的。
 * 寫之前先看存檔的版本號還是不是自己讀到的那個 —— 不是，就代表這頁開著的時候，別的分頁登入學了新東西，
 * 或你在設定裡清除／匯入／重新訓練過；這時不拿這頁手上的舊資料蓋過去，改讀新的。
 */
function newBrainRev() {
  return Date.now().toString(36) + '-' + Math.floor(Math.random() * 1e9).toString(36);
}

/*
 * 流程計數（另存一個小欄位 localFlow，跟學習資料分開存，所以不會跟上面的版本號檢查打架）：
 * 「送出登入 → 下一頁讀到送出紀錄 → 判斷成敗 → 存檔 → 整理模型」每一步各記一次，
 * 診斷檔裡一看就知道是卡在哪一步。只有次數；錯誤只記名稱（例如 TypeError），
 * 不記錯誤訊息（JSON 解析錯誤的訊息可能夾帶一小段資料，裡面可能有驗證碼）。
 */
const FLOW_MAX = 1e6;
// 只留「英文字母名稱 → 整數次數」和格式正確的 lastErr，其他一律丟掉（診斷檔裡不會混進別的東西）
function parseFlow(text) {
  const out = {};
  try {
    const o = typeof text === 'string' && text ? JSON.parse(text) : null;
    if (!o || typeof o !== 'object' || Array.isArray(o)) return out;
    for (const k of Object.keys(o).slice(0, 100)) {
      const v = o[k];
      if (k === 'lastErr') {
        if (typeof v === 'string' && /^[A-Za-z]{1,24}:[A-Za-z]{1,40}$/.test(v)) out.lastErr = v;
      } else if (/^[A-Za-z]{1,24}$/.test(k) && Number.isInteger(v) && v > 0) {
        out[k] = Math.min(FLOW_MAX, v);
      }
    }
  } catch (_) {
    /* 壞掉就從頭記 */
  }
  return out;
}
// 「開過幾次 iClass 頁面」只需要知道有沒有、大概幾次，封頂 50（不把你用 iClass 的頻率記進診斷檔）
const FLOW_PAGE_MAX = 50;
function bumpFlow(text, name, errName) {
  const o = parseFlow(text);
  if (typeof name !== 'string' || !/^[A-Za-z]{1,24}$/.test(name) || name === 'lastErr') return JSON.stringify(o);
  const cap = name === 'loginPage' || name === 'otherPage' ? FLOW_PAGE_MAX : FLOW_MAX;
  o[name] = Math.min(cap, (o[name] || 0) + 1);
  // sinceOk：上次判斷到「登入成功」之後又送出了幾次（成功就歸零）。累計次數看不出「之前好好的、後來壞了」
  if (name === 'submit') o.sinceOk = Math.min(FLOW_MAX, (o.sinceOk || 0) + 1);
  else if (name === 'settleOk') delete o.sinceOk;
  if (errName !== undefined) o.lastErr = name + ':' + (typeof errName === 'string' && /^[A-Za-z]{1,40}$/.test(errName) ? errName : 'Error');
  return JSON.stringify(o);
}

/*
 * 診斷用事件紀錄：只留認得的事件種類和欄位，其他一律丟掉。
 * 舊版（2.0.0）曾把頁面寫得到的 sessionStorage 內容原樣記進來，匯入別人的學習資料檔也可能夾帶任何文字，
 * 所以讀檔時和匯出診斷檔時都再過濾一次。
 */
const EVENT_KINDS = ['learn', 'login-ok', 'login-fail', 'regrade', 'train', 'deactivated'];
const CONFUSION_MIN = 60; // 誤認表至少累積這麼多個數字（約 10 張）才放進診斷檔
function cleanEvent(e) {
  if (!e || typeof e !== 'object' || Array.isArray(e) || EVENT_KINDS.indexOf(e.e) < 0) return null;
  const out = { e: e.e };
  if (e.src === 'login' || e.src === 'gemini') out.src = e.src;
  if ('out' in e) out.out = Number.isInteger(e.out) && e.out >= 0 && e.out <= 3 ? e.out : null;
  if (e.k === 'confident' || e.k === 'guess' || e.k === 'none') out.k = e.k;
  if ('edited' in e) out.edited = typeof e.edited === 'boolean' ? e.edited : null;
  if (e.skip === true) out.skip = true;
  for (const f of ['from', 'to', 'n', 'ms']) if (typeof e[f] === 'number' && Number.isFinite(e[f])) out[f] = e[f];
  return out;
}

/* ---------- 大腦 ---------- */

/**
 * @param {string} [json] 先前 toJSON() 的結果；格式不對（例如舊版）就從頭開始
 * @param {{ engineFactory?: (json?:string)=>object }} [opts]
 */
function createLocalBrain(json, opts) {
  const factory = (opts && opts.engineFactory) || (typeof createOcrEngine === 'function' ? createOcrEngine : null);
  if (!factory) throw new Error('沒有辨識引擎');

  let m;
  let engine;
  let newSamples = [];
  let recent = []; // 這一頁學到的樣本（樣本庫可能還沒寫好，訓練時一起用）
  let retraining = null; // （舊式引擎）重新訓練進行中的新引擎，途中學到的新答案也要教它
  let storeCache = { text: null, items: [] };

  function fresh() {
    // untrained：學了但還沒整理進模型（engine.trainSteps）的張數
    // lastT：最後一筆記過的登入結果是哪次送出的（送出時間）。上一頁記好、存完才換頁時，下一頁不會再記一次
    // replayAt：重建模型做到樣本庫的第幾張（換新版引擎、匯入後用；每段存檔，換頁接著做）
    return { trained: 0, untrained: 0, shadow: [], active: false, activeLog: [], activeFills: 0, lastT: 0, replayAt: 0, stats: freshStats() };
  }
  function freshStats() {
    // 診斷用：只有次數與誤認表，沒有圖片或驗證碼內容
    return {
      fills: { confident: 0, guess: 0, none: 0 },
      logins: { ok: 0, fail: 0 },
      learned: { login: 0, gemini: 0 },
      rejected: 0, // 辨識器收不下的圖（例如切不出數字），還是會算進「已學」，診斷檔看得出來
      confusion: Array.from({ length: 10 }, () => new Array(10).fill(0)), // [正確][本機猜]
      localMs: [], // 最近幾次本機辨識毫秒
      log: [],
    };
  }

  function load(text) {
    try {
      const o = JSON.parse(text);
      if (!o || o.v !== 2) return null;
      const s = fresh();
      s.trained = Number.isInteger(o.trained) ? o.trained : 0;
      s.untrained = Number.isInteger(o.untrained) && o.untrained > 0 ? o.untrained : 0;
      s.shadow = String(o.shadow || '').split('').map(Number).filter((v) => v >= 0 && v <= 3).slice(-BRAIN_CFG.WINDOW);
      s.active = o.active === true;
      s.activeLog = String(o.activeLog || '').split('').map(Number).filter((v) => v >= 0 && v <= 2).slice(-BRAIN_CFG.ACTIVE_WINDOW);
      s.activeFills = Number.isInteger(o.activeFills) ? o.activeFills : 0;
      s.lastT = typeof o.lastT === 'number' && Number.isFinite(o.lastT) ? o.lastT : 0;
      s.replayAt = Number.isInteger(o.replayAt) && o.replayAt > 0 ? o.replayAt : 0;
      if (o.stats && typeof o.stats === 'object') {
        const st = freshStats();
        for (const k of ['fills', 'logins', 'learned']) if (o.stats[k]) for (const j of Object.keys(st[k])) st[k][j] = Number(o.stats[k][j]) || 0;
        if (Array.isArray(o.stats.confusion) && o.stats.confusion.length === 10) st.confusion = o.stats.confusion.map((r) => (Array.isArray(r) && r.length === 10 ? r.map((v) => Number(v) || 0) : new Array(10).fill(0)));
        if (Number.isInteger(o.stats.rejected) && o.stats.rejected > 0) st.rejected = o.stats.rejected;
        if (Array.isArray(o.stats.localMs)) st.localMs = o.stats.localMs.filter((v) => typeof v === 'number').slice(-50);
        if (Array.isArray(o.stats.log)) st.log = o.stats.log.slice(-BRAIN_CFG.LOG_MAX * 2).map(cleanEvent).filter(Boolean).slice(-BRAIN_CFG.LOG_MAX);
        s.stats = st;
      }
      // 沒寫引擎名稱的是從 1.2 版轉來的（就是 kNN 引擎的資料）
      return {
        s, engineJson: typeof o.engine === 'string' ? o.engine : '', engineId: typeof o.engineId === 'string' ? o.engineId : 'knn-v1',
        retrain: o.retrain === true,
      };
    } catch (_) {
      return null;
    }
  }

  const loaded = json ? load(json) : null;
  m = loaded ? loaded.s : fresh();
  let needsRetrain = false;
  try {
    engine = factory('');
    const engineId = engine.describe ? engine.describe() : 'unknown';
    if (loaded && loaded.engineId === engineId) {
      engine = factory(loaded.engineJson);
      // 上次發現換了引擎、但重新訓練還沒做完就換頁了（存檔裡留著標記）：這次接著做
      needsRetrain = loaded.retrain;
      // 存檔讀不回來（壞掉）：用樣本庫重建
      if (engine.restored === false) { needsRetrain = true; m.replayAt = 0; }
    } else if (loaded) {
      // 換了新版引擎：舊引擎學到的東西用不上，改用樣本庫（原始小圖）重建；
      // 舊的啟用紀錄也不算數（新引擎要自己重新證明夠準）
      needsRetrain = true;
      m.replayAt = 0;
      m.active = false;
      m.shadow = [];
      m.activeLog = [];
    }
  } catch (_) {
    engine = factory('');
    m = fresh();
  }

  function toJSON() {
    return JSON.stringify({
      v: 2, trained: m.trained, untrained: m.untrained, shadow: m.shadow.join(''), active: m.active,
      activeLog: m.activeLog.join(''), activeFills: m.activeFills, lastT: m.lastT || undefined, replayAt: m.replayAt || undefined, stats: m.stats,
      engineId: engine.describe ? engine.describe() : 'unknown',
      engine: engine.toJSON ? engine.toJSON() : '',
      // 還沒用樣本庫重新訓練完：留標記，存檔後換頁也不會忘記（做完才清掉）
      retrain: needsRetrain || undefined,
    });
  }

  function logEvent(e) {
    m.stats.log.push(e);
    if (m.stats.log.length > BRAIN_CFG.LOG_MAX) m.stats.log.shift();
  }

  /* ---- 看圖 ---- */

  /** 把一張圖變成樣本（存原始灰階，之後換引擎也能重新學） */
  function extract(gray, w, h, n) {
    return { bytes: grayToBytes(gray), w, h, n };
  }

  function guessStats() {
    const w = m.shadow;
    const right = brainCount(w, (o) => o === SH_SURE_RIGHT || o === SH_UNSURE_RIGHT);
    return { n: w.length, acc: w.length ? right / w.length : 0 };
  }

  /**
   * @returns {{digits:string, confident:boolean, engineConfident:boolean, canGuess:boolean, conf:number, ms:number}}
   *   confident = 已啟用而且引擎有把握 → 可以直接填、不問 Gemini
   *   canGuess  = 這次不能「有把握直接填」，但近期常猜對 → 可以先填猜測（啟用前後都一樣）
   */
  function predict(sample) {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    let r = null;
    if (m.trained > 0 || (engine.hasBase && engine.hasBase())) r = engine.predict(sampleGray(sample), sample.w, sample.h, sample.n);
    const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    m.stats.localMs.push(Math.round(ms * 10) / 10);
    if (m.stats.localMs.length > 50) m.stats.localMs.shift();
    const digits = r && typeof r.digits === 'string' ? r.digits : '';
    const valid = digits.length === sample.n && /^[0-9]+$/.test(digits);
    const engineConfident = valid && !!r.confident;
    const g = guessStats();
    const p = {
      digits,
      engineConfident,
      confident: engineConfident && m.active,
      // 啟用後，沒把握的圖也照樣可以先填猜測（填的是「猜測」，不算進啟用後的對錯紀錄）
      canGuess: valid && !(engineConfident && m.active) && g.n >= BRAIN_CFG.GUESS_MIN_OBS && g.acc >= BRAIN_CFG.GUESS_MIN_ACC,
      conf: r && typeof r.conf === 'number' ? r.conf : 0,
      ms,
    };
    return p;
  }

  /* ---- 學習 ---- */

  function maybeActivate() {
    const w = m.shadow;
    const usable = brainCount(w, (o) => o === SH_SURE_RIGHT || o === SH_SURE_WRONG);
    const good = brainCount(w, (o) => o === SH_SURE_RIGHT);
    if (
      m.trained >= BRAIN_CFG.MIN_TRAIN_IMAGES &&
      usable >= BRAIN_CFG.MIN_USABLE &&
      good / usable >= BRAIN_CFG.MIN_PRECISION &&
      usable / w.length >= BRAIN_CFG.MIN_COVERAGE
    ) {
      m.active = true;
      m.activeLog = [];
    }
  }

  /**
   * 學一組（圖, 正確答案）。pred = 本機「學之前」對這張圖的猜測（拿來記陪跑結果；沒有就不記）。
   * @returns {{ learned:boolean, outcome:number|null, justActivated:boolean }}
   */
  // 陪跑打分數：本機「學之前」的猜測 pred 跟答案 text 比（沒有猜測就是 null）
  function scorePred(pred, text) {
    if (!pred || typeof pred.digits !== 'string' || pred.digits.length !== text.length) return null;
    const sure = pred.engineConfident !== undefined ? !!pred.engineConfident : !!pred.confident;
    const right = pred.digits === text;
    return sure ? (right ? SH_SURE_RIGHT : SH_SURE_WRONG) : right ? SH_UNSURE_RIGHT : SH_UNSURE_WRONG;
  }
  // 「哪個數字常被認成哪個」的統計，delta = +1 記一筆、-1 撤回一筆
  function addConfusion(pred, text, delta) {
    for (let i = 0; i < text.length; i++) {
      const d = Number(pred.digits[i]);
      const row = m.stats.confusion[Number(text[i])];
      if (d >= 0 && d <= 9 && row) row[d] = Math.max(0, row[d] + delta);
    }
  }

  function learnAnswer(sample, label, info) {
    const text = String(label);
    const source = (info && info.source) || 'gemini';
    if (!sample || !/^[0-9]+$/.test(text) || text.length !== sample.n) return { learned: false, outcome: null, justActivated: false };
    const pred = info && info.pred;
    const outcome = scorePred(pred, text);
    if (outcome !== null) {
      m.shadow.push(outcome);
      if (m.shadow.length > BRAIN_CFG.WINDOW) m.shadow.shift();
      addConfusion(pred, text, 1);
    }
    if (engine.learn(sampleGray(sample), sample.w, sample.h, text) === false) m.stats.rejected++;
    if (retraining) retraining.learn(sampleGray(sample), sample.w, sample.h, text);
    m.trained++;
    m.untrained++;
    m.stats.learned[source === 'login' ? 'login' : 'gemini']++;
    if (sample.w * sample.h <= BRAIN_CFG.MAX_SAMPLE_PIXELS) {
      const rec = { w: sample.w, h: sample.h, g: brainB64(sample.bytes), l: text, s: source === 'login' ? 'login' : 'gemini' };
      newSamples.push(rec);
      recent = recent.filter((r) => r.g !== rec.g); // 同一張圖：留最新的答案（登入確認的）
      recent.push(rec);
      if (recent.length > BRAIN_CFG.RECENT_KEEP) recent.shift();
    }
    const wasActive = m.active;
    if (!m.active) maybeActivate();
    logEvent({ e: 'learn', src: source === 'login' ? 'login' : 'gemini', out: outcome });
    return { learned: true, outcome, justActivated: !wasActive && m.active };
  }

  /** 啟用後一次登入的結果：'hit' | 'miss' | 'maybe'。回傳 'deactivated' 表示錯太多，已退回學習階段 */
  function recordActive(kind) {
    m.activeLog.push(kind === 'hit' ? ACT_HIT : kind === 'maybe' ? ACT_MAYBE : ACT_MISS);
    if (m.activeLog.length > BRAIN_CFG.ACTIVE_WINDOW) m.activeLog.shift();
    const misses = brainCount(m.activeLog, (v) => v === ACT_MISS) + 0.5 * brainCount(m.activeLog, (v) => v === ACT_MAYBE);
    if (misses > BRAIN_CFG.ACTIVE_MAX_MISS) {
      m.active = false;
      m.shadow = [];
      m.activeLog = [];
      logEvent({ e: 'deactivated' });
      return 'deactivated';
    }
    return 'ok';
  }

  /*
   * Gemini 先用它的答案學過這張圖（當時拿 Gemini 的答案替本機的猜測打分數），登入卻證明正確答案不一樣：
   * 改用正確答案重打那一筆分數。不改的話，本機猜對會被記成猜錯；更糟的是本機和 Gemini 一起錯時會被記成「有把握又對」，
   * 讓啟用門檻被高估。那一筆就是陪跑紀錄的最後一筆（Gemini 學完到送出之間不會再學別張；新頁面一開始就先判斷登入結果）。
   */
  function regradeGemini(pred, geminiText, rightText) {
    const was = scorePred(pred, geminiText);
    const now = scorePred(pred, rightText);
    const last = m.shadow.length - 1;
    if (was === null || now === null || last < 0 || m.shadow[last] !== was) return;
    m.shadow[last] = now;
    addConfusion(pred, geminiText, -1);
    addConfusion(pred, rightText, 1);
    // 剛靠那筆錯的分數啟用、還沒實際填過：重新檢查門檻
    if (m.active && !m.activeLog.length) {
      m.active = false;
      maybeActivate();
    }
    logEvent({ e: 'regrade', from: was, to: now });
  }

  /**
   * 上一頁送出的登入有結果了。rec 是 captcha-core 在送出時記下的：
   *   { sample, value: 送出的數字, filled: 本機填的, fillKind, pred, geminiLabel, observed }
   */
  function settleLogin(rec, success) {
    const out = { learned: false, active: null, skipped: false };
    if (!rec || typeof rec.value !== 'string' || !/^[0-9]{1,10}$/.test(rec.value)) {
      out.skipped = true;
      out.bad = 'value'; // 整筆不算
      return out;
    }
    if (typeof rec.t === 'number' && Number.isFinite(rec.t)) m.lastT = rec.t;
    // 圖讀不回來（或長度不符）：登入次數照記，只是這張學不了（skipped 讓診斷檔看得出來）
    const sample = decodeSample(rec.sample);
    const sampleOk = !!sample && rec.value.length === sample.n;
    if (!sampleOk) {
      out.skipped = true;
      out.bad = 'sample';
    }
    // 每次送出登入時本機填了哪一種（在這裡算，才會跟著登入結果一起存檔；開頁當下不另外寫儲存空間）
    const kind = rec.fillKind === 'confident' || rec.fillKind === 'guess' ? rec.fillKind : 'none';
    m.stats.fills[kind]++;
    if (kind === 'confident') m.activeFills++; // 設定頁的「已秒填 N 次」
    if (success) {
      m.stats.logins.ok++;
      // 同一張圖如果已經用一樣的答案（Gemini 的）學過，就不重複學、也不重複記陪跑
      if (sampleOk && !(rec.observed && rec.geminiLabel === rec.value)) {
        if (rec.observed && typeof rec.geminiLabel === 'string') regradeGemini(rec.pred, rec.geminiLabel, rec.value);
        out.learned = learnAnswer(sample, rec.value, { source: 'login', pred: rec.observed ? null : rec.pred }).learned;
      }
      if (rec.fillKind === 'confident' && m.active) out.active = recordActive(rec.value === rec.filled ? 'hit' : 'miss');
    } else {
      m.stats.logins.fail++;
      if (rec.fillKind === 'confident' && rec.value === rec.filled && m.active) out.active = recordActive('maybe');
    }
    logEvent({ e: success ? 'login-ok' : 'login-fail', k: kind, edited: rec.filled ? rec.value !== rec.filled : null, skip: out.skipped || undefined });
    return out;
  }

  /*
   * 「整理」：把學到的答案真正整理進模型（調整最後一層、重新決定多有把握才算有把握）。
   * 即時訓練：每學一張就整理（200 張約 0.3 秒，分小段做，不卡畫面）。
   * 少於 TRAIN_MIN 張不整理（太少張調整模型反而不準），只用預訓練的模型。
   */
  function engineSize() {
    return engine.size ? engine.size() : m.trained;
  }
  // 新式引擎（ocr-engine.js 的 CNN 微調）：訓練資料從樣本庫來（全部學過的一起複習），重建分段重播
  const replayEngine = () => !!engine.replaySteps;
  function trainDue() {
    if (needsRetrain && replayEngine()) return false; // 先把模型重建完（重建會把每一張都練到）
    if (!(engine.trainSteps || engine.train) || m.untrained <= 0) return false;
    const n = engineSize();
    return n >= BRAIN_CFG.TRAIN_MIN;
  }
  // 樣本庫 + 這一頁剛學、可能還沒寫進去的（同一張圖只算一次）
  function trainItems(storeText) {
    if (storeText !== storeCache.text) storeCache = { text: storeText, items: parseSampleStore(storeText || '') };
    const items = storeCache.items;
    if (!recent.length) return items;
    const seen = new Set(items.map((it) => it.g));
    const extra = recent.filter((r) => !seen.has(r.g));
    return extra.length ? items.concat(extra) : items;
  }
  /**
   * 分小段整理：step(毫秒) 每次做一小段，回傳 true 表示做完了。
   * storeText = 樣本庫（新式引擎用來複習舊的；舊式引擎不需要）
   */
  function trainStepper(storeText) {
    const target = engine;
    const nNew = m.untrained;
    const job = target.trainSteps ? (target.replaySteps ? target.trainSteps(trainItems(storeText), nNew) : target.trainSteps()) : null;
    let done = false;
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    return {
      step(budgetMs) {
        if (done) return true;
        if (target !== engine) { done = true; return true; } // 途中換了引擎（重新訓練做完了），這次作廢
        const finished = job ? job.step(budgetMs) : (target.train && target.train(), true);
        if (finished) {
          done = true;
          m.untrained = Math.max(0, m.untrained - nNew); // 途中又學到的，下一輪再練
          logEvent({ e: 'train', n: engineSize(), ms: Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) });
        }
        return finished;
      },
    };
  }
  /** 匯入合併後：用樣本庫從頭重建（下次開 iClass 時分段做）；舊的啟用紀錄不算數 */
  function markRetrain(total) {
    engine = factory('');
    needsRetrain = true;
    m.replayAt = 0;
    m.untrained = 0;
    m.active = false;
    m.shadow = [];
    m.activeLog = [];
    if (Number.isInteger(total) && total > m.trained) m.trained = total;
  }

  /** 拿走還沒存進樣本庫的新樣本（captcha-core 交給 host.addSamples 追加存檔） */
  function takeNewSamples() {
    const out = newSamples;
    newSamples = [];
    return out;
  }

  /*
   * 用樣本庫從頭重新訓練（換新版引擎、匯入資料、按「立即重新訓練」時用）；陪跑紀錄保留。
   * 分小段做：step(毫秒上限) 每次只做一點，回傳 true 表示做完了 —— 在登入頁上也不會卡住畫面。
   */
  function retrainStepper(storeText) {
    if (replayEngine()) return replayStepper(storeText);
    const next = factory('');
    // 引擎最多只留最近幾張（例如 CNN 200 張），更早的學了也會被丟掉，不必花時間
    const all = parseSampleStore(storeText);
    const cap = next.capacity ? next.capacity() : all.length;
    const items = all.slice(Math.max(0, all.length - cap));
    retraining = next;
    let i = 0;
    let count = 0;
    let done = false;
    let job = null; // 學完之後的整理（也分小段）
    const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
    return {
      total: items.length,
      get count() { return count; },
      step(budgetMs) {
        if (done) return true;
        const t0 = now();
        while (i < items.length && now() - t0 < budgetMs) {
          const it = items[i++];
          const s = decodeSample({ w: it.w, h: it.h, n: String(it.l).length, g: it.g });
          if (!s) continue;
          next.learn(sampleGray(s), s.w, s.h, String(it.l));
          count++;
        }
        if (i < items.length) return false;
        // 跟平常一樣：不到 TRAIN_MIN 張不整理（只用預訓練模型），等學夠了再由 trainDue 接手
        const size = next.size ? next.size() : count;
        const small = size < BRAIN_CFG.TRAIN_MIN;
        if (!small && next.trainSteps) {
          if (!job) job = next.trainSteps();
          do {
            if (!job.step()) continue;
            job = 'done';
            break;
          } while (now() - t0 < budgetMs);
          if (job !== 'done') return false;
        } else if (!small && next.train) {
          next.train();
        }
        engine = next; // 全部學完、整理完才換上，途中照常用舊的
        if (retraining === next) retraining = null;
        m.trained = Math.max(m.trained, count);
        m.untrained = small ? size : 0;
        needsRetrain = false;
        done = true;
        return true;
      },
    };
  }
  /*
   * 新式引擎的重建：照順序重播樣本庫，一段 REPLAY_CHUNK 張（每張先記「沒練過時讀得對不對」，再練它）。
   * 每段做完 replayAt 往前推、存檔 —— 換頁、關分頁都不會從頭來；全部重播完才算重建完成。
   */
  function replayStepper(storeText) {
    const target = engine;
    const items = trainItems(storeText);
    const from = Math.min(m.replayAt || 0, items.length);
    const job = target.replaySteps(items, from, BRAIN_CFG.REPLAY_CHUNK);
    let done = false;
    return {
      get total() { return items.length; },
      get count() { return from + (job.next !== undefined ? job.next - from : 0); },
      step(budgetMs) {
        if (done) return true;
        if (target !== engine) { done = true; return true; }
        if (!job.step(budgetMs)) return false;
        done = true;
        m.replayAt = job.next;
        if (job.next >= items.length) {
          needsRetrain = false;
          m.replayAt = 0;
          m.untrained = 0;
          m.trained = Math.max(m.trained, items.length);
          logEvent({ e: 'train', n: items.length });
        }
        return true;
      },
    };
  }
  function retrainFrom(storeText) {
    if (replayEngine()) {
      markRetrain();
      let guard = 0;
      while (needsRetrain && guard++ < 100000) replayStepper(storeText).step(Infinity);
      return trainItems(storeText).length;
    }
    const r = retrainStepper(storeText);
    r.step(Infinity);
    return r.count;
  }

  function stats() {
    const w = m.shadow;
    const usable = brainCount(w, (o) => o === SH_SURE_RIGHT || o === SH_SURE_WRONG);
    const good = brainCount(w, (o) => o === SH_SURE_RIGHT);
    const g = guessStats();
    return {
      trained: m.trained,
      shadowN: w.length,
      usable,
      good,
      precision: usable ? good / usable : 0,
      coverage: w.length ? usable / w.length : 0,
      guessAcc: g.acc,
      active: m.active,
      activeN: m.activeLog.length,
      activeGood: brainCount(m.activeLog, (v) => v === ACT_HIT),
      activeFills: m.activeFills,
      learnedFromLogin: m.stats.learned.login,
      learnedFromGemini: m.stats.learned.gemini,
      // 下面幾個只給診斷檔看：還沒整理的張數、模型裡有幾張、下次離開登入頁會不會整理
      untrained: m.untrained,
      engineSize: engineSize(),
      trainDue: trainDue(),
      needsRetrain,
      replayAt: m.replayAt,
      rejected: m.stats.rejected,
    };
  }

  // 給設定頁看的一句話（短）
  function describe() {
    const s = stats();
    if (!s.trained) return '本機：還沒學（登入成功或 AI 辨識後自動學）';
    if (s.needsRetrain) return '本機：已學 ' + s.trained + ' 張，模型重建中（開 iClass 時自動做）';
    if (s.active) return '本機：已學會（' + s.trained + ' 張），已直接填 ' + s.activeFills + ' 次';
    return '本機：學習中，已學 ' + s.trained + ' 張，近 ' + s.shadowN + ' 次全對 ' + Math.round(s.guessAcc * 100) + '%';
  }

  /** 診斷檔：沒有圖片、沒有驗證碼內容，只有次數、毫秒與誤認表 */
  function diagnostics(meta) {
    const ms = m.stats.localMs.slice().sort((a, b) => a - b);
    const q = (p) => (ms.length ? ms[Math.min(ms.length - 1, Math.floor(p * ms.length))] : null);
    // 誤認表只有幾張圖時，看得出那幾張驗證碼有哪些數字，所以累積到 CONFUSION_MIN 個數字以上才放進診斷檔
    const confTotal = m.stats.confusion.reduce((s, r) => s + r.reduce((a, v) => a + v, 0), 0);
    return {
      kind: 'iclass-captcha-diagnostics',
      v: 1,
      meta: meta || {},
      engine: engine.describe ? engine.describe() : 'unknown',
      state: stats(),
      thresholds: BRAIN_CFG,
      shadow: m.shadow.join(''),
      activeLog: m.activeLog.join(''),
      fills: m.stats.fills,
      logins: m.stats.logins,
      learned: m.stats.learned,
      confusion: confTotal >= CONFUSION_MIN ? m.stats.confusion : null,
      localMs: { n: ms.length, p50: q(0.5), p90: q(0.9), max: ms.length ? ms[ms.length - 1] : null },
      events: m.stats.log.map(cleanEvent).filter(Boolean).slice(-100),
    };
  }

  return {
    extract, predict, learnAnswer, settleLogin, recordActive,
    settledBefore: (t) => typeof t === 'number' && t > 0 && m.lastT === t, takeNewSamples, retrainFrom, retrainStepper,
    trainDue, trainStepper, markRetrain,
    needsRetrain: () => needsRetrain,
    stats, describe, diagnostics, toJSON,
    encodeSample, decodeSample,
    ready: () => m.active,
    reset: () => { m = fresh(); engine = factory(''); newSamples = []; recent = []; needsRetrain = false; },
  };
}

// 設定頁用：從存起來的字串直接講狀態
function describeLocalBrain(json, opts) {
  try {
    return createLocalBrain(json, opts).describe();
  } catch (_) {
    return '尚未學習。';
  }
}

/* ---------- 匯出／匯入（電腦 ↔ 手機搬移用；含樣本小圖，只給你自己的裝置） ---------- */

function buildLearnedExport(stateJson, storeText, meta) {
  return JSON.stringify({ kind: 'iclass-captcha-learned', v: 1, meta: meta || {}, state: stateJson || '', samples: storeText || '' });
}
/** @returns {{ state:string, samples:string, count:number } | null} */
function parseLearnedExport(text) {
  try {
    const o = JSON.parse(text);
    if (!o || o.kind !== 'iclass-captcha-learned' || o.v !== 1) return null;
    const samples = typeof o.samples === 'string' ? o.samples : '';
    return { state: typeof o.state === 'string' ? o.state : '', samples, count: parseSampleStore(samples).length };
  } catch (_) {
    return null;
  }
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    createLocalBrain, describeLocalBrain, mergeSampleStore, unionSampleStores, parseSampleStore, buildLearnedExport, parseLearnedExport,
    encodeSample, decodeSample, newBrainRev, parseFlow, bumpFlow, cleanEvent, BRAIN_CFG,
  };
}

/*
 * 學習資料工具（設定頁與手機面板共用）：匯出／匯入、診斷檔（重新訓練、清除留在程式裡，畫面上沒有按鈕）。
 * store 介面：get(預設值物件) -> Promise<物件>、set(物件) -> Promise
 * 依賴 local-brain.js（createLocalBrain、unionSampleStores…）與 ocr-engine.js（migrateLegacyState）。
 *
 *   學習資料檔：含驗證碼小圖，只用來搬到你自己的另一台裝置（例如電腦 → 手機）
 *   診斷檔：沒有任何圖片或驗證碼內容，只有次數、毫秒、哪個數字常被認錯成哪個 —— 可以傳給開發者幫忙調整
 */

const DATA_KEYS = { brain: 'localBrain', rev: 'localBrainRev', samples: 'localSamples', legacy: 'localOcr', flow: 'localFlow' };

// 匯入同一時間只做一件，第二次按會被擋下
let dataJobBusy = false;
const BUSY_RESULT = { ok: false, message: '上一個匯入還在進行，請等它做完再按。' };

function dayStamp() {
  const d = new Date();
  const p = (v) => String(v).padStart(2, '0');
  return d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate());
}

async function readLearned(store) {
  const s = await store.get({ [DATA_KEYS.brain]: '', [DATA_KEYS.samples]: '', [DATA_KEYS.legacy]: '' });
  return { state: s[DATA_KEYS.brain] || migrateLegacyState(s[DATA_KEYS.legacy]), samples: s[DATA_KEYS.samples] || '' };
}

async function readFlow(store) {
  const s = await store.get({ [DATA_KEYS.flow]: '' });
  return parseFlow(s[DATA_KEYS.flow]);
}

// 流程計數看得出「某一步一直沒做到」時，在狀態下面多一行短提醒（只看次數）
function flowWarnings(f) {
  const n = (k) => (Number.isInteger(f[k]) && f[k] > 0 ? f[k] : 0);
  const ask = '（請匯出診斷檔給開發者）';
  const out = [];
  // 上次判斷到「登入成功」之後又送出 3 次以上（之前成功過、後來才壞掉的也抓得到）
  if (n('sinceOk') >= 3) out.push('⚠ 最近送出 ' + n('sinceOk') + ' 次都沒認出登入成功' + ask);
  // 腳本只在登入頁跑過：登入後的頁面可能不在 https://iclass.ntunhs.edu.tw/ 底下，或擴充功能沒被允許在那裡執行
  if (n('loginPage') >= 5 && !n('otherPage')) out.push('⚠ 從沒看過登入後的頁面' + ask);
  if (n('settleBadSample') >= 2) out.push('⚠ 驗證碼圖讀不回來 ' + n('settleBadSample') + ' 次' + ask);
  const recErr = n('pendingWriteFail') + n('submitError') + n('brainError') + n('settleError');
  if (recErr) out.push('⚠ 記錄登入結果出錯 ' + recErr + ' 次' + ask);
  const trainErr = n('trainError') + n('retrainError');
  if (trainErr) out.push('⚠ 訓練出錯 ' + trainErr + ' 次' + ask);
  if (n('saveError')) out.push('⚠ 存檔失敗 ' + n('saveError') + ' 次' + ask);
  // 不是錯誤：訓練一直沒做完（每次都太快離開頁面）
  if (n('trainStart') >= 3 && !n('trainDone') && !trainErr) out.push('ℹ 訓練開始 ' + n('trainStart') + ' 次都沒做完' + ask);
  return out;
}

async function describeLearned(store) {
  const { state } = await readLearned(store);
  const warn = flowWarnings(await readFlow(store));
  return describeLocalBrain(state) + (warn.length ? '\n' + warn.join('\n') : '');
}

async function exportLearned(store, meta) {
  const { state, samples } = await readLearned(store);
  return { filename: 'iclass-captcha-學習資料-' + dayStamp() + '.json', text: buildLearnedExport(state, samples, meta) };
}

/**
 * 匯入＝合併：檔案裡的樣本加進這台裝置的樣本庫（同一張圖只留一筆），兩邊學的加在一起，什麼都不會被蓋掉。
 * 合併後模型要用全部的樣本重建：這裡只做記號，真正的重建在下次打開 iClass 時分段做（每段存檔，換頁接著做）。
 * 學習次數、登入次數這些統計，留「學得比較多」那邊的。
 */
async function importLearned(store, text) {
  const data = parseLearnedExport(text);
  if (!data) return { ok: false, message: '這不是本工具匯出的學習資料檔。' };
  if (dataJobBusy) return BUSY_RESULT;
  dataJobBusy = true;
  try {
    const cur = await readLearned(store);
    const merged = unionSampleStores(cur.samples, data.samples);
    if (!merged.added) return { ok: true, message: '沒有新的：這些都已經學過了' };
    const curN = cur.state ? createLocalBrain(cur.state).stats().trained : 0;
    const fileN = data.state ? createLocalBrain(data.state).stats().trained : 0;
    const brain = createLocalBrain(fileN > curN ? data.state : cur.state);
    brain.markRetrain(merged.total);
    // 新的版本號：開著的登入頁手上的舊資料不會再蓋過匯入的
    await store.set({ [DATA_KEYS.brain]: brain.toJSON(), [DATA_KEYS.rev]: newBrainRev(), [DATA_KEYS.samples]: merged.text, [DATA_KEYS.legacy]: '' });
    return { ok: true, message: '已匯入 ' + merged.added + ' 張，共 ' + merged.total + ' 張（開 iClass 時自動重建模型）' };
  } finally {
    dataJobBusy = false;
  }
}

async function exportDiagnostics(store, meta) {
  const { state, samples } = await readLearned(store);
  const d = createLocalBrain(state).diagnostics(meta);
  d.sampleStore = { count: parseSampleStore(samples).length };
  // 每一步各做到幾次：送出登入 → 下一頁讀到送出紀錄 → 判斷成敗 → 存檔 → 整理模型（只有次數）
  d.flow = await readFlow(store);
  return { filename: 'iclass-captcha-診斷-' + dayStamp() + '.json', text: JSON.stringify(d, null, 1) };
}

/** 用樣本庫從頭重建模型（畫面上沒有按鈕；下次開 iClass 時分段做） */
async function retrainNow(store) {
  if (dataJobBusy) return BUSY_RESULT;
  dataJobBusy = true;
  try {
    const { state, samples } = await readLearned(store);
    const n = parseSampleStore(samples).length;
    if (!n) return { ok: false, message: '樣本庫是空的，沒有東西可以重建。' };
    const brain = createLocalBrain(state);
    brain.markRetrain(n);
    await store.set({ [DATA_KEYS.brain]: brain.toJSON(), [DATA_KEYS.rev]: newBrainRev() });
    return { ok: true, message: '開 iClass 時會用 ' + n + ' 張樣本重建模型。' };
  } finally {
    dataJobBusy = false;
  }
}

async function clearLearned(store) {
  // 每一步的次數（localFlow）也一起歸零，清除後的提醒和診斷檔從頭算
  await store.set({ [DATA_KEYS.brain]: '', [DATA_KEYS.rev]: newBrainRev(), [DATA_KEYS.samples]: '', [DATA_KEYS.legacy]: '', [DATA_KEYS.flow]: '' });
}

// 下載成檔案（電腦：存到「下載」；iPhone Safari：存到「檔案」App）
function downloadText(filename, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.rel = 'noopener';
  a.style.display = 'none';
  (document.body || document.documentElement).appendChild(a);
  a.click();
  setTimeout(() => { a.remove(); URL.revokeObjectURL(url); }, 5000);
}

// 讓使用者選一個檔案，回傳文字內容（取消則回傳 null）
function pickTextFile() {
  return new Promise((resolve) => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.json,application/json,text/plain';
    input.style.display = 'none';
    input.addEventListener('change', async () => {
      const f = input.files && input.files[0];
      input.remove();
      resolve(f ? await f.text() : null);
    }, { once: true });
    (document.body || document.documentElement).appendChild(input);
    input.click();
  });
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { DATA_KEYS, readLearned, readFlow, flowWarnings, describeLearned, exportLearned, importLearned, exportDiagnostics, retrainNow, clearLearned };
}

/*
 * iClass 登入頁驗證碼：偵測 → 讀取「畫面上已載入」的圖片 → 本機辨識（必要時再問 Gemini）→ 填入輸入框
 *
 * 重要：絕對不能重新 fetch 驗證碼網址（secimg.php）。每請求一次伺服器就換一組答案（已實測：
 * 同一個 session 連續要 3 次，3 張全不同），重新抓到的圖會跟畫面上那張不同，填進去必錯。
 * 所以這裡用 canvas 讀目前顯示的那張。也絕對不會自己按「登入」或碰帳號密碼欄位。
 *
 * 速度（目標：跟瀏覽器自動填密碼一樣，頁面一出來就填好）：
 *   - 腳本在 document_start 就開始跑，同時就去讀本機學到的資料（不等頁面）
 *   - 用 MutationObserver 一等到驗證碼圖片出現就掛上 load 監聽，不必等整頁載完
 *   - 圖片一載入就「同步」讀像素、本機辨識、填入；中間沒有任何網路請求或 await
 *   - Gemini 永遠不會擋住填入：本機有把握就不問 Gemini；沒把握時本機先填猜測（夠常猜對才填），
 *     Gemini 在背景確認、必要時更正（你還沒自己動手輸入的話）。可以在設定裡完全關掉 Gemini（純本機）。
 *
 * 學習（越用越準）：
 *   - 登入成功 = 你送出的驗證碼一定是對的 → 下一頁載入時把那張圖和答案學起來（不需要 Gemini）
 *   - Gemini 的答案也會學（約 95% 正確，少數錯的會被其他樣本蓋過）
 *   - 本機有把握而填的答案，如果你改過才登入成功、或原封不動送出卻又回到登入頁，就記一次「可能錯」；
 *     最近錯太多次會自動退回學習階段
 *   「送出中」的紀錄存在這個分頁的 sessionStorage（只有學校的驗證碼圖和你送出的那幾個數字，沒有帳號密碼），
 *   下一頁載入時就刪掉；超過 2 分鐘沒結果也作廢。
 *
 * host 介面（由各平台的膠水程式提供）：
 *   solve(imageB64, { expectedLen, mime }) -> Promise<{ ok, digits?, ms?, code?, message? }>
 *   loadLocal?()    -> Promise<{ localMode, geminiAssist, json, rev }>   腳本一啟動就呼叫
 *   saveLocal?(json)-> Promise                                 本機學習狀態有變動時呼叫
 *   addSamples?(records) -> Promise                            新學到的樣本（原始灰階圖＋答案），給匯出、重新訓練用
 *   loadSamples?()  -> Promise<string>                         讀樣本庫（訓練時複習舊的、換新版引擎後重建）
 *   noteFlow?(name, errName?) -> Promise                       流程計數 +1（診斷用，只有次數，見 local-brain.js 的 bumpFlow）
 *   isEnabled?()    -> Promise<boolean>                        （沒有 loadLocal 的舊介面才用）
 *   openSettings?() -> void
 *   onReady?(els)   -> void   找到驗證碼元素之後呼叫（不論是否停用）
 *   warmup?()       -> void   要用 Gemini 時，找到驗證碼元素後立刻呼叫，用來預先建立連線
 */

// 這些選擇器直接取自學校登入頁的 HTML
const ICLASS_SELECTORS = {
  img: '#captcha img.js-captcha',
  input: '#captcha input[name="captcha"]',
  refresh: '#captcha .js-refresh-captcha',
  badgeParent: '#captcha .fs-form-control',
};

const CORE_CONFIG = {
  MAX_AUTO_REFRESH: 2, // Gemini 回傳格式不對時，最多自動換幾次圖（避免狂燒 API 額度）
  MIN_RENDER_WIDTH: 300, // 原圖太小時先放大再送 Gemini，辨識比較準
  JPEG_QUALITY: 0.92, // 送出的圖用 JPEG（約 10KB），比 PNG（約 65KB）上傳快很多
  FIND_GRACE_MS: 1000, // 頁面解析完畢後，再多等這麼久找不到就放棄（非登入頁）
  FIND_MAX_MS: 15000, // 無論如何的等待上限
  PENDING_KEY: '__iclassCaptchaPending', // sessionStorage：送出後、等下一頁判斷登入成敗
  PENDING_MAX_AGE_MS: 120000,
  SAME_PAGE_FAIL_MS: 30000, // 送出後這麼久內同一頁又換了新驗證碼 → 視為登入失敗（AJAX 登入）
};

/* ---------- 小工具 ---------- */

// 驗證碼圖片和輸入框一出現就回傳（不輪詢，不等整頁載完）
function waitForElements() {
  return new Promise((resolve) => {
    const find = () => {
      const img = document.querySelector(ICLASS_SELECTORS.img);
      const input = document.querySelector(ICLASS_SELECTORS.input);
      return img && input ? { img, input } : null;
    };

    const first = find();
    if (first) return resolve(first);

    let done = false;
    const observer = new MutationObserver(() => {
      const f = find();
      if (f) finish(f);
    });
    function finish(value) {
      if (done) return;
      done = true;
      observer.disconnect();
      resolve(value);
    }
    observer.observe(document, { childList: true, subtree: true });

    const giveUp = () => finish(find());
    setTimeout(giveUp, CORE_CONFIG.FIND_MAX_MS);
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', () => setTimeout(giveUp, CORE_CONFIG.FIND_GRACE_MS), { once: true });
    } else {
      setTimeout(giveUp, CORE_CONFIG.FIND_GRACE_MS);
    }
  });
}

// 驗證碼長度寫在圖片網址的 charLens 參數裡（目前是 6）
function expectedLength(img) {
  try {
    const n = parseInt(new URL(img.src, location.href).searchParams.get('charLens'), 10);
    if (n >= 1 && n <= 10) return n;
  } catch (_) {
    /* 取不到就用預設值 */
  }
  return 6;
}

// 把目前畫面上的驗證碼畫到 canvas，回傳 { b64, mime }（b64 不含 data: 前綴）— 送 Gemini 用
function captureImage(img) {
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  if (!img.complete || !w || !h) return null;

  const scale = Math.min(4, Math.max(1, Math.round(CORE_CONFIG.MIN_RENDER_WIDTH / w)));
  const c = document.createElement('canvas');
  c.width = w * scale;
  c.height = h * scale;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#fff'; // JPEG 沒有透明度，先墊白底
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, c.width, c.height);
  const url = c.toDataURL('image/jpeg', CORE_CONFIG.JPEG_QUALITY);
  return { b64: url.slice(url.indexOf(',') + 1), mime: 'image/jpeg' };
}

// 本機辨識用：以原始大小讀出灰階像素（不放大、不壓縮，幾毫秒內完成）
let grayCanvas = null;
function captureGray(img) {
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  if (!img.complete || !w || !h || typeof grayFromRGBA !== 'function') return null;
  if (!grayCanvas) grayCanvas = document.createElement('canvas');
  grayCanvas.width = w;
  grayCanvas.height = h;
  const ctx = grayCanvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#fff'; // 和送 Gemini 的圖一樣墊白底，透明 PNG 也一致
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0);
  return { gray: grayFromRGBA(ctx.getImageData(0, 0, w, h).data, w, h), w, h };
}

// 用原生 setter 寫值再補事件，讓頁面上的 jQuery / 驗證程式也看得到變化
function setInputValue(input, value) {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
  setter.call(input, value);
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new Event('change', { bubbles: true }));
}

// 「送出中」紀錄：同步讀寫（送出後頁面馬上換頁，非同步的儲存可能來不及寫完）。
// 讀的時候先不刪：判斷出成敗時先同步標上 settled（1 成功、2 失敗），等學習資料真的存好才刪。
// 這一頁如果存檔前就換頁（例如登入後先經過一個馬上跳走的頁面），下一頁照標記的結果再記一次
// stale = 有紀錄但已經過期或壞掉（丟掉；診斷檔會記一筆，看得出「送出後太久才回到 iClass」）
function peekPendingInfo() {
  try {
    const text = sessionStorage.getItem(CORE_CONFIG.PENDING_KEY);
    if (text === null) return { rec: null, stale: false };
    let rec = null;
    try {
      rec = JSON.parse(text);
    } catch (_) {
      rec = null;
    }
    if (!rec || typeof rec.t !== 'number' || Date.now() - rec.t > CORE_CONFIG.PENDING_MAX_AGE_MS) {
      sessionStorage.removeItem(CORE_CONFIG.PENDING_KEY);
      return { rec: null, stale: true };
    }
    return { rec, stale: false };
  } catch (_) {
    return { rec: null, stale: false };
  }
}
function peekPending() {
  return peekPendingInfo().rec;
}
function putPending(rec) {
  try {
    sessionStorage.setItem(CORE_CONFIG.PENDING_KEY, JSON.stringify(rec));
    return true;
  } catch (_) {
    return false;
  }
}
function dropPending() {
  try {
    sessionStorage.removeItem(CORE_CONFIG.PENDING_KEY);
  } catch (_) {
    /* 沒有 sessionStorage 就算了 */
  }
}
// 只刪「送出時間是 t 的那一筆」：存檔期間你又送出了一次的話，新的那筆要留著
function dropPendingIf(t) {
  try {
    const text = sessionStorage.getItem(CORE_CONFIG.PENDING_KEY);
    if (text === null) return;
    let rec = null;
    try {
      rec = JSON.parse(text);
    } catch (_) {
      rec = null;
    }
    if (!rec || rec.t === t) sessionStorage.removeItem(CORE_CONFIG.PENDING_KEY);
  } catch (_) {
    /* 沒有 sessionStorage 就算了 */
  }
}

// 狀態提示：放在 closed shadow DOM 裡，不會被頁面樣式影響，頁面 JS 也碰不到
function createBadge(parent) {
  const host = document.createElement('div');
  host.setAttribute('data-iclass-captcha-badge', '');
  host.style.cssText = 'display:block;margin:6px 0 2px;';
  const root = host.attachShadow({ mode: 'closed' });

  const style = document.createElement('style');
  style.textContent =
    '.box{font:13px/1.5 system-ui,-apple-system,"Segoe UI","Noto Sans TC",sans-serif;color:#57606a;' +
    'display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center}' +
    '.box[data-state=ok]{color:#1a7f37}.box[data-state=warn]{color:#9a6700}.box[data-state=error]{color:#cf222e}' +
    'button{font:inherit;color:#0969da;background:#fff;border:1px solid #d0d7de;border-radius:6px;' +
    'padding:3px 10px;min-height:30px;cursor:pointer}' +
    '@media (pointer:coarse){button{min-height:36px;padding:4px 14px}}';

  const box = document.createElement('div');
  box.className = 'box';
  const msg = document.createElement('span');
  const actions = document.createElement('span');
  actions.style.cssText = 'display:inline-flex;gap:8px';
  box.append(msg, actions);
  root.append(style, box);
  parent.appendChild(host);

  return {
    show(state, message, acts) {
      console.debug('[iclass-captcha]', state, message);
      host.style.display = 'block';
      box.dataset.state = state;
      msg.textContent = message;
      actions.replaceChildren();
      (acts || []).forEach((a) => {
        const b = document.createElement('button');
        b.type = 'button'; // 在 <form> 裡，務必不要變成 submit
        b.textContent = a.label;
        b.addEventListener('click', (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          a.onClick();
        });
        actions.appendChild(b);
      });
    },
    hide() {
      host.style.display = 'none';
    },
  };
}

/* ---------- 主流程 ---------- */


async function start(host) {
  // 上一頁送出的登入結果：同步讀出（換頁後第一件事）
  const pendingInfo = peekPendingInfo();
  const pending = pendingInfo.rec;

  // 一啟動就去讀設定與本機學習資料，和頁面載入同時進行；等圖片出現時通常早就讀好了
  const settingsP = host.loadLocal
    ? Promise.resolve()
      .then(() => host.loadLocal())
      .then((s) => s || {}, () => ({}))
    : Promise.resolve(null);

  const elsP = waitForElements();

  let enabled = true;
  let geminiAssist = true; // 本機沒把握時，背景問 Gemini（關掉 = 純本機，完全不連網）
  let brain = null; // 本機辨識；關閉本機模式或環境不支援時為 null
  let brainErr = null;
  const settings = await settingsP;
  if (settings) {
    enabled = settings.enabled !== false;
    geminiAssist = settings.geminiAssist !== false;
    if (enabled && settings.localMode !== false && typeof createLocalBrain === 'function') {
      try {
        brain = createLocalBrain(settings.json || '');
      } catch (e) {
        brain = null;
        brainErr = e || new Error();
      }
    }
  } else if (host.isEnabled) {
    // 舊介面：設定在背景讀取，不擋住辨識；真的被停用時，後續會被各自的檢查擋下
    Promise.resolve()
      .then(() => host.isEnabled())
      .then((v) => { enabled = v !== false; }, () => {});
  }

  // 流程計數（診斷用，見 local-brain.js 的 bumpFlow）：只記次數，停用時不記
  const note = (name, err) => {
    if (!enabled || !host.noteFlow) return;
    try {
      Promise.resolve(host.noteFlow(name, err ? String(err.name || 'Error') : undefined)).catch(() => {});
    } catch (_) {
      /* 診斷用，記不了就算了 */
    }
  };
  if (brainErr) note('brainError', brainErr);
  if (pendingInfo.rec && !pendingInfo.rec.settled) note('pending');
  if (pendingInfo.stale) note('pendingOld');

  // 存檔：排隊一筆一筆寫；寫之前比對存檔的版本號（見 local-brain.js 的 newBrainRev）。
  // 這頁開著的時候別處改過學習資料（另一個分頁登入、設定裡清除／匯入／重新訓練）→ 不拿這頁的舊資料蓋過去，
  // 改讀存檔裡新的（這頁剛學的這一筆就放棄；清除過的資料不會因此又跑回來）
  let brainRev = settings && typeof settings.rev === 'string' ? settings.rev : '';
  let saving = Promise.resolve();
  const reloadBrain = async () => {
    try {
      const s = host.loadLocal ? (await host.loadLocal()) || {} : {};
      brain = createLocalBrain(s.json || '');
      brainRev = typeof s.rev === 'string' ? s.rev : '';
      console.debug('[iclass-captcha] 學習資料在別處改過，這頁改用最新的');
    } catch (e) {
      brain = null;
      note('brainError', e || new Error());
    }
  };
  // 回傳 Promise<boolean>：這次的學習資料有沒有真的存進去
  const persist = () => {
    if (!brain) return Promise.resolve(false);
    const b = brain;
    saving = saving.then(async () => {
      if (b !== brain) return false; // 已經換成存檔裡較新的
      const json = b.toJSON();
      const fresh = b.takeNewSamples();
      const rev = typeof newBrainRev === 'function' ? newBrainRev() : String(Date.now());
      const ok = host.saveLocal ? (await host.saveLocal(json, brainRev, rev)) !== false : true;
      if (!ok) {
        note('saveConflict');
        await reloadBrain();
        return false;
      }
      brainRev = rev;
      if (fresh.length && host.addSamples) await host.addSamples(fresh);
      return true;
    }).catch((e) => {
      note('saveError', e || new Error()); // 存不了就算了，下次重新學（診斷檔看得到）
      return false;
    });
    return saving;
  };

  // 即時訓練：學到新答案（AI 辨識的回答、登入確認的答案）就馬上整理進模型，在哪一頁都做。
  // 分小段做（每段之間讓瀏覽器喘口氣，畫面、打字照常），同一時間只跑一個；跑的途中又學到新的，跑完再來一輪。
  // 做到一半換頁也沒關係：「還沒整理」的張數有存檔，下一頁接著做。
  // 回傳 { ok, err }：出錯就停
  const runJob = (job, budgetMs, label) => new Promise((resolve) => {
    const tick = () => {
      let finished = true;
      try {
        finished = job.step(budgetMs);
      } catch (e) {
        console.debug('[iclass-captcha] ' + label + '失敗', e);
        resolve({ ok: false, err: e || new Error() });
        return;
      }
      if (finished) resolve({ ok: true, err: null });
      else setTimeout(tick, 16);
    };
    tick();
  });
  let training = false;
  let trainAgain = false;
  let replayNoted = false;
  async function trainNow() {
    let step = 'train'; // 出錯時記在哪一步（讀樣本庫失敗算重建的錯）
    try {
      // 換新版引擎／匯入合併後的重建：一段一段做，每段存檔（換頁接著做，不會從頭來）；做完再即時訓練
      for (let round = 0; round < 2000 && brain; round++) {
        trainAgain = false;
        const b = brain;
        if (b.needsRetrain()) {
          if (!host.loadSamples) return;
          step = 'retrain';
          if (!replayNoted) { replayNoted = true; note('retrainStart'); }
          const text = await host.loadSamples();
          if (b !== brain) continue; // 存檔時發現別處改過學習資料，已經換成最新的
          const r = await runJob(b.retrainStepper(text || ''), 8, '重建模型');
          if (!r.ok) { note('retrainError', r.err); return; }
          if (b === brain) await persist();
          if (!b.needsRetrain()) note('retrainDone');
          continue;
        }
        if (!b.trainDue()) return;
        step = 'train';
        note('trainStart');
        const t0 = performance.now();
        const text = host.loadSamples ? await host.loadSamples() : '';
        if (b !== brain) continue;
        const r = await runJob(b.trainStepper(text || ''), 8, '整理模型');
        note(r.ok ? 'trainDone' : 'trainError', r.err);
        if (!r.ok) return;
        if (b === brain) await persist();
        console.debug('[iclass-captcha] 模型整理完成', Math.round(performance.now() - t0), 'ms');
        if (!trainAgain && b === brain && !b.trainDue()) return;
      }
    } catch (e) {
      note(step + 'Error', e || new Error());
      console.debug('[iclass-captcha] 訓練失敗', e);
    }
  }
  const trainSoon = () => {
    if (!brain) return;
    if (training) {
      trainAgain = true;
      return;
    }
    training = true;
    setTimeout(() => {
      trainNow().then(() => { training = false; }, () => { training = false; });
    }, 0);
  };

  // 提示文字：越短越好，只在需要你注意時才出現
  const GUESS_TEXT = '本機猜的，可能有錯';
  const noFillText = () => {
    if (!brain) return '本機與 AI 辨識都關了，請自己輸入';
    return brain.ready() ? '本機沒把握，請自己輸入' : '本機還沒學會，請自己輸入';
  };
  const aiErrText = (res) => {
    const short = { 'no-key': '沒有 API key', 'bad-key': 'API key 不對', 'bad-model': '模型不能用', timeout: 'AI 沒回應', network: '連不上 AI', quota: 'AI 額度用完了', server: 'AI 暫時有問題' };
    return short[res.code] || 'AI 辨識失敗';
  };

  // 上一頁送出的結果：這一頁沒有登入表單 = 登入成功；又出現登入表單 = 失敗
  // how = 'ajax'：送出後沒換頁、同一頁換了新圖（AJAX 登入失敗）
  function settlePending(rec, success, how) {
    if (!rec) return null;
    // 上一頁已經判斷過、但還沒存好就換頁的：照當時的判斷結果再記一次（不看這一頁有沒有登入表單）
    const again = rec.settled === 1 || rec.settled === 2;
    const ok = again ? rec.settled === 1 : success;
    if (!brain) {
      dropPending();
      note('settleNoBrain');
      return null;
    }
    if (brain.settledBefore(rec.t)) {
      // 其實已經存好了（上一頁存完、還沒來得及刪紀錄就換頁）→ 不重複記
      dropPendingIf(rec.t);
      note('settleDup');
      return null;
    }
    if (again) note('settleRetry');
    else putPending({ ...rec, settled: ok ? 1 : 2 }); // 同步先標記：這頁如果存檔前就換頁，下一頁接著記
    try {
      const out = brain.settleLogin(rec, ok);
      note(how === 'ajax' ? 'settleFailAjax' : ok ? 'settleOk' : 'settleFail');
      if (out && out.skipped) note(out.bad === 'value' ? 'settleBadValue' : 'settleBadSample');
      const b = brain;
      persist()
        .then((saved) => {
          if (saved) return dropPendingIf(rec.t);
          // 存檔時發現別處改過學習資料（已改讀最新的）→ 在最新的資料上再記一次這筆結果
          if (brain && brain !== b && !brain.settledBefore(rec.t)) {
            note('settleReapply');
            brain.settleLogin(rec, ok);
            return persist().then((again2) => {
              if (again2) dropPendingIf(rec.t);
            });
          }
          return undefined;
        })
        .catch(() => {});
      trainSoon();
      console.debug('[iclass-captcha] login result', { success: ok, ...out });
      return out;
    } catch (e) {
      dropPendingIf(rec.t); // 這筆會一直出錯的話，不要每一頁都再試
      note('settleError', e || new Error());
      console.debug('[iclass-captcha] 登入結果學習失敗', e);
      return null;
    }
  }
  // 判斷時機：頁面 HTML 解析完（DOMContentLoaded）還沒有登入表單 = 成功（學校的登入表單寫在 HTML 裡，不會晚出現）；
  // 一看到登入表單 = 失敗。不必等到「找不到表單」的寬限時間結束，登入後頁面馬上又跳走也來得及
  let pendingRec = pending;
  const formNow = () => !!(document.querySelector(ICLASS_SELECTORS.img) && document.querySelector(ICLASS_SELECTORS.input));
  const settleOnce = (success) => {
    if (!pendingRec) return;
    const rec = pendingRec;
    pendingRec = null;
    settlePending(rec, success);
  };
  if (pendingRec) {
    if (formNow()) settleOnce(false);
    else if (document.readyState !== 'loading') settleOnce(true);
    else document.addEventListener('DOMContentLoaded', () => settleOnce(!formNow()), { once: true });
  }

  // 有還沒整理的（上一頁沒做完、剛換新版引擎）：不是登入頁就在 HTML 解析完時馬上做；登入頁等圖片填好、1.5 秒後再做
  if (brain) {
    const leftover = () => { if (!formNow()) trainSoon(); };
    if (document.readyState !== 'loading') leftover();
    else document.addEventListener('DOMContentLoaded', leftover, { once: true });
  }

  const els = await elsP;
  settleOnce(!els);
  note(els ? 'loginPage' : 'otherPage');
  if (els && brain) setTimeout(trainSoon, 1500);

  if (!els) return; // 不是登入頁
  const { img, input } = els;

  if (host.onReady) host.onReady(els);
  if (!enabled) return;
  if (geminiAssist && host.warmup && !(brain && brain.ready())) host.warmup(); // 可能要用 Gemini，趁圖片還在載入先把連線建好

  let badge = null;
  // 填好了（ok）不顯示任何字；辨識中顯示「辨識中…」；要你注意時（warn / error）出現一行短字
  const BUSY_TEXT = '辨識中…';
  const say = (state, message, acts) => {
    if (state === 'ok') {
      if (badge) badge.hide();
      return;
    }
    if (!badge) badge = createBadge(document.querySelector(ICLASS_SELECTORS.badgeParent) || input.parentElement);
    badge.show(state, message, acts);
  };

  let seq = 0; // 第幾張圖（網站每換一張就加 1）
  let tImage = performance.now(); // 這張圖出現的時間，用來算「從出現到填好」花了多久
  let typedSince = false; // 這張圖出現後，使用者是否自己動手輸入過
  let autoRefreshes = 0; // 連續「格式不對 → 自動換圖」的次數
  let busy = false; // Gemini 請求進行中（同一時間只送一個，避免浪費額度）
  let latest = null; // 最新一張等 Gemini 的圖
  let current = null; // 目前這張圖的處理紀錄（送出時用）
  let submitted = null; // 這一頁送出後還沒有結果的紀錄（AJAX 登入失敗時，網站會在同一頁換圖）
  // 診斷計數：同一張圖按鈕點擊、Enter、submit 可能各觸發一次，每種只算一次
  let notedSeq = -1;
  const notedNames = new Set();
  const noteOnce = (name, err) => {
    if (notedSeq !== seq) {
      notedSeq = seq;
      notedNames.clear();
    }
    if (notedNames.has(name)) return;
    notedNames.add(name);
    note(name, err);
  };
  let manualRefreshAt = -Infinity; // 你自己按「換一張」的時間：那次換圖不算登入失敗
  document.addEventListener('click', (e) => {
    if (e.target && e.target.closest && e.target.closest(ICLASS_SELECTORS.refresh)) manualRefreshAt = performance.now();
  }, true);

  // e.isTrusted 才是真人輸入；我們自己 dispatch 的事件是 false
  input.addEventListener('input', (e) => {
    if (e.isTrusted) typedSince = true;
  });

  function refreshImage() {
    manualRefreshAt = performance.now();
    const link = document.querySelector(ICLASS_SELECTORS.refresh);
    if (link) {
      link.click(); // 走網站自己的換圖邏輯，換完會觸發 img 的 load
    } else {
      const u = new URL(img.src, location.href);
      u.searchParams.set('t', String(Date.now()));
      img.src = u.toString();
    }
  }

  const settingsAction = host.openSettings ? [{ label: '設定', onClick: host.openSettings }] : [];
  const refreshAction = { label: '換一張', onClick: () => { autoRefreshes = 0; refreshImage(); } };

  /*
   * 同步完成：讀像素 → 本機辨識 → 有把握（或夠常猜對）就立刻填入 → 需要的話準備送 Gemini 的圖。
   * 整段沒有 await，所以圖片一載入、這一輪事件處理結束前欄位就已經填好。
   */
  function snapshot() {
    const n = expectedLength(img);
    const tStart = performance.now();
    let sample = null;
    let pred = null;
    try {
      const g = brain ? captureGray(img) : null;
      if (g) {
        sample = brain.extract(g.gray, g.w, g.h, n);
        pred = brain.predict(sample);
      }
    } catch (e) {
      console.debug('[iclass-captcha] 本機辨識失敗', e);
      sample = null;
      pred = null;
    }
    const localMs = performance.now() - tStart;

    typedSince = false;
    let fillKind = 'none'; // confident：本機有把握 | guess：本機猜測（還在學） | none：本機不填
    if (pred && pred.digits.length === n && /^[0-9]+$/.test(pred.digits)) {
      if (pred.confident) fillKind = 'confident';
      else if (pred.canGuess) fillKind = 'guess';
    }
    const filled = fillKind === 'none' ? '' : pred.digits;
    const needGemini = fillKind !== 'confident' && geminiAssist;

    if (fillKind !== 'none') {
      setInputValue(input, filled);
      const pageMs = performance.now();
      console.debug('[iclass-captcha] timing', { path: 'local-' + fillKind, localMs: Math.round(localMs), sinceImageMs: Math.round(pageMs - tImage), sincePageStartMs: Math.round(pageMs) });
      if (fillKind === 'confident') say('ok');
      else if (needGemini) say('busy', BUSY_TEXT); // 猜的先填上，AI 確認中
      else say('warn', GUESS_TEXT, [refreshAction]);
    } else if (!needGemini) {
      say('warn', noFillText(), settingsAction);
    }

    const shot = needGemini ? captureImage(img) : null; // 送 Gemini 的圖（放大＋JPEG），在本機填好之後才做，不拖慢填入
    return { seq, n, sample, pred, fillKind, filled, localMs, needGemini, b64: shot && shot.b64, mime: shot && shot.mime, geminiLabel: null, observed: false };
  }

  function onNewImage() {
    if (!enabled) return;
    // 送出後沒換頁、同一頁又出現新驗證碼 → 登入失敗（AJAX 登入）；你自己按「換一張」的不算
    const manual = performance.now() - manualRefreshAt < 3000;
    if (submitted && !manual && performance.now() - submitted.at < CORE_CONFIG.SAME_PAGE_FAIL_MS) {
      settlePending(submitted.rec, false, 'ajax');
    }
    submitted = null;

    let snap;
    try {
      snap = snapshot();
    } catch (e) {
      say('error', '讀不到驗證碼圖片');
      return;
    }
    current = snap;
    if (!snap.needGemini || !snap.b64) return;
    latest = snap;
    if (!busy) runGemini();
    else say('busy', BUSY_TEXT);
  }

  async function runGemini() {
    const snap = latest;
    if (!snap || busy) return;
    busy = true;
    if (snap.seq === seq) say('busy', BUSY_TEXT);

    let res;
    try {
      res = await host.solve(snap.b64, { expectedLen: snap.n, mime: snap.mime });
    } catch (e) {
      res = { ok: false, code: 'internal', message: String((e && e.message) || e) };
    }
    busy = false;
    res = res || { ok: false, code: 'internal', message: '沒有回應。' };

    if (res.code === 'disabled') {
      enabled = false;
      if (badge) badge.hide();
      return;
    }
    if (res.code === 'assist-off') {
      // 這頁開著時在設定裡關掉了「AI 辨識」：圖沒有送出去，這一頁之後也不再問 Gemini
      geminiAssist = false;
      if (snap.seq === seq && !typedSince) {
        if (snap.fillKind === 'guess') say('warn', GUESS_TEXT, [refreshAction]);
        else say('warn', noFillText(), settingsAction);
      }
      return;
    }

    // 學習：Gemini 回答的就是「送出的那張圖」，所以即使網站已經換圖，這組（圖, 答案）仍然可以學
    let justActivated = false;
    if (res.ok && brain && snap.sample) {
      try {
        justActivated = brain.learnAnswer(snap.sample, res.digits, { source: 'gemini', pred: snap.pred }).justActivated;
        snap.geminiLabel = res.digits;
        snap.observed = true;
        persist();
        trainSoon();
      } catch (e) {
        console.debug('[iclass-captcha] 本機學習失敗', e);
      }
    }

    // 辨識期間網站已經換了新圖 → 這個答案不填，改處理新圖
    if (snap.seq !== seq) {
      if (latest && latest !== snap && latest.seq === seq && latest.needGemini) return runGemini();
      return;
    }

    const totalMs = Math.round(performance.now() - tImage);
    console.debug('[iclass-captcha] timing', { path: snap.fillKind === 'guess' ? 'guess+gemini' : 'gemini', apiMs: res.ms, totalMs, sincePageStartMs: Math.round(performance.now()), meta: res.meta });
    if (justActivated) console.debug('[iclass-captcha] 本機辨識學會了');

    /* ---- 本機已經先填了猜測：Gemini 只是確認／更正 ---- */
    if (snap.fillKind === 'guess') {
      if (!res.ok) {
        // 確認失敗不影響已填入的猜測；也不自動換圖（那會把填好的答案作廢）
        say('warn', GUESS_TEXT + '（' + aiErrText(res) + '）', [refreshAction].concat(res.code === 'no-key' || res.code === 'bad-key' ? settingsAction : []));
        return;
      }
      if (res.digits === snap.filled) {
        say('ok');
      } else if (typedSince) {
        say('warn', 'AI 認為是 ' + res.digits + '，沒覆蓋你輸入的', [refreshAction]);
      } else if (input.value === snap.filled) {
        setInputValue(input, res.digits);
        say('ok');
      } else {
        say('warn', 'AI 認為是 ' + res.digits + '，沒覆蓋你輸入的', [refreshAction]);
      }
      return;
    }

    /* ---- Gemini 是主力（本機還沒學會、猜不準，或本機模式關閉） ---- */
    if (res.ok) {
      autoRefreshes = 0;
      if (!typedSince) setInputValue(input, res.digits); // 你已經自己輸入了就不覆蓋
      say('ok');
      return;
    }

    const code = res.code;
    console.debug('[iclass-captcha] AI 辨識失敗', code, res.message);
    const retry = () => { const s = snapshot(); current = s; latest = s.needGemini && s.b64 ? s : latest; runGemini(); };

    // 模型回的不是 N 位數字：圖可能太糊，換一張再試（有次數上限）
    if (code === 'bad-format' || code === 'empty') {
      if (autoRefreshes < CORE_CONFIG.MAX_AUTO_REFRESH) {
        autoRefreshes++;
        say('busy', BUSY_TEXT);
        refreshImage();
        return;
      }
      autoRefreshes = 0;
      say('warn', '辨識失敗，請自己輸入', [
        { label: '再試一次', onClick: retry },
        { label: '換一張', onClick: refreshImage },
      ]);
      return;
    }

    // 其他錯誤（key 錯、額度、網路…）不自動重試，避免白白消耗額度
    if (code === 'no-key' || code === 'bad-key' || code === 'bad-model') {
      say('warn', aiErrText(res) + '，請自己輸入', settingsAction);
    } else if (code === 'internal') {
      say('error', aiErrText(res));
    } else {
      say('error', aiErrText(res), [{ label: '重試', onClick: retry }].concat(settingsAction));
    }
  }

  /*
   * 送出時記下「這張圖 + 送出的數字」：下一頁沒有登入表單 = 登入成功 = 這個答案一定對。
   * 只讀驗證碼欄位，不讀帳號密碼。按鈕點擊、Enter、表單 submit 都記（同一張圖重複記只會覆蓋）。
   */
  // 沒記下來的原因也各記一次次數（診斷檔分得出「沒偵測到送出」和「偵測到了但這筆不能用」）
  function recordSubmit() {
    if (!brain) return noteOnce('submitNoBrain');
    const value = String(input.value || '').trim();
    const snap = current && current.seq === seq ? current : null;
    const n = snap ? snap.n : expectedLength(img);
    if (value.length !== n || !/^[0-9]+$/.test(value)) {
      if (value) noteOnce('submitBadValue'); // 空的不算（例如在帳號欄按 Enter）
      return undefined;
    }
    try {
      let sample = snap && snap.sample;
      if (!sample) {
        const g = captureGray(img);
        if (!g) return noteOnce('submitNoImage');
        sample = brain.extract(g.gray, g.w, g.h, n);
      }
      const rec = {
        t: Date.now(),
        sample: brain.encodeSample(sample),
        value,
        filled: snap ? snap.filled : '',
        fillKind: snap ? snap.fillKind : 'none',
        pred: snap && snap.pred ? { digits: snap.pred.digits, engineConfident: !!snap.pred.engineConfident } : null,
        typed: typedSince,
        geminiLabel: snap ? snap.geminiLabel : null,
        observed: snap ? snap.observed : false,
      };
      const wrote = putPending(rec);
      submitted = { rec, at: performance.now() };
      noteOnce(wrote ? 'submit' : 'pendingWriteFail');
    } catch (e) {
      noteOnce('submitError', e || new Error());
      console.debug('[iclass-captcha] 記錄送出失敗', e);
    }
  }
  const form = input.form;
  if (form) {
    form.addEventListener('submit', recordSubmit, true);
    form.addEventListener('click', (e) => {
      const b = e.target && e.target.closest ? e.target.closest('button,input[type=submit]') : null;
      if (b && b.form === form && (b.type === 'submit' || b.getAttribute('data-role') === 'form-submit')) recordSubmit();
    }, true);
    form.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && e.target && e.target.tagName === 'INPUT') recordSubmit();
    }, true);
  }

  img.addEventListener('load', () => {
    seq++;
    tImage = performance.now();
    onNewImage();
  });
  img.addEventListener('error', () => {
    say('error', '驗證碼圖片載入失敗', [{ label: '換一張', onClick: refreshImage }]);
  });

  // 腳本執行時圖片可能已經載好了
  if (img.complete && img.naturalWidth) {
    seq++;
    tImage = performance.now();
    onNewImage();
  }
}

const IclassCaptcha = { start, captureImage, captureGray, setInputValue, expectedLength, peekPending, putPending, ICLASS_SELECTORS, CORE_CONFIG };

if (typeof module !== 'undefined' && module.exports) {
  module.exports = IclassCaptcha;
}

/*
 * userscript 版膠水（Tampermonkey / Violentmonkey / Safari 的 Userscripts App）
 *
 * - 網路請求用 GM.xmlHttpRequest：由腳本管理器代發，不受學校頁面 CSP（connect-src 'self'）限制
 * - API key 存在腳本管理器的儲存空間，學校頁面的 JS 讀不到
 * - 設定面板放在 closed shadow DOM，頁面 JS 也看不到你輸入的內容
 * - 手機沒有工具列圖示可按，所以登入頁右下角會有一個「⚙」按鈕
 */

const GMX = {
  get(key, def) {
    if (typeof GM !== 'undefined' && GM.getValue) return GM.getValue(key, def);
    if (typeof GM_getValue === 'function') return Promise.resolve(GM_getValue(key, def));
    return Promise.resolve(def);
  },
  set(key, val) {
    if (typeof GM !== 'undefined' && GM.setValue) return GM.setValue(key, val);
    if (typeof GM_setValue === 'function') return Promise.resolve(GM_setValue(key, val));
    return Promise.resolve();
  },
  xhr(details) {
    if (typeof GM !== 'undefined' && GM.xmlHttpRequest) return GM.xmlHttpRequest(details);
    return GM_xmlhttpRequest(details);
  },
};

function gmTransport({ url, method, headers, body, timeoutMs }) {
  return new Promise((resolve, reject) => {
    const fail = (code) => reject(Object.assign(new Error(code), { code }));
    try {
      GMX.xhr({
        method: method || 'POST',
        url,
        headers,
        data: body,
        timeout: timeoutMs,
        responseType: 'text',
        onload: (r) => resolve({ status: r.status, text: r.responseText || '' }),
        onerror: () => fail('network'),
        onabort: () => fail('network'),
        ontimeout: () => fail('timeout'),
      });
    } catch (_) {
      fail('network');
    }
  });
}

// 「這個模型要用哪種寫法關思考」存在腳本管理器的儲存空間，下次開頁面不必重新試錯
const gemini = createGeminiClient(gmTransport, {
  load: async () => {
    try {
      return JSON.parse(await GMX.get('thinkingCaps', '{}'));
    } catch (_) {
      return {};
    }
  },
  save: (caps) => GMX.set('thinkingCaps', JSON.stringify(caps)),
});

// 學習資料工具（data-tools.js）用的儲存介面
const gmStore = {
  async get(defs) {
    const out = {};
    await Promise.all(Object.keys(defs).map(async (k) => { out[k] = await GMX.get(k, defs[k]); }));
    return out;
  },
  async set(obj) {
    for (const k of Object.keys(obj)) await GMX.set(k, obj[k]);
  },
};
const SCRIPT_VERSION = typeof BUILD_VERSION === 'string' ? BUILD_VERSION : '';

/* ---------- 設定面板 ---------- */

function h(tag, props, ...children) {
  const el = document.createElement(tag);
  Object.keys(props || {}).forEach((k) => {
    if (k === 'style') el.style.cssText = props[k];
    else if (k.slice(0, 2) === 'on') el.addEventListener(k.slice(2), props[k]);
    else if (k in el) el[k] = props[k];
    else el.setAttribute(k, props[k]);
  });
  children.forEach((c) => el.append(c));
  return el;
}

let panelOpen = false;

// 改了就自動存，不用按儲存（模型不在這裡改，維持原本的設定）
async function openSettingsPanel() {
  if (panelOpen) return;
  panelOpen = true;

  const cur = {
    apiKey: await GMX.get('apiKey', ''),
    resolution: normalizeResolution(await GMX.get('resolution', DEFAULT_RESOLUTION)),
    localMode: (await GMX.get('localMode', true)) !== false,
    geminiAssist: (await GMX.get('geminiAssist', true)) !== false,
  };
  // 舊版的「啟用自動辨識」開關拿掉了：以前關掉過的，這裡打開
  GMX.set('enabled', true);

  const host = h('div', { style: 'position:fixed;inset:0;z-index:2147483647' });
  const root = host.attachShadow({ mode: 'closed' });
  const style = h('style', {
    textContent:
      '*{box-sizing:border-box}.bg{position:fixed;inset:0;background:rgba(0,0,0,.45);display:flex;align-items:center;justify-content:center;padding:12px}' +
      '.dlg{background:#fff;color:#1f2328;width:min(360px,100%);max-height:100%;overflow:auto;border-radius:12px;padding:16px;font:14px/1.6 system-ui,-apple-system,"Noto Sans TC",sans-serif}' +
      'h2{font-size:16px;margin:0 0 8px}h2 small{font-weight:400;color:#57606a}label{display:block;font-weight:600;margin:12px 0 4px}' +
      'input[type=text],input[type=password],select{width:100%;padding:9px;font:inherit;border:1px solid #d0d7de;border-radius:6px;background:#fff}' +
      '.hint{font-size:12px;color:#57606a;margin-top:4px;white-space:pre-line}' +
      '.row{display:flex;gap:8px;align-items:center;margin-top:12px}.row label{margin:0;font-weight:400}' +
      'button{font:inherit;padding:9px 14px;border:1px solid #d0d7de;border-radius:6px;background:#f6f8fa;min-height:40px}' +
      '.st{min-height:1.6em;margin-top:10px}.st[data-k=ok]{color:#1a7f37}.st[data-k=warn]{color:#9a6700}.st[data-k=error]{color:#cf222e}.st[data-k=busy]{color:#57606a}a{color:#0969da}',
  });

  const status = h('div', { className: 'st', role: 'status' });
  const setStatus = (k, t) => { status.dataset.k = k; status.textContent = t; };
  let savedTimer = 0;
  const saveNow = async (key, val) => {
    await GMX.set(key, val);
    setStatus('ok', '已儲存');
    clearTimeout(savedTimer);
    savedTimer = setTimeout(() => { if (status.textContent === '已儲存') setStatus('busy', ''); }, 1500);
  };

  const keyInput = h('input', { type: 'password', value: cur.apiKey, placeholder: 'AIza…', autocomplete: 'off', spellcheck: false });
  let keyTimer = 0;
  keyInput.addEventListener('input', () => {
    clearTimeout(keyTimer);
    keyTimer = setTimeout(() => saveNow('apiKey', keyInput.value.trim()), 400);
  });
  keyInput.addEventListener('change', () => { clearTimeout(keyTimer); saveNow('apiKey', keyInput.value.trim()); });

  const resSelect = h('select', { onchange: () => saveNow('resolution', normalizeResolution(resSelect.value)) },
    h('option', { value: 'low', textContent: '低（最快）' }),
    h('option', { value: 'medium', textContent: '中' }),
    h('option', { value: 'default', textContent: '高（較慢）' }));
  resSelect.value = cur.resolution;
  const localBox = h('input', { type: 'checkbox', id: 'lm', checked: cur.localMode, onchange: () => saveNow('localMode', localBox.checked) });
  const assistBox = h('input', { type: 'checkbox', id: 'ga', checked: cur.geminiAssist, onchange: () => saveNow('geminiAssist', assistBox.checked) });

  const localStatus = h('div', { className: 'hint', style: 'margin-top:12px' });
  const refreshLocal = async () => { localStatus.textContent = await describeLearned(gmStore); };
  refreshLocal();

  const close = () => { clearTimeout(keyTimer); if (keyInput.value.trim() !== cur.apiKey) GMX.set('apiKey', keyInput.value.trim()); host.remove(); panelOpen = false; };

  const dlg = h('div', { className: 'dlg' },
    h('h2', {}, 'iClass 驗證碼自動填入 ', h('small', {}, SCRIPT_VERSION ? 'v' + SCRIPT_VERSION : '')),
    h('label', {}, 'Gemini API key'),
    keyInput,
    h('div', { className: 'hint' }, '還沒有 key？到 ',
      h('a', { href: 'https://aistudio.google.com/apikey', target: '_blank', rel: 'noopener noreferrer', textContent: 'Google AI Studio' }),
      ' 建立一組'),
    h('label', {}, '圖片解析度'),
    resSelect,
    h('div', { className: 'row' }, localBox, h('label', { htmlFor: 'lm' }, '本機辨識')),
    h('div', { className: 'row' }, assistBox, h('label', { htmlFor: 'ga' }, 'AI 辨識（Gemini）')),
    localStatus,
    h('div', { className: 'row', style: 'flex-wrap:wrap' },
      h('button', {
        type: 'button', textContent: '匯出學習資料',
        onclick: async () => {
          const f = await exportLearned(gmStore, { version: SCRIPT_VERSION, platform: 'userscript' });
          downloadText(f.filename, f.text);
          setStatus('ok', '已匯出');
        },
      }),
      h('button', {
        type: 'button', textContent: '匯入學習資料',
        onclick: async () => {
          const text = await pickTextFile();
          if (text === null) return;
          // 匯入是「合併」：檔案裡的加進來，現在學到的都留著
          setStatus('busy', '匯入中…');
          const r = await importLearned(gmStore, text);
          setStatus(r.ok ? 'ok' : 'error', r.message);
          refreshLocal();
        },
      }),
      h('button', {
        type: 'button', textContent: '匯出診斷檔',
        onclick: async () => {
          const f = await exportDiagnostics(gmStore, { version: SCRIPT_VERSION, platform: 'userscript' });
          downloadText(f.filename, f.text);
          setStatus('ok', '已匯出');
        },
      }),
      h('button', { type: 'button', textContent: '關閉', onclick: close })),
    status,
  );

  root.append(style, h('div', { className: 'bg', onclick: (e) => { if (e.target === e.currentTarget) close(); } }, dlg));
  document.documentElement.appendChild(host);
}

function mountGear() {
  const host = h('div', { style: 'position:fixed;right:12px;bottom:12px;z-index:2147483646' });
  const root = host.attachShadow({ mode: 'closed' });
  root.append(
    h('style', {
      textContent:
        'button{width:40px;height:40px;border-radius:50%;border:1px solid #d0d7de;background:#fff;font-size:20px;opacity:.75;box-shadow:0 1px 4px rgba(0,0,0,.2)}button:hover{opacity:1}',
    }),
    h('button', { type: 'button', title: 'iClass 驗證碼設定', textContent: '⚙', onclick: openSettingsPanel }),
  );
  document.documentElement.appendChild(host);
}

let sampleWrite = Promise.resolve();
let flowWrite = Promise.resolve();

IclassCaptcha.start({
  loadLocal: async () => {
    const [localMode, geminiAssist, json, rev, legacy] = await Promise.all([
      GMX.get('localMode', true),
      GMX.get('geminiAssist', true),
      GMX.get('localBrain', ''),
      GMX.get('localBrainRev', ''),
      GMX.get('localOcr', ''),
    ]);
    return {
      localMode: localMode !== false,
      geminiAssist: geminiAssist !== false,
      json: json || migrateLegacyState(legacy), // 1.2 版的存檔轉成新格式（新引擎從頭學）
      rev,
    };
  },

  // 存檔的版本號不是 expectRev（例如在「⚙」裡清除或匯入過）→ 不寫，回傳 false
  saveLocal: async (json, expectRev, newRev) => {
    const cur = await GMX.get('localBrainRev', '');
    if (typeof expectRev === 'string' && cur !== expectRev) return false;
    await GMX.set('localBrain', json);
    await GMX.set('localBrainRev', newRev || '');
    return true;
  },

  // 樣本庫：讀出來、加上新的、寫回去（排隊做，避免兩次學習互相覆蓋）
  addSamples: (records) => {
    sampleWrite = sampleWrite.then(async () => {
      await GMX.set('localSamples', mergeSampleStore(await GMX.get('localSamples', ''), records));
    }).catch(() => {});
    return sampleWrite;
  },

  loadSamples: () => GMX.get('localSamples', ''),

  // 流程計數（診斷用）：讀出來、加一、寫回去（排隊做）
  noteFlow: (name, errName) => {
    flowWrite = flowWrite.then(async () => {
      await GMX.set('localFlow', bumpFlow(await GMX.get('localFlow', ''), name, errName));
    }).catch(() => {});
    return flowWrite;
  },

  // 送圖前一律重新讀設定：開著的頁面上剛在「⚙」裡關掉「AI 辨識」，下一張圖就不會再送出去
  solve: async (imageB64, meta) => {
    const [geminiAssist, apiKey, model, resolution] = await Promise.all([
      GMX.get('geminiAssist', true),
      GMX.get('apiKey', ''),
      GMX.get('model', DEFAULT_MODEL),
      GMX.get('resolution', DEFAULT_RESOLUTION),
    ]);
    if (geminiAssist === false) return { ok: false, code: 'assist-off', message: '已關閉 AI 辨識。' };
    return gemini.solve({ apiKey, model, imageB64, mimeType: meta.mime, expectedLen: meta.expectedLen, resolution });
  },

  // 預先對 Gemini 建立連線（沒設 key 或關掉 AI 辨識時略過）
  warmup: async () => {
    const [geminiAssist, apiKey] = await Promise.all([GMX.get('geminiAssist', true), GMX.get('apiKey', '')]);
    if (apiKey && geminiAssist !== false) gemini.warmup();
  },

  openSettings: openSettingsPanel,
  onReady: mountGear,
});

})();
