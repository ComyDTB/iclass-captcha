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
