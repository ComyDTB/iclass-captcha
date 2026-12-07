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
