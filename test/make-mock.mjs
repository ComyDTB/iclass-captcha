// 用法：node test/make-mock.mjs <學校登入頁的 HTML 檔>
// 從真實登入頁「原封不動」取出 <form id='login_form'>，塞進 mock-login.template.html，
// 產生 mock-login.html。這樣測試用的 DOM 結構與選擇器跟真實頁面一致。
import { readFileSync, writeFileSync } from 'node:fs';

const srcPath = process.argv[2];
if (!srcPath) throw new Error('請給學校登入頁的 HTML 檔路徑');

const html = readFileSync(srcPath, 'utf8');
const m = html.match(/<form id='login_form'[\s\S]*?<\/form>/);
if (!m) throw new Error("找不到 <form id='login_form'>，學校頁面結構可能變了");

const form = m[0]
  .replace(/(name='anticsrf' value=')[^']*/, '$1TEST') // 不留真實 token
  .replace(/\s+src='\/sys\/libs\/class\/capcha\/secimg\.php[^']*'/, ''); // 模擬頁自己提供假驗證碼圖

const tpl = readFileSync(new URL('./mock-login.template.html', import.meta.url), 'utf8');
writeFileSync(new URL('./mock-login.html', import.meta.url), tpl.replace('<!--FORM-->', form));
console.log('wrote test/mock-login.html，表單長度', form.length);

// 設定頁測試：把 extension/options.html 的 script 路徑改指向 ../extension/，並在 options.js 之前塞入 chrome API 替身
const opt = readFileSync(new URL('../extension/options.html', import.meta.url), 'utf8');
const stub = `<script>
  // shared=1：和 mock-login.html 共用同一份儲存（localStorage 的 __mockStore），可以看登入頁學到的資料
  const shared = new URLSearchParams(location.search).get('shared');
  window.__store = shared ? JSON.parse(localStorage.getItem('__mockStore') || '{}') : {}; window.__sent = [];
  window.chrome = {
    storage: { local: {
      get: async (d) => Object.assign({}, d, window.__store),
      set: async (o) => { Object.assign(window.__store, o); if (shared) localStorage.setItem('__mockStore', JSON.stringify(window.__store)); }
    } },
    runtime: { getManifest: () => ({ version: 'test' }), sendMessage: async (m) => {
      window.__sent.push({ type: m.type, mime: m.mime, imageB64Len: m.image ? m.image.length : 0, expectedLen: m.expectedLen, models: m.models, images: m.images && m.images.length });
      const mode = new URLSearchParams(location.search).get('mode') || 'ok';
      if (m.type === 'iclass:bench') {
        // 假的測速結果：3.1 最快且全對（應被選中）、2.5 不可用、3.6 最慢；mode=benchwrong 時最快的那個答錯
        if (mode === 'benchfail') return { ok: false, message: '只有設定頁可以執行測速。' };
        const n = m.images.length;
        const wrong = mode === 'benchwrong';
        return { ok: true, results: [
          { model: 'gemini-3.5-flash-lite', runs: n, answered: n, correct: n, medianMs: 900, minMs: 800, maxMs: 1400, error: null },
          { model: 'gemini-3.1-flash-lite', runs: n, answered: n, correct: wrong ? 1 : n, medianMs: 700, minMs: 650, maxMs: 900, error: null },
          { model: 'gemini-2.5-flash-lite', runs: n, answered: 0, correct: 0, medianMs: 0, minMs: 0, maxMs: 0, error: '找不到這個模型' },
          { model: 'gemini-3.6-flash', runs: n, answered: n, correct: n, medianMs: 1500, minMs: 1300, maxMs: 2100, error: null },
        ] };
      }
      if (mode === 'badkey') return { ok: false, code: 'bad-key', message: 'API key 無效，請到設定重新貼上。' };
      if (mode === 'wrong') return { ok: true, digits: '000000', ms: 1234 };
      return { ok: true, digits: window.__lastTestDigits, ms: 1234 }; // 像真的模型一樣答對
    } }
  };
</script>
<script src="../extension/gemini-client.js"></script>
<script>
  // 記下設定頁產生的假驗證碼答案，讓替身可以「答對」
  (function () { var orig = renderTestImage; window.renderTestImage = function (n) { var t = orig(n); window.__lastTestDigits = t.digits; return t; }; })();
</script>`;
writeFileSync(
  new URL('./mock-options.html', import.meta.url),
  opt
    .replace('<script src="gemini-client.js"></script>', stub)
    .replace('<script src="ocr-cnn.js">', '<script src="../extension/ocr-cnn.js">')
    .replace('<script src="ocr-engine.js">', '<script src="../extension/ocr-engine.js">')
    .replace('<script src="local-brain.js">', '<script src="../extension/local-brain.js">')
    .replace('<script src="data-tools.js">', '<script src="../extension/data-tools.js">')
    .replace('<script src="options.js">', '<script src="../extension/options.js">')
);
console.log('wrote test/mock-options.html');
