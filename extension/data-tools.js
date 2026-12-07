/* 自動產生：請改 src/ 後執行 node build.mjs，不要直接改這個檔 */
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
