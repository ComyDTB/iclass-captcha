/* 擴充功能的頁面端膠水：本機辨識直接在頁面端做；要問 Gemini 時把圖片丟給背景程式 */

const extApi = globalThis.browser || globalThis.chrome;

// 樣本庫是「讀出來、加上新的、寫回去」，兩次學習靠很近時要排隊，不然後寫的會蓋掉先寫的
let sampleWrite = Promise.resolve();
let flowWrite = Promise.resolve();

IclassCaptcha.start({
  // 內容腳本可以直接讀 storage.local（學校頁面的 JS 讀不到），不必經過背景程式，省一趟訊息往返。
  // 樣本庫（localSamples）比較大，開頁時不讀，只在學到新東西時才讀寫。
  loadLocal: async () => {
    const s = await extApi.storage.local.get({ localMode: true, geminiAssist: true, localBrain: '', localBrainRev: '', localOcr: '' });
    return {
      localMode: s.localMode !== false,
      geminiAssist: s.geminiAssist !== false,
      json: s.localBrain || migrateLegacyState(s.localOcr), // 1.2 版的存檔轉成新格式（新引擎從頭學）
      rev: s.localBrainRev,
    };
  },

  // 存檔的版本號不是 expectRev（這頁開著時別處改過）→ 不寫，回傳 false
  saveLocal: async (json, expectRev, newRev) => {
    const { localBrainRev } = await extApi.storage.local.get({ localBrainRev: '' });
    if (typeof expectRev === 'string' && localBrainRev !== expectRev) return false;
    await extApi.storage.local.set({ localBrain: json, localBrainRev: newRev || '' });
    return true;
  },

  addSamples: (records) => {
    sampleWrite = sampleWrite.then(async () => {
      const { localSamples } = await extApi.storage.local.get({ localSamples: '' });
      await extApi.storage.local.set({ localSamples: mergeSampleStore(localSamples, records) });
    }).catch(() => {});
    return sampleWrite;
  },

  loadSamples: async () => (await extApi.storage.local.get({ localSamples: '' })).localSamples,

  // 流程計數（診斷用）：讀出來、加一、寫回去；跟樣本庫一樣排隊，同一頁連續記好幾筆不會互相蓋掉
  noteFlow: (name, errName) => {
    flowWrite = flowWrite.then(async () => {
      const { localFlow } = await extApi.storage.local.get({ localFlow: '' });
      await extApi.storage.local.set({ localFlow: bumpFlow(localFlow, name, errName) });
    }).catch(() => {});
    return flowWrite;
  },

  solve: async (imageB64, meta) => {
    try {
      const res = await extApi.runtime.sendMessage({
        type: 'iclass:solve',
        image: imageB64,
        mime: meta.mime,
        expectedLen: meta.expectedLen,
      });
      return res || { ok: false, code: 'internal', message: '擴充功能沒有回應，請重新整理頁面。' };
    } catch (_) {
      // 擴充功能剛更新或重新載入，舊頁面的連線會失效
      return { ok: false, code: 'internal', message: '連不到擴充功能背景程式，請重新整理頁面。' };
    }
  },

  // 預先對 Gemini 建立連線（沒設 key 或已停用時，背景程式會自己略過）
  warmup: () => {
    try {
      Promise.resolve(extApi.runtime.sendMessage({ type: 'iclass:warmup' })).catch(() => {});
    } catch (_) {
      /* 忽略 */
    }
  },

  openSettings: () => {
    try {
      Promise.resolve(extApi.runtime.sendMessage({ type: 'iclass:open-options' })).catch(() => {});
    } catch (_) {
      /* 忽略 */
    }
  },
});
