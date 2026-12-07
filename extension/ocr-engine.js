/* 自動產生：請改 src/ 後執行 node build.mjs，不要直接改這個檔 */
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
