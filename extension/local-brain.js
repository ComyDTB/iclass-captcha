/* 自動產生：請改 src/ 後執行 node build.mjs，不要直接改這個檔 */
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
