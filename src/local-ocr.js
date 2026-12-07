/*
 * 本機辨識：在你的瀏覽器裡用「學來的樣本」辨識驗證碼，不連網路，約幾十毫秒。
 *
 * 它不是預先訓練好的模型，而是靠你自己登入時 Gemini 給的答案慢慢學（只存在你的瀏覽器，不會上傳）：
 *   1. 學習階段：每次照常用 Gemini 辨識；同時讓本機先猜一次、跟 Gemini 的答案比對（陪跑），然後把這張圖學起來。
 *   2. 夠準才啟用：近 30 次陪跑裡，「本機有把握的」至少 12 次、其中與 Gemini 一致 ≥ 95%（12～19 次時等於一次都不能錯）。
 *   3. 啟用後：本機有把握就直接填（圖片一出現就填好），並在背景照常問 Gemini 複核。
 *      複核不一致就更正欄位（你還沒動手輸入的話）、把這張當學習樣本；近 20 次複核錯超過 1 次，就自動退回學習階段。
 *   「有把握」= 每個字格的第一名都明顯贏過第二名（不同數字）。沒把握就一律交給 Gemini（跟以前一樣慢，但不會亂填）。
 *
 * 做法（刻意簡單，才能用少量樣本學）：先從墨水分布找出字實際佔的範圍，假設 N 個字在範圍內大致等距；每個字格取一個略寬的視窗，
 * 縮成 18×14 的「墨水濃淡」特徵（背景＝整張圖的中位數，與底色深淺無關），
 * 用「左右平移 ±3、上下平移 ±1」的餘弦距離比對，每個數字取最像的 2 個樣本的平均（單一個標錯的樣本不會帶偏）。
 *
 * 這個檔案不碰 DOM，輸入是灰階像素陣列，所以可以在 Node 裡直接測試。
 */

const LOCAL_CFG = {
  FW: 18, // 特徵格寬、高
  FH: 14,
  WIN_RATIO: 1.25, // 視窗寬 = 字格寬 × 這個倍數（容許字在格內左右偏移；太寬會吃到隔壁的字）
  SHIFT: 3, // 比對時左右平移的格數
  SHIFT_Y: 1, // 比對時上下平移的格數
  K: 2, // 每個數字取最像的幾個樣本平均
  CAP_PER_DIGIT: 50, // 每個數字最多留幾個樣本
  DUP_DIST: 0.03, // 和既有樣本幾乎一樣就不重複存
  MARGIN: 0.08, // 字格要「有把握」：第一名與第二名的距離差，相對於第二名
  MAX_DIST: 0.55, // 而且第一名本身也不能差太多
  WINDOW: 30, // 陪跑統計看最近幾次
  MIN_TRAIN_IMAGES: 15,
  MIN_USABLE: 12,
  MIN_PRECISION: 0.95,
  MIN_COVERAGE: 0.25, // 有把握的比例太低就算準也沒什麼用，先不啟用
  ACTIVE_WINDOW: 20, // 啟用後，看最近幾次複核
  ACTIVE_MAX_MISS: 1,
};

/* ---------- 影像 → 特徵 ---------- */

function grayFromRGBA(data, w, h) {
  const g = new Float32Array(w * h);
  for (let i = 0, p = 0; i < g.length; i++, p += 4) {
    g[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }
  return g;
}

// 「墨水濃淡」：與背景中位數的差距（深字淺字都一樣處理），縮放到 0~1
function toInk(gray) {
  const n = gray.length;
  const med = Float32Array.from(gray).sort()[n >> 1];
  const ink = new Float32Array(n);
  for (let i = 0; i < n; i++) ink[i] = Math.abs(gray[i] - med);
  const hi = Math.max(Float32Array.from(ink).sort()[Math.floor(n * 0.98)], 24); // 下限避免把空白圖的雜訊放大
  for (let i = 0; i < n; i++) ink[i] = Math.min(1, ink[i] / hi);
  return ink;
}

function slotFeature(ink, w, h, cx, winW, top, bandH) {
  const { FW, FH } = LOCAL_CFG;
  const out = new Uint8Array(FW * FH);
  const x0 = cx - winW / 2;
  for (let fy = 0; fy < FH; fy++) {
    const ya = Math.floor(top + (fy * bandH) / FH);
    const yb = Math.max(ya + 1, Math.floor(top + ((fy + 1) * bandH) / FH));
    for (let fx = 0; fx < FW; fx++) {
      const xa = Math.floor(x0 + (fx * winW) / FW);
      const xb = Math.max(xa + 1, Math.floor(x0 + ((fx + 1) * winW) / FW));
      let sum = 0;
      let cnt = 0;
      for (let y = ya; y < yb; y++) {
        for (let x = xa; x < xb; x++) {
          cnt++;
          if (x >= 0 && x < w && y >= 0 && y < h) sum += ink[y * w + x]; // 視窗伸出圖外的部分算沒有墨水
        }
      }
      out[fy * FW + fx] = cnt ? Math.round((sum / cnt) * 255) : 0;
    }
  }
  return out;
}

/*
 * 找出「字」實際佔的範圍：把每一欄（或每一列）的墨水加總，超過「字最濃那幾欄」的 20% 才算有字。
 * 干擾線、雜點每一欄只有一兩個像素，加總很低，不會把範圍撐開。
 * 範圍小得不合理（例如空白圖）就退回整張圖。
 */
function inkSpan(ink, w, h, alongX) {
  const len = alongX ? w : h;
  const prof = new Float32Array(len);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) prof[alongX ? x : y] += ink[y * w + x];
  const sm = new Float32Array(len); // 相鄰 3 格平滑，避免字中間的細縫被當成邊界
  for (let i = 0; i < len; i++) sm[i] = (prof[Math.max(0, i - 1)] + prof[i] + prof[Math.min(len - 1, i + 1)]) / 3;
  const ref = Float32Array.from(sm).sort()[Math.floor(len * 0.9)];
  if (!(ref > 0)) return [0, len];
  const th = ref * 0.2;
  let a = 0;
  while (a < len && sm[a] < th) a++;
  let b = len - 1;
  while (b > a && sm[b] < th) b--;
  if (b - a + 1 < len * (alongX ? 0.4 : 0.3)) return [0, len];
  return [Math.max(0, a - 1), Math.min(len, b + 2)]; // 四周各留 1 像素
}

/** @returns {Uint8Array[]} 每個字格一組特徵 */
function extractFeatures(gray, w, h, n) {
  const ink = toInk(gray);
  const [x0, x1] = inkSpan(ink, w, h, true);
  const [y0, y1] = inkSpan(ink, w, h, false);
  const slotW = (x1 - x0) / n;
  const winW = slotW * LOCAL_CFG.WIN_RATIO;
  const feats = [];
  for (let i = 0; i < n; i++) feats.push(slotFeature(ink, w, h, x0 + (i + 0.5) * slotW, winW, y0, y1 - y0));
  return feats;
}

/* ---------- 比對 ---------- */

// 樣本預先四周補 0（左右 SHIFT、上下 SHIFT_Y），並先算好每種平移下的長度平方：
// 比對時內圈只剩純乘加，沒有邊界判斷，速度約快 3～4 倍（手機上也維持在幾十毫秒內）
const PAD_W = LOCAL_CFG.FW + 2 * LOCAL_CFG.SHIFT;
const PAD_H = LOCAL_CFG.FH + 2 * LOCAL_CFG.SHIFT_Y;

function prepProto(f) {
  const { FW, FH, SHIFT: S, SHIFT_Y: SY } = LOCAL_CFG;
  const pad = new Float32Array(PAD_W * PAD_H);
  for (let y = 0; y < FH; y++) for (let x = 0; x < FW; x++) pad[(y + SY) * PAD_W + x + S] = f[y * FW + x];
  const norms = new Float32Array((2 * SY + 1) * (2 * S + 1));
  let k = 0;
  for (let sy = -SY; sy <= SY; sy++) {
    for (let s = -S; s <= S; s++, k++) {
      let nb = 0;
      for (let y = 0; y < FH; y++) {
        const rb = (y - sy + SY) * PAD_W + (S - s);
        for (let x = 0; x < FW; x++) nb += pad[rb + x] * pad[rb + x];
      }
      norms[k] = nb;
    }
  }
  return { f, pad, norms };
}

function prepQuery(f) {
  const a = Float32Array.from(f);
  let na = 0;
  for (let i = 0; i < a.length; i++) na += a[i] * a[i];
  return { a, na };
}

// 樣本平移後與查詢的餘弦距離，取所有平移中最小的；0 = 一模一樣，1 = 完全不像
function protoDist(q, p) {
  const { FW, FH, SHIFT: S, SHIFT_Y: SY } = LOCAL_CFG;
  if (!q.na) return 1;
  const a = q.a;
  const pad = p.pad;
  let best = 1;
  let k = 0;
  for (let sy = -SY; sy <= SY; sy++) {
    for (let s = -S; s <= S; s++, k++) {
      const nb = p.norms[k];
      if (!nb) continue;
      let dot = 0;
      for (let y = 0; y < FH; y++) {
        const ra = y * FW;
        const rb = (y - sy + SY) * PAD_W + (S - s);
        for (let x = 0; x < FW; x++) dot += a[ra + x] * pad[rb + x];
      }
      const d = 1 - dot / Math.sqrt(q.na * nb);
      if (d < best) best = d;
    }
  }
  return best;
}

// 不平移的距離：只用在「樣本滿了要淘汰哪個」這種不必精準的地方
function plainDist(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return na && nb ? 1 - dot / Math.sqrt(na * nb) : 1;
}

function classifySlot(feat, protos) {
  const q = prepQuery(feat);
  const D = [];
  for (let c = 0; c < 10; c++) {
    // 這個數字最像的 K 個樣本的平均距離（K=2）
    let d1 = Infinity;
    let d2 = Infinity;
    for (const p of protos[c]) {
      const d = protoDist(q, p);
      if (d < d1) {
        d2 = d1;
        d1 = d;
      } else if (d < d2) {
        d2 = d;
      }
    }
    D.push(LOCAL_CFG.K >= 2 && d2 !== Infinity ? (d1 + d2) / 2 : d1);
  }
  let b1 = -1;
  let b2 = -1;
  for (let c = 0; c < 10; c++) {
    if (D[c] === Infinity) continue;
    if (b1 < 0 || D[c] < D[b1]) {
      b2 = b1;
      b1 = c;
    } else if (b2 < 0 || D[c] < D[b2]) {
      b2 = c;
    }
  }
  if (b1 < 0) return { digit: '?', dist: 1, margin: 0, usable: false };
  const margin = b2 < 0 ? 0 : (D[b2] - D[b1]) / (D[b2] + 1e-6);
  return { digit: String(b1), dist: D[b1], margin, usable: D[b1] <= LOCAL_CFG.MAX_DIST && margin >= LOCAL_CFG.MARGIN };
}

/* ---------- 存檔格式 ---------- */

function bytesToB64(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  return btoa(s);
}

function b64ToBytes(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

const countOf = (list, pred) => list.reduce((n, v) => n + (pred(v) ? 1 : 0), 0);

/**
 * @param {string} [json] 先前 toJSON() 的結果；格式不對就從頭開始
 */
function createLocalOcr(json) {
  const FEAT_LEN = LOCAL_CFG.FW * LOCAL_CFG.FH;
  let m = fresh();

  function fresh() {
    return { trained: 0, protos: Array.from({ length: 10 }, () => []), shadow: [], active: false, activeLog: [], activeFills: 0 };
  }

  function load(text) {
    try {
      const o = JSON.parse(text);
      if (!o || o.v !== 1 || !Array.isArray(o.protos) || o.protos.length !== 10) return fresh();
      const s = fresh();
      s.trained = Number.isInteger(o.trained) ? o.trained : 0;
      for (let c = 0; c < 10; c++) {
        const bytes = b64ToBytes(String(o.protos[c] || ''));
        for (let i = 0; i + FEAT_LEN <= bytes.length && s.protos[c].length < LOCAL_CFG.CAP_PER_DIGIT; i += FEAT_LEN) {
          s.protos[c].push(prepProto(bytes.slice(i, i + FEAT_LEN)));
        }
      }
      s.shadow = String(o.shadow || '').split('').map(Number).filter((v) => v >= 0 && v <= 2).slice(-LOCAL_CFG.WINDOW);
      s.active = o.active === true;
      s.activeLog = String(o.activeLog || '').split('').map(Number).filter((v) => v === 0 || v === 1).slice(-LOCAL_CFG.ACTIVE_WINDOW);
      s.activeFills = Number.isInteger(o.activeFills) ? o.activeFills : 0;
      return s;
    } catch (_) {
      return fresh();
    }
  }

  if (json) m = load(json);

  function toJSON() {
    const protos = m.protos.map((list) => {
      const bytes = new Uint8Array(list.length * FEAT_LEN);
      list.forEach((p, i) => bytes.set(p.f, i * FEAT_LEN));
      return bytesToB64(bytes);
    });
    return JSON.stringify({
      v: 1, trained: m.trained, protos, shadow: m.shadow.join(''), active: m.active,
      activeLog: m.activeLog.join(''), activeFills: m.activeFills,
    });
  }

  /** @returns {{digits:string, usable:boolean, minMargin:number, slots:object[]}} */
  function predict(features) {
    const slots = features.map((f) => classifySlot(f, m.protos));
    return {
      digits: slots.map((s) => s.digit).join(''),
      usable: slots.length > 0 && slots.every((s) => s.usable),
      minMargin: slots.length ? Math.min.apply(null, slots.map((s) => s.margin)) : 0,
      slots,
    };
  }

  function addProto(c, f) {
    const list = m.protos[c];
    const q = prepQuery(f);
    let nearest = 1;
    for (const p of list) nearest = Math.min(nearest, protoDist(q, p));
    if (nearest < LOCAL_CFG.DUP_DIST) return; // 已經有幾乎一樣的
    const entry = prepProto(Uint8Array.from(f));
    if (list.length < LOCAL_CFG.CAP_PER_DIGIT) {
      list.push(entry);
      return;
    }
    // 滿了：換掉「和同類其他樣本最像」（最多餘）的那一個
    let worst = 0;
    let worstD = 2;
    for (let i = 0; i < list.length; i++) {
      let nn = 2;
      for (let j = 0; j < list.length; j++) if (j !== i) nn = Math.min(nn, plainDist(list[i].f, list[j].f));
      if (nn < worstD) {
        worstD = nn;
        worst = i;
      }
    }
    list[worst] = entry;
  }

  /** 把一張「答案確定」的圖學起來 */
  function learn(features, label) {
    const text = String(label);
    if (!features || !/^[0-9]+$/.test(text) || text.length !== features.length) return false;
    for (let i = 0; i < features.length; i++) addProto(Number(text[i]), features[i]);
    m.trained++;
    return true;
  }

  function maybeActivate() {
    const w = m.shadow;
    const usable = countOf(w, (o) => o > 0);
    const good = countOf(w, (o) => o === 1);
    if (
      m.trained >= LOCAL_CFG.MIN_TRAIN_IMAGES &&
      usable >= LOCAL_CFG.MIN_USABLE &&
      good / usable >= LOCAL_CFG.MIN_PRECISION &&
      usable / w.length >= LOCAL_CFG.MIN_COVERAGE
    ) {
      m.active = true;
      m.activeLog = [];
      m.activeFills = 0;
    }
  }

  /**
   * 學習階段：先用現有的樣本猜一次、跟答案比對（陪跑），再把這張學起來。
   * outcome：0 = 沒把握、1 = 有把握且一致、2 = 有把握但猜錯
   */
  function observe(features, label) {
    const pred = predict(features);
    const outcome = !pred.usable ? 0 : pred.digits === String(label) ? 1 : 2;
    m.shadow.push(outcome);
    if (m.shadow.length > LOCAL_CFG.WINDOW) m.shadow.shift();
    learn(features, label);
    if (!m.active) maybeActivate();
    return { pred, outcome };
  }

  /** 啟用後，一次複核的結果。回傳 'deactivated' 表示錯太多，已退回學習階段 */
  function recordVerified(match) {
    m.activeLog.push(match ? 1 : 0);
    if (m.activeLog.length > LOCAL_CFG.ACTIVE_WINDOW) m.activeLog.shift();
    if (countOf(m.activeLog, (v) => v === 0) > LOCAL_CFG.ACTIVE_MAX_MISS) {
      m.active = false;
      m.shadow = [];
      m.activeLog = [];
      return 'deactivated';
    }
    return 'ok';
  }

  function noteActiveFill() {
    m.activeFills++;
  }

  function stats() {
    const w = m.shadow;
    const usable = countOf(w, (o) => o > 0);
    const good = countOf(w, (o) => o === 1);
    return {
      trained: m.trained,
      samples: m.protos.reduce((n, l) => n + l.length, 0),
      shadowN: w.length,
      usable,
      good,
      precision: usable ? good / usable : 0,
      coverage: w.length ? usable / w.length : 0,
      active: m.active,
      activeN: m.activeLog.length,
      activeGood: countOf(m.activeLog, (v) => v === 1),
      activeFills: m.activeFills,
    };
  }

  // 給設定頁看的一句話
  function describe() {
    const s = stats();
    if (s.active) {
      return '已啟用：有把握時圖片一出現就直接填入，背景再用 Gemini 複核；已秒填 ' + s.activeFills + ' 次，近 ' + s.activeN + ' 次複核一致 ' + s.activeGood + ' 次。';
    }
    if (!s.trained) return '尚未學習。每次用 Gemini 辨識後會自動累積樣本，學夠了才會啟用秒填。';
    const need = [];
    if (s.trained < LOCAL_CFG.MIN_TRAIN_IMAGES) need.push('再學 ' + (LOCAL_CFG.MIN_TRAIN_IMAGES - s.trained) + ' 張');
    if (s.usable < LOCAL_CFG.MIN_USABLE) need.push('有把握的次數再多 ' + (LOCAL_CFG.MIN_USABLE - s.usable) + ' 次');
    if (s.usable && s.precision < LOCAL_CFG.MIN_PRECISION) need.push('一致率要到 ' + Math.round(LOCAL_CFG.MIN_PRECISION * 100) + '%');
    return (
      '學習中：已學 ' + s.trained + ' 張。近 ' + s.shadowN + ' 次陪跑，本機有把握 ' + s.usable + ' 次、其中與 Gemini 一致 ' + s.good + ' 次。' +
      (need.length ? '還需要：' + need.join('、') + '。' : '')
    );
  }

  return {
    predict, learn, observe, recordVerified, noteActiveFill, stats, describe, toJSON,
    ready: () => m.active,
    reset: () => { m = fresh(); },
    extract: extractFeatures,
  };
}

// 設定頁用：從存起來的字串直接講狀態，不必自己建模型
function describeLocalOcr(json) {
  return createLocalOcr(json).describe();
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { createLocalOcr, describeLocalOcr, extractFeatures, grayFromRGBA, LOCAL_CFG };
}
