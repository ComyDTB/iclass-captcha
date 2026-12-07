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
