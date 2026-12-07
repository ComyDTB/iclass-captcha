/* 設定頁（工具列彈出視窗與「擴充功能選項」共用）。改了就自動存，不用按儲存。
 * 依賴 gemini-client.js（DEFAULT_RESOLUTION、normalizeResolution）與 data-tools.js（學習資料的匯出／匯入／診斷）*/

const api = globalThis.browser || globalThis.chrome;
const $ = (id) => document.getElementById(id);
const DEFAULTS = { apiKey: '', resolution: DEFAULT_RESOLUTION, localMode: true, geminiAssist: true };
const store = { get: (d) => api.storage.local.get(d), set: (o) => api.storage.local.set(o) };
const VERSION = api.runtime.getManifest().version;

function setStatus(kind, text) {
  const el = $('status');
  el.dataset.kind = kind;
  el.textContent = text;
}

let savedTimer = 0;
function flashSaved() {
  setStatus('ok', '已儲存');
  clearTimeout(savedTimer);
  savedTimer = setTimeout(() => { if ($('status').textContent === '已儲存') setStatus('busy', ''); }, 1500);
}

async function load() {
  $('version').textContent = 'v' + VERSION;
  const s = await api.storage.local.get(DEFAULTS);
  $('apiKey').value = s.apiKey;
  $('resolution').value = normalizeResolution(s.resolution);
  $('localMode').checked = s.localMode !== false;
  $('geminiAssist').checked = s.geminiAssist !== false;
  // 舊版的「啟用自動辨識」開關拿掉了：以前關掉過的，這裡打開（要停用就到瀏覽器的擴充功能頁關掉）
  await api.storage.local.set({ enabled: true });
  await showLocalStatus();
}

async function showLocalStatus() {
  $('localStatus').textContent = await describeLearned(store);
}

// 每一項各自存（模型不在這裡改，維持原本的設定）
async function saveNow(patch) {
  await api.storage.local.set(patch);
  flashSaved();
}

let keyTimer = 0;
$('apiKey').addEventListener('input', () => {
  clearTimeout(keyTimer);
  keyTimer = setTimeout(() => saveNow({ apiKey: $('apiKey').value.trim() }), 400);
});
$('apiKey').addEventListener('change', () => {
  clearTimeout(keyTimer);
  saveNow({ apiKey: $('apiKey').value.trim() });
});
$('resolution').addEventListener('change', () => saveNow({ resolution: normalizeResolution($('resolution').value) }));
$('localMode').addEventListener('change', () => saveNow({ localMode: $('localMode').checked }));
$('geminiAssist').addEventListener('change', () => saveNow({ geminiAssist: $('geminiAssist').checked }));

$('toggleKey').addEventListener('click', () => {
  const el = $('apiKey');
  el.type = el.type === 'password' ? 'text' : 'password';
});

$('exportLearned').addEventListener('click', async () => {
  const f = await exportLearned(store, { version: VERSION, platform: 'extension' });
  downloadText(f.filename, f.text);
  setStatus('ok', '已匯出');
});

$('importLearned').addEventListener('click', async () => {
  const text = await pickTextFile();
  if (text === null) return;
  // 匯入是「合併」：檔案裡的加進來，現在學到的都留著，所以不用再問
  setStatus('busy', '匯入中…');
  const r = await importLearned(store, text);
  setStatus(r.ok ? 'ok' : 'error', r.message);
  await showLocalStatus();
});

$('exportDiag').addEventListener('click', async () => {
  const f = await exportDiagnostics(store, { version: VERSION, platform: 'extension' });
  downloadText(f.filename, f.text);
  setStatus('ok', '已匯出');
});

load();

// 開著設定頁時登入頁學到新的，狀態跟著更新
if (api.storage.onChanged) {
  api.storage.onChanged.addListener((changes, area) => {
    if (area === 'local' && (changes.localBrain || changes.localFlow)) showLocalStatus();
  });
}
