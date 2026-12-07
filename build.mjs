// 用法：node build.mjs
// 把 src/ 組成三個成品（改邏輯請改 src/，不要直接改產出的檔案）：
//   extension/background.js  = gemini-client + ext-background
//   extension/content.js     = 辨識引擎 + local-brain + captcha-core + ext-content
//   extension/ 下的 gemini-client.js、ocr-cnn.js、ocr-engine.js、local-brain.js、data-tools.js（設定頁用，原樣複製）
//   userscript/iclass-captcha.user.js = 標頭 + gemini-client + 辨識引擎 + local-brain + data-tools + captcha-core + user-glue
// 辨識引擎 = ocr-cnn.js（小型 CNN，由 research/cnn/build.mjs 產生）+ ocr-engine.js（引擎介面、灰階轉換）
// （src/local-ocr.js 是 1.2 版的 kNN，現在只給測試與評測台當比較基準，不打包）
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(fileURLToPath(import.meta.url));
const read = (p) => readFileSync(join(root, p), 'utf8');
const write = (p, text) => {
  mkdirSync(dirname(join(root, p)), { recursive: true });
  writeFileSync(join(root, p), text);
  console.log('wrote', p, `(${text.length} chars)`);
};

const version = JSON.parse(read('extension/manifest.json')).version;
const banner = '/* 自動產生：請改 src/ 後執行 node build.mjs，不要直接改這個檔 */\n';
const wrap = (...parts) => `(function () {\n'use strict';\n${parts.join('\n')}\n})();\n`;

const gemini = read('src/gemini-client.js');
const core = read('src/captcha-core.js');
const ENGINE_FILES = ['src/ocr-cnn.js', 'src/ocr-engine.js'];
const engine = ENGINE_FILES.map(read);
const brain = read('src/local-brain.js');
const dataTools = read('src/data-tools.js');
const versionConst = `const BUILD_VERSION = ${JSON.stringify(version)};`;

write('extension/gemini-client.js', banner + gemini);
write('extension/background.js', banner + wrap(gemini, read('src/ext-background.js')));
for (const f of ENGINE_FILES.concat(['src/local-brain.js', 'src/data-tools.js'])) write(f.replace('src/', 'extension/'), banner + read(f));
write('extension/content.js', banner + wrap(versionConst, ...engine, brain, core, read('src/ext-content.js')));

const header = `// ==UserScript==
// @name         北護大 iClass 驗證碼自動填入（Gemini）
// @namespace    https://github.com/local/iclass-captcha-gemini
// @version      ${version}
// @description  在北護大 iClass 登入頁自動填入 6 位數驗證碼：本機辨識，從你每次成功登入（或 Gemini）學習，學會後圖片一出現就直接填；可設成純本機、完全不連網。不處理帳號與密碼。
// @match        https://iclass.ntunhs.edu.tw/*
// @run-at       document-start
// @noframes
// @grant        GM.getValue
// @grant        GM.setValue
// @grant        GM.xmlHttpRequest
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        GM_xmlhttpRequest
// @connect      generativelanguage.googleapis.com
// ==/UserScript==
`;
write('userscript/iclass-captcha.user.js', header + '\n' + wrap(versionConst, gemini, ...engine, brain, dataTools, core, read('src/user-glue.js')));
