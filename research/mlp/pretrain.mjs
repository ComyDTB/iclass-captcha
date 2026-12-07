// Offline synthetic pretraining for research/mlp/recognizer.js.
// Data: ONLY research/mlp/gen.mjs (own fonts / layouts / degradations). The bench styles are never used for training.
// Training: Hogwild SGD (workers share the weights through SharedArrayBuffer; each worker renders its own shard).
//
//   node research/mlp/pretrain.mjs [--captchas 48000] [--steps 60000] [--workers 8] [--hidden 192,96] [--seed 1] [--genver 1|2]
//                                  [--lr 0.03] [--write]   (--write embeds int8 weights into recognizer.js)
//
// Reproducible: same args -> same data; Hogwild interleaving makes the final weights vary slightly run to run.
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const R = require(join(here, 'recognizer.js'));
const G = await import('./gen.mjs');

function makeShard(seed, count, genver = 1) {
  const rnd = G.mulberry32(seed);
  const shard = [];
  for (let i = 0; i < count; i++) {
    const style = G.sampleStyle(rnd, genver);
    const r = rnd();
    const n = r < 0.8 ? 6 : r < 0.85 ? 4 : r < 0.9 ? 5 : r < 0.95 ? 7 : 8;
    const img = G.renderStyle(style, rnd, n);
    const st = R.mlprStrip(img.gray, img.w, img.h);
    const gt = new Float64Array(n);
    for (let k = 0; k < n; k++) gt[k] = img.centers[k].x * st.sc;
    const label = new Int8Array(n);
    for (let k = 0; k < n; k++) label[k] = img.label.charCodeAt(k) - 48;
    shard.push({ st, gt, label });
  }
  return shard;
}

// one training window: returns class; fills x
function drawExample(s, rnd, x, aug, garb) {
  const C = R.MLPR_CFG;
  const n = s.label.length;
  const pitch = Math.max(2, (s.st.x1 - s.st.x0) / n);
  const winW = C.WIN * pitch;
  let cls, c;
  if (rnd() < garb) {
    cls = 10;
    const k = Math.floor(rnd() * (n + 1));
    if (k === 0) c = s.gt[0] - (0.8 + 0.5 * rnd()) * pitch;
    else if (k === n) c = s.gt[n - 1] + (0.8 + 0.5 * rnd()) * pitch;
    else c = 0.5 * (s.gt[k - 1] + s.gt[k]) + (rnd() - 0.5) * 0.15 * (s.gt[k] - s.gt[k - 1]);
  } else {
    const i = Math.floor(rnd() * n);
    cls = s.label[i];
    c = s.gt[i];
  }
  R.mlprAugWindow(s.st, c, winW, rnd, x, aug);
  return cls;
}

if (!isMainThread) {
  const { sabs, sizes, seed, count, steps, lr0, batch, wid } = workerData;
  const shard = makeShard(seed, count, workerData.genver || 1);
  parentPort.postMessage({ type: 'ready', wid });
  const net = R.mlprNetCreate(sizes, null);
  let o = 0;
  for (let l = 0; l < net.W.length; l++) { net.W[l] = new Float32Array(sabs[o++]); net.b[l] = new Float32Array(sabs[o++]); }
  const tr = R.mlprTrainer(net);
  const rnd = G.mulberry32(seed ^ 0x51ed27);
  const aug = { ...R.MLPR_AUG, rot: 0.12, shear: 0.18, scale: 0.12, line: 0.35 };
  let lossSum = 0, lossN = 0;
  for (let t = 0; t < steps; t++) {
    const lr = lr0 * 0.5 * (1 + Math.cos((Math.PI * t) / steps));
    for (let b = 0; b < batch; b++) {
      const s = shard[Math.floor(rnd() * shard.length)];
      const cls = drawExample(s, rnd, tr.acts[0], aug, R.MLPR_CFG.GARB);
      lossSum += R.mlprAccum(net, tr, cls, 0.05);
      lossN++;
    }
    R.mlprStep(net, tr, lr, 0.9, 5e-5);
    if ((t + 1) % 2000 === 0) {
      parentPort.postMessage({ type: 'loss', wid, t: t + 1, loss: lossSum / lossN });
      lossSum = 0; lossN = 0;
    }
  }
  parentPort.postMessage({ type: 'done', wid });
} else {
  const args = process.argv.slice(2);
  const opt = (name, def) => { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : def; };
  const captchas = Number(opt('captchas', 48000));
  const steps = Number(opt('steps', 60000));
  const workers = Number(opt('workers', 8));
  const hidden = opt('hidden', R.MLPR_CFG.HIDDEN.join(',')).split(',').map(Number);
  const seed = Number(opt('seed', 1));
  const lr0 = Number(opt('lr', 0.03));
  const batch = Number(opt('batch', 32));
  const genver = Number(opt('genver', 1));
  const C = R.MLPR_CFG;
  const sizes = [C.FW * C.FH, ...hidden, C.NOUT];
  const init = R.mlprNetCreate(sizes, R.mlprRng(seed * 977));
  const sabs = [];
  for (let l = 0; l < init.W.length; l++) {
    for (const arr of [init.W[l], init.b[l]]) {
      const sab = new SharedArrayBuffer(arr.length * 4);
      new Float32Array(sab).set(arr);
      sabs.push(sab);
    }
  }
  console.log('genver', genver, 'sizes', sizes.join('-'), 'captchas', captchas, 'steps/worker', Math.round(steps / workers), 'workers', workers, 'batch', batch, 'lr', lr0);
  const t0 = performance.now();
  await Promise.all(Array.from({ length: workers }, (_, wid) => new Promise((resolve, reject) => {
    const w = new Worker(fileURLToPath(import.meta.url), {
      workerData: { sabs, sizes, seed: (seed * 1000003 + wid * 7919) >>> 0, count: Math.round(captchas / workers), steps: Math.round(steps / workers), lr0, batch, wid, genver },
    });
    w.on('message', (m) => {
      if (m.type === 'loss' && m.wid === 0) console.log(`  t=${m.t} loss=${m.loss.toFixed(4)} (${((performance.now() - t0) / 1000).toFixed(0)}s)`);
      if (m.type === 'ready' && m.wid === 0) console.log(`  shard ready (${((performance.now() - t0) / 1000).toFixed(0)}s)`);
      if (m.type === 'done') resolve();
    });
    w.on('error', reject);
  })));
  console.log('trained in', ((performance.now() - t0) / 1000).toFixed(0), 's');
  const net = R.mlprNetCreate(sizes, null);
  let o = 0;
  for (let l = 0; l < net.W.length; l++) { net.W[l] = Float32Array.from(new Float32Array(sabs[o++])); net.b[l] = Float32Array.from(new Float32Array(sabs[o++])); }
  const packed = R.mlprPackNet(net, 8);
  const tag = opt('tag', 'last');
  writeFileSync(join(here, `pretrained-${tag}.json`), JSON.stringify(packed));
  console.log('packed int8 weights:', (packed.d.length / 1024).toFixed(0), 'KB base64 ->', `research/mlp/pretrained-${tag}.json`);
  if (args.includes('--write')) {
    const path = join(here, 'recognizer.js');
    const src = readFileSync(path, 'utf8');
    const out = src.replace(/\/\*PRETRAINED_BEGIN\*\/[\s\S]*?\/\*PRETRAINED_END\*\//,
      '/*PRETRAINED_BEGIN*/\n// generated by research/mlp/pretrain.mjs ' + args.filter((a) => a !== '--write').join(' ') + '\nvar MLPR_PRETRAINED = ' + JSON.stringify(packed) + ';\n/*PRETRAINED_END*/');
    writeFileSync(path, out);
    console.log('embedded into recognizer.js');
  }
}
