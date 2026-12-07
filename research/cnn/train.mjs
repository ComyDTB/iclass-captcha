// Offline synthetic pretraining of the cnn/ network (data-parallel over worker threads).
// Data: research/cnn/gen.mjs randomStyle() captchas only (pretraining fonts in fonts.mjs; NOT the bench styles,
// NOT the holdout fonts). Deterministic given --seed.
//   node research/cnn/train.mjs --steps 12000 --workers 12 --per 3 --out research/cnn/ckpt.bin
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { writeFileSync, readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { CNN_ARCH, cnnForward, cnnPreprocess, cnnLogSoftmaxRows, cnnDP, paramViews, paramCount, initParams, backward, columnTargets, ceLoss } from './nnback.mjs';
// generator module: --gen (default ./gen.mjs; ckpt-L1 was trained with ./gen-v1.mjs)
const genArg = (() => { const a = process.argv.slice(2); const i = a.indexOf('--gen'); return i >= 0 ? a[i + 1] : './gen.mjs'; })();
const genName = isMainThread ? genArg : workerData.genName;
const { mulberry32, renderPretrain, renderStyled, HOLDOUT } = await import(new URL(genName, import.meta.url).href);

const hash = (...xs) => { let h = 2166136261; for (const x of xs) { h = Math.imul(h ^ (x | 0), 16777619); h ^= h >>> 13; } return h >>> 0; };

if (!isMainThread) {
  // asynchronous data-parallel: each worker loops forever over its own deterministic image stream,
  // posts the summed gradient of `per` images, and keeps going with whatever parameters are current.
  const { pSAB, arch, seed, wid, per, bgWeight } = workerData;
  const A = arch;
  const P = paramViews(new Float32Array(pSAB), A);
  const N = paramCount(A);
  const rnd = mulberry32(hash(seed, wid, 12345));
  const ver = new Int32Array(workerData.vSAB);
  for (;;) {
    const version = Atomics.load(ver, 0);
    const gflat = new Float32Array(N);
    const G = paramViews(gflat, A);
    let loss = 0, cnt = 0, correct = 0, cols = 0;
    for (let b = 0; b < per; b++) {
      const img = renderPretrain(rnd);
      const pre = cnnPreprocess(img.gray, img.w, img.h, A.H);
      const F = cnnForward(P, pre.x, pre.W, A, true);
      const t = columnTargets(img, pre, F.J);
      const dZ = new Float32Array(F.J * A.ncls);
      const r = ceLoss(F.logits, F.J, A.ncls, t, dZ, bgWeight);
      backward(P, G, pre.x, F, dZ, A);
      loss += r.loss; cnt += r.cnt; correct += r.correct; cols += t.filter((v) => v >= 0).length;
    }
    parentPort.postMessage({ wid, version, loss, cnt, correct, cols, g: gflat }, [gflat.buffer]);
  }
} else {
  const args = process.argv.slice(2);
  const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
  const steps = Number(opt('steps', 10000));
  const nW = Number(opt('workers', 12));
  const per = Number(opt('per', 3));
  const lrMax = Number(opt('lr', 2e-3));
  const seed = Number(opt('seed', 1));
  const out = opt('out', fileURLToPath(new URL('./ckpt.bin', import.meta.url)));
  const init = opt('init', null);
  const arch = { ...CNN_ARCH, ...JSON.parse(opt('arch', '{}')) };
  const bgWeight = Number(opt('bgw', 1));
  const N = paramCount(arch);
  const pSAB = new SharedArrayBuffer(N * 4);
  const vSAB = new SharedArrayBuffer(4);
  const verArr = new Int32Array(vSAB);
  const maxStale = Number(opt('maxStale', 3 * nW));
  let stale = 0;
  const pflat = new Float32Array(pSAB);
  if (init && existsSync(init)) pflat.set(new Float32Array(readFileSync(init).buffer.slice(0)));
  else initParams(pflat, arch, mulberry32(seed * 31 + 7));
  const P = paramViews(pflat, arch);
  console.log('params', N, 'arch', JSON.stringify(arch), 'steps', steps, 'batch', nW * per);
  const m = new Float32Array(N), v = new Float32Array(N);
  const ema = Float32Array.from(pflat);
  const b1 = 0.9, b2 = 0.999, wd = 1e-5;
  const valEvery = Number(opt('valEvery', 5000));
  writeFileSync(out + '.json', JSON.stringify({ arch, steps, per, nW, lrMax, seed, gen: genName, init }));
  // fixed validation sets
  const vr = mulberry32(999);
  const valPre = Array.from({ length: 300 }, () => renderPretrain(vr));
  const valHold = {};
  for (const k of Object.keys(HOLDOUT)) { const r = mulberry32(hash(5, k.length, k.charCodeAt(2))); valHold[k] = Array.from({ length: 100 }, () => renderStyled(HOLDOUT[k], r)); }
  const evalSet = (imgs) => {
    let whole = 0, colOk = 0, colN = 0;
    for (const img of imgs) {
      const pre = cnnPreprocess(img.gray, img.w, img.h, arch.H);
      const F = cnnForward(P, pre.x, pre.W, arch, false);
      const t = columnTargets(img, pre, F.J);
      const lp = cnnLogSoftmaxRows(F.logits, F.J, arch.ncls);
      for (let j = 0; j < F.J; j++) if (t[j] >= 0) { let am = 0; for (let k = 1; k < arch.ncls; k++) if (lp[j * arch.ncls + k] > lp[j * arch.ncls + am]) am = k; colN++; if (am === t[j]) colOk++; }
      const n = img.label.length;
      const sc = new Float32Array(F.J), dg = new Int8Array(F.J);
      for (let j = 0; j < F.J; j++) { let bd = 0; for (let k = 1; k < 10; k++) if (lp[j * arch.ncls + k] > lp[j * arch.ncls + bd]) bd = k; sc[j] = lp[j * arch.ncls + bd]; dg[j] = bd; }
      const dp = cnnDP(F.J, n, 2, F.J, (i, j) => sc[j]);
      if (dp && dp.pos.map((j) => dg[j]).join('') === img.label) whole++;
    }
    return { whole: whole / imgs.length, col: colOk / colN };
  };

  let t0 = performance.now(), aggL = 0, aggC = 0, aggOk = 0, aggCols = 0, step = 0, skipped = 0, bestVal = -1;
  const workers = [];
  await new Promise((finish) => {
    const onMsg = (r) => {
      if (step >= steps) return;
      // drop gradients computed on parameters that are too old (e.g. the backlog that piles up during validation)
      if (step - r.version > maxStale) { stale++; return; }
      aggL += r.loss; aggC += r.cnt; aggOk += r.correct; aggCols += r.cols;
      const g = r.g, cnt = r.cnt;
      let gn = 0;
      for (let i = 0; i < N; i++) { g[i] /= cnt; gn += g[i] * g[i]; }
      gn = Math.sqrt(gn);
      // skip pathological batches (non-finite or exploding)
      if (!Number.isFinite(gn) || !(r.loss / cnt < 20) || gn > 100) { skipped++; return; }
      const clip = gn > 5 ? 5 / gn : 1;
      const warm = Math.min(1, (step + 1) / 500);
      const lr = lrMax * warm * (0.01 + 0.99 * 0.5 * (1 + Math.cos((Math.PI * step) / steps)));
      const bc1 = 1 - Math.pow(b1, step + 1), bc2 = 1 - Math.pow(b2, step + 1);
      for (let i = 0; i < N; i++) {
        const gi = g[i] * clip + wd * pflat[i];
        m[i] = b1 * m[i] + (1 - b1) * gi;
        v[i] = b2 * v[i] + (1 - b2) * gi * gi;
        pflat[i] -= (lr * (m[i] / bc1)) / (Math.sqrt(v[i] / bc2) + 1e-8);
      }
      const ed = Math.min(0.999, (1 + step) / (10 + step));
      for (let i = 0; i < N; i++) ema[i] = ed * ema[i] + (1 - ed) * pflat[i];
      step++;
      Atomics.store(verArr, 0, step);
      if (step % 500 === 0) {
        console.log(`step ${step} loss ${(aggL / aggC).toFixed(4)} colacc ${(aggOk / aggCols).toFixed(4)} lr ${lr.toExponential(2)} gn ${gn.toFixed(2)} skip ${skipped} stale ${stale} ${((performance.now() - t0) / 1000).toFixed(0)}s`);
        aggL = aggC = aggOk = aggCols = 0;
      }
      if (step % valEvery === 0 || step === steps) {
        writeFileSync(out, Buffer.from(pflat.buffer.slice(0)));
        writeFileSync(out.replace(/\.bin$/, '') + '-ema.bin', Buffer.from(ema.buffer.slice(0)));
        const vp = evalSet(valPre);
        const hs = Object.entries(valHold).map(([k, imgs]) => { const e = evalSet(imgs); return `${k} ${e.whole.toFixed(2)}/${e.col.toFixed(3)}`; });
        if (vp.col > bestVal) { bestVal = vp.col; writeFileSync(out.replace(/\.bin$/, '') + '-best.bin', Buffer.from(ema.buffer.slice(0))); }
        console.log(`  VAL@${step} pre whole ${vp.whole.toFixed(3)} col ${vp.col.toFixed(4)} | HOLD ${hs.join(' | ')}`);
      }
      if (step >= steps) finish();
    };
    for (let w = 0; w < nW; w++) {
      const wk = new Worker(fileURLToPath(import.meta.url), { workerData: { pSAB, vSAB, arch, seed, wid: w, per, bgWeight, genName } });
      wk.on('message', onMsg);
      workers.push(wk);
    }
  });
  for (const wk of workers) wk.terminate();
}
