import { CNN_ARCH, cnnForward, cnnPreprocess, paramViews, paramCount, initParams, backward, columnTargets, ceLoss } from './nnback.mjs';
import { mulberry32, renderPretrain } from './gen.mjs';
const A = CNN_ARCH; const N = paramCount(A);
for (const shared of [false, true, false, true]) {
  const flat = shared ? new Float32Array(new SharedArrayBuffer(N * 4)) : new Float32Array(N);
  const P = initParams(flat, A, mulberry32(3));
  const gflat = shared ? new Float32Array(new SharedArrayBuffer(N * 4)) : new Float32Array(N);
  const G = paramViews(gflat, A);
  const rnd = mulberry32(7);
  const t0 = performance.now(); let tr = 0, tf = 0, tb = 0;
  for (let i = 0; i < 60; i++) {
    let t = performance.now();
    const img = renderPretrain(rnd); const pre = cnnPreprocess(img.gray, img.w, img.h);
    tr += performance.now() - t; t = performance.now();
    const F = cnnForward(P, pre.x, pre.W, A, true);
    const tt = columnTargets(img, pre, F.J); const dZ = new Float32Array(F.J * A.ncls); ceLoss(F.logits, F.J, A.ncls, tt, dZ);
    tf += performance.now() - t; t = performance.now();
    backward(P, G, pre.x, F, dZ, A);
    tb += performance.now() - t;
  }
  console.log('shared', shared, 'ms/img', ((performance.now() - t0) / 60).toFixed(2), 'render', (tr / 60).toFixed(2), 'fwd', (tf / 60).toFixed(2), 'bwd', (tb / 60).toFixed(2));
}
