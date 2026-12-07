import { CNN_ARCH, cnnForward, cnnPreprocess, paramViews, paramCount, initParams, backward, columnTargets, ceLoss } from './nnback.mjs';
import { mulberry32, renderPretrain } from './gen.mjs';
const A = CNN_ARCH;
const rnd = mulberry32(5);
const N = paramCount(A);
console.log('params', N);
const flat = new Float32Array(N); const P = initParams(flat, A, rnd);
const gflat = new Float32Array(N); const G = paramViews(gflat, A);
const img = renderPretrain(rnd);
const pre = cnnPreprocess(img.gray, img.w, img.h);
const lossOf = () => { const F = cnnForward(P, pre.x, pre.W, A, true); const t = columnTargets(img, pre, F.J); const dZ = new Float32Array(F.J*A.ncls); return { r: ceLoss(F.logits, F.J, A.ncls, t, dZ), F, dZ, t }; };
const { r, F, dZ } = lossOf();
backward(P, G, pre.x, F, dZ, A);
console.log('W', pre.W, 'J', F.J, 'loss', r.loss, 'cnt', r.cnt);
// numeric check on random params
let maxRel = 0;
for (let t = 0; t < 40; t++) {
  const i = Math.floor(rnd() * N);
  const old = flat[i]; const eps = 1e-2;
  flat[i] = old + eps; const lp = lossOf().r.loss; flat[i] = old - eps; const lm = lossOf().r.loss; flat[i] = old;
  const num = (lp - lm) / (2 * eps);
  const rel = Math.abs(num - gflat[i]) / Math.max(1e-3, Math.abs(num) + Math.abs(gflat[i]));
  if (rel > maxRel) maxRel = rel;
  if (rel > 0.05) console.log('mismatch', i, num, gflat[i]);
}
console.log('max rel err', maxRel);
// timing
let t0 = performance.now(); for (let k = 0; k < 50; k++) cnnForward(P, pre.x, pre.W, A, false); console.log('fwd ms', (performance.now() - t0) / 50, 'W', pre.W);
t0 = performance.now(); for (let k = 0; k < 20; k++) { const o = lossOf(); backward(P, G, pre.x, o.F, o.dZ, A); } console.log('fwd+bwd ms', (performance.now() - t0) / 20);
t0 = performance.now(); for (let k = 0; k < 50; k++) cnnPreprocess(img.gray, img.w, img.h); console.log('prep ms', (performance.now() - t0) / 50);
