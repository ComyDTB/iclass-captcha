import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const C = require('./core.js');
import { paramViews, paramCount, initParams } from './nnback.mjs';
import { mulberry32, renderPretrain } from './gen.mjs';
const A = C.CNN_ARCH; const rnd = mulberry32(5);
const flat = new Float32Array(paramCount(A)); const P = initParams(flat, A, rnd);
const W = 128, H = 32; const x = new Float32Array(W * H).map(() => Math.random());
const T = {};
const tm = (k, f) => { const t = performance.now(); f(); T[k] = (T[k] || 0) + performance.now() - t; };
for (let it = 0; it < 300; it++) {
  const a1 = new Float32Array(A.c1 * H * W);
  tm('c1', () => { C.cnnConv3(x, 1, H, W, P.c1.w, 0, P.c1.b, 0, A.c1, a1); });
  const p1 = new Float32Array(A.c1 * 16 * 64);
  tm('pool1', () => C.cnnPool(a1, A.c1, H, W, 2, 2, p1));
  const X2 = new Float32Array(16 * 64 * 72);
  tm('im2col2', () => C.cnnIm2col3(p1, A.c1, 16, 64, X2));
  const a2 = new Float32Array(16 * 16 * 64);
  tm('mm2', () => C.cnnMatmulRelu(X2, 16 * 64, 72, P.c2.w, P.c2.b, 16, a2, false, true));
  const a2b = new Float32Array(16 * 16 * 64);
  tm('conv2direct', () => C.cnnConv3(p1, A.c1, 16, 64, P.c2.w, 0, P.c2.b, 0, 16, a2b));
  tm('fwd', () => C.cnnForward(P, x, W, A, false));
}
for (const k in T) console.log(k, (T[k] / 300).toFixed(3));
