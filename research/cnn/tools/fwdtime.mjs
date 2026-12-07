// forward-pass timing of candidate architectures (random weights) on a W x 32 input
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const C = require('../core.js');
import { paramCount, initParams } from '../nnback.mjs';
import { mulberry32 } from '../gen.mjs';
const W = Number(process.argv[2] || 107);
const archs = { A: { c1: 8, c2: 16, c3: 48, emb: 96 }, B: { c1: 12, c2: 24, c3: 64, emb: 128 }, C: { c1: 8, c2: 24, c3: 64, emb: 96 }, D: { c1: 10, c2: 20, c3: 56, emb: 112 } };
const x = new Float32Array(32 * W).map((_, i) => (Math.sin(i * 0.37) + 1) / 2);
for (let rep = 0; rep < 2; rep++) for (const [k, a] of Object.entries(archs)) {
  const A = { ...C.CNN_ARCH, ...a };
  const flat = new Float32Array(paramCount(A)); const P = initParams(flat, A, mulberry32(1));
  for (let i = 0; i < 20; i++) C.cnnForward(P, x, W, A, false);
  const t0 = performance.now(); const n = 100;
  for (let i = 0; i < n; i++) C.cnnForward(P, x, W, A, false);
  console.log(k, JSON.stringify(a), 'params', paramCount(A), 'fwd ms', ((performance.now() - t0) / n).toFixed(2));
}
