// Backward pass for the cnn/core.js network (training only, Node).
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const core = require('./core.js');
export const { CNN_ARCH, cnnLayerShapes, cnnForward, cnnPreprocess, cnnLogSoftmaxRows, cnnDP, cnnPackParams, cnnUnpackParams } = core;

// one flat Float32Array (optionally on a SharedArrayBuffer) with per-layer views
export function paramViews(flat, A) {
  const P = {};
  let off = 0;
  for (const sh of cnnLayerShapes(A)) {
    P[sh.name] = { w: flat.subarray(off, off + sh.co * sh.fanIn), b: flat.subarray(off + sh.co * sh.fanIn, off + sh.co * sh.fanIn + sh.co) };
    off += sh.co * sh.fanIn + sh.co;
  }
  return P;
}
export function paramCount(A) {
  return cnnLayerShapes(A).reduce((n, sh) => n + sh.co * sh.fanIn + sh.co, 0);
}
export function initParams(flat, A, rnd) {
  const P = paramViews(flat, A);
  const gauss = () => { let u = 0, v = 0; while (u === 0) u = rnd(); v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  for (const sh of cnnLayerShapes(A)) {
    const std = Math.sqrt(2 / sh.fanIn) * (sh.name === 'c5' ? 0.5 : 1);
    const L = P[sh.name];
    for (let i = 0; i < L.w.length; i++) L.w[i] = gauss() * std;
    L.b.fill(sh.name === 'c5' ? 0 : 0.01);
  }
  return P;
}

function conv3Back(inp, C, H, W, wts, CO, dOut, dW, dB, dIn) {
  const HW = H * W;
  for (let co = 0; co < CO; co++) {
    const ob = co * HW;
    let sb = 0;
    for (let p = 0; p < HW; p++) sb += dOut[ob + p];
    dB[co] += sb;
    for (let ci = 0; ci < C; ci++) {
      const ib = ci * HW;
      const wb = (co * C + ci) * 9;
      for (let ky = 0; ky < 3; ky++) {
        const dy = ky - 1;
        const y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H - 1 : H;
        for (let kx = 0; kx < 3; kx++) {
          const dx = kx - 1;
          const x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W - 1 : W;
          const wv = wts[wb + ky * 3 + kx];
          let g = 0;
          for (let y = y0; y < y1; y++) {
            const orow = ob + y * W, irow = ib + (y + dy) * W + dx;
            if (dIn) {
              for (let x = x0; x < x1; x++) {
                const d = dOut[orow + x];
                g += d * inp[irow + x];
                dIn[irow + x] += wv * d;
              }
            } else {
              for (let x = x0; x < x1; x++) g += dOut[orow + x] * inp[irow + x];
            }
          }
          dW[wb + ky * 3 + kx] += g;
        }
      }
    }
  }
}

function poolBack(inp, C, H, W, py, px, dOut, dIn) {
  const Ho = (H / py) | 0, Wo = (W / px) | 0;
  for (let c = 0; c < C; c++) {
    for (let y = 0; y < Ho; y++) {
      for (let x = 0; x < Wo; x++) {
        let m = -Infinity, mi = -1;
        for (let a = 0; a < py; a++) for (let b = 0; b < px; b++) {
          const idx = c * H * W + (y * py + a) * W + x * px + b;
          if (inp[idx] > m) { m = inp[idx]; mi = idx; }
        }
        dIn[mi] += dOut[c * Ho * Wo + y * Wo + x];
      }
    }
  }
}

const bufs = {};
function zbuf(name, n) {
  let b = bufs[name];
  if (!b || b.length < n) { b = new Float32Array(Math.max(n, 1024)); bufs[name] = b; }
  const v = b.subarray(0, n);
  v.fill(0);
  return v;
}

// dW[co*F+f] += sum_p dOut[co*NP+p] * X[p*F+f]   (dOut channel-major, or row-major when rowMajor)
function gradW(dOut, X, NP, F, CO, dW, dB, rowMajor) {
  for (let co = 0; co < CO; co++) {
    const wb = co * F;
    let sb = 0;
    for (let p = 0; p < NP; p++) {
      const d = rowMajor ? dOut[p * CO + co] : dOut[co * NP + p];
      if (d === 0) continue;
      sb += d;
      const xb = p * F;
      for (let f = 0; f < F; f++) dW[wb + f] += d * X[xb + f];
    }
    dB[co] += sb;
  }
}
// dX[p*F+f] = sum_co dOut[co,p] * Wt[co*F+f]
function gradX(dOut, Wt, NP, F, CO, dX, rowMajor) {
  for (let p = 0; p < NP; p++) {
    const xb = p * F;
    for (let co = 0; co < CO; co++) {
      const d = rowMajor ? dOut[p * CO + co] : dOut[co * NP + p];
      if (d === 0) continue;
      const wb = co * F;
      for (let f = 0; f < F; f++) dX[xb + f] += d * Wt[wb + f];
    }
  }
}
function col2im3(dX, C, H, W, dIn) {
  const F = C * 9, HW = H * W;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const base = (y * W + x) * F;
    for (let ci = 0; ci < C; ci++) {
      const ib = ci * HW, o = base + ci * 9;
      for (let ky = 0; ky < 3; ky++) {
        const yy = y + ky - 1;
        if (yy < 0 || yy >= H) continue;
        for (let kx = 0; kx < 3; kx++) {
          const xx = x + kx - 1;
          if (xx < 0 || xx >= W) continue;
          dIn[ib + yy * W + xx] += dX[o + ky * 3 + kx];
        }
      }
    }
  }
}

// grads G (same views layout as P). dZ: J x NC gradient of loss w.r.t. logits. F = cnnForward(..., keep=true)
// layers: optional set of layer names to update; lower layers are skipped when not needed
export function backward(P, G, x, F, dZ, A, layers) {
  A = A || CNN_ARCH;
  const { H, W, H1, W1, H2, W2, H3 } = F.dims;
  const J = F.J, E = A.emb, NC = A.ncls, KW = A.kw4, half = (KW - 1) >> 1, C3 = A.c3;
  const want = (n) => !layers || layers.has(n);
  // c5
  const dEmb = zbuf('dEmb', J * E);
  if (want('c5')) gradW(dZ, F.emb, J, E, NC, G.c5.w, G.c5.b, true);
  if (!want('c4')) return;
  gradX(dZ, P.c5.w, J, E, NC, dEmb, true);
  for (let i = 0; i < dEmb.length; i++) if (F.emb[i] <= 0) dEmb[i] = 0;
  // c4 (im2col X4 kept by forward)
  const fan4 = C3 * H3 * KW;
  gradW(dEmb, F.X4, J, fan4, E, G.c4.w, G.c4.b, true);
  if (!want('c3')) return;
  const dX4 = zbuf('dX4', J * fan4);
  gradX(dEmb, P.c4.w, J, fan4, E, dX4, true);
  const dP3 = zbuf('dP3', C3 * H3 * W2);
  for (let j = 0; j < J; j++) for (let c = 0; c < C3; c++) for (let r = 0; r < H3; r++) {
    const rowBase = (c * H3 + r) * J, ob = j * fan4 + (c * H3 + r) * KW;
    for (let kx = 0; kx < KW; kx++) { const xx = j + kx - half; if (xx >= 0 && xx < J) dP3[rowBase + xx] += dX4[ob + kx]; }
  }
  const dA3 = zbuf('dA3', F.a3.length);
  poolBack(F.a3, C3, H2, W2, 2, 1, dP3, dA3);
  for (let i = 0; i < dA3.length; i++) if (F.a3[i] <= 0) dA3[i] = 0;
  const NP3 = H2 * W2, F3 = A.c2 * 9;
  gradW(dA3, F.X3, NP3, F3, A.c3, G.c3.w, G.c3.b, false);
  if (!want('c2')) return;
  const dX3 = zbuf('dX3', NP3 * F3);
  gradX(dA3, P.c3.w, NP3, F3, A.c3, dX3, false);
  const dP2 = zbuf('dP2', F.p2.length);
  col2im3(dX3, A.c2, H2, W2, dP2);
  const dA2 = zbuf('dA2', F.a2.length);
  poolBack(F.a2, A.c2, H1, W1, 2, 2, dP2, dA2);
  for (let i = 0; i < dA2.length; i++) if (F.a2[i] <= 0) dA2[i] = 0;
  const NP2 = H1 * W1, F2 = A.c1 * 9;
  gradW(dA2, F.X2, NP2, F2, A.c2, G.c2.w, G.c2.b, false);
  if (!want('c1')) return;
  const dX2 = zbuf('dX2', NP2 * F2);
  gradX(dA2, P.c2.w, NP2, F2, A.c2, dX2, false);
  const dP1 = zbuf('dP1', F.p1.length);
  col2im3(dX2, A.c1, H1, W1, dP1);
  const dA1 = zbuf('dA1', F.a1.length);
  poolBack(F.a1, A.c1, H, W, 2, 2, dP1, dA1);
  for (let i = 0; i < dA1.length; i++) if (F.a1[i] <= 0) dA1[i] = 0;
  conv3Back(x, 1, H, W, P.c1.w, A.c1, dA1, G.c1.w, G.c1.b, null);
}

// column targets: digit (0..9), 10 = background, -1 = ignore
export function columnTargets(img, prep, J, posTol = 2.5, bgMin = 4.5, bgFrac = 0.4) {
  const n = img.cx.length;
  const cxn = img.cx.map((c) => c * prep.sx);
  const pitch = cxn.map((c, i) => {
    let m = Infinity;
    if (i > 0) m = Math.min(m, c - cxn[i - 1]);
    if (i + 1 < n) m = Math.min(m, cxn[i + 1] - c);
    return Math.abs(m);
  });
  const t = new Int8Array(J);
  for (let j = 0; j < J; j++) {
    const xc = 4 * j + 2;
    let bi = -1, bo = Infinity;
    for (let i = 0; i < n; i++) { const o = Math.abs(xc - cxn[i]); if (o < bo) { bo = o; bi = i; } }
    if (bo <= posTol) t[j] = Number(img.label[bi]);
    else if (bo >= Math.max(bgMin, bgFrac * pitch[bi])) t[j] = 10;
    else t[j] = -1;
  }
  return t;
}

// softmax CE over labeled columns; fills dZ (unnormalized sum), returns {loss, cnt, correct}
export function ceLoss(logits, J, NC, targets, dZ, bgWeight = 1) {
  let loss = 0, cnt = 0, correct = 0;
  for (let j = 0; j < J; j++) {
    const t = targets[j];
    if (t < 0) { for (let k = 0; k < NC; k++) dZ[j * NC + k] = 0; continue; }
    const wgt = t === 10 ? bgWeight : 1;
    let m = -Infinity, am = 0;
    for (let k = 0; k < NC; k++) if (logits[j * NC + k] > m) { m = logits[j * NC + k]; am = k; }
    let s = 0;
    for (let k = 0; k < NC; k++) s += Math.exp(logits[j * NC + k] - m);
    for (let k = 0; k < NC; k++) {
      const p = Math.exp(logits[j * NC + k] - m) / s;
      dZ[j * NC + k] = wgt * (p - (k === t ? 1 : 0));
    }
    loss += wgt * -(logits[j * NC + t] - m - Math.log(s));
    cnt += wgt;
    if (am === t) correct++;
  }
  return { loss, cnt, correct };
}
