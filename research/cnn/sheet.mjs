// Visual check of the cnn/ generator: node research/cnn/sheet.mjs [out.png] [pre|hold]
import { writeFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { mulberry32, renderPretrain, renderStyled, HOLDOUT } from './gen.mjs';

function crc32(buf) {
  let c, crc = 0xffffffff;
  for (let n = 0; n < buf.length; n++) {
    c = (crc ^ buf[n]) & 0xff;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crc = (crc >>> 8) ^ c;
  }
  return (crc ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, 'latin1'), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
}
export function grayPNG(px, w, h) {
  const raw = Buffer.alloc((w + 1) * h);
  for (let y = 0; y < h; y++) { raw[y * (w + 1)] = 0; for (let x = 0; x < w; x++) raw[y * (w + 1) + 1 + x] = px[y * w + x]; }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 0;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

const out = process.argv[2] || 'research/cnn/sheet.png';
const mode = process.argv[3] || 'pre';
const rnd = mulberry32(12345);
const imgs = [];
if (mode === 'pre') for (let i = 0; i < 36; i++) imgs.push(renderPretrain(rnd));
else for (const k of Object.keys(HOLDOUT)) for (let i = 0; i < 4; i++) imgs.push(renderStyled(HOLDOUT[k], rnd));
const Z = 2, cols = 4, cellW = 210 * Z, cellH = 70 * Z;
const rows = Math.ceil(imgs.length / cols);
const W = cols * cellW, H = rows * cellH;
const px = new Uint8Array(W * H).fill(128);
imgs.forEach((im, k) => {
  const ox = (k % cols) * cellW + 4, oy = Math.floor(k / cols) * cellH + 4;
  for (let y = 0; y < im.h * Z && oy + y < H; y++) for (let x = 0; x < im.w * Z && x < cellW - 8; x++) {
    px[(oy + y) * W + ox + x] = Math.round(im.gray[Math.floor(y / Z) * im.w + Math.floor(x / Z)]);
  }
  // mark centers
  for (const c of im.cx) { const x = ox + Math.round(c * Z); if (x < W) for (let y = 0; y < 4; y++) px[(oy + im.h * Z + 1 + y) * W + x] = 255; }
});
writeFileSync(out, grayPNG(px, W, H));
console.log('wrote', out, imgs.map((i) => i.label).join(' '));
