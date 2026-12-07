// 把每種合成風格各畫幾張，拼成一張 PNG（研究時目視檢查合成圖用）
import { writeFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { renderCaptcha, mulberry32, STYLES } from './synth.mjs';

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

const out = process.argv[2] || 'research/samples/sheet.png';
const styles = Object.keys(STYLES);
const per = 3, Z = 3, pad = 6;
const cellW = 120 * Z, cellH = 40 * Z;
const W = per * (cellW + pad) + pad, H = styles.length * (cellH + pad) + pad;
const px = new Uint8Array(W * H).fill(128);
styles.forEach((s, row) => {
  const r = mulberry32(11 + row);
  for (let k = 0; k < per; k++) {
    const img = renderCaptcha(s, r);
    const ox = pad + k * (cellW + pad), oy = pad + row * (cellH + pad);
    for (let y = 0; y < img.h * Z; y++) for (let x = 0; x < img.w * Z; x++) {
      px[(oy + y) * W + ox + x] = Math.round(img.gray[Math.floor(y / Z) * img.w + Math.floor(x / Z)]);
    }
  }
});
writeFileSync(out, grayPNG(px, W, H));
console.log('wrote', out, 'rows =', styles.join(' / '));
