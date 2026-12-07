// 基準：目前 1.2.0 版的本機辨識（src/local-ocr.js：墨水特徵＋平移餘弦距離＋每數字 2 近鄰）
const { createLocalOcr, extractFeatures } = require('../../src/local-ocr.js');

function createRecognizer() {
  const ocr = createLocalOcr();
  return {
    learn(gray, w, h, label) {
      ocr.learn(extractFeatures(gray, w, h, label.length), label);
    },
    predict(gray, w, h, n) {
      const p = ocr.predict(extractFeatures(gray, w, h, n));
      return { digits: p.digits, confident: p.usable, conf: p.minMargin };
    },
    exportJSON() {
      return ocr.toJSON();
    },
  };
}

module.exports = { createRecognizer };
