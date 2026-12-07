// bench adapter with config overrides: REC=path CFG='{"prior":0.5}' node research/bench/run.mjs research/cnn/tools/wrap.js
const path = require('path');
const mod = require(path.resolve(process.env.REC || path.join(__dirname, '..', 'recognizer.js')));
const over = JSON.parse(process.env.CFG || '{}');
module.exports = { createRecognizer: (cfg) => mod.createRecognizer(Object.assign({}, cfg, over)) };
