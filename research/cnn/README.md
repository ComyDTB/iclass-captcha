# research/cnn — tiny fully-convolutional CNN + on-device head adaptation

`recognizer.js` (generated, classic script, no imports, no Node APIs, no eval) exports `createRecognizer`.

## Pipeline

1. **Preprocess** (`core.js: cnnPreprocess`): ink = |gray - local background| (background = median of
   column blocks), scaled by the 97th percentile (polarity independent: dark-on-light and light-on-dark look the
   same), resized to height 32 (area averaging).
2. **CNN** (`core.js: cnnForward`), fully convolutional over the whole captcha, no slot segmentation:
   conv3x3 (c1) -> ReLU -> maxpool 2x2 -> conv3x3 (c2) -> ReLU -> maxpool 2x2 -> conv3x3 (c3) -> ReLU ->
   maxpool 2x1 (vertical) -> "column" conv over the full remaining height x 3 columns (c4, the embedding, ReLU)
   -> linear head (c5) -> 11 classes per column {0..9, background}. One output column per 4 input pixels.
3. **Decode** (`rec-body.js: decode`): dynamic programming picks n ordered columns (gap limits learned from the
   user's samples) maximizing the summed best-digit log-probability. Score for confidence = min over the n
   picked columns of logit(p(digit)), capped by any strong digit peak the reading did not use.

## Pretraining (offline, synthetic only)

* Data: `gen-v1.mjs` (used for the shipped L1 weights) / `gen.mjs` (v2 = v1 + "interference darker than ink"),
  fonts in `fonts.mjs`: hand-written stroke fonts (3-4 variants per digit, random "boxiness", elastic jitter,
  calligraphic width, outline), seven-segment, four bitmap fonts (3x5, 5x7, 6x8, 5x9) with optional dot-matrix
  / cell gaps. Every captcha draws a random style: size 20-64 px high, aspect 2.4-5.5, 4-8 digits, layouts
  even / tight / overlapping / jittered, rotation, shear, slant, warp, blur, either polarity, low contrast,
  gradients, textures, lines, sine arcs, circles, dots, pixel noise. The bench's `synth.mjs` (its fonts and
  STYLES) is **not** used for pretraining. `HOLDOUT` styles in `gen.mjs` use two fonts never used in
  pretraining and serve only for validation (`evalhold.mjs`).
* Targets: per output column, the digit whose glyph centre is within 2.5 px (32-px scale), background when far
  from every centre, ignored in between.
* Training: `train.mjs` (Adam, cosine LR, EMA weights, asynchronous data-parallel worker threads; gradients
  older than 3 x workers steps are discarded).
* Reproduce the shipped weights:
  `node research/cnn/train.mjs --gen ./gen-v1.mjs --steps 200000 --workers 16 --per 4 --lr 1.5e-3 --valEvery 10000 --seed 3 --arch '{"c3":48,"emb":96}' --out research/cnn/ckpt-L1.bin`
  then `node research/cnn/build.mjs research/cnn/ckpt-L1-ema.bin` (int8 per-channel weights, base64, embedded
  in recognizer.js). Asynchronous training is not bit-exact between runs (thread timing).

## On-device learning (`rec-body.js`)

* The backbone is frozen; only the 11 x (E+1) head is adapted.
* `learn()`: one forward pass; prediction before learning is recorded (shadow); the label's digits are aligned
  to columns by DP; the column embeddings of the captcha are kept (4-bit, sqrt companding, one scale per captcha,
  in memory exactly as persisted).
* `train()`: re-align, build rows (aligned columns -> digit, 5 far columns -> background), fit the head from the
  pretrained head (mean CE + L2 pull toward the pretrained head; preconditioned gradient descent: the
  preconditioner is the inverse of 0.25 * input covariance + prior, 8 Nesterov steps). 4-fold cross-validation
  over captchas gives honest predictions, used for
  * label noise: a single-digit disagreement where the model is sure of its digit (logit >= 4) and the label's
    digit has log-probability <= -10 at that column is treated as a wrong label (at most
    5% * N + 2 sqrt(5% * N) + 1 of them); that digit is not trained on and the captcha is left out of calibration;
  * adapted vs pretrained head: the adapted head is used only if its CV accuracy is >= the pretrained head's
    accuracy on the same captchas (the pretrained head never saw them, so that is honest too);
  * threshold: lowest score t such that among CV records with score >= t (at least 12) the Wilson upper bound
    (z = 1) of the error rate is <= 3%. No threshold (nothing confident) until enough evidence exists.
* `exportJSON()` / `importJSON()`: head, threshold, gap limits, shadow log, per captcha label + positions +
  4-bit column embeddings (about 1.9 KB per captcha).
