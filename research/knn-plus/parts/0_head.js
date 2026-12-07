/*
 * knn-plus: instance-based (no neural net) captcha digit recognizer.  Classic script, no imports, no Node APIs.
 *
 * Pipeline
 *   1. ink map: polarity from histogram tails, per-column/per-row background removal, noise floor,
 *      contrast normalisation, despeckle  -> ink in 0..1 (style independent)
 *   2. normalised image (whole image height -> NH rows, 4-bit) is what gets stored per learned captcha
 *   3. text band + pitch are estimated from the stored captchas; a strip (band -> HS rows) is cut
 *   4. features: 8 gradient-direction planes (Sobel, parallelogram split), Gaussian-blurred, sampled on a
 *      GX x GY grid over a pitch-wide window, sqrt power transform, L2-normalised
 *   5. metric: within-class whitening (shrinkage covariance learned from the user's own glyphs), cosine
 *   6. segmentation: DP over window positions (scan cost = nearest class representative) + spacing prior;
 *      labelled captchas are force-aligned the same way to cut their glyph prototypes
 *   7. classification: per-class mean of the k nearest prototypes over small x/y shifts
 *   8. confidence: threshold on the smallest per-slot margin, chosen from leave-one-captcha-out
 *      predictions on the stored captchas (target precision), with a wrong-label guard
 */
var KP_CFG = {
  NH: 32, // stored normalized image height (whole image height)
  NW_MAX: 256,
  Q: 15, // ink quantization levels for storage
  HS: 16, // strip (band) rows
  GX: 4, // feature grid columns
  GY: 5, // feature grid rows
  NDIR: 8, // gradient directions
  SIG: 1.0, // plane blur sigma (strip px)
  XW: 0.5, // gaussian column weighting (fraction of window width)
  SX: 1, // query x shifts (+-)
  SY: 2, // query y shifts (+-)
  SHRINK: 0.5, // covariance shrinkage
  KNN: 3,
  WIN: 1.0, // window width = pitch * WIN
  GAP_MIN: 0.5,
  GAP_MAX: 1.7,
  GAP_W: 0.15,
  EVEN_W: 0.1,
  C0: 0.55,
  DELTA: 0.08,
  M_REP: 6, // representative prototypes per class for the scan
  REP_TYP: 0.6,
  TOPC: 4, // classes fully evaluated per slot
  REALIGN_FRAC: 0.5,
  N_CAL: 60,
  PREC: 0.97,
  TAU_MIN: 0.02,
  PRIOR_ERR: 0.5,
  SUSPECT_RANK: 2,
  SUSPECT_MARGIN: 0.1,
  REEST_UNTIL: 12,
  TAU0: 0.25,
};

