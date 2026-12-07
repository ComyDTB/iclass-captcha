// Hard synthetic domains for on-device learning tests: holdout fonts (never used in pretraining) with heavier
// interference, overlap, warp and low contrast, so the pretrained model reads only a minority of digits.
// Synthetic only: no real captchas are used anywhere in the research scripts.
import { HOLDOUT } from './gen.mjs';
const H = HOLDOUT;
export const HARD = {
  x_bitmap: { ...H.h_bitmap, lines: 7, lineThick: [1.2, 2.2], lineSameInk: 0.8, dots: 200, noise: 22, contrast: [70, 120], warp: [1.5, 2.5], jitterY: 0.16, rot: 0.3 },
  x_hand: { ...H.h_hand, wf: [1.0, 1.25], span: [0.65, 0.8], lines: 5, arcs: 3, arcThick: [1.5, 2.5], lineSameInk: 0.7, noise: 20, warp: [1.5, 3], contrast: [70, 130] },
  x_handov: { ...H.h_handov, wf: [1.15, 1.4], rot: 0.45, lines: 5, arcs: 2, lineSameInk: 0.7, noise: 18, warp: [2, 3.5] },
  x_dots: { ...H.h_dots, contrast: [40, 70], lines: 5, lineSameInk: 0.9, lineThick: [1, 2], dots: 150, noise: 14, wf: [0.95, 1.1], warp: [1, 2] },
  x_big: { ...H.h_big, lines: 10, lineSameInk: 0.8, lineThick: [1, 2], arcs: 3, noise: 30, contrast: [60, 110], warp: [2, 4] },
  // interference darker and thicker than the digits, crowded overlapping glyphs
  x_dark: { ...H.h_bitmap, wf: [1.05, 1.3], span: [0.6, 0.75], lines: 6, lineThick: [1.5, 2.8], lineSameInk: 0.2, lineDark: 0.7, arcs: 3, arcThick: [1.5, 3], dots: 250, noise: 25, contrast: [60, 100], warp: [2, 3], rot: 0.35 },
  x_scrawl: { ...H.h_hand, wf: [1.2, 1.5], span: [0.6, 0.75], thick: [0.12, 0.18], rot: 0.5, shear: 0.35, lines: 6, lineThick: [1.5, 2.5], lineSameInk: 0.3, lineDark: 0.6, arcs: 3, noise: 25, warp: [2.5, 4], contrast: [60, 110] },
};
