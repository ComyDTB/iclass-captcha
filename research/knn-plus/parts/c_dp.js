/* ---------------- DP segmentation ---------------- */

function kpDP(costs, n, X, gmin, gmax, P, gapW) {
  var D = new Float32Array(n * X), B = new Int32Array(n * X), x, i, g;
  var pen = new Float32Array(gmax + 1);
  for (g = gmin; g <= gmax; g++) { var t = (g - P) / P; pen[g] = gapW * t * t; }
  for (x = 0; x < X; x++) D[x] = costs[x];
  for (i = 1; i < n; i++) {
    for (x = 0; x < X; x++) {
      var best = Infinity, arg = -1;
      for (g = gmin; g <= gmax; g++) {
        var xp = x - g;
        if (xp < 0) break;
        var v = D[(i - 1) * X + xp] + pen[g];
        if (v < best) { best = v; arg = xp; }
      }
      D[i * X + x] = best + costs[i * X + x];
      B[i * X + x] = arg;
    }
  }
  var bx = -1, bv = Infinity;
  for (x = 0; x < X; x++) if (D[(n - 1) * X + x] < bv) { bv = D[(n - 1) * X + x]; bx = x; }
  if (bx < 0 || bv === Infinity) return null;
  var pos = new Int32Array(n);
  pos[n - 1] = bx;
  for (i = n - 1; i > 0; i--) pos[i - 1] = B[i * X + pos[i]];
  return pos;
}
