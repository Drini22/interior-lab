// Centered, weighted cross-products in the plotted coordinates (including log H/He).
// Storing one triangle gives both directions of each regression from the same draws.
const index = (row, col) => (row * (row + 1)) / 2 + col;

// ``rows``: the rows of the mask in ascending order, visited instead of testing the mask on every row.
export function pairMoments(columns, weights, mask = null, rows = null) {
  const n = columns.length,
    mean = new Float64Array(n),
    delta = new Float64Array(n);
  const cross = new Float64Array((n * (n + 1)) / 2);
  let weight = 0;
  for (let k = 0, count = rows ? rows.length : weights.length; k < count; k++) {
    const i = rows ? rows[k] : k,
      w = weights[i];
    if (!(w > 0) || (!rows && mask && !mask[i])) continue;
    const next = weight + w,
      fraction = w / next,
      scale = w * (weight / next);
    for (let y = 0, k = 0; y < n; y++) {
      delta[y] = columns[y][i] - mean[y];
      mean[y] += fraction * delta[y];
      const dy = scale * delta[y];
      for (let x = 0; x <= y; x++) cross[k++] += dy * delta[x];
    }
    weight = next;
  }
  return { weight, mean, cross };
}

export function poolMoments(parts) {
  // Total scatter = scatter between shard means + scatter within each shard.
  const columns = Array.from(parts[0].mean, (_, j) => parts.map((p) => p.mean[j]));
  const pooled = pairMoments(
    columns,
    parts.map((p) => p.weight),
  );
  for (const part of parts)
    for (let i = 0; i < pooled.cross.length; i++) pooled.cross[i] += part.cross[i];
  return pooled;
}

export function pairFit(moments, x, y) {
  if (!moments?.weight) return null;
  const { mean, cross } = moments;
  const xx = cross[index(x, x)],
    yy = cross[index(y, y)];
  if (!(xx > 0 && yy > 0)) return null;
  const xy = cross[index(Math.max(x, y), Math.min(x, y))];
  const r = xy / (Math.sqrt(xx) * Math.sqrt(yy)),
    slope = xy / xx;
  if (!Number.isFinite(r) || !Number.isFinite(slope)) return null;
  return { r: Math.max(-1, Math.min(1, r)), slope, x: mean[x], y: mean[y] };
}
