// Equal-tailed posterior intervals with the coverage of ±1, ±2 and ±3 Gaussian σ.
const cuts = [
  [0.0013498980316301, 'low3'],
  [0.0227501319481792, 'low2'],
  [0.1586552539314571, 'low1'],
  [0.8413447460685429, 'high1'],
  [0.9772498680518208, 'high2'],
  [0.9986501019683699, 'high3'],
];
const fields = ['mean', ...cuts.map((cut) => cut[1])];

export function profileColumns(size) {
  return Object.fromEntries(fields.map((name) => [name, new Float64Array(size)]));
}

export function storeColumn(columns, k, summary) {
  for (const key of fields) columns[key][k] = summary[key];
}

export function weightedProfileColumn(order, weights, total, values) {
  const out = {};
  let cumulative = 0,
    sum = 0,
    next = 0,
    threshold = total * cuts[0][0];
  for (let j = 0; j < order.length; j++) {
    const i = order[j],
      w = weights[i];
    if (!w) continue;
    const v = values[i];
    sum += v * w;
    cumulative += w;
    while (cumulative >= threshold) {
      out[cuts[next][1]] = v;
      next++;
      threshold = next < cuts.length ? total * cuts[next][0] : Infinity;
    }
  }
  out.mean = order.length === 1 ? values[order[0]] : sum / total;
  return out;
}
