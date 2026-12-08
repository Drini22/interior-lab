// All probability estimates use every retained joint draw and its corrected weight.
export const variables = [
  { name: 'Core', unit: '%', kind: 'core' },
  { name: 'Mantle', unit: '%', kind: 'mantle' },
  { name: 'Water', unit: '%', kind: 'water' },
  { name: 'H/He', unit: 'log₁₀ %', kind: 'log_gas' },
  { name: 'Mass', unit: 'M⊕', kind: 'mass' },
  { name: 'Radius', unit: 'R⊕', kind: 'radius' },
  { name: 'Temperature', unit: 'K', kind: 'teq' },
];
export function number(x, digits = 2) {
  if (!Number.isFinite(x)) return '—';
  if (x !== 0 && Math.abs(x) < 0.01) return Number(x.toPrecision(2)).toString();
  return x.toLocaleString('en-US', { maximumFractionDigits: digits });
}
export function valueText(v, x) {
  if (!Number.isFinite(x)) return '—';
  if (v === 3) return number(10 ** x, 4) + '%';
  return number(x, v < 3 ? 2 : v === 6 ? 0 : 3) + (v < 3 ? '%' : ' ' + variables[v].unit);
}
// Positions in plot coordinates. Gas is averaged in mass percent before its log-axis transform.
export function histogramMean(summary, axis) {
  if (!summary?.weight) return NaN;
  const mean = summary.meanSums[axis] / summary.weight;
  return axis === 3 ? Math.log10(mean) : mean;
}
export const HOST = '@host';
export function contains(brush, columns, i, peers, host) {
  if (brush.member === HOST)
    return (
      !!host && containsPosition(brush, host(brush.x, i), brush.y === null ? null : host(brush.y, i))
    );
  const source = brush.member == null ? columns : peers?.[brush.member];
  return (
    !!source && containsPosition(brush, source[brush.x][i], brush.y === null ? null : source[brush.y][i])
  );
}
export function containsPosition(brush, x, y) {
  if (x < brush.xmin || x > brush.xmax) return false;
  if (brush.y === null) return true;
  if (y < brush.ymin || y > brush.ymax) return false;
  if (!brush.polygon) return true;
  const points = brush.polygon;
  let inside = false;
  for (let j = 0, k = points.length - 1; j < points.length; k = j++) {
    const [xa, ya] = points[j],
      [xb, yb] = points[k];
    if (ya > y !== yb > y && x < ((xb - xa) * (y - ya)) / (yb - ya) + xa) inside = !inside;
  }
  return inside;
}
// Sort float32 coordinates by their ordered IEEE bits. This also handles negative log-gas values.
// Four linear passes avoid a comparator sort for the million-row Atlas budget.
export function orderedIndices(col) {
  const n = col.length,
    bits = new Uint32Array(col.buffer, col.byteOffset, n);
  let from = new Uint32Array(n),
    to = new Uint32Array(n);
  for (let i = 0; i < n; i++) from[i] = i;
  if (n < 768) return from.sort((a, b) => col[a] - col[b]);
  const digit = (i, shift) => ((bits[i] ^ (bits[i] >>> 31 ? 0xffffffff : 0x80000000)) >>> shift) & 255;
  for (let shift = 0; shift < 32; shift += 8) {
    const offsets = new Uint32Array(256);
    for (let i = 0; i < n; i++) offsets[digit(from[i], shift)]++;
    let sum = 0;
    for (let j = 0; j < 256; j++) {
      const count = offsets[j];
      offsets[j] = sum;
      sum += count;
    }
    for (let i = 0; i < n; i++) {
      const idx = from[i];
      to[offsets[digit(idx, shift)]++] = idx;
    }
    [from, to] = [to, from];
  }
  return from;
}
export const DISPLAY_DRAWS = 2100;
export const HISTOGRAM_BINS = 28;
export function sumWeightSquares(weights) {
  let squares = 0;
  for (const w of weights) squares += w * w;
  return squares;
}
export const effectiveSize = (weight, squares) => (squares ? (weight * weight) / squares : 0);
export function plotCoordinate(axis, raw) {
  return axis < 3 ? Math.fround(100 * raw) : axis === 3 ? Math.fround(raw + 2) : raw;
}
export class Posterior {
  constructor(raw, cloudSize = DISPLAY_DRAWS, systemWeights = null) {
    this.n = raw.length / 8;
    this.weights = systemWeights ?? new Float32Array(this.n);
    this.columns = variables.map(() => new Float32Array(this.n));
    this.groups = new Uint8Array(this.n);
    this.total = 0;
    this.gasPercent = new Float32Array(this.n);
    this.meanSums = variables.map(() => 0);
    for (let i = 0, j = 0; i < this.n; i++, j += 8) {
      if (!systemWeights) this.weights[i] = raw[j];
      const w = this.weights[i];
      this.total += w;
      for (let v = 0; v < 7; v++) this.columns[v][i] = plotCoordinate(v, raw[j + v + 1]);
      this.gasPercent[i] = 10 ** this.columns[3][i];
      for (let v = 0; v < variables.length; v++)
        this.meanSums[v] += w * (v === 3 ? this.gasPercent[i] : this.columns[v][i]);
      this.groups[i] = raw[j + 3] < 0.01 ? 0 : raw[j + 3] < 0.05 ? 1 : 2;
    }
    this.order = [];
    this.limits = [];
    this.cloud = cloudSize ? this.resample(cloudSize) : [];
  }
  // Systematic sampling with probability proportional to posterior weight, for drawing dots only.
  resample(max) {
    if (!this.n || !this.total) return [];
    const step = this.total / max,
      indices = [];
    let i = 0,
      sum = this.weights[0];
    for (let k = 0; k < max; k++) {
      const target = step * (k + 0.5);
      while (i + 1 < this.n && sum < target) sum += this.weights[++i];
      indices.push(i);
    }
    return indices;
  }
  quantiles(v, levels, mask = null, total = this.total) {
    if (!this.n || !total) return levels.map(() => NaN);
    const col = this.columns[v];
    const order = (this.order[v] ??= orderedIndices(col));
    const out = [];
    let q = 0,
      sum = 0;
    for (const i of order) {
      if (mask && !mask[i]) continue;
      sum += this.weights[i];
      while (q < levels.length && sum >= total * levels[q]) {
        out.push(col[i]);
        q++;
      }
      if (q === levels.length) break;
    }
    return out;
  }
  domain(v) {
    if (this.limits[v]) return this.limits[v];
    let [a, b] = this.quantiles(v, [0.0025, 0.9975]);
    return (this.limits[v] = paddedDomain(v, a, b));
  }
  selection(filters, brush) {
    if (!filters.length && !brush)
      return { mask: null, weight: this.total, count: this.n, probability: 1, meanSums: this.meanSums };
    const mask = new Uint8Array(this.n),
      meanSums = variables.map(() => 0);
    let weight = 0,
      count = 0;
    for (let i = 0; i < this.n; i++) {
      if (filters.some((f) => contains(f.area, this.columns, i, this.peers, this.host) === f.exclude))
        continue;
      if (brush && !contains(brush, this.columns, i, this.peers, this.host)) continue;
      const w = this.weights[i];
      mask[i] = 1;
      weight += w;
      count++;
      for (let v = 0; v < variables.length; v++)
        meanSums[v] += w * (v === 3 ? this.gasPercent[i] : this.columns[v][i]);
    }
    return { mask, weight, count, meanSums, probability: this.total ? weight / this.total : 0 };
  }
  histogram(v, bins, mask = null, limits = this.domain(v)) {
    const [lo, hi] = limits,
      scale = bins / (hi - lo),
      out = new Float64Array(bins * 3);
    for (let i = 0; i < this.n; i++) {
      if (mask && !mask[i]) continue;
      const b = Math.floor((this.columns[v][i] - lo) * scale);
      if (b >= 0 && b < bins) out[b * 3 + this.groups[i]] += this.weights[i];
    }
    return out;
  }
  // A mask belongs to shared realization IDs. Its moments belong to one planet.
  projectSelection(selection, source) {
    if (this === source) return selection;
    if (!selection.mask) return { ...selection, meanSums: this.meanSums };
    const meanSums = variables.map(() => 0);
    for (let i = 0; i < this.n; i++)
      if (selection.mask[i]) {
        const w = this.weights[i];
        for (let j = 0; j < meanSums.length; j++)
          meanSums[j] += w * (j === 3 ? this.gasPercent[i] : this.columns[j][i]);
      }
    return { ...selection, meanSums };
  }
}

export function paddedDomain(v, a, b) {
  const pad = Math.max(0.065 * (b - a), Math.abs(b) * 0.0002, 0.0001);
  a -= pad;
  b += pad;
  if (v < 3) {
    a = Math.max(0, a);
    b = Math.min(100, b);
  }
  return [a, b];
}
