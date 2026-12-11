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
// toLocaleString builds a formatter at every call: one is kept per number of digits.
const formats = new Map();
export function number(x, digits = 2) {
  if (!Number.isFinite(x)) return '—';
  if (x !== 0 && Math.abs(x) < 0.01) return Number(x.toPrecision(2)).toString();
  let format = formats.get(digits);
  if (!format)
    formats.set(digits, (format = new Intl.NumberFormat('en-US', { maximumFractionDigits: digits })));
  return format.format(x);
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
// The polygon test of containsPosition for many points: the same crossings, counted over the edges
// that reach the height of the point only. A lasso has hundreds of edges and a point meets a few.
export function polygonTest(points) {
  const m = points.length,
    xa = new Float64Array(m),
    ya = new Float64Array(m),
    xb = new Float64Array(m),
    yb = new Float64Array(m);
  let lo = Infinity,
    hi = -Infinity;
  for (let j = 0, k = m - 1; j < m; k = j++) {
    xa[j] = points[j][0];
    ya[j] = points[j][1];
    xb[j] = points[k][0];
    yb[j] = points[k][1];
    lo = Math.min(lo, ya[j]);
    hi = Math.max(hi, ya[j]);
  }
  const crosses = (j, x, y) =>
    ya[j] > y !== yb[j] > y && x < ((xb[j] - xa[j]) * (y - ya[j])) / (yb[j] - ya[j]) + xa[j];
  if (m <= 12 || !(hi > lo))
    return (x, y) => {
      let inside = false;
      for (let j = 0; j < m; j++) if (crosses(j, x, y)) inside = !inside;
      return inside;
    };
  const bands = Math.min(256, m),
    scale = bands / (hi - lo),
    band = (y) => Math.min(bands - 1, Math.floor((y - lo) * scale)),
    first = new Int32Array(bands + 1);
  // An edge is listed in every band between its two ends, so the band of a point holds every edge that crosses its height.
  for (let j = 0; j < m; j++)
    for (let b = band(Math.min(ya[j], yb[j])), end = band(Math.max(ya[j], yb[j])); b <= end; b++)
      first[b + 1]++;
  for (let b = 0; b < bands; b++) first[b + 1] += first[b];
  const edges = new Int32Array(first[bands]),
    next = first.slice(0, bands);
  for (let j = 0; j < m; j++)
    for (let b = band(Math.min(ya[j], yb[j])), end = band(Math.max(ya[j], yb[j])); b <= end; b++)
      edges[next[b]++] = j;
  return (x, y) => {
    if (!(y >= lo && y <= hi)) return false;
    let inside = false;
    for (let b = band(y), e = first[b], end = first[b + 1]; e < end; e++)
      if (crosses(edges[e], x, y)) inside = !inside;
    return inside;
  };
}
// One area as a test of row i: the answer of contains(), with its columns and its polygon looked up once.
function rowTest(area, columns, peers, host) {
  const { xmin, xmax, ymin, ymax, x: ax, y: ay } = area,
    inside = ay !== null && area.polygon ? polygonTest(area.polygon) : null;
  if (area.member === HOST) {
    if (!host) return () => false;
    return (i) => {
      const x = host(ax, i);
      if (x < xmin || x > xmax) return false;
      if (ay === null) return true;
      const y = host(ay, i);
      if (y < ymin || y > ymax) return false;
      return !inside || inside(x, y);
    };
  }
  const source = area.member == null ? columns : peers?.[area.member];
  if (!source) return () => false;
  const xs = source[ax],
    ys = ay === null ? null : source[ay];
  return (i) => {
    const x = xs[i];
    if (x < xmin || x > xmax) return false;
    if (!ys) return true;
    const y = ys[i];
    if (y < ymin || y > ymax) return false;
    return !inside || inside(x, y);
  };
}
// The rows of a selection in ascending order, listed once: its statistics then visit the selected rows only.
export function selectedRows(s) {
  if (!s?.mask) return null;
  if (!s.rows) {
    const mask = s.mask,
      rows = new Int32Array(s.count);
    for (let i = 0, k = 0; k < rows.length; i++) if (mask[i]) rows[k++] = i;
    s.rows = rows;
  }
  return s.rows;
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
// The same for double-precision values (the host stars): the order a stable comparator sort gives, equal values in
// the order of their rows, by eight linear passes over the ordered IEEE bits. A comparator sort of the stars of a
// system cost as much as drawing them on a graphics card.
const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
export function orderedDoubles(col) {
  const n = col.length;
  let from = new Uint32Array(n),
    to = new Uint32Array(n);
  for (let i = 0; i < n; i++) from[i] = i;
  const plain = () => from.sort((a, b) => col[a] - col[b]);
  if (n < 512 || !LITTLE_ENDIAN) return plain();
  const words = new Uint32Array(col.buffer, col.byteOffset, 2 * n),
    keys = [new Uint32Array(n), new Uint32Array(n)]; // low and high halves, in unsigned order
  for (let i = 0; i < n; i++) {
    const x = col[i];
    if (x !== x) return plain();
    // Minus zero sorts as zero, as it compares.
    const low = x === 0 ? 0 : words[2 * i],
      high = x === 0 ? 0 : words[2 * i + 1];
    if (high >>> 31) {
      keys[0][i] = ~low >>> 0;
      keys[1][i] = ~high >>> 0;
    } else {
      keys[0][i] = low;
      keys[1][i] = (high | 0x80000000) >>> 0;
    }
  }
  const offsets = new Uint32Array(256);
  for (const key of keys)
    for (let shift = 0; shift < 32; shift += 8) {
      offsets.fill(0);
      for (let i = 0; i < n; i++) offsets[(key[i] >>> shift) & 255]++;
      if (offsets[(key[0] >>> shift) & 255] === n) continue; // every value has this digit
      let sum = 0;
      for (let j = 0; j < 256; j++) {
        const count = offsets[j];
        offsets[j] = sum;
        sum += count;
      }
      for (let i = 0; i < n; i++) {
        const idx = from[i];
        to[offsets[(key[idx] >>> shift) & 255]++] = idx;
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
    // The arrays and the sums are held in variables of their own while the rows are read (the sums in the order and
    // the precision they always had): through the object, every row looked each of them up again.
    const n = this.n,
      weights = this.weights,
      [c0, c1, c2, c3, c4, c5, c6] = this.columns,
      gasPercent = this.gasPercent,
      groups = this.groups;
    let total = 0,
      s0 = 0,
      s1 = 0,
      s2 = 0,
      s3 = 0,
      s4 = 0,
      s5 = 0,
      s6 = 0;
    for (let i = 0, j = 0; i < n; i++, j += 8) {
      if (!systemWeights) weights[i] = raw[j];
      const w = weights[i];
      total += w;
      c0[i] = plotCoordinate(0, raw[j + 1]);
      c1[i] = plotCoordinate(1, raw[j + 2]);
      c2[i] = plotCoordinate(2, raw[j + 3]);
      c3[i] = plotCoordinate(3, raw[j + 4]);
      c4[i] = raw[j + 5];
      c5[i] = raw[j + 6];
      c6[i] = raw[j + 7];
      gasPercent[i] = 10 ** c3[i];
      s0 += w * c0[i];
      s1 += w * c1[i];
      s2 += w * c2[i];
      s3 += w * gasPercent[i];
      s4 += w * c4[i];
      s5 += w * c5[i];
      s6 += w * c6[i];
      groups[i] = raw[j + 3] < 0.01 ? 0 : raw[j + 3] < 0.05 ? 1 : 2;
    }
    this.total = total;
    this.meanSums = [s0, s1, s2, s3, s4, s5, s6];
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
    const n = this.n,
      mask = new Uint8Array(n),
      meanSums = variables.map(() => 0),
      weights = this.weights,
      values = this.columns.map((col, v) => (v === 3 ? this.gasPercent : col)),
      tests = filters.map((f) => rowTest(f.area, this.columns, this.peers, this.host)),
      exclude = filters.map((f) => f.exclude),
      picked = brush ? rowTest(brush, this.columns, this.peers, this.host) : null;
    let weight = 0,
      count = 0;
    rows: for (let i = 0; i < n; i++) {
      for (let j = 0; j < tests.length; j++) if (tests[j](i) === exclude[j]) continue rows;
      if (picked && !picked(i)) continue;
      const w = weights[i];
      mask[i] = 1;
      weight += w;
      count++;
      for (let v = 0; v < values.length; v++) meanSums[v] += w * values[v][i];
    }
    return { mask, weight, count, meanSums, probability: this.total ? weight / this.total : 0 };
  }
  // ``rows``: the selected rows in ascending order (selectedRows), visited instead of testing the mask on every row.
  histogram(v, bins, mask = null, limits = this.domain(v), rows = null) {
    const [lo, hi] = limits,
      scale = bins / (hi - lo),
      out = new Float64Array(bins * 3),
      col = this.columns[v],
      groups = this.groups,
      weights = this.weights;
    if (rows)
      for (let k = 0; k < rows.length; k++) {
        const i = rows[k],
          b = Math.floor((col[i] - lo) * scale);
        if (b >= 0 && b < bins) out[b * 3 + groups[i]] += weights[i];
      }
    else
      for (let i = 0; i < this.n; i++) {
        if (mask && !mask[i]) continue;
        const b = Math.floor((col[i] - lo) * scale);
        if (b >= 0 && b < bins) out[b * 3 + groups[i]] += weights[i];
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
