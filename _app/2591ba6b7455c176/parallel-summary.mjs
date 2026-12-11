import {
  DISPLAY_DRAWS,
  HISTOGRAM_BINS,
  Posterior,
  paddedDomain,
  selectedRows,
  variables,
} from './posterior.mjs';
import { pairMoments, poolMoments } from './correlations.mjs';
// A float32 coordinate has a finite ordered set of values. Each CDF question is answered
// independently in every shard. The smallest value whose summed weight reaches p is the
// exact weighted order statistic, including ties. No quantile averaging or bin interpolation.
const f = new Float32Array(1),
  bits = new Uint32Array(f.buffer);
function key(x) {
  f[0] = x;
  return (bits[0] ^ (bits[0] >>> 31 ? 0xffffffff : 0x80000000)) >>> 0;
}
function value(k) {
  bits[0] = (k ^ (k >>> 31 ? 0x80000000 : 0xffffffff)) >>> 0;
  return f[0];
}

export function compactSelection(s, total) {
  return {
    weight: s.weight,
    meanSums: s.meanSums,
    count: s.count,
    probability: total ? s.weight / total : 0,
  };
}
function addHistograms(chunks) {
  const result = chunks[0];
  for (const h of chunks.slice(1))
    for (let v = 0; v < h.length; v++) for (let j = 0; j < h[v].length; j++) result[v][j] += h[v][j];
  return result;
}
export async function exactSummary(call, filters, brush, base = null) {
  const dims = variables.length;
  const levels = variables.map(() => (base ? [0.16, 0.5, 0.84] : [0.0025, 0.16, 0.5, 0.84, 0.9975]));
  const local = await call('select', { filters, brush, levels });
  const s = { weight: 0, meanSums: variables.map(() => 0), count: 0 };
  for (const shard of local) {
    s.weight += shard.weight;
    s.count += shard.count;
    s.meanSums.forEach((_, v) => (s.meanSums[v] += shard.meanSums[v]));
  }
  const q = levels.map((list) => list.map(() => NaN));
  const queries = [],
    active = local.filter((l) => l.weight > 0);
  if (active.length === 1) {
    active[0].estimates.forEach((row, v) => (q[v] = row));
  } else if (active.length) {
    // The pooled quantile lies between the smallest and largest local quantiles.
    // Evaluate all workers' proposed cuts together, then merge only nearby real draws.
    const cuts = levels.map((_, v) =>
      Float32Array.from([...new Set(active.flatMap((l) => l.estimates[v]))].sort((a, b) => a - b)),
    );
    const weights = await call('cdf', { pivots: cuts });
    const windows = [];
    levels.forEach((ls, v) => {
      const totals = Float64Array.from(cuts[v], (_, j) => weights.reduce((sum, w) => sum + w[v][j], 0));
      ls.forEach((p, i) => {
        const target = p * s.weight;
        let j = 0;
        while (j + 1 < totals.length && totals[j] < target) j++;
        if (j === 0) {
          q[v][i] = cuts[v][0];
          return;
        }
        windows.push({ v, i, target, below: totals[j - 1], lo: cuts[v][j - 1], hi: cuts[v][j] });
      });
    });
    if (windows.length) {
      const near = await call('candidates', { windows });
      windows.forEach((w, j) => {
        if (near.some((l) => l[j] === null)) {
          queries.push({ ...w, lo: key(w.lo) + 1, hi: key(w.hi) });
          return;
        }
        const points = [];
        for (const lane of near) {
          const a = lane[j];
          for (let k = 0; k < a.length; k += 2) points.push([a[k], a[k + 1]]);
        }
        points.sort((a, b) => a[0] - b[0]);
        let sum = w.below,
          result = w.hi;
        for (const [x, weight] of points) {
          sum += weight;
          if (sum >= w.target) {
            result = x;
            break;
          }
        }
        q[w.v][w.i] = result;
      });
    }
  }
  while (queries.some((t) => t.lo < t.hi)) {
    const sets = Array.from({ length: dims }, () => new Set());
    for (const t of queries) {
      if (t.lo === t.hi) continue;
      const n = t.hi - t.lo + 1,
        bins = Math.min(n, 64);
      t.cuts = [];
      for (let j = 1; j < bins; j++) {
        const k = t.lo + Math.floor((n * j) / bins) - 1;
        t.cuts.push(k);
        sets[t.v].add(k);
      }
    }
    const keys = sets.map((set) => Array.from(set).sort((a, b) => a - b));
    const pivots = keys.map((ks) => Float32Array.from(ks, value));
    const parts = await call('cdf', { pivots });
    const sums = keys.map(
      (ks, v) => new Map(ks.map((k, i) => [k, parts.reduce((n, p) => n + p[v][i], 0)])),
    );
    for (const t of queries) {
      if (t.lo === t.hi) continue;
      for (const cut of t.cuts) {
        if (sums[t.v].get(cut) >= t.target) {
          t.hi = cut;
          break;
        }
        t.lo = cut + 1;
      }
    }
  }
  for (const t of queries) q[t.v][t.i] = value(t.lo);
  const limits = base?.limits ?? q.map((r, v) => (s.count ? paddedDomain(v, r[0], r.at(-1)) : [0, 1]));
  const hist = addHistograms(await call('histograms', { limits }));
  return {
    ...compactSelection(s, base?.weight ?? s.weight),
    moments: poolMoments(local.map((shard) => shard.moments)),
    limits,
    hist,
    quantiles: q.map((r) => (base ? r : r.slice(1, 4))),
  };
}

// Match the serial systematic display sample even when workers finish out of order.
export async function pooledCloud(lanes, metadata, check, drawIds = null) {
  const blocks = metadata
    .flatMap(({ segments }, lane) => segments.map((s) => ({ ...s, lane })))
    .sort((a, b) => a.first - b.first);
  const total = blocks.reduce((n, b) => n + b.weight, 0),
    size = total > 0 ? DISPLAY_DRAWS : 0,
    step = total / size;
  const pieces = lanes.map(() => []);
  let k = 0,
    below = 0;
  for (const block of blocks) {
    const start = k;
    const end = below + block.weight;
    while (k < size && (k + 0.5) * step <= end) k++;
    if (k > start) pieces[block.lane].push({ first: block.first, start, count: k - start, below });
    below = end;
  }
  const fragments = await Promise.all(
    lanes.map((lane, i) => lane('cloud', { pieces: pieces[i], step, includeIds: !!drawIds })),
  );
  check();
  const cloud = new Float32Array(size * 8);
  for (const part of fragments.flat()) {
    cloud.set(part.raw, part.start * 8);
    if (drawIds) drawIds.set(part.ids, part.start);
  }
  return cloud;
}

export function indexedSummary(d, filters, brush, base = null) {
  return summarizeIndexed(d, d.selection(filters, brush), base);
}

// The summary of all draws of a small run costs more than drawing them, and most of it is one quantity at a time: its
// sorted order, its percentiles and limits, its histogram. ``columnSummary`` is that part for one quantity;
// ``sharedSummary`` gives one quantity to each open worker and computes the correlation moments meanwhile. The same
// functions on the same numbers: the result, and the sorted orders left in ``d``, are those of ``indexedSummary``.
const BASE_LEVELS = [0.0025, 0.16, 0.5, 0.84, 0.9975];
export const SHARED_ROWS = 8192; // below, the messages cost more than the sorting
export function columnSummary({ v, column, weights, groups, total }) {
  const d = Object.assign(Object.create(Posterior.prototype), {
    n: column.length,
    weights,
    groups,
    total,
    columns: [],
    order: [],
  });
  d.columns[v] = column;
  const q = d.quantiles(v, BASE_LEVELS, null, total),
    limits = paddedDomain(v, q[0], q.at(-1));
  return {
    order: d.order[v],
    quantiles: q.slice(1, 4),
    limits,
    hist: d.histogram(v, HISTOGRAM_BINS, null, limits),
  };
}
// ``shift``: several posteriors summarized at once (the planets of a system) start at different workers.
export async function sharedSummary(d, lanes, shift = 0) {
  if (lanes.length < 2 || d.n < SHARED_ROWS || !d.total) return indexedSummary(d, [], null);
  const { weights, groups, total } = d;
  const parts = variables.map((_, v) =>
    lanes[(shift + v) % lanes.length]('column', { v, column: d.columns[v], weights, groups, total }),
  );
  const moments = pairMoments(d.columns, weights),
    columns = await Promise.all(parts);
  columns.forEach((part, v) => (d.order[v] = part.order));
  d.limits = columns.map((part) => part.limits);
  return {
    ...compactSelection(d.selection([], null), total),
    moments,
    limits: d.limits,
    quantiles: columns.map((part) => part.quantiles),
    hist: columns.map((part) => part.hist),
  };
}

// ``shown`` (a selection inside known limits only): the percentiles and the correlation moments are left out
// unless it asks for them. A brush that moves needs the histograms at every frame, the rest only when a plot
// displays it; the summary is then marked ``partial`` and is completed when the brush rests.
export function summarizeIndexed(d, s, base, shown = null) {
  const limits = base?.limits ?? [],
    quantiles = [],
    partial = !!(base && shown && !(shown.quantiles && shown.moments)),
    rows = selectedRows(s);
  for (let v = 0; v < variables.length; v++) {
    const levels = base ? [0.16, 0.5, 0.84] : [0.0025, 0.16, 0.5, 0.84, 0.9975];
    if (partial && !shown.quantiles) {
      quantiles.push(levels.map(() => NaN));
      continue;
    }
    const q = d.quantiles(v, levels, s.mask, s.weight);
    quantiles.push(base ? q : q.slice(1, 4));
    if (!base) limits.push(d.n ? paddedDomain(v, q[0], q.at(-1)) : [0, 1]);
  }
  d.limits = limits;
  return {
    ...compactSelection(s, d.total),
    moments: partial && !shown.moments ? null : pairMoments(d.columns, d.weights, s.mask, rows),
    limits,
    quantiles,
    hist: limits.map((_, v) => d.histogram(v, HISTOGRAM_BINS, s.mask, limits[v], rows)),
    ...(partial ? { partial } : null),
  };
}
