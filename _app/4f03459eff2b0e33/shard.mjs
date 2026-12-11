// Retained draws stay with the worker that sampled their stars. A sparse prefix of sorted
// weights makes an exact CDF lookup cheap without storing a double per draw and quantity.
import { HISTOGRAM_BINS, Posterior, orderedIndices, sumWeightSquares } from './posterior.mjs';
import { columnSummary } from './parallel-summary.mjs';
import { pairMoments } from './correlations.mjs';
import { drawSystemBlock } from './system-posterior.mjs';
import { singleBinPart } from './comparison-bins.mjs';
import { hostWeightBlock, shardHostForRows } from './single-hosts.mjs';
import { profileMeasures, replayProfilePieces } from './profile-draws.mjs';
const STRIDE = 8,
  PREFIX_ROWS = 32;

export class Shard {
  constructor(engine) {
    this.engine = engine;
  }
  release() {
    this.systemMembers = null;
    this.blocks = [];
    this.prefix = [];
    this.data = this.raw = this.selection = this.segments = null;
    this.drawIds = this.profileRanges = this.profileSelection = null;
  }
  // Work shared between the open workers that belongs to no run of this one: a range of the stars of a planet's scout,
  // and the sorting, percentiles and histogram of one quantity of a small run.
  scout({ obs, first, stars }) {
    return this.engine.scout(obs, first, stars);
  }
  column(part) {
    return columnSummary(part);
  }
  comparisonBins(query) {
    return singleBinPart(this.data, this.drawIds, query);
  }
  beginSystem({ members }) {
    this.release();
    this.systemMembers = members;
  }
  systemBlock({ first, stars }) {
    return drawSystemBlock(this.engine, this.systemMembers, first, stars);
  }
  begin({ obs, proposal, head, headIds, solarInJupiter, lenient = false }) {
    this.release();
    this.obs = obs;
    this.solarInJupiter = solarInJupiter;
    this.engine.install(obs, proposal);
    // Rows drawn by the graphics card are replayed although the engine may find one just outside a bound.
    this.engine.lenient(lenient);
    this.blocks = head ? [{ first: 0, rows: head, ids: headIds }] : [];
  }
  // Rows drawn elsewhere (the graphics card) for ranges of stars: kept as if this worker had drawn them.
  adopt({ blocks }) {
    this.blocks.push(...blocks);
    return blocks.length;
  }
  // The first stars of a run, drawn by the sampler itself while this worker was already drawing the next ones.
  adoptFirst({ block }) {
    this.blocks.unshift(block);
  }
  sample({ first, end, adaptive }) {
    const reports = [];
    while (first < end) {
      // Preserve each stopping checkpoint of the serial adaptive sampler.
      const next = adaptive ? Math.min(end, 128 + (Math.floor((first - 128) / 384) + 1) * 384) : end;
      const { rows, stats, ids } = this.engine.sample(first, next - first);
      this.blocks.push({ first, rows, ids });
      reports.push({ first, end: next, stats, count: rows.length / 8 });
      first = next;
    }
    return reports;
  }
  takeBlocks({ stars }) {
    const blocks = this.blocks.filter((b) => b.first < stars);
    this.blocks = [];
    return blocks;
  }
  seal({ stars }) {
    const blocks = this.takeBlocks({ stars });
    const length = blocks.reduce((n, b) => n + b.rows.length, 0);
    this.raw = blocks.length === 1 ? blocks[0].rows : new Float32Array(length);
    let at = 0;
    this.segments = new Map();
    const hasDrawIds = blocks.every((b) => b.ids && b.ids.length === b.rows.length / STRIDE);
    this.drawIds = hasDrawIds
      ? blocks.length === 1
        ? blocks[0].ids
        : new Uint32Array(length / STRIDE)
      : null;
    this.profileRanges = new Map();
    const segments = blocks.map(({ first, rows, ids }) => {
      if (blocks.length !== 1) this.raw.set(rows, at);
      this.segments.set(first, at / STRIDE);
      if (this.drawIds && blocks.length !== 1) this.drawIds.set(ids, at / STRIDE);
      let weight = 0;
      for (let i = 0; i < rows.length; i += STRIDE) weight += rows[i];
      this.profileRanges.set(first, { first, offset: at / STRIDE, count: rows.length / STRIDE, weight });
      at += rows.length;
      return { first, count: rows.length / STRIDE, weight };
    });
    this.blocks = [];
    this.data = new Posterior(this.raw, 0);
    if (this.solarInJupiter && this.drawIds)
      this.data.host = shardHostForRows(this.engine, this.obs, stars, this.solarInJupiter, this.drawIds);
    return { segments, weightSquares: sumWeightSquares(this.data.weights) };
  }
  profileMass({ filters, brush, key }) {
    const ranges = Array.from(this.profileRanges.values());
    if (!key) return ranges;
    // The filtered mass and mask are reusable across all refinement passes.
    if (this.profileSelection?.key !== key) {
      this.profileSelection = { key, ...profileMeasures(this.data, ranges, filters, brush) };
    }
    return this.profileSelection.segments;
  }
  hostWeights() {
    return Array.from(this.profileRanges.values(), ({ offset, count }) =>
      hostWeightBlock(this.drawIds, this.data.weights, this.selection.mask, offset, count),
    );
  }
  profileRows({ pieces, step, exact, grid, key, filters, brush }) {
    // If another queued brush superseded the mask, re-evaluate this request's own shape.
    let mask = null;
    if (key) {
      this.profileMass({ filters, brush, key });
      mask = this.profileSelection.mask;
    }
    return replayProfilePieces(this.data, this.drawIds, this.profileRanges, mask, this.engine, {
      pieces,
      step,
      exact,
      grid,
    });
  }
  select({ filters, brush, levels }) {
    const d = this.data,
      s = d.selection(filters, brush);
    this.selection = s;
    // Build only the dimensions needed for this query. The same sorted indices serve all brushes.
    this.prefix = [];
    const estimates = [];
    for (let v = 0; v < levels.length; v++) {
      const col = d.columns[v];
      const order = (d.order[v] ??= orderedIndices(col));
      const prefix = new Float64Array(Math.ceil(order.length / PREFIX_ROWS) + 1);
      let sum = 0;
      for (let j = 0; j < order.length; j++) {
        if (j % PREFIX_ROWS === 0) prefix[j / PREFIX_ROWS] = sum;
        const i = order[j];
        if (!s.mask || s.mask[i]) sum += d.weights[i];
      }
      prefix[prefix.length - 1] = sum;
      this.prefix.push(prefix);
      estimates.push(
        levels[v].map((p) => {
          if (!s.weight) return NaN;
          const target = p * s.weight;
          let lo = 0,
            hi = prefix.length - 1;
          while (lo + 1 < hi) {
            const mid = (lo + hi) >>> 1;
            if (prefix[mid] < target) lo = mid;
            else hi = mid;
          }
          let sum = prefix[lo];
          for (let j = lo * PREFIX_ROWS; j < order.length; j++) {
            const i = order[j];
            if (!s.mask || s.mask[i]) sum += d.weights[i];
            if (sum >= target) return col[i];
          }
          return col[order.at(-1)];
        }),
      );
    }
    return {
      weight: s.weight,
      count: s.count,
      meanSums: s.meanSums,
      moments: pairMoments(d.columns, d.weights, s.mask),
      estimates,
    };
  }
  cdf({ pivots }) {
    const d = this.data,
      s = this.selection;
    return pivots.map((cuts, v) => {
      const col = d.columns[v],
        order = d.order[v],
        prefix = this.prefix[v];
      let left = 0;
      return Float64Array.from(cuts, (x) => {
        let right = d.n;
        while (left < right) {
          const mid = (left + right) >>> 1;
          if (col[order[mid]] <= x) left = mid + 1;
          else right = mid;
        }
        if (left === d.n) return s.weight;
        const block = Math.floor(left / PREFIX_ROWS);
        let weight = prefix[block];
        for (let j = block * PREFIX_ROWS; j < left; j++) {
          const i = order[j];
          if (!s.mask || s.mask[i]) weight += d.weights[i];
        }
        return weight;
      });
    });
  }
  candidates({ windows }) {
    // Return just the interior of the global quantile brackets. Repeated upper-end
    // values need no transfer. Oversized brackets use the bounded CDF search instead.
    const d = this.data,
      mask = this.selection.mask;
    return windows.map(({ v, lo, hi }) => {
      const col = d.columns[v],
        order = d.order[v];
      let a = 0,
        b = d.n;
      while (a < b) {
        const mid = (a + b) >>> 1;
        if (col[order[mid]] <= lo) a = mid + 1;
        else b = mid;
      }
      const result = [];
      for (let j = a; j < d.n && col[order[j]] < hi; j++) {
        const i = order[j];
        if (mask && !mask[i]) continue;
        if (result.length === 256) return null;
        result.push(col[i], d.weights[i]);
      }
      return Float32Array.from(result);
    });
  }
  histograms({ limits }) {
    this.data.limits = limits;
    return limits.map((_, v) => this.data.histogram(v, HISTOGRAM_BINS, this.selection.mask));
  }
  cloud({ pieces, step, includeIds = false }) {
    const out = [];
    for (const { first, start, count, below } of pieces) {
      let row = this.segments.get(first),
        sum = below + this.data.weights[row];
      const raw = new Float32Array(count * STRIDE);
      const ids = includeIds ? new Uint32Array(count) : null;
      for (let k = 0; k < count; k++) {
        const target = (start + k + 0.5) * step;
        while (sum < target && row + 1 < this.data.n) sum += this.data.weights[++row];
        raw.set(this.raw.subarray(row * STRIDE, (row + 1) * STRIDE), k * STRIDE);
        raw[k * STRIDE] = 1;
        if (ids) ids[k] = this.drawIds[row];
      }
      out.push({ start, raw, ids });
    }
    // Inspection uses the same original display coordinates; the full column data remains for queries.
    this.raw = null;
    return out;
  }
}
