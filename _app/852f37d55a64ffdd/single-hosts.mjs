import { SINGLE_DRAWS } from './engine.mjs';
import { summarizeHost, hostFields } from './system-posterior.mjs';

export const hostForDraw = (id) => Math.floor(id / SINGLE_DRAWS);
export const hostForRows = (columns, ids) => (axis, row) => columns[axis][hostForDraw(ids[row])];

// Shards only need the stellar coordinates on a host brush. Generate the pages
// covering their own retained stars, in the same units as the displayed catalogue.
export function shardHostForRows(engine, obs, stars, solarInJupiter, ids) {
  const pages = new Map();
  return (axis, row) => {
    const star = hostForDraw(ids[row]),
      first = star - (star % 256);
    let page = pages.get(first);
    if (!page) {
      page = engine.hosts(obs, first, Math.min(256, stars - first));
      for (let i = 0; i < page.length; i += 6) page[i] /= solarInJupiter;
      pages.set(first, page);
    }
    return page[6 * (star - first) + axis];
  };
}

// Native IDs retain their generating star even after importance thinning. A
// sampler block owns whole stars, and its retained rows are in native ID order.
export function hostWeightBlock(ids, weights, mask = null, offset = 0, count = ids.length - offset) {
  const first = count ? hostForDraw(ids[offset]) : 0;
  const totals = new Float64Array(count ? hostForDraw(ids[offset + count - 1]) - first + 1 : 0);
  for (let i = offset; i < offset + count; i++) {
    if (!mask || mask[i]) totals[hostForDraw(ids[i]) - first] += weights[i];
  }
  return { first, totals };
}
export function joinHostWeights(stars, parts) {
  const result = new Float64Array(stars);
  for (const { first, totals } of parts) result.set(totals, first);
  return result;
}
// ``rows``: the rows of the mask in ascending order, visited instead of testing the mask on every row.
export function retainedHostWeights(stars, ids, weights, mask, rows = null) {
  if (!rows) return joinHostWeights(stars, [hostWeightBlock(ids, weights, mask)]);
  const result = new Float64Array(stars);
  for (let k = 0; k < rows.length; k++) result[hostForDraw(ids[rows[k]])] += weights[rows[k]];
  return result;
}
// The host stars depend on the stellar measurements alone (the first 24 values): the runs that follow a knob of the
// planet draw the same stars again and again. The last few tables of an engine are kept; the sorted orders are handed
// out as copies, because the sampler gives them away with its answer.
const KEPT = 6,
  catalogues = new WeakMap();
export function hostCatalogue(engine, obs, stars, solarInJupiter, weights) {
  const kept = catalogues.get(engine) ?? catalogues.set(engine, []).get(engine);
  let entry = kept.find(
    (e) => e.stars === stars && e.unit === solarInJupiter && e.stellar.every((v, i) => v === obs[i]),
  );
  if (!entry) {
    const raw = engine.hosts(obs, 0, stars);
    const columns = hostFields.map((_, j) => {
      const column = new Float64Array(stars),
        unit = j === 0 ? solarInJupiter : 1;
      for (let i = 0; i < stars; i++) column[i] = raw[i * 6 + j] / unit;
      return column;
    });
    const order = columns.map((col) => Uint32Array.from(col, (_, i) => i).sort((a, b) => col[a] - col[b]));
    entry = { stars, unit: solarInJupiter, stellar: Array.from({ length: 24 }, (_, i) => obs[i]), columns, order };
    kept.unshift(entry);
    kept.length = Math.min(kept.length, KEPT);
  }
  return { columns: entry.columns, order: entry.order.map((o) => o.slice()), weights };
}
export function singleSystemSummary(catalogue, key, planet, weights, base, moments = true) {
  let total = 0;
  for (let i = 0; i < weights.length; i++) total += weights[i];
  return {
    members: { [key]: planet },
    ...summarizeHost(catalogue.columns, catalogue.order, weights, total, base, moments),
  };
}
