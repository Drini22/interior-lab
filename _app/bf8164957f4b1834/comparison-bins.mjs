import { HISTOGRAM_BINS, HOST } from './posterior.mjs';
import { hostWeightBlock } from './single-hosts.mjs';
import { tuplesPerStar } from './system-posterior.mjs';

export function plotLimits(summary) {
  return {
    [HOST]: summary.host.map((h) => h.limits),
    ...Object.fromEntries(Object.entries(summary.members).map(([key, member]) => [key, member.limits])),
  };
}

export function commonLimits(current, original) {
  return Object.fromEntries(
    Object.entries(current).map(([key, axes]) => [
      key,
      axes.map(([lo, hi], i) => [Math.min(lo, original[key][i][0]), Math.max(hi, original[key][i][1])]),
    ]),
  );
}

function planetBins(data, limits, mask) {
  return limits.map((range, axis) => data.histogram(axis, HISTOGRAM_BINS, mask, range));
}

function hostBins(columns, weights, limits) {
  return columns.map((col, axis) => {
    const [lo, hi] = limits[axis],
      scale = HISTOGRAM_BINS / (hi - lo);
    const bins = new Float64Array(HISTOGRAM_BINS);
    for (let i = 0; i < col.length; i++) {
      const bin = Math.floor((col[i] - lo) * scale);
      if (bin >= 0 && bin < bins.length) bins[bin] += weights[i];
    }
    return bins;
  });
}

// A comparison has its own mask and bin edges. Brushing a chart or querying a
// different budget can run concurrently with a shard's normal summary.
export function singleBinPart(data, ids, { member, limits, view }) {
  const { weight, mask } = data.selection(view.filters, view.brush);
  return {
    weight,
    hist: planetBins(data, limits[member], mask),
    hosts: hostWeightBlock(ids, data.weights, mask),
  };
}

export function pooledBins(parts, columns, { member, limits }) {
  const hist = parts[0].hist;
  const weights = new Float64Array(columns[0].length);
  let weight = 0;
  for (const part of parts) {
    weight += part.weight;
    const { first, totals } = part.hosts;
    for (let i = 0; i < totals.length; i++) weights[first + i] += totals[i];
    if (part.hist !== hist)
      hist.forEach((bins, axis) => part.hist[axis].forEach((v, i) => (bins[i] += v)));
  }
  return { weight, hist: { [member]: hist, [HOST]: hostBins(columns, weights, limits[HOST]) } };
}

export function systemBins(system, { limits, view }) {
  const first = system.data[system.members[0].key];
  const { mask, weight } = first.selection(view.filters, view.brush);
  let hosts = system.stellarWeight;
  if (mask) {
    hosts = new Float64Array(hosts.length);
    for (let i = 0; i < mask.length; i++)
      if (mask[i]) hosts[Math.floor(i / tuplesPerStar)] += system.weight[i];
  }
  const hist = { [HOST]: hostBins(system.host, hosts, limits[HOST]) };
  for (const { key } of system.members) hist[key] = planetBins(system.data[key], limits[key], mask);
  return { weight, hist };
}
