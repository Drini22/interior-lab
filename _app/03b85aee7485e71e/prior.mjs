import { STRIDE } from './engine.mjs';
import { HISTOGRAM_BINS, plotCoordinate } from './posterior.mjs';
import { planetKey } from './system-posterior.mjs';

const seed = 0x41315f7072696f72n;
const emptyBins = (limits) => limits.map(() => new Float64Array(HISTOGRAM_BINS));

function addBin(bins, [lo, hi], value, weight) {
  const bin = Math.floor((value - lo) * (bins.length / (hi - lo)));
  if (bin >= 0 && bin < bins.length) bins[bin] += weight;
}

// Integrate each companion's physically admissible A1 draws at the same star.
// Every candidate contributes to its marginal, with the other planets' support
// at that star included. The transit-depth likelihood is omitted for all members.
export async function priorHistograms(engine, planets, limits, check, stars = 4096, draws = 32) {
  const members = Object.fromEntries(planets.map((p) => [p.key, emptyBins(limits[p.key])]));
  const bins = Object.values(members).flat();
  const bodies = planets.map((p) => ({ ...p, stream: planetKey(p.key) }));
  let maximum = -Infinity,
    total = 0,
    supported = 0;
  for (let first = 0; first < stars; first += 128) {
    check(first, stars);
    const count = Math.min(128, stars - first);
    const stellar = engine.hosts(bodies[0].obs, first, count, seed);
    const logWeight = new Float64Array(count);
    const runs = bodies.map(({ obs, key, stream }) => {
      const { rows, ids } = engine.priorSample(obs, first, stellar, draws, stream, seed);
      const sums = new Float64Array(count);
      for (let i = 0; i < ids.length; i++) sums[Math.floor(ids[i] / draws) - first] += rows[i * STRIDE];
      for (let h = 0; h < count; h++) logWeight[h] += Math.log(sums[h] / draws);
      return { key, rows, sums, ids };
    });
    const next = Math.max(maximum, ...logWeight);
    if (next !== -Infinity) {
      if (next > maximum) {
        const scale = Math.exp(maximum - next);
        for (const row of bins) for (let k = 0; k < row.length; k++) row[k] *= scale;
        total *= scale;
        maximum = next;
      }
      const weights = logWeight.map((v) => Math.exp(v - maximum));
      for (let h = 0; h < count; h++) {
        if (!weights[h]) continue;
        total += weights[h];
        supported++;
      }
      for (const { key, rows, sums, ids } of runs) {
        const hist = members[key],
          axes = limits[key];
        for (let i = 0; i < ids.length; i++) {
          const h = Math.floor(ids[i] / draws) - first;
          if (!weights[h]) continue;
          const offset = i * STRIDE,
            w = weights[h] * (rows[offset] / sums[h]);
          for (let j = 0; j < hist.length; j++)
            addBin(hist[j], axes[j], plotCoordinate(j, rows[offset + j + 1]), w);
        }
      }
    }
    if (first + count < stars) await new Promise((resolve) => setTimeout(resolve, 0));
  }
  if (total) for (const row of bins) for (let k = 0; k < row.length; k++) row[k] /= total;
  return { members, supported };
}
