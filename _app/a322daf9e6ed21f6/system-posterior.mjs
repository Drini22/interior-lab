// Importance sampling for an entire system, conditional on one shared physical host per star index.
import { SEED } from './engine.mjs';
import { DISPLAY_DRAWS, HISTOGRAM_BINS, Posterior, orderedDoubles } from './posterior.mjs';
import { pairMoments } from './correlations.mjs';
import { sharedSummary, summarizeIndexed } from './parallel-summary.mjs';
import { sampleSelectedProfiles } from './profile-draws.mjs';

export const systemBudgets = { explore: 8192, refine: 24576, atlas: 52710 };
export const systemProposals = 128,
  tuplesPerStar = 4;
export const hostFields = [
  ['Mass', 'M☉'],
  ['Radius', 'R☉'],
  ['Temperature', 'K'],
  ['Si/Fe', ''],
  ['Mg/Fe', ''],
  ['Age', 'Gyr'],
];
const bits = (x) => BigInt.asUintN(64, x);
function mix(x) {
  x = bits((x ^ (x >> 30n)) * 0xbf58476d1ce4e5b9n);
  x = bits((x ^ (x >> 27n)) * 0x94d049bb133111ebn);
  return x ^ (x >> 31n);
}
export function planetKey(name) {
  let key = 0xcbf29ce484222325n;
  for (const ch of new TextEncoder().encode(name)) key = bits((key ^ BigInt(ch)) * 0x100000001b3n);
  return key;
}
function conditionalUniform(key, star, slot, seed) {
  const id = BigInt(star) * BigInt(tuplesPerStar) + BigInt(slot);
  return (
    (Number(mix(bits(seed ^ mix(key) ^ 0xc4e1106b7549b931n ^ (id * 0x9e3779b97f4a7c15n))) >> 12n) +
      0.5) /
    2 ** 52
  );
}
// The planets of a system in the order of their keys, once their measurements are known to belong together.
export function orderedMembers(members) {
  if (!members.length || new Set(members.map((p) => planetKey(p.key))).size !== members.length)
    throw Error('Expected distinct planet identifiers.');
  const first = members[0].obs;
  for (const p of members)
    if (p.obs.length !== 30 || !p.obs.subarray(0, 24).every((v, i) => v === first[i]))
      throw Error('All planets must use the same stellar measurements.');
  return [...members].sort((a, b) => (a.key < b.key ? -1 : 1));
}
// ``proposals``: the proposal of each planet of ``orderedMembers``, when it was fitted elsewhere (the scouts shared by
// the sampling workers); otherwise the engine fits each one here.
export function prepareSystem(engine, members, proposals = null) {
  return orderedMembers(members).map((p, i) => {
    if (!proposals) engine.calibrate(p.obs);
    return { ...p, stream: planetKey(p.key), proposal: proposals ? proposals[i] : engine.proposal() };
  });
}

// The sampler returns every positive pre-retention likelihood/proposal weight. Invalid
// draws contribute zero; the evidence denominator is the number originally proposed.
export function drawSystemBlock(engine, members, first, stars, draws = systemProposals, seed = SEED) {
  const hosts = engine.hosts(members[0].obs, first, stars, seed);
  const logWeights = new Float64Array(stars),
    planets = {};
  for (const p of members) {
    engine.install(p.obs, p.proposal);
    const run = engine.systemSample(first, hosts, draws, p.stream, seed);
    const ids = new Uint32Array(stars * tuplesPerStar),
      values = new Float32Array(ids.length * 7);
    let end = 0;
    for (let i = 0; i < stars; i++) {
      const star = first + i,
        begin = end;
      let sum = 0;
      while (end < run.ids.length && run.ids[end] < (star + 1) * draws) {
        sum += run.rows[8 * end];
        end++;
      }
      if (!sum) {
        logWeights[i] = -Infinity;
        continue;
      }
      logWeights[i] += Math.log(sum / draws);
      // Each slot independently samples one interior for this planet conditional
      // on this star. Companion streams never share a conditional quantile.
      for (let k = 0; k < tuplesPerStar; k++) {
        const target = conditionalUniform(p.stream, star, k, seed) * sum;
        let j = begin,
          w = run.rows[8 * j];
        while (j + 1 < end && w < target) w += run.rows[8 * ++j];
        const row = i * tuplesPerStar + k;
        ids[row] = run.ids[j];
        values.set(run.rows.subarray(8 * j + 1, 8 * j + 8), row * 7);
      }
    }
    planets[p.key] = { ids, values };
  }
  return { first, stars, hosts, logWeights, planets };
}

export function hostDistribution(values, order, weights, total, limits) {
  const levels = limits ? [0.16, 0.5, 0.84] : [0.0025, 0.16, 0.5, 0.84, 0.9975],
    q = [];
  let sum = 0;
  if (total > 0)
    for (const i of order) {
      if (!weights[i]) continue;
      sum += weights[i];
      while (q.length < levels.length && sum >= total * levels[q.length]) q.push(values[i]);
      if (q.length === levels.length) break;
    }
  if (!limits) {
    const lo = q[0] ?? 0,
      hi = q[4] ?? 1,
      pad = Math.max((hi - lo) * 0.04, Math.abs(lo) * 0.0002, 1e-6);
    limits = [Math.max(0, lo - pad), hi + pad];
    q.splice(4, 1);
    q.splice(0, 1);
  }
  const hist = new Float64Array(HISTOGRAM_BINS),
    scale = hist.length / (limits[1] - limits[0]);
  let meanSum = 0;
  for (let i = 0; i < values.length; i++) {
    meanSum += values[i] * weights[i];
    const bin = Math.floor((values[i] - limits[0]) * scale);
    if (bin >= 0 && bin < hist.length) hist[bin] += weights[i];
  }
  return { limits, hist, quantiles: q, weight: total, mean: total ? meanSum / total : NaN };
}

// ``moments``: false leaves the correlation moments out (a brush that moves while no plot displays them).
export function summarizeHost(columns, order, weights, total, base, moments = true) {
  let hosts = 0;
  for (let i = 0; i < weights.length; i++) if (weights[i] > 0) hosts++;
  return {
    host: columns.map((col, j) => hostDistribution(col, order[j], weights, total, base?.host[j].limits)),
    hosts,
    hostMoments: moments ? pairMoments(columns, weights) : null,
  };
}

export class SystemEnsemble {
  // ``summarized`` false leaves the summary of all draws (``base``) to the caller: see ``shared``.
  constructor(blocks, members, solarInJupiter, draws = systemProposals, seed = SEED, summarized = true) {
    this.members = members;
    this.draws = draws;
    this.seed = seed;
    blocks.sort((a, b) => a.first - b.first);
    this.stars = blocks.reduce((n, b) => n + b.stars, 0);
    let maxLog = -Infinity,
      supported = 0,
      next = 0;
    for (const block of blocks) {
      if (block.first !== next) throw Error('System star ranges are incomplete.');
      next += block.stars;
      for (const log of block.logWeights) if (Number.isFinite(log)) maxLog = Math.max(maxLog, log);
    }
    for (const block of blocks)
      for (const log of block.logWeights) if (Math.exp(log - maxLog) / tuplesPerStar > 0) supported++;
    this.supported = supported;
    this.offsets = new Int32Array(this.stars).fill(-1);
    const n = supported * tuplesPerStar;
    this.ids = new Uint32Array(n);
    this.weight = new Float64Array(n);
    this.host = hostFields.map(() => new Float64Array(supported));
    this.stellarWeight = new Float64Array(supported);
    this.drawIds = {};
    this.data = {};
    this.clouds = {};
    const raw = {};
    for (const { key } of members) {
      raw[key] = new Float32Array(n * 8);
      this.drawIds[key] = new Uint32Array(n);
    }
    let h = 0,
      total = 0,
      squares = 0;
    for (const block of blocks) {
      // The arrays of each planet looked up once per block, and its seven coordinates copied one by one: a view made
      // for every row of every planet was a third of the time of the whole summary.
      const planets = members.map(({ key }) => ({
        ids: this.drawIds[key],
        rows: raw[key],
        from: block.planets[key].ids,
        values: block.planets[key].values,
      }));
      for (let i = 0; i < block.stars; i++) {
        if (!Number.isFinite(block.logWeights[i])) continue;
        const star = block.first + i,
          w = Math.exp(block.logWeights[i] - maxLog);
        if (!w || !(w / tuplesPerStar)) continue;
        this.offsets[star] = h;
        this.stellarWeight[h] = w;
        total += w;
        squares += w * w;
        for (let j = 0; j < this.host.length; j++)
          this.host[j][h] = block.hosts[6 * i + j] / (j === 0 ? solarInJupiter : 1);
        for (let k = 0; k < tuplesPerStar; k++) {
          const source = i * tuplesPerStar + k,
            row = h * tuplesPerStar + k;
          this.ids[row] = star * tuplesPerStar + k;
          this.weight[row] = w / tuplesPerStar;
          for (let m = 0; m < planets.length; m++) {
            const { ids, rows, from, values } = planets[m];
            ids[row] = from[source];
            for (let v = 0, to = row * 8 + 1, at = source * 7; v < 7; v++) rows[to + v] = values[at + v];
          }
        }
        h++;
      }
    }
    this.logEvidence = total ? maxLog + Math.log(total / this.stars) : -Infinity;
    this.stellarEss = squares ? (total * total) / squares : 0;
    this.hostOrders = this.host.map(orderedDoubles);
    const peers = {};
    for (const { key } of members) {
      this.data[key] = new Posterior(raw[key], 0, this.weight);
      peers[key] = this.data[key].columns;
    }
    const cloud = this.data[members[0].key].resample(DISPLAY_DRAWS);
    this.cloudIds = Uint32Array.from(cloud, (i) => this.ids[i]);
    this.cloudHost = this.host.map((col) =>
      Float64Array.from(cloud, (i) => col[Math.floor(i / tuplesPerStar)]),
    );
    for (const { key } of members) {
      this.data[key].peers = peers;
      this.data[key].host = (axis, row) => this.host[axis][Math.floor(row / tuplesPerStar)];
      const points = new Float32Array(cloud.length * 8);
      cloud.forEach((i, j) => {
        points.set(raw[key].subarray(8 * i, 8 * i + 8), 8 * j);
        points[8 * j] = 1;
      });
      this.clouds[key] = points;
    }
    if (summarized) this.base = this.summarize([], null);
  }
  // The ensemble with the summary of all its draws shared between the open sampling workers: each quantity of each
  // planet is sorted, measured and binned by one of them (``sharedSummary``), where the constructor does it all on its
  // own thread, which was most of a run on a graphics card. The same functions on the same numbers.
  static async shared(lanes, blocks, members, solarInJupiter, draws = systemProposals, seed = SEED) {
    const system = new SystemEnsemble(blocks, members, solarInJupiter, draws, seed, false),
      parts = await Promise.all(
        members.map(({ key }, m) => sharedSummary(system.data[key], lanes, m * system.data[key].columns.length)),
      );
    system.base = {
      members: Object.fromEntries(members.map(({ key }, m) => [key, parts[m]])),
      ...summarizeHost(
        system.host,
        system.hostOrders,
        system.stellarWeight,
        system.data[members[0].key].total,
        null,
      ),
    };
    return system;
  }
  index(id) {
    if (!Number.isSafeInteger(id) || id < 0 || id >= this.stars * tuplesPerStar)
      throw Error('Unknown system realization.');
    const h = this.offsets[Math.floor(id / tuplesPerStar)];
    if (h < 0) throw Error('Unsupported system realization.');
    return h * tuplesPerStar + (id % tuplesPerStar);
  }
  inspect(id) {
    const row = this.index(id),
      h = Math.floor(row / tuplesPerStar);
    return {
      systemId: id,
      hostId: Math.floor(id / tuplesPerStar),
      host: this.host.map((col) => col[h]),
      members: Object.fromEntries(
        this.members.map(({ key }) => [key, this.data[key].columns.map((col) => col[row])]),
      ),
    };
  }
  summarize(filters, brush) {
    const active = !!(filters.length || brush),
      members = {};
    const first = this.data[this.members[0].key],
      selection = first.selection(filters, brush);
    for (const { key } of this.members) {
      const d = this.data[key];
      const projected = d.projectSelection(selection, first);
      members[key] = summarizeIndexed(d, projected, active ? this.base.members[key] : null);
    }
    let starWeight = this.stellarWeight;
    if (active) {
      starWeight = new Float64Array(this.supported);
      for (let i = 0; i < this.ids.length; i++)
        if (selection.mask[i]) starWeight[Math.floor(i / tuplesPerStar)] += this.weight[i];
    }
    return {
      members,
      ...summarizeHost(
        this.host,
        this.hostOrders,
        starWeight,
        selection.weight,
        active ? this.base : null,
      ),
    };
  }
  summary(view) {
    if (!view?.brush && !view?.filters.length) return this.base;
    if (this.selected?.revision !== view.revision)
      this.selected = { revision: view.revision, value: this.summarize(view.filters, view.brush) };
    return this.selected.value;
  }
  replay(engine, key, ids) {
    const p = this.members.find((p) => p.key === key);
    if (!p) throw Error('Unknown system planet.');
    engine.install(p.obs, p.proposal);
    return engine.replay(
      Uint32Array.from(ids, (id) => this.drawIds[key][this.index(id)]),
      this.draws,
      this.seed,
      p.stream,
    );
  }
  profiles(engine, key, view, stage) {
    const d = this.data[key],
      selected = d.selection(view?.filters ?? [], view?.brush ?? null);
    const sample = sampleSelectedProfiles(
      d,
      this.ids,
      { replay: (ids) => this.replay(engine, key, ids) },
      selected,
      stage.budget,
      { previous: stage.previous, base: stage.base },
    );
    // Source coordinates for brush previews belong to the same system tuples.
    sample.peers = {};
    sample.host = sampledHosts(
      sample.ids,
      (axis, id) => this.host[axis][this.offsets[Math.floor(id / tuplesPerStar)]],
    );
    for (const { key: member } of this.members) {
      const cols = this.data[member].columns,
        coords = new Float32Array(7 * sample.ids.length);
      sample.ids.forEach((id, j) => {
        const i = this.index(id);
        for (let v = 0; v < 7; v++) coords[7 * j + v] = cols[v][i];
      });
      sample.peers[member] = coords;
    }
    return sample;
  }
}

export function sampledHosts(ids, value) {
  const host = new Float64Array(ids.length * hostFields.length);
  ids.forEach((id, i) => {
    for (let j = 0; j < hostFields.length; j++) host[hostFields.length * i + j] = value(j, id);
  });
  return host;
}
