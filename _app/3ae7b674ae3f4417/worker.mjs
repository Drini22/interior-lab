import { loadAsset, openEngine, SINGLE_DRAWS, singleBudgets } from './engine.mjs';
import {
  hostCatalogue,
  hostForRows,
  hostForDraw,
  retainedHostWeights,
  joinHostWeights,
} from './single-hosts.mjs';
import { DISPLAY_DRAWS, Posterior, effectiveSize, sumWeightSquares } from './posterior.mjs';
import {
  prepareSystem,
  SystemEnsemble,
  systemBudgets,
  systemProposals,
  tuplesPerStar,
  sampledHosts,
} from './system-posterior.mjs';
import { Shard } from './shard.mjs';
import { sampleProfileRows, sampleProfileShards } from './profile-draws.mjs';
import { indexedSummary, summarizeIndexed, exactSummary, pooledCloud } from './parallel-summary.mjs';
import { priorHistograms } from './prior.mjs';
import { pooledBins, systemBins } from './comparison-bins.mjs';

const assets = Promise.all([
  loadAsset('./data/model.json'),
  loadAsset('./data/weights.f32', true),
  loadAsset('./inference.wasm?prior=1', true),
]).then(async ([manifest, weights, bytes]) => ({
  manifest,
  weights: new Float32Array(weights),
  module: await WebAssembly.compile(bytes),
}));
const seedEngine = assets.then((a) => openEngine(a.manifest, a.weights, a.module));
const remotes = [];
let threadLimit = Math.min(16, Math.max(1, (navigator.hardwareConcurrency || 4) - 1));
let inline,
  previousLanes = [];
class LaneUnavailable extends Error {}
async function connect() {
  const url = new URL('./sampler-lane.mjs', import.meta.url);
  url.search = new URL(import.meta.url).search;
  const w = new Worker(url, { type: 'module' });
  const pending = new Map();
  let seq = 0,
    failed;
  const fail = (error) => {
    failed = error;
    for (const job of pending.values()) job.reject(error);
    pending.clear();
    w.terminate();
  };
  w.onmessage = ({ data }) => {
    const job = pending.get(data.seq);
    if (!job) return;
    pending.delete(data.seq);
    if (data.error) job.reject(Error(data.error));
    else job.resolve(data.value);
  };
  w.onerror = (e) => {
    e.preventDefault();
    fail(new LaneUnavailable(e.message || 'Sampling worker failed'));
  };
  w.onmessageerror = () => fail(new LaneUnavailable('Could not read the sampling worker response'));
  const call = (op, args) =>
    new Promise((resolve, reject) => {
      if (failed) {
        reject(failed);
        return;
      }
      const id = ++seq;
      pending.set(id, { resolve, reject });
      try {
        w.postMessage({ seq: id, op, args });
      } catch (error) {
        pending.delete(id);
        reject(error);
      }
    });
  call.close = () => fail(new LaneUnavailable('Sampling worker closed'));
  try {
    await call('init', await assets);
    return call;
  } catch (e) {
    fail(e);
    throw e;
  }
}
async function lanesFor(budget) {
  const count = Math.min(threadLimit, budget === 'explore' ? 8 : 16);
  if (count > 1) {
    while (remotes.length < count) remotes.push(connect());
    const settled = await Promise.allSettled(remotes.slice(0, count));
    const good = settled.filter((r) => r.status === 'fulfilled').map((r) => r.value);
    if (good.length === count) return good;
    // A browser may deny nested workers or allow fewer workers than advertised.
    remotes.splice(0, remotes.length, ...good.map((fn) => Promise.resolve(fn)));
    threadLimit = Math.max(good.length, 1);
    if (good.length) return good;
  }
  if (remotes.length) return [await remotes[0]];
  if (!inline) {
    const shard = new Shard(await seedEngine);
    inline = (op, args) => Promise.resolve(shard[op](args));
  }
  return [inline];
}
function localCloud(rows, d) {
  const cloud = new Float32Array(d.cloud.length * 8);
  d.cloud.forEach((index, k) => {
    cloud.set(rows.subarray(index * 8, index * 8 + 8), k * 8);
    cloud[k * 8] = 1;
  });
  return cloud;
}
const superseded = Symbol('superseded');
let newest = 0,
  queued = null,
  view = null,
  ready = null,
  busy = false,
  lastJob = null;
function current(id) {
  if (id !== newest) throw superseded;
}
function sendResult(stats, snapshot) {
  const { cloud, cloudIds, hostData, selectedHostWeights, lookup } = snapshot;
  // The sampler keeps the stellar coordinates for profile replay. The UI owns the transferred indexes.
  const arrays = [cloud, cloudIds, hostData.weights, ...hostData.order, selectedHostWeights];
  if (lookup)
    arrays.push(
      lookup.drawIds,
      lookup.weights,
      lookup.gasPercent,
      lookup.groups,
      ...lookup.columns,
      ...lookup.order,
    );
  self.postMessage(
    {
      type: 'snapshot',
      draws: SINGLE_DRAWS,
      lookup: null,
      ...snapshot,
      ess: effectiveSize(stats[0], stats[1]),
      stellarEss: effectiveSize(stats[0], stats[2]),
      hostEss: effectiveSize(snapshot.base.weight, sumWeightSquares(hostData.weights)),
      evidence: stats[0] / (snapshot.stars * SINGLE_DRAWS),
    },
    arrays.filter(Boolean).map((a) => a.buffer),
  );
}
const fieldRequests = new Map();
async function run({ id, obs, budget, profiles = false, solarInJupiter }) {
  // Earlier standalone callers supplied only the measurements. They use the same stellar units.
  solarInJupiter ??= (await loadAsset('./data/cases.json')).constants.MSUN_MJUP;
  const fixed = budget === 'atlas';
  const { target, cap, minStars } = singleBudgets[budget] ?? singleBudgets.explore;
  const pool = lanesFor(budget);
  const engine = await seedEngine;
  current(id);
  const tic = performance.now();
  engine.calibrate(obs);
  const proposal = engine.proposal(),
    head = engine.sample(0, 128),
    stats = head.stats.slice();
  let stars = 128,
    retained = head.rows.length / 8;
  const p = new Posterior(head.rows);
  const firstHosts = hostCatalogue(
    engine,
    obs,
    stars,
    solarInJupiter,
    retainedHostWeights(stars, head.ids, p.weights),
  );
  p.host = hostForRows(firstHosts.columns, head.ids);
  const firstBase = indexedSummary(p, [], null);
  const initial = view;
  const initialSubset =
    initial.brush || initial.filters.length ? p.selection(initial.filters, initial.brush) : null;
  const publish = (snapshot, squares) =>
    sendResult(stats, {
      id,
      stars,
      target,
      ...snapshot,
      drawEss: effectiveSize(snapshot.base.weight, squares),
    });
  publish(
    {
      ms: performance.now() - tic,
      workers: 1,
      done: false,
      revision: initial.revision,
      cloud: localCloud(head.rows, p),
      cloudIds: Uint32Array.from(p.cloud, (i) => head.ids[i]),
      base: firstBase,
      selection: initialSubset ? summarizeIndexed(p, initialSubset, firstBase) : null,
      hostData: firstHosts,
      selectedHostWeights: initialSubset
        ? retainedHostWeights(stars, head.ids, p.weights, initialSubset.mask)
        : null,
    },
    sumWeightSquares(p.weights),
  );
  const lanes = await pool;
  current(id);
  for (const lane of previousLanes) if (!lanes.includes(lane)) lane('release', {}).catch(() => {});
  previousLanes = lanes;
  const call = async (op, args) => {
    const values = await Promise.all(lanes.map((lane) => lane(op, args)));
    current(id);
    return values;
  };
  await Promise.all(
    lanes.map((lane, i) =>
      lane('begin', {
        obs,
        proposal,
        solarInJupiter,
        head: i === 0 ? head.rows : null,
        headIds: i === 0 ? head.ids : null,
      }),
    ),
  );
  current(id);
  let done = false,
    ess = effectiveSize(stats[0], stats[1]);
  while (!done) {
    // Dispatch contiguous, deterministic star ranges. Adaptive batches can speculate ahead,
    // but only the first qualifying serial checkpoint is retained.
    const predicted = Math.max(minStars, (stars * target) / Math.max(ess, 1));
    const boundary = 128 + 384 * Math.max(1, Math.ceil((predicted - 128) / 384));
    const end = Math.min(
      cap,
      stars + Math.min(1536, fixed ? 1536 : 768) * lanes.length,
      fixed ? cap : Math.max(stars + 384, boundary),
    );
    const from = stars;
    const reports = await Promise.all(
      lanes.map((lane, i) =>
        lane('sample', {
          first: from + Math.floor(((end - from) * i) / lanes.length),
          end: from + Math.floor(((end - from) * (i + 1)) / lanes.length),
          adaptive: !fixed,
        }),
      ),
    );
    current(id);
    for (const b of reports.flat().sort((a, b) => a.first - b.first)) {
      for (let j = 0; j < stats.length; j++) stats[j] += b.stats[j];
      stars = b.end;
      retained += b.count;
      ess = effectiveSize(stats[0], stats[1]);
      done =
        stars === cap || (!fixed && (stars - 128) % 384 === 0 && stars >= minStars && ess >= target);
      if (done) break;
    }
    self.postMessage({
      type: 'sampling-progress',
      id,
      stars,
      ess,
      workers: lanes.length,
      retained,
      ms: performance.now() - tic,
      summarizing: done,
      progress: Math.min(1, fixed ? stars / cap : ess / target),
    });
    // Inline execution on a single-core device must also yield so that edits can cancel it.
    if (lanes.length === 1 && !done) await new Promise((r) => setTimeout(r, 0));
  }
  const ms = performance.now() - tic;
  let local = null,
    profileSample = null,
    cloudIds = null,
    ids = null,
    hostWeights = null,
    drawSquares,
    base,
    cloud;
  if (retained <= 75000) {
    // Precompute compact indexes for small runs so finishing a brush fits in a single frame.
    // Dense runs leave all retained rows and their indexes in the sampling workers.
    const blocks = (await call('takeBlocks', { stars })).flat().sort((a, b) => a.first - b.first);
    const raw = new Float32Array(retained * 8);
    ids = new Uint32Array(retained);
    let at = 0;
    for (const b of blocks) {
      raw.set(b.rows, at);
      ids.set(b.ids, at / 8);
      at += b.rows.length;
    }
    if (profiles)
      profileSample = (filters, brush, stage) =>
        sampleProfileRows(raw, ids, engine, filters, brush, stage.budget, stage, local.host);
    local = new Posterior(raw);
    drawSquares = sumWeightSquares(local.weights);
    base = indexedSummary(local, [], null);
    hostWeights = retainedHostWeights(stars, ids, local.weights);
    cloud = localCloud(raw, local);
    cloudIds = Uint32Array.from(local.cloud, (i) => ids[i]);
  } else {
    if (profiles)
      profileSample = (filters, brush, stage) =>
        sampleProfileShards(lanes, filters, brush, stage.budget, () => current(id), stage);
    const metadata = await call('seal', { stars });
    drawSquares = metadata.reduce((s, part) => s + part.weightSquares, 0);
    cloudIds = new Uint32Array(DISPLAY_DRAWS);
    cloud = await pooledCloud(lanes, metadata, () => current(id), cloudIds);
    base = await exactSummary(call, [], null);
    hostWeights = joinHostWeights(stars, (await call('hostWeights', {})).flat());
  }
  current(id);
  const hosts = hostCatalogue(engine, obs, stars, solarInJupiter, hostWeights);
  if (local) local.host = hostForRows(hosts.columns, ids);
  const requested = view;
  const active = requested.filters.length || requested.brush;
  const localSubset = active && local ? local.selection(requested.filters, requested.brush) : null;
  const selection = localSubset
    ? summarizeIndexed(local, localSubset, base)
    : active
      ? await exactSummary(call, requested.filters, requested.brush, base)
      : null;
  current(id);
  const selectedHostWeights = !selection
    ? null
    : local
      ? retainedHostWeights(stars, ids, local.weights, localSubset.mask)
      : joinHostWeights(stars, (await call('hostWeights', {})).flat());
  const lookup = local?.n
    ? {
        n: local.n,
        total: local.total,
        meanSums: local.meanSums,
        weights: local.weights,
        columns: local.columns,
        groups: local.groups,
        gasPercent: local.gasPercent,
        // Profile replay keeps its own source IDs in this worker.
        drawIds: ids.slice(),
        order: local.order,
        limits: base.limits,
      }
    : null;
  ready = {
    id,
    stars,
    base,
    call,
    profileSample,
    compact: !!local,
    hostColumns: hosts.columns,
    revision: requested.revision,
  };
  publish(
    {
      ms,
      workers: lanes.length,
      done: true,
      revision: requested.revision,
      cloud,
      cloudIds,
      base,
      selection,
      lookup,
      hostData: hosts,
      selectedHostWeights,
    },
    drawSquares,
  );
}

let systemFocus = null,
  systemContext = null,
  selectionTimer = null;

function publishSystem(task) {
  const d = task.system,
    key = systemFocus;
  if (!d.data[key]) return;
  const selected = d.summary(view);
  task.revision = view.revision;
  self.postMessage({
    type: 'snapshot',
    id: task.id,
    context: systemContext,
    member: key,
    done: true,
    stars: d.stars,
    draws: systemProposals,
    ms: task.ms,
    workers: task.workers,
    ess: d.stellarEss,
    stellarEss: d.stellarEss,
    hostEss: d.stellarEss,
    // Each retained system tuple carries an equal share of its star's weight.
    drawEss: tuplesPerStar * d.stellarEss,
    target: 0,
    logEvidence: d.logEvidence,
    systemCount: d.ids.length,
    supportedStars: d.supported,
    cloud: d.clouds[key],
    cloudIds: d.cloudIds,
    peers: d.clouds,
    cloudHost: d.cloudHost,
    base: d.base.members[key],
    selection: selected === d.base ? null : selected.members[key],
    revision: view.revision,
    systemBase: d.base,
    systemSelected: selected === d.base ? null : selected,
  });
}

async function runSystem(job) {
  const { id, budget } = job;
  const engine = await seedEngine,
    lanes = await lanesFor(budget);
  current(id);
  const tic = performance.now(),
    members = prepareSystem(engine, job.members);
  for (const lane of previousLanes) if (!lanes.includes(lane)) lane('release', {}).catch(() => {});
  previousLanes = lanes;
  await Promise.all(lanes.map((lane) => lane('beginSystem', { members })));
  // A run that follows a moving knob asks for fewer shared stars than its budget (``job.stars``).
  const stars = job.stars ?? systemBudgets[budget],
    chunk = 128,
    blocks = [];
  for (let first = 0; first < stars; first += chunk * lanes.length) {
    current(id);
    const group = await Promise.all(
      lanes.flatMap((lane, l) => {
        const from = first + l * chunk;
        return from < stars
          ? [lane('systemBlock', { first: from, stars: Math.min(stars - from, chunk) })]
          : [];
      }),
    );
    current(id);
    blocks.push(...group);
    const sampled = Math.min(stars, first + chunk * lanes.length);
    self.postMessage({
      type: 'sampling-progress',
      id,
      stars: sampled,
      workers: lanes.length,
      ms: performance.now() - tic,
      summarizing: sampled === stars,
      progress: sampled / stars,
    });
    if (lanes.length === 1) await new Promise((r) => setTimeout(r, 0));
  }
  current(id);
  const system = new SystemEnsemble(blocks, members, job.solarInJupiter);
  ready = {
    id,
    stars,
    system,
    workers: lanes.length,
    ms: performance.now() - tic,
    revision: view.revision,
    profileSample: (filters, brush, stage) =>
      system.profiles(engine, stage.member, { filters, brush }, stage),
  };
  publishSystem(ready);
}

async function pump() {
  if (busy) return;
  busy = true;
  try {
    while (true) {
      const id = newest;
      try {
        if (queued) {
          const job = queued;
          queued = null;
          if (job.members) await runSystem(job);
          else await run(job);
          continue;
        }
        if (!ready) break;
        if (ready.compact || !view || ready.revision === view.revision) {
          if (fieldRequests.size && ready.profileSample) {
            const scope = fieldRequests.has('selected') ? 'selected' : 'base';
            const request = fieldRequests.get(scope);
            fieldRequests.delete(scope);
            const { view: params, context, token } = request;
            const reply = { type: 'field-sample', id, context, scope, token };
            try {
              const sample = await ready.profileSample(
                params?.filters ?? [],
                params?.brush ?? null,
                request,
              );
              current(id);
              if (ready.system && request.context !== systemContext) continue;
              if (ready.hostColumns)
                sample.host = sampledHosts(
                  sample.ids,
                  (axis, draw) => ready.hostColumns[axis][hostForDraw(draw)],
                );
              const buffers = [
                ...new Set(
                  [...Object.values(sample), ...Object.values(sample.peers ?? {})]
                    .filter(ArrayBuffer.isView)
                    .map((a) => a.buffer),
                ),
              ];
              self.postMessage({ ...reply, sample }, buffers);
            } catch (e) {
              if (e instanceof LaneUnavailable && id === newest && !fieldRequests.has(scope))
                fieldRequests.set(scope, request);
              if (e === superseded || e instanceof LaneUnavailable) throw e;
              self.postMessage({ ...reply, error: e.message });
            }
            continue;
          }
          break;
        }
        const task = ready,
          requested = view;
        const reply = { type: 'selection', id, stars: task.stars, revision: requested.revision };
        if (task.system) {
          const summary = task.system.summary(requested);
          task.revision = requested.revision;
          self.postMessage({
            ...reply,
            context: systemContext,
            member: systemFocus,
            selection: summary.members[systemFocus],
            systemSelected: summary === task.system.base ? null : summary,
          });
          continue;
        }
        const checked = async (op, args) => {
          const results = await task.call(op, args);
          if (view.revision !== requested.revision) throw superseded;
          return results;
        };
        const selected =
          requested.filters.length || requested.brush
            ? await exactSummary(checked, requested.filters, requested.brush, task.base)
            : null;
        const selectedHostWeights = selected
          ? joinHostWeights(task.stars, (await checked('hostWeights', {})).flat())
          : null;
        current(id);
        task.revision = requested.revision;
        self.postMessage(
          { ...reply, selection: selected, selectedHostWeights },
          selectedHostWeights ? [selectedHostWeights.buffer] : [],
        );
      } catch (error) {
        if (error === superseded) continue;
        if (error instanceof LaneUnavailable && remotes.length && lastJob && id === newest) {
          threadLimit = 1;
          previousLanes = [];
          for (const remote of remotes.splice(0))
            remote.then(
              (lane) => lane.close(),
              () => {},
            );
          queued = lastJob;
          continue;
        }
        if (id === newest) {
          ready = null;
          self.postMessage({ id, error: error.message || String(error) });
        }
      }
    }
  } finally {
    busy = false;
  }
}
self.onmessage = async ({ data }) => {
  if (data.type === 'comparison-bins') {
    if (data.id !== newest || !ready) return;
    const task = ready,
      { id, token } = data;
    try {
      const bins = task.system
        ? systemBins(task.system, data)
        : pooledBins(await task.call('comparisonBins', data), task.hostColumns, data);
      if (id === newest) self.postMessage({ type: data.type, id, token, bins });
    } catch (error) {
      if (id === newest)
        self.postMessage({
          type: data.type,
          id,
          token,
          error: error.message || 'Could not compare histograms.',
        });
    }
    return;
  }
  if (data.type === 'histogram-prior') {
    const { id, limits, member } = data;
    if (id !== newest || !lastJob) return;
    const planets = lastJob.members ?? [{ key: member, obs: lastJob.obs }];
    try {
      const histograms = await priorHistograms(await seedEngine, planets, limits, (done, total) => {
        current(id);
        self.postMessage({ type: 'prior-progress', id, done, total });
      });
      current(id);
      self.postMessage({ type: data.type, id, histograms });
    } catch (error) {
      if (id === newest)
        self.postMessage({ type: data.type, id, error: error.message || String(error) });
    }
    return;
  }
  if (data.type === 'system-focus') {
    if (data.id !== newest || !lastJob?.members) return;
    clearTimeout(selectionTimer);
    selectionTimer = null;
    systemFocus = data.member;
    systemContext = data.context;
    view = data.view;
    fieldRequests.clear();
    if (ready?.system) publishSystem(ready);
    return;
  }
  if (data.type === 'system-inspect') {
    if (data.id === newest && ready?.system && data.context === systemContext)
      self.postMessage({
        type: 'system-inspect',
        id: newest,
        context: systemContext,
        record: ready.system.inspect(data.drawId),
      });
    return;
  }
  if (data.context != null && data.type && data.context !== systemContext) return;
  if (data.type === 'field-sample') {
    if (data.id === newest && lastJob?.profiles) {
      fieldRequests.set(data.scope, data);
      pump();
    }
    return;
  }
  if (data.type === 'profile-planet') {
    const { id, drawId } = data;
    if (id !== newest || !lastJob?.profiles) return;
    try {
      const engine = await seedEngine;
      if (id !== newest) return;
      if (data.context != null && data.context !== systemContext) return;
      const ids = Uint32Array.of(drawId);
      const inputs = lastJob.members
        ? ready.system.replay(engine, data.member, ids)
        : engine.replay(ids);
      self.postMessage({ type: data.type, id, context: data.context, drawId, inputs }, [inputs.buffer]);
    } catch (e) {
      if (id === newest)
        self.postMessage({ type: data.type, id, context: data.context, drawId, error: e.message });
    }
    return;
  }
  if (data.type === 'select') {
    if (data.id !== newest) return;
    view = data.view;
    if (ready?.system && data.dragging) {
      if (selectionTimer == null)
        selectionTimer = setTimeout(() => {
          selectionTimer = null;
          pump();
        }, 24);
      return;
    }
    clearTimeout(selectionTimer);
    selectionTimer = null;
  } else {
    clearTimeout(selectionTimer);
    selectionTimer = null;
    newest = data.id;
    systemFocus = data.member ?? null;
    systemContext = data.context ?? null;
    fieldRequests.clear();
    ready = null;
    queued = lastJob = data.cancel ? null : data;
    if (data.cancel) {
      for (const lane of previousLanes) lane('release', {}).catch(() => {});
      previousLanes = [];
    }
    view = data.view ?? { revision: 0, filters: [], brush: null };
  }
  pump();
};
