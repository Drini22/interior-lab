import { loadAsset, openEngine, SCOUT_STARS, SINGLE_DRAWS, singleBudgets } from './engine.mjs';
import {
  hostCatalogue,
  hostForRows,
  hostForDraw,
  retainedHostWeights,
  joinHostWeights,
} from './single-hosts.mjs';
import { DISPLAY_DRAWS, Posterior, effectiveSize, sumWeightSquares } from './posterior.mjs';
import {
  orderedMembers,
  prepareSystem,
  SystemEnsemble,
  systemBudgets,
  systemProposals,
  tuplesPerStar,
  sampledHosts,
} from './system-posterior.mjs';
import { Shard } from './shard.mjs';
import { sampleProfileRows, sampleProfileShards } from './profile-draws.mjs';
import {
  indexedSummary,
  sharedSummary,
  summarizeIndexed,
  exactSummary,
  pooledCloud,
} from './parallel-summary.mjs';
import { priorHistograms } from './prior.mjs';
import { pooledBins, systemBins } from './comparison-bins.mjs';
import { openGpuSampler, softwareAdapter } from './gpu-sampler.mjs';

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
// The sampler on the graphics card (gpu-sampler.mjs) is opened by the first run that asks for it. A run falls back to
// the workers when the card is not there, when its shader does not compile or when the device is lost; the page is
// told why (``failed``) and switches the mode off.
let card = null,
  broken = null; // why the sampler cannot run on this card at all
const cardStatus = (available, detail, failed = false) =>
  self.postMessage({
    type: 'gpu-status',
    available,
    failed,
    ...(available ? { name: detail } : { reason: detail }),
  });
const openCard = () => (card = assets.then((a) => openGpuSampler(a.manifest, a.weights)));
async function cardFor(job) {
  if (!job.gpu) return null;
  if (broken) {
    cardStatus(false, broken, true);
    return null;
  }
  let sampler = await (card ?? openCard());
  // A device lost since the last run (the computer slept, the driver restarted) is opened again once.
  if (sampler.lost) sampler = await openCard();
  if (sampler.unavailable || sampler.lost) {
    card = null;
    if (sampler.unavailable) broken = sampler.unavailable;
    cardStatus(false, sampler.unavailable || sampler.lost, true);
    return null;
  }
  return sampler;
}
function cardFailed(sampler, error) {
  card = null;
  try {
    sampler.close();
  } catch {}
  cardStatus(false, error.message || String(error), true);
  probeCard();
}
async function probeCard() {
  if (broken) return cardStatus(false, broken);
  const gpu = self.navigator?.gpu;
  if (!gpu) return cardStatus(false, 'This browser offers no WebGPU.');
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return cardStatus(false, 'WebGPU found no graphics adapter.');
    if (softwareAdapter(adapter)) return cardStatus(false, 'WebGPU offers only a software adapter here.');
    const info = adapter.info ?? {};
    cardStatus(true, [info.vendor, info.architecture || info.device].filter(Boolean).join(' · ') || 'graphics card');
  } catch (error) {
    cardStatus(false, error.message || 'WebGPU is not available.');
  }
}
const remotes = [],
  open = []; // the sampling workers that are open now, for work that belongs to no run of theirs (scouts, summaries)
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
    if (open.includes(call)) open.splice(open.indexOf(call), 1);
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
  const call = (op, args, transfer = []) =>
    new Promise((resolve, reject) => {
      if (failed) {
        reject(failed);
        return;
      }
      const id = ++seq;
      pending.set(id, { resolve, reject });
      try {
        w.postMessage({ seq: id, op, args }, transfer);
      } catch (error) {
        pending.delete(id);
        reject(error);
      }
    });
  call.close = () => fail(new LaneUnavailable('Sampling worker closed'));
  try {
    await call('init', await assets);
    open.push(call);
    return call;
  } catch (e) {
    fail(e);
    throw e;
  }
}
// Workers that could not open are asked for again, three times at most and ten seconds apart: a browser that was
// short of room when the page opened (see ``pagehide`` in app.mjs) has it back a moment later, and the page would
// otherwise sample with the few it got for as long as it stays open.
const allowed = threadLimit;
let reopenAt = 0,
  reopened = 0;
const laneCount = (budget) => Math.min(threadLimit, budget === 'explore' ? 8 : 16);
async function lanesFor(budget) {
  if (reopenAt && performance.now() >= reopenAt) {
    threadLimit = allowed;
    reopenAt = 0;
    reopened++;
  }
  const count = laneCount(budget);
  if (count > 1) {
    while (remotes.length < count) remotes.push(connect());
    const settled = await Promise.allSettled(remotes.slice(0, count));
    const good = settled.filter((r) => r.status === 'fulfilled').map((r) => r.value);
    if (good.length === count) return good;
    // A browser may deny nested workers or allow fewer workers than advertised.
    remotes.splice(0, remotes.length, ...good.map((fn) => Promise.resolve(fn)));
    threadLimit = Math.max(good.length, 1);
    if (reopened < 3) reopenAt = performance.now() + 10000;
    if (good.length) return good;
  }
  if (remotes.length) return [await remotes[0]];
  if (!inline) {
    const shard = new Shard(await seedEngine);
    inline = (op, args) => Promise.resolve(shard[op](args));
  }
  return [inline];
}
// The scout that fits the proposal of a planet (``engine.calibrate``) costs as much as drawing a thousand stars, on one
// thread. The open sampling workers share it: ranges of its stars, put together in their order, are the engine's own
// rows, and the proposal fitted to them is the engine's own. Until the workers are open (the first run of a page) and
// on a single core the engine runs the scout itself. Returns the proposal of each planet, in the order given; the
// engine is left calibrated for the last one, as after ``calibrate``.
async function scoutedProposals(engine, planets) {
  const lanes = open.slice(0, 16);
  if (lanes.length < 2)
    return planets.map((obs) => {
      engine.calibrate(obs);
      return engine.proposal();
    });
  const parts = Math.min(lanes.length, SCOUT_STARS),
    ranges = planets.flatMap((obs, p) =>
      Array.from({ length: parts }, (_, i) => {
        const first = Math.floor((SCOUT_STARS * i) / parts);
        return lanes[(p * parts + i) % lanes.length]('scout', {
          obs,
          first,
          stars: Math.floor((SCOUT_STARS * (i + 1)) / parts) - first,
        });
      }),
    ),
    rows = await Promise.all(ranges);
  return planets.map((obs, p) => {
    const mine = rows.slice(p * parts, (p + 1) * parts),
      all = new Float64Array(mine.reduce((n, r) => n + r.length, 0));
    let at = 0;
    for (const r of mine) {
      all.set(r, at);
      at += r.length;
    }
    engine.calibrateFrom(obs, all);
    return engine.proposal();
  });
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
      card: null,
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
async function run(job) {
  const { id, obs, budget, profiles = false } = job;
  let { solarInJupiter } = job;
  // Earlier standalone callers supplied only the measurements. They use the same stellar units.
  solarInJupiter ??= (await loadAsset('./data/cases.json')).constants.MSUN_MJUP;
  const fixed = budget === 'atlas';
  const { target, cap, minStars } = singleBudgets[budget] ?? singleBudgets.explore;
  const pool = lanesFor(budget);
  const engine = await seedEngine;
  let sampler = await cardFor(job);
  current(id);
  const tic = performance.now();
  // Draws kept by the card are replayed although the engine may find one just outside a bound.
  engine.lenient(!!sampler);
  const [proposal] = await scoutedProposals(engine, [obs]);
  current(id);
  // Where the time of the run goes, as for a system: the scout, the first 128 stars with their picture, the other
  // stars, and the summary of all draws.
  const phases = { calibration: performance.now() - tic };
  // Contiguous, deterministic ranges of stars for the sampling workers.
  const dispatch = (lanes, from, end) =>
    Promise.all(
      lanes.map((lane, i) =>
        lane('sample', {
          first: from + Math.floor(((end - from) * i) / lanes.length),
          end: from + Math.floor(((end - from) * (i + 1)) / lanes.length),
          adaptive: !fixed,
        }),
      ),
    );
  // How far a round goes from ``from`` stars: to the checkpoint where the draws so far predict the goal (before any
  // draw, ``ess`` null: the least number of stars), within what the workers take at once.
  const reach = (lanes, from, ess) => {
    const predicted = ess === null ? minStars : Math.max(minStars, (from * target) / Math.max(ess, 1));
    const boundary = 128 + 384 * Math.max(1, Math.ceil((predicted - 128) / 384));
    return Math.min(
      cap,
      from + Math.min(1536, fixed ? 1536 : 768) * lanes.length,
      fixed ? cap : Math.max(from + 384, boundary),
    );
  };
  // Open workers start on the stars after the first 128 at once, to the checkpoint that the least number of stars
  // asks for, while this thread draws the first 128 and their picture. (The workers of the first run of a page are
  // still opening: there the first picture comes before them, as it always did.)
  let ahead = null;
  if (!sampler && laneCount(budget) > 1 && open.length >= laneCount(budget)) {
    const early = await pool;
    current(id);
    const begun = Promise.all(
        early.map((lane) => lane('begin', { obs, proposal, solarInJupiter, lenient: false })),
      ),
      end = reach(early, 128, null),
      reports = dispatch(early, 128, end);
    ahead = { begun, end, reports };
    // A run that is superseded before it asks for them leaves them unread.
    begun.catch(() => {});
    reports.catch(() => {});
  }
  const head = engine.sample(0, 128),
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
  phases.first = performance.now() - tic - phases.calibration;
  const lanes = await pool;
  current(id);
  for (const lane of previousLanes) if (!lanes.includes(lane)) lane('release', {}).catch(() => {});
  previousLanes = lanes;
  const call = async (op, args) => {
    const values = await Promise.all(lanes.map((lane) => lane(op, args)));
    current(id);
    return values;
  };
  const begin = (lenient) =>
    Promise.all(
      lanes.map((lane, i) =>
        lane('begin', {
          obs,
          proposal,
          solarInJupiter,
          lenient,
          head: i === 0 ? head.rows : null,
          headIds: i === 0 ? head.ids : null,
        }),
      ),
    );
  let done = false,
    ess = effectiveSize(stats[0], stats[1]);
  // The stars after the first 128 on the graphics card: every star up to the checkpoint that ends the run.
  const pieces = [];
  if (sampler) {
    const before = { stats: stats.slice(), stars, retained };
    try {
      while (!done) {
        const predicted = Math.max(minStars, (stars * target) / Math.max(ess, 1));
        const boundary = 128 + 384 * Math.max(1, Math.ceil((predicted - 128) / 384));
        // One checkpoint beyond the prediction: the card answers no sooner for fewer stars.
        const end = fixed ? cap : Math.min(cap, Math.max(stars + 384, boundary) + 384);
        const piece = await sampler.singleBlock(engine, obs, proposal, stars, end - stars, {
          alive: () => id === newest,
        });
        current(id);
        const offsets = new Uint32Array(piece.stars + 1);
        let used = 0;
        while (used < piece.stars && !done) {
          const o = 5 * used,
            sum = piece.sums[o];
          stats[0] += sum;
          stats[1] += piece.sums[o + 1];
          stats[2] += sum * sum;
          stats[3] += piece.sums[o + 2];
          stats[4] += piece.sums[o + 3];
          offsets[used + 1] = offsets[used] + piece.sums[o + 4];
          used++;
          stars++;
          if (stars === cap) done = true;
          else if (!fixed && (stars - 128) % 384 === 0 && stars >= minStars) {
            ess = effectiveSize(stats[0], stats[1]);
            done = ess >= target;
          }
        }
        ess = effectiveSize(stats[0], stats[1]);
        retained += offsets[used];
        pieces.push({ first: piece.first, stars: used, offsets, rows: piece.rows, ids: piece.ids });
        self.postMessage({
          type: 'sampling-progress',
          id,
          stars,
          ess,
          workers: 0,
          card: sampler.name,
          retained,
          ms: performance.now() - tic,
          summarizing: done,
          progress: Math.min(1, fixed ? stars / cap : ess / target),
        });
      }
    } catch (error) {
      if (error === superseded) throw error;
      // The card failed: the workers draw the same stars.
      cardFailed(sampler, error);
      sampler = null;
      engine.lenient(false);
      pieces.length = 0;
      stats.set(before.stats);
      ({ stars, retained } = before);
      done = false;
      ess = effectiveSize(stats[0], stats[1]);
    }
  }
  if (ahead) {
    // The first worker keeps the first 128 stars in front of the ones it has drawn meanwhile.
    await ahead.begun;
    await lanes[0]('adoptFirst', { block: { first: 0, rows: head.rows, ids: head.ids } });
  } else if (!sampler || retained > 75000) await begin(!!sampler);
  current(id);
  while (!done) {
    // Adaptive batches can speculate ahead, but only the first qualifying serial checkpoint is retained.
    const reports = await (ahead ? ahead.reports : dispatch(lanes, stars, reach(lanes, stars, ess)));
    ahead = null;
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
  const sampled = performance.now() - tic;
  phases.sampling = sampled - phases.calibration - phases.first;
  let local = null,
    profileSample = null,
    cloudIds = null,
    ids = null,
    hostWeights = null,
    drawSquares,
    base,
    cloud;
  // What the card drew, as blocks of rows by ranges of stars.
  const cardBlocks = (parts) =>
    pieces.flatMap(({ first, stars: count, offsets, rows, ids }) =>
      Array.from({ length: Math.min(parts, count) }, (_, k) => {
        const a = Math.floor((count * k) / Math.min(parts, count)),
          b = Math.floor((count * (k + 1)) / Math.min(parts, count));
        return {
          first: first + a,
          rows: rows.slice(8 * offsets[a], 8 * offsets[b]),
          ids: ids.slice(offsets[a], offsets[b]),
        };
      }),
    );
  if (retained <= 75000) {
    // Precompute compact indexes for small runs so finishing a brush fits in a single frame.
    // Dense runs leave all retained rows and their indexes in the sampling workers.
    const blocks = sampler
      ? [{ first: 0, rows: head.rows, ids: head.ids }, ...cardBlocks(1)]
      : (await call('takeBlocks', { stars })).flat().sort((a, b) => a.first - b.first);
    // The workers drew nothing for this run: what they still hold of the run before is let go.
    if (sampler) for (const lane of lanes) lane('release', {}).catch(() => {});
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
    base = await sharedSummary(local, open.slice(0, 8));
    current(id);
    hostWeights = retainedHostWeights(stars, ids, local.weights);
    cloud = localCloud(raw, local);
    cloudIds = Uint32Array.from(local.cloud, (i) => ids[i]);
  } else {
    if (sampler) {
      // The workers keep the card's rows as if they had drawn them: each takes a range of stars.
      const blocks = cardBlocks(lanes.length);
      await Promise.all(
        lanes.map((lane, l) => {
          const mine = blocks.filter((_, k) => k % lanes.length === l);
          return lane(
            'adopt',
            { blocks: mine },
            mine.flatMap((b) => [b.rows.buffer, b.ids.buffer]),
          );
        }),
      );
      current(id);
    }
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
  // The time of the run is the whole of it, as for several planets: scout, stars and summary.
  const ms = performance.now() - tic;
  phases.summary = ms - sampled;
  publish(
    {
      ms,
      phases,
      workers: sampler ? 0 : lanes.length,
      card: sampler?.name ?? null,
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
    card: task.card ?? null,
    phases: task.phases,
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
  const engine = await seedEngine;
  let sampler = await cardFor(job);
  const lanes = sampler ? [] : await lanesFor(budget);
  current(id);
  const tic = performance.now(),
    proposals = await scoutedProposals(
      engine,
      orderedMembers(job.members).map((p) => p.obs),
    );
  current(id);
  const members = prepareSystem(engine, job.members, proposals),
    phases = { calibration: performance.now() - tic };
  // On the card no run opens the sampling workers, and the scouts of the next run want them.
  if (sampler) lanesFor('explore').catch(() => {});
  engine.lenient(!!sampler);
  for (const lane of previousLanes) if (!lanes.includes(lane)) lane('release', {}).catch(() => {});
  previousLanes = lanes;
  // A run that follows a moving knob asks for fewer shared stars than its budget (``job.stars``).
  // Rounds of at most 128 stars per worker, all of one size: with fixed packets of 128 a run of a few stars more than
  // the workers take at once waited for one worker to draw the remainder alone, as long again as the whole round.
  const stars = job.stars ?? systemBudgets[budget],
    rounds = Math.ceil(stars / (128 * Math.max(1, lanes.length))),
    chunk = Math.ceil(stars / (rounds * Math.max(1, lanes.length))),
    blocks = [];
  if (sampler) {
    // Every star of every planet on the graphics card, in one block.
    let block;
    try {
      block = await sampler.systemBlock(engine, members, 0, stars, { alive: () => id === newest });
    } catch (error) {
      cardFailed(sampler, error);
      current(id);
      return runSystem({ ...job, gpu: false });
    }
    current(id);
    blocks.push(block);
    // The parts of the sampling on the card: the engine's tables, the card with its waits, the reading of its answer.
    Object.assign(phases, {
      cardTables: sampler.spent.tables,
      cardWork: sampler.spent.card,
      cardWaits: sampler.spent.waits,
      cardRead: sampler.spent.read,
    });
    self.postMessage({
      type: 'sampling-progress',
      id,
      stars,
      workers: 0,
      card: sampler.name,
      ms: performance.now() - tic,
      summarizing: true,
      progress: 1,
    });
  } else await Promise.all(lanes.map((lane) => lane('beginSystem', { members })));
  for (let first = 0; !sampler && first < stars; first += chunk * lanes.length) {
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
  phases.sampling = performance.now() - tic - phases.calibration;
  const system = await SystemEnsemble.shared(open.slice(0, 16), blocks, members, job.solarInJupiter);
  current(id);
  phases.summary = performance.now() - tic - phases.calibration - phases.sampling;
  ready = {
    phases,
    id,
    stars,
    system,
    workers: lanes.length,
    card: sampler?.name ?? null,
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
  if (data.type === 'gpu-probe') return probeCard();
  // For the checks: the device is lost as when the computer sleeps or the driver restarts.
  if (data.type === 'gpu-lose') return void (await card)?.close?.();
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
