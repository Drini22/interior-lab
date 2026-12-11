// The adaptive P18 model returns its native mass and radius grids for each draw.
import { profileColumns, storeColumn, weightedProfileColumn } from './profile-bands.mjs';
import { loadProfileModel, openProfileEngine, openProfileExports, recordBytes } from './profile-engine.mjs';
import { openGpuProfiles } from './gpu-profiles.mjs';

export const jointModel = 'p18-monotone-recycled-atmosphere';
export const quantities = {
  r: { name: 'Radius', symbol: 'R', unit: 'R⊕' },
  P: { name: 'Pressure', symbol: 'P', unit: 'GPa', log: true },
  rho: { name: 'Density', symbol: 'ρ', unit: 'kg/m³', log: true },
  T: { name: 'Temperature', symbol: 'T', unit: 'K' },
  g: { name: 'Gravity', symbol: 'g', unit: 'm/s²' },
  tau: { name: 'Envelope optical depth', symbol: 'τ', unit: 'dimensionless', log: true },
};
export const fieldNames = Object.keys(quantities);
export const axesKey = (mode) =>
  [mode.inverse ? 'radius' : 'mass', +mode.massFraction, +mode.radiusFraction].join('/');
export const jointKey = (mode) => mode.field + '/' + axesKey(mode);
const first = (field) => (field === 'tau' ? 500 : 0);

function upper(a, x, lo = 0, hi = a.length) {
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Look up a shell once for all the fields on that grid. The mantle-side
// value owns the shared interface; samples above it use the envelope copy.
function bracket(x, at, start, slot) {
  const end = x.length - 1;
  if (at < x[start] || at > x[end]) return false;
  let left, right;
  if (at === x[start]) left = right = start;
  else if (at === x[end]) left = right = end;
  else {
    const stop = start === 0 && at <= x[499] ? 500 : x.length;
    if (stop === x.length) start = Math.max(start, 500);
    right = upper(x, at, start, stop);
    if (right === stop) left = right = stop - 1;
    else {
      left = Math.max(start, right - 1);
      if (x[right] === x[left]) left = right;
    }
  }
  slot.left = left;
  slot.right = right;
  slot.t = left === right ? 0 : (at - x[left]) / (x[right] - x[left]);
  return true;
}

function valueAtShell(y, start, slot) {
  const v = y[slot.left - start];
  return v + slot.t * (y[slot.right - start] - v);
}
export function unpackFields(buffer, rows) {
  if (buffer.byteLength !== recordBytes * rows.length)
    throw Error('Incomplete interior profile response.');
  return rows.map((raw, i) => {
    // A separate buffer for each planet lets discarded subset rows be collected.
    const b = buffer.slice(i * recordBytes, (i + 1) * recordBytes);
    const above = new Float64Array(b, 0, 1)[0];
    if (above === -1) return { issue: 'outside' };
    if (above === -2) return { issue: 'undefined' };
    if (!(above > 0 && above < 1))
      throw Error('Invalid mass coordinate in the returned interior profile.');
    const m = new Float64Array(b, 8, 1000);
    let pos = 8008;
    const values = {};
    for (const k of ['r', 'P', 'rho', 'T', 'g', 'tau']) {
      values[k] = new Float32Array(b, pos, k === 'tau' ? 500 : 1000);
      pos += values[k].byteLength;
    }
    const mass = raw[0],
      core = raw[1] * (1 - raw[3]),
      waterMass = raw[2] * (1 - raw[3]);
    const env = raw[3] + waterMass,
      radii = values.r;
    // Projection by binary search needs each material's native coordinates in order.
    // The two independently tabulated copies of the interface can differ by roundoff.
    if (m[0] !== 0 || radii[0] !== 0 || !(radii[999] > 0)) return { issue: 'undefined' };
    for (const axis of [m, radii]) {
      for (let j = 1; j < 1000; j++) {
        if (j !== 500 && axis[j] < axis[j - 1]) return { issue: 'undefined' };
      }
      if (Math.abs(axis[499] - axis[500]) > 1e-6 * axis[999]) return { issue: 'undefined' };
    }
    const coreShell = {};
    if (!bracket(m, mass * core, 0, coreShell)) return { issue: 'undefined' };
    const g = {
      mass,
      core,
      solid: 1 - env,
      above,
      water: waterMass / env,
      surface: radii[999],
      coreRadius: valueAtShell(radii, 0, coreShell),
      solidRadius: radii[499],
    };
    return { m, values, structure: g, inputs: Float32Array.from(raw) };
  });
}

// Resample T(r) on each material separately so even a very thin envelope
// retains both endpoints. These coordinates are independent of the chart axes.
export function portraitProfile(p) {
  if (!p?.structure) return null;
  const { structure, values } = p, slot = {};
  const ends = [0, structure.coreRadius, structure.solidRadius, structure.surface];
  const samples = 128, temperature = new Float32Array(3 * samples);
  const envelopeOpacity = new Float32Array(samples);
  for (let layer = 0; layer < 3; layer++) {
    const start = layer === 2 ? 500 : 0;
    for (let i = 0; i < samples; i++) {
      const f = i / (samples - 1);
      const r = i === samples - 1 ? ends[layer + 1] : ends[layer] + f * (ends[layer + 1] - ends[layer]);
      bracket(values.r, Math.max(values.r[start], r), start, slot);
      temperature[layer * samples + i] = valueAtShell(values.T, 0, slot);
      if (layer === 2) {
        const tau = i === 0 ? values.tau[0] : valueAtShell(values.tau, 500, slot);
        envelopeOpacity[i] = -Math.expm1(-tau);
      }
    }
  }
  // The two copies of the mantle/envelope interface can differ by roundoff.
  temperature[2 * samples] = values.T[500];
  // Local pressure scale height P/(rho*g), expressed in transit radii.
  const scaleHeight = values.P.at(-1) * 1e9 /
    (values.rho.at(-1) * values.g.at(-1) * structure.surface * 6.371e6);
  return { structure, inputs: p.inputs, temperature, envelopeOpacity, scaleHeight };
}

const unavailable = 'The interior profile model could not be loaded. Please try again.';
const pause = () => new Promise((resolve) => setTimeout(resolve, 0));
// The profile model runs in the browser (profile-engine.mjs). Engines in workers of their own share the planets of a
// request: one for every processor core but one, twelve at most (an engine holds 17 MB of tables). Where a worker
// cannot start another worker, one engine runs here.
export const profileLanes = () =>
  typeof Worker === 'undefined' ? 0 : Math.max(0, Math.min(12, (globalThis.navigator?.hardwareConcurrency || 4) - 1));
const laneCount = profileLanes;
function openLane(model) {
  const worker = new Worker(new URL('./profile-engine-worker.mjs', import.meta.url), { type: 'module' });
  const waiting = [];
  const ready = new Promise((resolve, reject) => {
    worker.onmessage = ({ data: m }) => {
      if (m.ready) resolve();
      else if (m.failed) reject(Error(m.failed));
      else waiting.shift()?.resolve(m.records);
    };
    worker.onerror = (e) => {
      const error = Error(e.message || 'The profile engine stopped.');
      reject(error);
      for (const job of waiting.splice(0)) job.reject(error);
    };
  });
  const data = model.data.slice();
  worker.postMessage({ model: { module: model.module, data } }, [data.buffer]);
  return {
    ready,
    close: () => worker.terminate(),
    run: (rows) =>
      new Promise((resolve, reject) => {
        waiting.push({ resolve, reject });
        worker.postMessage({ rows }, [rows.buffer]);
      }),
  };
}
// The compiled module and the tables are fetched once, for the engines and for the graphics card's helper.
let modelLoad;
const profileModel = () =>
  (modelLoad ??= loadProfileModel().catch((error) => {
    modelLoad = undefined;
    throw error;
  }));
let engines;
async function openEngines() {
  const model = await profileModel();
  // As many engines as could be opened. A browser short of room for some of them (see ``pagehide`` in app.mjs)
  // still has the others: one that failed used to send all of them away, and a single engine did the work of twelve.
  const tried = [];
  try {
    for (let k = laneCount(); k > 0; k--) tried.push(openLane(model));
  } catch {}
  const opened = await Promise.allSettled(tried.map((lane) => lane.ready)),
    lanes = tried.filter((lane, k) => opened[k].status === 'fulfilled' || lane.close());
  return { lanes, local: lanes.length ? null : await openProfileEngine(model) };
}
// The records of planets from the engines: the pool's workers, or the one engine here.
async function engineRecords(rows, signal) {
  let e;
  try {
    e = await (engines ??= openEngines());
  } catch {
    engines = undefined;
    throw Error(unavailable);
  }
  signal?.throwIfAborted();
  const records = new Uint8Array(recordBytes * rows.length);
  if (e.lanes.length) {
    const share = e.lanes.map(() => []);
    rows.forEach((_, i) => share[i % share.length].push(i));
    let parts;
    try {
      parts = await Promise.all(
        share.map((indices, l) => {
          if (!indices.length) return null;
          const packed = new Float64Array(9 * indices.length);
          indices.forEach((i, j) => packed.set(rows[i], 9 * j));
          return e.lanes[l].run(packed);
        }),
      );
    } catch {
      for (const lane of e.lanes) lane.close();
      engines = undefined;
      throw Error(unavailable);
    }
    signal?.throwIfAborted();
    share.forEach((indices, l) =>
      indices.forEach((i, j) => records.set(parts[l].subarray(j * recordBytes, (j + 1) * recordBytes), i * recordBytes)),
    );
  } else
    for (let i = 0; i < rows.length; i++) {
      if (i) {
        // Between two planets the worker answers its messages, so a superseded request stops here.
        await pause();
        signal?.throwIfAborted();
      }
      e.local(rows[i], records, i * recordBytes);
    }
  return records;
}

// Graphics-card mode (gpu-profiles.mjs): the corrections of ordinary and cold planets run on the card, an engine here
// prepares and finishes them, and the planets the card does not take or does not settle go to the engines above.
// ``cardListener`` is told once which card works, or why none does.
let cardLoad = null,
  cardListener = null,
  cardTold = null;
export const CARD_BATCH = 1024; // planets asked for at once in this mode: the card answers no sooner for fewer
const CARD_LEAST = 24; // fewer planets than this are quicker on the engines
// Whether a batch of this many planets goes to the card, for the page's panel: a small one is quicker on the engines,
// and so is every batch once the card has been found unusable.
export const takesCard = (planets) => planets >= CARD_LEAST && cardTold?.available !== false;
export function onProfileCard(listener) {
  cardListener = listener;
  if (cardTold) listener(cardTold);
}
function tellCard(status) {
  cardTold = status;
  cardListener?.(status);
}
// The mode was switched off: the card's memory (about 150 MB for a thousand planets) is given back.
export function closeProfileCard() {
  cardLoad?.then((card) => card.close?.());
  cardLoad = cardTold = null;
}
async function profileCard() {
  cardLoad ??= (async () => {
    try {
      const model = await profileModel();
      return await openGpuProfiles(await openProfileExports(model), model.data);
    } catch (error) {
      return { unavailable: error.message || 'The graphics card could not be used.' };
    }
  })();
  const card = await cardLoad;
  if (card.unavailable || card.lost) {
    // A device lost since (sleep, a restarted driver) is opened again by the next request.
    if (card.lost) cardLoad = null;
    tellCard({ available: false, reason: card.unavailable || card.lost });
    return null;
  }
  if (cardTold?.name !== card.name) tellCard({ available: true, name: card.name });
  return card;
}

export async function fetchFields(rows, signal, onCard = false) {
  if (onCard && rows.length >= CARD_LEAST) {
    const card = await profileCard();
    signal?.throwIfAborted();
    if (card) {
      let solved;
      try {
        solved = await card.solve(rows, { alive: () => !signal?.aborted });
      } catch (error) {
        // The card failed: the engines compute these planets, and the next request opens the card again.
        cardLoad = null;
        tellCard({ available: false, reason: error.message || 'The graphics card failed.' });
      }
      signal?.throwIfAborted();
      if (solved) {
        if (solved.left.length) {
          const rest = await engineRecords(
            solved.left.map((i) => rows[i]),
            signal,
          );
          solved.left.forEach((i, j) =>
            solved.records.set(rest.subarray(j * recordBytes, (j + 1) * recordBytes), i * recordBytes),
          );
        }
        return unpackFields(solved.records.buffer, rows);
      }
    }
  }
  return unpackFields((await engineRecords(rows, signal)).buffer, rows);
}

function coordinates(p, mode) {
  const g = p.structure;
  return mode.inverse
    ? { x: p.values.r, scale: mode.radiusFraction ? g.surface : 1 }
    : { x: p.m, scale: mode.massFraction ? g.mass : 1 };
}
function ordinate(p, mode) {
  if (mode.field !== 'r') return { y: p.values[mode.field], scale: 1 };
  if (mode.inverse) return { y: p.m, scale: mode.massFraction ? p.structure.mass : 1 };
  return { y: p.values.r, scale: mode.radiusFraction ? p.structure.surface : 1 };
}

export function planetCurves(p, mode) {
  const h = coordinates(p, mode);
  const x = h.scale === 1 ? h.x : Float64Array.from(h.x, (v) => v / h.scale);
  const curves = {};
  for (const field of fieldNames) {
    const v = ordinate(p, { ...mode, field });
    curves[field] = {
      x: field === 'tau' ? x.subarray(500) : x,
      y: v.scale === 1 ? v.y : Float64Array.from(v.y, (value) => value / v.scale),
      structure: p.structure,
    };
  }
  return curves;
}

function domain(p, mode, start) {
  const h = coordinates(p, mode);
  return {
    ...h,
    left: h.x[start] / h.scale,
    right: h.x[999] / h.scale,
    boundary: h.x[499] / h.scale,
    core: (mode.inverse ? p.structure.coreRadius : p.structure.core * p.structure.mass) / h.scale,
  };
}
function shellAt(d, x, start, slot) {
  if (x < d.left || x > d.right) return false;
  const at =
    x === d.left
      ? d.x[start]
      : x === d.right
        ? d.x[999]
        : Math.max(d.x[start], Math.min(d.x[999], x * d.scale));
  return bracket(d.x, at, start, slot);
}
export function fieldValueAt(p, mode, x) {
  const start = first(mode.field),
    slot = {};
  if (!shellAt(domain(p, mode, start), x, start, slot)) return NaN;
  const v = ordinate(p, mode);
  return valueAtShell(v.y, start, slot) / v.scale;
}

function cumulative(values, weights) {
  const indices = Uint32Array.from(values, (_, i) => i).sort((a, b) => values[a] - values[b]);
  const x = Float64Array.from(indices, (i) => values[i]),
    w = new Float64Array(x.length + 1);
  for (let i = 0; i < x.length; i++) w[i + 1] = w[i] + weights[indices[i]];
  return { x, w };
}
export function fieldSupportAt(s, x) {
  const added = upper(s.starts.x, x);
  let ended = upper(s.ends.x, x);
  while (ended && s.ends.x[ended - 1] === x) ended--;
  return {
    count: added - ended,
    share: Math.max(0, Math.min(1, (s.starts.w[added] - s.ends.w[ended]) / s.total)),
  };
}

function sharedGrid(domains, support, mode) {
  const n = domains.length;
  const lo = support.starts.x[0],
    hi = support.ends.x.at(-1),
    knots = new Set([lo, hi]);
  const add = (x) => {
    if (x >= lo && x <= hi) knots.add(x);
  };
  for (let k = 0; k <= 160; k++) {
    const t = k / 160;
    add(lo + (hi - lo) * t);
    add(lo + (hi - lo) * t * t * t);
  }
  // Keep interface steps and near-transit gradients visible, including on an
  // absolute axis where different planets finish at different coordinates.
  const sorted = [...domains].sort((a, b) => a.right - b.right);
  const representatives = Math.min(n, 17);
  for (let k = 0; k < representatives; k++) {
    const e = sorted[Math.round((k * (n - 1)) / Math.max(1, representatives - 1))];
    for (const bound of [e.left, e.core, e.boundary, e.right]) {
      add(bound);
      add(bound + 4 * Number.EPSILON * Math.max(1, Math.abs(bound)));
    }
    for (let j = 0; j <= 64; j++) add(e.right - (e.right - e.left) * 10 ** (-j / 8));
  }
  if (!mode.inverse && mode.massFraction) for (let j = 0; j <= 120; j++) add(1 - 10 ** (-j / 8));
  // Cover islands of support on both sides of a physical gap.
  const byStart = [...domains].sort((a, b) => a.left - b.left);
  let previous = byStart[0].right;
  for (const e of byStart) {
    if (e.left > previous) {
      add(previous);
      add((previous + e.left) / 2);
      add(e.left);
    }
    previous = Math.max(previous, e.right);
  }
  return Float64Array.from(knots).sort();
}

// shellAt for coordinates asked in ascending order: the shell found for a planet at the coordinate before is where
// the search for the next one starts, in place of a search through all its shells. ``low`` and ``high`` hold that
// place for the solid part and for the envelope of each planet.
function shellFrom(d, x, start, slot, i, low, high) {
  if (x < d.left || x > d.right) return false;
  const xs = d.x,
    at = x === d.left ? xs[start] : x === d.right ? xs[999] : Math.max(xs[start], Math.min(xs[999], x * d.scale));
  if (at < xs[start] || at > xs[999]) return false;
  let left, right;
  if (at === xs[start]) left = right = start;
  else if (at === xs[999]) left = right = 999;
  else {
    const solid = start === 0 && at <= xs[499],
      from = solid ? start : Math.max(start, 500),
      stop = solid ? 500 : 1000;
    let c = Math.max(from, solid ? low[i] : high[i]);
    while (c < stop && xs[c] <= at) c++;
    if (solid) low[i] = c;
    else high[i] = c;
    right = c;
    if (right === stop) left = right = stop - 1;
    else {
      left = Math.max(from, right - 1);
      if (xs[right] === xs[left]) left = right;
    }
  }
  slot.left = left;
  slot.right = right;
  slot.t = left === right ? 0 : (at - xs[left]) / (xs[right] - xs[left]);
  return true;
}

// The planets present at a coordinate in ascending order of their values, planets of equal value by their number:
// the order a stable sort of the planets by value gives. From one coordinate to the next a field changes little, so
// the order of the coordinate before is nearly the new one; it is repaired by insertion instead of sorted afresh.
// ``order``: the present planets by number; ``trace.order`` and ``trace.count``: the order before, replaced.
function sortFromBefore(trace, values, order, present, count) {
  const sorted = trace.order;
  // Planets that left are dropped; those that came are appended and find their place below.
  let kept = 0;
  for (let j = 0; j < trace.count; j++) {
    const i = sorted[j];
    if (present[i] === 1) {
      sorted[kept++] = i;
      present[i] = 2;
    }
  }
  if (kept < count) for (let j = 0; j < count; j++) if (present[order[j]] === 1) sorted[kept++] = order[j];
  for (let j = 0; j < count; j++) present[order[j]] = 1;
  trace.count = count;
  // More shifts than a fresh sort costs: the order has changed too much (it never does for smooth fields).
  let budget = 24 * count + 1024;
  for (let j = 1; j < count; j++) {
    const i = sorted[j],
      v = values[i];
    let q = j - 1;
    while (q >= 0) {
      const o = sorted[q],
        u = values[o];
      if (u > v || (u === v && o > i)) sorted[q + 1] = o;
      else break;
      q--;
    }
    sorted[q + 1] = i;
    budget -= j - 1 - q;
    if (budget < 0) {
      sorted.set(order.subarray(0, count));
      sorted.subarray(0, count).sort((a, b) => values[a] - values[b]);
      return;
    }
  }
}

// The five whole-planet fields share a native coordinate search, grid and
// support weights. Optical depth has its own 500-node atmospheric domain.
async function summarizeGrid(rows, mode, keys, checkpoint) {
  const n = rows.length,
    start = first(keys[0]);
  const weights = Float64Array.from(rows, (row) => row.w);
  const domains = rows.map((row) => domain(row.p, mode, start));
  const total = weights.reduce((sum, w) => sum + w, 0);
  const support = {
    starts: cumulative(
      domains.map((d) => d.left),
      weights,
    ),
    ends: cumulative(
      domains.map((d) => d.right),
      weights,
    ),
    total,
  };
  const x = sharedGrid(domains, support, mode);
  const traces = keys.map((field) => ({
    field,
    ordinates: rows.map((row) => ordinate(row.p, { ...mode, field })),
    values: new Float64Array(n),
    columns: profileColumns(x.length),
  }));
  // Coordinates are taken by blocks. Within a block every planet is walked through the coordinates in turn (its
  // shells and its fields are read in a row), then every coordinate is summarized from the block's values. Visiting
  // all the planets at each coordinate instead made the processor fetch a few scattered numbers of each planet
  // thousands of times.
  const BLOCK = 64,
    order = new Uint32Array(n),
    present = new Uint8Array(BLOCK * n),
    // where the search of each planet's shells stands, below and above its interface
    low = new Uint32Array(n),
    high = new Uint32Array(n),
    slot = {};
  for (const trace of traces) {
    trace.order = new Uint32Array(n); // the planets at the coordinate before, by value
    trace.count = 0;
    trace.block = new Float64Array(BLOCK * n);
  }
  const blocks = traces.map((trace) => trace.block),
    ys = traces.map((trace) => trace.ordinates.map((v) => v.y)),
    scales = traces.map((trace) => Float64Array.from(trace.ordinates, (v) => v.scale));
  for (let first = 0; first < x.length; first += BLOCK) {
    const size = Math.min(BLOCK, x.length - first);
    for (let i = 0; i < n; i++) {
      const d = domains[i];
      for (let j = 0; j < size; j++) {
        const at = j * n + i;
        if (!shellFrom(d, x[first + j], start, slot, i, low, high)) {
          present[at] = 0;
          continue;
        }
        present[at] = 1;
        const { left, right, t } = slot;
        for (let q = 0; q < blocks.length; q++) {
          const y = ys[q][i],
            v = y[left - start];
          blocks[q][at] = (v + t * (y[right - start] - v)) / scales[q][i];
        }
      }
    }
    for (let j = 0; j < size; j++) {
      const k = first + j;
      if (k % 16 === 0) await checkpoint(k, x.length, start === 0 ? 'interior' : 'atmosphere');
      const here = present.subarray(j * n, (j + 1) * n);
      let count = 0,
        weight = 0;
      for (let i = 0; i < n; i++) {
        if (!here[i]) continue;
        order[count++] = i;
        weight += weights[i];
      }
      for (const trace of traces) {
        const { columns } = trace;
        if (!count) {
          for (const col of Object.values(columns)) col[k] = NaN;
          trace.count = 0;
          continue;
        }
        const values = trace.block.subarray(j * n, (j + 1) * n);
        sortFromBefore(trace, values, order, here, count);
        storeColumn(columns, k, weightedProfileColumn(trace.order.subarray(0, count), weights, weight, values));
      }
    }
  }
  const result = {};
  for (const { field, columns, values, ordinates } of traces) {
    for (let i = 0; i < n; i++) {
      order[i] = i;
      values[i] = ordinates[i].y.at(-1) / ordinates[i].scale;
    }
    order.sort((a, b) => values[a] - values[b]);
    result[field] = {
      x,
      ...columns,
      surface: weightedProfileColumn(order, weights, total, values),
      fieldSupport: support,
      draws: n,
    };
  }
  return result;
}

export async function summarizeFields(population, mode, checkpoint = () => {}) {
  const rows = population.filter((row) => row.p?.structure && row.w > 0);
  if (!rows.length) return {};
  const body = await summarizeGrid(
    rows,
    mode,
    fieldNames.filter((k) => k !== 'tau'),
    checkpoint,
  );
  const envelope = await summarizeGrid(rows, mode, ['tau'], checkpoint);
  return { ...body, ...envelope };
}
