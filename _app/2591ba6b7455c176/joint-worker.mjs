// Fetch full native structures once per posterior draw, independently of display units.
import {
  fetchFields,
  planetCurves,
  portraitProfile,
  fieldValueAt,
  summarizeFields,
  axesKey,
  jointKey,
  profileLanes,
  onProfileCard,
  closeProfileCard,
  takesCard,
  CARD_BATCH,
} from './joint-fields.mjs';
import { containsPosition, HOST } from './posterior.mjs';
import { layerRecord, massDepth } from './profile-coordinates.mjs';

const firstBudget = 512,
  autoBudget = 2048,
  maxBudget = 4096,
  // planets asked for at once: four for each engine of the pool, so that every engine has work
  batchSize = Math.max(16, 4 * profileLanes());
const stale = Symbol('superseded');
const pause = () => new Promise((resolve) => setTimeout(resolve, 0));
let run = null,
  ready = false,
  view = null,
  dragging = false,
  mode = null,
  card = false; // graphics-card mode: the corrections of the profile model run on the card
onProfileCard((status) => self.postMessage({ type: 'card', ...status }));
let cache = new Map(),
  sequence = 0,
  scopes = {},
  planet = null,
  planetJob = null;
const currentView = () => !!(view?.brush || view?.filters.length);
const send = (type, data) => self.postMessage({ type, id: run, ...data });
const alive = (c) => run === c.run && scopes[c.scope] === c;
const scope = (name) => ({
  run,
  scope: name,
  revision: name === 'base' ? 0 : view.revision,
  token: ++sequence,
  rows: new Map(),
  projections: new Map(),
  budget: 0,
  waiting: false,
  job: null,
  pending: null,
  work: null,
  bands: null,
  drawVersion: 0,
  total: 0,
  exact: false,
  error: null,
});
function discard(c) {
  c?.job?.abort();
  if (c) c.drawVersion++;
}
function wanted(c) {
  return c && ready && alive(c) && (c.scope === 'base' || (currentView() && !dragging));
}
function report(c) {
  if (alive(c)) send('progress', { ...state(c), ...(c.work ?? c.bands ?? { phase: 'idle' }) });
}
function ask(c, manual = false) {
  if (!wanted(c) || c.waiting || c.job || c.pending || c.exact || c.error) return;
  if (c.budget >= (manual ? maxBudget : autoBudget)) return;
  c.waiting = true;
  const budget = c.budget ? 2 * c.budget : firstBudget;
  c.work = { phase: 'draws', target: budget };
  report(c);
  send('need', {
    scope: c.scope,
    token: c.token,
    revision: c.revision,
    view: c.scope === 'selected' ? view : null,
    base: firstBudget,
    previous: c.budget,
    budget,
  });
}
function state(c) {
  return {
    scope: c.scope,
    token: c.token,
    revision: c.revision,
    budget: c.budget,
    total: c.total,
    exact: c.exact,
    more: !c.exact && c.budget >= autoBudget && c.budget < maxBudget,
    error: c.error,
  };
}
function prune() {
  // Retain the displayed full/selected populations and any in-flight stage.
  const keep = new Set(planet == null ? [] : [planet.id]);
  for (const c of Object.values(scopes)) {
    if (!c) continue;
    for (const key of c.rows.keys()) keep.add(key);
    if (c.pending) for (const key of c.pending.ids) keep.add(key);
  }
  for (const key of cache.keys()) if (!keep.has(key)) cache.delete(key);
}
const matches = (entry) => {
  const hit = (a) => {
    const j = a.member === HOST ? entry.host : a.member == null ? entry.joint : entry.peers?.[a.member];
    return !!j && containsPosition(a, j[a.x], a.y === null ? null : j[a.y]);
  };
  return view.filters.every((f) => hit(f.area) !== f.exclude) && (!view.brush || hit(view.brush));
};
async function display(c, preview = false) {
  if (!alive(c) || !mode) return;
  const revision = preview ? view.revision : c.revision;
  const key = axesKey(mode),
    target = mode,
    version = ++c.drawVersion;
  const valid = () =>
    alive(c) &&
    key === axesKey(mode) &&
    version === c.drawVersion &&
    (!preview || view.revision === revision);
  const source = preview ? scopes.base : c;
  const cacheKey = [key, preview, source.budget].join('/');
  if (c.projections.has(cacheKey)) {
    c.bands = null;
    send('display', { ...state(c), ...c.projections.get(cacheKey) });
    report(c);
    return;
  }
  const bands = { phase: 'bands', preview, target: source.exact ? source.total : source.budget };
  c.bands = bands;
  report(c);
  const rows = [];
  let total = 0,
    outside = 0,
    failed = 0;
  for (const [id, entry] of source.rows) {
    if (preview && !matches(entry)) continue;
    const p = cache.get(id);
    if (!p) continue;
    total += entry.w;
    if (p.issue === 'outside') outside += entry.w;
    else if (p.issue) failed += entry.w;
    else rows.push({ id, w: entry.w, p });
  }
  let slice = performance.now(),
    lastReport = slice;
  try {
    const fields = await summarizeFields(rows, target, async (done, count, grid) => {
      if (!valid()) throw stale;
      const now = performance.now();
      if (grid !== bands.grid || now - lastReport >= 80) {
        Object.assign(bands, { done, count, grid });
        report(c);
        lastReport = now;
      }
      if (now - slice > 12) {
        await pause();
        slice = performance.now();
      }
      if (!valid()) throw stale;
    });
    if (!valid()) return;
    const packet = {
      revision,
      key,
      preview,
      fields,
      structures: rows.map(({ id, w, p }) => layerRecord(p.structure, id, w)),
      outsideWeight: total ? outside / total : 0,
      failedWeight: total ? failed / total : 0,
    };
    c.projections.set(cacheKey, packet);
    if (c.projections.size > 3) c.projections.delete(c.projections.keys().next().value);
    send('display', { ...state(c), ...packet });
  } catch (e) {
    if (e !== stale && valid()) send('failure', { ...state(c), error: e.message });
  } finally {
    if (c.bands === bands) {
      c.bands = null;
      report(c);
    }
  }
}
function redraw() {
  if (!mode) return;
  if (scopes.base?.budget) display(scopes.base);
  if (scopes.selected) {
    if (scopes.selected.budget) display(scopes.selected);
    else if (scopes.base?.budget) display(scopes.selected, true);
  }
  if (planet) sendPlanet();
}
function activate() {
  if (!ready || !mode) return;
  if (!scopes.base) scopes.base = scope('base');
  if (currentView() && !scopes.selected) scopes.selected = scope('selected');
  for (const c of [scopes.selected, scopes.base]) {
    if (!wanted(c)) continue;
    if (c.pending) process(c);
    else ask(c);
  }
}
// Show a real, positive-weight draw as soon as the first profile batch arrives.
// The example does not select a point or change the user's posterior filters.
function offerExample(c, sample, indices) {
  if (c.scope !== 'base' || c.exampleReady) return;
  let i = indices.find((j) => sample.weights[j] > 0 && cache.get(sample.ids[j])?.structure);
  if (i === undefined && c.exampleId == null) i = indices.find((j) => sample.weights[j] > 0);
  if (i === undefined) return;
  const drawId = sample.ids[i], portrait = portraitProfile(cache.get(drawId));
  c.exampleId = drawId;
  c.exampleReady = !!portrait;
  send('portrait-example', {
    drawId,
    coordinates: sample.coordinates.slice(i * 7, i * 7 + 7),
    starTemperature: sample.host?.[6 * i + 2],
    portrait,
  });
}
async function process(c) {
  if (!wanted(c) || c.job || !c.pending) return;
  const sample = c.pending,
    controller = new AbortController();
  c.job = controller;
  try {
    const indices = [];
    for (let i = 0; i < sample.ids.length; i++) if (!cache.has(sample.ids[i])) indices.push(i);
    if (c.scope === 'base' && !c.exampleReady) offerExample(c, sample, Array.from(sample.ids.keys()));
    const size = card ? CARD_BATCH : batchSize;
    c.work = {
      phase: 'evaluate',
      done: 0,
      count: indices.length,
      target: sample.exact ? sample.count : sample.budget,
      // who computes the batch in hand, for the page's panel
      card: card && takesCard(Math.min(indices.length, size)),
    };
    if (indices.length) report(c);
    for (let at = 0; at < indices.length; at += size) {
      if (!wanted(c)) throw stale;
      const batch = indices.slice(at, at + size).filter((i) => !cache.has(sample.ids[i]));
      if (batch.length) {
        const raw = batch.map((i) => sample.inputs.subarray(9 * i, 9 * i + 9));
        if (c.work.card !== (card && takesCard(raw.length))) {
          c.work.card = !c.work.card;
          report(c);
        }
        const out = await fetchFields(raw, controller.signal, card);
        if (!alive(c)) throw stale;
        batch.forEach((i, j) => cache.set(sample.ids[i], out[j]));
        offerExample(c, sample, batch);
      }
      c.work.done = Math.min(at + size, indices.length);
      report(c);
    }
    if (!alive(c)) throw stale;
    if (sample.exact) c.rows.clear();
    for (let i = 0; i < sample.ids.length; i++) {
      const id = sample.ids[i];
      const weight = sample.exact
        ? sample.weights[i]
        : (sample.weights[i] * sample.draws) / sample.totalWeight;
      const entry = c.rows.get(id);
      if (entry) entry.w += weight;
      else {
        const peers = sample.peers
          ? Object.fromEntries(
              Object.entries(sample.peers).map(([k, a]) => [k, a.slice(7 * i, 7 * i + 7)]),
            )
          : null;
        c.rows.set(id, {
          w: weight,
          joint: sample.coordinates.slice(7 * i, 7 * i + 7),
          peers,
          host: sample.host?.subarray(6 * i, 6 * i + 6),
        });
      }
    }
    c.budget = sample.budget;
    c.projections.clear();
    c.exact = sample.exact;
    c.total = sample.count;
    c.pending = null;
    c.work = null;
    await display(c);
    if (c.scope === 'base' && scopes.selected && !scopes.selected.budget) display(scopes.selected, true);
    prune();
  } catch (e) {
    if (e !== stale && e.name !== 'AbortError' && alive(c)) {
      c.error = e.message;
      send('failure', { ...state(c), error: e.message });
    }
  } finally {
    if (c.job === controller) {
      c.job = null;
      c.work = null;
    }
    if (alive(c) && !c.error) {
      if (c.pending && wanted(c)) process(c);
      else ask(c);
    }
    report(c);
  }
}
function sendPlanet() {
  if (!planet || !mode) return;
  const cached = cache.get(planet.id);
  if (!cached) return;
  const error =
    cached.issue === 'outside'
      ? 'Outside the interior profile model’s input range.'
      : cached.issue
        ? 'No physical interior profile for this draw.'
        : null;
  send('planet', {
    drawId: planet.id,
    key: axesKey(mode),
    error,
    curves: error ? null : planetCurves(cached, mode),
    portrait: portraitProfile(cached),
  });
}
async function inspect(m) {
  planetJob?.abort();
  planetJob = null;
  planet = m.drawId == null ? null : { id: m.drawId };
  if (!planet) return;
  if (cache.has(m.drawId)) {
    if (m.displayedKey !== axesKey(mode)) sendPlanet();
    return;
  }
  if (!m.inputs) {
    send('replay', { drawId: m.drawId });
    return;
  }
  const current = planet,
    controller = new AbortController();
  planetJob = controller;
  try {
    const [p] = await fetchFields([m.inputs], controller.signal);
    if (planet !== current) return;
    cache.set(planet.id, p);
    sendPlanet();
    prune();
  } catch (e) {
    if (planet === current && e.name !== 'AbortError')
      send('planet', { drawId: planet.id, key: axesKey(mode), error: e.message });
  }
}
function pick(m) {
  if (!mode || m.key !== jointKey(mode) || (m.scope === 'selected' && m.revision !== view.revision))
    return;
  const c = scopes[m.scope];
  if (!c) return;
  const data = (id) => c.rows.get(id) ?? scopes.base?.rows.get(id);
  let drawId = m.drawId,
    value;
  if (drawId == null) {
    let best = Infinity;
    for (const id of m.ids) {
      const p = cache.get(id);
      if (!p?.structure || !data(id)) continue;
      const v = fieldValueAt(p, mode, m.x);
      if (!Number.isFinite(v)) continue;
      const delta = m.logY
        ? Math.abs(Math.log(v / m.y))
        : m.log && mode.inverse && mode.field === 'r'
          ? Math.abs(massDepth(v) - massDepth(m.y))
          : Math.abs(v - m.y);
      if (delta < best || (delta === best && id < drawId)) {
        drawId = id;
        value = v;
        best = delta;
      }
    }
  }
  const entry = data(drawId),
    p = cache.get(drawId);
  if (!entry || !p?.structure) {
    send('pick', { token: m.token, error: 'No sampled profile reaches that point.' });
    return;
  }
  send('pick', {
    token: m.token,
    drawId,
    coordinates: entry.joint,
    value,
    curves: planetCurves(p, mode),
    portrait: portraitProfile(p),
    key: axesKey(mode),
  });
}
self.onmessage = ({ data: m }) => {
  if (m.type === 'reset') {
    Object.values(scopes).forEach(discard);
    planetJob?.abort();
    planet = null;
    planetJob = null;
    run = m.id;
    view = m.view;
    ready = false;
    cache = new Map();
    scopes = {};
    mode = m.mode ?? null;
    if (card && !m.card) closeProfileCard();
    card = !!m.card;
    dragging = false;
    return;
  }
  if (run == null || m.id !== run) return;
  if (m.type === 'mode') {
    const changedAxes = !mode || axesKey(mode) !== axesKey(m.mode);
    mode = m.mode;
    if (changedAxes) redraw();
    activate();
  } else if (m.type === 'ready') {
    ready = true;
    activate();
  } else if (m.type === 'view') {
    const changed = m.view.revision !== view.revision;
    view = m.view;
    dragging = m.dragging;
    if (changed || !currentView()) {
      discard(scopes.selected);
      scopes.selected = currentView() ? scope('selected') : null;
      prune();
    }
    if (scopes.selected && !scopes.selected.budget && scopes.base?.budget)
      display(scopes.selected, true);
    activate();
  } else if (m.type === 'sample') {
    const c = scopes[m.scope];
    if (!c || m.token !== c.token) return;
    c.waiting = false;
    if (m.error) {
      c.work = null;
      c.error = m.error;
      send('failure', state(c));
      report(c);
      return;
    }
    c.pending = m.sample;
    process(c);
  } else if (m.type === 'planet') inspect(m);
  else if (m.type === 'pick') pick(m);
  else if (m.type === 'more' || m.type === 'retry') {
    const c = scopes[m.scope];
    if (!c) return;
    c.error = null;
    if (c.pending) process(c);
    else ask(c, true);
  }
};
