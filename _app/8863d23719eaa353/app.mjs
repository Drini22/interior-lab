import { FollowWait } from './follow-wait.mjs';
import { SystemView, wholeSystems, planetFields, starFields, measurements } from './system-view.mjs';
import { fields, fromCase, parameters, temperature, validate } from './measurements.mjs';
import { HOST, Posterior, variables, valueText, number, selectedRows } from './posterior.mjs';
import { hostFields, systemBudgets } from './system-posterior.mjs';
import { CpuActivity } from './activity.mjs';
import { setupMethod } from './method.mjs';
import { OriginalComparison } from './original.mjs';
import { showSolarObservations } from './solar-observations.mjs';
import { InteriorProfiles } from './profile-view.mjs';
import { MeasurementSlider } from './measurement-slider.mjs';
import { OrbitMap } from './orbit-map.mjs';
import { followPage } from './side-column.mjs';
import { summarizeIndexed } from './parallel-summary.mjs';
import { hostForDraw, hostForRows, retainedHostWeights, singleSystemSummary } from './single-hosts.mjs';
const $ = (id) => document.getElementById(id);
const text = (id, value) => {
  $(id).textContent = value;
};
const emptyDisplay = {
  data: null,
  lookup: null,
  cloudIds: null,
  baseSummary: null,
  displayedRun: null,
  finalSnapshot: false,
  displayedStars: 0,
  lastQuery: null,
  resolved: null,
  cloudSelection: null,
  singleHosts: null,
};
const state = {
  ...emptyDisplay,
  catalogue: null,
  base: null,
  v: null,
  budget: 'explore',
  id: 0,
  filters: [],
  brush: null,
  inspection: null,
  revision: 0,
};
let plot;
let worker,
  timer,
  displayFrame,
  retriedSampler = false,
  restartTimer = null, // a sampler that could not run is replaced when this fires
  openAsNew = false;
let projection = 0,
  presets,
  formDraft,
  inputsValid = false;
const activity = new CpuActivity();
const overview = new SystemView(focusMember, setBrush, inspect);
const comparison = new OriginalComparison(overview, activity);
const orbitMap = new OrbitMap(
  (key) => {
    if (overview.planetCells.has(key)) focusMember(key);
    else if (overview.system.scenario)
      showSolarObservations(presets.get(overview.system.id), key, state.catalogue.constants);
  },
  () => {
    openForm(false);
    $('field-star_mass').focus();
  },
);
const profileId = () => (overview.joint ? state.id + '@' + projection : state.id);
const profiles = new InteriorProfiles(
  (message) => {
    if (!overview.joint) worker?.postMessage(message);
    else if (message.id === profileId())
      worker?.postMessage({ ...message, id: state.id, context: message.id, member: plot?.member });
  },
  inspectFromProfile,
  (p) => activity.profiles(p),
);
const customSystems = new Map();
const customOriginals = new Map();
const measurementSliders = new Map();
let customSequence = 0;
let pendingRun = null,
  lastLaunch = -Infinity;
// While a measurement knob moves, the posterior follows it. One run is in flight at a time; its picture is shown although a
// newer value already waits, and that value is launched as soon as the picture is on screen. Slower work (the chosen budget,
// interior profiles, the planet, the prior and the comparison) starts when the knob has rested or is released.
const SETTLE_MS = 200, // rest of a knob before the full run
  PATIENT_MS = 400, // the full run after the knob has rested shows what it has when it is not complete by then
  STALL_MS = 1500, // a run with no picture by then no longer holds back the next value
  RESTART_MS = 1000, // a sampler that could not run is replaced after this pause
  FOLLOW_MS = 70; // the length a run of several planets is given while a knob moves
// Graphics-card mode: a switch of the activity panel, offered when the sampling worker finds a WebGPU adapter. The
// processor's workers stay the reference; with the switch on, sampling runs on the card (gpu-sampler.mjs).
const GPU_KEY = 'interior-lab-gpu';
const graphics = { available: false, wanted: false, name: '', reason: 'Checking for WebGPU…', failure: '', profiles: null };
try {
  graphics.wanted = localStorage.getItem(GPU_KEY) === 'on';
} catch {}
const onCard = () => graphics.available && graphics.wanted;
function showGraphics() {
  const control = $('gpu-switch');
  control.disabled = !graphics.available;
  control.checked = onCard();
  text(
    'gpu-description',
    !graphics.available
      ? 'Not available. ' + graphics.reason
      : onCard()
        ? (graphics.profiles?.available === false
            ? 'Sampling on ' + graphics.name + '; the profiles stay on the processor (' + graphics.profiles.reason + ').'
            : 'Sampling and interior profiles on ' + graphics.name + '.') +
          ' Its numbers are those of the processor to about five digits, not bit for bit.' +
          ' While a knob of a single planet moves, the processor follows it: it is back sooner than a card.'
        : graphics.failure
          ? 'Switched off, the processor took over: ' + graphics.failure
          : 'Off. Available: ' + graphics.name + '.',
  );
  activity.mode(onCard());
  profiles.card = onCard();
}
profiles.onCard = (status) => {
  graphics.profiles = status;
  showGraphics();
};
function graphicsStatus(status) {
  const was = onCard();
  // The card failed during a run: the workers finished it, and the mode is off until it is switched on again.
  if (status.failed) {
    graphics.wanted = false;
    graphics.failure = status.reason ?? 'the graphics card failed';
  }
  graphics.available = status.available;
  graphics.name = status.name ?? graphics.name;
  graphics.reason = status.reason ?? '';
  showGraphics();
  // The card became available with the switch remembered on: the posterior on screen is sampled again on the card.
  if (!was && onCard() && state.v) changed(true);
}
// How long a run that follows a knob of one planet is given to be complete, measured on this machine.
const follow = new FollowWait();
let live = false,
  settleTimer = null,
  flight = null,
  held = null,
  heldTimer = null,
  systemRate = 0; // shared stars per millisecond of the last run of several planets
// Several planets share their stars and have no first picture before the last star: while a knob moves, a run takes as
// many stars as the last one made in FOLLOW_MS, between an eighth of the Explore budget and all of it.
const followStars = () =>
  Math.max(1024, Math.min(systemBudgets.explore, 128 * Math.round((systemRate * FOLLOW_MS) / 128) || 1024));
let priorJob = null,
  lastPrior = null, // the prior last sampled for this system, with the axes it was binned on
  stellarInputs;
// A histogram of equal bins on one pair of limits, put on another: each bin's weight spread evenly over its width.
function rebinned(values, [lo0, hi0], [lo1, hi1]) {
  const n = values.length,
    out = new Float64Array(n),
    w0 = (hi0 - lo0) / n,
    w1 = (hi1 - lo1) / n;
  if (lo0 === lo1 && hi0 === hi1) return values;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (!(v > 0)) continue;
    const a = lo0 + i * w0,
      b = a + w0;
    const first = Math.max(0, Math.floor((a - lo1) / w1)),
      last = Math.min(n - 1, Math.floor((b - lo1) / w1));
    for (let k = first; k <= last; k++) {
      const overlap = Math.min(b, lo1 + (k + 1) * w1) - Math.max(a, lo1 + k * w1);
      if (overlap > 0) out[k] += (v * overlap) / w0;
    }
  }
  return out;
}
// The prior sampled before, on the axes of the posterior now shown: what stays on screen until the prior of this run is
// sampled. Null when it belongs to another system or other planets.
function keptPrior() {
  if (!lastPrior || lastPrior.system !== overview.system.id || !(overview.base?.hosts > 0)) return null;
  const members = {};
  for (const [key, summary] of Object.entries(overview.base.members)) {
    const hist = lastPrior.histograms.members[key],
      from = lastPrior.limits[key];
    if (!hist || !from || !summary.limits) return null;
    members[key] = hist.map((values, j) => rebinned(values, from[j], summary.limits[j]));
  }
  return { ...lastPrior.histograms, members };
}
const COUNT = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
function inputNumber(x) {
  return Number.isFinite(x) ? String(Number(x.toPrecision(9))) : '';
}
function node(tag, txt, cls) {
  const el = document.createElement(tag);
  if (txt !== undefined) el.textContent = txt;
  if (cls) el.className = cls;
  return el;
}
function axisOptions(id, names, initial, apply) {
  const group = $(id);
  const boxes = names.map((name, i) => {
    const label = node('label'),
      box = node('input');
    box.type = 'checkbox';
    box.checked = initial.includes(i);
    label.append(box, document.createTextNode(name));
    group.append(label);
    return box;
  });
  group.onchange = () => {
    const selected = boxes.flatMap((box, i) => (box.checked ? [i] : []));
    for (const box of boxes) box.disabled = box.checked && selected.length === 2;
    apply(selected);
  };
}
function initControls() {
  for (const f of fields.slice(0, 2)) {
    const block = node('div', undefined, 'measure');
    const head = node('div', undefined, 'measure-head'),
      label = node('label', f.label);
    label.htmlFor = 'v-' + f.key;
    head.append(label, node('span', f.unit, 'unit'));
    const updateValue = (key, value) => {
      state.v[key] = value;
      control.update(state.v[f.key], state.v[f.key + '_error']);
      changed();
    };
    const pair = node('div', undefined, 'measure-inputs');
    for (const [i, key] of [f.key, f.key + '_error'].entries()) {
      if (i) pair.append(node('span', '±'));
      const input = node('input');
      input.type = 'number';
      input.id = 'v-' + key;
      input.step = 'any';
      input.min = i ? 0 : f.lo;
      if (!i) input.max = f.hi;
      input.setAttribute('aria-label', f.label + (i ? ' uncertainty' : '') + ' (' + f.unit + ')');
      input.addEventListener('input', () => updateValue(key, input.valueAsNumber));
      pair.append(input);
    }
    const control = new MeasurementSlider(f, (key, value) => {
      $('v-' + key).value = inputNumber(value);
      updateValue(key, value);
    });
    measurementSliders.set(f.key, control);
    block.append(head, pair, control.root);
    $('planet-fields').append(block);
  }
  const groups = [
    ['Planet & orbit', fields.slice(0, 3)],
    ['Host star', fields.slice(3, 7)],
    ['Stellar abundances', fields.slice(7)],
  ];
  for (const [name, group] of groups) {
    const header = node('div', undefined, 'form-head');
    header.append(node('span', 'Quantity'), node('span', 'Value'), node('span', '1σ error'));
    $('all-fields').append(node('h3', name), header);
    for (const f of group) {
      const row = node('div', undefined, 'form-row');
      const label = node('label', f.label);
      label.htmlFor = 'field-' + f.key;
      label.append(node('small', f.unit));
      row.append(label);
      for (const [i, key] of [f.key, f.key + '_error'].entries()) {
        const input = node('input');
        input.id = 'field-' + key;
        input.type = 'number';
        input.step = 'any';
        input.required = true;
        if (i || f.lo !== undefined) input.min = i ? 0 : f.lo;
        if (!i && f.hi !== undefined) input.max = f.hi;
        input.setAttribute('aria-label', f.label + (i ? ' uncertainty' : '') + ' in ' + f.unit);
        row.append(input);
      }
      $('all-fields').append(row);
    }
  }
  axisOptions(
    'axis-options',
    variables.map((v) => v.name),
    overview.axes,
    (axes) => {
      overview.axes = axes;
      overview.layout();
    },
  );
  const host = overview.hostPlot;
  axisOptions(
    'host-axis-options',
    hostFields.map(([name]) => name),
    host.axes,
    (axes) => {
      host.axes = axes;
      overview.showHostMatrix(!host.compact);
    },
  );
  for (const [i, v] of variables.entries())
    $('range-planet').append(new Option(v.name + ' (' + v.unit + ')', i));
  hostFields.forEach(([name, unit], i) =>
    $('range-host').append(new Option(name + (unit ? ' (' + unit + ')' : ''), 'host-' + i)),
  );
}
function loadInputs() {
  for (const f of fields.slice(0, 2)) {
    for (const key of [f.key, f.key + '_error'])
      $('v-' + key).value = Number.isFinite(state.v[key]) ? Number(state.v[key].toPrecision(4)) : '';
    measurementSliders.get(f.key).update(state.v[f.key], state.v[f.key + '_error'], true);
  }
  $('star-preview').replaceChildren(
    ...fields.slice(2).map((f) => definition(f.label, number(state.v[f.key], 4) + ' ' + f.unit)),
  );
}
function definition(label, value) {
  const div = node('div');
  div.append(node('dt', label), node('dd', value));
  return div;
}
function matchesBase() {
  if (!state.base?.reference) return false;
  const base = fromCase(state.base);
  return fields.every((f) =>
    [f.key, f.key + '_error'].every(
      (k) => Math.abs(base[k] - state.v[k]) <= 1e-8 * Math.max(1, Math.abs(base[k])),
    ),
  );
}
function updateReference() {
  const comparable = matchesBase();
  $('reference').disabled = !comparable;
  const r = comparable && $('reference').checked ? state.base.reference.summary : null;
  plot.reference = r
    ? variables.map((v, i) => {
        const median = r[v.kind]?.[1];
        return i === 3 ? median + 2 : median;
      })
    : null;
  text(
    'reference-note',
    comparable
      ? state.base.reference.kind === 'planetic'
        ? 'Reference from the published plaNETic run for this case.'
        : 'Reference from the published plaNETic network on this planet alone.'
      : 'Stored comparisons are available at the original preset measurements.',
  );
  $('planetic-reference').hidden = !r;
}
function activate(config, key, reset = true) {
  const system = structuredClone(config);
  const member = system.members.find((p) => p.key === key) ?? system.members[0];
  inspect(null);
  overview.start(system, member.key);
  plot = overview.activePlot;
  if (reset) {
    state.filters = [];
    state.brush = null;
    state.revision++;
  }
  state.base =
    !overview.joint && presets.has(system.id)
      ? state.catalogue.cases.find((c) => c.id === member.key)
      : null;
  state.v = { ...system.host, ...member };
  $('solar-measurements').hidden = !system.scenario;
  $('solar-earth').hidden = !system.scenario;
  $('system').value = system.id;
  loadInputs();
  changed(true);
}
// A new nominal host rescales the planet values reported in Earth units at
// fixed transit depth and relative-mass proxy. Explicit planet edits take precedence.
function rescalePlanet(p, oldHost, host, original) {
  for (const [quantity, ratio] of [
    ['mass', (host.star_mass / oldHost.star_mass) ** (2 / 3)],
    ['radius', host.star_radius / oldHost.star_radius],
  ]) {
    if (ratio === 1) continue;
    for (const k of [quantity, quantity + '_error']) {
      if (Math.abs(original[k] - p[k]) <= 1e-8 * Math.max(1, Math.abs(original[k]))) p[k] *= ratio;
    }
  }
}
function focusMember(key) {
  if (!overview.joint || key === overview.focus || !overview.planetCells.has(key)) return;
  overview.setFocus(key);
  plot = overview.activePlot;
  projection++;
  state.v = { ...overview.system.host, ...overview.member };
  loadInputs();
  const temp = updateLabels();
  if (!inputsValid) return;
  inputWarning('', temp);
  if (pendingRun) {
    clearTimeout(timer);
    launch();
    return;
  }
  clearTimeout(displayFrame);
  activity.set(
    'filter',
    state.finalSnapshot
      ? { state: 'busy', label: 'Loading planet posterior', detail: state.v.name }
      : null,
  );
  Object.assign(state, emptyDisplay);
  $('plot-overlay').hidden = !!plot.base?.weight;
  text('plot-overlay', 'Loading ' + state.v.name + '…');
  profiles.reset('Updating planet profiles…');
  profiles.start(profileId(), currentView());
  worker.postMessage({
    type: 'system-focus',
    id: state.id,
    member: key,
    context: profileId(),
    view: currentView(),
  });
}
function selectionSource() {
  const areas = [...state.filters.map((f) => f.area), state.brush].filter(Boolean);
  return [
    ...new Set(
      areas.map((a) =>
        a.member === HOST
          ? 'host star'
          : (overview.planetCells.get(a.member)?.button.textContent ?? state.v.name),
      ),
    ),
  ].join(', ');
}
function loadSystem(id, member) {
  const system = presets.get(id) ?? customSystems.get(id);
  if (system) activate(system, member);
}
function writeFormFields(values, group) {
  for (const f of group)
    for (const key of [f.key, f.key + '_error']) $('field-' + key).value = inputNumber(values[key]);
}
function readFormFields(group) {
  return Object.fromEntries(
    group.flatMap((f) => [f.key, f.key + '_error'].map((k) => [k, $('field-' + k).valueAsNumber])),
  );
}
function formMember() {
  return formDraft.members[formDraft.focus];
}
function saveFormMember() {
  Object.assign(formMember(), readFormFields(planetFields));
  if (formDraft.members.length > 1) formMember().name = $('form-member-name').value.trim();
}
function renderFormMember() {
  const multi = formDraft.members.length > 1;
  for (const id of ['form-member-control', 'form-member-name-control', 'remove-system-planet'])
    $(id).hidden = !multi;
  $('form-member').replaceChildren(
    ...formDraft.members.map((p, i) => new Option(p.name || 'Planet ' + (i + 1), i)),
  );
  $('form-member').value = formDraft.focus;
  $('form-member-name').value = formMember().name || '';
  writeFormFields(formMember(), planetFields);
}
function copyToDraft() {
  formDraft.members = structuredClone(overview.system.members);
  formDraft.focus = formDraft.members.findIndex((p) => p.key === overview.focus);
  formDraft.originalHost = measurements(state.v, starFields);
  formDraft.originalMembers = structuredClone(formDraft.members);
  writeFormFields(state.v, starFields);
  renderFormMember();
}
function openForm(isNew) {
  openAsNew = isNew;
  formDraft = { members: [{ name: 'b' }], focus: 0, originalHost: null, originalMembers: [] };
  text('form-title', isNew ? 'Custom system' : 'Edit measurements');
  $('system-name').value = isNew ? '' : overview.system.name;
  $('copy-system').hidden = !isNew;
  text('copy-system', 'Copy observations from ' + overview.system.name);
  text(
    'form-note',
    'All companions share the host entries. Enter planet-specific mass and radius errors at the nominal host values.',
  );
  if (isNew) {
    writeFormFields({}, starFields);
    renderFormMember();
  } else copyToDraft();
  text('form-error', '');
  $('system-dialog').showModal();
  if (isNew) $('system-name').focus();
}
function customOption(id, name) {
  const option = Array.from($('system').options).find((o) => o.value === id) || new Option('', id);
  option.textContent = name;
  if (!option.parentNode) $('system').add(option);
}
function saveForm(e) {
  e.preventDefault();
  saveFormMember();
  const name = $('system-name').value.trim(),
    host = readFormFields(starFields);
  if (!name) {
    text('form-error', 'Enter a name for this system.');
    return;
  }
  const members = structuredClone(formDraft.members),
    multi = members.length > 1;
  if (
    multi &&
    (members.some((p) => !p.name) ||
      new Set(members.map((p) => p.name.toLowerCase())).size !== members.length)
  ) {
    text('form-error', 'Give each planet a distinct name.');
    return;
  }
  for (const [i, p] of members.entries()) {
    const prev = formDraft.originalMembers.find((m) => (p.key ? m.key === p.key : m.name === p.name));
    if (multi && prev && formDraft.originalHost) rescalePlanet(p, formDraft.originalHost, host, prev);
    const v = { ...host, ...p, name: multi ? p.name : name };
    try {
      const err = validate(v);
      if (err) throw Error(err);
      parameters(v, state.catalogue.constants);
    } catch (error) {
      formDraft.focus = i;
      renderFormMember();
      text('form-error', (multi ? p.name + ' · ' : '') + error.message);
      return;
    }
  }
  $('system-dialog').close();
  const current = overview.system;
  const sameMembers =
    !openAsNew &&
    members.length === current.members.length &&
    members.every((p, i) => p.key === current.members[i].key);
  const keepPreset = sameMembers && name === current.name && presets.has(current.id);
  const id =
    keepPreset || (!openAsNew && customSystems.has(current.id))
      ? current.id
      : 'custom-' + ++customSequence;
  if (!multi && !keepPreset) Object.assign(members[0], { key: id, name });
  // Joining a single-planet fit to a new system starts its named joint proposal stream.
  if (multi && !overview.joint) delete members[0].key;
  const used = new Set();
  for (const p of members) {
    p.key ??= 'planet-' + encodeURIComponent(name) + '/' + encodeURIComponent(p.name);
    while (used.has(p.key)) p.key += '-new';
    used.add(p.key);
  }
  const config = { ...(keepPreset ? presets.get(id) : {}), id, name, host, members };
  if (!keepPreset) {
    if (!customOriginals.has(id)) customOriginals.set(id, structuredClone(config));
    customSystems.set(id, config);
    customOption(id, multi ? name + ' · ' + members.length + ' planets' : name);
  }
  activate(config, members[formDraft.focus].key, !sameMembers);
}
function engineStatus(label, ready = false) {
  const engine = $('engine-status');
  engine.classList.toggle('ready', ready);
  engine.lastChild.textContent = label;
}
// A run that follows a knob of one planet stays with the processor's workers in graphics-card mode too. Drawing its
// thousand stars is a small part of such a run, the workers draw them while the sampler makes the first picture, and
// a pass of the card is never shorter than one of its threads working through the draws of a star: the workers are
// back sooner (measured: 14 against 21 ms on a desktop card, 22 against 35 ms on an Apple M1).
const followedHere = (job) => !!job.live && !job.members;
// Who is about to sample, for the panel, before the sampler has said so itself.
const unitOf = (followedOnePlanet) => ({ card: onCard() && !followedOnePlanet ? graphics.name : null });
function currentView() {
  return { revision: state.revision, filters: state.filters, brush: state.brush, member: plot?.member };
}
function launch() {
  clearTimeout(timer);
  timer = null;
  if (!pendingRun) return;
  const job = pendingRun;
  pendingRun = null;
  lastLaunch = performance.now();
  state.requestedAt = job.requestedAt;
  if (overview.joint) projection++;
  const id = ++state.id,
    view = currentView();
  flight = { id, at: lastLaunch, shown: false, live: !!job.live, patient: !!job.patient };
  clearTimeout(heldTimer);
  held = null;
  const obs = job.obs ?? job.members[0].obs;
  stellarInputs = hostFields.map((_, i) => {
    const unit = i === 0 ? job.solarInJupiter : 1;
    return {
      mean: obs[i] / unit,
      sigma: obs[6 + i] / unit,
      low: obs[12 + i] / unit,
      high: obs[18 + i] / unit,
    };
  });
  if (!job.live) profiles.start(profileId(), view);
  worker.postMessage({
    ...job,
    id,
    view,
    gpu: onCard() && !followedHere(job),
    profiles: !job.live,
    member: plot?.member,
    context: overview.joint ? profileId() : undefined,
  });
}
function clearPosterior(message) {
  Object.assign(state, emptyDisplay);
  overview.clear(message);
  updateHistogramReference();
  $('histogram-reference').hidden = true;
  actions();
  activity.clearMetrics();
  text('probability', '—');
  $('plot-overlay').hidden = false;
  text('plot-overlay', message);
  text('selection-label', 'Awaiting draws');
}
function updateSystemMap() {
  const { id, name, members, host, bodies, hostName, scenario } = overview.system;
  const planets = bodies
    ? bodies.map(
        (body) =>
          members.find((p) => p.key === body.key) ?? {
            ...body,
            ...(body.observed ?? {}),
            observationOnly: true,
          },
      )
    : members;
  text('system-title', name);
  $('system-title').classList.toggle('solar-system-title', !!scenario);
  $('system-title').title = name;
  text(
    'system-context',
    scenario
      ? '20 pc · simulated PLATO observation'
      : overview.joint
        ? planets.length + ' planets · joint fit'
        : '1 planet in this fit',
  );
  orbitMap.update(
    { id, name, hostName, host, planets, active: overview.focus },
    state.catalogue.constants,
  );
}
function updateLabels() {
  const v = state.v,
    K = state.catalogue.constants;
  activity.context(overview.system.name, overview.member.name, state.budget, overview.joint);
  text(
    'mobile-observations',
    (overview.joint ? v.name + ' · ' : '') +
      'Mass ' +
      number(v.mass, 3) +
      ' M⊕  ·  Radius ' +
      number(v.radius, 3) +
      ' R⊕',
  );
  document.title = overview.system.name + ' · Interior Lab';
  updateSystemMap();
  const temp = temperature(v, K);
  const body = overview.system.bodies?.find((p) => p.key === overview.focus);
  profiles.portrait.setPlanet(overview.system.id + '/' + overview.focus, v.name, v.teff, body?.cloudDeck);
  return temp;
}
function inputWarning(err, temp) {
  const zone =
    temp < 300 || temp > 2400
      ? 'Nominal temperature is outside the 300–2,400 K calibration range.'
      : temp < 420
        ? 'Cold water transitions can increase the model’s radius error in this region.'
        : '';
  $('input-warning').hidden = !err && !zone;
  text('input-warning', err || zone);
}
// The next value of a moving knob: at once when nothing is in flight or its picture is already shown, otherwise when that
// picture arrives (showResult) or the run has taken too long to wait for. Only a run that follows the knob is waited
// for: a full run in flight (the knob had rested, or the page had just opened) is for measurements the knob has left,
// and on a slow machine it would hold the knob back for a second.
function pace() {
  if (!pendingRun || timer != null) return;
  const now = performance.now();
  // After this task, so that values set together (a preset field and its error) make one run.
  if (!flight || flight.shown || !flight.live || now - flight.at >= STALL_MS) {
    timer = setTimeout(launch, 0);
    return;
  }
  timer = setTimeout(() => {
    timer = null;
    pace();
  }, Math.max(4, flight.at + STALL_MS - now));
}
// The knob rests: the full run of the measurements as they are now.
function settle() {
  clearTimeout(settleTimer);
  settleTimer = null;
  if (!live) return;
  live = false;
  changed(true, true);
}
function changed(immediate = false, keep = false) {
  if (!state.v) return;
  const requestedAt = performance.now();
  // Only a measurement knob calls without ``immediate``: it is followed live.
  const knob = !immediate;
  if (knob) {
    if (!live) {
      live = true;
      activity.clearMetrics();
      activity.set('prior', null);
      activity.set('filter', null);
      inspect(null);
      activity.sampling('Preparing sampler', 'busy', unitOf(!overview.joint));
    }
    clearTimeout(settleTimer);
    settleTimer = setTimeout(settle, SETTLE_MS);
  } else {
    live = false;
    clearTimeout(settleTimer);
    settleTimer = null;
    activity.clearMetrics();
    activity.set('prior', null);
    activity.set('filter', null);
    inspect(null);
    updateReference();
  }
  Object.assign(overview.member, measurements(state.v, planetFields));
  const v = state.v,
    K = state.catalogue.constants,
    temp = updateLabels();
  let err = overview.joint ? '' : validate(v),
    obs,
    members;
  try {
    if (!err && overview.joint)
      members = overview.system.members.map((p) => {
        const row = { ...overview.system.host, ...p },
          problem = validate(row);
        if (problem) throw Error(p.name + ' · ' + problem);
        return { key: p.key, obs: parameters(row, K) };
      });
    else if (!err) obs = parameters(v, K);
  } catch (error) {
    err = error.message;
  }
  inputsValid = !err;
  comparison.configure(
    overview.system,
    presets.get(overview.system.id) ?? customOriginals.get(overview.system.id),
    state.budget,
    K,
    inputsValid,
    onCard(),
  );
  state.finalSnapshot = false;
  if (!knob || err) updateHistogramReference();
  inputWarning(err, temp);
  $('budget').value = state.budget;
  // The profiles and the planet of the measurements before stay on screen, marked as such, until the new ones arrive.
  if (!knob || err)
    profiles.reset(
      err ? 'Update the measurements to see interior profiles.' : 'Updating interior profiles…',
      keep && !err,
    );
  if (err) {
    live = false;
    clearTimeout(settleTimer);
    settleTimer = null;
    clearTimeout(timer);
    timer = null;
    pendingRun = null;
    flight = null;
    worker.postMessage({ id: ++state.id, cancel: true });
    activity.sampling('Check inputs', 'error', null, err);
    clearPosterior(err);
    return;
  }
  if (!overview.base || !state.data?.n) clearPosterior('Computing posterior…');
  else if (!knob && !keep) text('system-scope', 'Updating · showing the previous posterior');
  if (!knob) activity.sampling('Preparing sampler', 'busy', unitOf(false));
  pendingRun = {
    obs,
    members,
    solarInJupiter: K.MSUN_MJUP,
    budget: knob ? 'explore' : state.budget,
    stars: knob && members ? followStars() : undefined,
    requestedAt,
    live: knob,
    patient: keep,
  };
  if (immediate) launch();
  else pace();
}
function showSingleSelection(summary, weights, moments = true) {
  const hosts = state.singleHosts;
  if (!hosts || !overview.base) return;
  const selected =
    summary && weights
      ? singleSystemSummary(hosts, overview.focus, summary, weights, overview.base, moments)
      : null;
  overview.update(overview.base, selected, selectionSource());
}
function showResult(r) {
  if (r.id !== state.id) return;
  // While a knob moves on, the picture of the run in flight is still shown; everything else waits for the knob.
  const following =
    !!pendingRun?.live && flight?.id === r.id && (r.type === 'snapshot' || r.type === 'comparison-bins');
  if (pendingRun && !following) return;
  if (r.context != null && r.context !== profileId()) return;
  if (r.type === 'comparison-bins') return comparison.receive('current', r);
  if (r.type === 'prior-progress') {
    activity.set('prior', {
      state: 'busy',
      label: 'Sampling prior',
      detail: COUNT.format(r.done) + ' / ' + COUNT.format(r.total) + ' host stars',
      fraction: r.done / r.total,
    });
    return;
  }
  if (r.type === 'histogram-prior') {
    activity.set(
      'prior',
      r.error ? { state: 'error', label: 'Prior unavailable', detail: r.error } : null,
    );
    priorJob = { ...r, limits: priorJob?.id === r.id ? priorJob.limits : null };
    if (r.histograms && priorJob.limits)
      lastPrior = { histograms: r.histograms, limits: priorJob.limits, system: overview.system.id };
    updateHistogramReference();
    return;
  }
  if (r.type === 'system-inspect') {
    if (overview.joint && r.record.systemId === state.inspection) {
      overview.inspect(r.record);
      showInspection(state.inspection, r.record.members[overview.focus]);
    }
    return;
  }
  if (r.type === 'field-sample' || r.type === 'profile-planet') {
    profiles.receive(overview.joint ? { ...r, id: r.context } : r);
    return;
  }
  if (r.type === 'sampling-progress' || r.progress != null) {
    // A run that follows a knob is over in a frame or two: its steps are not named one after the other.
    const followed = flight?.id === r.id && flight.live;
    activity.sampling(r.summarizing && !followed ? 'Summarizing posterior' : 'Sampling', 'busy', r);
    return;
  }
  let error = r.error;
  const incomplete =
    r.type === 'snapshot' &&
    (!r.base?.moments ||
      !Number.isFinite(r.hostEss) ||
      !Number.isFinite(r.drawEss) ||
      (overview.joint
        ? !r.systemBase?.hostMoments || r.systemBase?.host?.length !== hostFields.length
        : r.hostData?.columns?.length !== hostFields.length));
  if (incomplete || r.type === 'worker-error') {
    error ||= 'The sampler returned incomplete posterior statistics.';
    if (!retriedSampler && inputsValid) {
      retriedSampler = true;
      engineStatus('Updating sampler');
      try {
        startSampler();
        changed(true);
        return;
      } catch (cause) {
        error = cause.message;
      }
    }
    if (incomplete) worker.postMessage({ id: ++state.id, cancel: true });
  } else if (error && !retriedSampler && inputsValid) {
    // The sampler could not do the run at all: most often its engine found no room to start (see ``pagehide``
    // below), or a file did not arrive. Once, a second later, a new sampler tries the same measurements; the page
    // says Unavailable only if that fails too.
    retriedSampler = true;
    engineStatus('Updating sampler');
    activity.sampling('Preparing sampler', 'busy');
    clearTimeout(restartTimer);
    restartTimer = setTimeout(() => {
      restartTimer = null;
      startSampler();
      changed(true);
    }, RESTART_MS);
    return;
  }
  // What the sampler that is about to be replaced still says is not shown.
  if (error && restartTimer) return;
  if (error) {
    if (comparison.active) comparison.fail('Current posterior unavailable.');
    comparison.current = null;
    comparison.button.disabled = true;
    engineStatus('Sampler unavailable');
    activity.sampling('Unavailable', 'error', null, error);
    activity.set('filter', null);
    activity.set('prior', null);
    inspect(null);
    profiles.reset('Posterior unavailable.');
    clearPosterior(error);
    return;
  }
  if (r.type === 'selection') {
    if (r.stars === state.displayedStars && r.revision === state.revision) {
      activity.set('filter', null);
      state.resolved = { revision: r.revision, selection: r.selection ?? state.baseSummary };
      if (overview.joint) overview.update(overview.base, r.systemSelected, selectionSource());
      else showSingleSelection(r.selection, r.selectedHostWeights);
      // An answer of the sampler arrives between frames: the plots are painted with the next one, not a second time now.
      renderSelection(state.resolved.selection, !!overview.dragging, false);
    }
    return;
  }
  // A narrow likelihood can miss all of the first 128 stars and still have posterior support.
  if (!r.done && !r.base.weight && overview.base?.hosts) return;
  const following_run = flight?.id === r.id && flight.live;
  // The time a followed run of one planet took to be complete sets the wait of the next ones (follow-wait.mjs).
  if (following_run && r.done && !overview.joint && !flight.timed) {
    flight.timed = true;
    follow.completed(performance.now() - flight.at);
  }
  if (flight?.id === r.id && (flight.live || flight.patient) && !r.done && !r.heldShown) {
    // A run that follows a knob shows one picture: the complete one if it comes within the wait this machine's runs
    // have earned, else what there is by then. The full run after the knob has rested replaces a picture of the same
    // measurements, so it waits longer for its own.
    const limit = flight.live ? (flight.limit ??= follow.limit()) : PATIENT_MS,
      wait = flight.at + limit - performance.now(),
      missed = () => flight?.id === r.id && flight.live && follow.missed(limit);
    if (wait > 0) {
      if (!held) heldTimer = setTimeout(() => {
        const picture = held;
        held = null;
        if (picture) {
          missed();
          showResult({ ...picture, heldShown: true });
        }
      }, wait);
      held = r;
      return;
    }
    missed();
  }
  if (held?.id === r.id) {
    clearTimeout(heldTimer);
    held = null;
  }
  if (overview.dragging) {
    clearTimeout(displayFrame);
    displayFrame = setTimeout(() => showResult(r), 70);
    return;
  }
  engineStatus('Browser engine ready', true);
  activity.set('filter', null);
  state.baseSummary = r.base;
  state.displayedRun = r.id;
  state.finalSnapshot = r.done;
  state.displayedStars = r.stars;
  state.lastQuery = null;
  state.resolved = null;
  state.cloudSelection = null;
  const key = overview.focus;
  state.data = new Posterior(r.cloud);
  state.cloudIds = r.cloudIds;
  state.singleHosts = r.hostData ?? null;
  const clouds = { [key]: state.data };
  let base = r.systemBase,
    selected = r.systemSelected,
    host = r.cloudHost;
  if (overview.joint) {
    for (const [peer, points] of Object.entries(r.peers))
      if (peer !== key) clouds[peer] = new Posterior(points, 0);
    const peers = Object.fromEntries(Object.entries(clouds).map(([k, d]) => [k, d.columns]));
    for (const d of Object.values(clouds)) d.peers = peers;
  } else {
    const catalogue = r.hostData;
    base = singleSystemSummary(catalogue, key, r.base, catalogue.weights);
    selected =
      r.selection && r.selectedHostWeights
        ? singleSystemSummary(catalogue, key, r.selection, r.selectedHostWeights, base)
        : null;
    host = catalogue.columns.map((col) => Float64Array.from(r.cloudIds, (id) => col[hostForDraw(id)]));
  }
  overview.setCloud(clouds, host);
  const sameRevision = r.revision === state.revision;
  overview.update(base, sameRevision ? selected : null, selectionSource(), !sameRevision);
  // These small-run indexes are already sorted by the worker. Exact brush release can
  // use a bounded scan instead of waiting on a message round trip for the next frame.
  state.lookup = r.lookup ? Object.assign(Object.create(Posterior.prototype), r.lookup) : null;
  if (state.lookup && r.hostData)
    state.lookup.host = hostForRows(r.hostData.columns, state.lookup.drawIds);
  if (state.inspection != null) {
    // A final snapshot can resample the visible dots while the same planet is open.
    const record = overview.record;
    const coordinates = record?.systemId === state.inspection ? record.members[key] : null;
    if (overview.joint) profiles.inspect(profileId(), state.inspection);
    showInspection(state.inspection, coordinates);
  }
  $('plot-overlay').hidden = !!state.data.n;
  if (!state.data.n)
    text(
      'plot-overlay',
      r.done
        ? 'No posterior support found at this draw budget. Check the measurements and uncertainties.'
        : 'Searching for supported interiors…',
    );
  const noSupport = !r.base.weight;
  const finished = noSupport
    ? 'No support'
    : r.ess < r.target && state.budget !== 'atlas'
      ? 'Budget reached'
      : 'Complete';
  // A run that follows a knob is not the answer yet: the full run comes when the knob rests.
  const complete = r.done && !following_run;
  activity.sampling(
    complete ? finished : 'Sampling',
    complete ? (noSupport ? 'empty' : 'ready') : 'busy',
    r,
  );
  if (noSupport && !r.done) text('system-scope', 'Searching for supported host draws…');

  if (sameRevision) renderSelection(r.selection ?? r.base);
  else updateSelection();
  updateHistogramReference();
  if (r.done) {
    retriedSampler = false;
    // The outline of the original measurements follows the knob too; the profiles wait for the full run.
    if (!following_run || comparison.active) comparison.snapshot(worker, r, base, currentView());
    if (!following_run) profiles.available(profileId());
  }
  if (flight?.id === r.id) flight.shown = true;
  if (overview.joint && r.done && r.stars && r.ms > 0) systemRate = r.stars / r.ms;
  // The picture of this run is on screen: the value the knob has reached since is next. When the comparison with the
  // original measurements still needs this run's worker for its bins, the next value waits for them, briefly.
  const next = () => {
    if (pendingRun?.live && flight?.id === r.id) launch();
  };
  if (r.done && comparison.active && comparison.pending) {
    comparison.onPainted = next;
    setTimeout(next, 150);
  } else next();
  if (r.done && state.chartTimedId !== r.id)
    requestAnimationFrame(() => {
      if (r.id === state.id && !pendingRun && state.chartTimedId !== r.id) {
        state.chartTimedId = r.id;
        text('chart-time', number(performance.now() - state.requestedAt, 0) + ' ms');
      }
    });
}
function updateHistogramReference() {
  const enabled = overview.markers.prior || overview.markers.likelihood;
  const note = $('hist-comparison-note');
  note.hidden = !enabled;
  // The prior is sampled for the full run only: a run that follows a knob shows the one sampled before.
  const ready =
    state.finalSnapshot &&
    state.displayedRun === state.id &&
    !pendingRun &&
    !(flight?.id === state.id && flight.live) &&
    overview.base?.hosts > 0;
  const current = ready && priorJob?.id === state.id ? priorJob : null;
  // Until the prior of this run is there, the curves of the one before stay, on the axes of the posterior now shown.
  const kept = enabled && !current?.histograms && !current?.error ? keptPrior() : null;
  overview.setPrior(
    enabled && (ready || kept) ? stellarInputs : null,
    enabled ? (current?.histograms ?? kept) : null,
  );
  $('host-comparison-note').hidden = !enabled;
  if (!enabled) {
    if (priorJob?.error) activity.set('prior', null);
    return;
  }
  if (!ready) {
    if (!kept) note.textContent = 'The comparison needs posterior draws to set the histogram axes.';
    return;
  }
  if (!current) {
    const limits = Object.fromEntries(Object.entries(overview.base.members).map(([k, s]) => [k, s.limits]));
    priorJob = { id: state.id, limits };
    activity.set('prior', { state: 'busy', label: 'Sampling prior' });
    worker.postMessage({ type: 'histogram-prior', id: state.id, member: overview.focus, limits });
  }
  if (kept) return; // the note of the curves on screen stays until their successors arrive
  note.textContent = current?.error
    ? 'Prior unavailable. ' + current.error
    : !current?.histograms
      ? 'Sampling the physical prior…'
      : !current.histograms.supported
        ? 'No physically admissible prior draws found.'
        : 'Planet curves use the physical prior before fitting transit depths. Relative likelihood is the full posterior divided by prior bin mass, with gaps where prior support was unsampled. Each curve is scaled to its visible peak.';
}
let frame = null;
function setBrush(brush, dragging = false) {
  if (!plot) return;
  if (dragging || brush === null || state.brush !== brush) {
    state.revision++;
    state.resolved = null;
    state.cloudSelection = null;
  }
  state.brush = brush;
  for (const chart of overview.plots()) chart.brush = brush;
  inspect(null);
  if (dragging) {
    if (!state.lookup && (!state.lastQuery || performance.now() - state.lastQuery.time >= 12))
      askSelection();
    if (frame === null)
      frame = requestAnimationFrame(() => {
        frame = null;
        updateSelection(true);
      });
  } else {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    updateSelection();
  }
  profiles.select(currentView(), dragging);
  comparison.select(currentView(), dragging);
}
function askSelection() {
  if (!state.data?.n || state.lookup || state.displayedRun !== state.id || pendingRun) return;
  const last = state.lastQuery;
  if (
    last &&
    last.revision === state.revision &&
    last.id === state.id &&
    last.stars === state.displayedStars
  )
    return;
  state.lastQuery = {
    revision: state.revision,
    id: state.id,
    stars: state.displayedStars,
    time: performance.now(),
  };
  activity.set('filter', { state: 'busy', label: 'Filtering posterior' });
  worker.postMessage({
    type: 'select',
    id: state.id,
    context: overview.joint ? profileId() : undefined,
    dragging: !!overview.dragging,
    view: currentView(),
  });
}
// What the plots display beyond the histograms. A brush that moves works out nothing else.
function shownStatistics() {
  let moments = false;
  for (const chart of overview.plots()) moments ||= chart.showCorrelation && !chart.compact;
  // An open composition triangle draws its lines for the medians of the selection.
  return {
    quantiles: overview.markers.median || overview.markers.interval || overview.triangleOpen,
    moments,
  };
}
function updateSelection(dragging = false) {
  if (state.data?.n && (pendingRun || state.displayedRun !== state.id)) return;
  const active = state.filters.length || state.brush;
  if (!state.data?.n || !active) {
    if (!active && overview.selected) overview.update(overview.base, null, selectionSource());
    if (state.lastQuery || overview.joint) askSelection();
    renderSelection(state.baseSummary);
    return;
  }
  // The summary of a brush that moved is completed once it rests.
  if (
    state.lookup &&
    (state.resolved?.revision !== state.revision || (state.resolved.selection?.partial && !dragging))
  ) {
    const shown = dragging ? shownStatistics() : null;
    const subset = state.lookup.selection(state.filters, state.brush);
    const selected = summarizeIndexed(state.lookup, subset, state.baseSummary, shown);
    state.resolved = {
      revision: state.revision,
      selection: selected,
    };
    if (state.singleHosts) {
      const weights = retainedHostWeights(
        state.displayedStars,
        state.lookup.drawIds,
        state.lookup.weights,
        subset.mask,
        selectedRows(subset),
      );
      showSingleSelection(selected, weights, !shown || shown.moments);
    }
  }
  if (state.resolved?.revision === state.revision) {
    renderSelection(state.resolved.selection, dragging);
    return;
  }
  askSelection();
  renderSelection(null, dragging);
}
function renderSelection(exact, dragging = false, now = dragging) {
  const d = state.data;
  const active = !!state.filters.length || !!state.brush;
  const cloudSelection = d?.n
    ? (state.cloudSelection ??= d.selection(state.filters, state.brush))
    : null;
  const preview = !!cloudSelection && !exact;
  if (preview) overview.preview(cloudSelection, selectionSource());
  const s = preview
    ? (overview.selected?.members[overview.focus] ??
      summarizeIndexed(d, cloudSelection, state.baseSummary))
    : exact;
  overview.selection(cloudSelection, state.brush);
  plot.distribution = s;
  $('histogram-reference').hidden = !active;
  text(
    'probability',
    s ? (preview ? '≈ ' : '') + number(100 * s.probability, s.probability < 0.001 ? 3 : 1) + '%' : '—',
  );
  text(
    'selection-label',
    !s
      ? 'Awaiting draws'
      : preview
        ? dragging
          ? 'Brush preview · computing exact selection…'
          : 'Computing exact selection…'
        : active
          ? COUNT.format(s.count) +
            (overview.joint ? ' system draws · ' + selectionSource() + ' · ' : ' retained draws · ') +
            state.filters.length +
            ' saved filter' +
            (state.filters.length === 1 ? '' : 's')
          : 'Full posterior',
  );
  if (now) plot.flush();
  actions();
}
function actions() {
  $('keep').disabled = !state.brush || !state.data?.n;
  $('exclude').disabled = $('keep').disabled;
  $('clear').disabled = !state.brush;
  $('reset').hidden = !state.filters.length;
}
function showInspection(drawId, coordinates, index = state.cloudIds?.indexOf(drawId) ?? -1) {
  state.inspection = drawId;
  if (drawId == null) overview.inspect(null);
  else if (overview.joint) {
    if (overview.record?.systemId !== drawId) {
      overview.inspect(null);
      worker?.postMessage({ type: 'system-inspect', id: state.id, context: profileId(), drawId });
    }
  } else if (state.singleHosts && coordinates) {
    const hostId = hostForDraw(drawId);
    overview.inspect({
      systemId: drawId,
      hostId,
      host: state.singleHosts.columns.map((col) => col[hostId]),
      members: { [overview.focus]: coordinates },
    });
  }
  overview.setInspectedIndex(index < 0 ? null : index);
  if (plot) plot.inspectedValues = coordinates;
  $('close-inspect').hidden = drawId == null;
  $('locate-planet').hidden = drawId == null;
  if (coordinates) {
    profiles.inspectedCoordinates = coordinates;
    profiles.inspectedStarTemperature = overview.record?.host[2];
    $('draw-values').replaceChildren(
      ...variables.map((v, j) =>
        definition(
          v.kind === 'radius' ? 'Predicted transit radius' : v.name,
          valueText(j, coordinates[j]),
        ),
      ),
    );
  }
  profiles.schedule();
  plot?.schedule();
}
function inspect(i) {
  if (i == null && state.inspection == null && !profiles.pendingPick) return;
  const drawId = i == null ? null : state.cloudIds?.[i];
  if (i != null && (drawId == null || state.displayedRun !== state.id || profiles.id !== profileId()))
    return;
  profiles.inspect(profileId(), drawId);
  showInspection(drawId, i == null ? null : state.data.columns.map((col) => col[i]), i);
}
function inspectFromProfile(m) {
  if (state.displayedRun !== state.id || m.id !== profileId()) return;
  const cv = profiles.canvas,
    before = cv.getBoundingClientRect();
  showInspection(m.drawId, m.coordinates);
  // Opening the inspector above this canvas must not displace a finger or mouse
  // that is exploring successive profiles in the same part of the band.
  profiles.paint();
  const delta = cv.getBoundingClientRect().top - before.top;
  if (delta && before.top < innerHeight && before.bottom > 0)
    window.scrollBy({ top: delta, behavior: 'instant' });
}
function toggleAxes({ currentTarget: toggle }) {
  const panel = $('axis-settings'),
    host = toggle.id === 'host-axes-toggle';
  const scope = host ? 'host' : 'planet',
    moved = panel.dataset.scope !== scope;
  const open = panel.hidden || moved;
  if (moved) {
    toggle.closest('.plot-title').after(panel);
    panel.dataset.scope = scope;
    $('host-axes').hidden = !host;
    $('planet-axes').hidden = $('planet-reference-settings').hidden = host;
    $('range-planet').hidden = $('range-planet').disabled = host;
    $('range-axis').value = host ? 'host-' + overview.hostPlot.axes[0] : overview.axes[0];
    $('range-low').value = $('range-high').value = '';
    text('range-error', '');
  }
  panel.hidden = !open;
  $('host-axes-toggle').setAttribute('aria-expanded', String(open && host));
  $('axes-toggle').setAttribute('aria-expanded', String(open && !host));
}
function events() {
  // Releasing a knob, or committing a typed value, starts the full run without waiting for the rest period.
  for (const type of ['pointerup', 'pointercancel', 'change'])
    addEventListener(
      type,
      () => {
        if (!live) return;
        clearTimeout(settleTimer);
        settleTimer = setTimeout(settle, 30);
      },
      true,
    );
  document.addEventListener('appearancechange', () => {
    profiles.schedule();
    overview.redraw();
    for (const slider of measurementSliders.values()) slider.draw();
  });
  $('edit-toggle').onclick = () => {
    const section = $('edit-toggle').closest('.obs'),
      open = section.dataset.compact === 'true';
    section.dataset.compact = String(!open);
    $('edit-toggle').setAttribute('aria-expanded', String(open));
    text('edit-toggle', open ? 'Collapse' : 'Edit inputs');
  };
  $('custom').onclick = () => openForm(true);
  $('edit-measurements').onclick = () => openForm(false);
  $('system-form').onsubmit = saveForm;
  $('member-focus').onchange = () => focusMember($('member-focus').value);
  $('form-member').onchange = () => {
    saveFormMember();
    formDraft.focus = Number($('form-member').value);
    renderFormMember();
  };
  $('add-system-planet').onclick = () => {
    saveFormMember();
    if (formDraft.members.length === 1) {
      formMember().name = formMember().name || 'b';
      if (!openAsNew && !overview.joint && $('system-name').value === state.v.name)
        $('system-name').value = state.v.name.replace(/\s+[a-z]$/i, '');
    }
    let name = String.fromCharCode(98 + formDraft.members.length);
    if (formDraft.members.length > 24 || formDraft.members.some((p) => p.name === name))
      name = 'Planet ' + (formDraft.members.length + 1);
    formDraft.members.push({ name });
    formDraft.focus = formDraft.members.length - 1;
    renderFormMember();
  };
  $('remove-system-planet').onclick = () => {
    if (formDraft.members.length > 1) {
      formDraft.members.splice(formDraft.focus, 1);
      formDraft.focus = Math.min(formDraft.focus, formDraft.members.length - 1);
      renderFormMember();
    }
  };
  $('reset-inputs').onclick = () => {
    const id = overview.system.id;
    const original = presets.get(id) ?? customOriginals.get(id);
    if (customSystems.has(id)) {
      customSystems.set(id, structuredClone(original));
      customOption(
        id,
        original.members.length > 1
          ? original.name + ' · ' + original.members.length + ' planets'
          : original.name,
      );
    }
    activate(original, overview.focus);
  };
  $('solar-measurements').onclick = () =>
    showSolarObservations(presets.get(overview.system.id), null, state.catalogue.constants);
  $('solar-earth').onclick = () =>
    showSolarObservations(presets.get(overview.system.id), 'solar-earth', state.catalogue.constants);
  $('system').onchange = () => loadSystem($('system').value);
  $('copy-system').onclick = () => {
    copyToDraft();
    text('form-note', 'Copied measurements from ' + overview.system.name + '.');
  };
  const brushTools = document.querySelectorAll('[data-brush-tool]');
  for (const button of brushTools)
    button.onclick = () => {
      overview.tool = button.dataset.brushTool;
      for (const chart of overview.plots()) chart.tool = overview.tool;
      for (const b of brushTools)
        b.setAttribute('aria-pressed', String(b.dataset.brushTool === overview.tool));
    };
  $('host-axes-toggle').onclick = $('axes-toggle').onclick = toggleAxes;
  for (const key of Object.keys(overview.markers)) {
    const button = $('hist-' + key);
    const stellarButton = button.cloneNode(true);
    stellarButton.id = 'host-hist-' + key;
    if (key === 'prior') stellarButton.title = 'Flat stellar prior inside the sampling bounds';
    if (key === 'likelihood') stellarButton.title = 'Gaussian stellar measurement likelihood';
    $('host-histogram-tools').append(stellarButton);
    stellarButton.onclick = button.onclick = () => {
      overview.markers[key] = !overview.markers[key];
      for (const control of [button, stellarButton])
        control.setAttribute('aria-pressed', String(overview.markers[key]));
      if (key === 'prior' || key === 'likelihood') {
        if (overview.markers[key] && priorJob?.error) priorJob = null;
        updateHistogramReference();
      }
      overview.redraw();
    };
  }
  $('clear').onclick = () => setBrush(null);
  $('reset').onclick = () => {
    state.filters = [];
    setBrush(null);
  };
  for (const id of ['keep', 'exclude'])
    $(id).onclick = () => {
      if (state.brush) {
        state.filters.push({ exclude: id === 'exclude', area: state.brush });
        setBrush(null);
      }
    };
  $('range-form').onsubmit = (e) => {
    e.preventDefault();
    const a = $('range-low').valueAsNumber,
      b = $('range-high').valueAsNumber;
    if (!(Number.isFinite(a) && Number.isFinite(b) && a <= b)) {
      text('range-error', 'Enter a finite minimum and maximum in ascending order.');
      return;
    }
    text('range-error', '');
    const axis = $('range-axis').value,
      host = axis.startsWith('host-');
    setBrush({
      member: host ? HOST : plot.member,
      x: Number(host ? axis.slice(5) : axis),
      y: null,
      xmin: a,
      xmax: b,
    });
  };
  $('budget').onchange = () => {
    state.budget = $('budget').value;
    changed(true);
  };
  $('gpu-switch').onchange = () => {
    graphics.wanted = $('gpu-switch').checked;
    graphics.failure = '';
    try {
      localStorage.setItem(GPU_KEY, graphics.wanted ? 'on' : 'off');
    } catch {}
    showGraphics();
    changed(true);
  };
  $('locate-planet').onclick = () => {
    overview.showMatrix(overview.focus);
    plot.flush();
    plot.canvas.focus({ preventScroll: true });
    plot.canvas.scrollIntoView({
      block: 'center',
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
    });
  };
  $('close-inspect').onclick = () => inspect(null);
  $('reference').onchange = () => {
    updateReference();
    plot.schedule();
  };
  document.querySelectorAll('dialog').forEach((d) => {
    d.querySelectorAll('.close,.close-action').forEach((btn) => (btn.onclick = () => d.close()));
    d.addEventListener('click', (e) => {
      if (e.target === d) {
        const b = d.getBoundingClientRect();
        if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom)
          d.close();
      }
    });
  });
}
// A page that is left for another address may be kept whole by the browser for its back button, the workers frozen
// with all they hold: up to forty-seven engine instances, and a browser's room for them is limited. After a handful
// of kept pages the engines of the next one found none ("the interior profile model could not be loaded"). A page
// that is kept therefore lets its workers go, and loads again when the visitor comes back to it.
addEventListener('pagehide', (event) => {
  if (!event.persisted) return;
  for (const owner of [{ worker }, profiles, comparison, profiles.portrait]) owner?.worker?.terminate();
});
addEventListener('pageshow', (event) => {
  if (event.persisted) location.reload();
});
function startSampler() {
  const url = new URL('./worker.mjs', import.meta.url);
  url.search = retriedSampler ? 'retry=' + Date.now() : 'posterior=4';
  const next = new Worker(url, { type: 'module' });
  worker?.terminate();
  worker = next;
  clearTimeout(displayFrame);
  next.onmessage = ({ data }) => {
    if (next !== worker) return;
    if (data.type === 'gpu-status') return graphicsStatus(data);
    if (data.type === 'snapshot' && data.id === state.id) clearTimeout(displayFrame);
    showResult(data);
  };
  next.postMessage({ type: 'gpu-probe' });
  next.onerror = (e) => {
    if (next === worker)
      showResult({
        type: 'worker-error',
        id: state.id,
        error: e.message || 'Could not start the browser engine.',
      });
  };
}
async function start() {
  initControls();
  events();
  const [catalogue, solarSystem, added] = await Promise.all(
    ['cases', 'solar-20pc', 'systems'].map(async (name) => {
      const response = await fetch(new URL('./data/' + name + '.json', import.meta.url));
      if (!response.ok) throw new Error('Could not load the sample systems.');
      return response.json();
    }),
  );
  state.catalogue = catalogue;
  overview.constants = catalogue.constants;
  startSampler();
  const selector = $('system');
  presets = wholeSystems(state.catalogue.cases);
  // Systems entered from a table of measurements (tools/make_systems.py), after the Atlas's own and before the simulation.
  for (const system of added.systems) presets.set(system.id, system);
  presets.set(solarSystem.id, solarSystem);
  const systems = [...presets.values()];
  selector.replaceChildren(
    ...systems.map(
      (s) => new Option(s.scenario ? 'Solar System · 20 pc (PLATO simulation)' : s.name, s.id),
    ),
  );
  const query = new URLSearchParams(location.search),
    requested = query.get('system');
  const initial =
    presets.get(requested) ??
    systems.find((s) => s.members.some((p) => p.key === requested)) ??
    systems[0];
  loadSystem(initial.id, requested);
  overview.showHostMatrix(query.get('host') === 'matrix');
  // ``?triangle`` opens the composition triangle of the planet in focus.
  if (query.has('triangle')) overview.showTriangle(overview.focus, true);
  document.querySelector('.inputs').inert = false;
  $('system-controls').inert = false;
  $('budget').disabled = false;
}
setupMethod();
followPage();
start().catch((e) => {
  engineStatus('Sampler unavailable');
  activity.sampling('Unavailable', 'error', null, e.message);
  $('plot-overlay').hidden = false;
  text('plot-overlay', e.message);
  overview.clear(e.message);
});
