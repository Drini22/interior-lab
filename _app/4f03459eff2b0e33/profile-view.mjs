// The gallery and the focused viewer share one P18 population and one inspected draw.
import { ProfileChart } from './profile-chart.mjs';
import { ProfileOverview } from './profile-overview.mjs';
import { axesKey, jointKey, quantities } from './joint-fields.mjs';
import { profileStep } from './activity.mjs';
import { PlanetPortrait } from './planet-portrait.mjs';

const $ = (id) => document.getElementById(id);
const hasSelection = (view) => !!(view?.filters.length || view?.brush);
const count = (n) => n.toLocaleString('en-US');
const REST_MS = 150; // a brush held still for this long gets the profiles of its selection

export class InteriorProfiles {
  constructor(request, onPlanetPicked, onActivity) {
    this.request = request;
    this.onActivity = onActivity;
    this.onPlanetPicked = onPlanetPicked;
    this.serial = 0;
    this.card = false; // graphics-card mode, set by the page before a run starts
    this.canvas = $('radius-profile');
    this.figure = $('radius-figure');
    this.portrait = new PlanetPortrait();
    this.chart = new ProfileChart(
      this.canvas,
      () => this.schedule(),
      (mode, changed) => {
        this.pendingPick = null;
        if (changed) this.post('mode', { mode });
      },
      (hit) => this.pick(hit),
    );
    this.gallery = new ProfileOverview($('profile-overview'), (field) => this.focusField(field));
    $('radius-more').onclick = () => this.refine();
    this.resize = new ResizeObserver(() => this.schedule());
    this.resize.observe(this.figure);
    this.reset('Waiting for posterior draws…');
  }
  focusField(field) {
    const mode = this.chart.mode;
    const envelope = field === 'tau' && field !== mode.field && !mode.inverse && mode.massFraction;
    this.chart.configure({ field }, this.chart.detail || envelope);
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.paint();
    // Reveal the viewer if the gallery is at the bottom of a small screen.
    const title = $('focus-profile-title');
    if (title.getBoundingClientRect().top > innerHeight - 90)
      title.scrollIntoView({
        block: 'center',
        behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
      });
  }
  post(type, data = {}) {
    this.worker?.postMessage({ type, id: this.id, ...data });
  }
  // ``keep``: an edit of the same planet. Its profiles and its picture stay on screen, marked as those of the measurements
  // before, until the first ones of the new run arrive; the zoom of the viewer stays too.
  reset(message, keep = false) {
    this.id = null;
    this.view = null;
    this.ready = false;
    this.dragging = false;
    this.message = message;
    keep &&= !!(this.full || this.example);
    this.stale = keep ? { full: !!this.full, selected: !!this.selected, example: !!this.example } : null;
    if (!keep) this.full = this.selected = this.example = null;
    this.planet = this.pendingPick = this.raw = null;
    this.inspectedCoordinates = this.inspectedStarTemperature = null;
    this.drawId = null;
    this.progress = {};
    this.errors = {};
    this.portrait.update(this);
    clearTimeout(this.viewTimer);
    this.viewTimer = 0;
    this.post('reset', { view: null, card: this.card });
    if (!keep) this.chart.resetViewport();
    this.chart.pickFeedback = null;
    this.schedule();
  }
  // What was kept of the measurements before has no successor: the new run failed or has nothing to show.
  dropStale() {
    if (!this.stale) return;
    if (this.stale.full) this.full = null;
    if (this.stale.selected) this.selected = null;
    if (this.stale.example) this.example = null;
    this.stale = null;
  }
  start(id, view) {
    this.id = id;
    this.view = view;
    this.post('reset', { view, mode: this.chart.mode, card: this.card });
    this.schedule();
  }
  connect() {
    if (this.worker) return;
    let worker;
    try {
      worker = new Worker(new URL('./joint-worker.mjs', import.meta.url), { type: 'module' });
    } catch (error) {
      this.errors.base = error.message || 'Profile worker unavailable.';
      this.dropStale();
      this.schedule();
      return;
    }
    this.worker = worker;
    worker.onmessage = (e) => {
      if (worker !== this.worker) return;
      // Which graphics card computes the profiles in graphics-card mode, or why none does.
      if (e.data.type === 'card') this.onCard?.(e.data);
      else this.result(e.data);
    };
    worker.onerror = (e) => {
      if (worker !== this.worker) return;
      this.errors.base = e.message || 'Interior profile worker unavailable.';
      this.dropStale();
      this.progress = {};
      this.pendingPick = null;
      worker.terminate();
      this.worker = null;
      this.recover(true);
      this.schedule();
    };
    this.post('reset', { view: this.view, mode: this.chart.mode, card: this.card });
  }
  available(id) {
    if (id !== this.id || this.ready) return;
    this.ready = true;
    this.connect();
    this.post('ready');
    this.schedule();
  }
  // A brush that moves tells the profile worker nothing, and the figure is not redrawn: both would take from the frames of
  // the brush. The worker gets the view once the brush has rested for REST_MS, still held, and at release. The profiles
  // drawn for the selection before stay until those of the new one arrive.
  select(view, dragging) {
    if (this.id == null) return;
    const moved = view.revision !== this.view?.revision,
      released = this.dragging && !dragging,
      active = hasSelection(view);
    // Nothing the figure shows changes while the brush moves on.
    const steady =
      moved &&
      dragging &&
      this.dragging &&
      active &&
      hasSelection(this.view) &&
      !this.pendingPick &&
      !this.chart.pickFeedback &&
      !this.progress.selected &&
      !this.errors.selected &&
      this.selected?.revision !== this.view.revision;
    if (moved) {
      this.pendingPick = null;
      this.chart.pickFeedback = null;
      delete this.progress.selected;
      delete this.errors.selected;
    }
    if (!active || (moved && !dragging && !released)) this.selected = null;
    this.view = view;
    this.dragging = dragging;
    clearTimeout(this.viewTimer);
    const sync = () => {
      this.viewTimer = 0;
      this.post('view', { view: this.view, dragging: this.dragging });
    };
    if (dragging) this.viewTimer = setTimeout(sync, REST_MS);
    else sync();
    if (!steady) this.schedule();
  }
  inspect(id, drawId) {
    if (drawId != null && id !== this.id) return;
    this.pendingPick = null;
    this.chart.pickFeedback = null;
    if (drawId !== this.drawId) {
      this.raw = null;
      this.planet = null;
      this.inspectedCoordinates = null;
      this.inspectedStarTemperature = null;
    }
    this.drawId = drawId;
    if (drawId != null) this.connect();
    this.post('planet', { drawId, inputs: this.raw });
    this.schedule();
  }
  receive(m) {
    if (m.id !== this.id || this.id == null || !this.worker) return;
    if (m.type === 'field-sample') {
      this.worker.postMessage(
        { ...m, type: 'sample' },
        m.sample
          ? [...Object.values(m.sample), ...Object.values(m.sample.peers ?? {})]
              .filter(ArrayBuffer.isView)
              .map((v) => v.buffer)
          : [],
      );
    } else if (m.type === 'profile-planet' && m.drawId === this.drawId) {
      if (m.inputs) {
        this.raw = m.inputs;
        this.post('planet', { drawId: m.drawId, inputs: this.raw });
      } else if (m.error) {
        this.planet = { drawId: m.drawId, error: m.error, key: axesKey(this.chart.mode) };
        this.schedule();
      }
    }
  }
  pick(hit) {
    if (
      !this.worker ||
      this.dragging ||
      this.id !== hit.run ||
      (hit.scope === 'selected' && (!hasSelection(this.view) || this.view.revision !== hit.revision))
    )
      return;
    const token = ++this.serial;
    const { ids, ...target } = hit;
    this.pendingPick = { ...target, token };
    this.worker.postMessage(
      {
        type: 'pick',
        id: this.id,
        ...target,
        ids,
        token,
        key: jointKey(this.chart.mode),
        logY: this.chart.isFieldLog(),
      },
      ids ? [ids.buffer] : [],
    );
    this.schedule();
  }
  // The profile model could not start (no room for its engines, a file that did not arrive, a worker that stopped):
  // once, a little later, the page tries again by itself, as the Retry button does. A second failure stays on screen.
  recover(failed) {
    if (!failed || this.retried) return;
    this.retried = true;
    clearTimeout(this.retryTimer);
    this.retryTimer = setTimeout(() => {
      if (this.errors.base || this.errors.selected) this.refine();
    }, 1500);
  }
  refine() {
    const scope = hasSelection(this.view) ? 'selected' : 'base',
      part = this.errors[scope] ? scope : 'base';
    if (this.errors[part]) {
      delete this.errors[part];
      if (!this.worker) {
        this.connect();
        if (this.ready) this.post('ready');
      } else this.post('retry', { scope: part });
      if (this.drawId != null) this.inspect(this.id, this.drawId);
    } else this.post('more', { scope });
    this.schedule();
  }
  result(m) {
    if (m.id !== this.id || this.id == null) return;
    if (m.scope === 'selected' && (!hasSelection(this.view) || m.revision !== this.view.revision))
      return;
    if (m.type === 'portrait-example') {
      // The example of a new run comes twice: first its draw alone, then with its layers and temperatures. The planet kept
      // from the measurements before stays until the second, so the card neither reports loading nor shows the exterior
      // in between.
      if (this.stale?.example && !m.portrait) return;
      this.example = m;
      if (this.stale) this.stale.example = false;
      this.schedule();
      return;
    }
    if (m.type === 'need') {
      this.request({ ...m, type: 'field-sample' });
      return;
    }
    if (m.type === 'replay') {
      if (m.drawId === this.drawId)
        this.request({ type: 'profile-planet', id: this.id, drawId: m.drawId });
      return;
    }
    const key = axesKey(this.chart.mode);
    if (m.type === 'display') {
      if (m.key !== key) return;
      if (!m.preview && !this.progress[m.scope]?.phase) delete this.progress[m.scope];
      if (m.scope === 'base') this.full = m;
      else this.selected = m;
      if (this.stale) {
        this.stale[m.scope === 'base' ? 'full' : 'selected'] = false;
        // No profile for the new measurements: the planet shown before does not stand for them.
        if (m.scope === 'base' && !m.preview && (m.error || !m.structures?.length) && this.stale.example) {
          this.example = null;
          this.stale.example = false;
        }
      }
      if (m.error) this.errors[m.scope] = m.error;
      else delete this.errors[m.scope];
      // Profiles on screen: the next failure may be tried again.
      if (!m.error && !m.preview && m.structures?.length) this.retried = false;
    } else if (m.type === 'progress') {
      if (m.phase === 'idle') delete this.progress[m.scope];
      else this.progress[m.scope] = m;
    } else if (m.type === 'failure') {
      this.errors[m.scope] = m.error;
      this.recover(/could not be loaded/.test(m.error ?? ''));
      delete this.progress[m.scope];
      // Profiles kept from the selection before have no successor.
      if (m.scope === 'selected' && this.selected?.revision !== this.view.revision) this.selected = null;
      this.dropStale();
    } else if (m.type === 'planet') {
      if (m.key !== key || m.drawId !== this.drawId) return;
      this.planet = m;
    } else if (m.type === 'pick') {
      if (!this.pendingPick || m.token !== this.pendingPick.token) return;
      const picked = this.pendingPick;
      this.pendingPick = null;
      this.chart.pickFeedback = { ...picked, value: m.value, error: m.error };
      if (!m.error) {
        if (m.key !== key) return;
        if (m.drawId !== this.drawId) this.raw = null;
        this.drawId = m.drawId;
        this.planet = m;
        this.post('planet', { drawId: m.drawId, displayedKey: m.key });
        this.onPlanetPicked(m);
      }
    }
    this.schedule();
  }
  schedule() {
    this.onActivity(this);
    if (!this.frame)
      this.frame = requestAnimationFrame(() => {
        this.frame = 0;
        this.paint();
      });
  }
  paint() {
    this.portrait.update(this);
    const chart = this.chart,
      mode = chart.mode,
      field = mode.field,
      key = axesKey(mode),
      thermo = field !== 'r';
    const active = hasSelection(this.view),
      full = this.full?.key === key ? this.full : null;
    const sub = active && this.selected?.key === key ? this.selected : null,
      planet = this.planet?.key === key ? this.planet : null;
    const current = active ? sub : full,
      scope = active ? 'selected' : 'base';
    // The brush is moving: what is drawn for the selection, if anything, belongs to where the brush rested last.
    const awaited = active && this.dragging && sub?.revision !== this.view.revision;
    const progress = this.progress[scope] ?? (!full ? this.progress.base : null),
      error = this.errors[scope] || this.errors.base;
    const title = field === 'r' && mode.inverse ? 'Enclosed mass at radius' : quantities[field].name;
    if ($('focus-profile-title').textContent !== title) $('focus-profile-title').textContent = title;
    $('profile-forward').textContent = thermo ? quantities[field].symbol + '(m)' : 'R(m)';
    $('profile-inverse').textContent = thermo ? quantities[field].symbol + '(r)' : 'm(r)';
    $('profile-forward').title = quantities[field].name + ' at enclosed mass';
    $('profile-inverse').title = (thermo ? quantities[field].name : 'Enclosed mass') + ' at radius';
    $('profile-iron').hidden = thermo;
    $('field-scale').hidden = !thermo || field === 'g';
    $('field-scale').setAttribute('aria-pressed', String(chart.isFieldLog()));
    $('profile-mass-scale').hidden = thermo && mode.inverse;
    $('radius-selection-key').hidden = !active;
    $('radius-planet-key').hidden = this.drawId == null;
    $('radius-planet-state').textContent =
      planet?.error || (this.drawId != null && !planet?.curves ? 'Computing…' : '');
    const label = (p) =>
      p
        ? count(p.structures.length) +
          (p.preview ? ' preview profiles' : p.exact ? ' profiles · all draws' : ' profiles')
        : '';
    $('radius-full-n').textContent = label(full);
    $('radius-selected-n').textContent = label(sub);
    this.figure.classList.toggle('has-selection', active);
    this.figure.classList.toggle('stale', !!(this.stale?.full || this.stale?.selected));
    let note;
    if (error) note = error;
    else if (!this.ready) note = this.message || 'Waiting for posterior draws…';
    else if (awaited) note = 'The profiles of the selection follow when the brush rests.';
    else if (progress) {
      const work = profileStep(progress);
      note = work.label + ' · ' + work.detail;
    } else if (current?.preview)
      note = this.dragging ? 'Preview from the full posterior.' : 'Sampling the selected posterior…';
    else if (current?.exact && !current.total)
      note = active ? 'The selection contains no retained planets.' : 'No retained planets to profile.';
    else if (current)
      note =
        (current.exact
          ? 'All ' + count(current.total) + ' retained draws with original weights.'
          : count(current.budget) +
            ' weighted draws from ' +
            count(current.total) +
            (this.view?.member ? ' retained system realizations.' : ' retained planets.')) +
        (current.structures.length ? '' : ' No supported profile for this population.');
    else note = 'Computing interior profiles…';
    for (const [name, p] of [
      ['Full posterior', full],
      ['Selection', sub],
    ]) {
      const missed = (p?.outsideWeight || 0) + (p?.failedWeight || 0);
      if (missed)
        note +=
          ' ' +
          name +
          ' excludes ' +
          Number((100 * missed).toPrecision(3)) +
          '% of sampled weight (' +
          [
            p.outsideWeight ? 'outside the profile model’s range' : '',
            p.failedWeight ? 'undefined structure' : '',
          ]
            .filter(Boolean)
            .join(', ') +
          ').';
    }
    if ($('radius-status').textContent !== note) $('radius-status').textContent = note;
    $('profile-display-note').textContent =
      !error && ((this.full && !full) || (active && this.selected && !sub))
        ? 'Updating the profile coordinates…'
        : '';
    const more = $('radius-more');
    more.hidden = !error && (!current?.more || current.preview || this.dragging);
    more.disabled = !error && !!progress;
    if (!more.hidden)
      more.textContent = error
        ? 'Retry interior profiles'
        : 'Refine further · ' + count(Math.min(current.total, current.budget * 2)) + ' draws';
    this.figure.dataset.field = field;
    this.figure.dataset.phase = error
      ? 'error'
      : !full
        ? 'pending'
        : !active
          ? full.structures.length
            ? 'full'
            : 'empty'
          : !sub
            ? 'pending-selection'
            : sub.preview
              ? 'preview'
              : sub.structures.length
                ? 'selected'
                : 'empty';
    chart.draw(full, sub, active, planet?.curves?.[field], this.drawId);
    this.gallery.draw(chart, full, sub, active, planet?.curves);
  }
}
