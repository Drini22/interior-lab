import { parameters } from './measurements.mjs';
import { HISTOGRAM_BINS, HOST, Posterior } from './posterior.mjs';
import { hostForRows, singleSystemSummary } from './single-hosts.mjs';
import { commonLimits, plotLimits, pooledBins, singleBinPart } from './comparison-bins.mjs';

const $ = (id) => document.getElementById(id);
const initialView = { revision: 0, filters: [], brush: null };
function source(worker, packet, summary, member) {
  const lookup = packet.lookup && Object.assign(Object.create(Posterior.prototype), packet.lookup);
  if (lookup) lookup.host = hostForRows(packet.hostData.columns, lookup.drawIds);
  return {
    worker,
    id: packet.id,
    member,
    limits: plotLimits(summary),
    weight: packet.base.weight,
    lookup,
    hosts: lookup && packet.hostData.columns,
  };
}

export class OriginalComparison {
  constructor(overview, activity) {
    this.overview = overview;
    this.activity = activity;
    this.button = $('show-original');
    this.note = $('original-note');
    this.token = 0;
    this.view = initialView;
    this.button.onclick = () => {
      this.active = !this.active;
      this.button.setAttribute('aria-pressed', String(this.active));
      if (this.active) this.start();
      else this.stop();
    };
  }
  status(message, job = null) {
    this.note.textContent = message;
    this.note.hidden = !message;
    this.activity.set('original', job);
  }
  // What is drawn stays until its successor is ready (``shown``): while the posterior follows a knob or a brush, the
  // outline of the original measurements is replaced in place and never taken away in between.
  paint(pair = null) {
    this.shown = pair;
    document.body.classList.toggle('with-original', !!pair?.original.weight);
    for (const plot of this.overview.plots()) {
      const key = plot.member ?? this.reference?.members[0].key;
      const item = this.grid && {
        limits: this.grid[key],
        current: pair?.current.hist[key],
        original: pair?.original.hist[key],
        weights: pair && [pair.current.weight, pair.original.weight],
      };
      if (plot.comparison || item) {
        plot.comparison = item;
        plot.schedule();
      }
    }
  }
  invalidate() {
    this.token++;
    clearTimeout(this.timer);
    this.pending = null;
  }
  stop() {
    this.invalidate();
    this.worker?.terminate();
    this.worker = this.original = this.grid = null;
    this.paint();
    this.status('');
  }
  // ``gpu``: the run of the current measurements samples on the graphics card; the original ones do the same, so that
  // the two outlines differ by the measurements only.
  configure(system, reference, budget, constants, valid, gpu = false) {
    const differentSystem = system.id !== this.reference?.id;
    const differentBudget = budget !== this.budget || gpu !== this.gpu;
    this.gpu = gpu;
    const matching =
      reference?.members.length === system.members.length &&
      system.members.every((p, i) => p.key === reference.members[i].key);
    this.reference = reference;
    this.constants = constants;
    this.budget = budget;
    // A switch the user sets at any time, whether or not a measurement was changed: without a change the outline lies on
    // the posterior itself. It stays as set through changes, a reset and inputs that are not valid for a moment; another
    // system switches it off.
    this.button.disabled = !matching;
    this.button.title = matching
      ? 'Overlay the posterior from the original system measurements'
      : 'Compare runs with the same planets';
    if (differentSystem || !matching) this.active = false;
    this.button.setAttribute('aria-pressed', String(!!this.active));
    // An outline on screen stays, and bins on their way for the run in flight still count, while the posterior follows
    // a change of the same system: its successor replaces it when the next picture of the posterior arrives.
    const following = this.active && valid && !differentBudget && !!this.shown;
    if (!following) this.current = null;
    if (!this.active || differentBudget) this.stop();
    else if (!following) {
      this.invalidate();
      this.grid = null;
      this.paint();
    }
    if (!this.active) return;
    if (!this.worker) this.start();
    else if (this.original && !this.shown) this.status('Waiting for updated posterior…');
  }
  start() {
    const { members, host } = this.reference;
    try {
      const original = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
      this.worker = original;
      this.status('Sampling original measurements…', {
        state: 'busy',
        label: 'Sampling original measurements',
      });
      original.onerror = (e) => {
        if (this.worker === original) this.fail(e.message);
      };
      original.onmessage = ({ data: p }) => {
        if (this.worker !== original) return;
        if (p.type === 'comparison-bins') return this.receive('original', p);
        if (p.type === 'gpu-status') return; // a card that failed here fell back to the workers for this run
        if (p.error) return this.fail(p.error);
        if (p.type === 'sampling-progress') {
          this.status('Sampling original measurements…', {
            state: 'busy',
            label: 'Sampling original measurements',
            fraction: p.progress,
          });
        } else if (p.type === 'snapshot' && p.done) {
          const key = members[0].key;
          this.original = source(
            original,
            p,
            p.systemBase ?? singleSystemSummary(p.hostData, key, p.base, p.hostData.weights),
            key,
          );
          this.prepare();
        }
      };
      const rows = members.map((p) => ({
        key: p.key,
        obs: parameters({ ...host, ...p }, this.constants),
      }));
      original.postMessage({
        id: 1,
        member: members[0].key,
        budget: this.budget,
        gpu: this.gpu,
        view: initialView,
        solarInJupiter: this.constants.MSUN_MJUP,
        ...(rows.length === 1 ? { obs: rows[0].obs } : { members: rows }),
      });
    } catch (error) {
      this.fail(error.message);
    }
  }
  fail(message) {
    const settled = this.onPainted;
    this.onPainted = null;
    this.stop();
    settled?.();
    this.active = false;
    this.button.setAttribute('aria-pressed', 'false');
    this.status('Original comparison unavailable. ' + (message || 'Try again.'), {
      state: 'error',
      label: 'Original comparison unavailable',
    });
  }
  snapshot(worker, packet, summary, view) {
    this.view = view;
    this.current = source(worker, packet, summary, this.reference.members[0].key);
    this.prepare();
  }
  prepare() {
    if (!this.active || !this.original) return;
    if (!this.current) {
      if (!this.shown) this.status('Waiting for updated posterior…');
      return;
    }
    this.grid =
      this.original.weight && this.current.weight
        ? commonLimits(this.current.limits, this.original.limits)
        : this.current.weight
          ? this.current.limits
          : this.original.limits;
    this.select(this.view);
  }
  select(view, dragging = false) {
    this.view = view;
    if (!this.grid || !this.current || !this.original) return;
    this.invalidate();
    const replacing = !!this.shown;
    if (!replacing) {
      this.paint();
      this.status('Comparing original measurements…', { state: 'busy', label: 'Comparing histograms' });
    }
    const token = this.token;
    const ask = () => {
        this.pending = {};
        for (const side of ['current', 'original']) {
          const { member, id, worker, lookup, hosts, weight } = this[side];
          const query = { type: 'comparison-bins', id, token, member, view, limits: this.grid };
          try {
            if (!weight) {
              const hist = Object.fromEntries(
                Object.entries(this.grid).map(([key, limits]) => [
                  key,
                  limits.map(() => new Float64Array(HISTOGRAM_BINS * (key === HOST ? 1 : 3))),
                ]),
              );
              this.receive(side, { token, bins: { weight: 0, hist } });
            } else if (lookup) {
              this.receive(side, {
                token,
                bins: pooledBins([singleBinPart(lookup, lookup.drawIds, query)], hosts, query),
              });
            } else worker.postMessage(query);
          } catch (error) {
            this.fail(error.message);
            return;
          }
        }
    };
    // A picture already on screen is replaced as soon as both sides are binned; an empty one waits a moment as before.
    if (replacing && !dragging) ask();
    else this.timer = setTimeout(ask, dragging ? 55 : 0);
  }
  receive(side, packet) {
    if (!this.pending || packet.token !== this.token) return;
    if (packet.error) return this.fail(packet.error);
    this.pending[side] = packet.bins;
    if (!this.pending.current || !this.pending.original) return;
    this.paint(this.pending);
    const settled = this.onPainted;
    this.onPainted = null;
    this.status(
      !this.original.weight
        ? 'Original measurements have no posterior support.'
        : !this.pending.original.weight
          ? 'No original draws match this selection.'
          : !this.pending.current.weight
            ? 'No current draws. The dashed outline shows the original measurements.'
            : 'Dashed outline · original measurements',
    );
    this.pending = null;
    settled?.();
  }
}
