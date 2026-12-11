import { SINGLE_DRAWS, singleBudgets } from './engine.mjs';
import { systemBudgets, systemProposals } from './system-posterior.mjs';

const $ = (id) => document.getElementById(id);
const numbers = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
const count = (n) => numbers.format(n);
const keys = ['sampling', 'inspected', 'selected', 'filter', 'original', 'base', 'prior'];
const names = {
  base: 'Full posterior',
  selected: 'Selection',
  inspected: 'Inspected draw',
  filter: 'Posterior view',
  original: 'Original measurements',
  prior: 'Physical prior',
};

function write(element, value) {
  if (element.textContent !== value) element.textContent = value;
}
function meter(element, job) {
  element.hidden = job?.state !== 'busy';
  if (Number.isFinite(job?.fraction)) element.value = Math.min(1, Math.max(0, job.fraction));
  else element.removeAttribute('value');
}
export function profileStep(m) {
  const pass = count(m.target) + '-draw pass';
  if (m.phase === 'draws') return { state: 'busy', label: 'Preparing profile draws', detail: pass };
  if (m.phase === 'evaluate' || (m.phase == null && m.count != null)) {
    const short = count(m.done) + ' / ' + count(m.count) + ' new profiles';
    return {
      state: 'busy',
      label: 'Calculating profiles',
      short,
      detail: short + ' · ' + pass,
      fraction: m.count ? m.done / m.count : null,
    };
  }
  const grid = m.grid === 'atmosphere' ? 'atmospheric' : 'interior';
  return {
    state: 'busy',
    label: m.preview ? 'Previewing profile bands' : 'Building profile bands',
    detail: m.count ? count(m.done) + ' / ' + count(m.count) + ' ' + grid + ' coordinates' : pass,
    fraction: m.count ? m.done / m.count : null,
  };
}

export class CpuActivity {
  constructor() {
    this.jobs = new Map();
    this.rows = new Map();
    for (const [key, name] of Object.entries(names)) {
      const root = document.createElement('div'),
        heading = document.createElement('div');
      const label = document.createElement('span'),
        status = document.createElement('strong');
      const detail = document.createElement('small'),
        progress = document.createElement('progress');
      root.className = 'work-row';
      root.dataset.task = key;
      label.textContent = name;
      progress.max = 1;
      progress.setAttribute('aria-label', name + ' progress');
      heading.append(label, status);
      root.append(heading, detail, progress);
      $(['prior', 'filter', 'original'].includes(key) ? 'other-tasks' : 'profile-tasks').append(root);
      this.rows.set(key, { root, status, detail, progress });
      root.hidden = true;
    }
    const panel = $('cpu-activity');
    document.addEventListener('pointerdown', (event) => {
      if (panel.open && !panel.contains(event.target)) panel.open = false;
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && panel.open) {
        panel.open = false;
        if (panel.contains(document.activeElement)) $('cpu-toggle').focus();
      }
    });
    this.sampling('Starting engine', 'busy');
  }
  context(system, member, budget, joint) {
    this.system = system;
    this.member = member;
    this.joint = joint;
    this.fixed = joint || budget === 'atlas';
    const plan = singleBudgets[budget];
    this.goal = this.fixed ? (joint ? systemBudgets[budget] : plan.cap) : plan.target;
    const policy = this.fixed
      ? count(this.goal) + ' host stars'
      : count(this.goal) + ' effective planet draws, up to ' + count(plan.cap) + ' host stars';
    write(
      $('budget-description'),
      policy + ' · ' + (joint ? systemProposals : SINGLE_DRAWS) + ' proposals per planet per host',
    );
    this.schedule();
  }
  // Graphics-card mode is on: sampling is reported as the card's.
  mode(card) {
    this.card = card;
    this.schedule();
  }
  clearMetrics() {
    for (const id of [
      'stars',
      'host-ess',
      'ess',
      'retained-count',
      'latency',
      'lane-count',
      'chart-time',
    ])
      write($(id), '—');
  }
  sampling(label, state, packet, message = '') {
    write($('run-state'), label);
    $('run-state').className = 'status ' + state;
    let detail = message,
      fraction = null;
    if (packet) {
      for (const [id, value] of [
        ['stars', packet.stars],
        ['ess', packet.drawEss],
        ['host-ess', packet.hostEss],
        ['retained-count', packet.base?.count ?? packet.retained],
        ['lane-count', packet.workers],
      ])
        if (id === 'lane-count' && packet.card) continue;
        else if (Number.isFinite(value)) write($(id), count(value));
        else if (packet.type === 'sampling-progress') write($(id), '—');
      // A run on the graphics card names the card where a run on the processor counts its workers.
      if (packet.card !== undefined) {
        write($('lane-label'), packet.card ? 'Sampled on' : 'Sampling workers');
        if (packet.card) write($('lane-count'), packet.card);
      }
      if (Number.isFinite(packet.ms)) write($('latency'), count(packet.ms) + ' ms');
      if (!packet.summarizing && this.goal) {
        const done = this.fixed ? packet.stars : packet.ess;
        if (Number.isFinite(done)) {
          detail =
            count(done) +
            ' / ' +
            count(this.goal) +
            (this.fixed ? ' host stars' : ' effective planet draws');
          if (state === 'busy') fraction = Math.min(1, done / this.goal);
          if (packet.done && this.fixed && !this.joint)
            detail += ' · ' + count(packet.ess) + ' effective planet draws';
        }
      }
      if (packet.summarizing) detail = count(packet.stars) + ' host stars sampled';
    }
    const job = { state, label, detail, fraction, card: packet?.card ? true : packet?.card === null ? false : this.jobs.get('sampling')?.card };
    meter($('sampling-progress'), job);
    write($('sampling-work'), detail);
    $('sampling-work').hidden = !detail;
    this.set('sampling', job);
  }
  profiles(p) {
    const selected = !!(p.view?.brush || p.view?.filters.length);
    for (const [key, result] of [
      ['base', p.full],
      ['selected', p.selected],
    ]) {
      let job = null;
      if (key === 'base' || selected) {
        const work = p.progress[key],
          error = p.errors[key] || p.errors.base;
        if (error) job = { state: 'error', label: 'Profiles unavailable', detail: error };
        // The profile worker says who computes the batch in hand: the card in graphics-card mode, unless the batch
        // is small or the card unusable. The draws of the profiles and their bands are the processor's work.
        else if (work) job = { ...profileStep(work), card: !!work.card };
        else if (!p.ready) job = { state: 'waiting', label: 'Waiting for sampling' };
        else if (key === 'selected' && p.dragging) job = { state: 'waiting', label: 'Brush preview' };
        else if (result && !result.preview)
          job = {
            state: 'ready',
            label: result.structures.length ? 'Ready' : 'Empty',
            detail:
              count(result.structures.length) +
              ' usable profiles · ' +
              count(result.exact ? result.total : result.budget) +
              ' draws',
          };
        else job = { state: 'busy', label: 'Preparing profile draws' };
      }
      this.set(key, job);
    }
    const inspect = p.pendingPick
      ? { state: 'busy', label: 'Finding a profile' }
      : p.drawId == null
        ? null
        : p.planet?.error || (!p.worker && p.errors.base)
          ? { state: 'error', label: 'Profile unavailable', detail: p.planet?.error || p.errors.base }
          : p.planet?.curves
            ? { state: 'ready', label: 'Ready' }
            : { state: 'busy', label: 'Calculating inspected profile' };
    this.set('inspected', inspect);
  }
  set(key, job) {
    const old = this.jobs.get(key);
    if (
      old?.state === job?.state &&
      old?.label === job?.label &&
      old?.detail === job?.detail &&
      old?.fraction === job?.fraction
    )
      return;
    if (job) this.jobs.set(key, job);
    else this.jobs.delete(key);
    this.schedule();
  }
  schedule() {
    if (!this.frame)
      this.frame = requestAnimationFrame(() => {
        this.frame = 0;
        this.paint();
      });
  }
  paint() {
    write($('cpu-system'), this.system ?? '');
    write($('cpu-member'), this.member ?? '');
    const active = keys.filter((k) => this.jobs.get(k)?.state === 'busy');
    const key = active[0] ?? keys.find((k) => this.jobs.get(k)?.state === 'error');
    const lead = this.jobs.get(key);
    const subject = ['base', 'selected', 'inspected'].includes(key) ? this.member : this.system;
    $('cpu-activity').dataset.state = lead?.state ?? 'ready';
    // In graphics-card mode the sampling of a run is the card's work (unless the run says otherwise: one planet
    // followed by a knob stays with the workers), and so is the model of the profiles.
    const unit = (key === 'sampling' ? (lead?.card ?? this.card) : lead?.card) ? 'GPU' : 'CPU';
    write($('cpu-task'), lead ? (active.length ? unit + ' · ' : '') + lead.label : (this.card ? 'GPU' : 'CPU') + ' idle');
    const scope = key === 'selected' ? 'selection' : '';
    const extra = active.length > 1 ? '+' + (active.length - 1) + ' more' : '';
    const detail =
      lead?.short ??
      lead?.detail ??
      (this.jobs.get('sampling')?.state === 'empty' ? 'No supported draws' : '');
    write($('cpu-context'), [subject, scope, detail, extra].filter(Boolean).join(' · '));
    const percent = $('cpu-percent');
    percent.hidden = !Number.isFinite(lead?.fraction);
    write(percent, percent.hidden ? '' : Math.floor(100 * lead.fraction) + '%');
    for (const [id, row] of this.rows) {
      const job = this.jobs.get(id);
      row.root.hidden = !job;
      if (!job) continue;
      row.root.dataset.state = job.state;
      write(row.status, job.label);
      write(row.detail, job.detail ?? '');
      row.detail.hidden = !job.detail;
      meter(row.progress, job);
    }
    $('other-tasks').hidden = !['prior', 'filter', 'original'].some((key) => this.jobs.has(key));
  }
}
