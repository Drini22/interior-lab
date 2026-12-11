import { PairPlot } from './plot.mjs';
import { TrianglePlot } from './triangle-plot.mjs';
import { summarizeIndexed } from './parallel-summary.mjs';
import { fields, fromCase } from './measurements.mjs';
import { HOST, number, valueText, variables } from './posterior.mjs';
import { hostFields, summarizeHost } from './system-posterior.mjs';

const $ = (id) => document.getElementById(id);
export const planetFields = fields.slice(0, 3),
  starFields = fields.slice(3);
export function measurements(source, group) {
  return Object.fromEntries(group.flatMap((f) => [f.key, f.key + '_error'].map((k) => [k, source[k]])));
}
export function wholeSystems(cases) {
  const groups = new Map(),
    systems = new Map();
  for (const c of cases) {
    if (!groups.has(c.system)) groups.set(c.system, []);
    groups.get(c.system).push(c);
  }
  for (const list of groups.values()) {
    const first = list[0],
      id = first.id.replace(/-[a-z]$/, ''),
      name = first.title.replace(/\s+[a-z]$/i, '');
    systems.set(id, {
      id,
      name,
      host: measurements(fromCase(first), starFields),
      members: list.map((c) => ({
        key: c.id,
        name: c.title,
        ...measurements(fromCase(c), planetFields),
      })),
    });
  }
  return systems;
}
function tag(name, text, cls) {
  const e = document.createElement(name);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
const compositionAxes = [0, 1, 2, 3];
function hostMarginals(summary) {
  if (!summary) return null;
  const { host, hostMoments: moments } = summary;
  return {
    moments,
    limits: host.map((h) => h.limits),
    hist: host.map((h) => h.hist),
    quantiles: host.map((h) => h.quantiles),
    means: host.map((h) => h.mean),
    weight: host[0].weight,
  };
}
// What the marks of a composition triangle mean. The colours are the chart's own, in either appearance.
const TRIANGLE_KEY =
  '<p class="triangle-key">' +
  '<span><svg viewBox="0 0 26 12" aria-hidden="true"><line class="level" x1="1" y1="6" x2="25" y2="6"/></svg>' +
  'Radius of the median planet</span>' +
  '<span><svg viewBox="0 0 26 12" aria-hidden="true"><rect class="band" x="1" y="1" width="24" height="10"/>' +
  '<line class="edge" x1="1" y1="1" x2="25" y2="1"/><line class="edge" x1="1" y1="11" x2="25" y2="11"/>' +
  '<line class="measured" x1="1" y1="6" x2="25" y2="6"/></svg>Measured radius ± 1σ</span>' +
  '<span><svg viewBox="0 0 26 12" aria-hidden="true"><line class="limit" x1="1" y1="6" x2="25" y2="6"/></svg>' +
  'Largest core for the median star</span>' +
  '<span><svg viewBox="0 0 26 12" aria-hidden="true"><rect class="outside" x="1" y="1" width="24" height="10"/>' +
  '<path class="outside-lines" d="M3 11 11 1M9 11 17 1M15 11 23 1"/></svg>Outside the prior</span>' +
  '<span>Shares of the planet without its H/He</span></p>';
function matrixLayout(plot, toggle, correlation, expanded, name) {
  const n = plot.axes.length;
  plot.compact = !expanded;
  toggle.textContent = (expanded ? 'Hide ' : 'Show ') + n + '×' + n;
  toggle.setAttribute('aria-expanded', String(expanded));
  toggle.setAttribute('aria-label', toggle.textContent + ' joint plot for ' + name);
  correlation.hidden = !expanded;
  plot.schedule();
}
function correlationControl(plot, button, controls, name, view) {
  const group = tag('div', null, 'correlation-controls'),
    cutoff = tag('label', 'Dim |r| below', 'correlation-cutoff');
  const input = tag('input');
  input.type = 'number';
  input.min = '0';
  input.max = '1';
  input.step = '0.01';
  input.value = view.correlationCutoff;
  input.title = 'Shared cutoff from 0 to 1, applied to the unrounded magnitude of r.';
  input.setAttribute('aria-label', 'Dim correlations below this absolute r');
  input.oninput = () => {
    const v = input.valueAsNumber;
    if (Number.isFinite(v) && v >= 0 && v <= 1) view.setCorrelationCutoff(v, input);
  };
  input.onchange = () => {
    input.value = view.correlationCutoff;
  };
  plot.correlationCutoff = view.correlationCutoff;
  cutoff.append(input);
  button.replaceWith(group);
  group.append(cutoff, button);
  group.hidden = true;
  button.hidden = false;
  button.type = 'button';
  button.title = 'Weighted Pearson r and least-squares fit in the plotted coordinates.';
  button.setAttribute('aria-controls', controls);
  function update() {
    cutoff.hidden = !plot.showCorrelation;
    button.textContent = plot.showCorrelation ? 'Hide correlation' : 'Show correlation';
    button.setAttribute('aria-label', button.textContent + ' for ' + name);
    button.setAttribute('aria-pressed', String(plot.showCorrelation));
  }
  button.onclick = () => {
    plot.showCorrelation = !plot.showCorrelation;
    update();
    plot.schedule();
  };
  update();
  return group;
}
export class SystemView {
  constructor(select, brush, inspectDraw) {
    this.select = select;
    this.brush = brush;
    this.inspectDraw = inspectDraw;
    this.planetCells = new Map();
    this.markers = { prior: false, likelihood: false, median: false, mean: false, interval: false };
    this.axes = [...variables.keys()];
    this.tool = 'box';
    this.correlationCutoff = 0.3;
    // The planets whose composition triangle is open, and the catalogue's constants its lines need.
    this.triangles = new Set();
    this.constants = null;
    this.hostPlot = new PairPlot($('host-plot'), brush, inspectDraw, hostFields);
    this.hostPlot.member = HOST;
    this.hostPlot.markers = this.markers;
    this.hostCorrelation = correlationControl(
      this.hostPlot,
      $('host-correlation'),
      'system-host-distributions',
      'the host star',
      this,
    );
    $('host-matrix-toggle').onclick = () => this.showHostMatrix(this.hostPlot.compact);
    this.overlay = $('plot-overlay');
  }
  get joint() {
    return this.system?.members.length > 1;
  }
  get member() {
    return this.system.members.find((p) => p.key === this.focus);
  }
  get activePlot() {
    return this.planetCells.get(this.focus)?.plot;
  }
  *plots() {
    yield this.hostPlot;
    for (const row of this.planetCells.values()) yield row.plot;
  }
  get dragging() {
    for (const plot of this.plots()) if (plot.drag) return true;
    return false;
  }
  start(system, focus) {
    const reuse =
      system.id === this.system?.id &&
      focus === this.focus &&
      system.members.length === this.planetCells.size &&
      system.members.every((p) => this.planetCells.get(p.key)?.button.textContent === p.name);
    this.system = system;
    if (reuse) return;
    this.record = this.base = this.selected = this.cloud = this.expanded = null;
    for (const row of this.planetCells.values()) {
      row.plot.dispose();
      row.triangle.dispose();
    }
    this.planetCells.clear();
    const rows = $('system-planet-rows');
    rows.replaceChildren();
    $('member-control').hidden = !this.joint;
    $('system-inspection').hidden = true;
    $('whole-title').textContent = this.joint ? 'Shared host star' : 'Host star';
    $('member-focus').replaceChildren(...system.members.map((p) => new Option(p.name, p.key)));
    for (const [i, p] of system.members.entries()) {
      const row = tag('section', null, 'planet-row'),
        button = tag('button', p.name, 'system-member'),
        expand = tag('button', '', 'outline matrix-toggle'),
        correlation = tag('button', '', 'outline correlation-toggle'),
        shape = tag('button', null, 'outline triangle-toggle'),
        wrap = tag('div', null, 'plot-wrap'),
        triangleBox = tag('div', null, 'triangle-wrap'),
        canvas = tag('canvas');
      row.dataset.planet = p.key;
      row.setAttribute('aria-label', p.name + ' posterior');
      wrap.id = 'planet-distribution-' + i;
      button.type = expand.type = shape.type = 'button';
      triangleBox.id = 'planet-triangle-' + i;
      triangleBox.hidden = true;
      triangleBox.innerHTML = TRIANGLE_KEY;
      shape.innerHTML =
        '<svg viewBox="0 0 20 18" aria-hidden="true"><path d="M10 2.4 17.8 15.8H2.2Z"/></svg>';
      shape.title = 'Core, mantle and water of the draws as a triangle, with the lines of equal radius';
      shape.setAttribute('aria-controls', triangleBox.id);
      shape.onclick = () => this.showTriangle(p.key, !this.triangles.has(p.key));
      button.dataset.member = p.key;
      button.title = 'View interior profiles for ' + p.name;
      button.setAttribute('aria-controls', 'radius-figure');
      button.onclick = () => this.select(p.key);
      expand.setAttribute('aria-controls', wrap.id);
      expand.onclick = () => this.showMatrix(this.expanded === p.key ? null : p.key);
      canvas.tabIndex = 0;
      canvas.setAttribute(
        'aria-label',
        p.name +
          ' posterior. Drag to brush. Use Enter or the arrow keys to inspect a draw, or Escape to clear.',
      );
      wrap.append(canvas);
      row.append(button, correlation, shape, expand, wrap, triangleBox);
      rows.append(row);
      const member = this.joint ? p.key : null;
      const plot = new PairPlot(canvas, this.brush, this.inspectDraw);
      plot.member = member;
      plot.markers = this.markers;
      plot.tool = this.tool;
      const controls = correlationControl(plot, correlation, wrap.id, p.name, this);
      const triangle = new TrianglePlot(triangleBox, plot, () => this.triangleContext(p.key), this.inspectDraw);
      plot.companion = triangle;
      this.planetCells.set(p.key, { button, correlation: controls, expand, shape, wrap, plot, triangle });
      this.showTriangle(p.key, this.triangles.has(p.key));
    }
    this.setFocus(focus);
  }
  setFocus(key) {
    if (this.focus !== key) this.expanded = null;
    this.focus = key;
    $('member-focus').value = key;
    for (const [k, r] of this.planetCells) {
      r.button.setAttribute('aria-pressed', String(k === key));
      if (k !== key) r.plot.canvas.removeAttribute('id');
    }
    const active = this.planetCells.get(key);
    active.plot.canvas.id = 'plot';
    active.wrap.append(this.overlay);
    $('profile-member-name').textContent = active.button.textContent;
    this.layout();
  }
  showMatrix(key) {
    if (key != null && key !== this.focus) this.select(key);
    this.expanded = key;
    this.layout();
  }
  // The composition triangle of one planet, under its histograms. Each planet has its own.
  showTriangle(key, open) {
    const row = this.planetCells.get(key);
    if (!row) return;
    if (open) this.triangles.add(key);
    else this.triangles.delete(key);
    const name = row.button.textContent;
    row.shape.setAttribute('aria-expanded', String(open));
    row.shape.setAttribute('aria-label', (open ? 'Hide' : 'Show') + ' composition triangle for ' + name);
    row.triangle.show(open);
  }
  get triangleOpen() {
    for (const key of this.triangles) if (this.planetCells.has(key)) return true;
    return false;
  }
  // What a triangle needs beyond its planet's draws: the measurements of the planet and of its star, and the
  // summary of the host draws shown, for the star at their medians.
  triangleContext(key) {
    return {
      member: this.system.members.find((p) => p.key === key),
      star: this.system.host,
      host: (this.selected ?? this.base)?.host,
      constants: this.constants,
    };
  }
  showHostMatrix(expanded) {
    matrixLayout(
      this.hostPlot,
      $('host-matrix-toggle'),
      this.hostCorrelation,
      expanded,
      'the host star',
    );
    $('host-brush-tools').hidden = $('host-pick-hint').hidden = !expanded;
  }
  setCorrelationCutoff(value, source) {
    this.correlationCutoff = value;
    for (const plot of this.plots()) plot.correlationCutoff = value;
    for (const input of document.querySelectorAll('.correlation-cutoff input'))
      if (input !== source) input.value = value;
    this.redraw();
  }
  layout() {
    for (const [key, { plot, expand, correlation, button }] of this.planetCells) {
      plot.axes = this.axes;
      matrixLayout(plot, expand, correlation, key === this.expanded, button.textContent);
    }
  }
  setCloud(members, host) {
    this.cloud = {
      members,
      host,
      ordered: host.map((values) =>
        Uint32Array.from(values, (_, i) => i).sort((a, b) => values[a] - values[b]),
      ),
    };
    const focus = members[this.focus];
    // The host and planet columns share the same resampled realization indices.
    this.hostPlot.data = { n: focus.n, cloud: focus.cloud, columns: host };
    for (const [key, d] of Object.entries(members)) {
      d.host = (axis, i) => host[axis][i];
      d.cloud = focus.cloud;
      this.planetCells.get(key).plot.data = d;
    }
  }
  preview(selection, source) {
    if (!this.cloud || !this.base || !selection.mask) return;
    const { members, host, ordered } = this.cloud,
      posterior = {};
    for (const [key, d] of Object.entries(members)) {
      const projected = d.projectSelection(selection, members[this.focus]);
      posterior[key] = summarizeIndexed(d, projected, this.base.members[key]);
    }
    const stars = summarizeHost(host, ordered, selection.mask, selection.weight, this.base);
    this.update(this.base, { members: posterior, ...stars }, source, true);
  }
  clear(message) {
    this.base = this.selected = this.cloud = null;
    this.previewing = false;
    for (const plot of this.plots()) plot.reset();
    $('system-scope').textContent = message;
  }
  update(base, selected, source, updating = false) {
    this.base = base;
    this.selected = selected;
    this.previewing = updating && !!selected;
    for (const plot of this.plots()) plot.approximate = this.previewing;
    const shown = selected ?? base;
    $('system-scope').textContent = !base?.hosts
      ? 'No supported host draws for these measurements'
      : this.previewing
        ? 'Brush preview · ' + source
        : updating
          ? 'Updating selection…'
          : selected && !selected.hosts
            ? 'No draws match this selection'
            : (source ? 'Selection · ' + source : 'Full posterior') +
              ' · ' +
              (shown.hosts ?? 0).toLocaleString('en-US') +
              (this.system.members.length === 1 ? ' contributing host draws' : ' shared hosts');
    this.hostPlot.base = hostMarginals(base);
    this.hostPlot.distribution = selected ? hostMarginals(selected) : this.hostPlot.base;
    for (const [key, { plot }] of this.planetCells) {
      plot.base = base.members[key];
      plot.data.limits = plot.base.limits;
      plot.distribution = shown.members[key];
    }
    this.redraw();
  }
  selection(mask, area) {
    for (const plot of this.plots()) {
      plot.sel = mask;
      plot.brush = area;
      plot.schedule();
    }
  }
  setPrior(stellar, prior) {
    if (this.prior === prior && this.hostPlot.stellarReference === stellar) return;
    this.prior = prior;
    this.hostPlot.stellarReference = stellar;
    for (const [key, { plot }] of this.planetCells) plot.prior = prior?.members[key];
    this.redraw();
  }
  inspect(record) {
    this.record = record;
    this.hostPlot.inspectedValues = record?.host;
    for (const [key, { plot }] of this.planetCells) plot.inspectedValues = record?.members[key];
    const box = $('system-inspection');
    box.hidden = !record;
    if (record) {
      const values = record.host.map(
        (v, i) =>
          hostFields[i][0] +
          ' ' +
          number(v, i === 2 ? 0 : 4) +
          (hostFields[i][1] ? ' ' + hostFields[i][1] : ''),
      );
      box.replaceChildren(
        tag(
          'strong',
          'System draw ' +
            record.systemId.toLocaleString('en-US') +
            ' · host draw ' +
            record.hostId.toLocaleString('en-US'),
        ),
        tag('p', values.join(' · ')),
      );
      for (const p of this.system.members) {
        const x = record.members[p.key];
        box.append(
          tag(
            'p',
            [
              p.name,
              ...compositionAxes.map(
                (axis) =>
                  (axis === 3 ? 'H/He envelope' : variables[axis].name) + ' ' + valueText(axis, x[axis]),
              ),
            ].join(' · '),
          ),
        );
      }
    }
    this.redraw();
  }
  setInspectedIndex(index) {
    for (const plot of this.plots()) plot.inspected = index;
  }
  redraw() {
    for (const plot of this.plots()) plot.schedule();
  }
}
