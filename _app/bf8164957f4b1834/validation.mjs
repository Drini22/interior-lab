import { loadAsset } from './engine.mjs';
import { fieldNames as fields, quantities } from './joint-fields.mjs';

const $ = (id) => document.getElementById(id);
const count = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
const names = {
  independent: 'Independent interpolation',
  interpolation: 'Interpolation',
  thin: 'Thin envelopes',
};
const ranges = { peak: 'Peak', limits: '±3% region', full: 'Full range' };
const lower = 0.97,
  upper = 1.03;
const pct = (value) =>
  value === 0
    ? '0%'
    : (value < 0.001 ? Number(value.toPrecision(2)).toString() : Number(value.toFixed(3)).toString()) +
      '%';
const percentOutside = (item) => pct((100 * item.outsidePlanets) / item.planets);
const n = (value) => count.format(value);
const signedPct = (value) => (value < 0 ? '−' : value > 0 ? '+' : '') + pct(Math.abs(value));
const largestError = (item) => pct(100 * Math.max(1 - item.minimum, item.maximum - 1));

function ratio(value, span) {
  if (value === 1) return '1.00';
  const digits = Math.min(12, Math.max(2, Math.ceil(-Math.log10(span)) + 2));
  return value
    .toFixed(digits)
    .replace(/(\.\d*?[1-9])0+$/, '$1')
    .replace(/\.0+$/, '.00');
}
function html(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}
function svg(tag, attrs, text) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  return el;
}
function textAt(parent, x, y, label, cls, anchor = 'start') {
  parent.append(svg('text', { x, y, 'text-anchor': anchor, class: cls }, label));
}
function line(parent, x1, y1, x2, y2, cls) {
  parent.append(svg('line', { x1, y1, x2, y2, class: cls }));
}

function yLimit(max) {
  const base = 10 ** Math.floor(Math.log10(max || 1));
  return base * ([1, 2, 3, 4, 5, 6, 8, 10].find((v) => v * base >= max) ?? 10);
}

class RatioPlot {
  constructor(root, name, compact) {
    this.root = root;
    this.name = name;
    this.compact = compact;
    this.unit = compact ? 'shells' : 'planets';
    this.svg = svg('svg', { class: 'ratio-svg', role: 'img', tabindex: 0 });
    this.readout = html('output', 'ratio-readout');
    this.readout.id = root.id + '-readout';
    this.svg.setAttribute('aria-describedby', this.readout.id);
    root.append(this.svg, this.readout);
    const point = (event) => {
      if (!this.geometry) return;
      const box = this.svg.getBoundingClientRect();
      const { left, top, bottom, width } = this.geometry;
      const col = Math.floor(((event.clientX - box.left - left) / width) * this.view.count.length);
      const y = event.clientY - box.top;
      this.inspect(y >= top && y <= bottom && col >= 0 && col < this.view.count.length ? col : null);
    };
    this.svg.addEventListener('pointermove', point);
    this.svg.addEventListener('pointerdown', point);
    this.svg.addEventListener('pointerleave', () => this.inspect(null));
    this.svg.addEventListener('blur', () => this.inspect(null));
    this.svg.addEventListener('keydown', (event) => {
      if (!this.view) return;
      const last = this.view.count.length - 1;
      const next = {
        ArrowLeft: (this.index ?? Math.ceil(last / 2)) - 1,
        ArrowRight: (this.index ?? Math.floor(last / 2)) + 1,
        Home: 0,
        End: last,
        Escape: null,
      };
      if (!(event.key in next) || (event.key === 'Escape' && this.index == null)) return;
      event.preventDefault();
      this.inspect(event.key === 'Escape' ? null : Math.max(0, Math.min(last, next[event.key])));
    });
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(root);
  }
  set(item, range) {
    this.item = item;
    this.range = range;
    this.view = item.hist[range];
    this.lastWidth = null;
    this.draw();
  }
  draw() {
    const w = this.root.clientWidth;
    if (!this.view || !w || w === this.lastWidth) return;
    this.lastWidth = w;
    const small = this.compact,
      overview = this.range === 'peak';
    const left = small ? 32 : 40,
      right = w - (small ? 9 : 13),
      top = 18,
      bottom = small ? 97 : 149;
    const height = bottom + 37 + (overview ? 43 : 0),
      width = right - left;
    const v = this.view,
      [lo, hi] = v.bounds,
      span = hi - lo;
    const pos = (q) => left + (width * (q - lo)) / span;
    const content = svg('g', { 'aria-hidden': 'true' });
    this.svg.setAttribute('viewBox', '0 0 ' + w + ' ' + height);
    this.svg.style.height = height + 'px';
    this.svg.setAttribute(
      'aria-label',
      this.name +
        ' model-to-solver ratio histogram. ' +
        n(this.item.samples) +
        ' matched ' +
        this.unit +
        '. ' +
        (small ? 'Each planet has equal weight. ' : '') +
        'Use the arrow keys to inspect bins.',
    );
    this.svg.replaceChildren(content);
    this.geometry = { left, top, bottom, width };
    const ceiling = yLimit(Math.max(...v.percent));
    const shade = (a, b) => {
      if (b > a)
        content.append(
          svg('rect', {
            x: pos(a),
            y: top,
            width: pos(b) - pos(a),
            height: bottom - top,
            class: 'ratio-tail-zone',
          }),
        );
    };
    shade(lo, Math.min(hi, lower));
    shade(Math.max(lo, upper), hi);
    for (const fraction of [0, 0.5, 1]) {
      const y = bottom - (bottom - top) * fraction;
      line(content, left, y, right, y, 'ratio-gridline');
      textAt(content, left - 4, y + 3, pct(fraction * ceiling), 'ratio-tick', 'end');
    }
    this.cursor = svg('rect', {
      y: top,
      width: width / v.count.length,
      height: bottom - top,
      class: 'ratio-bin-focus',
      visibility: 'hidden',
    });
    content.append(this.cursor);
    this.bars = [];
    v.percent.forEach((p, i) => {
      const height = ((bottom - top) * p) / ceiling;
      const bar = svg('rect', {
        x: left + (i * width) / v.percent.length,
        y: bottom - height,
        width: Math.max(0.5, width / v.percent.length - 0.4),
        height,
        class: 'ratio-bar',
      });
      this.bars.push(bar);
      content.append(bar);
      if (this.range !== 'peak' && v.count[i] > 0 && height < 1) {
        const tick = left + ((i + 0.5) * width) / v.percent.length;
        line(content, tick, bottom + 1, tick, bottom + 4, 'ratio-occupied-bin');
      }
    });
    const marks = (parent, x, a, b, y1, y2, labels) => {
      for (const q of [lower, 1, upper]) {
        if (q < a || q > b) continue;
        line(parent, x(q), y1, x(q), y2, q === 1 ? 'ratio-agreement' : 'ratio-threshold');
        if (labels && q !== 1) textAt(parent, x(q), y1 - 4, q.toFixed(2), 'ratio-limit-label', 'middle');
      }
    };
    marks(content, pos, lo, hi, top, bottom, true);
    textAt(content, left, bottom + 15, ratio(lo, span), 'ratio-tick');
    textAt(content, right, bottom + 15, ratio(hi, span), 'ratio-tick', 'end');
    const centre = pos(1);
    const labelSpace = small ? 50 : 46;
    if (centre - left > labelSpace && right - centre > labelSpace)
      textAt(content, centre, bottom + 15, '1.00', 'ratio-one-label', 'middle');
    textAt(
      content,
      (left + right) / 2,
      bottom + 30,
      small ? 'Model / theoretical' : 'Predicted radius / theoretical radius',
      'ratio-axis-title',
      'middle',
    );
    if (overview) {
      const extent = this.item.hist.full;
      const includesLimits = extent.bounds[0] <= lower && extent.bounds[1] >= upper;
      const full = includesLimits ? extent : this.item.hist.limits,
        [a, b] = full.bounds,
        y = bottom + 58,
        h = 12;
      const x = (q) => left + (width * (q - a)) / (b - a),
        max = Math.max(...full.percent);
      textAt(
        content,
        left,
        bottom + 45,
        includesLimits ? 'Full range' : '±3% region',
        'ratio-mini-title',
      );
      content.append(svg('rect', { x: left, y: y - h, width, height: h, class: 'ratio-mini-track' }));
      full.percent.forEach((p, i) => {
        if (!p) return;
        // The overview gives every occupied bin a visible mark, including a singleton.
        const hh = Math.max(1, (h * p) / max);
        content.append(
          svg('rect', {
            x: left + (i * width) / full.percent.length,
            y: y - hh,
            width: width / full.percent.length,
            height: hh,
            class: 'ratio-mini-bar',
          }),
        );
      });
      marks(content, x, a, b, y - h - 1, y + 1, false);
      for (const q of [lower, upper])
        textAt(content, x(q), y + 13, q.toFixed(2), 'ratio-limit-label', 'middle');
    }
    this.index = undefined;
    this.inspect(null);
  }
  inspect(index) {
    if (!this.view || index === this.index) return;
    if (this.index != null) this.bars[this.index]?.classList.remove('ratio-inspected');
    this.index = index;
    const v = this.view,
      [lo, hi] = v.bounds;
    if (index == null) {
      this.cursor.setAttribute('visibility', 'hidden');
      const outside = v.below + v.above;
      this.readout.textContent = outside
        ? n(this.item.samples - outside) + ' of ' + n(this.item.samples) + ' ' + this.unit + ' in view'
        : 'All ' + n(this.item.samples) + ' ' + this.unit + ' in view';
    } else {
      this.cursor.setAttribute('x', this.geometry.left + (index * this.geometry.width) / v.count.length);
      this.cursor.setAttribute('visibility', 'visible');
      this.bars[index].classList.add('ratio-inspected');
      const step = (hi - lo) / v.count.length;
      this.readout.textContent =
        ratio(lo + step * index, step) +
        '–' +
        ratio(lo + step * (index + 1), step) +
        ' · ' +
        n(v.count[index]) +
        ' ' +
        this.unit +
        ' · ' +
        pct(v.percent[index]) +
        (this.compact ? ' of shell weight' : ' of planets');
    }
  }
}

function rangeControl(root, changed) {
  const buttons = [];
  for (const [key, label] of Object.entries(ranges)) {
    const button = html('button', null, label);
    button.type = 'button';
    button.dataset.range = key;
    button.setAttribute('aria-pressed', String(key === 'peak'));
    button.onclick = () => {
      for (const other of buttons) other.setAttribute('aria-pressed', String(other === button));
      changed(key);
    };
    root.append(button);
    buttons.push(button);
  }
}

function tableRow(body, label, values) {
  const row = body.insertRow();
  const title = html('th', null, label);
  title.scope = 'row';
  row.append(title);
  for (const value of values) row.insertCell().textContent = value;
}

function metric(list, label, value, detail) {
  const row = html('div');
  const measure = html('dd', null, value);
  if (detail) measure.title = detail;
  row.append(html('dt', null, label), measure);
  list.append(row);
}

function hasHistogram(item) {
  return (
    item?.planets > 0 &&
    item.samples >= item.planets &&
    [
      item.minimum,
      item.maximum,
      item.below,
      item.above,
      item.outsidePlanets,
      item.belowPct,
      item.abovePct,
    ].every(Number.isFinite) &&
    Object.keys(ranges).every((range) => {
      const h = item.hist?.[range];
      return (
        h?.bounds?.length === 2 &&
        Number.isFinite(h.bounds[0]) &&
        Number.isFinite(h.bounds[1]) &&
        h.bounds[1] > h.bounds[0] &&
        h.count?.length > 0 &&
        h.count.length === h.percent?.length
      );
    })
  );
}

export class ValidationCharts {
  async load() {
    if (this.ready || this.loading) return;
    this.loading = true;
    const status = $('ratio-status'),
      retry = $('ratio-retry');
    status.hidden = false;
    status.textContent = 'Loading the held-out comparisons…';
    retry.hidden = true;
    try {
      const data = await loadAsset('./data/validation-ratios.json');
      if (
        data.schema !== 1 ||
        !fields.every(
          (k) => hasHistogram(data.profiles?.fields?.[k]) && data.profiles.fields[k].excluded,
        ) ||
        !Object.keys(names).every((k) => {
          const item = data.radius?.[k];
          return (
            hasHistogram(item) &&
            [item.meanAbsPct, item.p95AbsPct, item.overOne, item.requested].every(Number.isFinite) &&
            item.signedPercentiles?.length === 3 &&
            item.signedPercentiles.every(Number.isFinite)
          );
        })
      )
        throw Error();
      this.render(data);
      status.hidden = true;
      this.ready = true;
    } catch {
      status.textContent = 'The validation distributions could not be loaded.';
      retry.hidden = false;
      retry.onclick = () => this.load();
    } finally {
      this.loading = false;
    }
  }
  render({ radius, profiles }) {
    const radiusPlot = new RatioPlot($('radius-ratio-plot'), 'Transit radius', false);
    const dataset = $('radius-validation-set');
    let radiusRange = 'peak';
    const updateRadius = () => {
      const data = radius[dataset.value];
      radiusPlot.set(data, radiusRange);
      $('radius-outside-pct').textContent = percentOutside(data);
      $('radius-tail-count').textContent =
        n(data.outsidePlanets) +
        ' of ' +
        n(data.planets) +
        ' planets · ' +
        n(data.below) +
        ' below 0.97 · ' +
        n(data.above) +
        ' above 1.03';
      const skipped = data.requested - data.planets;
      const [p16, median, p84] = data.signedPercentiles;
      $('radius-sample-note').textContent =
        'Median signed error ' +
        signedPct(median) +
        '. The 16th–84th percentile interval runs from ' +
        signedPct(p16) +
        ' to ' +
        signedPct(p84) +
        '. The largest absolute error is ' +
        largestError(data) +
        '.' +
        (skipped
          ? ' ' +
            n(skipped) +
            ' of ' +
            n(data.requested) +
            ' proposed cases had no usable solver reference.'
          : '');
    };
    dataset.onchange = updateRadius;
    rangeControl($('radius-validation-range'), (range) => {
      radiusRange = range;
      updateRadius();
    });
    updateRadius();
    for (const [key, label] of Object.entries(names)) {
      const item = radius[key];
      tableRow($('ratio-radius-table'), label, [
        n(item.planets),
        item.meanAbsPct.toFixed(4) + '%',
        pct(item.p95AbsPct),
        n(item.outsidePlanets) + ' (' + percentOutside(item) + ')',
      ]);
    }
    $('ratio-one-note').textContent =
      'At the 1% threshold, ' +
      n(radius.independent.overOne) +
      ' of ' +
      n(radius.independent.planets) +
      ' independent interpolation cases exceeded the threshold in either direction.';
    $('profile-sample-note').textContent =
      n(profiles.references) +
      ' held-out interpolation planets. Shells are compared at the same enclosed mass, with equal total weight per planet. Peak zooms to each distribution. The ±3% region uses the same horizontal scale for every field.';
    const plots = [];
    for (const key of fields) {
      const item = profiles.fields[key],
        name = quantities[key].name;
      const card = html('figure', 'ratio-profile-card');
      card.dataset.field = key;
      const title = html('figcaption', null, name);
      const chart = html('div');
      chart.id = 'ratio-field-' + key;
      const stats = html('dl', 'ratio-field-stats');
      metric(
        stats,
        'Shells outside ±3%',
        pct(item.belowPct + item.abovePct),
        n(item.below + item.above) + ' of ' + n(item.samples) + ' matched shell values',
      );
      metric(
        stats,
        'Planets with an outlying shell',
        n(item.outsidePlanets) + ' / ' + n(item.planets) + ' (' + percentOutside(item) + ')',
      );
      metric(stats, 'Largest shell error', largestError(item));
      card.append(title, chart, stats);
      $('profile-ratio-plots').append(card);
      plots.push(new RatioPlot(chart, name, true));
      const ex = item.excluded;
      tableRow($('ratio-coverage-table'), name, [
        n(item.samples),
        n(ex.zero),
        n(ex.unmatched),
        n(ex.invalid + ex.unavailable),
      ]);
    }
    const updateProfiles = (range) =>
      plots.forEach((plot, i) => plot.set(profiles.fields[fields[i]], range));
    rangeControl($('profile-validation-range'), updateProfiles);
    updateProfiles('peak');
    $('radius-validation-results').hidden = $('profile-validation-results').hidden = false;
  }
}
