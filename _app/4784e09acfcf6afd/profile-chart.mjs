import { chartColors } from './chart-colors.mjs';
import {
  composition,
  defaultMode,
  ironAt,
  ironDensity,
  layerEnds,
  layerSize,
  layerSortBasis,
} from './profile-coordinates.mjs';
import { quantities, fieldSupportAt, jointKey } from './joint-fields.mjs';

import { axis, quantityAxis, ticks, drawProfileBands, drawProfileLine } from './profile-render.mjs';

const $ = (id) => document.getElementById(id);
const names = ['Core', 'Mantle', 'Envelope'];
const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
const fmt = (n, d = 3) => (Number.isFinite(n) ? String(Number(n.toFixed(d))) : '—');
const fraction = (m) => (m < 1 && 1 - m < 1e-4 ? '1 − ' + (1 - m).toExponential(1) : fmt(m, 5));
function interp(x, ys, at, inverse = false) {
  if (!x?.length || at < x[0] || at > x.at(-1)) return NaN;
  let lo = 0,
    hi = x.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (x[mid] < at) lo = mid + 1;
    else hi = mid;
  }
  if (inverse && at > 0) while (lo + 1 < x.length && x[lo + 1] === at) lo++;
  if (x[lo] === at || !lo) return ys[lo];
  const f = (at - x[lo - 1]) / (x[lo] - x[lo - 1]);
  return ys[lo - 1] + f * (ys[lo] - ys[lo - 1]);
}
function weightedRows(rows, height) {
  if (!rows.length) return [];
  const total = rows.reduce((s, r) => s + r.weight, 0);
  let j = 0,
    cumulative = rows[0].weight;
  return Array.from({ length: height }, (_, k) => {
    const target = ((k + 0.5) * total) / height;
    while (j + 1 < rows.length && cumulative < target) cumulative += rows[++j].weight;
    return rows[j];
  });
}
export class ProfileChart {
  constructor(canvas, redraw, changeMode, pickPlanet) {
    this.canvas = canvas;
    this.redraw = redraw;
    this.changeMode = changeMode;
    this.pickPlanet = pickPlanet;
    this.mode = { ...defaultMode };
    this.detail = false;
    this.sort = 0;
    this.sortBasis = layerSortBasis(this.mode);
    this.iron = false;
    this.fieldScales = new Map();
    $('field-scale').onclick = () => {
      this.fieldScales.set(this.mode.field, !this.isFieldLog());
      this.pickFeedback = null;
      this.resetViewport();
      this.redraw();
    };
    this.touches = new Map();
    this.resetViewport();
    for (const [id, inverse] of [
      ['profile-forward', false],
      ['profile-inverse', true],
    ])
      $(id).onclick = () => this.configure({ inverse });
    for (const id of ['x-unit', 'y-unit'])
      $(id).onclick = () => {
        const mass = (id === 'x-unit') !== this.mode.inverse;
        const key = mass ? 'massFraction' : 'radiusFraction';
        this.configure({ [key]: !this.mode[key] });
      };
    for (const [id, detail] of [
      ['mass-whole', false],
      ['mass-envelope', true],
    ])
      $(id).onclick = () => {
        this.configure(detail ? { massFraction: true } : {}, detail);
      };
    $('profile-iron').onclick = () => {
      this.iron = !this.iron;
      this.redraw();
    };
    $('profile-in').onclick = () => this.zoom(0.65);
    $('profile-out').onclick = () => this.zoom(1 / 0.65);
    $('profile-reset').onclick = () => {
      this.resetViewport();
      this.redraw();
    };
    names.forEach((name, i) => ($('sort-' + name.toLowerCase()).onclick = () => this.sortBy(i)));
    canvas.addEventListener(
      'wheel',
      (e) => {
        if (!this.geom) return;
        e.preventDefault();
        const p = this.position(e);
        this.gesture(
          p,
          p,
          Math.exp(clamp(e.deltaY * (e.deltaMode ? 16 : 1) * 0.002, -1.3, 1.3)),
          p.y > this.geom.bottom,
        );
      },
      { passive: false },
    );
    canvas.addEventListener('pointerdown', (e) => this.down(e));
    canvas.addEventListener('pointermove', (e) => this.move(e));
    canvas.addEventListener('pointerup', (e) => this.up(e));
    canvas.addEventListener('pointercancel', (e) => this.up(e, true));
    canvas.addEventListener('lostpointercapture', (e) => {
      if (this.touches.has(e.pointerId)) this.up(e, true);
    });
    canvas.addEventListener('pointerleave', (e) => {
      if (!this.touches.size && e.pointerType !== 'touch') {
        this.hover = null;
        this.redraw();
      }
    });
    canvas.addEventListener('dblclick', (e) => {
      const p = this.position(e);
      if (this.rowAt(p) || this.bandAt(p)) return;
      this.resetViewport();
      this.redraw();
    });
    canvas.addEventListener('keydown', (e) => this.key(e));
    canvas.addEventListener('blur', () => {
      this.hover = null;
      this.keyX = null;
      this.redraw();
    });
  }
  isFieldLog(field = this.mode.field) {
    return this.fieldScales.get(field) ?? !!quantities[field].log;
  }
  configure(changes, detail = this.detail) {
    const next = { ...this.mode, ...changes };
    const changed = jointKey(next) !== jointKey(this.mode);
    detail = next.massFraction && detail;
    if (!changed && detail === this.detail) return;
    this.mode = next;
    this.detail = detail;
    this.pickFeedback = null;
    this.resetViewport();
    this.changeMode(this.mode, changed);
    this.redraw();
  }
  sortBy(i) {
    this.sort = i;
    this.sortBasis = layerSortBasis(this.mode);
    this.redraw();
  }
  resetViewport() {
    this.viewport = null;
    this.geom = null;
    this.bands = [];
    this.hover = null;
    this.keyX = null;
    this.dragged = false;
    this.keyRow = null;
    this.touches.clear();
    this.canvas.classList.remove('dragging');
  }
  position(e) {
    const r = this.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }
  zoom(factor) {
    if (this.geom) {
      const g = this.geom,
        p = { x: (g.left + g.right) / 2, y: (g.top + g.bottom) / 2 };
      this.gesture(p, p, factor, false);
    }
  }
  gesture(old, p, factor, horizontal) {
    const g = this.geom;
    if (!g) return;
    const [x0, x1, y0, y1] = this.viewport ?? g.fit;
    const range = (a, b, limit, f0, f1) => {
      const span = clamp((b - a) * factor, limit * 1e-7, limit);
      const lo = clamp(a + (b - a) * f0 - span * f1, 0, limit - span);
      return [lo, lo + span];
    };
    const xx = (q) => clamp((q.x - g.left) / (g.right - g.left), 0, 1);
    const yy = (q) => clamp((g.bottom - q.y) / (g.bottom - g.top), 0, 1);
    this.viewport = [
      ...range(x0, x1, g.fit[1], xx(old), xx(p)),
      ...(horizontal ? [y0, y1] : range(y0, y1, g.fit[3], yy(old), yy(p))),
    ];
    if (this.viewport.every((v, i) => Math.abs(v - g.fit[i]) < 1e-12)) this.viewport = null;
    this.keyX = null;
    this.redraw();
  }
  down(e) {
    if (!this.geom || e.button !== 0) return;
    const p = this.position(e);
    if (p.x < this.geom.left || p.x > this.geom.right) return;
    if (!this.touches.size) {
      this.dragged = false;
      this.origin = p;
    } else this.dragged = true;
    this.touches.set(e.pointerId, p);
    this.canvas.setPointerCapture(e.pointerId);
    this.canvas.focus({ preventScroll: true });
    this.hover = p;
    this.keyX = null;
    this.redraw();
  }
  move(e) {
    this.keyRow = null;
    const p = this.position(e),
      old = this.touches.get(e.pointerId);
    this.keyX = null;
    if (!old) {
      if (!this.touches.size) this.hover = p;
      this.redraw();
      return;
    }
    const other = [...this.touches].find(([id]) => id !== e.pointerId)?.[1];
    if (other) {
      const midpoint = (a) => ({ x: (a.x + other.x) / 2, y: (a.y + other.y) / 2 });
      const dist = (a) => Math.max(2, Math.hypot(a.x - other.x, a.y - other.y));
      this.gesture(midpoint(old), midpoint(p), dist(old) / dist(p), false);
      this.dragged = true;
    } else if (
      this.dragged ||
      Math.hypot(p.x - this.origin.x, p.y - this.origin.y) > (e.pointerType === 'touch' ? 7 : 3)
    ) {
      this.gesture(this.dragged ? old : this.origin, p, 1, this.origin.y > this.geom.bottom);
      this.dragged = true;
    }
    this.touches.set(e.pointerId, p);
    this.hover = this.dragged ? null : p;
    this.canvas.classList.toggle('dragging', this.dragged);
    this.redraw();
  }
  up(e, cancel = false) {
    if (!this.touches.has(e.pointerId)) return;
    this.touches.delete(e.pointerId);
    if (!cancel && !this.dragged && !this.touches.size) {
      const p = this.position(e);
      this.hover = p;
      if (Math.hypot(p.x - this.origin.x, p.y - this.origin.y) <= (e.pointerType === 'touch' ? 7 : 4))
        this.chooseAt(p, e.pointerType === 'touch' ? 6 : 3);
    }
    if (!this.touches.size) this.canvas.classList.remove('dragging');
    this.redraw();
  }
  bandAt(p, tolerance = 3) {
    const g = this.geom;
    if (!g || p.x < g.left || p.x > g.right || p.y < g.top || p.y > g.bottom) return null;
    const clickX = g.screenX(p.x),
      [x0, x1, y0, y1] = g.window;
    const ordinate = y0 + ((g.bottom - p.y) / (g.bottom - g.top)) * (y1 - y0);
    let best = null,
      nearest = Infinity;
    for (const band of this.bands ?? []) {
      const s = band.stats;
      if (!s?.x?.length) continue;
      const z = clamp(clickX, g.horizontal.to(s.x[0]), g.horizontal.to(s.x.at(-1)));
      const dx = (Math.abs(z - clickX) * (g.right - g.left)) / (x1 - x0);
      if (dx > tolerance) continue;
      const x = clamp(g.horizontal.from(z), s.x[0], s.x.at(-1));
      let a = 0,
        b = s.x.length - 1;
      while (a + 1 < b) {
        const m = (a + b) >>> 1;
        if (s.x[m] <= x) a = m;
        else b = m;
      }
      const left = g.horizontal.to(s.x[a]),
        right = g.horizontal.to(s.x[b]);
      const f = right > left ? clamp((z - left) / (right - left), 0, 1) : 0;
      const edge = (ys) => (1 - f) * g.vertical.to(ys[a]) + f * g.vertical.to(ys[b]);
      const dy =
        (Math.max(0, edge(s.low3) - ordinate, ordinate - edge(s.high3)) * (g.bottom - g.top)) /
        (y1 - y0);
      const gap = Math.hypot(dx, dy);
      if (gap <= tolerance && gap < nearest) {
        nearest = gap;
        const level =
          ordinate >= edge(s.low1) && ordinate <= edge(s.high1)
            ? 1
            : ordinate >= edge(s.low2) && ordinate <= edge(s.high2)
              ? 2
              : 3;
        best = { band, level, x, y: g.vertical.from(ordinate) };
      }
    }
    return best;
  }
  chooseAt(p, tolerance = 3) {
    const hit = this.rowAt(p);
    if (hit) {
      if (!hit.inspected)
        this.pickPlanet({
          drawId: hit.row.id,
          scope: this.rowScope,
          run: this.rowSource.id,
          revision: this.rowSource.revision,
        });
      return;
    }
    const match = this.bandAt(p, tolerance);
    if (match) this.pickBand(match.band, match.x, match.y);
  }
  pickBand(band, x, y) {
    this.pickPlanet({
      ids: Uint32Array.from(band.rows, (r) => r.id),
      scope: band.scope,
      run: band.run,
      revision: band.revision,
      mode: this.mode,
      x,
      y,
      log: this.geom.vertical.log,
    });
  }
  key(e) {
    const g = this.geom;
    if (!g) return;
    const [x0, x1] = g.window;
    if (['+', '=', '-'].includes(e.key)) this.zoom(e.key === '-' ? 1.5 : 1 / 1.5);
    else if (e.key === 'Home') {
      this.resetViewport();
      this.redraw();
    } else if (e.key === 'Escape') {
      this.hover = null;
      this.keyX = null;
      this.redraw();
    } else if (e.shiftKey && e.key.startsWith('Arrow')) {
      const p = { x: (g.left + g.right) / 2, y: (g.top + g.bottom) / 2 };
      this.gesture(
        p,
        {
          x: p.x + ({ ArrowRight: -1, ArrowLeft: 1 }[e.key] ?? 0) * (g.right - g.left) * 0.15,
          y: p.y + ({ ArrowUp: 1, ArrowDown: -1 }[e.key] ?? 0) * (g.bottom - g.top) * 0.15,
        },
        1,
        false,
      );
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      if (!this.raster.length) return;
      this.keyRow = clamp(
        (this.keyRow ?? Math.floor(this.raster.length / 2)) + (e.key === 'ArrowUp' ? -1 : 1),
        0,
        this.raster.length - 1,
      );
      this.hover = { x: (g.left + g.right) / 2, y: g.layerTop + this.keyRow + 0.5 };
      this.keyX = null;
      this.redraw();
    } else if (e.key === 'Enter' && this.hover && (this.rowAt(this.hover) || this.bandAt(this.hover))) {
      this.chooseAt(this.hover);
    } else if (['ArrowLeft', 'ArrowRight', 'Enter', 'End'].includes(e.key)) {
      const at = this.hover ? g.screenX(this.hover.x) : (this.keyX ?? (x0 + x1) / 2);
      this.keyX =
        e.key === 'End'
          ? x1
          : clamp(
              at + ((e.key === 'ArrowLeft' ? -1 : e.key === 'ArrowRight' ? 1 : 0) * (x1 - x0)) / 160,
              x0,
              x1,
            );
      this.hover = null;
      this.keyRow = null;
      if (e.key === 'Enter') {
        const x = g.horizontal.from(this.keyX);
        for (const band of this.bands ?? []) {
          const y = interp(band.stats.x, band.stats.mean, x);
          if (Number.isFinite(y)) {
            this.pickBand(band, x, y);
            break;
          }
        }
      }
      this.redraw();
    } else return;
    e.preventDefault();
  }
  rowAt(p) {
    const g = this.geom;
    if (!g || p.x < g.left || p.x > g.right || p.y < g.layerTop) return null;
    const inspected = p.y >= g.selectedTop && p.y < g.lastY;
    const row = inspected ? this.inspectedStructure : this.raster?.[Math.floor(p.y - g.layerTop)];
    if (!row) return null;
    const x = g.horizontal.from(g.screenX(p.x));
    const ends = layerEnds(row, this.mode);
    const part = ends.findIndex((end) => x <= end);
    if (inspected && part !== Math.floor((p.y - g.selectedTop) / g.selectedHeight)) return null;
    return { row, part, inspected };
  }
  prepareRows(rows, height, needReference) {
    if (this.rowCache?.rows !== rows) this.rowCache = { rows };
    if (needReference && !this.rowCache.reference && rows.length) {
      const sorted = [...rows].sort((a, b) => a.mass - b.mass || a.id - b.id);
      this.rowCache.reference = weightedRows(sorted, 1)[0];
    }
    if (
      this.rowCache.sort !== this.sort ||
      this.rowCache.basis !== this.sortBasis ||
      this.rowCache.height !== height
    ) {
      const sorted = [...rows].sort(
        (a, b) =>
          layerSize(a, this.sort, this.sortBasis) - layerSize(b, this.sort, this.sortBasis) ||
          a.id - b.id,
      );
      this.raster = weightedRows(sorted, height);
      this.rowCache.sort = this.sort;
      this.rowCache.basis = this.sortBasis;
      this.rowCache.height = height;
    }
    return this.rowCache.reference;
  }
  extrema(rows) {
    this.extentCache ??= new WeakMap();
    if (!this.extentCache.has(rows)) {
      let mass = 0,
        radius = 0,
        fraction = 0;
      for (const r of rows) {
        fraction = Math.max(fraction, 1 - r.above);
        mass = Math.max(mass, r.mass * (1 - r.above));
        radius = Math.max(radius, r.surface);
      }
      this.extentCache.set(rows, { mass, radius, fraction });
    }
    return this.extentCache.get(rows);
  }
  draw(full, sub, active, planet, inspectedId) {
    const ui = chartColors();
    const mode = this.mode,
      key = jointKey(mode);
    const thermo = mode.field !== 'r',
      showIron = this.iron && !thermo;
    const fs = full?.fields[mode.field],
      ss = sub?.fields[mode.field],
      current = active ? sub : full;
    this.rowScope = active ? 'selected' : 'base';
    this.rowSource = current;
    // Purple wins in an overlap; the exposed gray reference still belongs to the full posterior.
    this.bands = [];
    for (const [scope, p, stats] of [
      ['selected', sub, ss],
      ['base', full, fs],
    ]) {
      if (stats?.x?.length)
        this.bands.push({
          scope,
          stats,
          run: p.id,
          revision: p.revision,
          rows: p.structures,
        });
    }
    const rows = current?.structures ?? EMPTY,
      px = planet?.structure;
    const width = this.canvas.parentElement.clientWidth;
    if (width < 1) return;
    const narrow = width < 500,
      left = narrow ? 66 : 75,
      right = width - (narrow ? 12 : 18),
      top = 12;
    const bottom = top + (narrow ? 188 : 234),
      layerTop = bottom + 32,
      layerHeight = narrow ? 96 : 136,
      layerBottom = layerTop + layerHeight;
    const selectedTop = layerBottom + 22,
      selectedHeight = 12,
      lastY = px ? selectedTop + 3 * selectedHeight : layerBottom;
    const height = lastY + 52;
    const sampleReference = this.prepareRows(
      rows,
      layerHeight,
      showIron && !px && (mode.massFraction || mode.radiusFraction),
    );
    const reference = px ?? sampleReference;
    const ext = [this.extrema(full?.structures ?? EMPTY), this.extrema(sub?.structures ?? EMPTY)];
    if (px) ext.push({ mass: px.mass * (1 - px.above), radius: px.surface, fraction: 1 - px.above });
    const massMax =
      Math.max(...ext.map((e) => (mode.massFraction ? e.fraction : e.mass))) ||
      (mode.massFraction ? 0.999999 : 1);
    const radiusMax = mode.radiusFraction ? 1 : Math.max(...ext.map((e) => e.radius)) || 1;
    const massAxis = axis(true, mode, this.detail, massMax),
      radiusAxis = axis(false, mode, false, radiusMax);
    const horizontal = mode.inverse ? radiusAxis : massAxis;
    const vertical = thermo
      ? quantityAxis(mode.field, this.isFieldLog(), [
          fs?.low3,
          fs?.high3,
          fs?.mean,
          ss?.low3,
          ss?.high3,
          ss?.mean,
          planet?.y,
        ])
      : mode.inverse
        ? massAxis
        : radiusAxis;
    const fit = [0, horizontal.end, 0, vertical.end];
    if (this.viewport) {
      for (const [start, end] of [
        [0, 1],
        [2, 3],
      ]) {
        const size = Math.min(this.viewport[end] - this.viewport[start], fit[end]);
        this.viewport[start] = clamp(this.viewport[start], 0, fit[end] - size);
        this.viewport[end] = this.viewport[start] + size;
      }
    }
    const bounds = this.viewport ?? fit,
      [x0, x1, y0, y1] = bounds;
    const u = (x) => (x - x0) / (x1 - x0),
      v = (y) => (y - y0) / (y1 - y0);
    const X = (x) => left + u(horizontal.to(x)) * (right - left),
      Y = (y) => bottom - v(vertical.to(y)) * (bottom - top);
    const screenX = (x) => x0 + ((x - left) / (right - left)) * (x1 - x0);
    this.geom = {
      left,
      right,
      top,
      bottom,
      layerTop,
      layerBottom,
      selectedTop,
      selectedHeight,
      lastY,
      fit,
      window: bounds,
      horizontal,
      vertical,
      screenX,
    };
    this.inspectedStructure = px;
    const pc = planet;
    const canvas = this.canvas,
      ctx = canvas.getContext('2d'),
      dpr = Math.min(globalThis.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.height = height + 'px';
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = '12px Roboto, system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 1;
    ctx.fillStyle = ui.field;
    ctx.fillRect(left, top, right - left, bottom - top);
    const segment = (x, y, xx, yy) => {
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(xx, yy);
      ctx.stroke();
    };
    for (const [z, label] of ticks(
      horizontal,
      x0,
      x1,
      Math.max(2, Math.min(8, Math.floor((right - left) / 58))),
    )) {
      const p = left + u(z) * (right - left);
      ctx.strokeStyle = ui.grid;
      segment(p, top, p, bottom);
      ctx.fillStyle = ui.muted;
      ctx.textAlign = p > right - 8 ? 'right' : 'center';
      ctx.fillText(label, p, lastY + 14);
    }
    for (const [z, label] of ticks(vertical, y0, y1, 5)) {
      const p = bottom - v(z) * (bottom - top);
      ctx.strokeStyle = ui.grid;
      segment(left, p, right, p);
      ctx.fillStyle = ui.muted;
      ctx.textAlign = 'right';
      ctx.fillText(label, left - 7, p);
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top + 1);
    ctx.clip();
    drawProfileBands(ctx, X, Y, fs, ss, active);
    const line = (x, y, color, dash) => drawProfileLine(ctx, X, Y, x, y, color, dash);
    if (showIron && (reference || (!mode.massFraction && !mode.radiusFraction))) {
      const xs = [],
        ys = [];
      for (let i = 0; i <= 200; i++) {
        const x = horizontal.from(x0 + (i / 200) * (x1 - x0)),
          y = ironAt(x, mode, reference);
        // A normalized enclosed mass above 1 has no physical fractional-mass coordinate.
        if (vertical.isMass && vertical.normalized && y > 1) break;
        xs.push(x);
        ys.push(y);
      }
      line(xs, ys, ui.iron, [2, 4]);
    }
    if (pc) line(pc.x, pc.y, ui.planet, [7, 3]);
    const feedback = this.pickFeedback;
    if (pc && feedback?.mode && jointKey(feedback.mode) === key && Number.isFinite(feedback.value)) {
      const xx = X(feedback.x),
        yy = Y(feedback.value);
      ctx.beginPath();
      ctx.arc(xx, yy, 4, 0, 2 * Math.PI);
      ctx.fillStyle = ui['inspection-fill'];
      ctx.fill();
      ctx.strokeStyle = ui.inspection;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.restore();
    ctx.font = '600 12px Roboto, system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillStyle = ui.text;
    ctx.fillText(right - left < 225 ? 'Interiors' : 'Sampled interiors', left, layerTop - 13);
    ctx.font = '12px Roboto, system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(
      names[this.sort] +
        ' · ' +
        {
          'mass fraction': 'm/M',
          mass: 'M⊕',
          'fractional thickness': 'Δr/Rtr',
          'radial thickness': 'Δr in R⊕',
        }[this.sortBasis] +
        ' ↑',
      right,
      layerTop - 13,
    );
    ctx.fillStyle = ui.hist;
    ctx.fillRect(left, layerTop, right - left, layerHeight);
    const spans = (row, y, h, separate) => {
      const ends = layerEnds(row, mode);
      let start = left;
      for (let j = 0; j < 3; j++) {
        const next = clamp(X(ends[j]), left, right),
          by = y + (separate ? j * selectedHeight : 0);
        if (separate) {
          ctx.fillStyle = ui.hist;
          ctx.fillRect(left, by, right - left, h);
        }
        ctx.fillStyle = ui.materials[j];
        ctx.fillRect(start, by, Math.max(0, next - start), h);
        start = next;
      }
    };
    this.raster.forEach((row, i) => spans(row, layerTop + i, 1, false));
    if (inspectedId != null) {
      const row = this.raster.findIndex((r) => r.id === inspectedId);
      if (row >= 0) {
        ctx.fillStyle = ui.inspection;
        ctx.beginPath();
        ctx.moveTo(left - 2, layerTop + row + 0.5);
        ctx.lineTo(left - 9, layerTop + row - 3);
        ctx.lineTo(left - 9, layerTop + row + 4);
        ctx.closePath();
        ctx.fill();
      }
    }
    if (px) {
      ctx.fillStyle = ui.planet;
      ctx.textAlign = 'left';
      ctx.fillText('Selected planet', left, selectedTop - 10);
      spans(px, selectedTop, selectedHeight - 2, true);
      ctx.fillStyle = ui.text;
      ctx.textAlign = 'right';
      names.forEach((n, i) => ctx.fillText(n, left - 6, selectedTop + (i + 0.5) * selectedHeight - 1));
    }
    const hover = this.hover;
    const aimed = hover && hover.x >= left && hover.x <= right && hover.y >= top && hover.y <= lastY;
    const cursor = this.keyX ?? (aimed ? screenX(hover.x) : null);
    const at = cursor === null ? null : horizontal.from(cursor);
    if (cursor !== null) {
      ctx.strokeStyle = ui.neutral;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 4]);
      const p = left + u(cursor) * (right - left);
      segment(p, top, p, lastY);
      ctx.setLineDash([]);
    }
    const hit = aimed ? this.rowAt(hover) : null;
    const hoveredBand = aimed && !hit ? this.bandAt(hover) : null;
    canvas.classList.toggle(
      'can-pick',
      !!((hit && !hit.inspected) || hoveredBand) && !(this.touches.size && this.dragged),
    );
    const outputValue = thermo
      ? (n) => (Number.isFinite(n) ? String(Number(n.toPrecision(4))) : '—')
      : vertical.normalized && vertical.isMass
        ? fraction
        : fmt;
    const describe = (s) => {
      const values =
        at === null
          ? [s.surface.mean, s.surface.low1, s.surface.high1]
          : [s.mean, s.low1, s.high1].map((ys) => interp(s.x, ys, at));
      const radius = values.every(Number.isFinite)
        ? outputValue(values[0]) +
          unit +
          ' (' +
          outputValue(values[1]) +
          '–' +
          outputValue(values[2]) +
          ')'
        : '—';
      if (at === null) return radius;
      const { count, share } = fieldSupportAt(s.fieldSupport, at);
      const pct =
        share > 0 && share < 0.01
          ? Number((100 * share).toPrecision(2))
          : share < 1 && share > 0.9995
            ? '>99.9'
            : fmt(100 * share, 1);
      return (
        radius +
        ' · ' +
        count.toLocaleString('en-US') +
        ' profile' +
        (count === 1 ? '' : 's') +
        ' (' +
        pct +
        '% of weight)'
      );
    };
    const unit = vertical.textUnit ? ' ' + vertical.textUnit : '',
      readout = [];
    if (fs?.x?.length) readout.push('Full ' + describe(fs));
    if (ss?.x?.length) readout.push('Selection ' + describe(ss));
    if (pc) {
      const y = at === null ? pc.y.at(-1) : interp(pc.x, pc.y, at, mode.inverse);
      readout.push('Selected planet ' + (Number.isFinite(y) ? outputValue(y) + unit : '—'));
    }
    if (showIron && at !== null) {
      const fe = ironAt(at, mode, reference);
      if (Number.isFinite(fe) && !(vertical.isMass && vertical.normalized && fe > 1))
        readout.push('Iron ' + fmt(fe) + unit);
    }
    const coord = horizontal.normalized ? horizontal.unit : horizontal.isMass ? 'm' : 'r';
    const label =
      at === null
        ? !mode.inverse && !mode.massFraction
          ? 'At each planet’s own transit'
          : 'At transit'
        : 'At ' +
          coord +
          ' = ' +
          (horizontal.normalized ? fraction(at) : fmt(at, 5) + ' ' + horizontal.unit);
    $('radius-readout').textContent = readout.length ? [label, ...readout].join(' · ') : '';
    const supportNote =
      ss || fs
        ? (mode.field === 'tau' ? 'Optical depth spans the envelope base to transit. ' : '') +
          'At each coordinate the bands use the weights of planets that reach it.'
        : '';
    if ($('profile-support-note').textContent !== supportNote)
      $('profile-support-note').textContent = supportNote;
    let pickNote = feedback?.error ?? '';
    if (
      !pickNote &&
      pc &&
      feedback?.mode &&
      jointKey(feedback.mode) === key &&
      Number.isFinite(feedback.value)
    ) {
      const delta = Math.abs(feedback.value - feedback.y);
      pickNote =
        (feedback.scope === 'selected' ? 'Selection' : 'Full posterior') +
        ' · closest sampled planet at ' +
        coord +
        ' = ' +
        (horizontal.normalized ? fraction(feedback.x) : fmt(feedback.x, 5) + ' ' + horizontal.unit) +
        ' · target ' +
        outputValue(feedback.y) +
        unit +
        ' · planet ' +
        outputValue(feedback.value) +
        unit +
        ' · difference ' +
        Number(delta.toPrecision(2)) +
        unit +
        '.';
    }
    if ($('profile-pick-note').textContent !== pickNote) $('profile-pick-note').textContent = pickNote;
    const help = hoveredBand
      ? (hoveredBand.band.scope === 'selected' ? 'Selection' : 'Full posterior') +
        ' · ' +
        hoveredBand.level +
        'σ shading. Click to inspect the closest sampled planet.'
      : hit && !hit.inspected
        ? 'Click to inspect this row’s planet in both plots.'
        : 'Click a band or row to select a planet. Wheel or pinch to zoom, then drag to pan.';
    if ($('profile-help').textContent !== help) $('profile-help').textContent = help;
    const compositionText = (r) =>
      composition(r)
        .map((f, i) => names[i] + ' ' + fmt(100 * f, 2) + '%')
        .join(' · ');
    let rowText = hit && !hit.inspected ? 'Sampled planet · ' + compositionText(hit.row) : '';
    if (hit?.part === 2)
      rowText +=
        (rowText ? ' · ' : '') + 'Water in envelope ' + fmt(100 * hit.row.water, 2) + '% by mass';
    $('layer-readout').textContent = rowText;
    $('planet-composition').textContent = px ? 'Selected planet by mass · ' + compositionText(px) : '';
    $('layer-scope').textContent = current
      ? (active ? 'Selection' : 'Full posterior') +
        ' · ' +
        rows.length.toLocaleString('en-US') +
        (current.preview ? ' preview profiles' : ' sampled profiles')
      : '';
    for (const [dim, a] of [
      ['x', horizontal],
      ['y', vertical],
    ]) {
      $(dim + '-quantity').textContent = a.name;
      const btn = $(dim + '-unit');
      btn.textContent = a.button;
      btn.disabled = !!a.field;
      if (a.field) {
        btn.title = a.unit;
        btn.setAttribute('aria-label', a.name + ' in ' + a.unit);
        continue;
      }
      btn.title = a.normalized
        ? 'Show ' + (a.isMass ? 'mass in Earth masses' : 'radius in Earth radii')
        : 'Show ' + (a.isMass ? 'fraction of total mass' : 'fraction of transit radius');
      btn.setAttribute(
        'aria-label',
        a.name +
          ' units, ' +
          a.button +
          '. Switch to ' +
          (a.normalized ? (a.isMass ? 'Earth masses' : 'Earth radii') : 'planet fraction'),
      );
    }
    const wrap = canvas.parentElement;
    wrap.style.setProperty('--axis-offset', (left - (width - right)) / 2 + 'px');
    wrap.querySelector('.axis-y').style.top = (bottom + top) / 2 + 'px';
    for (const [id, on] of [
      ['mass-whole', !this.detail],
      ['mass-envelope', this.detail],
      ['profile-forward', !mode.inverse],
      ['profile-inverse', mode.inverse],
      ['profile-iron', this.iron],
    ])
      $(id).setAttribute('aria-pressed', String(on));
    const basis = layerSortBasis(mode);
    $('layer-sort-label').textContent = 'Sort by layer ' + basis;
    names.forEach((n, i) => {
      const btn = $('sort-' + n.toLowerCase());
      btn.title = 'Sort by ' + n.toLowerCase() + ' ' + basis + ', low to high';
      btn.setAttribute('aria-pressed', String(i === this.sort && basis === this.sortBasis));
    });
    $('iron-note').hidden = !showIron;
    const normalized = mode.massFraction || mode.radiusFraction;
    $('iron-note').textContent = showIron
      ? 'Incompressible iron · ' +
        (ironDensity / 1000).toFixed(2) +
        ' g/cm³' +
        (normalized
          ? reference
            ? ' · Fractional units use the ' +
              (px ? 'selected planet' : 'median-mass sampled planet') +
              ' (' +
              fmt(reference.mass) +
              ' M⊕, ' +
              fmt(reference.surface) +
              ' R⊕).'
            : ' · Awaiting a normalization planet.'
          : '')
      : '';
  }
}
const EMPTY = [];
