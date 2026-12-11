import { chartColors } from './chart-colors.mjs';
import { pairFit } from './correlations.mjs';
import { variables, number, histogramMean, valueText, containsPosition } from './posterior.mjs';
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
// The dots of one panel. Each draw is a small translucent square with subpixel coverage, and squares
// laid over each other keep the density of overlapping draws.
//
// Squares of one colour give the alpha 1 − Π(1 − aᵢ) in whatever order they are laid, so a pixel needs
// one number per colour, Σ −ln(1 − aᵢ): one for the draws outside the selection and one for each
// envelope group inside it. A draw that enters or leaves the selection moves its square from one sum to
// another, and only the pixels under it are composed again. A brush that moves therefore costs the draws
// it gains or loses, not the whole cloud.
const SUM_UNIT = 1 << 18, // the sums are fixed-point integers: what is added is later removed exactly
  COVER_STEPS = 1024,
  CLEAR_STEPS = 8 * 1024; // exp(−8) is below half a level of an 8-bit alpha
const squareSums = (opacity) =>
  Int32Array.from({ length: COVER_STEPS + 1 }, (_, k) =>
    Math.round(-Math.log(1 - (opacity * k) / COVER_STEPS) * SUM_UNIT),
  );
const OUTSIDE = squareSums(0.36),
  INSIDE = squareSums(0.48);
// What a sum lets through, by steps of 1/1024.
const CLEAR = Float64Array.from({ length: CLEAR_STEPS + 1 }, (_, k) =>
  k < CLEAR_STEPS ? Math.exp(-k / 1024) : 0,
);
let touched = new Uint8Array(0),
  changed = new Int32Array(0);
const NOTHING = new Uint8Array(0); // the mask of an empty selection
const spare =
  globalThis.requestIdleCallback?.bind(globalThis) ??
  ((work) => {
    const end = performance.now() + 60;
    return setTimeout(() => work({ timeRemaining: () => end + 6 - performance.now() }), 60);
  });

export class DotPanel {
  constructor(c, data, narrow, dpr, colors) {
    const cv = (this.canvas = document.createElement('canvas'));
    const width = (this.width = cv.width = Math.max(1, Math.round(c.w * dpr))),
      height = (this.height = cv.height = Math.max(1, Math.round(c.h * dpr)));
    this.ctx = cv.getContext('2d');
    this.image = this.ctx.createImageData(width, height);
    this.colors = Float64Array.from(colors.flat());
    this.kinds = colors.length; // outside the selection, then one per group
    this.sums = new Int32Array(width * height * this.kinds);
    this.size = (narrow ? 1.25 : 1.65) * dpr;
    this.data = data;
    const n = data.cloud.length,
      sx = width / (c.xmax - c.xmin),
      sy = height / (c.ymax - c.ymin),
      xx = data.columns[c.x],
      yy = data.columns[c.y];
    this.left = new Float64Array(n);
    this.top = new Float64Array(n);
    this.kind = new Uint8Array(n);
    this.drawn = new Int8Array(n).fill(-1); // the sum each draw is in now
    data.cloud.forEach((i, k) => {
      this.left[k] = (xx[i] - c.xmin) * sx - 0.75 * dpr;
      this.top[k] = (c.ymax - yy[i]) * sy - 0.75 * dpr;
      this.kind[k] = 1 + (data.groups?.[i] ?? 0);
    });
    this.mask = undefined;
    if (touched.length < width * height) {
      touched = new Uint8Array(width * height);
      changed = new Int32Array(width * height);
    }
    // The picture of every draw is kept apart: clearing a selection shows it at once.
    this.apply(null);
    this.plain = document.createElement('canvas');
    this.plain.width = width;
    this.plain.height = height;
    this.plain.getContext('2d').drawImage(cv, 0, 0);
  }
  // The picture for this selection: null selects every draw.
  show(mask) {
    if (!mask) return this.plain;
    this.apply(mask);
    return this.canvas;
  }
  // Without a selection on screen the panel is brought to an empty one in spare time: the first frame of the next
  // brush then moves only the draws inside it, not the whole cloud.
  rest() {
    this.apply(NOTHING);
  }
  get rested() {
    return this.mask === NOTHING;
  }
  apply(mask) {
    if (mask === this.mask) return;
    this.mask = mask;
    const { left, top, kind, drawn, sums, kinds, size, width, height } = this,
      cloud = this.data.cloud;
    let count = 0,
      x0 = width,
      y0 = height,
      x1 = 0,
      y1 = 0;
    for (let k = 0; k < drawn.length; k++) {
      const next = mask && !mask[cloud[k]] ? 0 : kind[k],
        last = drawn[k];
      if (next === last) continue;
      drawn[k] = next;
      const x = left[k],
        y = top[k],
        right = Math.min(width, Math.ceil(x + size)),
        bottom = Math.min(height, Math.ceil(y + size)),
        first = Math.max(0, Math.floor(x)),
        row = Math.max(0, Math.floor(y));
      // A draw outside the panel, or without a position, leaves these loops empty.
      if (!(first < right && row < bottom)) continue;
      const add = next ? INSIDE : OUTSIDE,
        remove = last ? INSIDE : OUTSIDE;
      for (let iy = row; iy < bottom; iy++) {
        const vy = Math.min(iy + 1, y + size) - Math.max(iy, y);
        for (let ix = first; ix < right; ix++) {
          const cover = (vy * (Math.min(ix + 1, x + size) - Math.max(ix, x)) * COVER_STEPS + 0.5) | 0,
            p = iy * width + ix;
          sums[p * kinds + next] += add[cover];
          if (last >= 0) sums[p * kinds + last] -= remove[cover];
          if (!touched[p]) {
            touched[p] = 1;
            changed[count++] = p;
          }
        }
      }
      if (first < x0) x0 = first;
      if (row < y0) y0 = row;
      if (right > x1) x1 = right;
      if (bottom > y1) y1 = bottom;
    }
    if (!count) return;
    const rgba = this.image.data,
      colors = this.colors;
    for (let j = 0; j < count; j++) {
      const p = changed[j];
      touched[p] = 0;
      // Outside the selection first, then each group over it.
      let r = 0,
        g = 0,
        b = 0,
        a = 0;
      for (let q = 0, at = p * kinds; q < kinds; q++) {
        const sum = sums[at + q];
        if (!sum) continue;
        const through = CLEAR[Math.min(CLEAR_STEPS, sum >> 8)],
          alpha = 1 - through;
        r = colors[3 * q] * alpha + r * through;
        g = colors[3 * q + 1] * alpha + g * through;
        b = colors[3 * q + 2] * alpha + b * through;
        a = alpha + a * through;
      }
      const o = 4 * p,
        unit = a > 0 ? 1 / a : 0;
      rgba[o] = r * unit;
      rgba[o + 1] = g * unit;
      rgba[o + 2] = b * unit;
      rgba[o + 3] = 255 * a;
    }
    this.ctx.putImageData(this.image, 0, 0, x0, y0, x1 - x0, y1 - y0);
  }
}

function binWeight(hist, index, groups) {
  return groups === 1 ? hist[index] : hist[index] + hist[index + 1] + hist[index + 2];
}
function peakWeight(hist, groups) {
  let peak = 0;
  for (let i = 0; i < hist.length; i += groups) peak = Math.max(peak, binWeight(hist, i, groups));
  return peak;
}

export function relativeLikelihood(full, prior, groups) {
  let peak = -Infinity;
  const logRatios = prior.map((p, i) => {
    if (!(p > 0)) return NaN;
    const logRatio = Math.log(binWeight(full, i * groups, groups)) - Math.log(p);
    peak = Math.max(peak, logRatio);
    return logRatio;
  });
  return logRatios.map((value) => (Number.isFinite(peak) ? Math.exp(value - peak) : NaN));
}

// The stellar input distribution is a uniform bounded factor times a Gaussian
// measurement likelihood. A zero uncertainty is a point mass at the measured value.
export function stellarCurve({ mean, sigma, low, high }, xmin, xmax, likelihood) {
  if (sigma === 0 || low === high)
    return mean >= xmin && mean <= xmax
      ? [
          [mean, 0],
          [mean, 1],
        ]
      : [];
  if (!likelihood) {
    const a = Math.max(low, xmin),
      b = Math.min(high, xmax);
    if (a > b) return [];
    const points = [
      [a, 1],
      [b, 1],
    ];
    if (a > xmin) points.unshift([xmin, 0], [a, 0]);
    if (b < xmax) points.push([b, 0], [xmax, 0]);
    return points;
  }
  const peak = (clamp(mean, xmin, xmax) - mean) / sigma;
  const point = (x) => {
    const z = (x - mean) / sigma;
    return [x, Math.exp(-0.5 * (z - peak) * (z + peak))];
  };
  const points = [point(xmin)];
  // Sampling in sigma units also resolves narrow likelihoods inside a wide axis.
  for (let k = -64; k <= 64; k++) {
    const x = mean + sigma * (k / 8);
    if (x > xmin && x < xmax) points.push(point(x));
  }
  points.push(point(xmax));
  return points;
}

function strokeOverlay(ctx, color, dash) {
  ctx.setLineDash(dash);
  ctx.lineWidth = 3.5;
  ctx.strokeStyle = chartColors().halo;
  ctx.stroke();
  ctx.lineWidth = 1.8;
  ctx.strokeStyle = color;
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawBinnedCurve(ctx, cell, bottom, values, color, dash) {
  const peak = values.reduce((p, v) => (Number.isFinite(v) ? Math.max(p, v) : p), 0);
  if (!(peak > 0)) return;
  const step = cell.w / values.length,
    height = Math.max(1, bottom - cell.t - 9);
  ctx.beginPath();
  let connected = false;
  values.forEach((v, i) => {
    if (!Number.isFinite(v)) {
      connected = false;
      return;
    }
    const x = cell.l + i * step,
      y = bottom - 1 - height * (v / peak);
    if (connected) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
    ctx.lineTo(x + step, y);
    connected = true;
  });
  strokeOverlay(ctx, color, dash);
}

const pairedLabelWidth = 140;

function drawMarkerLabels(ctx, cell, bottom, labels, rows, lineHeight) {
  const ui = chartColors();
  const left = cell.l + 2,
    right = cell.l + cell.w - 2,
    gap = 4;
  const capacity = cell.w >= pairedLabelWidth ? 2 : 1;
  const maxWidth = (right - left - (capacity - 1) * gap) / capacity;
  const lanes = Array.from({ length: rows }, () => []);
  ctx.fillStyle = ui.strip;
  ctx.fillRect(cell.l, bottom, cell.w, cell.t + cell.h - bottom);
  ctx.font = '500 ' + (cell.w < 100 ? 11 : 12) + 'px Roboto, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  // Keep a number under its own marker whenever possible. Coincident markers can
  // use different rows, and each narrow histogram reserves a row per value.
  for (const label of labels) {
    label.width = Math.min(maxWidth, ctx.measureText(label.text).width);
    label.x = clamp(label.anchor, left + label.width / 2, right - label.width / 2);
    const lane =
      lanes.find(
        (row) =>
          row.length < capacity &&
          row.every((other) => Math.abs(label.x - other.x) >= (label.width + other.width) / 2 + gap),
      ) ?? lanes.find((row) => row.length < capacity);
    lane.push(label);
  }
  lanes.forEach((lane, i) => {
    if (lane.length === 2) {
      const [a, b] = lane.sort((a, b) => a.anchor - b.anchor);
      const half = (a.width + b.width + gap) / 2;
      if (b.x - a.x < half + gap / 2) {
        const middle = clamp((a.x + b.x) / 2, left + half, right - half);
        a.x = middle - half + a.width / 2;
        b.x = middle + half - b.width / 2;
      }
    }
    for (const label of lane) {
      label.y = bottom + 3 + (i + 0.5) * lineHeight;
      ctx.strokeStyle = label.color;
      ctx.lineWidth = 0.85;
      ctx.setLineDash(label.dashed ? [3, 2] : []);
      ctx.beginPath();
      ctx.moveTo(clamp(label.anchor, left, right), bottom - 2);
      ctx.lineTo(label.x, label.y - lineHeight / 2 + 1);
      ctx.stroke();
    }
  });
  ctx.setLineDash([]);
  // Paint the text after all the leaders so tightly clustered lines never cross a digit.
  for (const label of labels) {
    ctx.fillStyle = ui.strip;
    ctx.fillRect(
      label.x - label.width / 2 - 1,
      label.y - lineHeight / 2 + 1,
      label.width + 2,
      lineHeight - 2,
    );
    ctx.fillStyle = label.color;
    ctx.fillText(label.text, label.x, label.y, maxWidth);
  }
}
export class PairPlot {
  constructor(canvas, onBrush, onInspect, hostFields = null) {
    this.canvas = canvas;
    this.onBrush = onBrush;
    this.onInspect = onInspect;
    this.member = null;
    this.compact = true;
    this.showCorrelation = false;
    this.hostFields = hostFields;
    this.axes = [...(hostFields ?? variables).keys()];
    this.tool = 'box';
    this.cells = [];
    this.markers = { median: false, mean: false, interval: false };
    this.resize = new ResizeObserver(() => this.paint());
    this.resize.observe(canvas.parentElement);
    canvas.addEventListener('pointerdown', (e) => this.start(e));
    canvas.addEventListener('pointermove', (e) => this.move(e));
    canvas.addEventListener('pointerup', (e) => this.finish(e));
    for (const event of ['pointercancel', 'lostpointercapture'])
      canvas.addEventListener(event, (e) => {
        if (e.pointerId === this.drag?.id) this.cancel();
      });
    canvas.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        this.cancel();
        this.onBrush(null);
        this.onInspect(null);
        return;
      }
      if (!['Enter', 'ArrowLeft', 'ArrowRight'].includes(e.key) || !this.data?.n || !this.base) return;
      e.preventDefault();
      const points = this.data.cloud.filter((i) => !this.sel?.mask || this.sel.mask[i]);
      if (!points.length) return;
      const at = points.indexOf(this.inspected);
      const next =
        at < 0
          ? Math.floor(points.length / 2)
          : (at + (e.key === 'ArrowLeft' ? -1 : 1) + points.length) % points.length;
      this.onInspect(points[next]);
    });
  }
  dispose() {
    this.resize.disconnect();
    cancelAnimationFrame(this.queued);
    this.drag = null;
    this.disposed = true;
  }
  // See DotPanel.rest: a few panels at a time, while nothing else asks for the main thread.
  restPanels() {
    if (this.resting) return;
    this.resting = spare((time) => {
      this.resting = null;
      if (this.disposed || this.drag || this.sel?.mask) return;
      for (const panel of this.scatter?.layers.values() ?? []) {
        if (panel.rested) continue;
        if (time.timeRemaining() < 3) return this.restPanels();
        panel.rest();
      }
    });
  }
  reset() {
    this.data =
      this.base =
      this.distribution =
      this.prior =
      this.stellarReference =
      this.comparison =
        null;
    this.drag = this.inspected = this.inspectedValues = this.sel = this.brush = null;
    this.schedule();
  }
  schedule() {
    if (this.queued == null)
      this.queued = requestAnimationFrame(() => {
        this.queued = null;
        this.paint();
      });
  }
  flush() {
    if (this.queued != null) cancelAnimationFrame(this.queued);
    this.queued = null;
    this.paint();
  }
  pos(e) {
    const r = this.canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }
  values(c, p) {
    const [x, y] = p;
    return [
      c.xmin + clamp((x - c.l) / c.w, 0, 1) * (c.xmax - c.xmin),
      c.ymax - clamp((y - c.t) / c.h, 0, 1) * (c.ymax - c.ymin),
    ];
  }
  start(e) {
    if (e.button !== 0 || this.drag || !this.data?.n || !this.base) return;
    const p = this.pos(e),
      cell = this.cells.find(
        (c) => p[0] >= c.l && p[0] <= c.l + c.w && p[1] >= c.t && p[1] <= c.t + c.h,
      );
    if (!cell && !this.brush) return;
    e.preventDefault();
    this.canvas.focus({ preventScroll: true });
    this.canvas.setPointerCapture(e.pointerId);
    this.drag = {
      cell,
      first: p,
      points: cell ? [this.values(cell, p)] : [],
      id: e.pointerId,
      moved: false,
      previous: this.brush,
    };
  }
  move(e) {
    const d = this.drag;
    if (!d || d.id !== e.pointerId) return;
    const p = this.pos(e);
    if (Math.hypot(p[0] - d.first[0], p[1] - d.first[1]) < 4 && !d.moved) return;
    d.moved = true;
    if (!d.cell) return;
    if (d.last && d.last[0] === p[0] && d.last[1] === p[1]) return;
    d.last = p;
    const xy = this.values(d.cell, p);
    if (this.tool === 'lasso' && d.cell.x !== d.cell.y) {
      const prev = d.points.at(-1);
      if (
        Math.hypot(
          this.toX(d.cell, prev[0]) - this.toX(d.cell, xy[0]),
          this.toY(d.cell, prev[1]) - this.toY(d.cell, xy[1]),
        ) < 2
      )
        return;
      const closed = d.points.length >= 3 && xy[0] === d.points[0][0] && xy[1] === d.points[0][1];
      d.points.push(xy);
      // Both polygon tests and rendering already close the final segment. Keeping the vertex
      // allows the gesture to continue, while the existing exact query remains valid.
      if (closed) return;
    } else d.points[1] = xy;
    const xs = d.points.map((v) => v[0]),
      ys = d.points.map((v) => v[1]);
    const brush = {
      member: this.member,
      x: d.cell.x,
      y: d.cell.x === d.cell.y ? null : d.cell.y,
      xmin: Math.min(...xs),
      xmax: Math.max(...xs),
      ymin: Math.min(...ys),
      ymax: Math.max(...ys),
    };
    if (this.tool === 'lasso' && brush.y !== null) brush.polygon = d.points.slice();
    this.onBrush(brush, true);
  }
  finish(e) {
    const d = this.drag;
    if (!d || d.id !== e.pointerId) return;
    this.move(e);
    if (d.moved) {
      if (d.cell) this.onBrush(this.brush, false);
    } else if (d.cell) {
      this.clickCell(d.cell, this.pos(e));
    } else {
      this.onBrush(null);
    }
    this.drag = null;
  }
  inspectionMarker(c) {
    if (!this.inspectedValues || c.x === c.y) return null;
    const px = this.toX(c, this.inspectedValues[c.x]),
      py = this.toY(c, this.inspectedValues[c.y]);
    const dx = px < c.l ? -1 : px > c.l + c.w ? 1 : 0,
      dy = py < c.t ? -1 : py > c.t + c.h ? 1 : 0;
    return {
      x: dx ? clamp(px, c.l + 6, c.l + c.w - 6) : px,
      y: dy ? clamp(py, c.t + 6, c.t + c.h - 6) : py,
      dx,
      dy,
    };
  }
  clickCell(c, p) {
    const marker = this.inspectionMarker(c);
    if (marker && Math.hypot(marker.x - p[0], marker.y - p[1]) <= 5) return;
    const b = this.brush,
      mask = this.sel?.mask;
    let inside = null;
    if (b) {
      const [vx, vy] = this.values(c, p);
      const coordinate = (axis) => (axis === c.x ? vx : axis === c.y ? vy : undefined);
      const x = coordinate(b.x),
        y = coordinate(b.y);
      if ((b.member ?? null) === this.member && x !== undefined && (b.y === null || y !== undefined)) {
        inside = containsPosition(b, x, y);
      } else if (c.x === c.y) {
        // On another marginal, the colored histogram is the projection of the selection.
        const heights = c.binHeights;
        const bin = Math.floor((p[0] - c.binLeft) / c.binWidth);
        const height = heights?.[bin] ?? 0;
        inside = height > 0 && p[1] >= c.barBottom - height && p[1] <= c.barBottom;
      }
      if (inside === false) {
        this.onBrush(null);
        return;
      }
    }
    let nearest = null,
      best = 13 ** 2;
    if (c.x !== c.y) {
      for (const i of this.data.cloud) {
        if ((!b || inside === true) && mask && !mask[i]) continue;
        const x = this.toX(c, this.data.columns[c.x][i]),
          y = this.toY(c, this.data.columns[c.y][i]);
        if (x < c.l || x > c.l + c.w || y < c.t || y > c.t + c.h) continue;
        const dist = (x - p[0]) ** 2 + (y - p[1]) ** 2;
        if (dist < best || (dist === best && nearest !== null && mask?.[i] && !mask[nearest])) {
          best = dist;
          nearest = i;
        }
      }
    }
    // Other scatter panels have no brush outline. A highlighted dot can still be inspected.
    if (b && inside === null && (nearest === null || !mask?.[nearest])) this.onBrush(null);
    else this.onInspect(nearest);
  }
  cancel() {
    const d = this.drag;
    this.drag = null;
    if (d?.moved && d.cell) this.onBrush(d.previous, false);
  }
  toX(c, x) {
    return c.l + ((x - c.xmin) / (c.xmax - c.xmin)) * c.w;
  }
  toY(c, y) {
    return c.t + c.h - ((y - c.ymin) / (c.ymax - c.ymin)) * c.h;
  }
  drawCorrelation(ctx, cell, descriptions) {
    const ui = chartColors(),
      fit = pairFit(this.distribution?.moments, cell.x, cell.y);
    ctx.save();
    if (!fit || Math.abs(fit.r) < this.correlationCutoff) ctx.globalAlpha = 0.42;
    if (fit) {
      let lo = cell.xmin,
        hi = cell.xmax;
      if (fit.slope !== 0) {
        const a = fit.x + (cell.ymin - fit.y) / fit.slope,
          b = fit.x + (cell.ymax - fit.y) / fit.slope;
        lo = Math.max(lo, Math.min(a, b));
        hi = Math.min(hi, Math.max(a, b));
      }
      if (lo <= hi) {
        ctx.beginPath();
        ctx.moveTo(this.toX(cell, lo), this.toY(cell, fit.y + fit.slope * (lo - fit.x)));
        ctx.lineTo(this.toX(cell, hi), this.toY(cell, fit.y + fit.slope * (hi - fit.x)));
        strokeOverlay(ctx, ui.text, []);
      }
    }
    const value = fit ? (Math.abs(fit.r) < 0.005 ? '0.00' : fit.r.toFixed(2).replace('-', '−')) : '—';
    const label = (this.approximate && fit ? 'r ≈ ' : cell.w < 72 ? 'r ' : 'r = ') + value;
    ctx.font = '600 11px Roboto, system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const available = Math.max(1, cell.w - 8);
    ctx.fillStyle = ui.strip;
    ctx.fillRect(cell.l + 2, cell.t + 2, Math.min(available, ctx.measureText(label).width) + 4, 15);
    ctx.fillStyle = ui.text;
    ctx.fillText(label, cell.l + 4, cell.t + 4, available);
    ctx.restore();
    if (cell.x < cell.y)
      descriptions.push(
        this.axisName(cell.x) +
          ' and ' +
          this.axisName(cell.y) +
          ', Pearson r ' +
          (fit ? value : 'undefined'),
      );
  }
  drawHistogram(ctx, cell, bottom, labelRows, lineHeight, descriptions) {
    const ui = chartColors();
    const v = cell.x,
      s = this.distribution;
    if (!this.base || !s) return;
    const comparison = this.comparison,
      full = this.base.hist[v],
      picked = comparison?.current?.[v] ?? s.hist[v],
      original = comparison?.original?.[v],
      groups = this.hostFields ? 1 : 3,
      bins = picked.length / groups;
    const [lo, hi] = this.base.limits[v];
    const native = { ...cell, l: this.toX(cell, lo), w: this.toX(cell, hi) - this.toX(cell, lo) };
    const frame = original ? cell : native;
    const width = frame.w / bins,
      barHeight = bottom - cell.t;
    const [currentWeight, originalWeight] = comparison?.weights ?? [1, 1];
    // Equal bin widths and total-weight normalization give both curves one density scale.
    const fullUnit = cell.w / native.w / (this.base.weight || 1);
    const peak =
      Math.max(
        peakWeight(picked, groups) / (currentWeight || 1),
        original ? peakWeight(original, groups) / (originalWeight || 1) : 0,
        original && this.sel?.mask ? peakWeight(full, groups) * fullUnit : 0,
      ) || 1;
    const scale = (barHeight - 9) / peak / (currentWeight || 1);
    cell.barBottom = bottom;
    cell.binLeft = frame.l;
    cell.binWidth = width;
    cell.binHeights = new Float32Array(bins);
    for (let j = 0; j < bins; j++) {
      let y = bottom;
      for (let g = 0; g < groups; g++) {
        const h = scale * picked[groups * j + g];
        y -= h;
        ctx.fillStyle = groups === 1 ? ui.full : ui.groups[g];
        ctx.fillRect(frame.l + j * width, y, Math.max(1, width - 0.5), h);
      }
      cell.binHeights[j] = bottom - y;
    }
    if (this.sel?.mask) {
      const sy = original
        ? ((barHeight - 9) * fullUnit) / peak
        : (barHeight - 9) / (peakWeight(full, groups) || 1);
      ctx.beginPath();
      ctx.moveTo(native.l, bottom);
      for (let j = 0; j < bins; j++) {
        const y = bottom - sy * binWeight(full, groups * j, groups);
        ctx.lineTo(native.l + (j / bins) * native.w, y);
        ctx.lineTo(native.l + ((j + 1) / bins) * native.w, y);
      }
      ctx.lineTo(native.l + native.w, bottom);
      ctx.strokeStyle = ui.outline;
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }
    const q = s.quantiles[v],
      labels = [];
    const label = (name, kind, value) => {
      if (!Number.isFinite(value)) return;
      const anchor = this.toX(cell, value),
        formatted = this.hostFields ? this.hostValue(v, value) : valueText(v, value);
      const text = value < cell.xmin ? '‹' + formatted : value > cell.xmax ? formatted + '›' : formatted;
      labels.push({ name, text, anchor, color: ui[kind], dashed: kind === 'mean' });
    };
    if (this.markers.interval && s.weight) {
      const left = this.toX(cell, q[0]),
        right = this.toX(cell, q[2]);
      ctx.fillStyle = ui['range-fill'];
      ctx.fillRect(left, cell.t, right - left, barHeight);
      ctx.fillStyle = ui.range;
      ctx.fillRect(left, cell.t + 1, Math.max(1, right - left), 2);
      for (const x of [left, right]) ctx.fillRect(x - 0.6, bottom - 5, 1.2, 5);
    }
    const stellar = this.stellarReference?.[v];
    if (stellar) {
      for (const key of ['prior', 'likelihood']) {
        if (!this.markers[key]) continue;
        const points = stellarCurve(stellar, cell.xmin, cell.xmax, key === 'likelihood');
        ctx.beginPath();
        for (const [i, [x, height]] of points.entries()) {
          ctx[i ? 'lineTo' : 'moveTo'](this.toX(cell, x), bottom - 1 - height * (barHeight - 9));
        }
        strokeOverlay(ctx, ui[key], key === 'prior' ? [6, 3] : [2, 2]);
      }
    }
    const prior = this.prior?.[v];
    if (prior && this.markers.prior) drawBinnedCurve(ctx, native, bottom, prior, ui.prior, [6, 3]);
    if (prior && this.markers.likelihood)
      drawBinnedCurve(
        ctx,
        native,
        bottom,
        relativeLikelihood(full, prior, groups),
        ui.likelihood,
        [2, 2],
      );
    if (original && originalWeight > 0) {
      const sy = (barHeight - 9) / peak / originalWeight;
      ctx.beginPath();
      ctx.moveTo(cell.l, bottom);
      for (let i = 0; i < bins; i++) {
        const y = bottom - sy * binWeight(original, i * groups, groups);
        ctx.lineTo(cell.l + i * width, y);
        ctx.lineTo(cell.l + (i + 1) * width, y);
      }
      ctx.lineTo(cell.l + cell.w, bottom);
      strokeOverlay(ctx, ui.original, [7, 4]);
      descriptions.push(this.axisName(v) + ', original measurement posterior overlaid');
    }
    const line = (value, color, dash) => {
      if (!Number.isFinite(value)) return;
      const x = this.toX(cell, value);
      ctx.beginPath();
      ctx.moveTo(x, cell.t);
      ctx.lineTo(x, bottom);
      ctx.setLineDash(dash);
      ctx.lineWidth = 3.6;
      ctx.strokeStyle = ui.halo;
      ctx.stroke();
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = color;
      ctx.stroke();
      ctx.setLineDash([]);
    };
    line(this.reference?.[v], ui.reference, [1.5, 3]);
    if (this.markers.median) {
      line(q[1], ui.median, []);
      label('median', 'median', q[1]);
    }
    if (this.markers.mean) {
      const mean = this.hostFields ? s.means[v] : histogramMean(s, v);
      line(mean, ui.mean, [5, 3]);
      label('mean', 'mean', mean);
    }
    if (this.markers.interval) {
      label('16th percentile', 'interval', q[0]);
      label('84th percentile', 'interval', q[2]);
    }
    line(this.inspectedValues?.[v], ui.inspection, [3, 2]);
    if (labelRows) drawMarkerLabels(ctx, cell, bottom, labels, labelRows, lineHeight);
    if (labels.length)
      descriptions.push(this.axisName(v) + ', ' + labels.map((l) => l.name + ' ' + l.text).join(', '));
  }
  hostValue(axis, value) {
    const unit = this.hostFields[axis][1];
    return number(value, axis === 2 ? 0 : 3) + (unit ? ' ' + unit : '');
  }
  axisName(axis) {
    return this.hostFields ? this.hostFields[axis][0] : variables[axis].name;
  }
  axisTitle(axis, compactLabel = false) {
    const name = this.axisName(axis);
    if (!this.hostFields && axis < 4) return this.compact && axis === 3 ? 'H/He envelope' : name;
    const unit = this.hostFields ? this.hostFields[axis][1] : variables[axis].unit;
    const label = compactLabel && name === 'Temperature' ? (this.hostFields ? 'T' : 'Teq') : name;
    return unit ? label + ' (' + unit + ')' : label;
  }
  paint() {
    const ui = chartColors();
    const cv = this.canvas,
      ctx = cv.getContext('2d'),
      axes = this.axes,
      n = axes.length,
      width = cv.parentElement.clientWidth;
    if (width < 1) return;
    const narrow = width < 480,
      perRow = this.hostFields
        ? width >= 780
          ? 6
          : width >= 430
            ? 3
            : 2
        : width < 330
          ? 2
          : width < 520
            ? 4
            : n,
      columns = this.compact ? Math.min(n, perRow) : n,
      rows = this.compact ? Math.ceil(n / columns) : n,
      margin = this.compact ? 2 : narrow ? 24 : 42,
      top = 25,
      gap = narrow ? 4 : 8;
    const cw = (width - margin - (columns - 1) * gap - 2) / columns;
    const tightLabels = cw < 90,
      bottom = tightLabels ? 33 : 21;
    const enabled =
      Number(this.markers.median) + Number(this.markers.mean) + Number(this.markers.interval);
    const labelRows =
      cw >= pairedLabelWidth ? Math.min(2, enabled) : enabled + Number(this.markers.interval);
    const lineHeight = cw < 100 ? 13 : 15;
    const labelHeight = labelRows ? labelRows * lineHeight + 5 : 0;
    const ch = Math.max(46, Math.min(95, cw * 0.73)) + labelHeight;
    const rowGap = this.compact ? gap + top + bottom : gap;
    const height = Math.ceil(top + rows * ch + rowGap * (rows - 1) + bottom);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (cv.width !== Math.round(width * dpr) || cv.height !== Math.round(height * dpr)) {
      cv.width = Math.round(width * dpr);
      cv.height = Math.round(height * dpr);
      cv.style.height = height + 'px';
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = (narrow ? '10' : '12') + 'px Roboto, system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    this.cells = [];
    const descriptions = [];
    const limits = this.comparison?.limits ?? this.base?.limits;
    const data = this.data,
      sel = this.sel || {};
    if (
      !this.scatter ||
      this.scatter.mode !== ui.mode ||
      this.scatter.limits !== this.comparison?.limits ||
      this.scatter.data !== data ||
      this.scatter.width !== cw ||
      this.scatter.height !== ch ||
      this.scatter.dpr !== dpr
    ) {
      this.scatter = {
        mode: ui.mode,
        limits: this.comparison?.limits,
        data,
        width: cw,
        height: ch,
        dpr,
        layers: new Map(),
      };
    }
    for (let iy = 0; iy < rows; iy++)
      for (let ix = 0; ix < columns; ix++) {
        const x = axes[this.compact ? iy * columns + ix : ix],
          y = this.compact ? x : axes[iy],
          l = margin + ix * (cw + gap),
          t = top + iy * (ch + rowGap);
        if (x === undefined) continue;
        const [xmin, xmax] = limits?.[x] ?? [0, 1],
          [ymin, ymax] = limits?.[y] ?? [0, 1];
        const c = { x, y, l, t, w: cw, h: ch, xmin, xmax, ymin, ymax };
        this.cells.push(c);
        if (this.compact || iy === 0) {
          ctx.fillStyle = ui.text;
          ctx.textAlign = 'center';
          ctx.fillText(this.axisTitle(x, tightLabels), l + cw / 2, t - 15, cw - 2);
        }
        if (!this.compact && ix === 0) {
          ctx.save();
          ctx.translate(narrow ? 7 : 12, t + ch / 2);
          ctx.rotate(-Math.PI / 2);
          ctx.fillStyle = ui.text;
          ctx.textAlign = 'center';
          ctx.fillText(this.axisTitle(y, tightLabels), 0, 0, ch - 2);
          ctx.restore();
        }
        if ((this.compact || iy === rows - 1) && (this.base?.weight || this.comparison?.weights?.[1])) {
          const fmt = (v) =>
            !this.hostFields && x <= 3 ? valueText(x, v) : number(v, Math.abs(xmax - xmin) < 4 ? 2 : 1);
          ctx.fillStyle = ui.muted;
          ctx.textAlign = 'left';
          ctx.fillText(fmt(xmin), l, t + ch + 12);
          ctx.textAlign = 'right';
          ctx.fillText(fmt(xmax), l + cw, t + ch + (tightLabels ? 24 : 12));
        }
        ctx.save();
        ctx.beginPath();
        ctx.rect(l, t, cw, ch);
        ctx.clip();
        ctx.fillStyle = x === y ? ui.hist : ui.field;
        ctx.fillRect(l, t, cw, ch);
        ctx.strokeStyle = ui.grid;
        ctx.lineWidth = 0.65;
        ctx.beginPath();
        for (const a of [0.25, 0.5, 0.75]) {
          ctx.moveTo(l + cw * a, t);
          ctx.lineTo(l + cw * a, t + ch);
          if (x !== y) {
            ctx.moveTo(l, t + ch * a);
            ctx.lineTo(l + cw, t + ch * a);
          }
        }
        ctx.stroke();
        if (x === y) {
          this.drawHistogram(ctx, c, t + ch - labelHeight, labelRows, lineHeight, descriptions);
        } else if (this.base && data?.n) {
          const key = x * 7 + y;
          let layer = this.scatter.layers.get(key);
          if (!layer) {
            layer = new DotPanel(c, data, narrow, dpr, data.groups ? ui.scatter : ui.hostScatter);
            this.scatter.layers.set(key, layer);
          }
          ctx.drawImage(layer.show(sel.mask ?? null), l, t, cw, ch);
        }
        const b = this.brush;
        if (
          b &&
          (b.member ?? null) === this.member &&
          b.x === x &&
          (x === y ? b.y === null : b.y === y)
        ) {
          ctx.fillStyle = ui['brush-fill'];
          ctx.strokeStyle = ui.brush;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          if (b.polygon) {
            b.polygon.forEach(([vx, vy], i) =>
              ctx[i ? 'lineTo' : 'moveTo'](this.toX(c, vx), this.toY(c, vy)),
            );
            ctx.closePath();
          } else {
            const a = this.toX(c, b.xmin),
              w = this.toX(c, b.xmax) - a;
            ctx.rect(
              a,
              b.y === null ? t : this.toY(c, b.ymax),
              w,
              b.y === null ? ch - labelHeight : this.toY(c, b.ymin) - this.toY(c, b.ymax),
            );
          }
          ctx.fill();
          ctx.stroke();
        }
        if (x !== y && this.showCorrelation && this.distribution)
          this.drawCorrelation(ctx, c, descriptions);
        const marker = this.inspectionMarker(c);
        if (marker && data?.n) {
          ctx.translate(marker.x, marker.y);
          ctx.beginPath();
          if (marker.dx || marker.dy) {
            ctx.rotate(Math.atan2(marker.dy, marker.dx));
            ctx.moveTo(5, 0);
            ctx.lineTo(-4, -4);
            ctx.lineTo(-4, 4);
            ctx.closePath();
          } else ctx.arc(0, 0, 4.5, 0, Math.PI * 2);
          ctx.lineWidth = 2.2;
          ctx.fillStyle = ui['inspection-fill'];
          ctx.strokeStyle = ui.inspection;
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      }
    if (!sel.mask && this.scatter.layers.size) this.restPanels();
    if (cv.id === 'plot')
      document.getElementById('draw-edge').hidden =
        this.compact ||
        !this.inspectedValues ||
        !data?.n ||
        !axes.some((v) => {
          const [lo, hi] = data.domain(v);
          return this.inspectedValues[v] < lo || this.inspectedValues[v] > hi;
        });
    const description = descriptions.join('. ');
    if (cv.getAttribute('aria-description') !== description)
      cv.setAttribute('aria-description', description);
    // The composition triangle of the same planet shows the same draws in the same frame.
    this.companion?.paint();
  }
}
