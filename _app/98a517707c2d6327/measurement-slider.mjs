import { chartColors } from './chart-colors.mjs';
// A shared physical axis for the measured center, the ±1σ interval and its Gaussian.
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const significant = (x, digits = 5) => String(Number(x.toPrecision(digits)));

function element(tag, cls, text) {
  const el = document.createElement(tag);
  el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}

export class MeasurementSlider {
  constructor(field, onEdit) {
    this.field = field;
    this.onEdit = onEdit;
    this.full = false;
    this.root = element('div', 'measurement-slider');
    this.root.setAttribute('role', 'group');
    this.root.setAttribute('aria-label', field.label + ' and measurement uncertainty');
    const caption = element('div', 'uncertainty-caption');
    this.interval = element('span', 'interval-readout');
    this.zoom = element('button', 'scale-toggle', 'Full range');
    this.zoom.type = 'button';
    this.zoom.addEventListener('click', () => {
      this.full = !this.full;
      this.update(this.center, this.sigma, true);
    });
    caption.append(this.interval, this.zoom);

    this.axis = element('div', 'measurement-axis');
    this.mean = element('input', 'center-slider');
    this.mean.type = 'range';
    this.mean.step = 'any';
    this.mean.id = 'slide-' + field.key;
    this.mean.setAttribute('aria-describedby', 'measurement-help');
    this.mean.setAttribute('aria-label', 'Adjust ' + field.label.toLowerCase());
    this.mean.addEventListener('pointerdown', (e) => {
      if (e.button === 0) {
        this.movingMean = true;
        this.mean.setPointerCapture(e.pointerId);
      }
    });
    const finishMean = () => {
      this.movingMean = false;
      this.update(this.center, this.sigma);
    };
    this.mean.addEventListener('pointerup', finishMean);
    this.mean.addEventListener('pointercancel', finishMean);
    this.mean.addEventListener('lostpointercapture', finishMean);
    this.mean.addEventListener('input', () => {
      const step = Math.min(field.step, this.keyStep());
      const value = Math.round(this.mean.valueAsNumber / step) * step;
      this.onEdit(field.key, clamp(Number(value.toPrecision(13)), field.lo, field.hi));
    });

    this.rail = element('div', 'sigma-rail');
    this.band = element('span', 'sigma-band');
    this.rail.append(this.band);
    this.handles = [-1, 1].map((side) => {
      const end = side < 0 ? 'lower' : 'upper';
      const handle = element('button', 'sigma-handle ' + end);
      handle.type = 'button';
      handle.id = field.key + '-sigma-' + end;
      handle.dataset.side = side;
      handle.setAttribute('role', 'slider');
      handle.setAttribute('aria-describedby', 'measurement-help');
      handle.setAttribute('aria-label', field.label + ' ' + end + ' 1σ endpoint');
      handle.title = 'Drag to change ' + field.label.toLowerCase() + ' uncertainty';
      handle.addEventListener('keydown', (e) => this.handleKey(e, side));
      this.rail.append(handle);
      return handle;
    });

    this.canvas = element('canvas', 'measurement-bell');
    this.canvas.setAttribute('role', 'img');
    this.axis.append(element('div', 'center-track'), this.mean, this.rail, this.canvas);
    this.axis.addEventListener('pointerdown', (e) => this.begin(e));
    this.axis.addEventListener('pointermove', (e) => this.move(e));
    this.axis.addEventListener('pointerup', (e) => this.end(e));
    this.axis.addEventListener('pointercancel', (e) => this.end(e));
    this.axis.addEventListener('lostpointercapture', (e) => this.end(e));
    const ticks = element('div', 'measurement-ticks');
    this.leftTick = element('span', '');
    this.rightTick = element('span', '');
    ticks.append(this.leftTick, this.rightTick);
    this.root.append(caption, this.axis, ticks);
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }

  get validCenter() {
    return Number.isFinite(this.center) && this.center >= this.field.lo && this.center <= this.field.hi;
  }

  keyStep() {
    const span = this.hi - this.lo;
    return 10 ** Math.floor(Math.log10(span / 80));
  }

  minSigma() {
    if (this.field.key === 'mass') return 0;
    // Keep a positive radius error while allowing even very precise typed measurements.
    return Math.min(this.field.step / 100, this.keyStep() / 10, this.sigma > 0 ? this.sigma : Infinity);
  }

  position(x) {
    return clamp((x - this.lo) / (this.hi - this.lo), 0, 1);
  }

  update(center, sigma, fit = false) {
    const wasValid = this.validCenter;
    this.center = center;
    this.sigma = sigma;
    const { field } = this;
    const m = this.validCenter ? center : (field.lo + field.hi) / 2;
    const s = Number.isFinite(sigma) && sigma >= 0 ? sigma : 0;
    const resolution = Math.max(1, Math.abs(m)) * Number.EPSILON * 32;
    if (!this.drag && !this.movingMean) {
      const oldSpan = this.hi - this.lo;
      if (this.full || !this.validCenter) {
        this.lo = Math.min(field.lo, m - s);
        this.hi = Math.max(field.hi, m + s);
        if (!Number.isFinite(this.hi - this.lo)) [this.lo, this.hi] = [field.lo, field.hi];
      } else if (fit || !wasValid || this.lo === undefined) {
        const half = Math.max(resolution, Math.min(Number.MAX_VALUE / 4, 3.25 * (s || 8 * field.step)));
        this.lo = m - half;
        this.hi = m + half;
      } else if (m - s <= this.lo || m + s >= this.hi) {
        const half = Math.min(
          Number.MAX_VALUE / 4,
          Math.max(resolution, (this.hi - this.lo) / 2, s * 1.4),
        );
        this.lo = m - half;
        this.hi = m + half;
      }
      if (
        fit ||
        this.referenceSigma === undefined ||
        Math.abs(this.hi - this.lo - oldSpan) > 1e-8 * oldSpan
      )
        this.referenceSigma = s || (this.hi - this.lo) / 6.5;
    }
    const lowCenter = Math.max(field.lo, this.lo),
      highCenter = Math.min(field.hi, this.hi);
    const span = this.hi - this.lo;
    const coordinate = (x) =>
      significant(
        x,
        clamp(Math.ceil(Math.log10(Math.max(1, Math.abs(x))) - Math.log10(span / 100)) + 1, 5, 16),
      );
    this.mean.min = lowCenter;
    this.mean.max = highCenter;
    this.mean.value = m;
    this.mean.setAttribute(
      'aria-valuetext',
      this.validCenter ? coordinate(m) + ' ' + field.unit : 'Enter a valid center',
    );
    // Native thumb centers are inset by half a thumb at both ends of an input.
    this.mean.style.left = 'calc(' + 100 * this.position(lowCenter) + '% - var(--thumb-radius))';
    this.mean.style.width =
      'calc(' +
      100 * (this.position(highCenter) - this.position(lowCenter)) +
      '% + 2 * var(--thumb-radius))';
    const a = this.position(m - s),
      b = this.position(m + s);
    this.band.style.left = a * 100 + '%';
    this.band.style.width = (b - a) * 100 + '%';
    const validError = Number.isFinite(sigma) && sigma >= 0 && (field.key === 'mass' || sigma > 0);
    this.handles.forEach((handle, i) => {
      const side = i === 0 ? -1 : 1,
        value = m + side * s;
      handle.style.left = (i === 0 ? a : b) * 100 + '%';
      handle.disabled = !this.validCenter;
      handle.setAttribute(
        'aria-valuemin',
        i === 0 ? Math.min(this.lo, value) : Math.min(m + this.minSigma(), value),
      );
      handle.setAttribute(
        'aria-valuemax',
        i === 0 ? Math.max(m - this.minSigma(), value) : Math.max(this.hi, value),
      );
      handle.setAttribute('aria-valuenow', value);
      handle.setAttribute(
        'aria-valuetext',
        significant(value) + ' ' + field.unit + ', uncertainty ±' + significant(s) + ' ' + field.unit,
      );
    });
    this.zoom.textContent = this.full ? 'Focus range' : 'Full range';
    this.zoom.setAttribute(
      'aria-label',
      (this.full ? 'Focus on the 1σ interval for ' : 'Show full range for ') + field.label.toLowerCase(),
    );
    this.interval.textContent =
      this.validCenter && validError
        ? s === 0
          ? 'Zero measurement error'
          : '1σ interval · ' + coordinate(m - s) + ' – ' + coordinate(m + s)
        : '1σ measurement interval';
    this.leftTick.textContent = coordinate(this.lo);
    this.rightTick.textContent = coordinate(this.hi) + ' ' + field.unit;
    this.canvas.setAttribute(
      'aria-label',
      this.validCenter && validError
        ? field.label +
            ' measurement, center ' +
            significant(m) +
            ' ' +
            field.unit +
            ' and standard deviation ' +
            significant(s) +
            ' ' +
            field.unit
        : 'Enter a valid center and uncertainty to see the measurement distribution',
    );
    this.draw();
  }

  begin(e) {
    if (e.button !== 0 || this.drag || !this.validCenter || e.target === this.mean) return;
    const handle = e.target.closest('.sigma-handle');
    if (!handle && !this.rail.contains(e.target) && e.target !== this.canvas) return;
    const rect = this.axis.getBoundingClientRect(),
      units = (this.hi - this.lo) / rect.width;
    const distance = (e.clientX - rect.left) * units + this.lo - this.center;
    const side = handle ? Number(handle.dataset.side) : distance < 0 ? -1 : 1;
    this.drag = {
      id: e.pointerId,
      x: e.clientX,
      side,
      units,
      fromHandle: !!handle,
      sigma: handle ? Math.max(0, this.sigma || 0) : Math.abs(distance),
    };
    this.axis.setPointerCapture(e.pointerId);
    this.handles[side < 0 ? 0 : 1].focus({ preventScroll: true });
    this.root.classList.add('adjusting');
    e.preventDefault();
    if (!handle) this.editSigma(this.drag.sigma);
  }

  editSigma(value) {
    const sigma = Number(Math.max(this.minSigma(), value).toPrecision(6));
    if (Number.isFinite(sigma) && sigma !== this.sigma) this.onEdit(this.field.key + '_error', sigma);
  }

  move(e) {
    const drag = this.drag;
    if (!drag || e.pointerId !== drag.id) return;
    if (drag.fromHandle && e.clientX === drag.x && drag.sigma > 0) {
      if (this.sigma !== drag.sigma) this.onEdit(this.field.key + '_error', drag.sigma);
    } else this.editSigma(drag.sigma + drag.side * (e.clientX - drag.x) * drag.units);
  }

  end(e) {
    if (this.drag?.id !== e.pointerId) return;
    if (e.type === 'pointerup') this.move(e);
    this.drag = null;
    this.root.classList.remove('adjusting');
    if (this.axis.hasPointerCapture(e.pointerId)) this.axis.releasePointerCapture(e.pointerId);
    this.update(this.center, this.sigma);
  }

  handleKey(e, side) {
    const delta = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10 }[
      e.key
    ];
    if (delta === undefined && e.key !== 'Home' && e.key !== 'End') return;
    e.preventDefault();
    const maxDrawn = side < 0 ? this.center - this.lo : this.hi - this.center;
    if (e.key === 'Home' || e.key === 'End') {
      const outerEnd = side < 0 ? 'Home' : 'End';
      this.editSigma(e.key === outerEnd ? maxDrawn : this.minSigma());
    } else this.editSigma((this.sigma || 0) + side * delta * this.keyStep() * (e.shiftKey ? 10 : 1));
  }

  draw() {
    const ui = chartColors();
    const c = this.canvas,
      width = c.clientWidth,
      height = c.clientHeight;
    if (!width || !height || this.lo === undefined) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    if (c.width !== Math.round(width * ratio) || c.height !== Math.round(height * ratio)) {
      c.width = Math.round(width * ratio);
      c.height = Math.round(height * ratio);
    }
    const ctx = c.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    if (
      !this.validCenter ||
      !Number.isFinite(this.sigma) ||
      this.sigma < 0 ||
      (this.field.key === 'radius' && this.sigma === 0)
    )
      return;
    const x = this.position(this.center) * width,
      s = (this.sigma / (this.hi - this.lo)) * width,
      base = height - 1;
    const peak = Math.min(height - 3, ((height - 3) * 0.75 * this.referenceSigma) / (this.sigma || 1));
    ctx.strokeStyle = ui.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, base);
    ctx.lineTo(width, base);
    ctx.stroke();
    if (s < 0.35) {
      ctx.strokeStyle = ui.full;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(x, base);
      ctx.lineTo(x, 2);
      ctx.stroke();
      return;
    }
    // Sample in standard deviations so a narrow peak stays visible on the full scale.
    const minZ = Math.max(-8, -x / s),
      maxZ = Math.min(8, (width - x) / s);
    const trace = (lo, hi) => {
      ctx.beginPath();
      for (let j = 0; j <= 120; j++) {
        const z = lo + ((hi - lo) * j) / 120;
        const y = base - peak * Math.exp(-0.5 * z * z);
        if (!j) ctx.moveTo(x + z * s, y);
        else ctx.lineTo(x + z * s, y);
      }
    };
    const fill = (lo, hi, color) => {
      trace(lo, hi);
      ctx.lineTo(x + hi * s, base);
      ctx.lineTo(x + lo * s, base);
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
    };
    fill(minZ, maxZ, ui['bell-fill']);
    fill(Math.max(-1, minZ), Math.min(1, maxZ), ui['bell-centre']);
    trace(minZ, maxZ);
    ctx.strokeStyle = ui.bell;
    ctx.lineWidth = 1.65;
    ctx.stroke();
    ctx.setLineDash([2, 3]);
    ctx.strokeStyle = ui.neutral;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, 1);
    ctx.lineTo(x, base);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}
