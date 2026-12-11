import { chartColors } from './chart-colors.mjs';
// Six buttons share the same weighted summaries and native planet as the main chart.
import { axesKey, fieldNames, quantities } from './joint-fields.mjs';
import { axis, quantityAxis, drawProfileBands, drawProfileLine } from './profile-render.mjs';

function tickLabel(value, digits = 3) {
  if (value !== 0 && (Math.abs(value) < 0.001 || Math.abs(value) >= 1e5))
    return Number(value.toPrecision(digits)).toExponential().replace('e+', 'e');
  return String(Number(value.toPrecision(digits)));
}
function chartValue(scale, z) {
  return scale.log && scale.isMass ? 100 * 10 ** -z : scale.from(z);
}
function fieldTitle(field, mode) {
  if (field === 'r' && mode.inverse) return 'Mass at radius';
  return field === 'tau' ? 'Optical depth' : quantities[field].name;
}

export class ProfileOverview {
  constructor(element, onFocus) {
    this.element = element;
    this.tiles = fieldNames.map((field) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'profile-tile';
      button.dataset.field = field;
      button.setAttribute('aria-controls', 'profile-detail');
      const header = document.createElement('span'),
        name = document.createElement('strong'),
        unit = document.createElement('small');
      header.className = 'tile-heading';
      header.append(name, unit);
      const canvas = document.createElement('canvas');
      canvas.setAttribute('aria-hidden', 'true');
      button.append(header, canvas);
      button.onclick = () => onFocus(field);
      element.append(button);
      return { field, button, name, unit, canvas };
    });
    element.addEventListener('keydown', (event) => {
      const i = this.tiles.findIndex((tile) => tile.button === event.target);
      const offsets = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -3, ArrowDown: 3 };
      if (i < 0 || !(event.key in offsets)) return;
      event.preventDefault();
      const next = this.tiles[(i + offsets[event.key] + this.tiles.length) % this.tiles.length];
      next.button.focus({ preventScroll: true });
      onFocus(next.field);
    });
  }

  draw(chart, full, sub, active, planet) {
    const mode = chart.mode,
      width = this.element.clientWidth,
      horizontal = chart.geom?.horizontal;
    if (!horizontal || !width) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (this.focused !== mode.field) {
      for (const { field, button } of this.tiles)
        button.setAttribute('aria-pressed', String(field === mode.field));
      this.focused = mode.field;
    }
    const scales = fieldNames.map((field) => chart.isFieldLog(field));
    const signature = [
      width,
      dpr,
      chartColors().mode,
      axesKey(mode),
      chart.detail,
      active,
      ...scales,
    ].join('/');
    const old = this.last;
    if (old?.full === full && old?.sub === sub && old?.planet === planet && old?.signature === signature)
      return;
    this.last = { full, sub, planet, signature };
    const xCaption = horizontal.log
      ? 'Mass above shell (% of total mass)'
      : horizontal.name + ' (' + horizontal.unit + ')';
    document.getElementById('overview-coordinate').textContent = xCaption;
    for (let i = 0; i < this.tiles.length; i++) {
      const tile = this.tiles[i],
        field = tile.field,
        fs = full?.fields[field],
        ss = sub?.fields[field],
        p = planet?.[field];
      const title = fieldTitle(field, mode);
      tile.name.textContent = title;
      const values = [fs?.low3, fs?.high3, fs?.mean, ss?.low3, ss?.high3, ss?.mean, p?.y];
      let vertical;
      if (field === 'r') {
        let max = 0;
        for (const a of values) if (a) for (const y of a) if (Number.isFinite(y) && y > max) max = y;
        vertical = axis(mode.inverse, mode, mode.inverse && chart.detail, max || 1);
      } else vertical = quantityAxis(field, scales[i], values);
      const unit = field === 'tau' ? 'τ' : vertical.button;
      tile.unit.textContent = unit + (vertical.log && !vertical.isMass ? ' · log' : '');
      tile.button.setAttribute('aria-label', 'Show ' + title.toLowerCase() + ' in the main viewer');
      this.drawTile(tile.canvas, horizontal, vertical, fs, ss, active, p, dpr);
    }
  }

  drawTile(canvas, horizontal, vertical, full, sub, active, planet, dpr) {
    const ui = chartColors();
    const width = canvas.clientWidth,
      height = canvas.clientHeight;
    if (width < 1 || height < 1) return;
    const w = Math.round(width * dpr),
      h = Math.round(height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const wide = width >= 145,
      left = wide ? 36 : 4,
      right = width - 4,
      top = 7,
      bottom = height - 17;
    let low = Infinity,
      high = -Infinity;
    for (const s of [full, sub, planet])
      if (s?.x?.length) {
        low = Math.min(low, horizontal.to(s.x[0]));
        high = Math.max(high, horizontal.to(s.x.at(-1)));
      }
    ctx.fillStyle = ui.field;
    ctx.fillRect(left, top, right - left, bottom - top);
    ctx.strokeStyle = ui.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, top);
    ctx.lineTo(left, bottom);
    ctx.lineTo(right, bottom);
    ctx.moveTo(left, (top + bottom) / 2);
    ctx.lineTo(right, (top + bottom) / 2);
    ctx.stroke();
    if (!Number.isFinite(low) || high <= low) return;
    const X = (x) => left + ((horizontal.to(x) - low) / (high - low)) * (right - left);
    const Y = (y) => bottom - (vertical.to(y) / vertical.end) * (bottom - top);
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top - 1, right - left, bottom - top + 2);
    ctx.clip();
    drawProfileBands(ctx, X, Y, full, sub, active, 1.65);
    if (planet) drawProfileLine(ctx, X, Y, planet.x, planet.y, ui.planet, [4, 2], 1.65);
    ctx.restore();
    ctx.fillStyle = ui.muted;
    ctx.font = '11px Roboto, system-ui, sans-serif';
    ctx.textBaseline = 'alphabetic';
    const lo = chartValue(horizontal, low),
      hi = chartValue(horizontal, high);
    let digits = 3;
    while (digits < 12 && tickLabel(lo, digits) === tickLabel(hi, digits)) digits++;
    ctx.textAlign = 'left';
    ctx.fillText(tickLabel(lo, digits), left, height - 2);
    ctx.textAlign = 'right';
    ctx.fillText(tickLabel(hi, digits), right, height - 2);
    if (wide) {
      ctx.fillText(tickLabel(chartValue(vertical, vertical.end)), left - 4, top + 4);
      ctx.fillText(tickLabel(chartValue(vertical, 0)), left - 4, bottom);
    }
  }
}
