import { chartColors } from './chart-colors.mjs';
// The overview and the detailed chart use the same physical scales, colours and bands.
import { massDepth } from './profile-coordinates.mjs';
import { quantities } from './joint-fields.mjs';
const fmt = (n, d = 3) => (Number.isFinite(n) ? String(Number(n.toFixed(d))) : '—');
const remaining = massDepth;
const enclosed = (z) => -Math.expm1(-z * Math.LN10);
function niceStep(span, steps) {
  const rough = span / steps,
    pow = 10 ** Math.floor(Math.log10(rough));
  return ([1, 2, 2.5, 5, 10].find((n) => n * pow >= rough) ?? 10) * pow;
}
export function axis(isMass, mode, detail, max) {
  const normalized = isMass ? mode.massFraction : mode.radiusFraction;
  const log = isMass && normalized && detail;
  const physicalUnit = isMass ? 'M⊕' : 'R⊕',
    fractionUnit = isMass ? 'm/M' : 'r/Rtr';
  const end = log
    ? Math.max(1, Math.ceil(remaining(max) - 1e-7))
    : normalized
      ? 1
      : Math.max(1e-9, Math.ceil(max / niceStep(max || 1, 5)) * niceStep(max || 1, 5));
  return {
    end,
    log,
    isMass,
    normalized,
    unit: normalized ? fractionUnit : physicalUnit,
    name: log ? 'Mass above shell' : isMass ? 'Enclosed mass' : 'Radius',
    textUnit: normalized ? (isMass ? 'M' : 'Rtr') : physicalUnit,
    button: log ? '%' : normalized ? fractionUnit : physicalUnit,
    to: log ? remaining : (x) => x,
    from: log ? enclosed : (x) => x,
  };
}
export function ticks(a, start, end, count) {
  const step =
    a.log && end - start >= 2
      ? Math.max(1, Math.ceil((end - start) / count))
      : niceStep(end - start, count);
  const output = [];
  for (let i = Math.ceil(start / step - 1e-9); i <= Math.floor(end / step + 1e-9); i++) {
    const coord = i * step,
      value = a.log ? 10 ** (2 - coord) : coord;
    let label;
    if (a.field && a.log) {
      const v = a.from(coord);
      label = v < 0.01 || v >= 1e5 ? v.toExponential(0) : String(Number(v.toPrecision(3)));
    } else if (a.log)
      label =
        value < 0.001
          ? value.toExponential(0).replace('e-', 'e−')
          : String(Number(value.toPrecision(3)));
    else
      label =
        Math.abs(value) > 0 && Math.abs(value) < 0.0001
          ? value.toExponential(1)
          : fmt(value, Math.min(12, Math.max(1, -Math.floor(Math.log10(step)) + 1)));
    output.push([coord, label]);
  }
  return output;
}
export function quantityAxis(field, log, sources) {
  const q = quantities[field];
  let low = Infinity,
    high = 0;
  for (const values of sources)
    if (values)
      for (const v of values) {
        if (Number.isFinite(v) && (!log || v > 0)) {
          low = Math.min(low, v);
          high = Math.max(high, v);
        }
      }
  if (!Number.isFinite(low)) {
    low = 1;
    high = 10;
  }
  const floor = Math.floor(Math.log10(Math.max(1e-30, low)));
  const step = niceStep(high || 1, 5);
  return {
    field,
    log,
    end: log
      ? Math.max(1, Math.ceil(Math.log10(high || 1)) - floor)
      : Math.max(step, Math.ceil(high / step) * step),
    name: field === 'tau' ? 'Optical depth' : q.name,
    unit: q.unit,
    textUnit: q.unit === 'dimensionless' ? '' : q.unit,
    button: field === 'tau' ? 'τ' : q.unit,
    to: log ? (v) => (v > 0 ? Math.log10(v) - floor : NaN) : (v) => v,
    from: log ? (z) => 10 ** (z + floor) : (z) => z,
  };
}

export function drawProfileLine(ctx, X, Y, x, y, color, dash = [], width = 2.3) {
  ctx.beginPath();
  let pen = false;
  for (let i = 0; i < x.length; i++) {
    const a = X(x[i]),
      b = Y(y[i]);
    if (!Number.isFinite(a) || !Number.isFinite(b)) {
      pen = false;
      continue;
    }
    if (pen) ctx.lineTo(a, b);
    else ctx.moveTo(a, b);
    pen = true;
  }
  ctx.setLineDash(dash);
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.stroke();
  ctx.setLineDash([]);
}

export function drawProfileBands(ctx, X, Y, full, selected, active, width = 2.3) {
  const ui = chartColors();
  function series(s, color, rgb, opacity) {
    if (!s?.x.length) return;
    for (let level = 3; level >= 1; level--) {
      const low = s['low' + level],
        high = s['high' + level];
      ctx.beginPath();
      let i = 0;
      while (i < s.x.length) {
        while (i < s.x.length && !Number.isFinite(high[i])) i++;
        const start = i;
        for (; i < s.x.length && Number.isFinite(high[i]); i++) {
          if (i === start) ctx.moveTo(X(s.x[i]), Y(high[i]));
          else ctx.lineTo(X(s.x[i]), Y(high[i]));
        }
        for (let j = i - 1; j >= start; j--) ctx.lineTo(X(s.x[j]), Y(low[j]));
        if (i > start) ctx.closePath();
      }
      ctx.fillStyle = 'rgba(' + rgb + ',' + opacity[level - 1] + ')';
      ctx.fill();
    }
    drawProfileLine(ctx, X, Y, s.x, s.mean, color, [], width);
  }
  series(
    full,
    active ? ui.neutral : ui.full,
    active ? ui['neutral-band'] : ui['full-band'],
    active ? [0.21, 0.14, 0.09] : [0.3, 0.18, 0.09],
  );
  series(selected, ui.selected, ui['selected-band'], [0.31, 0.19, 0.1]);
}
