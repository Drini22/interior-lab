// The composition triangle of one planet: its posterior draws over core, mantle and water, whole and enlarged, with
// the lines of equal radius of the median planet of the draws shown (triangle-model.mjs).
//
// The plot belongs to a row's histograms (a PairPlot): it reads the draws, the selection and the inspected planet
// from them and is painted in the frame they are painted in, so both always show the same run.
import { chartColors } from './chart-colors.mjs';
import { loadAsset, openEngine } from './engine.mjs';
import { number } from './posterior.mjs';
import { parameters } from './measurements.mjs';
import {
  IRON_LEAST,
  WATER_MOST,
  referencePlanet,
  largestCore,
  field,
  levelLine,
  between,
  lineEnds,
  roundLevels,
  zoomWindow,
  axisSteps,
} from './triangle-model.mjs';

const H3 = Math.sqrt(3) / 2,
  clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x)),
  FONT = 'px Roboto, system-ui, sans-serif',
  STRETCHES = [16, 12, 10, 8, 6, 5, 4, 3, 2.5, 2, 1.5, 1];
const percent = (x, step = 0.01) => (100 * x).toFixed(step < 0.01 ? 1 : 0) + '%';
// H/He in percent of the mass: a decimal above one percent, two digits below.
const gasText = (p) => (p >= 1 ? number(p, 1) : Number(p.toPrecision(2)).toString()) + '%';

// One engine for the triangles of the page, opened with the first of them. It only answers for single planets: the
// sampler's engines are in its workers.
let model = null;
export function triangleModel() {
  return (model ??= (async () => {
    const [manifest, weights, wasm, catalogue] = await Promise.all([
      loadAsset('./data/model.json'),
      loadAsset('./data/weights.f32', true),
      loadAsset('./inference.wasm?prior=1', true),
      loadAsset('./data/cases.json'),
    ]);
    const engine = await openEngine(manifest, new Float32Array(weights), wasm);
    return (inputs) =>
      referencePlanet(engine, manifest.radiusFeatures.condensation, catalogue.constants, inputs);
  })().catch((error) => {
    model = null; // the next triangle that opens asks again
    throw error;
  }));
}

// Where the draws of a cloud are in the triangle, and what nearly all of them stay below.
const placed = new WeakMap();
function shares(d) {
  let s = placed.get(d);
  if (s && s.cloud === d.cloud) return s;
  const [c0, c1, c2] = d.columns,
    core = new Float32Array(d.n),
    water = new Float32Array(d.n),
    cores = [],
    waters = [];
  for (const i of d.cloud) {
    const sum = c0[i] + c1[i] + c2[i];
    core[i] = c0[i] / sum;
    water[i] = c2[i] / sum;
    if (sum > 0) {
      cores.push(core[i]);
      waters.push(water[i]);
    }
  }
  const high = (a, q) => (a.length ? a.sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(q * a.length))] : 0);
  s = { cloud: d.cloud, core, water, coreMost: high(cores, 0.995), waterMost: high(waters, 0.99) };
  placed.set(d, s);
  return s;
}
function median(values) {
  if (!values.length) return NaN;
  values.sort((a, b) => a - b);
  return values[values.length >> 1];
}
let hatch = null;
function hatching(ctx, ui) {
  if (hatch?.mode === ui.mode) return hatch.pattern;
  const tile = document.createElement('canvas');
  tile.width = tile.height = 8;
  const t = tile.getContext('2d');
  t.fillStyle = ui.hist;
  t.fillRect(0, 0, 8, 8);
  t.strokeStyle = ui.unselected;
  t.globalAlpha = 0.55;
  t.lineWidth = 1.3;
  t.beginPath();
  for (const o of [-8, 0, 8]) {
    t.moveTo(o, 8);
    t.lineTo(o + 8, 0);
  }
  t.stroke();
  hatch = { mode: ui.mode, pattern: ctx.createPattern(tile, 'repeat') };
  return hatch.pattern;
}

export class TrianglePlot {
  /**
   * ``box``: where the canvas goes. ``pair``: the histograms of the same planet. ``context()``: the planet's
   * measurements (``member``), its star's (``star``), the summary of the host draws shown (``host``) and the
   * catalogue's constants. ``onInspect(draw)``: a click on a dot.
   */
  constructor(box, pair, context, onInspect) {
    this.box = box;
    this.pair = pair;
    this.context = context;
    this.onInspect = onInspect;
    this.open = false;
    this.make = null;
    this.failed = false;
    this.window = null;
    this.lines = null;
    this.linesKey = null;
    this.panels = [];
    const cv = (this.canvas = document.createElement('canvas'));
    cv.setAttribute('role', 'img');
    box.prepend(cv);
    cv.addEventListener('click', (e) => this.click(e));
  }
  show(open) {
    this.open = open;
    this.box.hidden = !open;
    if (!open) return;
    this.failed = false;
    triangleModel().then(
      (make) => {
        this.make = make;
        if (this.open && !this.disposed) this.paint();
      },
      () => {
        this.failed = true;
        if (this.open && !this.disposed) this.paint();
      },
    );
    this.paint();
  }
  dispose() {
    this.disposed = true;
    this.open = false;
  }
  // The planet the level lines are for: the medians of the draws shown, around the median of their stars.
  inputs() {
    const pair = this.pair,
      d = pair.data,
      s = pair.distribution ?? pair.base,
      mask = pair.sel?.mask,
      ctx = this.context();
    const middle = (v) => {
      const q = s?.quantiles?.[v]?.[1];
      if (Number.isFinite(q)) return q;
      // A brush that moves has no quantiles yet: the median of its dots stands in.
      const col = d.columns[v],
        values = [];
      for (const i of d.cloud) if (!mask || mask[i]) values.push(col[i]);
      return median(values);
    };
    let measured = null;
    try {
      measured = parameters({ ...ctx.star, ...ctx.member }, ctx.constants);
    } catch {}
    const star = (j) => {
      const q = ctx.host?.[j]?.quantiles?.[1];
      return Number.isFinite(q) ? q : measured?.[j];
    };
    const logGas = middle(3);
    return {
      mass: middle(4),
      logGas,
      gas: 10 ** (logGas - 2),
      teq: middle(6),
      si: star(3),
      mg: star(4),
      age: star(5),
      // The prior's own limit: the star with the least Si/Fe and Mg/Fe it may be given, and a core of the least iron.
      outer: measured ? largestCore(measured[15], measured[16], IRON_LEAST) : 1,
    };
  }
  build(inputs, win) {
    const planet = this.make(inputs);
    // The radius rises steeply over the first thousandths of water: the rows of the lattices are closest there
    // (``bend``), and a line is then within a tenth of the step to the next one (tools/check_triangle.mjs).
    const whole = field(planet, { rows: 44, columns: 8, bend: 2 }),
      zoom = field(planet, { waterTop: Math.min(WATER_MOST, win.water), rows: 48, columns: 12, bend: 2 });
    return {
      planet,
      whole: { F: whole, levels: roundLevels(whole.lo, whole.hi, 6) },
      zoom: { F: zoom, levels: roundLevels(zoom.lo, zoom.hi, 15) },
    };
  }
  paint() {
    if (!this.open || this.disposed) return;
    const ui = chartColors(),
      cv = this.canvas,
      ctx = cv.getContext('2d'),
      width = this.box.clientWidth;
    if (width < 1) return;
    const pair = this.pair,
      d = pair.data,
      ready = !!(d?.n && pair.base),
      two = width >= 640,
      S = Math.round(two ? clamp(width * 0.36, 230, 330) : clamp(width - 96, 170, 330)),
      high = Math.round(S * H3),
      top = 30,
      bottom = 46,
      left = 58,
      zoomLeft = two ? left + S + 46 : 0,
      zoomTop = two ? 0 : top + high + bottom + 8,
      room = width - zoomLeft - left - 8,
      height = zoomTop + top + high + bottom + 26,
      dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (cv.width !== Math.round(width * dpr) || cv.height !== Math.round(height * dpr)) {
      cv.width = Math.round(width * dpr);
      cv.height = Math.round(height * dpr);
      cv.style.height = height + 'px';
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.textBaseline = 'middle';
    const s = ready ? shares(d) : null;
    if (s) this.window = zoomWindow(s.waterMost, s.coreMost, this.window);
    const win = this.window ?? { water: WATER_MOST, core: 0.5 };
    // The enlarged plot keeps the triangle's shape unless the draws are a thin strip: then water is stretched.
    const span = win.core + win.water / 2,
      zx = Math.min(room / span, high / (win.water * H3)),
      stretch = STRETCHES.find((k) => zx * H3 * k * win.water <= high + 0.5) ?? 1;
    const panel = (ox, oy, sx, sy) => ({ ox, oy, sx, sy, x: (c, w) => ox + sx * (c + w / 2), y: (w) => oy - sy * w });
    const whole = panel(left, top + high, S, S * H3),
      zoom = panel(zoomLeft + left, zoomTop + top + high, zx, zx * H3 * stretch);
    let inputs = null,
      lines = null;
    if (ready) {
      inputs = this.inputs();
      if (this.make) {
        const key = [inputs.mass, inputs.logGas, inputs.teq, inputs.si, inputs.mg, inputs.age, win.water]
          .map((x) => Number(x).toPrecision(5))
          .join();
        if (key !== this.linesKey) {
          this.linesKey = key;
          this.lines = this.build(inputs, win);
        }
        lines = this.lines;
      }
    }
    const member = this.context().member,
      measured =
        member && member.radius_error > 0 && Number.isFinite(member.radius)
          ? [member.radius - member.radius_error, member.radius, member.radius + member.radius_error]
          : null,
      outer = inputs?.outer ?? 1,
      mask = pair.sel?.mask ?? null;
    this.panels = [];
    const draw = (P, name, clip, F, levels, waterTicks, coreTicks, dot) => {
      const path = (points, close = true) => {
        ctx.beginPath();
        points.forEach(([c, w], i) => ctx[i ? 'lineTo' : 'moveTo'](P.x(c, w), P.y(w)));
        if (close) ctx.closePath();
      };
      const segments = (flat) => {
        ctx.beginPath();
        for (let p = 0; p < flat.length; p += 4) {
          ctx.moveTo(P.x(flat[p], flat[p + 1]), P.y(flat[p + 1]));
          ctx.lineTo(P.x(flat[p + 2], flat[p + 3]), P.y(flat[p + 3]));
        }
      };
      const waterTop = Math.max(...clip.map((p) => p[1])),
        coreTop = Math.max(...clip.map((p) => p[0])),
        allowed = [[0, 0], [outer, 0], [outer * (1 - WATER_MOST), WATER_MOST], [0, WATER_MOST]],
        xs = clip.map(([c, w]) => P.x(c, w)),
        l = Math.min(...xs),
        r = Math.max(...xs);
      ctx.save();
      path(clip);
      ctx.clip();
      ctx.fillStyle = hatching(ctx, ui);
      ctx.fillRect(l - 2, P.y(waterTop) - 2, r - l + 4, P.oy - P.y(waterTop) + 4);
      path(allowed);
      ctx.fillStyle = ui.field;
      ctx.fill();
      ctx.strokeStyle = ui.grid;
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      for (const w of waterTicks)
        if (w > 0 && w < Math.min(waterTop, WATER_MOST)) {
          ctx.moveTo(P.x(0, w), P.y(w));
          ctx.lineTo(P.x(outer * (1 - w), w), P.y(w));
        }
      for (const c of coreTicks)
        if (c > 0 && c < outer) {
          const w = Math.min(WATER_MOST, 1 - c / outer);
          ctx.moveTo(P.x(c, 0), P.y(0));
          ctx.lineTo(P.x(c, w), P.y(w));
        }
      ctx.stroke();
      if (F && measured) {
        ctx.beginPath();
        for (const poly of between(F, measured[0], measured[2])) {
          for (let p = 0; p < poly.length; p += 2)
            ctx[p ? 'lineTo' : 'moveTo'](P.x(poly[p], poly[p + 1]), P.y(poly[p + 1]));
          ctx.closePath();
        }
        ctx.fillStyle = ui.likelihood;
        ctx.globalAlpha = 0.13;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      // The draws: small translucent squares, those outside the selection first and each water group over them, as
      // the panels of the joint plot lay them. They are drawn anew with every picture: a few thousand squares cost
      // less than a panel's memory of them.
      const count = [0, 0];
      if (s) {
        const half = dot / 2,
          { core, water } = s,
          groups = d.groups;
        for (let kind = 0; kind < 4; kind++) {
          ctx.fillStyle = kind ? ui.groups[kind - 1] : ui.unselected;
          ctx.globalAlpha = kind ? 0.48 : 0.36;
          for (const i of d.cloud) {
            if ((mask && !mask[i] ? 0 : 1 + groups[i]) !== kind) continue;
            const w = water[i],
              c = core[i];
            if (!(w <= waterTop && c <= coreTop)) continue;
            ctx.fillRect(P.x(c, w) - half, P.y(w) - half, dot, dot);
            count[kind ? 1 : 0]++;
          }
        }
        ctx.globalAlpha = 1;
      }
      const labels = [];
      if (F) {
        ctx.lineCap = 'round';
        ctx.strokeStyle = ui.muted;
        ctx.lineWidth = 1;
        for (const level of levels.values) {
          segments(levelLine(F, level));
          ctx.stroke();
          for (const end of lineEnds(F, level)) labels.push({ end, text: level.toFixed(levels.digits) });
        }
        if (measured) {
          ctx.strokeStyle = ui.likelihood;
          ctx.setLineDash([4, 3]);
          for (const edge of [measured[0], measured[2]]) {
            segments(levelLine(F, edge));
            ctx.stroke();
          }
          ctx.setLineDash([]);
          ctx.lineWidth = 1.8;
          segments(levelLine(F, measured[1]));
          ctx.stroke();
          for (const end of lineEnds(F, measured[1]))
            labels.unshift({ end, text: number(measured[1], 2) + ' measured', strong: true });
        }
        // The largest core of the median star: the lines end there.
        const k = this.lines.planet.maxCore;
        path([[k, 0], [k * (1 - WATER_MOST), WATER_MOST]], false);
        ctx.strokeStyle = ui.muted;
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      path(allowed);
      ctx.strokeStyle = ui.outline;
      ctx.lineWidth = 1;
      ctx.stroke();
      const seen = pair.inspectedValues;
      if (seen && s) {
        const sum = seen[0] + seen[1] + seen[2],
          c = seen[0] / sum,
          w = seen[2] / sum;
        if (w <= waterTop && c <= coreTop) {
          ctx.beginPath();
          ctx.arc(P.x(c, w), P.y(w), 4.5, 0, 2 * Math.PI);
          ctx.lineWidth = 2.2;
          ctx.fillStyle = ui['inspection-fill'];
          ctx.strokeStyle = ui.inspection;
          ctx.fill();
          ctx.stroke();
        }
      }
      ctx.restore();
      // The numbers of the lines, at their ends and over whatever is beside them; the measured radius first, and
      // none over another.
      ctx.textAlign = 'left';
      const taken = [];
      for (const { end, text, strong } of labels) {
        const y = P.y(end[1]);
        if (end[1] > waterTop || end[0] > coreTop || y < P.y(waterTop) + 7 || y > P.oy - 4) continue;
        if (taken.some((other) => Math.abs(other - y) < 12)) continue;
        taken.push(y);
        ctx.font = (strong ? '600 11' : '11') + FONT;
        const x = Math.min(P.x(end[0], end[1]) + 6, width - ctx.measureText(text).width - 2);
        ctx.lineWidth = 3.5;
        ctx.lineJoin = 'round';
        ctx.strokeStyle = ui.field;
        ctx.strokeText(text, x, y);
        ctx.fillStyle = strong ? ui.likelihood : ui.text;
        ctx.fillText(text, x, y);
      }
      // ``outside`` and ``inside``: the draws this panel shows, by the selection.
      this.panels.push({ P, name, waterTop, coreTop, l, r, t: P.y(waterTop), b: P.oy, outside: count[0], inside: count[1] });
      return { path };
    };
    const wholeClip = [[0, 0], [1, 0], [0, 1]],
      zoomClip = [[0, 0], [win.core, 0], [win.core, win.water], [0, win.water]],
      fifths = [0, 0.2, 0.4, 0.6, 0.8, 1],
      waterSteps = axisSteps(win.water),
      coreSteps = axisSteps(win.core);
    // The whole triangle, with the window of the enlarged plot.
    const a = draw(whole, 'whole', wholeClip, lines?.whole.F, lines?.whole.levels, fifths, fifths, 1.5);
    a.path(zoomClip);
    ctx.strokeStyle = ui.brush;
    ctx.lineWidth = 1.3;
    ctx.stroke();
    a.path(wholeClip);
    ctx.strokeStyle = ui.text;
    ctx.lineWidth = 1.2;
    ctx.lineJoin = 'round';
    ctx.stroke();
    // The enlarged plot: the two sides that are sides of the triangle are drawn as such, the cuts lightly.
    const b = draw(zoom, 'zoom', zoomClip, lines?.zoom.F, lines?.zoom.levels, waterSteps, coreSteps, 2.2);
    b.path(zoomClip);
    ctx.strokeStyle = ui.brush;
    ctx.lineWidth = 1.3;
    ctx.stroke();
    b.path([[0, win.water], [0, 0], [win.core, 0]], false);
    ctx.strokeStyle = ui.text;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    // Scales: water along the mantle–water side, core along the base.
    const scales = (P, waters, cores, step) => {
      ctx.font = '11' + FONT;
      ctx.strokeStyle = ui.text;
      ctx.lineWidth = 1;
      ctx.fillStyle = ui.muted;
      ctx.beginPath();
      ctx.textAlign = 'right';
      for (const w of waters) {
        const x = P.x(0, w),
          y = P.y(w);
        ctx.moveTo(x - 5, y);
        ctx.lineTo(x, y);
        ctx.fillText(percent(w, step[0]), x - 8, y);
      }
      ctx.textAlign = 'center';
      for (const c of cores) {
        const x = P.x(c, 0);
        ctx.moveTo(x, P.oy);
        ctx.lineTo(x, P.oy + 5);
        ctx.fillText(percent(c, step[1]), x, P.oy + 14);
      }
      ctx.stroke();
    };
    const stepOf = (steps) => (steps.length > 1 ? steps[1] - steps[0] : 0.1);
    scales(whole, fifths, fifths, [0.2, 0.2]);
    scales(zoom, waterSteps, coreSteps, [stepOf(waterSteps), stepOf(coreSteps)]);
    const along = (P, w, text) => {
      ctx.save();
      ctx.translate(P.x(0, w) - 52, P.y(w));
      ctx.rotate(-Math.atan2(P.sy, P.sx / 2));
      ctx.textAlign = 'center';
      ctx.fillText(text, 0, 0);
      ctx.restore();
    };
    ctx.fillStyle = ui.muted;
    ctx.font = '11' + FONT;
    // The whole triangle names its corners; the enlarged plot has none in sight and names its two scales.
    along(zoom, win.water / 2, 'water');
    ctx.textAlign = 'center';
    ctx.fillText('core', zoom.x(win.core / 2, 0), zoom.oy + 31);
    ctx.fillStyle = ui.text;
    ctx.font = '600 12' + FONT;
    ctx.fillText('Water', whole.x(0, 1), whole.y(1) - 11);
    ctx.fillText('Mantle', whole.x(0, 0), whole.oy + 31);
    ctx.fillText('Core', whole.x(1, 0), whole.oy + 31);
    ctx.textAlign = 'left';
    ctx.fillText('Whole triangle', 0, 9);
    ctx.fillText(
      'Enlarged' + (stretch > 1 ? ' · water axis stretched ' + stretch + '×' : ''),
      zoomLeft,
      zoomTop + 9,
    );
    // What the lines are for.
    const caption = !ready
      ? ''
      : lines
        ? 'Radius lines in R⊕ for the median planet of the ' +
          (mask ? 'selected draws' : 'draws') +
          ': ' +
          number(inputs.mass, 2) +
          ' M⊕, ' +
          gasText(10 ** inputs.logGas) +
          ' H/He, ' +
          number(inputs.teq, 0) +
          ' K.'
        : this.failed
          ? 'The radius lines could not be loaded.'
          : 'Loading the radius lines…';
    ctx.font = '12' + FONT;
    ctx.fillStyle = ui.muted;
    ctx.fillText(caption, 0, height - 10, width);
    const label =
      'Composition triangle of ' + (member?.name ?? 'the planet') + ', whole and enlarged. ' + caption;
    if (cv.getAttribute('aria-label') !== label) cv.setAttribute('aria-label', label);
  }
  // A click on a dot inspects its planet, as in the joint plot; a click elsewhere lets the inspected one go.
  click(e) {
    const d = this.pair.data;
    if (!d?.n || !this.pair.base) return;
    const r = this.canvas.getBoundingClientRect(),
      x = e.clientX - r.left,
      y = e.clientY - r.top,
      hit = this.panels.find((p) => x >= p.l - 4 && x <= p.r + 4 && y >= p.t - 4 && y <= p.b + 4);
    if (!hit) return;
    const s = shares(d),
      mask = this.pair.sel?.mask;
    let nearest = null,
      best = 13 ** 2;
    for (const i of d.cloud) {
      if (mask && !mask[i]) continue;
      if (s.water[i] > hit.waterTop || s.core[i] > hit.coreTop) continue;
      const dist = (hit.P.x(s.core[i], s.water[i]) - x) ** 2 + (hit.P.y(s.water[i]) - y) ** 2;
      if (dist < best) {
        best = dist;
        nearest = i;
      }
    }
    this.onInspect(nearest);
  }
}
