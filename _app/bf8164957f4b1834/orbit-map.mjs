import { semimajorAxis, temperature } from './measurements.mjs';
import { number } from './posterior.mjs';
import { OrbitSurfaces, stellarRGB } from './orbit-surfaces.mjs';

const AU = 149_597_870_700;
const HOST = '@host';
// Volumetric mean radii in metres, JPL Solar System Dynamics:
// https://ssd.jpl.nasa.gov/planets/phys_par.html
const referenceRadii = { Earth: 6_371_008.4, Neptune: 24_622_000, Jupiter: 69_911_000 };
const $ = (id) => document.getElementById(id);
const positive = (v) => Number.isFinite(v) && v > 0;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function canvasContext(canvas, width, height) {
  const dpr = Math.min(devicePixelRatio || 1, 3);
  const w = Math.max(1, Math.round(width * dpr)),
    h = Math.max(1, Math.round(height * dpr));
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return ctx;
}

// The zero-preserving logarithm keeps the star on the ruler. Half the innermost
// orbit sets the transition from locally linear to logarithmic spacing.
export function orbitAxis(origin, pixelsPerAU, innerAU, outerAU, schematicSpan) {
  if (schematicSpan == null)
    return {
      origin,
      pixelsPerAU,
      at: (au) => origin + au * pixelsPerAU,
      au: (x) => (x - origin) / pixelsPerAU,
    };
  const pivot = innerAU / 2;
  const stretch = schematicSpan / Math.log1p(outerAU / pivot);
  return {
    origin,
    pivot,
    at: (au) => origin + stretch * Math.log1p(au / pivot),
    au: (x) => pivot * Math.expm1((x - origin) / stretch),
  };
}

function rulerTicks(axis, width) {
  const spacing = width < 520 ? 46 : 71;
  const ticks = [];
  if (axis.pixelsPerAU) {
    const minimum = spacing / axis.pixelsPerAU;
    const unit = 10 ** Math.floor(Math.log10(minimum));
    const step = [1, 2, 5, 10].find((n) => n * unit >= minimum) * unit;
    if (!positive(step)) return ticks;
    for (let i = 0; axis.at((i * step) / 5) <= width + 0.01; i++)
      ticks.push({ value: (i * step) / 5, x: axis.at((i * step) / 5), major: i % 5 === 0 });
    return ticks;
  }
  const first = Math.floor(Math.log10(axis.au(axis.origin + 5)));
  const last = Math.ceil(Math.log10(axis.au(width)));
  ticks.push({ value: 0, x: axis.origin, major: true });
  if (!Number.isFinite(first) || !Number.isFinite(last)) return ticks;
  let previous = 0;
  decades: for (let power = first; power <= last; power++)
    for (let digit = 1; digit <= 9; digit++) {
      const value = digit * 10 ** power,
        x = axis.at(value);
      const gap = x - axis.at(previous);
      const divisions = gap > 140 ? 10 : gap > 32 ? 5 : 1;
      for (let i = 1; i < divisions; i++) {
        const intermediate = previous + ((value - previous) * i) / divisions;
        const at = axis.at(intermediate);
        if (at > width) break decades;
        if (at - ticks.at(-1).x >= 4 && x - at >= 4)
          ticks.push({
            value: intermediate,
            x: at,
            digit: i * 2 === divisions ? 0 : null,
            major: false,
          });
      }
      if (x > width) break decades;
      if (x - ticks.at(-1).x >= 4) ticks.push({ value, x, digit, major: false });
      previous = value;
    }
  const labels = [axis.origin];
  for (const digits of [[1], [2, 5], [3, 4, 6, 7, 8, 9], [0]]) {
    for (const tick of ticks) {
      if (!digits.includes(tick.digit) || labels.some((x) => Math.abs(tick.x - x) < spacing)) continue;
      tick.major = true;
      labels.push(tick.x);
    }
  }
  return ticks;
}

// Prefer the side with the shortest leader. Candidate edges are the anchor and
// the two sides of each occupied label or control on that row.
function placeLabel(anchor, width, height, right, above, below, preferAbove, occupied, bodies, middle) {
  const maxLeft = Math.max(2, right - width - 2);
  const ideal = clamp(anchor - width / 2, 2, maxLeft);
  const sides = preferAbove ? [above, below] : [below, above];
  let best = null,
    lowestCost = Infinity;
  for (const [rank, top] of sides.entries()) {
    if (top == null || top < 4) continue;
    const neighbors = occupied.filter((r) => top < r.bottom + 4 && top + height + 4 > r.top);
    const candidates = [ideal, ...neighbors.flatMap((r) => [r.left - width - 5, r.right + 5])];
    for (const left of candidates) {
      const cost = Math.abs(left - ideal) + rank * 16;
      if (cost >= lowestCost || left < 2 || left > maxLeft) continue;
      if (neighbors.some((r) => left < r.right + 4 && left + width + 4 > r.left)) continue;
      if (
        bodies.some(
          (b) =>
            Math.hypot(clamp(b.x, left, left + width) - b.x, clamp(middle, top, top + height) - middle) <
            b.r + 2,
        )
      )
        continue;
      lowestCost = cost;
      best = { left, top, above: top === above };
    }
  }
  if (best) return best;
  // Dense narrow screens can stack the remaining labels in the scrolling map.
  let top = below;
  for (const r of occupied
    .filter((r) => ideal < r.right + 4 && ideal + width + 4 > r.left)
    .sort((a, b) => a.top - b.top))
    if (top + height + 4 > r.top && top < r.bottom + 4) top = r.bottom + 4;
  return { left: ideal, top, above: false };
}

function drawRuler(canvas, axis) {
  const width = canvas.clientWidth,
    height = canvas.clientHeight;
  if (!width || !height) return;
  const ctx = canvasContext(canvas, width, height);
  if (!axis || width <= axis.origin) return;
  ctx.lineWidth = 0.8;
  ctx.strokeStyle = '#6b8288';
  ctx.beginPath();
  ctx.moveTo(axis.origin, 4);
  ctx.lineTo(width, 4);
  ctx.stroke();
  ctx.font = '12px system-ui';
  ctx.fillStyle = '#b8c6cb';
  ctx.textAlign = 'center';
  const unitX = width - 9;
  const lastLabelEdge = unitX - ctx.measureText('AU').width - 6;
  for (const { value, x, major } of rulerTicks(axis, width)) {
    ctx.beginPath();
    ctx.moveTo(x, 4);
    ctx.lineTo(x, major ? 10 : 7);
    ctx.stroke();
    if (major) {
      const label = String(Number(value.toPrecision(4)));
      if (x + Math.min(56, ctx.measureText(label).width) / 2 <= lastLabelEdge)
        ctx.fillText(label, x, 24, 56);
    }
  }
  ctx.textAlign = 'right';
  ctx.fillText('AU', unitX, 24);
}

// Fit a readable comparison Jupiter with a single, labelled radius multiplier.
function enlargedPlanetFactor(jupiterRadius, targetRadius) {
  const limit = targetRadius / jupiterRadius;
  const decade = 10 ** Math.floor(Math.log10(limit));
  const step = [8, 5, 4, 3, 2.5, 2, 1.5, 1.25, 1].find((n) => n * decade <= limit) ?? 1;
  return Math.max(1.25, step * decade);
}

// Jupiter stays centred on the right edge. Each smaller disc sits just below
// the preceding label, at its midpoint, with room for both labels and discs.
function layoutReferences(rail, scale, factor, reservedFactor, small) {
  const rowHeight = (meters) => Math.max(small ? 26 : 33, 2 * meters * scale * reservedFactor + 6);
  const jupiterSlot = rowHeight(referenceRadii.Jupiter) / 2;
  rail.style.setProperty(
    '--reference-offset',
    rowHeight(referenceRadii.Earth) + rowHeight(referenceRadii.Neptune) + 'px',
  );
  let inset = 0,
    y = jupiterSlot,
    labelHalf = 0,
    width = 0,
    height = 0;
  for (const item of Array.from(rail.children).reverse()) {
    const label = item.querySelector('span');
    const meters = referenceRadii[item.dataset.reference];
    const radius = meters * scale * factor;
    const halfHeight = Math.max(label.offsetHeight / 2, meters * scale * reservedFactor);
    if (labelHalf) y += labelHalf + 3 + halfHeight;
    item.style.setProperty('--reference-radius', radius + 'px');
    item.style.setProperty('--reference-inset', inset + 'px');
    item.style.setProperty('--reference-y', y + 'px');
    width = Math.max(width, inset + radius + 8 + label.offsetWidth);
    height = Math.max(height, y + halfHeight);
    inset += radius + 8 + label.offsetWidth / 2;
    labelHalf = label.offsetHeight / 2;
  }
  rail.style.width = Math.ceil(width + 1) + 'px';
  rail.style.height = Math.ceil(height + 1) + 'px';
}

export class OrbitMap {
  constructor(selectPlanet, editHost) {
    this.selectPlanet = selectPlanet;
    this.editHost = editHost;
    this.map = $('orbit-map');
    this.scene = this.map.closest('.system-visual');
    this.viewport = this.map.parentElement;
    this.desktop = matchMedia('(min-width: 721px)');
    this.trueScale = $('orbit-true-scale');
    this.trueScale.addEventListener('change', () => this.schedule());
    this.art = $('orbit-art');
    this.surfaces = new OrbitSurfaces($('orbit-surfaces'));
    this.buttons = new Map();
    this.hover = this.keyboard = null;
    this.resize = new ResizeObserver(() => this.schedule());
    this.resize.observe(this.map);
    this.resize.observe(this.scene);
    const nearby = (e) => {
      const box = this.art.getBoundingClientRect(),
        x = e.clientX - box.left,
        y = e.clientY - box.top;
      let closest = null,
        best = Infinity;
      for (const b of this.positions || []) {
        const dist = Math.hypot(x - b.x, y - this.middle);
        if (dist <= Math.max(22, b.r) && dist < best) {
          closest = b.key;
          best = dist;
        }
      }
      return closest;
    };
    this.art.onpointermove = (e) => {
      if (e.pointerType !== 'touch') this.preview(nearby(e));
    };
    this.art.onpointerleave = () => this.preview(null);
    this.art.onclick = (e) => {
      const key = nearby(e);
      if (key !== null) {
        this.buttons.get(key)?.focus({ preventScroll: true });
        this.activate(key);
      }
    };
  }
  activate(key) {
    if (key === HOST) this.editHost();
    else this.selectPlanet(key);
  }
  preview(key) {
    if (this.hover === key) return;
    this.hover = key;
    this.art.style.cursor = key === null ? '' : 'pointer';
    this.paintGuides();
  }
  makeButton(key) {
    const button = document.createElement('button');
    button.className = 'orbit-label';
    button.type = 'button';
    button.dataset.body = key;
    const name = document.createElement('strong'),
      facts = document.createElement('small');
    facts.append(document.createElement('span'), document.createElement('span'));
    if (key === HOST) facts.append(document.createElement('span'));
    button.append(name, facts);
    button.onclick = () => this.activate(key);
    button.onpointerenter = (e) => {
      if (e.pointerType !== 'touch') this.preview(key);
    };
    button.onpointerleave = () => this.preview(null);
    button.onfocus = () => {
      this.hover = null;
      this.keyboard = key;
      this.paintGuides();
    };
    button.onblur = () => {
      this.keyboard = null;
      this.paintGuides();
    };
    return button;
  }
  update({ id, name, hostName = name, host, planets, active }, constants) {
    if (id !== this.id) {
      this.hover = this.keyboard = null;
      this.art.style.cursor = '';
      this.viewport.scrollTop = 0;
    }
    this.id = id;
    this.active = active;
    this.planetBodies = planets
      .map((p) => {
        const measurement = { ...host, ...p };
        return {
          key: p.key,
          name: p.name,
          observationOnly: p.observationOnly,
          label: p.name.startsWith(name + ' ')
            ? p.name.slice(name.length + 1)
            : p.name === name
              ? 'Planet'
              : p.name,
          radius: p.radius * constants.R_EARTH,
          earthRadii: p.radius,
          distance: positive(p.period) ? semimajorAxis(measurement, constants) : NaN,
          period: p.period,
          temperature: positive(p.period) ? temperature(measurement, constants) : NaN,
        };
      })
      .sort((a, b) => a.distance - b.distance);
    const star = {
      key: HOST,
      name: hostName,
      label: hostName,
      distance: 0,
      radius: host.star_radius * constants.R_SUN,
    };
    this.bodies = [star, ...this.planetBodies];
    this.valid =
      positive(star.radius) &&
      this.planetBodies.length > 0 &&
      this.planetBodies.every((b) => positive(b.radius) && positive(b.distance));
    this.rgb = stellarRGB(positive(host.teff) ? host.teff : 5772);
    const keys = new Set(this.bodies.map((b) => b.key));
    for (const [key, button] of this.buttons)
      if (!keys.has(key)) {
        button.remove();
        this.buttons.delete(key);
      }
    if (!keys.has(this.hover)) this.hover = null;
    if (!keys.has(this.keyboard)) this.keyboard = null;
    const targets = $('orbit-targets');
    this.bodies.forEach((b, i) => {
      let button = this.buttons.get(b.key);
      if (!button) {
        button = this.makeButton(b.key);
        this.buttons.set(b.key, button);
      }
      if (targets.children[i] !== button) targets.insertBefore(button, targets.children[i] || null);
      button.firstElementChild.textContent = b.label;
      const [one, two, three] = button.lastElementChild.children;
      let description;
      if (b.key === HOST) {
        one.textContent = number(host.teff, 0) + ' K';
        one.title = 'Stellar effective temperature';
        two.textContent = number(host.star_mass, 2) + ' M☉';
        two.title = 'Stellar mass';
        three.textContent = number(host.age, 2) + ' Gyr';
        three.title = 'Stellar age';
        button.setAttribute('aria-haspopup', 'dialog');
        description =
          'Edit host star measurements for ' +
          hostName +
          ' · ' +
          number(host.star_radius, 3) +
          ' R☉ · ' +
          one.textContent +
          ' · mass ' +
          number(host.star_mass, 3) +
          ' M☉ · age ' +
          three.textContent;
      } else {
        one.textContent = positive(b.period) ? number(b.period, b.period < 2 ? 4 : 2) + ' d' : '—';
        two.textContent = positive(b.temperature) ? number(b.temperature, 0) + ' K' : '—';
        one.title = 'Orbital period';
        two.title = 'Equilibrium temperature';
        button.setAttribute('aria-pressed', String(b.key === active));
        button.setAttribute(
          'aria-controls',
          b.observationOnly ? 'solar-dialog' : 'posterior-heading radius-figure',
        );
        if (b.observationOnly) button.setAttribute('aria-haspopup', 'dialog');
        else button.removeAttribute('aria-haspopup');
        description =
          (b.observationOnly ? 'View observing details for ' : 'Explore ') +
          b.name +
          ' · orbital period ' +
          one.textContent +
          ' · equilibrium temperature ' +
          two.textContent +
          ' · ' +
          number(b.distance / AU, 4) +
          ' AU · ' +
          number(b.earthRadii, 2) +
          ' R⊕';
      }
      button.title = description;
      button.setAttribute('aria-label', description);
    });
    targets.hidden = $('orbit-references').hidden = $('orbit-glint').hidden = !this.valid;
    this.trueScale.disabled = !this.valid;
    $('orbit-message').hidden = this.valid;
    if (!this.valid)
      $('orbit-message').textContent =
        'Enter positive stellar and planet measurements to draw the system.';
    this.map.setAttribute('aria-label', name + ' · star and planets in orbital order');
    this.schedule();
  }
  schedule() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.draw();
    });
  }
  draw() {
    const width = this.scene.clientWidth;
    if (!width || !this.bodies) return;
    if (!this.valid) {
      this.positions = [];
      this.art.width = 0;
      this.surfaces.hide();
      $('orbit-factor').textContent = '';
      this.axis = null;
      drawRuler($('orbit-ruler'), null);
      this.scene.style.setProperty('--halo', '0px');
      this.map.style.height = '145px';
      return;
    }
    const small = width < 520;
    const origin = small ? 39 : 78,
      cy = small ? 92 : 124;
    const refText = small ? 66 : 89;
    const outerButton = this.buttons.get(this.planetBodies.at(-1).key);
    const clearance = Math.max(small ? 10 : 19, outerButton.offsetWidth / 2 + 4);
    const outer = Math.max(...this.planetBodies.map((p) => p.distance + p.radius));
    // Solve once for a common metres-to-pixels scale. The far-right half of
    // Jupiter is clipped, so only its radius takes up horizontal space.
    const scale = (width - origin - refText - clearance) / (outer + referenceRadii.Jupiter);
    if (!positive(scale)) return;
    const trueJupiter = referenceRadii.Jupiter * scale;
    const enlarged = enlargedPlanetFactor(trueJupiter, small ? 26 : 40);
    const factor = this.trueScale.checked ? 1 : enlarged;
    const referenceEdge = trueJupiter * factor;
    const outerPlanet = this.planetBodies.at(-1);
    // The last planet's label and the size references occupy different rows.
    // They share their right-hand clearance in the schematic layout.
    const schematicSpan = this.trueScale.checked
      ? null
      : Math.max(
          1,
          width -
            origin -
            refText -
            Math.max(clearance, referenceEdge) -
            outerPlanet.radius * scale * factor,
        );
    this.axis = orbitAxis(
      origin,
      scale * AU,
      this.planetBodies[0].distance / AU,
      outerPlanet.distance / AU,
      schematicSpan,
    );
    const end = this.trueScale.checked
      ? origin + outer * scale
      : this.axis.at(outerPlanet.distance / AU) + outerPlanet.radius * scale * factor;
    const note = this.trueScale.checked ? '' : 'Log orbits · Planet sizes ×' + factor;
    if ($('orbit-factor').textContent !== note) $('orbit-factor').textContent = note;
    this.scale = scale;
    this.orbitEnd = end;
    this.middle = cy;
    const rail = $('orbit-references');
    layoutReferences(rail, scale, factor, this.desktop.matches ? enlarged : factor, small);
    const widestReference = Math.max(
      ...Array.from(rail.querySelectorAll('[data-reference] span'), (label) => label.offsetWidth),
    );
    const labelRight = width - referenceEdge - 8 - widestReference - 4;
    const positions = this.bodies.map((b) => ({
      ...b,
      x: this.axis.at(b.distance / AU),
      r: b.radius * scale * (b.key === HOST ? 1 : factor),
      button: this.buttons.get(b.key),
    }));
    const originRect = this.map.getBoundingClientRect();
    const obstacles = [
      this.trueScale.closest('.orbit-mode'),
      ...rail.querySelectorAll('[data-reference] > *'),
    ];
    const placed = Array.from(obstacles, (item) => {
      const r = item.getBoundingClientRect();
      return {
        left: r.left - originRect.left,
        right: r.right - originRect.left,
        top: r.top - originRect.top,
        bottom: r.bottom - originRect.top,
      };
    });
    for (const [i, b] of positions.entries()) {
      const w = b.button.offsetWidth,
        h = b.button.offsetHeight;
      const hostAtLimb = b.key === HOST && b.r > (small ? 40 : 60);
      const gap = hostAtLimb ? Math.min(50, b.r * 0.55) : Math.max(12, b.r + 4);
      const below = cy + gap;
      const anchor = hostAtLimb
        ? Math.min(
            origin + Math.sqrt(Math.max(0, b.r ** 2 - gap ** 2)) + 6 + w / 2,
            origin + (end - origin) * 0.46,
          )
        : b.x;
      const {
        left,
        top: y,
        above,
      } = placeLabel(
        anchor,
        w,
        h,
        labelRight,
        b.key === HOST ? null : cy - gap - h,
        below,
        i % 2 === 1,
        placed,
        positions,
        cy,
      );
      b.labelX = left + w / 2;
      b.labelY = y;
      b.leaderY = above ? y + h - 2 : y + 2;
      b.labelLeft = left;
      placed.push({ left, right: left + w, top: y, bottom: y + h });
    }
    for (const b of positions) {
      b.button.style.left = b.labelLeft + 'px';
      b.button.style.top = b.labelY + 'px';
    }
    const height = Math.ceil(
      Math.max(
        small ? 180 : 206,
        this.desktop.matches ? 0 : rail.offsetTop + rail.scrollHeight + 8,
        ...placed.map((p) => p.bottom + 8),
        Math.min(small ? 160 : 225, cy + positions[0].r + 8),
      ),
    );
    this.map.style.height = height + 'px';
    this.positions = positions;
    const marked = positions.find((p) => p.key === this.active);
    if (marked) {
      const r = Math.max(8, marked.r + 4),
        glint = $('orbit-glint');
      Object.assign(glint.style, {
        left: marked.x - r + 'px',
        top: cy - r + 'px',
        width: 2 * r + 'px',
        height: 2 * r + 'px',
      });
    }
    this.scene.style.setProperty('--halo', Math.min(width * 1.2, positions[0].r * 1.8) + 'px');
    this.scene.style.setProperty('--star-x', origin + 'px');
    this.scene.style.setProperty('--star-y', cy + 'px');
    this.scene.style.setProperty('--star-rgb', this.rgb.join(','));
    this.surfaces.layout(positions, cy, this.rgb, Math.min(devicePixelRatio || 1, 3));
    const ruler = $('orbit-ruler');
    ruler.setAttribute(
      'aria-label',
      (this.trueScale.checked ? 'Linear' : 'Logarithmic') +
        ' orbital distance in astronomical units, measured from the centre of the host star',
    );
    drawRuler(ruler, this.axis);
    this.paintGuides();
  }
  paintGuides() {
    if (!this.positions?.length || !this.valid) return;
    const width = this.map.clientWidth,
      height = this.map.clientHeight;
    if (!width || !height) return;
    const ctx = canvasContext(this.art, width, height),
      cy = this.middle;
    const star = this.positions[0];
    for (let i = 1; i <= 64; i++) {
      const x = ((i * 0.618034 + Math.sin(i * 7) * 0.11 + 1) % 1) * width;
      const y = ((i * 0.414214 + Math.sin(i * 13) * 0.17 + 1) % 1) * height;
      if (this.positions.some((b) => Math.hypot(x - b.x, y - cy) < b.r + 2)) continue;
      ctx.fillStyle = i % 4 ? '#c6d4e12d' : '#dfebfa55';
      ctx.fillRect(x, y, i % 4 ? 0.75 : 1, i % 4 ? 0.75 : 1);
    }
    ctx.lineWidth = 0.75;
    ctx.strokeStyle = '#71869544';
    ctx.beginPath();
    ctx.moveTo(Math.min(star.x + star.r, this.orbitEnd), cy);
    ctx.lineTo(this.orbitEnd, cy);
    ctx.stroke();
    if (star.r < 2) {
      ctx.strokeStyle = '#d2c4a3';
      ctx.beginPath();
      ctx.moveTo(star.x - 5, cy);
      ctx.lineTo(star.x - 2, cy);
      ctx.moveTo(star.x + 2, cy);
      ctx.lineTo(star.x + 5, cy);
      ctx.moveTo(star.x, cy - 5);
      ctx.lineTo(star.x, cy - 2);
      ctx.moveTo(star.x, cy + 2);
      ctx.lineTo(star.x, cy + 5);
      ctx.stroke();
    }
    for (const b of this.positions) {
      const hot = b.key === (this.hover ?? this.keyboard),
        selected = b.key === this.active;
      const ring = Math.max(8, b.r + 4);
      const dx = b.labelX - b.x,
        dy = b.leaderY - cy,
        length = Math.hypot(dx, dy);
      const start = (selected || hot ? ring : b.r) + 2;
      if (start < length) {
        ctx.strokeStyle = selected || hot ? '#8bb4ae' : '#70858c78';
        ctx.beginPath();
        ctx.moveTo(b.x + (dx * start) / length, cy + (dy * start) / length);
        ctx.lineTo(b.labelX, b.leaderY);
        ctx.stroke();
      }
      if (selected || hot) {
        ctx.strokeStyle = hot ? '#effaf7' : '#a1d8c7';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(b.x, cy, ring, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.lineWidth = 0.75;
      } else if (b.key !== HOST) {
        const guide = Math.max(4.5, b.r + 3);
        ctx.strokeStyle = '#9aaeb4';
        for (const angle of [0, Math.PI]) {
          ctx.beginPath();
          ctx.arc(b.x, cy, guide, angle - 0.56, angle + 0.56);
          ctx.stroke();
        }
      }
    }
  }
}
