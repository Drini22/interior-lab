// The radius of one planet over the triangle of core, mantle and water, and its level lines.
//
// A posterior draw has its own star, mass, H/He and temperature, so a set of level lines belongs to one planet: the
// one at the medians of the draws shown. Its radius is asked of the networks the sampler asks, through the inputs
// the sampler builds (engine/src/physics.rs: ``orbit``, ``physical_draw`` and the features of ``sample_batch``).
// ``tools/check_triangle.mjs`` compares this file with the sampler's own draws.
//
// Core, mantle and water are shares of the planet without its H/He: the three sum to one.
export const IRON = 0.905; // the middle of the prior of the iron share of the core (0.81 to 1)
export const IRON_LEAST = 0.81;
export const WATER_MOST = 0.5; // the prior's largest water share
const LAST = 0.995; // the lattice stops just short of the largest core: there the mantle has no iron left

// The cooling of a planet with its star's age (Gyr): the constants of the engine's table, between its rows.
function cooling(table, age) {
  const a = Math.min(10, Math.max(0.1, age));
  let j = 0;
  while (j < table.length - 2 && a > table[j + 1][0]) j++;
  const t = (a - table[j][0]) / (table[j + 1][0] - table[j][0]);
  return [1, 2, 3, 4, 5].map((q) => table[j][q] + t * (table[j + 1][q] - table[j][q]));
}
// The largest share of the rock a core can have around a star with these Si/Fe and Mg/Fe: beyond it the mantle
// would hold less iron than none.
export function largestCore(si, mg, iron = IRON) {
  const mu = 32.065 + 23.78 * iron,
    bound = 1.001 / (60.0838 * si + 40.3044 * mg);
  return (bound * mu) / (bound * mu + iron);
}
/**
 * One planet: ``mass`` (Earth masses), ``gas`` (H/He share of the mass), ``teq`` (K), around a star of ``si`` (Si/Fe),
 * ``mg`` (Mg/Fe) and ``age`` (Gyr). ``radius(core, water)`` is its transit radius (Earth radii) for a core and a
 * water share of the rest; NaN where the sampler would draw no planet.
 */
export function referencePlanet(engine, condensation, k, { mass, gas, teq, si, mg, age, iron = IRON }) {
  const ratio = mg / si,
    mu = 32.065 + 23.78 * iron,
    dry = 1 - gas,
    solid = mass * dry,
    gasMass = mass * gas,
    [a0, b1, b2, c1, c2] = cooling(k.COOLING, age),
    luminosity = solid * (b2 * solid + b1) + a0 + gasMass * (c2 * gasMass + c1),
    scale = k.OUR_EARTH_RADIUS / k.R_EARTH,
    logGas = Math.log10(gas),
    a = condensation,
    f = new Float32Array(28);
  const usable = [mass, gas, teq, si, mg, age].every(Number.isFinite) && luminosity > 0 && teq > 0 && gas > 0;
  // Silica and magnesia of the mantle once the core has taken its iron.
  function mantle(core, water) {
    const loading = (core * iron) / ((1 - water - core) * mu),
      a1 = loading * (60.0838 - (1 + ratio) * 71.8444 + ratio * 40.3044) - (1 + ratio),
      silica = ((1 + loading * 71.8444) * si) / (1 - a1 * si);
    return [silica, ratio * silica];
  }
  function radius(core, water) {
    if (!usable) return NaN;
    const [silica, magnesia] = mantle(core, water),
      oxide = 1 - silica - magnesia;
    if (!(silica >= 0 && silica <= 1 && magnesia >= 0 && magnesia <= 1 && oxide >= 0 && oxide <= 1)) return NaN;
    const coreMass = core * dry,
      waterMass = water * dry,
      env = waterMass + gas,
      z = waterMass / env;
    if (!(z > 0)) return NaN;
    f[0] = Math.log(mass);
    f[1] = coreMass;
    f[2] = z;
    f[3] = Math.log10(env);
    f[4] = teq * 0.001;
    f[5] = Math.log10(luminosity) + 3.5250448;
    f[6] = 1 - iron;
    f[7] = silica;
    f[8] = magnesia;
    f[9] = logGas;
    f[12] = Math.log10(mass * (1 - env));
    f[13] = Math.log10(teq);
    f[14] = -Math.log10(z / 18.015 + (1 - z) / 2.23);
    f[15] = teq > 397 ? 1 : 0;
    f[16] = Math.min(1, Math.max(-1, (teq - 397) / 3));
    f[17] = mass;
    const lz = Math.max(-6, logGas - f[3]),
      tc =
        a[0] + a[1] * lz + a[2] * lz * lz + a[3] * lz * lz * lz + a[4] * f[5] + a[5] * f[0] + a[6] * logGas +
        a[7] * lz * f[5] + a[8] * lz * f[0] + a[9] * coreMass;
    f[20] = teq > tc ? 1 : 0;
    f[21] = Math.min(1, Math.max(-1, (teq - tc) / 20));
    return engine.forward(f) * scale;
  }
  return { mass, gas, teq, iron, luminosity, maxCore: largestCore(si, mg, iron), mantle, radius };
}

/**
 * The radius on a lattice of the part of the triangle this planet's star allows, up to ``waterTop``: ``columns``
 * steps from no core to the largest core, ``rows`` steps of water (closer together near none when ``bend`` > 1).
 */
export function field(planet, { waterTop = WATER_MOST, rows = 40, columns = 8, bend = 1 } = {}) {
  const least = Math.min(0.0005, waterTop / 200),
    wide = columns + 1,
    n = wide * (rows + 1),
    c = new Float32Array(n),
    w = new Float32Array(n),
    v = new Float32Array(n);
  let lo = Infinity,
    hi = -Infinity;
  for (let j = 0, p = 0; j <= rows; j++) {
    const water = least + (waterTop - least) * (j / rows) ** bend;
    for (let i = 0; i <= columns; i++, p++) {
      const core = ((LAST * i) / columns) * planet.maxCore * (1 - water),
        r = planet.radius(core, water);
      c[p] = core;
      w[p] = water;
      v[p] = r;
      if (r < lo) lo = r;
      if (r > hi) hi = r;
    }
  }
  return { rows, columns, c, w, v, lo, hi, waterTop };
}
// A lattice is walked as triangles, two to a cell; one without a radius at a corner is passed over. The walks below
// are written out for each use: they run at every picture of a knob that moves.
/** The line of one radius: segments [core, water, core, water] one after the other. */
export function levelLine(F, level) {
  const { c, w, v, rows, columns } = F,
    wide = columns + 1,
    out = [];
  const cut = (p, q) => {
    const t = (level - v[p]) / (v[q] - v[p]);
    out.push(c[p] + t * (c[q] - c[p]), w[p] + t * (w[q] - w[p]));
  };
  const triangle = (p, q, r) => {
    const sum = v[p] + v[q] + v[r];
    if (sum !== sum) return;
    const P = v[p] >= level,
      Q = v[q] >= level,
      R = v[r] >= level;
    if (P === Q && Q === R) return;
    // Two of the three sides are crossed.
    if (P !== Q) cut(p, q);
    if (Q !== R) cut(q, r);
    if (R !== P) cut(r, p);
  };
  for (let j = 0; j < rows; j++)
    for (let i = 0, a = j * wide; i < columns; i++, a++) {
      triangle(a, a + 1, a + wide + 1);
      triangle(a, a + wide + 1, a + wide);
    }
  return out;
}
/** The part of the lattice between two radii: polygons of [core, water, core, water, …]. */
export function between(F, lo, hi) {
  const { c, w, v, rows, columns } = F,
    wide = columns + 1,
    polygons = [];
  // What is left of a polygon of [core, water, radius] points on one side of a radius.
  const clip = (poly, level, above) => {
    const out = [];
    for (let k = 0; k < poly.length; k += 3) {
      const n = (k + 3) % poly.length,
        pin = above ? poly[k + 2] >= level : poly[k + 2] <= level,
        qin = above ? poly[n + 2] >= level : poly[n + 2] <= level;
      if (pin) out.push(poly[k], poly[k + 1], poly[k + 2]);
      if (pin !== qin) {
        const t = (level - poly[k + 2]) / (poly[n + 2] - poly[k + 2]);
        out.push(poly[k] + t * (poly[n] - poly[k]), poly[k + 1] + t * (poly[n + 1] - poly[k + 1]), level);
      }
    }
    return out;
  };
  const triangle = (p, q, r) => {
    const sum = v[p] + v[q] + v[r];
    if (sum !== sum) return;
    if ((v[p] < lo && v[q] < lo && v[r] < lo) || (v[p] > hi && v[q] > hi && v[r] > hi)) return;
    const poly = clip(clip([c[p], w[p], v[p], c[q], w[q], v[q], c[r], w[r], v[r]], lo, true), hi, false);
    if (poly.length < 9) return;
    const flat = [];
    for (let k = 0; k < poly.length; k += 3) flat.push(poly[k], poly[k + 1]);
    polygons.push(flat);
  };
  for (let j = 0; j < rows; j++)
    for (let i = 0, a = j * wide; i < columns; i++, a++) {
      triangle(a, a + 1, a + wide + 1);
      triangle(a, a + wide + 1, a + wide);
    }
  return polygons;
}
/** Where the line of one radius meets the largest core: [core, water] of each meeting, from little water up. */
export function lineEnds(F, level) {
  const wide = F.columns + 1,
    { c, w, v } = F,
    out = [];
  for (let j = 0; j < F.rows; j++) {
    const p = j * wide + F.columns,
      q = p + wide;
    if (!(v[p] === v[p] && v[q] === v[q]) || v[p] >= level === v[q] >= level) continue;
    const t = (level - v[p]) / (v[q] - v[p]);
    out.push([c[p] + t * (c[q] - c[p]), w[p] + t * (w[q] - w[p])]);
  }
  return out;
}
/** Round radii between ``lo`` and ``hi``, at most ``most`` of them: { step, digits, values }. */
export function roundLevels(lo, hi, most = 7) {
  if (!(hi > lo)) return { step: 0, digits: 2, values: [] };
  for (const [step, digits] of [[0.01, 2], [0.02, 2], [0.05, 2], [0.1, 1], [0.2, 1], [0.5, 1], [1, 0], [2, 0], [5, 0]]) {
    const first = Math.ceil(lo / step - 1e-9),
      last = Math.floor(hi / step + 1e-9);
    if (last - first + 1 > most) continue;
    const values = [];
    for (let q = first; q <= last; q++) values.push(Number((q * step).toFixed(digits)));
    return { step, digits, values };
  }
  return { step: 0, digits: 0, values: [] };
}

// The window of the enlarged plot: a round one that holds the draws. It grows as soon as the draws need it and
// shrinks, by one step less than it could, only once they would fit a window two steps smaller: a knob that moves
// does not make it breathe, and a window that has just shrunk does not grow back at the next picture.
const WATER_STEPS = [0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5],
  CORE_STEPS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1];
function settle(steps, wanted, held) {
  let at = steps.findIndex((s) => s >= wanted);
  if (at < 0) at = steps.length - 1;
  const now = steps.indexOf(held);
  return now < 0 || at > now ? steps[at] : at < now - 1 ? steps[at + 1] : held;
}
/** ``water`` and ``core``: what nearly all the draws stay below. ``held``: the window so far, or null. */
export function zoomWindow(water, core, held = null) {
  return {
    water: settle(WATER_STEPS, 1.12 * water, held?.water),
    core: settle(CORE_STEPS, 1.06 * core, held?.core),
  };
}
/** The steps of an axis that goes to ``top``: about ``about`` round ones. */
export function axisSteps(top, about = 5) {
  for (const step of [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]) {
    if (top / step > about + 1.5) continue;
    const out = [];
    for (let q = 0; q * step <= top + 1e-9; q++) out.push(Number((q * step).toFixed(3)));
    return out;
  }
  return [0, top];
}
