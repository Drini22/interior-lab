// The corrections of the profile model on the graphics card (WebGPU), for ordinary and cold planets.
//
// profiles/src/solve.rs `recycle` corrects the networks' first guess by sweeps of the structure (kernel.rs `sweep`)
// with Anderson mixing, the transit level carried from step to step. The shader below is that loop for many planets
// at once, one thread a planet, in single precision as the research model itself runs. The engine keeps what needs
// double precision or is cheap: it prepares each planet (`p18_prepare`: its scalars, what its grids are mixed from,
// the networks' first guess and the constants of the analytical atmosphere tabulated around the first transit
// radius) and finishes it (`p18_finish`: hydrostatic and optical-depth readout, shell ordering, the record). Thin
// envelopes, massive cores and any planet the card gives up or does not settle stay with `p18_profile`.
//
// A planet's grids (mantle minerals for its composition, mantle liquids, core liquids) are 41,538 numbers; the engine
// mixes them once per planet. The card reads the unmixed tables and mixes the four nodes it needs at each lookup.
const f = Math.fround;

// The order of `p18_constants` of the engine.
const NAMES = [
  'NP', 'NT', 'P0', 'T0', 'STEP', 'NL', 'GRID_P0', 'GRID_T0', 'GRID_NP', 'GRID_NT', 'SQUEEZE_SCALE', 'SQUEEZE_POINTS',
  'SQUEEZE_LOW', 'SQUEEZE_HIGH', 'P_UNIT', 'G_UNIT', 'RHO_UNIT', 'T4_UNIT', 'EARTH_RADIUS', 'P_FLOOR', 'OPACITY_PRESSURE',
  'OPACITY_TEMPERATURE', 'VISIBLE_TEMPERATURE', 'MELT_WIDTH', 'T_COLD', 'FC0', 'FC1', 'FC2', 'FC3', 'FC4', 'FH0', 'FH1',
  'FH2', 'FH3', 'FH4', 'IRON_RHO0', 'TROILITE_RHO0', 'CORE_GAMMA', 'CORE_CAPACITY', 'MANTLE_CELLS', 'LEVEL_NODES',
  'LEVEL_VALUES', 'LEVEL_STEP', 'PREPARED', 'SOLVED', 'ORD_STEPS', 'ORD_SOLID', 'ORD_ENVELOPE', 'ORD_MARCH',
  'ORD_LAST_SOLID', 'ORD_LAST_ENVELOPE', 'ORD_REPEAT', 'ORD_TOLERANCE', 'COLD_STEPS', 'COLD_SOLID', 'COLD_ENVELOPE',
  'COLD_MARCH', 'COLD_LAST_SOLID', 'COLD_LAST_ENVELOPE', 'COLD_REPEAT', 'COLD_TOLERANCE',
];
const lit = (x) => {
  const v = f(x);
  return (Number.isInteger(v) && Math.abs(v) < 1e15 ? v.toFixed(1) : v.toPrecision(9)) + 'f';
};

// The tables of the container written by tools/export_profiles.py ("P18D": name, kind, count, offset).
function readContainer(data) {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength),
    count = view.getUint32(4, true),
    tables = {};
  if (String.fromCharCode(...data.subarray(0, 4)) !== 'P18D') throw Error('Unexpected profile tables.');
  for (let k = 0; k < count; k++) {
    const at = 8 + 36 * k;
    let name = '';
    for (let j = 0; j < 24 && data[at + j]; j++) name += String.fromCharCode(data[at + j]);
    const kind = view.getUint32(at + 24, true),
      n = view.getUint32(at + 28, true),
      offset = view.getUint32(at + 32, true),
      bytes = data.buffer.slice(data.byteOffset + offset, data.byteOffset + offset + n * (kind === 1 ? 8 : 4));
    tables[name] = kind === 1 ? new Float64Array(bytes) : kind === 0 ? new Float32Array(bytes) : new Int32Array(bytes);
  }
  return tables;
}

// A planet's numbers in the card's memory, each array at its place. Sizes in single-precision numbers.
function layout() {
  const places = {};
  let at = 0;
  const put = (name, size) => {
    places[name] = at;
    at += size;
  };
  // the iterate, what a sweep gives, the history of the mixing (four slots: three kept and the one being written)
  for (const name of ['R', 'D', 'T', 'SI', 'SP', 'ST', 'SD']) put(name, 1000);
  put('STAU', 500);
  put('HA', 4 * 999);
  put('HB', 4 * 999);
  put('TX', 97);
  // the envelope levels of a sweep, the extended solid nodes of a sweep, the levels of the reference atmosphere
  for (const name of ['MA', 'GP', 'GG', 'GT', 'GTAU', 'GW', 'GGR', 'GLP']) put(name, 500);
  for (const name of ['PE', 'TE', 'DE', 'EX', 'INV', 'UP', 'GR', 'MO', 'LP', 'CU']) put(name, 502);
  for (const name of ['CTAU', 'CW', 'CHEIGHT', 'CQ', 'CSCALE', 'CH', 'CPATH']) put(name, 97);
  put('SC', 16); // step, last change, the two densities at the core-mantle boundary, bracket, finished, head of the history
  places.STRIDE = 16 * Math.ceil(at / 16);
  return places;
}

function shader(K, T, L) {
  const c = Object.fromEntries(Object.entries(K).map(([name, value]) => [name, lit(value)]));
  const u = (x) => Math.round(x) + 'u';
  const GRID = K.GRID_NP * K.GRID_NT;
  return /* wgsl */ `
struct Params { count: u32, reset: u32, a: u32, b: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> TAB: array<f32>;        // the tables of the model
@group(0) @binding(2) var<storage, read> PREP: array<f32>;       // what the engine prepared, planet by planet
@group(0) @binding(3) var<storage, read_write> X: array<f32>;    // the working numbers of each planet
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;  // the solution of each planet

const NS = 500u; const NG = 500u; const NN = 1000u; const NE = 502u; const NL = ${u(K.NL)};
const NP = ${u(K.NP)}; const NT = ${u(K.NT)}; const GNP = ${u(K.GRID_NP)}; const GNT = ${u(K.GRID_NT)}; const GRID = ${u(GRID)};
const SQN = ${u(K.SQUEEZE_POINTS)};
const ENV = ${u(T.ENV)}; const SQZ = ${u(T.SQZ)}; const LIQ = ${u(T.LIQ)}; const LEVELS = ${u(T.LEVELS)};
const LSTEPS = ${u(T.LSTEPS)}; const LOGLEVELS = ${u(T.LOGLEVELS)}; const XI = ${u(T.XI)}; const SS = ${u(T.S)};
const GRIDP = ${u(T.GRIDP)}; const MAN = ${u(T.MAN)};
${Object.entries(L)
  .map(([name, at]) => `const ${name} = ${u(at)};`)
  .join(' ')}
const PREPARED = ${u(K.PREPARED)}; const SOLVED = ${u(K.SOLVED)};
const LN10 = 2.3025851f; const INV_LN10 = 0.4342944819f; const PI = 3.14159265f; const BIG = 3.0e38f;

var<private> xb: u32;   // where this planet's working numbers start
var<private> pb: u32;   // where what the engine prepared for it starts
var<private> gave_up: bool;

struct Planet {
  total: f32, gas: f32, solid: f32, boundary: f32, water: f32, teq: f32, luminosity: f32, share: f32, metal: f32,
  rock: f32, metallicity: f32, mantle_melt: f32, core_melt: f32, first: u32, cold: bool, top: f32,
}
var<private> pl: Planet;
struct Level {
  tau_lim: f32, a: f32, b: f32, gravity: f32, intrinsic: f32, irradiation: f32,
  c: array<f32, 6>, d: array<f32, 6>, e: array<f32, 6>, gamma: array<f32, 6>, share: array<f32, 6>,
  pressure: f32, tau: f32, temperature: f32,
}
var<private> lv: Level;

fn log10f(x: f32) -> f32 { return log(x) * INV_LN10; }
fn exp10(x: f32) -> f32 { return exp(x * LN10); }
fn cube(x: f32) -> f32 { return x * x * x; }
fn fourth(x: f32) -> f32 { let s = x * x; return s * s; }
fn cube_root(v: f32) -> f32 { if (v > 0.0f) { return pow(v, 0.33333334f); } return 0.0f; }
fn sane(v: f32) -> bool { return v > 0.0f && v < 1.0e30f; }

fn logarithmic_mean(a: f32, b: f32) -> f32 {
  let d = b / a - 1.0f;
  if (abs(d) < 0.05f) {
    return a * (1.0f + d * (0.5f + d * (${lit(-1 / 12)} + d * (${lit(1 / 24)} - d * ${lit(19 / 720)}))));
  }
  return a * d / log(1.0f + d);
}
fn mean_gradient(a: f32, b: f32) -> f32 {
  if (a > 0.0f && b > 0.0f) { return logarithmic_mean(a, b); }
  return 0.5f * (a + b);
}

// exp(x²) erfc(x) for x >= 0: the series below 1, the continued fraction above, with as many terms as single
// precision needs (kernel.rs sums both to double precision).
fn erfcx(x: f32) -> f32 {
  if (x < 1.0f) {
    let x2 = x * x;
    var term = x; var sum = x;
    for (var n = 1.0f; n < 24.0f; n += 1.0f) {
      term *= 2.0f * x2 / (2.0f * n + 1.0f);
      sum += term;
    }
    return exp(x2) - 1.1283792f * sum;
  }
  var k = min(60.0f, floor(48.0f / (x * x)) + 4.0f);
  var v = x;
  while (k >= 1.0f) { v = x + 0.5f * k / v; k -= 1.0f; }
  return 1.0f / (1.7724539f * v);
}

// Rosseland mean opacity, the fit of Freedman et al. (2014), pressure in Pa (kernel.rs opacity).
fn opacity(pressure: f32, temperature: f32) -> f32 {
  let log_p = log10f(clamp(pressure, 0.1f, ${c.OPACITY_PRESSURE}) * 10.0f);
  let log_t = log10f(clamp(temperature, 75.0f, ${c.OPACITY_TEMPERATURE}));
  let metals = pl.metallicity;
  let wide = log_t + 2.526f;
  let low = 10.602f * atan(log_t - 2.882f) - 6.09e-15f / (log_p + 2.954f) * exp(wide * wide) + 0.843f * metals - 5.490f;
  var high: f32;
  if (log_t > 2.9030899f) { high = ${c.FH0} + ${c.FH1} * log_t + ${c.FH2} * log_t * log_t + log_p * (${c.FH3} + ${c.FH4} * log_t); }
  else { high = ${c.FC0} + ${c.FC1} * log_t + ${c.FC2} * log_t * log_t + log_p * (${c.FC3} + ${c.FC4} * log_t); }
  high += 0.8321f * metals * (0.5f + atan((log_t - 2.5f) / 0.2f) / PI);
  return 0.1f * (exp10(low) + exp10(high));
}

struct Cell { base: u32, a: f32, b: f32 }
fn env_cell(pressure: f32, temperature: f32) -> Cell {
  let p = clamp((log10f(pressure) - ${c.P0}) / ${c.STEP}, 0.0f, ${lit(K.NP - 1)});
  let t = clamp((log10f(temperature) - ${c.T0}) / ${c.STEP}, 0.0f, ${lit(K.NT - 1)});
  let i = min(u32(floor(p)), NP - 2u);
  let j = min(u32(floor(t)), NT - 2u);
  return Cell(i * NT + j, p - f32(i), t - f32(j));
}
fn env_at(which: u32, cell: Cell) -> f32 {
  let o = ENV + which * (NP * NT) + cell.base;
  return (1.0f - cell.a) * ((1.0f - cell.b) * TAB[o] + cell.b * TAB[o + 1u])
    + cell.a * ((1.0f - cell.b) * TAB[o + NT] + cell.b * TAB[o + NT + 1u]);
}
// Density of the mixture of water and hydrogen-helium: their volumes add.
fn gas_density(pressure: f32, temperature: f32) -> f32 {
  let cell = env_cell(max(pressure, ${c.P_FLOOR}), temperature);
  return min(pressure / ${c.P_FLOOR}, 1.0f) / (pl.water / exp10(env_at(0u, cell)) + (1.0f - pl.water) / exp10(env_at(1u, cell)));
}
fn adiabatic_gradient(pressure: f32, temperature: f32) -> f32 {
  let cell = env_cell(pressure, temperature);
  let w = pl.water;
  return clamp(-(w * env_at(3u, cell) + (1.0f - w) * env_at(5u, cell)) / (w * env_at(2u, cell) + (1.0f - w) * env_at(4u, cell)), 0.02f, 0.6f);
}
// rho/rho0 of iron and of FeS at a cold pressure (Pa).
fn squeeze(cold_pressure: f32) -> vec2<f32> {
  let x = cold_pressure / ${c.SQUEEZE_SCALE};
  let asinh_x = sign(x) * log(abs(x) + sqrt(x * x + 1.0f));
  let p = clamp((asinh_x - ${c.SQUEEZE_LOW}) / ${lit(K.SQUEEZE_HIGH - K.SQUEEZE_LOW)} * ${lit(K.SQUEEZE_POINTS - 1)}, 0.0f, ${lit(K.SQUEEZE_POINTS - 1)});
  let i = min(u32(floor(p)), SQN - 2u);
  let t = p - f32(i);
  let a = TAB[SQZ + i]; let b = TAB[SQZ + SQN + i];
  return vec2<f32>(a + t * (TAB[SQZ + i + 1u] - a), b + t * (TAB[SQZ + SQN + i + 1u] - b));
}
fn melting(pressure: f32) -> f32 {
  let gpa = max(pressure, 0.0f) / 1.0e9f;
  if (gpa < 199.5f) { return 1831.0f * pow(1.0f + gpa / 4.6f, 0.33f); }
  return 5400.0f * pow(max(gpa, 1.0e-9f) / 140.0f, 0.48f);
}
fn iron_melting(pressure: f32) -> f32 {
  let gpa = pressure / 1.0e9f;
  if (gpa < 98.5f) { return 1991.0f * pow(max((gpa - 5.2f) / 27.39f + 1.0f, 0.05f), ${lit(1 / 2.38)}); }
  return 3712.0f * pow(max(gpa - 98.5f, 0.0f) / 161.2f + 1.0f, ${lit(1 / 1.72)});
}
fn molten_share(temperature: f32, melt: f32) -> f32 {
  return clamp((temperature / melt - ${lit(1 - K.MELT_WIDTH)}) / ${lit(2 * K.MELT_WIDTH)}, 0.0f, 1.0f);
}
fn grid_cell(pressure: f32, temperature: f32) -> Cell {
  let p = clamp((log10f(max(pressure, 1.0f)) - ${c.GRID_P0}) / 0.05f, 0.0f, ${lit(K.GRID_NP - 1)});
  let t = clamp((log10f(max(temperature, 1.0f)) - ${c.GRID_T0}) / 0.05f, 0.0f, ${lit(K.GRID_NT - 1)});
  let i = min(u32(floor(p)), GNP - 2u);
  let j = min(u32(floor(t)), GNT - 2u);
  return Cell(i * GNT + j, p - f32(i), t - f32(j));
}
fn four(o: u32) -> vec4<f32> { return vec4<f32>(TAB[o], TAB[o + 1u], TAB[o + GNT], TAB[o + GNT + 1u]); }
fn corners(cell: Cell) -> vec4<f32> {
  return vec4<f32>((1.0f - cell.a) * (1.0f - cell.b), (1.0f - cell.a) * cell.b, cell.a * (1.0f - cell.b), cell.a * cell.b);
}
// Density and adiabatic gradient of a mixture of the liquids first ... first + count - 1 with this planet's weights
// (describe's mixture, at the four nodes around the point instead of on the whole grid).
fn liquid(cell: Cell, first: u32, count: u32, weights: u32) -> vec2<f32> {
  var volume = vec4<f32>(0.0f); var expansion = vec4<f32>(0.0f); var heat = vec4<f32>(0.0f);
  for (var l = 0u; l < count; l++) {
    let w = PREP[pb + weights + l];
    let o = LIQ + (first + l) * 3u * GRID + cell.base;
    volume += w * four(o); expansion += w * four(o + GRID); heat += w * four(o + 2u * GRID);
  }
  let row = cell.base / GNT;
  let pressures = vec4<f32>(TAB[GRIDP + row], TAB[GRIDP + row], TAB[GRIDP + row + 1u], TAB[GRIDP + row + 1u]);
  let weight = corners(cell);
  return vec2<f32>(dot(weight, 1.0f / max(volume, vec4<f32>(1.0e-12f))),
                   dot(weight, clamp(pressures * expansion / max(heat, vec4<f32>(1.0e-12f)), vec4<f32>(0.0f), vec4<f32>(0.5f))));
}
// Density and adiabatic gradient of the mantle: its minerals below the melting curve of its composition, its liquids above.
fn mantle_state(pressure: f32, temperature: f32) -> vec2<f32> {
  let cell = grid_cell(pressure, temperature);
  let share = molten_share(temperature, pl.mantle_melt * melting(pressure));
  var solid = vec2<f32>(1.0f, 0.0f);
  if (share < 1.0f) {
    var density = vec4<f32>(0.0f); var gradient = vec4<f32>(0.0f);
    for (var n = 0u; n < 3u; n++) {
      let which = PREP[pb + 16u + 2u * n];
      if (which >= 0.0f) {
        let w = PREP[pb + 17u + 2u * n];
        let o = MAN + u32(which) * 2u * GRID + cell.base;
        density += w * four(o); gradient += w * four(o + GRID);
      }
    }
    let weight = corners(cell);
    solid = vec2<f32>(dot(weight, density), dot(weight, clamp(gradient, vec4<f32>(0.0f), vec4<f32>(0.5f))));
  }
  var melt = vec2<f32>(1.0f, 0.0f);
  if (share > 0.0f) { melt = liquid(cell, 0u, 3u, 22u); }
  return vec2<f32>(1.0f / ((1.0f - share) / solid.x + share / melt.x), (1.0f - share) * solid.y + share * melt.y);
}
// Density and adiabatic gradient of the liquid core, and the molten share.
fn core_liquid(pressure: f32, temperature: f32) -> vec3<f32> {
  let cell = grid_cell(pressure, temperature);
  let l = liquid(cell, 3u, 2u, 25u);
  return vec3<f32>(l.x, l.y, molten_share(temperature, pl.core_melt * iron_melting(pressure)));
}
fn core_density(pressure: f32, temperature: f32) -> vec3<f32> {
  let eta = squeeze(pressure - ${lit(K.CORE_GAMMA * K.CORE_CAPACITY)} * pl.metal * (temperature - ${c.T_COLD}));
  let metal = 1.0f / (pl.share / (${c.TROILITE_RHO0} * eta.y) + (1.0f - pl.share) / (${c.IRON_RHO0} * eta.x));
  let l = core_liquid(pressure, temperature);
  return vec3<f32>(1.0f / ((1.0f - l.z) / metal + l.z / l.x), l.y, l.z);
}

// The extended solid nodes: the core-mantle boundary added twice.
fn inserted(k: u32) -> bool { return k == pl.first || k == pl.first + 1u; }
fn source(k: u32) -> u32 { if (k < pl.first) { return k; } return min(max(k, 2u) - 2u, NS - 1u); }
fn keep(j: u32) -> u32 { if (j < pl.first) { return j; } return j + 2u; }
fn reference(k: u32) -> f32 { if (k <= pl.first) { return pl.metal; } return pl.rock; }
fn xi_e(k: u32) -> f32 { if (inserted(k)) { return pl.boundary; } return TAB[XI + source(k)]; }
// xi²(k + 1) - xi²(k) and xi³(k + 1) - xi³(k) from the difference of the two nodes, which single precision keeps exactly.
fn xi2_step(k: u32) -> f32 { let a = xi_e(k + 1u); let b = xi_e(k); return (a - b) * (a + b); }
fn xi3_step(k: u32) -> f32 { let a = xi_e(k + 1u); let b = xi_e(k); return (a - b) * (a * a + a * b + b * b); }

// The constants of the analytical atmosphere at a transit radius, from the engine's table around the first guess.
fn level_at(radius: f32) {
  let p = log(radius / pl.top) / ${c.LEVEL_STEP} + ${lit((K.LEVEL_NODES - 1) / 2)};
  if (!(p >= 0.0f && p <= ${lit(K.LEVEL_NODES - 1)})) { gave_up = true; return; }
  let i = u32(clamp(floor(p) - 1.0f, 0.0f, ${lit(K.LEVEL_NODES - 4)}));
  let t = p - f32(i);
  let w = vec4<f32>(-(t - 1.0f) * (t - 2.0f) * (t - 3.0f) / 6.0f, t * (t - 2.0f) * (t - 3.0f) / 2.0f,
                    -t * (t - 1.0f) * (t - 3.0f) / 2.0f, t * (t - 1.0f) * (t - 2.0f) / 6.0f);
  var v: array<f32, 34>;
  for (var q = 0u; q < 34u; q++) {
    let o = pb + 27u + i * 34u + q;
    v[q] = w.x * PREP[o] + w.y * PREP[o + 34u] + w.z * PREP[o + 68u] + w.w * PREP[o + 102u];
  }
  lv.tau_lim = v[0]; lv.a = v[1]; lv.b = v[2]; lv.irradiation = v[3];
  for (var q = 0u; q < 6u; q++) {
    lv.c[q] = v[4u + q]; lv.d[q] = v[10u + q]; lv.e[q] = v[16u + q]; lv.gamma[q] = v[22u + q]; lv.share[q] = v[28u + q];
  }
  lv.gravity = ${c.G_UNIT} * pl.total / (radius * radius);
  lv.intrinsic = ${c.T4_UNIT} * pl.luminosity / (radius * radius);
}
// T⁴ of the atmosphere at the Rosseland optical depth tau, and its slope.
fn fourth_power(tau: f32) -> f32 {
  let fade = exp(-tau / lv.tau_lim);
  var bands = 0.0f;
  for (var k = 0u; k < 6u; k++) {
    if (lv.share[k] != 0.0f) { bands += (lv.c[k] + lv.d[k] * fade + lv.e[k] * exp(-lv.gamma[k] * tau)) * lv.share[k]; }
  }
  return 0.75f * lv.intrinsic * (tau + lv.a + lv.b * fade) + 0.75f * lv.irradiation * bands;
}
fn flux_slope(tau: f32) -> f32 {
  let fade = exp(-tau / lv.tau_lim) / lv.tau_lim;
  var bands = 0.0f;
  for (var k = 0u; k < 6u; k++) {
    if (lv.share[k] != 0.0f) { bands += (-lv.d[k] * fade - lv.e[k] * lv.gamma[k] * exp(-lv.gamma[k] * tau)) * lv.share[k]; }
  }
  return 0.75f * lv.intrinsic * (1.0f - lv.b * fade) + 0.75f * lv.irradiation * bands;
}

fn chord(index: u32) -> f32 {
  let here = X[xb + CHEIGHT + index];
  var sum = 0.0f;
  for (var k = 0u; k < NL - 1u; k++) {
    let above = X[xb + CHEIGHT + k] - here;
    if (above >= 0.0f) {
      let h = X[xb + CH + k];
      let lower = above / h;
      let upper = max(X[xb + CHEIGHT + k + 1u] - here, 0.0f) / h;
      sum += X[xb + CQ + k] * X[xb + CPATH + k] * (erfcx(sqrt(lower)) - erfcx(sqrt(upper)) * exp(lower - upper));
    }
  }
  return 2.0f * (sum + X[xb + CQ + NL - 1u] * X[xb + CPATH + NL - 2u]
    * erfcx(sqrt(max(X[xb + CHEIGHT + NL - 1u] - here, 0.0f) / X[xb + CH + NL - 2u])));
}

// The transit level for a transit radius, carrying the temperatures of the reference atmosphere and the bracket of
// the chord optical depth from the call before (kernel.rs carried_transit).
fn carried_transit(radius: f32, iterations: u32) {
  level_at(radius);
  if (gave_up) { return; }
  let gravity = lv.gravity;
  for (var it = 0u; it < iterations; it++) {
    for (var k = 0u; k < NL; k++) {
      let p = TAB[LEVELS + k];
      X[xb + CW + k] = opacity(p, X[xb + TX + k]) * p / gravity;
    }
    X[xb + CTAU + NL - 1u] = X[xb + CW + NL - 1u];
    for (var n = NL - 1u; n > 0u; n--) {
      let k = n - 1u;
      X[xb + CTAU + k] = X[xb + CTAU + k + 1u] + logarithmic_mean(X[xb + CW + k + 1u], X[xb + CW + k]) * TAB[LSTEPS + k];
    }
    for (var k = 0u; k < NL; k++) { X[xb + TX + k] = pow(max(fourth_power(X[xb + CTAU + k]), 1.0f), 0.25f); }
  }
  for (var k = 0u; k < NL; k++) {
    let p = TAB[LEVELS + k];
    let density = gas_density(p, X[xb + TX + k]);
    X[xb + CSCALE + k] = p / (density * gravity);
    X[xb + CQ + k] = density * opacity(p, ${c.VISIBLE_TEMPERATURE});
  }
  X[xb + CHEIGHT] = 0.0f;
  for (var k = 1u; k < NL; k++) {
    X[xb + CHEIGHT + k] = X[xb + CHEIGHT + k - 1u] + 0.5f * (X[xb + CSCALE + k] + X[xb + CSCALE + k - 1u]) * TAB[LSTEPS + k - 1u];
  }
  for (var k = 0u; k < NL - 1u; k++) {
    let h = (X[xb + CHEIGHT + k + 1u] - X[xb + CHEIGHT + k]) / max(log(X[xb + CQ + k] / X[xb + CQ + k + 1u]), 1.0e-4f);
    X[xb + CH + k] = h;
    X[xb + CPATH + k] = sqrt(2.0f * ${c.EARTH_RADIUS} * radius * h) * 0.88622693f;
  }
  let guessed = min(u32(X[xb + SC + 4u]), NL - 2u);
  let v1 = chord(guessed); let v2 = chord(guessed + 1u);
  var lo = guessed; var lower = log(v1); var upper = log(v2);
  if (!(v1 >= ${lit(2 / 3)} && v2 < ${lit(2 / 3)})) {
    lo = 0u; var hi = NL - 1u;
    for (var n = 0u; n < 7u; n++) {
      let mid = (lo + hi) / 2u;
      if (chord(mid) >= ${lit(2 / 3)}) { lo = mid; } else { hi = mid; }
    }
    lower = log(chord(lo)); upper = log(chord(hi));
  }
  lo = min(lo, NL - 2u);
  let fraction = clamp((${lit(Math.log(2 / 3))} - lower) / min(upper - lower, -1.0e-12f), 0.0f, 1.0f);
  let log_p = TAB[LOGLEVELS + lo] + fraction * (TAB[LOGLEVELS + lo + 1u] - TAB[LOGLEVELS + lo]);
  let tau_t = exp(log(X[xb + CTAU + lo]) + fraction * (log(X[xb + CTAU + lo + 1u]) - log(X[xb + CTAU + lo])));
  lv.pressure = exp(log_p);
  lv.tau = tau_t;
  lv.temperature = pow(max(fourth_power(tau_t), 1.0f), 0.25f);
  X[xb + SC + 4u] = f32(lo);
}

// T and the Rosseland optical depth on the envelope levels by the Picard iteration of the reference.
fn iterate_temperature(sweeps: u32) {
  for (var k = 0u; k < NG; k++) { X[xb + GLP + k] = log(X[xb + GP + k]); }
  for (var it = 0u; it < sweeps; it++) {
    for (var k = 0u; k < NG; k++) {
      let p = X[xb + GP + k];
      X[xb + GW + k] = opacity(p, X[xb + GT + k]) * p / X[xb + GG + k];
    }
    X[xb + GTAU + NG - 1u] = lv.tau;
    for (var n = NG - 1u; n > 0u; n--) {
      let k = n - 1u;
      X[xb + GTAU + k] = X[xb + GTAU + k + 1u]
        + logarithmic_mean(X[xb + GW + k + 1u], X[xb + GW + k]) * (X[xb + GLP + k] - X[xb + GLP + k + 1u]);
    }
    for (var k = 0u; k < NG; k++) {
      let t = X[xb + GT + k];
      X[xb + GGR + k] = min(X[xb + GW + k] * flux_slope(X[xb + GTAU + k]) / (4.0f * fourth(t)), adiabatic_gradient(X[xb + GP + k], t));
    }
    var sum = 0.0f;
    X[xb + GT + NG - 1u] = lv.temperature;
    for (var n = NG - 1u; n > 0u; n--) {
      let k = n - 1u;
      sum += mean_gradient(X[xb + GGR + k + 1u], X[xb + GGR + k]) * (X[xb + GLP + k] - X[xb + GLP + k + 1u]);
      X[xb + GT + k] = lv.temperature * exp(sum);
    }
  }
}
// (weight, tau, gradient) at a level from the level above, for the march.
fn gradient_at(p: f32, g: f32, temp: f32, tau_above: f32, weight_above: f32, width: f32) -> vec3<f32> {
  let weight = opacity(p, temp) * p / g;
  let tau = tau_above + logarithmic_mean(weight_above, weight) * width;
  let radiative = weight * flux_slope(tau) / (4.0f * fourth(temp));
  return vec3<f32>(weight, tau, min(radiative, adiabatic_gradient(p, temp)));
}
// The same from the transit level inward, one level at a time: the implicit trapezoid step, by three corrections.
fn march_temperature() {
  let top = NG - 1u;
  let p_top = X[xb + GP + top]; let g_top = X[xb + GG + top];
  let top_weight = opacity(p_top, lv.temperature) * p_top / g_top;
  var above = gradient_at(p_top, g_top, lv.temperature, lv.tau, top_weight, 0.0f);
  var temperature_above = lv.temperature;
  X[xb + GT + top] = lv.temperature;
  X[xb + GTAU + top] = above.y;
  for (var n = top; n > 0u; n--) {
    let k = n - 1u;
    let p = X[xb + GP + k]; let g = X[xb + GG + k];
    let d = log(p) - log(X[xb + GP + k + 1u]);
    var temp = temperature_above * exp(above.z * d);
    var here = above;
    for (var c = 0u; c < 3u; c++) {
      here = gradient_at(p, g, temp, above.y, above.x, d);
      temp = temperature_above * exp(mean_gradient(above.z, here.z) * d);
    }
    X[xb + GT + k] = temp;
    X[xb + GTAU + k] = here.y;
    temperature_above = temp;
    above = here;
  }
}

// Pressure on the extended solid nodes from the radius there (EX) and the pressure at the surface of the solid part.
fn solid_pressure(surface_pressure: f32) {
  let scale = 1.5f * ${c.P_UNIT} * pl.solid * pl.solid;
  var inward = 0.0f;
  X[xb + PE + NE - 1u] = surface_pressure;
  var outer = fourth(xi_e(NE - 1u) / max(X[xb + EX + NE - 1u], 1.0e-9f));
  for (var n = NE - 1u; n > 0u; n--) {
    let k = n - 1u;
    let j = max(k, 1u);
    let here = fourth(xi_e(j) / max(X[xb + EX + j], 1.0e-9f));
    inward += 0.5f * (outer + here) * xi2_step(k);
    X[xb + PE + k] = surface_pressure + scale * inward;
    outer = here;
  }
}

// P, T and rho on the extended solid nodes for the radius on the solid nodes (kernel.rs solid_state, final density).
fn solid_state(sweeps: u32, surface_pressure: f32, surface_temperature: f32) {
  let first = pl.first;
  let below = first - 1u;
  let inside = X[xb + R + below];
  let xi_below = xi_e(below);
  let shell = (pl.boundary - xi_below) * (pl.boundary * pl.boundary + pl.boundary * xi_below + xi_below * xi_below);
  for (var k = 0u; k < NE; k++) {
    var nearest = source(k);
    if (inserted(k)) { nearest = select(first, below, k <= first); }
    X[xb + DE + k] = X[xb + D + nearest];
    X[xb + TE + k] = X[xb + T + nearest];
  }
  X[xb + DE + first] = X[xb + SC + 2u];
  X[xb + DE + first + 1u] = X[xb + SC + 3u];
  for (var it = 0u; it < sweeps; it++) {
    let edge = cube_root(cube(inside) + pl.solid * shell * ${c.RHO_UNIT} / X[xb + DE + below]);
    for (var k = 0u; k < NE; k++) {
      if (inserted(k)) { X[xb + EX + k] = edge; } else { X[xb + EX + k] = X[xb + R + source(k)]; }
      X[xb + INV + k] = reference(k) / X[xb + DE + k];
    }
    solid_pressure(surface_pressure);
    // The tables are read once per sweep, at the temperature of the sweep before: its densities and its gradients.
    for (var k = 0u; k < NE; k++) {
      let p = X[xb + PE + k]; let t = X[xb + TE + k];
      X[xb + LP + k] = log(max(p, 1.0f));
      if (k <= first) {
        let core = core_density(p, t);
        X[xb + UP + k] = core.x; X[xb + GR + k] = core.y; X[xb + MO + k] = core.z;
      } else {
        let rock = mantle_state(p, t);
        X[xb + UP + k] = rock.x; X[xb + GR + k] = rock.y;
      }
    }
    var start = max(surface_temperature, pl.mantle_melt * melting(X[xb + PE + NE - 1u]));
    var sum = 0.0f;
    X[xb + TE + NE - 1u] = start;
    for (var n = NE - 1u; n > first + 1u; n--) {
      let k = n - 1u;
      sum += 0.5f * (X[xb + GR + k + 1u] + X[xb + GR + k]) * (X[xb + LP + k] - X[xb + LP + k + 1u]);
      X[xb + TE + k] = start * exp(sum);
    }
    start = max(X[xb + TE + first + 1u], pl.mantle_melt * melting(X[xb + PE + first + 1u]));
    sum = 0.0f;
    X[xb + TE + first] = start;
    for (var n = first; n > 0u; n--) {
      let k = n - 1u;
      let between = 0.5f * (X[xb + MO + k + 1u] + X[xb + MO + k]);
      sum += between * 0.5f * (X[xb + GR + k + 1u] + X[xb + GR + k]) * (X[xb + LP + k] - X[xb + LP + k + 1u])
        + (1.0f - between) * ${c.CORE_GAMMA} * (X[xb + INV + k + 1u] - X[xb + INV + k]);
      X[xb + TE + k] = start * exp(sum);
    }
    for (var k = 0u; k < NE; k++) { X[xb + DE + k] = sqrt(X[xb + DE + k] * X[xb + UP + k]); }
  }
  for (var k = 0u; k < NE; k++) {
    let p = X[xb + PE + k]; let t = X[xb + TE + k];
    if (k <= first) { X[xb + DE + k] = core_density(p, t).x; } else { X[xb + DE + k] = mantle_state(p, t).x; }
  }
}

// One sweep of the structure for the radius R and the transit level lv: what the profile implies (kernel.rs sweep).
fn sweep(march: bool, solid_sweeps: u32, envelope_sweeps: u32) {
  let radius_top = X[xb + R + NN - 1u];
  let top = fourth(radius_top) * lv.pressure / (${c.P_UNIT} * pl.total);
  let span = log(pl.gas / top);
  for (var k = 0u; k < NG; k++) { X[xb + MA + k] = pl.gas * exp(-TAB[SS + k] * span); }
  // the pressure of the envelope levels, from the transit level inward
  X[xb + GP + NG - 1u] = lv.pressure;
  var upper = ${c.P_UNIT} * (pl.total - X[xb + MA + NG - 1u]) * X[xb + MA + NG - 1u] / fourth(radius_top);
  for (var n = NG - 1u; n > 0u; n--) {
    let k = n - 1u;
    let m = X[xb + MA + k];
    let here = ${c.P_UNIT} * (pl.total - m) * m / fourth(X[xb + R + NS + k]);
    X[xb + GP + k] = X[xb + GP + k + 1u] + logarithmic_mean(upper, here) * span * (TAB[SS + k + 1u] - TAB[SS + k]);
    upper = here;
  }
  for (var k = 0u; k < NG; k++) {
    let r = X[xb + R + NS + k];
    X[xb + GG + k] = ${c.G_UNIT} * (pl.total - X[xb + MA + k]) / (r * r);
  }
  if (march) { march_temperature(); }
  else {
    for (var k = 0u; k < NG; k++) { X[xb + GT + k] = X[xb + T + NS + k]; }
    iterate_temperature(envelope_sweeps);
  }
  solid_state(solid_sweeps, X[xb + GP], X[xb + GT]);
  // the radius that the mass integral of this density gives
  var total = 0.0f;
  X[xb + CU] = 0.0f;
  for (var k = 1u; k < NE; k++) {
    total += 0.5f * (${c.RHO_UNIT} / X[xb + DE + k] + ${c.RHO_UNIT} / X[xb + DE + k - 1u]) * xi3_step(k - 1u);
    X[xb + CU + k] = total;
  }
  for (var j = 0u; j < NS; j++) {
    let k = keep(j);
    X[xb + SI + j] = cube_root(pl.solid * X[xb + CU + k]);
    X[xb + SP + j] = X[xb + PE + k];
    X[xb + ST + j] = X[xb + TE + k];
    X[xb + SD + j] = X[xb + DE + k];
  }
  let base = cube(X[xb + SI + NS - 1u]);
  var shell = 0.0f; var previous = 0.0f;
  for (var k = 0u; k < NG; k++) {
    let p = X[xb + GP + k]; let t = X[xb + GT + k];
    let rho = gas_density(p, t);
    let value = ${c.RHO_UNIT} * X[xb + MA + k] / rho;
    if (k > 0u) { shell += 0.5f * (value + previous) * span * (TAB[SS + k] - TAB[SS + k - 1u]); }
    previous = value;
    X[xb + SI + NS + k] = cube_root(base + shell);
    X[xb + SP + NS + k] = p;
    X[xb + ST + NS + k] = t;
    X[xb + SD + NS + k] = rho;
    X[xb + STAU + k] = X[xb + GTAU + k];
  }
  X[xb + SC + 2u] = X[xb + DE + pl.first];
  X[xb + SC + 3u] = X[xb + DE + pl.first + 1u];
}

// A 3 x 3 system by elimination with partial pivoting.
fn solve3(m: mat3x3<f32>, right: vec3<f32>) -> vec3<f32> {
  var a: array<vec3<f32>, 3> = array<vec3<f32>, 3>(vec3<f32>(m[0][0], m[1][0], m[2][0]), vec3<f32>(m[0][1], m[1][1], m[2][1]), vec3<f32>(m[0][2], m[1][2], m[2][2]));
  var b = right;
  for (var c = 0u; c < 3u; c++) {
    var pivot = c;
    for (var r = c + 1u; r < 3u; r++) { if (abs(a[r][c]) > abs(a[pivot][c])) { pivot = r; } }
    let row = a[c]; a[c] = a[pivot]; a[pivot] = row;
    let value = b[c]; b[c] = b[pivot]; b[pivot] = value;
    for (var r = c + 1u; r < 3u; r++) {
      let factor = a[r][c] / a[c][c];
      a[r] -= factor * a[c];
      b[r] -= factor * b[c];
    }
  }
  var x = vec3<f32>(0.0f);
  for (var n = 3u; n > 0u; n--) {
    let c = n - 1u;
    var v = b[c];
    for (var k = c + 1u; k < 3u; k++) { v -= a[c][k] * x[k]; }
    x[c] = v / a[c][c];
  }
  return x;
}

// One Anderson step on the logarithms of the radii (solve.rs mix). The history keeps (x, y) of the last three steps
// in four slots; head is the slot of the last step and this step is written in the slot before it.
fn anderson(made: u32, ok: bool) {
  let head = u32(X[xb + SC + 6u]);
  let now = (head + 3u) % 4u;
  let present = min(made, 3u);
  let xs = xb + HA + now * 999u; let ys = xb + HB + now * 999u;
  var norm = mat3x3<f32>(); var right = vec3<f32>(0.0f);
  for (var j = 0u; j < NN - 1u; j++) {
    let x = log(X[xb + R + j + 1u]);
    var y = x;
    if (ok) { y = log(X[xb + SI + j + 1u]); }
    X[xs + j] = x; X[ys + j] = y;
    var dx = vec3<f32>(0.0f);
    for (var k = 0u; k < present; k++) {
      let slot = ((head + k) % 4u) * 999u + j;
      dx[k] = (y - x) - (X[xb + HB + slot] - X[xb + HA + slot]);
    }
    for (var k = 0u; k < present; k++) {
      for (var l = k; l < present; l++) { norm[k][l] += dx[k] * dx[l]; }
      right[k] += dx[k] * (y - x);
    }
  }
  norm[1][0] = norm[0][1]; norm[2][0] = norm[0][2]; norm[2][1] = norm[1][2];
  let ridge = (norm[0][0] + norm[1][1] + norm[2][2]) * 1.0e-5f + 1.0e-22f;
  norm[0][0] += ridge; norm[1][1] += ridge; norm[2][2] += ridge;
  let gamma = solve3(norm, right);
  let trusted = abs(gamma.x) < 20.0f && abs(gamma.y) < 20.0f && abs(gamma.z) < 20.0f;
  for (var j = 0u; j < NN - 1u; j++) {
    let x = X[xs + j]; let y = X[ys + j];
    var guess = y;
    if (trusted) {
      for (var k = 0u; k < present; k++) { guess -= (y - X[xb + HB + ((head + k) % 4u) * 999u + j]) * gamma[k]; }
    }
    X[xb + R + j + 1u] = exp(x + clamp(guess - x, -0.15f, 0.15f));
  }
  X[xb + SC + 6u] = f32(now);
}

// One correction of one planet, or its last sweep once the corrections have settled or run out (solve.rs recycle).
@compute @workgroup_size(16)
fn correct(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= P.count) { return; }
  xb = gid.x * STRIDE;
  pb = gid.x * PREPARED;
  let ob = gid.x * SOLVED;
  pl = Planet(PREP[pb], PREP[pb + 1u], PREP[pb + 2u], PREP[pb + 3u], PREP[pb + 4u], PREP[pb + 5u], PREP[pb + 6u], PREP[pb + 7u],
    PREP[pb + 8u], PREP[pb + 9u], PREP[pb + 10u], PREP[pb + 11u], PREP[pb + 12u], u32(PREP[pb + 13u]), PREP[pb + 14u] > 0.5f, PREP[pb + 15u]);
  if (P.reset == 1u) {
    for (var k = 0u; k < NN; k++) {
      X[xb + R + k] = PREP[pb + 333u + k]; X[xb + D + k] = PREP[pb + 1333u + k]; X[xb + T + k] = PREP[pb + 2333u + k];
    }
    for (var k = 0u; k < NL; k++) { X[xb + TX + k] = pl.teq; }
    X[xb + SC] = 0.0f; X[xb + SC + 1u] = BIG;
    X[xb + SC + 2u] = X[xb + D + pl.first - 1u]; X[xb + SC + 3u] = X[xb + D + pl.first];
    X[xb + SC + 4u] = 28.0f; X[xb + SC + 5u] = 0.0f; X[xb + SC + 6u] = 0.0f;
  }
  if (X[xb + SC + 5u] != 0.0f) { return; }
  gave_up = false;
  let cold = pl.cold;
  let steps = select(${u(K.ORD_STEPS)}, ${u(K.COLD_STEPS)}, cold);
  let repeat = select(${u(K.ORD_REPEAT)}, ${u(K.COLD_REPEAT)}, cold);
  let tolerance = select(${c.ORD_TOLERANCE}, ${c.COLD_TOLERANCE}, cold);
  let i = u32(X[xb + SC]);
  let previous = X[xb + SC + 1u];
  if (i < steps && previous > tolerance) {
    carried_transit(X[xb + R + NN - 1u], select(repeat, 15u, i == 0u));
    if (!gave_up) {
      sweep(select(${K.ORD_MARCH ? 'true' : 'false'}, ${K.COLD_MARCH ? 'true' : 'false'}, cold),
        select(${u(K.ORD_SOLID)}, ${u(K.COLD_SOLID)}, cold), select(${u(K.ORD_ENVELOPE)}, ${u(K.COLD_ENVELOPE)}, cold));
      var ok = true;
      for (var k = 1u; k < NN; k++) { ok = ok && sane(X[xb + SI + k]); }
      var largest = 0.0f; var density_change = 0.0f; var temperature_change = 0.0f;
      for (var j = 0u; j < NN - 1u; j++) {
        if (ok) { largest = max(largest, abs(log(X[xb + SI + j + 1u]) - log(X[xb + R + j + 1u]))); }
      }
      var steady = ok;
      for (var k = 0u; k < NN; k++) {
        let d = log(X[xb + SD + k] / X[xb + D + k]); let t = log(X[xb + ST + k] / X[xb + T + k]);
        steady = steady && sane(X[xb + SD + k]) && sane(X[xb + ST + k]);
        density_change += d * d; temperature_change += t * t;
      }
      var change = max(largest, 0.25f * max(sqrt(density_change / 1000.0f), sqrt(temperature_change / 1000.0f)));
      if (!(steady && change < 1.0e30f)) { change = BIG; }
      anderson(i, ok);
      for (var k = 0u; k < NN; k++) { X[xb + D + k] = X[xb + SD + k]; X[xb + T + k] = X[xb + ST + k]; }
      X[xb + SC] = f32(i + 1u);
      X[xb + SC + 1u] = change;
    }
  } else {
    carried_transit(X[xb + R + NN - 1u], max(repeat, 5u));
    var closure = BIG;
    if (!gave_up) {
      sweep(false, select(${u(K.ORD_LAST_SOLID)}, ${u(K.COLD_LAST_SOLID)}, cold), select(${u(K.ORD_LAST_ENVELOPE)}, ${u(K.COLD_LAST_ENVELOPE)}, cold));
      closure = 0.0f;
      for (var k = 1u; k < NN; k++) {
        let v = abs(log(X[xb + SI + k] / X[xb + R + k]));
        if (sane(X[xb + SI + k]) && sane(X[xb + R + k])) { closure = max(closure, v); } else { closure = BIG; }
      }
    }
    for (var k = 0u; k < NN; k++) {
      OUT[ob + k] = X[xb + R + k]; OUT[ob + NN + k] = X[xb + SP + k];
      OUT[ob + 2u * NN + k] = X[xb + SD + k]; OUT[ob + 3u * NN + k] = X[xb + ST + k];
    }
    for (var k = 0u; k < NG; k++) { OUT[ob + 4u * NN + k] = X[xb + STAU + k]; }
    OUT[ob + 4u * NN + NG] = closure;
    OUT[ob + 4u * NN + NG + 1u] = f32(i);
    OUT[ob + 4u * NN + NG + 2u] = select(0.0f, 1.0f, gave_up);
    OUT[ob + 4u * NN + NG + 3u] = lv.pressure;
    X[xb + SC + 5u] = 1.0f;
  }
  if (gave_up) {
    OUT[ob + 4u * NN + NG] = BIG;
    OUT[ob + 4u * NN + NG + 2u] = 1.0f;
    X[xb + SC + 5u] = 1.0f;
  }
}
`;
}

// An adapter that computes on the processor is slower than the profile workers.
function software(adapter) {
  const info = adapter.info ?? {};
  return !!(
    info.isFallbackAdapter ??
    adapter.isFallbackAdapter ??
    /swiftshader|llvmpipe|lavapipe|software/i.test([info.vendor, info.architecture, info.device, info.description].join(' '))
  );
}

// ``engine``: the exports of profiles.wasm with its tables loaded; ``data``: the container of the tables.
export async function openGpuProfiles(engine, data, { powerPreference = 'high-performance' } = {}) {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return { unavailable: 'This browser offers no WebGPU.' };
  let adapter, device;
  try {
    adapter = await gpu.requestAdapter({ powerPreference });
    if (!adapter) return { unavailable: 'WebGPU found no graphics adapter.' };
    if (software(adapter)) return { unavailable: 'WebGPU offers only a software adapter here.' };
    const wanted = Math.min(adapter.limits.maxStorageBufferBindingSize, 1 << 30);
    device = await adapter.requestDevice({
      requiredLimits: { maxStorageBufferBindingSize: wanted, maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1 << 30) },
    });
  } catch (error) {
    return { unavailable: error.message || 'The graphics device could not be opened.' };
  }
  // the constants of the model, from the engine
  const at = engine.p18_alloc(8 * 128),
    count = engine.p18_constants(at);
  if (count !== NAMES.length) {
    device.destroy();
    return { unavailable: 'The profile engine and the shader do not match.' };
  }
  const K = Object.fromEntries(Array.from(new Float64Array(engine.memory.buffer, at, count), (v, k) => [NAMES[k], v]));
  const tables = readContainer(data),
    parts = [
      ['ENV', tables.envelope],
      ['SQZ', tables.squeeze],
      ['LIQ', tables.liquids],
      ['LEVELS', Float32Array.from(tables.levels)],
      ['LSTEPS', Float32Array.from(tables.level_steps)],
      ['LOGLEVELS', Float32Array.from(tables.levels, Math.log)],
      ['XI', Float32Array.from(tables.xi)],
      ['S', Float32Array.from(tables.s)],
      ['GRIDP', Float32Array.from(tables.grid_log_p, (p) => 10 ** p)],
      ['MAN', tables.mantle],
    ],
    T = {};
  let size = 0;
  for (const [name, values] of parts) {
    T[name] = size;
    size += values.length;
  }
  const L = layout(),
    code = shader(K, T, L),
    module = device.createShaderModule({ code });
  const failed = ((await module.getCompilationInfo?.())?.messages ?? []).find((m) => m.type === 'error');
  if (failed) {
    device.destroy();
    return { unavailable: 'The profile corrections do not compile on this graphics card: ' + failed.message };
  }
  const layoutGroup = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  let pipeline;
  try {
    pipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutGroup] }),
      compute: { module, entryPoint: 'correct' },
    });
  } catch (error) {
    device.destroy();
    return { unavailable: 'The profile corrections do not compile on this graphics card: ' + error.message };
  }
  const tableBuffer = device.createBuffer({ size: 4 * size, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  {
    const view = new Float32Array(tableBuffer.getMappedRange());
    for (const [name, values] of parts) view.set(values, T[name]);
    tableBuffer.unmap();
  }
  const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  // how many planets fit in one pass: the working numbers of a planet are 93 kB
  const most = Math.max(16, Math.min(1024, Math.floor(device.limits.maxStorageBufferBindingSize / (4 * L.STRIDE))));
  const grown = {};
  function room(name, bytes, usage) {
    const have = grown[name];
    if (have && have.size >= bytes) return have;
    have?.destroy();
    return (grown[name] = device.createBuffer({ size: 4096 * Math.ceil(bytes / 4096), usage }));
  }
  let lost = null;
  device.lost.then((event) => (lost = event?.message || 'The graphics device was lost.'));
  const info = adapter.info ?? {},
    passes = Math.max(K.ORD_STEPS, K.COLD_STEPS) + 1,
    timings = [];
  // The card paints the page too, and work sent in one piece holds the page's own pictures back. So the passes are
  // sent together while they fit in a frame, and in pieces of about a frame otherwise: ``budget`` is how many
  // corrections of one planet are sent between two waits. (A wait is not a tick of the browser, as this note once
  // said: an empty round trip to the card takes 0.5 to 2 ms. A pass takes as long as its slowest thread.)
  let budget = 2048;
  const FLOOR = 24,
    SLICE = 16;
  // working memory of the engine for preparing and finishing
  const input = engine.p18_alloc(72),
    prepared = engine.p18_alloc(4 * K.PREPARED),
    solved = engine.p18_alloc(4 * K.SOLVED),
    record = engine.p18_alloc(engine.p18_record_bytes()),
    recordBytes = engine.p18_record_bytes();

  // ``rows``: planets of nine inputs. Returns their records, and which planets the card did not take or did not
  // settle: those are for the engine's own ``p18_profile``.
  async function solve(rows, { alive = () => true } = {}) {
    const records = new Uint8Array(recordBytes * rows.length),
      left = [],
      taken = [];
    const all = new Float32Array(K.PREPARED * rows.length),
      began = performance.now();
    for (let i = 0; i < rows.length; i++) {
      new Float64Array(engine.memory.buffer, input, 9).set(rows[i]);
      const route = engine.p18_prepare(input, prepared);
      if (route === 0 || route === 1) {
        all.set(new Float32Array(engine.memory.buffer, prepared, K.PREPARED), K.PREPARED * taken.length);
        taken.push(i);
      } else if (route === -1) new Float64Array(records.buffer, i * recordBytes, 1)[0] = -1;
      else left.push(i);
    }
    const prepareMs = performance.now() - began;
    for (let first = 0; first < taken.length; first += most) {
      if (lost) throw Error(lost);
      const n = Math.min(most, taken.length - first),
        tic = performance.now();
      const prep = room('prep', 4 * K.PREPARED * n, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
        work = room('work', 4 * L.STRIDE * n, GPUBufferUsage.STORAGE),
        out = room('out', 4 * K.SOLVED * n, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
        read = room('read', 4 * K.SOLVED * n, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      device.queue.writeBuffer(prep, 0, all, K.PREPARED * first, K.PREPARED * n);
      const group = device.createBindGroup({
        layout: layoutGroup,
        entries: [params, tableBuffer, prep, work, out].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      // Every pass is one correction of every planet; a planet that has settled does its last sweep and rests.
      let pending = 0,
        waits = 0;
      for (let pass = 0; pass < passes; pass++) {
        device.queue.writeBuffer(params, 0, Uint32Array.of(n, pass === 0 ? 1 : 0, 0, 0));
        const encoder = device.createCommandEncoder(),
          compute = encoder.beginComputePass();
        compute.setPipeline(pipeline);
        compute.setBindGroup(0, group);
        compute.dispatchWorkgroups(Math.ceil(n / 16));
        compute.end();
        const last = pass === passes - 1;
        if (last) encoder.copyBufferToBuffer(out, 0, read, 0, 4 * K.SOLVED * n);
        device.queue.submit([encoder.finish()]);
        pending += n;
        if (pending < budget && !last) continue;
        const sent = performance.now();
        if (last) await read.mapAsync(GPUMapMode.READ, 0, 4 * K.SOLVED * n);
        else await device.queue.onSubmittedWorkDone();
        const ms = performance.now() - sent;
        waits++;
        budget = ms < FLOOR ? Math.min(2 ** 24, budget * 4) : Math.max(64, Math.round((pending * SLICE) / ms));
        pending = 0;
        if (lost) throw Error(lost);
        if (!alive() && !last) return null;
      }
      const answers = new Float32Array(read.getMappedRange(0, 4 * K.SOLVED * n).slice(0));
      read.unmap();
      if (!alive()) return null;
      const card = performance.now() - tic;
      for (let j = 0; j < n; j++) {
        const i = taken[first + j];
        new Float64Array(engine.memory.buffer, input, 9).set(rows[i]);
        new Float32Array(engine.memory.buffer, solved, K.SOLVED).set(answers.subarray(K.SOLVED * j, K.SOLVED * (j + 1)));
        const code = engine.p18_finish(input, solved, record);
        if (code === -4) left.push(i);
        else records.set(new Uint8Array(engine.memory.buffer, record, recordBytes), i * recordBytes);
      }
      timings.push({ planets: n, prepareMs: Math.round(prepareMs), cardMs: Math.round(card), waits, finishMs: Math.round(performance.now() - tic - card) });
      if (timings.length > 64) timings.splice(0, 32);
    }
    left.sort((a, b) => a - b);
    return { records, left };
  }

  return {
    name: [info.vendor, info.architecture || info.device].filter(Boolean).join(' · ') || 'graphics card',
    most,
    timings,
    K,
    L,
    get lost() {
      return lost;
    },
    close: () => device.destroy(),
    solve,
    // For the checks: the working numbers of the planets after ``corrections`` passes, without the last sweep.
    async trace(rows, corrections) {
      const n = rows.length,
        all = new Float32Array(K.PREPARED * n);
      rows.forEach((row, i) => {
        new Float64Array(engine.memory.buffer, input, 9).set(row);
        if (engine.p18_prepare(input, prepared) > 1) throw Error('A planet of the check is not for the card.');
        all.set(new Float32Array(engine.memory.buffer, prepared, K.PREPARED), K.PREPARED * i);
      });
      const prep = room('prep', 4 * K.PREPARED * n, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
        work = room('trace', 4 * L.STRIDE * n, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
        out = room('out', 4 * K.SOLVED * n, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
        read = room('traceRead', 4 * L.STRIDE * n, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      device.queue.writeBuffer(prep, 0, all);
      const group = device.createBindGroup({
        layout: layoutGroup,
        entries: [params, tableBuffer, prep, work, out].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      for (let pass = 0; pass < corrections; pass++) {
        device.queue.writeBuffer(params, 0, Uint32Array.of(n, pass === 0 ? 1 : 0, 0, 0));
        const encoder = device.createCommandEncoder(),
          compute = encoder.beginComputePass();
        compute.setPipeline(pipeline);
        compute.setBindGroup(0, group);
        compute.dispatchWorkgroups(Math.ceil(n / 16));
        compute.end();
        if (pass === corrections - 1) encoder.copyBufferToBuffer(work, 0, read, 0, 4 * L.STRIDE * n);
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      await read.mapAsync(GPUMapMode.READ, 0, 4 * L.STRIDE * n);
      const numbers = new Float32Array(read.getMappedRange(0, 4 * L.STRIDE * n).slice(0));
      read.unmap();
      return numbers;
    },
  };
}
