// The sampler of engine/src/physics.rs on the graphics card (WebGPU): the same draws, star by star.
//
// A draw is a function of its number: three 64-bit words of SplitMix64 give its six uniform numbers. The shader makes
// the same words with 32-bit halves, so draw j of star s is the same planet here and in the WebAssembly engine. What
// differs is the last digits: the card works in single precision with its own logarithm, exponential, sine and
// cosine. A draw at the very edge of a bound can therefore fall on the other side, and sums carry about seven digits.
//
// The stars themselves (six truncated normals each, in double precision) and what a planet needs of its star stay
// with the engine (``hosts`` and ``starTable``); the card receives twelve numbers per star. Each thread of the card
// takes one star and loops over its draws, so that it can sum their weights and, for several planets, pick the four
// interiors that stand for the star, as system-posterior.mjs does.
import { SEED } from './engine.mjs';

const MASK = (1n << 64n) - 1n,
  GOLD = 0x9e3779b97f4a7c15n,
  f = Math.fround;
export const GPU_PICKS = 4, // interiors kept per star and planet, as tuplesPerStar of system-posterior.mjs
  MAX_DRAWS = 128,
  MAX_PLANETS = 8; // planets in one pass; more go through in groups
const SYSTEM_WORDS = 2 + GPU_PICKS * 8, // sum, positive draws, then id and seven coordinates per pick
  HEAD_WORDS = 5, // one planet: sum, sum of squares, draws inside the bounds, positive draws, retained rows
  ROW_WORDS = 9; // per draw: room for its id and for the eight numbers of its row
const NONE = 0xffffffff;

function mix64(z) {
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK;
  return z ^ (z >> 31n);
}
const halves = (x) => [Number(x & 0xffffffffn), Number((x >> 32n) & 0xffffffffn)];
// A single-precision number as the shader must read it.
const lit = (x) => {
  const v = f(x);
  return (Number.isInteger(v) && Math.abs(v) < 1e15 ? v.toFixed(1) : v.toPrecision(9)) + 'f';
};
const word = (x) => {
  const [lo, hi] = halves(x);
  return `vec2<u32>(${lo}u, ${hi}u)`;
};

// plaNETic's constants, as in physics.rs.
const G = 6.67e-11,
  M_EARTH = 5.97e24,
  R_EARTH = 6.3782e6,
  K_B = 1.380649e-23,
  AMU = 1.6605390666e-27,
  OUR_EARTH_RADIUS = 6.371e6;

// The experts of the radius model, packed for the card and written out as shader code, one function per expert with
// its sizes and its places in the buffers as constants (the card's compiler unrolls loops whose length it knows).
// ``floats`` holds the small numbers (shares, condensation fit, route edges). ``vectors`` holds biases by fours.
// ``matrices`` holds the weights as 4 x 4 blocks, four outputs by four inputs: the card multiplies a block by four
// activations at once, which costs it one read where four separate weights cost four. Sizes are filled up to
// multiples of four with zeros. Within a block the four products of an output are added before they join its sum, so
// a radius differs from the engine's in the seventh digit, as it does anyway for the functions of the card.
function packModel(manifest, weights) {
  const floats = [...manifest.share, ...manifest.radiusFeatures.condensation],
    vectors = [],
    matrices = [],
    meta = [],
    routes = [manifest.primary, manifest.fallback];
  routes.forEach((route) => {
    meta.push(route.edges.length, floats.length, 0);
    floats.push(...route.edges);
  });
  routes.forEach((route, r) => {
    meta[3 * r + 2] = meta.length;
    meta.push(...route.members);
  });
  const fours = (n) => Math.ceil(n / 4);
  // Only the experts that the two routes of the posterior use are written out.
  const used = [...new Set(routes.flatMap((route) => route.members))].sort((x, y) => x - y);
  const code = used.map((e) => {
    const m = manifest.members[e],
      theta = weights.subarray(m.offset, m.offset + m.count),
      n = m.pick.length,
      cond = m.activation !== 'alg',
      axis = cond ? Number(m.activation.slice(4)) : -1;
    if (m.sizes.length > 5 || Math.max(...m.sizes) > 64 || m.sizes[0] !== n || m.sizes.at(-1) !== 1)
      throw Error('Unsupported expert shape');
    let p = cond ? 2 * n + 2 : 0;
    const input = (j) =>
      j >= n
        ? '0.0f'
        : cond
          ? `(((*x)[${m.pick[j]}] - ${lit(theta[j])}) / ${lit(theta[n + j])})`
          : `(*x)[${m.pick[j]}]`;
    // The activations of a layer are named, so the card keeps them in registers, and the sum over the inputs of
    // a group of four outputs is written out in full. Only the groups of outputs are a loop: written out too, the
    // code runs a third faster on a large card but takes the card's compiler half a minute.
    const lines = [`fn expert${e}(x: ptr<function, array<f32, 22>>) -> f32 {`];
    let from = Array.from({ length: fours(n) }, (_, c) => `a0_${c}`);
    from.forEach((name, c) =>
      lines.push(`  let ${name} = vec4<f32>(${[0, 1, 2, 3].map((j) => input(4 * c + j)).join(', ')});`),
    );
    if (cond) lines.push(`  let t = ${input(axis)};`);
    for (let l = 0; l + 1 < m.sizes.length; l++) {
      const nin = m.sizes[l],
        nout = m.sizes[l + 1],
        C = fours(nin),
        K = fours(nout),
        parts = [];
      for (let part = 0; part < (cond ? 2 : 1); part++) {
        parts.push({ bias: vectors.length / 4, block: matrices.length / 16 });
        for (let k = 0; k < K; k++) {
          for (let r = 0; r < 4; r++) vectors.push(4 * k + r < nout ? theta[p + nin * nout + 4 * k + r] : 0);
          for (let c = 0; c < C; c++)
            for (let j = 0; j < 4; j++)
              for (let r = 0; r < 4; r++) {
                const i = 4 * c + j,
                  o = 4 * k + r;
                matrices.push(i < nin && o < nout ? theta[p + i * nout + o] : 0);
              }
        }
        p += (nin + 1) * nout;
      }
      const sum = (part) =>
        `V.v[${part.bias}u + k]` +
        from.map((name, c) => ` + W.m[${part.block + c}u + k * ${C}u] * ${name}`).join('');
      const acc = cond ? `(${sum(parts[0])}) + t * (${sum(parts[1])})` : sum(parts[0]);
      const to = Array.from({ length: K }, (_, k) => `a${l + 1}_${k}`);
      lines.push(`  var o${l + 1}: array<vec4<f32>, ${K}>;`, `  for (var k = 0u; k < ${K}u; k++) {`);
      if (nout === 1) lines.push(`    o${l + 1}[k] = ${acc};`, '  }');
      else
        lines.push(
          `    let v = ${acc};`,
          `    o${l + 1}[k] = 0.5f * v * (1.0f + 0.8f * v / sqrt(1.0f + 0.64f * v * v));`,
          '  }',
        );
      to.forEach((name, k) => lines.push(`  let ${name} = o${l + 1}[${k}];`));
      from = to;
    }
    const [center, spread] = cond ? [theta[2 * n], theta[2 * n + 1]] : [0, 1];
    lines.push(`  return ${from[0]}.x * ${lit(spread)} + ${lit(center)};`, '}');
    if (p !== theta.length) throw Error('Unexpected expert weights');
    return lines.join('\n');
  });
  code.push(
    'fn log_radius(e: u32, x: ptr<function, array<f32, 22>>) -> f32 {',
    '  switch (e) {',
    ...used.map((e) => `    case ${e}u: { return expert${e}(x); }`),
    '    default: { return 0.0f; }',
    '  }',
    '}',
  );
  return {
    floats: Float32Array.from(floats),
    vectors: Float32Array.from(vectors),
    matrices: Float32Array.from(matrices),
    meta: Uint32Array.from(meta),
    code: code.join('\n'),
    blocks: matrices.length / 16,
    fours: vectors.length / 4,
  };
}

function shader(model) {
  const bond = (G * M_EARTH * AMU) / (K_B * R_EARTH),
    scale = OUR_EARTH_RADIUS / R_EARTH,
    molarA = f(f(1 / f(18.01528)) - f(1 / f(2.23)));
  return /* wgsl */ `
struct Planet {
  seed: vec2<u32>,   // the stream of the draws
  pick: vec2<u32>,   // the stream of the picks among the draws of a star
  first: u32,        // the number of the first star of the table
  draws: u32,
  stride: u32,
  cuts: u32,         // guide cuts of the proposal: 0 or 3
  mass: f32,
  mass_sigma: f32,
  orbit_sigma: f32,
  depth: f32,        // the measured transit depth
  error: f32,
  limit: f32,        // weights below it are thinned (one planet)
  table: u32,        // where its proposal begins in T
  stars: u32,        // where its stars begin in S
}
struct Pass {
  offset: u32,       // the first star of this pass, in the tables
  count: u32,        // stars in this pass
  planets: u32,
  unused: u32,
  planet: array<Planet, ${MAX_PLANETS}>,
}
@group(0) @binding(0) var<uniform> U: Pass;
// The planet of this thread: a pass has a row of threads for each planet (the second coordinate of a thread).
var<private> P: Planet;
@group(0) @binding(1) var<storage, read> F: array<f32>;       // the radius model
@group(0) @binding(2) var<storage, read> M: array<u32>;       // its shapes
@group(0) @binding(3) var<storage, read> T: array<f32>;       // the proposal tables, planet after planet
@group(0) @binding(4) var<storage, read> S: array<f32>;       // twelve numbers per star, planet after planet
@group(0) @binding(5) var<storage, read_write> O: array<u32>;
struct Blocks { m: array<mat4x4<f32>, ${model.blocks}> }
struct Fours { v: array<vec4<f32>, ${model.fours}> }
@group(0) @binding(6) var<storage, read> W: Blocks;  // its weights, four outputs by four inputs
@group(0) @binding(7) var<storage, read> V: Fours;   // its biases by fours

const GOLD = ${word(GOLD)};
const GOLD2 = ${word((2n * GOLD) & MASK)};
const C1 = ${word(0xbf58476d1ce4e5b9n)};
const C2 = ${word(0x94d049bb133111ebn)};

// 64-bit integers as (low, high) halves.
fn mul32(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  return vec2<u32>((p00 & 0xffffu) | (mid << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let low = mul32(a.x, b.x);
  return vec2<u32>(low.x, low.y + a.x * b.y + a.y * b.x);
}
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let low = a.x + b.x;
  return vec2<u32>(low, a.y + b.y + select(0u, 1u, low < a.x));
}
fn shr64(a: vec2<u32>, n: u32) -> vec2<u32> {
  return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}
fn mix64(v: vec2<u32>) -> vec2<u32> {
  var z = mul64(v ^ shr64(v, 30u), C1);
  z = mul64(z ^ shr64(z, 27u), C2);
  return z ^ shr64(z, 31u);
}
fn upper(w: vec2<u32>) -> u32 { return w.y >> 8u; }
fn lower(w: vec2<u32>) -> u32 { return ((w.x >> 16u) | (w.y << 16u)) & 0xffffffu; }
fn uniform24(field: u32) -> f32 { return f32(field) * 5.9604645e-8f + 2.9802322e-8f; }

const LN10 = 2.3025851f;
const INV_LN10 = 0.4342944819f;
fn log10f(x: f32) -> f32 { return log(x) * INV_LN10; }

// The experts of the radius model on the features of a draw (model.rs), written by packModel.
${model.code}

struct Draw {
  inside: bool,    // passed the physical bounds of the draw itself
  kept: bool,      // has a weight
  w: f32, core: f32, mantle: f32, water: f32, log_gas: f32, mass: f32, radius: f32, teq: f32,
  coin: f32,
}

// Draw j of the star at row row of the table, star number s (physical_draw and sample_batch of physics.rs).
fn planet(row: u32, s: u32, j: u32) -> Draw {
  var d: Draw;
  d.inside = false; d.kept = false; d.w = 0.0f;
  let k = P.stars + row * 12u;
  let mass_scale = S[k]; let si_fe = S[k + 1u]; let ratio = S[k + 2u];
  let a0 = S[k + 3u]; let b1 = S[k + 4u]; let b2 = S[k + 5u]; let c1 = S[k + 6u]; let c2 = S[k + 7u];
  let teq0 = S[k + 8u]; let hill0 = S[k + 9u]; let depth0 = S[k + 10u];
  let share = ratio / (1.0f + ratio);
  let bound = 1.001f / (si_fe * (60.0838f + 40.3044f * ratio));
  let base_guide = 0.5f * log(P.depth / depth0);

  let q = add64(P.seed, mul64(vec2<u32>((s * P.stride + j) * 4u + 1u, 0u), GOLD));
  let w0 = mix64(q);
  let w1 = mix64(add64(q, GOLD));
  let w2 = mix64(add64(q, GOLD2));
  d.coin = uniform24(((w0.x & 0xffffu) << 8u) | (w1.x & 0xffu));
  let iron = 0.81f + 0.19f * uniform24(lower(w1));
  let mu_core = 32.065f + 23.78f * iron;
  let max_core = (bound * mu_core) / (bound * mu_core + iron);
  let core_u = uniform24(lower(w0)) * max_core;
  let norm = sqrt(-2.0f * log(uniform24(upper(w1))));
  let angle = 6.2831855f * uniform24(upper(w2));
  let mass = (P.mass + P.mass_sigma * (norm * cos(angle))) * mass_scale;
  if (!(mass > 0.5f && mass < 30.0f)) { return d; }
  let xq = P.orbit_sigma * (norm * sin(angle));
  let teq = teq0 * ((1.0f - xq / 3.0f) + xq * xq * (${lit(2 / 9)} - ${lit(14 / 81)} * xq));
  var uw = uniform24(upper(w0));
  var ug = uniform24(lower(w2));
  var jac = 1.0f;
  {
    // The proposal of proposal.rs: a curve for water chosen by the guide, a curve for gas chosen by water.
    let guide = base_guide - 0.27f * log(mass) + 0.22f * core_u;
    var band = 0u;
    for (var c = 0u; c < P.cuts; c++) { if (guide >= T[P.table + 2u + c]) { band = c + 1u; } }
    let curves = P.table + 2u + P.cuts;
    let first = curves + band * 9u * 65u;
    let tw = 64.0f * uw;
    let kw = min(u32(tw), 63u);
    let dw = T[first + kw + 1u] - T[first + kw];
    let second = first + (1u + min(u32(uw * 8.0f), 7u)) * 65u;
    let tg = 64.0f * ug;
    let kg = min(u32(tg), 63u);
    let dg = T[second + kg + 1u] - T[second + kg];
    uw = T[first + kw] + (tw - f32(kw)) * dw;
    ug = T[second + kg] + (tg - f32(kg)) * dg;
    jac = (64.0f * dw) * (64.0f * dg);
  }
  let water_share = 1.0f - sqrt(1.0f - 0.75f * uw);
  let log_gas = -6.0f + ${lit(6 - f(Math.log10(2)))} * ug;
  let gas = exp(log_gas * LN10);
  let dry = 1.0f - gas;
  let core_share = (1.0f - water_share) * core_u;
  let loading = core_share * iron / ((1.0f - water_share - core_share) * mu_core);
  let a1 = loading * (60.0838f - (1.0f + ratio) * 71.8444f + ratio * 40.3044f) - (1.0f + ratio);
  let below = 1.0f - a1 * si_fe;
  if (!(abs(below) > 1e-30f)) { return d; }
  let silica = (1.0f + loading * 71.8444f) * si_fe / below;
  let mg = ratio * silica;
  let oxide = 1.0f - silica - mg;
  if (!(silica >= 0.0f && silica <= 1.0f && mg >= 0.0f && mg <= 1.0f && oxide >= 0.0f && oxide <= 1.0f)) { return d; }
  let core = core_share * dry;
  let water = water_share * dry;
  let env = water + gas;
  let z = water / env;
  if (!(z > 0.0f)) { return d; }
  let solid = mass * dry;
  let m_gas = mass * gas;
  let lum = solid * (b2 * solid + b1) + a0 + m_gas * (c2 * m_gas + c1);
  if (!(lum > 0.0f && teq > 0.0f)) { return d; }
  d.inside = true;

  var x: array<f32, 22>;
  x[0] = log(mass);
  x[1] = core;
  x[2] = z;
  x[3] = log10f(env);
  x[4] = teq * 0.001f;
  x[5] = log10f(lum) + 3.5250448f;
  x[6] = 1.0f - iron;
  x[7] = silica;
  x[8] = mg;
  x[9] = log_gas;
  x[12] = log10f(mass * (1.0f - env));
  x[13] = log10f(teq);
  x[14] = -log10f(z / 18.015f + (1.0f - z) / 2.23f);
  x[15] = select(0.0f, 1.0f, teq > 397.0f);
  x[16] = clamp((teq - 397.0f) / 3.0f, -1.0f, 1.0f);
  x[17] = mass;
  let lz = max(log_gas - x[3], -6.0f);
  let tc = F[2] + F[3] * lz + F[4] * lz * lz + F[5] * lz * lz * lz + F[6] * x[5] + F[7] * x[0] + F[8] * log_gas
    + F[9] * lz * x[5] + F[10] * lz * x[0] + F[11] * core;
  x[20] = select(0.0f, 1.0f, teq > tc);
  x[21] = clamp((teq - tc) / 20.0f, -1.0f, 1.0f);

  // The expert for this stellar Mg/Si share and this temperature (Model::radius).
  let route = select(0u, 3u, share < F[0] || share >= F[1]);
  let edges = M[route];
  var index = 0u;
  for (var c = 0u; c < edges; c++) { if (x[4] * 1000.0f >= F[M[route + 1u] + c]) { index = c + 1u; } }
  let radius = exp(log_radius(M[M[route + 2u] + index], &x)) * ${lit(scale)};

  let molar = (z / 18.01528f) / (z * ${lit(molarA)} + ${lit(1 / f(2.23))});
  let gamma = ${lit(5 / 3)} + molar * ${lit(f(8 / 6) - f(5 / 3))};
  let mu = 2.23f + molar * ${lit(f(18.01528) - f(2.23))};
  let wide = 1.0f + xq;
  if (!(radius > 0.0f && radius * radius * radius < hill0 * mass * (wide * wide)
        && radius * gamma * teq < ${lit(bond)} * (gamma - 1.0f) * mass * mu)) { return d; }
  let dev = (depth0 * radius * radius - P.depth) / P.error;
  if (!(dev * dev < 170.0f)) { return d; }
  let w = exp(-0.5f * dev * dev) * (max_core * jac);
  if (!(w > 0.0f && w < 3.0e38f)) { return d; }
  d.kept = true;
  d.w = w; d.core = core; d.mantle = dry - core - water; d.water = water; d.log_gas = log_gas;
  d.mass = mass; d.radius = radius; d.teq = teq;
  return d;
}

fn store(at: u32, id: u32, d: Draw) -> u32 {
  O[at] = id;
  O[at + 1u] = bitcast<u32>(d.core); O[at + 2u] = bitcast<u32>(d.mantle); O[at + 3u] = bitcast<u32>(d.water);
  O[at + 4u] = bitcast<u32>(d.log_gas); O[at + 5u] = bitcast<u32>(d.mass); O[at + 6u] = bitcast<u32>(d.radius);
  O[at + 7u] = bitcast<u32>(d.teq);
  return at + 8u;
}

// Several planets: the sum of the weights of the star's draws and four interiors picked among them by weight.
@compute @workgroup_size(64)
fn system(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= U.count || gid.y >= U.planets) { return; }
  P = U.planet[gid.y];
  let row = U.offset + gid.x;
  let s = P.first + row;
  var out = (gid.y * U.count + gid.x) * ${SYSTEM_WORDS}u;
  var weights: array<f32, ${MAX_DRAWS}>;
  var sum = 0.0f;
  var positive = 0u;
  var last = 0u;
  if (S[P.stars + row * 12u + 11u] > 0.5f) {
    for (var j = 0u; j < P.draws; j++) {
      let d = planet(row, s, j);
      weights[j] = d.w;
      if (d.kept) { sum += d.w; positive++; last = j; }
    }
  }
  O[out] = bitcast<u32>(sum);
  O[out + 1u] = positive;
  out += 2u;
  for (var slot = 0u; slot < ${GPU_PICKS}u; slot++) {
    if (positive == 0u) {
      for (var c = 0u; c < 8u; c++) { O[out + c] = 0u; }
      O[out] = ${NONE}u;
      out += 8u;
      continue;
    }
    let u = uniform24(upper(mix64(P.pick ^ mul64(vec2<u32>(s * ${GPU_PICKS}u + slot, 0u), GOLD))));
    let aim = u * sum;
    var below = 0.0f;
    var chosen = last;
    for (var j = 0u; j < P.draws; j++) {
      if (weights[j] > 0.0f) {
        below += weights[j];
        if (below >= aim) { chosen = j; break; }
      }
    }
    out = store(out, s * P.draws + chosen, planet(row, s, chosen));
  }
}

// One planet: the star's sums, then the ids of the draws that survive the thinning, then their rows, each in a row.
@compute @workgroup_size(64)
fn single(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= U.count || gid.y >= U.planets) { return; }
  P = U.planet[gid.y];
  let row = U.offset + gid.x;
  let s = P.first + row;
  let out = (gid.y * U.count + gid.x) * (${HEAD_WORDS}u + P.draws * ${ROW_WORDS}u);
  let ids = out + ${HEAD_WORDS}u;
  let rows = ids + P.draws;
  var sum = 0.0f;
  var squares = 0.0f;
  var inside = 0u;
  var positive = 0u;
  var retained = 0u;
  if (S[P.stars + row * 12u + 11u] > 0.5f) {
    for (var j = 0u; j < P.draws; j++) {
      let d = planet(row, s, j);
      if (d.inside) { inside++; }
      if (!d.kept) { continue; }
      sum += d.w;
      squares += d.w * d.w;
      positive++;
      if (d.w >= P.limit * d.coin) {
        O[ids + retained] = s * P.draws + j;
        let at = rows + retained * 8u;
        O[at] = bitcast<u32>(max(d.w, P.limit));
        O[at + 1u] = bitcast<u32>(d.core); O[at + 2u] = bitcast<u32>(d.mantle); O[at + 3u] = bitcast<u32>(d.water);
        O[at + 4u] = bitcast<u32>(d.log_gas); O[at + 5u] = bitcast<u32>(d.mass); O[at + 6u] = bitcast<u32>(d.radius);
        O[at + 7u] = bitcast<u32>(d.teq);
        retained++;
      }
    }
  }
  O[out] = bitcast<u32>(sum);
  O[out + 1u] = bitcast<u32>(squares);
  O[out + 2u] = inside;
  O[out + 3u] = positive;
  O[out + 4u] = retained;
}
`;
}

const PLANET_BYTES = 64,
  PARAM_BYTES = 16 + MAX_PLANETS * PLANET_BYTES;

// An adapter that computes on the processor (SwiftShader, llvmpipe): slower than the page's own workers.
export function softwareAdapter(adapter) {
  const info = adapter.info ?? {};
  return !!(
    info.isFallbackAdapter ??
    adapter.isFallbackAdapter ??
    /swiftshader|llvmpipe|lavapipe|software/i.test([info.vendor, info.architecture, info.device, info.description].join(' '))
  );
}

export async function openGpuSampler(manifest, weights, { powerPreference = 'high-performance' } = {}) {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return { unavailable: 'This browser has no WebGPU.' };
  let adapter;
  try {
    adapter = await gpu.requestAdapter({ powerPreference });
  } catch (error) {
    return { unavailable: error.message || 'No graphics adapter.' };
  }
  if (!adapter) return { unavailable: 'WebGPU found no graphics adapter.' };
  if (softwareAdapter(adapter)) return { unavailable: 'WebGPU offers only a software adapter here.' };
  let device;
  try {
    device = await adapter.requestDevice();
  } catch (error) {
    return { unavailable: error.message || 'The graphics device could not be opened.' };
  }
  const model = packModel(manifest, weights),
    code = shader(model),
    module = device.createShaderModule({ code });
  const messages = (await module.getCompilationInfo?.())?.messages ?? [];
  const failed = messages.find((m) => m.type === 'error');
  if (failed) {
    device.destroy();
    return { unavailable: 'The sampler does not compile on this graphics card: ' + failed.message };
  }
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ...[1, 2, 3, 4, 6, 7].map((binding) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'read-only-storage' },
      })),
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  let pipelines;
  try {
    const [system, single] = await Promise.all(
      ['system', 'single'].map((entryPoint) =>
        device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } }),
      ),
    );
    pipelines = { system, single };
  } catch (error) {
    device.destroy();
    return { unavailable: 'The sampler does not compile on this graphics card: ' + error.message };
  }
  const fixed = (array, usage = GPUBufferUsage.STORAGE) => {
    const buffer = device.createBuffer({ size: Math.max(16, array.byteLength), usage, mappedAtCreation: true });
    new array.constructor(buffer.getMappedRange()).set(array);
    buffer.unmap();
    return buffer;
  };
  const floats = fixed(model.floats),
    matrices = fixed(model.matrices),
    vectors = fixed(model.vectors),
    meta = fixed(model.meta),
    params = device.createBuffer({ size: PARAM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  // Buffers that grow with the largest run so far.
  const grown = {};
  function room(name, bytes, usage) {
    const have = grown[name];
    if (have && have.size >= bytes) return have;
    have?.destroy();
    return (grown[name] = device.createBuffer({ size: Math.ceil(Math.max(bytes, 1024) / 1024) * 1024, usage }));
  }
  let lost = null;
  device.lost.then((event) => (lost = event?.message || 'The graphics device was lost.'));
  const info = adapter.info ?? {};
  const name = [info.vendor, info.architecture || info.device, info.description].filter(Boolean).join(' · ');
  const timings = []; // [kind, draws, milliseconds] of the last waits, for measurements
  // Where the time of the last block went, in milliseconds: the tables made by the engine, the card with the waits
  // for it (and how many), and the reading of its answer.
  const spent = { tables: 0, card: 0, waits: 0, read: 0 };
  const note = (entry) => {
    timings.push(entry);
    spent.waits++;
    if (timings.length > 256) timings.splice(0, 128);
  };
  // How many draws the card is given before the page waits for it. However few the stars, a pass takes as long as one
  // thread of the card needs for the draws of its star (3 ms on an RTX 5090, 11 ms on an Apple M1; an empty round trip
  // to the card takes 0.5 to 2 ms). The passes of a run are sent together when they fit in a frame, and in pieces of
  // about a frame when they do not: the card paints the page too, and a second of sampling sent at once holds the
  // page's own pictures back (on the M1, ten times longer than the same work in pieces).
  let batch = 1 << 18;
  const FLOOR = 24, // milliseconds: a wait this short says only that the piece was small
    SLICE = 16;

  // ``parts``: one table of stars, one proposal and the numbers of one planet each, all for the same stars. Up to
  // MAX_PLANETS of them go through the card in one pass, a row of threads for each: passes run one after the other,
  // and three planets in three passes took three times the least time of a pass whatever the number of stars.
  // ``take(words, numbers, part)`` reads what the shader wrote for a part (``words`` per star, as integers and as
  // single-precision numbers) and its results are returned; null when ``alive`` says the run is no longer wanted.
  async function compute(kind, parts, words, take, { alive = () => true, pace = true } = {}) {
    const began = performance.now();
    spent.waits = 0;
    const stars = parts[0].table.length / 12,
      total = parts.length * stars,
      most = Math.min(parts.length, MAX_PLANETS);
    if (parts.some((part) => part.table.length !== 12 * stars)) throw Error('The planets of a run share their stars.');
    const starBuffer = room('stars', most * stars * 48, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      tableBuffer = room(
        'proposal',
        parts.reduce((n, part) => n + part.proposal.byteLength, 0),
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      ),
      out = room('out', most * stars * words * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      read = room('read', total * words * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const group = device.createBindGroup({
      layout,
      entries: [params, floats, meta, tableBuffer, starBuffer, out, matrices, vectors].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    const bytes = new ArrayBuffer(PARAM_BYTES),
      view = new DataView(bytes);
    let pending = 0; // draws sent since the last wait
    const settle = async () => {
      const tic = performance.now();
      await device.queue.onSubmittedWorkDone();
      const ms = performance.now() - tic;
      note([kind, pending, +ms.toFixed(2)]);
      // A short wait says the piece was small: the next is four times larger. A longer one gives the card's speed.
      if (ms < FLOOR) batch = Math.min(2 ** 30, batch * 4);
      else batch = Math.max(1 << 14, Math.round((pending * SLICE) / ms));
      pending = 0;
    };
    for (let from = 0; from < parts.length; from += MAX_PLANETS) {
      const together = parts.slice(from, from + MAX_PLANETS);
      // The queue keeps the order of writes and passes: a pass sees the stars and the numbers written before it.
      let at = 0, // numbers of the proposals before this planet's
        draws = 0; // draws of one star over the planets of the pass
      together.forEach(({ table, proposal, fields }, p) => {
        device.queue.writeBuffer(starBuffer, p * stars * 48, table);
        device.queue.writeBuffer(tableBuffer, at * 4, proposal);
        const base = 16 + p * PLANET_BYTES;
        [...fields.seed, ...fields.pick, fields.first, fields.draws, (fields.draws + 15) & ~15, proposal[1]].forEach(
          (v, i) => view.setUint32(base + 4 * i, v, true),
        );
        [fields.mass, fields.massSigma, fields.orbitSigma, fields.depth, fields.error, proposal[0]].forEach((v, i) =>
          view.setFloat32(base + 32 + 4 * i, v, true),
        );
        view.setUint32(base + 56, at, true);
        view.setUint32(base + 60, p * stars * 12, true);
        at += proposal.length;
        draws += fields.draws;
      });
      view.setUint32(8, together.length, true);
      let done = 0;
      while (done < stars) {
        if (lost) throw Error(lost);
        const count = Math.min(stars - done, Math.max(64, 64 * Math.ceil((batch - pending) / draws / 64)));
        view.setUint32(0, done, true);
        view.setUint32(4, count, true);
        device.queue.writeBuffer(params, 0, bytes);
        const encoder = device.createCommandEncoder(),
          pass = encoder.beginComputePass();
        pass.setPipeline(pipelines[kind]);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(count / 64), together.length);
        pass.end();
        // Each pass writes from the start of ``out``, planet after planet; its stars are copied to their place for
        // reading, where every planet has all its stars in a row.
        together.forEach((_, p) =>
          encoder.copyBufferToBuffer(
            out,
            p * count * words * 4,
            read,
            ((from + p) * stars + done) * words * 4,
            count * words * 4,
          ),
        );
        device.queue.submit([encoder.finish()]);
        done += count;
        pending += count * draws;
        if (pace && pending >= batch) {
          await settle();
          if (!alive()) return null;
        }
      }
    }
    if (lost) throw Error(lost);
    const tic = performance.now();
    await read.mapAsync(GPUMapMode.READ, 0, total * words * 4);
    const ms = performance.now() - tic;
    if (pending) {
      note([kind, pending, +ms.toFixed(2)]);
      if (ms < FLOOR) batch = Math.min(2 ** 30, batch * 4);
    } else spent.waits++;
    spent.card = performance.now() - began;
    // The answer is read where the card mapped it: ``take`` copies what it keeps before the buffer is given back.
    const mapped = read.getMappedRange(0, total * words * 4);
    try {
      let at = 0;
      return parts.map((part, index) => {
        const count = stars * words,
          result = take(new Uint32Array(mapped, at, count), new Float32Array(mapped, at, count), index);
        at += count * 4;
        return result;
      });
    } finally {
      read.unmap();
      spent.read = performance.now() - began - spent.card;
    }
  }

  function streams(seed, key) {
    return {
      // planet_stream of physics.rs, and the stream of conditionalUniform of system-posterior.mjs
      seed: halves(key === null ? (seed + GOLD) & MASK : mix64(seed ^ mix64(key ^ 0x53595354454d504cn))),
      pick: halves(key === null ? 0n : (seed ^ mix64(key) ^ 0xc4e1106b7549b931n) & MASK),
    };
  }

  return {
    name: name || 'graphics card',
    info,
    timings,
    spent,
    get lost() {
      return lost;
    },
    close: () => device.destroy(),
    // As drawSystemBlock of system-posterior.mjs, for all the stars at once.
    async systemBlock(engine, members, first, stars, { seed = SEED, draws = MAX_DRAWS, alive, pace } = {}) {
      if (draws > MAX_DRAWS) throw Error('Too many draws per star for the graphics card.');
      const tic = performance.now(),
        hosts = engine.hosts(members[0].obs, first, stars, seed),
        logWeights = new Float64Array(stars),
        planets = {},
        tables = members.map((p) => engine.starTable(p.obs, hosts));
      spent.tables = performance.now() - tic;
      const answers = await compute(
        'system',
        members.map((p, m) => ({
          table: tables[m],
          proposal: p.proposal,
          fields: {
            ...streams(seed, p.stream),
            first,
            draws,
            mass: p.obs[25],
            massSigma: p.obs[26],
            orbitSigma: p.obs[27],
            depth: p.obs[28],
            error: p.obs[29],
          },
        })),
        SYSTEM_WORDS,
        (words, numbers, m) => {
          const ids = new Uint32Array(stars * GPU_PICKS),
            values = new Float32Array(stars * GPU_PICKS * 7);
          for (let i = 0; i < stars; i++) {
            const at = i * SYSTEM_WORDS,
              sum = numbers[at];
            if (!sum) {
              logWeights[i] = -Infinity;
              continue;
            }
            logWeights[i] += Math.log(sum / draws);
            for (let k = 0; k < GPU_PICKS; k++) {
              const from = at + 2 + 8 * k,
                row = i * GPU_PICKS + k;
              ids[row] = words[from];
              for (let v = 0; v < 7; v++) values[row * 7 + v] = numbers[from + 1 + v];
            }
          }
          planets[members[m].key] = { ids, values };
          return true;
        },
        { alive, pace },
      );
      if (!answers) return null;
      return { first, stars, hosts, logWeights, planets };
    },
    // One planet: the retained rows of stars first … first + stars − 1 and the sums of each star, as the engine's
    // ``sample`` gives them for a block.
    async singleBlock(engine, obs, proposal, first, stars, { seed = SEED, draws = 41, alive, pace } = {}) {
      const hosts = engine.hosts(obs, first, stars, seed),
        table = engine.starTable(obs, hosts),
        record = HEAD_WORDS + draws * ROW_WORDS;
      const answers = await compute(
        'single',
        [
          {
            table,
            proposal,
            fields: {
              ...streams(seed, null),
              first,
              draws,
              mass: obs[25],
              massSigma: obs[26],
              orbitSigma: obs[27],
              depth: obs[28],
              error: obs[29],
            },
          },
        ],
        record,
        (words, numbers) => {
          let count = 0;
          for (let i = 0; i < stars; i++) count += words[i * record + 4];
          const rows = new Float32Array(count * 8),
            ids = new Uint32Array(count),
            // per star: sum of weights, sum of their squares, draws inside the bounds, positive draws, retained rows
            sums = new Float64Array(stars * 5);
          let at = 0;
          for (let i = 0; i < stars; i++) {
            const head = i * record,
              n = words[head + 4],
              from = head + HEAD_WORDS;
            sums[5 * i] = numbers[head];
            sums[5 * i + 1] = numbers[head + 1];
            sums[5 * i + 2] = words[head + 2];
            sums[5 * i + 3] = words[head + 3];
            sums[5 * i + 4] = n;
            if (!n) continue;
            ids.set(words.subarray(from, from + n), at);
            rows.set(numbers.subarray(from + draws, from + draws + 8 * n), 8 * at);
            at += n;
          }
          return { first, stars, rows, ids, sums };
        },
        { alive, pace },
      );
      return answers && answers[0];
    },
  };
}
