// Select physical planets from *all* retained posterior draws satisfying the brush.
// Small populations use their original weights. Large populations use deterministic
// systematic resampling in the original star/draw order, irrespective of worker count.
// Progressive calls preserve each previous location and add one complementary draw in each
// preceding stratum on doubling. Only the added block is returned until the exact census.
import { Posterior, contains } from './posterior.mjs';

const localPosteriors = new WeakMap();
// Geometry keys travel once per refinement request, independent of worker completion order.
function selectionKey(filters, brush) {
  return filters.length || brush
    ? JSON.stringify([filters, brush], (_, v) =>
        typeof v === 'number' && !Number.isFinite(v) ? String(v) : v,
      )
    : '';
}

export function profileMeasures(data, segments, filters, brush) {
  if (!filters.length && !brush) return { mask: null, segments };
  const mask = new Uint8Array(data.n);
  const selected = segments.map(({ first, offset, count }) => {
    let weight = 0,
      included = 0;
    for (let i = offset; i < offset + count; i++) {
      if (
        !filters.some((f) => contains(f.area, data.columns, i, data.peers, data.host) === f.exclude) &&
        (!brush || contains(brush, data.columns, i, data.peers, data.host))
      ) {
        mask[i] = 1;
        weight += data.weights[i];
        included++;
      }
    }
    return { first, offset, count: included, weight };
  });
  return { mask, segments: selected };
}

// One reproducible fractional shift per original stratum. For a refinement with K old
// draws in each original stratum, its old lattice has fractional shift frac(K * u).
// Adding an equal lattice a half-step away interlaces both into 2K uniform strata.
const DEFAULT_SEED = 0x50463135;
function stratumShift(stratum, seed) {
  let x = (stratum + seed) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x21f0aaad);
  x = Math.imul(x ^ (x >>> 15), 0x735a2d97);
  return (((x ^ (x >>> 15)) >>> 0) + 0.5) / 0x100000000;
}

function refinementGrid(limit, exact, options) {
  if (!options) return null;
  const { previous = 0, base = 512, seed = DEFAULT_SEED } = options;
  if (
    !Number.isSafeInteger(base) ||
    base < 1 ||
    !Number.isSafeInteger(previous) ||
    previous < 0 ||
    previous >= limit ||
    !Number.isInteger(seed) ||
    seed < 0 ||
    seed > 0xffffffff
  ) {
    throw new RangeError('Invalid progressive profile sampling settings.');
  }
  if (exact) return null;
  const perBase = (limit - previous) / base;
  if (
    (previous === 0 && limit !== base) ||
    (previous !== 0 && limit !== 2 * previous) ||
    !Number.isInteger(Math.log2(perBase)) ||
    perBase < 1
  ) {
    throw new RangeError('A progressive profile budget starts at base and doubles on each pass.');
  }
  const offsets = Float64Array.from({ length: base }, (_, i) => {
    const phase = perBase * stratumShift(i, seed) + (previous ? 0.5 : 0);
    return phase - Math.floor(phase);
  });
  return { perBase, offsets };
}
function targetWeight(i, step, grid) {
  return (i + (grid ? grid.offsets[Math.floor(i / grid.perBase)] : 0.5)) * step;
}

function allocation(byLane, limit, options) {
  if (!Number.isSafeInteger(limit) || limit < 1)
    throw new RangeError('Profile sample limit must be a positive integer.');
  const ordered = byLane
    .flatMap((segments, lane) => segments.map((s) => ({ ...s, lane })))
    .sort((a, b) => a.first - b.first);
  const totalWeight = ordered.reduce((s, p) => s + p.weight, 0),
    count = ordered.reduce((s, p) => s + p.count, 0);
  const exact = count <= limit,
    previous = options?.previous ?? 0;
  const grid = refinementGrid(limit, exact, options);
  const draws = exact ? count : limit - previous;
  const step = draws ? totalWeight / draws : 0;
  let placed = 0,
    below = 0;
  const plans = byLane.map(() => []);
  for (const segment of ordered) {
    const start = placed,
      end = below + segment.weight;
    if (exact) placed += segment.count;
    else while (placed < draws && targetWeight(placed, step, grid) <= end) placed++;
    if (placed > start)
      plans[segment.lane].push({ first: segment.first, start, count: placed - start, below });
    below = end;
  }
  if (placed !== draws) throw Error('Incomplete weighted profile selection.');
  return { count, draws, totalWeight, exact, step, plans, grid, budget: limit, previous };
}

export function replayProfilePieces(data, ids, ranges, mask, engine, { pieces, step, exact, grid }) {
  if (!ids || ids.length !== data.n) throw Error('Missing retained draw identities for profile replay.');
  return pieces.map((piece) => {
    const { offset, count } = ranges.get(piece.first);
    const picks = [],
      weights = [];
    let cumulative = 0,
      position = piece.start;
    const stop = piece.start + piece.count;
    let target = exact ? 0 : targetWeight(position, step, grid);
    for (let i = offset; i < offset + count && position < stop; i++) {
      if (mask && !mask[i]) continue;
      const weight = data.weights[i];
      if (exact) {
        picks.push(i);
        weights.push(weight);
        position++;
      } else {
        cumulative += weight;
        const previous = position;
        while (position < stop && target <= piece.below + cumulative) {
          position++;
          if (position < stop) target = targetWeight(position, step, grid);
        }
        if (position > previous) {
          picks.push(i);
          weights.push((position - previous) * step);
        }
      }
    }
    if (position !== stop) throw Error('Retained profile sample and weights disagree.');
    const selectedIds = Uint32Array.from(picks, (i) => ids[i]),
      coordinates = new Float32Array(picks.length * 7);
    picks.forEach((i, j) => {
      for (let v = 0; v < 7; v++) coordinates[j * 7 + v] = data.columns[v][i];
    });
    return {
      first: piece.first,
      ids: selectedIds,
      inputs: engine.replay(selectedIds),
      coordinates,
      weights: Float64Array.from(weights),
    };
  });
}

function assemble(plan, pieces) {
  const n = pieces.reduce((s, p) => s + p.weights.length, 0);
  const ids = new Uint32Array(n),
    inputs = new Float32Array(n * 9),
    coordinates = new Float32Array(n * 7),
    weights = new Float64Array(n);
  let start = 0;
  for (const p of pieces.sort((a, b) => a.first - b.first)) {
    ids.set(p.ids, start);
    inputs.set(p.inputs, start * 9);
    coordinates.set(p.coordinates, start * 7);
    weights.set(p.weights, start);
    start += p.weights.length;
  }
  return {
    ids,
    inputs,
    coordinates,
    weights,
    count: plan.count,
    totalWeight: plan.totalWeight,
    exact: plan.exact,
    draws: plan.draws,
    previous: plan.previous,
    budget: plan.budget,
  };
}

export function sampleProfileRows(rawRows, ids, engine, filters, brush, limit, options, host) {
  let cached = localPosteriors.get(rawRows);
  if (!cached) {
    const data = new Posterior(rawRows, 0);
    data.host = host;
    const segment = { first: 0, offset: 0, count: data.n, weight: data.total };
    cached = { data, segment, ranges: new Map([[0, segment]]), key: null, selection: null };
    localPosteriors.set(rawRows, cached);
  }
  const { data, segment, ranges } = cached;
  const key = selectionKey(filters, brush);
  if (key && cached.key !== key) {
    cached.key = key;
    cached.selection = profileMeasures(data, [segment], filters, brush);
  }
  const { mask, segments } = key ? cached.selection : { mask: null, segments: [segment] };
  const plan = allocation([segments], limit, options);
  const pieces = replayProfilePieces(data, ids, ranges, mask, engine, {
    pieces: plan.plans[0],
    step: plan.step,
    exact: plan.exact,
    grid: plan.grid,
  });
  return assemble(plan, pieces);
}

// A system brush can originate on a companion. Use its mask on the common
// tuple indices, and replay the member currently shown in the gallery.
export function sampleSelectedProfiles(data, ids, engine, selection, limit, options) {
  const segment = { first: 0, offset: 0, count: data.n, weight: data.total };
  const eligible = { ...segment, count: selection.count, weight: selection.weight };
  const plan = allocation([[eligible]], limit, options);
  return assemble(
    plan,
    replayProfilePieces(data, ids, new Map([[0, segment]]), selection.mask, engine, {
      pieces: plan.plans[0],
      step: plan.step,
      exact: plan.exact,
      grid: plan.grid,
    }),
  );
}

export async function sampleProfileShards(lanes, filters, brush, limit, check = () => {}, options) {
  const key = selectionKey(filters, brush);
  const groups = await Promise.all(lanes.map((l) => l('profileMass', { filters, brush, key })));
  check();
  const plan = allocation(groups, limit, options);
  const fragments = await Promise.all(
    lanes.map((l, i) =>
      l('profileRows', {
        pieces: plan.plans[i],
        step: plan.step,
        exact: plan.exact,
        grid: plan.grid,
        key,
        filters,
        brush,
      }),
    ),
  );
  check();
  return assemble(plan, fragments.flat());
}
