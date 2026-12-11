// Typed boundary between the browser worker and the standalone Rust sampler.
export const STRIDE = 8;
export const SINGLE_DRAWS = 41;
export const singleBudgets = {
  explore: { target: 20000, cap: 8192, minStars: 1024 },
  refine: { target: 80000, cap: 32768, minStars: 4096 },
  atlas: { target: 771909, cap: 52710, minStars: 1024 },
};
export const SEED = 0x6a09e667f3bcc909n;
export const SCOUT_STARS = 80; // the stars of the scout that fits a planet's proposal

export async function loadAsset(path, binary = false) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw Error('Could not load ' + path);
  return binary ? response.arrayBuffer() : response.json();
}

export async function openEngine(manifest, weights, moduleBytes) {
  const loaded = await WebAssembly.instantiate(moduleBytes, {});
  const instance = loaded.instance ?? loaded;
  const w = instance.exports;
  function using(array, callback) {
    const p = w.allocate(array.byteLength);
    try {
      new Uint8Array(w.memory.buffer, p, array.byteLength).set(
        new Uint8Array(array.buffer, array.byteOffset, array.byteLength),
      );
      return callback(p);
    } finally {
      w.release(p, array.byteLength);
    }
  }
  for (const m of manifest.members) {
    if (m.activation !== 'alg' && !/^tlin\d+$/.test(m.activation))
      throw new Error('Unsupported expert activation');
    using(Uint32Array.from(m.pick), (p) =>
      using(Uint32Array.from(m.sizes), (s) =>
        using(weights.subarray(m.offset, m.offset + m.count), (b) =>
          w.add_member(
            p,
            m.pick.length,
            s,
            m.sizes.length,
            m.activation === 'alg' ? -1 : Number(m.activation.slice(4)),
            b,
            m.count,
          ),
        ),
      ),
    );
  }
  for (const [kind, route] of [manifest.primary, manifest.fallback, manifest.scout].entries()) {
    using(Float32Array.from(route.edges), (p) =>
      using(Uint32Array.from(route.members), (m) => w.set_route(kind, p, route.edges.length, m)),
    );
  }
  using(Float32Array.from(manifest.radiusFeatures.condensation), (p) =>
    w.set_physics(...manifest.share, p),
  );
  function sampled(n) {
    return {
      ids: new Uint32Array(w.memory.buffer, w.draw_ids(), n).slice(),
      rows: new Float32Array(w.memory.buffer, w.rows(), n * STRIDE).slice(),
      stats: new Float64Array(w.memory.buffer, w.stats(), 5).slice(),
    };
  }
  return {
    forward: (features, scout = false) =>
      using(Float32Array.from(features), (p) => w.forward(p, Number(scout))),
    calibrate: (obs) => using(Float64Array.from(obs), (p) => w.calibrate(p)),
    // The scout of ``calibrate`` by ranges of its SCOUT_STARS stars, so that several workers share it: four numbers
    // per supported draw. ``calibrateFrom`` fits the proposal to the rows of all ranges, in the order of the stars.
    scout(obs, first, stars) {
      const n = using(Float64Array.from(obs), (p) => w.scout(p, first, stars));
      return new Float64Array(w.memory.buffer, w.scout_rows(), 4 * n).slice();
    },
    calibrateFrom: (obs, rows) =>
      using(Float64Array.from(obs), (o) => using(rows, (r) => w.calibrate_from(o, r, rows.length / 4))),
    proposal() {
      const count = w.proposal_len(),
        ptr = w.allocate(count * 4);
      try {
        w.write_proposal(ptr);
        return new Float32Array(w.memory.buffer, ptr, count).slice();
      } finally {
        w.release(ptr, count * 4);
      }
    },
    install(obs, proposal) {
      const ok = using(obs, (o) => using(proposal, (p) => w.install_proposal(o, p, proposal.length)));
      if (!ok) throw new Error('Invalid shared proposal table.');
    },
    replay(ids, draws = SINGLE_DRAWS, seed = SEED, planetKey = null) {
      if (!ids.length) return new Float32Array();
      const bytes = ids.length * 9 * Float32Array.BYTES_PER_ELEMENT;
      const out = w.allocate(bytes);
      try {
        const ok = using(ids, (p) =>
          planetKey === null
            ? w.replay(draws, seed, p, ids.length, out)
            : w.system_replay(draws, seed, planetKey, p, ids.length, out),
        );
        if (!ok) throw new Error('Could not replay a retained planet');
        return new Float32Array(w.memory.buffer, out, ids.length * 9).slice();
      } finally {
        w.release(out, bytes);
      }
    },
    sample(first, stars, draws = SINGLE_DRAWS, seed = SEED) {
      return sampled(w.sample(first, stars, draws, seed));
    },
    // Replays of draws retained by the graphics card: a draw just inside a bound there may be just outside here.
    lenient: (flag) => w.set_lenient(Number(!!flag)),
    // Twelve single-precision numbers per star for the sampler on the graphics card.
    starTable(obs, hosts) {
      const stars = hosts.length / 6,
        bytes = stars * 12 * Float32Array.BYTES_PER_ELEMENT,
        out = w.allocate(bytes);
      try {
        using(obs, (o) => using(hosts, (h) => w.star_table(o, h, stars, out)));
        return new Float32Array(w.memory.buffer, out, stars * 12).slice();
      } finally {
        w.release(out, bytes);
      }
    },
    hosts(obs, first, stars, seed = SEED) {
      if (!stars) return new Float64Array();
      const bytes = stars * 6 * Float64Array.BYTES_PER_ELEMENT,
        out = w.allocate(bytes);
      try {
        using(obs, (p) => w.host_draws(p, first, stars, seed, out));
        return new Float64Array(w.memory.buffer, out, stars * 6).slice();
      } finally {
        w.release(out, bytes);
      }
    },
    systemSample(first, hosts, draws, planetKey, seed = SEED) {
      if (hosts.length % 6 !== 0) throw Error('Expected six stellar coordinates per draw.');
      return using(hosts, (p) =>
        sampled(w.system_sample(first, hosts.length / 6, draws, seed, planetKey, p)),
      );
    },
    priorSample(obs, first, hosts, draws, planetKey, seed) {
      if (hosts.length % 6 !== 0 || obs.length !== 30)
        throw Error('Invalid prior observations or host coordinates.');
      return using(hosts, (h) =>
        using(obs, (o) =>
          sampled(w.prior_sample(first, hosts.length / 6, draws, seed, planetKey, h, o)),
        ),
      );
    },
  };
}
