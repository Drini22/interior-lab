// The P18 profile model in the browser: profiles.wasm is the model's own networks and routines with the physics that
// corrects their first guess, and profiles.bin.gz holds its tables and weights. Nothing is sent anywhere.
export const recordBytes = 30008;

// The compiled module and the expanded tables, fetched once and handed to every engine.
export async function loadProfileModel() {
  const load = async (path) => {
    const response = await fetch(new URL(path, import.meta.url));
    if (!response.ok) throw Error('Could not load ' + path);
    return response.arrayBuffer();
  };
  const [code, stored] = await Promise.all([load('./profiles.wasm'), load('./data/profiles.bin.gz')]);
  let data = new Uint8Array(stored);
  if (data[0] === 0x1f && data[1] === 0x8b) {
    // A host that declares the gzip encoding has already expanded the file.
    const expanded = new Blob([stored]).stream().pipeThrough(new DecompressionStream('gzip'));
    data = new Uint8Array(await new Response(expanded).arrayBuffer());
  }
  return { module: await WebAssembly.compile(code), data };
}

// The engine itself, its tables loaded: for the graphics card's helper (gpu-profiles.mjs), which calls its exports.
export async function openProfileExports({ module, data }) {
  const { exports: w } = await WebAssembly.instantiate(module, {});
  const at = w.p18_alloc(data.length);
  new Uint8Array(w.memory.buffer, at, data.length).set(data);
  if (w.p18_init(at, data.length) !== 0 || w.p18_record_bytes() !== recordBytes)
    throw Error('The profile model and its tables do not match.');
  return w;
}

export async function openProfileEngine(model) {
  const w = await openProfileExports(model);
  const input = w.p18_alloc(72),
    output = w.p18_alloc(recordBytes);
  // One planet from its nine physical inputs: the record of the model, copied into ``records`` at ``offset``.
  return (row, records, offset) => {
    new Float64Array(w.memory.buffer, input, 9).set(row);
    w.p18_profile(input, output);
    records.set(new Uint8Array(w.memory.buffer, output, recordBytes), offset);
  };
}
