// One engine of the profile pool: planets in, their records out, in the order asked.
import { openProfileEngine, recordBytes } from './profile-engine.mjs';

let profile;
self.onmessage = async ({ data: m }) => {
  if (m.model) {
    try {
      profile = await openProfileEngine(m.model);
      self.postMessage({ ready: true });
    } catch (error) {
      self.postMessage({ failed: error.message || String(error) });
    }
    return;
  }
  const count = m.rows.length / 9,
    records = new Uint8Array(recordBytes * count);
  for (let i = 0; i < count; i++) profile(m.rows.subarray(9 * i, 9 * i + 9), records, i * recordBytes);
  self.postMessage({ records }, [records.buffer]);
};
