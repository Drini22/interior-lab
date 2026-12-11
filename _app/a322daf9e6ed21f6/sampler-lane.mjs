import { openEngine } from './engine.mjs';
import { Shard } from './shard.mjs';
let shard;
self.onmessage = async ({ data: { seq, op, args } }) => {
  try {
    if (op === 'init') {
      shard = new Shard(await openEngine(args.manifest, args.weights, args.module));
      self.postMessage({ seq });
      return;
    }
    const value = shard[op](args);
    let transfers = [];
    if (op === 'systemBlock')
      transfers = [
        value.hosts.buffer,
        value.logWeights.buffer,
        ...Object.values(value.planets).flatMap((p) => [p.ids.buffer, p.values.buffer]),
      ];
    else if (op === 'takeBlocks')
      transfers = value.flatMap((b) => (b.ids ? [b.rows.buffer, b.ids.buffer] : [b.rows.buffer]));
    else if (op === 'cloud')
      transfers = value.flatMap((p) => (p.ids ? [p.raw.buffer, p.ids.buffer] : [p.raw.buffer]));
    else if (op === 'hostWeights') transfers = value.map((p) => p.totals.buffer);
    else if (op === 'scout') transfers = [value.buffer];
    else if (op === 'column') transfers = [value.order.buffer, value.hist.buffer];
    else if (op === 'profileRows')
      transfers = value.flatMap((p) => [
        p.inputs.buffer,
        p.coordinates.buffer,
        p.weights.buffer,
        p.ids.buffer,
      ]);
    self.postMessage({ seq, value }, transfers);
  } catch (error) {
    self.postMessage({ seq, error: error.message || String(error) });
  }
};
