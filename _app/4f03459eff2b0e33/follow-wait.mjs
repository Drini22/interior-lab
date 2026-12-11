// While a knob of one planet moves, every run sends two pictures: one of its first 128 stars, at once, and the
// complete one. The page shows one of them per run and then turns to the value the knob has reached since. Showing
// the first picture and moving on throws the rest of the run away, and a posterior of 128 stars flickers; waiting for
// the complete one costs time. How long to wait is therefore measured, not fixed: a machine that completes its runs
// soon enough always shows complete pictures, a machine that does not always shows first ones, and neither mixes them.
export const SHOW_MS = 45; // the least wait, and the wait of a machine that follows with first pictures
export const MOST_MS = 130; // no complete picture is waited for longer: under some eight a second, first ones follow better
const KEPT = 9; // the runs remembered

export class FollowWait {
  constructor() {
    this.times = [];
  }
  // The time from the launch of a run to its complete picture, as the recent runs had it (their lower median).
  get typical() {
    if (!this.times.length) return null;
    const sorted = this.times.slice().sort((a, b) => a - b);
    return sorted[(sorted.length - 1) >> 1];
  }
  // With room for a slow run: 1.6 times the typical time and 10 ms.
  get patient() {
    const typical = this.typical;
    return typical === null || 1.6 * typical + 10 <= MOST_MS;
  }
  // How long the run now in flight may take before its first picture is shown instead. Before any run is known the
  // complete picture is given the longest wait.
  limit() {
    const typical = this.typical;
    if (typical === null) return MOST_MS;
    return this.patient ? Math.max(SHOW_MS, 1.6 * typical + 10) : SHOW_MS;
  }
  // A complete picture arrived ``ms`` after its launch (also after its first picture was shown: a knob that pauses
  // lets its run finish, and that is how a machine following with first pictures is found to be fast enough again).
  completed(ms) {
    this.keep(ms);
  }
  // The wait passed and the first picture was shown. The run is abandoned and its time stays unknown: it counts as a
  // quarter more than the wait, so that repeated misses lengthen the wait step by step up to MOST_MS and then give
  // up waiting. A machine that follows with first pictures misses every time and learns nothing from it.
  missed(limit) {
    if (this.patient) this.keep(1.25 * limit);
  }
  keep(ms) {
    this.times.push(ms);
    if (this.times.length > KEPT) this.times.shift();
  }
}
