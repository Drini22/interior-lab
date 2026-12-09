import { number } from './posterior.mjs';

const $ = (id) => document.getElementById(id);
const write = (el, value) => {
  if (el.textContent !== value) el.textContent = value;
};

export class PlanetPortrait {
  constructor() {
    this.canvas = $('planet-portrait');
    this.stage = this.canvas.parentElement;
    this.context = this.canvas.getContext('2d');
    this.cells = [...$('portrait-layers').querySelectorAll('td')];
    this.cut = true;
    this.version = 0;
    this.frames = new Map();
    for (const [id, cut] of [['portrait-exterior', false], ['portrait-cut', true]]) {
      $(id).onclick = () => {
        if (this.cut === cut) return;
        this.cut = cut;
        this.controls();
        this.invalidate();
      };
    }
    this.stage.hidden = true;
  }
  setPlanet(key, name, starTemperature, cloudDeck) {
    this.key = key;
    this.nominalStarTemperature = starTemperature;
    this.cloudDeck = cloudDeck;
    write($('portrait-name'), name);
  }
  update(panel) {
    // After an edit of the same planet its picture stays, dimmed, until the example of the new run arrives.
    const kept = !!panel.stale?.example && !!this.scene;
    this.stage.classList.toggle('stale', kept);
    if (kept) return;
    const selected = panel.drawId != null;
    const record = selected ? panel.planet : panel.example;
    const drawId = selected ? panel.drawId : record?.drawId;
    const coordinates = selected ? panel.inspectedCoordinates : record?.coordinates;
    const profile = record?.portrait;
    const g = profile?.structure;
    const available = drawId != null && !!(g || coordinates);
    const sampledStar = selected ? panel.inspectedStarTemperature : record?.starTemperature;
    this.starTemperature = sampledStar ?? this.nominalStarTemperature;
    // A native profile is immutable within a run. Axis changes and progress
    // packets may clone it again, but neither requires another rendering.
    const signature = available ? JSON.stringify([this.key, this.cloudDeck, this.starTemperature, panel.id, drawId, !!g]) : '';
    let status = '';
    if (available && (!this.context || (signature === this.signature && this.failedVersion === this.version))) {
      status = 'Planet image unavailable.';
    } else if (!g) {
      if (record?.error || panel.errors.base) status = record?.error || panel.errors.base;
      else if (panel.full?.total === 0) status = 'No posterior draws for these measurements.';
      else if (panel.full && !panel.full.structures.length) status = 'No supported interior profiles.';
      else if (available) status = 'Loading layer radii and temperatures…';
      else status = panel.message || 'Waiting for a posterior draw…';
    }
    write($('portrait-status'), status);
    $('portrait-status').hidden = !status;
    $('portrait-details').hidden = $('portrait-layers').hidden = !available;
    $('draw-values').hidden = !selected || !coordinates;
    write($('portrait-source'), available ?
      (selected ? 'Selected draw ' : 'Full posterior example · draw ') + drawId.toLocaleString('en-US') : '');
    if (signature === this.signature) return;
    this.signature = signature;
    this.scene = null;
    this.stage.hidden = !available;
    if (available) {
      const core = g?.core ?? coordinates[0] / 100;
      const water = g ? (1 - g.solid) * g.water : coordinates[2] / 100;
      const gas = g ? (1 - g.solid) * (1 - g.water) : 10 ** coordinates[3] / 100;
      const mantle = g ? g.solid - core : coordinates[1] / 100;
      const mass = g?.mass ?? coordinates[4], radius = g?.surface ?? coordinates[5];
      this.scene = { mass, radius, water, gas, teq: profile?.inputs[4] ?? coordinates[6], cloudDeck: this.cloudDeck, profile };
      write($('portrait-size'), number(mass, 2) + ' M⊕  ·  ' + number(radius, 2) + ' R⊕');
      for (const [i, fraction] of [core, mantle, water + gas].entries())
        write(this.cells[i], number(100 * fraction, 2) + '%');
      const t = profile?.temperature;
      const thermal = t ? 'Core center ' + number(t[0], 0) + ' K · mantle top ' +
        number(t[2 * t.length / 3 - 1], 0) + ' K. ' : '';
      write($('portrait-thermal'), thermal + 'Water and H/He contribute ' +
        number(100 * water, 2) + '% and ' + number(100 * gas, 2) +
        '% of total planet mass. Surface and flow textures are illustrative.');
    } else {
      write($('portrait-size'), '');
    }
    this.controls();
    this.frames.clear();
    this.invalidate();
  }
  controls() {
    const cut = this.cut && !!this.scene?.profile;
    $('portrait-exterior').disabled = !this.scene;
    $('portrait-cut').disabled = !this.scene?.profile;
    $('portrait-exterior').setAttribute('aria-pressed', String(!!this.scene && !cut));
    $('portrait-cut').setAttribute('aria-pressed', String(cut));
    const g = this.scene?.profile?.structure;
    const label = cut ? 'Quarter cut. Core ends at ' + number(100 * g.coreRadius / g.surface, 1) +
      '% of the radius, mantle ends at ' + number(100 * g.solidRadius / g.surface, 1) + '%.' : 'Exterior view.';
    this.canvas.setAttribute('aria-label', $('portrait-name').textContent + '. ' + label);
  }
  invalidate() {
    this.version++;
    // A planet already on screen stays until its successor is rendered; an empty stage hides the canvas.
    if (!this.scene) this.canvas.style.visibility = 'hidden';
    this.render();
  }
  async pixels(job) {
    if (!this.local) {
      try {
        this.worker ??= new Worker(new URL('./planet-render-worker.mjs', import.meta.url), { type: 'module' });
        return await new Promise((resolve, reject) => {
          this.worker.onmessage = ({ data }) => resolve(data.pixels);
          this.worker.onerror = reject;
          this.worker.postMessage(job);
        });
      } catch {
        this.worker?.terminate();
        this.worker = null;
        const { PlanetRenderer } = await import('./planet-render.mjs');
        this.local = new PlanetRenderer();
      }
    }
    return this.local.render(job);
  }
  async render() {
    if (!this.scene || !this.context) return;
    const cut = this.cut && !!this.scene.profile;
    const paint = (frame) => {
      this.context.putImageData(frame, 0, 0);
      this.canvas.style.visibility = 'visible';
    };
    if (this.frames.has(cut)) {
      paint(this.frames.get(cut));
      return;
    }
    if (this.busy) return;
    this.busy = true;
    const version = this.version, size = this.canvas.width;
    try {
      const pixels = await this.pixels({ size, cut, key: this.key, starTemperature: this.starTemperature, scene: this.scene });
      if (version !== this.version) return;
      const frame = new ImageData(pixels, size, size);
      this.frames.set(cut, frame);
      paint(frame);
    } catch {
      if (version === this.version) {
        this.failedVersion = version;
        write($('portrait-status'), 'Planet image unavailable.');
        $('portrait-status').hidden = false;
      }
    } finally {
      this.busy = false;
      if (version !== this.version) this.render();
    }
  }
}
