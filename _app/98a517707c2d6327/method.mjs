import { loadAsset, openEngine } from './engine.mjs';
import { ValidationCharts } from './validation.mjs';
import { svg as element, denseLinks, traceNetwork } from './network-graph.mjs';

const $ = (id) => document.getElementById(id);
const example = {
  core: 0.3,
  envelope: 0.1,
  waterInEnvelope: 0.98,
  temperature: 1450,
  luminosityW: 1e13,
  sulphur: 0.08,
  silica: 0.4,
  magnesia: 0.4,
};
const gas = example.envelope * (1 - example.waterInEnvelope);

// Feature indices and units are those consumed by the production radius model.
// Only the inputs used by the pictured temperature/composition branch are needed.
const inputs = new Map([
  [
    0,
    [
      'Planet mass',
      'Mass',
      'The logarithm of total planet mass. The mass slider also changes the linear mass input.',
    ],
  ],
  [
    1,
    [
      'Core mass fraction',
      'Core fraction',
      'The iron-rich core holds 30% of the total mass in this example.',
    ],
  ],
  [
    2,
    [
      'Water share of envelope',
      'Envelope water',
      'Water makes up 98% of the envelope by mass. The rest is hydrogen and helium.',
    ],
  ],
  [
    3,
    [
      'Envelope mass fraction',
      'Envelope fraction',
      'The envelope holds 10% of the planet’s total mass. Its mass fraction enters on a logarithmic scale.',
    ],
  ],
  [
    4,
    [
      'Equilibrium temperature',
      'Temperature',
      'At 1,450 K this planet uses the network shown. Temperature also adjusts this network’s weights.',
    ],
  ],
  [
    5,
    [
      'Internal luminosity',
      'Luminosity',
      'This example emits 10¹³ watts of internal heat. The network receives luminosity on a logarithmic scale.',
    ],
  ],
  [
    6,
    [
      'Sulphur in the core',
      'Core sulphur',
      'The core’s sulphur fraction is 0.08. It describes the composition of the iron-rich material.',
    ],
  ],
  [
    7,
    [
      'Silica in the mantle',
      'Mantle silica',
      'The mantle’s silica fraction is 0.40. Together with magnesia it specifies the modelled mantle chemistry.',
    ],
  ],
  [
    8,
    [
      'Magnesia in the mantle',
      'Mantle magnesia',
      'The mantle’s magnesia fraction is 0.40. Silica and magnesia have equal shares in this example.',
    ],
  ],
  [
    9,
    [
      'Hydrogen–helium fraction',
      'H/He fraction',
      'Hydrogen and helium make up 2% of an envelope that holds 10% of the planet’s mass, or 0.2% of the whole planet. This derived input is logarithmic.',
    ],
  ],
  [
    17,
    [
      'Mass on a linear scale',
      'Linear mass',
      'The same planet mass also enters directly in Earth masses. Both mass inputs change together.',
    ],
  ],
]);

export function exampleFeatures(mass) {
  const f = new Float32Array(28);
  f.set([
    Math.log(mass),
    example.core,
    example.waterInEnvelope,
    Math.log10(example.envelope),
    example.temperature / 1000,
    Math.log10(example.luminosityW) + 7 - 21,
    example.sulphur,
    example.silica,
    example.magnesia,
    Math.log10(gas),
  ]);
  f[17] = mass;
  return f;
}

function unitName(layer, unit, picks, last) {
  if (!layer) return inputs.get(picks[unit])[0];
  if (layer === last) return 'Transit radius';
  return 'Layer ' + layer + ' · neuron ' + (unit + 1);
}

class RadiusDiagram {
  constructor() {
    this.svg = $('radius-network');
    this.trace = $('network-trace');
    this.mass = $('example-mass');
    this.selection = '';
    this.trace.onchange = () => this.select(this.trace.value);
    this.svg.addEventListener('click', (event) => {
      const node = event.target.closest('[data-unit]');
      if (node) this.select(node.dataset.unit === this.selection ? '' : node.dataset.unit);
    });
    this.mass.oninput = () => this.predict();
    $('network-retry').onclick = () => this.load();
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(this.svg);
  }
  async load() {
    if (this.engine || this.loading) return;
    this.loading = true;
    $('network-retry').hidden = true;
    this.note('Loading the example network…');
    try {
      const manifest = await loadAsset('./data/model.json');
      const share = example.magnesia / (example.silica + example.magnesia);
      const route =
        share >= manifest.share[0] && share < manifest.share[1] ? manifest.primary : manifest.fallback;
      const band = route.edges.filter((edge) => example.temperature >= edge).length;
      const member = manifest.members[route.members[band]];
      if (!member.pick.every((index) => inputs.has(index))) throw Error();
      if (!this.sizes) {
        this.picks = member.pick;
        this.sizes = member.sizes;
        this.options();
        this.draw();
        this.trace.disabled = false;
      }
      const [weights, wasm, catalogue] = await Promise.all([
        loadAsset('./data/weights.f32', true),
        loadAsset('./inference.wasm?prior=1', true),
        loadAsset('./data/cases.json'),
      ]);
      this.engine = await openEngine(manifest, new Float32Array(weights), wasm);
      this.earthUnit = catalogue.constants.OUR_EARTH_RADIUS / catalogue.constants.R_EARTH;
      this.predict();
      this.mass.disabled = false;
      this.select(this.selection);
    } catch {
      this.engine = null;
      this.mass.disabled = true;
      $('example-radius').textContent = '—';
      this.note('The live radius example could not load.');
      $('network-retry').hidden = false;
    } finally {
      this.loading = false;
    }
  }
  note(text) {
    $('network-note').textContent = text;
  }
  predict() {
    const mass = this.mass.valueAsNumber;
    const radius = this.engine.forward(exampleFeatures(mass)) * this.earthUnit;
    $('example-mass-value').textContent = mass.toFixed(1) + ' M⊕';
    $('example-radius').textContent = radius.toFixed(3);
    this.mass.setAttribute(
      'aria-valuetext',
      mass.toFixed(1) + ' Earth masses, predicted radius ' + radius.toFixed(3) + ' Earth radii',
    );
  }
  options() {
    const last = this.sizes.length - 1;
    this.trace.replaceChildren(new Option('Whole network', ''));
    this.sizes.forEach((size, layer) => {
      const group = document.createElement('optgroup');
      group.label = !layer ? 'Inputs' : layer === last ? 'Output' : 'Hidden layer ' + layer;
      for (let unit = 0; unit < size; unit++)
        group.append(new Option(unitName(layer, unit, this.picks, last), layer + '-' + unit));
      this.trace.append(group);
    });
  }
  draw() {
    const width = this.svg.clientWidth;
    if (!this.sizes || !width || width === this.width) return;
    this.width = width;
    const small = width < 580,
      tight = width < 360;
    const last = this.sizes.length - 1,
      inputX = small ? Math.max(82, width * 0.29) : width * 0.245;
    const outputX = width - (small ? 29 : Math.max(54, width * 0.075));
    const step = (outputX - inputX) / last;
    const x = (layer) => inputX + layer * step;
    const y = (layer, unit) =>
      !layer
        ? 43 + unit * 18 + (this.picks[unit] >= 9 ? 23 : 0)
        : layer === last
          ? 145
          : 62 + (unit * 166) / Math.max(1, this.sizes[layer] - 1);
    const content = element('g', { 'aria-hidden': 'true' });
    const label = (x, y, text, cls, anchor = 'middle') =>
      content.append(element('text', { x, y, class: cls, 'text-anchor': anchor }, text));
    const links = denseLinks(
      this.sizes.map((size, l) =>
        Array.from({ length: size }, (_, i) => ({ key: l + '-' + i, x: x(l), y: y(l, i) })),
      ),
    );
    label(inputX - 12, 20, small ? 'Inputs' : 'Physical inputs', 'net-heading', 'end');
    const firstDerived = this.picks.findIndex((i) => i >= 9);
    if (firstDerived >= 0) {
      const top = y(0, firstDerived) - 15;
      content.append(
        element('rect', {
          x: 3,
          y: top,
          width: inputX + 12,
          height: y(0, this.picks.length - 1) - top + 12,
          rx: 7,
          class: 'net-derived-box',
        }),
      );
      label(
        inputX - 12,
        top - 5,
        small ? 'Derived' : 'Derived inputs',
        'net-heading net-derived-text',
        'end',
      );
    }
    for (let l = 1; l < last; l++) {
      label(x(l), 20, (small ? 'Layer ' : 'Hidden layer ') + l, 'net-heading');
      const w = small ? 26 : 36;
      content.append(
        element('rect', {
          x: x(l) - w / 2,
          y: 43,
          width: w,
          height: 204,
          rx: w / 2,
          class: 'net-capsule',
        }),
      );
    }
    label(x(last), 20, small ? 'Radius' : 'Output', 'net-heading');
    content.append(links);
    this.sizes.forEach((size, layer) => {
      for (let unit = 0; unit < size; unit++) {
        const key = layer + '-' + unit;
        const px = x(layer),
          py = y(layer, unit);
        const kind =
          layer === last ? 'output' : layer ? 'hidden' : this.picks[unit] >= 9 ? 'derived' : 'input';
        const g = element('g', { 'data-unit': key, class: 'net-unit net-' + kind });
        g.append(element('title', {}, unitName(layer, unit, this.picks, last)));
        if (!layer) {
          g.append(
            element('rect', { x: 0, y: py - 8.8, width: px + 10, height: 17.6, class: 'net-hit' }),
          );
          g.append(
            element(
              'text',
              { x: px - 12, y: py + 3.8, 'text-anchor': 'end', class: 'net-label' },
              inputs.get(this.picks[unit])[small ? 1 : 0],
            ),
          );
        } else
          g.append(element('circle', { cx: px, cy: py, r: layer === last ? 19 : 11, class: 'net-hit' }));
        g.append(
          element('circle', {
            cx: px,
            cy: py,
            r: layer === last ? (small ? 9 : 12) : small ? 4 : 5.5,
            class: 'net-dot',
          }),
        );
        content.append(g);
      }
    });
    label(x(last), 175, 'Rₚ', 'net-radius-symbol');
    this.svg.setAttribute('viewBox', '0 0 ' + width + ' 270');
    this.svg.classList.toggle('net-small', small);
    this.svg.classList.toggle('net-tight', tight);
    this.svg.querySelector('g')?.remove();
    this.svg.append(content);
    this.highlight();
  }
  highlight() {
    traceNetwork(this.svg, this.selection);
  }
  select(key) {
    this.selection = key;
    this.trace.value = key;
    this.highlight();
    if (!key)
      return this.note(
        'Each line is a learned connection. Select a circle or use the menu to trace its inputs and outputs.',
      );
    const [layer, unit] = key.split('-').map(Number);
    if (!layer) this.note(inputs.get(this.picks[unit])[2]);
    else if (layer === this.sizes.length - 1)
      this.note(
        'The last neuron combines the eight hidden values into a log radius. The gold readout gives the transit radius in Earth radii.',
      );
    else
      this.note(
        'Neuron ' +
          (unit + 1) +
          ' combines ' +
          this.sizes[layer - 1] +
          ' incoming values with learned weights and a bias. Its activation feeds ' +
          (this.sizes[layer + 1] === 1
            ? 'the output neuron.'
            : 'all ' + this.sizes[layer + 1] + ' neurons in the next layer.'),
      );
  }
}

function drawActivation() {
  const svg = $('activation-curve');
  svg.append(element('path', { d: 'M12 77H216 M96 95V9', class: 'activation-axes' }));
  const path = [];
  for (let i = 0; i <= 135; i++) {
    const x = -2.75 + i / 20;
    const a = 0.5 * x * (1 + (0.8 * x) / Math.sqrt(1 + 0.64 * x * x));
    path.push((i ? 'L' : 'M') + (96 + 30 * x).toFixed(2) + ' ' + (77 - 16 * a).toFixed(2));
  }
  svg.append(
    element('path', { d: path.join(' '), class: 'activation-line' }),
    element('text', { x: 13, y: 16 }, 'Response'),
    element('text', { x: 152, y: 101 }, 'Weighted input'),
    element('text', { x: 88, y: 89 }, '0'),
  );
}

export function setupMethod() {
  const dialog = $('method-dialog'),
    body = dialog.querySelector('.method-content');
  const tabs = Array.from(dialog.querySelectorAll('[role="tab"]'));
  let diagram, profiles, profileImport, validation;
  function openProfiles() {
    if (profiles) return profiles.load();
    if (profileImport) return;
    const retry = $('profile-diagram-retry');
    retry.hidden = true;
    profileImport = import('./profile-diagram.mjs')
      .then(({ ProfileDiagram }) => {
        profiles = new ProfileDiagram();
        return profiles.load();
      })
      .catch(() => {
        profileImport = null;
        $('profile-diagram-status').textContent = 'The profile diagram could not be opened.';
        retry.hidden = false;
        retry.onclick = openProfiles;
      });
  }
  function activate(tab) {
    for (const other of tabs) {
      const active = other === tab;
      other.setAttribute('aria-selected', String(active));
      other.tabIndex = active ? 0 : -1;
      $(other.getAttribute('aria-controls')).hidden = !active;
    }
    body.scrollTop = 0;
    if (tab === tabs[0]) {
      if (!diagram) {
        diagram = new RadiusDiagram();
        drawActivation();
      }
      diagram.load();
    } else if (tab.getAttribute('aria-controls') === 'method-profiles') {
      openProfiles();
    } else if (tab.getAttribute('aria-controls') === 'method-validation') {
      validation ??= new ValidationCharts();
      validation.load();
    }
    if (methodHash()) {
      const hash = tab === tabs[0] ? '#method' : '#' + tab.getAttribute('aria-controls');
      if (location.hash !== hash)
        history.replaceState(history.state, '', location.pathname + location.search + hash);
    }
  }
  for (const [i, tab] of tabs.entries()) {
    tab.onclick = () => activate(tab);
    tab.onkeydown = (e) => {
      const next = {
        ArrowLeft: (i + tabs.length - 1) % tabs.length,
        ArrowRight: (i + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      }[e.key];
      if (next == null) return;
      e.preventDefault();
      tabs[next].focus();
      activate(tabs[next]);
    };
  }
  function methodHash() {
    return location.hash === '#method'
      ? tabs[0]
      : tabs.find((t) => '#' + t.getAttribute('aria-controls') === location.hash);
  }
  function open(target) {
    if (!dialog.open) {
      dialog.showModal();
      $('open-method').setAttribute('aria-expanded', 'true');
    }
    const tab = target ?? tabs.find((t) => t.getAttribute('aria-selected') === 'true') ?? tabs[0];
    activate(tab);
    tab.focus({ preventScroll: true });
  }
  $('open-method').onclick = () => open();
  window.addEventListener('hashchange', () => {
    if (methodHash()) open(methodHash());
    else if (dialog.open) dialog.close();
  });
  dialog.addEventListener('close', () => {
    $('open-method').setAttribute('aria-expanded', 'false');
    if (methodHash()) history.replaceState(history.state, '', location.pathname + location.search);
  });
  if (methodHash()) open(methodHash());
}
