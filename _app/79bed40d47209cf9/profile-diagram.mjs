import { loadAsset } from './engine.mjs';
import { fieldNames, jointModel, quantities } from './joint-fields.mjs';
import { svg, denseLinks, traceNetwork } from './network-graph.mjs';

const $ = (id) => document.getElementById(id);
const groupSize = 8;
const networkNames = { r: 'Radius', rho: 'Density', T: 'Temperature' };
const featureGroups = {
  r: [
    [
      'Planet properties',
      'Planet',
      9,
      'Mass, composition, equilibrium temperature and internal luminosity specify the candidate.',
    ],
    [
      'Mixture and heat',
      'Mixture',
      17,
      'These derived inputs describe the mass mixture, thermal regime and envelope.',
    ],
    [
      'Material physics',
      'Material',
      25,
      'These features summarize rock, envelope and equation-of-state properties.',
    ],
    [
      'Radius anchor',
      'Anchor',
      6,
      'A separate transit-radius estimate supplies the outer boundary and quantities such as surface gravity.',
    ],
  ],
  thermo: [
    ['Planet properties', 'Planet', 9, 'The nine planetary properties enter, scaled for the network.'],
    [
      'Physical descriptors',
      'Physics',
      37,
      'These quantities describe the mixture, radial geometry, irradiation and approximate pressure.',
    ],
    [
      'Layer samples',
      'Shells',
      21,
      'Selected values from the starting radius curve describe the core, mantle and envelope geometry.',
    ],
    [
      'Chemistry and pressure',
      'Chemistry',
      4,
      'The last four features encode mantle chemistry and a pressure estimate.',
    ],
  ],
};
const frac = (value) => Number((100 * value).toPrecision(4)) + '%';
const rounded = (value) => {
  if (value !== 0 && (Math.abs(value) < 0.001 || Math.abs(value) >= 1e6))
    return value.toExponential(2).replace('e+', 'e');
  return value.toLocaleString('en-US', { maximumSignificantDigits: 4 });
};
const coreMass = (family, row) => row.mass * (1 - family.raw[3]) * family.raw[1];
const envelope = (family) => family.raw[3] + (1 - family.raw[3]) * family.raw[2];
const routeName = (family, row) =>
  row.route === 'ordinary'
    ? 'Warm atmosphere'
    : row.route === 'cold'
      ? 'Cool atmosphere'
      : envelope(family) < 0.002
        ? 'Thin-envelope solve'
        : 'Massive-core solve';

function supportsNetwork(spec, key) {
  const features = key === 'r' ? featureGroups.r : featureGroups.thermo;
  return (
    spec?.inputs === features.reduce((n, group) => n + group[2], 0) &&
    spec.hidden?.length > 0 &&
    spec.hidden.every((n) => n === 64) &&
    spec.blocks?.length === 3 &&
    spec.blocks.reduce((n, v) => n + v, 0) === spec.outputs &&
    (key !== 'r' || Array.isArray(spec.temperatureEdges))
  );
}

function node(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}
function label(group, x, y, text, cls = 'net-heading', anchor = 'middle') {
  group.append(svg('text', { x, y, class: cls, 'text-anchor': anchor }, text));
}
function miniature(depth) {
  const width = 90,
    height = 30,
    columns = [];
  for (let l = 0; l < depth; l++)
    columns.push(
      [5, 15, 25].map((y, i) => ({ key: l + '-' + i, x: 6 + (l * (width - 12)) / (depth - 1), y })),
    );
  const diagram = svg('svg', {
    viewBox: '0 0 ' + width + ' ' + height,
    'aria-hidden': 'true',
    class: 'profile-mini-net',
  });
  diagram.append(denseLinks(columns));
  for (const col of columns)
    for (const p of col) diagram.append(svg('circle', { cx: p.x, cy: p.y, r: 2.6 }));
  return diagram;
}

// Features are grouped by meaning. The displayed hidden units are individual
// neurons in the chosen window; the full layer widths come from the checkpoint.
function networkColumns(key, spec, offset) {
  const inputList = key === 'r' ? featureGroups.r : featureGroups.thermo;
  const layers = [
    inputList.map(([name, short, size, note], i) => ({
      key: 'in-' + i,
      name,
      short,
      size,
      note: note + ' This group contains ' + size + ' of the ' + spec.inputs + ' input features.',
    })),
  ];
  spec.hidden.forEach((width, l) => {
    const incoming = l === 0 ? spec.inputs : spec.hidden[l - 1];
    const last = l === spec.hidden.length - 1;
    layers.push(
      Array.from({ length: Math.min(groupSize, width - offset) }, (_, i) => {
        const unit = offset + i + 1,
          name = 'Layer ' + (l + 1) + ' · neuron ' + unit;
        return {
          key: 'h' + (l + 1) + '-' + unit,
          name,
          note:
            name +
            ' combines ' +
            incoming +
            ' values with learned weights and a bias. Its activation feeds ' +
            (last
              ? 'all ' + spec.outputs + ' output coefficients.'
              : 'all ' + spec.hidden[l + 1] + ' neurons in the next layer.'),
        };
      }),
    );
  });
  const blocks =
    key === 'r'
      ? ['Core boundary', 'Solid shape', 'Envelope shape']
      : ['Core modes', 'Mantle modes', 'Envelope modes'];
  layers.push(
    spec.blocks.map((size, i) => ({
      key: 'out-' + i,
      name: blocks[i],
      short: (key === 'r' ? ['Boundary', 'Solid', 'Envelope'] : ['Core', 'Mantle', 'Envelope'])[i],
      size,
      note:
        key === 'r' && i === 0
          ? 'One coefficient sets the change in slope across the core–mantle boundary.'
          : size +
            ' coefficients scale learned basis shapes for the ' +
            (key === 'r' ? ['', 'solid interior', 'envelope'][i] : ['core', 'mantle', 'envelope'][i]) +
            '. Their weighted sum reconstructs the starting ' +
            networkNames[key].toLowerCase() +
            ' curve there.',
    })),
  );
  return layers;
}

function drawNetwork(root, key, spec, columns, selection) {
  const width = root.clientWidth;
  if (!width) return;
  const narrow = width < 600,
    tight = width < 370,
    last = columns.length - 1;
  const left = narrow ? Math.max(54, width * 0.17) : Math.min(161, width * 0.21);
  const right = width - (narrow ? Math.max(55, width * 0.16) : Math.min(146, width * 0.19));
  const stage = svg('g', { 'aria-hidden': 'true' });
  const positioned = columns.map((col, l) =>
    col.map((p, i) => ({
      ...p,
      x: left + ((right - left) * l) / last,
      y: col.length === 1 ? 117 : 53 + (142 * i) / (col.length - 1),
    })),
  );
  label(stage, left - 5, 21, narrow ? 'Inputs' : spec.inputs + ' input features', 'net-heading', 'end');
  label(
    stage,
    right + 5,
    21,
    narrow ? 'Outputs' : spec.outputs + ' coefficients',
    'net-heading',
    'start',
  );
  for (let l = 1; l < last; l++) {
    const x = positioned[l][0].x;
    label(stage, x, 21, (narrow ? 'L' : 'Layer ') + l);
    label(stage, x, 35, '64', 'profile-layer-width');
    const w = narrow ? 15 : 27;
    stage.append(
      svg('rect', { x: x - w / 2, y: 41, width: w, height: 167, rx: w / 2, class: 'net-capsule' }),
    );
  }
  if (spec.linear) {
    // One branch of the fitted thermodynamic model adds a linear map of the
    // prepared features to the nonlinear head before basis reconstruction.
    const lin = svg('g', { class: 'profile-linear-link' });
    const inBus = left + 8,
      outBus = right - 8;
    const segments = [
      'M' + inBus + ' ' + positioned[0][0].y + ' V225 H' + outBus + ' V' + positioned[last][0].y,
    ];
    for (const p of positioned[0]) segments.push('M' + p.x + ' ' + p.y + ' H' + inBus);
    for (const p of positioned[last]) segments.push('M' + outBus + ' ' + p.y + ' H' + p.x);
    lin.append(svg('path', { d: segments.join(' ') }));
    stage.append(lin);
    label(stage, (left + right) / 2, 242, 'Linear input contribution', 'profile-linear-label');
  } else
    label(
      stage,
      (left + right) / 2,
      235,
      narrow ? 'Coefficients → radius curve' : 'Shape coefficients reconstruct the starting radius',
      'profile-graph-help',
    );
  stage.append(denseLinks(positioned));
  for (const [l, col] of positioned.entries())
    for (const p of col) {
      const outside = l === 0 || l === last,
        kind = l === last ? 'output' : l === 0 ? 'derived' : 'hidden';
      const g = svg('g', { class: 'net-unit net-' + kind, 'data-unit': p.key });
      g.append(
        svg('title', {}, p.name),
        svg('circle', { cx: p.x, cy: p.y, r: narrow ? 9 : 10, class: 'net-hit' }),
      );
      if (outside) {
        const isInput = l === 0;
        const txt = narrow ? p.short : p.name + ' · ' + p.size;
        label(g, p.x + (isInput ? -9 : 9), p.y + 3.5, txt, 'net-label', isInput ? 'end' : 'start');
      }
      g.append(svg('circle', { cx: p.x, cy: p.y, r: narrow ? 3.3 : 4.8, class: 'net-dot' }));
      stage.append(g);
    }
  root.setAttribute('viewBox', '0 0 ' + width + ' 253');
  root.classList.toggle('net-small', narrow);
  root.classList.toggle('net-tight', tight);
  root.setAttribute(
    'aria-label',
    networkNames[key] +
      ' network. ' +
      spec.inputs +
      ' prepared features, ' +
      spec.hidden.length +
      ' hidden layers with ' +
      spec.hidden[0] +
      ' neurons each, ' +
      spec.outputs +
      ' output coefficients.',
  );
  root.replaceChildren(stage);
  highlightDetail(root, selection);
}

function highlightDetail(root, key) {
  traceNetwork(root, key);
  root
    .querySelector('.profile-linear-link')
    ?.classList.toggle('is-traced', key.startsWith('in-') || key.startsWith('out-'));
}

function stages(family, row, specs) {
  const hard = row.route === 'hard',
    cool = row.route === 'cold';
  const core = rounded(coreMass(family, row)) + ' M⊕',
    env = frac(envelope(family));
  const result = [
    {
      key: 'inputs',
      title: 'Planet inputs',
      sub: '9 properties',
      note:
        'This example has a ' +
        core +
        ' core, a ' +
        env +
        ' water-plus-gas envelope and an equilibrium temperature of ' +
        rounded(family.raw[4]) +
        ' K. The nine physical inputs are used throughout the calculation.',
    },
  ];
  if (hard) {
    result.push(
      {
        key: 'initial',
        title: 'Starting density',
        sub: 'Material equations',
        note: 'The equations of state give an initial solid density. Integrating shell volumes gives starting radii, and irradiation sets an atmospheric starting state.',
      },
      {
        key: 'iterate',
        title: 'Density iteration',
        sub: 'Accelerated solve',
        note: 'The solver updates density, radius and atmospheric temperature together. It damps the early steps, then uses recent steps to speed convergence when the update passes stability checks.',
      },
      {
        key: 'checks',
        title: 'Shell checks',
        sub: 'Pressure and radius',
        note: 'The final check orders radii outward and pressures inward. Larger pressure inconsistencies trigger hydrostatic integration. A large radius reversal can trigger the reference structure solver.',
      },
    );
  } else {
    for (const key of ['r', 'rho', 'T']) {
      const spec = specs[key];
      result.push({
        key,
        title: networkNames[key] + ' estimate',
        sub: spec.hidden.length + ' layers × ' + spec.hidden[0],
        net: true,
        note:
          key === 'r'
            ? 'A network predicts coefficients for the solid and envelope shapes. A separate predicted transit radius anchors the outer edge. Open the radius network to trace its layers.'
            : 'The planet properties and starting radius curve provide ' +
              spec.inputs +
              ' features. The ' +
              networkNames[key].toLowerCase() +
              ' network predicts ' +
              spec.outputs +
              ' coefficients for the three material layers.',
      });
    }
    result.push({
      key: 'physics',
      title: 'Shell equations',
      sub: cool ? 'March 500 envelope levels' : 'Reuse atmospheric state',
      note:
        (cool
          ? 'Below 625 K, intermediate updates march through the 500 envelope levels. '
          : 'The warm branch updates the atmosphere using successive integral estimates. ') +
        'Radius, density and temperature are refined together. Each update reuses the atmospheric state and the interval containing the transit surface. A final check enforces shell ordering.',
    });
  }
  result.push({
    key: 'outputs',
    title: 'Interior profiles',
    sub: '6 curves',
    note: 'Pressure follows from the overlying shell weights, gravity from enclosed mass and radius, and optical depth from opacity through the envelope. Select an output curve below to see this planet.',
  });
  return result;
}

function drawFlowLinks(flow, hard, selected) {
  const wires = flow.querySelector('svg.profile-wires'),
    box = flow.getBoundingClientRect();
  if (!wires || !box.width) return;
  const entries = Array.from(flow.querySelectorAll('[data-stage]'), (b) => [
    b.dataset.stage,
    b.getBoundingClientRect(),
  ]);
  const boxes = Object.fromEntries(entries);
  const vertical = getComputedStyle(flow).getPropertyValue('--profile-flow-axis').trim() === 'vertical';
  const links = hard
    ? [
        ['inputs', 'initial'],
        ['initial', 'iterate'],
        ['iterate', 'checks'],
        ['checks', 'outputs'],
      ]
    : [
        ['inputs', 'r'],
        ['r', 'rho'],
        ['r', 'T'],
        ['r', 'physics'],
        ['rho', 'physics'],
        ['T', 'physics'],
        ['physics', 'outputs'],
      ];
  const group = svg('g');
  for (const [from, to] of links) {
    const a = boxes[from],
      b = boxes[to];
    const x1 = (vertical ? a.x + a.width / 2 : a.right) - box.x,
      y1 = (vertical ? a.bottom : a.y + a.height / 2) - box.y;
    const x2 = (vertical ? b.x + b.width / 2 : b.left) - box.x,
      y2 = (vertical ? b.y : b.y + b.height / 2) - box.y;
    const mid = vertical ? (y1 + y2) / 2 : (x1 + x2) / 2;
    const path = vertical
      ? `M${x1},${y1} C${x1},${mid} ${x2},${mid} ${x2},${y2 - 3}`
      : `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2 - 3},${y2}`;
    const edge = svg('g', {
      class: 'profile-edge' + (selected && (from === selected || to === selected) ? ' is-traced' : ''),
      'data-from': from,
      'data-to': to,
    });
    edge.append(
      svg('path', { d: path }),
      svg('path', {
        class: 'profile-arrow',
        d: vertical ? `M${x2 - 2.6},${y2 - 6} l2.6,4 2.6,-4` : `M${x2 - 6},${y2 - 2.6} l4,2.6 -4,2.6`,
      }),
    );
    group.append(edge);
  }
  // Trace the shared physical inputs separately from the curves passed between stages.
  for (const to of hard ? ['iterate'] : ['rho', 'T', 'physics']) {
    if (selected !== 'inputs' && selected !== to) continue;
    const a = boxes.inputs,
      b = boxes[to],
      far = to === 'T';
    let d, tip;
    if (vertical) {
      const rail = far ? box.width - 3 : 3,
        x = (far ? b.right : b.left) - box.x,
        y = b.y + b.height / 2 - box.y,
        sign = far ? -1 : 1;
      d = `M${(far ? a.right : a.left) - box.x},${a.y + a.height / 2 - box.y} H${rail} V${y} H${x - 3 * sign}`;
      tip = `M${x - 6 * sign},${y - 2.5} l${4 * sign},2.5 ${-4 * sign},2.5`;
    } else {
      const rail = far ? box.height - 3 : 3,
        x = b.x + b.width / 2 - box.x,
        y = (far ? b.bottom : b.top) - box.y,
        sign = far ? -1 : 1;
      d = `M${a.x + a.width / 2 - box.x},${(far ? a.bottom : a.top) - box.y} V${rail} H${x} V${y - 3 * sign}`;
      tip = `M${x - 2.5},${y - 6 * sign} l2.5,${4 * sign} 2.5,${-4 * sign}`;
    }
    const shared = svg('g', { class: 'profile-shared-edge', 'data-from': 'inputs', 'data-to': to });
    shared.append(svg('path', { d }), svg('path', { d: tip, class: 'profile-arrow' }));
    group.append(shared);
  }
  wires.setAttribute('viewBox', '0 0 ' + box.width + ' ' + box.height);
  wires.replaceChildren(group);
}

function curveGeometry(field, family, row) {
  const shells = field === 'tau' ? family.shells.filter((i) => i >= 500) : family.shells;
  const final = row.final[field],
    initial = row.initial?.[field];
  const log = ['P', 'rho', 'tau'].includes(field);
  const convert = log ? Math.log10 : (v) => v;
  const all = initial ? [...final, ...initial] : final;
  const lo = log ? Math.floor(convert(Math.min(...all))) : 0;
  const max = convert(Math.max(...all));
  const unit = 10 ** Math.floor(Math.log10(Math.max(Math.abs(max), 1e-9)));
  const hi = log ? Math.max(lo + 1, Math.ceil(max)) : Math.max(unit, Math.ceil(max / unit) * unit);
  function path(values, x, y) {
    return values
      .map((v, i) => (!i ? 'M' : 'L') + x(shells[i]).toFixed(2) + ' ' + y(convert(v)).toFixed(2))
      .join(' ');
  }
  return { shells, initial, final, log, lo, hi, path };
}

function drawCurve(root, field, family, row) {
  const width = root.clientWidth;
  if (!width) return;
  const { shells, initial, final, log, lo, hi, path } = curveGeometry(field, family, row);
  const left = width < 420 ? 41 : 54,
    right = width - 13,
    top = 23,
    bottom = 119;
  const x = (j) => left + ((right - left) * (j - shells[0])) / (999 - shells[0]);
  const y = (v) => bottom - ((v - lo) * (bottom - top)) / (hi - lo);
  const group = svg('g', { 'aria-hidden': 'true' }),
    meta = quantities[field];
  const ticks = log ? [lo, Math.round((lo + hi) / 2), hi] : [lo, hi / 2, hi];
  label(
    group,
    left,
    14,
    meta.name + (meta.unit ? ' (' + meta.unit + ')' : '') + (log ? ' · log scale' : ''),
    'profile-plot-title',
    'start',
  );
  for (const value of new Set(ticks)) {
    group.append(
      svg('line', { x1: left, x2: right, y1: y(value), y2: y(value), class: 'profile-plot-grid' }),
    );
    label(group, left - 5, y(value) + 3, rounded(log ? 10 ** value : value), 'profile-plot-tick', 'end');
  }
  for (const j of field === 'tau' ? [500, 750, 999] : [0, 500, 999]) {
    if (j === 500 && field !== 'tau')
      group.append(
        svg('line', { x1: x(j), x2: x(j), y1: top, y2: bottom, class: 'profile-plot-boundary' }),
      );
    label(
      group,
      x(j),
      bottom + 15,
      j + (j === 0 ? ' · centre' : j === 500 ? ' · envelope base' : j === 999 ? ' · transit' : ''),
      'profile-plot-tick',
      j === shells[0] ? 'start' : j === 999 ? 'end' : 'middle',
    );
  }
  group.append(svg('path', { d: path(final, x, y), class: 'profile-demo-final' }));
  if (initial) group.append(svg('path', { d: path(initial, x, y), class: 'profile-demo-initial' }));
  label(group, (left + right) / 2, bottom + 29, 'Shell index', 'profile-plot-tick');
  root.setAttribute('viewBox', '0 0 ' + width + ' 155');
  root.setAttribute(
    'aria-label',
    meta.name +
      ' from shell ' +
      shells[0] +
      ' to shell 999. ' +
      (initial ? 'Dashed neural starting estimate and solid final curve.' : 'Solid physical solution.') +
      ' Use the arrow keys to inspect a shell.',
  );
  const cursor = svg('g', { visibility: 'hidden', 'aria-hidden': 'true' });
  cursor.append(
    svg('line', { y1: top, y2: bottom, class: 'profile-shell-guide' }),
    svg('circle', { r: 3.8, class: 'profile-shell-point' }),
  );
  root.replaceChildren(group, cursor);
  return {
    shells,
    final,
    initial,
    x,
    y: (v) => y(log ? Math.log10(v) : v),
    left,
    right,
    top,
    bottom,
    cursor,
  };
}

export class ProfileDiagram {
  constructor() {
    this.view = 'path';
    this.field = 'r';
    this.trace = '';
    this.offset = 0;
    this.flow = $('profile-flow');
    this.net = $('profile-neurons');
    this.curve = $('profile-example-curve');
    this.traceSelect = $('profile-trace');
    $('profile-diagram-retry').onclick = () => this.load();
    $('profile-example-case').onchange = (e) => this.chooseFamily(e.target.value);
    $('profile-example-mass').oninput = (e) => this.chooseMass(e.target.valueAsNumber);
    $('profile-diagram-views').onclick = (e) => {
      const b = e.target.closest('[data-view]');
      if (b && !b.disabled) this.showView(b.dataset.view);
    };
    this.flow.onclick = (e) => {
      const stage = e.target.closest('[data-stage]')?.dataset.stage;
      if (!stage) return;
      if (networkNames[stage]) {
        this.showView(stage);
        $('profile-diagram-views')
          .querySelector('[data-view="' + stage + '"]')
          .focus({ preventScroll: true });
      } else this.select(stage);
    };
    this.net.onclick = (e) => {
      const unit = e.target.closest('[data-unit]')?.dataset.unit;
      if (unit) this.select(unit === this.trace ? '' : unit);
    };
    this.traceSelect.onchange = (e) => this.select(e.target.value);
    $('profile-neuron-window').onchange = (e) => {
      this.offset = Number(e.target.value);
      this.showView(this.view, '', false);
    };
    $('profile-example-fields').onclick = (e) => {
      const field = e.target.closest('[data-field]')?.dataset.field;
      if (field) this.showField(field);
    };
    const point = (e) => {
      if (!this.chart) return;
      const b = this.curve.getBoundingClientRect(),
        x = e.clientX - b.left,
        y = e.clientY - b.top;
      const c = this.chart;
      if (x < c.left || x > c.right || y < c.top || y > c.bottom) return this.inspectShell(null);
      const target = c.shells[0] + ((x - c.left) / (c.right - c.left)) * (999 - c.shells[0]);
      this.inspectShell(
        c.shells.reduce((best, v) => (Math.abs(v - target) < Math.abs(best - target) ? v : best)),
      );
    };
    this.curve.onpointerdown = this.curve.onpointermove = point;
    this.curve.onpointerleave = (e) => {
      if (e.pointerType !== 'touch') this.inspectShell(null);
    };
    this.curve.onblur = () => this.inspectShell(null);
    this.curve.onkeydown = (e) => {
      if (!this.chart) return;
      const s = this.chart.shells,
        i = s.indexOf(this.shell);
      const targets = {
        ArrowLeft: s[Math.max(0, (i < 0 ? s.length - 1 : i) - 1)],
        ArrowRight: s[Math.min(s.length - 1, i + 1)],
        Home: s[0],
        End: s.at(-1),
        Escape: null,
      };
      if (!(e.key in targets) || (e.key === 'Escape' && this.shell == null)) return;
      e.preventDefault();
      this.inspectShell(targets[e.key], true);
    };
    this.resize = new ResizeObserver(() => {
      this.drawDiagram();
      this.renderCurve();
    });
    for (const el of [this.flow, this.net, this.curve]) this.resize.observe(el);
  }
  async load() {
    if (this.data || this.loading) return;
    this.loading = true;
    const status = $('profile-diagram-status'),
      retry = $('profile-diagram-retry');
    status.hidden = false;
    status.textContent = 'Loading the profile diagram…';
    retry.hidden = true;
    try {
      const data = await loadAsset('./data/profile-diagram.json');
      if (
        data.schema !== 1 ||
        data.provenance?.model !== jointModel ||
        !data.families?.length ||
        !Object.keys(networkNames).every((k) => supportsNetwork(data.networks?.[k], k))
      )
        throw Error();
      $('profile-example-case').replaceChildren(...data.families.map((f) => new Option(f.name, f.key)));
      const widths = data.networks.r.hidden[0];
      $('profile-neuron-window').replaceChildren(
        ...Array.from(
          { length: Math.ceil(widths / groupSize) },
          (_, j) =>
            new Option(j * groupSize + 1 + '–' + Math.min(widths, (j + 1) * groupSize), j * groupSize),
        ),
      );
      $('profile-example-fields').replaceChildren(
        ...fieldNames.map((key) => {
          const b = node('button', null, quantities[key].name);
          b.type = 'button';
          b.dataset.field = key;
          b.append(svg('svg', { viewBox: '0 0 54 20', 'aria-hidden': 'true' }));
          return b;
        }),
      );
      this.data = data;
      $('profile-model-guide').hidden = false;
      this.chooseFamily(data.families[0].key);
      status.hidden = true;
    } catch {
      this.data = this.row = this.chart = null;
      $('profile-model-guide').hidden = true;
      status.textContent = 'The profile architecture examples could not be loaded.';
      retry.hidden = false;
    } finally {
      this.loading = false;
    }
  }
  chooseFamily(key) {
    this.family = this.data.families.find((f) => f.key === key);
    const masses = this.family.rows.map((r) => r.mass);
    const slider = $('profile-example-mass');
    slider.min = masses[0];
    slider.max = masses.at(-1);
    slider.value = this.family.raw[0];
    this.chooseMass(slider.valueAsNumber);
  }
  chooseMass(mass) {
    this.row = this.family.rows.find((r) => r.mass === mass);
    const family = this.family,
      row = this.row;
    $('profile-example-mass-value').textContent = mass + ' M⊕';
    $('profile-example-mass').setAttribute('aria-valuetext', mass + ' Earth masses');
    const route = routeName(family, row);
    if ($('profile-example-route').textContent !== route) $('profile-example-route').textContent = route;
    $('profile-output-info').textContent = mass + ' M⊕ · ' + rounded(family.raw[4]) + ' K';
    this.steps = stages(family, row, this.data.networks);
    this.buildFlow();
    this.inputs();
    this.showView(row.route === 'hard' ? 'path' : this.view, this.trace, false);
    this.showField(this.field);
  }
  buildFlow() {
    this.flow.dataset.route = this.row.route;
    const wires = svg('svg', { class: 'profile-wires', 'aria-hidden': 'true' });
    this.flow.replaceChildren(
      wires,
      ...this.steps.map((step) => {
        const b = node('button', 'profile-step' + (step.net ? ' profile-neural-step' : ''));
        b.type = 'button';
        b.dataset.stage = step.key;
        b.style.gridArea = step.key;
        b.setAttribute('aria-controls', step.net ? 'profile-neurons' : 'profile-trace-note');
        if (step.net) b.append(miniature(this.data.networks[step.key].hidden.length));
        b.append(node('strong', null, step.title), node('small', null, step.sub));
        b.setAttribute(
          'aria-label',
          (step.net ? 'Open the network for ' : 'Inspect ') + step.title.toLowerCase(),
        );
        return b;
      }),
    );
  }
  inputs() {
    const [, c, w, g, t, l, s, si, mg] = this.family.raw;
    const terms = [
      ['Total mass', this.row.mass + ' M⊕'],
      ['Core share excluding H/He', frac(c)],
      ['Water share excluding H/He', frac(w)],
      ['Hydrogen–helium mass fraction', frac(g)],
      ['Equilibrium temperature', rounded(t) + ' K'],
      ['Internal luminosity', rounded(l * 1e14) + ' W'],
      ['Atomic sulphur fraction in core', frac(s)],
      ['Silica mole fraction in mantle', frac(si)],
      ['Magnesia mole fraction in mantle', frac(mg)],
    ];
    $('profile-physical-inputs').replaceChildren(
      ...terms.map(([k, v]) => {
        const div = node('div');
        div.append(node('dt', null, k), node('dd', null, v));
        return div;
      }),
    );
  }
  showView(view, trace = '', followField = true) {
    this.view = view;
    const whole = view === 'path';
    this.flow.hidden = !whole;
    this.net.toggleAttribute('hidden', whole);
    $('profile-window-label').hidden = whole;
    for (const b of $('profile-diagram-views').querySelectorAll('button')) {
      b.disabled = this.row.route === 'hard' && b.dataset.view !== 'path';
      b.setAttribute('aria-pressed', String(b.dataset.view === view));
    }
    if (whole) {
      this.traceSelect.replaceChildren(
        new Option('Whole path', ''),
        ...this.steps.map((s) => new Option(s.title, s.key)),
      );
    } else {
      const spec = this.data.networks[view];
      this.columns = networkColumns(view, spec, this.offset);
      this.traceSelect.replaceChildren(
        new Option('Whole network', ''),
        ...this.columns.map((col, l) => {
          const g = node('optgroup');
          g.label =
            l === 0
              ? 'Feature groups'
              : l === this.columns.length - 1
                ? 'Coefficient groups'
                : 'Hidden layer ' + l;
          g.append(...col.map((p) => new Option(p.name, p.key)));
          return g;
        }),
      );
      if (followField) this.showField(view);
    }
    this.select([...this.traceSelect.options].some((o) => o.value === trace) ? trace : '');
    if (!whole) this.drawDiagram();
  }
  select(key) {
    this.trace = key;
    this.traceSelect.value = key;
    let note;
    if (this.view === 'path') {
      for (const b of this.flow.querySelectorAll('[data-stage]')) {
        const active = b.dataset.stage === key;
        b.classList.toggle('profile-selected-step', active);
        if (!networkNames[b.dataset.stage]) b.setAttribute('aria-pressed', String(active));
      }
      drawFlowLinks(this.flow, this.row.route === 'hard', key);
      const step = this.steps.find((s) => s.key === key);
      note = step?.note;
      if (!note) {
        if (this.row.route === 'hard')
          note =
            (envelope(this.family) < 0.002
              ? 'The water-plus-gas envelope is ' + frac(envelope(this.family)) + ', below 0.2%.'
              : 'The core is ' + rounded(coreMass(this.family, this.row)) + ' M⊕, at or above 5 M⊕.') +
            ' This path starts directly from physical densities. Select a stage to trace it.';
        else
          note =
            rounded(this.family.raw[4]) +
            (this.row.route === 'cold'
              ? ' K is below 625 K, so the atmosphere is corrected layer by layer. '
              : ' K selects the warm atmospheric update. ') +
            'The nine properties and starting radius feed the material networks and shell equations.';
      }
    } else {
      highlightDetail(this.net, key);
      const unit = this.columns.flat().find((p) => p.key === key);
      const spec = this.data.networks[this.view];
      const cut = spec.temperatureEdges?.filter((k) => this.family.raw[4] >= k).length;
      note =
        unit?.note ??
        (this.view === 'r'
          ? 'The ' +
            rounded([300, ...spec.temperatureEdges][cut]) +
            '–' +
            rounded([...spec.temperatureEdges, 2400][cut]) +
            ' K radius network predicts 31 coefficients for the solid and envelope shapes.'
          : 'Coefficients mix learned shapes in the core, mantle and envelope. The dashed line adds a linear contribution from the inputs.') +
          ' Eight of the ' +
          spec.hidden[0] +
          ' neurons in each hidden layer are shown. Select a dot to trace it.';
    }
    if ($('profile-trace-note').textContent !== note) $('profile-trace-note').textContent = note;
  }
  showField(key) {
    this.field = key;
    const row = this.row,
      family = this.family;
    for (const b of $('profile-example-fields').querySelectorAll('button')) {
      const k = b.dataset.field;
      b.setAttribute('aria-pressed', String(k === key));
      const g = curveGeometry(k, family, row);
      const x = (j) => 2 + (50 * (j - g.shells[0])) / (999 - g.shells[0]);
      const y = (v) => 18 - (16 * (v - g.lo)) / (g.hi - g.lo);
      b.querySelector('svg').replaceChildren(svg('path', { d: g.path(g.final, x, y) }));
    }
    $('profile-seed-key').hidden = !row.initial?.[key];
    this.renderCurve();
  }
  renderCurve() {
    if (!this.row) return;
    this.chart = drawCurve(this.curve, this.field, this.family, this.row);
    if (this.chart) this.inspectShell(this.chart.shells.includes(this.shell) ? this.shell : null);
  }
  inspectShell(shell, announce = false) {
    if (!this.chart) return;
    const c = this.chart,
      meta = quantities[this.field],
      i = c.shells.indexOf(shell);
    this.shell = i < 0 ? null : shell;
    c.cursor.setAttribute('visibility', i < 0 ? 'hidden' : 'visible');
    const unit = meta.unit ? ' ' + meta.unit : '';
    const readout = $('profile-transit-value');
    readout.setAttribute('aria-live', announce ? 'polite' : 'off');
    if (i < 0) {
      readout.textContent = 'At transit · ' + rounded(c.final.at(-1)) + unit;
      return;
    }
    const x = c.x(shell),
      line = c.cursor.firstElementChild,
      dot = c.cursor.lastElementChild;
    line.setAttribute('x1', x);
    line.setAttribute('x2', x);
    dot.setAttribute('cx', x);
    dot.setAttribute('cy', c.y(c.final[i]));
    readout.textContent =
      'Shell ' +
      shell +
      ' · final ' +
      rounded(c.final[i]) +
      unit +
      (c.initial ? ' · start ' + rounded(c.initial[i]) + unit : '');
  }
  drawDiagram() {
    if (!this.row) return;
    if (this.view === 'path') drawFlowLinks(this.flow, this.row.route === 'hard', this.trace);
    else drawNetwork(this.net, this.view, this.data.networks[this.view], this.columns, this.trace);
  }
}
