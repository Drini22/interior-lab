import { temperature } from './measurements.mjs';
import { number } from './posterior.mjs';

const $ = (id) => document.getElementById(id);
export function showSolarObservations(system, key, constants) {
  const { scenario, bodies } = system;
  const body = bodies.find((p) => p.key === key);
  const observed = bodies.filter((p) => p.observed);
  $('solar-sightline').textContent =
    'Two years of observations from 20 pc along the shared transit zone of Venus and Earth. The diagram includes all eight planets.';
  $('solar-body-note').hidden = !body;
  $('solar-body-note').textContent = !body
    ? ''
    : body.observed
      ? body.name + ' transits the Sun from this direction.'
      : body.name +
        ' is visible in the system diagram. Its orbit does not cross the Sun from this direction.';
  const obs = (p) => p.observed;
  const pair = (p, k, n) => number(obs(p)[k], n) + ' ± ' + number(obs(p)[k + '_error'], n);
  const rows = [
    ['Transits recorded', (p) => obs(p).transits],
    ['Injected depth (ppm)', (p) => number(obs(p).injectedDepth, 1)],
    ['Fitted depth (ppm)', (p) => pair(p, 'depth', 1)],
    ['Orbital period (d)', (p) => pair(p, 'period', 4)],
    ['Radius (R⊕)', (p) => pair(p, 'radius', 3)],
    ['RV mass (M⊕)', (p) => pair(p, 'mass', 3)],
    [
      'Equilibrium temperature (K)',
      (p) => number(temperature({ ...system.host, period: obs(p).period }, constants), 0),
    ],
    [
      'Interior model',
      (p) => (system.members.some((m) => m.key === p.key) ? 'Venus fit' : 'Outside calibration'),
    ],
  ];
  $('solar-values').replaceChildren(
    ...rows.map(([label, value]) => {
      const row = document.createElement('tr');
      const title = document.createElement('th');
      title.scope = 'row';
      title.textContent = label;
      row.append(title);
      for (const p of observed) {
        const td = row.insertCell();
        td.textContent = value(p);
        if (p.key === key) td.className = 'viewed-body';
      }
      return row;
    }),
  );
  $('solar-noise').textContent =
    'A Sun of V = ' +
    number(scenario.visual, 2) +
    ' at the centre of the 24-camera field. The assumed instrument noise is ' +
    number(scenario.instrumentPpm, 1) +
    ' ppm in one hour, with solar granulation of 40 ppm and a 9-minute correlation time. The forecast uses five-minute exposures and continuous coverage.';
  $('solar-dialog').showModal();
}
