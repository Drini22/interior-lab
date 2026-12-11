export const fields = [
  { key: 'mass', label: 'Planet mass', unit: 'M⊕', lo: 0.5, hi: 15, step: 0.01 },
  { key: 'radius', label: 'Planet radius', unit: 'R⊕', lo: 0.3, hi: 20, step: 0.005 },
  { key: 'period', label: 'Orbital period', unit: 'd', lo: 0, positive: true },
  { key: 'star_mass', label: 'Stellar mass', unit: 'M☉', lo: 0.1, hi: 1.5 },
  { key: 'star_radius', label: 'Stellar radius', unit: 'R☉', lo: 0.1, hi: 5 },
  { key: 'teff', label: 'Effective temperature', unit: 'K', lo: 100, hi: 10000 },
  { key: 'age', label: 'Stellar age', unit: 'Gyr', lo: 0.1 },
  { key: 'feh', label: '[Fe/H]', unit: 'dex' },
  { key: 'sih', label: '[Si/H]', unit: 'dex' },
  { key: 'mgh', label: '[Mg/H]', unit: 'dex' },
];
export function fromCase(c) {
  const values = {
    name: c.title,
    mass: c.shown.mass,
    radius: c.shown.radius,
    mass_error: c.shown.mass_error,
    radius_error: c.shown.radius_error,
  };
  for (const { key } of fields.slice(2)) {
    const [value, error] = c.measured[key.replace('star_', '')];
    values[key] = value;
    values[key + '_error'] = error;
  }
  return values;
}
export function validate(v) {
  if (!String(v.name ?? '').trim()) return 'Enter a name for this system.';
  for (const { key, label, lo, hi, positive } of fields) {
    const x = v[key],
      err = v[key + '_error'];
    if (
      !Number.isFinite(x) ||
      (lo !== undefined && (x < lo || (positive && x === lo))) ||
      (hi !== undefined && x > hi)
    ) {
      return (
        'Check ' +
        label.toLowerCase() +
        (lo !== undefined && hi !== undefined ? ' (' + lo + '–' + hi + ').' : '.')
      );
    }
    if (!Number.isFinite(err) || err < 0 || (key === 'radius' && err === 0))
      return (
        'Enter a valid uncertainty for ' +
        label.toLowerCase() +
        (key === 'radius' ? ' greater than zero.' : '.')
      );
  }
  if ((6 * v.period_error) / v.period >= 0.05)
    return 'This sampler requires orbital-period uncertainty below 0.833% of the period.';
  return '';
}
export function parameters(v, k) {
  const si = 10 ** (v.sih + k.SIH_SUN - v.feh - k.FEH_SUN),
    mg = 10 ** (v.mgh + k.MGH_SUN - v.feh - k.FEH_SUN);
  const mean = [v.star_mass * k.MSUN_MJUP, v.star_radius, v.teff, si, mg, v.age];
  const sd = [
    v.star_mass_error * k.MSUN_MJUP,
    v.star_radius_error,
    v.teff_error,
    si * Math.hypot(v.sih_error, v.feh_error) * Math.LN10,
    mg * Math.hypot(v.mgh_error, v.feh_error) * Math.LN10,
    v.age_error,
  ];
  const floor = [0.1 * k.MSUN_MJUP, 0.1, 100, 0, 0, 0.1],
    ceiling = [1.5 * k.MSUN_MJUP, 5, 10000, 10, 10, Infinity];
  const low = mean.map((x, i) => Math.max(floor[i], x - 4 * sd[i])),
    high = mean.map((x, i) => Math.min(ceiling[i], x + 4 * sd[i]));
  if (
    ![...mean, ...sd, ...low, ...high].every(Number.isFinite) ||
    low.some((x, i) => x > high[i] || ((i === 3 || i === 4) && high[i] <= 0))
  )
    throw new Error(
      'Stellar abundances and uncertainties must overlap the supported positive Si/Fe and Mg/Fe ratios (up to 10).',
    );
  const m = v.mass / k.MJUP_MEARTH / mean[0] ** (2 / 3);
  const depth = 1e6 * ((v.radius * k.R_EARTH) / (v.star_radius * k.R_SUN)) ** 2;
  return Float64Array.from([
    ...mean,
    ...sd,
    ...low,
    ...high,
    v.period,
    m,
    (m * v.mass_error) / v.mass,
    v.period_error / v.period,
    depth,
    (depth * 2 * v.radius_error) / v.radius,
  ]);
}
export function semimajorAxis(v, k) {
  return Math.cbrt(
    (k.G * k.M_EARTH * k.MJUP_MEARTH * v.star_mass * k.MSUN_MJUP * (k.DAY * v.period) ** 2) /
      (4 * Math.PI ** 2),
  );
}
export function temperature(v, k) {
  return v.teff * Math.sqrt((v.star_radius * k.R_SUN) / (2 * semimajorAxis(v, k)));
}
