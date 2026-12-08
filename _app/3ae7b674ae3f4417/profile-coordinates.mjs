export const defaultMode = { field: 'r', inverse: false, massFraction: true, radiusFraction: false };
// ρ₀ of the pure solid ε-Fe component in the P15 reference solver (kg/m³).
export const ironDensity = 8300;
const EARTH_MASS_KG = 5.9722e24,
  EARTH_RADIUS_M = 6.371e6;
const ironRadius = Math.cbrt((3 * EARTH_MASS_KG) / (4 * Math.PI * ironDensity)) / EARTH_RADIUS_M;
export function ironAt(x, mode, reference) {
  const M = mode.massFraction ? reference?.mass : 1;
  const R = mode.radiusFraction ? reference?.surface : 1;
  if (!(M > 0 && R > 0) || x < 0) return NaN;
  return mode.inverse ? ((x * R) / ironRadius) ** 3 / M : (ironRadius * Math.cbrt(x * M)) / R;
}

export function composition(g) {
  return [g.core, g.solid - g.core, 1 - g.solid];
}
export function layerEnds(g, mode) {
  if (mode.inverse) {
    const unit = mode.radiusFraction ? g.surface : 1;
    return [g.coreRadius / unit, g.solidRadius / unit, g.surface / unit];
  }
  const unit = mode.massFraction ? 1 : g.mass;
  return [g.core * unit, g.solid * unit, (1 - g.above) * unit];
}
export function layerSortBasis(mode) {
  return mode.inverse
    ? mode.radiusFraction
      ? 'fractional thickness'
      : 'radial thickness'
    : mode.massFraction
      ? 'mass fraction'
      : 'mass';
}
export function layerSize(g, part, basis) {
  if (basis === 'mass fraction' || basis === 'mass') {
    const fraction = part === 0 ? g.core : part === 1 ? g.solid - g.core : 1 - g.solid;
    return fraction * (basis === 'mass' ? g.mass : 1);
  }
  const extent =
    part === 0 ? g.coreRadius : part === 1 ? g.solidRadius - g.coreRadius : g.surface - g.solidRadius;
  return basis === 'fractional thickness' ? extent / g.surface : extent;
}
export const massDepth = (m) => -Math.log10(Math.max(Number.EPSILON / 2, 1 - m));
export function layerRecord(g, id, weight) {
  const { mass, core, solid, above, coreRadius, solidRadius, surface, water } = g;
  return { id, weight, mass, core, solid, above, coreRadius, solidRadius, surface, water };
}
