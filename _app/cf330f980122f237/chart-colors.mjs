// Resolve the CSS palette once per appearance, including the RGB channels
// needed by the scatterplot rasterizer. Theme changes also invalidate its cached layers.
let cached;
export function chartColors() {
  const mode = document.documentElement.dataset.theme;
  if (cached && cached.mode === mode) return cached;
  const style = getComputedStyle(document.documentElement);
  const names = [
    'field',
    'hist',
    'strip',
    'grid',
    'text',
    'muted',
    'low',
    'mid',
    'high',
    'unselected',
    'median',
    'mean',
    'interval',
    'range',
    'reference',
    'original',
    'outline',
    'halo',
    'brush',
    'brush-fill',
    'range-fill',
    'inspection',
    'inspection-fill',
    'full',
    'prior',
    'likelihood',
    'selected',
    'neutral',
    'full-band',
    'selected-band',
    'neutral-band',
    'planet',
    'iron',
    'core',
    'mantle',
    'envelope',
    'bell',
    'bell-fill',
    'bell-centre',
  ];
  const colors = Object.fromEntries(
    names.map((n) => [n, style.getPropertyValue('--chart-' + n).trim()]),
  );
  colors.groups = [colors.low, colors.mid, colors.high];
  const rgbChannels = (color) => {
    const rgb = Number.parseInt(color.slice(1), 16);
    return [(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255];
  };
  colors.scatter = [colors.unselected, ...colors.groups].map(rgbChannels);
  colors.hostScatter = [colors.scatter[0], rgbChannels(colors.full)];
  colors.materials = [colors.core, colors.mantle, colors.envelope];
  colors.mode = mode;
  cached = colors;
  return colors;
}
