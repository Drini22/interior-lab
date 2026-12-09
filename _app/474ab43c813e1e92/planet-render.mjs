import { stellarRGB } from './orbit-surfaces.mjs';
import { makeGlobe, cloudDecks, rockySurface, cutMaterials } from './planet-textures.mjs';

const clamp = (x, low = 0, high = 1) => Math.max(low, Math.min(high, x));
const mix = (a, b, f) => a + (b - a) * f;

// Fixed SDR exposure for the illustrated materials. Use the same Kelvin scale
// for every draw, including cold cores and the dark outer envelope.
const emission = [
  [0, 0, 0, 0], [700, 0, 0, 0], [1400, 60, 8, 1], [2600, 139, 36, 4],
  [5000, 211, 91, 16], [8000, 241, 155, 58], [11000, 249, 217, 170],
  [15000, 251, 238, 218], [24000, 250, 247, 241],
];
function thermalPalette(temperatures) {
  const rgb = new Float32Array(temperatures.length * 3);
  for (let i = 0; i < temperatures.length; i++) {
    const kelvin = temperatures[i];
    let j = 1;
    while (j < emission.length - 1 && kelvin > emission[j][0]) j++;
    const a = emission[j - 1], b = emission[j], f = clamp((kelvin - a[0]) / (b[0] - a[0]));
    for (let c = 0; c < 3; c++) rgb[3 * i + c] = mix(a[1 + c], b[1 + c], f);
  }
  return rgb;
}

// Keep hot metal and incandescent silicate distinguishable on an 8-bit display.
// The shoulder has unit slope at the join and is fixed across planets and draws.
function displayChannel(value) {
  const knee = 215, headroom = 255 - knee;
  if (value <= knee) return value;
  const excess = value - knee;
  return knee + headroom * excess / (headroom + excess);
}

export class PlanetRenderer {
  render({ key, starTemperature, scene, cut, size }) {
    if (key !== this.globe?.key || size !== this.globe?.size)
      this.globe = makeGlobe(key, size, this.globe?.geometry);
    const globe = this.globe, pixels = new Uint8ClampedArray(4 * size * size);
    const { alpha, limb } = globe.geometry;
    const { structure: g, inputs, temperature, envelopeOpacity, scaleHeight } = scene.profile ?? {};
    const core = g ? g.coreRadius / g.surface : 0, solid = g ? g.solidRadius / g.surface : 1;
    const palette = cut && temperature ? thermalPalette(temperature) : null;
    const steps = palette ? temperature.length / 3 : 0;
    const invCore = 1 / (core || 1), invMantle = 1 / (solid - core || 1), invEnvelope = 1 / (1 - solid || 1);
    const wet = scene.water / (scene.water + scene.gas || 1);
    // A known opaque deck sets the visible surface independently of the interior fit.
    const acidClouds = scene.cloudDeck === 'sulfuric-acid';
    const cloudCover = acidClouds ? 1 : clamp(0.30 * Math.log1p(1000 * scene.gas) + 0.75 * scene.water +
      (g ? 1.6 * (1 - solid) : 0));
    if (cloudCover > 0 && !globe.clouds) Object.assign(globe, cloudDecks(globe));
    if (cloudCover < 1 && !globe.stone) Object.assign(globe, rockySurface(globe));
    if (palette && !globe.cutRadius) Object.assign(globe, cutMaterials(globe));
    const hot = clamp((scene.teq - 480) / 1450);
    const gravity = 9.81 * scene.mass / (scene.radius * scene.radius);
    const molarMass = 1 / (wet / 0.018015 + (1 - wet) / 0.00223);
    const idealHeight = 8.314 * scene.teq / (molarMass * gravity * scene.radius * 6.371e6);
    const height = Number.isFinite(scaleHeight) && scaleHeight >= 0 ? scaleHeight : idealHeight;
    const haze = cloudCover * clamp(4 * Math.sqrt(height), 0, 0.75);
    const surfaceHeat = temperature ? thermalPalette(temperature.subarray(-1)) : [0, 0, 0];
    const star = stellarRGB(starTemperature).map((channel) => 0.70 + 0.30 * channel / 255);
    const sulfur = inputs?.[6] ?? 0.1, silica = inputs?.[7] ?? 0.42;
    const magnesia = inputs?.[8] ?? 0.38;
    const cloudLow = acidClouds ? [204, 190, 158] : [mix(31, 107, hot) + 10 * wet, mix(74, 70, hot), mix(113, 65, hot)];
    const cloudBank = acidClouds ? [232, 219, 187] : [163 + 43 * hot, 184 - 18 * hot, 205 - 36 * hot];
    const cloudTop = acidClouds ? [249, 241, 218] : [242 + 7 * hot, 239 - 11 * hot, 232 - 21 * hot];
    const cloudLight = acidClouds ? globe.geometry.light : globe.cloudLight;
    const rockTint = [1.02 + 0.14 * hot, 0.89 + 0.10 * silica, 0.81 + 0.13 * magnesia];
    for (let i = 0; i < alpha.length; i++) {
      const dst = i * 4, section = !!palette && globe.cutRadius[i] >= 0;
      pixels[dst + 3] = section ? globe.cutAlpha[i] : alpha[i];
      if (!pixels[dst + 3]) continue;
      if (!section) {
        const rocky = cloudCover < 1 ? (1 - cloudCover) * (48 + 151 * clamp(globe.stone[i])) * globe.rockLight[i] : 0;
        let red = rocky * rockTint[0], green = rocky * rockTint[1], blue = rocky * rockTint[2];
        if (cloudCover > 0) {
          const bank = clamp(0.49 + (globe.clouds[i] - 0.44) * (1.20 - 0.43 * haze));
          const wisp = clamp(globe.wisps[i] * (1.18 - 0.38 * haze)), light = cloudCover * cloudLight[i];
          red += light * mix(mix(cloudLow[0], cloudBank[0], bank), cloudTop[0], wisp);
          green += light * mix(mix(cloudLow[1], cloudBank[1], bank), cloudTop[1], wisp);
          blue += light * mix(mix(cloudLow[2], cloudBank[2], bank), cloudTop[2], wisp);
        }
        const rim = limb[i] * (31 + 127 * haze);
        pixels[dst] = displayChannel(star[0] * red + 0.74 * rim + 0.35 * surfaceHeat[0]);
        pixels[dst + 1] = displayChannel(star[1] * green + 0.90 * rim + 0.35 * surfaceHeat[1]);
        pixels[dst + 2] = displayChannel(star[2] * blue + rim + 0.35 * surfaceHeat[2]);
        continue;
      }
      const r = globe.cutRadius[i];
      const layer = r < core ? 0 : r < solid ? 1 : 2;
      const depth = clamp(layer === 0 ? r * invCore : layer === 1 ? (r - core) * invMantle : (r - solid) * invEnvelope);
      const shell = Math.round(depth * (steps - 1)), band = 3 * (layer * steps + shell);
      const lit = globe.face[i];
      let red, green, blue, glow;
      if (layer === 0) {
        // Compressed iron: broad, almost white emission with a fine metallic grain.
        const finish = clamp((globe.metal[i] / 255 - 0.5) * 1.55 + 0.5);
        glow = (0.67 + 0.63 * finish) * (0.86 + 0.14 * lit);
        red = (40 + 29 * finish) * lit;
        green = (37 + 30 * finish + 12 * sulfur) * lit;
        blue = (40 + 28 * finish) * lit;
      } else if (layer === 1) {
        // Folded silicates. Surface texture modulates radiance, never the model temperature.
        const fabric = globe.fold[i] / 255, filament = globe.seam[i] / 255;
        glow = (0.29 + 0.85 * fabric + 0.57 * filament) * (0.69 + 0.31 * lit);
        red = (44 + 40 * fabric + 11 * silica) * lit;
        green = (22 + 27 * fabric + 9 * magnesia) * lit;
        blue = (16 + 14 * fabric) * lit;
      } else {
        const mist = (0.75 + 0.47 * globe.strata[i] / 255) * lit;
        const outer = (0.74 + 0.26 * depth) * (0.82 + 0.18 * envelopeOpacity[shell]);
        glow = (0.16 + 0.49 * (1 - depth) ** 3) * mist;
        red = (25 + 19 * hot + 12 * wet) * mist * outer;
        green = (81 + 32 * wet) * mist * outer;
        blue = (107 + 13 * wet - 24 * hot) * mist * outer;
      }
      pixels[dst] = displayChannel(red + glow * palette[band]);
      pixels[dst + 1] = displayChannel(green + glow * palette[band + 1]);
      pixels[dst + 2] = displayChannel(blue + glow * palette[band + 2]);
    }
    return pixels;
  }
}
