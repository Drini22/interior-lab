import { globeSeed, planetAlbedo } from './orbit-surfaces.mjs';

const TAU = 2 * Math.PI;
const clamp = (n, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, n));
const mix = (a, b, f) => a + (b - a) * f;
const smooth = (f) => f * f * (3 - 2 * f);

function randomStream(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

function noiseField(seed) {
  const tile = Float32Array.from({ length: 128 * 128 }, randomStream(seed));
  return (x, y, period = 128) => {
    const ix = Math.floor(x), iy = Math.floor(y);
    const u = smooth(x - ix), v = smooth(y - iy);
    const a = (iy & 127) * 128, b = ((iy + 1) & 127) * 128;
    const l = ix & (period - 1), r = (ix + 1) & (period - 1);
    return mix(mix(tile[a + l], tile[a + r], u), mix(tile[b + l], tile[b + r], u), v);
  };
}

// Longitude wraps. The two end rows are the poles. All map widths are powers of two.
function mapAt(map, width, height, u, v) {
  const x = u * width, y = clamp(v) * (height - 1);
  const ix = Math.floor(x), iy = Math.min(height - 2, Math.floor(y));
  const a = iy * width, b = a + width, l = ix & (width - 1), r = (ix + 1) & (width - 1);
  return mix(mix(map[a + l], map[a + r], x - ix), mix(map[b + l], map[b + r], x - ix), y - iy);
}

// Precompute a short backwards trajectory through a seeded stream function.
// Jets and local eddies shear the same cloud banks and their finer filaments.
function weatherMap(seed, noise) {
  const width = 256, height = 97, count = width * height;
  const random = randomStream(seed), belts = 4 + 2 * random(), phase = random();
  const eddies = Array.from({ length: 12 }, (_, i) => {
    const w = 0.018 + 0.032 * random(), h = 0.016 + 0.033 * random();
    return { u: (i + random()) / 12, v: 0.16 + 0.68 * random(), w, h,
      strength: (random() < 0.5 ? -1 : 1) * (0.65 + 0.90 * random()) * w * h };
  });
  const stream = new Float32Array(count), east = new Float32Array(count), south = new Float32Array(count);
  for (let j = 0, i = 0; j < height; j++) {
    const v = j / (height - 1);
    for (let k = 0; k < width; k++, i++) {
      const u = k / width, broad = noise(4 * u, 6 * v, 4) - 0.5;
      let psi = 0.0013 * Math.sin(TAU * (belts * v + phase + 0.15 * broad)) +
        0.0021 * broad + 0.00040 * (noise(8 * u, 11 * v, 8) - 0.5);
      for (const e of eddies) {
        let dx = u - e.u;
        dx = (dx - Math.round(dx)) / e.w;
        const dy = (v - e.v) / e.h, d = dx * dx + dy * dy;
        if (d < 7) psi += e.strength * Math.exp(-d);
      }
      stream[i] = psi * smooth(clamp(9 * Math.min(v, 1 - v)));
    }
  }
  for (let j = 1; j < height - 1; j++) {
    for (let k = 0; k < width; k++) {
      const row = j * width, i = row + k;
      east[i] = (stream[i + width] - stream[i - width]) * (height - 1) / 2;
      south[i] = (stream[row + ((k - 1) & (width - 1))] - stream[row + ((k + 1) & (width - 1))]) * width / 2;
    }
  }
  const du = new Float32Array(count), dv = new Float32Array(count);
  const step = -0.25;
  for (let i = 0; i < count; i++) {
    const startU = (i % width) / width, startV = Math.floor(i / width) / (height - 1);
    let u = startU, v = startV;
    for (let k = 0; k < 4; k++) {
      const midU = u + 0.5 * step * mapAt(east, width, height, u, v);
      const midV = v + 0.5 * step * mapAt(south, width, height, u, v);
      u += step * mapAt(east, width, height, midU, midV);
      v += step * mapAt(south, width, height, midU, midV);
    }
    du[i] = u - startU;
    dv[i] = v - startV;
  }
  return { du, dv, width, height, belts, phase };
}

// Put each impact on the sphere, measuring chord distance from its centre.
// Local splats avoid a per-pixel search and naturally foreshorten at the limb.
function impacts(seed, size, radius, zMap, heights, mineral) {
  const random = randomStream(seed);
  const rimShape = new Float32Array(64), ray = new Float32Array(64);
  for (let k = 0; k < 900; k++) {
    const cy = 2 * random() - 1, longitude = TAU * random(), parallel = Math.sqrt(1 - cy * cy);
    const cosLon = Math.cos(longitude), sinLon = Math.sin(longitude);
    const cx = parallel * cosLon, cz = parallel * sinLon;
    const r = k < 8 ? 0.068 + 0.095 * random() : 0.004 + 0.057 * random() ** 4;
    const age = random(), depth = (0.055 + 0.15 * (1 - age)) * r;
    const ejecta = 0.035 + 0.14 * (1 - age), a = TAU * random(), b = TAU * random();
    const extent = 1.65 * r;
    if (cz < -extent || r * radius < 0.85) continue;
    for (let j = 0; j < 64; j++) {
      const theta = TAU * j / 64;
      rimShape[j] = 1 + (0.028 + 0.036 * age) * Math.cos(2 * theta + a) +
        0.026 * Math.sin((3 + k % 4) * theta + b) + 0.014 * Math.sin(9 * theta + a + b);
      ray[j] = (0.5 + 0.5 * Math.sin(7 * theta + b + 2.1 * Math.sin(3 * theta + a))) ** 3;
    }
    const centerX = size / 2 + cx * radius, centerY = size / 2 - cy * radius;
    const x0 = Math.max(0, Math.floor(centerX - extent * radius));
    const x1 = Math.min(size - 1, Math.ceil(centerX + extent * radius));
    const y0 = Math.max(0, Math.floor(centerY - extent * radius));
    const y1 = Math.min(size - 1, Math.ceil(centerY + extent * radius));
    for (let iy = y0; iy <= y1; iy++) {
      const dy = (centerY - iy - 0.5) / radius;
      for (let ix = x0; ix <= x1; ix++) {
        const i = iy * size + ix, z = zMap[i];
        if (!z) continue;
        const dx = (ix + 0.5 - centerX) / radius, dz = z - cz;
        const distance = Math.sqrt(dx * dx + dy * dy + dz * dz) / r;
        if (distance >= 1.65) continue;
        const east = dz * cosLon - dx * sinLon, north = dy * parallel - cy * (dx * cosLon + dz * sinLon);
        const theta = Math.atan2(north, east) * (64 / TAU), j = Math.floor(theta), f = theta - j;
        const q = distance * mix(rimShape[j & 63], rimShape[(j + 1) & 63], f);
        const rays = mix(ray[j & 63], ray[(j + 1) & 63], f);
        const bowl = smooth(clamp((1.01 - q) / (0.57 + 0.30 * age)));
        const rim = smooth(clamp(1 - Math.abs(q - 0.98) / (0.16 + 0.22 * age)));
        const apron = smooth(clamp((1.48 - q) / 0.54)) * clamp((q - 0.8) / 0.18);
        const peak = r > 0.05 ? 0.23 * (1 - age) * Math.max(0, 1 - q / 0.31) ** 2 : 0;
        heights[i] += depth * ((0.22 + 0.18 * rays) * rim + 0.11 * apron * rays + peak - bowl);
        mineral[i] += ejecta * (0.60 * rim + apron * rays - 0.27 * bowl);
      }
    }
  }
}

// Slopes of the relief change the local surface normal. Project the screen-space
// height gradient onto the tangent plane before computing its illumination.
function lightTerrain(size, radius, zMap, heights, terrainLight) {
  for (let iy = 1; iy < size - 1; iy++) {
    const y = (size / 2 - iy - 0.5) / radius;
    for (let ix = 1; ix < size - 1; ix++) {
      const i = iy * size + ix, z = zMap[i];
      if (!z) continue;
      const x = (ix + 0.5 - size / 2) / radius, h = heights[i];
      const scale = 0.5 * radius * clamp(9 * z);
      const hx = ((zMap[i + 1] ? heights[i + 1] : h) - (zMap[i - 1] ? heights[i - 1] : h)) * scale;
      const hy = ((zMap[i - size] ? heights[i - size] : h) - (zMap[i + size] ? heights[i + size] : h)) * scale;
      const projection = hx * x + hy * y;
      const sun = (-0.68 * x + 0.44 * y + 0.58 * z) * (1 + projection) + 0.68 * hx - 0.44 * hy;
      const normalLength = Math.sqrt(1 + Math.max(0, hx * hx + hy * hy - projection * projection));
      terrainLight[i] = 0.085 + 0.96 * Math.pow(clamp((sun / normalLength + 0.06) / 1.06), 0.76);
    }
  }
}

// All planets share the camera and the screen-space footprint at a given size.
function sphereGeometry(size) {
  const count = size * size, radius = size * 0.465;
  const alpha = new Uint8ClampedArray(count), detail = new Uint8ClampedArray(count);
  const light = new Float32Array(count), limb = new Float32Array(count), zMap = new Float32Array(count);
  const longitude = new Float32Array(count), latitude = new Float32Array(count);
  const cr = Math.cos(0.16), sr = Math.sin(0.16), cp = Math.cos(0.14), sp = Math.sin(0.14);
  for (let iy = 0, i = 0; iy < size; iy++) {
    const y = (size / 2 - iy - 0.5) / radius;
    for (let ix = 0; ix < size; ix++, i++) {
      const x = (ix + 0.5 - size / 2) / radius, xy = x * x + y * y;
      const coverage = clamp((1 - Math.sqrt(xy)) * radius + 0.5);
      if (!coverage) continue;
      alpha[i] = 255 * coverage;
      const z = Math.sqrt(Math.max(0, 1 - xy)), sun = -0.68 * x + 0.44 * y + 0.58 * z;
      zMap[i] = z;
      light[i] = 0.10 + 0.90 * Math.pow(clamp((sun + 0.10) / 1.10), 0.76);
      limb[i] = (1 - z) ** 3 * (0.20 + 0.80 * Math.max(0, sun));
      const north = sr * x + cr * y, lat = Math.asin(clamp(cp * north + sp * z, -1, 1));
      longitude[i] = 0.5 + Math.atan2(cr * x - sr * y, cp * z - sp * north) / TAU;
      latitude[i] = 0.5 - lat / Math.PI;
      detail[i] = 255 * smooth(clamp((radius * z * Math.cos(lat) - 12) / 75));
    }
  }
  return { size, radius, alpha, light, limb, zMap, longitude, latitude, detail };
}

export function makeGlobe(key, size, previousGeometry) {
  const geometry = previousGeometry?.size === size ? previousGeometry : sphereGeometry(size);
  const seed = globeSeed(key), noise = noiseField(seed);
  // Adjacent, decorrelated slices of the tile form a continuous volume.
  const noise3 = (x, y, z) => {
    const iz = Math.floor(z), u = x + 37 * iz, v = y + 53 * iz;
    return mix(noise(u, v), noise(u + 37, v + 53), smooth(z - iz));
  };
  return { key, size, geometry, seed, noise, noise3 };
}

export function cloudDecks(globe) {
  const { size, seed, noise, noise3, geometry } = globe;
  const { radius, alpha, longitude, latitude, zMap, detail } = geometry;
  const count = alpha.length, clouds = new Float32Array(count), wisps = new Float32Array(count);
  const light = geometry.light.slice(), wind = weatherMap(seed ^ 0x7a59ce13, noise);
  const atlas = planetAlbedo(), offset = (seed & 65535) / 65536;
  for (let iy = 0, i = 0; iy < size; iy++) {
    const y = (size / 2 - iy - 0.5) / radius;
    for (let ix = 0; ix < size; ix++, i++) {
      if (!alpha[i]) continue;
      const x = (ix + 0.5 - size / 2) / radius, z = zMap[i];
      const u = longitude[i] + offset, v = latitude[i], fine = detail[i] / 255;
      const du = mapAt(wind.du, wind.width, wind.height, u, v);
      const dv = mapAt(wind.dv, wind.width, wind.height, u, v);
      const lowerU = u + 0.74 * du, lowerV = v + 0.74 * dv;
      const bank = noise(4 * lowerU, 8 * lowerV + 5, 4);
      const eddy = noise(8 * lowerU + 1.6 * bank, 14 * lowerV - 1.4 * bank, 8);
      const roll = noise(16 * lowerU + 2.2 * eddy, 29 * lowerV + 3.7 * bank, 16);
      const streak = noise(32 * lowerU + 1.8 * roll, 79 * lowerV + 5.7 * eddy + 2.1 * roll, 32);
      const beltLatitude = v + 0.34 * dv;
      const belt = Math.sin(TAU * (wind.belts * beltLatitude + wind.phase + 0.16 * (bank - 0.5) + 0.11 * Math.sin(11 * v)));
      const albedo = mapAt(atlas.data, atlas.width, atlas.height, lowerU, lowerV) / 255;
      clouds[i] = clamp(0.42 + 0.28 * belt + 0.42 * (bank - 0.5) + 0.37 * (roll - 0.5) + 0.16 * (albedo - 0.5));
      // High cloud forms along the sheared bank but has its own, shorter
      // trajectory. Small billows retain structure even in a stretched wake.
      const highU = u + 0.28 * du, highV = v + 0.38 * dv;
      const lift = noise(16 * highU + 2 * bank, 28 * highV + 1.6 * eddy + 47, 16);
      const gust = noise(32 * highU + 2.5 * lift, 57 * highV - 2.1 * lift + 72, 32);
      const clump = noise(64 * highU + 2.6 * gust, 101 * highV + 3.7 * lift + 1.5 * gust, 64);
      const fibre = 0.5 + fine *
        (noise(128 * highU + 1.8 * clump, 218 * highV + 6 * gust + 3 * lift) - 0.5);
      const cell = noise3(43 * x + 4.1 * gust, 54 * y + 3.6 * clump, 46 * z + 6 * highV);
      const small = fine * (noise3(107 * x + 2.5 * cell, 116 * y + 3 * cell, 99 * z + 2 * clump) - 0.5);
      const billows = 0.32 * gust + 0.26 * clump + 0.21 * fibre + 0.21 * cell + 0.19 * small;
      const cover = 0.40 + 0.29 * (roll - 0.5) + 0.27 * (streak - 0.5) + 0.17 * (lift - 0.5);
      const plume = smooth(clamp((billows - 0.45 + cover - 0.32) * 3.3));
      const thread = Math.max(0, 1 - 7 * Math.abs(clump + 0.26 * (cell - 0.5) - 0.49));
      wisps[i] = clamp(plume * (0.53 + 0.48 * lift) + (1 - 0.6 * Math.abs(belt)) * fine * 0.19 * thread ** 2);
    }
  }
  // Upper clouds cast a short, sun-aligned shadow on the lower deck.
  const shadowOffset = Math.max(1, Math.round(radius * 0.006)) * size + Math.max(1, Math.round(radius * 0.009));
  for (let i = shadowOffset; i < count - shadowOffset; i++) {
    clouds[i] = clamp(clouds[i] - 0.18 * wisps[i - shadowOffset] * (1 - wisps[i]));
    light[i] *= 1 + 0.29 * (wisps[i + shadowOffset] - wisps[i - shadowOffset]);
  }
  return { clouds, wisps, cloudLight: light };
}

export function rockySurface(globe) {
  const { size, seed, noise3, geometry } = globe;
  const { radius, alpha, zMap } = geometry;
  const stone = new Float32Array(alpha.length), heights = new Float32Array(alpha.length);
  const rockLight = geometry.light.slice();
  for (let iy = 0, i = 0; iy < size; iy++) {
    const y = (size / 2 - iy - 0.5) / radius;
    for (let ix = 0; ix < size; ix++, i++) {
      if (!alpha[i]) continue;
      const x = (ix + 0.5 - size / 2) / radius, z = zMap[i];
      const fine = smooth(clamp((radius * z - 12) / 75));
      const province = noise3(3.7 * x + 5, 3.7 * y + 40, 3.7 * z);
      const plate = noise3(7.2 * x + 2.5 * province, 7.2 * y - 2.2 * province, 7.2 * z + 21);
      const fault = noise3(12 * x - 2.2 * plate, 13 * y + 1.8 * province, 11 * z + plate);
      const ridge = Math.max(0, 1 - (5.0 * (fault - 0.49)) ** 2) ** 2;
      const rock = noise3(39 * x + 2 * fault, 37 * y + 2.1 * plate, 36 * z + 32);
      const grit = fine * (noise3(118 * x + rock, 120 * y + 2 * fault, 114 * z) - 0.5);
      const highland = smooth(clamp(2.8 * (province - 0.28)));
      heights[i] = 0.017 * province + 0.008 * plate +
        (0.25 + 0.75 * highland) * (0.0055 * ridge + 0.0036 * rock + 0.0013 * grit);
      stone[i] = clamp(0.06 + 0.53 * province + 0.20 * plate + 0.10 * ridge + 0.15 * highland +
        0.27 * (rock - 0.5) + 0.20 * grit);
    }
  }
  impacts(seed ^ 0x21d35f91, size, radius, zMap, heights, stone);
  lightTerrain(size, radius, zMap, heights, rockLight);
  return { stone, rockLight };
}

export function cutMaterials(globe) {
  const { size, noise, geometry } = globe;
  const { radius, alpha, zMap } = geometry, count = alpha.length;
  const cutRadius = new Float32Array(count).fill(-1), cutAlpha = new Uint8ClampedArray(count);
  const face = new Float32Array(count), metal = new Uint8ClampedArray(count), fold = new Uint8ClampedArray(count);
  const seam = new Uint8ClampedArray(count), strata = new Uint8ClampedArray(count);
  // Two perpendicular planes through the centre remove one quarter of the sphere.
  const angle = 0.23, tilt = 1.12;
  const ax = Math.cos(angle), az = Math.sin(angle);
  const bx = -az * Math.sin(tilt), by = Math.cos(tilt), bz = ax * Math.sin(tilt);
  for (let iy = 0, i = 0; iy < size; iy++) {
    const y = (size / 2 - iy - 0.5) / radius;
    for (let ix = 0; ix < size; ix++, i++) {
      if (!alpha[i]) continue;
      const x = (ix + 0.5 - size / 2) / radius, z = zMap[i];
      const za = -ax * x / az, zb = -(bx * x + by * y) / bz, hit = Math.max(za, zb);
      if (hit >= z) continue;
      const r = Math.sqrt(x * x + y * y + hit * hit);
      cutRadius[i] = r;
      cutAlpha[i] = Math.min(alpha[i], 255 * clamp((1 - r) * radius + 0.5));
      if (!cutAlpha[i]) continue;
      // Each material has its own spatial field. Both faces meet at the same
      // sample coordinates; layer membership is decided later from the draw.
      const s = 1.20 * x + 0.54 * hit, t = 1.10 * y - 0.68 * hit;
      const broad = noise(3.1 * s + 15, 2.8 * t + 22);
      const bend = noise(4.4 * s + 2.7 * broad, 3.6 * t - 1.9 * broad + 7);
      const stream = 7.6 * t + 2.5 * s + 3.8 * broad - 3.6 * bend;
      const slab = noise(4.8 * s + 2.1 * bend, stream + 35);
      const braid = noise(13 * s + 2.6 * slab, 3.8 * stream + 2.8 * bend);
      const cutDetail = smooth(clamp((radius * (za > zb ? az : bz) - 28) / 140));
      const grains = 0.5 + cutDetail * (noise(43 * s + 1.7 * braid, 9 * stream + 3.6 * slab) - 0.5);
      const mineral = 0.5 + cutDetail * (noise(81 * s + 3.2 * braid, 99 * t + 4.6 * grains + 42) - 0.5);
      fold[i] = 255 * clamp(0.46 * slab + 0.31 * braid + 0.15 * grains + 0.16 * (mineral - 0.25));
      const filament = Math.max(0, 1 - 9 * Math.abs(braid + 0.12 * (grains - 0.5) - 0.46));
      seam[i] = 255 * filament ** 2 * smooth(clamp(2.9 * (slab - 0.22))) *
        (0.72 + 0.38 * mineral) * (0.36 + 0.64 * cutDetail);
      const glint = noise(6.3 * s + 67, 5.8 * t - 31);
      metal[i] = 255 * clamp(0.61 * glint + 0.29 * noise(16 * s + 1.6 * glint, 37 * t + 2 * glint) +
        0.10 * noise(41 * s, 101 * t + 11));
      const drift = noise(4.2 * s - 43, 5.1 * t + 18), billow = noise(11 * s + 2 * drift, 9 * t - drift);
      const level = r + 0.045 * (drift - 0.5) + 0.017 * (billow - 0.5);
      strata[i] = 255 * (0.49 * noise(4.6 * s + 55, 17 * level + billow) +
        0.32 * noise(8 * t + 27, 41 * level + 1.6 * drift) + 0.13 * noise(17 * s, 93 * level) + 0.06 * billow);
      face[i] = (za > zb ? 0.76 : 1) - 0.13 * Math.exp(-15 * Math.abs(za - zb));
    }
  }
  return { cutRadius, cutAlpha, face, metal, fold, seam, strata };
}
