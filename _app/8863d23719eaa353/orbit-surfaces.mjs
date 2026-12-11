import { StellarHDR } from './stellar-hdr.mjs';

// Selected solar-metallicity main-sequence swatches, Harre & Heller (2021),
// Table 5, https://doi.org/10.1002/asna.202113868. Interpolate between temperatures.
const swatches = [
  [2300, 0xff7d24],
  [2700, 0xffa548],
  [3200, 0xffa24c],
  [3900, 0xffa25a],
  [4400, 0xffb177],
  [5000, 0xffd1a7],
  [5300, 0xffdec0],
  [5800, 0xffede6],
  [6200, 0xf3edff],
  [6800, 0xccd2ff],
  [8000, 0x9ab0ff],
  [10000, 0x7996ff],
];
const clamp01 = (x) => Math.max(0, Math.min(1, x));
export function stellarRGB(kelvin) {
  const k = Math.max(swatches[0][0], Math.min(swatches.at(-1)[0], kelvin));
  const i = Math.max(
    1,
    swatches.findIndex(([t]) => t >= k),
  );
  const [t0, a] = swatches[i - 1],
    [t1, b] = swatches[i];
  const fraction = (k - t0) / (t1 - t0);
  return [16, 8, 0].map((shift) => {
    const low = (a >> shift) & 255;
    return Math.round(low + (((b >> shift) & 255) - low) * fraction);
  });
}
const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toSRGB = (c) => (c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055);
// Positive finite half-floats for the radiance lookup table (off the animation path).
function half(x) {
  if (x < 2 ** -14) return Math.round(x * 2 ** 24);
  const e = Math.floor(Math.log2(x));
  return (e + 15) * 1024 + Math.round((x / 2 ** e - 1) * 1024);
}
const W = 512,
  H = 256;
const textures = new Map();
function texture(star) {
  if (textures.has(star)) return textures.get(star);
  let seed = star ? 19253 : 9731;
  const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
  const noise = Float32Array.from({ length: 128 * 64 }, random);
  const jitter = Float32Array.from(noise, random);
  const index = (x, y) => (y & 63) * 128 + (x & 127);
  function field(x, y, period) {
    const ix = Math.floor(x),
      iy = Math.floor(y);
    let u = x - ix,
      v = y - iy;
    u *= u * (3 - 2 * u);
    v *= v * (3 - 2 * v);
    const x0 = ix & (period - 1),
      x1 = (ix + 1) & (period - 1);
    const a = noise[index(x0, iy)],
      b = noise[index(x1, iy)],
      c = noise[index(x0, iy + 1)],
      d = noise[index(x1, iy + 1)];
    return (a + u * (b - a)) * (1 - v) + (c + u * (d - c)) * v;
  }
  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const u = x / W,
        v = y / H;
      // All noise layers wrap in longitude, including at the texture seam.
      const broad = field(u * 8, v * 8, 8);
      const mid = field(u * 32 + 2 * broad, v * 32 + broad, 32);
      let light;
      if (star) {
        const sx = u * 128 + 3.9 * mid,
          sy = v * 64 + 3.3 * field(u * 32 + 11, v * 32 + 17, 32);
        const ix = Math.floor(sx),
          iy = Math.floor(sy);
        let first = 9,
          second = 9;
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            const j = index(ix + dx, iy + dy);
            const px = ix + dx + 0.12 + 0.76 * noise[j] - sx,
              py = iy + dy + 0.12 + 0.76 * jitter[j] - sy;
            const ds = px * px + py * py;
            if (ds < first) {
              second = first;
              first = ds;
            } else if (ds < second) second = ds;
          }
        const cell = clamp01((Math.sqrt(second) - Math.sqrt(first)) * 3.4);
        const activeRegion = clamp01((0.4 - broad) * 5) * clamp01((0.38 - mid) * 7);
        light = 0.2 + 0.29 * cell + 0.26 * broad + 0.25 * mid - 0.35 * activeRegion;
      } else {
        const bands = Math.sin(v * 38 + 3 * broad + 1.8 * mid);
        light = 0.26 + 0.34 * broad + 0.32 * mid + 0.09 * bands;
      }
      out[y * W + x] = Math.round(255 * clamp01(light));
    }
  textures.set(star, out);
  return out;
}

export function planetAlbedo() {
  return { data: texture(false), width: W, height: H };
}

class Globe {
  constructor(star, phase) {
    this.star = star;
    this.phase = phase;
    this.element = document.createElement('div');
    this.element.className = star ? 'orbit-globe host-globe' : 'orbit-globe planet-globe';
    this.canvas = document.createElement('canvas');
    this.element.append(this.canvas);
    this.ctx = this.canvas.getContext('2d', { alpha: false });
    this.albedo = texture(star);
  }
  setColour(rgb) {
    const key = rgb.join(',');
    if (key === this.colourKey) return;
    this.colourKey = key;
    const hue = rgb.map((c) => toLinear(c / 255));
    this.sdrPalette = new Uint8ClampedArray(256 * 3);
    if (this.star) this.hdrPalette = new Uint16Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const light = this.star ? (2.35 * i) / 255 : i / 255;
      const mapped = light <= 0.65 ? light : 0.65 + 0.35 * (1 - Math.exp(-((light - 0.65) / 0.55)));
      for (let j = 0; j < 3; j++) {
        this.sdrPalette[3 * i + j] = 255 * toSRGB(hue[j] * (this.star ? mapped : light));
        if (this.star) this.hdrPalette[3 * i + j] = half(toSRGB(hue[j] * light));
      }
    }
  }
  place(x, y, r, dpr) {
    const size = 2 * r;
    Object.assign(this.element.style, {
      left: x - r + 'px',
      top: y - r + 'px',
      width: size + 'px',
      height: size + 'px',
    });
    const side = this.star
      ? Math.max(64, Math.min(384, 32 * Math.ceil((size * dpr) / 32)))
      : Math.max(16, Math.min(128, 16 * Math.ceil((size * dpr) / 16)));
    if (side === this.side) return;
    this.side = side;
    this.canvas.width = this.canvas.height = side;
    this.image = this.ctx.createImageData(side, side);
    this.longitude = new Float32Array(side * side);
    this.illumination = new Float32Array(side * side);
    this.latitudes = new Float32Array(side);
    this.surfaceRows = new Uint8Array(side * W);
    this.evolvingRows = this.star ? new Uint8Array(side * W) : null;
    for (let iy = 0; iy < side; iy++) {
      const ny = (2 * iy + 1) / side - 1;
      const lat = Math.asin(ny);
      const row = (0.5 + lat / Math.PI) * (H - 1),
        base = Math.floor(row),
        f = row - base;
      this.latitudes[iy] = row;
      // Cache the latitude interpolation. During rotation only longitude changes.
      for (let u = 0; u < W; u++) {
        const j = base * W + u,
          dst = iy * W + u;
        this.surfaceRows[dst] = Math.round(this.albedo[j] * (1 - f) + this.albedo[j + W] * f);
        if (this.star) {
          const k = Math.min(base + 3, H - 2) * W + u;
          this.evolvingRows[dst] = Math.round(this.albedo[k] * (1 - f) + this.albedo[k + W] * f);
        }
      }
      for (let ix = 0; ix < side; ix++) {
        const i = iy * side + ix,
          nx = (2 * ix + 1) / side - 1,
          mu = Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny));
        this.longitude[i] = W * (0.5 + Math.atan2(nx, mu) / (2 * Math.PI));
        this.illumination[i] = this.star
          ? 0.14 + 0.86 * mu
          : 0.055 + 0.945 * Math.max(0, -0.84 * nx - 0.14 * ny + 0.51 * mu);
        this.image.data[4 * i + 3] = 255;
      }
    }
    this.extended = null;
  }
  paint(seconds, hdr) {
    const side = this.side,
      out = this.image.data,
      tex = this.surfaceRows;
    if (hdr?.active && !this.extended) this.extended = new Uint16Array(4 * side * side);
    for (let y = 0, i = 0; y < side; y++) {
      const row = this.latitudes[y];
      const latitude = row / H - 0.5;
      const drift = seconds * (this.star ? 6 - 5 * latitude * latitude : 15) + this.phase;
      const offset = y * W;
      const eddy = 6 * Math.sin(seconds * 0.24 + row * 0.041);
      for (let x = 0; x < side; x++, i++) {
        const u = this.longitude[i] + drift,
          k = Math.floor(u),
          part = u - k;
        let albedo =
          (tex[offset + (k & (W - 1))] * (1 - part) + tex[offset + ((k + 1) & (W - 1))] * part) / 255;
        if (this.star) {
          const v = u + eddy,
            n = Math.floor(v),
            f = v - n;
          const changing =
            (this.evolvingRows[offset + (n & (W - 1))] * (1 - f) +
              this.evolvingRows[offset + ((n + 1) & (W - 1))] * f) /
            255;
          albedo = 0.77 * albedo + 0.23 * changing;
        }
        const radiance = this.star ? 0.075 + 1.25 * albedo * albedo : 0.21 + 0.79 * albedo;
        const p = 3 * Math.min(255, Math.round(255 * radiance * this.illumination[i]));
        const dst = i * 4;
        out[dst] = this.sdrPalette[p];
        out[dst + 1] = this.sdrPalette[p + 1];
        out[dst + 2] = this.sdrPalette[p + 2];
        if (hdr?.active) {
          this.extended[dst] = this.hdrPalette[p];
          this.extended[dst + 1] = this.hdrPalette[p + 1];
          this.extended[dst + 2] = this.hdrPalette[p + 2];
          this.extended[dst + 3] = 0x3c00;
        }
      }
    }
    this.ctx.putImageData(this.image, 0, 0);
    if (hdr?.active) hdr.present(this.extended, side);
  }
}

export function globeSeed(key) {
  let h = 2166136261;
  for (const c of key) h = Math.imul(h ^ c.codePointAt(0), 16777619);
  return h >>> 0;
}

export class OrbitSurfaces {
  constructor(layer) {
    this.layer = layer;
    this.worlds = new Map();
    this.seconds = 0;
    this.motion = matchMedia('(prefers-reduced-motion: reduce)');
    this.star = new Globe(true, 0);
    this.corona = document.createElement('div');
    this.corona.className = 'stellar-corona';
    this.layer.append(this.corona, this.star.element);
    const overlay = document.createElement('canvas');
    overlay.hidden = true;
    this.star.element.append(overlay);
    this.hdr = new StellarHDR(overlay, () => this.refresh());
    this.motion.addEventListener('change', () => this.refresh());
    document.addEventListener('visibilitychange', () => this.refresh());
    this.visibility = new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      this.refresh();
    });
    this.visibility.observe(layer.parentElement);
  }
  layout(bodies, middle, rgb, dpr) {
    const planets = bodies.slice(1);
    const keys = new Set(planets.map((p) => p.key));
    for (const [key, globe] of this.worlds)
      if (!keys.has(key)) {
        globe.element.remove();
        this.worlds.delete(key);
      }
    this.star.setColour(rgb);
    this.star.place(bodies[0].x, middle, bodies[0].r, dpr);
    const outer = bodies[0].r * 1.135;
    Object.assign(this.corona.style, {
      left: bodies[0].x - outer + 'px',
      top: middle - outer + 'px',
      width: 2 * outer + 'px',
      height: 2 * outer + 'px',
    });
    for (const p of planets) {
      let globe = this.worlds.get(p.key);
      if (!globe) {
        globe = new Globe(false, globeSeed(p.key) % W);
        globe.setColour([226, 202, 169]);
        this.worlds.set(p.key, globe);
        this.layer.append(globe.element);
      }
      globe.place(p.x, middle, p.r, dpr);
    }
    this.layer.hidden = false;
    this.refresh();
  }
  hide() {
    this.layer.hidden = true;
    this.refresh();
  }
  refresh() {
    clearTimeout(this.timer);
    cancelAnimationFrame(this.frame);
    this.lastTime = null;
    const range = this.hdr?.active ? 'HDR' : 'SDR';
    if (this.layer.dataset.range !== range) {
      this.layer.dataset.range = range;
      document.getElementById('stellar-display-status').textContent =
        'The photosphere uses the ' +
        (range === 'HDR' ? 'extended HDR' : 'SDR') +
        ' renderer in this browser.';
    }
    const moving = this.visible && !this.motion.matches && !this.layer.hidden && !document.hidden;
    this.layer.parentElement.toggleAttribute('data-moving', !!moving);
    if (!this.star.side || this.visible === false || this.layer.hidden || document.hidden) return;
    this.paint();
    if (moving) this.animate();
  }
  paint() {
    this.star.paint(this.seconds, this.hdr);
    for (const planet of this.worlds.values()) planet.paint(this.seconds);
  }
  animate() {
    // The material evolves slowly. Keep layout and the static ruler off the animation path.
    this.timer = setTimeout(() => {
      this.frame = requestAnimationFrame((now) => {
        if (!this.visible || this.motion.matches || this.layer.hidden || document.hidden) {
          this.layer.parentElement.removeAttribute('data-moving');
          return;
        }
        if (this.lastTime != null) this.seconds += Math.min(0.25, (now - this.lastTime) / 1000);
        this.lastTime = now;
        this.paint();
        this.animate();
      });
    }, 65);
  }
}
