// The same stellar radiance field drives the SDR and extended-sRGB images.
// Only this small, circular surface needs an HDR swap chain.
export class StellarHDR {
  constructor(canvas, refresh) {
    this.canvas = canvas;
    this.refresh = refresh;
    this.range = matchMedia('(dynamic-range: high)');
    this.range.addEventListener('change', () => this.configure());
    this.generation = 0;
    this.configure();
  }
  release() {
    this.active = false;
    this.canvas.hidden = true;
    this.context?.unconfigure();
    this.device?.destroy();
    this.context = this.device = null;
  }
  async configure() {
    const generation = ++this.generation;
    this.lastError = null;
    this.release();
    this.refresh();
    if (!this.range.matches || !navigator.gpu) return;
    let device;
    let context;
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'low-power' });
      if (!adapter || generation !== this.generation) return;
      device = await adapter.requestDevice();
      if (generation !== this.generation) {
        device.destroy();
        return;
      }
      context = this.canvas.getContext('webgpu');
      if (!context?.getConfiguration) {
        device.destroy();
        return;
      }
      device.pushErrorScope('validation');
      context.configure({
        device,
        format: 'rgba16float',
        colorSpace: 'srgb',
        alphaMode: 'opaque',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
        toneMapping: { mode: 'extended' },
      });
      const error = await device.popErrorScope();
      if (generation !== this.generation) {
        device.destroy();
        return;
      }
      if (error || context.getConfiguration()?.toneMapping?.mode !== 'extended') {
        this.lastError = error?.message || 'Extended tone mapping unavailable';
        context.unconfigure();
        device.destroy();
        return;
      }
      this.device = device;
      this.context = context;
      this.active = true;
      const fallback = (event) => {
        if (this.generation !== generation) return;
        this.lastError ||= event?.error?.message || event?.message || 'GPU device lost';
        this.generation++;
        this.release();
        this.refresh();
      };
      device.addEventListener('uncapturederror', fallback);
      device.lost.then(fallback);
      this.refresh();
    } catch (error) {
      if (generation === this.generation) this.lastError = error.message;
      if (generation === this.generation) context?.unconfigure();
      device?.destroy();
    }
  }
  present(pixels, side) {
    if (!this.active) return;
    try {
      if (this.canvas.width !== side || this.canvas.height !== side)
        this.canvas.width = this.canvas.height = side;
      this.device.queue.writeTexture(
        { texture: this.context.getCurrentTexture() },
        pixels,
        { bytesPerRow: side * 8 },
        [side, side],
      );
      this.canvas.hidden = false;
    } catch (error) {
      this.lastError = error.message;
      this.generation++;
      this.release();
      this.refresh();
    }
  }
}
