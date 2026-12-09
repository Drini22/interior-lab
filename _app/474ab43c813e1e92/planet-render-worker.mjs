import { PlanetRenderer } from './planet-render.mjs';

const renderer = new PlanetRenderer();
self.onmessage = ({ data }) => {
  const pixels = renderer.render(data);
  self.postMessage({ pixels }, [pixels.buffer]);
};
