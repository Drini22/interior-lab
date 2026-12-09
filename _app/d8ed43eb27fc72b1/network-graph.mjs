// Shared drawing and tracing conventions for the two method diagrams.
export function svg(tag, attributes = {}, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

export function denseLinks(columns) {
  const links = svg('g', { class: 'net-links' });
  for (let layer = 1; layer < columns.length; layer++) {
    for (const a of columns[layer - 1])
      for (const b of columns[layer]) {
        links.append(
          svg('line', { x1: a.x, y1: a.y, x2: b.x, y2: b.y, 'data-from': a.key, 'data-to': b.key }),
        );
      }
  }
  return links;
}

export function traceNetwork(root, key) {
  root.classList.toggle('net-tracing', !!key);
  for (const node of root.querySelectorAll('[data-unit]'))
    node.classList.toggle('net-active', node.dataset.unit === key);
  for (const edge of root.querySelectorAll('[data-from]')) {
    edge.classList.toggle('net-incoming', edge.dataset.to === key);
    edge.classList.toggle('net-outgoing', edge.dataset.from === key);
  }
}
