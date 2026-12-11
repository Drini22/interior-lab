// The left column (Observations, Selected interior) keeps its cards at their full height: nothing scrolls inside a card.
//
// While the column fits in the window under the header, the style sheet pins it there. When it is taller than the
// window it follows the page instead. Scrolling down, it moves with the page until its foot reaches the foot of the
// window and stays there. Scrolling up, it moves with the page until its head is back under the header and stays
// there. Any part of it is then a short scroll away, wherever the page is.
//
// The browser does the pinning (position: sticky), so the column never trails the page by a frame. Going down it is
// pinned by its top edge, at the offset that puts its foot at the foot of the window; going up, by its bottom edge,
// at the offset that puts its head under the header. This script acts only when the direction changes or a size
// changes: it places the column where it is at that moment, and swaps the edge. A pinned box is moved only inside
// its place in the page, margins included, so the column is placed from the top of its place with a top margin when
// it is to be pushed down, and from the bottom with a bottom margin when it is to be pushed up.
const INSET = 16; // as --inset of .inputs in style.css

export function followPage(column = document.querySelector('.inputs')) {
  const results = column.parentElement.querySelector('.results'),
    wide = matchMedia('(min-width: 721px)'),
    clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  let tall = false,
    down = true,
    last = scrollY,
    head = 0, // the top of the column on screen while it is pinned under the header
    foot = 0, // its top on screen while its foot is at the foot of the window
    height = 0,
    margin = 0;
  // The top of the column's place in the page, on screen.
  const origin = () => column.parentElement.getBoundingClientRect().top;
  // The farthest the column can sit below its place without making the page longer.
  const reach = () => Math.max(0, results.offsetHeight - height);
  function style() {
    const to = column.style;
    to.alignSelf = down ? 'start' : 'end';
    to.marginTop = down ? margin + 'px' : '0px';
    to.marginBottom = down ? '0px' : reach() - margin + 'px';
    to.top = down ? foot + 'px' : 'auto';
    to.bottom = down ? 'auto' : innerHeight - head - height + 'px';
  }
  function measure() {
    height = wide.matches ? column.offsetHeight : 0;
    head = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--header-height')) + INSET;
    foot = innerHeight - INSET - height;
    const was = tall;
    tall = height > 0 && foot < head;
    last = scrollY;
    if (!tall) {
      if (was) for (const name of ['alignSelf', 'marginTop', 'marginBottom', 'top', 'bottom']) column.style[name] = '';
      margin = 0;
      return;
    }
    // A column that has just become tall starts from where it is on screen.
    if (!was) {
      down = true;
      margin = clamp(column.getBoundingClientRect().top - origin(), 0, reach());
    } else margin = Math.min(margin, reach());
    style();
  }
  function scrolled() {
    const dy = scrollY - last;
    last = scrollY;
    if (!tall || !dy || dy > 0 === down) return;
    // The direction has changed. Until this event the browser held the column by the edge of the other direction; had
    // the column moved with the page over this step, it would be at ``now``.
    const top = origin(),
      before = top + dy,
      free = before + margin,
      held = clamp(down ? Math.max(free, foot) : Math.min(free, head), before, before + Math.max(reach(), margin)),
      now = clamp(clamp(held - dy, foot, head), top, top + reach());
    down = dy > 0;
    margin = now - top;
    style();
  }
  addEventListener('scroll', scrolled, { passive: true });
  addEventListener('resize', measure);
  wide.addEventListener('change', measure);
  const sizes = new ResizeObserver(measure);
  sizes.observe(column);
  sizes.observe(results);
  measure();
}
