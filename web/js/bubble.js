// The outline of a speech bubble: round when the words are kind, spiky when they are not.

// The same "random" number for the same spike every time, so the outline doesn't flicker
const fixed = (i, salt) => {
  const x = Math.sin(i * 127.1 + salt * 311.7) * 43758.5453;
  return x - Math.floor(x);
};

// A point on a rounded box at distance s along its edge, and the direction that points out of it
function edge(s, w, h, r) {
  const a = w - 2 * r, b = h - 2 * r, q = Math.PI * r / 2;
  const sides = [[a, (d) => [r + d, 0, 0, -1]], [q, (d) => corner(w - r, r, -90, d)], [b, (d) => [w, r + d, 1, 0]], [q, (d) => corner(w - r, h - r, 0, d)],
    [a, (d) => [w - r - d, h, 0, 1]], [q, (d) => corner(r, h - r, 90, d)], [b, (d) => [0, h - r - d, -1, 0]], [q, (d) => corner(r, r, 180, d)]];
  const corner = (x, y, from, d) => {
    const angle = from * Math.PI / 180 + d / r;
    return [x + r * Math.cos(angle), y + r * Math.sin(angle), Math.cos(angle), Math.sin(angle)];
  };
  for (const [length, at] of sides) {
    if (s <= length) return at(s);
    s -= length;
  }
  return sides[0][1](0);
}

/** heat 0 to 1. tail: { at: where on the edge (0 to 1, clockwise from the top left), x, y: its tip, wide } */
export function outline({ w, h, heat, tail, reach, pitch, round = 0.5 }) {
  const r = Math.min(w, h) * round;
  const all = 2 * (w - 2 * r) + 2 * (h - 2 * r) + 2 * Math.PI * r;
  const [tx, ty] = edge(tail.at * all, w, h, r); // the tail starts here, and its tip ends at tail.x, tail.y
  const spikes = Math.max(8, Math.round(all / pitch)), steps = 12, points = [];
  for (let i = 0; i < spikes * steps; i++) {
    const spike = Math.floor(i / steps), lean = 0.5 + (fixed(spike, 2) - 0.5) * 0.3;
    const along = (i % steps) / steps, s = (i / (spikes * steps)) * all;
    const [x, y, nx, ny] = edge(s, w, h, r);
    const up = along < lean ? along / lean : (1 - along) / (1 - lean);
    const out = reach * heat * (0.5 + 0.75 * fixed(spike, 1)) * up ** (1.3 + heat * 0.5);
    let px = x + nx * out, py = y + ny * out;
    const away = Math.abs(s / all - tail.at) * all / (tail.wide / 2);
    if (away < 1) {
      const pull = (1 - away) ** 1.25;
      px = x + (px - x) * (1 - pull) + (tail.x - tx) * pull;
      py = y + (py - y) * (1 - pull) + (tail.y - ty) * pull;
    }
    points.push(`${px.toFixed(1)} ${py.toFixed(1)}`);
  }
  return `M${points.join('L')}Z`;
}
