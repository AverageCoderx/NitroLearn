// A bot's emblem painted on the floor of a dark arena. The arena is three pictures drawn once by the match viewer
// (tools/draw_arena.py): what every bot shares, where the bot's colour lies over it, and the light on the paint.
// They come through the bridge once (Api.arena_pictures); here only the emblem's corners are put through their camera.
// Needs emblemMark(key) of 12_marks.js: {a, b}, the emblem's two paths.
const ARENA = { at: null, asked: false };
const ARENA_GLOW = [[30, .02], [16, .03], [6, .04]];   // [width, opacity], outside in

// A path of straight cuts (M L H V Z, either case) with every corner put through `to`.
function arenaPath(path, to) {
  let out = "", x = 0, y = 0, x0 = 0, y0 = 0;
  for (const [, op, rest] of path.matchAll(/([MLHVZ])([^MLHVZ]*)/gi)) {
    if (/z/i.test(op)) { out += "Z"; x = x0; y = y0; continue; }
    const n = (rest.match(/-?(?:\d+\.?\d*|\.\d+)/g) || []).map(Number), one = /[hv]/i.test(op) ? 1 : 2, near = op >= "a";
    for (let i = 0; i + one <= n.length; i += one) {
      const first = !i && /m/i.test(op), dx = near ? x : 0, dy = near ? y : 0;
      if (/v/i.test(op)) y = n[i] + dy; else x = n[i] + dx;
      if (one === 2) y = n[i + 1] + dy;
      if (first) { x0 = x; y0 = y; }
      out += (first ? "M" : "L") + to(x, y);
    }
  }
  return out;
}
// The emblem as it lies on the floor: its glow (wide faint lines instead of a blur, which is slow), then its paint.
function arenaMark(key) {
  const A = ARENA.at, mark = A && emblemMark(key);
  if (!mark) return "";
  if (A.kept[key]) return A.kept[key];
  const f = A.floor, to = (u, v) => {
    const w = f[6] * u + f[7] * v + 1;
    return `${((f[0] * u + f[1] * v + f[2]) / w).toFixed(1)} ${((f[3] * u + f[4] * v + f[5]) / w).toFixed(1)}`;
  };
  const a = arenaPath(mark.a, to), b = arenaPath(mark.b, to);
  return A.kept[key] = `<g fill="none" stroke="var(--arena-wash)" stroke-linejoin="round">${ARENA_GLOW.map(([w, o]) =>
    `<path stroke-width="${w}" stroke-opacity="${o}" d="${a}${b}"/>`).join("")}</g>
    <path fill="var(--arena-a)" fill-rule="evenodd" d="${a}"/><path fill="var(--arena-b)" fill-rule="evenodd" d="${b}"/>`;
}
// The arena is dark in both themes, so the colours are too: one too dark to see there is lightened only as far as needed.
function arenaColour(colour) {
  const full = [1, 3, 5].map(i => parseInt(colour.slice(i, i + 2), 16));
  const light = c => c.reduce((sum, v, i) => sum + [.2126, .7152, .0722][i] * (v / 255 <= .03928 ? v / 255 / 12.92 : ((v / 255 + .055) / 1.055) ** 2.4), 0);
  let c = full;
  for (let k = .04; light(c) < .19 && k < 1; k += .04) c = full.map(v => Math.round(v + (255 - v) * k));
  return `rgb(${c.join(" ")})`;
}
// The bot's colour as faint light: yellow leans to amber and lime to green, as half dark they look like mud.
function arenaWash(colour) {
  const [r, g, b] = [1, 3, 5].map(i => parseInt(colour.slice(i, i + 2), 16));
  if (b > .6 * Math.min(r, g)) return arenaColour(colour);
  return arenaColour("#" + (g > r ? [r * .75, g, b] : [r, Math.min(g, r * .72), b]).map(v => Math.round(v).toString(16).padStart(2, "0")).join(""));
}
async function arenaLoad() {
  if (ARENA.asked) return;
  ARENA.asked = true;
  // The list and its figures go first over the bridge; a garage() that fails holds the pictures up no longer than this.
  for (let i = 0; i < 100 && !(S.garage && S.homeAsked); i++) await new Promise(resolve => setTimeout(resolve, 20));
  const out = await call("arena_pictures");
  if (!out.base) return;   // the plain dark panel stays
  const url = name => `url(data:image/webp;base64,${out[name]})`, el = document.createElement("style");
  el.textContent = `.arena-base{background-image:${url("base")}}.arena-tint{mask-image:${url("tint")}}.arena-paint{mask-image:${url("paint")}}`;
  document.head.append(el);
  ARENA.at = { width: out.width, height: out.height, floor: out.floor, kept: {} };
  for (const el of document.querySelectorAll(".arena[data-mark]")) el.innerHTML = arenaInside(el.dataset.mark);
}
function arenaInside(key) {
  const A = ARENA.at;
  return A ? `<span class="arena-in"><i class="arena-base"></i><i class="arena-tint"></i><svg class="arena-paint" viewBox="0 0 ${A.width} ${A.height}" preserveAspectRatio="xMidYMid slice">${arenaMark(key)}</svg></span>` : "";
}
// The picture fills the box it is put in; until the pictures are there it is a plain dark panel of that size.
function arenaPicture(livery, cls = "") {
  arenaLoad();
  const [a, b] = livery.flip ? [livery.contrast, livery.main] : [livery.main, livery.contrast];
  return `<span class="arena ${cls}" data-mark="${esc(livery.mark)}" style="--arena-a:${arenaColour(a)};--arena-b:${arenaColour(b)};--arena-wash:${arenaWash(livery.main)}" aria-hidden="true">${arenaInside(livery.mark)}</span>`;
}
