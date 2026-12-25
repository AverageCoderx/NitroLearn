// The bots' emblems: a mark of two flat parts in a bot's two colours. A bot's `livery` says which:
// { mark, main, contrast, flip, chosen }. emblem(livery, size) draws one; emblemMark(key) has its two paths.
const EMBLEMS = /*EMBLEMS*/[];   // [{ key, name, a, b }] in the order they are handed out (emblems/marks.json)
const EMBLEM_PLAIN = { key: "", name: "Plain", a: "M32 10H98L76.7 64H10.7Z", b: "M7.9 72H73.9L66 92H0Z" };   // for a bot without a mark
const EMBLEM_BY = new Map(EMBLEMS.map(m => [m.key, m]));
function emblemMark(key) { return EMBLEM_BY.get(key) || EMBLEM_PLAIN; }

// ---------- its colours ----------
// The automatic colours' twins for the light theme, each at 3:1 or better on its page. Any other colour is moved
// only as far as it needs to show, lighter on the dark page and darker on the light one.
const EMBLEM_DEEP = { "#FFD21F": "#C77700", "#FF5FA8": "#DB2777", "#22D3C5": "#00877D", "#B4E33C": "#578600", "#A98BFF": "#7443F0", "#E46BF2": "#B22FC6", "#7FD0FF": "#0A7DB5", "#FFFFFF": "#080A0D" };
const EMBLEM_PAGES = { dark: ["#171C22", 255, 3.2], light: ["#EEF0F2", 0, 3.2] };   // [the page behind it, what it moves to, how far apart]
const EMBLEM_HEX = /^#[0-9A-F]{6}$/;
function colourParts(c) { return [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)); }
function luminance(c) {
  const [r, g, b] = colourParts(c).map(v => { v /= 255; return v <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; });
  return .2126 * r + .7152 * g + .0722 * b;
}
function contrastOf(a, b) { const x = luminance(a), y = luminance(b); return (Math.max(x, y) + .05) / (Math.min(x, y) + .05); }
function movedFrom(colour, other, to, least) {
  const full = colourParts(colour);
  let out = colour;
  for (let k = .03; contrastOf(out, other) < least && k <= 1.02; k += .03) out = "#" + full.map(v => Math.round(v + (to - v) * Math.min(k, 1)).toString(16).padStart(2, "0")).join("").toUpperCase();
  return out;
}
// One colour as an emblem shows it in `theme` ("dark" or "light").
function emblemColour(colour, theme) {
  const c = String(colour || "").toUpperCase(), [page, to, least] = EMBLEM_PAGES[theme];
  return !EMBLEM_HEX.test(c) ? theme === "dark" ? "#FFFFFF" : "#080A0D" : theme === "light" && EMBLEM_DEEP[c] || movedFrom(c, page, to, least);
}
// Both colours for both themes, as the variables 12_marks.css reads.
function emblemColours(livery) {
  const l = livery || {}, pair = l.flip ? [l.contrast, l.main] : [l.main, l.contrast];
  return Object.entries(EMBLEM_PAGES).map(([theme, [page, to, least]]) => {
    const shown = pair.map(c => emblemColour(c, theme));
    const [one, two] = shown.map(colourParts);
    if (one.reduce((sum, v, i) => sum + Math.abs(v - two[i]), 0) < 90) {   // moved onto each other: the one further from the page goes on,
      const far = contrastOf(shown[0], page) > contrastOf(shown[1], page) ? 0 : 1;
      shown[far] = movedFrom(shown[far], shown[1 - far], to, 1.8);
      if (contrastOf(...shown) < 1.8) shown[1 - far] = movedFrom(page, page, to, least);   // or, at the end already, the other turns grey
    }
    return `--a-${theme}:${shown[0]};--b-${theme}:${shown[1]}`;
  }).join(";");
}

// ---------- the picture ----------
// `size` is its side in pixels. `cls` "on-dark": it stands on something black in both themes. The name beside it
// says whose it is, so a screen reader skips it.
const EMBLEM_MADE = new Map();
function emblem(livery, size = 54, cls = "") {
  const l = livery || {}, key = [l.mark, l.main, l.contrast, !!l.flip, size, cls].join();
  let html = EMBLEM_MADE.get(key);
  if (!html) {
    const m = emblemMark(l.mark);
    html = `<svg class="emblem${cls && " " + cls}" viewBox="0 0 100 100" style="--size:${Number(size) || 54}px;${emblemColours(l)}" aria-hidden="true"><path d="${m.a}"/><path d="${m.b}"/></svg>`;
    if (EMBLEM_MADE.size > 999) EMBLEM_MADE.clear();   // colours tried one after another
    EMBLEM_MADE.set(key, html);
  }
  return html;
}
