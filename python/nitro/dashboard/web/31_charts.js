// The Overview's training charts: every number the bot's training records (`bot_charts` sorts them into
// folders), "Your charts" pinned on top, folders that open and close, the Add charts list, each chart's menu,
// the ranges (all / since the last settings change / last day, hour, 10 minutes), smoothing, and a dashed line
// at each settings change (`changes`), read by pointing at it. Only the charts on show are asked for and
// drawn (those in or near the window; the rest when scrolled to), and only while the Overview is open. The
// choices are kept in the dashboard's preferences
// (`charts`: pinned, open folders, smoothing), the same for every bot. A click on a chart opens it large
// (31_charts_large.js), drawn and read by the same code.

Object.assign(ICON, {
  pin: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 4h6l-1 6 4 4H6l4-4z"/><path d="M12 14v7"/></svg>',
  dots: '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><circle cx="5" cy="12" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="12" r="2"/></svg>',
});
const SPANS = { day: 86400, hour: 3600, minutes: 600 };  // the ranges by time, in seconds of training
const SPAN_WORDS = { change: "since my last change", day: "last day", hour: "last hour", minutes: "last 10 minutes" };
const YOURS = "yours";  // the pinned folder's id
// S.ch: { data: the last bot_charts answer, bot, span, menu: the chart id whose menu is open, query, seq }.
function chState() {
  if (!S.ch || S.ch.bot !== S.bot) S.ch = { bot: S.bot, data: null, menu: null, query: "", seq: 0, active: {} };
  return S.ch;
}
// The choices this window made until the dashboard has kept them: a refresh of the bots asked for before that would
// bring the old ones back. Then the dashboard's, which another window may change too.
function chPrefs() {
  const own = S.chOwn;
  if (own && !(S.homeAsked > own.kept)) return own.prefs;
  const prefs = S.home && S.home.prefs && S.home.prefs.charts;
  return prefs && typeof prefs === "object" ? prefs : {};
}
function chSave(patch) {
  const prefs = Object.assign({}, chPrefs(), patch), own = { prefs, kept: Infinity };
  S.chOwn = own;
  call("set_pref", "charts", prefs).then(() => { own.kept = performance.now(); });
}
function chData() { return chState().data; }
function chById(id) { const d = chData(); return d ? d.charts.find(c => c.id === id) : null; }
function chFolder(id) { const d = chData(); return d ? d.folders.find(f => f.id === id) : null; }
// Your charts: the ones chosen (or the starting set), those this bot records, in their order.
function chPinned() {
  const d = chData(), chosen = chPrefs().pinned;
  const ids = Array.isArray(chosen) ? chosen : d ? d.default : [];
  return d ? ids.filter((id, i) => chById(id) && ids.indexOf(id) === i) : [];
}
function chIsPinned(id) {
  const chosen = chPrefs().pinned;
  return (Array.isArray(chosen) ? chosen : (chData() || {}).default || []).includes(id);
}
function chSetPinned(ids) { chSave({ pinned: ids }); }
function chTogglePin(id) {
  const chosen = chPrefs().pinned, ids = (Array.isArray(chosen) ? chosen : (chData() || {}).default || []).slice();
  const at = ids.indexOf(id);
  if (at >= 0) ids.splice(at, 1); else ids.push(id);
  chSetPinned(ids);
}
function chOpen() { const open = chPrefs().open; return new Set(Array.isArray(open) ? open : [YOURS]); }
function chSmooth() { return !!chPrefs().smooth; }
// The chart ids on show: Your charts (if open) and the open folders' charts.
function chShownIds() {
  const d = chData(), open = chOpen();
  if (!d) return [];
  const ids = open.has(YOURS) ? chPinned() : [];
  d.charts.forEach(c => { if (open.has(c.folder) && !ids.includes(c.id)) ids.push(c.id); });
  return ids;
}
function spanLoaded() { const d = chData(); return S.span !== "all" && d && d.span === S.span; }

// Asks for the charts on show (the first time for the list of charts only, then for their points). `added`: a
// folder was opened or a chart pinned, so only the ones without points yet are asked for.
async function loadCharts(added = false) {
  const st = chState(), bot = S.bot, span = S.span, held = st.data;
  const some = added && held && held.span === span;
  const ids = some ? chShownIds().filter(id => !chPoints(id)) : held && held.span === span ? chDue() : null;
  if (some && !ids.length) return;
  const seq = ++st.seq;
  if (!st.data) {
    const guess = S.chLast;  // most often the ones on show on the bot looked at last
    const first = await call("bot_charts", bot, span, guess || []);
    if (S.bot !== bot || first.error || seq !== st.seq) return;
    st.data = first; chLate = new Set();
    if (guess && S.span === span) { fillTelemetry(); fillPicker(); S.chLast = chShownIds(); return loadCharts(true); }
  }
  const out = await call("bot_charts", bot, span, ids || chShownIds(), some || !held ? "" : held.mark || "");
  if (S.bot !== bot || S.span !== span || out.error || out.same || seq !== st.seq) return;  // same: as they show
  if (some && out.rows !== held.rows) return loadCharts();  // it trained on meanwhile: every chart anew
  if (!some && (!ids || out.rows !== held.rows)) chLate = new Set(ids ? chShownIds() : []);
  if (ids) ids.forEach(id => chLate.delete(id));
  st.data = ids ? Object.assign(out, { series: Object.assign({}, held.series, out.series), bands: Object.assign({}, held.bands, out.bands) }) : out;
  S.chLast = chShownIds();
  fillTelemetry();
  fillPicker();
  if (chLate.size) document.querySelectorAll("#telemetry canvas[data-chart]").forEach(cv => { if (chLate.has(cv.dataset.chart)) chSeen.observe(cv); });
}
// The charts a refresh asks for: the ones on show within a scroll of the window, and any without points yet. The
// others (chLate, once there are newer numbers) keep their last points and are read when they come near.
let chLate = new Set(), chComing = 0;
function chDue() {
  const near = new Set();
  document.querySelectorAll("#telemetry canvas[data-chart]").forEach(cv => {
    const box = cv.getBoundingClientRect();
    if (box.bottom > -2 * CH_NEAR && box.top < innerHeight + 2 * CH_NEAR) near.add(cv.dataset.chart);
  });
  return chShownIds().filter(id => near.has(id) || !chPoints(id));
}

// ---------- drawing the page ----------
function chColour(folder) { const f = chFolder(folder); return `var(--c${f ? f.colour : 0})`; }
// A number in its chart's unit: "42%", "88 km/h", "3.1/min".
function chValue(v, unit) {
  if (v == null || !isFinite(v)) return "–";
  const a = Math.abs(v), text = a >= 1 && a < 10 ? num(v, 2) : fmt(v);
  if (!unit) return text;
  return unit === "%" || unit.startsWith("/") ? text + unit : text + " " + unit;
}
function chPoints(id) { const d = chData(); return (d && d.series && d.series[id]) || null; }
function chartCardHTML(c, place) {
  const pinned = chIsPinned(c.id), inYours = place === YOURS, f = chFolder(c.folder) || { title: "" };
  const key = `${place}-${c.id}`, open = chState().menu === key;
  return `<section class="chart" data-chart-id="${esc(c.id)}" data-place="${esc(place)}" style="--fc:${chColour(c.folder)}">
    <div class="head">
      <div class="who">${inYours ? `<span class="fchip">${esc(f.title)}</span>` : ""}<h3 title="${esc(c.about)}">${esc(c.title)}</h3></div>
      <div class="ch-tools">
        ${inYours ? "" : `<button type="button" class="iconbtn pin${pinned ? " on" : ""}" id="ch-pin-${esc(key)}" data-chpin="${esc(c.id)}" aria-pressed="${pinned}" title="${pinned ? "In Your charts: click to take it out" : "Add to Your charts"}" aria-label="${pinned ? "Remove " + esc(c.title) + " from Your charts" : "Add " + esc(c.title) + " to Your charts"}">${ICON.pin}</button>`}
        <button type="button" class="iconbtn" id="ch-menu-${esc(key)}" data-chmenu="${esc(key)}" aria-haspopup="menu" aria-expanded="${open}" aria-label="Chart menu: ${esc(c.title)}" title="More">${ICON.dots}</button>
        ${open ? chMenuHTML(c, place, key) : ""}
      </div>
    </div>
    <div class="now"><span class="last num" data-last>–</span><span class="note">${esc(c.about)}</span></div>
    <canvas id="ch-cv-${esc(key)}" data-chart="${esc(c.id)}" tabindex="0" role="img" aria-label="${esc(c.title)}"></canvas>
    <div class="ch-tip" data-tip hidden></div>
    <div class="axis"><span data-x0></span><span class="read" data-read aria-live="polite">agent steps</span><span data-x1></span></div>
  </section>`;
}
function chMenuHTML(c, place, key) {
  const item = (attrs, label, off) => `<button type="button" role="menuitem" ${attrs} ${off ? "disabled" : ""}>${label}</button>`;
  const pins = chPinned(), at = pins.indexOf(c.id), pinned = chIsPinned(c.id);
  return `<div class="ch-menu" role="menu" aria-label="${esc(c.title)}">
    ${item(`data-chpin="${esc(c.id)}"`, pinned ? "Remove from Your charts" : "Add to Your charts")}
    ${place === YOURS ? item(`data-chmove="${esc(c.id)}" data-by="-1"`, "Move earlier", at <= 0) + item(`data-chmove="${esc(c.id)}" data-by="1"`, "Move later", at < 0 || at >= pins.length - 1) + item(`data-chmove="${esc(c.id)}" data-by="-999"`, "Move to the start", at <= 0) : ""}
    ${item(`data-chlarge="${esc(c.id)}"`, "Open large")}
    ${item(`data-chabout="${esc(c.id)}"`, "Numbers and details…")}
  </div>`;
}
function folderHTML(id, title, about, charts, colour, place) {
  const open = chOpen().has(id), n = charts.length;
  const add = id === YOURS ? `<button type="button" class="btn small" data-act="ch-add">+ Add chart</button>` : "";
  const body = !open ? "" : n ? `<div class="charts">${charts.map(c => chartCardHTML(c, place)).join("")}</div>`
    : `<div class="ch-empty">No charts here yet. <button type="button" class="btn link" data-act="ch-add">Add charts</button> from any folder, or with the pin on a chart.</div>`;
  return `<section class="ch-folder${open ? "" : " closed"}" data-folder="${esc(id)}" style="--fc:${colour}">
    <div class="ch-head"><button type="button" class="ch-fold" id="ch-fold-${esc(id)}" data-chfold="${esc(id)}" aria-expanded="${open}">${ICON.chev}<span class="swatch" aria-hidden="true"></span><span class="name">${esc(title)}</span><span class="tag">${n} chart${n === 1 ? "" : "s"}</span></button><span class="about">${esc(about)}</span>${add}</div>
    ${body}
  </section>`;
}
// What the chosen range covers, and what the dashed lines are when there are any.
function chNote(d, span = S.span) {
  const changes = d.changes || [], last = changes[changes.length - 1];
  const key = changes.length ? "Dashed line: a settings change, point at it to read it" : "";
  if (span === "all" || d.span !== span) return key;
  if (span === "change") return last ? `Since your change at ${steps(last.steps)} steps, ${chWhen(last)}` : "No settings change found yet: this is all of its training";
  const range = d.seconds < SPANS[span] * 0.98 ? `Only ${duration(d.seconds)} of training so far` : "Training time: a pause does not count";
  return [range, key].filter(Boolean).join(". ");
}
function chSpanButtons(span) {
  return [["all", "All"], ...Object.entries(SPAN_WORDS)].map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${span === v}">${label[0].toUpperCase() + label.slice(1)}</button>`).join("");
}
function chSmoothButtons() {
  return [["0", "Raw"], ["1", "Smoothed"]].map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${String(chSmooth()) === String(v === "1")}">${label}</button>`).join("");
}
function telemetryHTML() {
  const d = chData(), b = S.data;
  if (!d) return `<div class="heading"><h2 class="display">Charts</h2></div><div class="empty">Loading the charts…</div>`;
  if (!d.rows) {
    const waits = b.status === "training" || b.status === "starting";
    return `<div class="heading"><h2 class="display">Charts</h2></div><div class="empty"><b>${waits ? "The first numbers are on their way" : "Nothing to chart yet"}</b><br>${waits ? "The charts appear here a few minutes into training." : b.copy || b.copy_first ? "The training charts appear here once the bot trains." : `Once ${esc(b.name)} trains, its rewards, its speed, its play and how it learns are drawn here.`}</div>`;
  }
  const yours = folderHTML(YOURS, "Your charts", "Pinned here from any folder", chPinned().map(chById), "var(--c0)", YOURS);
  const folders = d.folders.map(f => [f, d.charts.filter(c => c.folder === f.id)]).filter(([, cs]) => cs.length)
    .map(([f, cs]) => folderHTML(f.id, f.title, f.about, cs, chColour(f.id), f.id)).join("");
  return `<div class="heading"><h2 class="display">Charts</h2><div class="row ch-controls">
      <div class="seg" data-seg="chsmooth" aria-label="Smoothing">${chSmoothButtons()}</div>
      <div class="seg" data-seg="span" aria-label="How much of the training the charts show">${chSpanButtons(S.span)}</div></div></div>
    <div class="ch-note muted">${esc(chNote(d))}</div>
    <div class="ch-folders">${yours}${folders}</div>`;
}
// Writes the charts' frame when it changed, then the numbers and lines of every chart on show.
function fillTelemetry() {
  const box = $("#telemetry");
  if (!box || !S.data) return;
  let fresh = false;
  const changed = [];
  keepFocus(() => { fresh = put(box, telemetryHTML()); });
  box.querySelectorAll("section.chart").forEach(card => {
    const c = chById(card.dataset.chartId), pts = chPoints(card.dataset.chartId) || [];
    if (!c) return;
    const last = chLine(pts)[pts.length - 1];  // the line's end: smoothed when the line is
    const say = (part, text) => { const el = card.querySelector(part); if (el.textContent !== text) el.textContent = text; };
    say("[data-last]", last ? chValue(last[1], c.unit) : "–");
    say("[data-x0]", pts.length ? steps(pts[0][0]) : "");
    say("[data-x1]", pts.length ? steps(last[0]) : "");
    const cv = card.querySelector("canvas");
    cv.setAttribute("aria-label", pts.length ? `${c.title} over agent steps, now ${chValue(last[1], c.unit)}. Arrow keys read earlier values, Enter opens it large.` : `${c.title}: no numbers yet`);
    const key = JSON.stringify([pts.length, pts[0], last, chSmooth(), S.theme, (chData().changes || []).length]);
    if (fresh || cv.__key !== key) { cv.__key = key; changed.push(cv); }
  });
  if (fresh) chSeen.disconnect();  // the old charts are gone
  chDraw(changed);
  // The point read stays on its step: the new numbers may hold it at another place.
  const hover = S.chHover, pts = hover && changed.includes(hover.cv) ? chPoints(hover.cv.dataset.chart) || [] : [];
  if (pts.length) chMark(hover.cv, chNearest(pts, hover.step), hover.px);
}
// Draws these charts: the ones in or near the window now, each other one when it is scrolled near.
const CH_NEAR = 300;
const chSeen = new IntersectionObserver(entries => {
  const come = entries.filter(e => e.isIntersecting).map(e => e.target);
  come.forEach(chDrawNow);
  if (come.some(cv => chLate.has(cv.dataset.chart))) { clearTimeout(chComing); chComing = setTimeout(loadCharts, 60); }
}, { rootMargin: CH_NEAR + "px 0px" });
function chDrawNow(cv) {
  chSeen.unobserve(cv); cv.__waits = false;
  const c = chById(cv.dataset.chart);
  if (c) drawSeries(cv, c);
}
function chDraw(canvases) {
  const near = canvases.filter(cv => { const box = cv.getBoundingClientRect(); return box.bottom > -CH_NEAR && box.top < innerHeight + CH_NEAR; });
  canvases.forEach(cv => { if (!near.includes(cv)) { cv.__waits = true; chSeen.observe(cv); } });
  near.forEach(chDrawNow);
}

// ---------- the settings changes ----------
// When a change was made: known to the minute, or only between two saves.
function chWhen(m) {
  if (!m.at) return "";
  const now = Date.now() / 1000;
  if (!m.until) return ago(m.at);
  return m.until - m.at > Math.max(3600, (now - m.at) * 0.2) && ago(m.at) !== ago(m.until) ? `between ${ago(m.at)} and ${ago(m.until)}` : "about " + ago(m.at);
}
// The changes on a chart that shows the steps from x0 to x1, and those within a few pixels of the canvas's `x`.
function chChanges(cv, x0, x1) { return (chHeld(cv).changes || []).filter(m => m.steps >= x0 && m.steps <= x1); }
function chChangesAt(cv, x) { return cv.__X && x != null ? chChanges(cv, cv.__x0, cv.__x1).filter(m => Math.abs(cv.__X(m.steps) - x) <= 5) : []; }
function chTip(cv, found) {
  const tip = cv.parentElement.querySelector("[data-tip]");
  if (!tip) return;
  tip.hidden = !found.length;
  if (!found.length) return;
  put(tip, found.slice(-3).map(m => `<div>${m.lines.map(l => `<b>${esc(l)}</b>`).join("")}<span>${esc([chWhen(m), `at ${steps(m.steps)} steps`].filter(Boolean).join(", "))}</span></div>`).join(""));
  const at = cv.__X(found[found.length - 1].steps), room = cv.clientWidth;
  tip.style.left = at < room / 2 ? cv.offsetLeft + at + 8 + "px" : "auto";
  tip.style.right = at < room / 2 ? "auto" : cv.parentElement.clientWidth - cv.offsetLeft - at + 8 + "px";
}

// ---------- the lines ----------
// What a canvas draws: `raw` points (null while on their way), their 95% range `band`, and the settings
// `changes`. The large window's canvas brings its own (`cv.__large()`): also the steps it shows (`from`, `to`),
// the `other` bot's points, whether each line's newest point is among them (`tip`, `otherTip`), and `read`, which
// writes the point read.
function chHeld(cv) {
  if (cv.__large) return cv.__large();
  const d = chData() || {};
  return { raw: chPoints(cv.dataset.chart), band: (d.bands || {})[cv.dataset.chart] || [], changes: d.changes, tip: true };
}
// The line's points, smoothed when asked: an average of the points around each, wider for longer series.
function chLine(pts) {
  if (!chSmooth() || pts.length < 5) return pts;
  const k = Math.max(2, Math.round(pts.length / 25)), out = [];
  let sum = 0;
  const prefix = [0];
  pts.forEach(p => { sum += p[1]; prefix.push(sum); });
  for (let i = 0; i < pts.length; i++) {
    const a = Math.max(0, i - k), b = Math.min(pts.length, i + k + 1);
    out.push([pts[i][0], (prefix[b] - prefix[a]) / (b - a)]);
  }
  return out;
}
function chShort(v, digits, unit) {
  const [by, word] = Math.abs(v) >= 1e9 ? [1e9, "B"] : Math.abs(v) >= 1e6 ? [1e6, "M"] : Math.abs(v) >= 1e3 ? [1e3, "k"] : [1, ""];
  return plus((v / by).toLocaleString(undefined, { maximumSignificantDigits: digits })) + word + (unit === "%" ? unit : "");
}
// The two ends of a chart's scale as short as they still differ, without the unit ("63.1k", "60.3k"; "42%").
function chEnds(hi, lo, unit) {
  let digits = 3;
  while (hi > lo && digits < 8 && chShort(hi, digits, unit) === chShort(lo, digits, unit)) digits++;
  return [chShort(hi, digits, unit), chShort(lo, digits, unit)];
}
// Round numbers from lo to hi, at most about `most`, each with its label: [[2000000, "2M"], …].
function chTicks(lo, hi, most, unit) {
  const rough = (hi - lo) / Math.max(1, most), size = 10 ** Math.floor(Math.log10(rough));
  const gap = [1, 2, 5, 10].find(k => k * size >= rough * 0.999) * size, place = Math.floor(Math.log10(gap) + 1e-9), out = [];
  for (let k = Math.ceil(lo / gap - 1e-9); k * gap <= hi + gap * 1e-9; k++) {
    const v = k * gap || 0, digits = k ? Math.floor(Math.log10(Math.abs(v)) + 1e-9) - place + 1 : 1;
    out.push([v, chShort(v, Math.max(1, Math.min(15, digits)), unit)]);
  }
  return out;
}
// Draws chart `c` on its canvas: three rules, its highest and lowest numbers at the left, the line in its
// folder's colour (the raw line faint under a smoothed one), a square on the newest point, and the point
// `mark` (an index) pointed at or chosen with the keys. The large window's canvas gets a rule and a label at each
// round number, steps under it, and the other bot's line, dashed, behind.
function drawSeries(cv, c, mark = null) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (!w || !h) return;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const g = cv.getContext("2d"); g.scale(dpr, dpr);
  const css = getComputedStyle(cv.closest(".chart, .lc-plot") || document.documentElement);
  const ink = name => css.getPropertyValue(name).trim();
  const held = chHeld(cv), large = !!cv.__large, asked = held.raw, raw = asked || [], other = chLine(held.other || []);
  const foot = large ? 26 : 6;
  g.strokeStyle = ink("--rule"); g.lineWidth = 1;
  for (let k = 0; k < 3 && !large; k++) { const y = Math.round(6 + k * (h - 12) / 2) + 0.5; g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); }
  if (!asked) return;  // on their way
  if (!raw.length && !other.length) {
    g.fillStyle = ink("--dim"); g.font = `12px ${ink("--sans") || "sans-serif"}`; g.textAlign = "center";
    g.fillText("No numbers yet", w / 2, h / 2 + 4);
    return;
  }
  const line = chLine(raw), smooth = line !== raw;
  const band = held.band || [];  // a 95% range under the line (the strength chart)
  const x0 = large ? held.from : raw[0][0], x1 = large ? held.to : raw[raw.length - 1][0];
  // The points the scale is made for: those on show, or the two a line without any crosses the chart between.
  const inside = ps => {
    const some = ps.filter(([x]) => x >= x0 && x <= x1), after = some.length ? 0 : ps.findIndex(([x]) => x > x1);
    return after > 0 ? ps.slice(after - 1, after + 1) : some;
  };
  const shown = [...inside(raw), ...inside(other)];
  let lo = Infinity, hi = -Infinity;
  for (const [, y] of shown.length ? shown : [...raw, ...other]) { lo = Math.min(lo, y); hi = Math.max(hi, y); }
  for (const [, a, b] of inside(band)) { lo = Math.min(lo, a); hi = Math.max(hi, b); }
  const flat = hi - lo < 1e-12 * Math.max(1, Math.abs(hi));
  // A speed or a time that hardly moves looks steady: its scale spans at least a fifth of it. The other charts
  // keep theirs, so a slow change in how the bot learns stays visible, and no share is marked above 100%.
  const least = 0.2 * hi - (hi - lo);
  if (c.folder === "speed" && c.unit !== "%" && !flat && least > 0) { hi += least / 2; lo = lo >= 0 ? Math.max(0, lo - least / 2) : lo - least / 2; }
  const [top, bottom] = chEnds(hi, lo, c.unit);
  if (flat) { const room = Math.max(1, Math.abs(hi) * 0.1); hi += room; lo -= room; }
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  g.font = `${large ? 13 : 11}px ${ink("--sans") || "sans-serif"}`;
  const levels = large ? chTicks(lo, hi, Math.max(3, h / 60), c.unit) : [];
  const gutter = Math.max(44, Math.ceil(Math.max(...[top, bottom, ...levels.map(l => l[1])].map(text => g.measureText(text).width))) + 8);
  if (!large) cv.parentElement.querySelector("[data-x0]").style.paddingLeft = gutter + "px";  // under the line's start
  const X = x => gutter + (x1 > x0 ? (x - x0) / (x1 - x0) : 0.5) * (w - gutter - 6);
  Object.assign(cv, { __gutter: gutter, __X: X, __x0: x0, __x1: x1 });
  const Y = y => h - foot - (y - lo) / (hi - lo) * (h - 6 - foot);
  // The highest and lowest numbers at their heights (one, for a flat line).
  g.fillStyle = ink("--dim"); g.textAlign = "left";
  const label = (text, y) => g.fillText(text, 0, Math.max(10, Math.min(h - 2, y + 4)));
  if (large) {
    levels.forEach(([v, text]) => { const y = Math.round(Y(v)) + 0.5; label(text, y); g.beginPath(); g.moveTo(gutter, y); g.lineTo(w, y); g.stroke(); });
    const times = x1 > x0 ? chTicks(x0, x1, Math.max(2, (w - gutter) / 130)) : [[x0, steps(x0)]];
    if (times.length) times[0][1] += " steps";
    times.forEach(([v, text]) => {
      const half = g.measureText(text).width / 2, x = Math.round(X(v)) + 0.5;
      g.beginPath(); g.moveTo(x, h - foot); g.lineTo(x, h - foot + 5); g.stroke();
      g.fillText(text, Math.max(gutter - 4, Math.min(w - 2 * half, x - half)), h - 6);
    });
    g.beginPath(); g.rect(gutter, 0, w - gutter, h - foot); g.clip();
  }
  else if (flat) label(top, Y((hi + lo) / 2)); else { label(top, Y(hi - pad)); label(bottom, Y(lo + pad)); }
  const colour = ink("--line") || ink("--text");
  const read = mark != null && S.chHover && S.chHover.cv === cv ? S.chHover.changes : [];
  g.lineWidth = 1; g.setLineDash([3, 3]);
  chChanges(cv, x0, x1).forEach(m => {
    const x = Math.round(X(m.steps)) + 0.5;
    g.strokeStyle = ink(read.includes(m) ? "--text" : "--dim"); g.globalAlpha = read.includes(m) ? 1 : 0.6;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke();
  });
  g.setLineDash([]); g.globalAlpha = 1;
  const dot = ([x, y], size) => { if (x >= x0 && x <= x1) g.fillRect(X(x) - size / 2, Y(y) - size / 2, size, size); };
  const stroke = (pts, width, alpha, colour) => {
    g.beginPath();
    pts.forEach(([x, y], i) => { if (i === 0) g.moveTo(X(x), Y(y)); else g.lineTo(X(x), Y(y)); });
    g.globalAlpha = alpha; g.strokeStyle = colour; g.lineWidth = width; g.lineJoin = "round"; g.lineCap = "round"; g.stroke(); g.globalAlpha = 1;
  };
  const marked = mark != null && line[mark] ? line[mark] : null;
  if (marked) {
    const x = Math.round(X(marked[0])) + 0.5;
    g.strokeStyle = ink("--dim"); g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke();
  }
  if (band.length > 1) {
    g.beginPath();
    band.forEach(([x, a], i) => { if (i === 0) g.moveTo(X(x), Y(a)); else g.lineTo(X(x), Y(a)); });
    [...band].reverse().forEach(([x, , b]) => g.lineTo(X(x), Y(b)));
    g.closePath(); g.globalAlpha = 0.18; g.fillStyle = colour; g.fill(); g.globalAlpha = 1;
  }
  if (other.length) {
    const at = marked && chBeside(other, marked[0]);
    g.setLineDash([9, 5]); stroke(other, 2, 1, ink("--line2")); g.setLineDash([]);
    g.fillStyle = ink("--line2");
    if (held.otherTip) dot(other[other.length - 1], 7);
    if (at) dot(at, 8);
  }
  if (!raw.length) return;
  if (smooth) stroke(raw, 1, 0.3, colour);
  if (line.length > 1) stroke(line, 2, 1, colour);
  g.fillStyle = colour;
  if (held.tip) dot(line[line.length - 1], 7);
  if (marked) {
    g.fillStyle = ink("--panel"); g.fillRect(X(marked[0]) - 6, Y(marked[1]) - 6, 12, 12);
    g.fillStyle = colour; g.fillRect(X(marked[0]) - 4, Y(marked[1]) - 4, 8, 8);
  }
}

// ---------- reading a chart: the pointer or the arrow keys ----------
// `px`: where on the canvas the pointer is (a settings change near it is read too); without one, the point's place.
function chMark(cv, index, px = null) {
  const c = chById(cv.dataset.chart), held = chHeld(cv), raw = held.raw || [];
  if (!c || !raw.length) return;
  if (cv.__waits) chDrawNow(cv);
  index = Math.max(0, Math.min(raw.length - 1, index));
  const line = chLine(raw), read = cv.parentElement.querySelector("[data-read]");
  if (S.chHover && S.chHover.cv !== cv) chUnmark();
  S.chHover = { cv, index, px, step: raw[index][0], changes: chChangesAt(cv, px) };
  const smoothed = line !== raw ? ` (smoothed ${chValue(line[index][1], c.unit)})` : "";
  if (read) { read.textContent = `${chValue(raw[index][1], c.unit)}${smoothed} at ${steps(raw[index][0])} steps`; read.classList.add("on"); }
  if (held.read) held.read(raw[index], line[index]);
  if (px == null) S.chHover.changes = chChangesAt(cv, cv.__X(raw[index][0]));
  drawSeries(cv, c, index);
  chTip(cv, S.chHover.changes);
}
function chUnmark() {
  const hover = S.chHover;
  S.chHover = null;
  if (!hover || !hover.cv.isConnected) return;
  const read = hover.cv.parentElement.querySelector("[data-read]"), c = chById(hover.cv.dataset.chart);
  if (read) { read.textContent = "agent steps"; read.classList.remove("on"); }
  if (hover.cv.__large) chHeld(hover.cv).read(null);
  if (c) drawSeries(hover.cv, c);
  chTip(hover.cv, []);
}
function chNearest(raw, step) {
  let best = 0;
  for (let i = 1; i < raw.length; i++) if (Math.abs(raw[i][0] - step) < Math.abs(raw[best][0] - step)) best = i;
  return best;
}
// The other bot's point beside `step`; none where its line does not reach.
function chBeside(pts, step) {
  if (!pts.length) return null;
  const room = pts.length > 1 ? (pts[pts.length - 1][0] - pts[0][0]) / (pts.length - 1) : 0;
  return step < pts[0][0] - room || step > pts[pts.length - 1][0] + room ? null : pts[chNearest(pts, step)];
}
// The agent steps at the window's `clientX`, no further than the ends of what is shown.
function chStepAt(cv, clientX, x0, x1) {
  const box = cv.getBoundingClientRect();
  return x0 + Math.min(1, Math.max(0, (clientX - box.left - (cv.__gutter || 0)) / Math.max(1, box.width - (cv.__gutter || 0) - 6))) * (x1 - x0);
}
function chIndexAt(cv, clientX) {
  const { raw, from, to } = chHeld(cv);
  return raw && raw.length ? chNearest(raw, chStepAt(cv, clientX, from ?? raw[0][0], to ?? raw[raw.length - 1][0])) : null;
}
document.addEventListener("mousemove", e => {
  const cv = e.target.closest ? e.target.closest("canvas[data-chart]") : null;
  if (cv) {
    const i = chIndexAt(cv, e.clientX), px = e.clientX - cv.getBoundingClientRect().left, hover = S.chHover;
    if (i == null) return;
    if (!hover || hover.cv !== cv || hover.index !== i || hover.changes.length !== chChangesAt(cv, px).length) chMark(cv, i, px);
  }
  else if (S.chHover && document.activeElement !== S.chHover.cv) chUnmark();
});
document.addEventListener("keydown", e => {
  const cv = e.target.closest && e.target.closest("canvas[data-chart]");
  if (cv) {
    if (e.key === "Enter" && !cv.__large) { e.preventDefault(); return openLargeChart(cv.dataset.chart); }
    const n = (chHeld(cv).raw || []).length, at = S.chHover && S.chHover.cv === cv ? S.chHover.index : n;
    const to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: n - 1 }[e.key];
    if (to != null && n) { e.preventDefault(); chMark(cv, to); }
    else if (e.key === "Escape") chUnmark();
    return;
  }
  if (e.key === "Escape" && chState().menu && $("#modal").hidden) { const key = chState().menu; chState().menu = null; fillTelemetry(); const b = document.getElementById("ch-menu-" + key); if (b) b.focus(); }
});
document.addEventListener("focusout", e => { if (S.chHover && e.target === S.chHover.cv) chUnmark(); });
document.addEventListener("click", e => {
  const cv = e.target.closest("#telemetry canvas[data-chart]");
  if (cv) openLargeChart(cv.dataset.chart);
});
document.addEventListener("click", e => {  // a click anywhere else closes a chart's menu
  if (S.ch && S.ch.menu && !e.target.closest(".ch-menu, [data-chmenu]")) { S.ch.menu = null; fillTelemetry(); }
});
window.addEventListener("resize", () => {
  if (S.view !== "bot" || S.tab !== "overview" || !S.data || S.resizing) return;
  S.resizing = requestAnimationFrame(() => {
    S.resizing = 0; chUnmark();
    chDraw([...document.querySelectorAll("#telemetry canvas[data-chart]")]);
    drawCopyCharts();
    if (largeOpen()) drawLarge();
  });
});

// ---------- choosing charts ----------
on("click", t => {
  if (t.dataset.chfold) {
    const open = chOpen(), id = t.dataset.chfold;
    if (open.has(id)) open.delete(id); else open.add(id);
    chSave({ open: [...open] }); fillTelemetry(); loadCharts(true); return;
  }
  if (t.dataset.chpin) {
    chTogglePin(t.dataset.chpin); chState().menu = null;
    fillTelemetry(); loadCharts(true); if ($("#ch-picker")) fillPicker(); return;
  }
  if (t.dataset.chmenu) { const st = chState(); st.menu = st.menu === t.dataset.chmenu ? null : t.dataset.chmenu; fillTelemetry(); const first = $(".ch-menu [role=menuitem]:not([disabled])"); if (first) first.focus(); return; }
  if (t.dataset.chmove) {
    // Moved among this bot's charts; the ones pinned on another bot's keep their places.
    const shown = chPinned(), at = shown.indexOf(t.dataset.chmove), by = Number(t.dataset.by);
    if (at < 0) return;
    const chosen = chPrefs().pinned, all = Array.isArray(chosen) ? chosen.filter((id, i) => chosen.indexOf(id) === i) : shown.slice();
    const moved = shown.slice();
    moved.splice(at, 1); moved.splice(Math.max(0, Math.min(moved.length, at + by)), 0, t.dataset.chmove);
    let k = 0;
    chSetPinned(all.map(id => shown.includes(id) ? moved[k++] : id)); fillTelemetry();
    const b = document.getElementById("ch-menu-" + chState().menu); if (b) b.focus();
    return;
  }
  if (t.dataset.chlarge) { const id = t.dataset.chlarge; chState().menu = null; fillTelemetry(); return openLargeChart(id); }
  if (t.dataset.chabout) { const id = t.dataset.chabout; chState().menu = null; fillTelemetry(); return chDetails(id); }
  if (t.dataset.chdefault != null) { chSetPinned(null); fillPicker(); fillTelemetry(); loadCharts(true); return; }  // each bot's own
  return SKIP;
});
SEGS.chsmooth = value => { chSave({ smooth: value === "1" }); S.chHover = null; fillTelemetry(); };
SEGS.span = value => { S.span = value; S.chHover = null; loadCharts(); };

// The Add charts list: every chart by folder, searchable; a click adds it to Your charts or takes it out.
ACTIONS["ch-add"] = () => {
  chState().query = "";
  modal(`<h2 class="display">Add charts</h2>
    <div class="muted" style="font-size:13px;">Pick the charts to keep in <b>Your charts</b> at the top of the Overview. Click one again to take it out. Your choice is kept for every bot.</div>
    <label class="search"><span class="sr">Search charts</span>${ICON.search}<input id="ch-search" class="field" type="search" placeholder="Search charts" autocomplete="off"></label>
    <div id="ch-picker" class="ch-picker"></div>
    <div class="foot"><button type="button" class="btn ghost" data-chdefault="1">Back to the starting set</button><button type="button" class="btn primary" data-close="1">Done</button></div>`);
  $(".modal").classList.add("wide");
  fillPicker();
  $("#ch-search").focus();
};
function fillPicker() {
  const box = $("#ch-picker"), d = chData();
  if (!box) return;
  if (!d) return put(box, `<div class="empty">Loading the charts…</div>`);
  if (!d.charts.length) return put(box, `<div class="empty">The charts can be chosen once the bot has trained: they are made from what its training records.</div>`);
  const q = chState().query.trim().toLowerCase();
  const hit = (c, f) => !q || [c.title, c.about, c.id, f.title].some(s => String(s).toLowerCase().includes(q));
  const groups = d.folders.map(f => [f, d.charts.filter(c => c.folder === f.id && hit(c, f))]).filter(([, cs]) => cs.length);
  keepFocus(() => put(box, groups.length ? groups.map(([f, cs]) => `<section class="ch-pick-group" style="--fc:var(--c${f.colour})" aria-label="${esc(f.title)}">
      <div class="ch-pick-head"><span class="swatch" aria-hidden="true"></span>${esc(f.title)}<span class="muted">${cs.length}</span></div>
      ${cs.map(c => { const on = chIsPinned(c.id); return `<button type="button" class="ch-pick${on ? " on" : ""}" id="ch-pick-${esc(c.id)}" data-chpin="${esc(c.id)}" aria-pressed="${on}"><span class="box" aria-hidden="true"></span><span class="t"><b>${esc(c.title)}</b><span class="muted">${esc(c.about)}</span></span></button>`; }).join("")}
    </section>`).join("") : `<div class="empty">No chart matches “${esc(q)}”.</div>`));
}
on("input", el => { if (el.id === "ch-search") { chState().query = el.value; fillPicker(); } });

// A chart's numbers and details: what it shows, the nerd explanation, and its points as a table.
function chDetails(id) {
  const c = chById(id);
  if (!c) return;
  const pts = (chPoints(id) || []).slice().reverse(), f = chFolder(c.folder) || { title: "" };
  const rows = pts.slice(0, 200).map(([x, y]) => `<tr><td class="mono">${num(x)}</td><td class="mono">${esc(chValue(y, c.unit))}</td></tr>`).join("");
  modal(`<h2 class="display">${esc(c.title)}</h2>
    <div style="font-size:13.5px;">${esc(c.about)} <span class="muted">Folder: ${esc(f.title)}.</span></div>
    <details class="nerd"><summary class="btn link">Nerd explanation</summary><div class="guide" style="max-width:none;"><p>${codeMarks(esc(c.nerd || c.id))}</p><p>Column <code class="mono">${esc(c.id.startsWith("share_") ? "paid_abs_" + c.id.slice(6) : c.id)}</code> of the bot's metrics.csv. Each point is the average of the rounds in its stretch of agent steps, and the last one of the newest rounds, up to 20 (${pts.length} points${spanLoaded() ? ", " + SPAN_WORDS[S.span] : ""}).</p></div></details>
    ${rows ? `<div class="ch-table"><table><thead><tr><th>Agent steps</th><th>${esc(c.title)}</th></tr></thead><tbody>${rows}</tbody></table></div>` : `<div class="muted">No numbers yet.</div>`}
    <div class="foot"><button type="button" class="btn" data-close="1">Close</button></div>`);
}
