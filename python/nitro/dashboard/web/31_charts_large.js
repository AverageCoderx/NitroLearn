// One chart in a large window (a click on a chart, Enter, or "Open large" in its menu): the same line, number and
// explanation as the small one, drawn and read by 31_charts.js, with a zoom that asks for the points of the part
// on show only (`bot_chart`), and another bot's line behind it. The bot compared with is remembered while the app
// is open. While the bot trains it keeps up, unless an older part is on show.

// S.lc: { bot, id, span, zoom: null or { x0, x1: null = the newest }, data: the last bot_chart answer, zoomed: the
// zoom its detail is of, note, error, seq, picking, query }. S.lcWith: { bot: the one it is compared with }.
const LARGE_MANY = 8;  // more bots than this get a search box
const PAID_FOLDERS = ["rewards", "shares", "fires", "reward_details"];
function largeOpen() { return !!(S.lc && document.getElementById("lc-canvas")); }
function largeWith() { return (S.lcWith || {})[S.lc.bot] || ""; }
function largeOther() { const o = S.lc.data && S.lc.data.other; return o && o.name === largeWith() ? o : null; }

function openLargeChart(id) {
  const c = chById(id);
  if (!c) return;
  chUnmark();
  S.lc = { bot: S.bot, id, span: S.span, zoom: null, data: null, zoomed: "", note: "", error: "", seq: 0, picking: false, query: "" };
  modal(`<h2 class="display"><span class="cap">${esc(S.bot)}</span>${esc(c.title)}</h2>
    <div class="lc-top"><div class="muted lc-about">${esc(c.about)}</div>
      <div class="row lc-controls"><div class="seg" data-seg="lcsmooth" aria-label="Smoothing">${chSmoothButtons()}</div>
      <div class="seg" data-seg="lcspan" aria-label="How much of the training the chart shows">${chSpanButtons(S.span)}</div>
      <button type="button" class="btn small" id="lc-whole" data-lcwhole="1" disabled>Whole run</button>
      <div class="lc-with" id="lc-with"></div></div></div>
    <div class="lc-key" id="lc-key" aria-live="polite"></div>
    <div class="lc-plot">
      <canvas id="lc-canvas" data-chart="${esc(id)}" tabindex="0" role="img" aria-label="${esc(c.title)}" aria-describedby="lc-hint"></canvas>
      <div class="lc-drag" id="lc-drag" hidden></div><div class="ch-tip" data-tip hidden></div>
    </div>
    <div class="lc-notes" id="lc-notes"></div>
    <div class="foot"><span class="muted lc-hint" id="lc-hint">Drag across a part to zoom in. Keys: <b>+</b> and <b>-</b> zoom, the arrows move, <b>0</b> zooms all the way out.</span><button type="button" class="btn" data-close="1">Close</button></div>`);
  $(".modal").classList.add("lc");
  $(".modal").style.setProperty("--fc", chColour(c.folder));
  $(".modal").classList.toggle("grey", !(chFolder(c.folder) || {}).colour);
  const cv = $("#lc-canvas");
  cv.__large = largeHeld;
  largeMouse(cv);
  $(".modal").tabIndex = -1;  // a click beside the chart keeps the keys working
  $(".modal").addEventListener("keydown", largeKeys);
  $(".modal").addEventListener("mousedown", e => { if (S.lc.picking && !e.target.closest("#lc-with")) largePick(false); });
  cv.focus({ preventScroll: true });
  drawLarge();
  return loadLarge();
}

// ---------- the points ----------
function largeKey() { return S.lc.zoom ? JSON.stringify(S.lc.zoom) : ""; }
async function loadLarge() {
  const st = S.lc, seq = ++st.seq, key = largeKey(), other = largeWith(), zoom = st.zoom;
  const out = await call("bot_chart", st.bot, st.id, st.span, zoom && [zoom.x0, zoom.x1], other);
  if (S.lc !== st || seq !== st.seq || !largeOpen()) return;
  st.error = out.error ? tidy(out.error) : "";
  if (out.error) return drawLarge();
  if (out.other && out.other.gone) {
    delete S.lcWith[st.bot];
    st.note = `There is no bot called ${other} any more, so nothing is compared.`;
  }
  st.data = out; st.zoomed = key;
  // The run was started again, or the longer bot is not compared any more: what is shown ends with the points.
  const end = largeEnds()[1];
  if (zoom && zoom.x0 >= end) { st.zoom = null; return loadLarge(); }
  if (zoom && zoom.x1 > end) zoom.x1 = null, st.zoomed = largeKey();
  drawLarge();
}
// Each refresh while it is open; an older part does not change.
function refreshLarge() { if (!S.lc.zoom || S.lc.zoom.x1 == null) return loadLarge(); }

// The first and last steps of the range chosen: both bots' when all of the training is on show.
function largeEnds() {
  const d = S.lc.data, other = largeOther(), all = d ? d.points.concat(d.span === "all" && other ? other.points : []) : [];
  if (!all.length) return [0, 0];
  return [Math.min(...all.map(p => p[0])), Math.max(...all.map(p => p[0]))];
}
function largeShown() {
  const ends = largeEnds(), zoom = S.lc.zoom;
  return zoom ? [zoom.x0, zoom.x1 ?? ends[1]] : ends;
}
// What 31_charts.js draws on the large canvas; until a part's own points are here, the whole line's.
function largeHeld() {
  const st = S.lc, d = st.data, other = largeOther(), [from, to] = largeShown();
  if (!d) return { raw: null, from, to, read: largeRead };
  const detail = d.detail && st.zoomed === largeKey();
  const others = other ? other.points : [];
  return {
    tip: !st.zoom || st.zoom.x1 == null, otherTip: others.length > 0 && others[others.length - 1][0] <= to,
    raw: detail ? d.detail : d.points, band: detail ? d.detail_band : d.band, changes: d.changes,
    other: !other ? [] : other.detail && (detail || !st.zoom) ? other.detail : others, from, to, read: largeRead,
  };
}

// ---------- zooming ----------
function largeZoom(x0, x1) {
  const st = S.lc, held = largeHeld(), [first, end] = largeEnds(), [from, to] = largeShown(), pts = held.raw || [];
  if (!(end > first)) return;
  // Never closer than a few rounds: there is nothing between two of them.
  const each = pts.length > 1 && (st.zoom ? st.data.every : pts.length < 200);
  const least = each ? 4 * (pts[pts.length - 1][0] - pts[0][0]) / (pts.length - 1) : 0;
  if (x1 - x0 < least) { const mid = (x0 + x1) / 2, wide = Math.max(least, Math.min(x1 - x0, to - from)); x0 = mid - wide / 2; x1 = mid + wide / 2; }
  const width = Math.min(x1 - x0, end - first);
  x0 = Math.max(first, Math.min(end - width, x0)); x1 = x0 + width;
  const zoom = width >= (end - first) * 0.999 ? null : { x0: Math.round(x0), x1: x1 >= end - width * 0.001 ? null : Math.round(x1) };
  if (JSON.stringify(zoom) === JSON.stringify(st.zoom)) return;
  st.zoom = zoom;
  if (S.chHover) chUnmark();
  drawLarge();
  return loadLarge();
}
function largeWhole() { const [first, end] = largeEnds(); return largeZoom(first, end); }
function largeKeys(e) {
  if (e.key === "Escape" && S.lc.picking) { e.stopPropagation(); largePick(false); $("#lc-pick").focus(); return; }
  if (e.key === "Tab" && e.shiftKey && e.target === e.currentTarget) { e.preventDefault(); $(".modal .foot [data-close]").focus(); return; }  // not to the page behind
  if (e.ctrlKey || e.altKey || e.metaKey || e.target.closest("input, .lc-list")) return;
  const [from, to] = largeShown(), width = to - from, cv = $("#lc-canvas"), hover = S.chHover && S.chHover.cv === cv ? S.chHover : null;
  const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (e.key === "+" || e.key === "=") { const mid = hover ? hover.step : (from + to) / 2; largeZoom(mid - width / 4, mid + width / 4); }
  else if (e.key === "-" || e.key === "_") largeZoom(from - width / 2, to + width / 2);
  else if (e.key === "0") largeWhole();
  else if (by && S.lc.zoom && !e.shiftKey) largeZoom(from + by * width / 4, to + by * width / 4);
  else if (by) {
    const pts = largeHeld().raw || [], at = (hover ? hover.index : pts.length) + by;
    if (pts[at] && pts[at][0] >= from && pts[at][0] <= to) chMark(cv, at);
    else if (!hover) chMark(cv, chNearest(pts, to));
  }
  else return;
  e.preventDefault(); e.stopPropagation();
}
// A drag marks the part to zoom in on; a double click shows the whole range again.
function largeMouse(cv) {
  const box = $("#lc-drag");
  let start = null;
  const side = x => Math.max(cv.__gutter || 0, Math.min(cv.clientWidth - 6, x - cv.getBoundingClientRect().left));
  const step = x => chStepAt(cv, x, ...largeShown());
  cv.addEventListener("pointerdown", e => { if (e.button === 0 && cv.__X) { start = e.clientX; cv.setPointerCapture(e.pointerId); } });
  cv.addEventListener("pointermove", e => {
    if (start == null) return;
    const a = side(Math.min(start, e.clientX)), b = side(Math.max(start, e.clientX));
    box.hidden = b - a < 5;
    box.style.left = a + "px"; box.style.width = b - a + "px";
  });
  cv.addEventListener("pointerup", e => {
    if (start == null) return;
    const a = Math.min(start, e.clientX), b = Math.max(start, e.clientX);
    start = null;
    if (!box.hidden) { box.hidden = true; largeZoom(step(a), step(b)); }
  });
  cv.addEventListener("pointercancel", () => { start = null; box.hidden = true; });
  cv.addEventListener("dblclick", largeWhole);
}

// ---------- drawing the window ----------
function drawLarge() {
  const st = S.lc, c = chById(st.id), cv = $("#lc-canvas"), hover = S.chHover && S.chHover.cv === cv ? S.chHover : null;
  const [from, to] = largeShown(), held = largeHeld(), raw = held.raw || [];
  if (!st.zoom && document.activeElement.id === "lc-whole") cv.focus({ preventScroll: true });  // it is about to go off
  $("#lc-whole").disabled = !st.zoom;
  $("#lc-whole").textContent = st.span === "all" ? "Whole run" : "Zoom out";
  if (!st.picking) keepFocus(() => { put($("#lc-with"), largeWithHTML()); });  // an open list keeps its place and the keyboard
  put($("#lc-notes"), largeNotesHTML(c));
  largeRead(null);
  cv.setAttribute("aria-label", raw.length ? `${c.title} from ${num(from)} to ${num(to)} agent steps` : `${c.title}: no numbers yet`);
  if (hover && raw.length) chMark(cv, chNearest(raw, hover.step), hover.px);  // the point read stays on its step
  else drawSeries(cv, c);
}
// The names and their numbers: at the point read (`raw`, and `line`: the same point smoothed), or the newest.
function largeRead(raw, line) {
  const st = S.lc, d = st.data, c = chById(st.id), other = largeOther();
  if (!d) return put($("#lc-key"), `<span class="muted">${st.error ? "" : "Loading the chart…"}</span>`);
  const end = pts => { const l = chLine(pts); return l.length ? l[l.length - 1][1] : null; };
  const name = (cls, text, value) => `<span class="lc-name ${cls}"><i aria-hidden="true"></i><span class="who">${esc(text)}</span> <b class="num">${esc(value)}</b></span>`;
  let mine = chValue(end(d.points), c.unit), theirs = other ? chValue(end(other.points), c.unit) : "", at = "newest numbers";
  if (raw) {
    const smoothed = (value, l) => value + (l == null ? "" : ` (smoothed ${chValue(l, c.unit)})`);
    mine = smoothed(chValue(raw[1], c.unit), line !== raw ? line[1] : null);
    if (other) {
      const pts = largeHeld().other, beside = chBeside(pts, raw[0]), l = beside && chLine(pts)[pts.indexOf(beside)];
      theirs = beside ? smoothed(chValue(beside[1], c.unit), l !== beside ? l[1] : null) : "not trained here";
    }
    at = `at ${num(raw[0])} steps`;
  }
  put($("#lc-key"), name("mine", st.bot, mine) + (other && other.points.length ? name("theirs", other.name, theirs) : "") + `<span class="muted">${at}</span>`);
}
function largeNotesHTML(c) {
  const st = S.lc, d = st.data, other = largeOther(), [from, to] = largeShown(), lines = [st.note, st.error];
  if (d) lines.push(chNote(d, st.span).replace("Dashed line", other ? "Upright dashed line" : "Dashed line"));  // the other bot's is dashed too
  if (d && !other && largeWith() && !st.error) lines.push(`Loading ${largeWith()}'s numbers…`);
  if (other && !other.points.length) lines.push(`${other.name} has no numbers for this chart.`);
  else if (other) {
    const pts = other.points, first = pts[0][0], last = pts[pts.length - 1][0];
    if (last < from || first > to) lines.push(`${other.name} has no numbers in this part: it has trained from ${steps(first)} to ${steps(last)} steps.`);
    if (c.id === "strength") lines.push("Each bot's strength counts from its own first save, so these numbers do not compare.");
    else if (PAID_FOLDERS.includes(c.folder) && d.rewards === "differ") lines.push("These two bots are paid by different rewards, so these reward numbers do not compare.");
    else if (PAID_FOLDERS.includes(c.folder) && d.rewards === "unknown") lines.push("One of these bots' settings cannot be read, so these reward numbers may not compare.");
  }
  if (other) lines.push("Which one plays better? Matches answer that: Tools, Ladder.");
  return lines.filter(Boolean).map(l => `<div>${esc(l)}</div>`).join("");
}

// ---------- the other bot ----------
function largeWithHTML() {
  const st = S.lc, chosen = largeWith(), bots = homeBots().filter(b => b.name !== st.bot);
  if (!bots.length) return "";
  const q = st.query.trim().toLowerCase(), found = bots.filter(b => b.name.toLowerCase().includes(q));
  const search = bots.length > LARGE_MANY ? `<label class="search"><span class="sr">Search your bots</span>${ICON.search}<input id="lc-search" class="field" type="search" placeholder="Search your bots" autocomplete="off" value="${esc(st.query)}"></label>` : "";
  const list = found.map(b => `<button type="button" class="ch-pick${b.name === chosen ? " on" : ""}" data-lcwith="${esc(b.name)}" aria-pressed="${b.name === chosen}"><span class="box" aria-hidden="true"></span><span class="t"><b>${esc(b.name)}</b><span class="muted">${b.agent_steps ? steps(b.agent_steps) + " steps" : "Not trained yet"}</span></span></button>`).join("");
  return `<button type="button" class="btn small" id="lc-pick" data-lcpick="1" aria-expanded="${st.picking}">${chosen ? "Compared with " + esc(chosen) : "Compare with…"}</button>
    ${chosen ? `<button type="button" class="btn small link" id="lc-alone" data-lcwith="">Stop comparing</button>` : ""}
    ${st.picking ? `<div class="lc-list" role="group" aria-label="Your other bots">${search}<div class="lc-bots">${list || `<div class="muted">No bot matches “${esc(st.query.trim())}”.</div>`}</div></div>` : ""}`;
}
function largePick(open) {
  S.lc.picking = open; S.lc.query = "";
  const box = $("#lc-with");
  put(box, largeWithHTML());
  box.classList.toggle("start", box.offsetLeft < 340);  // the list opens to the side with room
  const first = open && $("#lc-search, .lc-list button");
  if (first) first.focus();
}
on("click", t => {
  if (t.dataset.lcwhole) return void largeWhole();
  if (t.dataset.lcpick) return largePick(!S.lc.picking);
  if (t.dataset.lcwith == null) return SKIP;
  S.lcWith = Object.assign({}, S.lcWith, { [S.lc.bot]: t.dataset.lcwith });
  S.lc.note = "";
  largePick(false); $("#lc-pick").focus();
  drawLarge();
  loadLarge();
});
on("input", el => { if (el.id === "lc-search") { S.lc.query = el.value; keepFocus(() => put($("#lc-with"), largeWithHTML())); } });
SEGS.lcsmooth = value => { SEGS.chsmooth(value); drawLarge(); };
SEGS.lcspan = value => { S.lc.span = value; S.lc.zoom = null; S.chHover = null; return loadLarge(); };
