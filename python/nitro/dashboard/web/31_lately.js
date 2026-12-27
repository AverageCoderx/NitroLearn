// The report at the top of the Overview: what changed since the bot was last looked at (or a day, a week, the
// newest settings change), in place of the four steps once the bot has a save. dashboard/lately.py works it out.
S.lately = null;  // {bot, span, key, data}
S.handsAt = Date.now();  // when somebody last did something in this window: a look at the page
["pointerdown", "pointermove", "keydown", "wheel"].forEach(what => document.addEventListener(what, () => { S.handsAt = Date.now(); }, { passive: true }));
function somebodyHere() { return !document.hidden && Date.now() - S.handsAt < 5 * 60000; }

async function loadLately(span) {
  const d = S.data;
  if (!d || S.view !== "bot" || S.tab !== "overview" || !d.saves) return;
  const held = S.lately && S.lately.bot === d.name ? S.lately : null;
  const at = span || (held ? held.asked : "");
  // While it trains a new reading once a minute; at once for another moment, a new save or a check that ended.
  const key = JSON.stringify([d.name, at, d.saves, d.newest_save, d.status, coachCheck(), Math.floor(Date.now() / 60000)]);
  if (held && held.key === key) return;
  const mine = S.lately = Object.assign({ bot: d.name, data: null }, held, { asked: at, key });
  const out = await call("bot_lately", d.name, at, somebodyHere());
  if (S.lately !== mine) return;
  mine.data = out;
  updateHead();
}

const LATELY_SPANS = { look: "Last look", day: "A day", week: "A week", change: "My last change", start: "The start" };
function latelySince(r) {
  const when = r.at ? ago(r.at) : "";
  return { look: `Since you last looked, ${when}`, day: "In the last day", week: "In the last week", change: `Since your last change${when ? ", " + when : ""}`, start: "Since it began" }[r.span];
}
function latelyNumber(v, unit) {
  const a = Math.abs(v), text = num(v, a >= 10 || unit === "%" ? 0 : a >= 1 ? 1 : 2);
  return !unit ? text : unit === "%" || unit.startsWith("/") ? text + unit : `${text} ${unit}`;
}
// One number then and now; pressed, its chart opens large.
function latelyCell(x) {
  return `<button type="button" class="lt-cell" id="lt-${esc(x.chart)}" data-ltchart="${esc(x.chart)}" title="Open its chart"><span class="cap">${esc(x.name)}</span><span class="lt-now">${esc(latelyNumber(x.now, x.unit))}${x.sure ? `<i class="${x.up ? "up" : "down"}" aria-label="${x.up ? "more" : "less"} than before"></i>` : ""}</span><span class="muted">${x.sure ? "" : "about the same: "}it was ${esc(latelyNumber(x.was, x.unit))}</span></button>`;
}
// What it did meanwhile, in a line.
function latelyFacts(r) {
  if (!r.steps) return "";
  const parts = [`Trained ${duration(r.trained)}: ${steps(r.steps)} steps, ${r.saves ? manySaves(r.saves).replace(/^(\S+)/, "$1 new") : "no new save"}.`];
  if (r.starts > 1) parts.push(`Started ${r.starts} times.`);
  if (r.problems) parts.push(`${r.problems === 1 ? "Once a problem" : r.problems + " times a problem"} stopped it.`);
  if (r.back) parts.push("You went back to a save.");
  return parts.join(" ");
}
function latelyHTML(r) {
  const spans = r.spans.filter(s => s.enough || s.id === r.span);
  const chips = spans.length > 1 ? `<label class="lt-since"><span class="cap">Compare with</span><select class="field" id="lt-span" aria-label="Compare with">${spans.map(s => `<option value="${s.id}" ${s.id === r.span ? "selected" : ""}>${LATELY_SPANS[s.id]}</option>`).join("")}</select></label>` : "";
  const checks = r.measured.map(c => `<li class="${c.better ? "good" : c.better === false ? "bad" : ""}">${esc(c.text)}${c.better == null ? ' <span class="muted">(no clear difference)</span>' : ""}.</li>`).join("");
  const all = r.changes.flatMap(c => c.lines), changed = all.slice(0, 3).map(l => esc(l.replaceAll(" -> ", " → "))).join("; ") + (all.length > 3 ? ` and ${all.length - 3} more` : "");
  const pay = r.pay.map(p => `${esc(p.name)} is ${latelyNumber(p.now, "%")} of its reward now, it was ${latelyNumber(p.was, "%")}.`).join(" ");
  const seen = r.seen && r.seen.at ? `You last looked ${ago(r.seen.at)}. ${r.seen.trained >= 60 ? `It trained ${duration(r.seen.trained)} since: too little to tell from there.` : "It has hardly trained since."}` : "";
  const lines = [
    seen,
    latelyFacts(r),
    changed ? `<b>You changed:</b> ${changed}.${r.other_games ? " That changed how its games begin or are played, so some of these numbers move just because of that." : ""}` : "",
    pay,
    r.plays.length ? `<b>Its best plays:</b> ${r.plays.map(p => `<button type="button" class="btn link" data-act="lately-play" data-n="${p.n}">${esc(p.name)}</button>${p.new ? " (a first)" : ""}`).join(" · ")}` : "",
  ].filter(Boolean).map(l => `<p>${l}</p>`).join("");
  const test = r.against != null && !r.measured.length && r.play.length + 1 && r.steps
    ? `<div class="lt-foot"><span class="muted">Counted in games against itself, so more is not always better. A match says whether it is.</span><button type="button" class="btn small" id="lt-test" data-act="lately-test" data-save="${r.against}">Play it against its save from then</button></div>` : "";
  return `<section class="lately ${r.look}" aria-label="What changed lately" data-span="${r.span}">
    <div class="lt-head"><span class="cap">${esc(latelySince(r))}</span>${chips}</div>
    <h2>${esc(r.headline)}</h2>
    <div class="lt-body"><div class="lt-words">
    ${checks ? `<ul class="lt-checks">${checks}</ul>` : ""}
    ${r.play.length ? `<div class="lt-cells">${r.play.map(latelyCell).join("")}</div>${r.more ? `<p class="muted">And ${r.more} more: see the charts below.</p>` : ""}` : ""}
    <div class="lt-lines">${lines}</div></div>${bigHTML(r)}</div>${test}
  </section>`;
}
// Its goals (or what changed most) over all of its training, a line where the report begins.
function bigHTML(r) {
  if (!r.chart || r.chart.points.length < 2) return "";
  return `<button type="button" class="lt-big" data-ltchart="${esc(r.chart.id)}" title="Open it large"><span class="cap">${esc(r.chart.id === "fired_goal" ? "Goals a minute" : r.chart.title)}</span><canvas data-ltbig data-key="${r.to}/${r.from}" role="img" aria-label="${esc(r.chart.title)} over its training"></canvas><span class="axis"><span>${steps(r.chart.points[0][0])}</span><span>agent steps</span><span>${steps(r.to)}</span></span></button>`;
}
function drawLately() {
  const cv = $("[data-ltbig]"), r = S.lately && S.lately.data;
  if (!cv || !r || !r.chart) return;
  const points = r.chart.points, mark = r.from > points[0][0] ? points.findIndex(p => p[0] >= r.from) : null;
  drawChart(cv, { points, minSpan: 0 }, 3, mark);
}
window.addEventListener("resize", () => requestAnimationFrame(drawLately));
// The report with the "next" board beside it; "" while there is none to show (the four steps are shown then).
function latelyRow(b) {
  const held = S.lately;
  if (!b.saves) return "";
  if (!held || held.bot !== b.name || !held.data) return `<div class="lt-row"><section class="lately" aria-busy="true"><span class="cap">What changed lately</span><p class="muted">Reading its numbers…</p></section>${boardHTML(b, S.tools)}</div>`;
  // In a new bot's first hour the card below says what it does by now (first_steps): one voice, not two.
  if (held.data.none || (b.first_steps && held.data.span === "start" && !held.asked)) return "";
  if (held.data.error) return `<div class="lt-row"><section class="lately">${troubleHTML(held.data, { bot: b.name, key: "lately" })}</section>${boardHTML(b, S.tools)}</div>`;
  return `<div class="lt-row">${latelyHTML(held.data)}${boardHTML(b, S.tools)}</div>`;
}
on("change", el => el.id === "lt-span" ? loadLately(el.value) : SKIP);
on("click", t => t.dataset.ltchart ? openLargeChart(t.dataset.ltchart) : SKIP);
// The match against the save it had then, set up: one press more plays it.
ACTIONS["lately-play"] = el => watchShow(S.bot, { id: "plays", play: Number(el.dataset.n) });
ACTIONS["lately-test"] = el => testAgainst(Number(el.dataset.save));
function testAgainst(save) {
  return withTools(() => {
    openTool("eval");
    if (!S.tool || S.tool.id !== "eval") return;
    const saves = savesOf(S.bot);
    S.tool.options.save = saves[saves.length - 1] === save ? 0 : save;  // 0 is how the form names its oldest one
    S.tool.fresh = true;  // the form, also where an earlier test's result waits
    drawTool(); askCommand();
  });
}
