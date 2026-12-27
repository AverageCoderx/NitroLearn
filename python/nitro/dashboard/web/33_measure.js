// "Is it getting better?": the bot's measuring (nitro measure) on its Overview: the answer in a sentence, its
// strength over its saves with how sure each point is, the drills beside the check before, and the scripted players.

S.measured = null;  // { bot, key, data }
async function loadMeasured() {
  const d = S.data;
  if (!d || S.view !== "bot" || S.tab !== "overview" || !d.saves) return;
  const key = JSON.stringify([d.name, d.newest_save, coachCheck(), ((S.toolStates[toolKey(d.name, "measure")] || {}).state) || ""]);
  if (S.measured && S.measured.key === key) return drawMeasured();
  const mine = S.measured = { bot: d.name, key, data: S.measured && S.measured.bot === d.name ? S.measured.data : null };
  drawMeasured();
  const out = await call("measured", d.name);
  if (S.measured !== mine) return;
  mine.data = out.error ? null : out;
  drawMeasured();
  updateHead();  // what comes next goes by it
}
function drawMeasured() {
  const box = $("#ov-measure"), held = S.measured;
  if (!box || !S.data) return;
  const own = held && held.bot === S.data.name ? held.data : null;
  // Until its results are read the card stands there at the height it has for a bot not measured yet, so that
  // nothing under it moves away from the mouse.
  put(box, own ? measuredHTML(own, S.data) : S.data.saves ? `<section class="card pad" aria-label="Is it getting better?"><div class="heading"><h3>Is it getting better?</h3><button type="button" class="btn strong" data-tool="measure">Measure it</button></div><p class="muted ms-note">Reading its results…</p></section>` : "");
  const cv = $("#ms-chart");
  if (cv && own && own.points) requestAnimationFrame(() => drawStrength(cv, own.points));
}
function measuredHTML(m, d) {
  const running = (S.toolStates[toolKey(d.name, "measure")] || {}).state === "running";
  const go = `<button type="button" class="btn ${m.measured && !m.behind ? "" : "strong"}" data-tool="measure">${running ? "Measuring now…" : m.measured ? "Measure it again" : "Measure it"}</button>`;
  if (!m.measured) {
    return `<section class="card pad" aria-label="Is it getting better?"><div class="heading"><h3>Is it getting better?</h3>${go}</div>
      <p class="muted ms-note">Rewards and charts cannot tell. Measuring plays it against its earlier saves, four scripted players and nine drills, and says yes, no or too close.</p>${matchesPlayedHTML(m.matches || [])}</section>`;
  }
  const v = m.verdict, mark = v.better === true ? "good" : v.better === false ? "bad" : "";
  const behind = m.behind ? ` It has trained ${steps(m.behind)} steps since.` : "";
  return `<section class="card pad" aria-label="Is it getting better?"><div class="heading"><h3>Is it getting better?</h3>${go}</div>
    <div class="ms-answer ${mark}"><b>${esc(v.headline)}</b><p>${esc(v.text)}</p></div>
    <p class="muted ms-note">Measured ${ago(m.at)} at ${steps(m.steps)} steps.${behind}</p>
    ${m.points.length > 1 ? `<figure class="ms-fig"><canvas id="ms-chart" role="img" aria-label="${esc(strengthWords(m.points))}"></canvas>
      <figcaption class="muted">Strength over its saves. The bars show how far luck could move each point. 0 is the scripted chaser; 400 more means ten goals for every one. The Ladder goes by other matches, so its number can differ.</figcaption></figure>` : ""}
    ${drillsFolded(m.drills)}
    ${m.scripted.length ? `<details class="ms-more"><summary>Against the scripted players</summary><ul>${m.scripted.map(x => `<li><b>${esc(x.script)}</b>: ${x.share == null ? "nobody scored" : `${Math.round(100 * x.share)}% of the goals <span class="muted">(${Math.round(100 * x.low)} to ${Math.round(100 * x.high)}% allowing for luck)</span>`}</li>`).join("")}</ul>
      <p class="muted">They never change, so they show how far it has come: the chaser drives at the ball, the goalie stays in its goal, the kickoff rushes every kick-off, the aerial jumps at high balls.</p></details>` : ""}
    ${matchesPlayedHTML(m.matches || []).replace(" open>", ">")}
  </section>`;
}
// Matches played one at a time (Test it against another), so that an answer is still there after its dialog closed.
function matchesPlayedHTML(matches) {
  if (!matches.length) return "";
  const word = x => x.share == null ? "nobody scored" : `took ${Math.round(100 * x.share)}% of the goals, ${x.low > 0.5 ? "clearly better" : x.high < 0.5 ? "clearly worse" : "no clear difference"}`;
  return `<details class="ms-more" open><summary>Matches it played</summary><ul>${matches.map(x => `<li>${ago(x.at)}: at ${steps(x.steps)} steps against ${esc(x.against)}, ${word(x)}</li>`).join("")}</ul></details>`;
}
// How long a match of so many points takes, from the last one that was timed.
function evalTimeWords(b, points) {
  const timed = ((S.tools || {}).played || []).find(x => x.seconds && x.points);
  const long = timed ? `about ${duration(Math.max(60, timed.seconds / timed.points * points))}, going by the last one` : "some minutes";
  return `More points make the answer surer. ${points} take ${long}. The last few take long: a point runs until somebody scores or its time is up.`;
}
function strengthWords(points) {
  return "Strength by save: " + points.map(p => `${steps(p.steps)} steps ${p.rating}`).join(", ");
}
// On the Overview, beside the Skills plan: one line, with the table under it.
function drillsFolded(drills) {
  if (!drills.length) return "";
  const names = way => drills.filter(x => x.better === way).map(x => x.name.toLowerCase()).join(", ");
  const up = names(true), down = names(false), has = drills.filter(x => x.has).length;
  return `<details class="ms-more"><summary>Drills: ${has} of ${drills.length} over the bar${up ? `. Better: ${esc(up)}` : ""}${down ? `. Worse: ${esc(down)}` : ""}</summary>${drillsTable(drills)}</details>`;
}
function drillsTable(drills) {
  if (!drills.length) return "";
  const before = drills.some(x => x.was != null);
  const change = x => x.was == null ? "" : x.better == null ? `<span class="muted">about the same as before (${esc(x.was)})</span>`
    : `<span class="ms-change ${x.better ? "good" : "bad"}">${x.better ? "better" : "worse"}, it was ${esc(x.was)}</span>`;
  return `<table class="skills ms-drills"><thead><tr><th>What it can do</th><th>Now</th><th>Bar</th>${before ? "<th>Since the check before</th>" : ""}</tr></thead><tbody>${drills.map(x =>
    `<tr data-drill="${esc(x.task)}"><td><b>${esc(x.name)}</b><br><span class="muted">${esc(x.what)}</span></td><td class="num">${x.has ? '<span class="ms-has" title="Over the bar">✓</span> ' : ""}${esc(x.now)}</td><td class="num muted">${x.lower ? "under" : "over"} ${esc(x.bar)}</td>${before ? `<td>${change(x)}</td>` : ""}</tr>`).join("")}</tbody></table>
    <p class="muted ms-note">The bar is what a new bot trained on that one drill alone reaches, or what a scripted player does.</p>`;
}
// Points with their bars, by the steps trained; saves that only served as opponents are hollow.
function drawStrength(cv, points) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight, css = getComputedStyle(document.documentElement);
  if (!w) return;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr);
  const colour = name => css.getPropertyValue(name).trim();
  const ends = points.flatMap(p => [p.rating, p.low, p.high].filter(v => v != null)), pad = 26, left = 50;
  let lo = Math.min(...ends), hi = Math.max(...ends);
  const spare = Math.max(40, (hi - lo) * 0.1); lo -= spare; hi += spare;
  const x0 = points[0].steps, x1 = points[points.length - 1].steps;
  const X = s => left + 12 + (w - left - 30) * (x1 === x0 ? 0.5 : (s - x0) / (x1 - x0)), Y = v => 8 + (h - pad - 8) * (hi - v) / (hi - lo);
  g.font = "12px 'JetBrains Mono', monospace"; g.fillStyle = colour("--dim"); g.strokeStyle = colour("--rule"); g.lineWidth = 1;
  const step = [50, 100, 200, 400, 800, 1600].find(s => (hi - lo) / s <= 5) || 3200;
  g.textAlign = "right"; g.textBaseline = "middle";
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    g.beginPath(); g.moveTo(left, Y(v)); g.lineTo(w, Y(v)); g.stroke();
    g.fillText(String(v), left - 8, Y(v));
  }
  g.textBaseline = "alphabetic"; g.textAlign = "left"; g.fillText(steps(x0), left, h - 6);
  g.textAlign = "right"; g.fillText(steps(x1) + " steps", w - 4, h - 6);
  g.strokeStyle = colour("--text"); g.lineWidth = 2; g.beginPath();
  points.forEach((p, i) => g[i ? "lineTo" : "moveTo"](X(p.steps), Y(p.rating))); g.stroke();
  points.forEach(p => {
    const x = X(p.steps), y = Y(p.rating);
    if (p.low != null && p.high != null) { g.lineWidth = 6; g.globalAlpha = 0.28; g.beginPath(); g.moveTo(x, Y(p.low)); g.lineTo(x, Y(p.high)); g.stroke(); g.globalAlpha = 1; }
    g.lineWidth = 2; g.fillStyle = p.at == null ? colour("--panel") || colour("--bg") : colour("--text");
    g.beginPath(); g.arc(x, y, 4.5, 0, 7); g.fill(); g.stroke();
  });
}
addEventListener("resize", () => { if ($("#ms-chart")) drawMeasured(); });
