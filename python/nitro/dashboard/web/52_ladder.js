// The Ladder page: your bots of one game size rated by matches against each other in the simulator, best
// first, as a card made to be screenshotted; the Play everyone button with its progress and Stop; and which
// bots take part. The matches run on the Python side (nitro/dashboard/ladder_page.py).

// S.ld: what ladder_page answered, the game size chosen (0: the one with most bots) and whether older saves show.
const LADDER_SCRIPTS = { chaser: "Scripted chaser", goalie: "Scripted goalie", kickoff: "Scripted kickoff rusher", aerial: "Scripted aerial player", idle: "Stands still" };
const andList = names => names.length < 2 ? names.join("") : names.slice(0, -1).join(", ") + " and " + names[names.length - 1];
async function loadLadder() {
  const ld = S.ld || (S.ld = { size: 0, older: false, data: null, error: "" });
  const asked = ld.asked = (ld.asked || 0) + 1;
  const out = await call("ladder_page", ld.size, ld.older);
  if (S.ld !== ld || ld.asked !== asked) return;
  ld.trouble = out.error ? out : null;
  if (out.error) ld.error = out.error; else { ld.data = out; ld.size = out.size; ld.error = ""; }
  if (S.view === "ladder") drawLadder();
}

// ---------- the card ----------
// A least distance in round points: "at least 480".
function ladderLeast(n) { return "at least " + whole(n >= 10 ? Math.floor(n / 10) * 10 : Math.max(1, Math.floor(n))); }
function ladderWho(r) {
  const bot = r.kind === "save" ? homeBot(r.run) : null, own = r.kind !== "scripted";
  const sub = r.kind === "scripted" ? (r.script === "chaser" ? "the scale's 0" : "")
    : `${steps(r.steps)} steps${r.aside ? " · set aside when it went back" : r.gone ? " · this save is gone" : ""}`;
  const mark = bot ? emblem(bot.livery, 38) : '<span class="ld-script" aria-hidden="true"></span>';
  const name = r.kind === "scripted" ? LADDER_SCRIPTS[r.script] || r.name : r.kind === "save" ? r.run : r.name;
  return `<td class="ld-who"><span class="ld-id">${mark}<span><b class="${own ? "display" : ""}">${esc(name)}</b><span class="muted">${esc(sub)}</span></span></span></td>`;
}
function ladderCardHTML(d, older) {
  const t = d.table, rated = t.rows.filter(r => r.rating != null);
  const ends = rated.flatMap(r => [r.rating, r.low, r.high]).filter(v => v != null);
  const low = Math.min(-100, ...ends), high = Math.max(100, ...ends), at = v => 100 * (v - low) / (high - low);
  const bar = r => {
    const from = r.low == null ? 0 : at(r.low), to = r.high == null ? 100 : at(r.high), open = r.low == null ? " down" : r.high == null ? " up" : "";
    const said = r.margin ? `Between ${Math.round(r.low)} and ${Math.round(r.high)}` : r.low != null ? `${Math.round(r.low)} or more` : r.high != null ? `${Math.round(r.high)} or less` : "The scale's 0";
    const range = r.low == null && r.high == null ? "" : `<span class="range${open}" style="left:${from.toFixed(2)}%;width:${Math.max(0, to - from).toFixed(2)}%"></span>`;
    return `<span class="ld-bar" role="img" aria-label="${said}"><span class="zero" style="left:${at(0).toFixed(2)}%"></span>${range}<span class="at" style="left:${at(r.rating).toFixed(2)}%"></span></span>`;
  };
  const label = n => { const r = t.rows.find(x => x.name === n); return !r ? n : r.kind === "scripted" ? "the " + (LADDER_SCRIPTS[r.script] || r.name).toLowerCase() : r.kind === "save" ? r.run + (older ? ` (${steps(r.steps)})` : "") : r.name; };
  const beside = (r, i) => {
    if (r.margin) return ` <span class="muted">±${Math.round(r.margin)}</span>`;
    if (!r.ahead && !r.behind) return "";
    const next = t.rows[i + (r.ahead ? 1 : -1)], of = next && next.name === r.of ? "" : `<span>${esc(label(r.of))}</span>`;
    return `<span class="muted ld-least">${ladderLeast(r.ahead || r.behind)} ${r.ahead ? "ahead" + (of && " of " + of) : "behind" + (of && " " + of)}</span>`;
  };
  const row = (r, i) => {
    // Two sides of the table with hardly a goal between them: each ± is for its own side. Said by a line, unless
    // one of the two rows says it already. Without a least distance, not even their order is sure.
    const next = t.rows[i + 1], gap = next && t.gaps.find(g => g[0] === r.name && g[1] === next.name);
    const said = gap && (gap[2] ? `${ladderLeast(gap[2]).replace("a", "A")} points between these two: too few goals to say how far apart.` : "Too few goals between these two to say how far apart they are, or which is better.");
    const cut = gap && r.of !== next.name && next.of !== r.name ? `<tr class="ld-gap"><td></td><td colspan="5">${said}</td></tr>` : "";
    const place = r.rank ? `${r.rank[0]}${r.rank[1] ? '<span class="ld-shared" title="Too close to call: they share this place"> =</span>' : ""}` : "";
    return `<tr data-kind="${esc(r.kind)}" data-name="${esc(r.name)}"><td class="ld-rank display">${place}</td>${ladderWho(r)}<td class="num ld-rating">${r.rating == null ? '<span class="muted">not rated yet</span>' : Math.round(r.rating) + beside(r, i)}</td><td class="ld-range">${r.rating == null ? "" : bar(r)}</td><td class="num">${r.matches ? `${whole(r.won)} <span class="muted">of ${whole(r.matches)}</span>` : "–"}</td><td class="num">${r.matches ? `${whole(r.scored)} <span class="muted">– ${whole(r.let_in)}</span>` : "–"}</td></tr>${cut}`;
  };
  const close = t.close.length ? `<p class="ld-close"><b>Too close to call:</b> ${t.close.slice(0, 8).map(c => `${esc(label(c[0]))} and ${esc(label(c[1]))}`).join("; ")}${t.close.length > 8 ? `; and ${t.close.length - 8} more pairs` : ""}. More matches settle it.</p>` : "";
  const day = t.last ? " · " + new Date(t.last.replace(" ", "T")).toLocaleDateString("en-US", { day: "numeric", month: "short", year: "numeric" }) : "";
  return `<section class="ld-card" aria-label="The ladder">
      <div class="ld-top"><h2 class="display">${d.size}v${d.size} ladder</h2><span class="cap">${whole(t.matches)} ${t.matches === 1 ? "match" : "matches"} from kickoff${esc(day)}</span></div>
      <table class="ld-table"><thead><tr><th></th><th>Bot</th><th>Rating</th><th>Likely range (95%)</th><th>Matches won</th><th>Goals</th></tr></thead><tbody>${t.rows.map(row).join("")}</tbody></table>
      ${close}
      <div class="ld-foot"><span>The scripted chaser is 0, and 400 points more = ten times the goals. ± is for comparing your bots with each other, and covers luck only.</span><span class="wordmark"><b>Nitro</b>Learn</span></div>
    </section>`;
}
// What the table leaves out: bots whose save that played is gone, and those that cannot play each other.
function ladderNotesHTML(d) {
  const moved = d.moved_on.length ? `<p>Not in the table until they play again: <b>${esc(andList(d.moved_on))}</b> (the save that played last is no longer there).</p>` : "";
  const apart = d.apart.map(a => `<p><b>${esc(andList(a.who))}</b> cannot play ${esc(andList(a.whom))}: ${esc(a.why)}${/[.]$/.test(a.why) ? "" : "."}</p>`).join("");
  return moved + apart + (apart ? '<p class="muted">Each is still rated through the scripted chaser and the bots it can play, so the distance between them is rougher.</p>' : "");
}

// ---------- playing ----------
function ladderPlayHTML(d) {
  const p = d.playing;
  if (p) {
    const done = Number(p.done || 0), of = Number(p.of || 0), left = done && p.since ? (Date.now() / 1000 - p.since) / done * (of - done) : null;
    const name = n => LADDER_SCRIPTS[n] ? "the " + LADDER_SCRIPTS[n].toLowerCase() : n, elsewhere = p.size && p.size !== d.size ? ` (${p.size}v${p.size})` : "";
    return `<div class="ld-go" role="status"><span class="tag strong">Playing</span><b>${of ? `Match ${Math.min(done + 1, of)} of ${of}${elsewhere}` : "Loading the bots…"}</b>${of ? `<span>${esc(name(p.now[0]))} against ${esc(name(p.now[1]))}</span>` : ""}${left == null ? "" : `<span class="muted">${left < 60 ? "under a minute" : "about " + duration(left)} left</span>`}<span class="grow"></span><button type="button" class="btn danger" data-act="ladder-stop" title="The matches already played are kept">Stop</button>
      <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="${of || 1}" aria-valuenow="${done}"><span style="width:${of ? (100 * done / of).toFixed(1) : 0}%"></span></div></div>`;
  }
  const again = !d.to_play && d.bots.some(b => b.again && !b.out);
  const none = d.bots.some(b => !b.why && b.out) ? "Tick a bot below first." : d.bots.some(b => b.steps) ? "None of your bots can join: the reasons are below." : "It needs a bot with a save: train one first.";
  const able = d.bots.filter(b => !b.out && (!b.why || b.again));
  const alone = able.length === 1 ? `. Only ${able[0].name} can play at this size, so it would meet just the scripted players` : "";
  const cannot = d.to_play || again ? d.blocked && d.blocked + alone : none;  // stopping a bot's training would not help then
  const pauses = !cannot && (d.pauses || []).length;
  return `<div class="ld-go"><button type="button" class="btn primary" data-act="ladder-play" ${cannot || d.problem ? "disabled" : ""}>${ICON.play}${pauses ? "Pause training and play everyone" : "Play everyone"}</button>
      <span class="muted">${pauses ? `${esc(andList(d.pauses))} ${d.pauses.length > 1 ? "are training: they save and stop for the matches, and carry on by themselves" : "is training: it saves and stops for the matches, and carries on by itself"} afterwards. ` : ""}${cannot ? esc(cannot) + (/[.)]$/.test(cannot) ? "" : ".") : again ? "None of your bots could play last time (the reasons are below): this tries them again." : `${whole(d.to_play)}${d.table.matches ? " more" : ""} ${d.to_play === 1 ? "match" : "matches"}. Stop when you like: every match counts.${d.to_play >= 200 ? " This can take many hours." : ""}`}</span></div>`;
}
function ladderLastHTML(d) {
  return d.last && d.last.state === "failed" ? troubleHTML(d.last, { lead: "The matches ended early. Those already played are kept.", key: "ladder" }) : "";
}
function ladderBotsHTML(d) {
  const row = b => `<label class="check${b.why ? " off" : ""}"><input type="checkbox" data-ladder-bot="${esc(b.name)}" ${b.out || b.why && !b.again ? "" : "checked"} ${b.why && !b.again || d.playing ? "disabled" : ""}><span><b>${esc(b.name)}</b> <span class="muted">${b.why ? esc(b.why) : `its newest save, ${steps(b.steps)} steps`}</span></span></label>`;
  const can = d.bots.filter(b => !b.why || b.again), cannot = d.bots.filter(b => b.why && !b.again), off = d.playing ? "disabled" : "";
  const all = can.length > 1 ? `<span class="ld-all"><button type="button" class="btn small" data-act="ladder-tick" data-on="1" ${off}>Tick all</button><button type="button" class="btn small" data-act="ladder-tick" ${off}>Untick all</button></span>` : "";
  const rest = cannot.length && can.length ? `<details class="ld-cannot" data-tech="ladder-cannot" ${DETAILS_OPEN["ladder-cannot"] ? "open" : ""}><summary class="more">${cannot.length} ${cannot.length === 1 ? "bot" : "bots"} cannot play yet</summary><div class="ld-list">${cannot.map(row).join("")}</div></details>` : cannot.length ? `<div class="ld-list">${cannot.map(row).join("")}</div>` : "";
  return `<section class="ld-bots" aria-label="Who plays"><div class="heading"><h3>Who plays</h3>${all}<label class="check"><input type="checkbox" id="ld-older" ${S.ld.older ? "checked" : ""}><span>Show older saves in the table</span></label></div>${can.length ? `<div class="ld-list">${can.map(row).join("")}</div>` : ""}${rest}</section>`;
}

// ---------- the page ----------
function drawLadder() {
  const ld = S.ld, d = ld && ld.data;
  if (!$("#ld-page")) $("#main").innerHTML = '<div id="ld-page"><div class="heading"><h1 class="display">Ladder</h1><span id="ld-sizes"></span></div><p class="muted ld-about">Who is your best bot? Play everyone puts the newest save of each bot in short matches against all the others, in the simulator on this PC, and rates them on one scale. For your own reading: it does not prove that one setting is better than another.</p><div id="ld-last"></div><div id="ld-go"></div><div id="ld-table"></div><div id="ld-notes"></div><div id="ld-bots"></div></div>';
  if (!d) return put($("#ld-go"), ld && ld.error ? troubleHTML(ld.trouble || ld.error) : '<div class="muted">Loading…</div>');
  put($("#ld-sizes"), d.sizes.length > 1 ? `<span class="seg" data-seg="ladder-size">${d.sizes.map(([s, n]) => `<button type="button" data-v="${s}" aria-pressed="${s === d.size}" title="${n} ${n === 1 ? "bot" : "bots"}">${s}v${s}</button>`).join("")}</span>` : "");
  put($("#ld-last"), (d.problem || ld.error ? troubleHTML(d.problem ? { why: d.problem, details: d.problem_details, actions: d.problem_actions } : ld.trouble || ld.error) : "") + ladderLastHTML(d));
  put($("#ld-go"), ladderPlayHTML(d));
  put($("#ld-table"), d.table.matches && d.table.rows.length ? ladderCardHTML(d, ld.older) : d.problem ? "" : `<div class="empty">${d.bots.length ? "Nobody has played yet." : "Make and train a bot first: it can join the ladder with its first save."}</div>`);
  put($("#ld-notes"), ladderNotesHTML(d));
  keepFocus(() => put($("#ld-bots"), d.bots.length ? ladderBotsHTML(d) : ""));
}
VIEWS.ladder = () => { drawLadder(); loadLadder(); };
ENTER.ladder = () => { if (S.ld) S.ld.data = null; };
SEGS["ladder-size"] = v => { S.ld.size = Number(v); loadLadder(); };
on("change", el => {
  if (el.id === "ld-older") { S.ld.older = el.checked; loadLadder(); return; }
  if (!el.dataset.ladderBot) return SKIP;
  const prefs = (S.home && S.home.prefs) || {}, out = new Set(prefs.ladder_without || []);
  if (el.checked) out.delete(el.dataset.ladderBot); else out.add(el.dataset.ladderBot);
  prefs.ladder_without = [...out];
  call("set_pref", "ladder_without", prefs.ladder_without).then(loadLadder);
});
// Every bot of this size in or out at once; those of other sizes stay as they are.
ACTIONS["ladder-tick"] = async el => {
  const prefs = (S.home && S.home.prefs) || {}, out = new Set(prefs.ladder_without || []);
  for (const b of S.ld.data.bots) if (!b.why || b.again) { if (el.dataset.on) out.delete(b.name); else out.add(b.name); }
  prefs.ladder_without = [...out];
  const said = await call("set_pref", "ladder_without", prefs.ladder_without);
  if (said.error) toast(said, true);
  return loadLadder();
};
ACTIONS["ladder-play"] = async () => {
  const out = await call("ladder_start", S.ld.size, ((S.ld.data || {}).pauses || []).length > 0);
  if (out.error) toast(out, true);
  await loadLadder();
};
ACTIONS["ladder-stop"] = async () => {
  const out = await call("ladder_stop");
  if (out.error) toast(out, true);
  await loadLadder();
};
function pollLadder() { if (S.view === "ladder" && $("#modal").hidden) return loadLadder(); }
