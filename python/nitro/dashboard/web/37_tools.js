// A bot's tools: the ruled list (its own tab; the most used beside the Overview's charts), and the dialog of each:
// what it does, its options, and once started how it goes and what came of it. The tools run on the Python side (nitro/dashboard/tools.py); their output is in the Console tab.
const TOOL_ICON = (() => {
  const svg = body => `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true">${body}</svg>`;
  return {
    flag: svg('<path d="M5 21V4"/><path d="M5 4h13l-3 4.5 3 4.5H5"/>'),
    bars: svg('<path d="M5 20v-7M12 20V4M19 20v-11"/>'),
    versus: svg('<path d="m8 7-5 5 5 5M16 7l5 5-5 5"/>'),
    grow: svg('<rect x="8" y="8" width="8" height="8"/><path d="M3 9V3h6M21 9V3h-6M3 15v6h6M21 15v6h-6"/>'),
    rocket: svg('<path d="M5 19c0-6 4-13 14-14-1 10-8 14-14 14z"/><path d="M5 19l5-5"/>'),
    check: svg('<path d="M6 3h9l4 4v14H6z"/><path d="m9 14 2.5 2.5L16 12"/>'),
    copy: svg('<rect x="8" y="8" width="12" height="12"/><path d="M16 8V4H4v12h4"/>'),
    box: svg('<path d="M3 8l9-5 9 5v8l-9 5-9-5z"/><path d="M3 8l9 5 9-5M12 13v8"/>'),
    chart: svg('<path d="M4 4v16h16"/><path d="m7 15 4-5 3 3 5-7"/>'),
    link: svg('<path d="M10 14a4 4 0 0 0 6 0l4-4a4 4 0 0 0-6-6l-1 1"/><path d="M14 10a4 4 0 0 0-6 0l-4 4a4 4 0 0 0 6 6l1-1"/>'),
    folder: svg('<path d="M3 6h7l2 3h9v10H3z"/>'),
    play: svg('<path d="M7 4v16l13-8z"/>'),
    back: svg('<path d="M4 9h10a6 6 0 0 1 0 12H8"/><path d="M8 4 3 9l5 5"/>'),
    pen: svg('<path d="M4 20h4L19 9l-4-4L4 16z"/>'),
    bin: svg('<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>'),
    out: '<svg class="chev" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="square" aria-hidden="true"><path d="M8 5h11v11"/><path d="M19 5 6 18"/></svg>',
  };
})();

// Every tool: one with `form` opens its dialog (TOOL_FORMS); the others `run` at once, in a dialog of their own
// (`dialog`) or outside the window. `group`: the heading it stands under (TOOL_GROUPS); `listed: false`: a part of another
// tool, found by the search and by hints; `needsSave`: it can only
// say why not until the bot's first save.
const TOOL_GROUPS = [["good", "How good is it?"], ["rlbot", "Play it in RLBot"], ["new", "Make a new bot from it"], ["files", "Settings and files"], ["bot", "This bot"]];
const TOOLS = [
  { id: "measure", group: "good", needsSave: true, icon: "bars", name: "Is it getting better?", line: "Matches against its earlier saves and scripted players, and nine drills: yes, no or too close.", form: true, hint: "a few minutes", keywords: ["measure", "better", "worse", "progress", "strength", "rating", "skill", "report card"] },
  { id: "eval", group: "good", needsSave: true, icon: "flag", name: "Test it against another", line: "Its newest save against any older save or another of your bots, and who took more goals.", form: true, hint: "minutes on a graphics card", keywords: ["eval", "match", "versus", "older", "save", "better", "play against"] },
  { id: "skills", group: "good", needsSave: true, listed: false, icon: "bars", name: "Skill check", line: "Nine short drills: touch, landing, boost, shot, save, aerial, kickoff, 50/50, wall read.", form: true, hint: "nine short drills, scored", keywords: ["skills", "drills", "score", "practice", "kickoff", "50/50", "wall"] },
  { id: "gauntlet", group: "good", needsSave: true, listed: false, icon: "flag", name: "Report card", line: "Its share of the goals against four scripted players that never change.", form: true, hint: "minutes on a graphics card", keywords: ["gauntlet", "report card", "scripted", "chaser", "goalie", "score"] },
  { id: "ladder", group: "good", icon: "bars", name: "Ladder", line: "Plays your bots against each other and rates them all on one scale.", run: () => goTo("ladder"), hint: "Ladder page", keywords: ["ladder", "rating", "rank", "elo", "table", "league", "versus"] },
  { id: "ab", group: "files", icon: "versus", name: "Compare two settings", line: "Trains fresh bots with each and says if one is clearly better.", form: true, hint: "takes hours", keywords: ["ab", "compare", "settings", "a/b", "speed", "experiment"] },
  { id: "surgery", group: "new", needsSave: true, icon: "grow", name: "Change the network's size", line: "A wider copy of the bot that plays the same and can learn more.", form: true, hint: "makes a wider copy", keywords: ["surgery", "widen", "network", "size", "bigger", "parameters"] },
  { id: "match", group: "rlbot", needsSave: true, icon: "play", name: "Play against it", line: "In Rocket League, with one press: you against it, or it against another bot.", form: true, hint: "opens Rocket League", keywords: ["play", "match", "rocket league", "rlbot", "against", "versus", "real game", "1v1", "psyonix", "all-star"] },
  { id: "export", group: "rlbot", needsSave: true, icon: "rocket", name: "Make RLBot bot", line: "Its folder for RLBot, to play it from RLBot's own window or to give it to a friend.", form: true, hint: "takes a few seconds", keywords: ["export", "rlbot", "match", "bot folder"] },
  { id: "settings", group: "files", icon: "check", name: "Check a settings file", line: "Finds mistakes in a settings file and says how big its networks are.", form: true, hint: "takes a few seconds", keywords: ["check", "check-settings", "settings", "mistakes", "validate", "toml"] },
  { id: "multimodel", group: "new", icon: "folder", name: "Multi-model bot", line: "Make one bot of several of your bots: a selector picks which drives, moment by moment.", run: () => openMultiModel(), hint: "New bot", keywords: ["multi", "model", "selector", "combine", "switch"] },
  { id: "copy", group: "new", icon: "copy", name: "New bot from this one", line: "The same settings, from scratch or from what this one learned.", dialog: true, run: () => copyModal(), hint: "New bot", keywords: ["copy", "clone", "new bot", "transfer"] },
  { id: "pack", group: "files", icon: "box", name: "Pack into one file", line: "For your other PC or a friend: the bot trains on there.", form: true, hint: "one file to take along", keywords: ["pack", "move", "cloud", "another computer", "zip"] },
  { id: "report", group: "good", icon: "chart", name: "Progress report", line: "A page with every chart of its training, in your browser.", run: () => ACTIONS.report(), hint: "Opens in the browser", keywords: ["report", "charts", "progress"] },
  { id: "wandb", group: "good", icon: "link", name: "W&B charts", line: "Its page on Weights & Biases, in your browser.", show: b => !!b.wandb, run: () => ACTIONS.wandb(), hint: "Opens in the browser", keywords: ["wandb", "weights", "biases"] },
  { id: "saves", group: "bot", icon: "back", name: "Go back to an earlier save", line: "Undo training that made it worse. What comes after the save is set aside, never deleted.", dialog: true, show: b => b.saves > 0, run: () => openSaves(), hint: "The Saves list on its Overview", keywords: ["go back", "back", "undo", "rollback", "revert", "restore", "earlier", "older", "save", "saves", "put back", "set aside"] },
  { id: "folder", group: "files", icon: "folder", name: "Open its folder", line: "Its saves, settings and logs on this PC.", run: () => ACTIONS.folder(), hint: "Opens the folder", keywords: ["folder", "files", "saves", "logs"] },
  { id: "rlbot", group: "rlbot", icon: "play", name: "Open RLBot", line: "Starts RLBot, to play the bot in a real match.", run: () => openRLBot(), hint: "Starts RLBot", keywords: ["rlbot", "match", "play"] },
  { id: "rename", group: "bot", icon: "pen", name: "Rename this bot", line: "Gives the bot another name; everything it learned stays.", dialog: true, run: () => renameModal(), hint: "Rename", keywords: ["rename", "name", "call"] },
  { id: "delete", group: "bot", icon: "bin", name: "Delete this bot", line: "Moves the bot with all its saves to Deleted bots, from where it can be put back.", dialog: true, run: () => deleteModal(), hint: "Delete", keywords: ["delete", "remove", "trash", "bin"] },
];
function toolKey(bot, id) { return bot + "/" + id; }
// By bot and tool: how its newest run goes (tool_state), whether its end was looked at, and whether it is
// being followed.
S.toolStates = {}; S.toolSeen = {}; S.toolFollowed = {};

// ---------- the list ----------
// `few`: beside the Overview's charts, only the most used ones and those that run or have a result to look at.
const TOOLS_FEW = ["match", "measure", "eval", "copy", "pack"];
function toolsHTML(few = false) {
  const b = S.data, jobs = (S.tools && S.tools.jobs) || {};
  const row = x => {
    const job = jobs[x.id], seen = S.toolSeen[toolKey(b.name, x.id)];
    const tag = !job ? "" : job.state === "running" ? '<span class="tag strong">Running</span>' : seen ? "" : job.state === "done" ? '<span class="tag hot">Result</span>' : job.state === "failed" ? '<span class="tag bad">Did not work</span>' : "";
    const later = !tag && x.needsSave && b.saves === 0;
    return `<button type="button" class="tool${later ? " later" : ""}" data-tool="${x.id}">${TOOL_ICON[x.icon]}<span class="grow"><b>${esc(x.name)}</b><small>${esc(x.line)}</small></span>${later ? '<span class="tag">After its first save</span>' : tag}${x.form || x.dialog ? ICON.chev : TOOL_ICON.out}</button>`;
  };
  const heavy = S.tools && S.tools.heavy;
  const waits = heavy && heavy.bot !== b.name ? `<div class="banner" data-heavy>${esc(heavy.bot)} is busy with ${esc(heavy.what)}. The tools that need the graphics card wait until it is done.</div>` : "";
  const shown = TOOLS.filter(x => x.listed !== false && (!x.show || x.show(b)));
  if (few) {
    const busy = x => jobs[x.id] && (jobs[x.id].state === "running" || (!S.toolSeen[toolKey(b.name, x.id)] && jobs[x.id].state !== "stopped"));
    return `<div class="heading"><h2 class="display">Tools</h2><button type="button" class="btn small ghost" id="ov-all-tools" data-tab="tools">All ${shown.length} tools</button></div>${waits}<div class="tools">${shown.filter(x => TOOLS_FEW.includes(x.id) || busy(x)).map(row).join("")}</div>`;
  }
  const groups = TOOL_GROUPS.map(([g, title]) => `<h3 class="cap tools-group">${title}</h3><div class="tools">${shown.filter(x => x.group === g).map(row).join("")}</div>`).join("");
  return `<div class="heading"><h2 class="display">Tools</h2></div>${waits}${groups}`;
}
TAB_VIEWS.tools = box => { box.innerHTML = `<div class="tools-page" id="tools-page">${toolsHTML()}</div>`; };
TAB_REFRESH.tools = () => { put($("#tools-page"), toolsHTML()); };
function redrawTools() {
  if (S.view !== "bot" || !S.data) return;
  if ($("#ov-tools")) put($("#ov-tools"), toolsHTML(true));
  if ($("#tools-page")) put($("#tools-page"), toolsHTML());
}
function openTool(id) {
  const tool = TOOLS.find(x => x.id === id);
  if (!tool || S.view !== "bot" || !S.data) return;
  if (!S.tools) return withTools(() => openTool(id));
  return tool.form ? toolModal(id) : tool.run();
}
on("click", t => {
  if (!t.dataset.tool) return SKIP;
  openTool(t.dataset.tool);
});
// The search box's commands (another part's COMMANDS list, when the page has one): asked for once the whole
// script has run, wherever that list is declared.
setTimeout(() => {
  let list = null;
  try { list = typeof COMMANDS !== "undefined" && Array.isArray(COMMANDS) ? COMMANDS : null; } catch (err) { list = null; }
  if (!list) return;
  // A tool the search already lists under its own name is not listed twice.
  TOOLS.filter(x => !list.some(c => c.id === x.id)).forEach(x => list.push({
    id: "tool-" + x.id, label: x.name, keywords: (x.keywords || []).join(" "), about: x.hint,
    when: () => S.view === "bot" && !!S.data && (!x.show || x.show(S.data)),
    run: () => openTool(x.id),
  }));
}, 0);

// ---------- the pieces of a tool's form ----------
// An option's field: its change sets S.tool.options[key] (setOpt) and asks anew whether it can start.
function optSeg(key, pairs) {
  const now = S.tool.options[key];
  // A pick arrives as text: the option gets the pair's own value, a number where it is one.
  SEGS["opt-" + key] = text => setOpt(key, (pairs.find(([v]) => String(v) === text) || [text])[0]);
  return `<div class="seg" data-seg="opt-${key}">${pairs.map(([v, label]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${String(v) === String(now)}">${esc(label)}</button>`).join("")}</div>`;
}
function optSelect(key, pairs, label) {
  const now = S.tool.options[key];
  const option = ([v, text]) => `<option value="${esc(v)}" ${String(v) === String(now) ? "selected" : ""}>${esc(text)}</option>`;
  const body = pairs.map(p => Array.isArray(p) ? option(p) : `<optgroup label="${esc(p.group)}">${p.options.map(option).join("")}</optgroup>`).join("");
  return `<select class="field" id="opt-${key}" data-opt="${key}" aria-label="${esc(label)}">${body}</select>`;
}
function optCheck(key, text) { return `<label class="check"><input type="checkbox" id="opt-${key}" data-opt="${key}" ${S.tool.options[key] ? "checked" : ""}><span>${text}</span></label>`; }
function optFolder(key, placeholder, label) { return `<div class="row pick">${optText(key, placeholder, label)}<button type="button" class="btn small" id="choose-${key}" data-act="tool-choose" data-key="${key}">Choose…</button></div>`; }
function optText(key, placeholder, label) { return `<input class="field" type="text" autocomplete="off" id="opt-${key}" data-opt="${key}" value="${esc(S.tool.options[key] || "")}" placeholder="${esc(placeholder)}" aria-label="${esc(label)}">`; }
function optRow(label, field, help) { return `<div class="opt"><div class="k">${esc(label)}</div><div class="v">${field}${help ? `<div class="h">${help}</div>` : ""}</div></div>`; }
// The bots a match cannot be played against, with why: five of them by name.
function cannotPlayHTML() {
  const list = (S.toolChoices || {}).cannot || [], more = list.length - 5;
  if (!list.length) return "";
  return `<span data-cannot-play>${list.length} ${list.length === 1 ? "bot" : "bots"} cannot play it: ${list.slice(0, 5).map(c => `${esc(c.name)} (${esc(c.why)})`).join(", ")}${more > 0 ? ` and ${more} more` : ""}.</span>`;
}
function savesOf(bot) {
  if (bot === S.tool.bot) return (S.tools && S.tools.saves) || [];
  const other = ((S.toolChoices || {}).bots || []).find(o => o.value === bot);
  return other ? other.saves : [];
}
// The settings files to choose from, grouped as the Python side names them; those with a mistake only
// `withBroken` (the check takes them, a comparison does not).
function fileGroups(withBroken) {
  const titles = { bot: "Bots", preset: "Presets", "my-settings": "My settings", library: "Library" };
  const files = ((S.toolChoices || {}).files || []).filter(f => withBroken || !f.broken);
  return Object.keys(titles).map(g => ({ group: titles[g], options: files.filter(f => f.group === g).map(f => [f.id, `${f.title} (${f.about})`]) })).filter(g => g.options.length);
}

// Each tool's dialog: its title, the options it starts with, what it does in plain words (`about`), its
// options' fields (`fields`), what its start button says, and how its result reads (`result`).
// A save as people know it: "80.1M steps, 20 min ago".
function saveName(s, bot) {
  const at = (!bot || (S.tool && bot === S.tool.bot)) && ((S.tools || {}).saves_at || {})[s];
  return `${steps(s)} steps${at ? ", " + ago(at) : ""}`;
}
function aboutMore(text) { return `<details class="tool-details"><summary>More</summary>${text}</details>`; }
const SLOW_TOOL = "<p>Minutes on a graphics card, much longer without one. Each drill or match shows here as it ends.</p>";
// A match's answer: who took more of the goals, and how sure that is.
function matchHTML(r) {
  const strip = r.share == null ? "" : `<div class="share-scale" role="img" aria-label="Its share of the goals is ${r.share}%, between ${r.low}% and ${r.high}% allowing for luck"><span class="range" style="left:${r.low}%;width:${Math.max(1, r.high - r.low)}%;"></span><span class="half"></span><span class="at" style="left:${r.share}%;"></span></div><div class="share-ends"><span>0%</span><span>half the goals</span><span>100%</span></div>`;
  const figs = `<div class="figs"><div><dt>Scored</dt><dd>${whole(r.scored)}</dd></div><div><dt>Let in</dt><dd>${whole(r.let_in)}</dd></div><div><dt>No goal</dt><dd>${whole(r.no_goal)}</dd></div>${r.share == null ? "" : `<div><dt>Share of the goals</dt><dd>${r.share}%</dd></div>`}</div>`;
  return `<h3 class="verdict" data-winner="${esc(r.winner)}">${esc(r.headline)}</h3><p class="muted">${esc(r.first[0].toUpperCase() + r.first.slice(1))} against ${esc(r.second)}.</p>${figs}${strip}${r.lines.map(l => `<p>${esc(l)}</p>`).join("")}`;
}
const TOOL_FORMS = {
  measure: {
    title: b => `Is ${b.name} getting better?`,
    go: "Measure it",
    defaults: () => ({}),
    about: b => `<p><b>${esc(b.name)}</b>'s newest save plays against its own earlier saves and four scripted players, then does nine short drills. The answer is yes, no, or too close to tell, and stays on its Overview.</p>
      <p class="muted">${(S.tools || {}).measure_took ? `It took ${duration(S.tools.measure_took) === "0 min" ? "under a minute" : duration(S.tools.measure_took)} the last time on this PC.` : "The first time shows how long it takes on this PC: one to a few minutes for most bots."}</p>
      ${aboutMore("<p>The matches start from kick-offs. The scripted players never change, so they show how far it has come. The drills: touch, landing, boost, shot, save, aerial, kick-off, 50/50, wall.</p><p>A small copy of each measured save is kept, so next week's bot can still play today's. Measuring twice without training plays other games, which makes the answer surer.</p>")}`,
    fields: () => "",
    result: r => !r ? noResultHTML() : r.measured ? `<h3 class="verdict">${esc(r.verdict.headline)}</h3><p>${esc(r.verdict.text)}</p>${drillsTable(r.drills)}<p class="muted">The chart is on its Overview.</p>` : `<h3 class="verdict">${esc(r.headline)}</h3><p>It trains alone on the field, so it plays no matches.</p>${drillsTable(r.drills)}`,
  },
  eval: {
    title: b => `Test ${b.name} against another`,
    go: "Play the match",
    needs: "choices",
    defaults: () => ({ opponent: "", save: 0, points: 512, as_bot: false }),
    about: b => `<p><b>${esc(b.name)}</b>'s newest save plays many short games against the one you pick, and you see who took more of the goals and whether that could be luck.</p>${matchesPlayedHTML((S.tools || {}).played || [])}
      ${aboutMore("<p>Each side plays both colours from the same starts, so a lucky kickoff side cannot decide it. A point with no goal ends by itself. Nothing is changed in any bot.</p>")}`,
    fields: b => {
      const o = S.tool.options, other = o.opponent && o.opponent !== b.name ? o.opponent : "";
      const all = savesOf(other || b.name), saves = other ? all : all.slice(1);
      const first = other ? [0, `Its newest save (${saveName(all[0], other || b.name)})`] : [0, saves.length ? `Its oldest save (${saveName(saves[saves.length - 1], b.name)})` : "It has no earlier save yet"];
      const rest = (other ? all.slice(1) : saves.slice(0, -1)).map(s => [s, `Save at ${saveName(s, other || b.name)}`]);
      return optRow("Against", optSelect("opponent", [["", `An earlier save of ${b.name}`], ...(((S.toolChoices || {}).bots || []).map(x => [x.value, `Another bot: ${x.label}`]))], "Against"), cannotPlayHTML())
        + optRow("Which save", optSelect("save", [first, ...rest], "Which save"))
        + optRow("Points", optSeg("points", [[128, "128"], [512, "512"], [2048, "2,048"]]), `Each way round, so ${whole(2 * Number(o.points))} in all. ${evalTimeWords(b, 2 * Number(o.points))}`)
        + optRow("How they play", optCheck("as_bot", "As the RLBot bot does: always the likeliest action, one way round only"), "Left off, both pick as they do in training, with some randomness.");
    },
    result: r => {
      if (!r) return noResultHTML();
      return matchHTML(r) + detailsHTML(r.reading, "eval-reading");
    },
  },
  skills: {
    title: b => `Skill check of ${b.name}`,
    go: "Run the drills",
    defaults: () => ({ save: 0, situations: 512, as_bot: false }),
    about: b => `<p>Puts a save of <b>${esc(b.name)}</b> through nine short drills and sets each score against a bar. It says whether a skill is there, not how good the bot is.</p>${SLOW_TOOL}${aboutMore(`<p>Puts a save of <b>${esc(b.name)}</b> through nine short drills: touch a ball at rest, land on its wheels, collect boost, score in an empty net, save a shot, touch a ball in the air, win a kickoff, win a 50/50, reach a ball off a side wall. In the kickoff and the 50/50 a scripted player goes for the ball too; in the others nobody is in the way. A bot that trained without opponents skips those two.</p><p>Each score is set against a bar. For the first six it is what a fresh bot trained on that drill alone reaches; for the last three it is what a simple scripted player reaches. The scores are also added to <span class="mono">skills.csv</span> in the bot's folder.</p>`)}`,
    fields: b => {
      const saves = savesOf(b.name);
      return optRow("Which save", optSelect("save", [[0, saves.length ? `Its newest save (${saveName(saves[0], b.name)})` : "It has no save yet"], ...saves.slice(1).map(s => [s, `Save at ${saveName(s, b.name)}`])], "Which save"))
        + optRow("Situations", optSeg("situations", [[128, "128"], [512, "512"], [2048, "2,048"]]), "For each drill. More make the scores steadier and take longer.")
        + optRow("How it plays", optCheck("as_bot", "As the RLBot bot does: always its likeliest action"), "Left off, it picks as it does in training, with some randomness.");
    },
    result: r => {
      if (!r) return noResultHTML();
      const rows = r.rows.map(x => `<tr data-skill="${esc(x.task)}"><td><b>${esc(x.skill)}</b><br><span class="muted">${esc(x.measure)}</span></td><td class="num">${esc(x.value)}${esc(x.unit)}</td><td class="num muted">${x.lower_is_better ? "under" : "over"} ${esc(x.bar)}${esc(x.unit)}</td><td>${x.has ? '<span class="tag good">Over the bar</span>' : '<span class="tag">Not yet</span>'}</td></tr>`).join("");
      return `<h3 class="verdict">${esc(r.headline)}</h3>${r.who ? `<p class="muted">${esc(r.who)}${r.situations ? `, ${whole(r.situations)} situations a drill` : ""}.</p>` : ""}
        <table class="skills"><thead><tr><th>Drill</th><th>Score</th><th>Bar</th><th></th></tr></thead><tbody>${rows}</tbody></table>${r.note ? `<p class="muted">${esc(r.note)}</p>` : ""}`;
    },
  },
  gauntlet: {
    title: b => `Report card of ${b.name}`,
    go: "Play the matches",
    defaults: () => ({}),
    about: b => `<p>Plays <b>${esc(b.name)}</b>'s newest save from kickoffs against four scripted players: one that chases the ball, one that guards its goal, one that rushes the kickoff and one that goes for balls in the air. They never learn, so the same share of the goals means the same at every save.</p><p>The result shows here and on the bot's Overview. For your own reading: it does not prove that one setting is better than another. Nothing of the bot changes.</p>${SLOW_TOOL}`,
    fields: () => "",
    result: r => {
      const card = (r && r.card) || S.data.gauntlet || {}, lines = (card.lines || []).map(x => typeof x === "string" ? x : x.text);
      if (!r && !lines.length) return noResultHTML();
      return `<h3 class="verdict">${esc((r && r.headline) || "The report card is ready.")}</h3>${lines.length ? `<ul class="plain">${lines.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}<p class="muted">Its share of the goals, with the range it is in allowing for luck. It is on the Overview too.</p>`;
    },
  },
  ab: {
    title: () => "Compare two settings",
    go: "Start the comparison",
    needs: "choices",
    defaults: b => ({ a: "bot:" + b.name, b: "", on: "ball_touch", seeds: 10, repeats: 6, with_rewards: false, name: "" }),
    about: b => {
      const o = S.tool.options, speed = o.on === "speed";
      const long = speed
        ? `<b>How long:</b> ${2 * Number(o.repeats)} short runs, ${whole(o.repeats)} for each file. Minutes on a graphics card. Close other programs first and train nothing meanwhile: anything else running changes the speed.`
        : `<b>How long:</b> ${2 * Number(o.seeds)} trainings of a fresh bot, ${whole(o.seeds)} for each file, each of 10 to 20 million steps with a test before and after. Expect hours on a graphics card and far longer without one. After the first training the Console tab says how many minutes are left.`;
      return `<p>Trains fresh bots with each of two settings files, from the same seeds, and says whether one is clearly better or whether the difference is within the luck between runs. ${speed ? "Here it measures how fast each trains." : "Each bot learns one small practice task and is scored on that task, never by its reward. Only how a bot learns is compared (its networks, learning settings and observation); the files' rewards count only with the box ticked."} No bot of yours is changed.</p>
        <p>${long}</p>
        <p>While it runs ${esc(b.name)} cannot train. Stopping it is safe: start it again under the same name and it carries on where it was.</p>`;
    },
    fields: () => {
      const o = S.tool.options, c = S.toolChoices;
      if (!c) return '<div class="muted">Loading the settings files…</div>';
      const speed = o.on === "speed";
      const tasks = [{ group: "A practice task", options: c.tasks.map(t => [t.name, t.about]) }, { group: "Or", options: [["speed", "Training speed"]] }];
      const done = (c.comparisons || []).slice(0, 5).map(x => `<li><span class="mono">${esc(x.name)}</span> · ${esc(x.headline)} <span class="muted">${ago(x.at)}</span></li>`).join("");
      return optRow("Settings A", optSelect("a", fileGroups(), "Settings A"))
        + optRow("Settings B", optSelect("b", [["", "Choose a file…"], ...fileGroups()], "Settings B"))
        + optRow("Compare on", optSelect("on", tasks, "Compare on"))
        + (speed ? optRow("Runs", optSeg("repeats", [[4, "4"], [6, "6"], [10, "10"]]), "For each file.")
                 : optRow("Seeds", optSeg("seeds", [[6, "6"], [10, "10"], [20, "20"]]), "Bots trained for each file. 10 is the number to decide by; fewer is quicker and less sure.")
                   + optRow("Rewards", optCheck("with_rewards", "Use each file's own rewards instead of the task's, to compare two reward designs")))
        + optRow("Name", optText("name", "A-vs-B-task, made from the two files", "Name of the comparison"), "Its results are kept in the <span class=\"mono\">ab</span> folder under this name.")
        + (done ? `<div class="opt"><div class="k">Finished before</div><div class="v"><ul class="plain">${done}</ul></div></div>` : "");
    },
    result: (r, st) => {
      if (!r) return noResultHTML();
      return `<h3 class="verdict" data-better="${esc(r.better)}">${esc(r.headline)}</h3>${r.meaning ? `<p>${esc(r.verdict)}: ${esc(r.meaning)}</p>` : ""}<p class="muted">A is ${esc(st.a)}, B is ${esc(st.b)}. Every run and the full result are kept in <span class="mono">${esc(st.folder)}</span>.</p><pre class="mono toolout tall">${esc(r.text)}</pre>`;
    },
  },
  surgery: {
    title: b => `Change the size of ${b.name}'s networks`,
    go: "Make the wider bot",
    defaults: b => ({ widen: 2, new_name: "" }),
    about: b => {
      const net = (S.tools && S.tools.network) || {}, k = Number(S.tool.options.widen) || 2;
      const made = (S.tool.options.new_name || "").trim() || `${b.name}-x${k}`;
      const part = (label, sizes) => sizes && sizes.length ? `<div><dt>${label}</dt><dd><span class="mono">${sizes.join(", ")}</span> <span class="muted">becomes</span> <span class="mono">${sizes.map(n => n * k).join(", ")}</span></dd></div>` : "";
      return `<p>Makes a new bot, <b>${esc(made)}</b>, from <b>${esc(b.name)}</b>'s newest save, with every hidden layer ${k} times as wide. The new bot plays exactly as ${esc(b.name)} does now (checked before anything is written) and has more room to learn.</p>
        <div class="figs sizes">${part("Shared layers", net.shared)}${part("Policy layers", net.policy)}${part("Value layers", net.value)}</div>
        <p><b>${esc(b.name)} itself is not changed:</b> it keeps its settings and every save, and you can carry on with either bot. The new bot has about ${k * k} times the weights in its hidden layers, so each step of training takes longer. Its learning's running averages start afresh; everything else it learned carries over.</p>
        <p class="muted">Only widening is offered, and only for plain networks: deeper networks or other inputs cannot be made to play the same.</p>`;
    },
    fields: b => optRow("How much wider", optSeg("widen", [[2, "2 times"], [3, "3 times"], [4, "4 times"]]))
      + optRow("Name of the new bot", optText("new_name", `${b.name}-x${Number(S.tool.options.widen) || 2}`, "Name of the new bot")),
    result: r => {
      if (!r) return noResultHTML();
      return `<h3 class="verdict">${esc(r.made)} is made.</h3><p>It holds everything ${esc(S.tool.bot)} had learned and plays the same; ${esc(S.tool.bot)} is as it was. Open ${esc(r.made)} and carry on training there.</p><div class="row"><button type="button" class="btn small strong" data-act="tool-made" data-made="${esc(r.made)}">Open ${esc(r.made)}</button></div>${detailsHTML(r.lines.join("\n"), "surgery-lines")}`;
    },
  },
  settings: {
    title: () => "Check a settings file",
    go: "Check it",
    needs: "choices",
    defaults: b => ({ file: "bot:" + b.name }),
    about: b => `<p>Reads a settings file the way training would and lists every mistake with its line, the size its networks would have, and notes on settings worth a second look. Nothing is changed.</p><p class="muted">${esc(b.name)}'s own settings are checked all the time: a mistake in them shows at the top of this page. This also checks any other file, before a bot is made from it or a comparison run with it.</p>`,
    fields: () => S.toolChoices ? optRow("Settings file", optSelect("file", fileGroups(true), "Settings file")) : '<div class="muted">Loading the settings files…</div>',
    result: r => {
      if (!r) return noResultHTML();
      return `<h3 class="verdict" data-fine="${r.fine}">${esc(r.headline)}</h3>${r.problems.length ? `<ul class="plain">${r.problems.map(x => `<li>${esc(tidy(x))}</li>`).join("")}</ul>${detailsHTML(r.details, "check-settings")}` : ""}${r.networks ? `<p>${esc(r.networks)}</p>` : ""}${r.notes.length ? `<ul class="plain">${r.notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}`;
    },
  },
  export: {
    title: b => `Make ${b.name}'s RLBot bot`,
    go: "Make it",
    defaults: b => ({ bot_name: (S.tools && S.tools.rlbot && S.tools.rlbot.name) || b.name }),
    about: b => {
      const made = S.tools && S.tools.rlbot;
      return `<p>Turns <b>${esc(b.name)}</b>'s newest save${b.newest_save != null ? ` (${whole(b.newest_save)} steps)` : ""} into a folder RLBot can play in a real match: the trained policy, the bot program that plays it and a short README. It takes a few seconds.</p>
        ${made && !rlbotMade(S.tools) ? `<div class="banner bad">${esc(made.problem || "Its folder is there, but the bot program is missing, so it cannot play yet.")} Making it again puts that right.</div>` : made ? `<p>Its RLBot bot is already made${made.steps != null ? `, from the save at ${whole(made.steps)} steps` : ""}. Making it again puts the newest save in; its car design is kept.</p><p><b>Play against it</b>, on the bot's page, does all of this by itself. From RLBot's own window:</p>${rlbotStepsHTML(made.name, made.folder)}<div class="row"><button type="button" class="btn small" data-act="tool-folder">Open folder</button></div>` : ""}`;
    },
    load: b => call("loadout_choices", b.name),
    fields: b => optRow("Name RLBot shows", optText("bot_name", b.name, "Name RLBot shows"), "Up to 40 characters. Left as the bot's own name unless you change it.") + carHTML(),
    result: (r, st) => {
      if (!r || !r.written) return noResultHTML();
      return `<h3 class="verdict">${r.program ? "The RLBot bot is ready." : "It cannot play yet."}</h3>
        ${r.program ? rlbotStepsHTML(st.shown, r.folder) : troubleHTML({ why: r.missing, details: r.details, actions: r.actions }, { key: "export" })}
        <div class="row"><button type="button" class="btn small strong" data-act="tool-folder">Open folder</button>${r.program ? '<button type="button" class="btn small" data-act="match">Play against it</button>' : ""}</div>`;
    },
  },
  pack: {
    title: b => `Pack ${b.name} into one file`,
    go: "Pack it",
    anew: true,  // a pack looked at already is not today's bot: opened again, it asks again
    defaults: () => ({ who: "mine", all_saves: false, meshes: false }),
    about: b => `<p>One file with <b>${esc(b.name)}</b>: its settings, its newest save and all it needs to train on, on your other PC or a friend's. There, open NitroLearn and press Add a packed bot on the Bots page. A friend who only wants to play against it, without NitroLearn, needs <button type="button" class="more" data-tool="export">Make RLBot bot</button> instead.</p><p class="muted">The logs of what ran on this PC stay here, and the file names none of your folders.</p>`,
    fields: () => optRow("Who is it for?", optSeg("who", [["mine", "My other PC"], ["others", "Someone else"]]),
      S.tool.options.who === "others" ? "Your notes and the arena files stay here. Its rewards and settings go along." : "Your notes go along too.")
      + optRow("Saves", optCheck("all_saves", "Every save, not only the newest (a bigger file)"))
      + (S.tool.options.who === "others" ? "" : optRow("Arena", optCheck("meshes", "Include the arena files"), "Left out, the other PC gets its own. They are Rocket League's game files: for your own PCs only.")),
    result: r => {
      if (!r) return noResultHTML();
      return `<h3 class="verdict">Packed${r.bytes ? `: ${gigabytes(Math.max(r.bytes, 1e6))}` : ""}.</h3><div class="row"><span class="mono path">${esc(r.file)}</span></div>${(r.notes || []).map(n => `<p class="muted">${esc(n)}</p>`).join("")}<p>Take this file to the other PC, or send it. There, on NitroLearn's Bots page, press <b>Add a packed bot</b> and pick it.</p><div class="row"><button type="button" class="btn small strong" data-act="tool-folder">Open the packs folder</button><button type="button" class="btn small" data-act="tool-copy-path" data-path="${esc(r.file)}">Copy file path</button></div>`;
    },
  },
};
// How to play the bot in RLBot, step by step; `folder` with a button that copies it.
function rlbotStepsHTML(name, folder) {
  return `<ol class="plain"><li>Open RLBot.</li><li>Add this folder as a bot folder. The bot shows as <b>${esc(name)}</b>.<div class="row"><span class="mono path">${esc(folder)}</span><button type="button" class="btn small" data-act="tool-copy-path" data-path="${esc(folder)}">Copy folder path</button></div><span class="muted">RLBot's folder picker may not show hidden folders such as AppData: copy the path and paste it there.</span></li><li>Put it in a match and start. RLBot opens Rocket League itself: close it first if it is open.</li></ol>`;
}
function noResultHTML() { return '<p>It ended without a result this page can read. The Console tab has everything it said.</p>'; }
// Which options change what the form offers (it is drawn anew).
const TOOL_REDRAWS = ["opponent", "on", "widen", "points", "seeds", "repeats", "new_name", "versus", "size", "launcher", "who"];

// ---------- the dialog ----------
// S.tool: the open tool's id, bot, options, and what Python said of them (ready, blocked, error); `view` is
// "form" or "run" (how its newest run goes, or went).
function toolModal(id) {
  const b = S.data, form = TOOL_FORMS[id], key = toolKey(b.name, id);
  S.tool = { id, bot: b.name, options: form.defaults(b), view: "form", ready: false, blocked: "", error: "", seq: 0 };
  S.toolChoices = null;
  S.toolLoaded = null;
  modal(`<h2 class="display">${esc(form.title(b))}</h2><div id="tool-body"></div><div class="foot" id="tool-foot"></div>`);
  $(".modal").classList.add("wide");
  drawTool();
  (async () => {
    const [state, choices, loaded] = await Promise.all([call("tool_state", b.name, id), form.needs ? call("tool_choices", b.name) : null, form.load ? form.load(b) : null]);
    if (!toolOpen(b.name, id)) return;
    if (loaded) S.toolLoaded = loaded;
    if (choices && !choices.error) {
      S.toolChoices = choices;
      if (id === "ab" && !S.tool.options.b) S.tool.options.b = (choices.files.find(f => !f.broken && f.id !== S.tool.options.a) || {}).id || "";
    }
    if (!state.error && state.state !== "none") {
      S.toolStates[key] = state;
      if (state.state === "running" || !(S.tool.fresh || (form.anew && S.toolSeen[key]))) S.tool.view = "run";
      if (state.state === "running") followTool(b.name, id);
    }
    drawTool(); askCommand();
  })();
}
function toolOpen(bot, id) { return !!S.tool && S.tool.bot === bot && S.tool.id === id && !!$("#tool-body"); }
function drawTool() {
  const t = S.tool;
  if (!t || !$("#tool-body") || !S.data) return;
  const b = S.data, form = TOOL_FORMS[t.id], st = S.toolStates[toolKey(t.bot, t.id)];
  let body, foot;
  if (t.view === "run" && st) {
    body = toolRunHTML(form, st);
    const ended = st.state !== "running";
    if (ended && !S.toolSeen[toolKey(t.bot, t.id)]) {  // looked at: its "Result" tag and its note go
      S.toolSeen[toolKey(t.bot, t.id)] = true;
      if (S.toolNote && S.toolNote.bot === t.bot && S.toolNote.kind === t.id) { S.toolNote = null; updateHead(); }
      redrawTools();
    }
    foot = `<button type="button" class="btn" data-close="1">Close</button>${ended ? `<button type="button" class="btn" data-act="tool-again">${st.state === "stopped" && t.id === "ab" ? "Carry it on or change it" : form.again || "Run it again"}</button>` : ["export", "pack", "surgery", "settings"].includes(t.id) ? "" : `<button type="button" class="btn danger" data-act="tool-stop">${esc(form.stopWord || "Stop it")}</button>`}`;
  } else {
    const cannot = t.error || t.blocked;
    body = `<div class="tool-about">${form.about(b)}</div><div class="opts">${form.fields(b)}</div>
      ${t.pauses && !cannot ? `<div class="banner" id="tool-pauses" role="status"><b>${esc(b.name)} is training.</b> It saves and stops for this, and carries on by itself afterwards.</div>` : ""}
      ${cannot ? `<div class="banner ${t.error ? "bad" : "warn"}" id="tool-cannot" role="status">${esc(tidy(cannot))}</div>` : ""}`;
    foot = `<button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" data-act="tool-go" ${cannot || !t.ready ? "disabled" : ""}>${t.pauses && !cannot ? "Pause it and " + esc(form.go.toLowerCase()) : esc(form.go)}</button>`;
  }
  keepFocus(() => put($("#tool-body"), body));
  put($("#tool-foot"), foot);
}
function toolRunHTML(form, st) {
  if (form.run) return form.run(st);  // it shows its own running, stopped and failed
  const took = duration(st.seconds) === "0 min" ? Math.max(1, Math.round(st.seconds)) + " s" : duration(st.seconds);
  if (st.state === "running") {
    const p = st.progress;
    return `<div class="row"><span class="tag strong">Running</span><b>${took}</b>${p ? `<span>${p.done} of ${p.of} runs done, about ${duration(p.minutes_left * 60)} left</span>` : ""}</div>
      ${p ? `<div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="${p.of}" aria-valuenow="${p.done}"><span style="width:${(100 * p.done / Math.max(1, p.of)).toFixed(1)}%"></span></div>` : ""}
      <pre class="mono toolout" id="tool-tail">${esc(st.tail || "Starting…")}</pre>
      <p class="muted">You can close this: it keeps running and the result waits here. The Console tab has everything it says.</p>`;
  }
  if (st.state === "failed" && !(st.result && ((st.result.problems || []).length || st.result.written))) {
    return troubleHTML(st, { lead: "It did not work.", bot: S.tool.bot, key: toolKey(S.tool.bot, S.tool.id) });
  }
  if (st.state === "stopped") {
    return `<div class="row"><span class="tag">Stopped</span><span>after ${took}</span></div><p>${S.tool.id === "ab" ? "Start it again under the same name and it carries on where it was." : "Nothing was changed."}</p>`;
  }
  return `<div class="tool-result" id="tool-result">${form.result(st.result, st)}</div><p class="muted">Took ${took}.</p>`;
}
// Its options as asked for, the name of a bot it makes as a bot's name is written.
function toolOptions(t) { return Object.assign({}, t.options, t.options.new_name && { new_name: unspaced(t.options.new_name) }); }
// Whether the tool can start with the options now, and why not (asked after each change).
async function askCommand() {
  const t = S.tool;
  if (!t || t.view !== "form") return;
  const seq = ++t.seq;
  const out = await call("tool_command", t.bot, t.id, toolOptions(t));
  if (S.tool !== t || t.seq !== seq) return;
  t.error = out.error || ""; t.blocked = out.blocked || ""; t.pauses = !!out.pauses;
  t.ready = !out.error;
  drawTool();
}
function setOpt(key, value) {
  const t = S.tool;
  if (!t) return;
  t.options[key] = value;
  if (key === "opponent") t.options.save = 0;
  if (TOOL_REDRAWS.includes(key)) drawTool();
  askCommand();
}
on("change", el => {
  if (!el.dataset.opt || !S.tool) return SKIP;
  setOpt(el.dataset.opt, el.type === "checkbox" ? el.checked : el.value);
});
on("input", el => {
  if (el.dataset && el.dataset.opt && S.tool && el.type === "text") { S.tool.options[el.dataset.opt] = el.value; if (TOOL_REDRAWS.includes(el.dataset.opt)) drawTool(); askCommand(); }
});

// Follows a tool's run until it ends: the open dialog shows it; with the dialog closed, a note on the bot's
// page and a toast say it is done.
async function followTool(bot, id) {
  const key = toolKey(bot, id);
  if (S.toolFollowed[key]) return;
  S.toolFollowed[key] = true;
  const since = performance.now();
  try {
    for (;;) {
      const asked = performance.now(), st = await call("tool_state", bot, id), took = performance.now() - asked;
      if (st.error || st.state === "none") return;
      S.toolStates[key] = st;
      if (toolOpen(bot, id)) drawTool();
      if (st.state !== "running") return toolEnded(bot, id, st);
      await lookAgain(since, took);
    }
  } finally { delete S.toolFollowed[key]; }
}
// The open bot's tools that run (started before the page was opened, or with their dialog closed) are followed
// too, so their end is told.
function followRunning() {
  const jobs = (S.tools && S.tools.jobs) || {};
  Object.keys(jobs).forEach(id => { if (jobs[id].state === "running" && TOOL_FORMS[id]) followTool(S.bot, id); });
}
async function toolEnded(bot, id, st) {
  const name = TOOLS.find(x => x.id === id).name, bad = st.state === "failed";
  if (!toolOpen(bot, id) && st.state !== "stopped") {
    S.toolSeen[toolKey(bot, id)] = false;
    S.toolNote = { bot, kind: id, bad, text: bad ? `${name} did not work.` : `${name} is done${st.result && st.result.headline ? ": " + st.result.headline : "."}` };
    toast(bad ? `${name} of ${bot} did not work: the reason is on its page.` : `${name} of ${bot} is done.`, bad);
  }
  await loadHome();
  if (S.view !== "bot" || S.bot !== bot) return;
  await refreshBot(); updateHead(); redrawTools();
  if (toolOpen(bot, id)) drawTool();  // its result may show what the page only knows now
  if (S.measured) S.measured.key = "";
  if (S.tab === "overview") { loadMeasured(); loadCoach(); if (S.lately) S.lately.key = ""; loadLately(); }  // what it measured, also under its open dialog
}
ACTIONS["tool-go"] = async () => {
  const t = S.tool, key = toolKey(t.bot, t.id);
  const out = await call("tool_start", t.bot, t.id, Object.assign(toolOptions(t), t.pauses && { pause: true }));
  if (S.tool !== t) return;
  if (out.error) { t.error = out.error; if (out.actions || out.details) toast(out, true); return drawTool(); }
  S.toolSeen[key] = true;
  S.toolStates[key] = { state: "running", seconds: 0, tail: "" };
  t.view = "run";
  drawTool();
  followTool(t.bot, t.id);
  return refreshBot();
};
ACTIONS["tool-again"] = async () => { S.tool.view = "form"; S.tool.error = ""; drawTool(); return askCommand(); };
ACTIONS["tool-stop"] = async () => { const out = await call("tool_stop", S.tool.bot, S.tool.id); if (out.error) toast(out, true); return; };
ACTIONS["tool-choose"] = async el => {
  const t = S.tool, out = await call("choose_replay_folder");
  if (out.error) return toast(out, true);
  if (out.folder && S.tool === t) setOpt(el.dataset.key, out.folder);
};
ACTIONS["tool-more"] = () => { S.tool.more = !S.tool.more; drawTool(); };
ACTIONS["tool-copy-path"] = async el => toast(await copyText(el.dataset.path) ? "Copied: " + el.dataset.path : "Copying is not allowed here: select the path and press Ctrl+C.", false);
ACTIONS["tool-made"] = async el => { closeModal(); await loadHome(); return openBot(el.dataset.made); };
ACTIONS["tool-folder"] = async () => {
  const out = await call("open_folder", S.tool.bot, S.tool.id === "pack" ? "packs" : "export");
  if (out.error) toast(out, true);
};

// ---------- the car design editor (Make RLBot bot) ----------
// S.toolLoaded: what Python offers (`loadout_choices`): each item slot's items as [id, name], the paint colours,
// the colour swatches as RGB, the presets and the bot's design now. A change makes S.tool.options.car, which the
// export then writes; untouched, the bot folder's own loadout.toml is kept.
function carDesign() { return S.tool.options.car || (S.toolLoaded && S.toolLoaded.design); }
function carSlot(key) { return ((S.toolLoaded || {}).slots || []).find(s => s.key === key); }
function carName(slot, id) {
  const hit = slot.items.find(([i]) => i === id);
  return hit ? hit[1] : `item ${id}`;
}
// The decals made for the body (named "Body: Decal") and those for any body (no body in their name).
function carItems(slot, design) {
  if (slot.key !== "decal_id") return slot.items;
  const body = carName(carSlot("car_id"), design.car_id);
  return slot.items.filter(([id, name]) => id === 0 || !name.includes(": ") || name.startsWith(body + ": "));
}
function carRGB(rgb) { return rgb ? `rgb(${rgb.join(",")})` : "transparent"; }
// In the game's own layout: rows of 10 main colours, rows of 15 accent colours.
function carSwatches(key, palette, now) {
  const columns = key === "team_color_id" ? 10 : 15;
  return `<div class="car-swatches" style="grid-template-columns: repeat(${columns}, 22px);" role="group" aria-label="${key === "team_color_id" ? "Main colour" : "Accent colour"}">${palette.map((rgb, i) => `<button type="button" class="car-swatch" data-car-colour="${key}" data-v="${i}" aria-pressed="${i === now}" title="Colour ${i}" aria-label="Colour ${i}" style="background:${carRGB(rgb)};"></button>`).join("")}</div>`;
}
function carHTML() {
  const L = S.toolLoaded;
  if (!L) return optRow("Car design", '<p class="muted">Loading the car items…</p>');
  if (L.error) return optRow("Car design", `<p class="muted">${esc(L.error)}</p>`);
  const t = S.tool, team = t.carTeam || "blue", all = carDesign(), d = all[team];
  const source = t.options.car ? "changed here, not made yet" : { chosen: "the design last picked here", "bot folder": "the design of its RLBot bot", default: "NitroLearn's own look" }[L.source];
  const presets = [["", "Start from a ready-made look…"], ...L.presets.map((p, i) => [String(i), p.name])];
  const seg = `<div class="seg" data-seg="car-team">${[["blue", "Blue car"], ["orange", "Orange car"]].map(([v, n]) => `<button type="button" data-v="${v}" aria-pressed="${v === team}">${n}</button>`).join("")}</div>`;
  let html = optRow("Car design", `<div class="row">${seg}<button type="button" class="btn small" data-act="car-copy">Copy to the ${team === "blue" ? "orange" : "blue"} car</button></div>
    <select class="field" data-car-preset="1" aria-label="Ready-made looks">${presets.map(([v, n]) => `<option value="${esc(v)}">${esc(n)}</option>`).join("")}</select>
    ${t.carError ? `<div class="banner warn" role="status">${esc(t.carError)}</div>` : ""}`,
    `How the car looks in RLBot matches, as blue and as orange. It changes nothing about how the bot plays. Now: ${esc(source)}. Type in a box to search an item by name; leave a box empty for none.`);
  html += optRow("Main colour", carSwatches("team_color_id", L.colours[team], d.team_color_id));
  html += optRow("Accent colour", carSwatches("custom_color_id", L.colours.secondary, d.custom_color_id));
  for (const slot of L.slots) {
    const id = d[slot.key], name = id ? carName(slot, id) : "";
    const list = carItems(slot, all[team]);
    const paint = slot.paint ? `<select class="field car-paint" data-car-paint="${slot.paint}" aria-label="${esc(slot.label)} paint">${L.paints.map(([i, n]) => `<option value="${i}" ${i === d.paint[slot.paint] ? "selected" : ""}>${esc(n)}</option>`).join("")}</select>` : "";
    html += optRow(slot.label, `<div class="car-pick"><input class="field" type="text" autocomplete="off" list="car-dl-${slot.key}" data-car-item="${slot.key}" value="${esc(name)}" placeholder="None" aria-label="${esc(slot.label)}">${paint}</div>
      <datalist id="car-dl-${slot.key}">${list.filter(([i]) => i).map(([, n]) => `<option value="${esc(n)}"></option>`).join("")}</datalist>`);
  }
  return html;
}
function setCar(change) {
  const car = JSON.parse(JSON.stringify(carDesign()));
  change(car);
  S.tool.options.car = car;
  S.tool.carError = "";
  drawTool();
  askCommand();
}
SEGS["car-team"] = value => { S.tool.carTeam = value; drawTool(); };
ACTIONS["car-copy"] = async () => {
  const from = S.tool.carTeam || "blue", to = from === "blue" ? "orange" : "blue";
  // Everything but the main colour, which comes from each team's own swatches.
  setCar(car => { car[to] = { ...JSON.parse(JSON.stringify(car[from])), team_color_id: car[to].team_color_id }; });
};
on("click", t => {
  if (!t.dataset.carColour || !S.tool) return SKIP;
  const team = S.tool.carTeam || "blue";
  setCar(car => { car[team][t.dataset.carColour] = Number(t.dataset.v); });
});
on("change", el => {
  if (!S.tool || !(el.dataset.carItem || el.dataset.carPaint || el.dataset.carPreset)) return SKIP;
  const team = S.tool.carTeam || "blue";
  if (el.dataset.carPreset) {
    const preset = S.toolLoaded.presets[Number(el.value)];
    if (preset) setCar(car => { Object.assign(car, JSON.parse(JSON.stringify(preset.loadout))); });
    return;
  }
  if (el.dataset.carPaint) return setCar(car => { car[team].paint[el.dataset.carPaint] = Number(el.value); });
  const slot = carSlot(el.dataset.carItem), name = el.value.trim();
  const hit = name ? carItems(slot, carDesign()[team]).find(([i, n]) => i && n.toLowerCase() === name.toLowerCase()) : [0];
  if (!hit) {
    S.tool.carError = `There is no ${slot.label.toLowerCase()} called "${name}"${slot.key === "decal_id" ? " for this car body" : ""}: pick one from the list as you type.`;
    return drawTool();
  }
  setCar(car => {
    car[team][slot.key] = hit[0];
    // A decal made for another body would not show: a new body drops it.
    if (slot.key === "car_id" && car[team].decal_id && !carItems(carSlot("decal_id"), car[team]).some(([i]) => i === car[team].decal_id)) car[team].decal_id = 0;
  });
});
