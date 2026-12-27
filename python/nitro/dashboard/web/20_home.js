// The Bots page: the bot that is training on top, the getting-set-up checklist, and every other bot as one row
// (a bay) with its emblem, its state, its newest figures and the one action that fits.
// Before the first bot it is the welcome instead (21_first.js).

// ---------- drawings ----------
// A bot's reward so far as one small line, its newest value marked.
function sparkSVG(points) {
  if (!points || points.length < 2) return "";
  const w = 132, h = 30, low = Math.min(...points), span = (Math.max(...points) - low) || 1;
  const x = i => 2 + i / (points.length - 1) * (w - 9), y = v => h - 5 - (v - low) / span * (h - 10);
  const line = points.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const last = points.length - 1;
  return `<svg class="g-spark" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="Reward so far"><line x1="0" x2="${w}" y1="${h - 1}" y2="${h - 1}" stroke="var(--rule)" stroke-width="1"/><polyline points="${line}" fill="none" stroke="var(--dim)" stroke-width="2" stroke-linejoin="miter"/><rect x="${(x(last) - 3).toFixed(1)}" y="${(y(points[last]) - 3).toFixed(1)}" width="6" height="6" fill="var(--text)"/></svg>`;
}

// A few emblems, where there is no bot yet to show one.
const FEW_EMBLEMS = [["crown", "#FFD21F"], ["wolf", "#22D3C5"], ["dragon", "#A98BFF"], ["skull", "#FF5FA8"], ["claw", "#B4E33C"], ["rocket", "#7FD0FF"]];
function fewEmblems() {
  return `<div class="few"><div class="few-grid">${FEW_EMBLEMS.map(([mark, main]) => emblem({ mark, main, contrast: "#FFFFFF" }, 64)).join("")}</div><p>Every bot gets its own emblem.<br>You can change it.</p></div>`;
}

// ---------- words and numbers ----------
function compact(n) {
  n = Number(n || 0);
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + "M";
  if (n >= 1e4) return Math.round(n / 1e3) + "k";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(Math.round(n));
}
const NETWORK_WORDS = { mlp: "Plain network", attention: "Attention network", attention_communication: "Attention network, talking", transformer: "Transformer network" };
// What a bot is, as small capitals: its game size, its network, its parameters once it has a save.
function botLine(b) {
  const size = b.parameters && b.parameters.total ? compact(b.parameters.total) + " parameters" : "";
  return [b.team_size ? `${b.team_size}v${b.team_size}` : "", b.encoder ? networkWord(b) : "", size, b.start && b.start.kind === "from" ? b.start.chip : ""].filter(Boolean).map(esc).join(" · ");
}
function sinceWord(t) {
  if (!t) return "–";
  const s = Math.max(0, Date.now() / 1000 - t);
  if (s < 60) return "under 1 min";
  if (s < 3600) return Math.round(s / 60) + " min";
  if (s < 86400 * 2) return Math.floor(s / 3600) + " h " + Math.round(s % 3600 / 60) + " min";
  return Math.round(s / 86400) + " days";
}
function homeBots() { return (S.home && S.home.bots) || []; }
function homeBot(name) { return homeBots().find(b => b.name === name); }
// What `garage` knows of a bot beside `home`: its newest save's time, its reward so far, its copy's progress.
function garageOf(name) { return ((S.garage && S.garage.bots) || {})[name] || {}; }
function copyShare(b) {
  const c = garageOf(b.name).copy || b.copy_so_far;
  return c && c.limit ? Math.min(1, c.learned / c.limit) : null;
}
function botRuns(b) { return b.status === "training" || b.status === "copying"; }
// What a running bot does, in plain words.
function doingWord(b) {
  if (b.stopping) return "Stopping";
  if (b.status === "copying") { const share = copyShare(b); return "Learning from replays" + (share != null ? " " + pct(share) : ""); }
  if (b.status === "starting") return "Starting";
  return b.checking ? "Trying rewards" : "Training";
}
// The bot on top: the one training (the one that started first, of several), else one learning from replays.
function heroBot(bots) {
  const order = b => [b.status === "training" ? 0 : 1, b.running_since || 0, b.name];
  return bots.filter(botRuns).sort((a, b) => { const x = order(a), y = order(b); return x[0] - y[0] || x[1] - y[1] || (x[2] < y[2] ? -1 : 1); })[0] || null;
}

// ---------- the bot on top ----------
function heroStats(b) {
  const g = garageOf(b.name), fig = (v, k) => `<span class="g-fig"><b class="num">${esc(v)}</b><span class="cap muted">${esc(k)}</span></span>`;
  const copy = b.status === "copying" ? g.copy || b.copy_so_far : null;
  const first = copy ? fig(Number(copy.learned || 0).toLocaleString("en-US"), "replays copied") + fig(pct(copyShare(b)), "of " + Number(copy.limit || 0).toLocaleString("en-US"))
    : fig(b.status === "copying" ? "–" : steps(b.agent_steps), "steps") + fig(b.counted !== false && b.steps_per_second ? compact(b.steps_per_second) : "–", "steps a second");
  return first + fig(b.saves, b.saves === 1 ? "save" : "saves") + fig(b.saves ? sinceWord(g.last_save) : "–", b.saves ? "since the last save" : "no save yet");
}
function heroActions(b) {
  const name = esc(b.name);
  return `<button type="button" class="btn primary" id="gh-stop" data-act="garage-stop" data-name="${name}" ${b.stopping ? 'disabled title="It saves after the step it is on, then stops"' : ""}>${ICON.stop}${b.stopping ? "Stopping…" : "Stop and save"}</button>
    <button type="button" class="btn strong" id="gh-watch" data-act="garage-watch" data-name="${name}" ${b.saves ? "" : `disabled title="${esc(needsSaveWord(b))}"`}>${ICON.eye}Watch it play</button>`;
}
function ladderWord(p) { return p.of ? `Your bots are playing ladder matches: match ${Math.min(Number(p.done || 0) + 1, p.of)} of ${p.of}.` : "Your bots are about to play ladder matches: loading them…"; }
ACTIONS["home-ladder-stop"] = async () => {
  const out = await call("ladder_stop");
  if (out.error) toast(out, true);
  return refreshGarage();
};
// What else runs beside the bot on top, and what waits to.
function alsoHTML(bots, hero) {
  const others = bots.filter(b => b !== hero && (botRuns(b) || b.status === "starting" || b.checking));
  const parts = others.map(b => `<span><button type="button" class="btn link" data-bot="${esc(b.name)}">${esc(b.name)}</button> ${esc(botRuns(b) ? doingWord(b).toLowerCase() : b.status === "starting" ? "waits to start" : "tries rewards")}</span>`);
  if (hero && S.home && S.home.ladder) parts.push(`<span>The ladder plays (<button type="button" class="btn link" data-go="ladder">Ladder</button>)</span>`);
  if (S.garage && S.garage.converting) parts.push(`<span>Replays are being converted (<button type="button" class="btn link" data-go="resources">Resources</button>)</span>`);
  return parts.length ? `<span class="cap muted">${hero ? "Also at work" : "At work"}</span>${parts.join("")}` : "";
}
function waitingTag(b) { return b.pending_count ? `<span class="tag hot">${b.pending_count} waiting for Apply</span>` : ""; }
// Its state tag, in its page's words; the line beside it says while its numbers are still to come.
function heroTag(b) {
  if (b.stopping) return '<span class="tag strong">Stopping</span>';
  if (b.status === "training" && !b.counted) return `<span class="tag strong" title="${esc(firstRoundWord())}">Training</span>`;
  return `<span class="tag good">${esc(doingWord(b))}</span>`;
}
function drawHero(bots, hero) {
  const box = $("#g-hero");
  if (!hero) {
    const also = alsoHTML(bots, null), playing = S.home && S.home.ladder;
    if (playing) return put(box, `<div class="pitlane" data-ladder><span class="tag strong">Ladder</span><span>${ladderWord(playing)} Training waits until they are done.</span><button type="button" class="btn small" data-go="ladder">Open the Ladder</button><button type="button" class="btn small danger" data-act="home-ladder-stop" title="The matches already played are kept">Stop</button>${also ? `<span class="g-also">${also}</span>` : ""}</div>`);
    return put(box, bots.length ? `<div class="pitlane"><span class="tag">Idle</span><span>Nothing is training right now.${also ? "" : " Start a bot from its row below."}</span>${also ? `<span class="g-also">${also}</span>` : ""}</div>` : "");
  }
  // The frame is drawn once a bot; its parts each only when they change, so no click on a button is lost.
  put(box, `<section class="ontrack" data-hero="${esc(hero.name)}" aria-label="The bot that is training">
      <div class="ontrack-main"><div class="ontrack-id" id="gh-id"></div><div class="ontrack-foot"><div class="ontrack-stats" id="gh-stats"></div><div class="ontrack-actions" id="gh-actions"></div></div></div>
      <div class="ontrack-view" id="gh-view"></div>
    </section><div class="g-also" id="gh-also"></div>`);
  put($("#gh-id"), `<div class="ontrack-who">
      <div class="row">${heroTag(hero)}${waitingTag(hero)}<span class="cap muted">${hero.stopping ? esc(STOPPING) : hero.applying ? esc(hero.applying) : hero.status === "training" && !hero.counted ? esc(firstRoundWord()) : botLine(hero)}</span></div>
      <button type="button" class="ontrack-name display" id="gh-name" data-bot="${esc(hero.name)}" title="Open ${esc(hero.name)}">${esc(hero.name)}</button>
    </div>`);
  put($("#gh-stats"), heroStats(hero));
  put($("#gh-actions"), heroActions(hero));
  // Drawn anew only for other colours: 13_arena.js fills it in by itself once its pictures are here.
  const view = $("#gh-view"), look = JSON.stringify(hero.livery);
  if (view.dataset.look !== look) { view.dataset.look = look; view.innerHTML = arenaPicture(hero.livery); }
  put($("#gh-also"), alsoHTML(bots, hero));
}

// ---------- getting set up ----------
// The four things a new user does once: each "done", "todo", "checking" or "problem".
function setupSteps(bots) {
  const d = S.doctor, checks = d && d.checks;
  const arena = checks && checks.find(c => /mesh/i.test(c.name));
  const state = list => !d || d.running ? "checking" : !checks ? "problem" : list.some(c => !c || c.state === "problem") ? "problem" : "done";
  return [
    { key: "pc", state: state(checks ? checks.filter(c => c !== arena) : []), done: "This PC is ready", todo: "This PC is not ready", checking: "Checking this PC…" },
    { key: "arena", state: state([arena]), done: "Arena files found", todo: "Arena files not found", checking: "Looking for the arena files…" },
    { key: "bot", state: ownBots().length ? "done" : "todo", done: "First bot made", todo: "Make your own bot" },
    { key: "rlbot", state: rlbotFound() ? "done" : "todo", done: "RLBot v5 found", todo: "Tell NitroLearn where RLBot is" },
  ];
}
const SETUP_TICK = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.4" stroke-linecap="square" aria-hidden="true"><path d="M5 12l5 5 9-10"/></svg>';
function laneHTML(bots) {
  const prefs = (S.home && S.home.prefs) || {};
  if (prefs.setup_done || !bots.length) return "";  // before the first bot, the welcome has the steps
  const list = setupSteps(bots), done = list.filter(s => s.state === "done").length;
  if (done === list.length) return `<div class="setup" role="status"><span class="cap">All set</span><span class="setup-step done"><span class="setup-tick">${SETUP_TICK}</span>This PC, the arena files, your first bot and RLBot are ready.</span><span class="grow"></span><button type="button" class="btn small ghost" id="setup-dismiss" data-act="setup-dismiss" title="Hides this line for good">Dismiss</button></div>`;
  const later = !ownBots().some(b => b.saves);  // RLBot has nothing to play before a bot's first save
  const item = s => s.state === "done" ? `<span class="setup-step done"><span class="setup-tick">${SETUP_TICK}</span>${esc(s.done)}</span>`
    : s.state === "checking" ? `<span class="setup-step muted"><span class="setup-tick todo"></span>${esc(s.checking)}</span>`
    : s.state === "problem" ? `<span class="setup-step"><span class="setup-tick hazard" aria-hidden="true"></span><button type="button" class="btn link" id="setup-${s.key}" data-go="doctor" title="Check this PC says what is wrong and how to fix it">${esc(s.todo)}</button></span>`
    : `<span class="setup-step"><span class="setup-tick todo"></span><b>${esc(s.todo)}</b>${s.key === "rlbot" && later ? '<span class="tag">Later</span>' : ""}</span>`;
  const next = list.find(s => s.state === "problem") || list.find(s => s.state === "todo");
  const button = !next ? "" : next.state === "problem" ? `<button type="button" class="btn small primary" id="setup-next" data-go="doctor">See how to fix it</button>`
    : next.key === "bot" ? '<button type="button" class="btn small primary" id="setup-next" data-act="newbot">Make your own bot</button>'
    : `<button type="button" class="btn small${later ? "" : " primary"}" id="setup-next" data-act="rlbot-choose">Choose RLBot…</button>`;
  return `<div class="setup" aria-label="Getting set up"><span class="cap">Getting set up · ${done} of ${list.length}</span>${list.map(item).join("")}<span class="grow"></span>${button}</div>`;
}
// The checks of Check this PC, once a session and in the background, while the checklist still shows. They
// start a moment after the Bots page is drawn, and wait for the next visit when it was left meanwhile.
function askSetup() {
  if (S.setupAsked || S.doctor || ((S.home && S.home.prefs) || {}).setup_done) return;
  S.setupAsked = true;
  setTimeout(() => {
    if (S.doctor) return;
    if (S.view !== "home") { S.setupAsked = false; return; }
    Promise.resolve(ACTIONS["doctor-run"]()).then(() => { if (S.view === "home") drawGarage(); });
    drawGarage();
  }, 1200);
}

// ---------- the bays ----------
// The one button of a bot's row: what it says, what it does ("start", "stop", "settings" or "open"), its look,
// its hover text and whether it is off.
function bayAction(b) {
  if (b.status === "problem") return b.damaged ? ["See what is wrong", "open", "strong", "One of its files is missing or cannot be read"] : ["Fix settings", "settings", "strong", "Its settings file has a mistake: its Settings tab says what it is"];
  if (b.stopping) return ["Stopping…", "stop", "", "It saves after the step it is on, then stops", true];
  if ((b.status === "training" || b.status === "copying") && !b.applying) return ["Stop and save", "stop", "", ""];
  if (botRuns(b) || b.status === "starting" || b.checking || b.applying) return ["See progress", "open", "", ""];
  if (b.pending_count) return ["See changes", "open", "", "Changes wait for Apply on its page"];
  const done = b.start && b.start.done;
  const label = done && b.agent_steps ? "Carry on" : !done && b.copy_first ? "Copy replays" : "Start training";
  return [label, "start", b.saves ? "" : "primary", startWord(b)];
}
function bayHTML(b) {
  const g = garageOf(b.name), name = esc(b.name);
  const look = b.status === "training" ? "good" : b.status === "problem" || endedBadly(b) ? "bad" : botRuns(b) || b.status === "starting" || b.checking ? "strong" : "";
  const word = botRuns(b) ? doingWord(b) : statusWord(b);
  const [label, what, kind, title, off] = bayAction(b);
  const spark = sparkSVG(g.reward);
  const speed = b.status === "training" && b.counted !== false && b.steps_per_second ? `<span class="cap muted">${esc(compact(b.steps_per_second))} steps a second</span>` : "";
  return `<button type="button" class="bay" id="bay-${name}" data-bot="${name}" title="Open ${name}">
      ${emblem(b.livery)}
      <span class="who"><span class="name display">${name}</span><span class="cap muted"${b.start && b.start.kind === "from" ? ` title="${esc(b.start.line)}"` : ""}>${botLine(b) || (b.status === "problem" ? (b.damaged ? "One of its files is missing or cannot be read" : "Its settings file has a mistake") : "")}</span></span>
      <span class="state"><span class="tag ${look}">${esc(word)}</span>${speed}${waitingTag(b)}</span>
      <span class="g-fig"><b class="num">${steps(b.agent_steps)}</b><span class="cap muted">steps</span></span>
      <span class="g-fig"><b class="num">${b.saves}</b><span class="cap muted">${b.saves === 1 ? "save" : "saves"}</span></span>
      <span class="trend">${spark ? `<span title="Reward so far">${spark}</span>` : ""}<span class="cap muted">${measureWord(b) || (b.saves ? "Last save " + esc(ago(g.last_save || b.updated)) : "No save yet")}</span></span>
    </button>
    <button type="button" class="btn small ${kind}" id="bay-act-${name}" data-act="bay-go" data-name="${name}" data-do="${what}" ${title ? `title="${esc(title)}"` : ""} ${off ? "disabled" : ""}>${esc(label)}</button>`;
}
// With more bots than this, a line above the list finds and sorts them.
const FIND_FROM = 8;
const GARAGE_SORTS = { changed: "Last changed", name: "Name", steps: "Most steps", room: "Most room on the disk", strength: "Strongest on the Ladder" };
function garageSort() { const s = S.garageSort || ((S.home && S.home.prefs) || {}).garage_sort; return GARAGE_SORTS[s] ? s : "changed"; }
// Whether a bot is one the find box asks for: every word in its name, or its game size.
function fitsFind(b) {
  return (S.garageFind || "").toLowerCase().split(/\s+/).filter(Boolean).every(w => b.name.toLowerCase().includes(w) || `${b.team_size}v${b.team_size}` === w);
}
// The rows as the list shows them: found, then sorted, the bots at work first. `home` gives the last changed first.
function shownRows(rows) {
  const sort = garageSort(), found = rows.filter(fitsFind);
  if (sort === "name") found.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" }));
  if (sort === "steps") found.sort((a, b) => b.agent_steps - a.agent_steps);
  if (sort === "room" || sort === "strength") sortByMeasure(found, sort);
  return found;
}
// What the page says when Python could not read the bots: never the welcome, as if they were gone.
function homeErrorHTML() {
  const p = S.homeTrouble || { error: S.homeError };
  return troubleHTML({ ...p, why: "Your bots are not deleted. If they are on another drive, connect it, then press Try again. " + tidy(p.error) }, { lead: "NitroLearn cannot read your bots folder.", attrs: 'id="g-error"', key: "home", more: '<button type="button" class="btn small" id="g-retry" data-act="garage-retry">Try again</button>' });
}
function drawList(bots, hero) {
  if (S.home && S.home.bots_follow) return put($("#g-list"), '<div class="empty">Loading your bots…</div>');
  const box = $("#g-list"), finds = bots.length > FIND_FROM;
  if (S.homeError && !bots.length) return put(box, homeErrorHTML());
  let rows = bots.filter(b => b !== hero);
  if (finds) rows = shownRows(rows);
  rows = [...rows.filter(botRuns), ...rows.filter(b => !botRuns(b))];
  const tools = `<button type="button" class="btn small" id="g-unpack" data-act="unpack" title="A bot packed on another computer (its Tools tab: Pack into one file), such as a rented cloud machine">Add a packed bot…</button>`;
  if (!bots.length && !((S.home && S.home.prefs) || {}).setup_done) return put(box, welcomeHTML());
  if (!bots.length) {
    return put(box, `<section class="firstrun"><div class="firstrun-words">
        <h1 class="display">No bots yet</h1>
        <p>NitroLearn trains Rocket League bots on this PC: a bot plays thousands of games against itself and gets better at what you reward. When it is good enough, it plays a real match, offline, through RLBot.</p>
        <p class="muted">A first bot takes a minute to make. Almost everything about it can be changed later.</p>
        <div class="row"><button type="button" class="btn primary big" id="g-first" data-act="newbot">Make your first bot</button>${readyButton("small", "Watch a bot play")}${tools}</div>
      </div>${fewEmblems()}</section>`);
  }
  // The frame and its find box stay; the rows hold one box a bot, each drawn anew only when it changed.
  const find = finds ? `<div class="g-find"><label class="search"><span class="sr">Find a bot</span>${ICON.search}<input id="g-find" class="field" type="search" autocomplete="off" spellcheck="false" placeholder="Find a bot: its name, 1v1 or 2v2"></label>
      <label class="g-sort"><span class="cap muted">Sort</span><select id="g-sort" class="field">${Object.entries(GARAGE_SORTS).map(([k, word]) => `<option value="${k}">${word}</option>`).join("")}</select></label></div><div id="g-pickbar"></div>` : "";
  const framed = put(box, `<div class="heading"><h1 class="display">Your bots</h1><div class="row">${readyButton("small", "Watch a trained bot")}${tools}<button type="button" class="btn small${ownBots().length ? " primary" : ""}" id="g-new" data-act="newbot">+ New bot</button></div></div>
    ${find}<div id="g-rows"></div>
    <div id="g-deleted"></div>
    <div class="muted garage-note">Make a bot, train it, change its settings, watch it play and turn it into an RLBot bot, all from here. Changes you make wait until you press Apply.</div>`);
  if (framed && finds) { $("#g-find").value = S.garageFind || ""; $("#g-sort").value = garageSort(); }
  put($("#g-deleted"), deletedLine());
  if (!finds) S.picked = null;
  const parts = finds ? inFolders(rows) : [{ folder: "", rows }];
  const none = bots.length === 1 ? `${hero && hero.name} is your only bot.` : hero && fitsFind(hero) ? `${hero.name} is at the top of this page.` : `No bot matches “${S.garageFind}”.`;
  put($("#g-rows"), rows.length ? `<div class="bays">${bayRows(parts)}</div>` : `<div class="muted" style="padding:14px 4px;">${esc(none)}</div>`);
  const boxes = box.querySelectorAll(".botcard");
  parts.flatMap(p => p.rows).forEach((b, i) => put(boxes[i], pickHTML(b) + bayHTML(b)));
  if (finds) drawPickBar(bots);  // it says how many of the chosen are not among these rows
  const bays = box.querySelector(".bays:not(.all)");
  if (bays) setTimeout(() => requestIdleCallback(() => bays.classList.add("all"), { timeout: 1000 }), 50);
}

// ---------- drawing and refreshing ----------
function drawGarage() {
  if (!$("#g-list")) return;
  keepFocus(() => {
    const bots = homeBots(), hero = heroBot(bots);
    put($("#g-news"), newsHTML(bots));
    drawHero(bots, hero);
    put($("#g-lane"), S.homeError && bots.length ? homeErrorHTML() : cutShortHTML(bots) + laneHTML(bots));
    drawList(bots, hero);
  });
}
async function loadGarage() {
  if (S.garageLoading) return;
  S.garageLoading = true;
  let out;
  try { out = await call("garage"); } finally { S.garageLoading = false; }
  if (!out.error) S.garage = out;
  if (S.view === "home") drawGarage();
}
// `changedOnly` (the 5-second refresh): only what changed is drawn again.
function renderHome(changedOnly) {
  if (!changedOnly || !$("#g-list")) $("#main").innerHTML = '<div id="g-news"></div><div id="g-hero"></div><div id="g-lane"></div><div id="g-list"></div>';
  drawGarage();
  if (!changedOnly && S.homeScroll != null) { window.scrollTo(0, S.homeScroll); S.homeScroll = null; }  // back from a bot
  loadGarage();
  askSetup();
}
VIEWS.home = () => renderHome();

// ---------- actions ----------
// The bot page's own actions (Stop and save, Watch it play, Start), aimed at a bot from the Bots page: they read
// which bot from S.bot and S.data.
function garageAct(act, name) {
  const b = homeBot(name);
  if (!b) return;
  S.bot = name; S.data = b;
  return ACTIONS[act]();
}
async function refreshGarage() { await loadHome(); if (S.view === "home") renderHome(true); }
ACTIONS["garage-stop"] = el => garageAct("stop", el.dataset.name);
ACTIONS["garage-watch"] = el => garageAct("watch", el.dataset.name);
ACTIONS["bay-go"] = el => {
  const name = el.dataset.name, what = el.dataset.do;
  if (what === "stop") return garageAct("stop", name);
  if (what !== "start") return openBot(name, what === "settings" ? "settings" : undefined);
  garageAct("start", name);  // it follows the start by itself; the row shows it meanwhile
  setTimeout(refreshGarage, 700);
};
ACTIONS["garage-retry"] = () => refreshGarage();
on("input", el => { if (el.id === "g-find") { S.garageFind = el.value; drawGarage(); } });
on("change", el => {
  if (el.id !== "g-sort") return SKIP;
  S.garageSort = el.value; drawGarage();
  call("set_pref", "garage_sort", el.value).then(out => { if (out.error) toast(out, true); });
});
ACTIONS["setup-dismiss"] = async () => {
  const out = await call("set_pref", "setup_done", true);
  if (out.error) return toast(out, true);
  if (S.home) S.home.prefs = out.prefs || Object.assign({}, S.home.prefs, { setup_done: true });
  if (S.view === "home") drawGarage();
};
