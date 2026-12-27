// A bot's page: its header (emblem, name, state, the three main actions), its figures and its four steps with
// the "next" board (on the Overview; the other tabs have the header as one row), the tabs' frame, opening and
// refreshing a bot, and following a command started for it.
function runningSeconds(b) { return b.running_since ? Math.max(0, Date.now() / 1000 - b.running_since) : 0; }
// When a bot without a save gets its first one. The trainer's clock starts once it is loaded, hence "about". ""
// where that is not known: a bot that copies replays first, or a settings file with a mistake.
function firstSaveWord(b) {
  if (b.copy_first || b.status === "copying" || !b.checkpoint_minutes) return "";
  if (b.checkpoint_steps) return `First save after ${shortCount(b.checkpoint_steps)} steps`;
  const minutes = Math.round(b.checkpoint_minutes - runningSeconds(b) / 60), about = `about ${minutes} ${minutes === 1 ? "minute" : "minutes"}`;
  return minutes < 1 ? "First save any minute now" : b.running_since ? "First save in " + about : `First save ${about} into training`;
}
// Why a button that needs a save is off, and when it comes on.
function needsSaveWord(b) {
  const first = firstSaveWord(b);
  return "It needs a save first." + (first ? ` ${first}.` : "") + (b.status === "training" && b.counted && !b.stopping ? " Stop and save makes one now." : "");
}
// What to expect of a bot that learns from nothing (first_steps.py: measured); the GCO bot starts slower.
function atFirstWord(b) {
  if (!b.start || b.start.kind !== "scratch") return "";
  if (b.first_steps) return b.first_steps.now;
  if (b.touches >= 1) return `It touches the ball about ${num(b.touches, b.touches < 10 ? 1 : 0)} times a minute already.`;
  return "It drives at random at first" + (b.gco ? "." : "; within minutes of training it usually finds the ball.");
}
function shortCount(x) { return x >= 1e6 ? (x / 1e6).toFixed(x >= 1e7 ? 0 : 1) + "M" : x >= 1e3 ? Math.round(x / 1e3) + "k" : String(x); }
function networkWord(b) { return b.encoder === "mlp" && b.gco ? "GCO network" : b.encoder === "attention_communication" ? "Attention, talking" : NETWORK_WORDS[b.encoder] || b.encoder; }
function whole(x) { return Number(x || 0).toLocaleString("en-US"); }
function waitingChanges(b) { return Object.keys(b.pending || {}).length + (b.reward_changes || []).length + (b.start_changes || []).length + (b.lesson_changes || []).length; }

// The one plain fact beside the state tag.
function headFact(b) {
  if (b.stopping) return "Saving after this step, then it stops";
  if (b.applying) return b.applying;
  if (b.going_back) return "Its saves are being moved: a moment";
  if (b.status === "training") return b.counted && b.steps_per_second ? num(b.steps_per_second) + " steps a second" : firstRoundWord();
  if (b.status === "copying" && b.copy && b.copy.building) return "Building the replay converter, once on this PC";
  if (b.status === "copying") return b.copy && b.copy.limit ? `${whole(b.copy.learned)} of ${whole(b.copy.limit)} replays learned` : "Getting the replays ready";
  if (b.status === "starting") return "Starting: its numbers come after its first round of training";
  if (b.status === "problem") return b.damaged ? "It cannot start: one of its files is missing or cannot be read" : "It cannot start until its settings are fixed";
  if (b.checking) return "The Rewards tab shows the result";
  return b.newest_save != null ? `Newest save at ${steps(b.newest_save)} steps` : "No save yet";
}
// The facts of a bot as small labelled figures: one row where they fit, else rows of equal length (the class
// n<cells> says how many cells they take, the Start fact two).
const OBSERVATION_WORDS = { nitro_v2: "Detailed", native: "Basic", gigalearn_advanced: "GigaLearn AdvancedObs", gigalearn_default: "GigaLearn DefaultObs", gigalearn_padder: "AdvancedObsPadderGGL" };
function figuresHTML(b) {
  const running = b.status === "training" || b.status === "copying";
  const p = b.parameters;
  const parts = p && p.total ? [p.shared ? "shared " + shortCount(p.shared) : "", "policy " + shortCount(p.policy), "value " + shortCount(p.value)].filter(Boolean).join(", ") : "";
  const fig = (label, value, title) => value === "" || value == null ? "" : `<div${title ? ` title="${esc(title)}"` : ""}><dt>${label}</dt><dd>${value}</dd></div>`;
  const seesAhead = b.ball_prediction && b.ball_prediction.length;
  const brain = [
    p && p.total ? `Its size: ${shortCount(p.total)} network weights (${parts})` : "",
    b.encoder ? `Kind: ${networkWord(b).replace(" network", "")}` : "",
    b.observation ? `What it sees: ${OBSERVATION_WORDS[b.observation] || b.observation}${seesAhead ? ", and where the ball will be" : ""}` : "",
    b.tick_skip ? `It decides ${num(120 / b.tick_skip, 1).replace(/\.0$/, "")} times a second` : "",
  ].filter(Boolean).join(". ");
  const cells = [
    fig("Game size", b.team_size ? `${b.team_size}v${b.team_size}` : "", "Cars on each side"),
    fig("Brain", p && p.total ? brainName(b) + shortCount(p.total) : b.encoder ? esc(networkWord(b).replace(" network", "")) : "", brain),
    b.start ? `<div class="wide" title="${esc(b.start.line)}"><dt>Start</dt><dd data-start-chip>${esc(b.start.chip)}</dd></div>` : "",
    fig("Agent steps", steps(b.agent_steps), "How much it has trained: one decision of one car is one step"),
    fig("Speed", running && b.counted !== false && b.steps_per_second ? num(b.steps_per_second) + "/s" : "–"),
    running ? fig("This session", duration(runningSeconds(b))) : "",
    fig("Saves", b.saves, "Copies of what it has learned. It carries on, plays and makes its RLBot bot from them."),
  ].filter(Boolean);
  const n = cells.length + (b.start ? 1 : 0);
  return `<div class="figures-row"><dl class="figures n${n}" style="--half:${Math.ceil(n / 2)};--third:${Math.max(3, Math.ceil(n / 3))};" aria-label="Facts">${cells.join("")}</dl><button type="button" class="btn small ghost figures-help" data-act="guide-open" data-page="glossary.md" title="What these words mean" aria-label="What these words mean">?</button></div>`;
}

// The four steps of a bot's way into a real match, each with its state worked out from what is on disk: "done", "now",
// "stopped" (trained some, not training now), "todo", or "wait" until it is known. `t` is the bot's tools data
// (bot_tools), null until it is in.
function botSteps(b, t) {
  const size = b.team_size ? `${b.team_size}v${b.team_size}` : "";
  const net = b.parameters && b.parameters.total ? shortCount(b.parameters.total) + " parameters" : b.encoder ? networkWord(b).toLowerCase() : "";
  const going = b.status === "training" || b.status === "copying" || b.status === "starting";
  const trained = going || b.agent_steps > 0 || b.saves > 0;
  const wait = !t;
  t = t || {};
  const matches = (t.match && t.match.played) || [];
  return [
    { state: b.status === "problem" ? "todo" : "done", name: "Set up", sub: [size, net].filter(Boolean).join(" · ") || "made", tab: "settings" },
    { state: going ? "now" : trained ? "stopped" : "todo", name: "Training", sub: trained ? `${steps(b.agent_steps)} steps · ${b.saves} ${b.saves === 1 ? "save" : "saves"}` : "not started yet", tab: "overview" },
    { state: wait ? "wait" : t.watched ? "done" : "todo", name: "Watch it play", sub: t.watched ? "last watched " + ago(t.watched.at) : "see what it learned", act: b.saves ? "watch" : "" },
    { state: wait ? "wait" : matches.length ? "done" : "todo", name: "Play against it", sub: matches.length ? `${matches.length === 8 ? "8 or more" : matches.length} ${matches.length === 1 ? "match" : "matches"}, last ${ago(matches[0].at)}` : "in Rocket League", act: b.saves ? "match" : "" },
  ];
}
// Whether its RLBot bot can play: the folder is there, whole, with its bot program in it.
function rlbotMade(t) { return !!t.rlbot && t.rlbot.program !== false && !t.rlbot.problem; }
// The tool the bot's training pauses for now (nitro.paused), if any.
function pausedFor(t) {
  const jobs = (t && t.jobs) || {}, id = Object.keys(jobs).find(k => jobs[k].paused && jobs[k].state === "running");
  return id ? TOOLS.find(x => x.id === id) : null;
}
// Its brain's size as the new-bot page names it ("Small, "), "" for one of another size.
function brainName(b) {
  const like = WIZ_BRAINS.find(x => String(x.layers) === String(b.brain));
  return like ? like.title + ", " : "";
}
// The most useful next thing for a bot, in one sentence, with the button that does it (none when nothing
// needs the user). `hazard` marks what stops the bot until the user acts.
function nextStep(b, t) {
  const waiting = waitingChanges(b), training = b.status === "training";
  if (b.status === "problem" && b.damaged) return { text: "One of its files is missing or cannot be read, so it cannot start.", label: "Open its folder", act: "folder", todo: (b.problem_actions || [])[0], hazard: true };
  if (b.status === "problem") return { text: "Its settings file has a mistake, so it cannot start.", label: "See what is wrong", tab: "settings", todo: (b.problem_actions || [])[0], hazard: true };
  if (b.stopping && b.status === "copying") return { text: "It stops when the replays it is on are done, usually within half a minute. The converted ones and every finished round are kept." };
  if (b.stopping) return { text: "It saves when the step it is on ends, then it stops. That can take a minute or two; nothing it learned is lost." };
  if (b.applying) return { text: b.applying + "." };
  const paused = pausedFor(t);
  if (paused) return { text: `Its training is paused for: ${paused.name}. It carries on by itself afterwards.`, label: "See how it goes", tool: paused.id };
  if (waiting) return { text: `${waiting} ${waiting === 1 ? "change waits" : "changes wait"} until you apply ${waiting === 1 ? "it" : "them"}.`, label: `Apply your ${waiting} ${waiting === 1 ? "change" : "changes"}`, act: "apply" };
  if (b.checking) return { text: "Rewards are being tried on it. The Rewards tab shows what each would pay.", label: "See the Rewards tab", tab: "rewards" };
  if (b.status === "starting") return { text: "Starting. Its first numbers show here after its first round of training" + (noCard() ? ", on the processor up to a minute, longer with a big brain." : ".") };
  if (b.status === "copying") return { text: b.copy && b.copy.limit ? `Learning from your replays: ${whole(b.copy.learned)} of ${whole(b.copy.limit)} so far.` : "Learning from your replays." };
  if (!training && b.start && !b.start.done && b.start.problem) return { text: b.start.problem + ".", label: "Pick another bot", tab: "settings", todo: (b.start.problem_actions || [])[0], hazard: true };
  if (!training && (b.copy_first || b.copy_so_far)) return { text: b.copy_so_far ? "The copy of your replays is saved part-way. Carry it on." : "It learns from your replays first. Copy them into it.", label: startWord(b), act: "start" };
  const aside = endedBadly(b) && (b.ended.actions || []).find(a => a.do === "set_aside_saves");
  if (aside) return { text: "Its saves are damaged, so it cannot carry on from them. Set them aside, then start it again.", label: aside.label, act: "start", todo: aside, hazard: true };
  const cure = endedBadly(b) && (b.ended.actions || []).find(a => !["report", "help_report"].includes(a.do));
  if (cure) return { text: "A problem stopped its training: what happened is just below. This puts it right.", label: cure.label, act: "start", todo: cure, hazard: true };
  if (endedBadly(b)) return { text: "A problem stopped its training: what it said is just below. Once that is fixed, carry on.", label: startWord(b), act: "start", hazard: true };
  if (!training && b.saves && b.ended && b.ended.how === "cut_off") return { text: `Its training was cut short ${ago(b.ended.at)}. It carries on from its save at ${steps(b.newest_save)} steps.`, label: startWord(b), act: "start" };
  if (!training && b.saves && b.went_back) return { text: `It is back at its save at ${steps(b.newest_save)} steps. Carry on from there, or change something first.`, label: startWord(b), act: "start" };
  if (!training && b.saves && b.ended && b.ended.how === "cut_off") return { text: `Its training was cut short ${ago(b.ended.at)}. It carries on from its save at ${steps(b.newest_save)} steps.`, label: startWord(b), act: "start" };
  if (!training && b.saves && b.went_back) return { text: `It is back at its save at ${steps(b.newest_save)} steps. Carry on from there, or change something first.`, label: startWord(b), act: "start" };
  const worse = worseSince(b);
  if (worse) return { text: `Measured, it got worse than at ${steps(worse)} steps. Go back to that save, or let it train on and measure it again.`, label: "Go back to that save", act: "worse-back" };
  const atFirst = atFirstWord(b), first = firstSaveWord(b);
  if (!training && !b.saves && b.agent_steps) return { text: `It stopped at ${steps(b.agent_steps)} steps, before its first save, so it starts again from the beginning.`, label: startWord(b), act: "start" };
  if (!training && !b.saves) return { text: atFirst ? "Start training. " + atFirst : "It has not trained yet. Start training to see it learn.", label: startWord(b), act: "start" };
  if (!training && !b.agent_steps && !b.copied_replays && !(b.start && b.start.kind === "imported")) return { text: "It was stopped before its first round of training ended. Start it whenever you like.", label: startWord(b), act: "start" };
  if (!b.saves && !b.counted) return { text: `Playing its first games, ${duration(runningSeconds(b))} so far. This is normal${noCard() ? ": on the processor the first round takes up to a minute, longer with a big brain" : ""}.` };
  if (!b.saves) return { text: `${first ? first + ", then you can watch it play" : "You can watch it play after its first save"}. ${atFirst}`.trim() };
  if (!t) return { text: training ? `Training: ${steps(b.agent_steps)} steps so far.` : `It is stopped at ${steps(b.agent_steps)} steps.` };
  if (readyTrainedOn(b)) return { text: "Trained further, this bot plays worse and worse for now. The save it came with is kept: one press brings it back.", label: "Go back to how it came", act: "ready-back" };
  // Under 1 touch a minute is how an untrained bot plays (0.3 to 0.7 measured with the 1v1 starter).
  if (!t.watched && training && b.touches != null && b.touches < 1 && b.agent_steps < 1e9 && b.start && b.start.kind === "scratch")
    return { text: "It has barely started, so it still drives at random. Watch it now, then again later to see the difference.", label: "Watch it play", act: "watch" };
  if (!t.watched && b.agent_steps < 1e9) return { text: "Watch a match to see what it has learned.", label: "Watch it play", act: "watch" };
  // A new bot is watched again before it is worth a match, and the ready-trained one leads to a bot of one's own.
  if (readyBot() && b.name === readyBot().bot && !ownBots().length) return { text: "That is what training does. Now make a bot of your own.", label: "Make your own bot", act: "newbot" };
  if (!training && ((b.first_steps && !b.first_steps.finds) || (b.touches != null && b.touches < 2))) return { text: `${b.first_steps ? b.first_steps.now : "It hardly touches the ball yet."} More training comes next.`, label: startWord(b), act: "start" };
  if (training && b.first_steps && !b.first_steps.finds) return { text: `${b.first_steps.now} Let it train and watch it again ${b.first_steps.minutes ? `in ${Math.max(5, b.first_steps.minutes[1])} minutes` : "later"}.`, label: "Watch it play", act: "watch" };
  if (!training && t.match && !t.match.tried && !t.match.refused) return { text: "Play against it in Rocket League: one press, offline, on this PC.", label: "Play against it", act: "match" };
  if (!training) return { text: `It is stopped at ${steps(b.agent_steps)} steps. Carry on whenever you like.`, label: startWord(b), act: "start" };
  const trend = t.trend;
  if (trend && trend.now != null && trend.before != null) {
    const now = fmt(trend.now), before = fmt(trend.before);
    const moved = trend.now > trend.before * 1.05 ? `up from ${before}` : trend.now < trend.before * 0.95 ? `down from ${before}` : "about the same as";
    return { text: `It touches the ball ${now} times a minute now, ${moved} an hour of training ago.` };
  }
  return { text: `Training: ${steps(b.agent_steps)} steps so far. Nothing needs you right now.` };
}
// The newest save the measuring found clearly better than the bot is now, when it is still there; else 0.
function worseSince(b) {
  const m = S.measured && S.measured.bot === b.name && S.measured.data;
  if (!m || !m.verdict || m.verdict.better !== false || m.behind) return 0;
  const better = (m.points || []).filter(p => p.passed != null && p.passed <= 0.05).map(p => p.steps), here = (S.tools && S.tools.saves) || [];
  return better.reverse().find(at => here.includes(at)) || 0;
}
ACTIONS["worse-back"] = () => { const at = worseSince(S.data); return at && ACTIONS["save-back"]({ dataset: { steps: at } }); };
// The button of the next step, on the board and in the short head's line.
function nextButton(next, look) {
  if (next.todo) return actionsHTML([next.todo], S.bot).replaceAll(" strong", look || "");  // what puts it right
  return next.label ? `<button type="button" class="btn small${look || ""}" id="bh-next-${next.tool || next.tab || next.act}" ${next.tool ? `data-tool="${next.tool}"` : next.tab ? `data-tab="${next.tab}"` : `data-act="${next.act}"`}>${esc(next.label)}</button>` : "";
}
const HEAD_ACTS = ["start", "watch", "match"];  // the buttons every head has
// The next step as one line in the short head: only one with something to press that is not the open tab itself.
// Its own button only when the head beside it has none for it.
function nextLineHTML(b, t) {
  const next = nextStep(b, t);
  if (!next.label || next.tab === S.tab) return "";
  return `<div class="nextline"><span title="${esc(next.text)}"><b>Next:</b> ${esc(next.text)}</span>${HEAD_ACTS.includes(next.act) && !next.todo ? "" : nextButton(next, " link")}</div>`;
}
function stepsHTML(b, t) {
  const state = { done: " · done", now: " · now", stopped: " · stopped", todo: " · to do", wait: "" };
  const cells = botSteps(b, t).map((s, i) => {
    const inner = `<span class="cap">${i + 1}${state[s.state]}</span><b>${s.name}</b><small>${esc(s.sub)}</small>`;
    const attrs = `id="bot-step-${i + 1}" class="botstep ${s.state}" data-botstep="${i + 1}" data-state="${s.state}"`;
    return s.tab ? `<button type="button" ${attrs} data-tab="${s.tab}">${inner}</button>` : s.act ? `<button type="button" ${attrs} data-act="${s.act}">${inner}</button>` : `<div ${attrs}>${inner}</div>`;
  }).join("");
  return `<div class="botsteps">${cells}${boardHTML(b, t)}</div>`;
}
function boardHTML(b, t) {
  const next = nextStep(b, t);
  return `<section class="board${next.hazard ? " waits" : ""}" aria-label="Next step"><span class="cap">Next</span><p>${esc(next.text)}</p>${nextButton(next)}</section>`;
}

// Whether a start from here failed without noting why in the bot's folder: b.ended is then an older ending.
function startFailed(b) { const f = S.failed; return !!f && f.bot === b.name && !!f.pressed && !(endedBadly(b) && b.ended.at >= f.pressed); }
// Whether the bot it should start from is gone: every start fails for that, so one banner says it.
function noSource(b) { return !!(b.start && !b.start.done && b.start.problem) && b.status === "stopped"; }
// How its training last ended (bots.ended), for a bot that is not training: a problem as a red banner with
// its message, anything else as one quiet line (a PC switched off at night is nothing wrong).
function endedHTML(b) {
  const e = b.ended;
  if (e && e.how === "problem" && (startFailed(b) || noSource(b))) return "";  // an older problem than the failed start shown below
  if (!e || b.status !== "stopped" || b.checking || b.applying) return "";
  if (pausedFor(S.tools)) return "";
  if (e.how !== "problem" && S.tab !== "overview") return "";
  const from = e.unreadable ? "" : e.save == null ? (b.copy_first && b.copy ? "Copy replays goes on from its last finished round, with the replays converted so far." : "It has no save yet, so it starts again from the beginning.")
    : `It can carry on from its save at ${steps(e.save)} steps, made ${agoAt(e.saved)}.`;
  const lost = e.save != null && !e.unreadable && b.agent_steps > e.save ? ` What it learned after that save (about ${steps(b.agent_steps - e.save)} steps) was not saved.` : "";
  if (e.how === "problem") {
    if (b.kept && b.kept.bad) return "";  // already said by the banner of the restarts it gave up on
    const p = { why: (e.why ? tidy(e.why) + (from ? " " + from : "") : from) + lost, details: e.details, actions: e.actions };
    return troubleHTML(p, { lead: `Its training was stopped by a problem ${agoAt(e.at)}.`, bot: b.name, attrs: 'data-ended="problem"', key: b.name + ":ended", more: '<button type="button" class="btn small" data-tab="console">Open the Console</button>' });
  }
  const what = { stopped: `It was stopped when you asked, ${agoAt(e.at)}.`, applied: `It stopped to start again with your changes, ${agoAt(e.at)}.`,
    finished: `It finished what it was started for, ${agoAt(e.at)}.`, cut_off: `Its last training was cut short when the PC was switched off or the program was closed, ${agoAt(e.at)}.` }[e.how];
  return what ? `<div class="muted" data-ended="${esc(e.how)}" style="font-size:13px;">${esc([what, e.why, from + lost].filter(Boolean).join(" "))}</div>` : "";
}
// Whether the open tab cannot show anything for the bot's problem: it shows the problem then, not the head.
function problemTab(b) { return !!b.problem && (b.damaged ? ["settings", "replays", "rewards", "starts", "lessons"] : ["settings", "replays"]).includes(S.tab); }
// Why the bot cannot start: the mistakes in its settings file, or a file of its that is missing or cannot be read.
function problemHTML(b) {
  const p = { why: b.problem, details: b.problem_details, actions: b.problem_actions }, has = act => (p.actions || []).some(a => a.do === act);
  if (b.damaged) return troubleHTML(p, { bot: b.name, attrs: "data-problem", key: b.name + ":problem", more: has("open_bot_folder") ? "" : '<button type="button" class="btn small" data-act="folder">Open its folder</button>' });
  return troubleHTML(p, { lead: "The settings file has a mistake.", bot: b.name, attrs: "data-problem", key: b.name + ":problem", more: has("open_settings_file") ? "" : `<button type="button" class="btn small" data-act="open-settings" title="${esc(b.settings_file || "")}">Open the settings file</button>` });
}
// What to look at in its play and on this PC (watchouts.view). Closing one hides it until there is a newer reading.
function warningsHTML(b) {
  const closed = ((S.home && S.home.prefs) || {}).warnings_closed || [];
  return (b.warnings || []).filter(w => !closed.includes(b.name + ":" + w.id)).map(w => `<div class="banner warn" data-warning="${esc(w.kind)}" role="status"><div class="grow"><b>${esc(w.title)}.</b> ${esc(w.text)} <span class="muted">${esc(w.advice)}</span></div>${w.setting ? `<button type="button" class="btn small" data-act="warning-setting" data-setting="${esc(w.setting)}">Show the setting</button>` : ""}<button type="button" class="btn small ghost" id="bh-warning-${esc(w.id)}" data-act="warning-close" data-id="${esc(b.name + ":" + w.id)}">Close</button></div>`).join("");
}
ACTIONS["warning-setting"] = el => openSetting(el.dataset.setting);
ACTIONS["warning-close"] = async el => {
  const prefs = (S.home && S.home.prefs) || {}, closed = [...(prefs.warnings_closed || []), el.dataset.id].slice(-50);
  if (S.home) S.home.prefs = Object.assign({}, prefs, { warnings_closed: closed });
  updateHead();
  const out = await call("set_pref", "warnings_closed", closed);
  if (out.error) toast(out, true);
};
// Why the head's buttons that cannot be pressed now cannot, said under them (not only on hover).
function offWhy(b, busy, why) {
  if (!busy && why) return why + ".";
  if (!b.saves) return `Watch it play and Play against it come with its first save. ${firstSaveWord(b) ? firstSaveWord(b) + "." : ""}`.trim();
  return "";
}
const PEN = '<svg class="pen" viewBox="0 0 18 18" aria-hidden="true"><path d="M5 11.6 11.4 5.2 12.8 6.6 6.4 13 4.6 13.4Z" fill="none" stroke="currentColor" stroke-width="1.3"/></svg>';
// The whole head is the Overview's. The other tabs get one row of it, so their content starts higher, and every
// banner; what an off button waits for is then its hover text.
function headHTML(b) {
  const full = S.tab === "overview";
  const running = b.status === "training" || b.status === "copying";
  const busy = running || b.status === "starting";
  const paused = busy ? null : pausedFor(S.tools);
  const why = paused ? `Its training is paused for: ${paused.name}. It carries on by itself` : b.status === "problem" ? (b.damaged ? "One of its files is missing or cannot be read" : "Fix the settings problem first (the Settings tab says what it is)") : b.checking ? "Rewards are being tried on it: wait until that is done, or stop it in the Rewards tab" : b.applying ? "It is starting again with the applied changes" : b.going_back ? "Its saves are being moved: wait a moment" : "";
  const tag = b.stopping ? "strong" : b.status === "training" ? "good" : b.status === "problem" || endedBadly(b) ? "bad" : b.status === "starting" || b.status === "copying" || b.checking ? "strong" : "";
  const note = S.toolNote && S.toolNote.bot === b.name ? S.toolNote : null;
  return `<section class="card botface${full ? "" : " short"}" aria-label="Bot">
      <div class="bothead">
        <button type="button" class="face" id="bh-emblem" data-act="emblem" title="Change its emblem and colours" aria-label="Change the emblem and colours of ${esc(b.name)}">${full ? arenaPicture(b.livery, "close") + PEN : emblem(b.livery, 54)}</button>
        <div class="who">
          ${full ? `<nav class="crumbs" aria-label="Where this page is"><button type="button" id="bh-bots" data-go="home">Bots</button> / <b>${esc(b.name)}</b></nav>` : ""}
          <div class="row"><h1 class="display name"${full ? "" : ` title="${esc(b.name)}"`}>${esc(b.name)}</h1><span class="tag ${tag}" data-status="${esc(b.status)}">${paused ? "Paused" : esc(statusWord(b))}</span><span class="cap fact"${full ? "" : ` title="${esc(headFact(b))}"`}>${esc(headFact(b))}</span></div>
          ${full ? "" : nextLineHTML(b, S.tools)}
        </div>
        <div class="actions">
          ${busy ? `<button type="button" class="btn primary" id="bh-stop" data-act="stop" ${b.stopping ? 'disabled title="It saves after the step it is on, then stops"' : b.status === "starting" ? 'disabled title="Starting: Stop comes once it trains"' : ""}>${ICON.stop}${b.stopping ? "Stopping…" : "Stop and save"}</button>`
                 : `<button type="button" class="btn primary" id="bh-start" data-act="start" ${why ? `disabled title="${esc(why)}"` : ""}>${ICON.play}${esc(startWord(b))}</button>`}
          <button type="button" class="btn strong" id="bh-watch" data-act="watch" ${b.saves ? "" : `disabled title="${esc(needsSaveWord(b))}"`}>${ICON.eye}Watch it play</button>
          <button type="button" class="btn" id="bh-match" data-act="match" ${b.saves ? "" : `disabled title="${esc(needsSaveWord(b))}"`}>Play against it</button>
          ${full && offWhy(b, busy, why) ? `<div class="cap muted why-off" data-why-off>${esc(offWhy(b, busy, why))}</div>` : ""}
        </div>
      </div>
      ${full ? figuresHTML(b) : ""}
    </section>
    ${full ? latelyRow(b) || stepsHTML(b, S.tools) : ""}
    ${full && b.start && !b.start.done && b.start.kind === "from" ? `<div class="muted" data-start-line style="font-size:13px;">${esc(b.start.line)}</div>` : ""}
    ${b.start && b.start.kind === "imported" ? `<div class="banner" data-imported><div class="grow">${esc(b.start.line)}</div><button type="button" class="btn small" id="bh-folder" data-act="folder">Open its folder</button></div>` : ""}
    ${b.applying ? `<div class="banner">${esc(b.applying)}…</div>` : ""}
    ${b.restart_problem ? `<div class="banner"><span>${esc(tidy(b.restart_problem))}</span></div>` : ""}
    ${S.unread > 1 ? '<div class="banner warn" data-unread role="status">NitroLearn cannot read this bot right now; these numbers may be old.</div>' : ""}
    ${endedHTML(b)}
    ${warningsHTML(b)}
    ${b.kept ? troubleHTML({ why: saidTimes(b.kept.text), details: b.kept.details, actions: b.kept.actions }, { look: b.kept.bad ? "bad" : "warn", bot: b.name, key: b.name + ":kept" }) : ""}
    ${b.exploiters ? `<div class="banner" data-exploiters><span>${esc(b.exploiters)}</span></div>` : ""}
    ${note ? `<div class="banner ${note.bad ? "bad" : "warn"}" role="status"><div class="grow">${esc(note.text)}</div><button type="button" class="btn small" data-tool="${esc(note.kind)}">${note.bad ? "See why" : "See the result"}</button><button type="button" class="btn small ghost" data-act="note-close">Close</button></div>` : ""}
    ${S.failed && S.failed.bot === b.name && (!S.failed.pressed || startFailed(b)) && !(S.failed.pressed && noSource(b)) ? troubleHTML(S.failed, { lead: `${S.failed.what} did not work.`, bot: b.name, key: b.name + ":failed", attrs: "data-failed", more: (S.failed.again ? '<button type="button" class="btn small strong" data-act="failed-again">Try again</button>' : "") + '<button type="button" class="btn small" data-act="failed-close">Close</button>' }) : ""}
    ${b.problem && !problemTab(b) ? problemHTML(b) : ""}
    ${!busy && b.start && !b.start.done && b.start.problem ? troubleHTML({ why: b.start.problem, actions: b.start.problem_actions }, { bot: b.name, attrs: "data-no-source" }) : ""}
    ${!busy && b.copy_so_far ? `<div class="banner"><span>The copy is saved part-way (${whole(b.copy_so_far.learned)} of ${whole(b.copy_so_far.limit)} replays): Watch it play, Make RLBot bot and Try these rewards (Rewards tab) use that save. <b>Copy replays</b> carries on the copy; training starts once it is finished.</span></div>` : ""}
    ${!busy && b.copy_first && !b.copy_so_far ? `<div class="banner"><span>${esc(b.name)} learns from replays first. <b>Copy replays</b> copies them into it and saves it, then stops: no training yet. Then try rewards on it (Rewards tab, Try these rewards) and press Start training from the copy.</span></div>` : ""}
    ${!busy && copiedOnly(b) ? `<div class="banner"><span>The replays are copied and saved; training has not started. Try rewards on the copied bot in the Rewards tab (Try these rewards), then press Start training from the copy.</span>
      <label class="check"><input type="checkbox" class="sw" id="bh-keep-copying" ${rmVal("enabled") ? "checked" : ""}><span><b>Keep copying the players while it trains.</b> Without it, training soon plays its own way: what the rewards pay for, not how they play.</span></label></div>` : ""}`;
}
function renderBot() {
  const b = S.data;
  if (!b) { $("#main").innerHTML = '<div class="empty">Loading…</div>'; return; }
  S.head = headHTML(b);
  $("#main").innerHTML = `
    <div id="bothead">${S.head}</div>
    <nav class="tabs" role="tablist" aria-label="Bot sections">${tabsHTML()}</nav>
    <div id="practice">${practiceHTML()}</div>
    <div id="tab" role="tabpanel" aria-labelledby="tab-${rowTab(S.tab)}"></div>`;
  renderTab();
  drawLately();
}
// The head (status, buttons, steps, banners) drawn anew only when it changed: a click on it is never lost to
// a redraw, and the keyboard stays on its button (each has an id that says what it does, so a Start that became
// Stop does not take it).
function updateHead() {
  const box = $("#bothead");
  if (!box || !S.data) return;
  const html = headHTML(S.data);
  if (html === S.head) return;
  S.head = html;
  keepFocus(() => {
    const was = box.querySelector(".arena");
    box.innerHTML = html;
    const now = box.querySelector(".arena");
    if (was && now && was.outerHTML === now.outerHTML) now.replaceWith(was);  // the same picture is not painted again
  });
  drawLately();
}

const TABS = { overview: "Overview", rewards: "Rewards", practice: "Practice", settings: "Settings", tools: "Tools", console: "Console", notes: "Notes" };
// The Practice tab's parts, behind one switch: S.tab names the open part, so links and searches lead straight to it.
const PRACTICE = { starts: ["Starts", "How its games begin"], lessons: ["Lessons", "Other bots teach it a move"], replays: ["Replays in training", "It copies players' games while it trains"] };
function practiceParts() { return Object.keys(PRACTICE); }
// The tab in the row that the open part belongs to; and the part a tab's name opens ("coach" is of the Overview).
function rowTab(tab) { return PRACTICE[tab] ? "practice" : tab; }
function partOf(tab) { return tab === "practice" ? (practiceParts().includes(S.practice) ? S.practice : practiceParts()[0]) : tab === "coach" ? "overview" : tab; }
function tabsHTML() {
  const waiting = Object.keys((S.data && S.data.pending) || {}), mixed = waiting.filter(k => k.startsWith("replay_mix.")).length;
  const counts = { settings: waiting.length - mixed, replays: mixed, rewards: ((S.data && S.data.reward_changes) || []).length, starts: ((S.data && S.data.start_changes) || []).length, lessons: ((S.data && S.data.lesson_changes) || []).length };
  counts.practice = counts.starts + counts.lessons + counts.replays;
  S.tabCounts = counts;
  const on = rowTab(S.tab);
  return Object.keys(TABS).map(t => `<button type="button" role="tab" id="tab-${t}" data-tab="${t}" aria-controls="tab" aria-selected="${on === t}" tabindex="${on === t ? 0 : -1}">${TABS[t]}${counts[t] ? `<span class="count">${counts[t]}</span>` : ""}</button>`).join("");
}
function practiceHTML() {
  if (!PRACTICE[S.tab]) return "";
  return `<div class="seg practice" role="group" aria-label="Practice">${practiceParts().map(t => `<button type="button" id="part-${t}" data-tab="${t}" aria-pressed="${S.tab === t}">${PRACTICE[t][0]}${S.tabCounts[t] ? `<span class="tag hot count">${S.tabCounts[t]}</span>` : ""}</button>`).join("")}</div><span class="muted">${PRACTICE[S.tab][1]}.</span>`;
}
// Where the page is scrolled to after the tab changed from `before`, whose bar was at `was`. From the Overview
// the bar goes just under the top band in a short window, so the tab's content shows (in a tall one only where
// the shorter head left it behind the band); back on the Overview its whole head shows; else the bar stays put.
// The open tab pressed again only brings up a bar that sits low in a short window.
function scrollToTabs(before, was) {
  const bar = $(".tabs"), band = $("#band");
  if (!bar) return;
  const top = bar.getBoundingClientRect().top, under = (band ? band.getBoundingClientRect().bottom : 0) + 15;  // where the buttons' scroll-margin has it
  const short = window.innerHeight < 900;
  if (before === S.tab) { if (short && top > window.innerHeight * 0.35) window.scrollBy({ top: top - under }); }
  else if (S.tab === "overview") window.scrollTo({ top: 0 });
  else if (before !== "overview") window.scrollBy({ top: top - was });
  else if (short || top < under) window.scrollBy({ top: top - under });
}
function updateTabs() { keepFocus(() => { put($(".tabs"), tabsHTML()); put($("#practice"), practiceHTML()); }); }
function renderTab() {
  const box = $("#tab");
  if (!box || !S.data) return;
  box.setAttribute("aria-labelledby", "tab-" + rowTab(S.tab));
  if (problemTab(S.data)) { box.innerHTML = problemHTML(S.data); return; }
  if (TAB_VIEWS[S.tab]) return TAB_VIEWS[S.tab](box);
}
VIEWS.bot = () => renderBot();
on("click", t => {
  if (t.dataset.tab) {
    const before = S.tab, bar = $(".tabs"), was = bar ? bar.getBoundingClientRect().top : 0, held = document.activeElement === t, asked = S.searchTarget;
    S.tab = partOf(t.dataset.tab);
    if (PRACTICE[S.tab]) S.practice = S.tab;
    if ($("#bothead") && bar) { updateHead(); updateTabs(); renderTab(); }  // the frame stays
    else renderBot();
    const tab = $("#" + (PRACTICE[t.dataset.tab] ? "part-" : "tab-") + t.dataset.tab);
    if (t.dataset.tab === "coach") return showPlan();
    if (held && tab && document.activeElement === document.body) tab.focus({ preventScroll: true });  // what was pressed went with the long head
    renderPending(); if (S.tab === "console") pollConsole();
    return asked && S.tab === "settings" ? undefined : scrollToTabs(before, was);  // the Settings tab went to the setting asked for
  }
  return SKIP;
});

// The arrow keys, Home and End move the keyboard along the tabs; Enter opens the one it is on.
document.addEventListener("keydown", e => {
  const on = e.target.closest && e.target.closest(".tabs [role=tab]");
  if (!on || e.ctrlKey || e.altKey || e.metaKey || e.shiftKey) return;
  const all = [...document.querySelectorAll(".tabs [role=tab]")], at = all.indexOf(on), n = all.length;
  const to = { ArrowLeft: (at + n - 1) % n, ArrowRight: (at + 1) % n, Home: 0, End: n - 1 }[e.key];
  if (to == null) return;
  e.preventDefault(); all[to].focus();
});

// A bot's data: what the Python side knows of it (`bot`) and what its steps and tools need (`bot_tools`).
async function loadBot(name) {
  const held = S.data && S.data.name === name ? S.data : null;
  const [data, tools] = await Promise.all([askBot(name, held), call("bot_tools", name)]);
  return { data, tools: tools.error ? {} : tools };
}
// The bot's answer, without the parts of `held`, its earlier one, that have not changed, and without what is said
// of each setting whatever the bot (S.setBase, asked once after the start: most of the answer).
async function askBot(name, held) {
  const base = S.setBase, have = Object.assign({}, held && held.digests, base && { settings_base: base.digest });
  const out = withHeld(await call("bot", name, have), held);
  if (out.slim) allSections(out.settings).forEach(s => { s.items = s.items.map(i => Object.assign({}, base.items[i.path], i)); });
  return out;
}
async function prefetchSettings() { const out = await call("settings_base"); if (!out.error && out.items) S.setBase = out; }
// How long the page waits for `bot_tools` before it shows without it: it reads the whole of a long training's
// metrics after a start of the app, and Stop, Start and Watch must not wait for that.
const TOOLS_WAIT_MS = 300;
// Runs what needs the open bot's tools data (S.tools), once it is in.
async function withTools(run) {
  const bot = S.bot;
  await S.toolsAsked;
  if (S.view === "bot" && S.bot === bot && S.tools) return run();
}
async function openBot(name, tab) {
  if (S.view === "home") S.homeScroll = window.scrollY;
  const known = homeBot(name);
  if (S.garageFind && !(known && fitsFind(known))) { S.garageFind = ""; S.homeScroll = null; }  // an old search never hides the bot just made or renamed
  if (S.lastBot !== name) S.query = "";  // another bot's settings search
  S.lastBot = name;
  S.view = "bot"; S.bot = name; S.tab = partOf(tab || "overview"); S.toPlan = tab === "coach"; S.data = null; S.tools = null; S.errors = {}; S.typed = {}; S.drafts = {}; S.consoleText = ""; S.consoleSaid = ""; S.consoleNext = 0; S.showChanges = false; S.tfPick = null; S.unread = 0;
  S.rw = null; S.coach = null; S.coachRead = null; S.rwNotesOpen = {}; S.rwAbout = {}; S.rwMore = {}; S.rwKept = {}; S.st = null; S.ls = null; S.lsMore = {}; S.rm = null; S.span = "all"; S.ch = null; S.chHover = null;
  render();
  const here = () => S.view === "bot" && S.bot === name;
  let drawn = false;
  const first = S.toolsAsked = call("bot_tools", name).then(tools => {
    if (!here() || S.tools) return;
    S.tools = tools.error ? {} : tools;
    if (drawn) { updateHead(); redrawTools(); followRunning(); }
  });
  const data = await askBot(name);
  await Promise.race([first, new Promise(resolve => setTimeout(resolve, TOOLS_WAIT_MS))]);
  if (!here()) return;  // another bot was opened meanwhile
  if (data.error) { toast(data, true); S.view = "home"; render(); return; }
  S.data = data; drawn = true; render(); followRunning();
  if (S.tab === "console") pollConsole();
  if (S.toPlan) { S.toPlan = false; showPlan(); }
  if (S.tab !== "rewards") setTimeout(prefetchKinds, 1500);  // once the page and its charts stand: it holds them up
}

// Every 5 s on a bot's page: its head, the tabs' counts and the waiting changes follow the bot, each drawn
// again only when it changed; the Overview's charts when the numbers changed; a form, the console or a note
// being written is never redrawn under the mouse or the keyboard.
async function refreshBot() {
  if (S.view !== "bot" || !S.bot || S.refreshing) return;
  const bot = S.bot;
  S.refreshing = true;
  let loaded;
  try { loaded = await loadBot(bot); } finally { S.refreshing = false; }
  const data = loaded.data;
  if (S.view !== "bot" || S.bot !== bot || !S.data) return;
  if (data.error) {  // twice in a row: its folder is gone, or its numbers stay as they were
    if (++S.unread < 2) return;
    if (S.home && !homeBot(bot)) {
      if (largeOpen()) closeModal();
      S.view = "home"; S.bot = null; S.data = null; render();
      return toast(bot + " is no longer in your bots folder.", true);
    }
    return updateHead();
  }
  if (data.name !== bot) return;
  const problem = S.data.problem;
  S.unread = 0; S.data = data; S.tools = loaded.tools;
  renderPending(); updateTabs(); updateHead(); drawHeld(); followRunning();
  if (problem !== data.problem) {  // a mistake in its files was corrected, or came
    S.rw = null; S.st = null; S.ls = null; S.rm = null;
    return renderTab();
  }
  if (TAB_REFRESH[S.tab] && !problemTab(data)) TAB_REFRESH[S.tab](data);
}

// How long to wait before looking again at something that began at `since` (performance.now()): a click's end
// shows at once when it is quick, and what takes minutes is not asked about four times a second. `took`: how
// long the last look took (ms); three times that passes first, so many bots on a slow PC never keep it busy.
function lookAgain(since, took = 0) {
  const age = performance.now() - since, wait = document.hidden || age >= 20000 ? 2000 : age < 4000 ? 250 : 700;
  return new Promise(r => setTimeout(r, Math.max(wait, 3 * took)));
}
// After Start, Stop or an Apply: the Bots page or the bot's page shows each change of the bot's state as soon as
// it is there, for up to a minute; then the look every 5 s goes on alone.
const STATE_FOLLOWED = {};
async function followState(bot) {
  const since = performance.now(), mine = STATE_FOLLOWED[bot] = {};
  const state = () => { const b = homeBot(bot); return b ? [b.status, !!b.stopping, !!b.applying].join() : ""; };
  const over = b => !b || !(b.stopping || b.applying || b.status === "starting");
  for (let shown = state(), changed = false, took = 0; performance.now() - since < 60000;) {
    await lookAgain(since, took);
    if (STATE_FOLLOWED[bot] !== mine) return;  // pressed again meanwhile: that one looks
    if (S.resting) continue;
    if (S.view !== "home" && !(S.view === "bot" && S.bot === bot)) return;
    const asked = performance.now();
    await loadHome();
    took = performance.now() - asked;
    if (state() !== shown) {
      shown = state(); changed = true;
      if (S.view === "home") { if ($("#modal").hidden) renderHome(true); } else await refreshBot();
    }
    if (over(homeBot(bot)) && (changed || performance.now() - since > 5000)) break;
  }
  if (STATE_FOLLOWED[bot] === mine) delete STATE_FOLLOWED[bot];
}

// Follows a command started from here: `done` when it ends well; when it fails, a red banner on the bot's page
// that says why (a failed start must never look like nothing happened). A trainer is
// followed until it trains: from then on its page shows how it goes. `pressed`: when Start was, in seconds.
// What the bot's page shows of a job that failed: its reason, details and buttons as Python gave them.
function failure(bot, what, out, pressed) {
  return { bot, what, why: out.why || out.error || "It was closed before it was done. Try again", details: out.details || "", actions: out.actions || [], pressed };
}
// What failed for want of the internet, started again from its banner, by the job's kind.
const AGAIN = { train: () => ACTIONS.start(), wandb: () => ACTIONS["wb-send"]() };
ACTIONS["failed-again"] = () => { const kind = S.failed && S.failed.again; S.failed = null; updateHead(); return kind && AGAIN[kind](); };
async function watchJob(kind, done, what, bot, pressed) {
  bot = bot || S.bot;
  let asked = false;
  const since = performance.now();
  for (let i = 0, took = 0; i < 1200; i++) {
    await lookAgain(since, took);
    const from = performance.now(), out = await call("job", bot, kind);
    took = performance.now() - from;
    if (out.state === "done") return done();
    if (out.state === "failed") {
      S.failed = failure(bot, what || "That", out, pressed);
      if (AGAIN[kind] && againButton(S.failed)) S.failed.again = kind;
      toast((what || "That") + " did not work: the reason is on " + bot + "'s page.", true);
      if (S.view === "bot" && S.bot === bot) updateHead();
      return;
    }
    const status = kind === "train" && (homeBot(bot) || {}).status;
    if (!asked && (status === "training" || status === "copying")) { asked = true; askAwake(); }
    if (status === "training") return;
  }
}

ACTIONS.start = async () => {
  if (readyAsks()) return;
  if (changeLines().length) return overChanges(() => applyModal(true));  // applied first, then it starts
  const bot = S.bot, what = startWord(S.data || {}), pressed = Date.now() / 1000;
  const out = await call("start", bot);
  if (out.error) {  // stays on its page until it is closed or a start works
    S.failed = failure(bot, what, out);
    return S.view === "bot" && S.bot === bot ? updateHead() : toast(out, true);
  }
  S.failed = null; const other = homeBots().find(b => b.name !== bot && b.status === "training");
  toast("Starting " + bot + "…" + (other ? " " + other.name + " is training too: both will be slower." : "")); refreshBot(); followState(bot);
  return watchJob("train", () => {}, what, bot, pressed);  // a start that fails says why, here
};
ACTIONS["failed-close"] = async () => { S.failed = null; return updateHead(); };
ACTIONS["note-close"] = async () => { S.toolNote = null; return updateHead(); };
ACTIONS["open-settings"] = async () => { const out = await call("open_settings", S.bot); if (out.error) toast(out, true); return; };
ACTIONS.stop = async () => {
  const bot = S.bot, out = await call("stop", bot);
  if (out.error) return toast(out, true);
  toast("Saving and stopping " + bot + " after this step…"); followState(bot);
  if (S.view === "bot" && S.bot === bot) return refreshBot();
  if (S.view === "home") return refreshGarage();
};
ACTIONS.report = async () => { const out = await call("open_report", S.bot); if (out.error) toast(out, true); return; };
ACTIONS.wandb = async () => { call("open_url", S.data.wandb); return; };
ACTIONS.folder = async () => { const out = await call("open_folder", S.bot, "bot"); if (out.error) toast(out, true); return; };
