// The first minutes. The welcome (the Bots page before the first bot): watch a trained bot at once, or make
// your own with one press; the PC is checked by itself. And the one-page new bot behind that press, which
// chooses everything (40_wizard.js has the full four steps and makes the bot).

// ---------- the ready-trained bot ----------
// The one that comes with NitroLearn, or null when this one has none. Its `bot` is what it is called among the
// bots, "" while it is not added.
function readyBot() { return (S.home && S.home.ready_bot) || null; }
function readyButton(kind, words) {
  const r = readyBot();
  return r && !r.bot ? `<button type="button" class="btn ${kind}" id="g-ready" data-act="ready-watch" title="${esc(r.title)}, a 1v1 bot that comes with NitroLearn, plays live in the viewer">${ICON.eye}${esc(words)}</button>` : "";
}
// Whether the ready-trained bot has trained on from the save it came with, and that save again.
function readyTrainedOn(b) { const r = readyBot(); return !!r && b.name === r.bot && !!r.steps && b.newest_save > r.steps && b.newest_save < r.steps + 1e9; }
// Asked once before the ready-trained bot trains on for the first time: whether the question is open now.
let readyAnswered = false;
function readyAsks() {
  const r = readyBot(), b = S.data;
  if (readyAnswered || !r || !b || b.name !== r.bot || b.newest_save !== r.steps) return false;
  modal(`<h2 class="display">Train ${esc(b.name)} further?</h2>
    <div>For now this bot gets worse when it trains on: after a few minutes it loses clearly to itself as it came. A bot of your own gets better from its first minutes.</div>
    <div class="muted" style="font-size:13px;">The save it came with is kept either way: you can go back to it at any time.</div>
    <div class="foot"><button type="button" class="btn" data-act="ready-train">Train it anyway</button><button type="button" class="btn primary" data-act="ready-own">Make my own bot</button></div>`);
  return true;
}
ACTIONS["ready-train"] = () => { readyAnswered = true; closeModal(); return ACTIONS.start(); };
ACTIONS["ready-own"] = () => { closeModal(); return ACTIONS.newbot(); };
ACTIONS["ready-back"] = () => ACTIONS["save-back"]({ dataset: { steps: String(readyBot().steps) } });
// The bots the user made or brought over: all but the ready-trained one.
function ownBots() { const r = readyBot(); return homeBots().filter(b => !r || b.name !== r.bot); }
// Adds the ready-trained bot when it is not there yet and shows it playing, live.
let readyWatching = false;
ACTIONS["ready-watch"] = async () => {
  const r = readyBot();
  if (!r || readyWatching) return;
  readyWatching = true;
  document.querySelectorAll("[data-act=ready-watch]").forEach(b => { b.disabled = true; });
  try {
    let name = r.bot;
    if (!name) {
      const out = await call("add_ready_bot");
      if (out.exists) return unpackBot("ready");  // a bot of the user's has its name: it asks for another
      if (out.error) return toast(out, true);
      name = out.unpacked;
      await loadHome();
    }
    await openBot(name);
    if (S.view !== "bot" || S.bot !== name || !S.data) return;
    watchForgetFailure(name);
    return watchShow(name, { live: { size: S.data.team_size || 1, follow: true } });  // the dialog's own Watch live, unasked
  } finally {
    readyWatching = false;
    document.querySelectorAll("[data-act=ready-watch]").forEach(b => { b.disabled = false; });
  }
};

// ---------- the welcome (no bot yet) ----------
// Check this PC's answer as one line of the welcome, and each problem with what mends it.
function welcomePC() {
  const d = S.doctor;
  if (!d || d.running) return { state: "checking", line: "Checking this PC: the graphics card, the arena files, room on the disk. A few seconds, up to a minute the first time." };
  if (d.error) return { state: "problem", line: "The checks of this PC did not finish.", problems: [{ name: "Check this PC", message: d.error.split("\n")[0], actions: d.actions }] };
  const problems = (d.checks || []).filter(c => c.state === "problem");
  if (problems.length) return { state: "problem", line: `${problems.length === 1 ? "1 thing needs" : problems.length + " things need"} fixing before a bot can train or play:`, problems };
  const n = d.warnings || 0, card = (d.checks || []).find(c => c.name === "Graphics card" && c.state !== "ok");
  if (card && /^No NVIDIA|for the processor$/.test(card.message)) return { state: "done", slow: true, line: `Training works here, but slowly: ${card.message.startsWith("No ") ? "no NVIDIA card was found" : "PyTorch cannot use a graphics card here"}, so the processor does it.`, warned: true };
  return { state: "done", line: "This PC is ready." + (n ? ` ${n === 1 ? "1 warning" : n + " warnings"}: training works, but read ${n === 1 ? "it" : "them"}.` : ""), warned: n > 0 };
}
function welcomePCHTML() {
  const pc = welcomePC(), done = S.doctor && !S.doctor.running;
  const problems = (pc.problems || []).map(c => `<li><button type="button" class="btn link" data-go="doctor" title="Check this PC says how to fix it">${esc(CHECK_NAMES[c.name] || c.name)}</button> <span class="muted">${esc(c.message)}</span> ${actionsHTML(c.actions)}</li>`).join("");
  return `<div class="wel-pc" data-step="pc" data-state="${pc.state}" role="status">
      <span class="setup-tick${pc.state === "problem" ? " hazard" : pc.state === "checking" ? " todo" : ""}" aria-hidden="true">${pc.state === "done" ? SETUP_TICK : ""}</span>
      <div class="wbody"><div class="wline${pc.slow ? " slow" : ""}" id="wel-pc-line">${esc(pc.line)}</div>${problems ? `<ul class="wproblems">${problems}</ul>` : ""}</div>
      ${pc.warned ? '<button type="button" class="btn link" data-go="doctor">See more</button>' : ""}${done ? '<button type="button" class="btn link" id="wel-pc" data-act="welcome-check">Check again</button>' : ""}
    </div>`;
}
const WELCOME_LOOKS = { watch: { mark: "dragon", main: "#A98BFF", contrast: "#FFFFFF" }, make: { mark: "rocket", main: "#FF6A2B", contrast: "#FFFFFF" } };
function welcomeCard(key, look, title, line, button) {
  return `<section class="wel-card" data-step="${key}"><div class="wel-pic">${arenaPicture(look)}</div><div class="wel-words"><h2 class="display">${esc(title)}</h2><p>${esc(line)}</p><div class="row">${button}</div></div></section>`;
}
function welcomeHTML() {
  const logo = $("#band .lockup svg"), ready = readyBot();
  const rlbot = rlbotFound();
  const watch = ready ? welcomeCard("watch", WELCOME_LOOKS.watch, "Watch a bot play", `${ready.title} comes with NitroLearn, already trained. See it play itself in 3D, in under a minute.`,
    `<button type="button" class="btn strong big" id="g-ready" data-act="ready-watch">${ICON.eye}Watch a bot play</button>`) : "";
  return `<section class="welcome" aria-label="Welcome to NitroLearn">
      <div class="welcome-head">
        <div class="welcome-lockup">${logo ? logo.outerHTML : ""}<span class="wordmark"><b>Nitro</b>Learn</span></div>
        <p class="welcome-what">Train your own Rocket League bot. It plays thousands of games against itself on this PC and gets better at what you reward.</p>
      </div>
      <div class="wel-cards">
        ${watch}
        ${welcomeCard("bot", WELCOME_LOOKS.make, "Make your first bot", "Give it a name; the rest is chosen for you. It starts training at once, and after a minute or two you can watch what it does.",
          '<button type="button" class="btn primary big" id="g-first" data-act="newbot">Make your first bot</button>')}
      </div>
      ${welcomePCHTML()}
      <div class="wel-later" data-step="rlbot" data-state="${rlbot ? "done" : "todo"}">
        <span class="setup-tick${rlbot ? "" : " todo"}" aria-hidden="true">${rlbot ? SETUP_TICK : ""}</span>
        <div class="wbody"><div class="wline" id="wel-rlbot-line">${rlbot ? "RLBot is found: once a bot has trained, you can play against it in Rocket League, offline." : "Later: play against your bot in Rocket League, offline. That needs RLBot v5, a free program."}</div>${rlbot ? "" : `<div class="rli" data-where="welcome">${rlbotInstallHTML("welcome")}</div>`}</div>
        ${rlbot ? '<button type="button" class="btn link" id="wel-rlbot" data-act="rlbot-open">Open RLBot</button>' : '<button type="button" class="btn link" id="wel-rlbot" data-act="rlbot-choose">I have RLBot: choose it…</button>'}
      </div>
      <div class="welcome-foot">
        <button type="button" class="btn link" id="wel-bring" data-act="bring-over">Bring over a GigaLearn or RLGym bot</button>
        <span class="grow"></span>
        <button type="button" class="btn link" id="g-unpack" data-act="unpack" title="A bot packed on another computer (its Tools tab: Pack into one file)">Add a packed bot</button>
        <button type="button" class="btn small ghost" id="welcome-dismiss" data-act="setup-dismiss" title="Hides this welcome for good">Hide this welcome</button>
      </div>
    </section>`;
}
ACTIONS["bring-over"] = async () => { await newBotWizard(); if (S.wiz) pickKind("bring"); };
ACTIONS["welcome-check"] = () => {
  const done = ACTIONS["doctor-run"]();
  drawGarage();
  return Promise.resolve(done).then(() => { if (S.view === "home") drawGarage(); });
};

// ---------- what a new bot does by now ----------
// first_steps (dashboard/first_steps.py) as a card of the Overview, in a bot's first days.
function firstStepsHTML(b) {
  const f = b.first_steps;
  if (!f) return "";
  const soon = f.minutes ? ` Usually ${f.minutes[1] <= 1 ? "within a minute" : f.minutes[0] === f.minutes[1] ? `in about ${f.minutes[0]} minutes` : `in ${f.minutes[0]} to ${f.minutes[1]} minutes`} at this speed.` : "";
  const pair = (word, [was, now], places) => `<div><dt>${word}</dt><dd><span class="muted">${num(was, places)} at first</span> <b class="num">${num(now, places)} now</b></dd></div>`;
  return `<section class="card pad first-steps" aria-label="What it does by now">
    <div><h3>${esc(f.now)}</h3><div class="muted">${esc(f.next)}${esc(soon)}</div></div>
    <dl>${pair("Ball touches a minute", f.touches, 1)}${pair("Shots a minute", f.shots, 1)}</dl>
  </section>`;
}

// ---------- the one-page new bot ----------
// Name, game size, and what was chosen; S.wiz is the wizard's own, so "Choose everything myself" goes on with it.
function quickPresets() { return ((S.home && S.home.presets) || []).filter(p => /^(\d)v\1_starter$/.test(p.name)); }
function quickSize() { return Number((/^preset:(\d)v/.exec(S.wiz.kind) || [])[1]) || 1; }
const QUICK_SIZES = { 1: "The quickest to train: the best first bot.", 2: "A team of two. It takes longer to learn.", 3: "A team of three. It takes the longest to learn." };
function quickHTML() {
  const w = S.wiz, size = quickSize();
  return `<div class="wizard quick" id="wizard"><div class="wiz-body">
    <div><h1 class="display wiz-title">${ownBots().length ? "New bot" : "Your first bot"}</h1><div class="muted wiz-lede">Give it a name. Everything else is chosen for you and can be changed later.</div></div>
    ${w.formError ? troubleHTML(w.formError) : ""}
    <div class="wiz-two">
      <div class="wiz-fields">
        <label class="f" for="wz-name"><span class="lab">Name</span><input id="wz-name" class="field" type="text" autocomplete="off" spellcheck="false" maxlength="80" value="${esc(w.name)}" ${w.nameError ? 'aria-invalid="true"' : ""}></label>
        <span class="muted" id="wz-name-note" role="status"></span>
        <span class="err" id="wz-name-err" role="alert">${esc(w.nameError)}</span>
        <div class="f"><span class="lab">Game size</span><div class="seg" data-seg="quicksize">${quickPresets().map(p => `<button type="button" data-v="${esc(p.name)}" aria-pressed="${w.kind === "preset:" + p.name}">${esc(p.name.split("_")[0])}</button>`).join("")}</div><span class="muted" id="wz-size-word">${esc(QUICK_SIZES[size] || "")}</span></div>
        <div class="f"><span class="lab">Chosen for you</span><ul class="quick-list">
          <li><b>Brain: ${smallAdvised() ? "Small" : "Medium"}.</b> ${pcBrain() ? "Your test of this PC found it the right size here." : smallAdvised() ? "This PC trains on its processor, and Small learns fastest there." : "The right size for a first bot on a graphics card."}</li>
          <li><b>Rewards: the starter's.</b> It is paid for reaching the ball, hitting it at the goal and scoring.</li></ul></div>
        <div class="f"><span class="lab">What happens next</span><ol class="quick-next">
          <li><b>After a minute or two</b> you can watch it. It drives at random, like every new bot.</li>
          <li><b>Then</b> it finds the ball, and later the goal. Its page shows how far it is.</li>
          <li><b>${noCard() ? "After days" : "After a day or more"}</b> it plays well enough to be fun against. You can stop and carry on at any time.</li></ol></div>
      </div>
      <div class="wiz-preview" id="wz-preview" aria-label="How its emblem looks"></div>
    </div>
    <div class="wiz-nav"><button type="button" class="btn" id="wz-cancel" data-act="wiz-cancel">Cancel</button><button type="button" class="btn link" id="wz-all" data-act="quick-all">Choose everything myself, or bring a bot over</button><span class="grow" id="wz-doing" role="status">${w.making ? "Making the bot…" : ""}</span><button type="button" class="btn primary" id="wz-make" data-act="quick-make" ${w.making ? "disabled" : ""}>Make it and start training</button></div>
  </div></div>`;
}
SEGS.quicksize = value => { S.wiz.kind = "preset:" + value; S.wiz.formError = ""; keepFocus(renderWizard); };
// From the one page to the four steps; a name nobody typed is not kept (an import names its bot itself).
function leaveQuick() {
  const w = S.wiz;
  if (!w.quick) return;
  w.quick = false; w.nameError = "";
  if (w.name === w.given) w.name = "";
}
ACTIONS["quick-all"] = () => { leaveQuick(); return showStep(0); };
ACTIONS["quick-make"] = async () => {
  const w = S.wiz;
  if (!w || w.making) return;
  w.name = unspaced(w.name);
  w.nameError = nameProblem(w.name);
  if (w.nameError) return wizStop("#wz-name");
  if (!await loadForm()) return;
  return wizardMake(true);
};
