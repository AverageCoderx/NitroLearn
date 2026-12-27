// Watching a bot play: the "Watch it play" dialog (live, record a game, best plays, the recorded games) and the 3D match
// viewer, which fills the window over the page. The viewer's files are not in this page (the window takes a
// page of at most 2 MB): they come through the bridge the first time a game is watched and are run once.
// Every game shown gets a viewer of its own (NV_MAKE), ended and taken out of the page when it is closed.
const WATCH = {
  files: null,   // a promise of the viewer's files being in the page
  markup: "",    // the viewer's markup, put into its box at every opening
  arenas: {},    // bot -> a promise of its arena's meshes (null: the viewer draws a generated arena)
  prefs: null,   // the viewer's remembered choices
  saving: 0,     // the timer that sends them to Python
  open: null,    // what shows now: { bot, live, nv, started, closed }
  pick: null,    // the dialog's choices: { bot, size, seconds }
  finding: {},   // bot -> true while its best plays are looked for
  job: null,     // a recording under way: { bot, since, text, cancelled }
};
const WATCH_LENGTHS = [[30, "30 s"], [60, "1 min"], [120, "2 min"], [300, "5 min"]];
const WATCH_RECORD = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><circle cx="12" cy="12" r="7"/></svg>';
// The viewer that shows, for a look from outside (tests, the developer tools); null when none does.
window.NV = null;

// ---------- the viewer's files and data, through the bridge ----------
// A big text from Python comes in pieces: a few calls, not one large answer.
async function watchText(method, ...args) {
  const first = await call(method, ...args, 0);
  if (first.error) throw new Error(first.error);
  const rest = await Promise.all(Array.from({ length: Math.max(0, (first.pieces || 0) - 1) }, (_, i) => call(method, ...args, i + 1)));
  const failed = rest.find(piece => piece.error);
  if (failed) throw new Error(failed.error);
  return [first, ...rest].map(piece => piece.text || "").join("");
}
// Puts the viewer's style and its two scripts into the page, once: three.js first, the viewer's own uses it.
function watchFiles() {
  if (!WATCH.files) {
    WATCH.files = (async () => {
      const [three, script, style, markup] = await Promise.all(["three", "script", "style", "markup"].map(part => watchText("viewer_assets", part)));
      const sheet = document.createElement("style");
      sheet.textContent = style;
      document.head.appendChild(sheet);
      for (const text of [three, script]) {
        const tag = document.createElement("script");
        tag.textContent = text;
        document.head.appendChild(tag);
      }
      if (typeof THREE === "undefined" || typeof NV_MAKE !== "function") throw new Error("the match viewer could not be loaded");
      WATCH.markup = markup;
    })();
    WATCH.files.catch(() => { WATCH.files = null; });  // asked for again at the next try
  }
  return WATCH.files;
}
function watchArena(bot) {
  if (!WATCH.arenas[bot]) WATCH.arenas[bot] = watchText("viewer_arena", bot).then(text => text || null).catch(() => { delete WATCH.arenas[bot]; return null; });
  return WATCH.arenas[bot];
}
async function watchPrefs() {
  if (!WATCH.prefs) WATCH.prefs = (await call("viewer_prefs")).prefs || {};
}
// The viewer's choices (camera, speed, picture quality) are kept with the dashboard's own.
function watchKeepPrefs(prefs) {
  WATCH.prefs = { ...prefs };
  clearTimeout(WATCH.saving);
  WATCH.saving = setTimeout(() => call("set_viewer_prefs", WATCH.prefs), 400);
}

// ---------- the viewer over the window ----------
// The box the viewer fills. What happens inside stays there: the page underneath never takes the viewer's
// clicks and keys for its own.
function watchBox() {
  let box = $("#watching");
  if (box) return box;
  box = document.createElement("div");
  box.id = "watching";
  box.hidden = true;
  for (const kind of ["click", "change", "input", "keydown", "mousedown", "mouseup"]) box.addEventListener(kind, e => e.stopPropagation());
  box.addEventListener("click", e => { if (e.target.closest("[data-watch-close]")) closeViewer(); });
  box.addEventListener("keydown", e => { if (e.key === "Escape" && WATCH.open && !WATCH.open.started) closeViewer(); });
  document.body.appendChild(box);
  return box;
}
// Keys pressed while the focus is nowhere in the viewer (what held it went away) are still the viewer's.
document.addEventListener("keydown", e => {
  const box = $("#watching");
  if (!WATCH.open || !box || box.contains(e.target)) return;
  e.stopPropagation();
  if (e.key === "Escape") return closeViewer();
  const inside = box.querySelector(".watch-wait button, .nv-root");
  if (inside) inside.focus({ preventScroll: true });
}, true);
// While the viewer shows, the page underneath rests: it takes no click or key, and its timers ask for nothing
// and redraw nothing (S.resting, 90_boot.js).
function watchRest(on) {
  S.resting = on;
  if (on) dropOldUndo(true);
  document.documentElement.toggleAttribute("data-watching", on);
  for (const el of document.body.children) if (el.id !== "watching" && el.id !== "toasts") el.inert = on;
}

// Opens the viewer over the window with a live game of `bot` (`what.live`: its options) or one of its recorded
// games (`what.id`; `what.play`: the number of the play to begin with).
async function watchShow(bot, what) {
  closeViewer();
  closeModal();
  const session = { bot, live: !!what.live, nv: null, started: false, closed: false };
  WATCH.open = session;
  watchRest(true);
  const box = watchBox();
  box.innerHTML = `<div class="watch-wait" role="status"><div class="display">${what.live ? "Starting the live game" : "Opening the game"}</div>
    <div class="watch-note">${what.live ? `${esc(bot)}'s newest save is being loaded and its first game set up. This can take up to a minute.` : `A recorded game of ${esc(bot)}.`}</div>
    <button type="button" class="btn" data-watch-close="1">Cancel</button></div>`;
  box.hidden = false;
  box.querySelector("button").focus();
  try {
    const [data, arena] = await Promise.all([what.live ? watchLiveData(session, what.live) : watchRecorded(bot, what.id), watchArena(bot), watchFiles(), watchPrefs()]);
    if (session.closed) return;
    const host = document.createElement("div");
    host.className = "nv-root";
    host.tabIndex = -1;
    host.innerHTML = WATCH.markup;
    box.prepend(host);
    const nv = NV_MAKE();
    session.nv = window.NV = nv;
    nv.store = { load: () => ({ ...WATCH.prefs }), save: watchKeepPrefs };
    // Practice this moment, or a start placed by hand, goes straight to the bot's practice starts.
    const practice = async (text) => {
      const out = await call("practice_add", bot, text);
      if (out.error) throw new Error(out.error);
      return out.message;
    };
    // Save clip: this window cannot download, so Python asks where to save it and writes the file.
    const clip = { open: name => call("clip_open", name), write: (id, piece) => call("clip_write", id, piece),
      close: (id, keep) => call("clip_close", id, keep), film: watchFilm, show: id => call("clip_show", id),
      training: () => ((S.home && S.home.bots) || []).some(botRuns) };
    await nv.start(data, { host, arena, embedded: true, play: what.play, onClose: closeViewer, practice, clip,
      live: what.live ? cursor => watchPoll(session, cursor) : null });
    if (session.closed) return;
    session.started = true;
    box.querySelector(".watch-wait").remove();
    host.focus({ preventScroll: true });
  } catch (err) {
    if (session.closed) return;
    closeViewer();
    toast(String((err && err.message) || err), true);
  }
}
// Films a clip in a window of its own (this one's page gets no video encoder) and follows it to its end, also
// when the viewer is closed meanwhile: then a message says how it went.
async function watchFilm(id, job) {
  const text = JSON.stringify(job), PIECE = 256 * 1024, session = WATCH.open;
  for (let at = 0; at < text.length; at += PIECE) {
    const out = await call("clip_film", id, text.slice(at, at + PIECE), at + PIECE >= text.length);
    if (out.error) return out;
  }
  for (;;) {
    await new Promise(r => setTimeout(r, 400));
    const now = await call("clip_film_state", id);
    if (!now.error && now.state === "filming") continue;
    const away = WATCH.open !== session, why = now.error || now.said;
    if (now.state === "saved") {
      if (away) toast(`Your clip is saved: ${now.said}`);
      return { saved: now.said, id };
    }
    if (now.state === "cancelled") return { cancelled: true };
    if (away) toast(`The clip was not saved: ${why}`, true);
    return { error: why };
  }
}
// Closes the viewer: its loop and graphics memory are freed (its canvas leaves the page), a live game is ended,
// and the page underneath wakes up.
function closeViewer() {
  const session = WATCH.open;
  if (!session) return;
  session.closed = true;
  WATCH.open = null;
  if (session.nv) session.nv.stop();
  window.NV = null;
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  const box = watchBox();
  box.replaceChildren();
  box.hidden = true;
  if (session.live) call("watch_live_stop", session.bot);
  watchRest(false);
  const again = $('[data-act="watch"]');
  if (again) again.focus({ preventScroll: true });
  if (S.view === "bot") refreshBot();
}

async function watchRecorded(bot, id) {
  return JSON.parse(await watchText("recording", bot, id || "last"));
}
// A moving bar and seconds while a live game starts (hidden from screen readers, which would read each second).
function watchWaitBar() {
  const since = Date.now();
  $(".watch-wait button").insertAdjacentHTML("beforebegin", '<div class="watch-run" aria-hidden="true"><div class="bar"><span></span></div><span class="mono">0 s</span></div>');
  const took = $(".watch-wait .mono");
  const timer = setInterval(() => { if (took.isConnected) took.textContent = Math.round((Date.now() - since) / 1000) + " s"; else clearInterval(timer); }, 1000);
}
// Starts the live game and waits for its first line: the page data the viewer starts with.
async function watchLiveData(session, options) {
  watchWaitBar();
  const out = await call("watch_live_start", session.bot, options);
  if (session.closed) { if (!out.error) call("watch_live_stop", session.bot); return null; }
  if (out.error) throw new Error(out.error);
  for (;;) {
    await new Promise(r => setTimeout(r, 250));
    if (session.closed) return null;
    const now = await call("watch_live_state");
    if (now.state === "playing") return now.data;
    if (now.state !== "starting") {
      watchLiveFailed(session.bot, now);
      throw new Error(`The live game of ${session.bot} did not start: ${now.why ? "the reason is on its page" : (now.error || "try again, or press Record and watch")}.`);
    }
  }
}
// A live game that went by itself leaves its reason on the bot's page, as every job that fails does.
function watchLiveFailed(bot, now) {
  if (!now.why) return;
  S.failed = failure(bot, "The live game", now);
  if (S.view === "bot" && S.bot === bot) updateHead();
}
// What the live game has played since `cursor`, for the viewer. A game that ended by itself is said so, once.
async function watchPoll(session, cursor) {
  const answer = await call("viewer_poll", cursor);
  if (answer.error) throw new Error(answer.error);  // the viewer asks again
  if (answer.closed && !session.closed && !session.ended) {
    session.ended = true;
    call("watch_live_state").then(now => {
      if (session.closed) return;
      const why = now.state === "ended" ? now.why : "";
      if (why) watchLiveFailed(session.bot, now);
      if (!session.started) closeViewer();
      toast(`The live game of ${session.bot} stopped by itself${why ? ": the reason is on its page" : ""}.`, true);
    });
  }
  return answer;
}

// ---------- the dialog ----------
function watchSeg(name, options, current) {
  return `<div class="seg" data-seg="${name}">${options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${String(v) === String(current)}">${label}</button>`).join("")}</div>`;
}
function watchRecordingLine(r) {
  const save = r.steps != null ? `${steps(r.steps)} steps` : esc(r.title || "A recorded game");
  const length = r.seconds >= 60 && r.seconds % 60 === 0 ? r.seconds / 60 + " min" : r.seconds + " s";
  return `<b>${esc(r.short || `${r.size}v${r.size}`)}</b> · ${save} · ${length} · ${ago(r.time)}`;
}
// Two rows of the dialog that change while it shows: the best plays, and the recorded games.
function watchPlaysHTML() {
  const { bot, plays } = WATCH.pick, busy = WATCH.finding[bot];
  if (busy) return `<div class="watch-run"><div class="bar"><span></span></div><div class="watch-head"><span>Playing 20 minutes and looking for the best moments. A minute or two; it goes on when you close this.</span><button type="button" class="btn small" data-act="watch-plays-stop">Stop</button></div></div>`;
  const itself = `<label class="watch-itself"><input type="checkbox" id="watch-itself"${WATCH.pick.itself ? " checked" : ""}> Also look by itself, every 3 hours while it trains and NitroLearn is open</label>`;
  if (!plays) return `<p class="muted">${esc(bot)} plays 20 minutes as fast as this PC can, and the best goals, saves and moves are picked out for you to watch, clip or send.</p>${itself}`;
  const from = `The best of the last day. Last looked ${ago(plays.time)}: ${Math.round(plays.minutes)} minutes of play at ${steps(plays.steps)} steps.`;
  const list = plays.there ? plays.plays : [];
  return `<p class="muted">${from}${plays.plays.length ? "" : " No goal, save or special move in it yet. Try again after more training."}</p>
    ${list.length ? `<ol class="watch-plays">${list.map((p, i) => `<li><button type="button" class="btn link" data-act="watch-play" data-n="${i}">${esc(p.name)}</button>${p.steps !== plays.steps ? ` <span class="muted">at ${steps(p.steps)} steps</span>` : ""}${p.new ? '<span class="tag">First time</span>' : ""}</li>`).join("")}</ol>` : ""}${itself}`;
}
function watchGamesHTML() {
  const { games, most } = WATCH.pick;
  if (!games.length) return "";
  const button = (act, r, icon, title, more = "") => `<button type="button" class="iconbtn" data-act="${act}" data-rec="${esc(r.id)}" title="${title}" aria-label="${title}"${more}>${icon}</button>`;
  return `<div class="watch-head"><h3>Recorded games</h3></div>
    <div class="watch-earlier">${games.map(r => `<div class="watch-rec"><span>${watchRecordingLine(r)}</span><span class="row">
      <button type="button" class="btn small" data-act="watch-recorded" data-rec="${esc(r.id)}">Watch</button>
      <button type="button" class="btn small" data-act="watch-share" data-rec="${esc(r.id)}" title="Save it as a page that plays in any browser, to send to someone">Send…</button>
      <button type="button" class="btn small" data-act="watch-keep" data-rec="${esc(r.id)}" aria-pressed="${!!r.kept}" title="${r.kept ? "Kept until you delete it. Press to let it go with the older ones" : "Keep it until you delete it"}">${r.kept ? "Kept" : "Keep"}</button>
      ${button("watch-delete", r, ICON.trash, "Delete this recording")}</span></div>`).join("")}</div>
    <p class="muted">The newest ${most} stay. Press Keep for one that must not go.</p>`;
}
function watchOrangeHTML(saves, choices) {
  const older = saves.slice(1), bot = WATCH.pick.bot;
  return `<select id="watch-orange" class="field"><option value="self">${esc(bot)} itself</option>
    ${older.length ? `<optgroup label="An earlier save of ${esc(bot)}">${older.map(s => `<option value="save:${s.steps}">${steps(s.steps)} steps, ${ago(s.time)}</option>`).join("")}</optgroup>` : ""}
    ${choices.bots.length ? `<optgroup label="Another of your bots">${choices.bots.map(b => `<option value="bot:${esc(b)}">${esc(b)}</option>`).join("")}</optgroup>` : ""}
    ${choices.others.length ? `<optgroup label="These cannot play it">${choices.others.map(o => `<option disabled>${esc(o.name)}: ${esc(o.why)}</option>`).join("")}</optgroup>` : ""}
    <option value="outside">A bot from RLBot, such as Nexto…</option></select>`;
}
async function watchModal() {
  const bot = S.bot, b = S.data;
  if (WATCH.job && WATCH.job.bot === bot && !WATCH.job.cancelled) return watchRecordingModal();
  const [recorded, choices] = await Promise.all([call("recordings", bot), call("watch_choices", bot)]);
  if (S.bot !== bot) return;
  if (recorded.error || choices.error) return toast(recorded.error ? recorded : choices, true);
  const sizes = b.sizes || [b.team_size || 1], saves = choices.saves || [];
  const outside = ((S.home && S.home.prefs) || {}).outside_bot || "";
  WATCH.pick = { bot, size: b.team_size || sizes[0], seconds: 60, against: "self", starts: choices.alone ? "own" : "match", outside,
    alone: choices.alone, itself: choices.plays_by_itself, games: recorded.recordings || [], plays: recorded.plays, most: recorded.most };
  modal(`<h2 class="display">Watch ${esc(b.name)} play</h2>
    <section class="watch-part watch-first">
      ${choices.alone ? `<p class="muted">${esc(b.name)} trains alone on the field, so it plays its training starts, without an opponent.</p>` : `<div class="watch-fields">
        <label><span class="cap">Against</span>${watchOrangeHTML(saves, choices)}</label>
        <div><span class="cap">Every point starts</span>${watchSeg("watch-starts", [["match", "From a kick-off"], ["own", "As in training"]], "match")}</div>
        ${sizes.length > 1 ? `<div><span class="cap">Game size</span>${watchSeg("watch-size", sizes.map(s => [s, s + "v" + s]), WATCH.pick.size)}</div>` : ""}</div>
      <div id="watch-outside"></div>`}
      <div class="watch-go"><button type="button" class="btn primary" data-act="watch-live">${ICON.play}Watch live</button>
        <span class="muted">Plays on and on; while the bot trains, each new save takes over.</span></div>
      <div class="watch-go"><button type="button" class="btn strong" data-act="watch-record">${WATCH_RECORD}Record a game</button>
        ${watchSeg("watch-length", WATCH_LENGTHS, WATCH.pick.seconds)}<span class="muted">Ready in seconds, with what each reward paid.</span></div>
      <p class="muted">Both play on the processor, so training may be slightly slower meanwhile.</p>
    </section>
    <section class="watch-part">
      <div class="watch-head"><h3>Best plays</h3><button type="button" class="btn strong" data-act="watch-plays">Find its best plays</button></div>
      <div id="watch-plays">${watchPlaysHTML()}</div>
    </section>
    <section class="watch-part" id="watch-games"${WATCH.pick.games.length ? "" : " hidden"}>${watchGamesHTML()}</section>
    <details class="watch-part"><summary>More: an older save, or a real player's game</summary>
      <div class="watch-fields"><label><span class="cap">Which save of ${esc(b.name)} plays</span><select id="watch-at" class="field">${saves.map((s, i) => `<option value="${i ? s.steps : ""}">${i ? "" : "Newest: "}${steps(s.steps)} steps, ${ago(s.time)}</option>`).join("")}</select></label></div>
      <div class="watch-head"><h3>What would its rewards pay a pro?</h3><button type="button" class="btn" data-act="watch-score">Choose a game…</button></div>
      <p class="muted">Pick a replay you converted (Replays) or a recording: its players are paid with ${esc(b.name)}'s rewards step by step, and the game opens here with the reward chart.</p>
      ${recorded.scored ? `<div class="watch-rec"><span>Last scored: ${esc(recorded.scored.title || "a real game")} · ${ago(recorded.scored.time)}</span><button type="button" class="btn small" data-act="watch-recorded" data-rec="scored">Watch</button></div>` : ""}
    </details>
    <div class="foot"><button type="button" class="btn" data-close="1">Close</button></div>`);
}
// The RLBot bot that drives Orange in a recorded game (`nitro watch --vs-bot`): RLBot's own start of it, and it
// talks to NitroLearn through a port on this PC only while the game plays.
function watchOutsideHTML() {
  const p = WATCH.pick;
  if (!p || p.against !== "outside") return "";
  return `<div class="watch-outside"><div class="row"><span class="mono grow" title="${esc(p.outside)}">${p.outside ? esc(p.outside) : "No bot chosen yet"}</span><button type="button" class="btn small" data-act="watch-outside-pick">${p.outside ? "Another bot…" : "Choose its folder…"}</button></div>
    <p class="muted">The folder with its bot.toml. It can be recorded, not watched live. Orange's numbers in the viewer are what ${esc(p.bot)} would have chosen there, not that bot's. It talks to NitroLearn on this PC only, while the game plays.</p></div>`;
}
function watchRecordingModal() {
  const job = WATCH.job;
  modal(`<h2 class="display">${job.open === "scored" ? "Scoring a game for" : "Recording"} ${esc(job.bot)}</h2>
    <div class="watch-run"><div class="bar"><span></span></div><div class="watch-head"><span>${esc(job.text)}</span><span class="mono" id="watch-took"></span></div></div>
    <div class="muted watch-note">It opens here by itself when it is ready. Hiding this box does not stop ${job.open === "scored" ? "it" : "the recording"}.</div>
    <div class="foot"><button type="button" class="btn" data-act="watch-cancel">${job.open === "scored" ? "Stop scoring" : "Stop the recording"}</button><button type="button" class="btn" data-close="1">Hide</button></div>`);
  watchTook();
}
function watchTook() {
  const el = $("#watch-took");
  if (el && WATCH.job) el.textContent = Math.round((Date.now() - WATCH.job.since) / 1000) + " s";
  return !!el;
}
// Follows the recording to its end: the game opens by itself when the box still shows, a hidden one says it
// is ready; a failure goes to the bot's page with its reason, as every job's does.
async function watchFollow(job) {
  for (;;) {
    await new Promise(r => setTimeout(r, 400));
    if (WATCH.job === job) watchTook();
    const out = await call("job", job.bot, "watch");
    if (out.state === "running") continue;
    const showing = WATCH.job === job && watchTook();
    if (WATCH.job === job) WATCH.job = null;
    if (job.cancelled) return;
    if (showing) closeModal();
    if (out.state === "failed") {
      S.failed = failure(job.bot, job.open === "scored" ? "Scoring the game" : "Recording a game", out);
      toast(S.failed.what + " did not work: the reason is on " + job.bot + "'s page.", true);
      if (S.view === "bot" && S.bot === job.bot) updateHead();
    } else if (out.state !== "done") toast(out.error ? out : `The recording of ${job.bot} did not finish.`, true);
    else if (showing) watchShow(job.bot, { id: job.open || "last" });
    else toast(job.open === "scored" ? `The scored game for ${job.bot} is ready: Watch it play, then More.`
      : `The recorded game of ${job.bot} is ready: Watch it play, then Recorded games.`);
    return;
  }
}

ACTIONS.watch = () => watchModal();
SEGS["watch-size"] = value => { WATCH.pick.size = Number(value); };
SEGS["watch-length"] = value => { WATCH.pick.seconds = Number(value); };
SEGS["watch-starts"] = value => { WATCH.pick.starts = value; };
ACTIONS["watch-outside-pick"] = async () => {
  const out = await call("choose_outside_bot");
  if (out.cancelled) return;
  if (out.error) return toast(out, true);
  WATCH.pick.outside = out.bot;
  if (S.home && S.home.prefs) S.home.prefs.outside_bot = out.bot;
  put($("#watch-outside"), watchOutsideHTML());
};
// A new try takes an earlier failure's lines off the bot's page.
function watchForgetFailure(bot) {
  if (S.failed && S.failed.bot === bot) { S.failed = null; updateHead(); }
}
// The game the dialog asks for, for a live or a recorded one.
function watchAsked() {
  const { size, starts, against, bot, outside } = WATCH.pick, at = ($("#watch-at") || {}).value || "", [kind, which] = against.split(":");
  return { size, kickoffs: starts === "match", at: at ? Number(at) : null, vs_bot: kind === "outside" ? outside : "",
    against: kind === "bot" ? against.slice(4) : kind === "save" ? bot : "", against_at: kind === "save" ? Number(which) : null };
}
ACTIONS["watch-live"] = () => { watchForgetFailure(WATCH.pick.bot); const asked = watchAsked(); watchShow(WATCH.pick.bot, { live: { ...asked, follow: !asked.at } }); };
ACTIONS["watch-play"] = el => { watchShow(WATCH.pick.bot, { id: "plays", play: Number(el.dataset.n) }); };
ACTIONS["watch-plays"] = async () => {
  const bot = WATCH.pick.bot;
  if (WATCH.finding[bot]) return;
  watchForgetFailure(bot);
  const out = await call("best_plays", bot);
  if (out.error) return toast(out, true);
  WATCH.finding[bot] = true;
  put($("#watch-plays"), watchPlaysHTML());
  watchFindPlays(bot);
};
ACTIONS["watch-plays-stop"] = async () => { const bot = WATCH.pick.bot; WATCH.finding[bot] = "stopped"; await call("stop_job", bot, "plays"); };
// Follows the search to its end, with the dialog open or not.
async function watchFindPlays(bot) {
  let out;
  do {
    await new Promise(r => setTimeout(r, 500));
    out = await call("job", bot, "plays");
  } while (out.state === "running");
  const stopped = WATCH.finding[bot] === "stopped", box = $("#watch-plays"), showing = box && WATCH.pick.bot === bot;
  delete WATCH.finding[bot];
  if (out.state === "failed") {
    S.failed = failure(bot, "Looking for best plays", out);
    toast(`Looking for ${bot}'s best plays did not work: the reason is on its page.`, true);
    if (S.view === "bot" && S.bot === bot) updateHead();
  }
  const now = await call("recordings", bot);
  if (showing) {
    WATCH.pick.plays = now.plays;
    put(box, watchPlaysHTML());
  } else if (!stopped && out.state === "done") toast(`${bot}'s best plays are ready: Watch it play, then Best plays.`);
}
// What is done to one recorded game, and the list as it is after it.
async function watchGames(method, el, ...args) {
  const bot = WATCH.pick.bot, out = await call(method, bot, el.dataset.rec, ...args);
  if (out.error) toast(out, true);
  const now = await call("recordings", bot), box = $("#watch-games");
  if (!box || WATCH.pick.bot !== bot || now.error) return;
  WATCH.pick.games = now.recordings;
  box.hidden = !now.recordings.length;
  put(box, watchGamesHTML());
}
ACTIONS["watch-keep"] = el => watchGames("keep_recording", el, el.getAttribute("aria-pressed") !== "true");
// The first press asks, in the button itself.
ACTIONS["watch-delete"] = el => {
  if (el.dataset.sure) return watchGames("delete_recording", el);
  el.dataset.sure = "1";
  el.className = "btn small danger";
  el.textContent = "Delete it?";
  setTimeout(() => { const box = $("#watch-games"); if (box && el.isConnected) { box.__html = null; put(box, watchGamesHTML()); } }, 4000);
};
ACTIONS["watch-share"] = async el => {
  const out = await call("share_recording", WATCH.pick.bot, el.dataset.rec);
  if (out.error) return toast(out, true);
  if (out.saved) toast(`Saved: ${out.saved}. It plays in any browser, also without NitroLearn.`);
};
// A search that starts by itself says so only when it has found something (the list is there when one looks).
setInterval(() => { if (((S.home && S.home.prefs) || {}).plays_by_itself?.length) call("plays_tick"); }, 5 * 60 * 1000);
document.addEventListener("change", async e => {
  if (e.target.id === "watch-itself") {
    const out = await call("plays_by_itself", WATCH.pick.bot, e.target.checked);
    if (out.error) return toast(out, true);
    WATCH.pick.itself = out.on;
    if (S.home) S.home.prefs = out.prefs;
    return;
  }
  if (e.target.id !== "watch-orange") return;
  WATCH.pick.against = e.target.value;
  $('[data-act="watch-live"]').disabled = e.target.value === "outside";
  put($("#watch-outside"), watchOutsideHTML());
});
ACTIONS["watch-recorded"] = el => { watchShow(WATCH.pick.bot, { id: el.dataset.rec }); };
ACTIONS["watch-record"] = async () => {
  const { bot, size, seconds, against, outside } = WATCH.pick, asked = watchAsked(), vs = asked.vs_bot;
  if (against === "outside" && !outside) return toast("Choose the RLBot bot's folder first.", true);
  const out = await call("watch_record", bot, { ...asked, seconds });
  if (out.error) return toast(out, true);
  watchForgetFailure(bot);
  const length = WATCH_LENGTHS.find(([s]) => s === seconds);
  const rival = vs ? vs.split(/[\\/]/).slice(-2, -1)[0] || "the RLBot bot" : asked.against_at ? `its save at ${steps(asked.against_at)} steps` : asked.against;
  const versus = rival ? `, against ${rival},` : "";
  WATCH.job = { bot, since: Date.now(), text: `A ${size}v${size} game of ${length ? length[1] : seconds + " s"}${versus} is being played and recorded.`, cancelled: false };
  watchRecordingModal();
  watchFollow(WATCH.job);
  return;
};
ACTIONS["watch-score"] = async () => {
  const bot = WATCH.pick.bot;
  const chosen = await call("choose_game");
  if (chosen.cancelled) return;
  if (chosen.error) return toast(chosen, true);
  const out = await call("watch_score", bot, chosen.game);
  if (out.error) return toast(out, true);
  watchForgetFailure(bot);
  const name = chosen.game.split(/[\\/]/).pop();
  WATCH.job = { bot, since: Date.now(), text: `${name} is being scored with ${bot}'s rewards.`, cancelled: false, open: "scored" };
  watchRecordingModal();
  watchFollow(WATCH.job);
  return;
};
ACTIONS["watch-cancel"] = async () => {
  const job = WATCH.job;
  if (job) { job.cancelled = true; await call("stop_job", job.bot, "watch"); toast("The recording was stopped."); }
  return closeModal();
};

// ---------- the search box's commands, where the page has one ----------
function watchCommands() {
  if (typeof COMMANDS === "undefined") return;
  const ready = () => S.view === "bot" && !!S.data && S.data.saves > 0;
  // "Watch it play" itself is the search's own entry.
  COMMANDS.push(
    { id: "watch-live", label: "Watch live", keywords: "watch live viewer game now", about: "its newest save plays on and on", when: ready, run: () => watchShow(S.bot, { live: { follow: true } }) },
    { id: "watch-last", label: "Watch the last recording", keywords: "watch recording recorded game last replay", about: "the bot's newest recorded game", when: ready, run: () => watchShow(S.bot, { id: "last" }) },
  );
}
// A list declared by a later part of this script cannot be read yet: then it is filled once the script has run.
try { watchCommands(); } catch (err) { queueMicrotask(watchCommands); }
