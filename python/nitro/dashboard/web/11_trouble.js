// A problem as every part of the page shows it: a plain sentence, the buttons that put it right, and the
// technical text behind a shut "Show details". Python sends { error or why, details, actions } (each action
// { do, label, ... }); a banner (troubleHTML), a toast (toast(problem, true)) and a list row draw the same three.

// ---------- drawing ----------
// Which "Show details" are open, by key, so that a redraw does not shut them.
const DETAILS_OPEN = {};
function detailsHTML(text, key) {
  if (!text) return "";
  key = key || String(text).slice(0, 80);
  return `<details class="tech" data-tech="${esc(key)}" ${DETAILS_OPEN[key] ? "open" : ""}><summary class="more">Show details</summary><pre class="mono">${esc(text)}</pre></details>`;
}
document.addEventListener("click", e => {
  const box = e.target.closest("details[data-tech] > summary"), key = box && box.parentElement.dataset.tech;
  if (key) { if (box.parentElement.open) delete DETAILS_OPEN[key]; else DETAILS_OPEN[key] = true; }  // it opens or shuts after this
}, true);
// The buttons of a problem's actions; one this page does not know is left out.
function actionsHTML(actions, bot) {
  return (actions || []).filter(a => a && DO[a.do]).map((a, i) => a.do === "get_arena" ? `<span class="arena-get" data-look="${i ? "" : " strong"}" data-for="${esc(JSON.stringify(bot && !a.bot ? { ...a, bot } : a))}">${arenaGetHTML(JSON.stringify(bot && !a.bot ? { ...a, bot } : a), i ? "" : " strong")}</span>` : `<button type="button" class="btn small${i ? "" : " strong"}" data-act="do" data-do="${esc(JSON.stringify(bot && !a.bot ? { ...a, bot } : a))}">${esc(a.label || "Fix it")}</button>`).join("");
}
// The arena files' button shows how the download goes, wherever it is: S.arena is { busy } or { failed }.
function arenaGetHTML(action, look) {
  const a = S.arena || {};
  if (a.busy) return `<button type="button" class="btn small${look}" disabled>Getting the arena files…</button><span class="watch-run"><span class="bar" role="progressbar" aria-label="Getting the arena files"><span></span></span></span>`;
  const button = `<button type="button" class="btn small${look}" data-act="do" data-do="${esc(action)}">${a.failed ? "Try again" : "Get the arena files"}</button>`;
  return a.failed ? `<span class="err arena-failed" role="alert">${esc(tidy(troubleSays(a.failed)))}</span>${detailsHTML(a.failed.details, "arena")}${button}` : button;
}
function showArena(state) {
  S.arena = state;
  document.querySelectorAll(".arena-get").forEach(el => { el.innerHTML = arenaGetHTML(el.dataset.for, el.dataset.look); });
  if (S.view === "bot") updateHead();
}
// The internet gave no answer: what was pressed is worth pressing again. `run` as the button of its message.
function offline(p) { return /answer from the internet|internet connection|secure connection/i.test(troubleSays(p)); }
function againButton(p, run) { return offline(p) && !(p.actions || []).some(a => a && DO[a.do]) ? { label: "Try again", run } : undefined; }
function troubleSays(p) { return typeof p === "string" ? p : (p && (p.why || p.error)) || ""; }
// A red banner. `lead`: words in bold before the sentence; `bot`: whom its buttons are about; `more`: the
// caller's own buttons (HTML), after the problem's; `attrs`: for the banner's element; `key`: its details'.
function troubleHTML(p, { lead = "", bot = "", more = "", attrs = "", key = "", look = "bad" } = {}) {
  if (typeof p === "string") p = { why: p };
  const said = troubleSays(p), buttons = actionsHTML(p.actions, bot) + more;
  return `<div class="banner ${look} trouble" role="alert" ${attrs}><div class="grow">${lead ? `<b>${esc(lead)}</b> ` : ""}<span class="said">${esc(said ? tidy(said) : "")}</span>${detailsHTML(p.details, key)}</div>${buttons ? `<div class="acts">${buttons}</div>` : ""}</div>`;
}

// The problems of a whole page (its settings together), a line each; `paths`: the setting each is about ("" for
// none), which a button opens.
function problemListHTML(lines, paths) {
  const row = (line, i) => `<div>${esc(tidy(line))}${paths && paths[i] ? ` <button type="button" class="btn link" data-act="do" data-do="${esc(JSON.stringify({ do: "open_setting", bot: S.bot, path: paths[i] }))}">Show the setting</button>` : ""}</div>`;
  return `<div class="banner bad trouble" role="alert"><div class="grow">${lines.map(row).join("")}</div></div>`;
}

// ---------- the buttons ----------
// Asks before `run`: a dialog with `text` and a button named `go`.
function askFirst(title, text, go, run) {
  modal(`<h2 class="display">${esc(title)}</h2><div>${esc(text)}</div><div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" data-act="ask-go">${esc(go)}</button></div>`);
  S.asked = run;
}
ACTIONS["ask-go"] = () => { const run = S.asked; S.asked = null; closeModal(); return run && run(); };
// Runs `then` with the first element `find` names, once it is on the page (a page that loads draws it late).
async function whenThere(find, then) {
  for (let i = 0; i < 40; i++) { const el = $(find); if (el) return then(el); await new Promise(r => setTimeout(r, 100)); }
}
function goToPart(view, find) {
  closeModal(); goTo(view);
  return whenThere(find, el => el.scrollIntoView({ block: "start" }));
}
// The page of `bot`, on `tab` when given (it stays as it is when it is open already).
async function toBot(bot, tab) {
  closeModal();
  if (!(S.view === "bot" && S.bot === bot && S.data)) await openBot(bot, tab);
  else if (tab && S.tab !== tab) showTab(tab);
  return S.view === "bot" && S.bot === bot && !!S.data;
}
// Asks Python every second how a job without a page of its own goes, until it has ended.
async function untilEnded(ask) {
  for (let missed = 0; missed < 5;) {
    await new Promise(r => setTimeout(r, 1000));
    const out = await ask();
    if (out.state === "done" || out.state === "failed" || out.state === "none") return out;
    missed = out.state === "running" ? 0 : missed + 1;
  }
  return { state: "failed", why: "NitroLearn did not hear how it ended. Try again." };
}
// After a repair: what it was about goes from the page, and training can go on from the message.
async function botFixed(bot, said) {
  if (S.failed && S.failed.bot === bot) S.failed = null;
  await loadHome();
  if (S.view === "bot" && S.bot === bot) { await refreshBot(); updateHead(); } else render();
  const b = homeBot(bot);
  if (said) toast(said, false, b && b.status === "stopped" ? { label: b.saves ? "Carry on training" : "Start training", run: () => DO.carry_on({ bot }) } : undefined, true);
}
// A setting of the bot, opened where it is changed: some have a tab of their own.
async function showSettingOf(bot, path) {
  const own = [["rewards", "rewards"], ["lessons", "lessons"], ["state_setters", "starts"]].find(([start]) => path.startsWith(start));
  if (await toBot(bot, own ? own[1] : "") && !own) openSetting(path);
}
// What each action does, given the action itself (SHAPE: { do, label, bot, path, value, ... }).
const DO = {
  get_arena: async a => {
    if (S.arena && S.arena.busy) return;
    showArena({ busy: true });
    const bot = S.view === "bot" && a && a.bot;  // into the folder that bot looks in, else NitroLearn's own
    let end = await (bot ? call("get_arena_files", bot) : call("get_arena_files"));
    if (!end.error) end = await untilEnded(() => call("arena_state"));
    const failed = end.error || end.state !== "done" ? (troubleSays(end) ? end : { why: "The arena files could not be downloaded. Try again." }) : null;
    showArena(failed ? { failed } : null);
    if (failed) return $(".arena-get") ? undefined : toast({ ...failed, actions: [{ do: "get_arena", label: "Try again" }] }, true);
    toast("The arena files are here.");
    if (S.failed && (S.failed.actions || []).some(x => x.do === "get_arena")) { S.failed = null; updateHead(); }
    if (S.view === "doctor") return ACTIONS["doctor-run"]();
    if (S.view === "resources") return loadDataset();
  },
  repair: a => askFirst(a.part === "rust" ? "Add the build tools?" : "Repair NitroLearn?", `NitroLearn closes, ${a.part === "rust" ? "adds what building needs (a big download, it can take a while)" : "repairs itself"} and opens again. Your bots stay.`, a.label || "Repair NitroLearn", async () => {
    const out = await call("repair", a.part || "");
    if (out.error) return toast(out, true);
    toast("NitroLearn closes now and opens again when it is done.");
  }),
  check_pc: () => { closeModal(); goTo("doctor"); if (S.doctor && !S.doctor.running) return ACTIONS["doctor-run"](); },
  carry_on: async a => { if (await toBot(a.bot)) return ACTIONS.start(); },
  open_setting: a => showSettingOf(a.bot, a.path),
  open_wish: async a => { if (await toBot(a.bot)) { S.want = a.wish; showSetPage("~want"); } },
  set_setting: async a => {
    const out = await call("stage", a.bot, a.path, a.value);
    if (out.error) return toast(out, true);
    if (!await toBot(a.bot, "settings")) return;
    await refreshBot();
    openSetting(a.path);
    toast("The change is waiting. Press Apply to keep it.");
  },
  set_aside_saves: a => askFirst(`Start ${a.bot} from the beginning?`, `${a.bot}'s saves cannot be used, so it starts from the beginning. They are not deleted: they are kept in its folder. Its settings and rewards stay as they are.`, "Set the saves aside", async () => {
    const out = await call("set_aside_saves", a.bot);
    if (out.error) return toast(out, true);
    await botFixed(a.bot, "");
    toast(`The old saves are kept in ${out.kept}. ${a.bot} can start again.`, false, { label: "Start training", run: () => DO.carry_on(a) });
  }),
  repair_settings: async a => { const out = await call("repair_settings", a.bot); return out.error ? toast(out, true) : botFixed(a.bot, `The settings file of ${a.bot} is repaired. A copy of the old one is kept in its folder.`); },
  last_settings: a => askFirst("Go back to the settings that last worked?", `${a.bot} gets the settings of its last save. Its saves stay as they are. If it has a settings file now, a copy of that is kept in its folder.`, "Go back", async () => {
    const out = await call("last_settings", a.bot);
    return out.error ? toast(out, true) : botFixed(a.bot, `${a.bot} has the settings that last worked${out.from ? ` (${out.from})` : ""}.`);
  }),
  // One mistake in the settings file (its place, and how: fixing.HOW), or a missing file, or the bot's own notes.
  mend_setting: async a => { const out = await call("mend_setting", a.bot, a.path, a.how); return out.error ? toast(out, true) : botFixed(a.bot, "That mistake is put right. A copy of the old settings file is kept in its folder."); },
  starter_settings: async a => { const out = await call("starter_settings", a.bot); return out.error ? toast(out, true) : botFixed(a.bot, `${a.bot} has a settings file again, as its starter has it.`); },
  repair_bot: async a => { const out = await call("repair_bot", a.bot); return out.error ? toast(out, true) : botFixed(a.bot, `${a.bot} is repaired. The damaged file is kept in its folder.`); },
  open_storage: async () => { const out = await call("open_storage"); if (out.error) toast(out, true); },
  choose_rlbot: () => ACTIONS["rlbot-choose-close"](),
  put_back: a => askFirst("Put the settings back?", `Some settings cannot change once a bot has a save. ${a.bot} gets back the values it was saved with; everything else stays as it is.`, "Put them back", async () => {
    const out = await call("put_back", a.bot);
    return out.error ? toast(out, true) : botFixed(a.bot, (out.restored || []).length ? `Put back: ${out.restored.join(", ")}.` : "The settings are put back.");
  }),
  open_settings_file: async a => { const out = await call("open_settings", a.bot); if (out.error) toast(out, true); },
  open_bot_folder: async a => { const out = await call("open_folder", a.bot); if (out.error) toast(out, true); },
  install_rlbot: () => { rlbotModal(); return ACTIONS["rlbot-install"](); },
  update: () => { const go = goToPart("prefs", "#update"); const u = S.upd; if (!u || !["checking", "running"].includes(u.phase)) ACTIONS["upd-check"](); return go; },
  finish_update: () => S.upd ? ACTIONS["upd-restart"]() : DO.update(),
  open_ladder: () => { closeModal(); goTo("ladder"); },
  resources: () => { closeModal(); goTo("resources"); },
  converted_replays: () => goToPart("resources", "#convert"),
  download_replays: () => goToPart("resources", "#dataset"),
  convert_folder: async a => {
    const out = await call("convert_start", [a.folder]);
    if (out.error) return toast(out, true);
    S.conv = null;
    toast("Converting the replays of that folder.");
    return DO.converted_replays();
  },
  check_specialist: async a => {
    const out = await call("check_specialist", a.name);
    if (out.error) return toast(out, true);
    toast(`Checking the specialist ${a.name}. This takes a minute or two…`);
    const end = await untilEnded(() => call("specialist_check_state", a.name));
    if (end.state !== "done") return toast(end.why ? end : { error: `The check of ${a.name} did not finish. Try again.` }, true);
    toast(`The specialist ${a.name} is checked.`);
    if (S.view === "bot" && S.tab === "lessons") { S.ls = null; renderTab(); }
  },
  new_ladder: () => askFirst("Start a new ladder?", "The damaged results are not deleted: they are kept beside it, in your bots folder. The ratings begin anew.", "Start a new ladder", async () => {
    const out = await call("new_ladder");
    if (out.error) return toast(out, true);
    toast("A new ladder begins. Press Play everyone.");
    if (S.view === "ladder") render();
  }),
  report: () => goToPart("help", '[data-act="help-report"]'),
  wandb_login: () => ACTIONS["wb-login"](),
  open_url: async a => { const out = await call("open_url", a.url); if (out.error) toast(out, true); },
};
ACTIONS.do = t => { const a = JSON.parse(t.dataset.do), run = DO[a.do]; return run && run(a); };
