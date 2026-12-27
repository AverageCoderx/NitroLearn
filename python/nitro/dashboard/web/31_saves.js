// The Saves list beside the Overview's charts: every save, what was changed after it, going back to one,
// watching it, a match against it, keeping it with the person's own words on it, and the training set aside by
// going back. The Python side (dashboard/saves_tab.py) says what can be done and does it.
const SAVES_SHOWN = 6;  // rows before "Show all"
S.saves = null;  // {bot, key, data, all}

function saveDay(t) {
  if (!t) return "";
  const at = new Date(t * 1000), day = { month: "short", day: "numeric" };
  if (at.getFullYear() !== new Date().getFullYear()) day.year = "numeric";
  return `${at.toLocaleDateString("en-US", day)}, ${clock(at)}`;
}
function sizeText(bytes) {
  const b = Number(bytes || 0);
  return b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : b >= 1e6 ? Math.round(b / 1e6) + " MB" : Math.max(1, Math.round(b / 1e3)) + " KB";
}
function manySaves(n) { return `${whole(n)} ${n === 1 ? "save" : "saves"}`; }

// Asked for again when something it shows may have changed, and once a minute.
async function loadSaves() {
  const d = S.data;
  if (!d || !$("#ov-saves")) return;
  const jobs = Object.values((S.tools && S.tools.jobs) || {}).map(j => j.state).join();
  const ending = S.saves && S.saves.bot === d.name && S.saves.data && S.saves.data.ending;  // asked again until its program is gone
  const key = JSON.stringify([d.saves, d.newest_save, d.status, d.going_back, d.checking, d.exporting, waitingChanges(d), jobs, Math.floor(Date.now() / (ending ? 1000 : 60000))]);
  if (S.saves && S.saves.bot === d.name && S.saves.key === key) return fillSaves();
  const held = S.saves && S.saves.bot === d.name ? S.saves : { bot: d.name, data: null, all: false };
  S.saves = Object.assign(held, { key });
  fillSaves();
  const out = await call("bot_saves", d.name);
  if (S.saves !== held) return;
  held.data = out.error ? { failed: out } : out;
  fillSaves();
  if (out.ending) setTimeout(() => { if (S.saves === held) loadSaves(); }, 1100);
}
function fillSaves() {
  if (S.data && (!S.saves || S.saves.bot === S.data.name)) put($("#ov-saves"), savesHTML(S.saves && S.saves.data));  // else its page was left meanwhile
}

// Only the saves that will go are marked, and those kept for a reason of their own.
const SAVE_KEPT = { anchor: ["Anchor", "Never goes: its strength checks play against this save"] };
const SAVE_GOES = ["Goes in time", "Newer saves push it out. Press Keep to hold on to it"];
function strengthText(x) {
  if (!x) return "";
  return `Strength ${Math.round(x.rating)} <span class="muted">(${x.low == null ? "an anchor: others are rated against it" : `${Math.round(x.low)} to ${Math.round(x.high)}`})</span>`;
}
function saveRowHTML(s, off) {
  if (s.bad) return `<li class="sv-row" data-save="${s.steps}"><div class="sv-line"><b class="num" title="${whole(s.steps)} agent steps">${steps(s.steps)}</b><span>${esc(saveDay(s.made))}</span><span class="muted">${sizeText(s.bytes)}</span><span class="tag bad">Cannot be used</span></div><div class="sv-changed">Its file is damaged, as a power cut can leave it. Training carries on from the newest save that reads.</div></li>`;
  const tag = SAVE_KEPT[s.why] || (s.why || s.newest ? null : SAVE_GOES), yours = s.words != null, at = `data-steps="${s.steps}"`, going = S.data.status === "training";
  const here = s.newest ? `<span class="tag strong">${going ? "Newest" : "It is here"}</span>` : "";
  const mark = yours ? '<span class="tag hot" title="Stays until you say otherwise">Kept by you</span>' : tag ? `<span class="tag" title="${esc(tag[1])}">${tag[0]}</span>` : "";
  const acts = [
    s.newest ? "" : `<button type="button" class="btn small" data-act="save-back" ${at} ${off ? `disabled title="${esc(off)}"` : ""}>Go back to here</button>`,
    `<button type="button" class="btn small link" data-act="save-watch" ${at}>Watch</button>`,
    s.newest ? "" : `<button type="button" class="btn small link" data-act="save-test" ${at} title="Its newest save plays this one: which takes more of the goals?">Test it</button>`,
    s.why && !yours && s.why !== "milestone" ? "" : `<button type="button" class="btn small link" data-act="save-keep" ${at}>${yours ? "Change" : "Keep"}</button>`,
  ].join("");
  return `<li class="sv-row" data-save="${s.steps}">
    <div class="sv-line"><b class="num" title="${whole(s.steps)} agent steps">${steps(s.steps)}</b><span>${esc(saveDay(s.made))}</span><span class="muted">${sizeText(s.bytes)}</span>${here}${mark}</div>
    ${s.words ? `<div class="sv-words">${esc(s.words)}</div>` : ""}
    ${s.strength ? `<div class="sv-strength">${strengthText(s.strength)}</div>` : ""}
    ${s.changed.length ? `<div class="sv-changed">Changed after this save: ${esc(s.changed.join("; ").replaceAll(" -> ", " → "))}</div>` : ""}
    <div class="sv-acts">${acts}</div>
  </li>`;
}
function asideRowHTML(x, off) {
  return `<li class="sv-row" data-aside="${esc(x.id)}">
    <div class="sv-line"><b class="num">${steps(x.to)} to ${steps(x.from)}</b><span class="muted">${manySaves(x.saves)}, ${sizeText(x.bytes)}, set aside ${esc(saveDay(x.at))}</span></div>
    ${x.can ? "" : `<div class="sv-changed">${esc(x.why)}.</div>`}
    <div class="sv-acts"><button type="button" class="btn small" data-act="save-return" data-id="${esc(x.id)}" ${off || !x.can ? `disabled title="${esc(off || x.why)}"` : ""}>Put it back</button><button type="button" class="btn small link" data-act="aside-delete" data-id="${esc(x.id)}">Delete it for good</button></div>
  </li>`;
}
function savesHTML(d) {
  const head = count => `<div class="heading"><h2 class="display">Saves</h2>${count ? `<span class="muted" style="font-size:13px;">${count}</span>` : ""}</div>`;
  if (!d) return head("") + '<div class="empty">Reading its saves…</div>';
  if (d.failed) return head("") + troubleHTML(d.failed, { lead: "Its saves could not be listed.", bot: S.bot, key: "saves" });
  if (!d.saves.length && !d.set_aside.length) return head("") + `<div class="muted sv-note">No save yet: the first comes ${firstSaveMinutes()} into training. From the second on, you can go back to an earlier one here.</div>`;
  const shown = S.saves.all ? d.saves : d.saves.slice(0, SAVES_SHOWN), off = d.unfinished || (d.stoppable ? "" : d.blocked);
  const cut = d.unfinished ? `<div class="banner warn" role="alert" data-unfinished><div class="grow"><b>${esc(d.unfinished)}.</b> Nothing is lost. Finish it here, or start the bot: that finishes it first.</div><button type="button" class="btn small strong" data-act="saves-finish">Finish</button></div>` : "";
  const why = !d.unfinished && d.blocked && !d.stoppable && (d.saves.length > 1 || d.set_aside.length) ? `<div class="sv-note" data-blocked>${d.ending ? "It has just stopped. In a moment you can go back to a save here." : `You cannot go back to a save now: ${esc(d.blocked)}.`}</div>` : "";
  const more = d.saves.length > SAVES_SHOWN ? `<button type="button" class="btn small ghost" data-act="saves-all">${S.saves.all ? "Show the newest only" : `Show all ${d.saves.length}`}</button>` : "";
  const aside = d.set_aside.length ? `<div class="sv-aside"><div class="row"><h3 class="grow">Set aside</h3><button type="button" class="btn link" data-act="saves-folder">Open its folder</button></div>
    <div class="muted sv-note">Training you went back from: ${sizeText(d.aside_bytes)} in all. It plays no part until you put it back.</div>
    <ul class="sv-list ruled">${d.set_aside.map(x => asideRowHTML(x, off)).join("")}</ul></div>` : "";
  const stay = d.keep && d.saves.length ? `<div class="muted sv-note">The newest ${d.keep} stay${d.every ? `, and the first of every ${shortCount(d.every).replace("000M", "B")} steps` : ""}. Older ones go by themselves: press Keep on one you like.</div>` : "";
  return head(`${manySaves(d.saves.length)}, ${sizeText(d.total_bytes)}`) + cut + why
    + `<ul class="sv-list ruled">${shown.map(s => saveRowHTML(s, off)).join("")}</ul>${more}${stay}${aside}`;
}
function firstSaveMinutes() { const m = (S.data && S.data.checkpoint_minutes) || 15; return `${num(m)} ${m === 1 ? "minute" : "minutes"}`; }
ACTIONS["saves-all"] = () => { S.saves.all = !S.saves.all; fillSaves(); };
ACTIONS["saves-folder"] = async () => { const out = await call("open_folder", S.bot, "set-aside"); if (out.error) toast(out, true); };
// Every part of the page is of other training now: it is read anew, from the top, where the start button is.
async function savesMoved(bot, text) {
  S.saves = null;
  await loadHome();
  if (S.bot === bot) { await openBot(bot, "overview"); window.scrollTo(0, 0); }
  toast(text);
}
ACTIONS["saves-finish"] = async () => {
  const bot = S.bot, out = await call("finish_going_back", bot);
  if (out.error) { S.saves.key = ""; loadSaves(); return toast(out, true); }
  return savesMoved(bot, out.finished ? out.finished + "." : "Nothing was left to finish.");
};

// ---------- the two dialogs ----------
// Opens at once, since the save is read whole first (a big one takes some seconds).
async function saveDialog(title, args, body) {
  modal(`<h2 class="display">${title}</h2><div class="muted">Checking that the save can be read…</div>`);
  const open = $(".modal"), out = await call("go_back_plan", ...args);
  if ($(".modal") !== open || !open.isConnected) return;  // closed meanwhile
  if (out.error) open.innerHTML = `<h2 class="display">${title}</h2><div data-refused>${esc(tidy(out.error))}${detailsHTML(out.details, "save-dialog")}</div><div class="foot"><button type="button" class="btn" data-close="1">Close</button></div>`;
  else open.innerHTML = `<h2 class="display">${title}</h2>${body(out)}`;
  const first = open.querySelector("input:not([disabled]), button.primary:not([disabled]), button");
  if (first) first.focus();
}
function listed(lines, most = 12) {
  const rows = lines.slice(0, most).map(l => `<li>${esc(l)}</li>`).join("");
  return `<ul class="sv-diff">${rows}${lines.length > most ? `<li class="muted">and ${lines.length - most} more</li>` : ""}</ul>`;
}
// The question which settings to train with, when they differ (saved_settings.as_json).
function saveSettingsHTML(s) {
  const other = s.differences.filter(line => !s.speed.includes(line));
  if (!s.differences.length) return s.saved ? `<div class="muted">${esc(s.saved)}, so it trains on with today's settings.</div>` : "";
  const fits = off => /networks only fit that/.test(off) ? "Its brain was built differently then, and what that save learned fits only that brain" : off;
  const only = !!s.saved !== !!s.today;  // the one that is possible is chosen already
  const pick = (value, name, about, off) => `<label class="check sv-pick"><input type="radio" name="sv-settings" value="${value}" ${off ? "disabled" : only ? "checked" : ""}><span><b>${name}</b><br><span class="muted">${off ? `Not possible. ${esc(fits(off))}.` : about}</span></span></label>`;
  const undone = s.speed.length ? ` That also undoes your speed settings (${esc(s.speed.join("; "))}), so it may train slower.` : "";
  const notes = [
    s.newer.length ? `Newer than this save, so back to their standard value: ${s.newer.join(", ")}.` : "",
    s.gone.length ? `No longer in this version of NitroLearn, so left out: ${s.gone.join(", ")}.` : "",
    s.missing.length ? `Files they name that are not on this PC any more: ${s.missing.join(", ")}.` : "",
  ].filter(Boolean).map(n => ` ${esc(n)}`).join("");
  return `<div class="sv-ask" role="radiogroup" aria-label="Which settings it should train with"><h3>Which settings should it train with?</h3>
    ${pick("save", "The settings that save was made with", `Everything you changed since then is undone.${undone}${notes}`, s.saved)}
    ${pick("today", "Today's settings", "Your changes stay; only what it learned goes back.", s.today)}</div>
    <div><b>What you changed since that save</b>${listed([...other, ...s.speed])}</div>`;
}
ACTIONS["save-back"] = el => {
  const at = Number(el.dataset.steps);
  if (!S.saves || !S.saves.data || !S.saves.data.stoppable) return backDialog(at);
  return modal(`<h2 class="display">Go back to ${steps(at)} steps?</h2>
    <div><b>${esc(S.bot)}</b> is training. It saves and stops first; then you choose, and nothing is lost if you stay.</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Let it train</button><button type="button" class="btn primary" data-act="save-back-stop" data-steps="${at}">Save, stop and go on</button></div>`);
};
// Stops the bot, waits for its program to end, then asks as for a stopped bot.
ACTIONS["save-back-stop"] = async el => {
  const bot = S.bot, at = Number(el.dataset.steps), since = performance.now();
  modal(`<h2 class="display">Go back to ${steps(at)} steps?</h2><div role="status">Waiting for <b>${esc(bot)}</b> to save and stop. It ends the round of training it is in first, which can take a minute or two.</div><div class="foot"><button type="button" class="btn" data-close="1">Do not wait</button></div>`);
  const open = $(".modal");
  const out = await call("stop_to_go_back", bot, at);
  const still = () => $(".modal") === open && open.isConnected && S.bot === bot;
  if (out.error) { if (still()) closeModal(); return toast(out, true); }
  followState(bot);
  while (still()) {
    await lookAgain(since);
    const saves = await call("bot_saves", bot);
    if (!still()) return;
    if (saves.error) { closeModal(); return toast(saves, true); }
    if (!saves.blocked) { S.saves = { bot, key: "", data: saves, all: S.saves && S.saves.all }; fillSaves(); return backDialog(at); }
    if (!saves.stoppable && !saves.ending) { closeModal(); return toast(saves.blocked + ".", true); }
  }
};
function backDialog(at) {
  const bot = S.bot, name = esc(bot);
  return saveDialog(`Go back to ${steps(at)} steps?`, [bot, at], p => {
    const versions = p.lost_versions ? `<div>${whole(p.lost_versions)} of the past versions this save played against ${p.lost_versions === 1 ? "was" : "were"} dropped as it trained on, and ${p.lost_versions === 1 ? "is" : "are"} gone for good. It plays the ones left until it has made new ones.</div>` : "";
    const others = p.others.length ? `<div class="banner warn"><div class="grow">${esc(p.others.join(", "))} ${p.others.length === 1 ? "names" : "name"} one of the saves that go, and will not find it. Pick another save there, or put this training back before you start ${p.others.length === 1 ? "it" : "them"}.</div></div>` : "";
    const learned = p.saves ? `${steps(p.steps)} steps, ${manySaves(p.saves)}${p.exploiters ? `, ${p.exploiters} ${p.exploiters === 1 ? "exploiter" : "exploiters"}` : ""}` : `${steps(p.steps)} steps`;
    return `<div><b>${name}</b> carries on from its save of ${esc(saveDay(p.made))}. What it learned after that (${learned}) is set aside, not deleted: you can put it back from the Saves list.</div>
      ${saveSettingsHTML(p.settings)}${versions}${others}
      <div class="muted">This frees no disk space: ${sizeText(p.bytes)} stays in its set-aside folder.${p.wandb ? " On W&amp;B it goes on in a new run; the one so far stays there as it is." : ""}</div>
      <div id="sv-error"></div>
      <div class="foot"><button type="button" class="btn" data-close="1">Stay here</button><button type="button" class="btn primary" id="sv-go" data-act="save-back-go" data-steps="${at}" ${p.settings.differences.length && !p.settings.saved === !p.settings.today ? 'disabled title="Pick the settings first"' : ""}>Go back</button></div>`;
  });
}
ACTIONS["save-watch"] = el => withTools(() => watchSave(Number(el.dataset.steps)));
// The Watch dialog with this save chosen to record a game of (the live view plays the newest one).
async function watchSave(at) {
  await watchModal();
  const pick = $("#watch-at");
  if (!pick) return;
  if ([...pick.options].some(o => o.value === String(at))) pick.value = String(at);
  const part = pick.closest(".watch-part");
  part.open = true;
  part.scrollIntoView({ block: "nearest" });
  const go = $("[data-act=watch-record]");
  if (go) go.focus();
}
ACTIONS["save-test"] = el => testAgainst(Number(el.dataset.steps));
ACTIONS["save-keep"] = el => {
  const at = Number(el.dataset.steps), save = ((S.saves && S.saves.data && S.saves.data.saves) || []).find(s => s.steps === at);
  if (!save) return;
  const kept = save.words != null;
  modal(`<h2 class="display">${kept ? "This save is kept" : "Keep this save?"}</h2>
    <div>The save at ${steps(at)} steps, of ${esc(saveDay(save.made))}. Newer saves never push out one you keep.</div>
    <label><span class="cap">Why, in your own words (you can leave this empty)</span><input class="field" id="sv-words" type="text" maxlength="120" autocomplete="off" value="${esc(save.words || "")}" placeholder="before I taught it flicks"></label>
    <div class="foot">${kept ? `<button type="button" class="btn" data-act="save-unkeep" data-steps="${at}">Do not keep it</button>` : '<button type="button" class="btn" data-close="1">Cancel</button>'}<button type="button" class="btn primary" data-act="save-keep-go" data-steps="${at}">${kept ? "Save" : "Keep it"}</button></div>`);
  $("#sv-words").focus();
};
async function saveKept(at, words) {
  const out = await call("keep_save", S.bot, at, words);
  if (S.saves) S.saves.key = "";
  loadSaves();
  if (out.error) return toast(out, true);
  closeModal();
}
ACTIONS["save-keep-go"] = el => saveKept(Number(el.dataset.steps), $("#sv-words").value);
ACTIONS["save-unkeep"] = el => saveKept(Number(el.dataset.steps), null);
document.addEventListener("keydown", e => { if (e.key === "Enter" && e.target.id === "sv-words") { e.preventDefault(); $("[data-act=save-keep-go]").click(); } });
ACTIONS["aside-delete"] = el => {
  const x = ((S.saves && S.saves.data && S.saves.data.set_aside) || []).find(a => a.id === el.dataset.id);
  if (!x) return;
  modal(`<h2 class="display">Delete this training for good?</h2>
    <div>What <b>${esc(S.bot)}</b> learned from ${steps(x.to)} to ${steps(x.from)} steps, set aside ${esc(saveDay(x.at))}: ${manySaves(x.saves)}, ${sizeText(x.bytes)}. The bot itself is not touched. This cannot be undone.</div>
    <div id="sv-error"></div>
    <div class="foot"><button type="button" class="btn" data-close="1">Leave it</button><button type="button" class="btn danger" data-act="aside-delete-go" data-id="${esc(x.id)}">Delete it for good</button></div>`);
};
ACTIONS["aside-delete-go"] = async el => {
  const out = await call("delete_set_aside", S.bot, el.dataset.id);
  if (out.error) return saveRefused(el, "Delete it for good", out.error);
  closeModal();
  if (S.saves) S.saves.key = "";
  loadSaves();
  toast(`Deleted: ${sizeText(out.bytes)} of disk space is free again.`);
};
on("change", el => {
  if (el.name !== "sv-settings") return SKIP;
  const go = $("#sv-go");
  go.disabled = false; go.removeAttribute("title");
});
// Said in the dialog, or as a toast when it was closed meanwhile; the list may have something to finish now.
function saveRefused(button, label, why) {
  button.textContent = label;
  if (S.saves) S.saves.key = "";
  loadSaves();
  return button.isConnected ? put($("#sv-error"), `<span class="err" role="alert">${esc(why)}.</span>`) : toast(why + ".", true);
}
ACTIONS["save-back-go"] = async el => {
  const bot = S.bot, at = Number(el.dataset.steps), picked = $("input[name=sv-settings]:checked");
  el.textContent = "Going back…";  // the rows of a long bot's charts take a moment to move
  const out = await call("go_back", bot, at, picked ? picked.value : "");
  if (out.error) return saveRefused(el, "Go back", out.error);
  closeModal();
  await savesMoved(bot, `${bot} is back at ${steps(out.steps)} steps. Press ${startWord({ start_word: "Carry on training" })} to train from there.`);
};
ACTIONS["save-return"] = el => {
  const bot = S.bot, id = el.dataset.id;
  return saveDialog("Put this training back?", [bot, 0, id], p => {
    const since = p.since || p.since_saves
      ? `<div>What it trained since you went back (${steps(p.since)} steps, ${manySaves(p.since_saves)}, and the ratings made since) is set aside in its place, so you can swap back the same way.</div>`
      : `<div>It has trained nothing since you went back, so nothing else moves.</div>`;
    return `<div><b>${esc(bot)}</b> goes on from ${steps(p.from)} steps${p.deleted.length ? "" : `, where it was before you went back to ${steps(p.to)}`}: its ${manySaves(p.saves)} after ${steps(p.to)}, charts, ratings and past versions come back.</div>${since}
      ${p.deleted.length ? `<div class="banner warn"><div class="grow">Not in its set-aside folder any more, so not coming back: ${esc(p.deleted.join(", "))}.</div></div>` : ""}
      ${p.settings_change ? `<div>Its settings from then come back too, in place of today's.${p.settings_kept ? " Today's file is kept in the set-aside folder." : ""}</div>` : ""}
      ${p.wandb ? '<div class="muted">On W&amp;B it goes on in the run it had then.</div>' : ""}
      <div id="sv-error"></div>
      <div class="foot"><button type="button" class="btn" data-close="1">Leave it</button><button type="button" class="btn primary" data-act="save-return-go" data-id="${esc(id)}">Put it back</button></div>`;
  });
};
ACTIONS["save-return-go"] = async el => {
  const bot = S.bot;
  el.textContent = "Putting it back…";
  const out = await call("put_training_back", bot, el.dataset.id);
  if (out.error) return saveRefused(el, "Put it back", out.error);
  closeModal();
  await savesMoved(bot, `${bot} is at ${steps(out.steps)} steps again.${out.since ? " What it trained since is set aside." : ""}${out.left ? ` The files you put in its set-aside folder are still there: ${out.left}` : ""}`);
};
// From the tools and the search box: the Overview, scrolled to the list.
async function openSaves() {
  if (S.tab !== "overview") { S.tab = "overview"; renderBot(); renderPending(); }
  await loadSaves();
  const box = $("#ov-saves"), band = $("#band");
  if (box) window.scrollBy(0, box.getBoundingClientRect().top - (band ? band.getBoundingClientRect().bottom : 0) - 12);
}
