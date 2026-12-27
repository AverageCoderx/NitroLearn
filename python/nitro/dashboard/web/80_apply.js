// Changes wait until Apply: the pending-changes bar, the Apply dialog, and staging one setting's change.
function changeLines() {
  const p = S.view === "bot" && S.data ? S.data.pending || {} : {};
  const lines = Object.keys(p).map(k => { const item = settingItem(k); const words = v => (item ? showValue(item, v) : show(v)) || "not set"; return { path: k, text: words(p[k]), old: item ? words(item.value) : "" }; });
  ((S.view === "bot" && S.data && S.data.reward_changes) || []).forEach(line => lines.push({ path: "", text: namedLine(line) }));
  ((S.view === "bot" && S.data && S.data.start_changes) || []).forEach(line => lines.push({ path: "", text: namedLine(line, true), start: true }));
  ((S.view === "bot" && S.data && S.data.lesson_changes) || []).forEach(line => lines.push({ path: "", text: line, lesson: true }));
  return lines;
}
// "mawkzy: added, ..." with the reward's or start's name as its card has it.
function namedLine(line, start) {
  const at = line.indexOf(":"), name = line.slice(0, at), k = start && ((S.startTitles || {})[name]);
  return at > 0 && /^\w+$/.test(name) ? (k || wordsOf(name)) + line.slice(at) : line;
}
// A changed setting by its plain title, as the Settings tab names it.
function changeName(path) { const item = settingItem(path); return item ? settingName(item) : path; }
function changeKind(l) { return l.start ? "Start" : l.lesson ? "Lesson" : "Reward"; }
// A changed setting in the lists: its name, then the value it has and the one it gets.
function changeSettingHTML(l) { return `<span class="p"><b>${esc(changeName(l.path))}</b><span class="mono k codename">${esc(l.path)}</span></span><span class="mono v">${l.old ? `<span class="old">${esc(l.old)}</span> → ` : ""}<b>${esc(l.text)}</b></span>`; }
// The values shown in red on their rows, which no Apply takes: "" without any.
function refusedHTML() {
  const paths = S.view === "bot" && S.data ? Object.keys(S.errors).filter(settingItem) : [];
  if (!paths.length) return "";
  const each = paths.map(path => {
    const item = settingItem(path), typed = S.typed[path];
    return `<button type="button" class="more" data-openset="${esc(path)}">${esc(settingName(item))}</button>: you typed ${esc(showValue(item, typed) || "nothing")}, it stays ${esc(showValue(item, valueOf(item)) || "not set")}`;
  });
  return `<div class="refused">${paths.length === 1 ? "1 value was not accepted and is left out" : `${paths.length} values were not accepted and are left out`}: ${each.join("; ")}.</div>`;
}
// What waits, in a few words: the changed settings by name, then the rewards, starts and lessons by count.
function changeWords(lines) {
  const names = lines.filter(l => l.path).map(l => changeName(l.path));
  const rewards = lines.filter(l => !l.path && !l.start && !l.lesson).length, starts = lines.filter(l => l.start).length, lessons = lines.filter(l => l.lesson).length;
  const shown = names.slice(0, 3);
  if (names.length > 3) shown.push(`${names.length - 3} more ${names.length - 3 === 1 ? "setting" : "settings"}`);
  if (rewards) shown.push(`${rewards} reward ${rewards === 1 ? "change" : "changes"}`);
  if (starts) shown.push(`${starts} start ${starts === 1 ? "change" : "changes"}`);
  if (lessons) shown.push(`${lessons} lesson ${lessons === 1 ? "change" : "changes"}`);
  return shown.join(" · ");
}
function renderPending() {
  const box = $("#pending");
  const lines = changeLines();
  const refused = refusedHTML();
  box.hidden = lines.length === 0 && !refused;
  document.body.classList.toggle("has-pending", !box.hidden);  // the toasts move up, off its buttons
  if (box.hidden) return;
  if (!lines.length) return put(box, `<div class="row">${refused}<button type="button" class="btn small" data-act="forget-refused">Clear</button></div>`);
  const running = S.data.status === "training" || S.data.status === "copying";
  const row = l => l.path
    ? `<div class="change">${changeSettingHTML(l)}<button type="button" class="iconbtn" data-undo="${esc(l.path)}" title="Undo this change" aria-label="Undo ${esc(changeName(l.path))}">${ICON.reset}</button></div>`
    : `<div class="change"><span class="words"><b>${changeKind(l)}</b> · ${esc(l.text)}</span><button type="button" class="btn small link" data-tab="${l.start ? "starts" : l.lesson ? "lessons" : "rewards"}">${l.start ? "Practice, Starts" : l.lesson ? "Lessons tab" : "Rewards tab"}</button></div>`;
  put(box, `<div class="row"><b class="display count">${lines.length} ${lines.length === 1 ? "change" : "changes"} waiting</b><span class="what cap" title="${running ? "Apply saves the bot, then carries on training with them (it takes about as long as a save)." : "Apply writes them into the bot's settings; they are used from its next start."}">${esc(changeWords(lines))}</span>
    <button type="button" class="btn small ghost" data-act="review" aria-expanded="${!!S.showChanges}">${S.showChanges ? "Hide the list" : "Review"}</button><button type="button" class="btn small" data-act="discard">Discard</button><button type="button" class="btn primary" data-act="apply" title="Ctrl+S">${running ? "Apply and restart" : "Apply"}</button></div>${refused}
    ${S.showChanges ? `<div class="list">${lines.map(row).join("")}</div>` : ""}`);
}

// A bot that trains but has no save yet can still get another brain or other eyes: from the start.
function applyBeginsAnew(lines) {
  const b = S.data;
  return b.status === "training" && !b.saves && lines.some(l => l.path && (settingItem(l.path) || {}).applies === "saves");
}
// `start`: Start was pressed with changes waiting, so it starts once they are written.
function applyModal(start = false) {
  const lines = changeLines();
  const running = S.data.status === "training" || S.data.status === "copying";
  const problems = S.rw && S.rw.bot === S.bot && (S.rw.rewards || []).some(e => (e.problems || []).length);
  modal(`<h2 class="display">Apply ${lines.length} ${lines.length === 1 ? "change" : "changes"}?</h2>
    <div>${start ? `${lines.length === 1 ? "It is" : "They are"} written into ${esc(S.data.name)}'s settings, then it trains with ${lines.length === 1 ? "it" : "them"}.` : applyBeginsAnew(lines) ? `<b>${esc(S.data.name)} is training.</b> It will stop and start again with the changes.` : running ? `<b>${esc(S.data.name)} is training.</b> It will save, stop and start again with the changes. Nothing it learned is lost.` : `They are written into ${esc(S.data.name)}'s settings and used from its next start.`}</div>
    ${problems ? '<div class="banner bad">A reward still has a problem (marked in red in the Rewards tab): Apply will refuse until it is fixed.</div>' : ""}
    ${!start && applyBeginsAnew(lines) ? `<div class="banner warn" data-anew><span>This changes what ${esc(S.data.name)}'s network is. It has no save yet, so it <b>begins again from the start</b> with the change${S.data.agent_steps ? `; its ${steps(S.data.agent_steps)} steps so far do not count` : ""}.</span></div>` : ""}
    ${refusedHTML()}
    <div class="apply-list">${lines.map(l => `<div>${l.path ? changeSettingHTML(l) + cautionHTML(l.path) : `<span class="words"><b>${changeKind(l)}</b> · ${esc(l.text)}</span>`}</div>`).join("")}</div>
    ${lines.length > 5 ? '<div class="muted small">With many changes at once you cannot tell later which one helped. Settings, Changes you made takes them back.</div>' : ""}
    <div class="foot"><button type="button" class="btn" data-close="1">Not yet</button><button type="button" class="btn primary" data-act="apply-go" ${start ? 'data-start="1"' : ""}>${start ? "Apply and start" : running ? "Apply and restart" : "Apply"}</button></div>`);
}

// ---------- actions ----------
// What else shows a setting's change: the cards that lead a group, the Replays in training tab, the group list.
function stagedElsewhere(path) {
  if (path.startsWith("start_from.")) renderTransfer();
  if (path.startsWith("pretrain.") || path === "env.obs_team_size") renderCopySetup();
  if (path.startsWith("replay_mix.")) replayStaged();
  if (path === "env.tick_skip") keepFocus(() => rerenderSetting("ppo.discount_half_life"));  // its gamma
  updateSettingsNav(); renderPending(); updateTabs(); updateHead();
}
// The changes still being checked: Apply and Discard wait for them, so that their lists miss none.
const CHECKING = new Set();
function checking(work) { CHECKING.add(work); return work.finally(() => CHECKING.delete(work)); }
async function allChecked() {
  while (CHECKING.size) { await Promise.allSettled(CHECKING); await new Promise(done => setTimeout(done)); }  // one can start another
}
function stage(path, value) { return checking(stageNow(path, value)); }
function unstage(path) { return checking(unstageNow(path)); }
async function stageNow(path, value) {
  const bot = S.bot, epoch = S.discards;
  const out = await call("stage", bot, path, value);
  if (S.bot !== bot || S.discards !== epoch) return;  // another bot, or Discard pressed meanwhile
  S.also = { ...(S.also || {}), [path]: out.error && Object.keys(out.also || {}).length ? out.also : null };
  if (out.error) { S.errors[path] = out.error; S.typed[path] = value; } else { delete S.errors[path]; delete S.typed[path]; }
  if (out.pending) S.data.pending = out.pending;
  if (!out.error) S.data.cautions = out.cautions || {};
  rerenderSetting(path); redrawSetPage("~want");
  stagedElsewhere(path);
}

// The refused change to `path` with the settings it needs, all at once.
async function stageTogether(path) {
  const bot = S.bot, also = (S.also || {})[path] || {}, epoch = S.discards;
  const out = await checking(call("stage_together", bot, { ...also, [path]: S.typed[path] }));
  if (S.bot !== bot || S.discards !== epoch) return;
  if (out.error) { S.errors[path] = out.error; S.also[path] = null; return rerenderSetting(path); }
  S.data.pending = out.pending; S.data.cautions = out.cautions || {};
  for (const p of [path, ...Object.keys(also)]) { delete S.errors[p]; delete S.typed[p]; stagedElsewhere(p); }
  if (S.view === "bot" && S.tab === "settings") keepFocus(renderSettingsParts);
}

async function unstageNow(path) {
  const bot = S.bot, out = await call("unstage", bot, path);
  if (S.bot !== bot || !S.data) return;  // another page meanwhile
  if (out.error) return toast(out, true);
  S.data.pending = out.pending || {}; S.data.cautions = out.cautions || {}; delete S.errors[path]; delete S.typed[path];
  rerenderSetting(path); redrawSetPage("~want");
  stagedElsewhere(path);
}

ACTIONS.review = async () => { S.showChanges = !S.showChanges; return renderPending(); };
// Discard asks first, listing what goes: nothing waiting can be got back afterwards.
function discardModal() {
  const lines = changeLines();
  modal(`<h2 class="display">Discard ${lines.length} ${lines.length === 1 ? "change" : "changes"}?</h2>
    <div>${lines.length === 1 ? "This change is" : "These changes are"} thrown away and ${esc(S.data.name)} stays as it is. This cannot be undone.</div>
    <div class="apply-list">${lines.map(l => `<div>${l.path ? changeSettingHTML(l) : `<span class="words"><b>${changeKind(l)}</b> · ${esc(l.text)}</span>`}</div>`).join("")}</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Keep them</button><button type="button" class="btn danger" data-act="discard-go">Discard ${lines.length === 1 ? "it" : "them"}</button></div>`);
}
// Shows a dialog over the waiting changes, once every one typed is checked and if any is left.
async function overChanges(dialog) {
  const bot = S.bot;
  await allChecked();
  if (S.view === "bot" && S.bot === bot && S.data && changeLines().length) dialog();
}
ACTIONS.discard = () => overChanges(discardModal);
ACTIONS["discard-go"] = async () => { closeModal(); dropOldUndo(true); S.discards++; rwSeq++; stSeq++; lsSeq++; const bot = S.bot, out = await call("discard", bot); if (S.bot !== bot || !S.data) return; if (out.error) return toast(out, true); S.data.pending = out.pending || {}; S.data.reward_changes = []; S.data.start_changes = []; S.data.lesson_changes = []; S.errors = {}; S.typed = {}; S.rw = null; S.st = null; S.ls = null; S.rm = null; return keepPlace(render); };
ACTIONS["forget-refused"] = async () => {
  const paths = Object.keys(S.errors);
  S.errors = {}; S.typed = {};
  for (const path of paths) { rerenderSetting(path); stagedElsewhere(path); }  // the rows alone: the page stays where it is
};
ACTIONS.apply = () => overChanges(() => applyModal());
// Draws the page again at the place it was read: its lists come a moment later, and until then it is held as long.
function keepPlace(draw) {
  const at = window.scrollY, body = document.body, until = Date.now() + 3000;
  body.style.minHeight = body.scrollHeight + "px";
  draw(); window.scrollTo(0, at);
  const free = () => {
    const main = $("#main");
    if (Date.now() < until && main && main.scrollHeight < at + window.innerHeight * 0.8) return setTimeout(free, 100);
    body.style.minHeight = "";
  };
  setTimeout(free, 300);
}
ACTIONS["apply-go"] = async el => {
  await rwChain;  // an edit still on its way
  const bot = S.bot, out = await call("apply", bot); closeModal();
  if (out.error && /\brewards\[\d+\]/.test(out.error) && await showRewardProblem()) return;
  if (out.error) return toast(out, true);
  // What was refused is not in the file: its box shows the value the bot has again.
  if (S.bot === bot) { S.errors = {}; S.typed = {}; S.made = null; }
  dropOldUndo(true);  // of the changes that are in the file now
  const undo = out.undo ? () => undoApply(bot) : out.back ? () => takeBack(bot, out.back) : null;
  toast(out.restarting ? "Applied. " + bot + " is saving and will start again with the changes." : `Applied ${out.applied} ${out.applied === 1 ? "change" : "changes"} to ${bot}.`, false, undo && { label: "Undo", run: undo });
  if (out.switched) toast(out.switched);
  if (out.restarting) followState(bot);
  if (S.bot !== bot) return;
  const data = await askBot(bot);
  if (S.bot !== bot) return;
  if (!data.error) S.data = data; S.rw = null; S.st = null; S.ls = null; S.rm = null; keepPlace(render); focusField();
  if (el && el.dataset.start && !out.restarting) return ACTIONS.start();
};
// Takes the last Apply of a training bot back: the settings before it wait for Apply, which restarts it.
async function takeBack(bot, id) {
  if (S.view !== "bot" || S.bot !== bot) await openBot(bot);
  await tookOver(bot, await call("settings_take", bot, "state:" + id));
  return ACTIONS.apply();
}
// Takes the last Apply of a stopped bot back.
async function undoApply(bot) {
  const out = await call("undo_apply", bot);
  if (out.error) return toast(out, true);
  S.made = null;
  toast(`${bot} has the settings it had before.`);
  if (S.view !== "bot" || S.bot !== bot) return;
  const data = await askBot(bot);
  if (S.bot !== bot) return;
  if (!data.error) S.data = data;
  S.rw = null; S.st = null; S.ls = null; S.rm = null;
  return keepPlace(render);
}
on("click", t => {
  if (t.dataset.undo) return unstage(t.dataset.undo);
  if (t.dataset.openset) { closeModal(); return openSetting(t.dataset.openset); }
  return SKIP;
});
on("change", el => {
  if (!el.dataset.set) return SKIP;
  stage(el.dataset.set, el.type === "checkbox" ? el.checked : el.value);
});
