// Changes wait until Apply: the pending-changes bar, the Apply dialog, and staging one setting's change.
function changeLines() {
  const p = S.view === "bot" && S.data ? S.data.pending || {} : {};
  const lines = Object.keys(p).map(k => { const item = settingItem(k); const words = v => (item ? showValue(item, v) : show(v)) || "not set"; return { path: k, text: words(p[k]), old: item ? words(item.value) : "" }; });
  ((S.view === "bot" && S.data && S.data.reward_changes) || []).forEach(line => lines.push({ path: "", text: line }));
  ((S.view === "bot" && S.data && S.data.start_changes) || []).forEach(line => lines.push({ path: "", text: line, start: true }));
  ((S.view === "bot" && S.data && S.data.lesson_changes) || []).forEach(line => lines.push({ path: "", text: line, lesson: true }));
  return lines;
}
// A changed setting by its plain title, as the Settings tab names it.
function changeName(path) { const item = settingItem(path); return item ? settingName(item) : path; }
function changeKind(l) { return l.start ? "Start" : l.lesson ? "Lesson" : "Reward"; }
// A changed setting in the lists: its name, then the value it has and the one it gets.
function changeSettingHTML(l) { return `<span class="p"><b>${esc(changeName(l.path))}</b><span class="mono k">${esc(l.path)}</span></span><span class="mono v">${l.old ? `<span class="old">${esc(l.old)}</span> → ` : ""}<b>${esc(l.text)}</b></span>`; }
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
    : `<div class="change"><span class="words"><b>${changeKind(l)}</b> · ${esc(l.text)}</span><button type="button" class="btn small link" data-tab="${l.start ? "starts" : l.lesson ? "lessons" : "rewards"}">${l.start ? "Starts tab" : l.lesson ? "Lessons tab" : "Rewards tab"}</button></div>`;
  put(box, `<div class="row"><b class="display count">${lines.length} ${lines.length === 1 ? "change" : "changes"} waiting</b><span class="what cap" title="${running ? "Apply saves the bot, then carries on training with them (it takes about as long as a save)." : "Apply writes them into the bot's settings; they are used from its next start."}">${esc(changeWords(lines))}</span>
    <button type="button" class="btn small ghost" data-act="review" aria-expanded="${!!S.showChanges}">${S.showChanges ? "Hide the list" : "Review"}</button><button type="button" class="btn small" data-act="discard">Discard</button><button type="button" class="btn primary" data-act="apply">${running ? "Apply and restart" : "Apply"}</button></div>${refused}
    ${S.showChanges ? `<div class="list">${lines.map(row).join("")}</div>` : ""}`);
}

function applyModal() {
  const lines = changeLines();
  const running = S.data.status === "training" || S.data.status === "copying";
  const problems = S.rw && S.rw.bot === S.bot && (S.rw.rewards || []).some(e => (e.problems || []).length);
  modal(`<h2 class="display">Apply ${lines.length} ${lines.length === 1 ? "change" : "changes"}?</h2>
    <div>${running ? `<b>${esc(S.data.name)} is training.</b> It will save, stop and start again with the changes. Nothing it learned is lost.` : `They are written into ${esc(S.data.name)}'s settings and used from its next start.`}</div>
    ${problems ? '<div class="banner bad">A reward still has a problem (marked in red in the Rewards tab): Apply will refuse until it is fixed.</div>' : ""}
    ${refusedHTML()}
    <div class="apply-list">${lines.map(l => `<div>${l.path ? changeSettingHTML(l) + cautionHTML(l.path) : `<span class="words"><b>${changeKind(l)}</b> · ${esc(l.text)}</span>`}</div>`).join("")}</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Not yet</button><button type="button" class="btn primary" data-act="apply-go">${running ? "Apply and restart" : "Apply"}</button></div>`);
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
  if (out.error) { S.errors[path] = out.error; S.typed[path] = value; } else { delete S.errors[path]; delete S.typed[path]; }
  if (out.pending) S.data.pending = out.pending;
  if (!out.error) S.data.cautions = out.cautions || {};
  rerenderSetting(path);
  stagedElsewhere(path);
}

async function unstageNow(path) {
  const out = await call("unstage", S.bot, path);
  S.data.pending = out.pending || {}; S.data.cautions = out.cautions || {}; delete S.errors[path]; delete S.typed[path];
  rerenderSetting(path);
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
ACTIONS["discard-go"] = async () => { closeModal(); S.discards++; rwSeq++; stSeq++; lsSeq++; const out = await call("discard", S.bot); S.data.pending = out.pending || {}; S.data.reward_changes = []; S.data.start_changes = []; S.data.lesson_changes = []; S.errors = {}; S.typed = {}; S.rw = null; S.st = null; S.ls = null; S.rm = null; return render(); };
ACTIONS["forget-refused"] = async () => {
  const paths = Object.keys(S.errors);
  S.errors = {}; S.typed = {};
  for (const path of paths) { rerenderSetting(path); stagedElsewhere(path); }  // the rows alone: the page stays where it is
};
ACTIONS.apply = () => overChanges(applyModal);
ACTIONS["apply-go"] = async () => {
  await rwChain;  // an edit still on its way
  const out = await call("apply", S.bot); closeModal();
  if (out.error && /\brewards\[\d+\]/.test(out.error) && await showRewardProblem()) return;
  if (out.error) return toast(out, true);
  toast(out.restarting ? "Applied. " + S.bot + " is saving and will start again with the changes." : "Applied " + out.applied + " " + (out.applied === 1 ? "change" : "changes") + ".");
  if (out.switched) toast(out.switched);
  const data = await call("bot", S.bot); if (!data.error) S.data = data; S.rw = null; S.st = null; S.ls = null; S.rm = null; return render();
};
on("click", t => {
  if (t.dataset.undo) return unstage(t.dataset.undo);
  if (t.dataset.openset) { closeModal(); return openSetting(t.dataset.openset); }
  return SKIP;
});
on("change", el => {
  if (!el.dataset.set) return SKIP;
  stage(el.dataset.set, el.type === "checkbox" ? el.checked : el.value);
});
