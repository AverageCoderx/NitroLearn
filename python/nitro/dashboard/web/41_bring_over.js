// New bot, "Bring a bot over": a bot made with GigaLearn, RLGym-PPO or rlgym-learn. One folder is chosen;
// its saves and its code are found in it (`find_bot`), and what comes over is said before anything is made
// (`gigalearn_plan`, `rlgym_plan`). The wizard's steps around it are 40_wizard.js.
const IMPORTS = {
  gigalearn: { from: "GigaLearn", plan: "gigalearn_plan", make: "import_gigalearn" },
  rlgym: { from: "RLGym", plan: "rlgym_plan", make: "import_rlgym" },
};
function importKind() { return S.wiz && S.wiz.kind === "bring" ? IMPORTS[S.wiz.trainer] || IMPORTS.rlgym : null; }
// How the bot's trainer is called to the owner: as its save says, else the family's name.
function importFrom() { const w = S.wiz, save = bringSave(); return save ? save.trainer : w.byHand || importKind().from; }
function bringSave() { const w = S.wiz; return ((w.found || {}).saves || []).find(s => s.path === w.gglSave) || null; }
const stepsOf = n => Number(n || 0).toLocaleString("en-US");

function importFields() {
  const w = S.wiz, found = w.found, save = bringSave();
  const saves = found ? found.saves : [], code = found && found.code[w.trainer] ? found.code[w.trainer] : [];
  const choose = (id, label, help, list, value, word) => list.length > 1 ? `<label class="f" for="${id}"><span class="lab">${label}</span><span class="h">${help}</span><select id="${id}" class="field">${list.map(x => `<option value="${esc(x.path)}" ${x.path === value ? "selected" : ""}>${esc(word(x))}</option>`).join("")}</select></label>` : "";
  const own = (id, which, label, help) => `<div class="f"><label class="lab" for="${id}">${label}</label><span class="h">${help}</span>
    <div class="row"><input id="${id}" class="field mono grow" type="text" autocomplete="off" spellcheck="false" value="${esc(w[which])}"><button type="button" class="btn" data-act="wiz-ggl-pick" data-which="${which}">Choose…</button></div></div>`;
  return `<div class="wiz-more bring">
    <div class="f"><label class="lab" for="wz-bring">Your bot's folder</label><span class="h">The folder you train it from. Its saves and its code are found by themselves. Nothing in it is changed or run.</span>
      <div class="row"><input id="wz-bring" class="field mono grow" type="text" autocomplete="off" spellcheck="false" value="${esc(w.bring)}" ${w.looking ? "disabled" : ""}><button type="button" class="btn" data-act="wiz-ggl-pick" data-which="bring" ${w.looking ? "disabled" : ""}>Choose…</button><button type="button" class="btn${w.bring && !w.gglPlan ? " primary" : ""}" data-act="wiz-bring-look" ${w.looking ? "disabled" : ""}>Look</button></div></div>
    <div role="status" id="wz-bring-doing">${w.looking ? `<span class="muted"><i class="bring-spin" aria-hidden="true"></i>${esc(w.looking)}</span>` : save ? `<span><b>Found:</b> a ${esc(save.trainer)} bot, ${save.saves} ${save.saves === 1 ? "save" : "saves"}, the newest at ${stepsOf(save.steps)} steps.</span>` : ""}</div>
    ${choose("wz-bring-save", "Which bot", "This folder holds more than one. The one trained last is first.", saves, w.gglSave, s => `${s.name} · ${s.trainer} · ${stepsOf(s.steps)} steps`)}
    ${choose("wz-bring-code", "Which file trains it", "The file you start to train this bot. Its rewards and learning settings are read from there.", code, w.gglProject, c => c.name)}
    ${w.gglPlan && !w.looking ? importResult(w.gglPlan) : ""}
    <details class="bring-own" ${w.bringOwn ? "open" : ""}><summary data-act="wiz-bring-own">Its saves and its code are in different places</summary><div>
      ${own("wz-ggl-save", "gglSave", "Its saves", "The folder it saves into (often checkpoints or data), or one save in it. The newest is taken.")}
      ${own("wz-ggl-project", "gglProject", "Its code", "The folder with the file you start to train it.")}
      <div class="row"><button type="button" class="btn" data-act="wiz-ggl-check" ${w.looking ? "disabled" : ""}>Check what comes over</button></div></div></details></div>`;
}
// What comes over, most important first: can it, what does not, then everything else folded away.
function importResult(plan) {
  const list = items => `<ul>${items.map(i => `<li>${esc(i)}</li>`).join("")}</ul>`;
  const rest = (plan.sections || []).filter(s => s.items.length);
  const missing = rest.filter(s => s.missing), others = rest.filter(s => !s.missing);
  const head = plan.fresh
    ? `<b>Its rewards and games come over, its trained networks cannot carry on here yet.</b>${list(plan.reasons)}<p>Next makes a new bot that learns the same thing from zero: your rewards, game size, endings and layer sizes, with NitroLearn's starter settings for learning.</p>`
    : plan.refused ? `<b>This bot cannot be brought over</b>${list(plan.reasons)}`
    : plan.done ? "<b>It is made.</b>" : `<b>It can be brought over</b>: a ${plan.team_size}v${plan.team_size} bot at ${stepsOf(plan.steps)} steps, with its rewards.`;
  return `<div class="banner${plan.fresh ? " warn" : plan.refused ? " bad" : ""}" ${plan.refused && !plan.fresh ? 'role="alert"' : ""}><div class="bring-said">${head}
    ${missing.map(s => `<p><b>${esc(s.title)}</b></p>${list(s.items)}`).join("")}
    ${others.map(s => `<details><summary>${esc(s.title)} <span class="muted">(${s.items.length})</span></summary>${list(s.items)}</details>`).join("")}</div></div>`;
}
function importReview(head, who) {
  const w = S.wiz, plan = w.gglPlan || { sections: [], reasons: [] };
  const how = plan.fresh
    ? `<span class="muted">Kind</span><span>A new bot with the rewards and games of your ${esc(importFrom())} bot.</span><span class="muted">Starts from</span><span>Zero: it learns everything itself.</span>`
    : `<span class="muted">Kind</span><span>Brought over from ${esc(importFrom())}: <span class="mono path">${esc(w.gglSave)}</span></span><span class="muted">Starts from</span><span>The bot as it is, at ${stepsOf(plan.steps)} steps.</span>`;
  const last = plan.fresh ? "Your old bot stays where it is and as it is. The new one is not started: you choose when to start training."
    : `Make the bot first plays a few short games to check that the new bot chooses exactly as the old one does, and makes it only if it does. Your old bot stays where it is. The new one is not started: you choose when to start training.`;
  return `${head}${who}<div class="wiz-review">${how}</div>${importResult(plan)}<div class="banner">${last}</div>`;
}

// ---------- looking and checking ----------
// Looks through the chosen folder, takes the bot trained last and says what comes over.
async function bringLook() {
  const w = S.wiz;
  w.bring = w.bring.trim(); w.formError = ""; w.gglPlan = null; w.found = null; w.gglSave = w.gglProject = "";
  if (!w.bring) { w.formError = "Choose your bot's folder first."; keepFocus(renderWizard); return wizStop("#wz-bring"); }
  w.looking = "Looking through the folder…";
  keepFocus(renderWizard);
  const out = await call("find_bot", w.bring);
  if (S.wiz !== w) return false;
  w.looking = "";
  if (out.error) { w.formError = out; keepFocus(renderWizard); return false; }
  w.found = out;
  const save = out.saves[0], coded = ["rlgym", "gigalearn"].find(k => out.code[k].length);
  w.trainer = save ? save.kind : coded;
  w.gglSave = save ? save.path : "";
  bringCode();
  if (!w.gglProject) {
    w.bringOwn = true;
    w.formError = `Its saves are here, but not the code it was trained with. Choose the folder with its code below.`;
    keepFocus(renderWizard);
    return false;
  }
  return importCheck();
}
// The code that goes with the chosen save: the first of the files found for its trainer.
function bringCode() {
  const w = S.wiz, code = w.found.code[w.trainer] || [];
  w.gglProject = code.length ? code[0].path : "";
}
// Whether there is something to check; says what is missing when not.
function importReady() {
  const w = S.wiz, own = w.bringOwn || w.gglSave || w.gglProject;
  w.formError = !own ? "Choose your bot's folder first."
    : !w.gglProject.trim() ? "Choose the folder with its code too: its rewards and settings are read from there."
    : w.trainer === "gigalearn" && !w.gglSave.trim() ? "Choose the folder with its saves too." : "";
  return !w.formError;
}
// What the import found; false when it could not run.
async function importCheck() {
  const w = S.wiz, by = importKind();
  w.looking = "Reading its code and comparing your rewards with ours in a few short games…";
  keepFocus(renderWizard);
  const out = await call(by.plan, w.gglSave.trim(), w.gglProject.trim());
  w.looking = "";
  if (S.wiz !== w) return false;
  if (out.error) { w.gglPlan = null; w.formError = { ...out, error: `This bot cannot be read. ` + tidy(out.error) }; keepFocus(renderWizard); return false; }
  w.gglPlan = out; w.formError = "";
  keepFocus(renderWizard);
  return true;
}
// The import's report: with the new bot, a way to start training it at once.
function importReport(plan, made) {
  modal(`<h2 class="display">${made ? (plan.fresh ? "Made with your rewards" : "Brought over from " + esc(plan.from || "your other trainer")) : "Not brought over"}</h2>
    ${importResult({ ...plan, fresh: false, refused: !made, done: made })}
    ${made && plan.checked ? `<div>Checked at ${stepsOf(plan.checked)} moments of play: it chooses exactly as your old bot does.</div>` : ""}
    <div class="muted" style="font-size:13px;">${made ? "This list is kept in the bot's folder as imported.txt." : "Nothing was made."}</div>
    <div class="foot"><button type="button" class="btn" data-close="1">${made ? "Not now" : "Close"}</button>${made ? '<button type="button" class="btn primary" data-act="ggl-start">Start training</button>' : ""}</div>`);
}

ACTIONS["wiz-ggl-pick"] = async t => {
  const w = S.wiz, which = t.dataset.which;
  const out = await call("choose_replay_folder");
  if (S.wiz !== w || !out.folder) return out.error ? toast(out, true) : undefined;
  w[which] = out.folder; w.gglPlan = null;
  if (which === "bring") return bringLook();
  return bringOwnChanged();
};
ACTIONS["wiz-bring-look"] = () => bringLook();
ACTIONS["wiz-bring-own"] = () => { const w = S.wiz; w.bringOwn = !w.bringOwn; };
ACTIONS["wiz-ggl-check"] = async () => { if (importReady()) await importCheck(); else { keepFocus(renderWizard); } };
ACTIONS["ggl-start"] = async () => { closeModal(); return ACTIONS.start(); };
// A folder chosen by hand: whose it is comes from what is in it.
async function bringOwnChanged() {
  const w = S.wiz, look = w.gglSave.trim() || w.gglProject.trim();
  w.bringOwn = true;
  const out = look ? await call("find_bot", look) : {};
  if (S.wiz !== w) return;
  if (out.saves && out.saves.length) { w.trainer = out.saves[0].kind; w.byHand = out.saves[0].trainer; }
  else if (out.code) w.trainer = out.code.gigalearn.length && !out.code.rlgym.length ? "gigalearn" : "rlgym";
  keepFocus(renderWizard);
}
on("change", el => {
  const w = S.wiz;
  if (!w || S.view !== "wizard") return SKIP;
  if (el.id === "wz-bring") { w.bring = el.value; w.gglPlan = null; w.found = null; return; }
  if (el.id === "wz-bring-save") {
    w.gglSave = el.value;
    const kind = bringSave().kind;
    if (kind !== w.trainer) { w.trainer = kind; bringCode(); }
    return importReady() ? importCheck() : keepFocus(renderWizard);
  }
  if (el.id === "wz-bring-code") { w.gglProject = el.value; return importCheck(); }
  if (el.id === "wz-ggl-save" || el.id === "wz-ggl-project") { w[el.id === "wz-ggl-save" ? "gglSave" : "gglProject"] = el.value; w.gglPlan = null; return bringOwnChanged(); }
  return SKIP;
});
