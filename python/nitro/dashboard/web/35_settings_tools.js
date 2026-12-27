// The Settings tab's own pages above its groups: "What do you want?" (a wish and the settings it comes down to),
// "Changes you made" (every Apply kept, and going back to before one) and "Compare" (what another bot or a
// starter has otherwise, and taking it over). Whatever they change waits for Apply like any other change.

const SET_PAGES = [
  { id: "~want", title: "What do you want?", about: "Pick what should be different. You get the few settings that change it." },
  { id: "~changes", title: "Changes you made", about: "Every Apply is kept, with the settings before it." },
  { id: "~compare", title: "Compare", about: "What another bot has otherwise, and taking it over." },
];
function setPage(id) { return SET_PAGES.find(p => p.id === id); }
function settingsPageHTML(page) {
  const body = page.id === "~want" ? wantHTML() : page.id === "~changes" ? madeHTML() : compareHTML();
  return `<div class="heading set-head"><h2 class="display">${esc(page.title)}</h2><span class="muted grow">${esc(page.about)}</span></div><div id="set-page" data-page="${page.id}">${body}</div>`;
}
function redrawSetPage(id) {
  const box = $("#set-page");
  if (box && box.dataset.page === id) keepFocus(() => { box.innerHTML = id === "~want" ? wantHTML() : id === "~changes" ? madeHTML() : compareHTML(); });
}

// ---------- the one "More" of a setting's or a reward's row ----------
// Closed: the button and the note written about it. `attr` is the button's data attribute, `key` its value.
function moreLinksHTML(attr, key, open, note) {
  return `<div class="links"><button type="button" class="more" data-${attr}="${esc(key)}" aria-expanded="${!!open}">${open ? "Less" : "More"}</button></div>${note && !open ? `<div class="notetext">${esc(note)}</div>` : ""}`;
}
// What More opens: the full text, the exact explanation (behind a button, data-<exact>="<at>") and the note, which
// saves itself as it is typed. `key` is the note's name ("setting:ppo.entropy").
function moreBoxHTML({ text, key, note, name, exact, at, exactOpen, exactHTML }) {
  return `<div class="morebox">${text ? `<div class="guide">${guideHTML(text)}</div>` : ""}
    <div><button type="button" class="more" data-${exact}="${esc(at)}" aria-expanded="${!!exactOpen}">${exactOpen ? "Hide the exact explanation" : "Exact explanation"}</button></div>${exactOpen ? exactHTML() : ""}
    <label class="more-note"><span>Your note ${noteStateHTML(key)}</span><textarea class="field" data-note="${esc(key)}" rows="2" placeholder="Saved as you type" aria-label="Note for ${esc(name)}">${esc(draftOr(key, note))}</textarea></label></div>`;
}
on("input", el => {
  if (!el.dataset || !el.dataset.note || !el.closest(".morebox")) return;
  S.drafts[el.dataset.note] = el.value; autosaveNote(el.dataset.note, el.value);
});
// Names as the settings file has them (class "codename") show only with Show advanced on.
function showCodeNames(on) { document.documentElement.toggleAttribute("data-codenames", !!on); }
showCodeNames(BOOT && BOOT.prefs && BOOT.prefs.settings_advanced);

// ---------- settings that do nothing now ----------
// The first condition of a setting (setting_help.needs) that does not hold, with the waiting changes in; null when
// it counts. A PC whose graphics card is not known counts as having one.
function unmetNeed(path) {
  for (const need of ((SET_LAYOUT && SET_LAYOUT.needs) || {})[path] || []) {
    if (need.path === "card") { if (noCard()) return need; continue; }
    const item = settingItem(need.path);
    if (!item) continue;
    const v = valueOf(item);
    const on = need.values ? need.values.some(x => String(x) === String(v)) : Array.isArray(v) ? v.length > 0 : !!v && v !== "0";
    if (!on) return need;
  }
  return null;
}
function needWords(need) {
  if (need.path === "card") return "Only for a graphics card. This PC trains on its processor.";
  const item = settingItem(need.path), name = item ? settingName(item) : need.path;
  if (!need.values) return `Does nothing while “${name}” is ${item && item.kind === "bool" ? "off" : "not set"}.`;
  const wanted = need.path === "run.cards" ? "2 or more" : need.values.join(" or ");
  return `Does nothing unless “${name}” is ${wanted}.`;
}
// A group's rows: the ones that count now, then those that do nothing now folded away together.
function settingRowsFoldedHTML(items, quiet) {
  const idle = items.filter(i => !settingPending(i.path) && !S.errors[i.path] && unmetNeed(i.path)), n = idle.length;
  const live = settingRowsHTML(items.filter(i => !idle.includes(i)), quiet);
  if (!n) return live;
  const open = !!(S.setFolds || {})[S.setGroup];
  return live + `<div class="set-fold"><button type="button" class="set-fold-head" data-setfold="${esc(S.setGroup)}" aria-expanded="${open}">${ICON.chev}<b>${n} ${n === 1 ? "setting that does" : "settings that do"} nothing now</b><span class="muted">${n === 1 ? "It belongs" : "They belong"} to something that is off.</span></button>${open ? settingRowsHTML(idle, quiet) : ""}</div>`;
}

// ---------- What do you want? ----------
function goals() { return (SET_LAYOUT && SET_LAYOUT.goals) || []; }
// The value a suggestion gives a setting that holds `v` now: a number people would type, within its limits.
function suggested(step, item) {
  if (!step.times) return step.to;
  const v = Number(item.value) * step.times;
  let out = item.kind === "int" ? Math.round(v) : Number(v.toPrecision(2));
  if (item.kind === "int" && Math.abs(out) >= 1000) out = Number(out.toPrecision(3));
  if (item.minimum != null) out = Math.max(out, item.minimum);
  if (item.maximum != null) out = Math.min(out, item.maximum);
  return out;
}
function wantStepHTML(step) {
  const item = settingItem(step.path);
  if (!item) return "";
  const to = suggested(step, item), now = valueOf(item), name = settingName(item), same = to != null && sameValue(now, to);
  const idle = step.path === "run.precision" && noCard() ? { path: "card" } : unmetNeed(step.path);
  let act;
  if (to == null) act = `<button type="button" class="btn small" data-openset="${esc(item.path)}">Open it</button>`;
  else if (settingPending(item.path)) act = `<span class="tag hot">Waits for Apply</span><button type="button" class="btn small" data-undo="${esc(item.path)}">Undo</button>`;
  else if (item.fixed) act = '<span class="muted small">Fixed once a bot has a save</span>';
  else if (idle) act = `<span class="muted small">${esc(needWords(idle))}</span>`;
  else if (same || (step.path === "run.keep_checkpoints" && Number(now) <= to)) act = '<span class="tag good">Already so</span>';
  else act = `<button type="button" class="btn small primary" data-want="${esc(item.path)}" data-to="${esc(JSON.stringify(to))}">Set it to ${esc(showValue(item, to))}</button>`;
  const err = S.errors[item.path];
  return `<li class="want-step"><div class="grow"><b>${esc(name)}</b> <span class="mono">${esc(showValue(item, item.value) || "not set")}${settingPending(item.path) ? ` → ${esc(showValue(item, now))}` : to != null && !same ? ` → ${esc(showValue(item, to))}` : ""}</span><div class="muted">${esc(step.why)}</div>${cautionHTML(item.path)}${err ? `<div class="err" role="alert">${esc(err)}</div>` : ""}</div><div class="want-act">${act}<button type="button" class="more" data-openset="${esc(item.path)}">What it is</button></div></li>`;
}
function wantBodyHTML(goal) {
  return `<div class="want-body">${goal.about ? `<p>${esc(goal.about)}</p>` : ""}<ol class="want-steps">${goal.do.map(wantStepHTML).join("")}</ol>
    <div class="muted small">Change one thing at a time, then give it a few hours: with two changes at once you cannot tell which one did it.</div>
    ${goal.tab ? `<div><button type="button" class="btn small" data-tab="${goal.tab}">${esc(goal.go)}</button></div>` : ""}</div>`;
}
function wantHTML() {
  return `<div class="want">${goals().map(g => wantGoalHTML(g, S.want === g.id)).join("")}</div>`;
}
function wantGoalHTML(g, open) {
  return `<section class="want-goal${open ? " open" : ""}"><button type="button" class="want-head" data-wantgoal="${g.id}" aria-expanded="${open}">${ICON.chev}<span>${esc(g.title)}</span></button>${open ? wantBodyHTML(g) : ""}</section>`;
}
// The wish a search means, or undefined: most of its words, and never one word of many.
function goalFor(query) {
  const words = matchWords(matchText(query)).filter(w => w.length > 2);
  if (!words.length) return undefined;
  const scored = goals().map(g => {
    const known = new Set(matchText(g.title + " " + g.words).split(" "));
    return { g, n: words.filter(w => known.has(w)).length };
  }).sort((a, b) => b.n - a.n);
  return scored.length && scored[0].n && scored[0].n >= words.length / 2 ? scored[0].g : undefined;
}

// ---------- a list of differences ----------
// `d`: settings_kept.differences. `take`: whether each has its own button (Compare), else it is only shown.
const LIST_WORDS = { rewards: "Rewards", starts: "Starts", lessons: "Lessons" };
function diffCount(d) { return ["settings", "rewards", "starts", "lessons"].reduce((n, k) => n + ((d || {})[k] || []).length, 0); }
function diffName(path) { const item = settingItem(path); return item ? settingName(item) : path; }
function diffValue(path, v) { const item = settingItem(path); return (item ? showValue(item, v) : show(v)) || "not set"; }
function listWords(row, take) {
  const lines = row.lines.map(esc).join(", ");
  if (row.how === "added") return `${take ? "only there" : "added"}${lines ? `, ${lines}` : ""}`;
  if (row.how === "removed") return take ? "only here" : "removed";
  return lines;
}
function diffHTML(d, take) {
  const row = r => {
    const act = !take ? "" : r.why ? `<span class="muted small" title="${esc(r.why)}">${ICON.lock}Fixed here</span>` : `<button type="button" class="btn small" data-take="settings" data-key="${esc(r.path)}" aria-label="Take over ${esc(diffName(r.path))}">Take over</button>`;
    return `<div class="diff-row"><span class="p"><b>${esc(diffName(r.path))}</b><span class="mono k codename">${esc(r.path)}</span></span><span class="mono v"><span class="old">${esc(diffValue(r.path, r.from))}</span> → <b>${esc(diffValue(r.path, r.to))}</b></span>${act}</div>`;
  };
  const free = (d.settings || []).filter(r => !take || !r.why).map(row), fixed = (d.settings || []).filter(r => take && r.why).map(row);
  const part = (title, rows) => rows.length ? `<div class="diff-part"><h4 class="cap">${title}</h4>${rows.join("")}</div>` : "";
  const lists = Object.keys(LIST_WORDS).map(what => {
    const rows = (d[what] || []).map(r => `<div class="diff-row"><span class="p"><b>${esc(r.name)}</b></span><span class="v">${listWords(r, take)}</span>${take ? `<button type="button" class="btn small" data-take="${what}" data-key="${esc(r.key)}" aria-label="${r.how === "removed" ? "Remove" : "Take over"} ${esc(r.name)}">${r.how === "removed" ? "Remove here" : "Take over"}</button>` : ""}</div>`);
    return part(LIST_WORDS[what], rows);
  });
  return part("Settings", free) + lists.join("") + part("Fixed for this bot: only a new bot can have them", fixed);
}
// After something was made to wait: the page's lists as they are now.
async function tookOver(bot, out) {
  if (out.error) return toast(out, true);
  const data = await askBot(bot);
  if (S.view !== "bot" || S.bot !== bot || data.error) return;
  S.data = data; S.rw = null; S.st = null; S.ls = null; S.rm = null;
  const left = (out.left_out || []).length;
  const why = left ? ` ${left === 1 ? `“${diffName(out.left_out[0].path)}” stays as it is: ${out.left_out[0].why}` : `${left} settings stay as they are: they are fixed for this bot or do not fit it.`}` : "";
  if (left || !out.taken) toast(`${out.taken ? "The rest waits for Apply." : "Nothing to change."}${why}`);  // else the bar below says it
  renderPending(); updateTabs(); updateHead(); updateSettingsNav();
}

// ---------- Changes you made ----------
function loadMade() {
  const bot = S.bot;
  if (S.made && S.made.bot === bot && S.made.asked) return;
  S.made = { bot, asked: true, out: null };
  call("settings_history", bot).then(out => { if (S.bot !== bot) return; S.made = { bot, asked: true, out }; redrawSetPage("~changes"); });
}
const MADE_HOW = { apply: "Apply", outside: "Changed outside this page", first: "" };
function madeSummary(d) {
  const names = [...(d.settings || []).map(r => diffName(r.path)), ...Object.keys(LIST_WORDS).flatMap(k => (d[k] || []).map(r => r.name))];
  return names.slice(0, 3).join(", ") + (names.length > 3 ? ` and ${names.length - 3} more` : "");
}
function madeHTML() {
  loadMade();
  const out = S.made.out;
  if (!out) return '<div class="card empty">Reading what was changed…</div>';
  if (out.error) return `<div class="banner bad">${esc(out.error)}</div>`;
  const rows = out.states.map((s, i) => {
    const key = `${s.id}-${s.at}`, open = S.madeOpen === key || (S.madeOpen === undefined && i === 0), n = diffCount(s.changes);
    return `<section class="made${open ? " open" : ""}"><button type="button" class="made-head" data-made="${esc(key)}" aria-expanded="${open}">${ICON.chev}<span class="made-when">${esc(agoAt(s.at))}</span><span class="made-what">${esc(madeSummary(s.changes) || "Only the text of the file")}</span><span class="muted">${s.steps ? `at ${steps(s.steps)} steps` : ""}</span></button>
      ${open ? `<div class="made-body">${s.how === "outside" ? '<div class="muted small">Not changed with Apply: in the settings file itself, by a repair, or by going back to an earlier save.</div>' : ""}${n ? diffHTML(s.changes, false) : ""}<div class="row"><button type="button" class="btn small" data-act="made-back" data-id="${s.id}">Go back to before this</button><span class="muted small">${i ? `Also takes back the ${i === 1 ? "change" : `${i} changes`} after it. ` : ""}Waits for Apply, so you see it first.</span></div></div>` : ""}</section>`;
  }).join("");
  const older = out.older.length ? `<div class="heading sub made-older"><h3 class="cap">Before NitroLearn kept them</h3></div>${out.older.map(m => `<div class="diff-row"><span class="p"><b>${m.at ? esc(agoAt(m.at)) : `At ${steps(m.steps)} steps`}</b></span><span class="v">${m.lines.map(esc).join("<br>")}</span></div>`).join("")}` : "";
  return rows || older ? rows + older : '<div class="card empty">Nothing was changed yet. From your first Apply on, every change is listed here, and you can go back to before any of them.</div>';
}
ACTIONS["made-back"] = async el => {
  const bot = S.bot;
  return tookOver(bot, await call("settings_take", bot, "state:" + el.dataset.id));
};

// ---------- Compare ----------
function compareChoices() {
  const bots = ((S.home && S.home.bots) || []).filter(b => b.name !== S.bot && b.status !== "problem").map(b => [`bot:${b.name}`, b.name]);
  const starters = ((SET_LAYOUT && SET_LAYOUT.starters) || []).map(s => [`starter:${s.id}`, s.title]);
  return { bots, starters };
}
function loadCompare() {
  const bot = S.bot, other = S.cmp && S.cmp.bot === bot ? S.cmp.other : "";
  if (!other) return;
  S.cmp.asking = true;
  call("settings_compare", bot, other).then(out => {
    if (S.bot !== bot || !S.cmp || S.cmp.other !== other) return;
    S.cmp = { bot, other, out }; redrawSetPage("~compare");
  });
}
function compareHTML() {
  if (!S.cmp || S.cmp.bot !== S.bot) S.cmp = { bot: S.bot, other: "", out: null };
  const { bots, starters } = compareChoices(), c = S.cmp;
  const opt = ([v, t]) => `<option value="${esc(v)}" ${v === c.other ? "selected" : ""}>${esc(t)}</option>`;
  const pick = `<label class="cmp-pick"><span><b>${esc(S.bot)}</b> compared with</span><select id="cmp-other" class="field" data-cmp="1"><option value="">Pick a bot…</option>${bots.length ? `<optgroup label="Your bots">${bots.map(opt).join("")}</optgroup>` : ""}<optgroup label="Starters">${starters.map(opt).join("")}</optgroup></select></label>`;
  if (!c.other) return pick;
  if (!c.out) { if (!c.asking) loadCompare(); return pick + '<div class="card empty">Comparing…</div>'; }
  if (c.out.error) return pick + `<div class="banner bad">${esc(c.out.error)}</div>`;
  const n = diffCount(c.out), who = c.other.slice(c.other.indexOf(":") + 1);
  if (!n) return pick + '<div class="card empty">Their settings, rewards and starts are the same.</div>';
  const can = n - c.out.settings.filter(r => r.why).length;
  return pick + `<div class="cmp-sum"><span><b>${n}</b> ${n === 1 ? "difference" : "differences"}. Left: ${esc(S.bot)}${changeLines().length ? " with its waiting changes" : ""}. Right: ${esc(c.other.startsWith("bot:") ? who : (starters.find(s => s[0] === c.other) || ["", who])[1])}.</span>${can ? `<button type="button" class="btn small" data-act="cmp-all">Take over all ${can}</button>` : ""}</div>${diffHTML(c.out, true)}`;
}
async function takeOver(take) {
  const bot = S.bot, other = S.cmp.other;
  await tookOver(bot, await call("settings_take", bot, other, take));
  if (S.bot === bot && S.cmp) { S.cmp.asking = false; loadCompare(); }
}
ACTIONS["cmp-all"] = () => takeOver(null);

on("click", t => {
  if (t.dataset.setfold) { S.setFolds = { ...(S.setFolds || {}), [t.dataset.setfold]: !(S.setFolds || {})[t.dataset.setfold] }; return keepFocus(renderSettingsParts); }
  if (t.dataset.wantgoal) { S.want = (t.getAttribute("aria-expanded") === "true" ? "-" : "") + t.dataset.wantgoal; return S.query.trim() ? renderSettingsParts() : redrawSetPage("~want"); }
  if (t.dataset.want) return stage(t.dataset.want, JSON.parse(t.dataset.to));
  if (t.dataset.made) { const first = S.madeOpen === undefined && t.getAttribute("aria-expanded") === "true"; S.madeOpen = first || S.madeOpen === t.dataset.made ? "" : t.dataset.made; return redrawSetPage("~changes"); }
  if (t.dataset.take) return takeOver({ [t.dataset.take]: [t.dataset.key] });
  return SKIP;
});
on("change", el => {
  if (!el.dataset.cmp) return SKIP;
  S.cmp = { bot: S.bot, other: el.value, out: null };
  return redrawSetPage("~compare");
});
COMMANDS.push(
  { id: "set-want", label: "Help me choose a setting", keywords: "what should i change which setting improve advice help wish", about: "say what you want, get the settings", when: () => !!shownBot(), run: () => showSetPage("~want") },
  { id: "set-changes", label: "Changes you made to its settings", keywords: "undo history back revert restore settings changed before apply log", about: "every Apply, and going back", when: () => !!shownBot(), run: () => showSetPage("~changes") },
  { id: "set-compare", label: "Compare its settings with another bot", keywords: "compare difference diff versus settings bots same copy", about: "only what differs, with a button to take it over", when: () => !!shownBot(), run: () => showSetPage("~compare") },
);
function showSetPage(id) { S.query = ""; S.setBot = S.bot; S.setGroup = id; if (S.tab === "settings") return renderSettings(SET_BOX); return showTab("settings"); }
