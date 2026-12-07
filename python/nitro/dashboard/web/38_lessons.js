// The Lessons tab: a specialist (a small bot good at one move, packaged) teaches its move to this bot in a share
// of its games. One ruled row a lesson with its settings, the specialist's stages, and where each lesson stands.
async function loadLessons() {
  const bot = S.bot;
  const out = await call("lessons", bot);
  if (S.bot !== bot) return;
  S.ls = out.error ? { bot, error: out.error } : Object.assign(out, { bot });
  if (S.view === "bot" && S.tab === "lessons") renderLessons($("#tab"));
}
async function refreshLessonProgress() {
  if (!S.ls || S.ls.bot !== S.bot || S.ls.loading || S.ls.error) return;
  const bot = S.bot, out = await call("lesson_progress", bot);
  if (out.error || !S.ls || S.ls.bot !== bot) return;
  S.ls.progress = out.progress;
  put($("#ls-aside"), lessonAsideHTML());
}
const lsNumber = x => { const n = Number(String(x == null ? "" : x).replace(/[_,\s]/g, "")); return isNaN(n) ? null : n; };
function lsPackage(name) { return ((S.ls && S.ls.packages) || []).find(p => p.name === name || p.folder === name) || null; }
function lsField(key) { return ((S.ls && S.ls.fields) || []).find(f => f.path === "lesson." + key) || { label: key, help: "", more: "" }; }
function renderLessons(box) {
  if (!S.ls || S.ls.bot !== S.bot) { S.ls = { bot: S.bot, loading: true }; loadLessons(); }
  if (S.ls.loading) { box.innerHTML = '<div class="card empty">Loading the lessons…</div>'; return; }
  if (S.ls.error) { box.innerHTML = `<div class="banner bad"><pre>${esc(S.ls.error)}</pre></div>`; return; }
  const game = S.ls.game || {};
  const usable = (S.ls.packages || []).filter(p => !p.problem);
  const skips = [...new Set(usable.map(p => p.tick_skip))].sort((a, b) => (a === game.tick_skip ? -1 : b === game.tick_skip ? 1 : a - b));
  const options = skips.map(ts => `<optgroup label="Tick skip ${ts}${ts === game.tick_skip ? " (this bot's)" : " (teaches, not as well)"}">${usable.filter(p => p.tick_skip === ts).map(p => `<option value="${esc(p.name)}">${esc(p.title)}${(p.problems || []).length ? " (cannot teach this bot yet)" : ""}</option>`).join("")}</optgroup>`).join("");
  box.innerHTML = `<div class="rw-layout">
    <div class="rw-main">
      <div class="settings-tools">
        <select id="ls-add" class="field" style="width:auto;" aria-label="Add a lesson"><option value="">+ Add a lesson from a specialist…</option>${options}</select>
        <button type="button" class="btn small ghost" data-act="ls-guide">How lessons work</button>
      </div>
      <div class="muted" style="font-size:13px;max-width:96ch;">A specialist is a small bot that is good at one move. In a lesson, a share of this bot's games start where the specialist's games started and go to one of its Blue cars. That car drives itself, is pulled toward choosing as the specialist would, and is paid the specialist's rewards on top of its own. The copying fades as the bot learns the move, and the starts move further back from the move, stage by stage. Other games are not changed. <b>Before adding one:</b> this bot's own rewards must already pay for the move (the specialist's move reward, such as mawkzy_flick, among its rewards), and it should already dribble well; otherwise it can learn the move in lesson games and never use it in its own. ${usable.length ? "" : "There are no specialists yet: train a bot for one move (the Mawkzy flick specialist preset is one), then package and check it with nitro specialist package and nitro specialist check (the handbook's Lessons page walks through it). "}Changes wait until you press Apply.</div>
      <div id="ls-general"></div>
      <div id="ls-list" class="rw-list"></div>
    </div>
    <aside class="rw-aside" aria-label="Where the lessons stand"><div id="ls-aside"></div></aside>
  </div>`;
  renderLessonList();
}
function renderLessonList() {
  const list = $("#ls-list");
  if (!list || !S.ls || !S.ls.lessons) return;
  keepFocus(() => put(list, S.ls.lessons.map(lessonHTML).join("") || '<div class="empty">No lessons: this bot learns from its own games only. Add one above.</div>'));
  put($("#ls-general"), (S.ls.general || []).length ? `<div class="banner bad"><pre>${esc(S.ls.general.join("\n"))}</pre></div>` : "");
  put($("#ls-aside"), lessonAsideHTML());
}
function lsInput(i, key, value) {
  const f = lsField(key), id = `ls-${i}-${key}`;
  return `<label class="rw-field" for="${id}">${esc(f.label)}<input id="${id}" class="field mono" type="text" inputmode="decimal" data-ls="${i}" data-k="${esc(key)}" value="${esc(value == null ? "" : value)}" title="${esc(f.help)}"></label>`;
}
function lsCheck(i, key, on) {
  const f = lsField(key), id = `ls-${i}-${key}`;
  return `<label class="rw-opt" for="${id}" title="${esc(f.help)}"><input id="${id}" type="checkbox" data-ls="${i}" data-k="${esc(key)}" ${on ? "checked" : ""}>${esc(f.label)}</label>`;
}
const LESSON_NUMBERS = ["share", "pull", "pull_floor", "pull_cap", "graduate_at", "reward_weight", "min_games", "after_graduating", "reopen_below"];
const LESSON_SWITCHES = ["dummy_players", "specialist_endings", "scale_apart", "auto_stages"];
function lessonGuideHTML() {
  return `<div class="guide">${LESSON_NUMBERS.concat(LESSON_SWITCHES, ["enabled"]).map(key => { const f = lsField(key); return f.more ? `<p><b>${esc(f.label)}.</b></p>${guideHTML(f.more)}` : ""; }).join("")}</div>`;
}
function lessonFactsHTML(p) {
  const names = p.stage_list || [], rates = p.rates || [], s = p.success || {};
  return `<details class="ls-facts"><summary class="more">The specialist: its stages, what counts as the move, its rewards</summary>
    <div class="ls-facts-body">
      <div>Played ${p.team_size} a side${p.opponents ? " with opponents" : ", alone"}, at tick skip ${p.tick_skip}, seeing the game through the ${esc(p.observation)} observation.</div>
      <div>The move counts as done in a lesson game once <b class="mono">${esc(s.reward)}</b> has paid ${esc(String(s.min_pay))} in it; a lesson game ends after ${esc(String(s.max_seconds))} s.</div>
      <div><b>Stages</b>, the closest to the move first, with how often the specialist itself did the move from each (the check):<ol>${names.map((st, k) => `<li>${esc(st.name)}${st.auto ? ' <span class="badge">automatic</span>' : ""}${rates[k] != null ? ` · ${pct(rates[k])}` : ""}</li>`).join("")}</ol>${p.checked ? "" : '<div class="muted">Not checked yet, so no rates and no automatic stages.</div>'}</div>
      <div><b>Recommended rewards</b> (paid to the learning car in lesson games only, times the reward weight): <span class="chips">${(p.rewards || []).map(r => `<span class="chip mono">${esc(r.name)} × ${esc(String(r.weight))}</span>`).join("") || "none"}</span></div>
    </div></details>`;
}
function lessonHTML(e, i) {
  const v = e.view, p = lsPackage(v.specialist), on = v.enabled !== false;
  const o = e.from != null && S.ls.original ? S.ls.original[e.from] : null;
  const fresh = !o, changed = fresh || JSON.stringify(canon(v)) !== JSON.stringify(canon(o));
  const title = p && p.title ? p.title : v.specialist, ok = p && !p.problem;
  const problems = [...(e.problems || []), ...(!p ? [`There is no specialist package called '${v.specialist}' (nitro specialist list shows the packages there are).`] : p.problem ? [p.problem] : p.problems || [])];
  return `<section class="reward${on ? "" : " off"}${changed ? " changed" : ""}" data-lesson="${i}">
    <div class="head">
      <input class="sw" type="checkbox" id="ls-${i}-enabled" data-ls="${i}" data-k="enabled" ${on ? "checked" : ""} aria-label="${esc(title)} on or off">
      <div class="who"><span class="title">${esc(title)}</span><span class="kind mono">${esc(v.specialist)}</span>${ok ? `<span class="badge">tick skip ${p.tick_skip}</span>` : ""}${fresh ? '<span class="badge new">new</span>' : changed ? '<span class="badge hot">changed</span>' : ""}${on ? "" : '<span class="badge">off</span>'}</div>
      <span class="sharechip" title="Share of this bot's games that are lesson games of this specialist">${on ? pct(lsNumber(v.share)) : "off"}</span>
      ${changed && !fresh ? `<button type="button" class="iconbtn" data-lsundo="${i}" title="Undo the changes to this lesson" aria-label="Undo the changes to ${esc(title)}">${ICON.reset}</button>` : ""}
      <button type="button" class="iconbtn" data-lsdel="${i}" title="Remove this lesson" aria-label="Remove ${esc(title)}">${ICON.trash}</button>
    </div>
    ${ok && p.about ? `<div class="about full">${esc(p.about)}${p.made_by ? ` <span class="muted">(made by ${esc(p.made_by)})</span>` : ""}</div>` : ""}
    <div class="links"><button type="button" class="more" data-lsmore="${i}" aria-expanded="${!!S.lsMore[i]}">${S.lsMore[i] ? "Show less" : "See more: what each setting does"}</button></div>
    ${S.lsMore[i] ? lessonGuideHTML() : ""}
    <div class="rw-grid">${LESSON_NUMBERS.map(k => lsInput(i, k, v[k])).join("")}${LESSON_SWITCHES.map(k => lsCheck(i, k, v[k])).join("")}</div>
    ${ok ? lessonFactsHTML(p) : ""}
    ${ok && (p.notes || []).length ? `<div class="notetext">${p.notes.map(esc).join("<br>")}</div>` : ""}
    ${problems.length ? `<div class="rw-problems" role="alert">${problems.map(x => `<span>${esc(x)}</span>`).join("")}</div>` : ""}
  </section>`;
}
function lessonAsideHTML() {
  const prog = S.ls && S.ls.progress, rows = prog ? prog.lessons || [] : [];
  const head = '<div class="heading"><h3>Where the lessons stand</h3></div>';
  if (!rows.length) return `<section class="card pad rw-panel">${head}<div class="muted" style="font-size:13px;">Once the bot trains with a lesson, this shows its stage, how often the bot does the move there against its target, and how strongly it is copying the specialist now.</div></section>`;
  return `<section class="card pad rw-panel">${head}${rows.map(l => {
    const st = l.stages[l.stage] || { name: "", target: 0 };
    const reach = st.target > 0 ? Math.min(1, l.success / st.target) : 1;
    return `<div class="ls-stand" data-lesson-stand="${esc(l.name)}">
      <div class="row"><b>${esc(l.title)}</b>${l.graduated ? '<span class="badge new">graduated</span>' : ""}</div>
      <div class="cap">Stage ${l.stage + 1} of ${l.stages.length}: ${esc(st.name)}</div>
      <div class="share"><span class="n">Does the move</span><span class="pct">${pct(l.success)} of ${pct(st.target)}</span><div class="bar"><span style="width:${Math.round(reach * 100)}%"></span></div></div>
      <div class="muted small">${l.games_at_stage} of at least ${l.min_games} games at this stage · copying now ${Number(l.pull).toFixed(2)} of ${Number(l.pull_full).toFixed(2)}${l.copy_kl != null ? ` · how far from the specialist${l.copy_kl_is_kl === false ? "" : " (KL)"} ${Number(l.copy_kl).toFixed(3)}` : ""}</div>
      <ol class="ls-stages">${l.stages.map((s, k) => `<li class="${k === l.stage ? "now" : k < l.stage ? "done" : ""}">${k < l.stage ? "✓ " : ""}${esc(s.name)} <span class="muted">· specialist ${pct(s.specialist_rate)}, target ${pct(s.target)}</span></li>`).join("")}</ol>
    </div>`;
  }).join("")}<div class="muted small">Updated at ${steps(prog.agent_steps)} agent steps. The bot passes a stage once it does the move as often as the target over its latest games there.</div></section>`;
}
function lessonEdit(i, key, raw) {
  const e = S.ls && S.ls.lessons[i];
  if (!e) return;
  e.view[key] = raw;
  return stageLessons();
}
function addLesson(name) {
  const p = lsPackage(name);
  if (!p) return;
  const rec = p.lesson || {}, or = (v, d) => v != null ? v : d;
  S.ls.lessons.push({ from: null, view: { specialist: p.name, enabled: true, share: or(rec.share, 0.2), pull: or(rec.pull, 1), pull_floor: 0.5, pull_cap: 0.1, graduate_at: or(rec.graduate_at, 0.8), reward_weight: or(rec.reward_weight, 1), min_games: 200, after_graduating: 0.25, reopen_below: 0.0, dummy_players: true, specialist_endings: true, scale_apart: true, auto_stages: true } });
  return stageLessons().then(() => { const rows = document.querySelectorAll("[data-lesson]"); if (rows.length) rows[rows.length - 1].scrollIntoView({ block: "center" }); });
}
// As the rewards: edits go to Python one at a time with every lesson; an overtaken answer is dropped.
let lsSeq = 0, lsChain = Promise.resolve();
function stageLessons() {
  const bot = S.bot, seq = ++lsSeq;
  lsChain = lsChain.then(async () => {
    if (seq !== lsSeq || S.bot !== bot || !S.ls || !S.ls.lessons) return;
    const out = await call("stage_lessons", bot, S.ls.lessons.map(e => ({ from: e.from, view: e.view })));
    if (seq !== lsSeq || S.bot !== bot) return;
    if (out.error) return toast(out.error, true);
    Object.assign(S.ls, out);
    S.data.lesson_changes = out.changes || [];
    renderLessonList(); renderPending(); updateTabs(); updateHead();
  });
  return lsChain;
}

ACTIONS["ls-guide"] = () => guideModal("How lessons work", Object.entries((S.ls && S.ls.guide) || {}).map(([k, v]) => [k === "lesson.how" ? "How lessons work" : lsField(k.slice(7)).label, v]));
on("click", t => {
  if (t.dataset.lsdel != null) { S.ls.lessons.splice(+t.dataset.lsdel, 1); S.lsMore = {}; return stageLessons(); }
  if (t.dataset.lsundo != null) { const l = S.ls.lessons[+t.dataset.lsundo], o = S.ls.original[l.from]; if (o) l.view = JSON.parse(JSON.stringify(o)); return stageLessons(); }
  if (t.dataset.lsmore != null) { S.lsMore[t.dataset.lsmore] = !S.lsMore[t.dataset.lsmore]; return renderLessonList(); }
  return SKIP;
});
on("change", el => {
  if (el.dataset.ls != null) return lessonEdit(+el.dataset.ls, el.dataset.k, el.type === "checkbox" ? el.checked : el.value);
  if (el.id === "ls-add") { const name = el.value; el.value = ""; return name ? addLesson(name) : undefined; }
  return SKIP;
});
TAB_VIEWS.lessons = renderLessons;
TAB_REFRESH.lessons = () => refreshLessonProgress();
