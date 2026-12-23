// The bot's Coach tab: a plan in four stages (basics, shooting, air play, duels and reads) read from its skill checks, and
// hints when its training looks stalled, farmed, too certain or held back by its learning rate. It only
// suggests: nothing here changes a setting.
// The Overview says in one line when there are hints (31_overview.js).
S.coach = null;
S.coachRead = null;  // the last reading asked for: {bot, at, check: the state of its skill check then}
function coachCheck() { const run = S.tools && S.tools.jobs && S.tools.jobs.skills; return run ? run.state : ""; }
async function loadCoach() {
  const name = S.bot;
  S.coachRead = { bot: name, at: Date.now(), check: coachCheck() };
  const out = await call("coach", name);
  if (S.view !== "bot" || S.bot !== name) return;
  S.coach = out;
  if (S.tab === "coach") keepFocus(() => put($("#coach-page"), coachHTML()));
  else if (S.tab === "overview") drawCoachLine();
}
// Reads again at most once a minute, or at once when a skill check has just ended.
function refreshCoach() {
  const last = S.coachRead;
  if (!last || last.bot !== S.bot || Date.now() - last.at >= 60000 || last.check !== coachCheck()) loadCoach();
}
function coachValue(skill) {
  if (!skill.checked || skill.value == null) return "not checked yet";
  const unit = skill.unit ? " " + skill.unit : "";
  return `${num(skill.value, 2)}${unit} (bar ${skill.lower_is_better ? "at most" : "at least"} ${num(skill.bar, 2)}${unit})`;
}
// A hint's button: where its advice is done (a setting, the Rewards tab, or the skill check).
function coachButton(hint, i) {
  const button = (attrs, words) => `<button type="button" class="btn small" id="coach-go-${i}" ${attrs}>${words}</button>`;
  if (hint.open === "rewards") return button('data-tab="rewards"', "Open the Rewards tab");
  if (hint.open === "skills") return button('data-tool="skills"', "Run a skill check");
  const item = settingItem(hint.open);
  return button(`data-coachset="${esc(hint.open)}"`, `Go to ${esc((item && item.title) || "the setting")}`);
}
function coachHTML() {
  const c = S.coach;
  if (!c) return `<div class="muted">Reading its skill checks and training…</div>`;
  if (c.error) return troubleHTML(c, { bot: S.bot, key: "coach" });
  const stage = s => {
    const now = c.checked && s.key === c.current;
    const state = s.passed ? "done" : now ? "now" : "";
    const word = !c.checked ? "Not checked" : s.passed ? "Done" : now ? "Now" : "Later";
    return `<div class="card coach-stage ${state}">
      <div class="row" style="justify-content:space-between;"><b>${esc(s.name)}</b><span class="cap muted">${word}</span></div>
      <div class="muted" style="font-size:13px;">${esc(s.about)}</div>
      ${s.skills.map(k => `<div class="coach-skill"><span>${esc(k.label)}</span><span class="${k.above ? "ok" : "muted"}">${k.above ? "above the bar" : esc(coachValue(k))}</span></div>`).join("")}
    </div>`;
  };
  const hints = (c.hints || []).map((h, i) => `<div class="card coach-hint"><b>${esc(h.title)}</b><div class="muted" style="font-size:13px;">${codeMarks(esc(h.text))}</div><div style="font-size:13px;"><b>Try:</b> ${codeMarks(esc(h.try))}</div><div>${coachButton(h, i)}</div></div>`).join("");
  // What stopped it (its page's head says it in full) comes before any hint about how it trains.
  const b = S.data || {}, [stopped, see, tab] = b.status === "problem" ? ["It cannot start: " + (b.damaged ? "one of its files is missing or cannot be read." : "its settings file has a mistake."), "See what is wrong", "settings"]
    : endedBadly(b) ? ["A problem stopped its training. Fix that first, then carry on.", "Open the Console", "console"] : [];
  const quiet = c.too_early
    ? "Too early for hints: they need a few dozen learning updates of training."
    : "Nothing in its training looks wrong right now.";
  return `<div class="muted" style="font-size:13px;max-width:90ch;">Suggestions only: the coach never changes a setting. It reads the bot's skill checks (Tools, Skill check) and its training numbers.</div>
    ${stopped ? `<div class="banner bad" style="margin-top:12px;" data-coach-stopped><div class="grow">${stopped}</div><button type="button" class="btn small" data-tab="${tab}">${see}</button></div>` : ""}
    <div class="banner" style="margin-top:12px;"><div class="grow">${esc(c.verdict)}${c.checked ? ` <span class="muted">(skill check at ${steps(c.checked_at)} steps)</span>` : ""}</div><button type="button" class="btn small" id="coach-check" data-tool="skills">Run a skill check</button></div>
    <div class="coach-stages">${(c.stages || []).map(stage).join("")}</div>
    <div class="heading"><h2 class="display">Hints</h2><button type="button" class="btn small ghost" id="coach-again" data-act="coach-refresh">Look again</button></div>
    <div style="margin-top:12px;">${hints || (stopped ? "" : `<div class="muted" style="font-size:13px;">${quiet}</div>`)}</div>
    <div class="muted" style="font-size:13px;margin-top:8px;">How the coach decides: <button type="button" class="btn link" data-act="guide-open" data-page="coach.md">The training coach</button> in the handbook.</div>`;
}
TAB_VIEWS.coach = box => { box.innerHTML = `<div id="coach-page">${coachHTML()}</div>`; loadCoach(); };
TAB_REFRESH.coach = () => { if ($("#modal").hidden) { put($("#coach-page"), coachHTML()); refreshCoach(); } };
on("click", t => t.dataset.coachset ? openSetting(t.dataset.coachset) : SKIP);
ACTIONS["coach-refresh"] = () => loadCoach();
