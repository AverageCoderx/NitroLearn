// The Coach, on the Overview: hints above the charts when its training looks stalled, farmed, too certain or held back
// by its learning rate, and beside them its skills, a plan in four stages (basics, shooting, air play, duels and reads)
// read from its skill checks. It only suggests: nothing here changes a setting.
S.coach = null;
S.coachRead = null;  // the last reading asked for: {bot, at, check: the state of its skill check then}
function coachCheck() { const jobs = (S.tools && S.tools.jobs) || {}, run = [jobs.measure, jobs.skills].find(j => j && j.state === "running") || jobs.measure || jobs.skills; return run ? run.state : ""; }
async function loadCoach() {
  const name = S.bot;
  S.coachRead = { bot: name, at: Date.now(), check: coachCheck() };
  const out = await call("coach", name);
  if (S.view !== "bot" || S.bot !== name) return;
  S.coach = out;
  drawCoach();
}
// Reads again at most once a minute, or at once when a skill check has just ended.
function refreshCoach() {
  const last = S.coachRead;
  if (!last || last.bot !== S.bot || Date.now() - last.at >= 60000 || last.check !== coachCheck()) loadCoach();
}
function coachValue(skill) {
  if (!skill.shown) return "not checked yet";
  return `${skill.shown[0]}, bar ${skill.lower_is_better ? "under" : "over"} ${skill.shown[1]}`;
}
// A hint's button: where its advice is done (a setting, the Rewards tab, or the skill check).
function coachButton(hint, i) {
  const button = (attrs, words) => `<button type="button" class="btn small" id="coach-go-${i}" ${attrs}>${words}</button>`;
  if (hint.open === "rewards") return button('data-tab="rewards"', "Open the Rewards tab");
  if (hint.open === "skills") return button('data-tool="measure"', "Measure it");
  const item = settingItem(hint.open);
  return button(`data-coachset="${esc(hint.open)}"`, `Go to ${esc((item && item.title) || "the setting")}`);
}
function drawCoach() {
  if (!$("#ov-plan") || !S.data) return;
  keepFocus(() => { put($("#ov-coach"), hintsHTML()); put($("#ov-plan"), planHTML()); });
}
// What looks wrong in its training, each with what to try; nothing without any: no hints is no proof that all is well.
function hintsHTML() {
  const hints = (S.coach && S.coach.hints) || [];
  return hints.map((h, i) => `<section class="coach-hint" data-hint="${esc(h.kind)}"><div class="grow"><b>${esc(h.title)}.</b> ${codeMarks(esc(h.text))}<div><b>Try:</b> ${codeMarks(esc(h.try))}</div></div>${coachButton(h, i)}</section>`).join("");
}
// Its skills by stage, the one it is at open.
function planHTML() { return skillsHTML() + coachNotesHTML(); }
// What is worth knowing but no alarm: a line each, its advice folded.
function coachNotesHTML() {
  return ((S.coach && S.coach.notes) || []).map(h => `<details class="muted sv-note" data-note="${esc(h.kind)}"><summary>${esc(h.title)}</summary><p>${esc(h.text)}</p><p>${esc(h.try)}</p></details>`).join("");
}
function skillsHTML() {
  const c = S.coach, b = S.data;
  const busy = coachCheck() === "running";
  const off = busy ? "It is being checked now" : !b.saves ? needsSaveWord(b) : "";
  const head = `<div class="heading"><h2 class="display">Skills</h2><button type="button" class="btn small" id="coach-check" data-tool="measure" ${off && !busy ? `disabled title="${esc(off)}"` : ""}>${busy ? "Checking…" : c && c.checked ? "Check again" : "Check its skills"}</button></div>`;
  if (!c) return head + '<div class="muted">Reading its skill checks…</div>';
  if (c.error) return head + troubleHTML(c, { bot: S.bot, key: "coach" });
  if (!c.checked) return `${head}<div class="muted sv-note">Nine short drills say what it can do: reach the ball, land, collect boost, score, save, hit it in the air, kickoffs, 50/50s, balls off the wall.${b.saves ? "" : " " + esc(needsSaveWord(b))}</div>`;
  const stage = s => {
    const now = s.key === c.current, has = s.skills.filter(k => k.above).length;
    return `<details class="coach-stage${s.passed ? " done" : now ? " now" : ""}" data-stage="${esc(s.key)}" ${now ? "open" : ""}><summary><b>${esc(s.name)}</b><span class="num">${has} of ${s.skills.length}</span></summary>
      ${s.skills.map(k => `<div class="coach-skill"><span>${esc(k.label)}</span><span class="${k.above ? "ok" : "muted"}">${k.above ? "has it" : esc(coachValue(k))}</span></div>`).join("")}
      <p class="muted">${esc(s.about)}</p></details>`;
  };
  return `${head}<div class="sv-note" id="coach-verdict">${esc(c.verdict)} <span class="muted">Checked at ${steps(c.checked_at)} steps.</span></div><div class="coach-stages">${c.stages.map(stage).join("")}</div>
    <div class="muted sv-note"><button type="button" class="btn link" data-act="guide-open" data-page="coach.md">What the drills and hints go by</button></div>`;
}
async function showPlan() {
  await loadCoach();
  const box = $("#ov-coach > *") || $("#ov-plan"), band = $("#band");
  if (box) window.scrollBy(0, box.getBoundingClientRect().top - (band ? band.getBoundingClientRect().bottom : 0) - 12);
}
on("click", t => t.dataset.coachset ? openSetting(t.dataset.coachset) : SKIP);
