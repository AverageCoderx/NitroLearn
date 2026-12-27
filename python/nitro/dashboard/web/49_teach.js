// Resources, "Teach a bot with replays": which replays, what is in them, and what learns from them. The look reads
// the files only (nitro/replay_look.py); nothing is converted, made or started before a button says so.
S.tr = null;  // { folders, own, look, name, size, count, who, open }

function teachState() { return S.tr || (S.tr = { folders: [], own: null, look: null, name: "", size: "", count: "", who: "new", open: "" }); }
const trN = x => Number(x || 0).toLocaleString("en-US");
function trTime(minutes) {
  if (minutes < 1) return "a minute";
  if (minutes < 90) return `${Math.round(minutes)} minutes`;
  return minutes < 48 * 60 ? `${Math.round(minutes / 60)} hours` : `${Math.round(minutes / 1440)} days`;
}
async function loadTeach() {
  const t = teachState();
  if (t.asking) return;
  t.asking = true;
  const own = await call("replays_own"), look = await call("replays_looking");
  t.own = own.error ? { folders: [] } : own;
  if (look.state && look.state !== "none") { t.look = look; t.folders = look.folders; }
  drawTeach(); followLook();
}
function drawTeach() { const box = $("#teach"); if (box) keepFocus(() => { box.outerHTML = teachPageHTML(); }); }
// Looks through the chosen folders at once: nobody has to ask for it.
async function lookThrough(folders) {
  const t = teachState();
  t.folders = folders; t.size = ""; t.count = ""; t.open = "";
  if (!folders.length) { t.look = null; await call("replays_stop"); return drawTeach(); }
  const out = await call("replays_look", folders);
  if (out.error) { t.look = null; toast(out, true); return drawTeach(); }
  t.look = out;
  drawTeach();
  return followLook();
}
async function followLook() {
  const t = teachState();
  if (t.following) return;
  t.following = true;
  while (t.look && t.look.state === "looking") {
    await new Promise(done => setTimeout(done, 400));
    const out = await call("replays_looking");
    if (!out.error && t.look) t.look = out;
    drawTeach();
  }
  t.following = false;
}

function teachPageHTML() {
  const t = teachState();
  if (!t.own) { loadTeach(); return '<section id="teach"><div class="heading"><h2 class="display">Teach a bot with replays</h2></div><div class="set-hint">Looking for your replays…</div></section>'; }
  return `<section id="teach"><div class="heading"><h2 class="display">Teach a bot with replays</h2><span class="muted grow">It copies how the players in them play, then trains on from there.</span></div>
    <div class="card pad rw-panel res-card">${teachPickHTML(t)}${t.look ? teachLookHTML(t.look) : ""}${t.look && t.look.state === "done" && t.look.good ? teachWhoHTML(t) : ""}</div></section>`;
}
// 1. Which replays.
function teachPickHTML(t) {
  const left = list => (list || []).filter(f => f.replays && !t.folders.includes(f.folder)).reduce((n, f) => n + f.replays, 0);
  const mine = left(t.own.folders), here = left(t.own.downloaded);
  const rows = t.folders.map((f, i) => `<div class="cp-folder"><span class="mono grow" title="${esc(f)}">${esc(f)}</span><button type="button" class="btn small" data-act="tr-remove" data-i="${i}">Remove</button></div>`).join("");
  const first = !t.folders.length;
  return `<div class="tr-step"><h3>${first ? "Which replays?" : "Your replays"}</h3>${rows ? `<div class="cp-list">${rows}</div>` : ""}
    <div class="row">${mine ? `<button type="button" class="btn ${first ? "primary" : "small"}" data-act="tr-own">${first ? `My own (${trN(mine)} in Rocket League's folder)` : "Add Rocket League's own folder"}</button>` : ""}
      <button type="button" class="btn ${first && !mine ? "primary" : first ? "" : "small"}" data-act="tr-add">${first ? "Choose a folder…" : "Add another folder…"}</button>
      ${here ? `<button type="button" class="btn ${first ? "" : "small"}" data-act="tr-here">${first ? `The best players' games you downloaded (${trN(here)})` : "Add the downloaded games"}</button>` : ""}
      ${first ? `<button type="button" class="btn" data-resjump="download">${here ? "Download more" : "Download games of the best players"}</button>` : ""}</div>
    ${first && !mine ? '<div class="muted small">Rocket League\'s own folder holds none yet. In the game, Match History, Save Replay puts one there.</div>' : ""}
    ${first ? '<div class="muted small">A bot learns what it sees: your own games teach it your level, the downloaded ones are all by Supersonic Legends.</div>' : ""}</div>`;
}
// 2. What is in them.
function teachLookHTML(k) {
  if (k.state === "failed") return troubleHTML({ why: k.why }, { key: "look" });
  if (k.state !== "done") {
    const share = k.total ? k.done / k.total : 0;
    return `<div class="tr-step"><h3>${k.state === "stopped" ? "Stopped" : `Looking through ${trN(k.total)} replays`}</h3><div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(100 * share)}"><span style="width:${(100 * share).toFixed(1)}%"></span></div>
      <div class="muted small">${trN(k.done)} read${k.seconds_left ? `, about ${trTime(k.seconds_left / 60)} left` : ""}. Only the files are read, nothing is converted.</div></div>`;
  }
  const inside = (k.nested || []).reduce((n, f) => n + f.replays, 0);
  const more = inside ? `<div class="banner"><span class="grow">${trN(inside)} more are in ${k.nested.length === 1 ? "a folder" : `${trN(k.nested.length)} folders`} inside ${k.folders.length === 1 ? "this one" : "these"} (${k.nested.slice(0, 3).map(f => esc(f.name)).join(", ")}${k.nested.length > 3 ? ", …" : ""}).</span><button type="button" class="btn small" data-act="tr-inside">Take those too</button></div>` : "";
  if (!k.found) return more || '<div class="banner warn">There are no replays in there: files whose names end in .replay.</div>';
  const stats = Object.entries(k.sizes).map(([size, n]) => `<div class="stat"><div class="k">${size} games</div><div class="v display">${trN(n)}</div>${k.hours[size] ? `<div class="muted small">${k.hours[size] < 2 ? `${trN(Math.max(1, Math.round(60 * k.hours[size])))} minutes` : `${trN(Math.round(k.hours[size]))} hours`} of play</div>` : '<div class="muted small">converted already</div>'}</div>`).join("");
  const bad = k.bad.reduce((n, b) => n + b.count, 0);
  const list = k.bad.map(b => `<div class="tr-bad"><button type="button" class="want-head" data-trbad="${b.why}" aria-expanded="${teachState().open === b.why}">${ICON.chev}<b>${trN(b.count)} ${esc(b.what)}</b><span class="muted">${esc(b.about)}</span></button>${teachState().open === b.why ? `<div class="mono tr-files">${b.files.map(esc).join("<br>")}${b.count > b.files.length ? `<br>and ${trN(b.count - b.files.length)} more` : ""}</div>` : ""}</div>`).join("");
  return `<div class="tr-step"><h3>What is in them</h3><div class="row tr-stats">${stats || '<span class="muted">Nothing a bot can learn from.</span>'}</div>
    ${k.first ? `<div class="muted small">Played ${k.first === k.last ? esc(k.first) : `from ${esc(k.first)} to ${esc(k.last)}`}. The files do not say the players' ranks.</div>` : ""}
    ${bad ? `<div class="tr-left"><div><b>${trN(bad)} of ${trN(k.found)} are left out.</b> <span class="muted">Your files stay as they are.</span></div>${list}</div>` : `<div class="muted small">All ${trN(k.found)} can be used.</div>`}${more}</div>`;
}
// 3. What learns from them.
function teachSize(t) { const all = t.look.sizes; return t.size && all[t.size] ? t.size : Object.keys(all).sort((a, b) => all[b] - all[a])[0]; }
function teachCount(t) {
  const most = t.look.sizes[teachSize(t)], raw = String(t.count).trim().replace(/[,_ ]/g, "");
  return !raw ? most : /^\d+$/.test(raw) && Number(raw) > 0 ? Math.min(Number(raw), most) : null;
}
function teachWait(t) {
  const k = t.look, size = teachSize(t), count = teachCount(t);
  if (count == null) return "Type how many as a whole number, or leave it empty for all.";
  const key = `${k.folders.join("|")} ${size} ${count}`, plan = t.plan && t.plan.key === key ? t.plan : null;
  if (!plan) { askTeachPlan(key, size, count); return "Working out how long that takes…"; }
  const long = plan.slow && plan.minutes > 600 ? " Without a graphics card that is long: a few hundred replays are a good start." : "";
  return `The copying takes about ${trTime(plan.minutes)} on this PC${plan.guess ? " (a guess until the first ones are done)" : ""}. You can stop it at any time, and it carries on where it was.${plan.building ? " Included, once on this PC: about 3 minutes to build the converter." : ""}${long}${trSmall() ? " Its brain is Small, the right size without a strong graphics card." : ""}`;
}
// The brain this PC suits, as the new-bot page advises it.
function trSmall() { return pcBrain() ? pcBrain() === "small" : noCard(); }
async function askTeachPlan(key, size, count) {
  const t = teachState();
  if (t.planKey === key) return;
  t.planKey = key;
  const out = await call("teach_plan", size, count);
  if (t.planKey !== key) return;
  t.planKey = ""; t.plan = out.error ? { key, minutes: 0, guess: true } : { key, ...out };
  const line = $("#tr-wait");
  if (line) line.textContent = teachWait(t);
}
function teachWhoHTML(t) {
  const k = t.look, size = teachSize(t), sizes = Object.keys(k.sizes);
  const old = homeBots().filter(b => b.status !== "problem" && (b.saves || !botRuns(b)) && k.sizes[`${b.team_size}v${b.team_size}`]);
  const picked = old.find(b => b.name === t.bot) || old[0], empty = picked && !picked.saves;
  const seg = old.length ? `<div class="seg" data-seg="trwho" role="group" aria-label="What learns from them">${[["new", "A new bot"], ["old", "A bot I have"]].map(([id, text]) => `<button type="button" data-v="${id}" aria-pressed="${t.who === id}">${text}</button>`).join("")}</div>` : "";
  const few = k.sizes[size] < 50 ? `<div class="banner warn small">Only ${trN(k.sizes[size])} ${size} ${k.sizes[size] === 1 ? "game" : "games"}: enough to see it work, too few to learn much. A few hundred is a start; the best players' games are a download away.</div>` : "";
  const body = t.who === "old" && old.length ? `<div class="row tr-form"><label class="f">Bot<select id="tr-bot" class="field">${old.map(b => `<option ${b.name === t.bot ? "selected" : ""}>${esc(b.name)}</option>`).join("")}</select></label><button type="button" class="btn primary" data-act="tr-old">${empty ? "Let it copy them first" : "Let it copy them while it trains"}</button></div>
      <div class="muted small">${empty ? "It has no save yet, so it copies these players first and trains on from there. That waits for Apply." : "A part of its learning then copies these players; the rest of its training stays. The replays are converted first, in the background. It waits for Apply, and you can switch it off again."}</div>`
    : `<div class="row tr-form"><label class="f">Name<input id="tr-name" class="field" autocomplete="off" spellcheck="false" value="${esc(t.name)}" placeholder="my-copycat"></label>
      <label class="f">Game size<select id="tr-size" class="field">${sizes.map(s => `<option ${s === size ? "selected" : ""}>${s}</option>`).join("")}</select></label>
      <label class="f">How many replays<input id="tr-count" class="field" inputmode="numeric" value="${esc(t.count)}" placeholder="all ${trN(k.sizes[size])}"></label>
      <button type="button" class="btn primary" data-act="tr-make">Make the bot</button></div>${few}
      <div class="muted small" id="tr-wait">${esc(teachWait(t))}</div>`;
  return `<div class="tr-step"><h3>Who learns from them?</h3>${seg}${body}</div>`;
}

const trWith = list => lookThrough([...new Set([...teachState().folders, ...(list || []).filter(f => f.replays).map(f => f.folder)])]);
ACTIONS["tr-own"] = async () => trWith(teachState().own.folders);
ACTIONS["tr-here"] = async () => trWith(teachState().own.downloaded);
ACTIONS["tr-add"] = async () => {
  const out = await call("choose_replay_folder");
  if (out.error) return toast(out, true);
  const t = teachState();
  return out.folder && !t.folders.includes(out.folder) ? lookThrough([...t.folders, out.folder]) : undefined;
};
ACTIONS["tr-remove"] = async el => lookThrough(teachState().folders.filter((_, i) => i !== Number(el.dataset.i)));
ACTIONS["tr-inside"] = async () => { const t = teachState(); return lookThrough([...t.folders, ...t.look.nested.map(f => f.folder)]); };
ACTIONS["tr-make"] = async el => {
  const t = teachState(), name = $("#tr-name").value.trim() || "my-copycat", count = teachCount(t);
  if (count == null) return toast(teachWait(t), true);
  el.disabled = true;
  const out = await call("teach_new_bot", name, teachSize(t), t.folders, count, trSmall() ? WIZ_BRAINS.find(b => b.key === "small").layers : null);
  el.disabled = false;
  if (out.error) return toast(out, true);
  t.name = "";
  await loadHome();
  await openBot(out.made);
  return modal(`<h2 class="display">${esc(out.made)} is made</h2><div>Now it can copy ${trN(count)} replays. ${esc(teachWait(t))}</div><div class="muted">Then it saves itself and stops, so you can watch how it plays before you train it.</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Later</button><button type="button" class="btn primary" data-act="tr-start">Start copying</button></div>`);
};
ACTIONS["tr-start"] = async () => { closeModal(); return ACTIONS.start(); };
ACTIONS["tr-old"] = async () => {
  const t = teachState(), bot = $("#tr-bot").value, one = homeBots().find(b => b.name === bot);
  if (!one.saves) return teachFirst(bot, t.folders);
  const out = await call("stage", bot, "replay_mix.enabled", true);
  if (out.error) return toast(out, true);
  const size = `${one.team_size}v${one.team_size}`;
  if (t.look.sizes[size] > (t.look.ready[size] || 0)) {
    const began = await call("convert_start", t.folders, 0);
    toast(began.error ? began : "The replays are being converted now; Resources shows how far it is.", !!began.error);
  }
  await openBot(bot);
  return showTab("replays");
};
// A bot without a save copies them before it trains: only such a bot can.
async function teachFirst(bot, folders) {
  const data = await call("bot", bot);
  if (data.error) return toast(data, true);
  const items = allSections(data.settings || []).flatMap(s => s.items);
  const now = path => (data.pending || {})[path] ?? (items.find(i => i.path === path) || {}).value;
  const changes = { "pretrain.replays": [...new Set([].concat(now("pretrain.replays") || [], folders).filter(Boolean))], "pretrain.enabled": true };
  if (!Number(now("pretrain.batch_replays"))) changes["pretrain.batch_replays"] = 100;  // rounds: any number of games, converted ones too
  const out = await call("stage_together", bot, changes);
  if (out.error) return toast(out, true);
  return DO.open_setting({ bot, path: "pretrain.replays" }).then(() => toast((folders.length > 1 ? "The folders are" : "The folder is") + " added. Press Apply to keep it."));
}
SEGS.trwho = value => { teachState().who = value; drawTeach(); };
on("click", t => { if (!t.dataset.trbad) return SKIP; const s = teachState(); s.open = s.open === t.dataset.trbad ? "" : t.dataset.trbad; return drawTeach(); });
on("change", el => { if (el.id === "tr-size") teachState().size = el.value; else if (el.id === "tr-bot") teachState().bot = el.value; else return SKIP; return drawTeach(); });
on("input", el => {
  const t = teachState();
  if (el.id === "tr-name") t.name = el.value;
  if (el.id === "tr-count") { t.count = el.value; $("#tr-wait").textContent = teachWait(t); }
});
// From elsewhere (a finished download, the new-bot form): the page, with these folders looked through.
async function teachWith(folders) {
  goTo("resources");
  const t = teachState();
  if (!t.own) { const own = await call("replays_own"); t.own = own.error ? { folders: [] } : own; t.asking = true; }
  if (folders && folders.length) await lookThrough(folders);
  setTimeout(() => resJump("teach"), 50);
}
COMMANDS.push({ id: "teach-replays", label: "Teach a bot with replays", keywords: "replay replays learn copy pros players my replays folder what is in my replays bot that plays like my replays like me like a pro", about: "looks through them, then makes the bot", run: () => teachWith() });
