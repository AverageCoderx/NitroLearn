// The Bots page with many bots: folders in the list (bot_folders.py: for this list only), and several bots at once.
// Both show from as many bots as the find box does.
S.picked = null;  // the names chosen while several are chosen, else null
function botFolders() { return (S.home && S.home.folders) || {}; }
function shutFolders() { return ((S.home && S.home.prefs) || {}).garage_shut || []; }
function folderNames() { return [...new Set(Object.values(botFolders()))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" })); }
// The rows in the order they show: the folders on top, each folder's bots under its heading, then the bots in none.
// A bot at work is seen whatever folder is shut, and so is every bot while something is looked for.
function inFolders(rows) {
  const of = botFolders(), parts = [], rest = rows.filter(b => !of[b.name]);
  for (const folder of folderNames()) {
    const all = rows.filter(b => of[b.name] === folder), shut = shutFolders().includes(folder) && !S.garageFind;
    if (all.length) parts.push({ folder, all, shut, rows: shut ? all.filter(botRuns) : all });
  }
  return [...parts, { folder: "", rows: rest, last: parts.length > 0 && rest.length > 0 }];
}
function folderHead(part) {
  if (!part.folder) return part.last ? '<div class="g-folder"><span class="cap muted">In no folder</span></div>' : "";
  const id = esc(part.folder.replace(/\W/g, "-")), name = esc(part.folder);
  return `<div class="g-folder"><button type="button" class="g-turn" id="gf-${id}" data-act="folder-turn" data-folder="${name}" aria-expanded="${!part.shut}">${ICON.chev}<span class="display">${name}</span><span class="cap muted">${botCount(part.all.length)}</span></button><button type="button" class="btn small ghost" id="gfe-${id}" data-act="folder-edit" data-folder="${name}">Change…</button></div>`;
}
function bayRows(parts) {
  return parts.map(p => folderHead(p) + p.rows.map(b => `<div class="botcard${S.picked ? " picking" : ""}" data-bot="${esc(b.name)}"></div>`).join("")).join("");
}
function pickHTML(b) {
  return S.picked ? `<label class="g-pick"><input type="checkbox" id="pick-${esc(b.name)}" data-pick="${esc(b.name)}" ${S.picked.has(b.name) ? "checked" : ""}><span class="sr">Choose ${esc(b.name)}</span></label>` : "";
}
ACTIONS["folder-turn"] = async el => {
  const name = el.dataset.folder, shut = shutFolders(), now = shut.includes(name) ? shut.filter(f => f !== name) : [...shut, name];
  if (S.home) S.home.prefs = Object.assign({}, S.home.prefs, { garage_shut: now });
  drawGarage();
  const out = await call("set_pref", "garage_shut", now);
  if (out.error) toast(out, true);
};

ACTIONS["folder-edit"] = el => {
  const name = el.dataset.folder, n = Object.values(botFolders()).filter(f => f === name).length;
  modal(`<h2 class="display">The folder ${esc(name)}</h2>
    <label class="f">Name<input id="gfn" class="field" type="text" maxlength="40" autocomplete="off" value="${esc(name)}"></label>
    <div class="muted">Take it away leaves its ${botCount(n)} in the list, in no folder. No bot is deleted.</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn" data-act="folder-away" data-folder="${esc(name)}">Take it away</button><button type="button" class="btn primary" data-act="folder-name" data-folder="${esc(name)}">Rename</button></div>`);
};
async function refolder(from, to) {
  const out = await call("put_in_folder", Object.keys(botFolders()).filter(b => botFolders()[b] === from), to);
  if (out.error) return toast(out, true);
  closeModal();
  if (S.home) S.home.folders = out.folders;
  drawGarage();
}
ACTIONS["folder-away"] = el => refolder(el.dataset.folder, "");
ACTIONS["folder-name"] = el => { const to = $("#gfn").value.trim(); return to ? refolder(el.dataset.folder, to) : $("#gfn").focus(); };

// ---------- sorting by what is asked for ----------
// Room on the disk and strength are worked out only for a list sorted by them, and again after five minutes.
function sortByMeasure(rows, sort) {
  const held = S.measures;
  if (!held || (!held.asking && performance.now() - held.at > 300000)) {
    S.measures = Object.assign({ bytes: {}, strength: {} }, held, { asking: true, at: performance.now() });
    call("bot_measures").then(out => {
      S.measures = { ...(out.error ? S.measures : out), asking: false, at: performance.now() };
      if (out.error) toast(out, true);
      if (S.view === "home") drawGarage();
    });
  }
  const of = S.measures[sort === "room" ? "bytes" : "strength"];
  rows.sort((a, b) => (of[b.name] ?? -Infinity) - (of[a.name] ?? -Infinity) || 0);
}
function measureWord(b) {
  const sort = homeBots().length > FIND_FROM ? garageSort() : "", m = S.measures;
  if (sort !== "room" && sort !== "strength") return "";
  if (!m || (m.asking && !(b.name in m.bytes))) return "Looking…";
  if (sort === "room") return b.name in m.bytes ? gigabytes(m.bytes[b.name]) + " on the disk" : "";
  return b.name in m.strength ? "Ladder rating " + m.strength[b.name] : "No Ladder matches yet";
}

// ---------- several at once ----------
function shownNames() { return [...document.querySelectorAll(".botcard")].map(el => el.dataset.bot); }
function pickBar() {
  if (!S.picked) return '<button type="button" class="btn small" id="g-several" data-act="pick-on">Choose several</button>';
  const n = S.picked.size, on = [...S.picked].filter(name => botRuns(homeBot(name) || {})).length, off = n ? "" : "disabled";
  const unseen = [...S.picked].filter(name => !shownNames().includes(name)).length;
  return `<b class="display">${n} chosen</b>${unseen ? `<span class="muted">${unseen} of them not in sight</span>` : ""}
    <button type="button" class="btn small" id="gp-all" data-act="pick-all">All that show</button>
    <button type="button" class="btn small" id="gp-stop" data-act="pick-stop" ${on ? "" : "disabled"}>${ICON.stop}Stop and save${on ? " " + on : ""}</button>
    <button type="button" class="btn small" id="gp-folder" data-act="pick-folder" ${off}>Move to a folder…</button>
    <button type="button" class="btn small danger" id="gp-delete" data-act="pick-delete" ${off}>Delete…</button>
    <button type="button" class="btn small ghost" id="gp-off" data-act="pick-off">Done</button>`;
}
function drawPickBar(bots) {
  if (S.picked) S.picked = new Set([...S.picked].filter(name => bots.some(b => b.name === name)));  // gone meanwhile
  put($("#g-pickbar"), pickBar());
}
ACTIONS["pick-on"] = () => { S.picked = new Set(); drawGarage(); };
ACTIONS["pick-off"] = () => { S.picked = null; drawGarage(); };
ACTIONS["pick-all"] = () => { S.picked = new Set(shownNames()); drawGarage(); };  // these and no others
// One bot chosen or not; with Shift every one from the last pressed to this one too.
let pickedLast = "", pickShift = false;
document.addEventListener("click", e => { pickShift = e.shiftKey; }, true);
function pickOne(name, on) {
  const all = shownNames(), from = pickShift ? all.indexOf(pickedLast) : -1, to = all.indexOf(name);
  for (const one of from < 0 ? [name] : all.slice(Math.min(from, to), Math.max(from, to) + 1)) if (on) S.picked.add(one); else S.picked.delete(one);
  pickedLast = name;
  drawGarage();
}
on("change", el => {
  if (!el.dataset.pick) return SKIP;
  if (S.picked) pickOne(el.dataset.pick, el.checked);
});
// While several are chosen, a press on a bot's row chooses it instead of opening it.
document.addEventListener("click", e => {
  const bay = S.picked && e.target.closest && e.target.closest(".botcard .bay");
  if (!bay) return;
  e.preventDefault(); e.stopPropagation();
  pickOne(bay.dataset.bot, !S.picked.has(bay.dataset.bot));
}, true);
// Asks for one bot after the other; what did not work is said by bot, the rest is done.
async function eachPicked(names, ask) {
  const failed = [];
  for (const name of names) { const out = await ask(name); if (out.error) failed.push(`${name}: ${tidy(out.error)}`); }
  if (failed.length) toast({ error: failed.slice(0, 3).join(" ") + (failed.length > 3 ? ` And ${failed.length - 3} more.` : ""), details: failed.length > 3 ? failed.join("\n") : "" }, true);
  return names.length - failed.length;
}
const botCount = n => `${n} ${n === 1 ? "bot" : "bots"}`;
ACTIONS["pick-stop"] = async () => {
  const names = [...S.picked].filter(name => botRuns(homeBot(name) || {})), done = await eachPicked(names, name => call("stop", name));
  if (done) toast(`${botCount(done)} ${done === 1 ? "saves and stops" : "save and stop"} after this step.`);
  return refreshGarage();
};
ACTIONS["pick-folder"] = () => {
  const names = folderNames();
  modal(`<h2 class="display">Move ${botCount(S.picked.size)} to a folder</h2>
    <div class="muted">Folders are for this list only: nothing moves on the disk.</div>
    <label class="f">Folder<input id="gp-name" class="field" type="text" maxlength="40" autocomplete="off" placeholder="A new name, or one of those below"></label>
    ${names.length ? `<div class="row">${names.map(name => `<button type="button" class="btn small" data-act="pick-name" data-folder="${esc(name)}">${esc(name)}</button>`).join("")}</div>` : ""}
    <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn" data-act="folder-out">Take out of folders</button><button type="button" class="btn primary" data-act="folder-go">Move</button></div>`);
};
ACTIONS["pick-name"] = el => { $("#gp-name").value = el.dataset.folder; $("#gp-name").focus(); };
async function moveTo(folder) {
  const names = [...S.picked || []], out = await call("put_in_folder", names, folder);
  if (out.error) return toast(out, true);
  closeModal(); S.picked = null;
  if (S.home) S.home.folders = out.folders;
  toast(folder ? `${botCount(names.length)} in ${folder}.` : `${botCount(names.length)} out of folders.`);
  drawGarage();
}
ACTIONS["folder-go"] = () => { const name = $("#gp-name").value.trim(); return name ? moveTo(name) : $("#gp-name").focus(); };
ACTIONS["folder-out"] = () => moveTo("");
ACTIONS["pick-delete"] = () => {
  const names = [...S.picked], n = names.length;
  modal(`<h2 class="display">Delete ${botCount(n)}?</h2>
    <div>They go to <b>Deleted bots</b>, at the foot of this page, with their settings, saves, notes and recorded games. You can put them back from there. <span class="muted">Their disk space comes back only when you press Delete for good there.</span></div>
    <div class="apply-list">${names.map(name => `<div><b>${esc(name)}</b><span class="mono v">${steps((homeBot(name) || {}).agent_steps)} steps</span></div>`).join("")}</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Keep them</button><button type="button" class="btn danger" id="gp-go" data-act="delete-picked" data-names="${esc(JSON.stringify(names))}">Delete ${botCount(n)}</button></div>`);
};
ACTIONS["delete-picked"] = async el => {
  const names = JSON.parse(el.dataset.names), gone = [];
  closeModal();
  await eachPicked(names, async name => { const out = await call("delete_bot", name, false); if (!out.error) gone.push(out); return out; });
  S.picked = null;
  if (gone.length) deletedToast(gone);
  return refreshGarage();
};
