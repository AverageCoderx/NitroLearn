// The Rewards tab: the bot's rewards and their options, what each reward pays, trying rewards on the saved bot, the
// Add reward list and reward sets.
const WINDOWS = [[60, "Last minute"], [600, "10 minutes"], [3600, "Hour"]];
function kindOf(name) {
  return ((S.rw && S.rw.catalog) || []).find(k => k.name === name) || { name, title: name, about: "", params: [], every_step: false, group: false };
}

S.rwPast = {}; S.rwNerd = {}; S.rwCatNerd = {}; S.rwCatGroup = ""; S.rwMoveOpen = null;
ICON.grip = '<svg width="14" height="16" viewBox="0 0 14 16" fill="currentColor" aria-hidden="true"><circle cx="4" cy="3" r="1.6"/><circle cx="10" cy="3" r="1.6"/><circle cx="4" cy="8" r="1.6"/><circle cx="10" cy="8" r="1.6"/><circle cx="4" cy="13" r="1.6"/><circle cx="10" cy="13" r="1.6"/></svg>';
const GUIDE_NAMES = { "reward.weight": "Weight", "reward.zero_sum": "Zero-sum", "reward.zero_sum.team_spirit": "Team spirit", "reward.zero_sum.opponent_scale": "Opponent share", "reward.shares": "Sorting and hiding in what each reward pays", "start.weight": "Weight (share of games)" };

const originalOf = e => (e.from != null && S.rw.original) ? S.rw.original[e.from] : null;
const isChanged = e => { const o = originalOf(e); return !o || JSON.stringify(canon(e.view)) !== JSON.stringify(canon(o)); };
// A reward's key: its name, with #2, #3, ... for a second or third of that name (its note and its place in
// the folders are kept under it; reward_layout.py).
function rewardKey(i) {
  const list = S.rw.rewards, name = keyName(list[i].view);
  const n = list.slice(0, i + 1).filter(e => keyName(e.view) === name).length;
  return name + (n > 1 ? "#" + n : "");
}
function noteKey(i) { return "reward:" + rewardKey(i); }
function shareOf(label) { return label ? (((S.rw.shares || {}).rewards) || []).find(r => r.label === label) : null; }
function alerted(label) { return (((S.rw.shares || {}).alerts) || []).some(a => a.label === label && a.level === "warning"); }

// A search's words: joined ones split (TouchBall, touch_ball: touch and ball), a last "reward" dropped.
function searchWords(query) {
  const words = String(query || "").replace(/([a-z0-9])([A-Z])/g, "$1 $2").toLowerCase().split(/[\s_-]+/).filter(Boolean);
  return words.length > 1 && /^rewards?$/.test(words[words.length - 1]) ? words.slice(0, -1) : words;
}
// Words players use for what the rewards call something else: the word they say, the rewards that are about it.
const SHOOTING = { word: "shot", names: ["velocity_ball_to_goal", "velocity_ball_to_goal_aligned"] };
const DEFENDING = { word: "defen", names: ["last_man", "out_of_position", "behind_ball", "align_ball_goal"] };
const PLAYER_WORDS = { shoot: SHOOTING, shoots: SHOOTING, shooting: SHOOTING, defend: DEFENDING, defending: DEFENDING, defense: DEFENDING, defence: DEFENDING, defender: DEFENDING, goalie: DEFENDING, goalkeeper: DEFENDING, keeper: DEFENDING, scoring: SHOOTING, score: SHOOTING };
// Whether a reward matches a search, the same in the Add reward list and in the bot's rewards: the search as
// typed, or each of its words, in its name in the file, its plain title, what it pays for or the file it comes
// from (`more`: other words of its own).
function rewardMatches(k, query, more) {
  const q = String(query || "").trim().toLowerCase();
  const texts = [k.name, k.title, k.about, k.notes, k.family].concat(more || []).map(s => String(s || "").toLowerCase());
  const said = word => texts.some(s => s.includes(word));
  return !q || said(q) || searchWords(query).every(w => { const p = PLAYER_WORDS[w]; return said(w) || !!p && (said(p.word) || p.names.includes(k.name)); });
}
// How well its title or name fits the search: 0 begins with it, 1 has every word, 2 found elsewhere.
function matchRank(k, query) {
  const words = searchWords(query), names = [k.name.replace(/_/g, " "), String(k.title).toLowerCase()];
  return names.some(s => s.startsWith(words.join(" "))) ? 0 : names.some(s => words.every(w => s.includes(w))) ? 1 : 2;
}
// `text` escaped, with each place the search found marked: the search as typed, and each of its words (those
// of one or two letters only in a search that has no longer one).
function marked(text, query) {
  const s = String(text == null ? "" : text), q = String(query || "").trim().toLowerCase();
  if (!q) return codeMarks(esc(s));
  const words = searchWords(query), long = words.filter(w => w.length > 2);
  const found = new RegExp([q, ...(long.length ? long : words)].sort((a, b) => b.length - a.length).map(w => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "gi");
  let out = "", at = 0;
  for (const m of s.matchAll(found)) { out += esc(s.slice(at, m.index)) + `<mark class="hit">${esc(m[0])}</mark>`; at = m.index + m[0].length; }
  return codeMarks(out + esc(s.slice(at)));
}
function rewardShown(e) { return rewardMatches(viewKind(e.view), S.rwQuery, [e.label || ""]); }

// What makes a reward the same as another (rewards.identity): its name; an "all of" group's parts too.
function rewardIdentity(view) {
  if (view.name === "built") return "built:" + (view.title || "");
  if (view.name !== "all_of") return view.name || null;
  const parts = (view.parts || []).map(p => JSON.stringify(canon(p))).sort();
  return parts.length ? "all_of:" + parts.join(",") : null;
}
// The rewards `list` holds more often than once and more often than the settings file does (rewards.added_copies).
function addedCopies(list) {
  const count = views => views.reduce((m, v) => { const id = rewardIdentity(v); if (id) m.set(id, (m.get(id) || 0) + 1); return m; }, new Map());
  const had = count(S.rw.original || []), now = count(list.map(e => e.view));
  return [...now].filter(([id, n]) => n > Math.max(1, had.get(id) || 0)).map(([id]) => id);
}
// ---------- taken out, and put back (the Starts tab's too: `held` is S.rw or S.st) ----------
// What is taken out is kept with the list it came from (`held.gone`), so Undo, or adding the same one again,
// brings its weight and settings back. Discard, Apply and another bot load the list anew, which forgets it.
const copyOf = value => JSON.parse(JSON.stringify(value));
const entriesOf = held => held.rewards || held.starts;
function takeOut(held, i, title, undo) {
  const [e] = entriesOf(held).splice(i, 1), gone = { from: e.from, view: copyOf(e.view), at: i };
  (held.gone = held.gone || []).push(gone);
  if (held === S.rw) (S.rwPast[S.bot] = S.rwPast[S.bot] || []).push(gone.view);
  toast(`${title} removed`, false, { label: "Undo", run: () => {
    if ((held === S.rw || held === S.st) && held.gone.includes(gone)) return undo(gone);
    toast("Too late to undo that here: the list has changed since.", true);
  } });
}
// Puts an entry among the others and says where: one from the file in the file's order, a new one after them
// (or at the place `at` it had).
function putIn(list, e) {
  const later = list.findIndex(x => x.from == null || x.from > e.from);
  const i = e.from == null ? Math.min(e.at == null ? list.length : e.at, list.length) : later < 0 ? list.length : later;
  list.splice(i, 0, { from: e.from, view: copyOf(e.view) });
  return i;
}
function putBack(held, gone) {
  const list = entriesOf(held);
  held.gone = (held.gone || []).filter(g => g !== gone);
  return putIn(list, list.some(e => e.from === gone.from) ? Object.assign({}, gone, { from: null }) : gone);
}
// The place in the settings file of one `same` finds that `list` does not hold; null when there is none.
function unusedFrom(held, list, same) {
  const i = (held.original || []).findIndex((v, at) => same(v) && !list.some(e => e.from === at));
  return i < 0 ? null : i;
}
// What was taken out and `same` finds, the newest first: as it was when removed, else as in the settings file.
function goneBefore(held, same) {
  const gone = (held.gone || []).filter(g => same(g.view)).pop();
  if (gone) return gone;
  const from = unusedFrom(held, entriesOf(held), same);
  if (from != null) return { from, view: held.original[from] };
  const past = held === S.rw && (S.rwPast[S.bot] || []).filter(same).pop();  // taken out and applied since the window opened
  return past ? { from: null, view: copyOf(past) } : null;
}
// What is open on the cards is kept by their place in the list: forgotten when the places change.
function forgetPlaces() { S.rwAbout = {}; S.rwNerd = {}; S.rw.sides = {}; }
function undoRemove(gone) {
  if (addedCopies(S.rw.rewards.concat([gone])).length) return toast(`${viewKind(gone.view).title} is in the list already.`);
  const i = putBack(S.rw, gone);
  forgetPlaces();
  return stageRewards().then(() => { if (S.view === "bot" && S.tab === "rewards") jumpToReward(i); });
}

function rewardIndex(name) { return ((S.rw && S.rw.rewards) || []).findIndex(e => e.view.name === name); }
// The kinds of reward and their texts (half a megabyte, the same for every bot): asked for once, in the
// background when a bot's page opens, then never sent again while they stay the same (api.reward_kinds).
function keepKinds(out) {
  if (!out.error) S.rwKinds = { digests: out.digests, catalog: out.catalog, blocks: out.blocks, help: out.help, guide: out.guide };
}
async function prefetchKinds() { if (!S.rwKinds) keepKinds(await call("reward_kinds")); }
async function loadRewards() {
  const bot = S.bot;
  const kinds = S.rwKinds;
  const out = withHeld(await call("rewards", bot, S.rwWindow, kinds && kinds.digests), kinds);
  keepKinds(out);
  if (S.bot !== bot) return;
  S.rw = out.error ? { ...out, bot } : Object.assign(out, { bot });
  if (S.view === "bot" && S.tab === "rewards") renderRewards($("#tab"));
}
function rewardsSwitchTransfer() {
  const st = (S.data && S.data.start) || {}, parts = S.data && tfItem("parts");
  return st.kind === "from" && !st.done && parts && parts.value === "all";
}
// Whether the bot still has the rewards it was made with and has not trained yet.
function rewardsUntouched() {
  const b = S.data || {};
  return !b.agent_steps && !b.saves && b.status !== "problem" && !(b.reward_changes || []).length && !(S.rw.general || []).length;
}
function renderRewards(box) {
  if (!S.rw || S.rw.bot !== S.bot) { S.rw = { bot: S.bot, loading: true }; S.rwNerd = {}; loadRewards(); }
  if (S.rw.loading) { box.innerHTML = '<div class="card empty">Loading the rewards…</div>'; return; }
  if (S.rw.error) { box.innerHTML = troubleHTML(S.rw, { bot: S.bot }); return; }
  box.innerHTML = `<div class="rw-layout">
    <div class="rw-main">
      ${rewardsUntouched() ? '<div class="muted" data-rw-ready>These rewards are ready to use. You do not have to change anything.</div>' : ""}
      <div class="settings-tools">
        <label class="search"><span class="sr">Search rewards</span>${ICON.search}<input id="rw-search" class="field" type="search" placeholder="Search rewards" title="Searches the names, what each pays for, and the folder names. Escape clears it." value="${esc(S.rwQuery)}"></label>
        <button type="button" class="btn primary small" data-act="rw-teach" title="Pick what it should learn: the rewards and starts for it are added">Teach it something</button>
        <button type="button" class="btn small" data-act="rw-add">+ Add reward</button>
        <button type="button" class="btn small rw-narrow" data-act="rw-shares" title="Goes down to each reward's share and to Try these rewards">See what they pay</button>
        <span class="rw-tools"><button type="button" class="btn small ghost" id="rw-tools" data-act="rw-tools" aria-haspopup="menu" aria-expanded="false">More…</button><span class="rw-menu" role="menu" id="rw-tools-menu" hidden>
          <button type="button" role="menuitem" data-act="rw-load">Load a reward set</button>
          <button type="button" role="menuitem" data-act="rw-save">Save or share these rewards</button>
          <button type="button" role="menuitem" data-act="rw-history" title="Every Apply is kept: see what changed, and go back to before it">Changes you made</button>
          <button type="button" role="menuitem" data-act="rw-guide">How the options work</button>
          <button type="button" role="menuitem" data-act="rw-folder-new" title="Group rewards on this page: only how this list looks">New folder…</button></span></span>
      </div>
      <div class="muted" style="font-size:13px;">${S.rw.in_file ? "" : "This bot uses the default rewards (its settings list none); a change writes them all into its settings. "}${rewardsSwitchTransfer() ? `It starts from ${esc(S.data.start.source)} taking everything: applying new rewards switches it to ${esc(S.data.start.source)}'s policy only (Settings tab, Start from another bot). ` : ""}Changes wait until you press Apply. Folders and order are for this page only and save at once.</div>
      ${fileMovedHTML(S.rw, "rewards")}
      ${(S.rw.general || []).length ? problemListHTML(S.rw.general, S.rw.general_paths) : ""}
      <div id="rw-none"></div><div id="rw-dups"></div>
      <div id="rw-list" class="rw-list"></div>
    </div>
    <aside class="rw-aside" aria-label="What each reward pays"><div id="rw-aside"></div><div id="rw-try"></div></aside>
  </div>`;
  renderRewardList(); renderShares(); loadTry();
}
// The file's rewards (or starts) changed while changes to them wait here: those no longer fit it.
function fileMovedHTML(st, what) {
  return st.file_changed ? troubleHTML({ why: `${st.file_changed}, so your waiting changes to them no longer fit. The ${what} below are the file's.` }, { look: "warn", attrs: "data-file-moved", more: `<button type="button" class="btn small strong" data-act="use-files" data-what="${what}">Use the file's</button>` }) : "";
}
ACTIONS["use-files"] = async el => {
  const bot = S.bot, out = await call("drop_waiting", bot, el.dataset.what);
  if (out.error) return toast(out, true);
  const data = await call("bot", bot);
  if (S.bot !== bot) return;
  if (el.dataset.what === "rewards") { rwSeq++; S.rw = null; } else { stSeq++; S.st = null; }
  if (!data.error) S.data = data;
  return render();
};
function renderRewardList() {
  const list = $("#rw-list");
  if (!list || !S.rw || !S.rw.rewards) return;
  const p = placed(), q = S.rwQuery.trim(), low = q.toLowerCase();
  const card = (i, where, at, of) => rewardHTML(S.rw.rewards[i], i, { key: p.keys[i], where, first: at === 0, last: at === of - 1, folders: p.folders });
  const cards = (items, where) => items.filter(i => where.hit || rewardShown(S.rw.rewards[i])).map(i => card(i, where.id, items.indexOf(i), items.length)).join("");
  const folders = p.folders.map(({ f, items }) => {
    const hit = !!q && f.name.toLowerCase().includes(low), inner = cards(items, { id: f.id, hit });
    if (q && !inner) return "";
    const open = !!q || !f.collapsed;
    return `<section class="rw-folder${open ? "" : " closed"}" data-rwfolder="${esc(f.id)}">
      <div class="rw-folder-head" data-rwdrop="${esc(f.id)}">
        <button type="button" class="rw-fold" data-rwfold="${esc(f.id)}" aria-expanded="${open}" ${q ? 'title="Open while searching"' : ""}>${ICON.chev}<span class="name">${marked(f.name, q)}</span><span class="tag">${items.length} reward${items.length === 1 ? "" : "s"}</span></button>
        <button type="button" class="btn small ghost" data-rwfolderrename="${esc(f.id)}" aria-label="Rename the folder ${esc(f.name)}">Rename</button>
        <button type="button" class="iconbtn" data-rwfolderdel="${esc(f.id)}" title="Delete the folder (its rewards stay, out of any folder)" aria-label="Delete the folder ${esc(f.name)}">${ICON.trash}</button>
      </div>
      ${open ? `<div class="rw-folder-body" data-rwdrop="${esc(f.id)}">${inner || '<div class="rw-drop-hint">Empty. Drag rewards here, or use a reward\'s "Move to…".</div>'}</div>` : ""}
    </section>`;
  }).join("");
  const loose = cards(p.loose, { id: "", hit: false });
  const looseHead = p.folders.length && (loose || !q) ? `<div class="rw-loose-head" data-rwdrop=""><span class="name">Not in a folder</span><span class="tag">${p.loose.length}</span></div>` : "";
  const looseHint = p.folders.length && !p.loose.length && !q ?'<div class="rw-drop-hint">Drag a reward here to take it out of its folder.</div>' : "";
  const html = folders || loose || looseHint ? folders + looseHead + `<div class="rw-loose" data-rwdrop="">${loose || looseHint}</div>` : q ? '<div class="empty">No reward matches that search.</div>' : "";
  const paid = S.rw.rewards.some(e => e.view.enabled !== false);
  put($("#rw-none"), paid ? "" : `<div class="banner warn" role="alert"><span><b>Nothing pays this bot.</b> ${S.rw.rewards.length ? "Every reward is switched off" : "It has no rewards"}, so it would train without learning anything. Pick what it should learn, or add rewards yourself.</span></div>`);
  keepFocus(() => put(list, html));
  renderDuplicates();
  builtAfterRender();
}

// ---------- folders and order: a view only, kept in the bot's folder (reward_layout.py), no Apply ----------
function rwLayout() { if (!S.rw.layout) S.rw.layout = { folders: [], loose: [] }; return S.rw.layout; }
// The rewards as the list shows them: each folder with its rewards (their places in S.rw.rewards), then the
// rewards in no folder, those the layout does not name last, in the settings' order.
function placed() {
  const keys = S.rw.rewards.map((e, i) => rewardKey(i)), at = new Map(keys.map((k, i) => [k, i])), used = new Set();
  const take = list => (list || []).filter(k => at.has(k) && !used.has(k) && used.add(k)).map(k => at.get(k));
  const folders = rwLayout().folders.map(f => ({ f, items: take(f.rewards) }));
  const loose = take(rwLayout().loose);
  keys.forEach((k, i) => { if (!used.has(k)) loose.push(i); });
  return { folders, loose, keys };
}
// The layout with every reward shown in its place; keys of rewards not shown now (one removed, waiting for
// Apply) stay where they were, so a Discard brings them back to their folder.
function layoutNow() {
  const p = placed(), shown = new Set(p.keys), L = rwLayout();
  const rest = list => (list || []).filter(k => !shown.has(k));
  return {
    folders: p.folders.map(({ f, items }) => Object.assign({}, f, { rewards: items.map(i => p.keys[i]).concat(rest(f.rewards)) })),
    loose: p.loose.map(i => p.keys[i]).concat(rest(L.loose)),
  };
}
function listOf(L, where) { if (!where) return L.loose; const f = L.folders.find(x => x.id === where); return f ? f.rewards : null; }
function folderOf(key) { const f = rwLayout().folders.find(x => (x.rewards || []).includes(key)); return f || null; }
let rwLayoutSeq = 0;
async function saveLayout(L) {
  const bot = S.bot, seq = ++rwLayoutSeq, was = S.rw.layout;
  S.rw.layout = L; renderRewardList(); renderShares(); renderTry();
  const out = await call("set_reward_layout", bot, L);
  if (seq !== rwLayoutSeq || S.bot !== bot || !S.rw) return out;
  if (out.error) { S.rw.layout = was; toast(out, true); }
  else S.rw.layout = out.layout;
  renderRewardList(); renderShares(); renderTry();
  return out;
}
// Moves the reward `key` into the folder `to` ("" for no folder), before the reward `before` (null: at the end).
function moveReward(key, to, before) {
  if (before === key) return;
  const L = layoutNow();
  L.folders.forEach(f => { f.rewards = f.rewards.filter(k => k !== key); });
  L.loose = L.loose.filter(k => k !== key);
  const list = listOf(L, to);
  if (!list) return;
  const at = before ? list.indexOf(before) : -1;
  list.splice(at < 0 ? placedCount(to) : at, 0, key);
  return saveLayout(L);
}
// How many rewards of the list `where` show now (its keys of rewards not shown come after them).
function placedCount(where) {
  const p = placed();
  if (!where) return p.loose.length;
  const f = p.folders.find(x => x.f.id === where);
  return f ? f.items.length : 0;
}
// Moves the reward `key` one place up (-1) or down (1) in its list.
function stepReward(key, by) {
  const L = layoutNow(), f = L.folders.find(x => x.rewards.includes(key)), list = f ? f.rewards : L.loose;
  const at = list.indexOf(key), to = at + by;
  if (at < 0 || to < 0 || to >= placedCount(f ? f.id : "")) return;
  list.splice(at, 1); list.splice(to, 0, key);
  return saveLayout(L);
}
function folderModal(id, thenMove) {
  const f = id ? rwLayout().folders.find(x => x.id === id) : null;
  modal(`<h2 class="display">${f ? "Rename the folder" : "New folder"}</h2>
    <label class="f">Name<span class="h">Folders group the rewards on this page only: nothing changes in training, and no Apply is needed.</span><input id="rw-folder-name" class="field" type="text" autocomplete="off" maxlength="60" value="${esc(f ? f.name : "")}"></label>
    <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" data-act="rw-folder-go" data-id="${esc(id || "")}" data-move="${esc(thenMove || "")}">${f ? "Rename" : "Make the folder"}</button></div>`);
  const input = $("#rw-folder-name"); input.focus(); input.select();
}
function folderGo(t) {
  const name = $("#rw-folder-name").value.replace(/\s+/g, " ").trim(), id = t.dataset.id, L = layoutNow();
  if (!name) return toast("Give the folder a name.", true);
  if (L.folders.some(f => f.id !== id && f.name.toLowerCase() === name.toLowerCase())) return toast(`There is already a folder called '${name}'.`, true);
  if (id) { const f = L.folders.find(x => x.id === id); if (f) f.name = name; }
  else {
    let n = 1; while (L.folders.some(f => f.id === "f" + n)) n++;
    const f = { id: "f" + n, name, collapsed: false, rewards: [] };
    const move = t.dataset.move;
    if (move) { L.folders.forEach(x => { x.rewards = x.rewards.filter(k => k !== move); }); L.loose = L.loose.filter(k => k !== move); f.rewards.push(move); }
    L.folders.push(f);
  }
  closeModal();
  return saveLayout(L);
}
function deleteFolder(id) {
  const L = layoutNow(), f = L.folders.find(x => x.id === id);
  if (!f) return;
  L.folders = L.folders.filter(x => x !== f);
  L.loose = L.loose.concat(f.rewards);
  toast(`Folder '${f.name}' deleted. Its rewards are back in the list, out of any folder.`);
  return saveLayout(L);
}
function foldFolder(id, open) {
  const L = layoutNow(), f = L.folders.find(x => x.id === id);
  if (!f) return;
  f.collapsed = open == null ? !f.collapsed : !open;
  return saveLayout(L);
}
// Shows the reward at place `i`: out of a closed folder and past the search, scrolled to and lit up.
async function jumpToReward(i) {
  if (!S.rw || !(S.rw.rewards || [])[i]) return;  // the file moved on: its banner says so
  const key = rewardKey(i), f = folderOf(key);
  if (S.rwQuery && !rewardShown(S.rw.rewards[i])) { S.rwQuery = ""; const box = $("#rw-search"); if (box) box.value = ""; }
  if (f && f.collapsed) foldFolder(f.id, true);
  renderRewardList();
  const card = document.querySelector(`#rw-list [data-reward="${i}"]`);
  if (!card) return;
  card.scrollIntoView({ block: "center" });
  card.classList.remove("flash"); void card.offsetWidth; card.classList.add("flash");
  card.focus({ preventScroll: true });
  setTimeout(() => card.classList.remove("flash"), 1800);
}
// After Python refused Apply: shows the first reward with a problem and says what to fix; false when none is
// known. The rewards are read again unless changes to them wait: the file may have changed since.
async function showRewardProblem() {
  const bot = S.bot, known = () => !!S.rw && S.rw.bot === bot && !!S.rw.rewards;
  if (!known() || !(S.data.reward_changes || []).length) await loadRewards();
  if (S.bot !== bot) return true;  // another bot was opened meanwhile
  const i = known() ? S.rw.rewards.findIndex(e => (e.problems || []).length) : -1;
  if (i < 0) return false;
  const e = S.rw.rewards[i], what = /^([^:]{1,40}): /.exec(e.problems[0]);
  if (S.tab !== "rewards") showTab("rewards");
  toast(`${viewKind(e.view).title}: fix its ${what ? what[1].toLowerCase().replace(/^(term|var)s\[(\d+)\]/, (m, kind, n) => `${kind === "var" ? "variable" : kind} ${+n + 1}`) : "problem"} first`, true);
  await jumpToReward(i);
  return true;
}
// The warning for a reward listed more than once (each copy pays on its own), with the one click that removes
// the extra copies, keeping the first: a change like any other, waiting for Apply.
function renderDuplicates() {
  const box = $("#rw-dups");
  if (!box) return;
  const dups = S.rw.duplicates || [];
  put(box, dups.length ? `<div class="banner warn rw-dups" role="alert"><div class="rw-dups-in">
      <b>The same reward is in this bot's settings more than once.</b>
      <span class="muted">Each copy pays on its own, so it counts ${dups.some(d => d.indexes.length > 2) ? "several times" : "twice"}. Removing the extra copy keeps the first one; it waits for Apply like any change.</span>
      ${dups.map(d => `<div class="row"><span><b>${esc(kindOf(d.name).title)}</b> · ${d.indexes.length} copies</span><button type="button" class="btn small strong" data-rwdedupe="${d.indexes.join(",")}">Remove the extra cop${d.indexes.length > 2 ? "ies" : "y"}</button></div>`).join("")}
    </div></div>` : "");
}
function extraCopies() { return new Set((S.rw.duplicates || []).flatMap(d => d.indexes.slice(1))); }
function moveMenuHTML(i, place) {
  const k = viewKind(S.rw.rewards[i].view), key = place.key;
  const item = (attrs, label, off) => `<button type="button" role="menuitem" data-rwkey="${esc(key)}" ${attrs} ${off ? "disabled" : ""}>${label}</button>`;
  return `<div class="rw-menu" role="menu" aria-label="Move ${esc(k.title)}">
    ${item('data-rwmv="up"', "↑ Up", place.first)}${item('data-rwmv="down"', "↓ Down", place.last)}
    <span class="cap muted">To a folder</span>
    ${place.folders.map(({ f }) => item(`data-rwmv="to" data-to="${esc(f.id)}"`, esc(f.name) + (place.where === f.id ? " (here)" : ""), place.where === f.id)).join("")}
    ${place.folders.length ? item('data-rwmv="to" data-to=""', "No folder" + (place.where ? "" : " (here)"), !place.where) : ""}
    ${item('data-rwmv="new"', "New folder…")}
  </div>`;
}
function rwInput(i, key, value, label, extra) {
  const id = `rw-${i}-${key.replace(/\W/g, "-")}`;
  return `<label class="rw-field" for="${id}">${esc(label)}<input id="${id}" class="field mono" type="text" inputmode="decimal" data-rw="${i}" data-k="${esc(key)}" value="${esc(value == null ? "" : value)}" ${extra || ""}></label>`;
}
function rwCheck(i, key, on, label, title) {
  const id = `rw-${i}-${key.replace(/\W/g, "-")}`;
  return `<label class="rw-opt" for="${id}" ${title ? `title="${esc(title)}"` : ""}><input id="${id}" type="checkbox" data-rw="${i}" data-k="${esc(key)}" ${on ? "checked" : ""}>${esc(label)}</label>`;
}
// A reward's exact explanation: a written text when there is one, then its name and settings as the file
// holds them and its block to copy (`view`: the reward as the card has it now).
function rewardBlock(k, view) {
  const lines = ["[[rewards]]", `name = ${JSON.stringify(k.name)}`, `weight = ${tomlValue("float", view.weight) || "1.0"}`];
  (k.params || []).forEach(p => {
    const v = (view.params || {})[p.path];
    if (v != null && v !== "" && !sameValue(v, p.default)) lines.push(`${p.path} = ${tomlValue(p.kind, v)}`);
  });
  if (view.zero_sum) lines.push(`zero_sum = { team_spirit = ${tomlValue("number", view.zero_sum.team_spirit) || "0"}, opponent_scale = ${tomlValue("number", view.zero_sum.opponent_scale) || "1"} }`);
  if (k.group) lines.push(`parts = [${(view.parts || []).map(p => `{ name = ${JSON.stringify(p.name)} }`).join(", ")}]`);
  if (view.enabled === false) lines.push("enabled = false");
  if (k.built) { lines.splice(2, 0, `title = ${JSON.stringify(view.title || "")}`); lines.push(...builtBlockLines(view)); }
  return lines.join("\n");
}
function rewardNerdHTML(k, view) {
  const about = p => [SETTING_KINDS[p.kind] || p.kind, p.default != null ? "default " + tomlValue(p.kind, p.default) : p.nullable ? "may be left out" : "", limitWords(p).toLowerCase(), (p.options || []).length ? "one of " + p.options.join(", ") : ""].filter(Boolean).join(" · ");
  const settings = [["weight", "A number · default 1.0 · what the reward's pay is multiplied by"]]
    .concat((k.params || []).map(p => [p.path, about(p)]))
    .concat([["zero_sum", "Left out, or { team_spirit = 0 to 1, opponent_scale = 0 or more }"], ["enabled", "true or false · default true"]]);
  return `<div class="nerd">
    ${k.nerd ? `<div class="nerd-text">${nerdTextHTML(k.nerd)}</div>` : ""}
    ${k.notes ? `<div class="nerd-text"><p>${codeMarks(esc(k.notes))}</p></div>` : ""}
    <dl class="facts">
      <div><dt class="cap">Name in the file</dt><dd><span class="mono">${esc(k.name)}</span>, in a <span class="mono">[[rewards]]</span> block of the bot's settings file</dd></div>
      <div><dt class="cap">Paid</dt><dd>${k.every_step ? "On every step" : k.group ? "When every one of its parts pays" : "On the steps where it happens"}</dd></div>
      ${settings.map(([key, words]) => `<div><dt class="mono">${esc(key)}</dt><dd>${esc(words)}</dd></div>`).join("")}
    </dl>
    <span class="cap muted">In the bot's settings file</span>${codeBlockHTML(rewardBlock(k, view))}
  </div>`;
}
// The settings of a reward with many of them that its card leaves behind "Show … more settings": those at their
// default, or as Teach it something sets them. One shown stays shown when its value returns to the default, until "Show fewer settings".
const MANY_SETTINGS = 10;
function foldedSettings(e, key, params, taught) {
  if (params.length <= MANY_SETTINGS) return [];
  const kept = S.rwKept[key] = S.rwKept[key] || {}, values = e.view.params || {};
  params.forEach(p => {
    const v = values[p.path];
    if (v != null && v !== "" && !sameValue(v, p.default) && !(taught && sameValue(v, taught[p.path])) || (e.problems || []).some(w => w.startsWith(p.label + ":"))) kept[p.path] = true;
  });
  return params.filter(p => !kept[p.path]);
}
// What a reward would pay a step, by size, with its waiting weight; null when that cannot be said (new, another
// setting changed, a phase, a weight that was 0).
function sizeGuess(e) {
  const o = originalOf(e), paid = shareOf(e.label), was = o && builtNumber(o.weight), now = builtNumber(e.view.weight);
  const rest = v => JSON.stringify(canon(Object.assign({}, v, { weight: 0 })));
  if (!paid || !o || o.ramp || typeof was !== "number" || typeof now !== "number" || !was || rest(o) !== rest(e.view)) return null;
  return paid.size_per_step * Math.abs(now / was);
}
// A changed weight's likely share, beside the measured one, which only moves once the bot trains with it. No
// number while any other reward's pay is unknown: counted as nothing, it would point the wrong way.
function shareGuessHTML(e) {
  const share = shareOf(e.label), own = isChanged(e) ? sizeGuess(e) : null, names = (S.rw.original || []).map(keyName);
  if (own == null || new Set(names).size < names.length) return "";  // copies: their labels move when one goes
  let all = 0;
  const fresh = [], other = [];
  S.rw.rewards.filter(x => x.view.enabled !== false).forEach(x => {
    const paid = shareOf(x.label), guess = isChanged(x) ? sizeGuess(x) : paid && paid.size_per_step;
    if (guess == null) (originalOf(x) && paid ? other : fresh).push(viewKind(x.view).title);
    all += guess || 0;
  });
  const why = [fresh.length ? `${someNames(fresh)} ${fresh.length === 1 ? "is" : "are"} new` : "", other.length ? `of what you changed on ${someNames(other)}` : ""].filter(Boolean);
  if (why.length) return `<div class="rw-say">Its new share is not known yet, because ${esc(why.join(" and because "))}. Press Try these rewards to see it.</div>`;
  return all > 0 ? `<div class="rw-say"><b>${pct(share.share)} → about ${pct(own / all)}</b> of all reward, if it plays the same.</div>` : "";
}
// "A", "A and B", "A, B and 4 more".
function someNames(names) {
  const shown = names.length > 3 ? [...names.slice(0, 2), `${names.length - 2} more`] : names;
  return shown.length > 1 ? `${shown.slice(0, -1).join(", ")} and ${shown[shown.length - 1]}` : shown[0];
}
// More's text, with when it pays.
function paidWhen(k) { return [k.more, k.every_step ? "It is paid on every step, all game long, so a small weight adds up." : ""].filter(Boolean).join("\n\n"); }
function usualWeightHTML(k) {
  return `<div class="rw-say">${k.usual ? `Weight: ${esc(k.usual)}.` : "Weight: no usual number yet. Press Try these rewards to see its share."}</div>`;
}
function rewardHTML(e, i, place) {
  const v = e.view, k = viewKind(v), on = v.enabled !== false;
  const changed = isChanged(e), fresh = !originalOf(e);
  const share = shareOf(e.label);
  const note = (S.data.notes || {})[noteKey(i)] || "";
  const zs = v.zero_sum, params = k.params || [];
  const folded = foldedSettings(e, place.key, params, k.taught), more = !!S.rwMore[place.key];
  const partNames = (v.parts || []).map(p => p.name);
  const partChoices = ((S.rw.catalog) || []).filter(c => !c.group && !partNames.includes(c.name));
  const q = S.rwQuery, menu = S.rwMoveOpen === place.key;
  return `<section class="reward${on ? "" : " off"}${changed ? " changed" : ""}" data-reward="${i}" data-rwkey="${esc(place.key)}" data-rwin="${esc(place.where)}" tabindex="-1">
    <div class="head">
      <span class="iconbtn grip" role="button" tabindex="0" id="rw-${i}-grip" draggable="true" data-rwgrip="${esc(place.key)}" title="Drag to move it, or press the up and down arrow keys" aria-label="Move ${esc(k.title)}: drag it, or press the up and down arrow keys">${ICON.grip}</span>
      <input class="sw" type="checkbox" id="rw-${i}-enabled" data-rw="${i}" data-k="enabled" ${on ? "checked" : ""} aria-label="${esc(k.title)} on or off">
      <div class="who"><span class="title">${marked(k.title, q)}</span><span class="kind mono codename">${marked(v.name, q)}</span>${fresh ? '<span class="badge new">new</span>' : changed ? '<span class="badge hot">changed</span>' : ""}${on ? "" : '<span class="badge">off</span>'}${ownBadge(k)}${extraCopies().has(i) ? '<span class="tag bad" title="The same reward is listed above too">extra copy</span>' : ""}</div>
      ${share ? `<span class="sharechip${alerted(e.label) ? " warn" : ""}" title="Share of all reward paid, ${esc(windowWords())}">${pct(share.share)}</span>` : ""}
      ${changed && !fresh ? `<button type="button" class="iconbtn" data-rwundo="${i}" title="Undo the changes to this reward" aria-label="Undo the changes to ${esc(k.title)}">${ICON.reset}</button>` : ""}
      <button type="button" class="iconbtn" data-rwdel="${i}" title="Remove this reward" aria-label="Remove ${esc(k.title)}">${ICON.trash}</button>
    </div>
    ${k.about ? `<div class="about${S.rwAbout[i] ? " full" : ""}">${marked(k.about, q)}</div>` : ""}
    <div class="links">
      ${v.known ? playButton(`data-rwplay="${i}"`, k.title) : ""}
      ${place.folders.length || menu ? `<span class="rw-move"><button type="button" class="more" id="rw-${i}-move" data-rwmove="${esc(place.key)}" aria-haspopup="menu" aria-expanded="${menu}">Move to…</button>${menu ? moveMenuHTML(i, place) : ""}</span>` : ""}
      <button type="button" class="more" data-rwabout="${i}" aria-expanded="${!!S.rwAbout[i]}">${S.rwAbout[i] ? "Less" : "More"}</button>
    </div>
    ${note && !S.rwAbout[i] ? `<div class="notetext">${esc(note)}</div>` : ""}
    ${S.rwAbout[i] && on ? `<div>${ownPlayButton(e.label)}</div>` : ""}
    ${S.rwAbout[i] ? moreBoxHTML({ text: paidWhen(k), key: noteKey(i), note, name: k.title, exact: "rwnerd", at: String(i), exactOpen: S.rwNerd[i], exactHTML: () => rewardNerdHTML(k, v) }) : ""}
    ${!v.known ? `<div class="rw-problems">'${esc(v.name)}' is not a reward NitroLearn knows.</div>` : ""}
    ${fresh ? usualWeightHTML(k) : shareGuessHTML(e)}
    <div class="rw-grid">
      ${rwInput(i, "weight", v.weight, "Weight", `title="${esc((S.rw.help || {}).weight || "")}"`)}
      ${params.filter(p => more || !folded.includes(p)).map(p => { const set = (v.params || {})[p.path], shown = set == null ? p.default : set;  // a setting left out of the file takes its default
        return p.kind === "bool" ? rwCheck(i, "params." + p.path, !!shown, p.label, p.help) : rwInput(i, "params." + p.path, set, p.label + (p.nullable && p.default == null ? " (optional)" : ""), `title="${esc(p.help)}"` + (set == null && p.default != null ? ` placeholder="${esc(p.default)}"` : "")); }).join("")}
      ${rwCheck(i, "zero_sum.on", !!zs, "Take off what the opponents earn (zero-sum)", (S.rw.help || {}).zero_sum || "Shares the reward with teammates and subtracts what the opponents get, so it cannot be farmed when it helps nobody.")}
    </div>
    ${folded.length ? `<div class="links"><button type="button" class="more" id="rw-${i}-more" data-rwmore="${esc(place.key)}" aria-expanded="${more}">${more ? "Show fewer settings" : `Show ${folded.length} more setting${folded.length === 1 ? "" : "s"}`}</button></div>` : ""}
    ${zs ? `<div class="rw-sub"><span class="lead">What the opponents earn from this is taken off. With teammates, team spirit shares it: 0 = each car keeps its own, 1 = all cars of the team get the same.</span>
      ${rwInput(i, "zero_sum.team_spirit", zs.team_spirit, "Team spirit (0 to 1)", `title="${esc((S.rw.help || {})["zero_sum.team_spirit"] || "")}"`)}
      ${rwInput(i, "zero_sum.opponent_scale", zs.opponent_scale, "How much to take off (1 = all)", `title="${esc((S.rw.help || {})["zero_sum.opponent_scale"] || "")}"`)}
    </div>` : ""}
    ${k.built ? builtEditorHTML(v, i) : ""}
    ${k.group ? `<div class="rw-sub"><span class="lead">Parts: pays only when every part is positive (an "and"). At least two.</span>
      ${(v.parts || []).map((p, j) => `<span class="chip">${esc(kindOf(p.name).title)}<button type="button" class="more" data-rwpartdel="${i}:${j}" aria-label="Remove part ${esc(p.name)}">×</button></span>`).join("")}
      <select class="field" style="width:auto;" id="rw-${i}-part-add" data-rw="${i}" data-k="parts.add" aria-label="Add a part"><option value="">+ add a part…</option>${partChoices.map(c => `<option value="${esc(c.name)}">${esc(c.title)}</option>`).join("")}</select>
    </div>` : ""}
    ${(e.problems || []).length ? `<div class="rw-problems" role="alert">${e.problems.map(p => `<span>${esc(p)}</span>`).join("")}</div>` : ""}
  </section>`;
}

// The folder a ranked reward is in, as a small tag.
function folderTag(label) {
  const i = ((S.rw && S.rw.rewards) || []).findIndex(x => x.label === label), f = i >= 0 ? folderOf(rewardKey(i)) : null;
  return f ? `<span class="tag rw-in" title="In the folder ${esc(f.name)}">${esc(f.name)}</span> ` : "";
}
// A zero-sum reward's size before zero-sum (what the bots earn themselves) beside its share after it.
function zeroSumLine(r) {
  const e = ((S.rw && S.rw.rewards) || []).find(x => x.label === r.label);
  if (!e || !e.view.zero_sum || r.own_share == null) return "";
  return `<span class="line" title="Zero-sum mixes in the teammates' and opponents' pay, so what the bots earn from it themselves can be larger or smaller than what it pays in the end.">Before zero-sum: ${pct(r.own_share)}</span>`;
}
function windowWords() { return "the last " + ((WINDOWS.find(w => w[0] === S.rwWindow) || [0, ""])[1] || "").toLowerCase().replace("last ", ""); }
// How the two reward lists are sorted and filtered: view only. Kept in the browser's storage and in the
// dashboard's preferences, as pywebview's private window forgets its storage when it closes.
const RW_SORTS = [["share", "Share of reward"], ["fires", "How often it happens"], ["raw", "Size before its weight"], ["az", "A–Z"]];
const CONTINUOUS_RATE = 0.5;  // a reward the catalog does not mark "every step" counts as continuous above this
const VIEW_KEY = "nitro.rewardView";
function rwView() {
  if (S.rwView) return S.rwView;
  let v = null;
  try { v = JSON.parse(localStorage.getItem(VIEW_KEY) || "null"); } catch (err) { v = null; }
  v = v || (S.home && S.home.prefs && S.home.prefs.reward_view) || {};
  S.rwView = { sort: RW_SORTS.some(o => o[0] === v.sort) ? v.sort : "share", bots: v.bots && typeof v.bots === "object" ? v.bots : {} };
  return S.rwView;
}
function saveView() {
  try { localStorage.setItem(VIEW_KEY, JSON.stringify(rwView())); } catch (err) { /* no storage here */ }
  call("set_pref", "reward_view", rwView());
  renderShares(); renderTry();
}
function botView() { const b = rwView().bots[S.bot] || {}; return { hideContinuous: !!b.hide_continuous, hidden: Array.isArray(b.hidden) ? b.hidden : [] }; }
function setBotView(change) {
  const v = botView();
  rwView().bots[S.bot] = Object.assign({ hide_continuous: v.hideContinuous, hidden: v.hidden }, change);
  saveView();
}
// A metrics label's reward: `speed_2` is the second speed reward unless a reward is called speed_2.
function labelKind(label) {
  const m = /^(.*?)(?:_(\d+))?$/.exec(label), base = kindOf(label).about ? label : m[1];
  return { k: kindOf(base), n: base !== label ? m[2] : "" };
}
function rewardTitle(label) { const { k, n } = labelKind(label); return builtTitleOf(label) || (k.about ? k.title + (n ? " " + n : "") : label); }
function isContinuous(r) { return !!labelKind(r.label).k.every_step || (r.fire_rate != null && r.fire_rate > CONTINUOUS_RATE); }
// The rows to show, sorted; with some hidden, the shares are over the shown rows (adding up to 100%).
function arrange(list) {
  const v = botView(), hidden = new Set(v.hidden);
  const off = r => hidden.has(r.label) || (v.hideContinuous && isContinuous(r));
  const kept = list.filter(r => !off(r)), filtered = kept.length < list.length;
  const total = key => kept.reduce((a, r) => a + (r[key] || 0), 0);
  const sums = { share: total("share"), share_before: total("share_before"), own_share: total("own_share") };
  const rows = kept.map(r => {
    if (!filtered) return r;
    const o = Object.assign({}, r);
    Object.keys(sums).forEach(key => { if (o[key] != null) o[key] = sums[key] ? o[key] / sums[key] : 0; });
    return o;
  });
  const size = x => x == null ? -Infinity : Math.abs(x);  // rows without the number go last
  const by = {
    share: (a, b) => b.share - a.share,
    fires: (a, b) => size(b.fires_per_minute) - size(a.fires_per_minute) || b.share - a.share,
    raw: (a, b) => size(b.raw_per_step) - size(a.raw_per_step) || b.share - a.share,
    az: (a, b) => rewardTitle(a.label).localeCompare(rewardTitle(b.label)),
  }[rwView().sort];
  rows.sort(by);
  return { rows, filtered, hidden: list.filter(r => hidden.has(r.label)), continuous: v.hideContinuous ? list.filter(r => !hidden.has(r.label) && isContinuous(r)).length : 0 };
}
function viewControls(id) {
  const v = botView();
  return `<div class="rw-view"><label class="row" style="gap:6px;" for="${id}-sort">Sort by <select id="${id}-sort" class="field" data-rwsort="1">${RW_SORTS.map(([k, l]) => `<option value="${k}" ${rwView().sort === k ? "selected" : ""}>${l}</option>`).join("")}</select></label>
    <label class="rw-opt" for="${id}-cont" title="Hides rewards paid on every step (like speed toward the ball) and any other reward that fires on more than ${Math.round(CONTINUOUS_RATE * 100)}% of the steps. View only: training still pays them."><input id="${id}-cont" type="checkbox" data-rwcont="1" ${v.hideContinuous ? "checked" : ""}>Hide continuous rewards</label></div>`;
}
function hiddenLine(view) {
  const n = view.hidden.length;
  const said = view.filtered ? `<span>Percentages are the share of shown rewards, so they add up to 100%${view.continuous ? ` (${view.continuous} continuous hidden)` : ""}. View only: training still pays them all.</span>` : "";
  const button = n ? `<div><button type="button" class="btn small ghost" data-rwshowhidden="1" aria-expanded="${S.rwShowHidden}">${S.rwShowHidden ? "Close the hidden list" : `Show ${n} hidden`}</button></div>` : "";
  const list = n && S.rwShowHidden ? `<div class="chips">${view.hidden.map(r => `<button type="button" class="chip" data-rwunhide="${esc(r.label)}" title="Show it again">${esc(rewardTitle(r.label))} ↺</button>`).join("")}<button type="button" class="chip" data-rwunhide="">Show all</button></div>` : "";
  return said || n ? `<div class="muted rw-hidden">${said}${button}${list}</div>` : "";
}
// How often what a reward pays for happens, in a minute of one car's play.
function firesLine(r) {
  if (r.fires_per_minute == null) return "";
  if (r.fire_rate > 0.9) return "pays all the time";
  const x = r.fires_per_minute;
  return x > 0 ? `paid ${num(x, x >= 10 ? 0 : x >= 1 ? 1 : 2)} times a minute` : "never paid";
}
// What a reward pays and charges one car in a minute of play: together its share, so the rows compare. The exact
// numbers on a pause of the mouse.
function payWords(r) {
  const scale = r.fire_rate ? r.fires_per_minute / r.fire_rate : r.paid_per_step ? r.paid_per_minute / r.paid_per_step : 0;  // decisions a minute
  const net = r.paid_per_step * scale, all = Math.max((r.size_per_step || 0) * scale, Math.abs(net));
  const n = x => x >= 10 ? num(x, 0) : x >= 1 ? num(x, 1) : num(x, 2);
  const exact = `Pays ${fmt(r.paid_per_step)} on average at each of the bot's decisions${r.raw_per_step == null ? "" : `, ${fmt(r.raw_per_step)} before its weight`}`;
  const words = !all ? "paid nothing" : Math.abs(net) < 1e-6 * all ? `one side wins what the other loses, ${n(all)} a minute`
    : Math.abs(net) > 0.95 * all ? `${net > 0 ? "pays" : "charges"} ${n(Math.abs(net))} a minute`
    : `pays ${n((all + net) / 2)} and charges ${n((all - net) / 2)} a minute`;
  return `<span title="${esc(exact)}">${words}</span>`;
}
function hideButton(r) { return `<button type="button" class="iconbtn hide" data-rwhide="${esc(r.label)}" title="Hide from these lists (view only)" aria-label="Hide ${esc(rewardTitle(r.label))}">${ICON.eyeOff}</button>`; }
function renderShares() {
  const box = $("#rw-aside");
  if (!box || !S.rw) return;
  const sh = S.rw.shares || {}, all = sh.rewards || [], alerts = sh.alerts || [];
  const view = arrange(all), ranked = view.rows, of = view.filtered ? "share of shown rewards" : "share of all reward paid";
  box.innerHTML = `<section class="card pad rw-panel">
    <div class="heading"><h3>What each reward pays</h3></div>
    <div class="seg" data-seg="rwwin">${WINDOWS.map(([s, l]) => `<button type="button" data-v="${s}" aria-pressed="${S.rwWindow === s}">${l}</button>`).join("")}</div>
    <div class="muted" style="font-size:12.5px;">How much of all the pay each reward made up over ${esc(windowWords())} of training (what a penalty takes counts too). One that towers over the rest may be farmed instead of played for.</div>
    ${all.length && (S.rw.changes || []).length ? '<div class="rw-say">Your waiting changes are not in these numbers yet.</div>' : all.length && sh.older ? '<div class="rw-say" id="rw-older">These numbers are from before the last change to its settings. They follow once it trains with it.</div>' : ""}
    ${alerts.map(a => `<div class="banner warn" style="font-size:13px;"><span>${esc(a.text)}</span>${ownPlayButton(a.label)}</div>`).join("")}
    ${all.length ? viewControls("rw-sh") : ""}
    ${all.length && sh.fires_note ? `<div class="muted" style="font-size:12px;">${esc(sh.fires_note)}</div>` : ""}
    ${all.length ? hiddenLine(view) : ""}
    ${ranked.length ? `<div class="shares">${ranked.map(r => {
        const trend = r.share_before == null ? "" : r.share > r.share_before * 1.25 + 0.01 ? '<span class="up" title="Up since the window before">▲</span>' : r.share < r.share_before * 0.8 - 0.01 ? '<span class="down" title="Down since the window before">▼</span>' : "";
        const fires = firesLine(r);
        return `<div class="share hideable"><span class="n">${esc(rewardTitle(r.label))}</span><span class="pct num" title="${of}">${trend} ${pct(r.share)}</span>${hideButton(r)}
          <div class="bar${alerted(r.label) ? " warn" : ""}"><span style="width:${Math.max(1, Math.min(100, r.share * 100)).toFixed(1)}%"></span></div>
          <span class="line">${folderTag(r.label)}${payWords(r)}${r.share_before != null ? " · before: " + pct(r.share_before) : ""}${fires ? " · " + fires : ""}</span>${zeroSumLine(r)}${r.share >= 0.1 ? ownPlayButton(r.label) : ""}</div>`;
      }).join("")}</div>
      <div class="muted" style="font-size:12px;">Over ${num(sh.seconds, 0)} s of training (${steps(sh.agent_steps)} steps)${sh.updated ? ", updated " + esc(ago(sh.updated)) : ""}.</div>`
      : all.length ? `<div class="muted">Every reward is hidden.</div>` : `<div class="muted">${esc(sh.note || "No training yet.")}</div>`}
  </section>`;
}
// After a try: the weight that would bring a reward that towers over the rest down to a third, if the bot plays the same.
function tameHTML(ranked) {
  const top = [...ranked].sort((a, b) => b.share - a.share)[0], i = top ? S.rw.rewards.findIndex(e => e.label === top.label) : -1;
  const v = i >= 0 && S.rw.rewards[i].view, weight = v && builtNumber(v.weight);
  if (!v || top.share < 0.5 || top.share > 0.995 || typeof weight !== "number") return "";
  const to = Number((weight * (1 - top.share) / top.share / 2).toPrecision(2));
  return `<div class="rw-say">${esc(rewardTitle(top.label))} is ${pct(top.share)} of the pay. If it should lead less: at weight ${to} it would be about a third, if the bot plays the same. <button type="button" class="more" data-rwtame="${i}:${to}">Set ${to}</button></div>`;
}
on("click", t => {
  if (!t.dataset.rwtame) return SKIP;
  const [i, to] = t.dataset.rwtame.split(":").map(Number), e = S.rw.rewards[i];
  if (!e) return;
  e.view.weight = to;
  return stageRewards().then(() => { if (S.tab === "rewards") jumpToReward(i); });
});
// The rewards tried on the frozen bot.
async function loadTry() {
  const bot = S.bot;
  const out = await call("reward_check", bot);
  if (S.bot !== bot || out.error && !("playing" in out)) return;
  const was = S.rwTry && S.rwTry.bot === bot && S.rwTry.playing;
  S.rwTry = Object.assign(out, { bot });
  renderTry();
  clearTimeout(S.rwTryTimer);  // one poll at a time, however often the tab is drawn
  if (out.playing) S.rwTryTimer = setTimeout(() => { if (S.view === "bot" && S.tab === "rewards" && S.bot === bot) loadTry(); }, 2000);
  else if (was && out.stopped) toast("Stopped trying the rewards on " + bot + ". Nothing of it changed.");
  else if (was && !out.error) toast("The rewards were tried on " + bot + ".");
}
// How long the check takes: while it plays, the time left once a round is done; before, a rough guess from
// the bot's training speed (playing alone takes about 60% of a round of training).
const TRY_STEPS = [[250000, "250,000 steps"], [1000000, "1 million steps"], [5000000, "5 million steps"]];
function tryTimeWord(t, b) {
  if (t.playing) return t.seconds_left != null ? "About " + minutesWord(t.seconds_left) + " left" : "Setting up the games…";
  const speed = b.steps_per_second;
  return speed ? "Roughly " + minutesWord(0.6 * S.rwTrySteps / speed) + " at this bot's speed" : "";
}
function minutesWord(seconds) { const m = Math.round(seconds / 60); return m < 1 ? "under a minute" : m === 1 ? "1 minute" : m + " minutes"; }
function renderTry() {
  const box = $("#rw-try");
  if (!box || !S.rwTry || S.rwTry.bot !== S.bot) return;
  const t = S.rwTry, r = t.result, b = S.data || {};
  const busy = b.status === "training" || b.status === "copying" || b.status === "starting";
  const why = busy ? "It is training. Press Stop and save first: nothing is lost, and it carries on from there afterwards." : !b.saves ? (b.copy_first ? "Press Copy replays first: the check plays the copied bot." : "It has no save yet.") : "";
  const all = r && r.ranked ? r.ranked : [], view = arrange(all), tried = view.rows;
  const counted = all.some(x => x.fires_per_minute != null);
  put(box, `<section class="card pad rw-panel">
    <div class="heading"><h3>Try these rewards</h3></div>
    <div class="muted" style="font-size:12.5px;">The bot plays itself for a moment, and you see what each reward here would pay it, waiting changes included. It learns nothing and nothing of it changes.</div>
    <div class="row">
      <select id="rw-try-steps" class="field" style="width:auto;" aria-label="How long to play" ${t.playing ? "disabled" : ""}>${TRY_STEPS.map(([v, l]) => `<option value="${v}" ${S.rwTrySteps === v ? "selected" : ""}>${l}</option>`).join("")}</select>
      <button type="button" class="btn primary small" data-act="rw-try" ${t.playing || why ? "disabled" : ""}>${t.playing ? "Playing…" + (t.progress != null ? " " + Math.round(t.progress * 100) + "%" : "") : "Try these rewards"}</button>
      ${t.playing ? '<button type="button" class="btn small" data-act="rw-try-stop">Stop</button>' : ""}
      <span class="muted" id="rw-try-time" style="font-size:12.5px;">${esc(tryTimeWord(t, b))}</span>
    </div>
    ${why && !t.playing ? `<div class="muted" style="font-size:12.5px;">${esc(why)}</div>` : ""}
    ${r && t.changed && !t.playing ? `<div class="rw-say"><b>The rewards changed since this try.</b>${why ? "" : " Try again."}</div>` : ""}
    ${t.error && !t.playing ? troubleHTML(t, { bot: S.bot, key: S.bot + ":try" }) : ""}
    ${(r && r.alerts || []).map(a => `<div class="banner${a.level === "warning" ? " warn" : ""}" style="font-size:13px;"><span>${esc(a.text)}</span></div>`).join("")}
    ${all.length && !t.playing && !t.changed ? tameHTML(all) : ""}
    ${all.length ? viewControls("rw-try") : ""}
    ${all.length && !counted ? `<div class="muted" style="font-size:12px;">How often each happens appears once the rewards are tried with this version of NitroLearn.</div>` : ""}
    ${all.length ? hiddenLine(view) : ""}
    ${tried.length ? `<div class="shares">${tried.map(x => `<div class="share hideable"><span class="n">${esc(rewardTitle(x.label))}</span><span class="pct num" title="${view.filtered ? "share of shown rewards" : "share of all reward paid"}">${pct(x.share)}</span>${hideButton(x)}
        <div class="bar"><span style="width:${Math.max(1, Math.min(100, x.share * 100)).toFixed(1)}%"></span></div>
        <span class="line">${folderTag(x.label)}${payWords(x)}${firesLine(x) ? " · " + firesLine(x) : ""}</span></div>`).join("")}</div>` : all.length ? `<div class="muted">Every reward is hidden.</div>` : ""}
    ${all.length ? `<div class="muted" style="font-size:12px;">${esc(r.bot)} as saved at ${steps(r.saved_steps)} steps, over ${steps(r.agent_steps)} steps (${num(r.minutes_of_play, 0)} minutes of one car's play), ${esc(ago(r.when))}.</div>` : ""}
  </section>`);
}
async function refreshShares() {
  if (S.view !== "bot" || S.tab !== "rewards" || !S.rw || !S.rw.rewards) return;
  const out = await call("reward_shares", S.bot, S.rwWindow);
  if (out.error || !S.rw) return;
  S.rw.shares = out; renderShares();
  // The cards' shares too, unless someone is at work in the list.
  const list = $("#rw-list");
  if (list && !list.contains(document.activeElement) && !S.rwMoveOpen && !rwDrag) renderRewardList();
}
function newView(k) {
  const view = { name: k.name, known: true, enabled: true, weight: k.begins || 1, zero_sum: null, params: {} };
  (k.params || []).forEach(p => { view.params[p.path] = k.own ? null : p.default; });  // a reward of one's own: its defaults, unwritten
  if (k.group) view.parts = [];
  if (k.built) newBuiltView(view);
  return view;
}
// "1,5" as most of Europe writes it: 1.5. "1,500" stays, as it can mean a thousand and a half (rewards._number).
function decimalDot(raw) { return typeof raw === "string" && /^\s*[-+]?(0,\d+|\d+,(\d{1,2}|\d{4,}))\s*$/.test(raw) ? raw.trim().replace(",", ".") : raw; }
function rewardEdit(i, key, raw) {
  const e = S.rw.rewards[i];
  if (!e) return;
  raw = decimalDot(raw);
  const v = e.view;
  if (key === "enabled") v.enabled = !!raw;
  else if (key === "weight") v.weight = raw;
  else if (key.startsWith("params.")) v.params[key.slice(7)] = raw;
  else if (key === "zero_sum.on") v.zero_sum = raw ? { team_spirit: 0, opponent_scale: 1 } : null;
  else if (key.startsWith("zero_sum.")) { if (v.zero_sum) v.zero_sum[key.slice(9)] = raw; }
  else if (key === "parts.add") { if (raw) { const was = v.parts; v.parts = [...(v.parts || []), { name: raw }]; if (!partsKept(v, was)) return renderRewardList(); } }
  return stageRewards();
}
// A group whose parts now match another group's is two of the same reward: its parts go back as they were.
function partsKept(view, was) {
  if (!addedCopies(S.rw.rewards).length) return true;
  view.parts = was;
  toast("Another 'All of' group has exactly these parts: a reward can be in a bot only once.", true);
  return false;
}
// Edits go to Python one at a time, each with every reward as it stands; an answer overtaken by a newer edit
// is dropped (the newer one carries everything).
let rwSeq = 0, rwChain = Promise.resolve();
function stageRewards() {
  const bot = S.bot, seq = ++rwSeq;
  rwChain = rwChain.then(async () => {
    if (seq !== rwSeq || S.bot !== bot || !S.rw || !S.rw.rewards) return;
    const out = await call("stage_rewards", bot, S.rw.rewards.map(e => ({ from: e.from, view: e.view })));
    if (seq !== rwSeq || S.bot !== bot) return;
    if (out.file_changed && out.error) { S.rw = null; if (S.tab === "rewards") renderTab(); }  // its banner has the button
    if (out.error) return toast(out, true);
    Object.assign(S.rw, out);
    S.data.reward_changes = out.changes || [];
    renderRewardList(); renderShares(); renderPending(); updateTabs(); updateHead();
    if (S.rwTry && S.rwTry.bot === bot && S.rwTry.result) loadTry();  // whether it still tried these
    if ((out.general || []).length && S.tab === "rewards") renderRewards($("#tab"));
  });
  return rwChain;
}
function addRewardModal() {
  S.rwCatQuery = ""; S.rwCatGroup = "";
  modal(`<h2 class="display">Add a reward</h2>
    <label class="search" style="max-width:none;"><span class="sr">Search the rewards</span>${ICON.search}<input id="rw-cat-q" class="field" type="search" placeholder="Search (boost, touch, aerial, …)"></label>
    <div class="seg" id="rw-cat-groups" role="group" aria-label="Which rewards to list"></div>
    <div class="catalog" id="rw-catalog"></div>
    <div class="muted" style="font-size:12.5px;">Rewards of your own, in Rust, are added on the Resources page.</div>
    <div class="foot"><button type="button" class="btn" data-act="rw-python" title="Paste a reward you wrote for RLGym or GigaLearn, or choose its file">From code (RLGym, GigaLearn)…</button><button type="button" class="btn" data-close="1">Close</button></div>`);
  $(".modal").classList.add("wide");
  renderCatalog();
  $("#rw-cat-q").focus();
}
// Built in, then the rewards that come with NitroLearn (each file a family) in their two groups, then the
// user's own files.
const CATALOG_GROUPS = [["builtin", "Built in"], ["moves", "Trick moves"], ["library", "More rewards"], ["own", "Your own Rust files"]];
function catalogGroup(k) { return !k.own || k.source === "example" ? "builtin" : k.source === "library" ? (k.trick_move ? "moves" : "library") : "own"; }
function ownBadge(k) { return !k.own || k.source === "example" ? "" : k.source === "library" ? `<span class="badge codename" title="${esc(k.file || "")}">${esc(k.family || "")}</span>` : `<span class="badge new" title="${esc(k.file || "")}">yours</span>`; }
// The rewards the search finds, in every group.
function catalogKinds() { return ((S.rw && S.rw.catalog) || []).filter(k => rewardMatches(k, S.rwCatQuery)); }
// The Add reward list and the row that picks one group of it, each with how many rewards the search finds.
function renderCatalog() {
  const box = $("#rw-catalog");
  if (!box) return;
  const kinds = catalogKinds(), chosen = S.rwCatGroup || "";
  put($("#rw-cat-groups"), [["", "All"]].concat(CATALOG_GROUPS).map(([g, title]) => {
    const n = g ? kinds.filter(k => catalogGroup(k) === g).length : kinds.length;
    return g && !n && chosen !== g ? "" : `<button type="button" data-rwcatgroup="${g}" aria-pressed="${chosen === g}">${esc(title.split(" (")[0])} <span class="n">${n}</span></button>`;
  }).join(""));
  box.innerHTML = catalogHTML(); box.scrollTop = 0;
}
function catalogHTML() {
  const kinds = catalogKinds(), chosen = S.rwCatGroup || "";
  const used = new Set(((S.rw && S.rw.rewards) || []).map(e => e.view.name)), q = S.rwCatQuery;
  // A reward the bot has already: shown as Added, and picking it shows the bot's own (an "all of" group can
  // be added again with other parts).
  const added = k => !k.group && !k.repeatable && used.has(k.name);
  const item = k => `<div class="catalog-item${added(k) ? " added" : ""}"><button type="button" class="catalog-pick" ${added(k) ? `data-rwjump="${esc(k.name)}" title="Already in this bot: show it"` : `data-rwadd="${esc(k.name)}" title="Add ${esc(k.title)}"`}>
      <span class="row" style="gap:8px;"><b>${marked(k.title, q)}</b><span class="kind mono muted codename" style="font-size:11.5px;">${marked(k.name, q)}</span>${k.group ? '<span class="badge">group</span>' : ""}${ownBadge(k)}${added(k) ? '<span class="tag strong">✓ Added</span>' : used.has(k.name) ? '<span class="badge">in use</span>' : ""}</span>
      <span class="about${S.rwCatMore[k.name] ? " full" : ""}">${marked(k.about, q)}</span><span class="pick-word" aria-hidden="true">${added(k) ? "Show it in the list" : "+ Add to this bot"}</span></button>
      <span class="links">${k.group || k.built ? "" : playButton(`data-rwcatplay="${esc(k.name)}"`, k.title)}<button type="button" class="more" data-rwcatmore="${esc(k.name)}" aria-expanded="${!!S.rwCatMore[k.name]}">${S.rwCatMore[k.name] ? "Less" : "More"}</button></span>
      ${S.rwCatMore[k.name] ? `${paidWhen(k) ? `<div class="guide" style="max-width:none;">${guideHTML(paidWhen(k))}</div>` : ""}<div><button type="button" class="more" data-rwcatnerd="${esc(k.name)}" aria-expanded="${!!S.rwCatNerd[k.name]}">${S.rwCatNerd[k.name] ? "Hide the exact explanation" : "Exact explanation"}</button></div>${S.rwCatNerd[k.name] ? rewardNerdHTML(k, newView(k)) : ""}` : ""}</div>`;
  // Searched by its name: those first, whatever group they are in.
  const named = q.trim() && !chosen ? kinds.filter(k => matchRank(k, q) === 0) : [], first = named.length && named.length <= 8 ? named : [];
  const best = first.length ? `<div class="catalog-head">Best matches <span class="muted">${first.length}</span></div>` + first.map(item).join("") : "";
  const html = best + CATALOG_GROUPS.filter(([g]) => !chosen || g === chosen).map(([g, title]) => {
    const list = kinds.filter(k => catalogGroup(k) === g && !first.includes(k));
    if (g === "library" || g === "moves") list.sort((a, b) => (a.family || "").localeCompare(b.family || "") || a.name.localeCompare(b.name));
    if (q.trim()) list.sort((a, b) => matchRank(a, q) - matchRank(b, q));
    return list.length ? `<div class="catalog-head">${esc(title)} <span class="muted">${list.length}</span></div>` + list.map(item).join("") : "";
  }).join("");
  const found = html + builtTemplatesHTML(q, chosen), note = searchNote(q);
  const teach = searchWords(q).some(w => TEACH_WORDS.test(w)) && !chosen ? `<div class="rw-none"><span>Want it to learn this? The rewards and the practice for it come with one choice.</span><button type="button" class="btn small primary" data-act="rw-teach">Teach it something</button></div>` : "";
  return teach + (note ? `<div class="rw-none"><span>${note}</span>${OWN_BUTTON}</div>` : "")
    + (found || `<div class="rw-none"><span>Nothing by that name${chosen ? " here" : ""}.</span>${note ? "" : OWN_BUTTON}<button type="button" class="btn small" data-act="rw-cat-all">Show all</button></div>`);
}
// Words of what Teach it something offers (goals.py).
const TEACH_WORDS = /^(flick|musty|mustie|aerial|dribbl|sav(e|ing)|shoot|shot|kickoff|pass|reset|land|recover)/;
const OWN_BUTTON = '<button type="button" class="btn small strong" data-rwadd="built">Build your own (no code)</button>';
// What to say of a search for something no ready reward pays for, or that is easiest to build.
function searchNote(query) {
  const words = searchWords(query), word = words.length === 1 ? words[0] : "";
  if (/^sav(e|es|ing)$/.test(word)) return "No reward pays for making a save yet.";
  if (/^assists?$/.test(word)) return "No reward pays for an assist yet.";
  return /^(shots?|shoots?|shooting)$/.test(word) ? "Want to pay for each shot at the goal? Build your own: it has a Shot block." : "";
}

async function rewardSetModal() {
  const out = await call("resources");
  if (out.error) return toast(out, true);
  const sets = (out.files || []).filter(f => f.kind === "rewards");
  // Grouped as the Add reward list: the two groups that come with NitroLearn, then added or saved.
  const setGroups = [["For one move", s => s.built_in && s.trick_move], ["More sets", s => s.built_in && !s.trick_move], ["Added or saved", s => !s.built_in]];
  const named = s => esc(s.about).replace(/\b[a-z]\w*_\w+\b/g, name => esc(kindOf(name).title));  // rewards by their titles
  const settingItem = s => `<div class="catalog-item" style="cursor:default;"><span class="row" style="gap:8px;"><b>${esc(wordsOf(s.title))}</b><span class="mono muted codename" style="font-size:11.5px;">${esc(s.path)}</span></span><span class="about">${named(s)}</span>${(out.notes || {})["file:" + s.id] ? `<span class="notetext" style="margin-top:0;">${esc(out.notes["file:" + s.id])}</span>` : ""}${s.problem ? `<span class="about" style="color:var(--bad-text);">${esc(s.problem)}</span>` : `<span class="row"><button type="button" class="btn small strong" data-rwset="${esc(s.id)}" data-how="add">Add them to this bot's</button><button type="button" class="btn small" data-rwset="${esc(s.id)}" data-how="replace" title="Takes out every reward the bot has now, the goal's too">Use only these</button></span>`}</div>`;
  const setList = setGroups.map(([title, test]) => { const list = sets.filter(test); return list.length ? `<div class="catalog-head">${esc(title)} <span class="muted">${list.length}</span></div>` + list.map(settingItem).join("") : ""; }).join("");
  modal(`<h2 class="display">Load a reward set</h2>
    <div class="muted">Several rewards at once. To teach a move, Teach it something is quicker: it adds the practice games too. Sets of your own come from Save as a reward set or the Resources page. Everything waits for Apply.</div>
    <div class="catalog">${setList || '<div class="muted">No reward sets yet.</div>'}</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Close</button></div>`);
  $(".modal").classList.add("wide");
}
async function useRewardSet(ident, how) {
  const out = await call("reward_set", ident);
  if (out.error) return toast(out, true);
  // A reward the bot (or the set itself) has already is left out: a reward can be in a bot only once.
  // One that is (or was) in the bot's settings is a change of that one, not one added and one removed.
  const list = how === "replace" ? [] : S.rw.rewards.slice();
  const have = new Set(list.map(e => rewardIdentity(e.view)).filter(Boolean)), left = [];
  let fresh = 0;
  (out.rewards || []).forEach(view => {
    const id = rewardIdentity(view);
    if (id && have.has(id)) left.push(viewKind(view).title);
    else { putIn(list, { from: id ? unusedFrom(S.rw, list, v => rewardIdentity(v) === id) : null, view }); fresh++; if (id) have.add(id); }
  });
  closeModal();
  if (how !== "replace" && !fresh) return toast(`Nothing added: this bot has every reward of that set already (${left.join(", ")}).`);
  S.rw.rewards = list;
  forgetPlaces();
  await stageRewards(); renderRewards($("#tab"));
  const goal = list.some(e => e.view.name === "goal"), hadGoal = (S.rw.original || []).some(v => v.name === "goal" && v.enabled !== false);
  if (how === "replace" && hadGoal && !goal) toast("The Goal reward went with the others: this set teaches one move, not whole games. Add it back with + Add reward if the bot should go on playing to win.", true);
  const skipped = left.length ? ` Left out, as ${how === "replace" ? "the set lists them twice" : "this bot has them already"}: ${left.join(", ")}.` : "";
  toast((how === "replace" ? "Reward set loaded in place of the bot's rewards; Apply to keep it." : `Reward set added (${fresh} reward${fresh === 1 ? "" : "s"}); Apply to keep it.`) + skipped);
}
function saveSetModal() {
  modal(`<h2 class="display">Save as a reward set</h2>
    <label class="f">Name<span class="h">Saved in my-settings\\reward-sets, and listed on the Resources page.</span><input id="rs-name" class="field" type="text" autocomplete="off" value="${esc(S.bot)} rewards"></label>
    <div class="muted" style="font-size:13px;">One small file, for your other bots or for a friend. It holds the rewards as this tab shows them, waiting changes included.</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" data-act="rw-save-go">Save</button></div>`);
}

ACTIONS["rw-try"] = async () => {
  const chosen = S.rwTrySteps;
  const out = await call("try_rewards", S.bot, chosen);
  if (out.error) return toast(out, true);
  S.rwTry = Object.assign(S.rwTry || {}, { playing: true, progress: 0, error: "", steps: chosen });
  renderTry(); toast("Playing " + S.bot + " with these rewards, learning nothing…");
  clearTimeout(S.rwTryTimer);
  S.rwTryTimer = setTimeout(loadTry, 1500);
  return;
};
ACTIONS["rw-try-stop"] = async () => {
  const out = await call("stop_job", S.bot, "check");
  if (out.error) return toast(out, true);
  clearTimeout(S.rwTryTimer);
  return loadTry();
};
ACTIONS["rw-add"] = () => addRewardModal();
ACTIONS["rw-cat-all"] = () => { S.rwCatQuery = ""; S.rwCatGroup = ""; const box = $("#rw-cat-q"); box.value = ""; box.focus(); renderCatalog(); };
// The rewards passed over are laid out first (content-visibility only guesses their heights), so it lands right.
ACTIONS["rw-shares"] = () => {
  for (const row of document.querySelectorAll("#rw-list .reward")) row.style.contentVisibility = "visible";
  $("#rw-aside").scrollIntoView({ block: "start" });
};
ACTIONS["rw-guide"] = () => guideModal("How the reward options work", Object.entries((S.rw && S.rw.guide) || {}).map(([k, v]) => [GUIDE_NAMES[k] || k, v]));
function rwToolsMenu(open) {
  const menu = $("#rw-tools-menu"), button = $("[data-act=rw-tools]");
  if (!menu || menu.hidden === !open) return;
  menu.hidden = !open; button.setAttribute("aria-expanded", String(open));
  if (open) menu.querySelector("button").focus();
}
ACTIONS["rw-history"] = () => showSetPage("~changes");
ACTIONS["rw-tools"] = () => rwToolsMenu($("#rw-tools-menu").hidden);
document.addEventListener("click", e => { if (!e.target.closest || !e.target.closest("[data-act=rw-tools]")) rwToolsMenu(false); });
document.addEventListener("keydown", e => { if (e.key === "Escape" && !($("#rw-tools-menu") || { hidden: true }).hidden) { rwToolsMenu(false); $("[data-act=rw-tools]").focus(); } });
ACTIONS["rw-load"] = () => rewardSetModal();
ACTIONS["rw-sets-folder"] = async () => { const out = await call("open_folder", "", "reward-sets"); if (out.error) toast(out, true); };
ACTIONS["rw-save"] = () => saveSetModal();
ACTIONS["rw-folder-new"] = () => folderModal("");
ACTIONS["rw-folder-go"] = t => folderGo(t);
ACTIONS["rw-save-go"] = async () => {
  const out = await call("save_reward_set", S.bot, $("#rs-name").value.trim(), S.rw.rewards.map(e => ({ from: e.from, view: e.view })));
  if (out.error) return toast(out, true);
  modal(`<h2 class="display">Saved</h2><p>To give these rewards to a friend, send them this small file:</p><p class="mono" style="overflow-wrap:anywhere;">${esc(out.saved)}</p>
    <p class="muted">Your friend puts it in with <b>Add a file…</b> on the Resources page. After that it is under More…, Load a reward set, on every bot's Rewards tab. You add a friend's file the same way.</p>
    <div class="foot"><button type="button" class="btn" data-act="rw-sets-folder">Show the file</button><button type="button" class="btn primary" data-close="1">Done</button></div>`);
};
on("click", t => {
  if (t.dataset.rwset) return useRewardSet(t.dataset.rwset, t.dataset.how);
  if (t.dataset.rwjump != null || t.dataset.rwadd != null && !kindOf(t.dataset.rwadd).group && !kindOf(t.dataset.rwadd).repeatable && rewardIndex(t.dataset.rwadd) >= 0) {
    const i = rewardIndex(t.dataset.rwjump != null ? t.dataset.rwjump : t.dataset.rwadd);
    closeModal();
    return i >= 0 ? jumpToReward(i) : undefined;
  }
  if (t.dataset.rwadd != null) {
    const k = kindOf(t.dataset.rwadd), back = k.group || k.repeatable ? null : goneBefore(S.rw, v => v.name === k.name);
    const i = back ? putBack(S.rw, back) : putIn(S.rw.rewards, { from: null, view: newView(k) });
    if (back) { forgetPlaces(); toast(`${k.title} is back, with the weight and settings it had.`); }
    closeModal(); S.rwQuery = "";
    return stageRewards().then(() => { renderRewards($("#tab")); jumpToReward(i); });
  }
  if (t.dataset.rwdedupe != null) {
    const at = t.dataset.rwdedupe.split(",").map(Number), name = (S.rw.rewards[at[0]] || { view: {} }).view.name;
    at.slice(1).sort((a, b) => b - a).forEach(i => S.rw.rewards.splice(i, 1));
    forgetPlaces();
    toast(`Removed the extra cop${at.length > 2 ? "ies" : "y"} of ${kindOf(name).title}; Apply to keep it.`);
    return stageRewards();
  }
  if (t.dataset.rwmove != null) {
    S.rwMoveOpen = S.rwMoveOpen === t.dataset.rwmove ? null : t.dataset.rwmove;
    renderRewardList();
    const first = $("#rw-list .rw-menu [role=menuitem]:not([disabled])");
    if (first) first.focus();
    return;
  }
  if (t.dataset.rwmv) {
    const key = t.dataset.rwkey, how = t.dataset.rwmv;
    S.rwMoveOpen = null;
    if (how === "new") { renderRewardList(); return folderModal("", key); }
    const done = how === "up" ? stepReward(key, -1) : how === "down" ? stepReward(key, 1) : moveReward(key, t.dataset.to, null);
    const grip = document.querySelector(`#rw-list [data-rwgrip="${CSS.escape(key)}"]`);
    if (grip) grip.focus();
    return done;
  }
  if (t.dataset.rwfold != null) return foldFolder(t.dataset.rwfold);
  if (t.dataset.rwfolderrename != null) return folderModal(t.dataset.rwfolderrename);
  if (t.dataset.rwfolderdel != null) return deleteFolder(t.dataset.rwfolderdel);
  if (t.dataset.rwhide != null) { const v = botView(); return setBotView({ hidden: v.hidden.filter(l => l !== t.dataset.rwhide).concat([t.dataset.rwhide]) }); }
  if (t.dataset.rwunhide != null) { const l = t.dataset.rwunhide; return setBotView({ hidden: l ? botView().hidden.filter(x => x !== l) : [] }); }
  if (t.dataset.rwshowhidden) { S.rwShowHidden = !S.rwShowHidden; renderShares(); return renderTry(); }
  if (t.dataset.rwdel != null) { const i = +t.dataset.rwdel; takeOut(S.rw, i, viewKind(S.rw.rewards[i].view).title, undoRemove); forgetPlaces(); return stageRewards(); }
  if (t.dataset.rwundo != null) { const e = S.rw.rewards[+t.dataset.rwundo], o = originalOf(e); if (o) e.view = copyOf(o); S.rw.sides = {}; return stageRewards(); }
  if (t.dataset.rwmore != null) { const key = t.dataset.rwmore; S.rwMore[key] = !S.rwMore[key]; if (!S.rwMore[key]) delete S.rwKept[key]; return renderRewardList(); }
  if (t.dataset.rwabout != null) { S.rwAbout[t.dataset.rwabout] = !S.rwAbout[t.dataset.rwabout]; return renderRewardList(); }
  if (t.dataset.rwnerd != null) { S.rwNerd[t.dataset.rwnerd] = !S.rwNerd[t.dataset.rwnerd]; return renderRewardList(); }
  if (t.dataset.rwcatgroup != null) { S.rwCatGroup = t.dataset.rwcatgroup; return renderCatalog(); }
  if (t.dataset.rwcatmore != null) { const n = t.dataset.rwcatmore, box = $("#rw-catalog"), top = box.scrollTop; S.rwCatMore[n] = !S.rwCatMore[n]; box.innerHTML = catalogHTML(); box.scrollTop = top; return; }
  if (t.dataset.rwcatnerd != null) { const n = t.dataset.rwcatnerd, box = $("#rw-catalog"), top = box.scrollTop; S.rwCatNerd[n] = !S.rwCatNerd[n]; box.innerHTML = catalogHTML(); box.scrollTop = top; return; }
  if (t.dataset.rwpartdel) {
    const [i, j] = t.dataset.rwpartdel.split(":").map(Number), v = S.rw.rewards[i].view, was = v.parts;
    v.parts = was.filter((p, n) => n !== j);
    return partsKept(v, was) ? stageRewards() : renderRewardList();
  }
  return SKIP;
});
on("change", el => {
  if (el.dataset.rw != null) return rewardEdit(+el.dataset.rw, el.dataset.k, el.type === "checkbox" ? el.checked : el.value);
  if (el.id === "rw-try-steps") { S.rwTrySteps = Number(el.value); return renderTry(); }
  if (el.dataset.rwsort) { rwView().sort = el.value; return saveView(); }
  if (el.dataset.rwcont) return setBotView({ hide_continuous: el.checked });
  return SKIP;
});
on("input", el => {
  if (el.id === "rw-search") { S.rwQuery = el.value; renderRewardList(); }
  if (el.id === "rw-cat-q") { S.rwCatQuery = el.value; renderCatalog(); }
});
SEGS.rwwin = value => { S.rwWindow = Number(value); return refreshShares(); };
TAB_VIEWS.rewards = renderRewards;
TAB_REFRESH.rewards = () => { refreshShares(); renderTry(); };

// The keyboard: Escape clears the search and closes a Move to… menu; the arrow keys move a reward whose
// handle has the focus.
document.addEventListener("keydown", e => {
  if (!$("#modal").hidden) return;
  if (e.key === "Escape" && e.target.id === "rw-search") { e.preventDefault(); e.target.value = ""; S.rwQuery = ""; return renderRewardList(); }
  if (e.key === "Escape" && S.rwMoveOpen && e.target.closest && e.target.closest("#rw-list")) {
    const key = S.rwMoveOpen;
    S.rwMoveOpen = null; renderRewardList();
    const button = document.querySelector(`#rw-list [data-rwmove="${CSS.escape(key)}"]`);
    if (button) button.focus();
    return;
  }
  const grip = e.target.dataset && e.target.dataset.rwgrip;
  if (grip && (e.key === "ArrowUp" || e.key === "ArrowDown")) { e.preventDefault(); stepReward(grip, e.key === "ArrowUp" ? -1 : 1); }
});
document.addEventListener("mousedown", e => {
  if (S.rwMoveOpen && !e.target.closest(".rw-menu, [data-rwmove]")) { S.rwMoveOpen = null; renderRewardList(); }
});

// Dragging a reward by its handle: dropped on a reward it goes before or after it (by the pointer's height),
// on a folder's head or the space below a list at the end of that folder or list.
let rwDrag = null;
function dropSpot(e) {
  const card = e.target.closest && e.target.closest("#rw-list .reward");
  if (card) { const r = card.getBoundingClientRect(); return { el: card, key: card.dataset.rwkey, to: card.dataset.rwin, after: e.clientY > r.top + r.height / 2 }; }
  const zone = e.target.closest && e.target.closest("#rw-list [data-rwdrop]");
  return zone ? { el: zone, key: null, to: zone.dataset.rwdrop } : null;
}
function clearDropMarks() { document.querySelectorAll("#rw-list .drop-before, #rw-list .drop-after, #rw-list .drop-into").forEach(el => el.classList.remove("drop-before", "drop-after", "drop-into")); }
document.addEventListener("dragstart", e => {
  const grip = e.target.closest && e.target.closest("[data-rwgrip]");
  if (!grip) return;
  rwDrag = grip.dataset.rwgrip; S.rwMoveOpen = null;
  e.dataTransfer.effectAllowed = "move";
  e.dataTransfer.setData("text/plain", rwDrag);
  const card = grip.closest(".reward");
  if (card) { e.dataTransfer.setDragImage(card, 24, 24); setTimeout(() => card.classList.add("dragging"), 0); }
  $("#rw-list").classList.add("dragging");
});
document.addEventListener("dragover", e => {
  if (!rwDrag) return;
  const spot = dropSpot(e);
  clearDropMarks();
  if (!spot) return;
  e.preventDefault(); e.dataTransfer.dropEffect = "move";
  spot.el.classList.add(spot.key ? (spot.after ? "drop-after" : "drop-before") : "drop-into");
});
document.addEventListener("drop", e => {
  if (!rwDrag) return;
  const spot = dropSpot(e), key = rwDrag;
  e.preventDefault(); clearDropMarks(); rwDrag = null;
  if (!spot || spot.key === key) return;
  let before = spot.key;
  if (spot.key && spot.after) {  // after it: before the next reward of its list, or at the end
    const p = placed(), list = spot.to ? (p.folders.find(x => x.f.id === spot.to) || { items: [] }).items : p.loose;
    const at = list.map(i => p.keys[i]).indexOf(spot.key);
    before = list[at + 1] != null ? p.keys[list[at + 1]] : null;
  }
  if (before === key) return;
  moveReward(key, spot.to, before);
});
document.addEventListener("dragend", () => {
  rwDrag = null; clearDropMarks();
  document.querySelectorAll("#rw-list.dragging, #rw-list .dragging").forEach(el => el.classList.remove("dragging"));
});
