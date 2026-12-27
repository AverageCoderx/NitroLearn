// The Starts tab (state setters): which start each training game picks, and how often.
function startKind(name) { return ((S.st && S.st.catalog) || []).find(k => k.name === name) || { name, title: name, about: "", params: [] }; }
// A start as its card names it: a training pack (nitro/training_packs.py) by its code.
function startOf(v) {
  const k = startKind(v.name), pack = v.name === "snapshots" && /training_pack_([0-9A-F-]{19})\.csv$/.exec((v.params || {}).file || "");
  return pack ? Object.assign({}, k, { title: `Training pack ${pack[1]}`, about: "The shots of a Rocket League training pack: each game begins with one of them, picked at random. A full tank, and an opponent waits out of the way.", more: "", pack: pack[1] }) : k;
}
async function loadStarts() {
  const bot = S.bot;
  const out = await call("starts", bot);
  if (S.bot !== bot) return;
  if (!out.error) S.startTitles = Object.fromEntries((out.catalog || []).map(k => [k.name, k.title]));
  S.st = out.error ? { ...out, bot } : Object.assign(out, { bot });
  if (S.view === "bot" && S.tab === "starts") renderStarts($("#tab"));
}
function renderStarts(box) {
  if (!S.st || S.st.bot !== S.bot) { S.st = { bot: S.bot, loading: true }; loadStarts(); }
  if (S.st.loading) { box.innerHTML = '<div class="card empty">Loading the starts…</div>'; return; }
  if (S.st.error) { box.innerHTML = troubleHTML(S.st, { bot: S.bot }); return; }
  box.innerHTML = `<div class="rw-layout">
    <div class="rw-main">
      <div class="settings-tools">
        <button type="button" class="btn primary small" id="st-add" data-act="st-add">+ Add a start</button>
        <button type="button" class="btn small ghost" data-act="st-guide">How starts work</button>
      </div>
      <div class="muted" style="font-size:13px;max-width:96ch;">How each training game begins. Every game begins in one of these ways, picked at random; you say how often. A share you type stays; the other starts share the rest. ${S.st.in_file ? "" : "This bot lists none, so every game starts with a kickoff; a change writes them into its settings. "}Changes wait until you press Apply.</div>
      <div id="st-general"></div>
      <div id="st-list" class="rw-list"></div>
    </div>
    <aside class="rw-aside" aria-label="Share of games"><div id="st-mix"></div></aside>
  </div>`;
  renderStartList();
}
function renderStartList() {
  const list = $("#st-list");
  if (!list || !S.st || !S.st.starts) return;
  keepFocus(() => put(list, S.st.starts.map(startHTML).join("") || '<div class="empty">No starts.</div>'));
  put($("#st-general"), fileMovedHTML(S.st, "starts") + ((S.st.general || []).length ? problemListHTML(S.st.general, S.st.general_paths) : ""));
  put($("#st-mix"), `<section class="card pad rw-panel"><div class="heading"><h3>Share of games</h3></div><div class="shares">${S.st.starts.map(e => `<div class="share"><span class="n">${esc(startOf(e.view).title)}</span><span class="pct num">${pct(e.share)}</span><div class="bar"><span style="width:${Math.round((e.share || 0) * 100)}%"></span></div></div>`).join("")}</div></section>`);
}
function stInput(i, key, value, label, extra) {
  const id = `st-${i}-${key.replace(/\W/g, "-")}`;
  return `<label class="rw-field" for="${id}">${esc(label)}<input id="${id}" class="field mono" type="text" data-st="${i}" data-k="${esc(key)}" value="${esc(value == null ? "" : value)}" ${extra || ""}></label>`;
}
// A setting left behind "Options": at its default, without a problem, and not one the start is chosen by.
function startFolded(e, p) {
  if (startOf(e.view).pack && p.path === "file") return !(e.problems || []).length;
  return !p.first && sameValue((e.view.params || {})[p.path], p.default) && !(e.problems || []).some(w => w.startsWith(p.label + ":"));
}
function startHTML(e, i) {
  const v = e.view, k = startOf(v), open = !!S.stOpts[i];
  const o = e.from != null && S.st.original ? S.st.original[e.from] : null;
  const fresh = !o, changed = fresh || JSON.stringify(canon(v)) !== JSON.stringify(canon(o));
  return `<section class="reward${changed ? " changed" : ""}" data-start="${i}">
    <div class="head">
      <div class="who"><span class="title">${esc(k.title)}</span><span class="kind mono codename">${esc(v.name)}</span>${fresh ? '<span class="badge new">new</span>' : changed ? '<span class="badge hot">changed</span>' : ""}</div>
      <span class="sharechip" title="Share of games that start this way">${pct(e.share)}</span>
      ${changed && !fresh ? `<button type="button" class="iconbtn" data-stundo="${i}" title="Undo the changes to this start" aria-label="Undo the changes to ${esc(k.title)}">${ICON.reset}</button>` : ""}
      <button type="button" class="iconbtn" data-stdel="${i}" title="Remove this start" aria-label="Remove ${esc(k.title)}">${ICON.trash}</button>
    </div>
    ${k.about ? `<div class="about full">${codeMarks(esc(k.about))}</div>` : ""}
    <div class="links">${k.more ? `<button type="button" class="more" data-stmore="${i}" aria-expanded="${!!S.stMore[v.name]}">${S.stMore[v.name] ? "Less" : "More"}</button>` : ""}</div>
    ${k.more && S.stMore[v.name] ? `<div class="morebox"><div class="about full">${codeMarks(esc(k.more))}</div></div>` : ""}
    ${!v.known ? `<div class="rw-problems">'${esc(v.name)}' is not a start NitroLearn knows.</div>` : ""}
    <div class="rw-grid">
      ${S.st.starts.length > 1 ? stInput(i, "share", e.share == null ? "" : Number((e.share * 100).toPrecision(3)), "Share of games (%)", `title="Type how many of 100 games should begin this way. The other starts share the rest as before."`) : ""}
      ${open || e.share == null ? stInput(i, "weight", v.weight, "Weight", 'title="How often games begin this way, compared with the other starts: the number the settings file keeps."') : ""}
      ${(k.params || []).filter(p => open || !startFolded(e, p)).map(p => { const val = (v.params || {})[p.path];
        if (p.kind === "bool") { const id = `st-${i}-${p.path}`; return `<label class="rw-opt" for="${id}" title="${esc(p.help)}"><input id="${id}" type="checkbox" data-st="${i}" data-k="params.${esc(p.path)}" ${val ? "checked" : ""}>${esc(p.label)}</label>`; }
        if (p.kind === "choice") { const id = `st-${i}-params-${p.path.replace(/\W/g, "-")}`; return `<label class="rw-field" for="${id}" title="${esc(p.help)}">${esc(p.label)}<select id="${id}" class="field" data-st="${i}" data-k="params.${esc(p.path)}">${p.options.map(o => `<option value="${esc(o)}" ${String(o) === String(val) ? "selected" : ""}>${esc(o)}</option>`).join("")}</select></label>`; }
        if (START_FILES[v.name] === p.path) return stInput(i, "params." + p.path, Array.isArray(val) ? val.join(", ") : val, p.label, `title="${esc(p.help)}"`) + `<button type="button" class="btn small" data-stfile="${i}">Choose a file…</button>`;
        return stInput(i, "params." + p.path, Array.isArray(val) ? val.join(", ") : val, p.label, `title="${esc(p.help)}"`); }).join("")}
      <button type="button" class="more rw-opts" id="st-${i}-opts" data-stopts="${i}" aria-expanded="${open}">${open ? "Fewer options" : "Options"}</button>
    </div>
    ${(e.problems || []).length ? `<div class="rw-problems" role="alert">${e.problems.map(p => `<span>${esc(p)}</span>`).join("")}</div>` : ""}
  </section>`;
}
// The setting of a start that names a file, with a button to choose it.
const START_FILES = { snapshots: "file", replay: "files" };
async function chooseStartFile(i) {
  const e = S.st.starts[i], bot = S.bot, out = await call("choose_start_file", e.view.name);
  if (out.cancelled || S.bot !== bot) return;
  if (out.error) return toast(out, true);
  const key = START_FILES[e.view.name], had = e.view.params[key];
  e.view.params[key] = key === "files" ? [].concat(typeof had === "string" ? had.split(",").map(x => x.trim()) : had || []).filter(Boolean).concat([out.file]) : out.file;
  return stageStarts();
}
function renderStartsAnew() { const list = $("#st-list"); if (list) list.replaceChildren(); return renderStartList(); }  // a refused number goes back to what it was
function startEdit(i, key, raw) {
  const e = S.st && S.st.starts[i];
  if (!e) return;
  if (key === "share") {
    const share = Number(String(decimalDot(raw)).replace("%", "").trim()) / 100;
    const others = S.st.starts.reduce((sum, x) => sum + (x === e ? 0 : startWeight(x)), 0);
    if (!(share >= 0 && share < 1) || !String(raw).trim() || !others) { toast(others ? "Type a number from 0 to 99, such as 30." : "Give another start some games first.", true); return renderStartsAnew(); }
    setShare(e, share);
  } else if (key === "weight") e.view.weight = decimalDot(raw);
  else if (key.startsWith("params.")) { const p = key.slice(7); e.view.params[p] = Array.isArray(startParam(e.view.name, p).default) ? raw : decimalDot(raw); }
  return stageStarts();
}
const startWeight = e => { const w = Number(e.view.weight); return isFinite(w) && w > 0 ? w : 0; };
// Gives `e` this share of the games. A share typed before stays as typed and the others make room; when the typed
// ones leave none, the one typed longest ago gives way. S.st.typed: the places typed at, oldest first.
function setShare(e, share) {
  const list = S.st.starts, me = list.indexOf(e), short = w => Number(w.toPrecision(4)), all = list.reduce((sum, x) => sum + startWeight(x), 0);
  const typed = (S.st.typed || []).filter(x => x !== me && list[x] && startWeight(list[x]));
  const part = x => startWeight(list[x]) / all, rest = () => list.map((_, x) => x).filter(x => x !== me && !typed.includes(x) && startWeight(list[x]));
  while (typed.length && (!rest().length || typed.reduce((sum, x) => sum + part(x), share) > 0.995)) typed.shift();
  S.st.typed = [...typed, me];
  const free = rest(), kept = typed.reduce((sum, x) => sum + part(x), 0), had = free.reduce((sum, x) => sum + part(x), 0);
  // With none typed the others' weights stay, so the list of changes names this one alone.
  if (typed.length) free.forEach(x => { list[x].view.weight = short(startWeight(list[x]) / had * (1 - share - kept)); });
  e.view.weight = short(share * (typed.length ? all : had * all / (1 - share)));
}
function startParam(name, path) { return (startKind(name).params || []).find(p => p.path === path) || {}; }
// The weight that gives a new start a tenth of the games: at weight 1 beside a kickoff at 1 it would take half.
function newStartWeight() {
  const others = S.st.starts.reduce((sum, e) => { const w = Number(e.view.weight); return sum + (isFinite(w) && w > 0 ? w : 0); }, 0);
  return others ? Number((others * S.st.new_share / (1 - S.st.new_share)).toPrecision(4)) : 1;
}
const START_GROUPS = [["For every bot", ["kickoff", "random", "replay"]], ["To practise one thing", ["ball_touch", "boost_pickup", "shot", "save", "aerial_ball", "airborne", "fifty_fifty", "wall_read", "pass_setup"]], ["Trick moves and your own moments", null]];
function addStartModal() {
  const list = S.st.catalog || [], named = START_GROUPS.flatMap(([, names]) => names || []);
  const have = new Set(S.st.starts.map(e => e.view.name));
  const item = k => `<div class="catalog-item"><button type="button" class="catalog-pick" data-stadd="${esc(k.name)}"><span class="row" style="gap:8px;"><b>${esc(k.title)}</b>${have.has(k.name) ? '<span class="badge">in use</span>' : ""}</span><span class="about full">${esc(k.about)}</span><span class="pick-word" aria-hidden="true">+ Add this start</span></button></div>`;
  modal(`<h2 class="display">Add a start</h2>
    <div class="muted">A new start begins with 1 of 10 games. You can change that after.</div>
    <div class="catalog"><div class="catalog-item"><button type="button" class="catalog-pick" data-act="st-pack"><span class="row" style="gap:8px;"><b>A Rocket League training pack</b></span><span class="about full">Paste a pack's code, or pick one you have opened in the game. Its shots become the bot's starts.</span><span class="pick-word" aria-hidden="true">+ Choose a pack</span></button></div>${START_GROUPS.map(([title, names]) => { const some = names ? names.map(n => list.find(k => k.name === n)).filter(Boolean) : list.filter(k => !named.includes(k.name)); return some.length ? `<div class="catalog-head">${title}</div>${some.map(item).join("")}` : ""; }).join("")}</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Close</button></div>`);
  $(".modal").classList.add("wide");
}
function addStart(name) {
  const k = startKind(name), params = {}, back = goneBefore(S.st, v => v.name === name);
  (k.params || []).forEach(p => { params[p.path] = p.default; });
  Object.assign(params, k.new); S.st.typed = [];
  if (back) toast(`${k.title} is back, with the weight and settings it had.`);
  return showStart(back ? putBack(S.st, back) : putIn(S.st.starts, { from: null, view: { name, known: true, weight: newStartWeight(), params } }));
}
function showStart(i) {
  return stageStarts().then(() => { const card = document.querySelector(`[data-start="${i}"]`); if (card) card.scrollIntoView({ block: "center" }); });
}
// As the rewards: edits go to Python one at a time with every start; an overtaken answer is dropped.
let stSeq = 0, stChain = Promise.resolve();
function stageStarts() {
  const bot = S.bot, seq = ++stSeq;
  stChain = stChain.then(async () => {
    if (seq !== stSeq || S.bot !== bot || !S.st || !S.st.starts) return;
    const out = await call("stage_starts", bot, S.st.starts.map(e => ({ from: e.from, view: e.view })));
    if (seq !== stSeq || S.bot !== bot) return;
    if (out.file_changed && out.error) { S.st = null; if (S.tab === "starts") renderTab(); }  // its banner has the button
    if (out.error) return toast(out, true);
    Object.assign(S.st, out);
    S.data.start_changes = out.changes || [];
    renderStartList(); renderPending(); updateTabs(); updateHead();
  });
  return stChain;
}

ACTIONS["st-guide"] = () => guideModal("How starts work", Object.entries((S.st && S.st.guide) || {}).map(([k, v]) => [GUIDE_NAMES[k] || startKind(k.slice(6)).title, v]));
S.stMore = {}; S.stOpts = {};
ACTIONS["st-add"] = () => addStartModal();
on("click", t => {
  if (t.dataset.stadd != null) { closeModal(); return addStart(t.dataset.stadd); }
  if (t.dataset.stmore != null) { const n = S.st.starts[+t.dataset.stmore].view.name; S.stMore[n] = !S.stMore[n]; return renderStartList(); }
  if (t.dataset.stopts != null) { S.stOpts[t.dataset.stopts] = !S.stOpts[t.dataset.stopts]; return renderStartList(); }
  if (t.dataset.stfile != null) return chooseStartFile(+t.dataset.stfile);
  if (t.dataset.stdel != null) { const i = +t.dataset.stdel; S.stOpts = {}; S.st.typed = []; takeOut(S.st, i, startOf(S.st.starts[i].view).title, gone => showStart(putBack(S.st, gone))); return stageStarts(); }
  if (t.dataset.stundo != null) { const st = S.st.starts[+t.dataset.stundo], o = S.st.original[st.from]; if (o) st.view = JSON.parse(JSON.stringify(o)); return stageStarts(); }
  return SKIP;
});
on("change", el => {
  if (el.dataset.st != null) return startEdit(+el.dataset.st, el.dataset.k, el.type === "checkbox" ? el.checked : el.value);
  return SKIP;
});
TAB_VIEWS.starts = renderStarts;
