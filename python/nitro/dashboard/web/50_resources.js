// The Resources page: the files added to the library (settings files, reward sets, your own Rust rewards),
// notes on them, converting replays, and building NitroLearn with your own rewards. Its sections are listed
// on the left; a search narrows them all.
async function loadResources() {
  const replays = Promise.all([loadConverting(), loadDataset()]);
  const out = await call("resources");
  S.res = Object.assign(S.res || { query: "", notesOpen: {} }, out.error ? { error: out.error } : out, { loaded: true });
  if (S.res.build === "running" && !S.res.buildLive) S.res.buildLive = { state: "running", text: "", next: 0 };
  if (S.view === "resources") renderResources();
  await replays;
}
function resJump(section) {
  if (section === "rewards" && !S.res.allRewards) { S.res.allRewards = true; renderResources(); }
  const el = document.getElementById("res-" + section), band = $("#band");
  if (el) window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - (band ? band.offsetHeight : 0) - 14);
}
function resShown(...texts) {
  const q = ((S.res && S.res.query) || "").trim().toLowerCase();
  return !q || texts.some(t => String(t || "").toLowerCase().includes(q));
}
function resRow(r) {
  const notes = S.res.notes || {}, note = notes[r.noteKey] || "", open = S.res.notesOpen[r.noteKey];
  const id = "res-note-" + r.noteKey.replace(/\W/g, "-");
  return `<div class="setting res-row">
    <div class="what"><div class="name">${esc(r.title)}${(r.chips || []).map(c => `<span class="badge">${esc(c)}</span>`).join("")}</div>${r.path ? `<div class="path mono">${esc(r.path)}</div>` : ""}</div>
    <div class="control">${r.removeId ? `<button type="button" class="iconbtn" data-resremove="${esc(r.removeId)}" title="Take off the list (the file stays)" aria-label="Take ${esc(r.title)} off the list">${ICON.trash}</button>` : ""}</div>
    ${r.about ? `<div class="help full">${esc(r.about)}</div>` : ""}
    ${r.problem ? `<div class="err help full">${esc(r.problem)}</div>` : ""}
    ${open ? "" : `<div class="links"><button type="button" class="more" data-resnote="${esc(r.noteKey)}" aria-label="${note ? "Change the note" : "Add a note"} for ${esc(r.title)}">${note ? "Change the note" : "Add a note"}</button></div>`}
    ${note && !open ? `<div class="notetext">${esc(note)}</div>` : ""}
    ${open ? `<div class="notebox"><textarea class="field" id="${id}" aria-label="Note for ${esc(r.title)}">${esc(note)}</textarea><div class="row"><button type="button" class="btn small primary" data-resnotesave="${esc(r.noteKey)}">Save note</button><button type="button" class="btn small" data-resnoteclose="${esc(r.noteKey)}">Close</button></div></div>` : ""}
  </div>`;
}
// One section of the page: { id, title, about, rows } listed as ruled rows, or { id, title, html } drawn by
// its own function (`count` is then what its line in the list on the left says). `lead` goes above the rows;
// `first`: only that many of them show until all are asked for.
function resSectionHTML(sec) {
  if (sec.html != null) return sec.html ? `<div class="res-section" id="res-${sec.id}">${sec.html}</div>` : "";
  const shown = resRowsShown(sec.rows);
  if (!shown.length && S.res.query) return "";
  const some = sec.first && !S.res.query.trim() ? shown.slice(0, sec.first) : shown;
  return `<section class="res-section" id="res-${sec.id}"><div class="heading"><h2 class="display">${esc(sec.title)}</h2><span class="muted grow">${esc(sec.about)}</span></div>
    ${sec.lead || ""}<div class="set-rows">${some.map(resRow).join("") || '<div class="set-hint">None yet.</div>'}</div>${some.length < shown.length ? `<div class="row" style="margin-top:10px;"><button type="button" class="btn small" data-act="res-all">Show all ${shown.length} rewards</button></div>` : ""}</section>`;
}
function resRowsShown(rows) { return rows.filter(r => resShown(r.title, r.about, r.path, ((S.res.notes || {})[r.noteKey]) || "")); }
function renderResources() {
  const top = `<div class="heading"><h1 class="display">Resources</h1><div class="row"><button type="button" class="btn small primary" data-act="res-add">Add a file…</button></div></div>`;
  if (!S.res || !S.res.loaded) { $("#main").innerHTML = top + '<div class="empty">Loading…</div>'; if (!S.res || !S.res.loading) { S.res = Object.assign(S.res || { query: "", notesOpen: {} }, { loading: true }); loadResources(); } return; }
  if (S.res.error) { $("#main").innerHTML = top + troubleHTML(S.res); return; }
  const files = S.res.files || [];
  const added = kind => files.filter(f => f.kind === kind || (kind === "rust" && f.kind.startsWith("rust_")));
  const built = f => f.kind === "rust_reward" ? (f.built ? ["in this build"] : ["not built yet"]) : f.kind.startsWith("rust_") ? ["building these comes later"] : [];
  const fileRow = f => ({ title: f.title, chips: [KIND_TITLES[f.kind] || f.kind].concat(built(f), f.built_in ? ["comes with NitroLearn"] : [], f.trick_move ? ["trick move"] : []), about: f.kind === "rust_reward" ? (f.built ? "Built into this NitroLearn: it is in every bot's Add reward list." : "Press Build to compile it into NitroLearn.") : f.about, problem: f.problem, path: f.path, noteKey: "file:" + f.id, removeId: f.built_in ? "" : f.id });
  const sources = (S.res.sources || []).map(s => ({ title: s.title, chips: [s.group === "preset" ? "preset" : s.group === "my-settings" ? "my-settings" : "added"], about: s.about, noteKey: "file:" + (s.group === "preset" ? s.id : (files.find(f => "file:" + f.path === s.id) || { id: s.id.replace(/\W/g, "").slice(-40) }).id), removeId: s.group === "library" ? (files.find(f => "file:" + f.path === s.id) || {}).id : "" }));
  const brokenSettings = added("settings").filter(f => f.problem).map(fileRow);
  const obs = S.res.observation || { options: [], help: "" };
  const kept = Object.values(((S.conv || {}).store || {}).counts || {}).reduce((a, v) => a + v, 0);
  const sections = [
    { id: "replays", title: "Converted replays", html: resShown("converted replays convert") ? convertHTML() : "", count: kept },
    { id: "download", title: "Download replays", html: resShown("download replays dataset high-level") ? datasetHTML() : "", count: Object.values((S.ds || {}).here || {}).reduce((a, v) => a + v, 0) },
    { id: "settings", title: "Settings files", about: "Starting points for new bots: the presets, your files in my-settings, and settings files you added.", rows: sources.concat(brokenSettings) },
    { id: "sets", title: "Reward sets", about: "Rewards kept apart from a bot, to load into one from its Rewards tab (which can also save one).", rows: added("rewards").map(fileRow) },
    { id: "rust", title: "Your Rust files", about: "Your own rewards, compiled into NitroLearn by Build (observation builders and action parsers come later). The guide starts from an example.", rows: added("rust").map(fileRow), lead: `<div class="row" style="margin-bottom:10px;"><button type="button" class="btn small" data-act="open-rewards-guide">Open the guide</button></div>` + buildHTML(added("rust")) },
    { id: "rewards", title: "Built in: rewards", about: "Every reward a bot can use, with what it pays for.", first: S.res.allRewards ? 0 : 8, rows: (S.res.rewards || []).map(k => ({ title: k.title, chips: [k.name].concat(k.every_step ? ["every step"] : [], k.trick_move ? ["trick move"] : []), about: k.about, noteKey: "reward:" + k.name })) },
    { id: "observations", title: "Built in: observations", about: obs.help, rows: obs.options.map(o => ({ title: o, chips: ["env.observation"], noteKey: "observation:" + o })) },
  ];
  const nav = sections.map(sec => {
    const n = sec.rows ? resRowsShown(sec.rows).length : sec.count;
    const gone = sec.rows ? !n && !!S.res.query : !sec.html;
    return `<button type="button" class="set-group" data-resjump="${sec.id}" ${gone ? "disabled" : ""}><span class="t">${esc(sec.title)}</span><span class="n">${Number(n || 0).toLocaleString("en-US")}</span></button>`;
  }).join("");
  const body = sections.map(resSectionHTML).join("");
  $("#main").innerHTML = top + `
    <div class="muted" style="font-size:13px;max-width:104ch;">Files you add are recognised by what they hold and offered where they fit: settings files as starting points in the new-bot form, reward sets in a bot's Rewards tab. The files stay where they are. Notes can go on anything here, the built-in rewards and observations too.</div>
    <div class="set-layout">
      <aside class="set-nav" aria-label="Sections of this page">
        <label class="search"><span class="sr">Search resources</span>${ICON.search}<input id="res-search" class="field" type="search" placeholder="Search resources and notes" value="${esc(S.res.query)}"></label>
        <nav class="set-groups" aria-label="Sections">${nav}</nav>
      </aside>
      <div class="set-main res-main">${body || '<div class="card empty">Nothing here matches that search.</div>'}</div>
    </div>`;
  placeSettingsNav();
  const box = $("#res-search");
  if (S.res.focusSearch && box) { box.focus(); box.setSelectionRange(box.value.length, box.value.length); }
}
// ---------- converted replays: replays converted once, for every bot's replay copy ----------
async function loadConverting() {
  const after = S.conv && S.conv.state === "running" ? S.conv.next || 0 : 0;
  const out = await call("converting", after);
  if (out.error) return;
  const text = after && S.conv ? (S.conv.text || "") + (out.text || "") : out.text || "";
  S.conv = Object.assign(S.conv || { limit: "" }, out, { text: text.slice(-60000), loaded: true });
  if (S.view === "resources") renderConvert();
}
function renderConvert() { const box = $("#convert"); if (box) { const more = box.querySelector("details:not(.tech)"), open = !!more && more.open; box.outerHTML = convertHTML(); if (open) $("#convert details:not(.tech)").open = true; const pre = $("#convert .tech pre"); if (pre) pre.scrollTop = pre.scrollHeight; } }
async function countConvert(list) {
  const key = JSON.stringify(list);
  S.cvCounting = key;
  const out = await call("count_replays", list);
  if (S.cvCounting !== key) return;
  S.cvCounting = null;
  if (!out.error) { S.cvCount = { key, out }; renderConvert(); }
}
function convertHTML() {
  if (!S.conv || !S.conv.loaded) { if (!S.convLoading) { S.convLoading = true; loadConverting().finally(() => { S.convLoading = false; }); } return '<section id="convert"><div class="heading"><h2 class="display">Converted replays</h2></div><div class="set-hint">Loading…</div></section>'; }
  const c = S.conv, n = x => Number(x || 0).toLocaleString("en-US"), gb = b => (Number(b || 0) / 2 ** 30).toFixed(1);
  const counts = Object.entries((c.store || {}).counts || {}).filter(([, v]) => v > 0);
  const kept = counts.reduce((a, [, v]) => a + v, 0);
  const counts0 = Object.entries(c.unfitted || {}).filter(([, v]) => v > 0), older = counts0.reduce((a, [, v]) => a + v, 0);
  const list = c.folders || [], key = JSON.stringify(list), counted = S.cvCount && S.cvCount.key === key ? S.cvCount.out : null;
  if (!counted && S.cvCounting !== key) countConvert(list);
  const rows = list.map((f, i) => { const one = counted && counted.folders[i]; return `<div class="cp-folder"><span class="mono grow" title="${esc(f)}">${esc(f)}</span><span class="muted">${one ? (one.missing ? "not found" : n(one.replays) + (Number(one.replays) === 1 ? " replay" : " replays")) : "counting…"}</span><button type="button" class="btn small" data-act="cv-remove" data-i="${i}" ${c.state === "running" ? "disabled" : ""}>Remove</button></div>`; }).join("");
  const own = list.length ? "" : `<div class="muted" style="font-size:13px;">None chosen: the game's own replay folders${counted ? ", " + n(counted.total) + " replays there" : ""}.</div>`;
  const p = c.progress, running = c.state === "running";
  const share = p && p.todo ? Math.min(1, p.done / p.todo) : 0;
  const left = p && p.seconds_left != null ? (p.seconds_left >= 3600 ? Math.floor(p.seconds_left / 3600) + " h " + Math.round(p.seconds_left % 3600 / 60) + " min" : Math.max(1, Math.round(p.seconds_left / 60)) + " min") : "";
  const words = { none: "", running: "Converting…", done: p && !Number(p.found) ? "" : "Done.", stopped: "Stopped. What was converted is kept; Convert carries on with the rest." }[c.state] || "";
  const nothing = c.state === "done" && p && !Number(p.found);
  const progress = nothing ? `<div class="banner warn trouble" role="status" data-no-replays><div class="grow">There are no replays in ${list.length === 1 ? "this folder" : "these folders"}, so nothing was converted. Save some in the game (Match History, Save Replay), choose another folder, or download some.</div><div class="acts"><button type="button" class="btn small" data-act="cv-add">Add a folder…</button>${actionsHTML([{ do: "download_replays", label: "Download replays" }])}</div></div>` : p && (running || c.state !== "none") ? `<div style="display:flex;flex-direction:column;gap:6px;">
      <div class="row"><b>${n(p.done)} of ${n(p.todo)} converted</b><span class="muted">${p.per_minute} a minute${running && left ? " · about " + left + " left" : ""}</span></div>
      <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(100 * share)}"><span style="width:${(100 * share).toFixed(1)}%"></span></div>
      <div class="muted" style="font-size:13px;">${n(p.found)} ${Number(p.found) === 1 ? "replay" : "replays"} in the folders, ${n(p.found - p.todo)} converted before or not usable. Kept now: ${n(p.kept)}${Object.keys(p.by_size || {}).length ? " (" + Object.entries(p.by_size).sort().map(([k, v]) => k + " " + n(v)).join(", ") + ")" : ""}${p.failed ? "; " + n(p.failed) + " could not be converted" : ""}.</div>
      ${p.disk_full ? '<div class="banner bad" style="font-size:13px;">The disk has under 20 GB free, so converted replays are no longer kept. Free some space and press Convert again.</div>' : ""}
    </div>` : "";
  const stat = (k, v) => `<div class="stat"><div class="k">${k}</div><div class="v display">${v}</div></div>`;
  return `<section id="convert"><div class="heading"><h2 class="display">Converted replays</h2><span class="muted grow">Replays are converted once and kept, for every bot that learns from them.</span></div>
   <div class="card pad rw-panel res-card">
    <div class="row" style="gap:12px 34px;align-items:flex-end;">${stat("Replays ready", n(kept))}${stat("Their size", gb((c.store || {}).bytes) + " GB")}${stat("Free on the disk", gb((c.store || {}).free) + " GB")}</div>
    <div class="ink2" style="font-size:13px;max-width:110ch;">Turns replay files into something your bots can learn from. It is slow, but each replay is done only once, and the PC stays usable meanwhile.</div>
    <details class="muted" style="font-size:13px;max-width:110ch;"><summary class="more">See more</summary>Converting plays each replay again in the simulator to find every button press, then works out the exact tick each press and update took effect (the timing fit). Every replay converted, here or by any bot's replay copy, is kept by game size, and every copy uses the kept ones first. Converting teaches no bot anything by itself. It uses all ${n(c.threads)} threads of this PC at low priority. A 5-minute replay takes about 8 to 10 MB.</details>
    ${counts.length ? `<div class="chips">${counts.map(([k, v]) => `<span class="chip">${esc(k)}: ${n(v)}</span>`).join("")}</div>` : ""}
    <div class="cp-list" style="max-width:860px;"><span class="cap muted">Folders to convert</span>${rows}${own}<div class="row"><button type="button" class="btn small" data-act="cv-add" ${running ? "disabled" : ""}>Add a folder…</button>${counted && list.length > 1 ? `<span class="muted">${n(counted.total)} replays in all</span>` : ""}</div></div>
    ${older ? `<div class="muted" style="font-size:13px;max-width:110ch;">Kept before without the timing fit: ${n(older)} (${counts0.map(([k, v]) => esc(k) + " " + n(v)).join(", ")}), for the bots made before it. Converting leaves them as they are unless you tick the box below.</div>
    <label class="row" style="font-size:13px;gap:8px;"><input type="checkbox" id="cv-reconvert" data-act="cv-reconvert" ${c.reconvert ? "checked" : ""} ${running ? "disabled" : ""}> Also convert those again, with the timing fit, so new bots can use them. This takes hours for a big store: roughly 10 seconds a replay on a fast PC converting 10 at once (about 12 hours for 40,000).</label>` : ""}
    <div class="row"><label class="muted" for="cv-limit" style="font-size:13px;">How many (newest first; empty for all)</label><input id="cv-limit" class="field" style="width:110px;" inputmode="numeric" value="${esc(c.limit || "")}" ${running ? "disabled" : ""}>
      <span class="grow"></span>${running ? '<button type="button" class="btn" data-act="cv-stop">Stop</button>' : '<button type="button" class="btn primary" data-act="cv-start">Convert</button>'}</div>
    ${c.state === "failed" ? troubleHTML({ why: c.why || "It stopped before it was done. What was converted is kept. Press Convert to go on.", details: textToo(c), actions: c.actions }, { key: "convert" }) : words ? `<div class="muted" style="font-size:13px;">${esc(words)}</div>` : ""}
    ${progress}
    ${c.state === "failed" ? "" : detailsHTML(c.text, "convert-text")}
   </div></section>`;
}
async function pollConverting() { if (S.view === "resources" && S.conv && S.conv.state === "running") await loadConverting(); }
// ---------- downloading replays: high-level games, best first, no ballchasing key ----------
async function loadDataset() {
  const was = S.ds && S.ds.state, after = was === "running" ? S.ds.next || 0 : 0;
  const out = await call("dataset", after);
  if (out.error) return;
  const text = after && S.ds ? (S.ds.text || "") + (out.text || "") : out.text || "", rest = out.carry_on;
  // A download that runs elsewhere, or did not end (Download carries on with it): what it was asked for is chosen.
  const left = !S.ds && rest ? { size: rest.size, what: rest.converted ? "converted" : "replays", count: String(rest.asked == null ? 1000 : rest.asked) } : {};
  S.ds = Object.assign(S.ds || { size: "1v1", count: "1000", convert: true, what: "replays", ...left }, out, { text: text.slice(-60000), loaded: true, converted: out.converted || (S.ds || {}).converted || null });
  if (was !== out.state) S.ds.sizesKey = null;
  if (S.view === "resources") renderDataset();
  if (left.what === "converted" && !S.ds.converted) await ACTIONS["ds-list"]();  // its list is not kept here
}
function renderDataset() { const box = $("#dataset"); if (box) { box.outerHTML = datasetHTML(); const pre = $("#dataset .tech pre"); if (pre) pre.scrollTop = pre.scrollHeight; } datasetSizes(); }
async function pollDataset() { if (S.view === "resources" && S.ds && S.ds.state === "running") await loadDataset(); }
const dsGB = b => (Number(b || 0) / 2 ** 30).toFixed(1) + " GB", dsN = x => Number(x || 0).toLocaleString("en-US");
function dsCount() { const raw = String(S.ds.count || "").trim().replace(/[,_ ]/g, ""); return /^\d+$/.test(raw) ? Number(raw) : null; }
// What the chosen number of games comes to, for each choice, from the lists fetched before.
async function datasetSizes() {
  const d = S.ds, count = d && dsCount();
  if (!d || !(d.published || d.converted) || count == null) return;
  const key = JSON.stringify([d.size, count, d.convert]);
  if (d.sizesKey === key) return;
  d.sizesKey = key;
  const out = await call("dataset_sizes", d.size, count, d.convert);
  if (S.ds !== d || d.sizesKey !== key) return;
  d.sizesFor = out.error ? null : out;
  ["replays", "converted"].forEach(which => { const el = $("#ds-size-" + which); if (el) el.innerHTML = dsSizeWords(which); });
  const room = $("#ds-room");
  if (room) room.innerHTML = dsRoomHTML();
}
function dsSizeWords(which) {
  const e = (S.ds.sizesFor || {})[which];
  if (!e) return S.ds.looking ? "Looking up how big that is…" : "";
  if (!e.parts) return "Every game you asked for is on this PC already.";
  const kept = which === "converted" ? "ready at once, with nothing to convert" : S.ds.convert ? `about ${dsGB(e.stays)} once converted` : "not converted";
  return `<b>${dsGB(e.bytes)}</b> to download: ${dsN(e.replays)} games in ${dsN(e.parts)} ${e.parts === 1 ? "part" : "parts"} (they come in whole parts), ${kept}.`;
}
function dsRoomHTML() {
  const e = (S.ds.sizesFor || {})[S.ds.what === "converted" && !(S.ds.converted || {}).why ? "converted" : "replays"];
  if (!e) return "";
  if (e.fits || !e.parts) return `<span class="muted">This disk has ${dsGB(e.free)} free.</span>`;
  return `<div class="banner warn" style="font-size:13px;">This disk has ${dsGB(e.free)} free, and that many games need ${dsGB(e.needs)}. Choose fewer games, or free some space on the disk first. If you download anyway, it stops before the disk is full and keeps what it has.</div>`;
}
// The folders a bot copies the chosen games from.
function dsFolders() {
  const d = S.ds, ready = d.what === "converted" && !(d.converted || {}).why;
  return ((d.use || {})[ready ? "converted" : "replays"] || {})[d.size] || [];
}
function datasetHTML() {
  if (!S.ds || !S.ds.loaded) return '<section id="dataset"><div class="heading"><h2 class="display">Download replays</h2></div><div class="set-hint">Loading…</div></section>';
  const d = S.ds, n = dsN, running = d.state === "running", p = d.progress, c = d.converting, off = running ? "disabled" : "";
  const sizes = Object.keys(d.published || {}).length ? Object.keys(d.published).sort() : d.sizes;
  const why = (d.converted || {}).why, ready = d.what === "converted" && !why;
  const stat = (k, v) => `<div class="stat"><div class="k">${k}</div><div class="v display">${v}</div></div>`;
  const have = ready && d.converted ? d.converted.here : d.here;
  const here = sizes.map(sz => stat(sz + (ready ? " converted here" : " here"), n((have || {})[sz]))).join("");
  const listed = ready && d.converted ? d.converted.published : d.published;
  const offered = d.unavailable ? `<div class="banner" style="font-size:13px;">${esc(d.unavailable)}</div>` : listed ? `<div class="chips">${Object.entries(listed).sort().map(([k, v]) => `<span class="chip">${esc(k)}: ${n(v.replays)} replays, ${dsGB(v.bytes)}</span>`).join("")}</div>` : `<div class="row"><button type="button" class="btn small" data-act="ds-list" ${d.looking ? "disabled" : ""}>See what can be downloaded</button></div>`;
  const left = s => s == null ? "" : s >= 3600 ? Math.floor(s / 3600) + " h " + Math.round(s % 3600 / 60) + " min" : Math.max(1, Math.round(s / 60)) + " min";
  const share = p && p.bytes_total ? Math.min(1, p.bytes_done / p.bytes_total) : 0;
  const fetching = p && p.chunks ? `<div class="row"><b>Downloading ${esc(p.size)}${p.converted ? ", already converted" : ""}: part ${n(p.chunk)} of ${n(p.chunks)}</b><span class="muted">${dsGB(p.bytes_done)} of ${dsGB(p.bytes_total)} · ${p.mb_per_second} MB/s${running && p.seconds_left != null && p.state === "downloading" ? " · about " + left(p.seconds_left) + " left" : ""}</span></div>
      <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(100 * share)}"><span style="width:${(100 * share).toFixed(1)}%"></span></div>
      <div class="muted" style="font-size:13px;">${n(p.replays_new)} new replays so far.</div>` : "";
  const converting = running && p && p.state === "downloaded" && p.convert && c && c.todo ? `<div class="muted" style="font-size:13px;">Converting: ${n(c.done)} of ${n(c.todo)}${c.seconds_left != null ? " · about " + left(c.seconds_left) + " left" : ""}.</div>` : "";
  const problem = !running && p && (p.state === "disk_full" || p.state === "failed") && p.note, failed = problem || d.state === "failed";
  const words = failed ? "" : { done: "Done. The games are on this PC, ready to teach a bot with.", stopped: "Stopped. What was downloaded stays. Press Download again to carry on." }[d.state] || "";
  const folders = dsFolders();
  const choice = (value, title, under, no) => `<div><label class="check"><input type="radio" name="ds-what" id="ds-what-${value}" value="${value}" ${(value === "converted") === ready ? "checked" : ""} ${no ? "disabled" : off}><span class="${no ? "muted" : ""}">${title}</span></label>
      <div class="muted" style="font-size:13px;margin-left:26px;max-width:100ch;">${under}</div></div>`;
  return `<section id="dataset"><div class="heading"><h2 class="display">Download replays</h2><span class="muted grow">Games by SSL players, to teach a bot with.</span></div>
   <div class="card pad rw-panel res-card">
    <div class="row" style="gap:12px 34px;align-items:flex-end;">${here}</div>
    ${offered}
    <div class="ink2" style="font-size:13px;max-width:110ch;">Downloads ${esc(d.about || "ranked games")}: the best games first, and only as many as you ask for. A stopped download carries on where it stopped, and games you already have are never downloaded again.</div>
    <div class="row"><label class="muted" for="ds-size" style="font-size:13px;">Game size</label><select id="ds-size" class="field" style="width:110px;" ${off}>${sizes.map(sz => `<option ${sz === d.size ? "selected" : ""}>${esc(sz)}</option>`).join("")}</select>
      <label class="muted" for="ds-count" style="font-size:13px;">How many new games (0 for all)</label><input id="ds-count" class="field" style="width:110px;" inputmode="numeric" value="${esc(d.count)}" ${off}></div>
    <div role="radiogroup" aria-label="What to download" style="accent-color:var(--yellow);display:flex;flex-direction:column;gap:10px;">
     ${choice("replays", "The replays themselves (smaller download, converted on this PC)", `<div id="ds-size-replays">${dsSizeWords("replays")}</div>${ready ? "" : `<label class="check" style="margin-top:6px;"><input type="checkbox" id="ds-convert" ${d.convert ? "checked" : ""} ${off}><span>Convert them after downloading</span></label>`}`)}
     ${choice("converted", "Already converted (bigger download, ready at once)", why ? esc(why) : `<div id="ds-size-converted">${dsSizeWords("converted")}</div>`, !!(why || d.unavailable))}
    </div>
    ${d.arena === false ? `<div class="banner warn" style="font-size:13px;"><span class="grow">The arena files are missing on this PC. NitroLearn needs them to convert replays and to teach a bot with them, converted already or not.</span>${actionsHTML([{ do: "get_arena" }]).replaceAll(" strong", "")}</div>` : ""}
    <div id="ds-room" style="font-size:13px;">${dsRoomHTML()}</div>
    <div class="row"><span class="grow"></span>${running ? '<button type="button" class="btn" data-act="ds-stop">Stop</button>' : d.unavailable ? "" : '<button type="button" class="btn primary" data-act="ds-start">Download</button>'}</div>
    ${failed ? troubleHTML({ why: problem || d.why || "It stopped before it was done. What was downloaded stays. Press Download again to carry on.", details: textToo(d), actions: d.actions }, { key: "dataset", more: d.unavailable ? "" : '<button type="button" class="btn small" data-act="ds-start">Try again</button>' }) : words ? `<div class="muted" style="font-size:13px;">${esc(words)}</div>` : ""}
    ${fetching}${converting}
    ${!running && folders.length ? `<div class="row"><button type="button" class="btn small" data-act="ds-use">Use the ${esc(d.size)} replays for a bot…</button></div>
    <div class="muted" id="ds-folders" style="font-size:13px;">They are in ${folders.length > 1 ? "these folders" : "this folder"}:${folders.map(f => `<div class="row" style="gap:8px;margin-top:6px;"><span class="mono" style="overflow-wrap:anywhere;">${esc(f)}</span><button type="button" class="btn small" data-act="tool-copy-path" data-path="${esc(f)}">Copy</button></div>`).join("")}</div>` : ""}
    ${failed ? "" : detailsHTML(d.text, "dataset-text")}
    <div class="muted" style="font-size:12px;">${esc(d.credit || "")}</div>
   </div></section>`;
}
// Adds the downloaded replays' folder to a bot that has no save yet: only such a bot learns from replays first.
ACTIONS["ds-use"] = () => {
  const bots = homeBots().filter(b => !b.saves && !botRuns(b) && b.status !== "problem");
  modal(`<h2 class="display">Use these replays for a bot</h2>
    ${bots.length ? `<div>The bot copies how these players play before it trains. Only a bot without a save can start this way.</div>
      <label class="f">Bot<select id="ds-bot" class="field">${bots.map(b => `<option>${esc(b.name)}</option>`).join("")}</select></label>`
    : "<div>Only a bot without a save can learn from replays first. Make a new one: in New bot, pick <b>Learn from my replays first</b>, then press this button again.</div>"}
    <div class="muted" style="font-size:13px;">A bot that trains already can copy replays while it trains: its Replays in training tab. It takes the converted ones by itself.</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button>${bots.length ? '<button type="button" class="btn primary" data-act="ds-use-go">Add the folder</button>' : '<button type="button" class="btn primary" data-act="newbot-close">New bot</button>'}</div>`);
};
ACTIONS["newbot-close"] = () => { closeModal(); return ACTIONS.newbot(); };
ACTIONS["ds-use-go"] = async () => {
  const bot = $("#ds-bot").value, folders = dsFolders();
  const data = await call("bot", bot);
  if (data.error) return toast(data, true);
  const items = allSections(data.settings || []).flatMap(s => s.items);
  const now = path => (data.pending || {})[path] ?? (items.find(i => i.path === path) || {}).value;
  const kept = [...new Set([].concat(now("pretrain.replays") || [], folders).filter(Boolean))];
  const changes = [["pretrain.replays", kept], ["pretrain.enabled", true]];
  if (!Number(now("pretrain.batch_replays"))) changes.push(["pretrain.batch_replays", 100]);  // rounds: any number of games, converted ones too
  for (const [path, value] of changes) {
    const out = await call("stage", bot, path, value);
    if (out.error) return toast(out, true);
  }
  return DO.open_setting({ bot, path: "pretrain.replays" }).then(() => toast((folders.length > 1 ? "The folders are" : "The folder is") + " added. Press Apply to keep it."));
};
ACTIONS["ds-list"] = async () => {
  const d = S.ds, draw = () => S.view === "resources" && keepFocus(renderDataset);
  if (d.looking) return;
  d.looking = true; draw();
  const out = await call("dataset_published");
  d.looking = false;
  if (out.error) { draw(); return toast(out, true); }
  if (out.unavailable) { Object.assign(d, { unavailable: out.unavailable, what: "replays" }); return draw(); }
  Object.assign(d, { unavailable: null, published: out.published, about: out.about, credit: out.credit, converted: out.converted, sizesKey: null });
  return draw();
};
ACTIONS["ds-start"] = async () => {
  const d = S.ds, count = dsCount(), converted = d.what === "converted" && !(d.converted || {}).why;
  if (count == null) return toast("Type how many games as a whole number, or 0 for all of them.", true);
  const out = await call("dataset_start", d.size, count, d.convert, converted);
  if (out.error) { toast(out, true); return loadDataset(); }  // another window's download shows here
  if (out.unavailable) { d.unavailable = out.unavailable; return renderDataset(); }
  toast("Downloading replays…");
  Object.assign(d, { state: "running", text: "", next: 0, progress: null });
  return renderDataset();
};
ACTIONS["ds-stop"] = async () => { const out = await call("dataset_stop"); if (out.error) toast(out, true); else toast("Stopped. What was downloaded stays."); return loadDataset(); };
on("change", el => {
  if (el.name === "ds-what") S.ds.what = el.value;
  else if (el.id === "ds-size") S.ds.size = el.value;
  else if (el.id === "ds-convert") S.ds.convert = el.checked;
  else return SKIP;
  keepFocus(renderDataset);
  return el.value === "converted" && !S.ds.converted ? ACTIONS["ds-list"]() : undefined;  // looks up how big they are
});
on("input", el => { if (el.id === "ds-count") { S.ds.count = el.value; clearTimeout(S.dsTyping); S.dsTyping = setTimeout(datasetSizes, 250); } });
// A failed job's details with all it printed after them.
function textToo(job) { return [job.details, job.text].filter(Boolean).join("\n\n"); }
// How a build goes or went, here and in App settings.
function buildSaysHTML(b, words) {
  if (b.state === "failed") return troubleHTML({ why: b.why || "The build did not work. NitroLearn still runs as before; for a mistake in a file of your own, the details name its line.", details: textToo(b), actions: b.actions }, { key: "build" });
  return (words ? `<div class="${b.state === "done" ? "banner" : "muted"}" style="font-size:13px;">${esc(words)}</div>` : "") + detailsHTML(b.text, "build-text");
}
function buildTextDown() { const pre = $('[data-tech="build-text"] pre'); if (pre) pre.scrollTop = pre.scrollHeight; }
function buildHTML(rust) {
  const b = S.res.buildLive || { state: S.res.build || "none", text: "" };
  const rewards = rust.filter(f => f.kind === "rust_reward" && !f.problem);
  const stale = rewards.some(f => !f.built);
  if (!rewards.length && b.state === "none") return "";
  const words = { none: stale ? "Some of your rewards are not built yet." : "Your rewards are built in.", running: "Building… (a few minutes)", done: "Built. Close the dashboard and open it again to use the new rewards.", failed: "" }[b.state];
  return `<section class="card pad rw-panel res-card">
    <div class="row"><h3 class="grow">Build NitroLearn with your rewards</h3><button type="button" class="btn ${stale ? "primary" : ""}" data-act="res-build" ${b.state === "running" ? "disabled" : ""}>Build</button></div>
    <div class="ink2" style="font-size:13px;">Compiles ${rewards.length} reward file${rewards.length === 1 ? "" : "s"} of yours into NitroLearn. It needs the build tools: if they are missing, a button here adds them. In this build: ${esc((S.res.own_rewards || []).join(", ") || "none")}. Bots training meanwhile carry on with the old build until they start again.</div>
    ${buildSaysHTML(b, words)}
  </section>`;
}
async function pollBuild() {
  if (!S.res || !S.res.buildLive || S.res.buildLive.state !== "running") return;
  const out = await call("build_state", S.res.buildLive.next || 0);
  if (out.error || !S.res || !S.res.buildLive) return;
  S.res.buildLive.text = ((S.res.buildLive.text || "") + (out.text || "")).slice(-200000);
  Object.assign(S.res.buildLive, { next: out.next, state: out.state, why: out.why, details: out.details, actions: out.actions });
  if (S.view === "resources") { renderResources(); buildTextDown(); }
  if (S.view === "prefs") drawEditBuild();
  if (out.state === "done") toast("Built. Close the dashboard and open it again to use the new rewards.");
  if (out.state === "failed") toast("The build did not work: the Resources page says why.", true);
}
const KIND_TITLES = { settings: "settings file", rewards: "reward set", rust_reward: "Rust reward", rust_observation: "Rust observation", rust_actions: "Rust action parser" };

ACTIONS["cv-add"] = async () => {
  const out = await call("choose_replay_folder");
  if (out.error) return toast(out, true);
  if (out.folder && !(S.conv.folders || []).includes(out.folder)) { const f = await call("convert_folders", (S.conv.folders || []).concat([out.folder])); if (!f.error) S.conv.folders = f.folders; }
  return renderConvert();
};
ACTIONS["cv-remove"] = async el => { const list = (S.conv.folders || []).slice(); list.splice(Number(el.dataset.i), 1); const f = await call("convert_folders", list); if (!f.error) S.conv.folders = f.folders; return renderConvert(); };
ACTIONS["cv-start"] = async () => {
  const raw = ($("#cv-limit").value || "").trim().replace(/[,_ ]/g, "");
  if (raw && !/^\d+$/.test(raw)) return toast("How many: a whole number, or empty for all.", true);
  S.conv.limit = raw;
  const again = $("#cv-reconvert");
  S.conv.reconvert = !!(again && again.checked);
  const out = await call("convert_start", S.conv.folders || [], Number(raw || 0), S.conv.reconvert);
  if (out.error) return toast(out, true);
  toast("Converting replays (learning nothing)…");
  S.conv.state = "running"; S.conv.text = ""; S.conv.next = 0; S.conv.progress = null;
  return renderConvert();
};
ACTIONS["cv-reconvert"] = el => { S.conv.reconvert = el.checked; };
ACTIONS["cv-stop"] = async () => { const out = await call("stop_job", ".convert", "convert"); if (out.error) return toast(out, true); toast("Stopped. What was converted is kept."); return loadConverting(); };
ACTIONS["res-all"] = () => { S.res.allRewards = true; return renderResources(); };
ACTIONS["res-build"] = async () => {
  const out = await call("build_rust");
  if (out.error) return toast(out, true);
  S.res = S.res || { query: "", notesOpen: {} };  // also started from App settings (Rebuild NitroLearn)
  S.res.buildLive = { state: "running", text: "", next: 0 };
  toast("Building with " + (out.files.join(", ") || "no files of yours") + "…");
  return S.view === "prefs" ? drawEditBuild() : renderResources();
};
ACTIONS["res-add"] = async () => {
  const out = await call("add_resources");
  if (out.error) return toast(out, true);
  (out.refused || []).forEach(r => toast(r, true));
  const broken = (out.added || []).filter(a => a.problem), fine = (out.added || []).filter(a => !a.problem);
  broken.forEach(a => toast("Added " + a.title + ", but it cannot be used yet: see its card.", true));
  if (fine.length) toast("Added " + fine.map(a => a.title + " (" + (KIND_TITLES[a.kind] || a.kind) + ")").join(", ") + ".");
  S.res = Object.assign(S.res || {}, { loaded: false, loading: false }); return renderResources();
};
on("click", t => {
  if (t.dataset.resjump) {
    resJump(t.dataset.resjump);
    return;
  }
  if (t.dataset.resnote) { S.res.notesOpen[t.dataset.resnote] = true; renderResources(); const ta = $("#res-note-" + t.dataset.resnote.replace(/\W/g, "-")); if (ta) ta.focus(); return; }
  if (t.dataset.resnoteclose) { delete S.res.notesOpen[t.dataset.resnoteclose]; return renderResources(); }
  if (t.dataset.resnotesave) {
    const key = t.dataset.resnotesave, ta = $("#res-note-" + key.replace(/\W/g, "-"));
    return call("set_library_note", key, ta ? ta.value : "").then(out => { if (out.error) return toast(out, true); S.res.notes = out.notes; delete S.res.notesOpen[key]; renderResources(); });
  }
  if (t.dataset.resremove) return call("remove_resource", t.dataset.resremove).then(out => { if (out.error) return toast(out, true); S.res.loaded = false; S.res.loading = false; renderResources(); });
  return SKIP;
});
on("input", el => {
  if (el.id === "res-search") { S.res.query = el.value; S.res.focusSearch = true; renderResources(); S.res.focusSearch = false; }
});
VIEWS.resources = () => renderResources();
ENTER.resources = () => { S.res = { query: (S.res && S.res.query) || "", notesOpen: {} }; };
