// The App settings page: the look, where RLBot is, where the bots are kept, updating NitroLearn (and the
// Bots page's notice of a new version), what people who change NitroLearn's code need, and the About block (the
// logo, the version, how NitroLearn may be used and the licences of the pieces that come inside it).
async function loadAbout() {
  const out = await call("about");
  S.about = out;
  if (S.view === "prefs") prefsView();
}
function aboutHTML() {
  const a = S.about;
  if (!a) return '<div class="set-hint">Loading…</div>';
  if (a.error) return troubleHTML(a);
  const logo = $("#band .lockup svg");
  return `<div class="about-block">
      <div class="about-lockup">${logo ? logo.outerHTML : ""}<span class="wordmark"><b>Nitro</b>Learn</span><span class="by">${esc(a.credit)}</span></div>
      <div class="about-facts">
        <div class="stat"><div class="k">Version</div><div class="v display" data-about-version>${esc(a.version)}</div></div>
        <div class="grow"><div><b>${esc(a.use)}</b> <span class="muted" data-about-licence>${esc(a.licence)}</span></div><div class="muted">${esc(a.fair_play)}</div></div>
      </div>
    </div>
    <div class="heading sub"><h3 class="cap">Bundled pieces and their licences</h3></div>
    <div class="set-rows about-licences">${(a.bundled || []).map(p => `<div class="setting res-row"><div class="what"><div class="name">${esc(p.name)}</div></div><div class="control"><span class="muted">${esc(p.licence)}</span></div></div>`).join("")}</div>`;
}

// ---------- updating NitroLearn ----------
// S.upd.phase: idle, checking, checked (S.upd.check), error, running, done or failed (S.upd.result).
function updateHTML() {
  const u = S.upd || { phase: "idle" }, c = u.check, a = S.about || {};
  const version = (c && c.installed) || (S.notice && S.notice.installed) || a.version || "";
  const checkButton = label => `<button type="button" class="btn small" id="upd-check" data-act="upd-check" ${u.phase === "checking" ? "disabled" : ""}>${esc(label)}</button>`;
  const consoleBox = u.text ? detailsHTML(u.text, "update-text") : "";
  const n = S.notice, out = n && n.state === "newer" ? `<b>NitroLearn ${esc(n.release.version)} is out.</b>` : "";
  const r = u.result || {}, why = c && (c.blocked || c.busy);
  // Not finished stays on screen after a check too, unless that found a version to install in its place.
  if (u.unfinished && u.phase !== "checking" && !(u.phase === "checked" && c.state === "newer" && !why)) {
    const said = u.phase === "error" ? esc(u.error) : u.phase === "checked" ? esc([c.line, why].filter(Boolean).join(" ")) : out;
    return `<div class="banner warn" role="status" id="upd-said"><span class="tag hot">Not finished</span><span>${esc(unfinishedWords(r))}</span></div><div class="row"><span class="grow" id="upd-found">${said}</span>${checkButton(u.phase !== "done" ? "Check again" : out ? "See the update" : "Check for updates")}${restartHTML(u, "upd-restart", "Close and finish")}</div>${replacedHTML(r)}${consoleBox}`;
  }
  if (u.phase === "idle" || u.phase === "checking") {
    return `<div class="row upd-line"><span class="grow">You have NitroLearn <b>${esc(version)}</b>.${u.phase === "checking" ? " Asking GitHub for the newest version…" : out && " " + out}</span>${checkButton(u.phase === "checking" ? "Checking…" : out ? "See the update" : "Check for updates")}</div>`;
  }
  if (u.phase === "error") return `${troubleHTML(u, { attrs: 'id="upd-said"', key: "update" })}<div class="row">${checkButton("Check again")}</div>`;
  if (u.phase === "checked" && c.state !== "newer") return `<div class="banner" role="status" id="upd-said"><span class="tag good">Up to date</span><span>${esc(c.line)}</span></div><div class="row">${checkButton("Check again")}</div>`;
  if (u.phase === "checked") {
    return `<div class="upd-news" id="upd-said"><b>${esc(c.line)}</b></div>
      ${c.release.notes ? `<pre class="upd-notes">${esc(c.release.notes)}</pre>` : ""}
      ${why ? `<div class="banner warn" role="status" id="upd-blocked">${esc(why)}</div>` : ""}
      <div class="row">${c.release.page ? '<button type="button" class="btn link" id="upd-page" data-act="upd-page">What is new, on GitHub</button>' : ""}<span class="grow"></span>${checkButton("Check again")}<button type="button" class="btn primary" id="upd-now" data-act="upd-confirm" ${why ? "disabled" : ""}>Update now</button></div>`;
  }
  if (u.phase === "running") return `<div class="banner" role="status" id="upd-said"><span class="tag strong">Updating</span><span>Updating to ${esc(c.release.version)}… keep this window open. It takes a few minutes, longer when PyTorch changes.</span></div>${consoleBox}`;
  if (u.phase === "failed") {
    const f = u.failed || {}, p = f.why ? { why: f.why, details: f.details, actions: f.actions } : r.error ? { ...r, why: "The update stopped. " + tidy(r.error) } : { why: "The update is in, but its last step did not finish. Your bots are safe.", actions: [{ do: "repair", label: "Repair NitroLearn", part: "" }] };
    if (u.text) p.details = [p.details, u.text].filter(Boolean).join("\n\n");
    return `${troubleHTML(p, { attrs: 'id="upd-said"', key: "update" })}<div class="row">${checkButton("Check again")}</div>`;
  }
  const later = r.installer === "later";
  const said = later ? `Updated from ${r.old} to ${r.new}. NitroLearn closes to finish the update: the installer runs in its own window, then NitroLearn opens again.`
    : `Updated from ${r.old} to ${r.new}. ${restartsItself(r) ? "The dashboard opens again to use it." : "Restart the dashboard to use it."}`;
  const replaced = replacedHTML(r);
  const removed = (r.removed || []).length ? `<details class="upd-removed" id="upd-removed"><summary><b>${r.removed.length} ${r.removed.length === 1 ? "file" : "files"} the new version no longer has ${r.removed.length === 1 ? "was" : "were"} removed</b> (NitroLearn's own, none of yours)</summary><ul>${r.removed.map(f => `<li class="mono">${esc(f)}</li>`).join("")}</ul></details>` : "";
  const button = restartHTML(u, "upd-restart", later ? "Close and finish" : "Restart");
  // The button comes before the lists, so it is in sight however long they are.
  return `<div class="banner" role="status" id="upd-said"><span class="tag good">Updated</span><span>${esc(said)}</span></div><div class="row"><span class="grow"></span>${button}</div>${replaced}${removed}${consoleBox}`;
}
// The button that closes NitroLearn and opens it again (or what to do by hand).
function restartHTML(u, id, label) {
  return u.manual ? `<span class="muted" id="upd-manual">${esc(u.manual)}</span>`
    : `<button type="button" class="btn primary" id="${id}" data-act="upd-restart" ${u.closing ? "disabled" : ""}>${u.closing ? "Closing…" : esc(label)}</button>`;
}
function unfinishedWords(r) { return `The update to ${r.new} is not finished: its installer still has to run. Bots can't train until then.`; }
// Once the update is done the dashboard closes and opens again by itself (Windows: to run the installer; Linux:
// the installer ran while it was open and may have removed packages it uses), unless files the user had
// changed were replaced: their list stays on screen until they press the button.
const restartsItself = r => (r.installer === "later" || r.installer === "done") && !(r.replaced || []).length;
// The files the user had changed: how many, where their copies are, and the first few by name.
const UPD_LISTED = 10;
function replacedHTML(r) {
  const files = r.replaced || [], n = files.length, more = n - UPD_LISTED;
  if (!n) return "";
  const names = files.slice(0, UPD_LISTED).map(f => `<li class="mono">${esc(f)}</li>`).join("") + (more > 0 ? `<li class="muted" id="upd-replaced-more">and ${more} more</li>` : "");
  return `<div class="upd-replaced" id="upd-replaced"><b>${n} ${n === 1 ? "file" : "files"} of NitroLearn's that you had changed ${n === 1 ? "was" : "were"} replaced.</b> Your copies are kept in <span class="mono">${esc(r.backup)}</span>:<ul>${names}</ul></div>`;
}
function drawUpdate() {
  if (S.upd && S.upd.unfinished && S.view === "home") drawGarage();  // its line about an update that is not finished
  const box = $("#upd-box");
  if (!box) return;
  put(box, updateHTML());
  const pre = $('[data-tech="update-text"] pre');
  if (pre) pre.scrollTop = pre.scrollHeight;
}
ACTIONS["upd-check"] = async () => {
  const { unfinished, result, text } = S.upd || {};
  const left = unfinished ? { unfinished, result, text } : {};  // an update still to finish stays so
  S.upd = { ...left, phase: "checking" }; drawUpdate();
  const out = await call("update_check");
  S.upd = out.error ? { ...left, phase: "error", error: out.error, details: out.details, actions: out.actions } : { ...left, phase: "checked", check: out };
  drawUpdate();
};
ACTIONS["upd-page"] = () => call("open_url", S.upd.check.release.page);
// "Stop training first" goes away once it is done: asked again while it shows (Python checks once more at the
// start of an update).
async function askUpdateBusy() {
  const u = S.upd;
  if (S.view !== "prefs" || !u || u.phase !== "checked" || !u.check.busy) return;
  const out = await call("update_busy");
  if (out.error || S.upd !== u || u.phase !== "checked" || out.busy === u.check.busy) return;
  u.check.busy = out.busy;
  keepFocus(drawUpdate);
}
ACTIONS["upd-confirm"] = () => {
  const c = S.upd.check;
  const how = c.git ? `This folder is a git checkout: git moves it to the release (${esc(c.release.tag)}). Changes of your own to the code stop the update; nothing of yours is overwritten.`
    : "NitroLearn's own files are replaced by the new version's, and files the new version no longer has are removed; nothing of yours is. A file of NitroLearn's that you changed is copied to .tmp/update/replaced first.";
  modal(`<h2 class="display">Update to NitroLearn ${esc(c.release.version)}?</h2>
    <div><b>Kept:</b> your bots, their settings, replays and saves, and every other file of yours in this folder.</div>
    <div>${how} Then the installer runs again for the parts the new version needs (a few minutes, longer when PyTorch changes).${c.finish_on_close ? " To finish, NitroLearn closes and opens again." : " Afterwards the dashboard closes and opens again."}</div>
    <div class="muted" style="font-size:13px;">Training must be stopped first. Bots keep working: an update never breaks a bot.</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" id="upd-go" data-act="upd-go">Update now</button></div>`);
};
ACTIONS["upd-go"] = async () => {
  closeModal();
  const out = await call("update_start");
  if (out.error) { S.upd.check.busy = out.error; drawUpdate(); return toast(out, true); }
  S.upd = { phase: "running", check: S.upd.check, text: "", next: 0 };
  drawUpdate();
};
async function pollUpdate() {
  const u = S.upd;
  if (!u || u.phase !== "running") return;
  const out = await call("update_state", u.next || 0);
  if (out.error || S.upd !== u) return;
  u.text = ((u.text || "") + (out.text || "")).slice(-200000); u.next = out.next;
  if (out.state === "done" || out.state === "failed") {
    u.phase = out.state; u.result = out.result || {}; u.failed = out.state === "failed" ? out : null;
    toast(out.state === "done" ? "NitroLearn is updated." : "The update stopped; App settings says why.", out.state !== "done");
  }
  drawUpdate();
  const next = u.phase === "done" && $("#upd-restart");
  if (next) next.scrollIntoView({ block: "nearest" });
  if (u.phase === "done" && restartsItself(u.result)) ACTIONS["upd-restart"]();
}
// An update whose installer did not run to its end after the window closed (Windows) is offered again at start,
// in App settings and on top of the Bots page.
async function askUnfinishedUpdate() {
  const out = await call("update_state", 0);
  if (!out.unfinished || (S.upd && S.upd.phase !== "idle")) return;
  S.upd = { phase: "done", unfinished: true, result: out.result || {}, text: "", next: 0 };
  drawUpdate();
}
ACTIONS["upd-restart"] = async () => {
  const out = await call("update_restart");
  if (out.error) return toast(out, true);
  if (out.manual) S.upd.manual = out.manual; else S.upd.closing = true;
  drawUpdate();
};

// ---------- the notice of a new version ----------
// S.notice: update_notice's answer (asked when the page opens and every hour; Python asks GitHub at most once
// a day and says nothing when it cannot). The Bots page shows it as a line on top, App settings' button in the
// band as a dot; Not now hides both until the next version, and while a bot runs only the dot shows.
async function askNotice() {
  const out = await call("update_notice");
  if (out.error) return;  // a check nobody asked for never shows an error
  S.notice = out;
  renderBand();
  if (S.view === "home") drawGarage(); else if (S.view === "prefs") drawUpdate();
}
function newsOut() { const n = S.notice; return !!n && n.state === "newer" && !n.not_now && !!n.release; }
function newsHTML(bots) {
  const u = S.upd;
  if (u && u.unfinished) {
    return `<div class="banner news" role="status" id="news-unfinished"><span class="tag hot">Not finished</span><b class="grow">${esc(unfinishedWords(u.result))}</b>${restartHTML(u, "news-finish", "Finish now")}</div>`;
  }
  if (!newsOut() || bots.some(b => botRuns(b) || b.status === "starting" || b.checking)) return "";
  const n = S.notice, r = n.release;
  const how = n.git ? ` This folder is a git checkout: updating moves it to ${r.tag} with git.` : "";
  return `<div class="banner news" role="status" id="news">
      <span class="tag hot">New version</span>
      <span class="grow"><b id="news-line">NitroLearn ${esc(r.version)} is out.</b> <span class="muted">You have ${esc(n.installed)}. Your bots, settings and saves are kept.${esc(how)}</span></span>
      <span class="news-acts"><button type="button" class="btn link" id="news-notes" data-act="news-notes">What's new</button>
      <button type="button" class="btn small ghost" id="news-later" data-act="news-later" title="Hides this until the next version">Not now</button>
      <button type="button" class="btn small primary" id="news-update" data-act="news-update">Update now</button></span>
    </div>`;
}
// Update now: App settings' own steps (a fresh check, which says why an update cannot run now), then its
// confirmation when nothing stands in the way.
ACTIONS["news-update"] = async () => {
  closeModal();
  goTo("prefs");
  const busy = S.upd && ["checking", "running"].includes(S.upd.phase);
  if (!busy) await ACTIONS["upd-check"]();
  const box = $("#update");
  if (box) box.scrollIntoView({ block: "start" });
  const u = S.upd || {}, c = u.check;
  if (S.view === "prefs" && u.phase === "checked" && c.state === "newer" && !(c.blocked || c.busy)) ACTIONS["upd-confirm"]();
};
ACTIONS["news-notes"] = () => {
  const n = S.notice, r = n.release;
  modal(`<h2 class="display">What's new in NitroLearn ${esc(r.version)}</h2>
    <div class="muted">${r.date ? `Out since ${esc(r.date)}. ` : ""}You have ${esc(n.installed)}.</div>
    ${r.notes ? `<pre class="upd-notes" id="news-text">${esc(r.notes)}</pre>` : '<div id="news-text">This release has no notes here: its page on GitHub says what changed.</div>'}
    <div class="foot">${r.page ? '<button type="button" class="btn link" id="news-page" data-act="news-page">All the notes, on GitHub</button><span class="grow"></span>' : ""}<button type="button" class="btn" data-close="1">Close</button><button type="button" class="btn primary" data-act="news-update">Update now</button></div>`);
};
ACTIONS["news-page"] = () => call("open_url", S.notice.release.page);
ACTIONS["news-later"] = async () => {
  const n = S.notice;
  n.not_now = true;
  renderBand();
  if (S.view === "home") drawGarage();
  const out = await call("update_not_now", n.release.version);
  if (out.error) toast(out, true);
};
on("change", el => {
  if (el.id !== "pref-check-updates") return SKIP;
  const wanted = el.checked;
  return call("set_pref", "check_updates", wanted).then(out => {
    if (out.error) return toast(out, true);
    if (S.home) S.home.prefs = out.prefs;
    const sub = $("#upd-sub");
    if (sub) sub.textContent = updateSubtitle();
    if (wanted) return askNotice();
    S.notice = { state: "off" };
    renderBand(); drawUpdate();
  });
});
function checksOnOpen() { return ((S.home && S.home.prefs) || {}).check_updates !== false; }
function updateSubtitle() {
  return checksOnOpen() ? "NitroLearn looks for a new version when it opens, at most once a day." : "Checked only when you press the button.";
}

// ---------- editing NitroLearn ----------
function editBuildHTML() {
  const b = (S.res && S.res.buildLive) || { state: "none", text: "" };
  const words = { none: "", running: "Building… (a few minutes)", done: "Built. Close the dashboard and open it again to use the new build.", failed: "" }[b.state] || "";
  return buildSaysHTML(b, words);
}
function drawEditBuild() {
  const running = !!(S.res && S.res.buildLive && S.res.buildLive.state === "running");
  const button = $("#edit-rebuild");
  if (button) button.disabled = running;
  put($("#edit-build"), editBuildHTML());
  buildTextDown();
}
ACTIONS["open-bots"] = async () => { const out = await call("open_folder", "", "bots"); if (out.error) toast(out, true); };
ACTIONS["open-code"] = async () => { const out = await call("open_folder", "", "code"); if (out.error) toast(out, true); };
ACTIONS["open-rewards-guide"] = async () => { const out = await call("open_folder", "", "rewards-guide"); if (out.error) toast(out, true); };

// ---------- this PC stays awake while a bot trains ----------
const AWAKE_SAYS = "NitroLearn keeps this PC awake only while a bot trains and it is plugged in; the screen may still turn off, and on battery or with a laptop's lid closed it sleeps as usual.";
async function setAwake(on) {
  const out = await call("set_pref", "keep_awake", on);
  if (out.error) toast(out, true); else if (S.home) S.home.prefs = out.prefs;
  return !out.error;
}
// Asked once a bot trains (Python says whether to), when nothing else is open and nobody is typing.
async function askAwake() {
  if (S.askingAwake || !S.home || !S.home.can_stay_awake) return;
  S.askingAwake = true;
  const chosen = () => ((S.home && S.home.prefs) || {}).keep_awake != null;
  if (!chosen() && (await call("ask_awake")).ask) {
    while (S.resting || !$("#modal").hidden || (document.activeElement || document.body).matches("input, textarea, select")) await new Promise(r => setTimeout(r, 1000));
    if (!chosen() && homeBots().some(b => b.status === "training" || b.status === "copying")) {
      call("set_pref", "keep_awake_asked", Date.now() / 1000);
      modal(`<h2 class="display">Keep this PC awake?</h2>
        <div>This PC is set to go to sleep by itself, and a bot cannot train while it sleeps.</div>
        <div>${AWAKE_SAYS}</div>
        <div class="foot"><button type="button" class="btn" data-act="awake-never">Don't ask again</button><button type="button" class="btn" data-close="1">Not now</button><button type="button" class="btn primary" data-act="awake-on">Keep awake</button></div>`);
      $("#modal [data-close]").focus();  // it opens by itself: a key meant for the page must not turn it on
    }
  }
  S.askingAwake = false;
}
ACTIONS["awake-on"] = async () => { closeModal(); if (await setAwake(true)) toast("While a bot trains, this PC now stays awake as long as it is plugged in. To change that, open App settings."); };
ACTIONS["awake-never"] = async () => { closeModal(); if (await setAwake(false)) toast("You will not be asked again. To keep this PC awake later, open App settings."); };
on("change", el => {
  if (el.id !== "keep-awake") return SKIP;
  const on = el.checked;
  setAwake(on).then(kept => { const box = $("#keep-awake"); if (box) box.checked = kept ? on : !on; });  // the page may have been drawn anew
});

function prefsView() {
  const prefs = (S.home && S.home.prefs) || {}, a = S.about || {};
  const row = (name, about, control) => `<div class="setting wide"><div class="what"><div class="name">${name}</div></div><div class="control">${control}</div><div class="help full">${about}</div></div>`;
  if (!S.about && !S.aboutAsked) { S.aboutAsked = true; loadAbout(); }
  const building = !!(S.res && S.res.buildLive && S.res.buildLive.state === "running");
  $("#main").innerHTML = `<div class="heading"><h1 class="display">App settings</h1></div>
    <div class="prefs">
      <section><div class="heading"><h2 class="display">This app</h2><span class="muted grow">How the dashboard looks and what it opens.</span></div>
        <div class="set-rows">
          ${row("Look", "Dark or light. The top band stays black in both.", `<div class="seg" data-seg="theme"><button type="button" data-v="dark" aria-pressed="${S.theme === "dark"}">Dark</button><button type="button" data-v="light" aria-pressed="${S.theme === "light"}">Light</button></div>`)}
          ${S.home && S.home.can_stay_awake ? row("Keep this PC awake while a bot trains", AWAKE_SAYS, `<input class="sw" type="checkbox" id="keep-awake" ${prefs.keep_awake === true ? "checked" : ""} aria-label="Keep this PC awake while a bot trains">`) : ""}
          ${row("RLBot", "The program that plays your bot in a real Rocket League match, offline. Open RLBot (top right) starts it.", `<span class="mono" style="font-size:13px;overflow-wrap:anywhere;">${prefs.rlbot_program ? esc(prefs.rlbot_program) : "Not chosen yet"}</span><button type="button" class="btn small" data-act="rlbot-choose">Choose RLBot…</button>`)}
          ${row("Bots folder", "Where your bots, their saves and their settings are kept.", `<span class="mono" style="font-size:13px;overflow-wrap:anywhere;">${esc(S.home && S.home.runs)}</span><button type="button" class="btn small" data-act="open-bots">Open the folder</button>`)}
        </div>
      </section>
      <section id="update"><div class="heading"><h2 class="display">Update NitroLearn</h2><span class="muted grow" id="upd-sub">${esc(updateSubtitle())}</span></div>
        <div class="set-rows">
          ${row("Check for new versions when NitroLearn opens", "At most once a day, NitroLearn asks GitHub for the number of its newest version, and the Bots page tells you when a new one is out. Nothing about you or this PC is sent, and nothing is downloaded or changed until you press Update now. Off: only the button below checks.", `<input class="sw" type="checkbox" id="pref-check-updates" ${checksOnOpen() ? "checked" : ""} aria-label="Check for new versions when NitroLearn opens">`)}
        </div>
        <div class="card pad upd-card" id="upd-box"></div>
        <div class="set-rows">
          ${row("Repair NitroLearn", "If something of NitroLearn itself does not work: it closes, puts its own files right and opens again. Your bots, saves and settings stay as they are.", actionsHTML([{ do: "repair", label: "Repair NitroLearn", part: "" }]).replace(" strong", ""))}
        </div>
      </section>
      <section id="editing"><div class="heading"><h2 class="display">Editing NitroLearn</h2><span class="muted grow">For people who change NitroLearn's own code.</span></div>
        <div class="set-rows">
          ${row("Code folder", "NitroLearn's folder: its code, settings files and docs.", `<span class="mono" style="font-size:13px;overflow-wrap:anywhere;">${esc(a.folder || "")}</span><button type="button" class="btn small" id="edit-open" data-act="open-code">Open the code folder</button>`)}
          ${row("Rebuild NitroLearn", "Builds NitroLearn's core again from the code in this folder, with your own Rust rewards from the Resources page. It takes a few minutes and needs the build tools: if they are not here yet, press <b>Add the build tools</b> first.", `${actionsHTML([{ do: "repair", label: "Add the build tools", part: "rust" }]).replace(" strong", "")}<button type="button" class="btn small" id="edit-rebuild" data-act="res-build" ${building ? "disabled" : ""}>Rebuild NitroLearn</button>`)}
          <div id="edit-build" class="edit-build"></div>
          ${row("Your own rewards", "How to write a reward of your own in Rust, step by step.", `<button type="button" class="btn small" id="edit-guide" data-act="open-rewards-guide">Open the guide</button>`)}
        </div>
      </section>
      <section><div class="heading"><h2 class="display">About</h2></div>${aboutHTML()}</section>
    </div>`;
  drawUpdate();
  drawEditBuild();
}
VIEWS.prefs = () => prefsView();
ENTER.prefs = askUpdateBusy;
