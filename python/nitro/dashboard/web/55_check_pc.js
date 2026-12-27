// The Check this PC page: each check with its state, its message, the button that fixes it and its details.
const CHECK_STATES = { ok: ["good", "OK"], note: ["", "Note"], warning: ["hot", "Warning"], problem: ["bad", "Problem"] };
// The checks' names as this page says them (the command's own names stay in its report).
const CHECK_NAMES = { GPU: "Graphics card", "Graphics card": "Graphics card", "Rust core": "NitroLearn's game engine", "Collision meshes": "Arena files", PyTorch: "Learning engine (PyTorch)", "Rust toolchain": "Build tools (only for rewards of your own)" };
// A check's words for this page: "graphics card" and "processor" for GPU and CPU, the page's own button for
// running the checks again, `code` as code and web addresses as links.
function checkWords(text) {
  const plain = String(text).replace(/run `(?:\.\\|\.\/)?nitro(?:\.sh)? doctor` again/g, "press Check again").replace(/\bGPUs?\b/g, m => m.length > 3 ? "graphics cards" : "graphics card").replace(/\bCPU\b/g, "processor");
  return esc(plain).replace(/`([^`]+)`/g, '<code class="mono">$1</code>').replace(/https:\/\/[^\s<>"']+[^\s<>"'.,;:)]/g, url => `<button type="button" class="weblink" data-url="${url}" title="Opens in your browser">${url}</button>`);
}
// A PC without a card for training has nothing to fix, so that is explained instead.
function fixTitle(c) { return CHECK_NAMES[c.name] === "Graphics card" && c.state !== "problem" ? "What this means" : "How to fix it"; }
function checkRow(c) {
  const [look, word] = CHECK_STATES[c.state] || ["", c.state];
  return `<div class="check-row" data-state="${esc(c.state)}" data-check="${esc(c.name)}">
    <span><span class="tag ${look}">${esc(word)}</span></span>
    <div><div class="name">${esc(CHECK_NAMES[c.name] || c.name)}</div><div class="msg">${checkWords(c.message)}</div>${c.fix ? `<div class="fix"><span class="cap">${fixTitle(c)}</span>${checkWords(c.fix)}</div>` : ""}${c.actions && c.actions.length ? `<div class="row" style="margin-top:8px;">${actionsHTML(c.actions)}</div>` : ""}${detailsHTML(c.details, "check:" + c.name)}</div>
  </div>`;
}
on("click", t => {
  if (!t.dataset.url) return SKIP;
  call("open_url", t.dataset.url).then(out => { if (out.error) toast(out, true); });
});
function checkVerdict(d) {
  const n = d.warnings, warned = n ? ` ${n} ${n === 1 ? "warning" : "warnings"}: training works, but read ${n === 1 ? "it" : "them"}.` : "";
  if (d.problems) return `<div class="banner bad" role="alert"><b>${esc(d.verdict)}</b></div>`;
  return `<div class="banner${n ? " warn" : ""}" role="status"><span class="tag good">Ready</span><span><b>${esc(d.verdict)}</b>${warned}</span></div>`;
}
// Two bots or more with a file to write anew: one button for all of them. One bot has its own button in its row.
function mendAllHTML(checks) {
  const n = checks.filter(c => c.by_itself).length;
  return n < 2 ? "" : `<div class="row"><button type="button" class="btn strong" data-act="doctor-mend">Repair all ${n} bots</button><span class="muted">Writes their missing or damaged files anew. A damaged file is kept beside the new one, and no save is touched.</span></div>`;
}
ACTIONS["doctor-mend"] = async () => {
  const out = await call("mend_bots");
  if (out.error) return toast(out, true);
  const left = Object.entries(out.left || {}), n = (out.mended || []).length;
  if (n) toast(`${n} ${n === 1 ? "bot is" : "bots are"} repaired: ${out.mended.join(", ")}.`);
  if (left.length) toast(left.map(([bot, why]) => `${bot}: ${tidy(why)}`).join(" "), true);
  await loadHome();
  return ACTIONS["doctor-run"]();
};
// What needs someone comes first; the rest keeps its order.
function worstFirst(checks) { const at = c => ["problem", "warning", "note"].indexOf(c.state) + 1 || 4; return [...checks].sort((a, b) => at(a) - at(b)); }
function renderDoctor() {
  const d = S.doctor || {};
  const button = `<button type="button" class="btn small strong" data-act="doctor-run" ${d.running ? "disabled" : ""}>${d.running ? "Checking…" : d.checks ? "Check again" : "Run the checks"}</button>`;
  $("#main").innerHTML = `<div class="heading"><h1 class="display">Check this PC</h1></div>
    <div id="pc-test"></div>
    <section class="pc-part"><div class="heading"><h2 class="display">Is everything here and working?</h2><div class="row">${button}</div></div>
    <div class="muted" style="font-size:13px;max-width:90ch;">Looks at what training needs on this PC: Python, the graphics card and its driver, NitroLearn's own game engine, the arena files, room on the disk, and on Windows the parts PyTorch and this window need and RLBot. It also reads your bots' settings and newest saves. It only looks: nothing is changed until you press a button.</div>
    ${d.error ? troubleHTML(d, { key: "doctor" }) : ""}
    ${d.checks ? checkVerdict(d) + mendAllHTML(d.checks) + `<div class="checks">${worstFirst(d.checks).map(checkRow).join("")}</div>` : ""}
    ${!d.checks && !d.error ? `<div class="empty">${d.running ? "Checking this PC… it takes a few seconds, sometimes a minute the first time." : "Press <b>Run the checks</b> to see if this PC is ready to train."}</div>` : ""}</section>`;
  drawPc();
}
VIEWS.doctor = () => renderDoctor();
// The first visit runs the checks; after that the button does.
ENTER.doctor = () => { loadPc(); if (!S.doctor) ACTIONS["doctor-run"](); };
ACTIONS["doctor-run"] = async () => {
  S.doctor = { running: true };
  if (S.view === "doctor") renderDoctor();
  const out = await call("check_pc");
  S.doctor = out;
  if (S.view === "doctor") renderDoctor();
};
