// The page's script is these parts joined in name order into one script: they share their names. This part
// holds what every other one uses: the bridge to Python, small helpers, icons, the page's state, and the
// registries each part adds its pages, tabs, actions and event handlers to.
"use strict";
const BOOT = /*BOOT*/null;

// ---------- the bridge to Python (pywebview; tests put their own in window.__testApi) ----------
// pywebview puts an empty `api` there first and its functions a moment later: only then can it be asked.
function bridge() { const api = window.pywebview && window.pywebview.api; return (api && api.home ? api : window.__testApi) || null; }
function ready() {
  return new Promise(resolve => {
    if (bridge()) return resolve();
    window.addEventListener("pywebviewready", () => resolve(), { once: true });
    const timer = setInterval(() => { if (bridge()) { clearInterval(timer); resolve(); } }, 50);
  });
}
// While a mouse button is down no answer goes on, so that nothing is drawn anew under it: a button replaced
// between the press and the release would lose its click. (A match on show, S.resting, is not held up.)
let mouseHeld = false, released = [];
function letGo() {
  if (!mouseHeld) return;
  mouseHeld = false;
  setTimeout(() => { if (mouseHeld) return; const waiting = released; released = []; waiting.forEach(go => go()); });  // after the click
}
document.addEventListener("mousedown", () => { mouseHeld = true; }, true);
for (const kind of ["mouseup", "dragend", "contextmenu"]) document.addEventListener(kind, letGo, true);
document.addEventListener("mousemove", e => { if (!e.buttons) letGo(); }, true);  // let go outside the window
window.addEventListener("blur", letGo);
const ASKED = new Set();  // the calls not answered yet, each { method, args, since }: 16_waiting.js says so
async function call(method, ...args) {
  await ready();
  const asked = { method, args, since: performance.now() };
  ASKED.add(asked);
  try {
    const out = await bridge()[method](...args);
    ASKED.delete(asked);
    if (mouseHeld && !S.resting) await new Promise(r => released.push(r));
    return out || {};
  } catch (err) {
    return { error: "NitroLearn did not answer. Try again; if it happens again, close NitroLearn and open it again", details: String(err && err.message || err) };
  } finally { ASKED.delete(asked); }
}

// An answer leaves out the parts the page said it holds and that have not changed (their digests sent back,
// api._trimmed): they are taken from `held`, the earlier answer.
function withHeld(out, held) {
  if (out && !out.error && held) for (const part of out.same || []) out[part] = held[part];
  return out;
}

// Runs `run` every `ms` milliseconds, never a second time while its last answer is still on its way (a slow
// disk): they would pile up. An answer that has not come after two minutes is no longer waited for. While
// something fills the window over the page (the match viewer sets S.resting) the page asks for nothing.
function every(ms, run) {
  let since = 0;
  return setInterval(async () => {
    const now = performance.now();
    if (S.resting || (since && now - since < 120000)) return;
    since = now;
    try { await run(); } finally { if (since === now) since = 0; }
  }, ms);
}

// ---------- small helpers ----------
const $ = (s, root = document) => root.querySelector(s);
const esc = v => String(v == null ? "" : v).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// Writes `html` into `el` only when it differs from what was written there last: a redraw that changes
// nothing never takes a click, the focus or a selection.
function put(el, html) {
  if (!el || el.__html === html) return false;
  el.__html = html; el.innerHTML = html; return true;
}
// Runs `draw` and gives the focused element (by its id) back its focus, its cursor and any text typed but not
// yet sent. The page stays where it was scrolled to.
function keepFocus(draw) {
  const a = document.activeElement, id = a && a.id, typing = a && (a.tagName === "INPUT" || a.tagName === "TEXTAREA");
  const value = typing ? a.value : null, start = typing ? a.selectionStart : null, end = typing ? a.selectionEnd : null;
  draw();
  const el = id && document.getElementById(id);
  if (!el || el === a) return;
  if (typing && el.value !== value) el.value = value;
  el.focus({ preventScroll: true });
  try { if (start != null) el.setSelectionRange(start, end); } catch (err) { /* not a text field */ }
}
function steps(n) {
  n = Number(n || 0);
  if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
  return String(Math.round(n));
}
const plus = text => /[1-9]/.test(text) ? text : text.replace("-", "");  // no "-0"
const num = (v, d = 0) => v == null ? "–" : plus(Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
function ago(t) {
  if (!t) return "never";
  const s = Math.max(0, Date.now() / 1000 - t);
  if (s < 90) return "just now";
  if (s < 3600) return Math.round(s / 60) + " min ago";
  if (s < 86400 * 2) return Math.round(s / 3600) + " h ago";
  return Math.round(s / 86400) + " days ago";
}
// The clock as Windows is set (12 or 24 hours; `clock24` is unknown elsewhere: as the browser's language has it).
function clock(at) {
  const h24 = ((S.home || BOOT || {}).machine || {}).clock24;
  return at.toLocaleTimeString("en-US", Object.assign({ hour: "numeric", minute: "2-digit" }, h24 == null ? {} : { hourCycle: h24 ? "h23" : "h12" }));
}
const dayOf = at => at.toLocaleDateString("en-US", { month: "short", day: "numeric" });
// A text of Python's with its full dates and times ("2026-12-25 16:05:46") as the page writes them.
function saidTimes(text) {
  return String(text).replace(/\b(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d)(:\d\d)?\b/g, (all, day, time) => { const at = new Date(`${day}T${time}`); return isNaN(at) ? all : `${dayOf(at)}, ${clock(at)}`; })
    .replace(/\b(at|about) ([01]\d|2[0-3]):([0-5]\d)\b(?!:)/g, (all, word, h, m) => `${word} ${clock(new Date(2000, 0, 1, h, m))}`);
}
// A past moment as "2 h ago (Dec 21, 11:01 PM)".
function agoAt(t) {
  const at = new Date(t * 1000);
  return `${ago(t)} (${dayOf(at)}, ${clock(at)})`;
}
function duration(s) {
  s = Math.max(0, Math.round(s || 0));
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60);
  return h ? h + " h " + m + " min" : m + " min";
}
const STATUS = { training: "Training", stopped: "Stopped", starting: "Starting", copying: "Learning from replays", problem: "Settings problem" };
// Whether a problem ended the bot's training and it has not been started since.
function endedBadly(b) { return b.status === "stopped" && !b.checking && !b.applying && !!b.ended && b.ended.how === "problem"; }
function statusWord(b) {
  if (b.stopping) return "Stopping";
  if (b.checking) return "Trying rewards";
  if (b.status === "problem" && b.damaged) return "File problem";
  if (endedBadly(b)) return "Stopped by a problem";
  if (b.status === "stopped" && copiedOnly(b)) return "Replays copied";
  if (b.status === "stopped" && b.copy_so_far) return "Copied part-way";
  return b.status === "stopped" && !b.saves && !b.agent_steps ? "Not started" : (STATUS[b.status] || b.status);
}
// Whether training on this PC runs on the processor alone (no graphics card it can use); false when unknown.
function noCard() { const m = S.home && S.home.machine; return !!m && m.graphics_card === false; }
// A bot training whose first round of training since its start has not ended: its numbers are not in yet.
function firstRoundWord() { return "Waiting for its first round of training" + (noCard() ? " (on the processor up to a minute, longer with a big brain)" : ""); }
// What a bot that was asked to stop does until its trainer has ended.
const STOPPING = "Stopping – saving after this step";
function copiedOnly(b) { return b.copied_replays && b.saves && !b.agent_steps && !b.copy_so_far; }
// What the start button does, in its words (bots.start_state): "Start from my-bot (save at 250.0M steps)", "Start
// training", "Carry on training", "Copy replays".
function startWord(b) { return b.start_word || "Start training"; }
function statusLine(b) {
  if (b.stopping) return STOPPING;
  if (b.applying) return b.applying;
  if (b.status === "training") return "Training · " + b.team_size + "v" + b.team_size;
  if (b.status === "copying") return "Learning from replays";
  if (b.status === "starting") return "Starting";
  if (b.status === "problem") return statusWord(b);
  if (b.checking) return "Trying rewards";
  return (copiedOnly(b) ? "Replays copied" : b.copy_so_far ? "Copied part-way" : b.saves || b.agent_steps ? "Stopped" : "Not started") + (b.team_size ? " · " + b.team_size + "v" + b.team_size : "");
}

const ICON = {
  note: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 20h4L19 9l-4-4L4 16z"/><path d="m13 7 4 4"/></svg>',
  reset: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/></svg>',
  lock: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>',
  chev: '<svg class="chev" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg>',
  search: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>',
  eyeOff: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12s4-7 10-7c2 0 3.8.8 5.3 1.8M22 12s-4 7-10 7c-2 0-3.8-.8-5.3-1.8"/><path d="M3 3l18 18"/></svg>',
  eye: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>',
  play: '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 4v16l13-8z"/></svg>',
  stop: '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>',
  trash: '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7h16"/><path d="M10 11v6M14 11v6"/><path d="M6 7l1 13h10l1-13"/><path d="M9 7V4h6v3"/></svg>',
  sun: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
  moon: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg>',
};

function fmt(v) {
  const a = Math.abs(v);
  if (a >= 1000) return num(v, 0);
  if (a >= 10) return num(v, 1);
  if (a >= 0.1) return num(v, 3);
  return plus(Number(v).toPrecision(3));
}

function allSections(list) { return list.flatMap(s => [s, ...allSections(s.sections || [])]); }

function show(v) {
  if (v == null) return "";
  if (Array.isArray(v)) return v.join(", ");
  return String(v);
}

// Escaped text with its `names` (a setting's name in a text) shown as code, never as raw backticks.
function codeMarks(html) { return String(html).replace(/`([^`\n]+)`/g, '<code class="mono">$1</code>'); }
// A "See more" text: paragraphs, each opening with its label ("What it does:"), and "- " lists.
function guideHTML(text) {
  return String(text).trim().split(/\n\s*\n/).map(block => {
    const lines = block.split("\n").map(l => l.trim()).filter(Boolean);
    const list = lines.filter(l => l.startsWith("- "));
    const prose = lines.filter(l => !l.startsWith("- ")).join(" ");
    const m = /^([A-Z][A-Za-z ,'-]{2,40}):\s*(.*)$/.exec(prose);
    const head = m ? `<b>${esc(m[1])}:</b> ${codeMarks(esc(m[2]))}` : codeMarks(esc(prose));
    return (prose ? `<p>${head}</p>` : "") + (list.length ? `<ul>${list.map(l => `<li>${codeMarks(esc(l.slice(2)))}</li>`).join("")}</ul>` : "");
  }).join("");
}

function canon(v) {
  if (Array.isArray(v)) return v.map(canon);
  if (v && typeof v === "object") { const o = {}; Object.keys(v).sort().forEach(k => { if (k !== "known") o[k] = canon(v[k]); }); return o; }
  if (typeof v === "string") { const n = Number(v.replace(/[_,\s]/g, "")); return v.trim() !== "" && !isNaN(n) ? n : v; }
  return v;
}

function pct(x) { return x == null ? "–" : (x * 100 >= 10 && x * 100 < 99.5 ? Math.round(x * 100) : x >= 1 ? 100 : (x * 100).toFixed(1)) + "%"; }

// A note being written: kept as typed (S.drafts) until saved or closed, so no redraw loses it.
function draftOr(key, saved) { return Object.prototype.hasOwnProperty.call(S.drafts, key) ? S.drafts[key] : saved; }

// ---------- state ----------
const S = {
  home: BOOT && BOOT.error ? null : BOOT, homeError: (BOOT && BOOT.error) || "", view: "home", bot: null, data: null, tab: "overview", query: "",
  open: { run: true, ppo: true, env: true }, errors: {}, notesOpen: {}, helpOpen: {},
  consoleNext: 0, consoleText: "", showChanges: false, theme: (BOOT && BOOT.prefs && BOOT.prefs.theme) || "dark",
  rw: null, rwKinds: null, rwQuery: "", rwWindow: 60, rwNotesOpen: {}, rwAbout: {}, rwCatMore: {}, rwMore: {}, rwKept: {}, ls: null, lsMore: {}, wiz: null,
  typed: {}, drafts: {}, discards: 0, failed: null,
  // How long Try these rewards plays: shorter where training runs on the processor alone.
  rwTrySteps: BOOT && BOOT.machine && BOOT.machine.graphics_card === false ? 250000 : 1000000,
  rwView: null, rwShowHidden: false,
};
document.documentElement.dataset.theme = S.theme;

// ---------- what each page's file adds ----------
// VIEWS: a page's name (a button's data-go) to the function that draws it. ENTER: run when that page is opened.
// ACTIONS: a button's data-act to what it does (given the button). SEGS: a choice row's data-seg to what a pick
// does (given the value). TAB_VIEWS and TAB_REFRESH: a bot tab's name to the function that draws it (given its
// box), and to the one run on each refresh while it shows.
const VIEWS = {}, ENTER = {}, ACTIONS = {}, SEGS = {}, TAB_VIEWS = {}, TAB_REFRESH = {};
// Handlers of clicks (given the button), changes and typing (given the field), asked in file order. A click
// or change handler returns SKIP when the element is not its own; the first that does not ends the asking.
const SKIP = Symbol("skip");
const HANDLERS = { click: [], change: [], input: [] };
function on(kind, handler) { HANDLERS[kind].push(handler); }
