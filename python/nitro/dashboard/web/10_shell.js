// The shell: the top band (navigation, theme switch), toasts, dialogs, which page shows, and the one place the page's clicks, changes and typing are handed to the parts that own them.

// ---------- the top band ----------
function renderBand() {
  const current = S.view === "bot" ? "home" : S.view;
  document.querySelectorAll(".nav button").forEach(b => {
    if (b.dataset.go === current) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  });
  put($("#theme-switch"), S.theme === "dark" ? `${ICON.sun}<span>Light</span>` : `${ICON.moon}<span>Dark</span>`);
  // A new version is out (and not put off with Not now): a dot on App settings, where it is updated.
  const prefs = $('.nav [data-go="prefs"]'), news = newsOut();
  if (prefs && prefs.classList.toggle("has-news", news)) prefs.title = `NitroLearn ${S.notice.release.version} is out: update it here`;
  else if (prefs) prefs.removeAttribute("title");
}

// An error as a sentence: a capital first letter and a full stop. Names stay as they are written: a bot's, a
// file's, a setting's.
function tidy(text) {
  text = String(text);
  const first = text.split(/\s/, 1)[0].replace(/[:,;.]+$/, "");
  const name = /[\\/._]/.test(first) || homeBots().some(b => first === b.name || first === b.name + "'s");
  if (!name) text = text.charAt(0).toUpperCase() + text.slice(1);
  return !text || /[.!?…:]\s*$/.test(text) ? text : text + ".";
}
// A message that is showing already is shown once: it stays longer instead of stacking (an edit repeated while
// a problem lasts would add a copy each time). `text` may be a problem of Python's ({ error or why, details,
// actions }): its first button and "Show details" come with it. `button` ({ label, run }): one thing to press on
// it. A button takes the message away; open details keep it.
function toast(text, bad, button) {
  const p = text && typeof text === "object" ? text : {};
  if (p === text) text = troubleSays(p);
  if (!text) return;
  if (bad) text = tidy(text);
  const act = (p.actions || []).find(a => a && DO[a.do]);
  if (!button && act) button = { label: act.label || "Fix it", run: () => DO[act.do](act.bot || !S.bot ? act : { ...act, bot: S.bot }) };
  const stays = !!button;  // a message with a button waits until it is pressed or closed
  const wait = bad ? 9000 : Math.max(4500, String(text).length * 45);
  const same = [...$("#toasts").children].find(t => t._said === String(text) && t.classList.contains("bad") === !!bad);
  if (same && !stays) { clearTimeout(same._gone); if (!$("details[open]", same)) same._gone = setTimeout(() => same.remove(), wait); return; }
  if (same) same.remove();
  const el = document.createElement("div");
  el.className = "toast" + (bad ? " bad" : "");
  el.textContent = el._said = String(text);
  if (button) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "btn small link"; b.textContent = button.label;
    b.addEventListener("click", () => { el.remove(); button.run(); });
    el.append(b);
    if (!p.details) el.append(closeToast(el));
  }
  if (p.details) {
    el.insertAdjacentHTML("beforeend", detailsHTML(p.details, "toast"));
    const more = el.lastElementChild;
    more.open = false;
    (stays ? el : more).append(closeToast(el));
    if (!stays) more.addEventListener("toggle", () => { clearTimeout(el._gone); el._gone = setTimeout(() => { if (!more.open || !el.matches(":hover")) el.remove(); }, more.open ? 60000 : wait); });
  }
  $("#toasts").appendChild(el);
  if (!stays) el._gone = setTimeout(() => el.remove(), wait);
}
function closeToast(el) {
  const shut = document.createElement("button");
  shut.type = "button"; shut.className = "btn small link"; shut.textContent = "Close"; shut.addEventListener("click", () => el.remove());
  return shut;
}

// ---------- dialogs ----------
// A field being typed in sends its change when it loses focus: let it, before it is drawn anew.
function settle(root) { const a = document.activeElement; if (a && root && root.contains(a) && a.blur) a.blur(); }
// What had the keyboard when the dialog opened gets it back when it closes: the element, and how to find it
// again when the page was drawn anew meanwhile. A pressed button is noted, since it loses the focus while its
// action runs (it is disabled then). For a menu's item, which goes with its menu, it is the menu's button.
let pressed = null, openedFrom = null;
for (const kind of ["mousedown", "keydown"]) document.addEventListener(kind, () => { pressed = null; }, true);
function noteOpener() {
  const a = document.activeElement, on = a && a !== document.body ? a : pressed, menu = on && on.closest("[role=menu]");
  const el = menu ? menu.parentElement.querySelector("[aria-haspopup=menu]") : on;
  if (!el) return null;
  const data = [...el.attributes].filter(x => x.name.startsWith("data-") && x.name !== "data-busy").map(x => `[${x.name}="${CSS.escape(x.value)}"]`).join("");
  return { el, find: el.id ? "#" + CSS.escape(el.id) : data && el.localName + data };
}
function focusOpener() {
  const from = openedFrom, a = document.activeElement;
  openedFrom = null;
  if (!from || (a && a !== document.body)) return;  // something else has the keyboard already
  const el = from.el.isConnected ? from.el : from.find && $(from.find);
  if (el) el.focus({ preventScroll: true });
}
// Opens a dialog holding `html`: an h2 first (its title band), the content, then a .foot with its buttons.
function modal(html) {
  const m = $("#modal");
  if (m.hidden) openedFrom = noteOpener();
  settle(m);
  m.hidden = false;
  m.innerHTML = `<div class="modal-back"><div class="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title">${html}</div></div>`;
  m.querySelector("h2").id = "modal-title";
  const first = m.querySelector("input, select, button.primary");
  if (first) first.focus();
}
function closeModal() {
  const m = $("#modal"), open = !m.hidden;
  m.hidden = true; m.innerHTML = "";
  if (open) focusOpener();
}

function guideModal(title, entries) {
  modal(`<h2 class="display">${esc(title)}</h2>
    <div style="display:flex;flex-direction:column;gap:14px;max-height:65vh;overflow:auto;">${entries.map(([name, text]) => `<section><h3 style="margin:0 0 6px;">${esc(name)}</h3><div class="guide" style="max-width:none;">${guideHTML(text)}</div></section>`).join("") || '<div class="muted">No explanations yet.</div>'}</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Close</button></div>`);
  $(".modal").classList.add("wide");
}

// ---------- rendering and loading ----------
function render() {
  renderBand();
  if (VIEWS[S.view]) VIEWS[S.view]();
  renderPending();
}
async function loadHome() {
  const asked = performance.now(), home = await call("home");
  S.homeError = home.error || ""; S.homeTrouble = home.error ? home : null;
  if (!home.error) { S.home = home; S.homeAsked = asked; }  // when the shown answer was asked for
}
function setTheme(theme) {
  S.theme = theme; document.documentElement.dataset.theme = S.theme; call("set_pref", "theme", S.theme); render();
}
ACTIONS.theme = () => setTheme(S.theme === "dark" ? "light" : "dark");
SEGS.theme = value => setTheme(value);

// ---------- events ----------
// A dialog closes on a click on the dimmed backdrop only: one that both began and ended there (a drag that
// starts in a field and ends outside it is not a click on the backdrop), never on a click inside it.
let pressedOnBackdrop = false, releasedOnBackdrop = false;
document.addEventListener("mousedown", e => { pressedOnBackdrop = e.target.classList.contains("modal-back"); });
document.addEventListener("mouseup", e => { releasedOnBackdrop = e.target.classList.contains("modal-back"); });
document.addEventListener("click", e => {
  const t = e.target.closest("button, [data-sec], .modal-back");
  if (!t) return;
  pressed = t;
  if (!t.closest("#toasts")) $("#toasts").querySelectorAll(".toast:has(details[open])").forEach(el => el.remove());  // read: it must not cover what is used next
  if (t.classList.contains("modal-back")) { if (e.target === t && pressedOnBackdrop && releasedOnBackdrop) closeModal(); return; }
  if (t.dataset.close) return closeModal();
  if (t.dataset.go) {
    if (t.dataset.go === "rlbot") return openRLBot();
    if (S.view !== "bot" || t.dataset.go !== "home") { S.homeScroll = null; S.garageFind = ""; }  // the list's place is kept for the way back from a bot only
    S.view = t.dataset.go; S.bot = null; S.data = null;
    if (ENTER[S.view]) ENTER[S.view]();
    return loadHome().then(render);
  }
  if (t.dataset.bot) return openBot(t.dataset.bot);
  for (const handler of HANDLERS.click) if (handler(t) !== SKIP) return;
  if (t.parentElement && t.parentElement.dataset.seg) {
    const seg = t.parentElement.dataset.seg;
    t.parentElement.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b === t)));
    if (SEGS[seg]) SEGS[seg](t.dataset.v);
    return;
  }
  if (t.dataset.act && ACTIONS[t.dataset.act]) {
    if (t.disabled || t.dataset.busy) return;
    const focused = document.activeElement === t;
    t.dataset.busy = "1"; t.disabled = true;  // a double click does it once (never two trainers of one bot)
    return Promise.resolve(ACTIONS[t.dataset.act](t)).finally(() => {
      if (t.isConnected) { t.disabled = false; delete t.dataset.busy; }
      if (!focused || document.activeElement !== document.body) return;
      const el = t.isConnected ? t : t.id && document.getElementById(t.id);  // switched off, it lost the keyboard
      if (el) el.focus({ preventScroll: true });
    });
  }
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !$("#modal").hidden) return closeModal();
  if (!$("#modal").hidden) {
    const inside = [...$("#modal").querySelectorAll("button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea, summary")];
    if (e.key === "Tab" && inside.length) {  // the keyboard stays in the dialog, not the page behind it
      const first = inside[0], last = inside[inside.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
      else if (!$("#modal").contains(document.activeElement)) { e.preventDefault(); first.focus(); }
    }
    if (e.key === "Enter" && e.target.tagName === "INPUT" && e.target.type !== "checkbox") {
      const main = $("#modal .foot .btn.primary:not([disabled])");
      if (main) { e.preventDefault(); e.target.dispatchEvent(new Event("change", { bubbles: true })); main.click(); }
    }
  }
  const menu = e.target.closest && e.target.closest("[role=menu]");
  if (menu && ["ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) {
    const items = [...menu.querySelectorAll("[role=menuitem]:not([disabled])")], at = items.indexOf(e.target), n = items.length;
    e.preventDefault();
    if (n) items[{ ArrowUp: at > 0 ? at - 1 : n - 1, ArrowDown: (at + 1) % n, Home: 0, End: n - 1 }[e.key]].focus();
  }
  const sec = e.target.closest && e.target.closest("[data-sec]");
  if (sec && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); sec.click(); }
  if (e.key === "Enter" && e.target.dataset && (e.target.dataset.set || e.target.dataset.rw || e.target.dataset.st) && e.target.tagName === "INPUT" && e.target.type === "text") e.target.blur();
});
document.addEventListener("change", e => {
  const el = e.target;
  if (!el.dataset) return;
  for (const handler of HANDLERS.change) if (handler(el) !== SKIP) return;
});
document.addEventListener("input", e => { HANDLERS.input.forEach(handler => handler(e.target)); });
