// Choosing a bot's emblem and its two colours: the picker that the bot page's dialog and the new-bot step share,
// its preview, and the dialog itself. What is being chosen is kept in S.emblem, with the colours as they are shown.
// The seven ready-made colours are livery.COLOURS (a test keeps the two lists the same).
const EMBLEM_COLOURS = { "#FFD21F": "Yellow", "#FF5FA8": "Pink", "#22D3C5": "Teal", "#B4E33C": "Lime", "#A98BFF": "Violet", "#E46BF2": "Magenta", "#7FD0FF": "Sky blue" };
const EMBLEM_WHITE = "#FFFFFF";

// A bot's emblem ready to change. `name`: that bot, so it is not counted among the others that use an emblem.
// `drawn`: what to draw anew after each choice.
function emblemChoice(livery, name, drawn) {
  const l = livery || {}, two = [l.main || "#7FD0FF", l.contrast || EMBLEM_WHITE];
  if (l.flip) two.reverse();
  return { mark: l.mark || "", main: two[0].toUpperCase(), contrast: two[1].toUpperCase(), name, drawn, error: "", seq: 0 };
}
function sameEmblem(a, b) { return a.mark === b.mark && a.main === b.main && a.contrast === b.contrast; }
// The other bots by the emblem they show.
function emblemUsers(name) {
  const out = {};
  for (const b of homeBots()) if (b.name !== name && b.livery) (out[b.livery.mark] = out[b.livery.mark] || []).push(b.name);
  return out;
}
function namesWord(names) { return names.length > 3 ? `${names.slice(0, 2).join(", ")} and ${names.length - 2} more` : names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}` : names[0]; }
// The ready-made colour that is on: the main one, or the second beside a white main (an automatic pick turned round).
function emblemSwatch(p) { return EMBLEM_COLOURS[p.main] ? p.main : p.main === EMBLEM_WHITE && EMBLEM_COLOURS[p.contrast] ? p.contrast : ""; }

function emblemPickerHTML(p) {
  if (!EMBLEMS.length) return '<div class="banner bad">The emblems are missing from this copy of NitroLearn. Install it again to get them back.</div>';
  const used = emblemUsers(p.name);
  return `<div class="ep">
    <div class="ep-part"><b id="ep-marks">Emblem</b>
      <div class="ep-grid" role="radiogroup" aria-labelledby="ep-marks">${EMBLEMS.map(m => `<button type="button" role="radio" id="ep-${esc(m.key)}" data-emblem="${esc(m.key)}" title="${esc(m.name + (used[m.key] ? ": used by " + namesWord(used[m.key]) : ""))}" aria-label="${esc(m.name + (used[m.key] ? ", used by " + namesWord(used[m.key]) : ""))}"><span></span>${used[m.key] ? '<i class="ep-used"></i>' : ""}</button>`).join("")}</div>
      ${Object.keys(used).length ? '<div class="ep-note"><i class="ep-used"></i><span id="ep-users"></span></div>' : ""}</div>
    <div class="ep-part"><b id="ep-colours">Colour</b>
      <div class="ep-two"><div class="ep-swatches" role="radiogroup" aria-labelledby="ep-colours">${Object.keys(EMBLEM_COLOURS).map(c => `<button type="button" role="radio" data-emblem-colour="${c}" aria-label="${EMBLEM_COLOURS[c]}" title="${EMBLEM_COLOURS[c]}" style="${emblemColours({ main: c, contrast: EMBLEM_WHITE })}"></button>`).join("")}</div>
        <div class="ep-own"><label><input type="color" id="ep-main" data-emblem-own="main">Your own colour</label><label><input type="color" id="ep-second" data-emblem-own="contrast">Second colour</label></div></div></div>
    <div id="ep-error" class="err" role="alert"></div></div>`;
}
// Brings the picker on the page up to its choice. The buttons stay, so the keyboard keeps its place.
function drawEmblemPicker(p) {
  const box = $(".ep");
  if (box) {
    const on = emblemSwatch(p);
    const mark = (all, is) => { const some = [...all].some(is); all.forEach((el, i) => { el.setAttribute("aria-checked", String(is(el))); el.tabIndex = is(el) || (!some && !i) ? 0 : -1; }); };
    const tiles = box.querySelectorAll("[data-emblem]");
    mark(tiles, el => el.dataset.emblem === p.mark);
    tiles.forEach(el => put(el.firstElementChild, emblem({ mark: el.dataset.emblem, main: p.main, contrast: p.contrast }, 36)));
    mark(box.querySelectorAll("[data-emblem-colour]"), el => el.dataset.emblemColour === on);
    for (const [id, c] of [["#ep-main", p.main], ["#ep-second", p.contrast]]) if ($(id).value !== c.toLowerCase()) $(id).value = c.toLowerCase();
    box.querySelector(".ep-own").style = emblemColours(p);
    const users = emblemUsers(p.name)[p.mark];
    put($("#ep-users"), "Used by another of your bots" + (users ? `. ${esc(emblemMark(p.mark).name)}: ${esc(namesWord(users))}` : ""));
    put($("#ep-error"), p.error ? esc(tidy(p.error)) : "");
  }
  p.drawn(p);
}
// How it looks: on the arena floor, and as the lists show it.
function emblemPreviewHTML(p, name) {
  return `<div class="ep-floor">${arenaPicture(p)}</div><div class="ep-list"><span class="cap muted">In the list</span>
    <div class="ep-line">${emblem(p, 54)}<span class="display">${esc(name)}</span></div><div class="ep-line small">${emblem(p, 24)}<span>${esc(name)}</span></div></div>`;
}
// Asks Python whether the two colours can go together; false when not, and the picker says why.
async function checkEmblem(p) {
  const seq = ++p.seq;
  clearTimeout(p.timer);
  const out = await call("check_livery", p.mark, p.main, p.contrast);
  if (p.seq === seq) { p.error = out.error || ""; if (S.emblem === p) drawEmblemPicker(p); }
  return !p.error;
}
function pickEmblem(change) {
  const p = S.emblem;
  Object.assign(p, change); p.changed = true; p.seq++;
  drawEmblemPicker(p);
  clearTimeout(p.timer);
  p.timer = setTimeout(() => checkEmblem(p), 120);  // a colour being dragged asks once it rests
}
on("click", t => {
  if (!S.emblem || !t.closest(".ep")) return SKIP;
  if (t.dataset.emblem) return pickEmblem({ mark: t.dataset.emblem });
  const colour = t.dataset.emblemColour, p = S.emblem;
  if (!colour) return SKIP;
  if (p.main === EMBLEM_WHITE && EMBLEM_COLOURS[p.contrast]) return pickEmblem({ contrast: colour });
  return pickEmblem({ main: colour, contrast: p.contrast === colour ? EMBLEM_WHITE : p.contrast });
});
on("input", el => {
  if (!S.emblem || !el.dataset.emblemOwn) return SKIP;
  return pickEmblem({ [el.dataset.emblemOwn]: el.value.toUpperCase() });
});
// The arrow keys, Home and End choose among the emblems and among the colours, as in any group of choices.
document.addEventListener("keydown", e => {
  const on = e.target.closest && e.target.closest(".ep [role=radio]");
  if (!on || e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.key === "Tab" && e.shiftKey && !$("#modal").hidden && on.dataset.emblem) {  // the first stop of the dialog: round to its last
    e.preventDefault(); $("#modal .foot .btn.primary").focus(); return;
  }
  const all = [...on.parentElement.children], at = all.indexOf(on), n = all.length;
  const across = all.filter(el => el.offsetTop === all[0].offsetTop).length;
  const to = { ArrowLeft: (at + n - 1) % n, ArrowRight: (at + 1) % n, ArrowUp: at - across, ArrowDown: at + across, Home: 0, End: n - 1 }[e.key];
  if (to == null) return;
  e.preventDefault();
  if (all[to]) { all[to].focus(); all[to].click(); }
});

// ---------- the dialog of a bot's page ----------
function emblemModal() {
  const b = S.data, start = emblemChoice(b.livery, b.name);
  const p = S.emblem = emblemChoice(b.livery, b.name, p => put($("#ep-show"), emblemPreviewHTML(p, b.name)));
  p.start = start;
  modal(`<h2 class="display">Emblem and colours of ${esc(b.name)}</h2>
    <div class="ep-show" id="ep-show" aria-hidden="true"></div>${emblemPickerHTML(p)}
    <div class="foot">${b.livery && b.livery.chosen ? '<button type="button" class="btn link" id="ep-auto" data-act="emblem-auto">Back to the automatic one</button>' : ""}<span class="grow"></span><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" id="ep-save" data-act="emblem-save" ${EMBLEMS.length ? "" : "disabled"}>Save</button></div>`);
  $("#modal .modal").classList.add("ep-modal");
  drawEmblemPicker(p);
  const on = $(".ep-grid [tabindex='0']");
  if (on) on.focus({ preventScroll: true });
}
async function keepEmblem(bot, ...choice) {
  const out = await call("set_livery", bot, ...choice);
  if (out.error) return out;
  if (S.data && S.data.name === bot) { S.data.livery = out.livery; updateHead(); }
  await loadHome();
  return out;
}
ACTIONS.emblem = () => emblemModal();
ACTIONS["emblem-save"] = async () => {
  const p = S.emblem;
  if (sameEmblem(p, p.start)) return closeModal();  // nothing was chosen: an automatic one stays automatic
  if (!await checkEmblem(p)) return;
  const out = await keepEmblem(p.name, p.mark, p.main, p.contrast);
  if (out.error) { p.error = out.error; return drawEmblemPicker(p); }
  closeModal();
};
ACTIONS["emblem-auto"] = async () => {
  const p = S.emblem, was = p.start, out = await keepEmblem(p.name, null);
  if (out.error) { p.error = out.error; return drawEmblemPicker(p); }
  closeModal();
  toast(p.name + " has its automatic emblem again.", false, was.mark && { label: "Undo", run: async () => {
    const back = await keepEmblem(p.name, was.mark, was.main, was.contrast);
    if (back.error) toast(back, true);
  } });
};
