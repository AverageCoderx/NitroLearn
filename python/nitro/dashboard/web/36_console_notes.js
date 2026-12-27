// The Console tab (what training and the tools print, each under its name and when it started) and the Notes tab.
const CONSOLE_EMPTY = "Nothing yet. Start training, and what it says shows here.";
// Lines a command prints for its terminal, as this tab says them: the window has no Ctrl+C (its Stop and save
// does that), and a setting changed by the user's own Apply is a note, not a warning. Copy all copies them
// as printed.
const CONSOLE_WORDS = [
  [/^WARNING: Setting changed since the save: (.*)$/, "Note: changed since the last save (by Apply or in the settings file): $1"],
  [/^Stopping after this iteration and saving\. Press Ctrl\+C again to quit at once without saving\.$/, "Stopping after this round of training and saving."],
  [/^(Training '.*) Ctrl\+C stops\.$/, "$1 Stop and save stops it."],
  [/ Ctrl\+C stops\.$/, ""],
  // The same from earlier versions, whose logs are still there.
  [/^Saved\. To continue: .*nitro.*$/, "Saved. Press Carry on training on its page."],
  [/^The run keeps its own copy of the settings: .*$/, "This bot keeps its own settings. Change them in its Settings tab."],
  [/^(Training '[^']*'\.) Progress: .*report\.html \(open it in a browser\)\.?/, "$1 Its page shows how it goes."],
  [/^Note: .* changed, but this bot uses its own copy: .*$/, "Note: The starter this bot was made from has changed. This bot keeps its own settings: change them in its Settings tab."],
];
function consoleLine(line) { return CONSOLE_WORDS.reduce((text, [find, put]) => text.replace(find, put), line); }
// Training prints a report every few seconds: thousands of lines of numbers between the ones that say what happened.
// "What happened" leaves out all of them but the newest.
S.consoleAll = false;
function consoleEvents(text) {
  const out = [];
  let report = null;
  for (const line of text.split("\n")) {
    if (line.startsWith("---- ")) { report = [line]; continue; }
    if (report && line.startsWith(" ")) { report.push(line); continue; }
    out.push(line);
  }
  return (report ? [...out, "", ...report] : out).join("\n").replace(/\n{3,}/g, "\n\n");
}
SEGS["console-view"] = value => { S.consoleAll = value === "all"; renderConsole($("#tab")); };
// The console's text with each job's first line ("$ nitro ...") as its name and time; Copy all copies it as
// it was printed.
function consoleHTML(text) {
  return text.split("\n").map(line => {
    const from = line.startsWith("$ nitro ") && consoleCommand(line);
    return from ? `<b class="cmd">${esc(consoleDoing(from.command) + (from.started ? ", started " + from.started : ""))}</b>` : esc(saidTimes(consoleLine(line)));
  }).join("\n");
}
// The command the newest output is from, and when it started: its "$ nitro resume my-bot   (date time)" line.
function consoleCommand(text) {
  const at = text.lastIndexOf("$ nitro ");
  if (at < 0 || (at > 0 && text[at - 1] !== "\n")) return null;
  const m = /^\$ (nitro .*?)(?:\s{3}\((.*)\))?$/.exec(text.slice(at).split("\n", 1)[0]);
  return m ? { command: m[1], started: saidTimes(m[2] || "") } : null;
}
// What that command does, in the window's words.
const CONSOLE_DOING = {
  resume: "Training", train: "Training", pretrain: "Learning from replays", eval: "A test against older saves", skills: "A skill check",
  watch: "A match to watch", ladder: "The ladder", gauntlet: "A report card", export: "Making the RLBot bot", pack: "Packing the bot", package: "Packing the bot", surgery: "Changing the network's size", ab: "Comparing two settings", "check-settings": "Checking a settings file", "score-replay": "Scoring a real game", specialist: "Making a specialist", wandb: "Sending charts to Weights & Biases", practice: "A new practice start", report: "The progress report", "reward-check": "A look at its rewards",
};
function consoleDoing(command) { return CONSOLE_DOING[command.split(" ")[1]] || "One of its tools"; }
function consoleSelected(pre) {
  const picked = getSelection();
  return !picked.isCollapsed && (pre.contains(picked.anchorNode) || pre.contains(picked.focusNode));
}
document.addEventListener("selectionchange", () => { if (S.view === "bot" && S.tab === "console" && getSelection().isCollapsed) drawConsole(); });
function drawConsole() {
  const pre = $("#consoleText");
  if (!pre) return;
  if (consoleSelected(pre)) return;  // drawn once nothing in it is selected any more: the lines to copy stay
  const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
  if (put(pre, S.consoleText ? consoleHTML(S.consoleAll ? S.consoleText : consoleEvents(S.consoleText)) + (S.consoleSaid ? `\n\n<b data-console-said>${esc(S.consoleSaid)}</b>` : "") : CONSOLE_EMPTY) && atEnd) pre.scrollTop = pre.scrollHeight;
  const from = consoleCommand(S.consoleText);
  put($("#consoleFrom"), from ? `<b>${esc(consoleDoing(from.command))}</b><span class="muted">${from.started ? `started ${esc(from.started)}. ` : ""}What it says, newest at the bottom.</span>` : '<span class="muted">What training and the tools say while they work, newest at the bottom.</span>');
}
function renderConsole(box) {
  box.innerHTML = `<div class="consolebox"><div class="row"><div class="row grow" id="consoleFrom"></div><div class="seg" data-seg="console-view" role="group" aria-label="What to show"><button type="button" data-v="events" aria-pressed="${!S.consoleAll}">What happened</button><button type="button" data-v="all" aria-pressed="${S.consoleAll}">Everything</button></div><button type="button" class="btn small" data-act="console-copy">Copy all</button></div><pre class="console mono" id="consoleText" tabindex="0" aria-label="What training and the tools printed"></pre></div>`;
  drawConsole();
  const pre = $("#consoleText"); pre.scrollTop = pre.scrollHeight;
}

async function pollConsole() {
  if (S.view !== "bot" || S.tab !== "console" || S.consoleBusy) return;
  const bot = S.bot;
  S.consoleBusy = true;  // one read at a time: two at once added the same text twice
  let out;
  try { out = await call("console_text", bot, S.consoleNext); } finally { S.consoleBusy = false; }
  if (S.bot !== bot) return;
  if (!out.error) {
    if (out.next < S.consoleNext) S.consoleText = "";
    S.consoleText = (S.consoleText + (out.text || "")).slice(-300000);
    S.consoleNext = out.next || 0;
    S.consoleSaid = out.said || "";  // what an error at its end means, when nothing there says it
    drawConsole();
  }
}
// Copies text to the clipboard; where the window gives the page no clipboard, through a selection.
async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (err) {
    const area = document.createElement("textarea");
    area.value = text; area.setAttribute("readonly", ""); area.style.position = "fixed"; area.style.opacity = "0";
    document.body.appendChild(area); area.select();
    let done = false;
    try { done = document.execCommand("copy"); } catch (err2) { done = false; }
    area.remove();
    return done;
  }
}
ACTIONS["console-copy"] = async () => {
  if (!S.consoleText) return toast("There is nothing to copy yet.");
  return toast(await copyText(S.consoleText) ? "Copied the console's text." : "Copying is not allowed here: select the text and press Ctrl+C.", false);
};

// Notes save themselves a second after typing stops, as waiting changes are kept; Save note (the notes on
// settings and rewards) saves at once.
// The word beside a note ([data-note-state]) says how its saving goes.
// The timers are a bot's own: opening another bot never cancels a save that is still to come.
const NOTE_TIMERS = {};
function noteTimer(bot, key) { return bot + "\n" + key; }
function noteState(key, word) { document.querySelectorAll(`[data-note-state="${CSS.escape(key)}"]`).forEach(el => { el.textContent = word; }); }
function autosaveNote(key, value) {
  const bot = S.bot, timer = noteTimer(bot, key);
  clearTimeout(NOTE_TIMERS[timer]);
  noteState(key, "Saving…");
  NOTE_TIMERS[timer] = setTimeout(async () => {
    delete NOTE_TIMERS[timer];
    const out = await call("set_note", bot, key, value);
    if (out.error) { noteState(key, "Not saved"); return toast(out, true); }
    if (out.note) toast(out.note);
    if (S.bot === bot && S.data) { S.data.notes = out.notes; if (S.drafts[key] === value) delete S.drafts[key]; }
    noteState(key, "Saved");
    if (S.bot !== bot || S.view !== "bot" || document.querySelector(`[data-note-state="${CSS.escape(key)}"]`)) return;
    if (key.startsWith("setting:")) rerenderSetting(key.slice(8));  // closed meanwhile: its row shows the note
    else if (key.startsWith("reward:") && S.tab === "rewards") renderRewardList();
  }, 1000);
}
function noteStateHTML(key) { return `<span class="muted note-state" data-note-state="${esc(key)}" aria-live="polite"></span>`; }
function renderNotes(box) {
  const note = (S.data.notes || {}).bot || "";
  box.innerHTML = `<section class="card pad notes"><div class="heading"><h2 class="display">Notes about ${esc(S.data.name)}</h2></div><div class="muted">Anything to remember about this bot. Notes on single settings are kept beside them in the Settings tab.</div><textarea id="botnote" class="field" aria-label="Notes about this bot">${esc(draftOr("bot", note))}</textarea><div class="row"><span class="muted">Saved by itself as you type.</span>${noteStateHTML("bot")}</div></section>`;
}

on("input", el => {
  if (el.id === "botnote") { S.drafts.bot = el.value; autosaveNote("bot", el.value); }
});
TAB_VIEWS.console = renderConsole;
TAB_VIEWS.notes = renderNotes;
