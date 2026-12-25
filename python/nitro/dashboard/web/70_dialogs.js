// The dialogs of a bot's actions: New bot from this one, and adding a packed bot. Making an RLBot bot and
// packing a bot open their tool (37_tools.js); watching is in 75_viewer.js.
// What keeping another bot's training means, for the box that switches it on (here and in the new-bot pages).
function keepsWords(b) {
  return b.newest_save != null
    ? `Keep what ${esc(b.name)} has learned (its newest save, ${whole(b.newest_save)} steps). Untick to start from zero with the same settings.`
    : `${esc(b.name)} has no save yet, so the new bot starts from zero with the same settings.`;
}
function copyModal() {
  const b = S.data, newest = b.newest_save;
  modal(`<h2 class="display">New bot from ${esc(b.name)}</h2>
    <label class="f">Name<input id="cp-name" class="field" type="text" autocomplete="off" value="${esc(b.name)}-2"></label>
    <label class="f check"><input id="cp-transfer" type="checkbox" ${newest != null ? "checked" : "disabled"}><span>${keepsWords(b)}</span></label>
    <div class="muted" style="font-size:13px;">The new bot is made but not started. You can still change everything in its Settings tab until its first start.</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" data-act="copy-go">Make it</button></div>`);
}

// ---------- renaming and deleting a bot ----------
// Why a bot cannot be renamed or deleted now, before a name is typed; Python (api._held) knows the rarer reasons.
function heldWord(b) {
  if (b.stopping) return `${b.name} is saving and stopping. Wait until it has stopped.`;
  if (b.status === "starting") return `${b.name} is starting. Wait until it trains, then stop it.`;
  return botRuns(b) ? `${b.name} is ${{ training: "training", copying: "learning from replays" }[b.status]}. Stop it first.` : "";
}
// The open rename or delete dialog follows its bot: that line, and its button off meanwhile.
function drawHeld() {
  const box = $("#held");
  if (!box || !S.data) return;
  const why = heldWord(S.data), del = $("#del-go");
  put(box, why ? `<div class="banner warn">${esc(why)}</div>` : "");
  if (del) del.disabled = !!why || $("#del-name").value.trim() !== S.data.name;
  else $("#rn-go").disabled = !!why;
}
const errorLine = text => `<span class="err" role="alert">${esc(tidy(text))}</span>`;
function renameModal() {
  const b = S.data;
  modal(`<h2 class="display">Rename ${esc(b.name)}</h2>
    <div id="held"></div>
    <label class="f">New name<span class="h">Up to 64 letters, digits, -, _ and . (starting with a letter or digit).</span><input id="rn-name" class="field" type="text" autocomplete="off" spellcheck="false" value="${esc(b.name)}"></label>
    <div class="muted" id="rn-note" role="status"></div>
    <div id="rn-error"></div>
    <div class="muted" style="font-size:13px;">Its saves, settings, notes and charts stay as they are. ${S.tools && S.tools.rlbot ? "Its RLBot bot keeps the folder and name it was made with: make it again to give it the new name." : ""}</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" id="rn-go" data-act="rename-go">Rename</button></div>`);
  drawHeld();
  const field = $("#rn-name"); field.focus(); field.select();
  field.addEventListener("input", () => nameNote($("#rn-note"), field.value));
}
ACTIONS["rename-go"] = async () => {
  const name = S.bot, out = await call("rename_bot", name, unspaced($("#rn-name").value));
  if (out.error) return put($("#rn-error"), errorLine(out.error));
  closeModal(); await loadHome();
  toast(out.renamed === name ? "The name stays " + name + "." : name + " is now called " + out.renamed + "." + (out.note ? " " + out.note : ""));
  return openBot(out.renamed, "tools");
};
function deleteModal() {
  const b = S.data, runs = String((S.home && S.home.runs) || "runs"), sep = runs.includes("\\") ? "\\" : "/";
  const made = S.tools && S.tools.rlbot;
  modal(`<h2 class="display">Delete ${esc(b.name)}?</h2>
    <div id="held"></div>
    <div>This deletes <b>${esc(b.name)}</b> from this PC for good: its folder <span class="mono path">${esc(runs + sep + b.name)}</span>, with its settings, ${b.saves} ${b.saves === 1 ? "save" : "saves"}, notes, charts and recorded games. No other bot is touched. This cannot be undone.</div>
    ${made ? `<label class="check"><input id="del-rlbot" type="checkbox"><span>Also delete its RLBot bot, <span class="mono">${esc(made.folder)}</span></span></label>` : ""}
    <label class="f">Type the bot's name to confirm<input id="del-name" class="field" type="text" autocomplete="off" spellcheck="false" placeholder="${esc(b.name)}"></label>
    <div id="del-error"></div>
    <div class="foot"><button type="button" class="btn" data-close="1">Keep it</button><button type="button" class="btn danger" id="del-go" data-act="delete-go" disabled>Delete ${esc(b.name)}</button></div>`);
  drawHeld();
  $("#del-name").focus();
}
on("input", el => { if (el.id === "del-name") drawHeld(); });
ACTIONS["delete-go"] = async () => {
  const name = S.bot;
  if ($("#del-name").value.trim() !== name) return;
  const out = await call("delete_bot", name, !!($("#del-rlbot") && $("#del-rlbot").checked));
  if (out.error) return put($("#del-error"), errorLine(out.error));
  closeModal(); toast("Deleted " + name + "." + (out.note ? " " + out.note : ""));
  S.view = "home"; S.bot = null; S.data = null;
  await loadHome(); return render();
};

ACTIONS.export = () => openTool("export");
ACTIONS.copy = () => copyModal();
ACTIONS["copy-go"] = async () => { const out = await call("copy_bot", S.bot, $("#cp-name").value.trim(), $("#cp-transfer").checked); if (out.error) return toast(out, true); closeModal(); await loadHome(); toast("Made " + out.made + "."); (out.notes || []).forEach(n => toast(n)); return openBot(out.made, "settings"); };
ACTIONS.pack = () => openTool("pack");
// Adds a packed bot: `how` "ready" takes the ready-trained one that comes with NitroLearn, "replace" the pack
// chosen before in place of the bot of its name, "rename" adds it under the name typed in the dialog.
async function unpackBot(how) {
  const out = how === "ready" ? await call("add_ready_bot")
    : how === "replace" ? await call("unpack_bot", S.unpacking, true)
    : how === "rename" ? await call("unpack_bot", S.unpacking, false, unspaced($("#up-name").value))
    : await call("unpack_bot");
  if (out.cancelled) return;
  if (out.error) return how === "rename" ? put($("#up-error"), `<span class="err" role="alert">${esc(out.error[0].toUpperCase() + out.error.slice(1))}.</span>`) : toast(out, true);
  if (out.exists) {
    S.unpacking = out.path;
    return modal(`<h2 class="display">There is already a bot called ${esc(out.exists)}</h2>
      <div style="font-size:13.5px;">Add the packed bot under another name, or replace the bot here with it.</div>
      <label class="f">New name<input id="up-name" class="field" type="text" autocomplete="off" spellcheck="false" value="${esc(out.free || "")}"></label>
      <div id="up-error"></div>
      <div class="muted" style="font-size:13px;">Replacing does not delete the bot here: it is kept, as it is, in the runs folder's .replaced folder.</div>
      <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn" data-act="unpack-replace">Replace it</button><button type="button" class="btn primary" data-act="unpack-rename">Add under the new name</button></div>`);
  }
  closeModal(); await loadHome();
  toast("Added " + out.unpacked + "." + (how === "ready" ? " Make RLBot bot lets you play against it; Carry on training trains it further." : "") + ((out.rust || []).length ? " It uses Rust rewards of its own (" + out.rust.join(", ") + "): press Build on the Resources page before you start it." : "") + ((out.notes || []).length ? " " + out.notes.join(" ") : ""));
  return openBot(out.unpacked);
}
ACTIONS.unpack = () => unpackBot("");
ACTIONS["ready-bot"] = () => {
  const r = readyBot();
  if (!r) return;
  modal(`<h2 class="display">${esc(r.title)}</h2>
    ${r.about.map(p => `<div style="font-size:14px;">${esc(p)}</div>`).join("")}
    <div class="muted" style="font-size:13px;">It is added to your bots as ${esc(r.name)}, one like any you make: everything stays on this PC.</div>
    <div class="foot"><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" id="ready-add" data-act="ready-add">Add it</button></div>`);
};
ACTIONS["ready-add"] = () => unpackBot("ready");
ACTIONS["unpack-replace"] = () => unpackBot("replace");
ACTIONS["unpack-rename"] = () => unpackBot("rename");
