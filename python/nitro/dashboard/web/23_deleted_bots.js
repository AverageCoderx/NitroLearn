// Deleted bots (deleted_bots.py): the line at the foot of the Bots page, the list behind it, and the Undo of a delete.
function deletedLine() {
  const n = (S.home && S.home.deleted) || 0;
  return n ? `<div class="g-deleted"><span>Deleted bots: <b class="num">${n}</b></span><button type="button" class="btn small" id="g-deleted-open" data-act="deleted-open">Put back or delete for good…</button></div>` : "";
}
function deletedToast(gone, note) {
  const what = gone.length === 1 ? gone[0].deleted : botCount(gone.length);
  toast(`${what} deleted.${note ? " " + note : ""}`, false, { label: "Undo", anywhere: true, run: () => botsBack(gone.map(g => g.entry)) });  // Deleted bots has them after that
}
async function botsBack(entries) {
  const back = [];
  for (const entry of entries) { const out = await call("put_bot_back", entry); if (out.error) toast(out, true); else back.push(out); }
  if (back.length) toast(back.map(b => b.name === b.was ? `${b.name} is back.` : `${b.was} is back as ${b.name}: there is a new bot of its old name.`).join(" "));
  if (!$("#modal").hidden && $("#del-list")) await openDeleted();
  return S.view === "home" ? refreshGarage() : loadHome();
}
const gigabytes = b => b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : b >= 1e6 ? Math.round(b / 1e6) + " MB" : "under 1 MB";
async function openDeleted() {
  const out = await call("deleted_bots");
  if (out.error) return toast(out, true);
  if (!out.bots.length) return closeModal();
  modal(`<h2 class="display">Deleted bots</h2>
    <div>They stay here until you delete them for good. Together they take <b>${gigabytes(out.bytes)}</b> of the disk.</div>
    <div class="apply-list" id="del-list">${out.bots.map(b => `<div><span class="p"><b>${esc(b.name)}</b><span class="muted">${steps(b.agent_steps)} steps · ${b.saves} ${b.saves === 1 ? "save" : "saves"} · ${gigabytes(b.bytes)} · deleted ${esc(ago(b.at))}</span></span><span class="row"><button type="button" class="btn small" data-act="deleted-back" data-entry="${esc(b.entry)}">Put back</button><button type="button" class="btn small danger" data-act="deleted-gone" data-entry="${esc(b.entry)}" data-what="${esc(b.name)}">Delete for good</button></span></div>`).join("")}</div>
    <div class="foot">${out.bots.length > 1 ? `<button type="button" class="btn danger" data-act="deleted-gone" data-entry="" data-what="all ${out.bots.length} bots">Delete all for good</button>` : ""}<button type="button" class="btn" data-close="1">Close</button></div>`);
  $(".modal").classList.add("wide");
  S.deletedShown = out.bots.map(b => b.entry);
}
ACTIONS["deleted-open"] = () => openDeleted();
DO.open_deleted = () => openDeleted();
ACTIONS["deleted-back"] = el => botsBack([el.dataset.entry]);
// The one step that cannot be taken back asks first.
ACTIONS["deleted-gone"] = el => {
  const entries = el.dataset.entry ? [el.dataset.entry] : S.deletedShown || [];
  modal(`<h2 class="display">Delete ${esc(el.dataset.what)} for good?</h2>
    <div>The settings, saves, notes and recorded games are deleted from this PC. <b>This cannot be undone.</b></div>
    <div class="foot"><button type="button" class="btn" data-act="deleted-open">Back</button><button type="button" class="btn danger" id="del-sure" data-act="deleted-sure" data-entries="${esc(JSON.stringify(entries))}">Delete for good</button></div>`);
};
ACTIONS["deleted-sure"] = async el => {
  const out = await call("delete_for_good", JSON.parse(el.dataset.entries));
  if (out.gone) toast(`${botCount(out.gone)} deleted for good. The disk space comes back in a moment.`);
  if (out.error) toast(out, true);
  await openDeleted();
  return S.view === "home" ? refreshGarage() : loadHome();
};
