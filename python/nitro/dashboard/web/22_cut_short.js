// Bots that trained when the PC was switched off (or Windows closed them): one banner on the Bots page carries on
// with all of them. S.homeError and a bot that starts again by itself have their own words.
const CUT_DAYS = 3;  // older ones were left on purpose
function cutShort(bots) {
  const since = Math.max(Date.now() / 1000 - CUT_DAYS * 86400, Number(((S.home && S.home.prefs) || {}).cut_short_seen) || 0);
  return bots.filter(b => b.status === "stopped" && !b.checking && !b.applying && !b.kept && !b.problem && b.ended && b.ended.how === "cut_off" && b.ended.at > since);
}
function cutShortHTML(bots) {
  const cut = cutShort(bots);
  if (!cut.length) return "";
  const names = cut.map(b => b.name), few = names.length <= 3 ? names.slice(0, -1).join(", ") + (names.length > 1 ? " and " : "") + names[names.length - 1] : `${names.length} bots`;
  const at = Math.max(...cut.map(b => b.ended.at)), lone = cut.length === 1;
  return `<div class="banner warn" id="cut-short" role="status"><div class="grow"><b>${esc(few)} ${lone ? "was" : "were"} training when the PC was switched off or the program was closed</b>, ${esc(agoAt(at))}. ${lone ? "It carries" : "They carry"} on from the last save.
    <label class="check"><input type="checkbox" id="cut-next" ${S.cutNext ? "checked" : ""}><span>Next time, start ${lone ? "it" : "them"} again without asking</span></label></div>
    <div class="row"><button type="button" class="btn small primary" data-act="cut-go">Carry on training</button><button type="button" class="btn small" data-act="cut-leave">Leave ${lone ? "it" : "them"} stopped</button></div></div>`;
}
on("change", el => { if (el.id !== "cut-next") return SKIP; S.cutNext = el.checked; });  // the banner is drawn anew each minute
ACTIONS["cut-go"] = async () => {
  const names = cutShort(homeBots()).map(b => b.name), next = !!S.cutNext;
  const out = await call("carry_on_bots", names, next);
  if (out.error) return toast(out, true);
  for (const f of out.failed) toast({ ...f, error: `${f.bot} did not start. ${troubleSays(f)}` }, true);
  if (out.started.length) toast(`Starting ${out.started.join(", ")}…`);
  return refreshGarage();
};
ACTIONS["cut-leave"] = async () => {
  const out = await call("set_pref", "cut_short_seen", Date.now() / 1000);
  if (out.error) return toast(out, true);
  if (S.home) S.home.prefs = out.prefs;
  drawGarage();
};
