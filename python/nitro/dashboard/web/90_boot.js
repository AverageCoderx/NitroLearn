// Starts the page: draws it from the first data, then keeps it fresh.
render();
(async () => {
  await ready();
  await loadHome(); render();
  askUnfinishedUpdate();
  askNotice();  // in the background: the Bots page is drawn already, and no answer is waited for
  loadHelpIndex();
  call("late_fonts").then(out => { if (out.css) { const el = document.createElement("style"); el.textContent = out.css; document.head.append(el); } }).then(prefetchSettings);
  every(5000, () => { if (!S.away) return refreshPage(); });
  every(1500, pollConsole);
  every(1500, pollBuild);
  every(1500, pollUpdate);
  every(3000, askUpdateBusy);
  every(1500, pollRLBotInstall);
  every(2000, pollConverting);
  every(2000, pollDataset);
  every(2000, () => { if (!S.away) return pollLadder(); });
  every(3600 * 1000, askNotice);  // a dashboard left open for days hears of a new version too
})();
async function refreshPage() {
  await loadHome();
  if (S.view === "home") { if ($("#modal").hidden) renderHome(true); }
  else if (S.view !== "prefs") await refreshBot();
}
// The window was minimized (winapp.dress says so) or is back: nobody sees the bots' numbers meanwhile, so they
// are not read, and they are read at once when it is back. What was started from here is followed all the same.
function windowAway(away) {
  if (!!S.away === away) return;
  S.away = away;
  if (!away && !S.resting) refreshPage();
}
// Whatever the window said: a page being used is seen.
for (const kind of ["mousemove", "mousedown", "keydown"]) document.addEventListener(kind, () => windowAway(false), { capture: true, passive: true });
