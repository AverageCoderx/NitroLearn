// "Show me a play" and "What is it doing for this?": a real game, or one the bot plays, opened in the match viewer
// at the moments one reward pays most (reward_play_tab.py, nitro/reward_plays.py).
const PLAY = { job: null };  // the search under way: { bot, own, title, since, again }

function playButton(attrs, title) {
  return `<button type="button" class="more" ${attrs} title="Opens a real game at the moments this reward pays most" aria-label="Show me a play that ${esc(title)} pays for">Show me a play</button>`;
}
// Beside what a reward pays the bot in training: what the bot does for it.
function ownPlayButton(label) {
  if (!S.data || !S.data.saves || !((S.rw && S.rw.rewards) || []).some(e => e.label === label)) return "";
  return `<button type="button" class="more" data-rwown="${esc(label)}" title="The bot plays 2 minutes against itself. The game opens where this reward pays it most, and says what the bot does then">What is it doing for this?</button>`;
}

async function findPlay(view, label, own, title) {
  const bot = S.bot, out = await call("reward_play", bot, view, label, own);
  if (out.error) return out.no_games ? playNone(bot, title, view, label, "There are no real games on this PC to look through.") : toast(out, true);
  const job = PLAY.job = { bot, own, title, view, label, since: Date.now() };
  modal(`<h2 class="display">${esc(title)}</h2>
    <div class="watch-run"><div class="bar"><span></span></div><div class="watch-head"><span>${own ? `${esc(bot)} is playing 2 minutes against itself.` : "Looking through real games for the best moments."}</span><span class="mono" id="play-took">0 s</span></div></div>
    <div class="muted watch-note">Usually a few seconds. The game opens here by itself. Nothing of ${esc(bot)} changes.</div>
    <div class="foot"><button type="button" class="btn" data-act="play-stop">Cancel</button></div>`);
  for (;;) {
    await new Promise(r => setTimeout(r, 300));
    if (PLAY.job !== job) return;
    const took = $("#play-took");
    if (!took) { PLAY.job = null; return call("stop_job", bot, "watch"); }  // its box was closed
    took.textContent = Math.round((Date.now() - job.since) / 1000) + " s";
    const now = await call("reward_play_state", bot);
    if (PLAY.job !== job || now.state === "running") continue;
    if (!$("#play-took")) { PLAY.job = null; return; }  // closed just as it ended: it opens nothing
    PLAY.job = null;
    if (now.state === "done" && now.found) return watchShow(bot, { id: "reward" });
    if (now.state === "done") return playNone(bot, title, view, label, own
      ? `In the 2 minutes ${bot} just played, this reward paid nothing: the bot never did what it pays for.`
      : `In ${Math.round(now.seconds / 60)} minutes of real games nobody did what this reward pays for. It is a rare move, so do not expect your bot to find it by luck: it needs starts that practise it.`, now);
    closeModal();
    return toast(now.error || now.state === "stopped" ? now : "The play could not be found. Try again.", true);
  }
}
// Nothing was paid: says so, and offers the other place to look.
function playNone(bot, title, view, label, why, now) {
  const own = !!label && S.data && S.data.saves && !(now && now.own);
  PLAY.other = own ? { view, label, title } : null;
  modal(`<h2 class="display">${esc(title)}</h2><p>${esc(why)}</p>
    <div class="foot">${own ? '<button type="button" class="btn strong" data-act="play-own">Look in a game of my bot</button>' : ""}<button type="button" class="btn" data-close="1">Close</button></div>`);
}
ACTIONS["play-own"] = () => { const o = PLAY.other; return o && findPlay(o.view, o.label, true, o.title); };
ACTIONS["play-stop"] = async () => {
  const job = PLAY.job;
  PLAY.job = null;
  closeModal();
  if (job) await call("stop_job", job.bot, "watch");
};
on("click", t => {
  if (t.dataset.rwplay != null) { const e = S.rw.rewards[+t.dataset.rwplay]; return e && findPlay(e.view, e.label, false, viewKind(e.view).title); }
  if (t.dataset.rwcatplay != null) { const k = kindOf(t.dataset.rwcatplay); return findPlay(newView(k), "", false, k.title); }
  if (t.dataset.rwown != null) return findPlay(null, t.dataset.rwown, true, rewardTitle(t.dataset.rwown));
  return SKIP;
});
