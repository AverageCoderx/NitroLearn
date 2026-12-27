// "Teach it something": pick what the bot should learn; its rewards and starts are added to the bot's own and wait
// for Apply (goals.py). Nothing the bot has is taken away.
const TEACH = { bot: "", goals: [], amount: "normal", open: "" };
const TEACH_AMOUNTS = [["little", "A little"], ["normal", "Normal"], ["lot", "A lot"]];

async function teachModal() {
  const bot = S.bot, out = await call("goals", bot);
  if (S.bot !== bot) return;
  if (out.error) return toast(out, true);
  Object.assign(TEACH, { bot, goals: out.goals }); S.startTitles = out.starts;
  modal(`<h2 class="display">Teach it something</h2>
    <div class="muted">Adds the right rewards and training starts to what ${esc(bot)} has. No reward or start is taken out, and nothing changes until you press Apply. One at a time works best.</div>
    <div class="muted">Here it finds the move out by itself, for pay. For a few moves there is also a bot that can do them already and shows it how: that is Practice, Lessons.</div>
    <div class="row teach-amount"><span class="cap">How much it should care</span>${watchSeg("teach-amount", TEACH_AMOUNTS, TEACH.amount)}</div>
    <div class="catalog teach-list">${out.goals.map(teachHTML).join("")}</div>
    <div class="foot"><span class="muted" style="margin-right:auto;">Not in this list, or your own idea?</span><button type="button" class="btn" data-act="rw-add">Add or build a reward</button><button type="button" class="btn" data-close="1">Close</button></div>`);
  $(".modal").classList.add("wide");
}
function teachHTML(g) {
  const waiting = (S.data.reward_changes || []).length + (S.data.start_changes || []).length;
  const share = g.had && shareOf(((S.rw.rewards.find(e => e.view.name === g.shows)) || {}).label);
  return `<section class="teach" data-teachcard="${esc(g.key)}"><div class="teach-what"><b>${esc(g.title)}</b>${g.had ? '<span class="tag strong">✓ Added already</span>' : ""}
      <span class="about">${esc(g.about)}</span>
      ${g.before ? `<span class="about"><b>Best when it already</b> ${esc(g.before)}.</span>` : ""}<span class="about"><b>What to look for:</b> ${esc(g.after)}</span>
      ${g.had && waiting ? '<span class="about">It waits for Apply, with your other changes.</span>' : g.had ? `<span class="about">It is paid for this already${share ? `: ${pct(share.share)} of all its pay, ${esc(windowWords())}` : ""}. That does not say it can do it yet: give it time, watch it, or make it count more.</span>` : ""}</div>
    <div class="teach-go">${g.had ? `<button type="button" class="btn small" data-teachmore="${esc(g.key)}" title="Doubles the weights of its rewards">Make it count more</button>` : `<button type="button" class="btn small primary" data-teach="${esc(g.key)}">Teach it this</button>`}${g.shows ? playButton(`data-rwcatplay="${esc(g.shows)}"`, g.title) : ""}</div></section>`;
}
SEGS["teach-amount"] = value => { TEACH.amount = value; };
async function teachIt(key, more) {
  const bot = TEACH.bot, out = await (more ? call("teach_more", bot, key) : call("teach", bot, key, TEACH.amount));
  if (S.bot !== bot) return;
  if (out.error) return toast(out, true);
  closeModal();
  const data = await call("bot", bot);
  if (S.bot !== bot) return;
  if (!data.error) S.data = data;
  const first = ((more ? out.raised : out.rewards)[0] || {}).name;
  rwSeq++; stSeq++; S.st = null; S.rwQuery = "";
  await loadRewards();
  renderPending(); updateTabs(); updateHead();
  if (S.tab === "rewards" && first) { const i = rewardIndex(first); if (i >= 0) jumpToReward(i); }
  const waits = (S.data.reward_changes || []).length + (S.data.start_changes || []).length;
  teachSay(`${out.title}: ${!waits ? "back as it was, nothing to apply." : (more ? raisedWords(out) : taughtWords(out)) + " It begins with it when you press Apply."}`);
}
function raisedWords(out) { return `${out.raised.map(r => `${kindOf(r.name).title} weight ${r.was} → ${r.weight}`).join(", ")}.`; }
function taughtWords(out) {
  const n = out.rewards.map(r => `${kindOf(r.name).title} (weight ${r.weight})`), games = out.starts.reduce((sum, s) => sum + (s.share || 0), 0);
  const less = (out.less || []).map(s => `${(S.startTitles || {})[s.name] || wordsOf(s.name)} from ${pct(s.was)} to ${pct(s.share)}`);
  return `${n.length ? "added " + n.join(", ") : "its rewards are there already"}.${games ? ` Practice for it: ${pct(games)} of the games.` : ""}${less.length ? ` Other practice gets fewer: ${less.join(", ")}.` : ""}`;
}
// What was added, said until the changes are applied, thrown away or looked at.
function teachSay(text) {
  if (TEACH.said) TEACH.said.remove();
  toast(text);
  TEACH.said = $("#toasts").lastElementChild;
}
document.addEventListener("click", e => {
  if (TEACH.said && e.target.closest && e.target.closest("#pending, .modal, .toast, [data-act=apply], [data-act=discard]")) { TEACH.said.remove(); TEACH.said = null; }
}, true);
ACTIONS["rw-teach"] = () => teachModal();
on("click", t => t.dataset.teach ? teachIt(t.dataset.teach) : t.dataset.teachmore ? teachIt(t.dataset.teachmore, true) : SKIP);
