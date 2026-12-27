// Says what the window waits for when an answer takes long: a sleeping or slow disk, a drive that went away, a
// very long training log. Only for what normally comes at once: a download or a check says its own progress.
const WAIT_FOR = {
  disk: ["home", "bot", "rewards", "starts", "lessons", "stage", "unstage", "stage_rewards", "stage_starts", "discard", "apply", "start", "stop", "set_note", "set_pref", "create_bot", "delete_bot", "rename_bot", "console_text", "resources"],
  log: ["bot_tools", "bot_charts", "garage", "coach"],
};
const WAIT_SHOWN = 4000, WAIT_LONG = 60000;  // ms
function waitingWords(now) {
  const long = kind => [...ASKED].filter(c => WAIT_FOR[kind].includes(c.method) && now - c.since >= WAIT_SHOWN).sort((a, b) => a.since - b.since)[0];
  const disk = long("disk"), one = disk || long("log");
  if (!one) return "";
  const seconds = Math.floor((now - one.since) / 1000);
  if (now - one.since >= WAIT_LONG) return "<b>No answer for " + Math.floor(seconds / 60) + " min.</b> Check that the drive with your bots is connected, then close NitroLearn and open it again. Bots that train go on.";
  const what = disk ? "Still reading your bots. The disk they are on may be slow, or was asleep." : `Reading ${one.method === "garage" ? "your bots' training logs" : "the training log of " + esc(one.args[0])}. A long one takes a while the first time.`;
  return `${what} <span class="num">${seconds} s</span>`;
}
setInterval(() => {
  let box = $("#waiting");
  const words = S.resting || S.away ? "" : waitingWords(performance.now());
  if (!box && !words) return;
  if (!box) {
    box = document.createElement("div");
    box.id = "waiting"; box.setAttribute("role", "status");
    document.body.append(box);
  }
  box.hidden = !words;
  put(box, words);
}, 1000);
