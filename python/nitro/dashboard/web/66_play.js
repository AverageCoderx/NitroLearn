// Play a match in Rocket League with the bot (nitro/dashboard/matches.py): the form, the steps on the way to the
// kick-off, the score while it runs, and why it did not start. S.tools.match holds the choices.
function matchInfo() { return (S.tools && S.tools.match) || { sizes: [], options: {}, shops: [], maps: [], skills: [], played: [], you: {} }; }
const SIDE = ["Blue", "Orange"];
// "3 : 1", the bot's side marked by its colour.
function scoreHTML(score) { return `<span class="ms-side blue">${score[0]}</span><span class="ms-colon">:</span><span class="ms-side orange">${score[1]}</span>`; }
function clockWord(m) { return m.clock == null ? "" : `${m.overtime ? "+" : ""}${Math.floor(m.clock / 60)}:${String(m.clock % 60).padStart(2, "0")}`; }
function versusWord(m) { return m.versus === "you" ? "you" : m.versus === "itself" ? "itself" : m.versus; }
// A played match in a line: "you won 3 to 1".
function playedWord(p) {
  const [own, theirs] = p.score;
  if (p.you) return `You ${theirs > own ? "won" : theirs < own ? "lost" : "drew"} ${theirs} to ${own}`;
  if (p.versus === "itself") return `Against itself: ${own} to ${theirs}`;
  return `${own > theirs ? "Won" : own < theirs ? "Lost" : "Drew"} ${own} to ${theirs} against ${p.versus}`;
}
function playedHTML() {
  const { played, you } = matchInfo();
  if (!played.length) return "";
  const own = you.matches ? `<b>You against it: ${you.won} won, ${you.lost} lost${you.matches - you.won - you.lost ? `, ${you.matches - you.won - you.lost} drawn` : ""}.</b> ` : "";
  return `<div class="ms-played"><h3 class="cap">Matches played</h3>${own ? `<p>${own}</p>` : ""}<ul class="plain">${played.map(p => `<li>${esc(playedWord(p))}<span class="muted"> · ${p.size}v${p.size}${p.steps != null ? ` · at ${steps(p.steps)} steps` : ""} · ${ago(p.at)}</span></li>`).join("")}</ul></div>`;
}
TOOL_FORMS.match = {
  title: b => `Play against ${b.name}`,
  go: "Play",
  again: "Play again or change it",
  stopWord: "End the match",
  needs: true,
  defaults: () => {
    const m = matchInfo(), o = m.options || {};
    return {
      versus: o.versus || "you", team: o.team || "blue", minutes: o.minutes != null ? o.minutes : 5, map: o.map || "Stadium_P",
      size: m.sizes.includes(o.size) ? o.size : m.sizes[0], rival: o.rival || "", folder: o.folder || "",
      launcher: o.launcher || "auto",
    };
  },
  about: b => {
    const others = homeBots().filter(x => x.name !== b.name && x.status === "training").map(x => x.name);
    const went = others.length ? `<p class="muted">${esc(others.join(" and "))} ${others.length === 1 ? "is" : "are"} training now. Rocket League needs the graphics card too, so the game may stutter: stop ${others.length === 1 ? "it" : "them"} first for a smooth match.</p>` : "";
    return `<p>A real match in Rocket League on this PC, offline. NitroLearn takes the newest save, starts RLBot and Rocket League, and puts everybody in the match. RLBot is the free program that lets bots play.</p>${rlbotFound() ? "" : troubleHTML({ why: "RLBot v5 is not on this PC yet.", actions: [{ do: "set_up_rlbot", label: "Set up RLBot" }] }, { look: "warn" })}${went}`;
  },
  fields: b => {
    const m = matchInfo(), o = S.tool.options, rivals = ((S.toolChoices || {}).bots || []).map(c => [c.value, c.value]);
    const who = [["you", "You"], ["itself", "Itself"], ["psyonix:" + (o.versus.split(":")[1] || "AllStar"), "Rocket League's bot"], ...(rivals.length ? [["bot", "Another of your bots"]] : []), ["folder", "Another RLBot bot"]];
    const own = o.versus.startsWith("psyonix:"), more = S.tool.more;
    const place = m.shops.length === 1 && o.launcher === "auto" ? "" : optRow("Rocket League from", optSeg("launcher", [["auto", "Find it"], ["Epic", "Epic Games"], ["Steam", "Steam"]]), m.shops.length === 0 && onWindows() ? "Rocket League was not found on this PC. If it is installed, say where from." : "");
    return optRow("It plays against", optSeg("versus", who))
      + (own ? optRow("How strong", optSeg("versus", m.skills.map(([id, name]) => ["psyonix:" + id, name]))) : "")
      + (o.versus === "bot" ? optRow("Which bot", optSelect("rival", [["", "Pick a bot"], ...rivals], "Which bot")) : "")
      + (o.versus === "folder" ? optRow("Its folder", optFolder("folder", "Folder with its bot.toml", "The other bot's folder"), "Any RLBot v5 bot on this PC. It must run in RLBot by itself.") : "")
      + (m.sizes.length > 1 ? optRow("Cars a side", optSeg("size", m.sizes.map(n => [n, `${n}v${n}`])), o.versus === "you" && o.size > 1 ? `Your teammate${o.size > 2 ? "s are" : " is"} ${esc(b.name)} too.` : "") : "")
      + optRow(o.versus === "you" ? "Your side" : "Its side", optSeg("team", [["blue", "Blue"], ["orange", "Orange"]]))
      + optRow("Length", optSeg("minutes", [[5, "5 minutes"], [10, "10 minutes"], [20, "20 minutes"], [0, "No end"]]))
      + (more || o.map !== "Stadium_P" ? optRow("Arena", optSelect("map", m.maps, "Arena")) : "") + (more || m.shops.length !== 1 ? place : "")
      + (more ? "" : '<div class="opt"><div class="k"></div><div class="v"><button type="button" class="btn link" data-act="tool-more">More choices</button></div></div>')
      + playedHTML();
  },
  // The whole run, from the press to the result.
  run: st => {
    const m = st.match || {}, going = st.state === "running";
    const list = `<ol class="ms-steps" aria-label="On the way to the match">${(m.steps || []).map(s => `<li class="${s.state}"><span class="ms-dot" aria-hidden="true"></span><b>${esc(s.title)}</b>${s.note ? `<span class="muted">${esc(s.note)}</span>` : ""}</li>`).join("")}</ol>`;
    if (st.state === "failed") return troubleHTML(st, { lead: m.score ? "The match broke off." : "The match did not start.", bot: S.tool.bot, key: toolKey(S.tool.bot, "match") }) + list;
    if (m.phase === "playing") {
      const clock = clockWord(m);
      return `<div class="ms-board" role="status">${scoreHTML(m.score || [0, 0])}${clock ? `<span class="ms-clock">${clock}</span>` : ""}</div>
        <p>${m.you != null ? `You are ${SIDE[m.you]}, ${esc(m.bot)} is ${SIDE[m.team]}.` : `${esc(m.bot)} is ${SIDE[m.team]}, against ${esc(versusWord(m))}.`}</p>
        ${m.warning ? `<div class="banner warn" role="alert">${esc(m.warning)}</div>` : ""}<p class="muted">You can close this: the match goes on, and the result waits here.</p>`;
    }
    if (m.phase === "ended") {
      const r = st.result ? st.result.headline : "";
      return `<div class="ms-board">${scoreHTML(m.score || [0, 0])}</div><h3 class="verdict">${esc(r ? r[0].toUpperCase() + r.slice(1) + "." : "The match has ended.")}</h3>${going ? '<p class="muted">Closing RLBot…</p>' : playedHTML()}`;
    }
    if (!going) return "<p>The match was ended early, so it is not counted.</p>" + playedHTML();
    return `${list}${st.paused ? `<p>${esc(S.tool.bot)}'s training saves and stops for the match, and carries on by itself afterwards.</p>` : ""}<p class="muted">The first time can take a few minutes. Leave the mouse and keyboard alone while Rocket League opens.</p>`;
  },
};
ACTIONS.match = () => openTool("match");
Object.assign(DO, {
  open_rlbot: () => openRLBot(),
  set_up_rlbot: () => rlbotModal(),
  make_rlbot_bot: () => openTool("export"),
  change_match: () => (S.tool && S.tool.id === "match" ? ACTIONS["tool-again"]() : openTool("match")),
  play_again: () => { if (!S.tool || S.tool.id !== "match") return openTool("match"); return ACTIONS["tool-go"](); },
});
