// What can my PC do?, at the top of Check this PC: a test of about a minute (nitro.pc_power) that trains a
// throwaway bot of each brain size, and its answer: steps a day, the brain that suits this PC and the one change
// that would help most. Every number says how it is known. S.pc: { state, doing, share, result, why ... }.
FINDER_PAGES.push(["doctor", "What can my PC do?", "steps a day, brain size, speed", "test my pc speed benchmark laptop card which brain"]);

const PC_HOW = { measured: ["good", "Measured"], calculated: ["", "Calculated"], guess: ["", "Guess"] };
function pcHow(how) { const [look, word] = PC_HOW[how] || PC_HOW.guess; return `<span class="tag ${look}">${word}</span>`; }
// 2,118,000,000 -> "2.1 billion": two figures, as sure as such a number is.
function pcMany(n) {
  const [size, word] = n >= 1e9 ? [1e9, " billion"] : n >= 1e6 ? [1e6, " million"] : [1, ""];
  const v = Number((n / size).toPrecision(2));
  return v.toLocaleString("en-US") + word;
}
const pcDay = row => pcMany(row.steps_per_second * 86400);
function pcTime(seconds) {
  const h = seconds / 3600;
  if (h < 1) return `${Math.max(1, Math.round(seconds / 60))} min`;
  if (h < 48) return `${h < 10 ? Number(h.toPrecision(2)) : Math.round(h)} h`;
  return `${Math.round(h / 24)} days`;
}
// The answer's row of the brain `key`, when it can train here; null without a test.
function pcRow(key) { const r = S.pc && S.pc.result, row = r && r.rows.find(x => x.key === key); return row && row.fits && row.steps_per_second ? row : null; }

// For + New bot: the plain brain size this PC's test found right ("" without one), and how fast a size trains here.
function pcBrain() { const r = S.pc && S.pc.result; return r && pcRow(r.best) ? r.best : ""; }
function pcBrainWord(key) { const row = pcRow(key); return row ? `On this PC about ${pcDay(row)} steps a day (${pcHowWord(row.how)})` : ""; }
function pcHowWord(how) { return { measured: "measured", calculated: "calculated" }[how] || "a guess"; }

async function loadPc() {
  const out = await call("pc_test_state");
  if (out.error) return;
  const was = S.pc && S.pc.state;
  S.pc = out;
  if (was === "running" && out.state !== "running" && S.view !== "doctor") toast(out.state === "failed" ? out : "The test of this PC is done: see Check this PC.", out.state === "failed");
  drawPc();
}
function drawPc() {
  const box = $("#pc-test");
  if (box) keepFocus(() => put(box, pcHTML()));
}

function pcHTML() {
  const pc = S.pc || {}, r = pc.result, running = pc.state === "running";
  const button = running ? '<button type="button" class="btn small" data-act="pc-stop">Stop the test</button>'
    : `<button type="button" class="btn small${r ? "" : " primary"}" id="pc-go" data-act="pc-go">${r ? "Test again" : "Test my PC"}</button>`;
  const share = Math.round(100 * (pc.share || 0));
  const now = running ? `<div class="pc-run" role="status"><div>${esc(pc.doing || "Starting")}…</div><div class="bar" role="progressbar" aria-label="The test" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${share}"><span style="width:${share}%"></span></div><div class="muted">About a minute. Leave the PC alone until it is done.</div></div>` : "";
  const failed = pc.state === "failed" ? troubleHTML(pc, { lead: "The test stopped.", key: "pc-test" }) : "";
  const intro = r || running ? "" : '<p class="muted">How many steps a day a bot trains here, which brain size suits this PC, and the one change that would help most. It trains throwaway bots for about a minute; nothing is kept and nothing is changed.</p>';
  return `<div class="heading"><h2 class="display">What can my PC do?</h2><div class="row">${button}</div></div>${failed}${now}${intro}${r && !running ? pcAnswerHTML(r) : ""}`;
}
function pcAnswerHTML(r) {
  const f = r.facts, best = r.rows.find(x => x.key === r.best) || r.rows[0], ch = r.change;
  const on = f.on_card ? `${f.card}${f.card_total_gb ? `, ${Math.round(f.card_total_gb)} GB` : ""}` : `its processor (${f.threads} threads)`;
  if (!best.steps_per_second) return `<div class="banner warn"><span>Not even the Small brain fits on ${esc(on)} beside what else uses it. Close games and browsers, then test again.</span></div>`;
  const ball = r.finds_ball, before = r.before && r.before.speeds[r.best];
  const row = x => `<tr class="${x.key === r.best ? "pc-best" : ""}"><td><b>${esc(x.title)}</b>${x.key === r.best ? ' <span class="tag hot">Suits this PC</span>' : x.key === r.bigger ? ' <span class="tag">For long runs</span>' : ""}</td>
    ${x.fits && x.steps_per_second ? `<td class="num">${pcDay(x)}</td><td class="num">${pcMany(x.steps_per_second)}</td><td class="num">${pcTime(1e9 / x.steps_per_second)}</td>${f.on_card ? `<td class="num">${x.card_gb ? x.card_gb + " GB" : "–"}</td>` : ""}<td>${pcHow(x.how)}</td>`
      : `<td colspan="${f.on_card ? 4 : 3}">Does not fit on this card</td><td>${pcHow("measured")}</td>`}</tr>`;
  const notes = [
    r.disturbed ? "A bot began to train during the test, so these numbers are too low. Test again when nothing trains." : "",
    before ? `Your test of ${agoAt(r.before.at)}: ${pcMany(before * 86400)} steps a day with the ${best.title} brain${r.before.on_battery && !f.on_battery ? ", on battery" : ""}.` : "",
    f.laptop ? "A laptop gets hot: after some minutes it can be slower than this short test." : "",
    "Steps a day: the measured speed, day and night. Which brain suits a PC is our rule of thumb. 2v2 and 3v3 bots train at other speeds.",
  ].filter(Boolean);
  return `<div class="pc-answer">
    <div class="pc-lead"><div class="display">About ${pcDay(best)} steps a day</div><div>with the <b>${esc(best.title)}</b> brain, on ${esc(on)}. ${pcHow(best.how)}</div>
      ${ball ? `<div class="muted">A new 1v1 bot usually goes for the ball after ${ball[0] === ball[1] ? `about ${ball[0]}` : `${ball[0]} to ${ball[1]}`} ${ball[1] === 1 ? "minute" : "minutes"} of training at this speed. ${pcHow("calculated")}</div>` : ""}
      <div class="row"><button type="button" class="btn primary" data-act="newbot">Make a bot</button></div></div>
    <div class="pc-change"><div class="cap">What would help most</div><div class="pc-what"><b>${esc(ch.title)}</b> ${pcHow(ch.how)}</div><div>${esc(ch.text)}</div>${ch.actions ? `<div class="row">${actionsHTML(ch.actions)}</div>` : ""}</div>
    <div class="pc-scroll"><table class="table pc-table"><thead><tr><th>Brain</th><th class="num">Steps a day</th><th class="num">A second</th><th class="num">1 billion takes</th>${f.on_card ? '<th class="num">Card memory</th>' : ""}<th>How we know</th></tr></thead><tbody>${r.rows.map(row).join("")}</tbody></table></div>
    <div class="muted pc-notes">Tested ${esc(agoAt(r.at))}. ${notes.map(esc).join(" ")}</div></div>`;
}
ACTIONS["pc-go"] = async () => {
  const out = await call("pc_test_start");
  if (out.error) return toast(out, true);
  S.pc = { ...(S.pc || {}), state: "running", doing: "Starting", share: 0 };
  drawPc();
};
ACTIONS["pc-stop"] = async () => {
  const out = await call("pc_test_stop");
  if (out.error) return toast(out, true);
  await loadPc();
};
setInterval(() => { if (S.pc && S.pc.state === "running" && !S.resting) loadPc(); }, 1000);
