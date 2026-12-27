// Add reward, "From code": a reward written for RLGym (Python) or GigaLearn (C++), pasted or from its file, read by
// `python_rewards` and added as a built reward (32_rewards_builder.js), once it is known to pay the same.
// Its spaces written out: the page is packed without the ones that begin a line.
const PY_EXAMPLE = ["class InAirReward(RewardFunction):", "    def get_reward(self, player, state, previous_action):", "        return 1 if not player.on_ground else 0"].join("\n");
function pythonModal() {
  S.py = S.py || { code: "", path: "", ticks: "8", given: {}, rewards: null, error: "", busy: false, added: {}, weights: {} };
  S.py.added = {};
  modal(`<h2 class="display">A reward from your code</h2><div id="py-body"></div>
    <div class="foot"><button type="button" class="btn" data-act="rw-add">Back to all rewards</button><button type="button" class="btn" data-close="1">Close</button></div>`);
  $(".modal").classList.add("wide");
  renderPython();
  if (!S.py.path) $("#py-code").focus();
}
function renderPython() {
  const p = S.py, box = $("#py-body");
  if (!box) return;
  const at = document.activeElement && document.activeElement.id;
  box.innerHTML = `<div class="py">
    ${p.path ? `<div class="row"><span class="grow">Read from <span class="mono path">${esc(p.path)}</span></span><button type="button" class="btn small" data-act="py-paste">Paste code instead</button></div>`
      : `<label class="lab" for="py-code">Paste a reward you wrote for RLGym (Python) or GigaLearn (C++)</label>
    <textarea id="py-code" class="field mono" rows="${p.rewards ? 6 : 10}" spellcheck="false" autocomplete="off" placeholder="${esc(PY_EXAMPLE)}">${esc(p.code)}</textarea>`}
    <div class="row py-go"><button type="button" class="btn primary" data-act="py-read" ${p.busy ? "disabled" : ""}>${p.rewards ? "Read it again" : "Read it"}</button><button type="button" class="btn" data-act="py-file" ${p.busy ? "disabled" : ""}>Choose its file…</button>
      <label class="row" for="py-ticks">Your bot decided every <input id="py-ticks" class="field num" type="number" min="1" max="32" value="${esc(p.ticks)}"> ticks</label></div>
    <div class="muted">The code is read, not run. Most bots decide every 8 ticks (the tick skip): with it, the reward pays as much a second here as it did there.</div>
    <div role="status">${p.busy ? '<span class="muted"><i class="py-spin" aria-hidden="true"></i>Reading it, then comparing its pay with your code in a few short games…</span>' : ""}</div>
    ${p.error ? troubleHTML(p.error) : ""}
    ${(p.rewards || []).map(pythonCard).join("")}</div>`;
  if (at && $("#" + CSS.escape(at))) $("#" + CSS.escape(at)).focus({ preventScroll: true });
}
function pythonCard(r, i) {
  const p = S.py, ready = !!r.block;
  const said = r.missing ? `Fill in ${r.missing.map(n => `<b class="mono">${esc(n)}</b>`).join(", ")}, then press Read it again.`
    : r.problem ? `<b>It cannot come over.</b> Line ${r.line}${r.file && p.path ? " of " + esc(r.file) : ""}: ${esc(r.problem)}.`
    : r.unchecked ? `It is ready, but it could not be compared with your code (${esc(r.unchecked)}).`
    : r.paid ? `<b>It pays the same as your code</b> at all ${stepsOf(r.moments)} moments compared.`
    : "It is ready. Neither it nor your code paid anything in the test games, so watch what it pays at first.";
  const params = r.params.length ? `<div class="py-params">${r.params.map(q => `<label for="py-${i}-${esc(q.name)}"><span class="mono">${esc(q.name)}</span><input id="py-${i}-${esc(q.name)}" class="field mono" type="text" autocomplete="off" data-pyr="${esc(r.name)}" data-pyp="${esc(q.name)}" value="${esc(r.given[q.name] != null ? r.given[q.name] : q.value == null ? "" : q.value === true ? "True" : q.value === false ? "False" : q.value)}"></label>`).join("")}</div>` : "";
  const formulas = ready ? `<details><summary>What it became</summary><pre class="mono">${esc(pythonFormula(r.block))}</pre></details>` : "";
  return `<div class="py-card${ready ? "" : " off"}"><div class="row"><b class="grow">${esc(r.name)}</b>${p.added[r.name] ? '<span class="tag strong">✓ Added</span>' : ready ? `<label class="row" for="py-w-${i}">Weight <input id="py-w-${i}" class="field num" type="number" step="any" data-pyw="${esc(r.name)}" value="${esc(p.weights[r.name] != null ? p.weights[r.name] : 1)}"></label><button type="button" class="btn small strong" data-pyadd="${i}">Add to this bot</button>` : ""}</div>
    <div>${said}</div>${(r.close || []).map(c => `<div class="muted">${esc(c)}</div>`).join("")}${params}${formulas}</div>`;
}
function pythonFormula(block) {
  const vars = (block.vars || []).map(v => `${v.name} (starts at ${v.start}) = ${v.next}`);
  return vars.concat(block.terms.map(t => `${t.weight != null && t.weight !== 1 ? t.weight + " x " : ""}${t.value}${t.when ? "\n    when " + t.when.join("\n     and ") : ""}`)).join("\n");
}
async function readPython() {
  const p = S.py;
  p.busy = true; p.error = ""; p.added = {};
  renderPython();
  const out = await call("python_rewards", S.bot, p.path ? "" : p.code, p.path, Number(p.ticks) || 8, p.given);
  if (S.py !== p) return;
  p.busy = false;
  if (out.error) { p.error = out; p.rewards = null; } else p.rewards = out.rewards;
  renderPython();
}
ACTIONS["rw-python"] = () => pythonModal();
ACTIONS["py-read"] = () => readPython();
ACTIONS["py-paste"] = () => { Object.assign(S.py, { path: "", rewards: null, error: "", given: {} }); renderPython(); $("#py-code").focus(); };
ACTIONS["py-file"] = async () => {
  const p = S.py, out = await call("choose_python");
  if (S.py !== p || !out.path) return out.error ? toast(out, true) : undefined;
  Object.assign(p, { path: out.path, given: {} });
  return readPython();
};
on("input", el => {
  if (!S.py || !$("#py-body")) return SKIP;
  if (el.id === "py-code") { S.py.code = el.value; S.py.given = {}; return; }
  if (el.id === "py-ticks") { S.py.ticks = el.value; return; }
  if (el.dataset.pyw) { S.py.weights[el.dataset.pyw] = el.value; return; }
  if (el.dataset.pyr) { (S.py.given[el.dataset.pyr] = S.py.given[el.dataset.pyr] || {})[el.dataset.pyp] = el.value; return; }
  return SKIP;
});
// Added like a template: a card of its own, waiting for Apply. The box stays open for the next one.
on("click", t => t.dataset.pyadd == null ? SKIP : addPython(S.py.rewards[Number(t.dataset.pyadd)]));
async function addPython(r) {
  const typed = Number(S.py.weights[r.name] != null && S.py.weights[r.name] !== "" ? S.py.weights[r.name] : 1);
  if (!Number.isFinite(typed)) return toast("The weight is not a number.", true);
  S.rw.rewards.push({ from: null, view: Object.assign(templateView(r.block), { weight: typed }) });
  const at = S.rw.rewards.length - 1;
  S.py.added[r.name] = true;
  await stageRewards();
  if ($("#tab") && S.tab === "rewards") renderRewards($("#tab"));
  renderPython();
  toast(`Added ${r.name}. It pays once you press Apply.`, false, { label: "Show it", run: () => { closeModal(); S.rwQuery = ""; renderRewards($("#tab")); jumpToReward(at); } });
}
