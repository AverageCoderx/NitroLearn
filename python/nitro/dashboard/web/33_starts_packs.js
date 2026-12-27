// Practice, Starts: a Rocket League training pack as a start (training_pack_tab.py, nitro/training_packs.py).
const STPACK = { asked: 0 };

ACTIONS["st-pack"] = () => stPackModal();
function stPackModal() {
  modal(`<h2 class="display">A training pack</h2>
    <p>Each shot of the pack becomes a moment that games begin from: the car and the ball where the pack puts them.</p>
    <label class="f">Pack code<input id="st-pack-code" class="field mono" type="text" autocomplete="off" spellcheck="false" placeholder="A503-264C-A7EB-E282"></label>
    <div id="st-pack-say" class="muted" role="status"></div>
    <div id="st-pack-here"></div>
    <div class="foot"><button type="button" class="btn" data-act="st-pack-file" style="margin-right:auto;">Choose a file…</button><button type="button" class="btn" data-close="1">Cancel</button><button type="button" class="btn primary" data-act="st-pack-go">Add this pack</button></div>`);
  call("training_packs_here").then(out => {
    const box = $("#st-pack-here"), packs = out.packs || [];
    if (!box) return;
    put(box, packs.length ? `<div class="cap">Packs on this PC</div><div class="catalog" style="max-height:34vh;">${packs.map(p => `<div class="catalog-item"><button type="button" class="catalog-pick" data-stpack="${esc(p.code)}"><b>${esc(p.title || p.code)}</b><span class="about">${esc(stPackWords(p))}</span></button></div>`).join("")}</div>`
      : '<div class="muted">No packs were found on this PC. Rocket League keeps one here once you open it and press its star.</div>');
  });
}
function stPackWords(p) { return [p.title ? p.code : "", { Striker: "shots at the goal", Goalie: "saves" }[p.kind] || "", `${p.shots} ${p.shots === 1 ? "shot" : "shots"}`].filter(Boolean).join(" · "); }
async function stPackAdd(code, file, online) {
  const bot = S.bot, asked = ++STPACK.asked, say = html => { const box = $("#st-pack-say"); if (box) put(box, html); };
  say(online ? "Getting the list of known packs (11 MB)…" : "Reading the pack…");
  const out = await call("training_pack", bot, code || "", file || "", !!online);
  if (asked !== STPACK.asked || S.bot !== bot || !$("#st-pack-say") || !S.st) return;
  if (out.ask) return say(`${esc(out.code)} is not on this PC. A list of 297 known packs can be fetched once from the internet (11 MB, from pypi.org). <button type="button" class="btn small" data-stpackonline="${esc(out.code)}">Fetch it and look there</button>`);
  if (out.error) return say(`<span class="rw-problems">${esc(out.error)}</span>`);
  closeModal();
  if (S.st.starts.some(e => (e.view.params || {}).file === out.file)) return toast(`${out.title || out.code} is one of its starts already.`);
  const k = startKind("snapshots"), params = {};
  (k.params || []).forEach(p => { params[p.path] = p.default; });
  params.file = out.file;
  await showStart(putIn(S.st.starts, { from: null, view: { name: "snapshots", known: true, weight: newStartWeight(), params } }));
  toast(`${out.title || out.code} added: ${out.shots} ${out.shots === 1 ? "shot" : "shots"}. It takes a tenth of the games once you press Apply.`);
}
ACTIONS["st-pack-go"] = () => stPackAdd($("#st-pack-code").value);
ACTIONS["st-pack-file"] = async () => {
  const out = await call("choose_training_pack");
  if (out.cancelled) return;
  return out.error ? toast(out, true) : stPackAdd("", out.file);
};
on("click", t => t.dataset.stpack ? stPackAdd(t.dataset.stpack) : t.dataset.stpackonline ? stPackAdd(t.dataset.stpackonline, "", true) : SKIP);
document.addEventListener("keydown", e => { if (e.key === "Enter" && e.target.id === "st-pack-code") { e.preventDefault(); ACTIONS["st-pack-go"](); } });
