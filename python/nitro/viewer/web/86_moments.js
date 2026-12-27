// What one reward pays for (recordings with a `focus`, from `nitro reward-play`): its best moments as buttons
// that jump to the car just before it is paid, and in words what the car does then. The first one plays at once.

NV.moments = (() => {
  const el = {};
  const state = { at: -1, begun: false };
  let focus = null;

  const make = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const shown = (label) => {
    const text = label.replace(/_/g, " ");
    return text.charAt(0).toUpperCase() + text.slice(1);
  };
  const clock = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
  const amount = (v) => (v >= 100 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toPrecision(2));

  // Plays moment `i`, from a little before it, behind the car that is paid.
  function go(i) {
    const moment = focus.moments[i];
    if (!moment) return;
    state.at = i;
    // Behind the paid car: the broadcast camera follows the ball, and the car can be out of the picture.
    const usual = NV.cams.mode, rides = usual === "ball" || usual === "car";
    NV.cams.set(state.begun || rides ? usual : "ball", moment.car);
    if (!state.begun && !rides) NV.setPref("camera", usual); // the choice for other games stays
    state.begun = true;
    NV.player.seek(Math.max(0, moment.t - (focus.lead || 2.5)));
    if (!NV.player.playing) NV.player.toggle();
    el.list.childNodes.forEach((button, k) => button.setAttribute("aria-pressed", String(k === i)));
  }

  function build() {
    focus = NV.recData && NV.recData.focus;
    if (!focus || !NV.host) return;
    const on = (node, fn) => node.addEventListener("click", fn, { signal: NV.ending.signal });
    el.panel = make("section", "nv-moments");
    el.panel.dataset.nv = "moments";
    el.panel.setAttribute("aria-label", "What this reward pays for");
    const head = make("div", "nv-moments-head");
    el.hide = make("button", "nv-menu-action", "Hide");
    el.hide.type = "button";
    head.append(make("b", "", shown(focus.label)), el.hide);
    el.body = make("div", "nv-moments-body");
    el.list = make("div", "nv-moments-list");
    el.body.append(make("span", "nv-moments-cap", focus.paid > 0.5 ? `It pays ${Math.round(focus.paid * 100)}% of the time. A few examples:` : focus.own ? "Where your bot was paid most" : "Where it pays most"));
    focus.moments.forEach((moment, i) => {
      const button = make("button", "nv-moments-go");
      button.type = "button";
      button.dataset.moment = String(i);
      button.setAttribute("aria-pressed", "false");
      button.append(make("b", "", clock(moment.t)), make("span", "", `pays ${amount(moment.pay)}`));
      on(button, () => go(i));
      el.list.append(button);
    });
    el.body.append(el.list);
    for (const line of focus.signs || []) el.body.append(make("p", "nv-moments-sign", line));
    if ((focus.signs || []).length) el.body.append(make("p", "", "That looks like farming: pay without playing. If it is not what you want, lower this reward's weight, or add one for what it should do instead."));
    if (focus.own && !(focus.signs || []).length) el.body.append(make("p", "nv-moments-fine", "No sign of farming in this game: it does not stand still, drive in circles or wait beside a dead ball for it. If it never does anything else, though, the weight may still be too high."));
    for (const line of focus.words || []) el.body.append(make("p", "", line));
    el.panel.append(head, el.body);
    NV.host.append(el.panel);
    on(el.hide, () => {
      el.body.hidden = !el.body.hidden;
      el.hide.textContent = el.body.hidden ? "Show" : "Hide";
    });
  }

  // Once the game shows: the best moment, without a click.
  function begin() {
    if (focus && focus.moments.length) go(0);
  }

  return { build, begin, go, state, get focus() { return focus; } };
})();
