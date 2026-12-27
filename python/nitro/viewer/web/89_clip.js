// Save clip: a stretch of the game as a video file to post. The stretch is filmed once more, frame by frame, at
// the clip's own size and with the camera that is on; nothing runs on a clock, so a slow computer takes longer
// but drops no frame. The page's controls are not in the picture; the names, the score and NitroLearn's mark
// are drawn onto each frame here. It needs the browser's own video encoder, which only a "secure" page gets: a
// file or https page, not one handed to a window as text. Without it the panel says so.
//
// A host window that cannot download gives `options.clip` = { open(name) -> { id } | { cancelled } | { error },
// write(id, base64) -> {} | { error }, close(id, keep) -> { saved } | { error }, show(id) -> {} | { error },
// training() -> whether a bot trains on this computer now (optional), film(id, data) -> { saved, id } | { cancelled } |
// { error } (optional): films a stretch in a window that has the encoder when this page has none; `make` is that
// window's side of it }.

NV.clip = (() => {
  const FPS = 60;
  const SHAPES = { wide: { w: 1920, h: 1080 }, tall: { w: 1080, h: 1920 } };
  const LIMITS = { min: 0.5, max: 60 };
  const LAST = 10, BEFORE_GOAL = 8, AFTER_GOAL = 2; // seconds
  const WARM = 1.5; // seconds played unseen before the clip, so trails and the camera are already moving
  // Bits a second: the best picture, or what keeps the file under Discord's 10 MB (with room to spare) but
  // never so little that the picture falls apart.
  const RATES = { best: 16e6, small: [4e6, 12e6], room: 9.2e6 * 8 };
  const CODECS = ["avc1.64002A", "avc1.4D402A", "avc1.42E02A"]; // H.264 High, Main, Baseline, all to 1080p at 60
  const PIECE = 384 * 1024; // bytes handed to the host window at once (a multiple of 3: whole base64)
  const el = {};
  const range = { from: 0, to: 0, hold: 0, kind: "last" };
  const choice = { shape: "wide", size: "small" };
  let rec, drag = "", cancelled = false, markPicture = null, saved = null;

  // `busy`: a stretch is being filmed, the page's own drawing rests. `saving`: from Save clip to the end of it.
  const api = { busy: false, saving: false, build, update, open, close, toggle: () => open(!isOpen()), cancel, save, make: filmed, job,
    keepsKey, encodable, range, choice, SHAPES, get isOpen() { return isOpen(); } };
  const isOpen = () => !!el.panel && !el.panel.hidden;
  const gaveUp = () => cancelled || NV.stopped;

  const make = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const button = (className, text, tip, fn) => {
    const node = make("button", className, text);
    node.type = "button";
    if (tip) node.dataset.tip = tip;
    node.addEventListener("click", fn, { signal: NV.ending.signal });
    return node;
  };
  const clock = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
  const seconds = () => range.to - range.from + range.hold;
  const rate = () => (choice.size === "best" ? RATES.best : NV.clamp(RATES.room / seconds(), ...RATES.small));

  // ---------- which stretch ----------

  function lastSeconds() {
    const to = Math.max(LIMITS.min, NV.player.t);
    set(Math.max(0, to - LAST), to, 0, "last");
  }

  // The goal nearest before the moment shown (else the next one): its last seconds, and its explosion. A game
  // that is set back for the next kick-off at once stands still at the goal instead, while the explosion plays.
  function goal() {
    const fps = rec.fps, now = NV.player.t * fps + fps;
    const one = rec.goals.filter((g) => g.frame <= now).pop() || rec.goals[0];
    if (rec.plays.length) return thisPlay();
    if (!one) return play();
    const before = rec.restarts.filter((f) => f <= one.frame).pop() || 0;
    const after = rec.restarts.find((f) => f > one.frame) ?? rec.count;
    const end = Math.min(one.frame + AFTER_GOAL * fps, after - 1, rec.count - 1);
    set(Math.max(before / fps, one.frame / fps - BEFORE_GOAL), end / fps, AFTER_GOAL - (end - one.frame) / fps, "goal");
  }

  // Best plays: the whole play at the moment shown.
  function thisPlay() {
    const play = rec.plays[Math.max(0, rec.playAt(NV.player.t * rec.fps))];
    const goal = rec.goals.some((one) => one.frame === play.to);
    set(play.from / rec.fps, play.to / rec.fps, goal ? AFTER_GOAL : 0, "goal");
  }

  // Without goals: the play around the moment shown, from one kick-off (or cut) to the next.
  function play() {
    const at = NV.player.t * rec.fps;
    const from = rec.restarts.filter((f) => f <= at).pop() || 0;
    const to = (rec.restarts.find((f) => f > at) ?? rec.count) - 1;
    set(from / rec.fps, to / rec.fps, 0, "goal");
  }

  function set(from, to, hold, kind) {
    const end = NV.player.duration;
    from = NV.clamp(from, 0, Math.max(0, end - LIMITS.min));
    to = NV.clamp(to, from + LIMITS.min, Math.min(end, from + LIMITS.max));
    Object.assign(range, { from, to, hold, kind });
    show();
  }

  // Moves one end; the other follows when the two would cross or lie too far apart.
  function setEnd(which, t) {
    let { from, to } = range;
    if (which === "from") {
      from = Math.min(t, NV.player.duration - LIMITS.min);
      to = NV.clamp(to, from + LIMITS.min, from + LIMITS.max);
    } else {
      to = Math.max(t, LIMITS.min);
      from = NV.clamp(from, to - LIMITS.max, to - LIMITS.min);
    }
    set(from, to, 0, "own");
  }

  // ---------- the panel and the timeline's two ends ----------

  function build() {
    rec = NV.rec;
    const tools = NV.host && NV.host.querySelector("[data-nv=top] .nv-tools");
    if (!tools) return;
    el.open = button("nv-tool", "", "Make a video file of a few seconds of this game, to post", api.toggle);
    el.open.dataset.nv = "clipButton";
    el.open.dataset.key = "C";
    el.open.setAttribute("aria-label", "Save clip");
    el.open.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="6" width="18" height="12"/>' +
      '<path d="M3 10h18M8 6l-2 4M14 6l-2 4M20 6l-2 4"/></svg><span class="nv-tool-label">Save clip</span>';
    tools.prepend(el.open);

    el.panel = make("div", "nv-clip nv-hides");
    el.panel.dataset.nv = "clip";
    el.panel.setAttribute("role", "dialog");
    el.panel.setAttribute("aria-label", "Save a clip");
    el.panel.hidden = true;
    const head = make("div", "nv-camset-head");
    head.append(make("div", "nv-menu-title", "Save a clip"), button("nv-tool", "Close", "", () => open(false)));
    const seg = (key, items) => {
      const row = make("div", "nv-seg nv-clip-seg");
      row.setAttribute("role", "group");
      for (const [value, label, tip, fn] of items) {
        const one = button("", label, tip, fn);
        one.dataset[key] = value;
        row.append(one);
      }
      return row;
    };
    const pick = (key) => (event) => {
      choice[key] = event.currentTarget.dataset[key];
      NV.setPref("clip", { ...choice });
      show();
    };
    const kept = NV.prefs.clip || {};
    if (SHAPES[kept.shape]) choice.shape = kept.shape;
    if (kept.size === "best" || kept.size === "small") choice.size = kept.size;
    el.kinds = seg("kind", [
      ["last", `Last ${LAST} s`, `The ${LAST} seconds before the moment shown`, lastSeconds],
      ["goal", "This goal", "The goal at or just before the moment shown", goal],
      ["own", "Choose", "Drag the two yellow ends on the timeline, or use the two buttons below", () => set(range.from, range.to, 0, "own")],
    ]);
    el.ends = make("div", "nv-clip-ends");
    el.ends.append(button("nv-tool", "Start here", "The clip starts at the moment shown", () => setEnd("from", NV.player.t)),
      button("nv-tool", "End here", "The clip ends at the moment shown", () => setEnd("to", NV.player.t)));
    el.shapes = seg("shape", [
      ["wide", "Wide", "1920 x 1080: YouTube, Discord, X", pick("shape")],
      ["tall", "Tall", "1080 x 1920: TikTok, Shorts, Reels", pick("shape")]]);
    el.sizes = seg("size", [
      ["small", "Small file", "Aims for under 10 MB, which Discord takes from everyone", pick("size")],
      ["best", "Best picture", "A bigger file, for YouTube and TikTok", pick("size")]]);
    el.note = make("div", "nv-camset-note");
    el.bar = make("div", "nv-clip-bar");
    el.bar.append(make("i"));
    el.say = make("div", "nv-camset-note nv-clip-say");
    el.say.setAttribute("role", "status");
    el.save = button("nv-big", "Save clip", "", save);
    el.stop = button("nv-tool", "Cancel", "", cancel);
    el.show = button("nv-tool", "Show the file", "", showFile);
    el.form = make("div", "nv-clip-form");
    el.form.append(head, el.kinds, el.ends, el.shapes, el.sizes, el.note, el.save);
    el.panel.append(el.form, el.bar, el.say, el.stop, el.show);
    NV.host.append(el.panel);
    el.bar.hidden = el.stop.hidden = el.show.hidden = true;

    const line = NV.host.querySelector("[data-nv=timeline]");
    el.span = make("div", "nv-clip-span");
    el.from = make("div", "nv-clip-edge");
    el.to = make("div", "nv-clip-edge");
    for (const which of ["from", "to"]) {
      const edge = el[which], on = (type, fn) => edge.addEventListener(type, fn, { signal: NV.ending.signal });
      on("pointerdown", (event) => {
        event.stopPropagation();
        edge.setPointerCapture(event.pointerId);
        drag = which;
        NV.player.playing = false;
      });
      on("pointermove", (event) => {
        if (drag !== which) return;
        event.stopPropagation();
        setEnd(which, NV.ui.timeAt(event.clientX));
        NV.player.seek(range[which]);
      });
      for (const type of ["pointerup", "pointercancel"]) on(type, () => (drag = ""));
    }
    line.append(el.span, el.from, el.to);
    el.span.hidden = el.from.hidden = el.to.hidden = true;
  }

  // Closes the panel; whether it was open.
  function close() {
    const was = isOpen() && !api.saving;
    if (was) open(false);
    return was;
  }

  function cancel() {
    cancelled = true;
  }

  // Whether a key pressed while a clip is made stays the page's own: Cancel answers to Enter and Space.
  function keepsKey(key) {
    return key === "Tab" || ((key === "Enter" || key === " ") && document.activeElement === el.stop);
  }

  function open(on) {
    if (!el.panel || api.saving) return;
    if (on) {
      NV.ui.toggleMenu(false);
      NV.ui.closeCamSettings();
      if (NV.practice.isOpen) NV.practice.toggle(false);
      if (NV.host.classList.contains("nv-hidden")) NV.ui.setHidden(false);
    }
    // The keyboard goes back to the viewer, not to the page, when the button it is on goes.
    if (!on && el.panel.contains(document.activeElement)) NV.host.focus({ preventScroll: true });
    el.panel.hidden = el.span.hidden = el.from.hidden = el.to.hidden = !on;
    el.open.setAttribute("aria-expanded", String(on));
    if (!on) return;
    say("");
    el.show.hidden = true;
    const goals = rec.goals.length > 0 && !rec.plays.length;
    el.kinds.children[1].textContent = goals ? "This goal" : "This play";
    if (!goals) el.kinds.children[1].dataset.tip = rec.plays.length ? "The play shown, from its start to its end" : "From the last kick-off to the next";
    if (rec.plays.length) thisPlay();
    else lastSeconds();
    encodable(SHAPES.wide.w, SHAPES.wide.h, RATES.best).then((config) => {
      const able = !!config || !!(NV.options.clip && NV.options.clip.film);
      el.save.disabled = !able;
      if (!able && !NV.stopped) say(cannot());
    });
  }

  const cannot = () => (NV.recData.film // the app's own small window
    ? "The part of Windows that shows NitroLearn (Edge WebView2) cannot make videos here; updating Windows usually cures " +
      "that. Or press Send… on a recorded game, open the page in Chrome or Edge, and save the clip there."
    : NV.options.clip
      ? "This window cannot make clips. Open the page of a recorded game in Chrome or Edge and save the clip there."
      : "This browser cannot make clips. Open the game's page in Chrome or Edge.");
  const say = (text) => (el.say.textContent = text);

  function show() {
    for (const [row, key, value] of [[el.kinds, "kind", range.kind], [el.shapes, "shape", choice.shape], [el.sizes, "size", choice.size]]) {
      for (const one of row.children) one.setAttribute("aria-pressed", String(one.dataset[key] === value));
    }
    const { w, h } = SHAPES[choice.shape], mb = (rate() * seconds()) / 8e6;
    const names = NV.ui.names, car = NV.cams.car, rides = NV.cams.mode === "ball" || NV.cams.mode === "car";
    const camera = { broadcast: "Broadcast", ball: "Ball cam", car: "Car cam", top: "Top", free: "Free" }[NV.cams.mode];
    const training = NV.options.clip && NV.options.clip.training && NV.options.clip.training();
    el.note.textContent = `${clock(range.from)} to ${clock(range.to)}, ${seconds().toFixed(1)} seconds. ${w} x ${h}, about ` +
      `${mb < 10 ? mb.toFixed(1) : Math.round(mb)} MB. Filmed with the camera you have on now: ${camera}${rides ? ` on ${names[car]}` : ""}.` +
      (range.hold > 0.05 ? " It ends on a still of the goal while the explosion plays." : "") +
      (training ? " A bot is training on this PC: it may be slower until the clip is made." : "");
  }

  // Once per drawn frame while the panel is open: the two ends on the timeline, and the camera's name.
  let seen = "";
  function update() {
    if (!el.panel || el.panel.hidden) return;
    const a = NV.ui.timeX(range.from), b = NV.ui.timeX(range.to);
    el.from.style.transform = `translateX(${a.toFixed(1)}px)`;
    el.to.style.transform = `translateX(${b.toFixed(1)}px)`;
    el.span.style.transform = `translateX(${a.toFixed(1)}px)`;
    el.span.style.width = `${Math.max(0, b - a).toFixed(1)}px`;
    const now = NV.cams.mode + NV.cams.car;
    if (now !== seen) show();
    seen = now;
  }

  // ---------- what is drawn onto a frame ----------

  // The page's logo as a picture, and the fonts, ready before the first frame.
  async function ready() {
    const sizes = ["italic 900 48px Archivo", "700 24px Archivo", "500 24px 'JetBrains Mono'"];
    await Promise.all(sizes.map((font) => document.fonts.load(font).catch(() => null)));
    const svg = NV.host.querySelector("[data-nv=logo] svg");
    if (markPicture || !svg) return;
    const picture = new Image(96, 96);
    picture.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(svg))}`;
    markPicture = await picture.decode().then(() => picture, () => null);
  }

  const v = new THREE.Vector3();
  function decorate(ctx, width, height, world) {
    const tall = height > width, paint = NV.ui.paint;
    // Laid out for the full-size shapes.
    const k = width / (tall ? 1080 : 1920), w = width / k, h = height / k;
    ctx.setTransform(k, 0, 0, k, 0, 0);
    ctx.textBaseline = "middle";
    ctx.fontStretch = "normal";
    // A block that leans forward, as the page's do.
    const block = (x, y, bw, bh, fill) => {
      const lean = bh * 0.09;
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.moveTo(x + lean, y);
      ctx.lineTo(x + bw + lean, y);
      ctx.lineTo(x + bw - lean, y + bh);
      ctx.lineTo(x - lean, y + bh);
      ctx.fill();
    };
    // The names over the cars, when the page shows them (View, Name tags).
    if (NV.ui.options.tags) {
      ctx.font = "700 24px Archivo";
      ctx.textAlign = "center";
      for (const car of world.cars) {
        if (car.demoed) continue;
        v.copy(car.pos);
        v.y += 0.6;
        v.applyMatrix4(NV.camera.matrixWorldInverse);
        if (v.z > -NV.camera.near) continue;
        v.applyMatrix4(NV.camera.projectionMatrix);
        const x = (v.x * 0.5 + 0.5) * w, y = (0.5 - v.y * 0.5) * h;
        if (x < -120 || x > w + 120 || y < 0 || y > h + 80) continue;
        const name = NV.ui.names[car.index].toUpperCase(), wide = ctx.measureText(name).width + 28;
        block(x - wide / 2, y - 56, wide, 38, "rgba(8,10,13,0.86)");
        ctx.fillStyle = "rgba(248,249,250,0.25)";
        ctx.fillRect(x - wide / 2 + 6, y - 23, wide - 12, 4);
        ctx.fillStyle = paint.team[car.team ? 1 : 0];
        ctx.fillRect(x - wide / 2 + 6, y - 23, ((wide - 12) * NV.clamp(car.boost, 0, 100)) / 100, 4);
        ctx.fillStyle = paint.chalk;
        ctx.fillText(name, x, y - 38);
      }
    }
    // The score at the top. A tall picture leaves the edges to the apps that show it: they cover them.
    const top = tall ? 150 : 28, middle = w / 2;
    block(middle - 236, top, 472, 76, "rgba(8,10,13,0.86)");
    for (const team of [0, 1]) {
      const side = team ? 1 : -1;
      block(middle + (team ? 8 : -96), top, 88, 76, paint.team[team]);
      ctx.textAlign = "center";
      ctx.fillStyle = "#080A0D";
      ctx.font = "italic 900 52px Archivo";
      ctx.fillText(String(world.score[team]), middle + side * 52, top + 41);
      ctx.fillStyle = paint.chalk;
      ctx.font = "700 24px Archivo";
      ctx.fillText((rec.names ? rec.names[team] : NV.TEAMS[team].name).toUpperCase(), middle + side * 165, top + 40, 128);
    }
    // NitroLearn's mark.
    const x = tall ? middle - 118 : w - 268, y = tall ? top + 92 : h - 76;
    ctx.globalAlpha = 0.9;
    if (markPicture) ctx.drawImage(markPicture, x, y, 44, 44);
    ctx.textAlign = "left";
    ctx.fillStyle = paint.chalk;
    ctx.shadowColor = "rgba(0,0,0,0.7)";
    ctx.shadowBlur = 8;
    ctx.font = "italic 900 30px Archivo";
    ctx.fillText("NitroLearn", x + 56, y + 24);
    // Whose game this is, and the play's name when it is one of the best.
    const play = rec.plays[rec.playAt(world.frame)], lines = [play && play.name, rec.shownTitle].filter(Boolean);
    ctx.textAlign = tall ? "center" : "left";
    lines.reverse().forEach((line, n) => {
      const best = play && n === lines.length - 1;
      ctx.font = best ? "italic 900 40px Archivo" : "700 26px Archivo";
      if (tall) ctx.fillText(line, middle, h - 330 - n * 50, w - 120);
      else ctx.fillText(line, 40, h - 52 - n * 46, w - 420);
    });
    ctx.shadowBlur = 0;
    ctx.globalAlpha = 1;
    ctx.resetTransform();
  }

  // ---------- filming ----------

  // The encoder settings this browser takes for a w x h picture, or null: it cannot film frame by frame.
  async function encodable(w, h, bitrate) {
    if (typeof VideoEncoder !== "function") return null;
    for (const how of ["no-preference", "prefer-software"]) {
      for (const codec of CODECS) {
        const config = { codec, width: w, height: h, framerate: FPS, bitrate, bitrateMode: "variable",
          latencyMode: "quality", hardwareAcceleration: how, avc: { format: "annexb" } };
        try {
          if ((await VideoEncoder.isConfigSupported(config)).supported) return config;
        } catch {
          // This browser does not know the codec's name: the next one.
        }
      }
    }
    return null;
  }

  // Films `stretch` ({ from, to, hold } in seconds) at w x h: `each(canvas, n)` takes every finished picture.
  // The page's own drawing rests meanwhile and starts again where it was.
  async function film(stretch, w, h, each, onDone) {
    const player = NV.player, was = { t: player.t, playing: player.playing, live: player.atLive };
    const board = make("canvas");
    board.width = w;
    board.height = h;
    const ctx = board.getContext("2d", { alpha: false });
    // Lets the page breathe (its Cancel button, a live game's frames) without a timer: a tab behind others gets
    // a timer once a second only. Closed at the end, or it would keep a closed viewer in memory.
    const channel = new MessageChannel();
    const breathe = () => new Promise((done) => {
      channel.port1.onmessage = done;
      channel.port2.postMessage(0);
    });
    await ready();
    api.busy = true;
    NV.host.classList.add("nv-filming");
    const controls = NV.host.querySelector("[data-nv=ui]");
    controls.inert = true; // the camera of a clip stays as it was when it began
    try {
      NV.post.hold(w, h);
      NV.camera.aspect = w / h;
      NV.camera.updateProjectionMatrix();
      NV.cams.picture(w, h, h > w ? 300 : 120);
      const total = Math.max(1, Math.round((stretch.to - stretch.from + stretch.hold) * FPS)), dt = 1 / FPS;
      // A hair past the last frame, or rounding could stop just short of a goal there and lose its explosion.
      const end = stretch.to + 0.01 / rec.fps;
      const warm = Math.min(Math.round(WARM * FPS), Math.floor(stretch.from * FPS));
      player.cursor = Math.floor((stretch.from - warm * dt) * rec.fps);
      NV.emit("seek");
      for (let n = -warm; n < 0; n++) NV.step(stretch.from + n * dt, dt, dt);
      for (let n = 0; n < total && !gaveUp(); n++) {
        const world = NV.step(Math.min(end, stretch.from + n * dt), dt, dt);
        NV.ui.updateLines(world, h / 1.6);
        NV.post.render(NV.scene, NV.camera, dt);
        if (NV.post.lost) throw new Error("the graphics card stopped answering; try again");
        ctx.drawImage(NV.renderer.domElement, 0, 0); // in the same task as the drawing, or it may be empty
        decorate(ctx, w, h, world);
        await each(board, n);
        onDone((n + 1) / total);
        await breathe();
      }
    } finally {
      channel.port1.close();
      api.busy = false;
      if (!NV.stopped) {
        NV.host.classList.remove("nv-filming");
        controls.inert = false;
        NV.post.letGo();
        NV.fit();
        player.seek(was.t);
        player.playing = was.playing;
        if (was.live && rec.live) player.goLive(); // the live game may have ended meanwhile
      }
    }
  }

  // Frame by frame into an MP4 file; returns its parts, or null when it was given up.
  async function encode(stretch, w, h, config, onDone) {
    const out = NV.mp4.writer({ width: w, height: h, fps: FPS });
    let failed = null, awake = null;
    const encoder = new VideoEncoder({
      output(chunk, note) {
        const data = new Uint8Array(chunk.byteLength);
        chunk.copyTo(data);
        out.add(data, chunk.type === "key", chunk.timestamp, note && note.decoderConfig && note.decoderConfig.colorSpace);
        if (awake) awake();
      },
      error(error) {
        failed = error;
        if (awake) awake();
      },
    });
    encoder.configure(config);
    try {
      await film(stretch, w, h, async (board, n) => {
        const frame = new VideoFrame(board, { timestamp: Math.round((n * 1e6) / FPS), duration: Math.round(1e6 / FPS) });
        try {
          encoder.encode(frame, { keyFrame: n % (2 * FPS) === 0 });
        } finally {
          frame.close();
        }
        while (encoder.encodeQueueSize > 6 && !failed && !gaveUp()) {
          await new Promise((done) => {
            awake = done;
            setTimeout(done, 200);
          });
        }
        if (failed) throw failed;
      }, onDone);
      if (!gaveUp()) await encoder.flush();
      if (gaveUp()) return null;
      if (failed) throw failed;
    } finally {
      if (encoder.state !== "closed") encoder.close();
    }
    const total = Math.max(1, Math.round((stretch.to - stretch.from + stretch.hold) * FPS));
    if (out.count !== total) throw new Error(`the video encoder kept ${out.count} of ${total} pictures`);
    return out.file();
  }

  // ---------- filming in another window ----------

  // Everything a window with an encoder needs to film `stretch`: the game's page data with only its frames (and
  // those the clip's trails begin in), and how to film it.
  function job(stretch, w, h, bitrate) {
    const first = Math.max(0, Math.floor((stretch.from - WARM) * rec.fps) - 1);
    const last = Math.min(rec.count, Math.ceil(stretch.to * rec.fps) + 2);
    const cut = rec.raw.slice(first * rec.width, last * rec.width), bytes = new Uint8Array(cut.buffer);
    let text = "";
    for (let at = 0; at < bytes.length; at += 32766) text += String.fromCharCode(...bytes.subarray(at, at + 32766));
    const data = NV.recData, shift = first / rec.fps;
    return { title: rec.title, format: data.format, fps: rec.fps, head: data.head, car: data.car, cars: data.cars, scales: data.scales,
      packing: "", frames: btoa(text), pads: data.pads, decisions: [], names: rec.names, decisionsPerSecond: rec.decisionsPerSecond,
      plays: rec.plays.map((play) => ({ ...play, from: play.from - first, to: play.to - first })),
      film: { from: stretch.from - shift, to: stretch.to - shift, hold: stretch.hold, w, h, bitrate,
        prefs: { ...NV.prefs, quality: NV.q.tier }, tags: NV.ui.options.tags, camera: NV.cams.still() } };
  }

  // The other window's side: films what `job` made and returns the video, or null when it was given up.
  async function filmed(what, progress) {
    NV.cams.still(what.camera);
    NV.ui.options.tags = what.tags;
    cancelled = false;
    return video({ from: what.from, to: what.to, hold: what.hold }, what.w, what.h, what.bitrate, (k) => {
      if (progress(k) === false) cancelled = true;
    });
  }

  async function video(stretch, w, h, bitrate, progress) {
    const config = await encodable(w, h, bitrate);
    if (!config) throw new Error(cannot());
    let parts;
    try {
      parts = await encode(stretch, w, h, config, progress);
    } catch (error) {
      if (NV.stopped || config.hardwareAcceleration === "prefer-software") throw error;
      // The graphics card's encoder failed (busy, or a driver's fault): once more on the processor.
      parts = await encode(stretch, w, h, { ...config, codec: CODECS[2], hardwareAcceleration: "prefer-software" }, progress);
    }
    return parts && new Blob(parts, { type: "video/mp4" });
  }

  // ---------- saving ----------

  const title = () => (rec.shownTitle.replace(/, (?=[\d.]+[BMk]? steps$)/, " ") || "game").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40) || "game";

  // Letters for bytes: what a host window's bridge can carry.
  function base64(blob) {
    return new Promise((done, fail) => {
      const reader = new FileReader();
      reader.onload = () => done(String(reader.result).split(",")[1] || "");
      reader.onerror = () => fail(reader.error);
      reader.readAsDataURL(blob);
    });
  }

  const checked = (answer) => {
    if (answer && answer.error) throw new Error(answer.error);
    return answer || {};
  };

  async function showFile() {
    try {
      checked(await NV.options.clip.show(saved));
    } catch (error) {
      say((error && error.message) || String(error));
    }
  }

  async function save() {
    if (api.saving || !isOpen()) return;
    const stretch = { ...range }, { w, h } = SHAPES[choice.shape], bitrate = Math.round(rate()), host = NV.options.clip;
    const stamp = new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");
    const name = `${title()}-${stamp}.mp4`;
    let id = null, away = false;
    const progress = (k) => {
      el.bar.firstChild.style.width = `${Math.round(k * 100)}%`;
      say(`Making your clip: ${Math.round(k * 100)}%`);
    };
    cancelled = false;
    api.saving = true;
    el.form.inert = el.show.hidden = true;
    el.bar.hidden = el.stop.hidden = false;
    // Started from the keyboard, Cancel is the next thing the keyboard reaches.
    el.stop.focus({ preventScroll: true });
    try {
      const config = await encodable(w, h, bitrate);
      if (!config && !(host && host.film)) return say(cannot());
      if (host) {
        const chosen = checked(await host.open(name));
        if (chosen.cancelled) return say("");
        id = chosen.id;
      }
      if (!config) {
        // This page has no encoder: a small window of its own films it, and this game goes on meanwhile.
        const film = host.film(id, job(stretch, w, h, bitrate));
        away = true;
        id = null; // the clip is that window's now, also when this game is closed
        say("Your clip is being made in a small window of its own. You can go on watching, or close this game.");
        api.saving = el.form.inert = false;
        el.bar.hidden = el.stop.hidden = true;
        const done = checked(await film);
        if (NV.stopped || api.saving) return;
        if (done.cancelled) return say("Cancelled. Nothing was saved.");
        saved = done.id;
        el.show.hidden = false;
        return say(`Saved: ${done.saved}`);
      }
      progress(0);
      const blob = await video(stretch, w, h, bitrate, progress);
      if (host) {
        for (let at = 0; blob && at < blob.size && !gaveUp(); at += PIECE) checked(await host.write(id, await base64(blob.slice(at, at + PIECE))));
      }
      if (gaveUp()) return say("Cancelled. Nothing was saved.");
      const size = `${(blob.size / 1e6).toFixed(1)} MB`;
      if (host) {
        const done = checked(await host.close(id, true));
        saved = id;
        id = null;
        el.show.hidden = false;
        return say(`Saved: ${done.saved} (${size})`);
      }
      const link = make("a");
      link.href = URL.createObjectURL(blob);
      link.download = name;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
      say(`Saved as ${name} (${size}), in your downloads.`);
    } catch (error) {
      say(`The clip was not saved: ${(error && error.message) || error}`);
    } finally {
      if (id) Promise.resolve(host.close(id, false)).catch(() => null); // the window itself may be going
      if (away) return; // the panel was given back long ago, and may be making the next clip
      const focused = document.activeElement === el.stop;
      api.saving = el.form.inert = false;
      el.bar.hidden = el.stop.hidden = true;
      if (focused) el.save.focus({ preventScroll: true });
    }
  }

  return api;
})();
