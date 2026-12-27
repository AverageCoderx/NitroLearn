"""Draws the arena behind a bot's big emblem (`dashboard/emblems/arena/`) with the app's own match viewer.

    python tools/draw_arena.py [--raw DIR] [--keep]

The scene is drawn a few times in headless Chromium (software graphics, so it runs anywhere) and packed:

    base.webp   the arena with its bot-coloured lights off: what stays the same for every bot
    tint.webp   how much of the bot's colour lies over it (its opacity)
    paint.webp  how much light falls on paint on the floor (its opacity; none where the ball stands in front)
    arena.json  the picture's size and how a point of an emblem (0..100) lands on it

--raw keeps the drawn PNGs in DIR; with --keep they are packed again without drawing. Everything in the
pictures comes from the viewer's own code (its shapes and patterns are computed; it has no image files) and
three.js. Needs numpy, Pillow, playwright and a Chromium it can start.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from nitro import viewer  # noqa: E402

OUT = ROOT / "python" / "nitro" / "dashboard" / "emblems" / "arena"
SIZE = (1344, 480)  # the packed picture: twice the home card's height
GRAPHICS = [
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
    "--no-proxy-server",
]

# Metres, the goal at z = 51.2.
SCENE: dict[str, Any] = {
    "w": SIZE[0] * 2,
    "h": SIZE[1] * 2,
    "fov": 34,
    "pos": [0.5, 17, -3],
    "at": [2.1, 0, 31.4],
    "ball": [-7.9, 1.4, 19.6],  # half as large again as in a match, so it reads on a card
    "turf": [0.017, 0.027, 0.031],
    "power": 9000,
}
# The emblem's middle on the floor, its width and depth there: about as deep as wide, so it lies as flat as
# the lines around it, and short of the penalty line (z = 36.2). It stands left of where those lines meet, so
# the perspective leaves the marks' lean on both their sides. Lying flat makes that lean steeper; `lean` (the
# far end slid sideways, in widths) takes the excess back.
FLOOR = {"x": 2.3, "z": 24.7, "wide": 15, "deep": 16, "lean": -0.18}

# Shafts of light, in picture heights: where one starts, 0.25 above the picture; where it is one height lower;
# its spread; its strength.
BEAMS = [(0.1, 0.75, 0.10, 0.34), (0.42, 0.72, 0.07, 0.22), (2.72, 2.05, 0.10, 0.34), (2.36, 2.1, 0.07, 0.22)]

PADS = [
    [0, 4240, 70, 0],
    [-1792, 4184, 70, 0],
    [1792, 4184, 70, 0],
    [-3072, 4096, 73, 1],
    [3072, 4096, 73, 1],
    [-940, 3308, 70, 0],
    [940, 3308, 70, 0],
    [-3584, 2484, 70, 0],
    [3584, 2484, 70, 0],
    [-3584, 0, 73, 1],
    [3584, 0, 73, 1],
]

DRAW = """async (o) => {
  const out = {}, V = (a) => new THREE.Vector3(...a);
  // `team`: the bot's lights on (white, tinted later) or off.
  const draw = (team, light) => {
    window.TURF = { value: new THREE.Color(...(light ? [0.42, 0.42, 0.42] : o.turf)) };
    window.MARKS = { value: light ? 0 : 1 };
    const NV = NV_MAKE(), canvas = document.createElement("canvas");
    for (const t of NV.TEAMS) t.color = team ? 0xa0a0a0 : 0x000000;
    NV.prefs = { quality: "ultra" }; NV.store = { load: () => ({}), save() {} };
    NV.renderer = NV.graphics(canvas); NV.renderer.outputColorSpace = THREE.SRGBColorSpace;
    const scene = NV.scene = new THREE.Scene();
    const cam = NV.camera = new THREE.PerspectiveCamera(o.fov, o.w / o.h, 0.5, 2500);
    cam.position.copy(V(o.pos)); cam.lookAt(V(o.at)); cam.updateMatrixWorld();
    NV.post.init(NV.renderer); NV.post.setQuality("ultra");
    NV.arena.build(scene, { meshes: null, pads: o.pads }); NV.ball.build(scene);
    NV.ball.object.layers.set(1); cam.layers.enable(1);  // not in the floor's mirror
    NV.post.resize(o.w, o.h);
    NV.post.vignette = 0;
    const l = NV.arena.lights;
    l.key.intensity = 0.55; l.rim.intensity = 0.25; l.fill.intensity = 0.3;
    const spot = (color, power, cone, soft, from, to, shadow) => {
      const s = new THREE.SpotLight(color, power, 0, cone, soft, 2);
      s.position.copy(V(from)); s.target.position.copy(V(to));
      if (shadow) {
        s.castShadow = true; s.shadow.mapSize.set(4096, 4096);
        Object.assign(s.shadow, { radius: 5, bias: -0.0002, normalBias: 0.03 });
      }
      scene.add(s, s.target);
    };
    // White light on the emblem; the bot's colour from behind the goal's end, fading toward the camera.
    spot(0xffffff, o.power, 0.3, 1, [-9, 38, 10], [2.6, 0, 25], true);
    spot(0xffffff, 1000, 0.055, 1, [3, 26, 6], o.ball, true);
    if (team) {
      spot(0xffffff, 20000, 0.46, 1, [-3, 34, 72], [-17, 0, 40]);
      spot(0xffffff, 33000, 0.46, 1, [7, 34, 72], [23, 0, 39]);
    }
    const quat = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.5, 2.6, 0.3));
    const ball = { pos: V(o.ball), vel: V([0, 0, 0]), quat, speed: 0 };
    const pads = o.pads.map((p) => ({ x: p[0], y: p[1], z: p[2], big: !!p[3], active: true, wait: 0 }));
    const world = { t: 3, ball, cars: [], pads };
    if (light) NV.q.reflections = false;
    const shot = () => {
      NV.arena.update(world, 0); NV.ball.update(world); NV.ball.ring.visible = false;
      NV.ball.shadow.visible = false; NV.ball.object.scale.setScalar(o.ball[1] / 0.9125);
      NV.post.render(scene, cam, 0.016); NV.post.render(scene, cam, 0.016);
      return canvas.toDataURL("image/png");
    };
    const picture = shot();
    if (light) {
      scene.traverse((m) => { if (m.isMesh && m !== NV.ball.object) m.visible = false; });
      scene.background = new THREE.Color(0);
      NV.ball.object.material = new THREE.MeshBasicMaterial({ color: 0xffffff });
      NV.post.bloomStrength = 0; NV.post.exposure = 4; out.ball = shot();
      const seen = new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
      out.camera = seen.elements;
    }
    NV.renderer.dispose();
    return picture;
  };
  out.off = draw(false, false); out.on = draw(true, false); out.light = draw(false, true);
  return out;
}"""


def script() -> str:
    """The viewer's script with a dark pitch, no mirrored goal on the emblem's place and a grey ball."""
    text = viewer.script()
    for old, new in (
        ("vec3(0.03, 0.135, 0.045)", "uTurf"),
        ("(0.86 + 0.2 * stripe)", "(0.86 + 0.1 * stripe * uMarks)"),
        ("lines * 0.92)", "lines * 0.92 * uMarks)"),
        (
            "uniform vec3 uBlue, uOrange;\n          #if USE_MIRROR",
            "uniform vec3 uBlue, uOrange, uTurf;\n          uniform float uMarks;\n          #if USE_MIRROR",
        ),
        (
            "const uniforms = {\n      uBlue",
            "const uniforms = { uTurf: window.TURF, uMarks: window.MARKS,\n      uBlue",
        ),
        ("outgoingLight += seen * (", "outgoingLight += seen * smoothstep(36.0, 45.0, vWorld.z) * ("),
        ("light: [233, 235, 239], dark: [30, 33, 40]", "light: [160, 164, 172], dark: [62, 66, 74]"),
    ):
        if text.count(old) != 1:
            raise SystemExit(f"The viewer changed: {old!r} is there {text.count(old)} times, expected once.")
        text = text.replace(old, new)
    return f"function NV_MAKE() {{\n{text}\nreturn NV;\n}}"


def draw(raw: Path, scene: dict[str, Any]) -> None:
    from playwright.sync_api import sync_playwright

    raw.mkdir(parents=True, exist_ok=True)
    wrong: list[str] = []
    with sync_playwright() as p:
        chromium = Path("/opt/pw-browsers/chromium")
        browser = p.chromium.launch(
            executable_path=str(chromium) if chromium.exists() else None, args=GRAPHICS
        )
        page = browser.new_page()
        page.on("pageerror", lambda err: wrong.append(str(err)))
        page.on("console", lambda m: wrong.append(m.text[:600]) if m.type == "error" else None)
        page.set_content("<body>")
        page.add_script_tag(content=viewer.three())
        page.add_script_tag(content=script())
        out = page.evaluate(DRAW, {**scene, "pads": PADS})
        browser.close()
    if wrong:
        raise SystemExit("\n".join(wrong))
    for name in ("off", "on", "light", "ball"):
        (raw / f"{name}.png").write_bytes(base64.b64decode(out[name].split(",")[1]))
    (raw / "camera.json").write_text(json.dumps(out["camera"]))


def step(x: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((x - low) / (high - low), 0, 1)
    smooth: np.ndarray = t * t * (3 - 2 * t)
    return smooth


def blurred(x: np.ndarray, radius: int) -> np.ndarray:
    """Three box blurs: near enough a soft round one."""
    for axis in (0, 1) * 3:
        pad = [(radius + 1, radius) if i == axis else (0, 0) for i in (0, 1)]
        sums = np.cumsum(np.pad(x, pad, "edge"), axis)
        n, wide = x.shape[axis], 2 * radius + 1
        x = (sums.take(range(wide, wide + n), axis) - sums.take(range(n), axis)) / wide
    return x


def beams() -> np.ndarray:
    """Shafts of light in the air, from lamps above the picture."""
    w, h = SIZE
    y, x = np.mgrid[0:h, 0:w].astype("float32") / h
    out = np.zeros((h, w), "float32")
    for from_x, to_x, spread, power in BEAMS:
        along, across = y + 0.25, x - from_x - (to_x - from_x) * (y + 0.25)
        out += power * np.exp(-((across / (0.03 + spread * along)) ** 2)) * np.exp(-1.5 * along)
    return out


def on_floor(camera: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Where on the floor (x, z in metres) each pixel looks; far outside it above the horizon."""
    m, (w, h) = np.array(camera).reshape(4, 4).T, SIZE
    back = np.linalg.inv(m[np.ix_([0, 1, 3], [0, 2, 3])])
    y, x = np.mgrid[0:h, 0:w] + 0.5
    at = np.stack([x / w * 2 - 1, 1 - y / h * 2, np.ones_like(x)], -1) @ back.T
    return at[..., 0] / at[..., 2], at[..., 1] / at[..., 2]


def floor_map(camera: list[float]) -> list[float]:
    """Emblem point (u, v in 0..100) -> picture point: x = (h0 u + h1 v + h2) / w,
    y = (h3 u + h4 v + h5) / w, w = h6 u + h7 v + 1. It is `camera` (column by column)
    with the emblem's place on the floor put in."""
    m, (w, h) = np.array(camera).reshape(4, 4).T, SIZE
    a, b, lean = FLOOR["wide"] / 100, FLOOR["deep"] / 100, FLOOR["lean"] * FLOOR["wide"] / 100
    # The camera looks along +z, so the right of the picture is -x.
    place = np.array(
        [
            [-a, lean, FLOOR["x"] + 50 * (a - lean)],
            [0, 0, 0.02],
            [0, -b, FLOOR["z"] + 50 * b],
            [0, 0, 1],
        ]
    )
    screen = np.array([[w / 2, 0, 0, w / 2], [0, -h / 2, 0, h / 2], [0, 0, 0, 1]])
    out = screen @ m @ place
    return [float(f"{x:.6g}") for x in (out / out[2, 2]).flatten()[:8]]


def pack(raw: Path, out: Path) -> None:
    def read(name: str) -> np.ndarray:
        picture = Image.open(raw / f"{name}.png").convert("RGB").resize(SIZE, Image.LANCZOS)
        numbers: np.ndarray = np.asarray(picture, dtype="float32") / 255
        return numbers

    off, on, light, ball = read("off"), read("on"), read("light").mean(2), read("ball").max(2)
    ball = np.clip(ball, 0, 1)
    camera = json.loads((raw / "camera.json").read_text())

    # The ball's shadow: near black where it touches the floor, soft and long away from the lamp.
    fx, fz = on_floor(camera)
    bx, size, bz = SCENE["ball"]
    touch = np.exp(-((((fx - bx) ** 2 + (fz - bz + 0.35) ** 2) / (1.05 * size) ** 2) ** 1.5))
    long = np.exp(-((((fx - bx + 1.1) / (1.75 * size)) ** 2 + ((fz - bz + 0.5) / (1.1 * size)) ** 2) ** 1.4))
    lit = 1 - np.clip(0.9 * touch + 0.7 * long, 0, 0.95) * (1 - ball)

    # What the bot's lights add: most of it as its colour, the brightest part white-hot, as light looks.
    team = np.clip((on - off).mean(2), 0, 1)
    team = (
        1.4 * team**1.45
        + 0.6 * blurred(np.clip(team - 0.45, 0, 1), 14)
        + 0.5 * blurred(np.clip(team - 0.45, 0, 1), 40)
        + beams()
    )
    # The boost pads' orange is held back: the bot's colour leads.
    warm = 0.65 * step(blurred(np.clip(off[..., 0] - off[..., 2], 0, 1), 4), 0.004, 0.05)[..., None]
    around = np.stack([blurred(np.minimum(off[..., i], 0.12), 20) for i in range(3)], -1)
    off = off + (np.minimum(off, around) - off) * warm
    # Less of it where the emblem lies, so the paint stands out; a little on the ball.
    y, x = np.mgrid[0 : SIZE[1], 0 : SIZE[0]] / SIZE[1]
    team *= 1 - 0.5 * np.exp(-((((x - 1.37) / 0.45) ** 2 + ((y - 0.7) / 0.22) ** 2) ** 1.5))
    team = np.clip(team * (1 - 0.5 * ball) + 0.7 * ball * off.mean(2), 0, 1)
    # Where the colour is faint it gives way to cool grey light: a dark yellow or lime wash looks like mud.
    tint = 0.95 * team * (0.45 + 0.55 * step(team, 0.05, 0.5))
    pale = (0.95 * team - tint)[..., None] * np.array([0.5, 0.56, 0.64])
    white = 0.55 * step(team, 0.65, 1.0)
    tint = np.clip(tint * (1 - white), 0, 0.92)
    grey = off.mean(2, keepdims=True)
    # The goal's net and the stands take some of the colour and lose their own.
    back = 0.5 * (1 - step(np.arange(SIZE[1]) / SIZE[1], 0.24, 0.32))[:, None]
    tint = np.clip(tint + 1.1 * back * grey[..., 0], 0, 0.92) * lit
    calm = 0.25 + 1.2 * back[..., None]
    off = (off * (1 - calm) + grey * calm) * (1 - back[..., None])
    base = (off + pale + white[..., None]) * lit[..., None]
    base = np.clip(base / np.maximum(1 - tint, 0.08)[..., None], 0, 1)

    # Light on paint: bright in the pool, dimmer away from it, with the mowing and the floor's grain in it.
    soft = blurred(light, 24)
    pool = np.exp(-(((fx - FLOOR["x"] - 1.5) / 7.5) ** 2 + ((fz - FLOOR["z"] - 1) / 8) ** 2))
    grain = light - blurred(light, 3)
    paint = np.clip(0.5 + 0.47 * pool + 0.4 * (light / np.maximum(soft, 0.02) - 1) + 1.1 * grain, 0, 0.97)
    paint *= lit * (1 - ball)

    out.mkdir(parents=True, exist_ok=True)
    save(out / "base.webp", Image.fromarray((base * 255 + 0.5).astype("uint8")), quality=84)
    opacity(out / "tint.webp", tint, quality=76)
    opacity(out / "paint.webp", paint, quality=70)
    (out / "arena.json").write_text(
        json.dumps({"width": SIZE[0], "height": SIZE[1], "floor": floor_map(camera)}) + "\n", encoding="utf-8"
    )
    for file in sorted(out.iterdir()):
        print(f"{file.name:12} {file.stat().st_size:7,} bytes")


def save(file: Path, picture: Image.Image, **options: Any) -> None:
    picture.save(file, "WEBP", method=6, **options)


def opacity(file: Path, values: np.ndarray, quality: int) -> None:
    """A picture of opacity, as brightness: far smaller than an alpha channel, and without its steps."""
    save(
        file,
        Image.fromarray((np.clip(values, 0, 1) * 255 + 0.5).astype("uint8")).convert("RGB"),
        quality=quality,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw", type=Path, help="keep the drawn PNGs here")
    parser.add_argument("--keep", action="store_true", help="pack the PNGs already in --raw, draw nothing")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.keep and not args.raw:
        parser.error("--keep needs --raw")
    with tempfile.TemporaryDirectory() as temp:
        raw = args.raw or Path(temp)
        if not args.keep:
            draw(raw, SCENE)
        pack(raw, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
