"""Rocket League's custom training packs as practice starts: each shot of a pack becomes a moment a
`snapshots` start begins games from.

A pack is read from the file the game keeps on this PC for every pack opened or favourited
(`Documents\\My Games\\Rocket League\\TAGame\\Training`, .Tem), found by its code. A code that is not here can
be looked up in the list of packs that comes with rlgym-tools (Apache-2.0, fetched only when asked for).
How a .Tem file is laid out is known from rlgym-tools (Apache-2.0) and RocketRP (MIT); see CREDITS.md.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import functools
import gzip
import hashlib
import io
import json
import math
import re
import struct
import tarfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from nitro import replays
from nitro.runs import RunFolder

if TYPE_CHECKING:
    import numpy as np

STEM = "training_pack_"  # of the moments' file in the bot's folder, then the pack's code
LIST = "known_training_packs.jsonl.gz"
LIST_URL = (
    "https://files.pythonhosted.org/packages/06/aa/"
    "1330f59c3231a6142a99967715b8e89fc100877ac5f67b0048b635677451/rlgym_tools-2.6.5.tar.gz"
)
LIST_SHA256 = "e402f05e2c2329d1938f5cd87377f7f3cad82e7c12cdb69dec0619d966b2790d"
LIST_SIZE = 11_020_068
_IN_LIST = "training_pack_states.jsonl.gz"
_KEY = bytes.fromhex("d78c324a9442943c6d65ce9881854c416899220cc7a14640939b963c932a6faf")
_LARGEST = 16 << 20
_FLOOR = 45.0  # a car placed lower than this, wheels down, stands on the floor
_REST = 17.0
_BALL = 93.15  # the ball's centre when it lies on the floor

Opener = Callable[[urllib.request.Request, float], IO[bytes]]


class PackError(ValueError):
    """A pack cannot be used; the message says why in plain English."""


@dataclasses.dataclass(frozen=True)
class Shot:
    ball: tuple[float, float, float]
    speed: tuple[float, float, float]  # the ball's
    car: tuple[float, float, float]
    turn: tuple[float, float, float]  # the car's pitch, yaw and roll, in radians


@dataclasses.dataclass(frozen=True)
class Pack:
    code: str
    title: str
    kind: str  # "Striker", "Goalie" or ""
    shots: tuple[Shot, ...]

    def view(self) -> dict[str, Any]:
        return {"code": self.code, "title": self.title, "kind": self.kind, "shots": len(self.shots)}


def code_of(text: str) -> str:
    """A pack's code as the game writes it, from what somebody typed or pasted."""
    letters = re.sub(r"[^0-9A-Za-z]", "", text or "").upper()
    if not re.fullmatch(r"[0-9A-F]{16}", letters):
        raise PackError("A pack code has 16 letters and digits, such as A503-264C-A7EB-E282")
    return "-".join(letters[i : i + 4] for i in range(0, 16, 4))


# ---------- the game's file ----------


@functools.cache
def _tables() -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """AES's inverse S-box, its S-box, and the products with 9, 11, 13 and 14."""
    import numpy as np  # here: the dashboard shows starts without it

    def times(a: int, b: int) -> int:
        out = 0
        while b:
            if b & 1:
                out ^= a
            a = (a << 1) ^ (0x11B if a & 0x80 else 0)
            b >>= 1
        return out

    box = np.zeros(256, dtype=np.uint8)
    for value in range(256):
        inverse = next((x for x in range(256) if times(value, x) == 1), 0)
        out = 0x63
        for turn in range(5):
            out ^= ((inverse << turn) | (inverse >> (8 - turn))) & 0xFF
        box[value] = out
    back = np.zeros(256, dtype=np.uint8)
    back[box] = np.arange(256, dtype=np.uint8)
    return back, box, [np.array([times(a, by) for a in range(256)], dtype=np.uint8) for by in (9, 11, 13, 14)]


def decrypt(data: bytes, key: bytes = _KEY) -> bytes:
    """`data` (whole blocks) through AES-256 in ECB mode, backwards. For small files: a pack is under 1 MB."""
    import numpy as np  # here: the dashboard shows starts without it

    back, box, (by9, by11, by13, by14) = _tables()
    words = [list(key[i : i + 4]) for i in range(0, 32, 4)]
    power = 1
    for i in range(8, 60):
        word = list(words[-1])
        if i % 8 == 0:
            word = [int(box[b]) for b in (word[1], word[2], word[3], word[0])]
            word[0] ^= power
            power <<= 1
        elif i % 8 == 4:
            word = [int(box[b]) for b in word]
        words.append([a ^ b for a, b in zip(words[i - 8], word, strict=True)])
    keys = np.array(words, dtype=np.uint8).reshape(15, 16)
    # Byte r + 4 c of a block moves right by r columns when the rows are shifted back.
    shifted = np.array([(r + 4 * ((c - r) % 4)) for c in range(4) for r in range(4)])
    state = np.frombuffer(data, dtype=np.uint8).reshape(-1, 16) ^ keys[14]
    for turn in range(13, -1, -1):
        state = back[state[:, shifted]] ^ keys[turn]
        if turn:
            a, b, c, d = (state[:, i::4] for i in range(4))
            mixed = np.empty_like(state)
            mixed[:, 0::4] = by14[a] ^ by11[b] ^ by13[c] ^ by9[d]
            mixed[:, 1::4] = by9[a] ^ by14[b] ^ by11[c] ^ by13[d]
            mixed[:, 2::4] = by13[a] ^ by9[b] ^ by14[c] ^ by11[d]
            mixed[:, 3::4] = by11[a] ^ by13[b] ^ by9[c] ^ by14[d]
            state = mixed
    return bytes(state.tobytes())


def _text(data: bytes, at: int) -> tuple[str, int]:
    """The text at `at` (its length first, negative when it is in 16-bit letters) and where it ends."""
    (length,) = struct.unpack_from("<i", data, at)
    at += 4
    size = length if length >= 0 else -2 * length
    if size > 4096 or at + size > len(data):
        raise PackError("a text in the file is longer than the file")
    raw = data[at : at + size]
    return raw.decode("latin-1" if length >= 0 else "utf-16-le", "replace").rstrip("\0"), at + size


def _property(data: bytes, name: str) -> str:
    """The first text or choice called `name`; "" without one."""
    mark = struct.pack("<i", len(name) + 1) + name.encode() + b"\0"
    at = data.find(mark)
    while at >= 0:
        with contextlib.suppress(PackError, struct.error):
            kind, after = _text(data, at + len(mark))
            after += 8  # its size and its place in a list
            if kind in ("StrProperty", "NameProperty"):
                return _text(data, after)[0].strip()
            if kind == "ByteProperty":
                return _text(data, _text(data, after)[1])[0].strip()
        at = data.find(mark, at + 1)
    return ""


def _angle(value: Any) -> float:
    return float(value or 0) / 65536 * 2 * math.pi


def _shots(data: bytes) -> Iterator[Shot]:
    """The shots of a decrypted pack: each begins with its time limit and holds its ball and car as JSON."""
    for block in data.split(b"TimeLimit\0")[1:]:
        ball = car = None
        for found in re.findall(rb"\{[^{}]+\}", block):
            try:
                thing = json.loads(found.decode("latin-1"))
            except ValueError:
                continue
            what = str(thing.get("ObjectArchetype", ""))
            if "Ball" in what:
                ball = thing
            elif "SpawnPoint" in what:
                car = thing
        if ball is None or car is None:
            continue
        speed = float(ball.get("VelocityStartSpeed", 0))
        up, around = _angle(ball.get("VelocityStartRotationP")), _angle(ball.get("VelocityStartRotationY"))
        yield Shot(
            tuple(float(ball.get(f"StartLocation{a}", 0)) for a in "XYZ"),  # type: ignore[arg-type]
            (
                speed * math.cos(up) * math.cos(around),
                speed * math.cos(up) * math.sin(around),
                speed * math.sin(up),
            ),
            tuple(float(car.get(f"Location{a}", 0)) for a in "XYZ"),  # type: ignore[arg-type]
            tuple(_angle(car.get(f"Rotation{a}")) for a in "PYR"),  # type: ignore[arg-type]
        )


def read(file: Path) -> Pack:
    """The pack in the game's `file` (.Tem)."""
    try:
        if file.stat().st_size > _LARGEST:
            raise PackError(f"{file.name} is too large to be a training pack")
        raw = file.read_bytes()
    except OSError as err:
        raise PackError(f"{file.name} cannot be read: {err.strerror or 'it is gone'}") from None
    size = struct.unpack_from("<I", raw)[0] if len(raw) >= 8 else 0
    if not size or size % 16 or 8 + size > len(raw):
        raise PackError(f"{file.name} is not a training pack of Rocket League")
    data = decrypt(raw[8 : 8 + size])
    shots = tuple(_shots(data))
    if not shots:
        raise PackError(f"{file.name} holds no shot NitroLearn can read")
    try:
        code = code_of(_property(data, "Code"))
    except PackError:  # a pack of one's own that was never published has none
        code = "-".join(re.findall("....", hashlib.sha256(raw).hexdigest()[:16].upper()))
    kind = _property(data, "Type").removeprefix("Training_")
    return Pack(code, _property(data, "TM_Name"), kind if kind in ("Striker", "Goalie") else "", shots)


def files_here() -> list[Path]:
    """The game's pack files on this PC, newest first."""
    base = replays.documents() / "My Games" / "Rocket League" / "TAGame"
    found = [f for f in base.glob("Training*/**/*") if f.suffix.lower() == ".tem" and f.is_file()]
    return sorted(found, key=lambda f: f.stat().st_mtime, reverse=True)


def here(most: int = 200) -> list[Pack]:
    """The packs the game keeps on this PC, newest first, each once."""
    found: dict[str, Pack] = {}
    for file in files_here()[:most]:
        with contextlib.suppress(PackError):
            pack = read(file)
            found.setdefault(pack.code, pack)
    return list(found.values())


# ---------- the list of known packs ----------


def _open(request: urllib.request.Request, seconds: float) -> IO[bytes]:
    answer: IO[bytes] = urllib.request.urlopen(request, timeout=seconds)
    return answer


def fetch_list(keep: Path, opener: Opener = _open) -> None:
    """Downloads the list of known packs (11 MB, of which 0.4 MB is kept in the folder `keep`)."""
    try:
        with opener(urllib.request.Request(LIST_URL, headers={"User-Agent": "NitroLearn"}), 30) as answer:
            data = answer.read(LIST_SIZE + 1)
    except (urllib.error.URLError, OSError) as err:
        raise PackError(
            "The list of packs could not be fetched. Check that this PC is on the internet, or open the pack "
            "once in Rocket League and try again"
        ) from err
    if hashlib.sha256(data).hexdigest() != LIST_SHA256:
        raise PackError("The list of packs did not arrive whole. Try again")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        inside = next(m for m in archive if m.name.endswith("/" + _IN_LIST))
        found = archive.extractfile(inside)
        assert found is not None
        text = found.read()
    keep.mkdir(parents=True, exist_ok=True)
    partial = keep / (LIST + ".part")
    partial.write_bytes(text)
    partial.replace(keep / LIST)


def listed(keep: Path, code: str) -> Pack | None:
    """The pack `code` of the list kept in `keep`; None without it."""
    try:
        with gzip.open(keep / LIST, "rt", encoding="utf-8") as lines:
            for line in lines:
                pack = json.loads(line)
                about = pack["metadata"]
                if about["code"] == code:
                    return Pack(
                        code,
                        "" if about["title"] in ("Unknown", "ETrainingType") else about["title"].strip(),
                        about["type"] if about["type"] in ("Striker", "Goalie") else "",
                        tuple(
                            Shot(
                                tuple(shot["ball"]["position"]),
                                tuple(shot["ball"]["linear_velocity"]),
                                tuple(shot["car"]["position"]),
                                tuple(shot["car"]["euler_angles"]),
                            )
                            for shot in pack["shots"]
                        ),
                    )
    except (OSError, ValueError, KeyError, EOFError):
        return None
    return None


def find(code: str, keep: Path) -> Pack | None:
    """The pack `code`, from the game's folder or the kept list; None when neither has it."""
    return next((pack for pack in here() if pack.code == code), None) or listed(keep, code)


# ---------- the bot's starts ----------


def _axes(pitch: float, yaw: float, roll: float) -> list[float]:
    """The car's forward, right and up directions."""
    cp, sp, cy, sy, cr, sr = (f(a) for a in (pitch, yaw, roll) for f in (math.cos, math.sin))
    forward = [cp * cy, cp * sy, sp]
    right = [cy * sp * sr - cr * sy, sy * sp * sr + cr * cy, -cp * sr]
    up = [-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr]
    return [*forward, *right, *up]


def moment(shot: Shot) -> list[float] | None:
    """`shot` as a car's moment (`recording.MOMENT_COLUMNS`), with a full tank as in the
    game's training; None when its ball is not on the field. Packs are played by Blue,
    which attacks +y here as there."""
    x, y, z = shot.ball
    if (
        abs(x) > 4005
        or abs(y) > 5029
        or not 0 < z < 1953
        or not all(map(math.isfinite, (*shot.speed, *shot.car)))
    ):
        return None
    axes = _axes(*shot.turn)
    stands = shot.car[2] < _FLOOR and axes[8] > 0.95
    car = [*shot.car[:2], _REST if stands else shot.car[2]]
    moves = [float(stands), *[0.0] * 12]  # onGround, then no jump and no flip
    return [*car, *[0.0] * 6, *axes, *moves, 100.0, x, y, max(z, _BALL), *shot.speed, 0.0, 0.0, 0.0]


def save(folder: RunFolder, pack: Pack) -> tuple[str, int]:
    """Writes `pack`'s shots as moments into the bot's folder; how its settings name the file, and how many
    shots it holds."""
    from nitro import practice  # here: it loads numpy

    moments = [values for shot in pack.shots if (values := moment(shot))]
    if not moments:
        raise PackError("None of this pack's shots begin on the field")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(practice.COLUMNS)
    for number, values in enumerate(moments, 1):
        writer.writerow(practice.moment_line(f"shot {number}", values))
    file = folder.root / f"{STEM}{pack.code}.csv"
    file.write_text(out.getvalue(), encoding="utf-8")
    return practice._settings_path(folder, file), len(moments)
