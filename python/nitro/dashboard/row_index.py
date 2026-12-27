"""Where the rows of a long metrics.csv begin, kept between two starts of the dashboard: finding them reads
the whole file, seconds for one of a gigabyte. One file per bot beside the bots (`kept`); deleting it only
makes the next opening read the metrics again.

What was found counts for as much of the file as is still there: `MARKS` places spread over it, the 4 KB
before each compared (`valid_rows`). So a file that grew is read from where it was left, one cut back (a
resume, going back to a save) from the last place that still holds, and another file from its start. Not
noticed: a number changed by hand within a row, its length kept, away from every place; the charts then show
the older number until the file is cut or written anew."""

from __future__ import annotations

import json
import sys
import zlib
from array import array
from dataclasses import dataclass, field
from pathlib import Path

from nitro.dashboard import kept

FROM = 32 << 20  # bytes read in one go from which their rows are kept: under it, a tenth of a second or less
MARKS = 48
BLOCK = 4096
_MAGIC = b"NitroLearn rows 1\n"


@dataclass
class Rows:
    """The rows found up to byte `offset`. `marks`: (rows before it, its byte, the checksum of the block
    before it) of places spread over the file, the last one at `offset`. `thin`: the numbers of the rows of
    the charts spread over the run."""

    header: int = 0  # the header line's checksum
    offset: int = 0
    starts: array[int] = field(default_factory=lambda: array("q"))
    ends: array[int] = field(default_factory=lambda: array("q"))
    marks: list[tuple[int, int, int]] = field(default_factory=list)
    thin: dict[int, array[float]] = field(default_factory=dict)


def marks(file: Path, starts: array[int], offset: int) -> list[tuple[int, int, int]]:
    """The places of `Rows.marks` for the rows found in `file`; [] when it was cut meanwhile."""
    count = len(starts)
    rows = sorted({count * (i + 1) // MARKS for i in range(MARKS)} - {0})
    out = []
    with file.open("rb") as handle:
        for row in rows:
            at = starts[row] if row < count else offset
            handle.seek(max(0, at - BLOCK))
            block = handle.read(min(at, BLOCK))
            if len(block) != min(at, BLOCK):
                return []
            out.append((row, at, zlib.crc32(block)))
    return out


def valid_rows(file: Path, known: list[tuple[int, int, int]]) -> int:
    """How many of the rows the places `known` stand for are still in `file` as they were: those before the
    first place that differs."""
    rows = 0
    with file.open("rb") as handle:
        for row, at, checksum in known:
            handle.seek(max(0, at - BLOCK))
            block = handle.read(min(at, BLOCK))
            if len(block) != min(at, BLOCK) or zlib.crc32(block) != checksum:
                break
            rows = row
    return rows


def save(file: Path, rows: Rows, width: int) -> None:
    """Keeps `rows` of `file` (`width` cells each)."""
    place = kept.place(file.parent, "rows")
    if place is None or not rows.marks:
        return
    parts = [rows.starts.tobytes(), rows.ends.tobytes()]
    parts += [rows.thin[row].tobytes() for row in sorted(rows.thin)]
    checksum = 0
    for part in parts:
        checksum = zlib.crc32(part, checksum)
    head = {
        "order": sys.byteorder,
        "header": rows.header,
        "offset": rows.offset,
        "count": len(rows.starts),
        "width": width,
        "marks": rows.marks,
        "thin": sorted(rows.thin),
        "checksum": checksum,
    }
    kept.write(place, [_MAGIC, json.dumps(head).encode(), b"\n", *parts])


def load(file: Path, header: int, width: int) -> Rows | None:
    """What was kept for `file` whose header line has the checksum `header` and `width` cells; None without
    any, or when it is damaged or of another file."""
    place = kept.place(file.parent, "rows")
    if place is None:
        return None
    try:
        data = place.read_bytes()
        start = data.index(b"\n", len(_MAGIC)) + 1
        if not data.startswith(_MAGIC):
            return None
        head = json.loads(data[len(_MAGIC) : start])
        body = memoryview(data)[start:]
        count, thin_rows = head["count"], head["thin"]
        if (
            (head["order"], head["header"], head["width"]) != (sys.byteorder, header, width)
            or len(body) != 16 * count + 8 * width * len(thin_rows)
            or zlib.crc32(body) != head["checksum"]
        ):
            return None
        found = Rows(header, head["offset"])
        found.starts.frombytes(body[: 8 * count])
        found.ends.frombytes(body[8 * count : 16 * count])
        numbers = array("d")
        numbers.frombytes(body[16 * count :])
        found.thin = {row: numbers[i * width : (i + 1) * width] for i, row in enumerate(thin_rows)}
        found.marks = [(row, at, checksum) for row, at, checksum in head["marks"]]
        return found
    except (OSError, ValueError, KeyError, TypeError):
        return None
