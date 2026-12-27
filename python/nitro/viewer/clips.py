"""Saving a clip the match viewer made, for a window that cannot download: the page asks for a file, the
person picks it in the system's own save window, and the page hands the clip over in pieces. Only the picked
file is written; nothing is there before the first piece, and the clip takes its name once it is whole."""

from __future__ import annotations

import base64
import contextlib
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import IO, Any

KIND = ".mp4"
MOST = 1024**3  # bytes one clip may have
_WRITING = threading.Lock()  # the page's calls and the window's closing come from different threads
_UNKNOWN = {"error": "that clip is not being saved"}


class ClipFiles:
    """Mixed into a window's bridge: every public method is callable from the page."""

    _window: Any = None
    _clips: dict[str, _Clip] | None = None  # being written
    _clips_saved: dict[str, Path] | None = None

    def clip_open(self, name: str) -> dict[str, Any]:
        """Asks where to save a clip called `name`: its `id` for the calls below, or `cancelled`."""
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        proposed = Path(str(name)).name
        if Path(proposed).suffix.lower() != KIND:
            return {"error": f"a clip is an {KIND} file"}
        videos = Path.home() / "Videos"
        chosen = self._window.create_file_dialog(
            webview.FileDialog.SAVE,
            directory=str(videos) if videos.is_dir() else "",
            save_filename=proposed,
            file_types=(f"MP4 video (*{KIND})",),
        )
        if not chosen:
            return {"cancelled": True}
        file = Path(chosen if isinstance(chosen, str) else chosen[0])
        if file.suffix.lower() != KIND:  # typed without its ending: nobody was asked about the full name
            file = free(file.with_name(file.name + KIND))
        if self._clips is None:
            self._clips, self._clips_saved = {}, {}
            self._window.events.closed += self._give_up_clips
        ident = uuid.uuid4().hex
        self._clips[ident] = _Clip(file)
        return {"id": ident, "file": str(file)}

    def clip_write(self, ident: str, piece: str) -> dict[str, Any]:
        """Adds the next piece (base64) of the clip. After an error the clip is given up."""
        clips = self._clips or {}
        with _WRITING:
            clip = clips.get(str(ident))
            if clip is None:
                return dict(_UNKNOWN)
            try:
                return {"bytes": clip.add(base64.b64decode(piece, validate=True))}
            except (OSError, ValueError) as err:
                del clips[str(ident)]
                clip.drop()
                return {"error": _why(err)}

    def clip_close(self, ident: str, keep: bool) -> dict[str, Any]:
        """The clip is whole (`keep`) or was given up."""
        with _WRITING:
            clip = (self._clips or {}).pop(str(ident), None)
            if clip is None or self._clips_saved is None:
                return dict(_UNKNOWN)
            try:
                if keep:
                    self._clips_saved[str(ident)] = saved = clip.finish()
                    return {"saved": str(saved)}
                clip.drop()
                return {"dropped": True}
            except OSError as err:
                clip.drop()
                return {"error": _why(err)}

    def clip_show(self, ident: str) -> dict[str, Any]:
        """Shows a saved clip in its folder."""
        file = (self._clips_saved or {}).get(str(ident))
        if file is None or not file.is_file():
            return {"error": "that clip is not there any more"}
        try:
            reveal(file)
        except OSError as err:
            return {"error": _why(err)}
        return {"shown": str(file)}

    def _give_up_clips(self) -> None:
        """The window closed: a clip that was still being written leaves nothing behind."""
        with _WRITING:
            for clip in (self._clips or {}).values():
                clip.drop()
            (self._clips or {}).clear()


class _Clip:
    def __init__(self, file: Path) -> None:
        self.file = file
        self.part: Path | None = None
        self.out: IO[bytes] | None = None
        self.size = 0

    def add(self, data: bytes) -> int:
        if self.out is None:
            part = free(self.file.with_name(f"{self.file.name}.part"))
            self.out = part.open("xb")
            self.part = part
        self.size += len(data)
        if self.size > MOST:
            raise ValueError("the clip is too big")
        self.out.write(data)
        return self.size

    def finish(self) -> Path:
        """Gives the whole clip its name; the next free one when a program holds the file it would replace."""
        if self.out is None or self.part is None:
            raise OSError("no part of the clip arrived")
        self.out.close()
        try:
            self.part.replace(self.file)
        except PermissionError:
            self.file = free(self.file)
            self.part.replace(self.file)
        self.out = self.part = None
        return self.file

    def drop(self) -> None:
        if self.out is not None:
            with contextlib.suppress(OSError):  # a full disk fails the last write once more
                self.out.close()
        if self.part is not None:
            self.part.unlink(missing_ok=True)
        self.out = self.part = None


def free(file: Path) -> Path:
    """`file`, or the first of "name (2).mp4", "name (3).mp4", ... that is not there yet."""
    at, found = 2, file
    while found.exists():
        found = file.with_name(f"{file.stem} ({at}){file.suffix}")
        at += 1
    return found


def _why(err: Exception) -> str:
    if isinstance(err, PermissionError):
        return "Writing there is not allowed. Pick another folder."
    return str(err) or type(err).__name__


def reveal(file: Path) -> None:
    """Opens the file's folder with the file picked out, where the system can do that."""
    if sys.platform == "win32":
        subprocess.Popen(["explorer", f"/select,{file}"])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(file)])
    else:
        subprocess.Popen(["xdg-open", str(file.parent)])
