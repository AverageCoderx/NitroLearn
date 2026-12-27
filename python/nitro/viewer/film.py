"""Filming a clip in a small window of its own.

A browser gives its video encoder only to a page opened from a file, and the dashboard's page is handed to its
window as text. So its viewer passes the stretch to film to a second window, which opens a page from a file,
films, and hands the video over through the bridge (`clips.ClipFiles`). The first window stays free: the clip
goes on being made when its game is closed. Nothing is served on any port."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nitro import viewer

PAGE = "clip-{}.html"  # in the runs folder's .dashboard while a clip is filmed
TITLE = "NitroLearn: making your clip"
MOST = 64 * 1024 * 1024  # characters one stretch to film may have (a minute of 4v4 is about 6 million)
# How long the window may take to say it has begun, and how long it may then say nothing, in seconds.
BEGIN, SILENT = 90.0, 180.0
LEFT = 24 * 3600.0


class Bridge:
    """What the filming page may call."""

    def __init__(self, film: Film) -> None:
        self._film = film

    def film_said(self, share: float) -> dict[str, Any]:
        """How much is filmed, 0 to 1; the answer says whether to stop."""
        return self._film._heard(float(share))

    def film_write(self, piece: str) -> dict[str, Any]:
        self._film._heard(self._film.share)
        return self._film._write(str(piece))

    def film_cancel(self) -> dict[str, Any]:
        self._film.cancel()
        return {}

    def film_end(self, error: str = "") -> dict[str, Any]:
        """The clip is whole, or `error` says why there is none."""
        self._film._end(str(error))
        return {}


class Film:
    """One clip being filmed: `write` and `close` are the picked file's own (`clips.ClipFiles`)."""

    def __init__(
        self,
        folder: Path,
        ident: str,
        data: dict[str, Any],
        arena: str | None,
        write: Callable[[str], dict[str, Any]],
        close: Callable[[bool], dict[str, Any]],
    ) -> None:
        self.share = 0.0
        self.state = "filming"  # then "saved", "failed" or "cancelled"
        self.said = ""  # where it was saved, or why not
        self._write, self._close = write, close
        self._begun = False
        self._last = time.monotonic()
        self._lock = threading.Lock()
        self._window: Any = None
        self._page = folder / PAGE.format(ident)
        folder.mkdir(parents=True, exist_ok=True)
        for left in folder.glob(PAGE.format("*")):  # a program that was ended in the middle leaves its page
            with contextlib.suppress(OSError):
                if time.time() - left.stat().st_mtime > LEFT:
                    left.unlink()
        self._page.write_text(viewer.page(data, arena=arena), encoding="utf-8")

    def open(self) -> None:
        """Opens the window; raises what the system says when it cannot."""
        import webview

        self._window = webview.create_window(
            TITLE,
            url=self._page.resolve().as_uri(),  # a file address: pywebview starts no server for one
            js_api=Bridge(self),
            width=480,
            height=250,
            resizable=False,
            background_color="#080A0D",
        )
        if self._window is None:
            raise OSError("the system could not make a window")
        self._window.events.closed += self.cancel

    def view(self) -> dict[str, Any]:
        """How it stands. A window that says nothing for too long is given up here, in plain words."""
        if self.state == "filming":
            quiet = time.monotonic() - self._last
            if not self._begun and quiet > BEGIN:
                self._finish(
                    "failed", "The window that films it did not start. Close other programs and try again."
                )
            elif quiet > SILENT:
                self._finish(
                    "failed", "The window that films it stopped answering. Try again, or a shorter clip."
                )
        return {"state": self.state, "share": self.share, "begun": self._begun, "said": self.said}

    def cancel(self) -> None:
        self._finish("cancelled", "")

    def _heard(self, share: float) -> dict[str, Any]:
        self._last = time.monotonic()
        self._begun = True
        self.share = min(1.0, max(self.share, share))
        return {"stop": self.state != "filming"}

    def _end(self, error: str) -> None:
        self._finish("failed" if error else "saved", error)

    def _finish(self, state: str, said: str) -> None:
        with self._lock:
            if self.state != "filming":
                return
            answer = self._close(state == "saved")
            if state == "saved" and "error" in answer:
                state, said = "failed", str(answer["error"])
            elif state == "saved":
                said, self.share = str(answer["saved"]), 1.0
            self.said, self.state = said, state
        with contextlib.suppress(OSError):
            self._page.unlink(missing_ok=True)
        if self._window is not None:
            # Not from here: this may be a call from the very window that goes, or its closing.
            threading.Thread(target=self._gone, daemon=True).start()

    def _gone(self) -> None:
        time.sleep(0.2)  # the page's last call gets its answer first
        with contextlib.suppress(Exception):  # closed by hand already
            self._window.destroy()


def read_job(pieces: list[str]) -> dict[str, Any]:
    """The page data of a stretch to film, from the pieces the viewer sent."""
    if sum(map(len, pieces)) > MOST:
        raise ValueError("that clip is too long")
    data = json.loads("".join(pieces))
    if not isinstance(data, dict) or "frames" not in data or not isinstance(data.get("film"), dict):
        raise ValueError("that is not a clip to film")
    return data
