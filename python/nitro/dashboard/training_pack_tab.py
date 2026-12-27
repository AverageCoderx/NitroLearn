"""Practice, Starts: "A training pack": Rocket League's custom training packs as starts, by their code,
from the packs the game keeps on this PC, or from a file (`nitro.training_packs`)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro import training_packs
from nitro.dashboard.safe import safe as _safe
from nitro.runs import RunFolder


class TrainingPacks:
    """Part of `nitro.dashboard.api.Api`."""

    if TYPE_CHECKING:
        _project: Path
        _window: Any

        def _folder(self, name: str) -> RunFolder: ...

    def _pack_list(self) -> Path:
        return self._project / "my-settings" / "training-packs"

    @_safe
    def training_packs_here(self) -> dict[str, Any]:
        """The packs Rocket League keeps on this PC."""
        return {"packs": [pack.view() for pack in training_packs.here()]}

    @_safe
    def training_pack(
        self, name: str, code: str = "", file: str = "", online: bool = False
    ) -> dict[str, Any]:
        """Writes a pack's shots into the bot's folder, for the page to add as a start: the pack `code`, or
        the one in `file`. "ask" when the code is not on this PC: with `online` (said yes to) the list of
        known packs is fetched and looked through."""
        folder = self._folder(name)
        if file:
            pack = training_packs.read(Path(file))
        else:
            code = training_packs.code_of(code)
            known = self._pack_list() / training_packs.LIST
            found = training_packs.find(code, self._pack_list())
            if found is None and not known.is_file():
                if not online:
                    return {"ask": True, "code": code}
                training_packs.fetch_list(self._pack_list())
                found = training_packs.find(code, self._pack_list())
            if found is None:
                return {
                    "error": f"{code} is not on this PC and not in the list of known packs. Open it once in "
                    "Rocket League (Training, Custom training, the code), press the star to keep it, and try "
                    "again."
                }
            pack = found
        path, shots = training_packs.save(folder, pack)
        return {**pack.view(), "file": path, "shots": shots}

    @_safe
    def choose_training_pack(self) -> dict[str, Any]:
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        files = training_packs.files_here()
        chosen = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            directory=str(files[0].parent) if files else "",
            file_types=("Training packs (*.Tem)", "All files (*.*)"),
        )
        return {"file": str(chosen[0])} if chosen else {"cancelled": True}
