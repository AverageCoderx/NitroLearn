"""What the dashboard's page shows that belongs to no bot: the Settings tab's groups (`layout`) and the About
block of the App settings page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nitro import __version__, brand
from nitro.dashboard import layout, setting_help, setting_texts
from nitro.dashboard.safe import finite

USE = "Free for non-commercial use."
LICENCE = "PolyForm Noncommercial License 1.0.0"  # pyproject.toml names it by its SPDX id
FAIR_PLAY = "For offline training and RLBot matches only. Never use a bot online against real players."
# The pieces that come inside NitroLearn's windows, each with its licence, by name.
BUNDLED = (
    ("Archivo and JetBrains Mono (the fonts)", "SIL Open Font License 1.1"),
    ("pywebview (the window)", "BSD 3-Clause License"),
    ("tomlkit (writes the settings files)", "MIT License"),
    ("three.js (the 3D match viewer)", "MIT License"),
)


class InfoApi:
    """Mixed into `Api`: every public method is callable from the page."""

    _project: Path

    def settings_layout(self) -> dict[str, Any]:
        """The Settings tab's groups in the order shown, and the settings its Basics group lists."""
        starters = [
            ("1v1_starter", "1v1 starter"),
            ("2v2_starter", "2v2 starter"),
            ("3v3_starter", "3v3 starter"),
        ]
        starters.append(("gco_1v1_starter", "GCO starter"))
        there = self._project / "configs" / "presets"
        return {
            "groups": layout.groups(),
            "basics": list(layout.BASICS),
            "needs": setting_help.needs(),
            "goals": setting_help.goals(),
            "starters": [{"id": i, "title": t} for i, t in starters if (there / f"{i}.toml").is_file()],
        }

    def settings_base(self) -> dict[str, Any]:
        """What the page shows of each setting whatever the bot (`setting_texts`), and its digest."""
        digest, items = setting_texts.base()
        return {"digest": digest, "items": finite(items)}

    def late_fonts(self) -> dict[str, Any]:
        """The slanted font of headings and the font of figures and code: the page takes them once it stands
        (`app.page` holds the main one, which the browser slants until then)."""
        return {"css": brand.font_faces("Archivo-Italic", "JetBrainsMono")}

    def about(self) -> dict[str, Any]:
        """The About block: the name, credit and version, how it may be used and under which licence, the
        bundled pieces, and NitroLearn's folder."""
        return {
            "name": brand.NAME,
            "credit": brand.CREDIT,
            "version": __version__,
            "use": USE,
            "licence": LICENCE,
            "fair_play": FAIR_PLAY,
            "bundled": [{"name": name, "licence": licence} for name, licence in BUNDLED],
            "folder": str(self._project),
        }
