"""Makes `python/nitro/loadout_items.json`, the car items' names and the paint colours the car design editor
shows, from a copy of RLBotGUI (github.com/RLBot/RLBotGUI, MIT licence, the RLBot community): its
`rlbot_gui/gui/csv/items.csv` (item ids and names) and `rlbot_gui/gui/json/colors.json` (the team and accent
colour swatches). Run it again when RLBotGUI's list gains new items:

    python tools/rlbot_items.py PATH/TO/RLBotGUI
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "python" / "nitro" / "loadout_items.json"
# RLBotGUI's item categories the loadout uses; the rest (banners, music, avatars ...) RLBot does not read.
CATEGORIES = (
    "Body",
    "Skin",
    "Wheels",
    "Boost",
    "Antenna",
    "Hat",
    "PaintFinish",
    "EngineAudio",
    "SupersonicTrail",
    "GoalExplosion",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("rlbotgui", type=Path, help="a checkout of RLBotGUI")
    gui = parser.parse_args().rlbotgui / "rlbot_gui" / "gui"
    items: dict[str, dict[str, str]] = {category: {} for category in CATEGORIES}
    with open(gui / "csv" / "items.csv", encoding="utf-8", newline="") as file:
        for row in csv.reader(file):
            if len(row) >= 4 and row[1] in items and row[0].isdigit():
                # A name with commas in it spans the row's last fields.
                items[row[1]].setdefault(row[0], ",".join(row[3:]).strip())
    colours = json.loads((gui / "json" / "colors.json").read_text(encoding="utf-8"))
    data = {
        "source": "RLBotGUI (github.com/RLBot/RLBotGUI), MIT licence: items.csv and colors.json",
        "items": {
            category: dict(sorted(names.items(), key=lambda kv: int(kv[0])))
            for category, names in items.items()
        },
        "colours": {team: colours[team] for team in ("blue", "orange", "secondary")},
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({sum(len(v) for v in items.values())} items).")


if __name__ == "__main__":
    main()
