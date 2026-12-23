"""How NitroLearn's command is typed in its folder, for messages that give a command to type; and whether a
message goes to the window instead, where nobody types."""

import os
import sys

COMMAND = ".\\nitro" if sys.platform == "win32" else "./nitro.sh"


def in_window() -> bool:
    """Whether the window started this command (nitro.dashboard.jobs.JOB_TOKEN): what it prints is shown
    there."""
    return "NITRO_JOB" in os.environ
