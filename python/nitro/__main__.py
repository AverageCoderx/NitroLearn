import sys

from nitro import windowless


def run() -> int:
    from nitro.cli import main
    from nitro.problems import SAID
    from nitro.typed import in_window

    code = main()
    return SAID if code == 1 and in_window() else code  # the window then trusts its last words


if windowless.opens_dashboard(sys.argv[1:]):
    sys.exit(windowless.watched(run, sys.argv[1:]))
sys.exit(run())
