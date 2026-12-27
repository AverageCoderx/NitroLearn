"""How long PyTorch's idle processor threads keep a processor busy, waiting for more work. As PyTorch comes
they wait long: right for a program that has the PC to itself, but with a second bot training, a game or the
match viewer beside it, each program's waiting threads hold up the others' working ones. Two small bots at
once on 4 cores: 3,000 steps a second each as it comes, 17,500 with this wait; one alone the same, within what
repeats differ by (12-27, Linux). The numbers a bot learns do not depend on it."""

from __future__ import annotations

import os
import sys
from collections.abc import MutableMapping

SPINS = "10000"  # GNU's OpenMP (Linux): turns of the waiting loop before a thread sleeps
BLOCKTIME = "0"  # Intel's and LLVM's (Windows): milliseconds
POLICY = "PASSIVE"  # Microsoft's (Windows) knows only this
SETTINGS = ("GOMP_SPINCOUNT", "KMP_BLOCKTIME", "OMP_WAIT_POLICY")


def sleep_soon(environ: MutableMapping[str, str] | None = None, card: bool | None = None) -> None:
    """Sets it for this program and those it starts, on a PC that trains on its processor. Before PyTorch is
    loaded, which reads it once. A PC with an NVIDIA card, and anyone who set one of these, keep what they
    have."""
    environ = os.environ if environ is None else environ
    if any(name in environ for name in SETTINGS):
        return
    if card is None:
        from nitro.dashboard.machine import graphics_card

        card = graphics_card() is not False
    if not card:
        environ["GOMP_SPINCOUNT"] = SPINS
        environ["KMP_BLOCKTIME"] = BLOCKTIME
        if sys.platform == "win32":  # on Linux it would not wait at all, which costs one bot alone speed
            environ["OMP_WAIT_POLICY"] = POLICY
