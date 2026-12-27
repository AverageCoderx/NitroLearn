"""nitro.idle_threads: PyTorch's idle threads give the processor back soon on a PC without a graphics card."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from nitro import idle_threads


def test_only_a_pc_without_a_card_and_without_a_choice_of_its_own_is_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without: dict[str, str] = {}
    idle_threads.sleep_soon(without, card=False)
    assert without == {"GOMP_SPINCOUNT": "10000", "KMP_BLOCKTIME": "0"}
    windows: dict[str, str] = {}
    with monkeypatch.context() as on:
        on.setattr(sys, "platform", "win32")
        idle_threads.sleep_soon(windows, card=False)
    assert windows == {**without, "OMP_WAIT_POLICY": "PASSIVE"}, "Microsoft's OpenMP knows only that one"
    with_card: dict[str, str] = {}
    idle_threads.sleep_soon(with_card, card=True)
    assert with_card == {}
    chosen = {"OMP_WAIT_POLICY": "active"}
    idle_threads.sleep_soon(chosen, card=False)
    assert chosen == {"OMP_WAIT_POLICY": "active"}


def test_it_is_set_before_pytorch_is_loaded() -> None:
    """PyTorch reads it once, as it is loaded: the command line must not load it before."""
    code = (
        "import sys; from nitro import cli, idle_threads; "
        "idle_threads.sleep_soon = lambda: (print('torch' in sys.modules), sys.exit(0)); cli.main(['doctor'])"
    )
    env = {k: v for k, v in os.environ.items() if k not in idle_threads.SETTINGS}
    said = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
    assert said.stdout.split() == ["False"], said.stderr
