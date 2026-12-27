"""What the dashboard says about this PC without loading PyTorch (Check this PC does that, in its own
process): whether training here can use an NVIDIA graphics card, and which system it runs on."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

from nitro import nvidia_smi
from nitro.config import NitroConfig

_CUDA = re.compile(r"""^cuda\s*(?::[^=]*)?=\s*['"]([\d.]+)['"]""", re.MULTILINE)


def torch_cuda(version_file: Path | None = None) -> bool | None:
    """Whether the installed PyTorch is built for NVIDIA graphics cards (CUDA), read from its version file;
    None when PyTorch cannot be found."""
    if version_file is None:
        try:
            spec = importlib.util.find_spec("torch")
        except (ImportError, ValueError):
            return None
        if spec is None or not spec.origin:
            return None
        version_file = Path(spec.origin).with_name("version.py")
    try:
        text = version_file.read_text(encoding="utf-8")
    except OSError:
        return None
    return _CUDA.search(text) is not None


def nvidia_driver() -> bool:
    """Whether an NVIDIA driver is installed: its `nvidia-smi` program, or on Linux its kernel module."""
    if shutil.which("nvidia-smi"):
        return True
    if sys.platform == "win32":
        system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
        return (system / "nvidia-smi.exe").is_file() or (system / "nvcuda.dll").is_file()
    return Path("/proc/driver/nvidia/version").is_file()


@cache
def graphics_card() -> bool | None:
    """Whether training on this PC runs on a graphics card: PyTorch built for one and an NVIDIA driver
    there. None when PyTorch cannot be found (the page then says nothing either way)."""
    built = torch_cuda()
    if built is None:
        return None
    return built and nvidia_driver()


@cache
def card_gb() -> float | None:
    """The memory of the NVIDIA card bots train on, in GB, as its driver says it; None without one."""
    if graphics_card() is False:
        return None
    from nitro import pc_state

    memory = pc_state.card("").total
    return round(memory / 1024**3, 1) if memory else None


@cache
def rtx_card() -> bool:
    """Whether training here runs on an NVIDIA RTX card (the 20 series or newer), whose half precision (FP16)
    is fast. With several cards, all of them: training may take any."""
    smi = nvidia_smi.find() if graphics_card() else None
    if smi is None:
        return False
    try:
        done = subprocess.run(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, errors="replace", timeout=10, check=False,
            stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return False
    names = [line for line in done.stdout.splitlines() if line.strip()] if done.returncode == 0 else []
    return bool(names) and all(re.search(r"\bRTX\b", name) for name in names)


def new_bot_precision(
    config: NitroConfig, sizes: Sequence[Sequence[int]] = (), other: bool = False
) -> str | None:
    """The precision a new bot from one of NitroLearn's own settings files gets on this PC in place of the
    file's: fp16 with an RTX card and layers of 512 or more, else None (the file's own). `sizes`: the layers
    asked for, when not the file's; `other`: it starts from another bot, whose precision it keeps. Measured on
    two RTX cards with the 1v1 starter: 1.2 and 1.5 times as fast, no difference seen in what it learned."""
    model = config.model
    layers = [size for part in sizes or (model.shared, model.policy, model.value) for size in part]
    if config.run.precision != "fp32" or config.run.device == "cpu" or other or max(layers, default=0) < 512:
        return None
    return "fp16" if rtx_card() else None


def clock24(registry: Any = None) -> bool | None:
    """Whether Windows shows times with 24 hours (its region settings); None on other systems, or unknown."""
    if registry is None:
        if sys.platform != "win32":
            return None
        import winreg as registry
    try:
        with registry.OpenKey(registry.HKEY_CURRENT_USER, r"Control Panel\International") as key:
            shown = str(registry.QueryValueEx(key, "sShortTime")[0])
    except OSError:
        return None
    return "H" in shown if shown else None


def facts() -> dict[str, Any]:
    """The page's facts about this PC: {"graphics_card": True, False or None, "card_gb": number or None,
    "windows": bool, "clock24": True, False or None}."""
    windows = sys.platform == "win32"
    return {"graphics_card": graphics_card(), "card_gb": card_gb(), "windows": windows, "clock24": clock24()}
