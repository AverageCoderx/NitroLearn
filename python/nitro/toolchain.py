"""Rust's cargo for the builds NitroLearn starts (the bot program, the replay converters, the core).

The installer puts Rust in NitroLearn's own folder (.tools\\cargo and .tools\\rustup) and changes no PATH, so
cargo is looked for there first: in CARGO_HOME when set (nitro.cmd, tools/env.ps1 and tools/env.sh set it),
else in the folder's .tools, else on the PATH. A cargo from .tools runs with CARGO_HOME and RUSTUP_HOME
pointing there, or its rustup could not find the toolchain. Standard library only: the release's notices
tool uses it before NitroLearn is installed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
_EXE = ".exe" if sys.platform == "win32" else ""


def rust_homes(project: Path | None = None, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """CARGO_HOME and RUSTUP_HOME for a build: as set, else the folder's .tools (`project`, default
    NitroLearn's own) when Rust is there, else none (cargo's own defaults)."""
    env = os.environ if env is None else env
    if env.get("CARGO_HOME"):
        return {name: env[name] for name in ("CARGO_HOME", "RUSTUP_HOME") if env.get(name)}
    tools = (project or PROJECT) / ".tools"
    if (tools / "cargo" / "bin" / f"cargo{_EXE}").is_file():
        return {"CARGO_HOME": str(tools / "cargo"), "RUSTUP_HOME": str(tools / "rustup")}
    return {}


def find_cargo(project: Path | None = None, env: Mapping[str, str] | None = None) -> Path | None:
    """The cargo program a build uses (`rust_homes`' first, else the PATH's), or None without Rust."""
    env = os.environ if env is None else env
    home = rust_homes(project, env).get("CARGO_HOME")
    if home:
        local = Path(home) / "bin" / f"cargo{_EXE}"
        if local.is_file():
            return local
    found = shutil.which("cargo", path=env.get("PATH"))
    return Path(found) if found else None


def rust_to_download(project: Path | None = None, env: Mapping[str, str] | None = None) -> str:
    """The version of Rust the next build downloads by itself first, or "" when it is here or nobody can say:
    rustup is there, but not the Rust rust-toolchain.toml asks for."""
    project = project or PROJECT
    cargo = find_cargo(project, env)
    rustup = cargo.with_name(f"rustup{_EXE}") if cargo else None
    if rustup is None or not rustup.is_file():
        return ""
    try:
        wanted = re.search(
            r'^channel\s*=\s*"([^"]+)"', (project / "rust-toolchain.toml").read_text(encoding="utf-8"), re.M
        )
        here = subprocess.run(
            [str(rustup), "toolchain", "list"],
            capture_output=True, text=True, timeout=30, check=False, env=cargo_env(project, env),
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return ""
    if wanted is None or here.returncode != 0:
        return ""
    return "" if any(line.startswith(wanted[1]) for line in here.stdout.splitlines()) else wanted[1]


def cargo_env(project: Path | None = None, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """`env` (default: this process's) for running cargo: `rust_homes` set and its programs first on the
    PATH, so cargo, rustc and the build tools that call them by name are the same Rust."""
    out = dict(os.environ if env is None else env)
    homes = rust_homes(project, out)
    out.update(homes)
    if "CARGO_HOME" in homes:
        out["PATH"] = os.pathsep.join([str(Path(homes["CARGO_HOME"]) / "bin"), out.get("PATH", "")])
    return out
