"""nitro.toolchain: whether the next build downloads Rust first."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from nitro import toolchain


@pytest.mark.skipif(sys.platform == "win32", reason="its rustup is a shell script")
def test_a_missing_rust_is_known_before_a_build_downloads_it(tmp_path: Path) -> None:
    (tmp_path / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.97.0"\n', encoding="utf-8")
    programs = tmp_path / ".tools" / "cargo" / "bin"
    programs.mkdir(parents=True)
    env = {"PATH": "/usr/bin:/bin"}

    def program(name: str, text: str) -> None:
        (programs / name).write_text(f"#!/bin/sh\n{text}\n", encoding="utf-8")
        (programs / name).chmod(0o755)

    program("cargo", "exit 1")
    assert toolchain.rust_to_download(tmp_path, env) == "", "a Rust without rustup downloads nothing"
    program("rustup", "echo 'no installed toolchains'")
    assert toolchain.rust_to_download(tmp_path, env) == "1.97.0"
    program("rustup", "echo '1.97.0-x86_64-unknown-linux-gnu (default)'")
    assert toolchain.rust_to_download(tmp_path, env) == ""
    program("rustup", "exit 1")
    assert toolchain.rust_to_download(tmp_path, env) == "", "it cannot say"
