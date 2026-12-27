"""The installer: everything stays inside NitroLearn's folder, PyTorch fits the card and comes first, the
release's ready-made files are used only when they check out. install.ps1 itself only runs on Windows; its
steps after Python and .venv are tools/install_steps.py, tested here, and install.sh runs here with stand-ins
for uv and those steps (and once for real against PyPI when it can be reached)."""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
import urllib.request
import zipfile
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from nitro import folder_env

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("install_steps", PROJECT / "tools" / "install_steps.py")
assert spec is not None and spec.loader is not None
steps = importlib.util.module_from_spec(spec)
sys.modules["install_steps"] = steps  # its dataclasses look their module up
spec.loader.exec_module(steps)

SMI_HEADER = "| NVIDIA-SMI 572.16   Driver Version: 572.16   CUDA Version: {cuda}   |\n"


@pytest.fixture(autouse=True)
def _room_on_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Room enough for any install, whatever this computer's disk holds (the space tests set their own)."""
    monkeypatch.setattr(steps, "free_gb", lambda folder: 500.0)


def _settings_in(path: Path, pattern: str) -> dict[str, str]:
    """name -> value, as written after the folder's own part, from one settings file."""
    found = {}
    for name, value in re.findall(pattern, path.read_text(encoding="utf-8"), re.MULTILINE):
        found[name] = value
    return found


def _normalised(values: dict[str, str]) -> dict[str, str]:
    return {name: value.replace("\\", "/").removeprefix("/") for name, value in values.items()}


def test_every_launcher_keeps_the_same_folders_inside_nitrolearn() -> None:
    """tools/env.ps1, nitro.cmd and tools/env.sh set what install_steps.folder_env sets, each pointing
    inside the folder; uv never adds Python to the PATH or the registry."""
    ps1 = _settings_in(PROJECT / "tools" / "env.ps1", r"^\$env:(\w+) = (?:Join-Path \$NitroRoot )?'([^']*)'")
    cmd = _settings_in(PROJECT / "nitro.cmd", r'^set "(\w+)=(?:%NITRO_ROOT%)?([^"]*)"')
    sh = _settings_in(PROJECT / "tools" / "env.sh", r'^export (\w+)="?(?:\$NITRO_ROOT)?([^"\n]*)"?$')
    cmd.pop("NITRO_ROOT")
    cmd.pop("PATH")
    sh.pop("PATH")
    root = Path("/nitro")
    for windows, found in ((True, ps1), (True, cmd), (False, sh)):
        wanted = {
            name: value.removeprefix(str(root)).replace(os.sep, "/").removeprefix("/")
            for name, value in steps.folder_env(root, windows).items()
        }
        assert _normalised(found) == wanted
    expected = steps.folder_env(root, True)
    assert expected["UV_PYTHON_INSTALL_BIN"] == "0" and expected["UV_PYTHON_INSTALL_REGISTRY"] == "0"
    limits = folder_env.CARGO_NETWORK
    for name, value in expected.items():
        assert name in limits or value in ("0", "1") or Path(value).is_relative_to(root), name
    for text in (PROJECT / "nitro.cmd", PROJECT / "tools" / "env.ps1", PROJECT / "tools" / "env.sh"):
        assert ".tools" in text.read_text(encoding="utf-8") and "cargo" in text.read_text(encoding="utf-8")


def test_the_double_click_installer_runs_install_ps1_with_its_options() -> None:
    text = (PROJECT / "Install NitroLearn.cmd").read_text(encoding="utf-8")
    assert '-ExecutionPolicy Bypass -File "%~dp0install.ps1" %*' in text and "pause" in text
    ps1 = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    sh = (PROJECT / "install.sh").read_text(encoding="utf-8")
    # The same uv on both, from PyPI with a pinned hash, never Astral's install script.
    assert "astral.sh" not in ps1 + sh
    assert re.search(r"\$UvVersion = '0\.11\.32'", ps1) and "UV_VERSION=0.11.32" in sh
    assert re.search(r"\$UvSha256 = '[0-9a-f]{64}'", ps1) and re.search(r"UV_SHA256=[0-9a-f]{64}", sh)
    for option in ("--torch", "--rust", "--from-source", "--dev"):
        assert option in ps1 and option in sh


def _facts(cuda: str | None, *cards: tuple[str, str]) -> Any:
    table = SMI_HEADER.format(cuda=cuda) if cuda else "| NVIDIA-SMI |\n"
    return steps.parse_nvidia(table, "\n".join(f"{name}, {cap}" for name, cap in cards))


def test_the_pytorch_build_fits_the_card_and_driver() -> None:
    """Most cards: cu126 (the measured build), then the CUDA 13 builds when card and driver run them. RTX 50
    (capability 10 and newer): cu130, then cu132, never cu126 (no code for them). PyTorch 2.14.1 has no cu128
    build at all."""
    assert "cu128" not in steps.TORCH_VARIANTS
    assert steps.TORCH_VARIANTS == ("cpu", "cu126", "cu130", "cu132")
    plan = steps.plan_torch
    assert plan(None).builds == () and plan(None).no_card == "no NVIDIA card was found"
    assert plan(_facts("12.9", ("NVIDIA GeForce RTX 3070", "8.6"))).builds == ("cu126",)
    assert plan(_facts("13.0", ("NVIDIA GeForce RTX 3070", "8.6"))).builds == ("cu126", "cu130", "cu132")
    assert plan(_facts("13.0", ("NVIDIA GeForce RTX 5090", "12.0"))).builds == ("cu130", "cu132")
    assert steps.choose_torch(_facts("13.0", ("NVIDIA GeForce RTX 5090", "12.0"))) == ("cu130", [])
    # CUDA 13 has no code for cards older than capability 7.5.
    assert plan(_facts("13.0", ("NVIDIA GeForce GTX 1080", "6.1"))).builds == ("cu126",)
    assert plan(_facts("12.4", ("Tesla K40", "3.5"))).builds == ()
    # A driver too old for every build the card can use: the processor build, and the driver named.
    old50 = plan(_facts("12.8", ("NVIDIA GeForce RTX 5080", "12.0")))
    assert (
        old50.builds == ()
        and "needs CUDA 13.0 or newer" in old50.detail
        and "CUDA" not in old50.notes[0]
        and "update the NVIDIA driver" in (old50.notes[0])
    )
    assert "driver is too old" in old50.no_card
    ancient = plan(_facts("11.4", ("NVIDIA GeForce RTX 2060", "7.5")))
    assert ancient.builds == () and "CUDA 12.6 or newer" in ancient.detail
    # A driver older than the build but of the same CUDA major version runs it: a note to update.
    older = plan(_facts("12.2", ("NVIDIA GeForce RTX 2060", "7.5")))
    assert (
        older.builds == ("cu126",) and "a little old" in older.notes[0] and "best results" in older.notes[0]
    )
    # A driver too old to name the compute capability: an RTX 50 card is known by its name.
    assert plan(_facts("13.0", ("NVIDIA GeForce RTX 5070 Ti", "[N/A]"))).builds == ("cu130", "cu132")
    # No version from the driver: every build that fits the card is tried.
    assert plan(_facts(None, ("NVIDIA GeForce RTX 4070", "8.9"))).builds == ("cu126", "cu130", "cu132")
    # Two cards: the newer one decides, and the older one is named when the build has no code for it.
    two = plan(_facts("13.0", ("NVIDIA GeForce GTX 1080", "6.1"), ("NVIDIA GeForce RTX 5090", "12.0")))
    assert two.builds == ("cu130", "cu132") and "older graphics card" in two.notes[0]
    assert (
        plan(_facts("13.0", ("NVIDIA GeForce RTX 3060", "8.6"), ("NVIDIA GeForce RTX 4090", "8.9"))).builds[0]
        == "cu126"
    )
    # A card Windows lists while no driver answers: the processor build, and the driver is to install.
    silent = plan(steps.NvidiaFacts(None, (steps.Card("NVIDIA GeForce RTX 4070", None),), answered=False))
    assert silent.builds == () and "driver is missing or does not answer" in silent.notes[0]
    assert (
        "RTX 4070" in silent.notes[0]
        and silent.no_card == "the NVIDIA card's driver is missing or does not answer"
    )
    facts = steps.parse_nvidia(SMI_HEADER.format(cuda="13.0").replace("CUDA", "CUDA UMD"), "A, 8.9\nB, 12.0")
    assert facts.driver_cuda == (13, 0) and [card.capability for card in facts.cards] == [(8, 9), (12, 0)]


SMI_TWO_CARDS = """\
NVIDIA GeForce RTX 5090, 12.0
NVIDIA GeForce RTX 3060, 8.6
"""


def test_nvidia_smi_is_read_in_its_several_forms() -> None:
    """Two cards; an old driver that answers only names (no compute_cap query); no card lines at all."""
    two = steps.parse_nvidia(SMI_HEADER.format(cuda="13.2"), SMI_TWO_CARDS)
    assert two.driver_cuda == (13, 2) and [c.name for c in two.cards] == [
        "NVIDIA GeForce RTX 5090",
        "NVIDIA GeForce RTX 3060",
    ]
    names_only = steps.parse_nvidia(SMI_HEADER.format(cuda="12.2"), "NVIDIA GeForce RTX 5070\n")
    assert names_only.cards == (steps.Card("NVIDIA GeForce RTX 5070", None),)
    assert steps.plan_torch(names_only).builds == (), "an RTX 50 card on a CUDA 12 driver: update it"
    assert steps.parse_nvidia("NVIDIA-SMI has failed", "").cards == ()


def test_nvidia_smi_is_found_off_the_path_and_cards_without_a_driver_are_seen(tmp_path: Path) -> None:
    finder = steps.nitro_module("nvidia_smi")
    assert finder is not None
    env = {"SYSTEMROOT": str(tmp_path / "Windows"), "ProgramFiles": str(tmp_path / "PF")}
    places = finder.places(env, windows=True)
    assert places[0] == tmp_path / "Windows" / "System32" / "nvidia-smi.exe"
    assert tmp_path / "PF" / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe" in places
    assert finder.find(env, windows=True, which=lambda name: None) is None
    store = tmp_path / "Windows" / "System32" / "DriverStore" / "FileRepository" / "nvlti.inf_amd64_1"
    store.mkdir(parents=True)
    (store / "nvidia-smi.exe").write_bytes(b"")
    assert finder.find(env, windows=True, which=lambda name: None) == str(store / "nvidia-smi.exe")
    nvsmi = places[1]
    nvsmi.parent.mkdir(parents=True)
    nvsmi.write_bytes(b"")
    assert finder.find(env, windows=True, which=lambda name: None) == str(nvsmi), "NVSMI before the store"
    assert finder.find(env, windows=True, which=lambda name: "/usr/bin/nvidia-smi") == "/usr/bin/nvidia-smi"
    assert finder.places(env, windows=False) == []
    listed = (
        "Intel(R) UHD Graphics|PCI\\VEN_8086&DEV_9BC4&SUBSYS_1\n"
        "Microsoft Basic Display Adapter|PCI\\VEN_10DE&DEV_2684&SUBSYS_2\n"
        "NVIDIA GeForce RTX 3060|PCI\\VEN_10DE&DEV_2503&SUBSYS_3\n"
    )
    assert finder.parse_adapters(listed) == ["an NVIDIA graphics card", "NVIDIA GeForce RTX 3060"]
    lspci = (
        "00:02.0 VGA compatible controller: Intel Corporation UHD\n"
        "01:00.0 VGA compatible controller: NVIDIA Corporation AD104 [GeForce RTX 4070]\n"
    )
    assert finder.parse_adapters(lspci) == ["NVIDIA Corporation AD104 [GeForce RTX 4070]"]
    assert finder.parse_adapters("AMD Radeon RX 7800 XT|PCI\\VEN_1002&DEV_747E\n") == []

    def windows_list(command: list[str], **kwargs: Any) -> Any:
        assert "Win32_VideoController" in command[-1]
        return subprocess.CompletedProcess(command, 0, listed, "")

    assert finder.adapters(windows=True, run=windows_list) == [
        "an NVIDIA graphics card",
        "NVIDIA GeForce RTX 3060",
    ]


def test_a_chosen_pytorch_build_is_remembered(tmp_path: Path) -> None:
    assert steps.torch_choice(tmp_path, "auto") is None
    assert steps.torch_choice(tmp_path, "cu130") == "cu130"
    assert steps.torch_choice(tmp_path, "auto") == "cu130"


SUMS = """\
{wheel_win}  nitrolearn-1.2.0-cp311-abi3-win_amd64.whl
{wheel_linux}  nitrolearn-1.2.0-cp311-abi3-manylinux_2_28_x86_64.whl
{zip}  nitrolearn-programs-1.2.0-windows-x64.zip
{tar}  nitrolearn-programs-1.2.0-linux-x64.tar.gz
"""


def test_the_release_files_for_each_platform() -> None:
    sums = SUMS.format(wheel_win="a" * 64, wheel_linux="b" * 64, zip="c" * 64, tar="d" * 64)
    assert steps.release_files(sums, "1.2.0", "windows-x64") == (
        "nitrolearn-1.2.0-cp311-abi3-win_amd64.whl",
        "nitrolearn-programs-1.2.0-windows-x64.zip",
    )
    assert steps.release_files(sums, "1.2.0", "linux-x64") == (
        "nitrolearn-1.2.0-cp311-abi3-manylinux_2_28_x86_64.whl",
        "nitrolearn-programs-1.2.0-linux-x64.tar.gz",
    )
    assert steps.release_files(sums, "1.3.0", "linux-x64") is None
    assert steps.sums_table(sums)["nitrolearn-programs-1.2.0-linux-x64.tar.gz"] == "d" * 64
    assert (
        steps.project_version(PROJECT)
        == re.search(
            r'^version = "(.+)"', (PROJECT / "Cargo.toml").read_text(encoding="utf-8"), re.MULTILINE
        )[1]
    )


def test_the_ready_made_core_goes_next_to_the_code(tmp_path: Path) -> None:
    """Installed as a plain wheel, NitroLearn would look for its folder (settings, runs, crates) inside
    .venv: its core moves to python/nitro and a .pth points Python there, as an editable install does."""
    site = tmp_path / "site-packages"
    (site / "nitro").mkdir(parents=True)
    (site / "nitro" / "__init__.py").write_text("", encoding="utf-8")
    (site / "nitro" / "_core.abi3.so").write_bytes(b"new core")
    root = tmp_path / "NitroLearn"
    (root / "python" / "nitro").mkdir(parents=True)
    (root / "python" / "nitro" / "_core.abi3.so").write_bytes(b"old core")
    (site / "nitro" / steps.CORE_NOTICES).write_text("# Third-party notices\n", encoding="utf-8")
    placed = steps.use_source_folder(site, root)
    assert placed.read_bytes() == b"new core" and placed.parent == root / "python" / "nitro"
    assert not (site / "nitro").exists()
    assert _pth_paths(site) == [str(root / "python")]
    notices = root / "python" / "nitro" / steps.CORE_NOTICES
    assert notices.read_text(encoding="utf-8") == "# Third-party notices\n", "the core's notices go with it"
    (site / "nitro").mkdir()
    (site / "nitro" / "_core.abi3.so").write_bytes(b"a core without notices")
    steps.use_source_folder(site, root)
    assert not notices.exists(), "no notices left that describe another core"


def _pth_paths(site: Path, encoding: str = "utf-8") -> list[str]:
    """What Python's own site.addpackage adds to sys.path from the .pth files in `site`, reading them in
    `encoding` as Python 3.11 does with the system's code page (cp1252 on most Western Windows PCs)."""
    import site as site_module

    script = (
        "import io, site, sys\n"
        "wrap = io.TextIOWrapper\n"
        "io.TextIOWrapper = lambda raw, encoding=None, **kw: wrap(raw, encoding=sys.argv[2] "
        "if encoding == 'locale' else encoding, **kw)\n"
        "before = list(sys.path)\n"
        "for name in sorted(n for n in __import__('os').listdir(sys.argv[1]) if n.endswith('.pth')):\n"
        "    site.addpackage(sys.argv[1], name, set())\n"
        "print(ascii([p for p in sys.path if p not in before]))\n"
    )
    assert site_module.addpackage  # the function the script drives
    done = subprocess.run(
        [sys.executable, "-I", "-c", script, str(site), encoding],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "Error processing line" not in done.stderr, done.stderr
    return list(eval(done.stdout.strip()))  # our own script's ascii() of a list (-I ignores PYTHONIOENCODING)


@pytest.mark.parametrize("name", ["José", "Łukasz", "Müller Á"])
def test_a_folder_with_a_non_ascii_name_still_reaches_python(tmp_path: Path, name: str) -> None:
    """The default folder holds the Windows user name. Python 3.11 reads .pth files in the system's code page:
    the ready-made core's .pth and an editable install's are written in plain ASCII so the folder is found
    however Windows reads them (a UTF-8 path line read as cp1252 points nowhere, and with Á or Ł it stops
    Python from starting at all)."""
    root = tmp_path / name / "NitroLearn"
    site = root / ".venv" / "Lib" / "site-packages"
    (site / "nitro").mkdir(parents=True)
    (site / "nitro" / "_core.abi3.so").write_bytes(b"core")
    (root / "python" / "nitro").mkdir(parents=True)
    steps.use_source_folder(site, root)
    assert (site / steps.FOLDER_PTH).read_bytes().isascii()
    for encoding in ("cp1252", "cp1251", "utf-8"):
        assert _pth_paths(site, encoding) == [str(root / "python")]

    # An editable install's own .pth (a plain UTF-8 path) is rewritten the same way; other lines stay.
    (site / steps.FOLDER_PTH).unlink()
    (site / "nitrolearn.pth").write_text(str(root / "python"), encoding="utf-8")
    (site / "other.pth").write_text("import os\n", encoding="utf-8")
    assert steps.ascii_pth_files(site) == ["nitrolearn.pth"]
    assert (site / "nitrolearn.pth").read_bytes().isascii()
    assert (site / "other.pth").read_text(encoding="utf-8") == "import os\n"
    assert _pth_paths(site, "cp1252") == [str(root / "python")]
    assert steps.ascii_pth_files(site) == [], "ASCII files are left as they are"


def test_a_plain_utf8_path_line_is_what_breaks(tmp_path: Path) -> None:
    """The reason for the above: the same folder written as a plain line is lost when read as cp1252."""
    folder = tmp_path / "José" / "python"
    folder.mkdir(parents=True)
    site = tmp_path / "site"
    site.mkdir()
    (site / "plain.pth").write_text(str(folder) + "\n", encoding="utf-8")
    assert _pth_paths(site, "utf-8") == [str(folder)]
    assert _pth_paths(site, "cp1252") == []


def test_the_installer_builds_your_own_rust_rewards_in_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The release's core has none of the user's own Rust rewards: with Rust and the build tools they are
    built in again (`nitro rebuild`), else the installer says what is missing; a failed build does not stop
    the install."""
    built: list[str] = []
    monkeypatch.setattr(steps, "compiler_problem", lambda: None)
    assert steps.rebuild_own_rewards(True, lambda *args: built.append(args[0]) or 0)
    assert built == ["rebuild"]
    assert not steps.rebuild_own_rewards(True, lambda *args: 1)
    assert "press Build on the Resources page" in capsys.readouterr().out
    assert not steps.rebuild_own_rewards(False, lambda *args: built.append("again") or 0)
    assert "Tools to build your own Rust rewards" in capsys.readouterr().out and built == ["rebuild"]
    monkeypatch.setattr(steps, "compiler_problem", lambda: "Install the build tools.")
    assert not steps.rebuild_own_rewards(True, lambda *args: built.append("again") or 0)
    assert "Install the build tools." in capsys.readouterr().out and built == ["rebuild"]
    rebuild = (PROJECT / "python" / "nitro" / "rebuild.py").read_text(encoding="utf-8")
    assert f'LIST = Path("my-settings") / "{steps.OWN_REWARDS.name}"' in rebuild


def test_a_build_from_the_code_writes_the_cores_notices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran: list[list[str]] = []
    monkeypatch.setattr(
        steps, "run", lambda command, check=True, minutes=None: ran.append([str(c) for c in command]) or 1
    )
    steps.write_core_notices(tmp_path)
    tool, out = (
        tmp_path / "python" / "nitro" / "notices.py",
        tmp_path / "python" / "nitro" / steps.CORE_NOTICES,
    )
    assert ran == [[sys.executable, str(tool), "core", "--out", str(out)]]
    assert f"python {tool} core --out {out}" in capsys.readouterr().out, "how to write them later"


def test_only_the_programs_are_taken_from_their_archive(tmp_path: Path) -> None:
    archive = tmp_path / "programs.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        files = (("./nitro_bot", b"bot"), ("./prebuilt.json", b"{}"), ("./evil.sh", b"x"))
        for name, data in (*files, ("./THIRD_PARTY_NOTICES.md", b"# Third-party notices")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    folder = tmp_path / "prebuilt"
    (folder / "old").mkdir(parents=True)
    if sys.platform != "win32":
        taken = ["THIRD_PARTY_NOTICES.md", "nitro_bot", "prebuilt.json"]
        assert steps.unpack_programs(archive, folder) == taken, "the notices stay beside the programs"
        assert os.access(folder / "nitro_bot", os.X_OK)
    zipped = tmp_path / "programs.zip"
    with zipfile.ZipFile(zipped, "w") as out:
        out.writestr("prebuilt.json", "{}")
        out.writestr("../outside.exe", "x")
    assert steps.unpack_programs(zipped, folder) == ["prebuilt.json"]
    assert (
        sorted(p.name for p in folder.iterdir()) == ["prebuilt.json"]
        and not (tmp_path / "outside.exe").exists()
    )


class Recorder:
    """Stands in for running programs: records each command and plays the part of uv."""

    def __init__(self, site: Path) -> None:
        self.commands: list[list[str]] = []
        self.site = site
        self.torch: str | None = None
        self.limits: list[float | None] = []  # each command's time limit

    def __call__(
        self,
        command: Any,
        check: bool = True,
        minutes: float | None = None,
        what: str = "",
        explained: bool = False,
    ) -> int:
        command = [str(part) for part in command]
        self.commands.append(command)
        self.limits.append(minutes)
        if command[1:3] == ["pip", "install"]:
            for part in command:
                if part.startswith("torch=="):
                    self.torch = part.removeprefix("torch==")
                if part.startswith("nitrolearn["):
                    (self.site / "nitro").mkdir(parents=True, exist_ok=True)
                    (self.site / "nitro" / "_core.abi3.so").write_bytes(b"ready-made core")
        return 0

    def output(
        self,
        command: Any,
        minutes: float | None = None,
        env: Any = None,
        heartbeat: str = "",
        writes_gb: float | None = None,
    ) -> Any:
        """Stands in for run_output (the PyTorch install)."""
        return steps.Ran(self(command, minutes=minutes))

    def patch(self, monkeypatch: pytest.MonkeyPatch) -> Recorder:
        monkeypatch.setattr(steps, "run", self)
        monkeypatch.setattr(steps, "run_output", self.output)
        return self


def _release(folder: Path, version: str, wheel: bytes = b"wheel", tamper: bool = False) -> str:
    """A release's files in `folder` (served as file:// URLs), as the release workflow makes them."""
    platform = steps.platform_tag()
    assert platform is not None
    wheel_name = (
        f"nitrolearn-{version}-cp311-abi3-win_amd64.whl"
        if platform == "windows-x64"
        else f"nitrolearn-{version}-cp311-abi3-manylinux_2_28_x86_64.whl"
    )
    folder.mkdir(parents=True)
    (folder / wheel_name).write_bytes(wheel)
    programs = f"nitrolearn-programs-{version}-{platform}"
    if platform == "windows-x64":
        archive = folder / f"{programs}.zip"
        with zipfile.ZipFile(archive, "w") as out:
            out.writestr("nitro_bot.exe", "bot")
            out.writestr("prebuilt.json", json.dumps({"programs": {"nitro_bot": "x"}}))
    else:
        archive = folder / f"{programs}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, data in (("nitro_bot", b"bot"), ("prebuilt.json", b'{"programs": {}}')):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    lines = []
    for file in (folder / wheel_name, archive):
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        lines.append(f"{'0' * 64 if tamper and file == archive else digest}  {file.name}")
    (folder / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder.as_uri() + "/"


def _project(tmp_path: Path, version: str = "1.2.0") -> Path:
    root = tmp_path / "NitroLearn"
    (root / "python" / "nitro").mkdir(parents=True)
    (root / "Cargo.toml").write_text(f'[workspace.package]\nversion = "{version}"\n', encoding="utf-8")
    return root


@pytest.mark.skipif(steps.platform_tag() is None, reason="no ready-made files for this kind of computer")
def test_setup_installs_pytorch_first_then_the_ready_made_nitrolearn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    base = _release(tmp_path / "release", "1.2.0")
    site = tmp_path / "site-packages"
    recorder = Recorder(site)
    recorder.patch(monkeypatch)
    monkeypatch.setattr(steps, "site_packages", lambda: site)
    monkeypatch.setattr(steps, "installed_version", lambda name: recorder.torch)
    monkeypatch.setattr(steps, "core_matches_code", lambda: True)
    monkeypatch.setattr(steps, "install_from_code", lambda *a: pytest.fail("the ready-made files are there"))
    args = steps.parse(["--uv", "uv"])
    facts = _facts("13.0", ("NVIDIA GeForce RTX 5090", "12.0"))
    steps.setup(args, root, base, lambda: facts)

    installs = [c for c in recorder.commands if c[1:3] == ["pip", "install"]]
    assert installs[0][-3:] == [
        "torch==2.14.1+cu130",
        "--index-url",
        "https://download.pytorch.org/whl/cu130",
    ]
    assert installs[1][-1].startswith("nitrolearn[wandb,replays,dashboard] @ file:")
    assert (root / "python" / "nitro" / "_core.abi3.so").read_bytes() == b"ready-made core"
    assert (root / ".tools" / "prebuilt" / "prebuilt.json").is_file()
    tail = [c[1:] for c in recorder.commands[-2:]]
    assert tail == [["-m", "nitro", "fetch-meshes"], ["-m", "nitro", "doctor"]]
    limits = dict(zip((" ".join(c) for c in recorder.commands), recorder.limits, strict=True))
    for command, minutes in limits.items():
        downloads = "pip install" in command or "fetch-meshes" in command
        assert (minutes is not None) == downloads, f"a time limit on every download step only: {command}"
    assert not (root / ".tmp" / "release").exists(), "downloads are cleaned up"

    # Run again: PyTorch is not downloaded again.
    recorder.commands.clear()
    steps.setup(args, root, base, lambda: facts)
    assert not any("torch==2.14.1+cu130" in c for c in recorder.commands)


@pytest.mark.skipif(steps.platform_tag() is None, reason="no ready-made files for this kind of computer")
def test_setup_builds_from_the_code_without_ready_made_files_and_refuses_bad_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path, "9.9.9")
    site = tmp_path / "site-packages"
    recorder = Recorder(site)
    recorder.patch(monkeypatch)
    monkeypatch.setattr(steps, "site_packages", lambda: site)
    monkeypatch.setattr(steps, "installed_version", lambda name: recorder.torch)
    built: list[str] = []
    monkeypatch.setattr(steps, "install_from_code", lambda uv, folder, extras, *rest: built.append(extras))
    args = steps.parse(["--uv", "uv"])
    # No release for this version (no SHA256SUMS.txt): built from the code.
    base = (tmp_path / "nothing").as_uri() + "/v{version}/"
    steps.setup(args, root, base, lambda: None)
    assert built == ["wandb,replays,dashboard"]
    assert any(c[-1] == "https://download.pytorch.org/whl/cpu" for c in recorder.commands)
    # A file that does not match SHA256SUMS.txt stops the install; nothing of it is used.
    tampered = _release(tmp_path / "bad", "9.9.9", tamper=True)
    with pytest.raises(steps.Stop, match="arrived damaged, so it was not used") as stopped:
        steps.setup(args, root, tampered, lambda: None)
    assert "did not match its SHA-256 hash" in stopped.value.detail
    assert not (root / ".tools" / "prebuilt").exists()


def test_building_from_the_code_says_what_to_install_when_the_compiler_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(steps, "compiler_problem", lambda: "install the build tools")
    monkeypatch.setattr(steps, "ensure_rust", lambda root: pytest.fail("nothing installed before that"))
    with pytest.raises(steps.Stop, match="install the build tools"):
        steps.install_from_code(Path("uv"), PROJECT, "dev")
    monkeypatch.undo()
    monkeypatch.setattr(steps, "WINDOWS", True)
    monkeypatch.setattr(steps, "msvc_found", lambda: False)
    text = steps.compiler_problem()
    assert text is not None and "Build Tools for Visual Studio 2022" in text and "never" in text


def test_a_developer_install_adds_rustfmt_and_clippy_to_the_folders_rust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    rustup = tmp_path / ".tools" / "cargo" / "bin" / ("rustup.exe" if steps.WINDOWS else "rustup")
    rustup.parent.mkdir(parents=True)
    rustup.write_text("", encoding="utf-8")
    monkeypatch.setenv("CARGO_HOME", str(tmp_path / ".tools" / "cargo"))
    recorder = Recorder(tmp_path / "site-packages")
    recorder.patch(monkeypatch)
    monkeypatch.setattr(steps, "installed_version", lambda name: recorder.torch)
    monkeypatch.setattr(steps, "install_from_code", lambda uv, folder, extras, *rest: None)
    args = steps.parse(["--uv", "uv", "--torch", "cpu", "--dev"])
    steps.setup(args, root, "file:///nowhere/", lambda: None)
    pin = steps.rust_pin()[0]
    assert [str(rustup), "component", "add", "--toolchain", pin, "rustfmt", "clippy"] in recorder.commands
    recorder.commands.clear()
    steps.setup(
        Namespace(**{**vars(args), "dev": False}), root, (tmp_path / "none").as_uri() + "/", lambda: None
    )
    assert not any("component" in command for command in recorder.commands), "only a developer install"


def test_rust_goes_into_the_folder_and_rustups_path_note_is_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CARGO_HOME", str(tmp_path / ".tools" / "cargo"))
    monkeypatch.setattr(steps, "fetch", lambda url: b"0" * 64 + b"  rustup-init\n")

    def fetched(url: str, sha256: str, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"installer")
        return target

    ran: list[tuple[list[str], float | None]] = []
    monkeypatch.setattr(steps, "fetch_checked", fetched)
    monkeypatch.setattr(
        steps,
        "run",
        lambda command, check=True, minutes=None, what="": ran.append(([str(c) for c in command], minutes)),
    )
    steps.ensure_rust(tmp_path)
    ((command, minutes),) = ran
    assert "--no-modify-path" in command and minutes == steps.RUST_MINUTES
    pin, components = steps.rust_pin()
    assert command[command.index("--default-toolchain") + 1] == pin and "stable" not in command
    assert [command[i + 1] for i, part in enumerate(command) if part == "--component"] == components
    out = capsys.readouterr().out
    assert out.rstrip().endswith(steps.RUSTUP_PATH_NOTE) and "finds Rust in its own folder" in out


def test_rust_is_pinned_to_an_exact_version_everywhere_it_is_installed() -> None:
    """rust-toolchain.toml names one exact Rust (a build here is the build that was tested); the release's
    builds and the cloud setup install that one, never whatever 'stable' is that day."""
    with (PROJECT / "rust-toolchain.toml").open("rb") as file:
        toolchain = tomllib.load(file)["toolchain"]
    pin, components = steps.rust_pin()
    assert re.fullmatch(r"\d+\.\d+\.\d+", pin) and toolchain["channel"] == pin
    assert components == ["rustfmt", "clippy"] and toolchain["profile"] == "minimal"
    workflow = (PROJECT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "stable" not in workflow
    assert f'rust-toolchain: "{pin}"' in workflow and f"rustup toolchain install {pin} " in workflow
    assert f"--default-toolchain {pin}" in workflow
    setup = (PROJECT / "tools" / "cloud_setup.sh").read_text(encoding="utf-8")
    assert "stable" not in setup and "rust-toolchain.toml" in setup


def _folder_rustup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed: list[str]) -> list[list[str]]:
    """A folder whose rustup has `installed`; returns the commands ensure_rust runs, without running them."""
    cargo_home = tmp_path / ".tools" / "cargo"
    (cargo_home / "bin").mkdir(parents=True)
    (cargo_home / "bin" / ("rustup.exe" if steps.WINDOWS else "rustup")).write_text("", encoding="utf-8")
    monkeypatch.setenv("CARGO_HOME", str(cargo_home))
    monkeypatch.setattr(steps, "rust_toolchains", lambda rustup: list(installed))
    monkeypatch.setattr(steps, "fetch", lambda url: pytest.fail("rustup is already in the folder"))
    ran: list[list[str]] = []
    monkeypatch.setattr(
        steps,
        "run",
        lambda command, check=True, minutes=None, what="": ran.append([str(c) for c in command]) or 0,
    )
    return ran


def test_an_earlier_install_gets_the_pinned_rust_and_loses_the_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder set up before the pin (or with a newer Rust whose new lints fail the checks) gets exactly the
    pinned version, as its default, and the Rust nothing builds with any more is removed."""
    pin, _ = steps.rust_pin()
    ran = _folder_rustup(tmp_path, monkeypatch, ["stable-x86_64-pc-windows-msvc"])
    steps.ensure_rust(tmp_path)
    rustup = ran[0][0]
    assert ran == [
        [
            rustup,
            "toolchain",
            "install",
            pin,
            "--profile",
            "minimal",
            "--no-self-update",
            "--component",
            "rustfmt",
            "--component",
            "clippy",
        ],
        [rustup, "default", pin],
        [rustup, "toolchain", "uninstall", "stable-x86_64-pc-windows-msvc"],
    ]


def test_the_pinned_rust_already_in_the_folder_is_kept_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pin, _ = steps.rust_pin()
    ran = _folder_rustup(tmp_path, monkeypatch, [f"{pin}-x86_64-unknown-linux-gnu"])
    steps.ensure_rust(tmp_path)
    assert [command[1:] for command in ran] == [["default", pin]]
    assert f"Rust {pin} is in this folder." in capsys.readouterr().out


def test_rustups_toolchain_list_is_read_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listing = "stable-x86_64-pc-windows-msvc\n1.97.0-x86_64-pc-windows-msvc (active, default)\n"
    done = subprocess.CompletedProcess([], 0, stdout=listing, stderr="")
    monkeypatch.setattr(steps.subprocess, "run", lambda *args, **kwargs: done)
    assert steps.rust_toolchains(tmp_path / "rustup") == [
        "stable-x86_64-pc-windows-msvc",
        "1.97.0-x86_64-pc-windows-msvc",
    ]
    none = subprocess.CompletedProcess([], 0, stdout="no installed toolchains\n", stderr="")
    monkeypatch.setattr(steps.subprocess, "run", lambda *args, **kwargs: none)
    assert steps.rust_toolchains(tmp_path / "rustup") == []


def test_a_stalled_cargo_download_fails_instead_of_hanging() -> None:
    """Every launcher and the installer give cargo network limits (the launchers' test checks they agree):
    a download under 1 KB/s for the timeout fails, is tried again a few times, and then the build step
    stops with the download hint, well inside the step's time limit."""
    for windows in (True, False):
        env = steps.folder_env(Path("/nitro"), windows)
        assert {name: env[name] for name in folder_env.CARGO_NETWORK} == {
            "CARGO_HTTP_TIMEOUT": "60",
            "CARGO_HTTP_LOW_SPEED_LIMIT": "1024",
            "CARGO_NET_RETRY": "3",
        }
    timeout = int(folder_env.CARGO_NETWORK["CARGO_HTTP_TIMEOUT"])
    tries = 1 + int(folder_env.CARGO_NETWORK["CARGO_NET_RETRY"])
    assert timeout * tries < steps.BUILD_MINUTES * 60 / 10


def _found(**changes: Any) -> Any:
    """A Windows PC with an NVIDIA card, a ready-made core, a person at the console, nothing installed."""
    fields: dict[str, Any] = {
        "windows": True,
        "person": True,
        "card": "NVIDIA GeForce RTX 3070",
        "no_card": "",
        "ready_made": True,
        "from_source": False,
        "first": True,
        "has": {},
    }
    return steps.Found(**(fields | changes))


def _parts(choices: dict[str, bool]) -> set[str]:
    return {part for part, on in choices.items() if on}


def test_the_first_install_starts_from_the_defaults() -> None:
    found = _found()
    assert _parts(steps.effective(found, steps.default_wishes(found, {}))) == {"gpu", "rlbot", "start_menu"}
    # No card: PyTorch for the processor, whatever is wished.
    plain = _found(card="", no_card="no NVIDIA card was found")
    assert not steps.effective(plain, steps.default_wishes(plain, {}) | {"gpu": True})["gpu"]
    # Without a person, nothing outside the folder (no shortcuts, no RLBot) unless a switch asks.
    alone = _found(person=False)
    assert _parts(steps.effective(alone, steps.default_wishes(alone, {}))) == {"gpu"}
    # Off Windows: no RLBot or shortcuts at all.
    linux = _found(windows=False)
    assert steps.shown_parts(linux) == ["gpu", "rust", "dev", "recordings"]
    assert _parts(steps.effective(linux, steps.default_wishes(linux, {}) | {"rlbot": True})) == {"gpu"}
    # Built from the code: Rust is required, not optional.
    for source in (_found(ready_made=False), _found(from_source=True)):
        assert steps.effective(source, steps.default_wishes(source, {}))["rust"]
        assert "needed" in steps.locked(source, {}, "rust")
    assert steps.locked(found, {"dev": True}, "rust"), "developer tools build from the code"
    assert steps.locked(found, {}, "rust") == ""


def test_a_run_again_starts_from_what_is_installed() -> None:
    has = {"torch": True, "gpu": False, "rlbot": True, "start_menu": True, "desktop": True, "rust": True}
    found = _found(first=False, has=has | {"recordings": True})
    wishes = steps.default_wishes(found, {"dev": True})
    assert _parts(steps.effective(found, wishes)) == {
        *("rlbot", "start_menu", "desktop", "rust", "dev", "recordings")
    }, "the CPU PyTorch chosen before stays; dev comes from the record"
    nothing = _found(first=False, has={"torch": True, "gpu": True})
    assert _parts(steps.effective(nothing, steps.default_wishes(nothing, {}))) == {"gpu"}, (
        "shortcuts and RLBot turned down before are not offered again by default"
    )


def test_switching_parts_on_and_off() -> None:
    found = _found()
    wishes = steps.default_wishes(found, {})
    wishes, why = steps.toggle(found, wishes, "desktop")
    assert why == "" and wishes["desktop"] and wishes["start_menu"]
    wishes, _ = steps.toggle(found, wishes, "start_menu")
    assert not wishes["start_menu"] and not wishes["desktop"], "the desktop one comes with the Start menu's"
    wishes, _ = steps.toggle(found, wishes, "dev")
    assert steps.effective(found, wishes)["rust"] and steps.toggle(found, wishes, "rust")[1]
    wishes, _ = steps.toggle(found, wishes, "dev")
    assert not steps.effective(found, wishes)["rust"], "Rust was required only by the developer tools"
    for part in ("gpu", "rust", "recordings"):
        once, _ = steps.toggle(found, wishes, part)
        assert steps.toggle(found, once, part)[0] == wishes
    plain = _found(card="", no_card="no NVIDIA card was found")
    assert steps.toggle(plain, {}, "gpu") == (
        {},
        "no NVIDIA card was found, so PyTorch for the processor is installed.",
    )
    installed = _found(has={"rlbot": True})
    kept, why = steps.toggle(installed, {"rlbot": True}, "rlbot")
    assert kept == {"rlbot": True} and "Apps list" in why


def test_typed_numbers_and_switches() -> None:
    assert steps.read_numbers("", 7) == [] and steps.read_numbers("  ", 7) == []
    assert steps.read_numbers("3", 7) == [3] and steps.read_numbers("3 4", 7) == [3, 4]
    assert steps.read_numbers("3,4", 7) == [3, 4]
    for wrong in ("0", "8", "x", "-1", "3 y", "1.5"):
        assert steps.read_numbers(wrong, 7) is None, wrong

    def switches(*argv: str) -> dict[str, bool]:
        return steps.switched(steps.parse(["--uv", "uv", *argv]))

    assert switches() == {}
    assert switches("--cpu") == {"gpu": False} == switches("--torch", "cpu")
    assert switches("--torch", "cu130") == {"gpu": True}
    assert switches("--rlbot") == {"rlbot": True} and switches("--no-rlbot") == {"rlbot": False}
    assert switches("--desktop") == {"start_menu": True, "desktop": True}
    assert switches("--no-shortcuts") == {"start_menu": False, "desktop": False}
    assert switches("--rust", "--dev", "--recordings") == {"rust": True, "dev": True, "recordings": True}
    assert steps.parse(["--uv", "uv", "--cpu", "--torch", "cu130"]).torch == "cpu"
    assert switches("--no-launch", "--from-source") == {}, "not parts: the menu is still shown"


def test_the_menu_lists_the_parts_and_takes_numbers_until_enter() -> None:
    found = _found(rlbot4="C:\\Users\\me\\AppData\\Local\\RLBotGUIX\\RLBotGUI.exe")
    text = steps.menu_text(found, steps.default_wishes(found, {}))
    lines = text.splitlines()
    assert "Always installed: Python" in text and "(ready-made)" in text and "arena files" in text
    assert "  [x] 1  PyTorch for the graphics card, NVIDIA GeForce RTX 3070 (9 GB on disk" in text
    assert any(line.startswith("  [x] 2  RLBot v5, to play your bots") for line in lines)
    assert "RLBot v4 is at C:\\Users\\me" in text and "need v5" in text
    assert "  [x] 3  Start menu shortcut" in lines
    assert any(line.startswith("  [ ] 4  Desktop shortcut") for line in lines)
    assert any(line.startswith("  [ ] 5  Tools to build your own Rust rewards") for line in lines)
    assert any(line.startswith("  [ ] 6  Developer tools") for line in lines)
    assert any(line.startswith("  [ ] 7  RocketSim's game recordings now (119 MB") for line in lines)
    assert lines[-1] == "Type a number to switch it on/off (or several: 3 4), Enter to install."
    source = steps.menu_text(_found(ready_made=False), {})
    assert "(built from its code)" in source and "[x] 5  Rust in NitroLearn's folder: required" in source
    plain = steps.menu_text(_found(card="", no_card="no NVIDIA card was found", windows=False), {})
    assert (
        "[ ] 1  PyTorch for the graphics card: no NVIDIA card was found, so PyTorch for the processor"
        in plain
    )
    assert "RLBot" not in plain and "shortcut" not in plain

    shown: list[str] = []
    answers = iter(["9", "2 4", "1", ""])
    chosen = steps.decide(found, {}, {}, lambda prompt: next(answers), shown.append)
    assert _parts(chosen) == {"start_menu", "desktop"}
    assert "Type a number from 1 to 7, or press Enter to install." in shown
    assert len([text for text in shown if text.startswith("\nWhat to install")]) == 4

    def ended(prompt: str) -> str:
        raise EOFError

    assert steps.decide(found, {}, {}, ended, shown.append) == steps.effective(
        found, steps.default_wishes(found, {})
    )
    # Switches: no menu, the switched parts on top of the defaults.
    assert _parts(steps.decide(found, {}, {"rlbot": False}, lambda prompt: pytest.fail("asked"))) == {
        "gpu",
        "start_menu",
    }
    alone = _found(person=False)
    assert _parts(steps.decide(alone, {}, {}, lambda prompt: pytest.fail("asked"))) == {"gpu"}


def test_what_is_installed_is_found_and_the_choices_are_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path
    monkeypatch.setattr(steps, "installed_version", lambda name: "2.14.1+cpu" if name == "torch" else None)
    found = steps.look_around(root, False, True, "", "no NVIDIA card was found", True, False)
    assert found.first and found.has == {
        "torch": True,
        "gpu": False,
        "start_menu": False,
        "desktop": False,
        "rust": False,
        "recordings": False,
    }
    record = root / steps.SHORTCUTS_RECORD
    record.parent.mkdir(parents=True)
    links = [str(root / "a.lnk"), str(root / "b.lnk")]
    for link in links:
        Path(link).write_bytes(b"lnk")
    record.write_text(json.dumps({"shortcuts": links}), encoding="utf-8")
    assert steps.shortcuts_made(root) == (True, True)
    record.write_text(json.dumps({"shortcuts": links[:1]}), encoding="utf-8")
    assert steps.shortcuts_made(root) == (True, False)
    rustup = root / ".tools" / "cargo" / "bin" / ("rustup.exe" if steps.WINDOWS else "rustup")
    rustup.parent.mkdir(parents=True)
    rustup.write_bytes(b"")
    recordings = steps.nitro_module("recordings")
    assert recordings is not None
    folder = root / "rocketsim_recordings"
    folder.mkdir()
    for name, (size, _) in recordings.RECORDINGS.items():
        (folder / name).write_bytes(bytes(size))
    monkeypatch.setenv("LOCALAPPDATA", str(root / "Local"))
    launcher = root / "Local" / "RLBot5" / "bin" / "launcher.exe"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes(b"")
    (root / "Local" / "RLBotGUIX").mkdir()
    found = steps.look_around(root, True, True, "", "no NVIDIA card was found", True, False)
    assert not found.first and found.rlbot4 == str(root / "Local" / "RLBotGUIX")
    assert {part for part, here in found.has.items() if here} == {
        "torch",
        "start_menu",
        "rust",
        "recordings",
        "rlbot",
    }
    assert steps.read_record(root) == {}
    steps.write_record(root, {"gpu": False, "dev": True})
    assert steps.read_record(root) == {"gpu": False, "dev": True}


def _setup_with(
    root: Path, monkeypatch: pytest.MonkeyPatch, answers: list[str], *argv: str
) -> tuple[Any, Recorder]:
    """setup() in `root` with stand-ins for every download, a person typing `answers` in the menu."""
    recorder = Recorder(root / "site-packages")
    recorder.patch(monkeypatch)
    monkeypatch.setattr(steps, "installed_version", lambda name: recorder.torch)
    monkeypatch.setattr(steps, "install_from_code", lambda uv, folder, extras, *rest: None)
    monkeypatch.setattr(steps, "read_release", lambda root, base, folder: None)
    release = steps.Release("1.2.0", "u", None, {})
    monkeypatch.setattr(steps, "find_ready_made", lambda release_: steps.ReadyMade(release, "w", "a"))
    monkeypatch.setattr(steps, "install_ready_made", lambda uv, root, found, extras, *rest: True)
    monkeypatch.setattr(steps, "ensure_rust", lambda root: recorder(["ensure_rust"]))
    monkeypatch.setattr(steps, "compiler_problem", lambda: None)
    pending = iter(answers)
    args = steps.parse(["--uv", "uv", *argv])
    facts = _facts("12.8", ("NVIDIA GeForce RTX 3070", "8.6"))
    done = steps.setup(args, root, "unused", lambda: facts, person=True, ask=lambda prompt: next(pending))
    return done, recorder


def test_setup_installs_what_the_menu_says(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Off: graphics-card PyTorch (1); on: Rust (5 on Windows, 2 here) and the recordings.
    rust, recordings = ("5", "7") if steps.WINDOWS else ("2", "4")
    done, recorder = _setup_with(_project(tmp_path), monkeypatch, [f"1 {rust} {recordings}", ""])
    assert done.choices["rust"] and done.choices["recordings"] and not done.choices["gpu"]
    assert recorder.torch == "2.14.1+cpu"
    assert ["ensure_rust"] in recorder.commands
    assert [sys.executable, "-m", "nitro", "fetch-recordings"] in recorder.commands


def test_a_run_again_removes_what_was_switched_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _project(tmp_path)
    rustup = root / ".tools" / "cargo" / "bin" / ("rustup.exe" if steps.WINDOWS else "rustup")
    rustup.parent.mkdir(parents=True)
    rustup.write_bytes(b"")
    (root / ".tools" / "rustup").mkdir()
    recordings = steps.nitro_module("recordings")
    assert recordings is not None
    (root / "rocketsim_recordings").mkdir()
    for name, (size, _) in recordings.RECORDINGS.items():
        (root / "rocketsim_recordings" / name).write_bytes(bytes(size))
    (root / "rocketsim_recordings" / "mine.rlpr.zst").write_bytes(b"kept")
    rust, recordings_number = ("5", "7") if steps.WINDOWS else ("2", "4")
    done, recorder = _setup_with(root, monkeypatch, [f"{rust} {recordings_number}", ""])
    assert not done.choices["rust"] and not done.choices["recordings"]
    assert not (root / ".tools" / "cargo").exists() and not (root / ".tools" / "rustup").exists()
    assert sorted(path.name for path in (root / "rocketsim_recordings").iterdir()) == ["mine.rlpr.zst"]
    assert ["ensure_rust"] not in recorder.commands


def _finish(
    tmp_path: Path,
    choices: dict[str, bool],
    has: dict[str, bool] | None = None,
    windows: bool = True,
    person: bool = True,
    no_launch: bool = False,
    rlbot_switch: bool = False,
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
    """after_install with stand-ins: the scripts run (with their arguments) and the `nitro` commands run."""
    ran: list[tuple[str, ...]] = []
    commands: list[tuple[str, ...]] = []

    def run_script(folder: Path, script: str, *args: str) -> int:
        assert folder == tmp_path
        ran.append((script, *args))
        return 0

    def nitro(*args: str) -> int:
        commands.append(args)
        return 0

    found = _found(windows=windows, person=person, has=has or {})
    every = dict.fromkeys(steps.PARTS, False) | choices
    done = steps.Done(0, found, every)
    steps.make_shortcuts(tmp_path, done, run_script)
    steps.after_install(tmp_path, no_launch, done, rlbot_switch, run_script, nitro)
    return ran, commands


SHORTCUTS = "tools/app_shortcuts.ps1"
DASHBOARD = ("Shortcuts/shortcuts.ps1", "dashboard")


def test_after_the_install_the_shortcuts_and_rlbot_follow_the_choices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _finish(tmp_path, {"start_menu": True}) == ([(SHORTCUTS,), DASHBOARD], [])
    assert _finish(tmp_path, {"start_menu": True, "desktop": True})[0] == [(SHORTCUTS, "-Desktop"), DASHBOARD]
    assert _finish(tmp_path, {}, no_launch=True) == ([], []), "nothing chosen, nothing made"
    made = {"start_menu": True, "desktop": True}
    assert _finish(tmp_path, made, has=made) == ([DASHBOARD], []), "unchanged: not made again"
    assert _finish(tmp_path, {}, has=made)[0] == [(SHORTCUTS, "-Remove"), DASHBOARD]
    assert _finish(tmp_path, {"start_menu": True}, has=made)[0] == [(SHORTCUTS,), DASHBOARD]
    # RLBot v5 with its own installer when chosen and not installed.
    assert _finish(tmp_path, {"rlbot": True}) == ([DASHBOARD], [("install-rlbot",)])
    assert _finish(tmp_path, {"rlbot": True}, has={"rlbot": True}) == ([DASHBOARD], [])
    # Without a person: what the switches chose, and the dashboard is not opened.
    assert _finish(tmp_path, {"rlbot": True}, person=False) == ([], [("install-rlbot",)])
    # Off Windows: nothing; --rlbot says where to look.
    assert _finish(tmp_path, {}, windows=False, rlbot_switch=True) == ([], [])
    assert "rlbot.org" in capsys.readouterr().out


def test_a_failed_rlbot_install_says_what_to_do_and_the_switches_reach_the_steps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    done = steps.Done(0, _found(person=False), dict.fromkeys(steps.PARTS, False) | {"rlbot": True})
    steps.after_install(tmp_path, True, done, False, lambda *args: 0, lambda *args: 1)
    out = capsys.readouterr().out
    assert "SETUP NOTE: RLBot was not installed" in out and '"Install RLBot v5"' in out
    assert "nitro install" not in out, "a button, not a command"
    ps1 = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    for switch, option in (
        ("RLBot", "--rlbot"),
        ("NoRLBot", "--no-rlbot"),
        ("Desktop", "--desktop"),
        ("NoShortcuts", "--no-shortcuts"),
        ("Dev", "--dev"),
        ("Recordings", "--recordings"),
        ("CPU", "--cpu"),
    ):
        assert f"[switch]${switch}" in ps1 and f"if (${switch}) {{ $steps += '{option}' }}" in ps1, switch
        assert f".PARAMETER {switch}\n" in ps1
        steps.parse(["--uv", "uv", option])
    sh = (PROJECT / "install.sh").read_text(encoding="utf-8")
    assert "--cpu" in sh and "--recordings" in sh


def test_a_redirected_install_has_no_person_to_ask(tmp_path: Path) -> None:
    """Run with its output to a file, the installer is not interactive."""
    code = "import sys; sys.path.insert(0, sys.argv[1]); import install_steps as s; print(s.interactive())"
    done = subprocess.run(
        [sys.executable, "-c", code, str(PROJECT / "tools")],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert done.stdout.strip() == "False", done.stderr


def test_main_keeps_everything_in_the_folder_and_says_why_it_stopped(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def stop(args: Namespace, releases: str, person: bool) -> int:
        raise steps.Stop("no network")

    monkeypatch.setattr(steps, "setup", stop)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(os, "chdir", lambda path: None)
    assert steps.main(["--uv", "uv"]) == 1
    assert "SETUP STOPPED: no network" in capsys.readouterr().out
    assert os.environ["UV_CACHE_DIR"] == str(PROJECT / ".cache" / "uv")


def test_too_little_disk_space_stops_before_downloading_and_a_full_disk_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The space this install adds is checked before anything downloads; a step that fails with the disk
    nearly full says the disk is full, not the network or the antivirus."""
    gpu, cpu = f"{steps.TORCH_VERSION}+cu126", f"{steps.TORCH_VERSION}+cpu"
    first = _found()
    assert steps.space_needed_gb(first, {"gpu": True}, "", gpu) == pytest.approx(9.5)
    assert steps.space_needed_gb(first, {"rust": True}, "", cpu) == pytest.approx(3.5)
    again = _found(first=False, has={"torch": True, "gpu": True, "rust": True})
    assert steps.space_needed_gb(again, {"gpu": True, "rust": True}, gpu, gpu) == 0
    root = Path.cwd()
    steps.check_space(root, 9.5, free=20.0)
    steps.check_space(root, 0, free=0.1)
    with pytest.raises(steps.Stop, match=r"needs about 10 GB more on .*which has 4\.0 GB free"):
        steps.check_space(root, 9.5, free=4.0)
    assert steps.failure_hint(root) == steps.DOWNLOAD_HINT
    monkeypatch.setattr(steps, "free_gb", lambda folder: 0.2)
    assert "is full" in steps.failure_hint(root) and "Antivirus" not in steps.failure_hint(root)
    with pytest.raises(steps.Stop, match="is full"):
        steps.run([sys.executable, "-c", "raise SystemExit(1)"], minutes=1)
    assert steps.out_of_space(OSError(28, "No space left on device"))
    assert not steps.out_of_space(OSError(13, "Permission denied"))


def test_the_windows_installer_warns_of_onedrive_and_long_paths_and_checks_the_disk() -> None:
    """install.ps1, before downloading: a folder OneDrive syncs and a very long path are said (a person may
    go on; the setup wizard and updates, which pass -Parts, are never asked), too little room stops it, and a
    uv step that fails with the disk full says so instead of the network hint."""
    ps1 = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        assert f"$env:{name}" in ps1
    assert "$PSScriptRoot.Length -gt 80" in ps1
    assert "-not $PSBoundParameters.ContainsKey('Parts') -and -not [Console]::IsInputRedirected" in ps1
    assert ps1.index("Get-FreeGB\nif ($free -ge 0 -and $free -lt 1)") < ps1.index("download helper uv")
    assert ps1.count("$(Get-FailureHint)") == 2 and '$DownloadHint"' not in ps1
    assert "{ Get-FailureHint } else { $HelpHint }" in ps1, "network advice only for a network failure"
    assert "The disk with NitroLearn's folder is full." in ps1


def test_a_full_disk_mid_install_stops_with_a_plain_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def full(args: Namespace, releases: str, person: bool) -> Any:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(steps, "setup", full)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(os, "chdir", lambda path: None)
    assert steps.main(["--uv", "uv"]) == 1
    assert "SETUP STOPPED: The disk with NitroLearn's folder" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("err", "said"),
    [
        (PermissionError(13, "Access is denied", "core.pyd"), "A file in NitroLearn's folder is in use."),
        (KeyError("wheel"), "Something unexpected stopped setup. Your bots are safe."),
    ],
)
def test_any_error_stops_setup_in_plain_words_with_its_trace_in_the_log(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], err: Exception, said: str
) -> None:
    def broken(args: Namespace, releases: str, person: bool) -> Any:
        raise err

    monkeypatch.setattr(steps, "setup", broken)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(os, "chdir", lambda path: None)
    assert steps.main(["--uv", "uv"]) == 1
    details, stopped = capsys.readouterr().out.split("SETUP STOPPED: ")
    assert stopped.startswith(said) and "Error" not in stopped and "Traceback" in details


def test_a_run_by_hand_keeps_its_log_and_the_technical_words_only_there(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with steps.logged(tmp_path, by_hand=True):
        steps.note("shown \u0141")
        steps.detail("os error 5")
    steps.note("after")
    log = (tmp_path / steps.LOG).read_text(encoding="utf-8")
    assert "    shown \u0141\n    Details: os error 5\n" in log and "after" not in log
    out = capsys.readouterr().out
    assert "shown" in out and "after" in out and "os error" not in out
    with steps.logged(tmp_path / "gone", by_hand=True):
        steps.note("no log, no harm")
    assert "no harm" in capsys.readouterr().out


def test_the_arena_files_are_tried_again_then_the_note_names_the_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    codes = [1, 0]
    monkeypatch.setattr(steps.time, "sleep", waits.append)
    monkeypatch.setattr(steps, "run", lambda *args, **kwargs: codes.pop(0))
    assert steps.fetch_arena() and waits == [steps.ARENA_WAITS[0]]
    codes = [1, 1, 1]
    assert not steps.fetch_arena() and codes == [], "three tries in all"
    assert '"Get the arena files"' in steps.NO_ARENA and "nitro " not in steps.NO_ARENA
    problems = (PROJECT / "python" / "nitro" / "problems.py").read_text(encoding="utf-8")
    assert '"Get the arena files"' in problems and '"Repair NitroLearn"' in problems, "the window's own names"


def test_a_failed_final_check_still_makes_the_shortcuts_and_rlbot(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The final check finding a problem skips nothing: the shortcuts and RLBot chosen are made and NitroLearn
    opens, where Check this PC has the buttons. The installer ends with its own code for "installed, but"."""
    choices = dict.fromkeys(steps.PARTS, False) | {"start_menu": True, "rlbot": True}
    finished: list[Any] = []
    monkeypatch.setattr(steps, "make_shortcuts", lambda root, done: finished.append("shortcuts"))
    for doctor in (0, 1):
        monkeypatch.setattr(
            steps,
            "setup",
            lambda args, releases, person, doctor=doctor: steps.Done(doctor, _found(), choices),
        )
        monkeypatch.setattr(steps, "write_record", lambda root, chosen: None)
        monkeypatch.setattr(
            steps,
            "after_install",
            lambda root, no_launch, done, rlbot: finished.append((no_launch, done.code)),
        )
        monkeypatch.setattr(os, "environ", dict(os.environ))
        monkeypatch.setattr(os, "chdir", lambda path: None)
        code = steps.main(["--uv", "uv"])
        assert code == (0 if doctor == 0 else steps.CHECK_FAILED)
    assert finished == ["shortcuts", (False, 0), "shortcuts", (False, 1)], "NitroLearn opens both times"
    out = capsys.readouterr().out
    assert "NitroLearn is installed, but its final check" in out, "the setup wizard reads this line"
    assert '"Check this PC" at the top' in out and "nitro doctor" not in out and "fix:" not in out
    cmd = (PROJECT / "Install NitroLearn.cmd").read_text(encoding="utf-8")
    assert f'"%CODE%"=="{steps.CHECK_FAILED}"' in cmd, "the window says what really happened"


@pytest.mark.parametrize("made", ["start_menu", "desktop", "folder"])
def test_setup_ends_by_naming_what_really_opens_nitrolearn(
    made: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The shortcuts that are there after the install, not the ones asked for (a shortcut of that name can
    open another NitroLearn and stay), in the log's last words and for the wizard's last page."""
    (tmp_path / ".tools").mkdir()
    choices = dict.fromkeys(steps.PARTS, False) | {"start_menu": True, "desktop": True}

    def shortcuts(root: Path, done: Any) -> None:
        link = tmp_path / f"{made}.lnk"
        link.touch()
        record = {"shortcuts": [str(link)], "desktop": str(link) if made == "desktop" else None}
        if made != "folder":
            (tmp_path / steps.SHORTCUTS_RECORD).write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(steps, "ROOT", tmp_path)
    monkeypatch.setattr(steps, "WINDOWS", True)
    monkeypatch.setattr(steps, "make_shortcuts", shortcuts)
    monkeypatch.setattr(steps, "after_install", lambda *args: None)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(os, "chdir", lambda path: None)
    for code in (0, 1):
        done = steps.Done(code, _found(), choices)
        monkeypatch.setattr(steps, "setup", lambda args, releases, person, done=done: done)
        monkeypatch.setattr(steps, "PROGRESS", [True])
        steps.install(steps.parse(["--uv", "uv", "--progress"]), env={})
        out = capsys.readouterr().out
        assert f"@@nitro open {made}\n" in out
        last = out.strip().splitlines()[-1]
        assert ("Start menu" in last) == (made == "start_menu")
        assert ("on the desktop" in last) == (made == "desktop")
        assert '"Open the dashboard" in the Shortcuts folder' in last
        assert (str(tmp_path) in last) == (made == "folder"), "with no shortcut, where the folder is"


def test_a_run_again_after_an_unfinished_install_keeps_its_choices() -> None:
    """Parts chosen at the last install but not made (it stopped first) start ticked on a run again."""
    found = _found(first=False, has={"torch": True, "gpu": True})
    recorded = {"rlbot": True, "start_menu": True, "desktop": False, "recordings": True}
    wishes = steps.default_wishes(found, recorded)
    assert _parts(steps.effective(found, wishes)) == {"gpu", "rlbot", "start_menu", "recordings"}
    alone = _found(first=False, person=False, has={"torch": True, "gpu": True})
    assert steps.default_wishes(alone, recorded)["start_menu"], "also without a person to ask"


def test_a_step_reads_no_input_and_a_stalled_or_failed_download_says_what_holds_it_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    python = sys.executable
    assert steps.run([python, "-c", "import sys; sys.exit(0 if sys.stdin.read() == '' else 3)"]) == 0
    sleeper = [python, "-c", "import time; time.sleep(60)"]
    with pytest.raises(
        steps.Stop, match=r"^This step did not work: it took too long, so it was stopped\. Check the internet"
    ) as slow:
        steps.run(sleeper, minutes=0.02)
    assert "stopped after 0.02 minutes" in slow.value.detail
    assert steps.run(sleeper, check=False, minutes=0.02) == steps.TIMED_OUT
    assert "An antivirus" in capsys.readouterr().out
    with pytest.raises(steps.Stop) as plain:
        steps.run([python, "-c", "raise SystemExit(2)"], minutes=1)
    said = str(plain.value)
    assert "see above" not in said and "code 2" not in said and "something unexpected" in said
    assert "ended with code 2 and gave no reason" in plain.value.detail
    assert "antivirus" not in said, "the network's usual causes only for a network failure"
    cut = "import sys; print('error: Failed to fetch: `https://x.org/a`')"
    cut += "; print('  Caused by: Connection reset'); sys.exit(2)"
    with pytest.raises(steps.Stop, match=r"cut off.*An antivirus"):
        steps.run([python, "-c", cut], minutes=1)
    missing = (tmp_path / "missing.whl").as_uri()
    with pytest.raises(steps.Stop, match=r"could not be downloaded\. .*An antivirus"):
        steps.fetch_checked(missing, "0" * 64, tmp_path / "out.whl")


def test_every_uv_call_has_the_folder_settings_and_the_system_certificates() -> None:
    """uv uses the computer's own certificate store (antivirus and company proxies sign HTTPS with a root
    that is only there), and both installers set the folder's settings before their first uv call, which
    runs with a time limit and nothing to read on its input."""
    assert steps.folder_env(Path("/nitro"), True)["UV_SYSTEM_CERTS"] == "1"
    assert steps.folder_env(Path("/nitro"), False)["UV_SYSTEM_CERTS"] == "1"
    ps1 = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    sh = (PROJECT / "install.sh").read_text(encoding="utf-8")
    assert ps1.index(". (Join-Path $PSScriptRoot 'tools\\env.ps1')") < ps1.index("& $Uv")
    assert sh.index('. "$root/tools/env.sh"') < sh.index("    get_uv\n")
    calls = [line.strip() for line in ps1.splitlines() if re.search(r"(?:& \$Uv|Invoke-Uv) ", line)]
    assert calls == [
        "$said = (& $Uv --version 2>$null) -join ' '",
        "Invoke-Uv 15 'Installing Python' @('python', 'install', $PythonVersion)",
        "Invoke-Uv 10 'Setting up Python' @('venv', '--seed', '--python', $PythonVersion, '.venv')",
    ]
    assert "RedirectStandardInput = $true" in ps1 and "AddMinutes($Minutes)" in ps1
    assert re.findall(r'^\s+(?:limited \d+ "[^"]+" )?"\$uv" (\w+)', sh, re.MULTILINE) == ["python", "venv"]
    assert re.findall(r'limited (\d+) "[^"]+" "\$uv"', sh) == ["15", "10"]
    said = re.search(r"^\$DownloadHint = '(.*)'$", ps1, re.MULTILINE)
    assert said is not None and said[1].replace("''", "'") == steps.DOWNLOAD_HINT
    assert f'DOWNLOAD_HINT="{steps.DOWNLOAD_HINT}"' in sh


# ---------- install.sh ----------

INSTALL_SH = PROJECT / "install.sh"
NO_RELEASE = "file:///nonexistent/v{version}/"  # no release of NitroLearn's to download from


def _no_release() -> dict[str, str]:
    return {**os.environ, "NITRO_RELEASES": NO_RELEASE}


bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="install.sh is for Linux"
)


def _stub(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


@bash
def test_install_sh_puts_uv_python_and_the_venv_inside_the_folder(tmp_path: Path) -> None:
    """install.sh with a stand-in uv (it records what it was asked and makes .venv) and stand-in steps:
    every folder uv and the steps use is inside NitroLearn's, and nothing is written to the home folder."""
    root = tmp_path / "Nitro Learn"  # a space in the path
    (root / "tools").mkdir(parents=True)
    shutil.copy(INSTALL_SH, root / "install.sh")
    shutil.copy(PROJECT / "tools" / "env.sh", root / "tools" / "env.sh")
    log = tmp_path / "uv.log"
    uv = _stub(
        tmp_path / "uv",
        f"""echo "$* | $UV_PYTHON_INSTALL_DIR | $UV_CACHE_DIR | $UV_PYTHON_INSTALL_BIN" >> "{log}"
case "$1" in
  --version) echo "uv 0.11.32 (stand-in)" ;;
  venv) mkdir -p .venv/bin && ln -s "{sys.executable}" .venv/bin/python
        echo "home = $UV_PYTHON_INSTALL_DIR/cpython-3.11/bin" > .venv/pyvenv.cfg ;;
esac
""",
    )
    (root / "tools" / "install_steps.py").write_text(
        "import json, os, sys\n"
        "json.dump({'argv': sys.argv[1:], 'env': dict(os.environ)}, open(sys.argv[0] + '.json', 'w'))\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "PATH": os.environ["PATH"], "NITRO_UV": str(uv), "NITRO_RELEASES": NO_RELEASE}
    done = subprocess.run(
        ["bash", str(root / "install.sh"), "--torch", "cpu"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    seen = json.loads((root / "tools" / "install_steps.py.json").read_text(encoding="utf-8"))
    placed = root / ".tools" / "uv" / "uv"
    assert seen["argv"] == ["--uv", str(placed), "--torch", "cpu"] and placed.is_file()
    for name in (
        "UV_PYTHON_INSTALL_DIR",
        "UV_CACHE_DIR",
        "UV_TOOL_DIR",
        "CARGO_HOME",
        "RUSTUP_HOME",
        "TMPDIR",
    ):
        assert Path(seen["env"][name]).is_relative_to(root), name
    calls = log.read_text(encoding="utf-8").splitlines()
    assert calls[0].startswith(f"python install 3.11 | {root}/.tools/python | {root}/.cache/uv | 0")
    assert any(call.startswith("venv --seed --python 3.11 .venv") for call in calls)
    assert list(home.iterdir()) == [], "nothing in the home folder"

    # Run again: .venv works, so it is kept.
    log.unlink()
    done = subprocess.run(
        ["bash", str(root / "install.sh")], env=env, capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0 and not any(c.startswith("venv") for c in log.read_text().splitlines())
    # A .venv made from a Python outside the folder (an earlier, system-Python install) is made again.
    (root / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    done = subprocess.run(
        ["bash", str(root / "install.sh")], env=env, capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0 and "uses a Python outside this folder" in done.stdout
    assert ".tools/python" in (root / ".venv" / "pyvenv.cfg").read_text(encoding="utf-8")


@bash
def test_install_sh_refuses_a_download_that_does_not_match_its_hash(tmp_path: Path) -> None:
    fake = tmp_path / "uv.whl"
    fake.write_bytes(b"not uv")
    script = (
        f'source "{INSTALL_SH}"; root="{tmp_path}"; uv="{tmp_path}/.tools/uv/uv"; UV_URL="{fake.as_uri()}"; '
        "get_uv"
    )
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=60, check=False, env=_no_release()
    )
    assert done.returncode == 1 and "did not match its SHA-256 hash" in done.stderr
    assert not (tmp_path / ".tools" / "uv" / "uv").exists()


@bash
def test_install_sh_takes_uv_and_python_from_a_folder_of_the_release_files(tmp_path: Path) -> None:
    """uv and Python from `release-files` (or --bundles) before anything is downloaded, each checked against
    its pin; Python is laid out as uv's mirror folder expects."""
    files = tmp_path / "release-files"
    files.mkdir()
    wheel = files / "uv-stand-in.whl"
    with zipfile.ZipFile(wheel, "w") as out:
        out.writestr("uv-0.11.32.data/scripts/uv", "#!/bin/sh\necho uv 0.11.32\n")
    python = files / "python-3.11.15-linux-x64.tar.gz"
    python.write_bytes(b"python")
    sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    py_sha = hashlib.sha256(b"python").hexdigest()
    script = (
        f'source "{INSTALL_SH}"; root="{tmp_path}"; uv="{tmp_path}/.tools/uv/uv"; UV_WHEEL=uv-stand-in.whl; '
        f"UV_SHA256={sha}; PYTHON_SHA256={py_sha}; UV_URL=file:///nonexistent; "
        f'UV_PYTHON_INSTALL_DIR="{tmp_path}/.tools/python"; find_release_files; get_uv; python_mirror; '
        'echo "mirror=${UV_PYTHON_INSTALL_MIRROR:-}"'
    )
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=60, check=False, env=_no_release()
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / ".tools" / "uv" / "uv").read_text().startswith("#!/bin/sh")
    mirror = tmp_path / ".tmp" / "python-mirror"
    assert f"mirror=file://{mirror}" in done.stdout
    placed = (
        mirror / "20260718" / "cpython-3.11.15+20260718-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
    )
    assert placed.read_bytes() == b"python"
    # A copy that does not match its pin is never used; uv then downloads Python itself.
    python.write_bytes(b"changed")
    shutil.rmtree(tmp_path / ".tmp")
    done = subprocess.run(
        ["bash", "-c", script.replace("get_uv; ", "")], capture_output=True, text=True, timeout=60,
        check=False, env=_no_release(),
    )  # fmt: skip
    assert done.returncode == 0 and "mirror=\n" in done.stdout + "\n" and not mirror.exists()
    # --bundles names another folder.
    script = f'source "{INSTALL_SH}"; root="{tmp_path}"; find_release_files --cpu --bundles /else; '
    script += "echo $release_files"
    said = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, check=False)
    assert said.stdout.strip() == "/else"


@bash
def test_install_sh_stops_a_stalled_or_failed_step_with_a_plain_message(tmp_path: Path) -> None:
    for fake, said in (
        ("timeout() { return 124; }; ", "Thing took too long, so it was stopped. Check the"),
        ("", "Thing did not work (the lines above say more). Check the internet connection. An antivirus"),
    ):
        script = f'source "{INSTALL_SH}"; {fake}limited 1 "Thing" false'
        done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, check=False)
        assert done.returncode == 1 and said in done.stderr, done.stderr
    script = f'source "{INSTALL_SH}"; limited 1 "Reading" bash -c \'read -r line && exit 3 || exit 0\''
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, "nothing to read on its input"


def _pypi_reachable() -> bool:
    try:
        with urllib.request.urlopen("https://pypi.org/simple/uv/", timeout=10):
            return True
    except OSError:
        return False


@bash
def test_install_sh_downloads_the_pinned_uv_from_pypi(tmp_path: Path) -> None:
    """The real download (27 MB): uv's package on PyPI matches the pinned hash and its uv runs."""
    if not _pypi_reachable():
        pytest.skip("PyPI cannot be reached from here")
    script = f'source "{INSTALL_SH}"; root="{tmp_path}"; uv="{tmp_path}/.tools/uv/uv"; get_uv'
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=600, check=False, env=_no_release()
    )
    assert done.returncode == 0, done.stdout + done.stderr
    said = subprocess.run(
        [str(tmp_path / ".tools" / "uv" / "uv"), "--version"], capture_output=True, text=True
    )
    assert said.stdout.startswith("uv 0.11.32")
    assert not list((tmp_path / ".tmp").iterdir()), "the download is cleaned up"


# ---------- a folder whose name has letters outside the ANSI code page ----------


def _program(subsystem: int) -> bytes:
    """The start of a Windows program: its MZ header pointing at a PE header with this subsystem."""
    head = bytearray(512)
    head[0:2] = b"MZ"
    pe = 0x80
    head[0x3C:0x40] = pe.to_bytes(4, "little")
    head[pe : pe + 4] = b"PE\0\0"
    head[pe + 24 : pe + 26] = (0x20B).to_bytes(2, "little")  # PE32+
    head[pe + 24 + 68 : pe + 24 + 70] = subsystem.to_bytes(2, "little")
    return bytes(head)


def test_the_windowless_python_is_made_a_windowed_program(tmp_path: Path) -> None:
    """uv's .venv\\Scripts\\pythonw.exe is a console program that starts python.exe, which opened an empty
    console window behind the dashboard: it is replaced by Python's own windowed launcher for environments."""
    base = tmp_path / "base"
    launcher = base / "Lib" / "venv" / "scripts" / "nt" / "pythonw.exe"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes(_program(steps.GUI_PROGRAM) + b"launcher")
    venv = tmp_path / "José-Łódź" / ".venv"
    scripts = venv / "Scripts"
    scripts.mkdir(parents=True)
    windowless = scripts / "pythonw.exe"
    windowless.write_bytes(_program(steps.CONSOLE_PROGRAM) + b"trampoline")
    assert steps.program_subsystem(windowless) == steps.CONSOLE_PROGRAM
    assert steps.windowless_python(venv, base) == "fixed"
    assert windowless.read_bytes() == launcher.read_bytes()
    assert sorted(path.name for path in scripts.iterdir()) == ["pythonw.exe"], "nothing left beside it"
    assert steps.windowless_python(venv, base) == "fine", "a windowed pythonw.exe stays as it is"
    # A console pythonw.exe with no windowed launcher to take its place stays, and the reason is given.
    windowless.write_bytes(_program(steps.CONSOLE_PROGRAM))
    launcher.write_bytes(_program(steps.CONSOLE_PROGRAM))
    assert "not Python's windowed launcher" in steps.windowless_python(venv, base)
    assert steps.program_subsystem(windowless) == steps.CONSOLE_PROGRAM
    assert steps.program_subsystem(tmp_path / "missing.exe") is None
    (tmp_path / "text.exe").write_bytes(b"MZ not a program")
    assert steps.program_subsystem(tmp_path / "text.exe") is None


def test_the_record_names_the_desktop_shortcut(tmp_path: Path) -> None:
    """With the user's own Start menu shortcut left alone (not recorded), the desktop one is the only one
    recorded: the record names it, so it is not taken for the Start menu one."""
    from nitro.dashboard import winapp

    start, desktop = tmp_path / "Programs" / "NitroLearn.lnk", tmp_path / "Desktop" / "NitroLearn.lnk"
    for link in (start, desktop):
        link.parent.mkdir()
        link.write_bytes(b"lnk")
    assert winapp.SHORTCUTS == steps.SHORTCUTS_RECORD
    winapp.record_shortcuts(tmp_path, [desktop], desktop=True)
    assert steps.shortcuts_made(tmp_path) == (False, True)
    winapp.record_shortcuts(tmp_path, [start])
    assert steps.shortcuts_made(tmp_path) == (True, True)
    desktop.unlink()
    assert steps.shortcuts_made(tmp_path) == (True, False)


def test_a_deleted_shortcut_counts_as_missing_and_is_made_again(tmp_path: Path) -> None:
    """The shortcuts present are the recorded .lnk files still on disk, not only the recorded choice."""
    start, desktop = tmp_path / "Programs" / "NitroLearn.lnk", tmp_path / "Desktop" / "NitroLearn.lnk"
    for link in (start, desktop):
        link.parent.mkdir()
        link.write_bytes(b"lnk")
    record = tmp_path / steps.SHORTCUTS_RECORD
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"shortcuts": [str(start), str(desktop)]}), encoding="utf-8")
    assert steps.shortcuts_made(tmp_path) == (True, True)
    start.unlink()
    assert steps.shortcuts_made(tmp_path) == (False, True)
    has = dict(zip(("start_menu", "desktop"), steps.shortcuts_made(tmp_path), strict=True))
    wanted = {"start_menu": True, "desktop": True}
    assert _finish(tmp_path, wanted, has=has)[0] == [(SHORTCUTS, "-Desktop"), DASHBOARD]
    desktop.unlink()
    has = dict(zip(("start_menu", "desktop"), steps.shortcuts_made(tmp_path), strict=True))
    assert _finish(tmp_path, {"start_menu": True}, has=has)[0] == [(SHORTCUTS,), DASHBOARD]
    record.write_text(json.dumps({"shortcuts": [7]}), encoding="utf-8")
    assert steps.shortcuts_made(tmp_path) == (False, False)


def test_the_cuda_cache_path_is_one_nvidias_driver_can_read(tmp_path: Path) -> None:
    """NVIDIA's driver reads CUDA_CACHE_PATH through an ANSI getenv: a path that is not plain ASCII becomes
    its 8.3 short form when that is ASCII, else it is not set (the driver's own folder is used)."""
    plain = str(tmp_path / "NitroLearn" / ".cache" / "cuda")
    env = {"CUDA_CACHE_PATH": plain, "TORCH_HOME": "x"}
    folder_env.native_safe(env, windows=True, short=lambda path: pytest.fail("ASCII needs no short form"))
    assert env["CUDA_CACHE_PATH"] == plain
    other = str(tmp_path / "José-Łódź" / "NitroLearn" / ".cache" / "cuda")
    env = {"CUDA_CACHE_PATH": other}
    folder_env.native_safe(
        env, windows=True, short=lambda path: "D:\\NITROT~1\\JOSE-~1\\NITROL~1\\.cache\\cuda"
    )
    assert env == {"CUDA_CACHE_PATH": "D:\\NITROT~1\\JOSE-~1\\NITROL~1\\.cache\\cuda"}
    assert Path(other).is_dir(), "made first: only a folder that exists has a short form"
    for short in (lambda path: None, lambda path: path):  # no short names on the drive, or not ASCII either
        env = {"CUDA_CACHE_PATH": other, "TORCH_HOME": other}
        folder_env.native_safe(env, windows=True, short=short)
        assert env == {"TORCH_HOME": other}, "Python reads the others: they stay"
    env = {"CUDA_CACHE_PATH": other}
    folder_env.native_safe(env, windows=False)
    assert env == {"CUDA_CACHE_PATH": other}, "only Windows has the ANSI code page"
    assert folder_env.short_path(other) is None or sys.platform == "win32"
    # The folder's environment as the installer and the dashboard apply it.
    root = tmp_path / "Łódź"
    env = {"PATH": "elsewhere"}
    folder_env.apply(root, env, windows=True)
    assert "CUDA_CACHE_PATH" not in env or env["CUDA_CACHE_PATH"].isascii()
    assert env["TORCH_HOME"] == str(root / ".cache" / "torch")
    ps1 = (PROJECT / "tools" / "env.ps1").read_text(encoding="utf-8")
    assert "Scripting.FileSystemObject" in ps1 and "Remove-Item Env:\\CUDA_CACHE_PATH" in ps1
    assert ps1.index("Remove-Item Env:\\CUDA_CACHE_PATH") > ps1.index("$env:CUDA_CACHE_PATH = Join-Path")
    init = (PROJECT / "python" / "nitro" / "__init__.py").read_text(encoding="utf-8")
    assert "_folder_env.native_safe(_os.environ)" in init, "every NitroLearn process, before PyTorch"


SHIPPED_SCRIPTS = sorted(
    path
    for pattern in ("*.cmd", "*.ps1", "Shortcuts/*.cmd", "Shortcuts/*.ps1", "tools/*.ps1", "installer/*.iss")
    for path in PROJECT.glob(pattern)
)


def test_scripts_carry_no_letters_a_code_page_could_change() -> None:
    """Windows PowerShell 5.1 reads a .ps1 without a byte-order mark in the ANSI code page and cmd.exe reads a
    .cmd in the console's OEM code page: they are plain ASCII, and every path in a .cmd comes from where the
    file is (%~dp0), never a folder name written into it."""
    assert len(SHIPPED_SCRIPTS) >= 10
    for path in SHIPPED_SCRIPTS:
        text = path.read_text(encoding="utf-8")
        assert text.isascii(), path
        if path.suffix == ".cmd":
            assert not re.search(r"[A-Za-z]:\\", text), path


def test_paths_reach_windows_powershell_without_an_ansi_round_trip() -> None:
    """Files the PowerShell scripts read are read as UTF-8; the shortcuts are made through IShellLinkW, not
    WScript.Shell (whose shortcut object takes paths through the ANSI code page)."""
    for path in SHIPPED_SCRIPTS:
        if path.suffix != ".ps1":
            continue
        text = path.read_text(encoding="utf-8")
        for line in re.findall(r"^.*Get-Content.*$", text, re.MULTILINE):
            assert "-Encoding UTF8" in line, f"{path.name}: {line.strip()}"
        assert "-ComObject WScript.Shell" not in text, path
    shortcuts = (PROJECT / "tools" / "app_shortcuts.ps1").read_text(encoding="utf-8")
    assert "IShellLinkW" in shortcuts and "MarshalAs(UnmanagedType.LPWStr)" in shortcuts
    install = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    assert "Get-Content -Encoding UTF8 -LiteralPath $config" in install, "pyvenv.cfg as uv writes it"


# ---------- PyTorch's download: retries, other builds, and the reason a step stopped ----------

# uv's own words for the usual failures (uv 0.11.32, piped; its tree letters as plain() makes them).
UV_NO_BUILD = """\
Using Python 3.11.15 environment at: C:\\NitroLearn\\.venv
  \u00d7 No solution found when resolving dependencies:
  \u2570\u2500\u25b6 Because there is no version of torch==2.14.1+cu128 and you require
      torch==2.14.1+cu128, we can conclude that your requirements are
      unsatisfiable.
"""
UV_CUT_OFF = """\
Resolved 1 package in 5ms
Downloading torch (2.4GiB)
  \u00d7 Failed to download `torch==2.14.1+cu130`
  \u251c\u2500\u25b6 Failed to write to the distribution cache
  \u251c\u2500\u25b6 error decoding response body
  \u251c\u2500\u25b6 request or response body error
  \u251c\u2500\u25b6 error reading a body from connection
  \u2570\u2500\u25b6 An existing connection was forcibly closed by the remote host. (os error 10054)
"""
UV_STALLED = """\
Downloading torch (2.4GiB)
  \u00d7 Failed to download `torch==2.14.1+cu126`
  \u251c\u2500\u25b6 Failed to extract archive: torch-2.14.1+cu126-cp311-cp311-win_amd64.whl
  \u251c\u2500\u25b6 I/O operation failed during extraction
  \u2570\u2500\u25b6 Failed to download distribution due to network timeout. Try increasing
      UV_HTTP_TIMEOUT (current value: 300s).
"""
UV_UNREACHABLE = """\
error: Request failed after 3 retries in 12.2s
  Caused by: Failed to fetch: `https://download.pytorch.org/whl/cu130/torch/`
  Caused by: error sending request for url (https://download.pytorch.org/whl/cu130/torch/)
  Caused by: client error (Connect)
  Caused by: dns error: No such host is known. (os error 11001)
"""
UV_SERVER = """\
error: Request failed after 3 retries in 9.1s
  Caused by: Failed to fetch: `https://download.pytorch.org/whl/cu130/torch/`
  Caused by: HTTP status server error (503 Service Unavailable) for url (https://download.pytorch.org/whl/cu130/torch/)
"""
UV_CERTIFICATE = """\
error: Request failed after 3 retries in 2.0s
  Caused by: Failed to fetch: `https://download.pytorch.org/whl/cu126/torch/`
  Caused by: error sending request for url (https://download.pytorch.org/whl/cu126/torch/)
  Caused by: client error (Connect)
  Caused by: invalid peer certificate: UnknownIssuer
"""
UV_DISK = """\
Downloading torch (2.4GiB)
  \u00d7 Failed to download `torch==2.14.1+cu126`
  \u251c\u2500\u25b6 Failed to extract archive: torch-2.14.1+cu126-cp311-cp311-win_amd64.whl
  \u2570\u2500\u25b6 There is not enough space on the disk. (os error 112)
"""
UV_LOCKED = """\
error: Failed to install: torch-2.14.1+cu126-cp311-cp311-win_amd64.whl (torch==2.14.1+cu126)
  Caused by: failed to remove file `C:\\NitroLearn\\.venv\\Lib\\site-packages\\torch\\lib\\c10.dll`:
The process cannot access the file because it is being used by another process. (os error 32)
"""
UV_NO_WINDOWS = """\
  \u00d7 No solution found when resolving dependencies:
  \u2570\u2500\u25b6 Because torch==2.14.1+rocm7.2 has no wheels with a matching platform
      tag (e.g., `win_amd64`) and you require torch==2.14.1+rocm7.2, we can
      conclude that your requirements are unsatisfiable.

hint: Wheels are available for `torch` (v2.14.1+rocm7.2) on the following platform: `manylinux_2_28_x86_64`
"""


def _ran(text: str, code: int = 1) -> Any:
    return steps.Ran(code, tuple(steps.plain(line) for line in text.splitlines()))


def test_uvs_output_is_shown_in_plain_letters() -> None:
    lines = _ran(UV_NO_BUILD).lines
    assert all(line.isascii() for line in lines), "the classic console showed uv's tree letters as ?"
    assert lines[1] == "  x No solution found when resolving dependencies:"
    assert lines[2].startswith("  -> Because there is no version")
    assert steps.plain("\x1b[31merror\x1b[0m: boom\r") == "error: boom"


def test_the_reason_a_uv_step_failed_is_said_in_plain_words(monkeypatch: pytest.MonkeyPatch) -> None:
    what = "Installing PyTorch 2.14.1+cu128"
    cases = {
        UV_NO_BUILD: ("missing", "there is no torch==2.14.1+cu128 to download"),
        UV_CUT_OFF: ("network", "the connection was cut off while downloading torch==2.14.1+cu130"),
        UV_STALLED: ("network", "the download of torch==2.14.1+cu126 stalled"),
        UV_UNREACHABLE: ("network", "download.pytorch.org could not be reached"),
        UV_SERVER: ("network", "download.pytorch.org answered with a server error (503 Service Unavailable)"),
        UV_CERTIFICATE: ("certificate", "the secure connection to download.pytorch.org was not trusted"),
        UV_DISK: ("disk", "the disk is full"),
        UV_LOCKED: ("locked", "a file in NitroLearn's folder could not be changed"),
        UV_NO_WINDOWS: ("missing", "torch==2.14.1+rocm7.2 has no files for this kind of PC (platform)"),
    }
    for output, (kind, reason) in cases.items():
        found = steps.failure(_ran(output), what, 120)
        assert found.kind == kind, output
        assert reason in found.reason, (found.reason, output)
        assert found.text.startswith(f"Installing PyTorch did not work: {steps.WHY[kind]}. "), found.text
        assert "2.14.1" not in found.text and "os error" not in found.text, "the exact reason is in the log"
        assert "see above" not in found.text and "\n" not in found.text, "one line for the setup wizard's box"
        network = kind in ("network", "certificate")
        assert ("An antivirus or a work" in found.text) == network, (kind, found.text)
    assert "is full" in steps.failure(_ran(UV_DISK), what, 120).text
    assert "Close NitroLearn" in steps.failure(_ran(UV_LOCKED), what, 120).text
    # Something else: uv's own last words, and where to ask.
    odd = steps.failure(_ran("error: Something new went wrong\n  Caused by: a detail"), what, 120)
    assert odd.kind == "other" and "Something new went wrong; a detail" in odd.reason
    assert "Something new" not in odd.text and "Discord" in odd.text and "install-log.txt" in odd.text
    assert "gave no reason" in steps.failure(steps.Ran(3), what, 120).reason
    stopped = steps.failure(steps.Ran(steps.TIMED_OUT, (), timed_out=True), what, 120)
    assert stopped.text.startswith("Installing PyTorch did not work: it took too long")
    assert "antivirus" in stopped.text and "after 120 minutes" in stopped.reason


class FakeUv:
    """Plays uv for the PyTorch install: `answers` maps a build to its outputs, one per try (0: it worked)."""

    def __init__(self, answers: dict[str, list[str | int]]) -> None:
        self.answers = {name: list(said) for name, said in answers.items()}
        self.tried: list[str] = []
        self.envs: list[Any] = []

    def __call__(
        self,
        command: Any,
        minutes: float | None = None,
        env: Any = None,
        heartbeat: str = "",
        writes_gb: float | None = None,
    ) -> Any:
        spec = next(str(part) for part in command if str(part).startswith("torch=="))
        build = spec.split("+")[1]
        self.tried.append(build)
        self.envs.append(env)
        said = self.answers[build].pop(0)
        return steps.Ran(0) if said == 0 else _ran(str(said))


def _fake_uv(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, list[str | int]]
) -> tuple[FakeUv, list[float]]:
    uv = FakeUv(answers)
    waits: list[float] = []
    monkeypatch.setattr(steps, "run_output", uv)
    monkeypatch.setattr(steps.time, "sleep", waits.append)
    monkeypatch.setattr(steps, "installed_version", lambda name: None)
    return uv, waits


@pytest.fixture
def wizard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Run by the setup wizard, in a folder of its own: the file its Cancel button makes."""
    monkeypatch.setattr(steps, "ROOT", tmp_path)
    monkeypatch.setattr(steps, "PROGRESS", [True])
    monkeypatch.setattr(steps, "LOOK_SECONDS", 0.05)
    file: Path = tmp_path / steps.STOP_FILE
    file.parent.mkdir()
    return file


def test_cancel_in_the_wizard_ends_the_running_step_at_once(wizard: Path) -> None:
    running = [sys.executable, "-c", "import time; print('on it', flush=True); time.sleep(60)"]
    threading.Timer(1.0, lambda: wizard.write_text("stop")).start()
    began = time.monotonic()
    with pytest.raises(steps.Stop, match="What was downloaded is kept"):
        steps.run_output(running, minutes=5, heartbeat="It")
    assert time.monotonic() - began < 20
    with pytest.raises(steps.Stop):
        steps.step("core", "start")  # nor does another step begin
    with pytest.raises(steps.Stop):
        steps.pause_for(60)  # nor does it wait for the internet to come back
    wizard.unlink()
    steps.step("core", "start")
    assert steps.run_output([sys.executable, "-c", "print('done')"]).lines == ("done",)


def test_nothing_looks_for_cancel_outside_the_wizard(wizard: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(steps, "PROGRESS", [False])
    wizard.write_text("stop")
    steps.step("core", "start")
    assert steps.run_output([sys.executable, "-c", "print('done')"]).code == 0


def test_a_step_that_goes_on_says_so_once_in_a_while(
    wizard: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Looking for Cancel twice a second must not say it twice a second."""
    monkeypatch.setattr(steps, "WIZARD_HEARTBEAT_SECONDS", 0.5)
    steps.run_output([sys.executable, "-c", "import time; time.sleep(1.8)"], heartbeat="PyTorch")
    assert 1 <= capsys.readouterr().out.count("PyTorch: still going") <= 3


def test_the_wizards_downloads_notice_cancel_and_a_connection_that_closes_early(
    wizard: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Answer(io.BytesIO):
        length = 0

        def __enter__(self) -> Answer:
            return self

        def __exit__(self, *args: object) -> None: ...

    whole, short = Answer(b"x" * 600_000), Answer(b"x" * 10)
    short.length = 599_990
    answers = [short, whole]
    monkeypatch.setattr(steps.urllib.request, "urlopen", lambda url, timeout: answers.pop(0))
    monkeypatch.setattr(steps, "pause_for", lambda seconds: None)
    assert steps.fetch("https://example.com/a") == b"x" * 600_000, "the short one is tried again"
    wizard.write_text("stop")
    answers = [Answer(b"x" * 600_000)]
    with pytest.raises(steps.Stop):
        steps.fetch("https://example.com/a")


def test_a_download_cut_off_is_tried_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    uv, waits = _fake_uv(monkeypatch, {"cu130": [UV_CUT_OFF, UV_STALLED, 0]})
    assert steps.install_torch(Path("uv"), ["cu130", "cu132"]) == "cu130"
    assert uv.tried == ["cu130", "cu130", "cu130"] and waits == list(steps.NETWORK_WAITS[:2])
    assert all(env["UV_HTTP_TIMEOUT"] == steps.UV_HTTP_TIMEOUT for env in uv.envs), "longer wait for data"
    assert all(env["UV_SYSTEM_CERTS"] == "1" for env in uv.envs if "UV_SYSTEM_CERTS" in os.environ)
    out = capsys.readouterr().out
    assert "cut off while downloading torch==2.14.1+cu130. Trying again in 15 seconds (try 2 of 4)" in out


def test_a_download_that_keeps_failing_stops_with_the_network_advice(monkeypatch: pytest.MonkeyPatch) -> None:
    uv, _ = _fake_uv(monkeypatch, {"cu126": [UV_UNREACHABLE] * steps.NETWORK_TRIES})
    with pytest.raises(steps.Stop) as stopped:
        steps.install_torch(Path("uv"), ["cu126", "cu130"])
    assert uv.tried == ["cu126"] * steps.NETWORK_TRIES, "a network failure never falls back to another build"
    said = str(stopped.value)
    assert said.startswith("Installing PyTorch did not work: the internet connection failed or was cut off.")
    assert "An antivirus" in said and "see above" not in said
    assert (
        stopped.value.detail == "Installing PyTorch 2.14.1+cu126: download.pytorch.org could not be reached"
    )


def test_a_build_pytorch_does_not_have_falls_through_to_the_next(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    uv, waits = _fake_uv(monkeypatch, {"cu130": [UV_NO_BUILD.replace("cu128", "cu130")], "cu132": [0]})
    assert steps.install_torch(Path("uv"), ["cu130", "cu132"]) == "cu132"
    assert uv.tried == ["cu130", "cu132"] and waits == [], "a missing build is not tried again"
    assert "PyTorch's site has no 2.14.1+cu130 build; trying the next one." in capsys.readouterr().out


def test_other_failures_stop_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    uv, waits = _fake_uv(monkeypatch, {"cu126": [UV_DISK]})
    with pytest.raises(steps.Stop, match=r"the disk is full.*is full"):
        steps.install_torch(Path("uv"), ["cu126", "cu130"])
    assert uv.tried == ["cu126"] and waits == []


def test_no_build_on_the_site_ends_on_the_processor_build_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = [UV_NO_BUILD.replace("cu128", name) for name in ("cu130", "cu132")]
    uv, _ = _fake_uv(monkeypatch, {"cu130": [missing[0]], "cu132": [missing[1]], "cpu": [0]})
    root = _project(tmp_path)
    monkeypatch.setattr(steps, "run", lambda *a, **k: 0)
    monkeypatch.setattr(steps, "install_from_code", lambda uv, folder, extras, *rest: None)
    monkeypatch.setattr(steps, "read_release", lambda root, base, folder: None)
    monkeypatch.setattr(steps, "keep_torch", lambda uv, variant: None)
    facts = _facts("13.0", ("NVIDIA GeForce RTX 5090", "12.0"))
    done = steps.setup(steps.parse(["--uv", "uv", "--progress"]), root, "unused", lambda: facts)
    assert uv.tried == ["cu130", "cu132", "cpu"] and done.choices["gpu"]
    out = capsys.readouterr().out
    assert (
        "SETUP NOTE: The files to train on this graphics card could not be found, so bots train on the" in out
    )
    note = next(line for line in out.splitlines() if line.startswith("SETUP NOTE"))
    assert "Your bots stay" in note and "cu130" not in note and "terminal" not in note
    assert "none of these builds: cu130, cu132" in out, "for the log"
    assert "-Torch cu130" in out or "--torch cu130" in out, "how to get the graphics-card build later"
    assert "@@nitro torch fail" in out
    steps.PROGRESS[0] = False


def test_a_forced_build_pytorch_does_not_have_is_said_with_the_ones_it_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_uv(monkeypatch, {"cu128": [UV_NO_BUILD], "cu126": [0]})
    site_builds = steps.site_builds
    monkeypatch.setattr(steps, "site_builds", lambda: ["cpu", "cu126", "cu130", "cu132"])
    assert steps.install_torch(Path("uv"), ["cu128", "cu126"], forced="cu128") == "cu126"
    out = capsys.readouterr().out
    assert (
        "Details: PyTorch 2.14.1 has no cu128 build on PyTorch's site; the builds it has for this PC: "
        "cpu, cu126, cu130, cu132" in out
    )
    assert "SETUP NOTE: The PyTorch version chosen earlier" in out and "nothing to do" in out
    # The listing itself, from the site's pages (no network here: a stand-in reads them).
    python = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    system = "win_amd64" if steps.WINDOWS else "manylinux_2_28_x86_64"
    pages = {
        variant: f'<a href="torch-2.14.1%2B{variant}-{python}-{python}-{system}.whl">x</a>'.encode()
        for variant in ("cpu", "cu126", "cu130")
    }
    pages["cu132"] = b'<a href="torch-2.15.0%2Bcu132-cp311-cp311-win_amd64.whl">other version</a>'
    read = lambda url: pages[url.split("/whl/")[1].split("/")[0]]  # noqa: E731
    assert site_builds(read) == ["cpu", "cu126", "cu130"]

    def offline(url: str) -> bytes:
        raise urllib.error.URLError("offline")

    assert site_builds(offline) is None


def test_the_nvidia_facts_come_from_nvidia_smi_or_from_windows_list(monkeypatch: pytest.MonkeyPatch) -> None:
    class Finder:
        def __init__(self) -> None:
            self.smi: str | None = "nvidia-smi"
            self.listed: list[str] = []

        def find(self) -> str | None:
            return self.smi

        def adapters(self) -> list[str]:
            return self.listed

    finder = Finder()
    monkeypatch.setattr(steps, "nitro_module", lambda name: finder)
    answers: dict[str, Any] = {}

    def smi(path: str, *args: str) -> Any:
        said = answers.get(args[0] if args else "")
        return None if said is None else subprocess.CompletedProcess([path], said[0], said[1], "")

    monkeypatch.setattr(steps, "_smi", smi)
    answers[""] = (0, SMI_HEADER.format(cuda="13.0"))
    answers["--query-gpu=name,compute_cap"] = (0, SMI_TWO_CARDS)
    facts = steps.nvidia_facts()
    assert facts is not None and facts.answered and facts.driver_cuda == (13, 0) and len(facts.cards) == 2
    # An old driver that cannot be asked for compute_cap: the names alone.
    answers["--query-gpu=name,compute_cap"] = (2, "Field compute_cap is not a valid field")
    answers["--query-gpu=name"] = (0, "NVIDIA GeForce RTX 5070\n")
    facts = steps.nvidia_facts()
    assert facts is not None and facts.cards == (steps.Card("NVIDIA GeForce RTX 5070", None),)
    # nvidia-smi that cannot reach the driver, or none at all: Windows' own list decides.
    answers[""] = (9, "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.")
    assert steps.nvidia_facts() is None
    finder.listed = ["an NVIDIA graphics card"]
    facts = steps.nvidia_facts()
    assert facts is not None and not facts.answered and facts.cards[0].name == "an NVIDIA graphics card"
    finder.smi = None
    assert steps.nvidia_facts() == facts


def test_the_setup_wizard_hears_from_a_long_download_more_often(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert steps.WIZARD_HEARTBEAT_SECONDS <= 15
    monkeypatch.setattr(steps, "WIZARD_HEARTBEAT_SECONDS", 0.1)
    monkeypatch.setattr(steps, "PROGRESS", [False])
    quiet = [sys.executable, "-c", "import time; time.sleep(0.6)"]
    steps.run_output(quiet, heartbeat="PyTorch", writes_gb=9)
    assert "still going" not in capsys.readouterr().out, "a console install: once a minute"
    steps.PROGRESS[0] = True
    steps.run_output(quiet, heartbeat="PyTorch", writes_gb=9)
    assert "PyTorch: still going, less than a minute so far" in capsys.readouterr().out


def test_setup_asks_the_installed_nitrolearn_about_webview2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its sentence goes to the wizard's last box; anything that goes wrong asking says nothing."""
    ran = subprocess.CompletedProcess([], 0, "It needs WebView2.\n", "")
    monkeypatch.setattr(steps.subprocess, "run", lambda *args, **kwargs: ran)
    monkeypatch.setattr(steps, "WINDOWS", False)
    assert steps.missing_webview2() == ""
    monkeypatch.setattr(steps, "WINDOWS", True)
    assert steps.missing_webview2() == "It needs WebView2."
    ran.returncode = 1
    assert steps.missing_webview2() == ""


def test_a_long_download_says_it_is_still_going() -> None:
    assert steps.still_going("PyTorch", 185, 100.0, 98.8) == (
        "PyTorch: still going, 3 minutes so far, about 1.2 GB written to the disk."
    )
    assert steps.still_going("PyTorch", 60, None, None) == "PyTorch: still going, 1 minute so far."
    assert steps.still_going("PyTorch", 185, 100.0, 98.8, 9) == (
        "PyTorch: still going, 3 minutes so far, about 1.2 of about 9 GB written to the disk."
    )
    over = steps.still_going("PyTorch", 20, 100.0, 90.0, 1.5)  # other programs write too
    assert over == (
        "PyTorch: still going, less than a minute so far, about 1.5 of about 1.5 GB written to the disk."
    )
    ran = steps.run_output([sys.executable, "-c", "print('a \u00d7 b'); print('\u2570\u2500\u25b6 c')"])
    assert ran.code == 0 and ran.lines == ("a x b", "-> c")


def test_the_setup_wizard_shows_the_notes_and_names_a_card_without_a_driver() -> None:
    iss = (PROJECT / "installer" / "NitroLearn.iss").read_text(encoding="utf-8")
    assert "if Copy(Line, 1, 12) = 'SETUP NOTE: ' then" in iss and len("SETUP NOTE: ") == 12
    assert "NoteText := NoteText + Copy(Line, 13, Length(Line))" in iss
    assert "'NitroLearn is installed. Please read this:'" in iss
    assert "NoDriver := NoCard and NvidiaAdapterFound;" in iss and "VEN_10DE" in iss
    ps1 = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    assert "RedirectStandardError = $true" in ps1 and '"$What failed: $reason"' in ps1
    assert 'Fail "$What did not work: $why. $hint"' in ps1, "uv's own words go to the log"
    assert "FilenameLabel.Caption := Line;" in iss
    assert "see above" not in ps1
    assert "'cu128'" not in ps1 and "'cu132'" in ps1


def _package(site: Path, name: str, version: str, requires: tuple[str, ...] = ()) -> None:
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    lines = [f"Name: {name}", f"Version: {version}", *(f"Requires-Dist: {line}" for line in requires)]
    (info / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (info / "INSTALLER").write_text("uv\n", encoding="utf-8")


def test_every_install_tidies_up_what_an_older_version_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The installer's last step before its check (so on every way to a newer version): the packages
    the installer put there that nothing needs any more leave .venv with `uv pip uninstall`, the
    installer's leftovers go, the user's folders and packages stay, and it says so in one line."""
    root = _project(tmp_path)
    site = root / ".venv" / "site-packages"
    _package(site, "nitrolearn", "1.2.0", ("torch>=2.8", "numpy>=2"))
    _package(site, "torch", "2.14.1+cpu", ("filelock",))
    for name in ("numpy", "filelock", "pip", "maturin"):
        _package(site, name, "1.0")
    _package(site, "old_helper", "0.1")  # an older version's: its record names it
    _package(site, "rich", "14.0")  # the user's, installed with uv
    record = root / ".tools" / "installed-packages.json"
    record.parent.mkdir(parents=True)
    record.write_text('["old-helper", "nitrolearn"]', encoding="utf-8")
    (root / ".cache" / "pip").mkdir(parents=True)
    (root / ".cache" / "pip" / "old.whl").write_bytes(b"x")
    (root / "runs" / "bot").mkdir(parents=True)
    (root / "runs" / "bot" / "save.pt").write_bytes(b"mine")
    monkeypatch.setattr(steps, "site_packages", lambda: site)
    monkeypatch.setattr(steps, "own_venv", lambda folder: folder == root)
    _, recorder = _setup_with(root, monkeypatch, [""])
    uninstall = [c for c in recorder.commands if c[1:3] == ["pip", "uninstall"]]
    assert uninstall == [["uv", "pip", "uninstall", "--python", sys.executable, "old_helper"]]
    assert recorder.commands.index(uninstall[0]) < recorder.commands.index(
        [sys.executable, "-m", "nitro", "doctor"]
    )
    said = capsys.readouterr().out
    assert (
        "==> Tidying up what an older version left" in said and "Not removed: packages still in .venv" in said
    )
    assert (
        not (root / ".cache" / "pip").exists() and (root / "runs" / "bot" / "save.pt").read_bytes() == b"mine"
    )
    kept = set(json.loads(record.read_text(encoding="utf-8")))
    assert {"nitrolearn", "torch", "numpy", "filelock", "maturin"} <= kept and "rich" not in kept
    assert "old-helper" in kept, "uv did not remove it (a stand-in): the next install tries again"


def test_an_older_folder_gets_its_record_before_anything_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder an older installer set up keeps no record: one is made from what its NitroLearn requires
    before the install changes anything, so a package outside it (the user's) is never removed."""
    root = _project(tmp_path)
    site = root / ".venv" / "site-packages"
    _package(site, "nitrolearn", "1.0.2", ("torch>=2.8", "numpy>=2", "old_helper"))
    _package(site, "torch", "2.14.1+cpu", ("filelock",))
    for name in ("numpy", "filelock", "pip", "maturin", "old_helper", "rich"):
        _package(site, name, "1.0")
    monkeypatch.setattr(steps, "site_packages", lambda: site)
    monkeypatch.setattr(steps, "own_venv", lambda folder: folder == root)
    record = root / ".tools" / "installed-packages.json"

    def installed(uv: Path, variant: str) -> None:
        """Once the newer version is installed: its NitroLearn no longer requires old_helper."""
        assert "old-helper" in json.loads(record.read_text(encoding="utf-8")), "made before the install"
        shutil.rmtree(site / "nitrolearn-1.0.2.dist-info")
        _package(site, "nitrolearn", "1.2.0", ("torch>=2.8", "numpy>=2"))

    monkeypatch.setattr(steps, "keep_torch", installed)
    _, recorder = _setup_with(root, monkeypatch, [""])
    uninstall = [c for c in recorder.commands if c[1:3] == ["pip", "uninstall"]]
    assert uninstall == [["uv", "pip", "uninstall", "--python", sys.executable, "old_helper"]]
    assert "Kept, installed by hand (not by the installer): rich." in capsys.readouterr().out


def test_a_package_the_release_copy_pins_stays_when_that_copy_is_installed_already(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The release's copy of the packages unchanged (not unpacked again): the packages it pins, as last
    recorded, are still this version's, even one nothing requires."""
    root = _project(tmp_path)
    site = root / ".venv" / "site-packages"
    _package(site, "nitrolearn", "1.2.0", ("numpy>=2",))
    for name in ("numpy", "tqdm", "old_helper"):
        _package(site, name, "1.0")
    (root / ".tools").mkdir()
    (root / ".tools" / "installed-packages.json").write_text('["tqdm", "old-helper"]', encoding="utf-8")
    pins = {"numpy": "1.0", "tqdm": "1.0"}
    (root / steps.PACKAGES_RECORD).write_text(json.dumps({"sha256": "a", "pins": pins}), encoding="utf-8")
    monkeypatch.setattr(steps, "site_packages", lambda: site)
    monkeypatch.setattr(steps, "own_venv", lambda folder: folder == root)
    monkeypatch.setattr(steps, "wheels_in_place", lambda folder, release: True)
    monkeypatch.setattr(steps, "unpack_wheels", lambda *a: pytest.fail("the copy is installed already"))
    _, recorder = _setup_with(root, monkeypatch, [""])
    uninstall = [c for c in recorder.commands if c[1:3] == ["pip", "uninstall"]]
    assert uninstall == [["uv", "pip", "uninstall", "--python", sys.executable, "old_helper"]]


def test_the_record_is_made_when_the_install_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _project(tmp_path)
    site = root / ".venv" / "site-packages"
    _package(site, "nitrolearn", "1.0.2", ("numpy>=2",))
    for name in ("numpy", "rich"):
        _package(site, name, "1.0")
    monkeypatch.setattr(steps, "site_packages", lambda: site)
    steps.seed_package_record(root)
    assert not (root / ".tools" / "installed-packages.json").exists(), "only the folder's own .venv"
    monkeypatch.setattr(steps, "own_venv", lambda folder: folder == root)
    steps.seed_package_record(root)
    record = json.loads((root / ".tools" / "installed-packages.json").read_text(encoding="utf-8"))
    assert record == ["nitrolearn", "numpy"]


def test_a_tidy_that_removed_packages_says_to_restart_the_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """install.sh runs while the dashboard may be open: once packages were removed, it says to restart it."""
    root = _project(tmp_path)
    site = root / ".venv" / "site-packages"
    _package(site, "nitrolearn", "1.2.0", ("numpy>=2",))
    for name in ("numpy", "old_helper"):
        _package(site, name, "1.0")
    (root / ".tools").mkdir()
    (root / ".tools" / "installed-packages.json").write_text('["old-helper"]', encoding="utf-8")
    monkeypatch.setattr(steps, "site_packages", lambda: site)
    monkeypatch.setattr(steps, "own_venv", lambda folder: folder == root)

    def uv(command: Any, check: bool = True, **_: Any) -> int:
        if command[1:3] == ["pip", "uninstall"]:
            for name in command[5:]:
                shutil.rmtree(site / f"{name}-1.0.dist-info")
        return 0

    monkeypatch.setattr(steps, "run", uv)
    restart = "Packages were removed: if NitroLearn's dashboard is open, close it and open it again."
    steps.tidy_up(Path("uv"), root, {"nitrolearn": []}, {})
    said = capsys.readouterr().out
    assert "1 package (old_helper)" in said and (restart in said) == (not steps.WINDOWS)
    steps.tidy_up(Path("uv"), root, {"nitrolearn": []}, {})
    assert restart not in capsys.readouterr().out, "nothing removed: nothing to restart for"


def test_a_tidy_that_fails_never_stops_the_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken() -> Any:
        raise RuntimeError("a stand-in failure")

    monkeypatch.setattr(steps, "tidy_module", broken)
    done, recorder = _setup_with(_project(tmp_path), monkeypatch, [""])
    assert done.code == 0 and [sys.executable, "-m", "nitro", "doctor"] in recorder.commands
    assert "Tidying up stopped early (a stand-in failure). NitroLearn is installed" in capsys.readouterr().out


def test_the_packages_this_version_installs_are_what_the_tidy_keeps(tmp_path: Path) -> None:
    wanted = steps.wanted_packages("wandb,replays,dashboard", None)
    assert wanted["nitrolearn"] == ["wandb", "replays", "dashboard"]
    assert wanted["torch"] == [] and wanted["maturin"] == []
    assert ("pywebview" in wanted) == sys.platform.startswith("linux")
    (tmp_path / "requirements.txt").write_text(
        "numpy==2.4.6 --hash=sha256:aa\nPy-Socks==1.7 --hash=sha256:bb\n", encoding="utf-8"
    )
    assert {"numpy", "Py-Socks"} <= set(steps.wanted_packages("dev", tmp_path))
    # The release's copy installed already (not unpacked this time): its pins as last recorded.
    assert steps.recorded_pins(tmp_path) == []
    (tmp_path / ".tools").mkdir()
    (tmp_path / steps.PACKAGES_RECORD).write_text(
        json.dumps({"sha256": "a", "pins": {"tqdm": "4.67"}}), "utf-8"
    )
    assert steps.recorded_pins(tmp_path) == ["tqdm"]
    assert "tqdm" in steps.wanted_packages(steps.EXTRAS, None, steps.recorded_pins(tmp_path))
    # Only the folder's own .venv is ever tidied: never the Python that runs these tests.
    assert not steps.own_venv(tmp_path) and steps.package_versions(tmp_path) == {}


def test_the_ready_made_core_is_installed_again_only_when_something_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    release = steps.Release("1.2.0", "u", None, {"w.whl": "1" * 64, "p.tar.gz": "2" * 64})
    found = steps.ReadyMade(release, "w.whl", "p.tar.gz")
    core = root / "python" / "nitro" / "_core.abi3.so"
    core.write_bytes(b"ready-made core")
    prebuilt = root / ".tools" / "prebuilt"
    prebuilt.mkdir(parents=True)
    (prebuilt / "prebuilt.json").write_text("{}", encoding="utf-8")
    programs = [prebuilt / (f"{name}.exe" if steps.WINDOWS else name) for name in steps.PROGRAMS]
    for program in programs:
        program.write_bytes(b"program")
    versions = {"nitrolearn": "1.2.0"}
    monkeypatch.setattr(steps, "installed_version", versions.get)
    monkeypatch.setattr(steps, "core_matches_code", lambda: True)
    record = steps.ready_made_record(root, found) | {"extras": "wandb"}
    (root / steps.READY_RECORD).write_text(json.dumps(record), encoding="utf-8")
    assert steps.ready_made_in_place(root, found, "wandb")
    assert not steps.ready_made_in_place(root, found, "dev"), "other extras"
    versions["nitrolearn"] = "1.1.0"
    assert not steps.ready_made_in_place(root, found, "wandb"), "another version in .venv"
    versions["nitrolearn"] = "1.2.0"
    core.write_bytes(b"built again with your own rewards")
    assert not steps.ready_made_in_place(root, found, "wandb"), "a core built since"
    core.write_bytes(b"ready-made core")
    (root / ".tools" / "prebuilt" / "prebuilt.json").unlink()
    assert not steps.ready_made_in_place(root, found, "wandb"), "the programs are missing"
    (root / ".tools" / "prebuilt" / "prebuilt.json").write_text("{}", encoding="utf-8")
    # Antivirus took a program away, or left it empty: running the installer again puts it back.
    for program in programs:
        program.unlink()
        assert not steps.ready_made_in_place(root, found, "wandb"), f"{program.name} is missing"
        program.write_bytes(b"")
        assert not steps.ready_made_in_place(root, found, "wandb"), f"{program.name} is empty"
        program.write_bytes(b"program")
    assert steps.ready_made_in_place(root, found, "wandb")
    newer = steps.ReadyMade(
        steps.Release("1.2.0", "u", None, {"w.whl": "3" * 64, "p.tar.gz": "2" * 64}), "w.whl", "p.tar.gz"
    )
    assert not steps.ready_made_in_place(root, newer, "wandb"), "other release files"
    monkeypatch.setattr(steps, "core_matches_code", lambda: False)
    assert not steps.ready_made_in_place(root, found, "wandb"), "the code changed since"


@pytest.mark.skipif(steps.platform_tag() is None, reason="no ready-made files for this kind of computer")
def test_the_release_copy_of_the_packages_is_skipped_only_when_proven_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    names = steps.bundles()
    platform = steps.platform_tag()
    asset = str(names.wheels_asset("1.2.0", platform))
    release = steps.Release("1.2.0", "u", None, {asset: "a" * 64})
    versions = {"numpy": "2.4.6"}
    monkeypatch.setattr(steps, "installed_version", versions.get)
    assert not steps.wheels_in_place(root, release), "nothing recorded yet"
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / "requirements.txt").write_text(
        "numpy==2.4.6 --hash=sha256:" + "b" * 64 + "\n", encoding="utf-8"
    )
    steps.record_wheels(root, release, wheels)
    assert steps.wheels_in_place(root, release)
    assert not steps.wheels_in_place(
        root, steps.Release("1.2.1", "u", None, {asset.replace("1.2.0", "1.2.1"): "c" * 64})
    )
    versions["numpy"] = "2.0.0"
    assert not steps.wheels_in_place(root, release), "a package not at its pinned version"
    versions["numpy"] = "2.4.6"
    local = tmp_path / "release-files"
    local.mkdir()
    (local / asset).write_bytes(b"zip")
    assert not steps.wheels_in_place(root, steps.Release("1.2.0", "u", local, {asset: "a" * 64})), (
        "a local copy"
    )
    assert not steps.wheels_in_place(root, None)


@bash
def test_install_sh_makes_the_venv_again_for_another_python(tmp_path: Path) -> None:
    """A .venv from an older version that runs another Python than the pinned one is made again (its
    Python is removed afterwards by the tidy)."""
    root = tmp_path / "NitroLearn"
    (root / "tools").mkdir(parents=True)
    shutil.copy(INSTALL_SH, root / "install.sh")
    shutil.copy(PROJECT / "tools" / "env.sh", root / "tools" / "env.sh")
    (root / "tools" / "install_steps.py").write_text("print('steps ran')\n", encoding="utf-8")
    uv = _stub(
        tmp_path / "uv",
        f"""case "$1" in
  --version) echo "uv 0.11.32 (stand-in)" ;;
  venv) mkdir -p .venv/bin && ln -s "{sys.executable}" .venv/bin/python
        echo "home = $UV_PYTHON_INSTALL_DIR/cpython-3.11/bin" > .venv/pyvenv.cfg ;;
esac
""",
    )
    (root / ".venv" / "bin").mkdir(parents=True)
    (root / ".venv" / "pyvenv.cfg").write_text(
        f"home = {root}/.tools/python/cpython-3.10/bin\n", encoding="utf-8"
    )
    _stub(  # a Python 3.10: runs what it is given with its own version
        root / ".venv" / "bin" / "python",
        f'exec "{sys.executable}" -c "import sys; sys.version_info = (3, 10, 14); exec(sys.argv[1])" "$2"\n',
    )
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "NITRO_UV": str(uv),
        "NITRO_RELEASES": NO_RELEASE,
    }
    done = subprocess.run(
        ["bash", str(root / "install.sh")], env=env, capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "or not Python 3.11: making it again" in done.stdout and "steps ran" in done.stdout
    assert (root / ".venv" / "bin" / "python").is_symlink(), "the stand-in uv made it again"
    # Run again: the new .venv runs Python 3.11, so it is kept.
    done = subprocess.run(
        ["bash", str(root / "install.sh")], env=env, capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0 and "making it again" not in done.stdout


def test_install_ps1_makes_the_venv_again_for_another_python() -> None:
    text = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    assert "sys.exit('%d.%d' % sys.version_info[:2] != '$PythonVersion')" in text
    assert "NitroLearn's own Python folder (.venv) again" in text
    assert '"cpython-$PythonVersion.*"' in text and "cpython-3.11*" not in text


class _CutOff:
    """An answer whose body ends before its Content-Length: the connection was cut off part way."""

    def __enter__(self) -> _CutOff:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        raise http.client.IncompleteRead(b"part", 100)


def test_a_download_cut_off_part_way_is_tried_again_then_stops_plainly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"the release file"
    answers: list[Any] = [_CutOff(), io.BytesIO(data)]
    monkeypatch.setattr(steps.urllib.request, "urlopen", lambda url, timeout: answers.pop(0))
    monkeypatch.setattr(steps.time, "sleep", lambda seconds: None)
    assert steps.fetch("https://example.invalid/file") == data, "tried again"
    monkeypatch.setattr(steps.urllib.request, "urlopen", lambda url, timeout: _CutOff())
    sha = hashlib.sha256(data).hexdigest()
    with pytest.raises(steps.Stop, match="could not be downloaded"):
        steps.fetch_checked("https://example.invalid/file", sha, tmp_path / "file")


def test_the_cmd_files_quote_their_folder() -> None:
    """A folder name with & in it ("Tom & Jerry") breaks a command line that has %~dp0 outside
    quotes: cmd runs the rest of the name as a command."""
    for cmd in [*PROJECT.glob("*.cmd"), *(PROJECT / "Shortcuts").glob("*.cmd")]:
        for number, line in enumerate(cmd.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().lower().startswith("rem "):
                continue
            outside = re.sub(r'"[^"]*"', "", line)
            assert "%~dp0" not in outside and "%NITRO_ROOT%" not in outside, f"{cmd.name}:{number}: {line}"


# The cmdlets whose -Path takes wildcards: [ and ] in a folder name (C:\Bots [old]) make them miss the file.
WILDCARD_CMDLETS = (
    "Test-Path",
    "Get-FileHash",
    "Get-Item",
    "Get-ChildItem",
    "Get-Content",
    "Set-Content",
    "Add-Content",
    "Select-String",
    "Remove-Item",
    "Copy-Item",
    "Move-Item",
    "Rename-Item",
    "Invoke-Item",
    "Set-Location",
    "Push-Location",
    "Resolve-Path",
    "Expand-Archive",
)


def _command_after(line: str, start: int) -> str:
    """The rest of the command that starts at `start`: up to a pipe, a semicolon or a closing bracket."""
    depth = 0
    for at in range(start, len(line)):
        char = line[at]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            if depth == 0:
                return line[start:at]
            depth -= 1
        elif char in "|;" and depth == 0:
            return line[start:at]
    return line[start:]


def test_the_powershell_scripts_take_paths_literally() -> None:
    """Every path from a variable goes to these cmdlets as -LiteralPath, and a download is first saved under
    a name without brackets (Windows PowerShell 5.1's Invoke-WebRequest -OutFile takes wildcards too)."""
    scripts = [
        PROJECT / "install.ps1",
        *(PROJECT / "tools").glob("*.ps1"),
        *(PROJECT / "Shortcuts").glob("*.ps1"),
    ]
    found = []
    for script in scripts:
        for number, line in enumerate(script.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split(" #", 1)[0]
            if code.lstrip().startswith("#"):
                continue
            for match in re.finditer(rf"(?<![\w-])({'|'.join(WILDCARD_CMDLETS)})(?![\w-])", code):
                command = _command_after(code, match.start())
                variable = "$" in command or "(" in command
                if variable and "-LiteralPath" not in command and "Env:\\" not in command:
                    found.append(f"{script.name}:{number}: {command.strip()}")
            if "-OutFile" in code and "-OutFile $plain" not in code:
                found.append(f"{script.name}:{number}: {code.strip()}")
    assert found == [], "\n".join(found)
    install = (PROJECT / "install.ps1").read_text(encoding="utf-8")
    saving = install[install.index("function Save-Download") :]
    saving = saving[: saving.index("\n}\n")]
    assert "-match '[\\[\\]]'" in saving and "Move-Item -LiteralPath $plain -Destination $File" in saving


def test_a_failed_command_of_ours_is_named_in_the_log_and_the_check_explains_itself(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(steps, "run_output", lambda *a, **k: steps.Ran(1, ("the last line",)))
    command = [sys.executable, "-m", "nitro", "doctor"]
    assert steps.run(command, check=False) == 1
    said = capsys.readouterr().out
    assert "Details: nitro doctor: the last line" in said and "This step did not work" in said
    assert steps.run(command, check=False, explained=True) == 1
    assert capsys.readouterr().out == "", "the check's own lines say what to do"


def test_the_newest_whats_new_is_this_versions_or_the_nexts() -> None:
    """Released with another number than Cargo.toml's, nobody would be offered the update."""
    root = Path(__file__).parents[1]
    newest = re.search(r"^## What.s new in (.+)$", (root / "README.md").read_text(encoding="utf-8"), re.M)
    version = re.search(r'^version = "([^"]+)"', (root / "Cargo.toml").read_text(encoding="utf-8"), re.M)
    assert newest and version and newest[1] in ("the next version", version[1])


@pytest.mark.parametrize(
    "name", ["folder_env", "nvidia_smi", "rlbot_find", "recordings", "fetch_meshes", "toolchain", "notices"]
)
def test_files_the_installer_and_the_release_build_use_load_without_nitrolearn(name: str) -> None:
    """tools/install_steps.py, tools/bundles.py, tools/ci_meshes.py and release.yml load these files alone, in
    a Python that has no `nitro`: an import of it at their top would skip a step of setup without a word."""
    code = (
        "import importlib.util as u, sys\n"
        "assert u.find_spec('nitro') is None\n"
        "s = u.spec_from_file_location('alone', sys.argv[1]); m = u.module_from_spec(s)\n"
        "sys.modules['alone'] = m; s.loader.exec_module(m)\n"
        "print(''.join(getattr(m, f)() for f in ('_again', '_by_hand') if hasattr(m, f)))"
    )
    file = PROJECT / "python" / "nitro" / f"{name}.py"
    done = subprocess.run([sys.executable, "-I", "-S", "-c", code, str(file)], capture_output=True, text=True)
    assert (done.returncode, done.stdout.strip()) == (0, ""), done.stderr
