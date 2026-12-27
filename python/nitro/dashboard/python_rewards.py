"""Rewards pasted or chosen as code in the Rewards tab, RLGym's Python or GigaLearn's C++: what each
class in it turns into. A part of
`nitro.dashboard.api.Api`. The code is read, never run."""

from __future__ import annotations

import ast
import re
import textwrap
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nitro.dashboard.safe import safe as _safe
from nitro.reward_reader import project
from nitro.reward_reader.translate import Project, translate
from nitro.reward_reader.values import Class, File, NotRead

if TYPE_CHECKING:
    from nitro.reward_reader.check import Games
    from nitro.runs import RunFolder

_CPP = re.compile(r"\bGetReward\s*\(|\bclass\s+\w+\s*:\s*public\b")
LONGEST = 400_000  # characters
MOST = 40  # classes looked at in one go
# What pasted code may use without its own import lines.
_AT_HAND = {
    "np": "numpy",
    "numpy": "numpy",
    "math": "math",
    "norm": "numpy.linalg.norm",
    "common_values": "rlgym.utils.common_values",
}


@lru_cache(maxsize=4)
def _games(team_size: int, tick_skip: int) -> Games:
    from nitro.reward_reader.check import Games  # numpy: only when a reward is read

    return Games(team_size, tick_skip)


def read_code(text: str, name: str = "your code") -> File:
    """Pasted code as a file: its indentation taken off, a bare `get_reward` put into a class, and the usual
    imports at hand. GigaLearn's C++ is known by its GetReward."""
    if _CPP.search(text):
        return project.cpp_file(name, text.replace("\r\n", "\n"))
    text = textwrap.dedent(text.replace("\t", "    ").replace("\r\n", "\n")) + "\n"
    tree = ast.parse(text)
    bare = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("get_reward", "get_rewards")
    ]
    if bare:
        text = "class MyReward:\n" + textwrap.indent(text, "    ")
    file = project.file_of(name, text)
    for used, path in _AT_HAND.items():
        file.imports.setdefault(used, path)
    file.imports["*"] = f"{file.imports.get('*', '')} rlgym.utils.common_values".strip()
    file.shift = 1 if bare else 0
    return file


def params_of(cls: Class) -> list[dict[str, Any]]:
    """The numbers and switches the class is made with: name, its value when not given, and whether it must
    be given."""
    init = next((n for n in cls.node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is None:
        return []
    spec = init.args
    names = [a.arg for a in spec.args][1:]
    values: list[ast.expr | None] = [None] * (len(names) - len(spec.defaults))
    values += spec.defaults[-len(names) :] if names else []
    pairs = [*zip(names, values, strict=True)]
    pairs += [(a.arg, d) for a, d in zip(spec.kwonlyargs, spec.kw_defaults, strict=True)]
    out = []
    for name, default in pairs:
        try:
            value = ast.literal_eval(default) if default is not None else None
        except ValueError:
            continue  # worked out by the code itself
        if value is None or isinstance(value, (bool, int, float, str)):
            out.append({"name": name, "value": value, "needed": default is None})
    return out


def _given(value: Any) -> Any:
    """What was typed for a value, as Python has it."""
    text = str(value).strip()
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return {"true": True, "false": False}.get(text.lower(), text)


def views(
    files: Project, chosen: list[File], team_size: int, tick_skip: int, given: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Each reward class of `chosen`: its settings block, or the line and the reason why there is none."""
    from nitro.reward_reader.check import check  # numpy, as in _games

    out: list[dict[str, Any]] = []
    for cls in [c for c in files.rewards() if c.file in chosen][:MOST]:
        params = params_of(cls)
        values = {k: _given(v) for k, v in (given.get(cls.name) or {}).items() if str(v).strip() != ""}
        view: dict[str, Any] = {"name": cls.name, "params": params, "given": given.get(cls.name) or {}}
        out.append(view)
        missing = [p["name"] for p in params if p["needed"] and p["name"] not in values]
        if missing:
            view["missing"] = missing
            continue
        turned = translate(files, cls, kwargs=values, tick_skip=tick_skip)
        if turned.block is None:
            view.update(problem=turned.problem, line=max(1, turned.line - cls.file.shift), file=turned.file)
            continue
        view.update(block=turned.block, close=turned.close)
        try:
            found = check(_games(team_size, tick_skip), files, cls, turned, kwargs=values)
        except (RuntimeError, OSError, ValueError) as err:
            view["unchecked"] = str(err)
            continue
        if found.problem:
            view["unchecked"] = found.problem
        elif found.largest > 0 and not found.same:
            del view["block"]
            view.update(problem="the formula did not pay the same as your code", line=cls.node.lineno)
        else:
            view.update(moments=found.moments, paid=found.paid)
    return out


class PythonRewards:
    _window: Any

    if TYPE_CHECKING:

        def _folder(self, name: str) -> RunFolder: ...

    @_safe
    def python_rewards(
        self, name: str, code: str, path: str = "", tick_skip: int = 8, given: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """The rewards in pasted `code`, or in the .py file or folder at `path`, for bot `name`."""
        team_size = self._folder(name).load_settings().env.team_size
        if path:
            place = Path(path)
            if not place.exists():
                return {"error": "That file is not there. Choose it again"}
            cpp = place.suffix.lower() in (".h", ".hpp", ".cpp", ".cc")
            files = Project(place, cpp=cpp)
            chosen = files.files
            if place.is_file():  # those beside it are there for what it uses
                chosen = [f for f in files.files if f.name == place.name]
                if not chosen:
                    return {"error": f"{place.name} is not Python or C++ that can be read"}
        else:
            if not code.strip():
                return {"error": "Paste your reward's code first, or choose its file"}
            if len(code) > LONGEST:
                return {"error": "That is too much code to paste. Choose the file instead"}
            try:
                file = read_code(code)
            except SyntaxError as err:
                line = err.lineno or 1
                return {
                    "error": f"Line {line} of the code is not whole Python. Copy the whole "
                    "reward, from its class line to its end",
                    "details": str(err),
                }
            except (ValueError, RecursionError, NotRead):
                return {
                    "error": "This code cannot be read. Copy the whole reward, from its class line to its end"
                }
            files, chosen = Project(files=[file]), [file]
        if not 1 <= int(tick_skip) <= 32:
            return {"error": "The number of ticks is from 1 to 32"}
        found = views(files, chosen, team_size, int(tick_skip), given or {})
        if not found:
            return {
                "error": "There is no reward in this code. A reward is a class with get_reward, "
                "get_rewards or GetReward"
            }
        return {"rewards": found}

    @_safe
    def choose_python(self) -> dict[str, Any]:
        """Asks for the file with the rewards."""
        if self._window is None:
            return {"error": "no window to ask from"}
        import webview

        chosen = self._window.create_file_dialog(
            webview.FileDialog.OPEN, file_types=("Rewards (*.py;*.h;*.hpp;*.cpp)", "All files (*.*)")
        )
        return {"path": str(Path(chosen[0]))} if chosen else {"cancelled": True}
