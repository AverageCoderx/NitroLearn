"""One RLGym reward class turned into a built reward (`translate`), or the line and the reason why not."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nitro.config import built
from nitro.reward_reader import project
from nitro.reward_reader.keep import Keeper, needs_final, uses_second
from nitro.reward_reader.reader import Flow, Reader
from nitro.reward_reader.values import Class, File, Instance, NotRead
from nitro.reward_reader.write import block


@dataclass
class Turned:
    """A reward class read: `block` is its settings, or `problem` says why there is none."""

    name: str
    file: str = ""
    line: int = 0
    block: dict[str, Any] | None = None
    close: list[str] = field(default_factory=list)  # what is nearly, not exactly, the same
    problem: str = ""

    def where(self) -> str:
        return f"{self.file}, line {self.line}" if self.file else ""


class Project:
    """A folder of Python (or one file) whose rewards can be turned."""

    def __init__(self, path: Path | None = None, files: list[File] | None = None, cpp: bool = False) -> None:
        self.files = files if files is not None else project.files_of(path, cpp) if path is not None else []
        self.library = project.Library(self.files)

    def reader(self, world: Any = None) -> Reader:
        return Reader(world, self.library)

    def rewards(self) -> list[Class]:
        """The reward classes written in the project."""
        reader, out = self.reader(), []
        for file in self.files:
            for found in file.names.values():
                if isinstance(found, Class):
                    methods = {
                        getattr(n, "name", "") for c in project.line_of(reader, found) for n in c.node.body
                    }
                    if methods & {"get_reward", "get_rewards"}:
                        out.append(found)
        return out

    def find(self, name: str, module: str = "") -> Class | None:
        outside = module.split(".")[0] in ("rlgym", "rlgym_sim", "rlgym_tools")
        found = (self.library.rlgym(name, module) if outside else None) or self.library.find(name, module)
        found = found or self.library.rlgym(name, module)
        return found[0] if found and isinstance(found[0], Class) else None

    def instance(
        self, reader: Reader, cls: Class, args: Any = (), kwargs: Any = None
    ) -> tuple[Instance, Flow]:
        """The reward made as the project makes it, with what it holds then."""
        flow = Flow({"__file__": cls.file}, {})
        reader.second = uses_second(cls, project.line_of(reader, cls))
        given = [self.given(reader, a, flow) for a in args]
        named = {k: self.given(reader, v, flow) for k, v in (kwargs or {}).items()}
        return reader.make(cls, given, named, flow), flow

    def given(self, reader: Reader, value: Any, flow: Flow) -> Any:
        """A value the project's reader (`rlgym_source`) read, as this reader's."""
        if isinstance(value, list):
            return [self.given(reader, v, flow) for v in value]
        if hasattr(value, "kwargs") and hasattr(value, "module"):  # a rlgym_source.PyCall
            cls = self.find(value.name, value.module)
            if cls is None:
                raise NotRead(f"{value.name} is not in your files")
            args = [self.given(reader, a, flow) for a in value.args]
            named = {k: self.given(reader, v, flow) for k, v in value.kwargs.items()}
            return reader.make(cls, args, named, flow)
        if hasattr(value, "args") and hasattr(value, "line"):  # a gigalearn_source.Call
            cls = self.find(value.name)
            if cls is None:
                raise NotRead(f"{value.name} is not in your files")
            return reader.make(cls, [self.given(reader, a, flow) for a in value.args], {}, flow)
        if type(value).__name__ == "Unread":
            raise NotRead(f"it is made with {value.text}, which could not be worked out")
        return value


def title_of(name: str) -> str:
    """The class's name as a built reward's title: FlipResetReward -> flip_reset_reward."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name)
    title = re.sub(r"[^a-z0-9]+", "_", words.lower()).strip("_") or "reward"
    return title if free(title) else f"my_{title}"


def free(title: str) -> bool:
    """Whether no reward of NitroLearn's has this name."""

    from nitro.config.rewards import _builtin_names, custom_kinds

    return title not in _builtin_names() and title not in custom_kinds() and title != "built"


def translate(
    files: Project,
    cls: Class,
    args: Any = (),
    kwargs: Any = None,
    *,
    weight: float = 1.0,
    tick_skip: int = 8,
    title: str = "",
) -> Turned:
    """`cls`, made with `args`, as a built reward paid as often as in a game of `tick_skip`."""
    out = Turned(cls.name, cls.file.name, cls.node.lineno)
    reader = files.reader()
    methods = {getattr(n, "name", "") for c in project.line_of(reader, cls) for n in c.node.body}
    if "get_all_rewards" in methods:
        out.problem = "it pays all the cars at once (GetAllRewards)"
        return out
    try:
        me, flow = files.instance(reader, cls, args, kwargs)
        step = Keeper(reader, me, flow, reader.second).step()
        made = block(step, title or title_of(cls.name), weight, tick_skip)
        where, problem, _, _ = built.core_check(made["title"], made.get("vars", []), made["terms"])
        if problem:
            raise NotRead(f"the finished formula does not fit ({where}: {problem})")
    except NotRead as err:
        out.problem, out.line = err.why, err.line or reader.returned or out.line
        return out
    except RecursionError:
        out.problem = "it is nested too deep to be followed"
        return out
    except ValueError as err:
        out.problem = str(err)
        return out
    if not reader.second and needs_final(project.line_of(reader, cls)) is not None:
        reader.note("Its get_final_reward (what it pays on the last step of a game) is left out.")
    out.block, out.close = made, reader.close
    return out
