"""The names a reward's code uses from elsewhere: the project's other files, numpy and math, RLGym's constants
and its own rewards (`library_1.txt`, `library_2.txt`, whose text is read like the project's)."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nitro.reward_reader import formula as fo
from nitro.reward_reader.formula import NUMBER, ONE, VECTOR, ZERO, Node, num
from nitro.reward_reader.reader import Flow, Reader, _bag, _kind, _vectorlike
from nitro.reward_reader.values import (
    MISSING,
    Array,
    Bag,
    Class,
    File,
    Function,
    Marked,
    Module,
    Native,
    NotRead,
    Table,
    Unread,
)
from nitro.rlgym_reference import common_values

SKIPPED = ("venv", ".venv", "site-packages", "node_modules", "__pycache__")
MOST_FILES = 400
BIGGEST_FILE = 1_000_000

# What RLGym 2's common_values has beyond RLGym 1's, or otherwise.
_SECOND: dict[str, Any] = {
    "BALL_RADIUS": 91.25,
    "BALL_RESTING_HEIGHT": 93.15,
    "GOAL_CENTER_TO_POST": 892.755,
    "GOAL_THRESHOLD": 5215.5,
    "RAMP_HEIGHT": 256,
    "CORNER_CATHETUS_LENGTH": 1152,
    "TICKS_PER_SECOND": 120,
    "GRAVITY": 650,
    "BOOST_CONSUMPTION_RATE": 33.3,
    "BOOST_ACCELERATION": 991.666,
    "DOUBLEJUMP_MAX_DELAY": 1.25,
    "FLIP_TORQUE_TIME": 0.65,
    "JUMP_MAX_TIME": 0.2,
}


def files_of(path: Path, cpp: bool = False) -> list[File]:
    """The project's Python files (a folder, or one file and those beside it), without those that
    are no Python."""
    folder = path if path.is_dir() else path.parent
    from nitro.gigalearn_source import _ours

    kinds = (".h", ".hpp", ".cpp", ".cc") if cpp else (".py",)
    found = [
        p
        for p in sorted(folder.rglob("*"))
        if p.suffix in kinds
        and not any(part.startswith(".") or part in SKIPPED for part in p.relative_to(folder).parts)
        and (
            not cpp
            or _ours(p, folder)
            or ("Rewards" in p.relative_to(folder).parts and _ours(p, folder, keep_gigalearn=True))
        )
    ]
    if cpp:  # the project's own files win over GigaLearn's copy, where many people add their rewards
        found.sort(key=lambda p: not _ours(p, folder))
    found = found[:MOST_FILES]
    make = cpp_file if cpp else file_of
    out = []
    for p in found:
        try:
            if p.stat().st_size > BIGGEST_FILE:
                continue
            out.append(
                make(p.relative_to(folder).as_posix(), p.read_text(encoding="utf-8", errors="replace"))
            )
        except (OSError, SyntaxError, ValueError, RecursionError, NotRead):
            continue
    return out


def file_of(name: str, text: str) -> File:
    file = File(name, text, ast.parse(text), {}, {})
    for node in ast.walk(file.tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    file.imports.setdefault("*", "")
                    file.imports["*"] += f"{node.module or ''} "
                else:
                    file.imports[alias.asname or alias.name] = f"{node.module or ''}.{alias.name}".strip(".")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                file.imports[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0]
                )
    for node in file.tree.body:
        _define(file, node)
    return file


def cpp_file(name: str, text: str) -> File:
    from nitro.reward_reader import cpp

    file = cpp.file_of(name, text)
    file.names.pop("Reward", None)  # GigaLearn's base class: nothing in it is the reward's own
    return file


def _define(file: File, node: ast.stmt) -> None:
    if isinstance(node, ast.ClassDef):
        file.names[node.name] = Class(node.name, file, node)
    elif isinstance(node, ast.FunctionDef):
        file.names[node.name] = Function(node.name, file, node)
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                file.names[target.id] = node.value
            elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List)):
                for t, v in zip(target.elts, node.value.elts, strict=False):
                    if isinstance(t, ast.Name):
                        file.names[t.id] = v
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        file.names[node.target.id] = node.value
    elif isinstance(node, (ast.If, ast.Try)):
        for inner in node.body:
            _define(file, inner)


class Library:
    """The files names are looked up in: the project's, then RLGym's own rewards."""

    def __init__(self, files: list[File]) -> None:
        self.files = files
        here = Path(__file__).parent
        self.first, self.second = (
            file_of(f"RLGym {n}", (here / f"library_{n}.txt").read_text(encoding="utf-8")) for n in (1, 2)
        )

    def find(self, name: str, module: str = "") -> Any:
        """The class or function `name` from `module` ("rewards.touch")."""
        last = module.split(".")[-1] if module else ""
        there = [f for f in self.files if last and f.name[:-3].split("/")[-1] == last]
        for file in [*there, *(f for f in self.files if f not in there)]:
            if name in file.names:
                return file.names[name], file
        return None

    def rlgym(self, name: str, module: str) -> Any:
        file = self.second if "rocket_league" in module else self.first
        return (file.names[name], file) if name in file.names else None


def lookup(reader: Reader, file: File, name: str) -> Any:
    """What `name` means at the top of `file`."""
    if name in file.names:
        return _settled(reader, (file.names[name], file))
    if file.cpp:
        return _in_cpp(reader, name)
    if name in _BUILTINS:
        return _BUILTINS[name]
    if name in file.imports:
        return imported(reader, file.imports[name], name)
    for module in file.imports.get("*", "").split():
        if "common_values" in module and (found := constant(reader, name, module)) is not MISSING:
            return found
        if found := reader.library.find(name, module) or reader.library.rlgym(name, module):
            return _settled(reader, found)
    raise NotRead(f"'{name}' is not in your files")


def _in_cpp(reader: Reader, name: str) -> Any:
    """A name in GigaLearn's C++, its namespaces already off."""
    if name in _CPP:
        return _CPP[name]
    if name in ("set", "range", "len"):
        return _BUILTINS[name]
    if name == "np":
        return Module("numpy")
    if name == "GOAL_WIDTH_FROM_CENTER":
        return 892.755
    if (value := constant(reader, name)) is not MISSING:
        return value
    if found := reader.library.find(name):
        return _settled(reader, found)
    if name == "Reward":
        return Unread("GigaLearn's Reward class")
    raise NotRead(f"'{name}' is not in your files")


def _settled(reader: Reader, found: tuple[Any, File]) -> Any:
    """A name found in a file: its class or function, or the value written there."""
    value, file = found
    if isinstance(value, ast.expr):
        return reader.value(value, Flow({"__file__": file}, {}))
    return value


def imported(reader: Reader, path: str, name: str) -> Any:
    """`from module import name` as `path` = "module.name"."""
    module, _, last = path.rpartition(".")
    if path in _MODULES or module.split(".")[0] in ("numpy", "math"):
        return in_module(reader, module, last) if module else Module(path)
    library: Library = reader.library
    outside = module.split(".")[0] in ("rlgym", "rlgym_sim", "rlgym_tools", "rlgym_ppo", "rlgym_learn")
    if not outside and (found := library.find(last, module)):
        return _settled(reader, found)
    if "common_values" in module and (value := constant(reader, last, module)) is not MISSING:
        return value
    if last in ("common_values", "math"):
        return Module(path)
    if module.endswith(".math") or module == "rlgym.utils.math":
        return in_module(reader, module, last)
    if found := library.rlgym(last, module) or library.find(last, module):
        return _settled(reader, found)
    if any(last == f.name[:-3].split("/")[-1] for f in library.files):
        return Module("file:" + last)
    if outside and (value := constant(reader, last, module)) is not MISSING:
        return value
    return Unread(f"'{name}' of {module or path}, which is not in your files")


def constant(reader: Reader, name: str, module: str = "") -> Any:
    second = reader.second or "rocket_league" in module
    if second and name in _SECOND:
        return _SECOND[name]
    return MISSING if name.startswith("_") else getattr(common_values, name, MISSING)


def in_module(reader: Reader, module: str, name: str) -> Any:
    """`module.name`."""
    if module.startswith("file:"):
        found = reader.library.find(name, module[5:])
        if found:
            return _settled(reader, found)
        raise NotRead(f"'{name}' is not in your files")
    if module == "math" or module.split(".")[0] == "numpy":
        if name in ("linalg", "random"):
            return Module(f"numpy.{name}")
        if name in ("pi", "inf", "e"):
            return getattr(math, name)
        if name == "nan":
            return Unread("nan, a number that is none")
        return numpy(name)
    if "common_values" in module:
        value = constant(reader, name, module)
        if value is MISSING:
            raise NotRead(f"the constant {name}")
        return value
    if module.split(".")[-1] == "math" and name in _RLGYM_MATH:
        return _RLGYM_MATH[name]
    if (last := module.split(".")[-1]) and any(
        last == f.name[:-3].split("/")[-1] for f in reader.library.files
    ):
        return in_module(reader, "file:" + last, name)
    if module.split(".")[0] in ("rlgym", "rlgym_sim", "rlgym_tools"):
        return imported(reader, f"{module}.{name}", name)
    return Unread(f"'{name}' of {module}")


def line_of(reader: Reader, cls: Class) -> list[Class]:
    """The class, then the classes it builds on (those whose code is there)."""
    out = [cls]
    for base in cls.node.bases:
        node = base.value if isinstance(base, ast.Subscript) else base  # RewardFunction[AgentID, ...]
        try:
            found = reader.value(node, Flow({"__file__": cls.file}, {}))
        except NotRead:
            continue
        if isinstance(found, Class) and found not in out:
            out += [c for c in line_of(reader, found) if c not in out]
    return out


# ---------- numpy, math and Python's own functions ----------
Run = Callable[..., Any]
_NUMPY: dict[str, Native] = {}
_BUILTINS: dict[str, Any] = {}
_RLGYM_MATH: dict[str, Native] = {}
_MODULES = ("numpy", "math", "np", "random")


def _function(table: dict[str, Any], *names: str) -> Callable[[Run], Run]:
    def keep(run: Run) -> Run:
        for name in names:
            table[name] = Native(name, run)
        return run

    return keep


def numpy(name: str) -> Native:
    if name not in _NUMPY:
        raise NotRead(f"the function {name}")
    return _NUMPY[name]


def _each(run: Callable[[Reader, Node], Node]) -> Run:
    """A function of one number, of each number of a position or list too."""

    def of(r: Reader, f: Flow, x: Any, **_: Any) -> Any:
        if isinstance(x, Node) and x.type == VECTOR:
            return fo.vector(*(run(r, fo.component(x, axis)) for axis in range(3)))
        if isinstance(x, (list, tuple)):
            return Array(of(r, f, item) for item in x)
        return run(r, r.number(x))

    return of


def _simple(name: str) -> Run:
    return _each(lambda r, x: x if name == "abs" and x.truth else fo.call(name, x))


for _name, _names in {
    "abs": ("abs", "absolute", "fabs"),
    "sqrt": ("sqrt",),
    "exp": ("exp",),
    "log": ("log",),
    "sign": ("sign",),
}.items():
    _function(_NUMPY, *_names)(_simple(_name))
_function(_BUILTINS, "abs")(_simple("abs"))


@_function(_NUMPY, "tanh")
def _tanh(r: Reader, f: Flow, x: Any) -> Any:
    def one(_: Reader, a: Node) -> Node:
        grown = fo.call("exp", fo.binary("*", num(2), a))
        return fo.binary("-", ONE, fo.binary("/", num(2), fo.binary("+", grown, ONE)))

    return _each(one)(r, f, x)


@_function(_NUMPY, "square")
def _square(r: Reader, f: Flow, x: Any) -> Any:
    return r.maths(ast.Pow(), x, 2)


@_function(_NUMPY, "power", "pow")
def _power(r: Reader, f: Flow, x: Any, y: Any) -> Any:
    return r.maths(ast.Pow(), x, y)


for _names, _op in (
    (("add",), ast.Add()),
    (("subtract",), ast.Sub()),
    (("multiply",), ast.Mult()),
    (("divide", "true_divide"), ast.Div()),
):

    def _run(r: Reader, f: Flow, x: Any, y: Any, _op: ast.operator = _op) -> Any:
        return r.maths(_op, x, y)

    _function(_NUMPY, *_names)(_run)


@_function(_NUMPY, "norm")
def _norm(r: Reader, f: Flow, x: Any, **named: Any) -> Any:
    if named:
        raise NotRead("numpy.linalg.norm with further settings")
    if isinstance(x, (list, tuple)) and not _vectorlike(x):
        total: Node = ZERO
        for item in x:
            total = fo.binary("+", total, r.power(r.number(item), num(2)))
        return fo.call("sqrt", total)
    return fo.length(r.direction(x))


@_function(_NUMPY, "dot", "inner", "vdot")
def _dot(r: Reader, f: Flow, x: Any, y: Any) -> Any:
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        total: Node = ZERO
        for a, b in zip(x, y, strict=True):
            total = fo.binary("+", total, fo.binary("*", r.number(a), r.number(b)))
        return total
    if not _vectorlike(x) and not _vectorlike(y):
        return r.maths(ast.Mult(), x, y)
    return fo.call("dot", r.direction(x), r.direction(y))


@_function(_NUMPY, "cross")
def _cross(r: Reader, f: Flow, x: Any, y: Any) -> Any:
    return fo.call("cross", r.direction(x), r.direction(y))


@_function(_NUMPY, "arccos", "acos")
def _arccos(r: Reader, f: Flow, x: Any) -> Any:
    x = r.number(x)
    if x.number is not None:
        return num(math.acos(max(-1.0, min(1.0, x.number))))
    if x.op in ("min", "max"):  # clip(..., -1, 1), which the core's angle does itself
        inner = next((a for a in x.args if a.number is None), x)
        limit = next((a.number for a in x.args if a.number is not None), None)
        if limit in (-1, 1):
            return _arccos(r, f, inner)
    if x.op == "clamp" and (x.args[1].number, x.args[2].number) == (-1, 1):
        return _arccos(r, f, x.args[0])
    if x.op == "dot" and all(_unit(a) for a in x.args):
        return fo.binary("*", Node("angle", x.args), num(math.pi / 180))
    raise NotRead("arccos of anything but the product of two directions")


def _unit(v: Node) -> bool:
    if v.op in ("neg", "prev"):
        return _unit(v.args[0])
    return v.op == "norm" or (v.op == "word" and v.args[0].split(".")[-1] in ("forward", "up", "right"))


@_function(_NUMPY, "array", "asarray", "stack", "float32", "float64")
def _asarray(r: Reader, f: Flow, x: Any, *_: Any, **__: Any) -> Any:
    return Array(x) if isinstance(x, (list, tuple)) else x


@_function(_NUMPY, "zeros", "ones", "full")
def _zeros(r: Reader, f: Flow, size: Any, value: Any = 0, **_: Any) -> Any:
    n = r.key(size[0] if isinstance(size, (list, tuple)) and len(size) == 1 else size)
    if not isinstance(n, int):
        raise NotRead("a table of zeros")
    return Array([value] * n)


@_function(_NUMPY, "zeros_like")
def _zeros_like(r: Reader, f: Flow, x: Any, **_: Any) -> Any:
    return fo.vector(ZERO, ZERO, ZERO) if _vectorlike(x) else Array([0] * len(x))


@_function(_NUMPY, "clip")
def _clip(r: Reader, f: Flow, x: Any, low: Any = None, high: Any = None, **named: Any) -> Any:
    low, high = named.get("a_min", low), named.get("a_max", high)

    def one(_: Reader, a: Node) -> Node:
        if low is not None and high is not None and a.number is None:
            return Node("clamp", (a, r.number(low), r.number(high)))
        if low is not None:
            a = fo.binary("max", a, r.number(low))
        return a if high is None else fo.binary("min", a, r.number(high))

    return _each(one)(r, f, x)


def _least(how: str) -> Run:
    def run(r: Reader, f: Flow, *args: Any, **named: Any) -> Any:
        if named and set(named) - {"default"}:
            raise NotRead(f"{how}(...) with 'key'")
        if len(args) == 1:
            if "default" in named and isinstance(args[0], (list, tuple)) and not args[0]:
                return named["default"]
            return r.many(how, args[0])
        out = r.number(args[0])
        for arg in args[1:]:
            out = fo.binary(how, out, r.number(arg))
        return out

    return run


def _between(how: str) -> Run:
    """numpy's minimum and maximum: two values, number by number."""

    def run(r: Reader, f: Flow, x: Any, y: Any) -> Any:
        if isinstance(x, (list, tuple)) or isinstance(y, (list, tuple)) or VECTOR in (_type(x), _type(y)):
            a, b = _numbers(r, x), _numbers(r, y)
            size = max(len(a), len(b))
            a, b = a * size if len(a) == 1 else a, b * size if len(b) == 1 else b
            return Array(fo.binary(how, p, q) for p, q in zip(a, b, strict=True))
        return fo.binary(how, r.number(x), r.number(y))

    return run


def _type(x: Any) -> str:
    return x.type if isinstance(x, Node) else NUMBER


def _numbers(r: Reader, x: Any) -> list[Node]:
    if _type(x) == VECTOR:
        return [fo.component(x, axis) for axis in range(3)]
    return [r.number(v) for v in x] if isinstance(x, (list, tuple)) else [r.number(x)]


for _how in ("min", "max"):
    _function(_BUILTINS, _how)(_least(_how))
    _function(_NUMPY, _how, f"a{_how}", f"nan{_how}")(_least(_how))
_function(_NUMPY, "minimum", "fmin")(_between("min"))
_function(_NUMPY, "maximum", "fmax")(_between("max"))


@_function(_NUMPY, "sum")
@_function(_BUILTINS, "sum")
def _sum(r: Reader, f: Flow, x: Any, start: Any = 0, **named: Any) -> Any:
    if named:
        raise NotRead("sum with further settings")
    return fo.binary("+", r.number(start), r.many("sum", x))


@_function(_NUMPY, "mean", "average")
def _mean(r: Reader, f: Flow, x: Any, **named: Any) -> Any:
    if named:
        raise NotRead("mean with further settings")
    return fo.binary("/", r.many("sum", x), r.many("count", x))


@_function(_NUMPY, "prod", "product")
def _product(r: Reader, f: Flow, x: Any, **_: Any) -> Any:
    out: Node = ONE
    for part in _bag(x).parts:
        if part.whom != "one" or part.when != ONE:
            raise NotRead("a product over the cars")
        out = fo.binary("*", out, r.number(part.value))
    return out


@_function(_BUILTINS, "len")
def _len(r: Reader, f: Flow, x: Any) -> Any:
    if isinstance(x, (list, tuple, str)):
        return len(x)
    if isinstance(x, Marked):
        raise NotRead("how many cars are in a set")
    if isinstance(x, Bag):
        return r.many("count", x)
    return r.many("count", r.items(x))


def _any(wants: bool) -> Run:
    def run(r: Reader, f: Flow, x: Any) -> Any:
        out: Node = num(not wants)
        for part in _bag(x).parts:
            holds = r.condition(part.value)
            each = fo.both(part.when, holds if wants else fo.negate(holds))
            if part.whom in ("mates", "opps"):
                each = fo.binary(">", fo.over("sum", part.whom, each), ZERO)
            out = fo.either(out, each) if wants else fo.both(out, fo.negate(each))
        return out

    return run


_function(_BUILTINS, "any")(_any(True))
_function(_BUILTINS, "all")(_any(False))
_function(_NUMPY, "any")(_any(True))
_function(_NUMPY, "all")(_any(False))


@_function(_BUILTINS, "float")
def _float(r: Reader, f: Flow, x: Any = 0) -> Any:
    if isinstance(x, str):
        return float(x)
    return r.number(x)


@_function(_BUILTINS, "int")
def _int(r: Reader, f: Flow, x: Any = 0) -> Any:
    node = r.number(x)
    if node.number is not None:
        return num(int(node.number))
    if node.truth:
        return node
    raise NotRead("rounding a number (int)")


@_function(_BUILTINS, "bool")
def _bool(r: Reader, f: Flow, x: Any = False) -> Any:
    return r.condition(x)


@_function(_BUILTINS, "list", "tuple", "sorted", "reversed")
def _list(r: Reader, f: Flow, x: Any = (), **_: Any) -> Any:
    return r.items(x)


@_function(_BUILTINS, "set")
def _set(r: Reader, f: Flow, x: Any = ()) -> Any:
    items = r.items(x)
    if isinstance(items, Bag):
        raise NotRead("a set made from the list of cars")
    return Marked(tuple((i, ONE) for i in items))


@_function(_BUILTINS, "dict")
def _dict(r: Reader, f: Flow, x: Any = None, **named: Any) -> Any:
    return {**(x if isinstance(x, dict) else {}), **named}


@_function(_BUILTINS, "range")
def _range(r: Reader, f: Flow, *ends: Any) -> Any:
    return list(range(*(int(r.key(r.number(e))) for e in ends)))


@_function(_BUILTINS, "enumerate")
def _enumerate(r: Reader, f: Flow, x: Any, start: int = 0) -> Any:
    items = r.items(x)
    if isinstance(items, Bag):
        raise NotRead("the number of a car in the list")
    return [(start + i, v) for i, v in enumerate(items)]


@_function(_BUILTINS, "zip")
def _zip(r: Reader, f: Flow, *lists: Any, **_: Any) -> Any:
    items = [r.items(x) for x in lists]
    if any(isinstance(i, Bag) for i in items):
        raise NotRead("two lists side by side, one of them of the cars")
    return list(zip(*items, strict=False))


@_function(_BUILTINS, "print")
def _print(r: Reader, f: Flow, *_: Any, **__: Any) -> Any:
    return None


@_function(_BUILTINS, "str", "repr", "format")
def _text(r: Reader, f: Flow, *_: Any, **__: Any) -> Any:
    return "text"


@_function(_BUILTINS, "isinstance")
def _isinstance(r: Reader, f: Flow, x: Any, kinds: Any) -> Any:
    names = [k.name for k in (kinds if isinstance(kinds, tuple) else (kinds,)) if isinstance(k, Native)]
    simple = {
        "tuple": tuple,
        "list": list,
        "dict": dict,
        "float": float,
        "int": int,
        "bool": bool,
        "str": str,
    }
    if any(n not in simple for n in names) or not names or isinstance(x, (Unread, Node)):
        raise NotRead(f"asking what kind of thing {_kind(x)} is")
    return isinstance(x, tuple(simple[n] for n in names))


@_function(_BUILTINS, "hasattr", "getattr", "setattr")
def _asks(r: Reader, f: Flow, *args: Any, **_: Any) -> Any:
    raise NotRead(f"asking what kind of thing {_kind(args[0])} is")


@_function(_NUMPY, "random", "rand", "randn", "uniform", "normal", "choice", "randint")
def _random(r: Reader, f: Flow, *_: Any, **__: Any) -> Any:
    raise NotRead("chance (random numbers)")


# ---------- RLGym's own maths ----------
@_function(_RLGYM_MATH, "vecmag", "magnitude")
def _vecmag(r: Reader, f: Flow, v: Any) -> Any:
    return _norm(r, f, v)


@_function(_RLGYM_MATH, "squared_vecmag")
def _squared(r: Reader, f: Flow, v: Any) -> Any:
    size = _norm(r, f, v)
    return fo.binary("*", size, size)


@_function(_RLGYM_MATH, "unitvec", "normalize")
def _unitvec(r: Reader, f: Flow, v: Any) -> Any:
    return fo.call("norm", r.direction(v))


@_function(_RLGYM_MATH, "cosine_similarity")
def _cosine(r: Reader, f: Flow, a: Any, b: Any) -> Any:
    return fo.call("dot", fo.call("norm", r.direction(a)), fo.call("norm", r.direction(b)))


@_function(_RLGYM_MATH, "scalar_projection")
def _along(r: Reader, f: Flow, a: Any, b: Any) -> Any:
    return fo.call("dot", r.direction(a), fo.call("norm", r.direction(b)))


@_function(_RLGYM_MATH, "vector_projection")
def _shadow(r: Reader, f: Flow, a: Any, b: Any, mag_squared: Any = None) -> Any:
    unit = fo.call("norm", r.direction(b))
    return fo.binary("*", unit, fo.call("dot", r.direction(a), unit))


@_function(_RLGYM_MATH, "get_dist")
def _difference(r: Reader, f: Flow, a: Any, b: Any) -> Any:
    return fo.binary("-", r.direction(a), r.direction(b))


@_function(_RLGYM_MATH, "euclidean_distance")
def _distance(r: Reader, f: Flow, a: Any, b: Any) -> Any:
    return fo.length(fo.binary("-", r.direction(a), r.direction(b)))


# ---------- GigaLearn's C++ ----------
_CPP: dict[str, Any] = {}


@_function(_CPP, "RS_MAX", "max", "fmax", "fmaxf")
def _larger(r: Reader, f: Flow, a: Any, b: Any) -> Any:
    return fo.binary("max", r.number(a), r.number(b))


@_function(_CPP, "RS_MIN", "min", "fmin", "fminf")
def _smaller(r: Reader, f: Flow, a: Any, b: Any) -> Any:
    return fo.binary("min", r.number(a), r.number(b))


for _name, _names in {
    "abs": ("abs", "fabs", "fabsf"),
    "sqrt": ("sqrt", "sqrtf"),
    "exp": ("exp", "expf"),
    "log": ("log", "logf"),
    "sign": ("RS_SGN",),
}.items():
    _function(_CPP, *_names)(_simple(_name))
_CPP.update({n: Native(n, _power) for n in ("pow", "powf")})
_CPP.update({n: Native(n, _clip) for n in ("RS_CLAMP", "clamp")})
_CPP.update({n: Native(n, _tanh) for n in ("tanh", "tanhf")})
_CPP.update({n: Native(n, _arccos) for n in ("acos", "acosf")})


@_function(_CPP, "Table")
def _table(r: Reader, f: Flow) -> Any:
    return Table()


@_function(_CPP, "KPHToVel")
def _kph(r: Reader, f: Flow, speed: Any) -> Any:
    return fo.binary("*", r.number(speed), num(250 / 9))


@_function(_CPP, "VelToKPH")
def _to_kph(r: Reader, f: Flow, speed: Any) -> Any:
    return fo.binary("/", r.number(speed), num(250 / 9))


@_function(_CPP, "RS_TEAM_FROM_Y")
def _team_of(r: Reader, f: Flow, y: Any) -> Any:
    return fo.binary(">=", r.number(y), ZERO)  # 0 is Blue, 1 Orange


@_function(_CPP, "whole_division")
def _whole_division(r: Reader, f: Flow, a: Any, b: Any) -> Any:
    x, y = r.number(a).number, r.number(b).number
    if x is None or not y:
        raise NotRead("a division of whole numbers, which C++ rounds")
    return num(int(x / y))


@_function(_CPP, "smallest_of")
def _smallest_of(r: Reader, f: Flow, values: Any) -> Any:
    return r.many("min", values)


@_function(_CPP, "largest_of")
def _largest_of(r: Reader, f: Flow, values: Any) -> Any:
    return r.many("max", values)


@_function(_CPP, "not_read")
def _not_read(r: Reader, f: Flow, why: str) -> Any:
    raise NotRead(why)


_BUILTINS.update({"True": True, "False": False, "None": None, "NotImplementedError": Unread("an error")})
