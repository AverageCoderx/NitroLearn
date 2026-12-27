"""Reward classes written in C++ for GigaLearn, as the syntax tree of the same thing in Python, so that one
reader (`reader.py`) follows both. Nothing is compiled or run. Takes the plain C++ rewards are written in;
anything else is a `NotRead` with its line, kept in the method it stands in until that method is needed."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, TypeVar

from nitro.reward_reader.values import Class, File, Function, NotRead

Tree = TypeVar("Tree", bound=ast.AST)
_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d[\d']*\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[fFlLuU]*)"
    r'|(?P<name>[A-Za-z_]\w*)|(?P<text>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<op>->|::|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|[-+*/%<>=!&|^~?:;,.(){}\[\]#]))"
)
_NOISE = {
    "const",
    "constexpr",
    "static",
    "inline",
    "virtual",
    "override",
    "final",
    "mutable",
    "volatile",
    "typename",
}
_TYPES = {
    "float",
    "double",
    "int",
    "bool",
    "auto",
    "size_t",
    "uint32_t",
    "uint64_t",
    "int32_t",
    "int64_t",
    "long",
}
_TYPES |= {
    "unsigned",
    "Vec",
    "Player",
    "GameState",
    "BallState",
    "PhysState",
    "CarState",
    "RotMat",
    "Team",
    "char",
}
_KINDS = ("public", "private", "protected", "virtual")
_TABLES = {"unordered_map", "map"}
_SETS = {"unordered_set", "set"}
_BINARY = [
    ["||"],
    ["&&"],
    ["==", "!="],
    ["<", ">", "<=", ">="],
    ["+", "-"],
    ["*", "/", "%"],
]
_MATHS = {"+": ast.Add, "-": ast.Sub, "*": ast.Mult, "/": ast.Div, "%": ast.Mod}
_COMPARE = {
    "==": ast.Eq,
    "!=": ast.NotEq,
    "<": ast.Lt,
    ">": ast.Gt,
    "<=": ast.LtE,
    ">=": ast.GtE,
}


@dataclass
class Token:
    kind: str
    text: str
    line: int


@dataclass
class _Shape:
    """A class found in the file: its bases, members with their first values, and methods."""

    name: str
    line: int
    bases: list[str]
    members: dict[str, ast.expr] = field(default_factory=dict)
    methods: list[ast.FunctionDef] = field(default_factory=list)


def tokens(text: str) -> list[Token]:
    out: list[Token] = []
    at, line = 0, 1
    while at < len(text):
        m = _TOKEN.match(text, at)
        if m is None:
            if not text[at:].strip():
                break
            line += text.count("\n", at, at + 1)
            at += 1  # a sign rewards do not use; the parser will miss it where it matters
            continue
        kind = m.lastgroup or "op"
        start = m.start(kind)
        line += text.count("\n", at, start)
        out.append(Token(kind, m[kind], line))
        line += text.count("\n", start, m.end())
        at = m.end()
    return out


def _unmacro(text: str) -> tuple[str, dict[str, str]]:
    """The code without lines for the preprocessor; `#define NAME value` kept by name."""
    defines: dict[str, str] = {}
    lines = []
    for line in text.split("\n"):
        if line.lstrip().startswith("#"):
            if m := re.match(r"\s*#\s*define\s+(\w+)\s+([^\\]+)$", line):
                defines[m[1]] = m[2].strip()
            line = ""
        lines.append(line)
    return "\n".join(lines), defines


def file_of(name: str, text: str) -> File:
    """A header or .cpp as a `File`: its reward classes, its constants and its free functions."""
    from nitro.gigalearn_source import strip_comments

    code, defines = _unmacro(strip_comments(text))
    file = File(name, text, ast.Module([], []), {}, {})
    file.cpp = True
    parser = _Parser(tokens(code))
    parser.top(file)
    for word, value in defines.items():
        try:
            file.names.setdefault(word, _Parser(tokens(value)).expression())
        except NotRead:
            continue
    return file


def _name(text: str, line: int) -> ast.expr:
    return ast.copy_location(ast.Name(text, ast.Load()), _at(line))


def _at(line: int) -> Any:
    return ast.Constant(None, lineno=line, col_offset=0, end_lineno=line, end_col_offset=0)


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.t = tokens
        self.i = 0
        self.members: set[str] = set()
        self.locals: list[set[str]] = []
        self.known: dict[str, _Shape] = {}

    # ---------- tokens ----------
    @property
    def now(self) -> Token:
        return self.t[self.i] if self.i < len(self.t) else Token("end", "", self.t[-1].line if self.t else 1)

    def ahead(self, n: int = 1) -> str:
        return self.t[self.i + n].text if self.i + n < len(self.t) else ""

    def take(self) -> Token:
        token = self.now
        self.i += 1
        return token

    def eat(self, text: str) -> bool:
        if self.now.text == text and self.now.kind != "text":
            self.i += 1
            return True
        return False

    def want(self, text: str) -> None:
        if not self.eat(text):
            raise NotRead(f"C++ that could not be followed (near '{self.now.text}')", self.now.line)

    def skip_to(self, close: str) -> None:
        """Past the bracket that closes the one just taken."""
        opens = {"}": "{", ")": "(", "]": "[", ">": "<"}[close]
        depth = 1
        while depth and self.i < len(self.t):
            text = self.take().text
            depth += (text == opens) - (text == close) - (2 if close == ">" and text == ">>" else 0)

    # ---------- the file ----------
    def top(self, file: File) -> None:
        while self.i < len(self.t):
            token = self.now
            if token.text in ("class", "struct") and self.t[self.i + 1 : self.i + 2]:
                shape = self.shape()
                if shape is not None:
                    self.known[shape.name] = shape
                    file.names[shape.name] = Class(shape.name, file, self.python_class(shape))
                continue
            if token.text == "namespace":
                while self.now.text not in ("{", ";", ""):
                    self.take()
                self.take()  # its inside is read as if it stood alone
                continue
            if token.text == "template":
                self.take()
                if self.eat("<"):
                    self.skip_to(">")
                self.skip_thing()
                continue
            if token.kind == "name" and token.text not in ("using", "typedef", "enum", "public", "private"):
                self.free(file)
                continue
            self.take()

    def skip_thing(self) -> None:
        """Past one class, function or line that is not understood."""
        while self.i < len(self.t):
            text = self.take().text
            if text == ";":
                return
            if text == "{":
                self.skip_to("}")
                self.eat(";")
                return

    def free(self, file: File) -> None:
        """A constant or a function outside any class."""
        start = self.i
        try:
            made = self.declared()
        except NotRead:
            self.i = start
            self.skip_thing()
            return
        if made is None:
            self.i = start
            self.skip_thing()
            return
        name, value = made
        if isinstance(value, ast.FunctionDef):
            file.names[name] = Function(name, file, value)
        else:
            for one, part in value:
                file.names[one] = part

    def shape(self) -> _Shape | None:
        self.take()
        if self.now.kind != "name":
            self.skip_thing()
            return None
        name = self.take()
        self.eat("final")
        bases: list[str] = []
        if self.eat(":"):
            while self.now.text not in ("{", ";", ""):
                token = self.take()
                if token.text == "<":
                    self.skip_to(">")
                elif token.kind == "name" and token.text not in _KINDS and self.now.text != "::":
                    bases.append(token.text)
        if not self.eat("{"):
            self.skip_thing()
            return None
        shape = _Shape(name.text, name.line, bases)
        self.body(shape)
        self.eat(";")
        return shape

    def body(self, shape: _Shape) -> None:
        """Two goes: the members first, since a method may stand before the values it uses."""
        start = self.i
        for reading in ("members", "methods"):
            self.i = start
            while self.i < len(self.t) and not self.eat("}"):
                if self.now.text in ("public", "private", "protected") and self.ahead() == ":":
                    self.i += 2
                    continue
                if self.eat(";"):
                    continue
                self.member(shape, reading)
            if reading == "members":
                self.members = set(shape.members)
                for base in shape.bases:
                    while base in self.known:
                        self.members |= set(self.known[base].members)
                        base = next(iter(self.known[base].bases), "")

    def member(self, shape: _Shape, reading: str) -> None:
        start, line = self.i, self.now.line
        if self.now.text == "~":
            self.skip_thing()
            return
        if self.now.text == "explicit":
            self.take()
        if self.now.text == shape.name and self.ahead() == "(":
            self.take()
            self.method("__init__", shape, line, reading)
            return
        try:
            made = self.declared(shape, reading)
        except NotRead as err:
            self.i = start
            method = self._method_name()
            self.skip_thing()
            if method and reading == "methods":  # only a problem if the reward needs it
                shape.methods.append(_broken(method, err, line))
            return
        if made is None:
            self.i = start
            self.skip_thing()
            return
        value = made[1]
        if isinstance(value, ast.FunctionDef):
            if reading == "methods":
                shape.methods.append(value)
        elif reading == "members":
            shape.members.update(value)

    def _method_name(self) -> str:
        """The name before the first bracket from here, if this is a method."""
        i = self.i
        while i + 1 < len(self.t) and self.t[i].text not in (";", "{", "="):
            if self.t[i + 1].text == "(" and self.t[i].kind == "name":
                return _METHODS.get(self.t[i].text, self.t[i].text)
            i += 1
        return ""

    # ---------- types and declarations ----------
    def type(self) -> str | None:
        """Past a type; its last name ("Vec", "vector"), or None when this is no type."""
        start = self.i
        while self.now.text in _NOISE:
            self.take()
        if self.now.kind != "name":
            self.i = start
            return None
        last = self.take().text
        while self.eat("::"):
            last = self.take().text
        while last == "unsigned" and self.now.text in ("int", "long"):
            self.take()
        inner = ""
        if self.now.text == "<":
            self.take()
            inner = " ".join(t.text for t in self.t[self.i : self.i + 12])
            self.skip_to(">")
        while self.now.text in ("&", "*", "const", "&&") or self.now.text in _NOISE:
            self.take()
        if self.now.kind != "name":
            self.i = start
            return None
        if last in _TABLES:
            return "table"
        if last in _SETS:
            return "set"
        return last if last not in ("vector", "array") else f"{last} {inner}"

    def declared(self, shape: _Shape | None = None, reading: str = "methods") -> Any:
        """`type name = value, other;` as (name, pairs), or a method or function as (name, its tree)."""
        line = self.now.line
        kind = self.type()
        if kind is None:
            return None
        name = self.take().text
        if self.now.text == "(" and (shape is not None or self._is_function()):
            return name, self.method(name, shape, line, reading)
        pairs: list[tuple[str, ast.expr]] = []
        while True:
            pairs.append((name, self.first_value(kind, line)))
            if not self.eat(","):
                break
            while self.now.text in ("*", "&"):
                self.take()
            name = self.take().text
        self.want(";")
        return name, pairs

    def _is_function(self) -> bool:
        """Whether the bracket here opens the arguments of a function that has a body."""
        depth, i = 0, self.i
        while i < len(self.t):
            depth += (self.t[i].text == "(") - (self.t[i].text == ")")
            i += 1
            if depth == 0:
                return i < len(self.t) and self.t[i].text in ("{", "const", "noexcept")
        return False

    def first_value(self, kind: str, line: int) -> ast.expr:
        """What a declared name holds first: what is written, or what C++ gives that type."""
        if self.eat("="):
            if self.now.text == "{":
                return self.braces(kind, line)
            return self.expression(ternary=True)
        if self.now.text == "{":
            return self.braces(kind, line)
        if self.now.text == "(" and kind != "auto":
            self.take()
            args = self.arguments(")")
            return self.made(kind, args, line)
        if self.now.text == "[":
            raise NotRead("a plain C++ array", line)
        return self.made(kind, [], line)

    def braces(self, kind: str, line: int) -> ast.expr:
        self.want("{")
        return self.made(kind, self.arguments("}"), line)

    def made(self, kind: str, args: list[ast.expr], line: int) -> ast.expr:
        """`Vec(1, 2, 3)`, `Vec()`, `float()`..."""
        where = _at(line)
        zero = ast.copy_location(ast.Constant(0), where)
        if kind == "Vec":
            parts = [*args, *[zero] * (3 - len(args))]
            array = ast.Attribute(_name("np", line), "array", ast.Load())
            return _placed(ast.Call(array, [ast.List(parts, ast.Load())], []), line)
        if kind == "table":
            return _placed(ast.Call(_name("Table", line), [], []), line)
        if kind == "set":
            return _placed(ast.Call(_name("set", line), [], []), line)
        if kind.startswith(("vector", "array")):
            return _placed(ast.List(args, ast.Load()), line)
        if kind in _TYPES or kind == "auto":
            return args[0] if args else zero
        if args:
            return _placed(ast.Call(_name(kind, line), args, []), line)
        return _placed(ast.Constant(None), line)

    # ---------- methods ----------
    def method(self, name: str, shape: _Shape | None, line: int, reading: str) -> ast.FunctionDef:
        self.want("(")
        names: list[str] = []
        defaults: list[ast.expr] = []
        while self.now.text != ")":
            kind = self.type()
            if kind is None:  # an argument without a name
                while self.now.text not in (",", ")", ""):
                    self.take()
                names.append(f"_{len(names)}")
            else:
                names.append(self.take().text)
                if self.eat("="):
                    defaults.append(self.expression(ternary=True))
            if not self.eat(","):
                break
        self.want(")")
        self.locals.append(set(names))
        body: list[ast.stmt] = []
        try:
            while self.now.text in ("const", "override", "noexcept", "final"):
                self.take()
            if name == "__init__" and self.eat(":"):
                body += self.starts(shape)
            if self.eat(";"):  # only announced here
                body = [_raise(line)]
            elif self.eat("="):
                self.skip_thing()
                body = []
            else:
                self.want("{")
                if reading == "members":
                    self.skip_to("}")
                else:
                    body += self.statements()
        finally:
            self.locals.pop()
        me = [ast.arg("self")] if shape is not None else []
        args = ast.arguments([], [*me, *(ast.arg(n) for n in names)], None, [], [], None, defaults)
        made = ast.FunctionDef(_METHODS.get(name, name), args, body or [ast.Pass()], [])
        made = _placed(made, line)
        if name == "__init__" and shape is not None and reading == "methods":
            shape.methods.append(made)
        return made

    def starts(self, shape: _Shape | None) -> list[ast.stmt]:
        """`: height(height), Base(1)` of a constructor."""
        out: list[ast.stmt] = []
        while self.now.text != "{" and self.now.kind != "end":
            token = self.take()
            close = ")" if self.now.text == "(" else "}"
            self.take()
            args = self.arguments(close)
            if shape is not None and token.text in shape.members:
                target = ast.Attribute(_name("self", token.line), token.text, ast.Store())
                value = args[0] if len(args) == 1 else self.made("Vec", args, token.line)
                out.append(_placed(ast.Assign([target], value), token.line))
            else:
                upward = ast.Attribute(ast.Call(_name("super", token.line), [], []), "__init__", ast.Load())
                out.append(_placed(ast.Expr(ast.Call(upward, args, [])), token.line))
            self.eat(",")
        return out

    def python_class(self, shape: _Shape) -> ast.ClassDef:
        """The class with its members' first values set before anything else of its constructor."""
        firsts: list[ast.stmt] = [
            _placed(
                ast.Assign([ast.Attribute(_name("self", value.lineno), name, ast.Store())], value),
                value.lineno,
            )
            for name, value in shape.members.items()
        ]
        made = [m for m in shape.methods if m.name == "__init__"]
        if made:
            for one in made:
                one.body = [*firsts, *one.body]
        elif firsts:
            upward = ast.Attribute(ast.Call(_name("super", shape.line), [], []), "__init__", ast.Load())
            call = ast.Expr(ast.Call(upward, [], []))
            args = ast.arguments([], [ast.arg("self")], None, [], [], None, [])
            init = ast.FunctionDef("__init__", args, [call, *firsts], [])
            shape.methods.append(_placed(init, shape.line))
        bases = [_name(b, shape.line) for b in shape.bases]
        body: list[ast.stmt] = [*shape.methods] or [ast.Pass()]
        return _placed(ast.ClassDef(shape.name, bases, [], body, []), shape.line)

    # ---------- statements ----------
    def statements(self) -> list[ast.stmt]:
        """Up to and past the closing bracket."""
        self.locals.append(set())
        out: list[ast.stmt] = []
        while not self.eat("}"):
            if self.now.kind == "end":
                raise NotRead("a bracket that is never closed", self.now.line)
            out += self.statement()
        self.locals.pop()
        return out

    def inner(self) -> list[ast.stmt]:
        """The body of an if or a loop, with or without brackets."""
        return (self.statements() if self.eat("{") else self.statement()) or [ast.Pass()]

    def statement(self) -> list[ast.stmt]:
        line = self.now.line
        text = self.now.text
        if self.eat(";"):
            return []
        if self.eat("{"):
            return self.statements()
        if self.eat("return"):
            value = None if self.now.text == ";" else self.returned(line)
            self.want(";")
            return [_placed(ast.Return(value), line)]
        if self.eat("if"):
            self.eat("constexpr")
            self.want("(")
            test = self.expression(ternary=True)
            self.want(")")
            then = self.inner()
            other = self.inner() if self.eat("else") else []
            return [_placed(ast.If(test, then, other), line)]
        if self.eat("for"):
            return self.loop(line)
        if text in ("continue", "break"):
            self.take()
            self.want(";")
            return [_placed(ast.Continue() if text == "continue" else ast.Break(), line)]
        if text in ("while", "do", "switch", "try", "throw", "goto"):
            raise NotRead(f"a '{text}' statement", line)
        if text == "static" and self.ahead() != "constexpr" and "const" not in (self.ahead(), self.ahead(2)):
            raise NotRead("a 'static' value that lives on between games", line)
        if self.starts_declaration():
            made = self.declared()
            if made is None or isinstance(made[1], ast.FunctionDef):
                raise NotRead("C++ that could not be followed", line)
            out: list[ast.stmt] = []
            for name, value in made[1]:
                self.locals[-1].add(name)
                out.append(_placed(ast.Assign([ast.Name(name, ast.Store())], value), line))
            return out
        out = [self.change(line)]
        while self.eat(","):
            out.append(self.change(line))
        self.want(";")
        return out

    def returned(self, line: int) -> ast.expr:
        return self.braces("Vec", line) if self.now.text == "{" else self.expression(ternary=True)

    def starts_declaration(self) -> bool:
        start = self.i
        if self.now.kind != "name" or self.seen(self.now.text):
            return False
        try:
            kind = self.type()
            return (
                kind is not None
                and self.now.kind == "name"
                and self.ahead() in ("=", ";", "{", "(", ",", "[")
            )
        finally:
            self.i = start

    def seen(self, name: str) -> bool:
        return any(name in scope for scope in self.locals) or (name in self.members and name not in _TYPES)

    def change(self, line: int) -> ast.stmt:
        """An assignment, `x++`, or a call for its effect."""
        for sign in ("++", "--"):
            if self.eat(sign):
                target = self.unary()
                return self.step(target, sign, line)
        left = self.unary()
        op = self.now.text
        if op in ("++", "--"):
            self.take()
            return self.step(left, op, line)
        if self.eat("="):
            value = self.braces("Vec", line) if self.now.text == "{" else self.expression(ternary=True)
            return _placed(ast.Assign([_stored(left)], value), line)
        if op in ("+=", "-=", "*=", "/="):
            self.take()
            return _placed(ast.AugAssign(_stored(left), _MATHS[op[0]](), self.expression(ternary=True)), line)
        if isinstance(left, ast.Call):
            return _placed(ast.Expr(left), line)
        raise NotRead(f"C++ that could not be followed (near '{op}')", line)

    @staticmethod
    def step(target: ast.expr, sign: str, line: int) -> ast.stmt:
        one = ast.Constant(1)
        return _placed(ast.AugAssign(_stored(target), _MATHS[sign[0]](), one), line)

    def loop(self, line: int) -> list[ast.stmt]:
        self.want("(")
        start = self.i
        kind = self.type()
        if kind is not None and self.ahead() == ":":  # for (auto& p : state.players)
            name = self.take().text
            self.take()
            over = self.expression(ternary=True)
            self.want(")")
            self.locals.append({name})
            body = self.inner()
            self.locals.pop()
            return [_placed(ast.For(ast.Name(name, ast.Store()), over, body, []), line)]
        self.i = start
        return self.counted(line)

    def counted(self, line: int) -> list[ast.stmt]:
        """`for (int i = 0; i < n; i++)`: over a list's places when n is its size, else over the numbers."""
        made = self.declared()
        if made is None or isinstance(made[1], ast.FunctionDef) or len(made[1]) != 1:
            raise NotRead("this kind of loop", line)
        name, first = made[1][0]
        self.locals.append({name})
        test = self.expression()
        self.want(";")
        step = self.change(line)
        self.want(")")
        body = self.inner()
        self.locals.pop()
        up = isinstance(step, ast.AugAssign) and isinstance(step.op, ast.Add)
        one = (
            isinstance(step, ast.AugAssign) and isinstance(step.value, ast.Constant) and step.value.value == 1
        )
        fine = isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == name
        if not (up and one and fine) or not isinstance(test, ast.Compare):
            raise NotRead("this kind of loop", line)
        end, until = test.comparators[0], test.ops[0]
        target = ast.Name(name, ast.Store())
        size = end.args[0] if isinstance(end, ast.Call) and _is(end.func, "len") else None
        if size is not None and isinstance(until, ast.Lt) and _is_zero(first):
            each = f"{name}_each"
            swap = _Places(ast.dump(size), name, each)
            body = [swap.visit(s) for s in body]
            if swap.left:
                raise NotRead("a car's number in the list", line)
            return [_placed(ast.For(ast.Name(each, ast.Store()), size, body, []), line)]
        if isinstance(until, ast.LtE):
            end = ast.BinOp(end, ast.Add(), ast.Constant(1))
        elif not isinstance(until, ast.Lt):
            raise NotRead("this kind of loop", line)
        return [_placed(ast.For(target, ast.Call(_name("range", line), [first, end], []), body, []), line)]

    # ---------- expressions ----------
    def arguments(self, close: str) -> list[ast.expr]:
        """Up to and past `close`."""
        out: list[ast.expr] = []
        while not self.eat(close):
            if self.now.text == "{":
                out.append(self.braces("Vec", self.now.line))
            else:
                out.append(self.expression(ternary=True))
            if not self.eat(","):
                self.want(close)
                break
        return out

    def expression(self, level: int = 0, ternary: bool = False) -> ast.expr:
        if level == 0:
            left = self.expression(1)
            line = self.now.line
            while self.eat("||"):
                left = _placed(ast.BoolOp(ast.Or(), [left, self.expression(1)]), line)
            if self.now.text == "?":
                self.take()
                then = self.expression(ternary=True)
                self.want(":")
                other = self.expression(ternary=True)
                return _placed(ast.IfExp(left, then, other), line)
            return left
        if level == len(_BINARY):
            return self.unary()
        left = self.expression(level + 1)
        while self.now.text in _BINARY[level] and self.now.kind == "op":
            token = self.take()
            right = self.expression(level + 1)
            made: ast.expr
            if token.text == "&&":
                made = ast.BoolOp(ast.And(), [left, right])
            elif token.text in _COMPARE:
                made = ast.Compare(left, [_COMPARE[token.text]()], [right])
            elif token.text == "/" and _whole(left) and _whole(right):
                made = ast.Call(_name("whole_division", token.line), [left, right], [])
            else:
                made = ast.BinOp(left, _MATHS[token.text](), right)
            left = _placed(made, token.line)
        return left

    def unary(self) -> ast.expr:
        token = self.now
        if token.text in ("!", "-", "+", "~") and token.kind == "op":
            self.take()
            inner = self.unary()
            op = {"!": ast.Not(), "-": ast.USub(), "+": ast.UAdd(), "~": ast.Invert()}[token.text]
            return _placed(ast.UnaryOp(op, inner), token.line)
        if token.text in ("&", "*") and token.kind == "op":  # an address or what is there: the thing itself
            self.take()
            inner = self.unary()
            return _extreme(inner) or inner if token.text == "*" else inner
        if token.text == "(" and self._cast():
            return self.unary()
        return self.postfix(self.primary())

    def _cast(self) -> bool:
        """Past `(float)` and the like."""
        i = self.i + 1
        while i < len(self.t) and self.t[i].text in _NOISE:
            i += 1
        if i + 1 < len(self.t) and self.t[i].text in ("float", "double") and self.t[i + 1].text == ")":
            self.i = i + 2
            return True
        if i + 1 < len(self.t) and self.t[i].text in _TYPES and self.t[i + 1].text == ")":
            raise NotRead(f"a value turned into '{self.t[i].text}'", self.t[i].line)
        return False

    def primary(self) -> ast.expr:
        token = self.take()
        line = token.line
        if token.kind == "num":
            text = token.text.replace("'", "")
            whole = text.rstrip("uUlL").isdigit()
            value: Any = int(text.rstrip("uUlL")) if whole else float(text.rstrip("fFlL"))
            return _placed(ast.Constant(value), line)
        if token.kind == "text":
            return _placed(ast.Constant("text"), line)
        if token.text == "(":
            inner = self.expression(ternary=True)
            self.want(")")
            return inner
        if token.text == "[":
            raise NotRead("a small function inside a formula ([...] { })", line)
        if token.kind != "name":
            raise NotRead(f"C++ that could not be followed (near '{token.text}')", line)
        if token.text in ("true", "false", "nullptr", "NULL"):
            return _placed(ast.Constant({"true": True, "false": False}.get(token.text)), line)
        if token.text == "this":
            return _name("self", line)
        path = [token.text]
        while self.now.text == "::":
            self.take()
            path.append(self.take().text)
        name = path[-1]
        if name in ("static_cast", "dynamic_cast"):
            self.want("<")
            kind = self.take().text
            if kind not in ("float", "double"):
                raise NotRead(f"a value turned into '{kind}'", line)
            self.want(">")
            return self.primary()
        if self.now.text == "<" and name in ("max", "min", "clamp", "abs"):  # std::max<float>(...)
            self.take()
            self.skip_to(">")
        if name in ("Vec", "float", "double") and self.now.text in ("(", "{"):
            close = ")" if self.take().text == "(" else "}"
            return self.made(name, self.arguments(close), line)
        if len(path) == 1:
            if any(name in scope for scope in self.locals):
                return _name(name, line)
            if name in self.members:
                return _placed(ast.Attribute(_name("self", line), name, ast.Load()), line)
        if path[0] == "Team" and len(path) == 2:
            return _placed(ast.Constant(0 if name == "BLUE" else 1), line)
        return _name(name, line)

    def postfix(self, out: ast.expr) -> ast.expr:
        while True:
            line = self.now.line
            if self.now.text in (".", "->"):
                self.take()
                name = self.take().text
                if name in ("size", "length") and self.now.text == "(":
                    self.take()
                    self.want(")")
                    out = _placed(ast.Call(_name("len", line), [out], []), line)
                else:
                    out = _placed(ast.Attribute(out, name, ast.Load()), line)
            elif self.now.text == "[":
                self.take()
                place = self.expression(ternary=True)
                self.want("]")
                out = _placed(ast.Subscript(out, place, ast.Load()), line)
            elif self.now.text == "(":
                self.take()
                out = _placed(ast.Call(out, self.arguments(")"), []), line)
            else:
                return out


_METHODS = {
    "GetReward": "get_reward",
    "Reset": "reset",
    "PreStep": "pre_step",
    "GetAllRewards": "get_all_rewards",
}


class _Places(ast.NodeTransformer):
    """`list[i]` becomes the element; an `i` used otherwise is counted in `left`."""

    def __init__(self, of: str, place: str, each: str) -> None:
        self.of, self.place, self.each = of, place, each
        self.left = 0

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if _is(node.slice, self.place) and ast.dump(node.value) == self.of:
            return _name(self.each, node.lineno)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        self.left += node.id == self.place
        return node


def _placed(node: Tree, line: int) -> Tree:
    """`node` with its line, and its parts that have none yet."""
    for part in ast.walk(node):
        if "lineno" in part._attributes and not hasattr(part, "lineno"):
            part.lineno = part.end_lineno = line  # type: ignore[attr-defined]
            part.col_offset = part.end_col_offset = 0  # type: ignore[attr-defined]
    return node


def _stored(target: ast.expr) -> ast.Name | ast.Attribute | ast.Subscript:
    if isinstance(target, (ast.Name, ast.Attribute, ast.Subscript)):
        target.ctx = ast.Store()
        return target
    raise NotRead("this kind of assignment", target.lineno)


def _whole(e: ast.expr) -> bool:
    """Whether C++ holds this as a whole number (as far as the code itself says)."""
    if isinstance(e, ast.Constant):
        return isinstance(e.value, int) and not isinstance(e.value, bool)
    if isinstance(e, ast.UnaryOp):
        return _whole(e.operand)
    if isinstance(e, ast.BinOp):
        return _whole(e.left) and _whole(e.right)
    return isinstance(e, ast.Call) and _is(e.func, "len")


def _extreme(e: ast.expr) -> ast.expr | None:
    """`*std::min_element(list.begin(), list.end())`: the smallest of the list."""
    if not (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and len(e.args) == 2):
        return None
    how = {"min_element": "smallest_of", "max_element": "largest_of"}.get(e.func.id)
    ends = [
        a.func
        for a in e.args
        if isinstance(a, ast.Call) and isinstance(a.func, ast.Attribute) and not a.args and not a.keywords
    ]
    if how is None or [f.attr for f in ends] != ["begin", "end"]:
        return None
    if ast.dump(ends[0].value) != ast.dump(ends[1].value):
        return None
    return _placed(ast.Call(_name(how, e.lineno), [ends[0].value], []), e.lineno)


def _is(e: ast.expr, name: str) -> bool:
    return isinstance(e, ast.Name) and e.id == name


def _is_zero(e: ast.expr) -> bool:
    return isinstance(e, ast.Constant) and e.value == 0


def _raise(line: int) -> ast.stmt:
    return _placed(ast.Raise(ast.Constant("its code is in another file"), None), line)


def _broken(name: str, err: NotRead, line: int) -> ast.FunctionDef:
    """A method that could not be read: it says why when the reward needs it."""
    args = ast.arguments([], [ast.arg("self")], ast.arg("rest"), [], [], None, [])
    where = err.line or line
    body = _placed(ast.Expr(ast.Call(_name("not_read", where), [ast.Constant(err.why)], [])), where)
    return _placed(ast.FunctionDef(name, args, [body], []), line)
