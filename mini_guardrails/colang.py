"""Parser for a small subset of Colang 1.0.

Supported top-level blocks::

    define user <intent>        # example utterances, one quoted string per line
    define bot <intent>         # bot message templates, one quoted string per line
    define flow <name>          # dialog flow, triggered by its first `user` line
    define subflow <name>       # reusable flow, run by `do <name>` or as a rail

Supported flow statements::

    user <intent>
    bot <intent>
    execute <action>(<args>)
    $var = execute <action>(<args>)
    $var = <expression>
    if <expr> / else if <expr> / else   (indented blocks)
    do <subflow>
    stop
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Union

from .errors import MiniGuardrailsError


class ColangSyntaxError(MiniGuardrailsError, ValueError):
    def __init__(self, message: str, line_no: int | None = None, filename: str = "<string>"):
        location = f"{filename}:{line_no}: " if line_no is not None else f"{filename}: "
        super().__init__(location + message)
        self.line_no = line_no
        self.filename = filename


# --- AST -------------------------------------------------------------------


@dataclass(frozen=True)
class UserIntent:
    name: str


@dataclass(frozen=True)
class BotIntent:
    name: str


@dataclass(frozen=True)
class Execute:
    action: str
    args_src: str = ""
    target: str | None = None


@dataclass(frozen=True)
class Assign:
    target: str
    expr: str


@dataclass(frozen=True)
class If:
    # Each branch is (condition, body); condition is None for `else`.
    branches: tuple[tuple[str | None, tuple["Statement", ...]], ...]


@dataclass(frozen=True)
class Do:
    flow: str


@dataclass(frozen=True)
class Stop:
    pass


Statement = Union[UserIntent, BotIntent, Execute, Assign, If, Do, Stop]


@dataclass(frozen=True)
class Flow:
    name: str
    body: tuple[Statement, ...]
    is_subflow: bool = False

    @property
    def trigger_intent(self) -> str | None:
        """The user intent that starts this flow, if it is a dialog flow."""
        if self.is_subflow or not self.body:
            return None
        first = self.body[0]
        return first.name if isinstance(first, UserIntent) else None


@dataclass
class ColangDocument:
    user_messages: dict[str, list[str]] = field(default_factory=dict)
    bot_messages: dict[str, list[str]] = field(default_factory=dict)
    flows: dict[str, Flow] = field(default_factory=dict)

    def merged_with(self, override: "ColangDocument") -> "ColangDocument":
        """Return a new document where definitions in `override` replace ours by name."""
        return ColangDocument(
            user_messages={**self.user_messages, **override.user_messages},
            bot_messages={**self.bot_messages, **override.bot_messages},
            flows={**self.flows, **override.flows},
        )


# --- Parser ----------------------------------------------------------------


@dataclass(frozen=True)
class _Line:
    no: int
    indent: int
    text: str


_DEFINE_RE = re.compile(r"define\s+(user|bot|flow|subflow)\s+(.+)")
_EXECUTE_RE = re.compile(r"(?:\$(\w+)\s*=\s*)?execute\s+(\w+)\s*(?:\((.*)\))?")
_ASSIGN_RE = re.compile(r"\$(\w+)\s*=\s*(.+)")
_ELSE_IF_RE = re.compile(r"(?:else\s+if|elif)\s+(.+)")


def normalize_name(name: str) -> str:
    return " ".join(name.split())


def parse(source: str, filename: str = "<string>") -> ColangDocument:
    lines = _tokenize(source, filename)
    doc = ColangDocument()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.indent != 0:
            raise ColangSyntaxError("unexpected indentation", line.no, filename)
        match = _DEFINE_RE.fullmatch(line.text)
        if not match:
            raise ColangSyntaxError(f"expected 'define ...', got {line.text!r}", line.no, filename)
        kind, name = match.group(1), normalize_name(match.group(2))

        j = i + 1
        while j < len(lines) and lines[j].indent > 0:
            j += 1
        body = lines[i + 1 : j]

        if kind in ("user", "bot"):
            if not body:
                raise ColangSyntaxError(f"'define {kind} {name}' has no messages", line.no, filename)
            target = doc.user_messages if kind == "user" else doc.bot_messages
            target.setdefault(name, []).extend(_parse_string(b, filename) for b in body)
        else:
            if name in doc.flows:
                raise ColangSyntaxError(f"flow {name!r} is defined twice", line.no, filename)
            if not body:
                raise ColangSyntaxError(f"flow {name!r} has no statements", line.no, filename)
            doc.flows[name] = Flow(name, _parse_block(body, filename), is_subflow=kind == "subflow")
        i = j
    return doc


def _tokenize(source: str, filename: str) -> list[_Line]:
    lines: list[_Line] = []
    for no, raw in enumerate(source.splitlines(), start=1):
        raw = _strip_comment(raw)
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        leading = raw[: len(raw) - len(raw.lstrip())]
        if "\t" in leading:
            raise ColangSyntaxError("tabs are not allowed for indentation", no, filename)
        lines.append(_Line(no, len(leading), stripped))
    return lines


def _strip_comment(line: str) -> str:
    """Drop a `# ...` comment, ignoring `#` inside quoted strings."""
    quote = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote:
            if ch == "\\":
                i += 1
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            return line[:i].rstrip()
        i += 1
    return line


def _parse_string(line: _Line, filename: str) -> str:
    try:
        value = ast.literal_eval(line.text)
    except (ValueError, SyntaxError):
        value = None
    if not isinstance(value, str):
        raise ColangSyntaxError(f"expected a quoted string, got {line.text!r}", line.no, filename)
    return value


def _take_children(lines: list[_Line], start: int, base: int) -> int:
    end = start
    while end < len(lines) and lines[end].indent > base:
        end += 1
    return end


def _parse_block(lines: list[_Line], filename: str) -> tuple[Statement, ...]:
    base = lines[0].indent
    stmts: list[Statement] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.indent != base:
            raise ColangSyntaxError("unexpected indentation", line.no, filename)
        end = _take_children(lines, i + 1, base)
        children = lines[i + 1 : end]

        if line.text.startswith("if ") or line.text == "if":
            cond = line.text[2:].strip()
            if not cond:
                raise ColangSyntaxError("'if' needs a condition", line.no, filename)
            branches = [(cond, _require_block(children, line, filename))]
            i = end
            while i < len(lines) and lines[i].indent == base:
                branch_line = lines[i]
                elif_match = _ELSE_IF_RE.fullmatch(branch_line.text)
                if not elif_match and branch_line.text != "else":
                    break
                branch_end = _take_children(lines, i + 1, base)
                body = _require_block(lines[i + 1 : branch_end], branch_line, filename)
                branches.append((elif_match.group(1) if elif_match else None, body))
                i = branch_end
                if branch_line.text == "else":
                    break
            stmts.append(If(tuple(branches)))
            continue

        if line.text == "else" or _ELSE_IF_RE.fullmatch(line.text):
            raise ColangSyntaxError("'else' without a matching 'if'", line.no, filename)
        if children:
            raise ColangSyntaxError("unexpected indentation", children[0].no, filename)
        stmts.append(_parse_simple(line, filename))
        i = end
    return tuple(stmts)


def _require_block(children: list[_Line], owner: _Line, filename: str) -> tuple[Statement, ...]:
    if not children:
        raise ColangSyntaxError(f"{owner.text.split()[0]!r} needs an indented block", owner.no, filename)
    return _parse_block(children, filename)


def _parse_simple(line: _Line, filename: str) -> Statement:
    text = line.text
    if text == "stop":
        return Stop()
    keyword, _, rest = text.partition(" ")
    rest = normalize_name(rest)
    if keyword in ("user", "bot", "do"):
        if not rest:
            raise ColangSyntaxError(f"'{keyword}' needs a name", line.no, filename)
        return {"user": UserIntent, "bot": BotIntent, "do": Do}[keyword](rest)

    match = _EXECUTE_RE.fullmatch(text)
    if match:
        return Execute(action=match.group(2), args_src=(match.group(3) or "").strip(), target=match.group(1))
    match = _ASSIGN_RE.fullmatch(text)
    if match:
        return Assign(target=match.group(1), expr=match.group(2).strip())
    raise ColangSyntaxError(f"unknown statement {text!r}", line.no, filename)
