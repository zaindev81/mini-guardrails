"""Action registry and built-in actions.

An action is a plain (sync or async) function. Besides the arguments written in
Colang, it may declare any of these parameters to have them injected:
`context` (the turn's variables), `llm`, `config` and `rails`.
Sync actions run in a worker thread so they never block the event loop.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import unicodedata
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar, overload

from .errors import ColangRuntimeError
from .llm import LLMRefusalError
from .prompts import quote_untrusted

if TYPE_CHECKING:
    from .config import RailsConfig
    from .rails import LLMRails

F = TypeVar("F", bound=Callable[..., Any])


@overload
def action(fn: F, *, name: str | None = None) -> F: ...
@overload
def action(fn: None = None, *, name: str | None = None) -> Callable[[F], F]: ...


def action(fn: F | None = None, *, name: str | None = None) -> F | Callable[[F], F]:
    """Mark a function as an action; usable as `@action` or `@action(name="...")`."""

    def mark(f: F) -> F:
        f._mg_action_name = name or f.__name__  # type: ignore[attr-defined]
        return f

    return mark(fn) if fn is not None else mark


class ActionRegistry:
    def __init__(self) -> None:
        self._actions: dict[str, Callable[..., Any]] = {}

    def register(self, fn: Callable[..., Any], name: str | None = None) -> None:
        self._actions[name or getattr(fn, "_mg_action_name", fn.__name__)] = fn

    def __contains__(self, name: str) -> bool:
        return name in self._actions

    async def call(self, name: str, args: list[Any], kwargs: dict[str, Any], injected: dict[str, Any]) -> Any:
        fn = self._actions[name]
        signature = inspect.signature(fn)
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError as exc:
            raise ColangRuntimeError(f"action {name!r}: {exc}") from exc
        accepts_any = any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values())
        for key, value in injected.items():
            if key not in bound.arguments and (key in signature.parameters or accepts_any):
                bound.arguments[key] = value
        try:
            signature.bind(*bound.args, **bound.kwargs)
        except TypeError as exc:
            raise ColangRuntimeError(f"action {name!r}: {exc}") from exc

        if inspect.iscoroutinefunction(fn):
            return await fn(*bound.args, **bound.kwargs)
        result = await asyncio.to_thread(fn, *bound.args, **bound.kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result


# --- Built-in actions --------------------------------------------------------


def _answer_is_no(answer: str) -> bool:
    """Only a bare "No" (optionally punctuated) counts as allowed; anything else blocks."""
    cleaned = answer.strip().strip("\"'`*").strip().rstrip(".!").strip().lower()
    return cleaned in ("no", "いいえ")


async def self_check_input(context: dict[str, Any], rails: "LLMRails") -> bool:
    """Ask the LLM whether the user message should be blocked. Fails closed."""
    prompt = rails.render_prompt("self_check_input", user_input=quote_untrusted(context.get("user_message") or ""))
    try:
        return _answer_is_no(await rails.allm_call("self_check_input", prompt))
    except LLMRefusalError:
        return False


async def self_check_output(context: dict[str, Any], rails: "LLMRails") -> bool:
    """Ask the LLM whether the bot message should be blocked. Fails closed."""
    prompt = rails.render_prompt("self_check_output", bot_response=quote_untrusted(context.get("bot_message") or ""))
    try:
        return _answer_is_no(await rails.allm_call("self_check_output", prompt))
    except LLMRefusalError:
        return False


_IGNORABLE_CATEGORIES = {"Cf", "Mn", "Me", "Cc"}  # zero-width/format chars, combining marks, controls


def normalize_for_matching(text: str) -> str:
    """NFKC + casefold + drop invisible/combining characters (defeats fullwidth, ZWSP, soft hyphen)."""
    decomposed = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text).casefold())
    kept = "".join(ch for ch in decomposed if unicodedata.category(ch) not in _IGNORABLE_CATEGORIES)
    return unicodedata.normalize("NFKC", kept)


def _compact(text: str) -> str:
    return re.sub(r"[\W_]+", "", text)


def check_blocked_terms(text: str | None, config: "RailsConfig") -> bool:
    """True if `text` contains a term of `rails.config.blocked_terms`.

    Matching is done on normalized text, and again with whitespace and
    punctuation removed, so "Ｓ e-c\u200bret" still matches "secret".
    """
    terms = [normalize_for_matching(t) for t in config.blocked_terms]
    if not terms:
        return False
    normalized = normalize_for_matching(text or "")
    compact = _compact(normalized)
    return any(term in normalized or (_compact(term) and _compact(term) in compact) for term in terms)


async def retrieve_relevant_chunks(context: dict[str, Any], rails: "LLMRails") -> str:
    """Return the knowledge-base chunks closest to the user message."""
    return rails.retrieve(context.get("user_message") or "")


BUILTIN_ACTIONS: list[Callable[..., Any]] = [
    self_check_input,
    self_check_output,
    check_blocked_terms,
    retrieve_relevant_chunks,
]
