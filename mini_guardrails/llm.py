"""LLM providers. The runtime only needs `chat(messages, system) -> str`."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from .errors import MiniGuardrailsError

if TYPE_CHECKING:
    import anthropic

Message = dict[str, str]

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


Effort = Literal["low", "medium", "high", "xhigh", "max"]


class LLMRefusalError(MiniGuardrailsError, RuntimeError):
    """The model declined to answer (e.g. Claude's `stop_reason == "refusal"`)."""


class BaseLLM(ABC):
    @abstractmethod
    def chat(self, messages: list[Message], system: str | None = None) -> str:
        """Return the assistant's text reply to `messages` (alternating user/assistant)."""

    async def achat(self, messages: list[Message], system: str | None = None) -> str:
        """Async variant; the default runs `chat` in a worker thread."""
        return await asyncio.to_thread(self.chat, messages, system)


class FunctionLLM(BaseLLM):
    """Wrap any callable `(messages, system) -> str`; handy for tests and other providers."""

    def __init__(self, fn: Callable[[list[Message], str | None], str]):
        self._fn = fn

    def chat(self, messages: list[Message], system: str | None = None) -> str:
        return self._fn(messages, system)


class ClaudeLLM(BaseLLM):
    """Claude via the official `anthropic` SDK.

    Server-side refusal fallbacks are on by default (`fallbacks="default"`), so a
    policy decline is retried on a fallback model inside the same call; pass
    `fallbacks=None` to turn that off.
    """

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_MODEL,
        max_tokens: int = 16000,
        effort: Effort | None = None,
        fallbacks: str | list[dict[str, str]] | None = "default",
        client: "anthropic.Anthropic | None" = None,
        async_client: "anthropic.AsyncAnthropic | None" = None,
    ):
        if client is None and async_client is None:
            sdk = _import_anthropic()
            client, async_client = sdk.Anthropic(), sdk.AsyncAnthropic()
        self._client = client
        self._async_client = async_client
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.fallbacks = fallbacks

    def chat(self, messages: list[Message], system: str | None = None) -> str:
        if self._client is None:
            return asyncio.run(self.achat(messages, system))
        if self.fallbacks:
            response = self._client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks=self.fallbacks,
                                                         **self._params(messages, system))
        else:
            response = self._client.messages.create(**self._params(messages, system))
        return self._text(response)

    async def achat(self, messages: list[Message], system: str | None = None) -> str:
        if self._async_client is None:
            return await super().achat(messages, system)
        if self.fallbacks:
            response = await self._async_client.beta.messages.create(
                betas=[FALLBACK_BETA], fallbacks=self.fallbacks, **self._params(messages, system)
            )
        else:
            response = await self._async_client.messages.create(**self._params(messages, system))
        return self._text(response)

    def _params(self, messages: list[Message], system: str | None) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if system:
            params["system"] = system
        if self.effort:
            params["output_config"] = {"effort": self.effort}
        return params

    def _text(self, response: Any) -> str:
        if response.stop_reason == "refusal":
            raise LLMRefusalError(f"{self.model} declined the request")
        return "".join(block.text for block in response.content if block.type == "text")


def _import_anthropic() -> Any:
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("ClaudeLLM needs the anthropic SDK: pip install 'mini-guardrails[anthropic]'") from exc
    return anthropic


def create_llm(models: list[dict[str, Any]]) -> BaseLLM | None:
    """Build the `main` model from the `models:` section of config.yml (None if absent)."""
    main = next((m for m in models if m.get("type", "main") == "main"), None)
    if main is None:
        return None
    engine = main.get("engine", "anthropic")
    params = dict(main.get("parameters") or {})
    if engine == "anthropic":
        return ClaudeLLM(model=main.get("model", DEFAULT_CLAUDE_MODEL), **params)
    raise ValueError(f"unsupported engine {engine!r}; pass a custom BaseLLM via LLMRails(llm=...)")


def normalize_messages(messages: list[Message]) -> list[Message]:
    """Make a history valid for chat APIs: start with `user`, merge same-role runs."""
    result: list[Message] = []
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if not result and role != "user":
            continue
        if result and result[-1]["role"] == role:
            result[-1] = {"role": role, "content": result[-1]["content"] + "\n\n" + content}
        else:
            result.append({"role": role, "content": content})
    return result
