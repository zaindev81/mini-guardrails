from types import SimpleNamespace

import pytest

from mini_guardrails.llm import FALLBACK_BETA, ClaudeLLM, LLMRefusalError, create_llm, normalize_messages


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def fake_client(stop_reason="end_turn"):
    response = SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="Hi")],
    )
    return SimpleNamespace(messages=FakeMessages(response), beta=SimpleNamespace(messages=FakeMessages(response)))


def test_claude_llm_uses_fallbacks_and_returns_text_only():
    client = fake_client()
    llm = ClaudeLLM(client=client, effort="low")
    assert llm.chat([{"role": "user", "content": "hello"}], system="sys") == "Hi"
    sent = client.beta.messages.kwargs
    assert sent["model"] == "claude-opus-5-5"
    assert sent["betas"] == [FALLBACK_BETA] and sent["fallbacks"] == "default"
    assert sent["system"] == "sys" and sent["output_config"] == {"effort": "low"}
    assert client.messages.kwargs is None


def test_claude_llm_without_fallbacks_uses_plain_endpoint():
    client = fake_client()
    ClaudeLLM(client=client, fallbacks=None).chat([{"role": "user", "content": "x"}])
    assert "fallbacks" not in client.messages.kwargs and "system" not in client.messages.kwargs


def test_claude_llm_raises_on_refusal():
    with pytest.raises(LLMRefusalError):
        ClaudeLLM(client=fake_client("refusal")).chat([{"role": "user", "content": "x"}])


def test_create_llm():
    assert create_llm([]) is None
    with pytest.raises(ValueError, match="unsupported engine"):
        create_llm([{"type": "main", "engine": "nope"}])


def test_normalize_messages():
    assert normalize_messages(
        [
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d"},
        ]
    ) == [{"role": "user", "content": "b\n\nc"}, {"role": "assistant", "content": "d"}]


def test_claude_llm_achat_uses_async_client():
    import asyncio

    class AsyncMessages:
        def __init__(self):
            self.kwargs = None

        async def create(self, **kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="async hi")])

    async_client = SimpleNamespace(beta=SimpleNamespace(messages=AsyncMessages()))
    llm = ClaudeLLM(async_client=async_client)
    assert asyncio.run(llm.achat([{"role": "user", "content": "x"}])) == "async hi"
    assert async_client.beta.messages.kwargs["fallbacks"] == "default"
