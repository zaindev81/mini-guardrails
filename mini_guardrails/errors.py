"""Exception hierarchy: catch `MiniGuardrailsError` to handle any library error."""


class MiniGuardrailsError(Exception):
    """Base class of every error raised by mini-guardrails."""


class ConfigError(MiniGuardrailsError, ValueError):
    """The configuration is invalid (unknown flow, bad option, missing LLM...)."""


class ColangRuntimeError(MiniGuardrailsError, RuntimeError):
    """A flow failed while running (unknown action or flow, bad action call...)."""
