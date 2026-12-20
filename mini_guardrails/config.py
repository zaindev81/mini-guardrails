"""Loading a guardrails configuration: config.yml + *.co files + kb/ + actions.py."""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .colang import ColangDocument, parse
from .errors import ConfigError
from .prompts import DEFAULT_PROMPTS

DEFAULT_MAX_INPUT_CHARS = 20_000


@dataclass
class RailsConfig:
    models: list[dict[str, Any]] = field(default_factory=list)
    instructions: str = ""
    input_flows: list[str] = field(default_factory=list)
    output_flows: list[str] = field(default_factory=list)
    rails_options: dict[str, Any] = field(default_factory=dict)  # the `rails.config` section
    prompts: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PROMPTS))
    colang: ColangDocument = field(default_factory=ColangDocument)
    kb_documents: list[str] = field(default_factory=list)
    actions: list[Callable[..., Any]] = field(default_factory=list)
    intent_threshold: float = 0.35
    intent_use_llm: bool = True

    def __post_init__(self) -> None:
        terms = self.rails_options.get("blocked_terms", [])
        if isinstance(terms, str):
            terms = [terms]
        if not isinstance(terms, list) or not all(isinstance(t, str) for t in terms):
            raise ConfigError("rails.config.blocked_terms must be a list of strings")
        self.rails_options["blocked_terms"] = [t for t in terms if t.strip()]

        limit = self.rails_options.get("max_input_chars", DEFAULT_MAX_INPUT_CHARS)
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0):
            raise ConfigError("rails.config.max_input_chars must be a positive integer or null")
        self.rails_options["max_input_chars"] = limit

    @property
    def blocked_terms(self) -> list[str]:
        return self.rails_options["blocked_terms"]

    @property
    def max_input_chars(self) -> int | None:
        return self.rails_options["max_input_chars"]

    @classmethod
    def from_content(
        cls,
        colang_content: str = "",
        yaml_content: str = "",
        config: dict[str, Any] | None = None,
    ) -> "RailsConfig":
        data = dict(config or {})
        if yaml_content:
            data.update(_load_yaml(yaml_content, "<yaml_content>"))
        result = cls._from_dict(data)
        if colang_content:
            result.colang = parse(colang_content)
        return result

    @classmethod
    def from_path(cls, path: str | Path) -> "RailsConfig":
        root = Path(path)
        if not root.is_dir():
            raise FileNotFoundError(f"config directory not found: {root}")

        data: dict[str, Any] = {}
        for name in ("config.yml", "config.yaml"):
            if (root / name).is_file():
                data = _load_yaml((root / name).read_text(encoding="utf-8"), str(root / name))
                break
        result = cls._from_dict(data)

        doc = ColangDocument()
        for co_file in sorted(root.rglob("*.co")):
            doc = _merge_strict(doc, parse(co_file.read_text(encoding="utf-8"), str(co_file)), co_file)
        result.colang = doc

        kb_dir = root / "kb"
        if kb_dir.is_dir():
            result.kb_documents = [p.read_text(encoding="utf-8") for p in sorted(kb_dir.rglob("*.md"))]

        if (root / "actions.py").is_file():
            result.actions = _load_actions(root / "actions.py")
        return result

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> "RailsConfig":
        rails = data.get("rails") or {}
        instructions = "\n".join(
            item.get("content", "").strip()
            for item in data.get("instructions") or []
            if item.get("type", "general") == "general"
        )
        prompts = dict(DEFAULT_PROMPTS)
        for item in data.get("prompts") or []:
            prompts[item["task"]] = item["content"]
        intent = data.get("intent") or {}
        return cls(
            models=list(data.get("models") or []),
            instructions=instructions,
            input_flows=list((rails.get("input") or {}).get("flows") or []),
            output_flows=list((rails.get("output") or {}).get("flows") or []),
            rails_options=dict(rails.get("config") or {}),
            prompts=prompts,
            intent_threshold=float(intent.get("threshold", 0.35)),
            intent_use_llm=bool(intent.get("use_llm", True)),
        )


def _load_yaml(text: str, source: str) -> dict[str, Any]:
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{source}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: the top level must be a mapping")
    return data


def _merge_strict(base: ColangDocument, new: ColangDocument, source: Path) -> ColangDocument:
    """Combine .co files of one config; the same flow in two files is an error."""
    dup = base.flows.keys() & new.flows.keys()
    if dup:
        raise ConfigError(f"{source}: flow(s) defined in more than one file: {sorted(dup)}")
    merged = base.merged_with(new)
    for table, base_table, new_table in (
        (merged.user_messages, base.user_messages, new.user_messages),
        (merged.bot_messages, base.bot_messages, new.bot_messages),
    ):
        for key in base_table.keys() & new_table.keys():
            table[key] = base_table[key] + new_table[key]
    return merged


def _load_actions(path: Path) -> list[Callable[..., Any]]:
    module_name = "mini_guardrails_user_actions_" + re.sub(r"\W", "_", str(path.resolve()))
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load actions from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # lets dataclasses/pickle/get_type_hints resolve the module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return [obj for obj in vars(module).values() if callable(obj) and hasattr(obj, "_mg_action_name")]
