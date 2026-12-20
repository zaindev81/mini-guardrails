"""`mini-guardrails chat --config DIR`: an interactive chat with a guardrails config."""

from __future__ import annotations

import argparse
import sys

from .config import RailsConfig
from .errors import MiniGuardrailsError
from .rails import LLMRails


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mini-guardrails")
    sub = parser.add_subparsers(dest="command", required=True)
    chat = sub.add_parser("chat", help="chat with a guardrails configuration")
    chat.add_argument("--config", required=True, help="path to the config directory")
    chat.add_argument("--explain", action="store_true", help="print the Colang history and LLM calls")
    args = parser.parse_args(argv)

    try:
        rails = LLMRails(RailsConfig.from_path(args.config))
    except (OSError, ImportError, MiniGuardrailsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    history: list[dict[str, str]] = []
    print("Type your message (Ctrl-D or 'exit' to quit).")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text in ("exit", "quit"):
            return 0
        if not text:
            continue
        try:
            reply = rails.generate(messages=[*history, {"role": "user", "content": text}])
        except Exception as exc:  # keep the chat alive; the failed turn is not added to history
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        history += [{"role": "user", "content": text}, reply]
        print(reply["content"])
        if args.explain:
            info = rails.explain()
            print("  history: " + " -> ".join(info.colang_history), file=sys.stderr)
            for call in info.llm_calls:
                print(f"  llm[{call.task}] -> {call.completion[:80]!r}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
